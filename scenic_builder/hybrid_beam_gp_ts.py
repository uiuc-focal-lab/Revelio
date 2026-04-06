"""
Hybrid search: beam search for an initial scene budget, then GP Thompson sampling.

All logic lives here so core scenic_builder/search.py algorithms stay unchanged.
"""

from __future__ import annotations

import logging
import re
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Set

import numpy as np

from scenic_builder.data_types import EvalRequest, SearchConfig, StepResult
from scenic_builder.knowledge_bank import KnowledgeBank
from scenic_builder.search import BeamSearch, SearchAlgorithm, ThompsonSampling

if TYPE_CHECKING:
    from scenic_builder.unified_scene_system import CompositionEngine, Concept, RuleEngine

logger = logging.getLogger(__name__)

_INSTANCE_SUFFIX = re.compile(r"^(.+)_(\d+)$")


def canonical_pool_key(
    concept_ids: List[str],
    concept_to_idx: Dict[str, int],
) -> frozenset:
    """
    Map proposal concept ids (possibly modifier instances like on_lane_0) to
    catalog ids so beam observations align with Thompson's enumerated pool keys.
    """
    resolved: List[str] = []
    for cid in concept_ids:
        if cid in concept_to_idx:
            resolved.append(cid)
            continue
        m = _INSTANCE_SUFFIX.match(cid)
        if m and m.group(1) in concept_to_idx:
            resolved.append(m.group(1))
        else:
            resolved.append(cid)
    return frozenset(resolved)


def feature_vector_from_proposal(
    concept_ids: List[str],
    concept_to_idx: Dict[str, int],
    n_features: int,
    make_vector_fn,
) -> np.ndarray:
    """Build φ(x) using only catalog-resolved ids (same semantics as Thompson)."""
    bases = []
    for cid in concept_ids:
        if cid in concept_to_idx:
            bases.append(cid)
            continue
        m = _INSTANCE_SUFFIX.match(cid)
        if m and m.group(1) in concept_to_idx:
            bases.append(m.group(1))
    # dedupe for feature vector
    seen: Set[str] = set()
    ordered = []
    for b in bases:
        if b not in seen:
            seen.add(b)
            ordered.append(b)
    return make_vector_fn(ordered)


class GPThompsonSampling(ThompsonSampling):
    """
    Same discrete composition pool and stratified size sampling as ThompsonSampling,
    but surrogate is a GP on φ(S); Thompson step = joint draw from predictive
    over unevaluated pool rows (masked by size), then argmax.
    """

    def __init__(
        self,
        config: SearchConfig,
        rule_engine: "RuleEngine",
        knowledge_bank: KnowledgeBank,
        prior_mean: float = 0.5,
        prior_variance: float = 1.0,
        noise_variance: float = 0.25,
        include_pairwise: bool = False,
    ):
        super().__init__(config, rule_engine, knowledge_bank, prior_mean, prior_variance, noise_variance, include_pairwise)
        self._gpr: Optional[Any] = None  # GaussianProcessRegressor when sklearn available
        self._train_rows: List[np.ndarray] = []
        self._train_y: List[float] = []

    def _rows_to_feature_matrix(self, row_indices: np.ndarray) -> np.ndarray:
        X = np.zeros((len(row_indices), self.n_features), dtype=np.float64)
        for j, i in enumerate(row_indices):
            fi = self._feat_padded[i]
            mask = self._feat_mask[i]
            nnz = int(mask.sum())
            X[j, fi[:nnz]] = 1.0
        return X

    def _refit_gpr(self) -> None:
        from sklearn.gaussian_process import GaussianProcessRegressor
        from sklearn.gaussian_process.kernels import RBF, ConstantKernel as C, WhiteKernel

        if not self._train_rows:
            self._gpr = None
            return
        X = np.vstack(self._train_rows)
        y = np.array(self._train_y, dtype=np.float64)
        # Binary / sparse features: single length scale + noise; normalize_y for rate scale
        # kernel = C(1.0, (1e-2, 1e2)) * RBF(length_scale=1.0, length_scale_bounds=(1e-2, 10.0)) + WhiteKernel(
        #     noise_level=0.01, noise_level_bounds=(1e-6, 1.0)
        # )
        from sklearn.gaussian_process.kernels import DotProduct, WhiteKernel

        kernel = DotProduct(sigma_0=1.0, sigma_0_bounds=(1e-5, 1e5)) + \
                WhiteKernel(noise_level=0.1, noise_level_bounds=(1e-5, 1e1))
        self._gpr = GaussianProcessRegressor(
            kernel=kernel,
            alpha=1e-6,
            normalize_y=True,
            random_state=None,
        )
        self._gpr.fit(X, y)
        logger.debug(f"GPThompson GPR refit: n={len(y)}, features={self.n_features}")

    def seed_training_observations(self, xs: List[np.ndarray], ys: List[float]) -> None:
        """Append warm-start observations (e.g. from beam phase) and refit."""
        for x, y in zip(xs, ys):
            self._train_rows.append(np.asarray(x, dtype=np.float64).ravel())
            self._train_y.append(float(y))
        self._refit_gpr()

    def propose(
        self,
        concept_catalog: List["Concept"],
        engine: "CompositionEngine",
    ) -> EvalRequest:
        if self.is_done():
            raise StopIteration("Max iterations reached")

        self._concept_catalog = concept_catalog
        self._concept_by_id = {c.id: c for c in concept_catalog}

        if self.mu is None:
            self._initialize_posterior(concept_catalog)

        if not self._compositions_ready:
            self._precompute_compositions(concept_catalog, engine)

        n_remaining = int((~self._is_evaluated).sum())
        if n_remaining == 0:
            raise StopIteration("All valid compositions have been evaluated")

        available_mask = ~self._is_evaluated
        available_sizes = np.unique(self._comp_sizes[available_mask])
        if len(available_sizes) == 0:
            raise StopIteration("No available sizes with unevaluated compositions")
        target_size = int(np.random.choice(available_sizes))
        size_mask = self._comp_sizes == target_size

        candidate_mask = available_mask & size_mask
        idxs = np.flatnonzero(candidate_mask)
        if len(idxs) == 0:
            raise StopIteration("No unevaluated compositions for sampled size")

        X_pool = self._rows_to_feature_matrix(idxs)

        score_log = 0.0
        if self.exploit_mode and self._gpr is not None and self._train_rows:
            mu = self._gpr.predict(X_pool, return_cov=False)
            mu = np.asarray(mu, dtype=np.float64).ravel()
            rel_best = int(np.argmax(mu))
            score_log = float(mu[rel_best])
        elif self._gpr is not None and self._train_rows:
            mu, cov = self._gpr.predict(X_pool, return_cov=True)
            mu = np.asarray(mu, dtype=np.float64).ravel()
            cov = np.asarray(cov, dtype=np.float64)
            cov = (cov + cov.T) / 2.0
            cov = cov + np.eye(len(idxs), dtype=np.float64) * 1e-5
            try:
                rng = np.random.default_rng()
                sample = rng.multivariate_normal(mu, cov)
            except np.linalg.LinAlgError:
                logger.warning("GP cov not PD; falling back to mean + noise")
                sample = mu + np.random.randn(len(idxs)) * 1e-3
            rel_best = int(np.argmax(sample))
            score_log = float(sample[rel_best])
        else:
            rng = np.random.default_rng()
            sample = rng.standard_normal(len(idxs))
            rel_best = int(np.argmax(sample))
            score_log = float(sample[rel_best])

        best_idx = int(idxs[rel_best])

        comp = self._valid_compositions[best_idx]
        concept_ids = comp["concept_ids"]
        applied_base_ids = comp["applied_base_ids"]
        key = comp["key"]
        match = comp["rule_match"]

        concepts = [self._concept_by_id[cid] for cid in concept_ids]
        ir, _ = self._build_scene(concepts, engine)
        if ir is None:
            logger.warning(f"Precomputed composition failed rebuild: {concept_ids}")
            self._is_evaluated[best_idx] = True
            return self.propose(concept_catalog, engine)

        fresh_match = self._match_rule(ir)
        if fresh_match is None:
            logger.warning(f"Precomputed composition lost rule match: {concept_ids}")
            self._is_evaluated[best_idx] = True
            return self.propose(concept_catalog, engine)

        self.evaluated.add(key)
        self._is_evaluated[best_idx] = True

        proposal = self._create_proposal(
            ir=ir,
            concepts=concepts,
            applied_ids=applied_base_ids,
            question=fresh_match["question"],
            answer=fresh_match["answer"],
            answer_option=fresh_match["answer_option"],
            rule_name=fresh_match["rule_name"],
        )

        self._pending_proposal = {
            "concept_ids": applied_base_ids,
            "feature_vector": self._make_feature_vector(applied_base_ids),
        }

        logger.info(
            f"GPThompson iteration {self.iteration}: size={target_size}, concepts={applied_base_ids}, "
            f"rule={fresh_match['rule_name']}, gp_score={score_log:.3f}, remaining={n_remaining - 1}"
        )

        return EvalRequest(
            proposals=[proposal],
            n_samples=self.config.n_samples,
        )

    def _update_internal(self, result: StepResult) -> None:
        if self._pending_proposal is None:
            return
        if result.all_failed:
            self._pending_proposal = None
            return
        best = result.best_proposal
        if best is None:
            self._pending_proposal = None
            return

        x = self._pending_proposal["feature_vector"]
        y = best.mean_failure
        self._train_rows.append(np.asarray(x, dtype=np.float64).ravel())
        self._train_y.append(float(y))
        self._refit_gpr()
        self._pending_proposal = None

    def _get_checkpoint_state(self) -> Dict[str, Any]:
        base_state = super()._get_checkpoint_state()
        base_state.update({
            "gp_train_X": [row.tolist() for row in self._train_rows],
            "gp_train_y": list(self._train_y),
        })
        return base_state

    def _restore_checkpoint_state(self, state: Dict[str, Any]) -> None:
        super()._restore_checkpoint_state(state)
        self._train_rows = [np.array(row, dtype=np.float64) for row in state.get("gp_train_X", [])]
        self._train_y = [float(y) for y in state.get("gp_train_y", [])]
        self._refit_gpr()


class HybridBeamGPThompson(SearchAlgorithm):
    """
    Phase 1a: delegate to BeamSearch until ``scenes_evaluated >= beam_phase_scenes``.
    Phase 1b: warm-start GPThompsonSampling from full history (all valid proposals),
    mark enumerated pool rows, then delegate propose/update to GPThompsonSampling.
    """

    def __init__(
        self,
        config: SearchConfig,
        rule_engine: "RuleEngine",
        knowledge_bank: KnowledgeBank,
    ):
        super().__init__(config, rule_engine, knowledge_bank)
        self._beam = BeamSearch(config, rule_engine, knowledge_bank)
        self._gp = GPThompsonSampling(config, rule_engine, knowledge_bank)
        self._gp_phase_active = False
        self._gp_switch_completed = False

    def propose(
        self,
        concept_catalog: List["Concept"],
        engine: "CompositionEngine",
    ) -> EvalRequest:
        if self.is_done():
            raise StopIteration("Max iterations reached")

        budget = self.config.beam_phase_scenes
        if not self._gp_phase_active and self.scenes_evaluated < budget:
            return self._beam.propose(concept_catalog, engine)

        if not self._gp_switch_completed:
            self._run_gp_switch(concept_catalog, engine)
            self._gp_phase_active = True

        return self._gp.propose(concept_catalog, engine)

    def _update_internal(self, result: StepResult) -> None:
        if not self._gp_phase_active:
            self._beam._update_internal(result)
        else:
            self._gp._update_internal(result)

    def _run_gp_switch(self, concept_catalog: List["Concept"], engine: "CompositionEngine") -> None:
        logger.info(
            f"HybridBeamGPThompson: switching to GP-Thompson after {self.scenes_evaluated} scenes "
            f"(beam budget was {self.config.beam_phase_scenes})"
        )
        self._gp._concept_catalog = concept_catalog
        self._gp._concept_by_id = {c.id: c for c in concept_catalog}
        self._gp._initialize_posterior(concept_catalog)
        self._gp._precompute_compositions(concept_catalog, engine)

        key_to_idx: Dict[frozenset, int] = {}
        for i, v in enumerate(self._gp._valid_compositions):
            key_to_idx[v["key"]] = i

        xs: List[np.ndarray] = []
        ys: List[float] = []

        for step in self.history:
            for pr in step.proposal_results:
                if pr.server_error or pr.all_parse_errors:
                    continue
                cids = pr.proposal.concept_ids
                key = canonical_pool_key(cids, self._gp.concept_to_idx)
                x = feature_vector_from_proposal(
                    cids,
                    self._gp.concept_to_idx,
                    self._gp.n_features,
                    self._gp._make_feature_vector,
                )
                if self._gp.n_features > 0 and float(np.sum(x)) == 0.0:
                    continue
                xs.append(x)
                ys.append(float(pr.mean_failure))
                if key in key_to_idx:
                    idx = key_to_idx[key]
                    self._gp.evaluated.add(key)
                    self._gp._is_evaluated[idx] = True

        if xs:
            self._gp.seed_training_observations(xs, ys)

        self._gp_switch_completed = True
        logger.info(
            f"GP warm-start: {len(xs)} observation rows, "
            f"{int(self._gp._is_evaluated.sum())} pool rows marked evaluated"
        )

    def _get_checkpoint_state(self) -> Dict[str, Any]:
        base = super()._get_checkpoint_state()
        base.update({
            "hybrid_gp_phase_active": self._gp_phase_active,
            "hybrid_gp_switch_completed": self._gp_switch_completed,
            "hybrid_beam_sub": self._beam._get_checkpoint_state(),
            "hybrid_gp_sub": self._gp._get_checkpoint_state(),
        })
        return base

    def _restore_checkpoint_state(self, state: Dict[str, Any]) -> None:
        super()._restore_checkpoint_state(state)
        self._gp_phase_active = state.get("hybrid_gp_phase_active", False)
        self._gp_switch_completed = state.get("hybrid_gp_switch_completed", False)
        if "hybrid_beam_sub" in state:
            self._beam._restore_checkpoint_state(state["hybrid_beam_sub"])
        if "hybrid_gp_sub" in state:
            self._gp._restore_checkpoint_state(state["hybrid_gp_sub"])
