"""
Hybrid search: beam search for an initial scene budget, then GP Thompson sampling.

All logic lives here so core scenic_builder/search.py algorithms stay unchanged.
"""

from __future__ import annotations

import json
import logging
import os
import pickle
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Set

import numpy as np

from scenic_builder.data_types import EvalRequest, SearchConfig, StepResult
from scenic_builder.knowledge_bank import KnowledgeBank
from scenic_builder.search import BeamSearch, SearchAlgorithm, ThompsonSampling

if TYPE_CHECKING:
    from scenic_builder.unified_scene_system import CompositionEngine, Concept, RuleEngine

logger = logging.getLogger(__name__)

# DEBUG: same file handler as search.py — share the beam debug log so the
# whole beam→GP handoff appears in one place.
import os as _os
_BEAM_DEBUG_LOG = _os.environ.get("BEAM_DEBUG_LOG", "/tmp/beam_debug.log")
try:
    _fh = logging.FileHandler(_BEAM_DEBUG_LOG, mode="a")  # append; search.py truncates
    _fh.setLevel(logging.DEBUG)
    _fh.setFormatter(logging.Formatter(
        "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    ))
    logger.addHandler(_fh)
    logger.setLevel(logging.DEBUG)
except Exception as _e:
    print(f"[hybrid_beam_gp_ts.py] could not attach debug file handler: {_e}")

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
        self._wandb: Optional[Any] = None
        self._attach_wandb()

    def _attach_wandb(self) -> None:
        """Attach existing wandb run, optionally auto-init if configured."""
        try:
            import wandb  # type: ignore
            self._wandb = wandb
            if wandb.run is None and os.getenv("HYBRID_GP_WANDB_AUTO_INIT", "0") == "1":
                project = os.getenv("WANDB_PROJECT", "QuaCerM")
                wandb.init(project=project)
        except Exception:
            self._wandb = None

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

        # --- TELEMETRY BLOCK ---
        params = self._gpr.kernel_.get_params()
        sigma_0 = float(params.get("k1__sigma_0", 0.0))
        noise = float(params.get("k2__noise_level", 0.0))

        preds = self._gpr.predict(X)
        mae = float(np.mean(np.abs(preds - y)))

        available_mask = ~self._is_evaluated
        idxs = np.flatnonzero(available_mask)
        if len(idxs) > 0:
            # Avoid huge predict calls for uncertainty telemetry only.
            unc_sample_n = int(os.getenv("HYBRID_GP_UNC_SAMPLE_SIZE", "2000"))
            if len(idxs) > unc_sample_n:
                rng = np.random.default_rng()
                idxs_unc = rng.choice(idxs, size=unc_sample_n, replace=False)
            else:
                idxs_unc = idxs
            X_pool = self._rows_to_feature_matrix(idxs_unc)
            _, std = self._gpr.predict(X_pool, return_std=True)
            avg_pool_uncertainty = float(np.mean(std))
        else:
            avg_pool_uncertainty = 0.0

        logger.info(
            "GP Update | n_samples: %d | Signal (sigma_0): %.4f | Noise: %.4f | "
            "Train MAE: %.4f | Pool Unc: %.4f",
            len(y),
            sigma_0,
            noise,
            mae,
            avg_pool_uncertainty,
        )

        if self._wandb is not None and getattr(self._wandb, "run", None) is not None:
            self._wandb.log(
                {
                    "gp/n_samples": int(len(y)),
                    "gp/sigma_0": sigma_0,
                    "gp/noise": noise,
                    "gp/train_mae": mae,
                    "gp/pool_uncertainty": avg_pool_uncertainty,
                    "gp/scenes_evaluated": int(self.scenes_evaluated),
                    "gp/iteration": int(self.iteration),
                },
                step=int(self.iteration),
            )

    def export_phase2_artifacts(self, output_dir: Path, top_k: int = 10) -> Optional[Dict[str, Any]]:
        """
        Save final trained GPR model and top-K concept combinations ranked by GP mean.
        Returns metadata dict if export succeeds, otherwise None.
        """
        if self._gpr is None or not self._valid_compositions:
            return None

        output_dir.mkdir(parents=True, exist_ok=True)
        model_path = output_dir / "gp_final_model.pkl"
        with open(model_path, "wb") as f:
            pickle.dump(self._gpr, f)

        idxs = np.arange(len(self._valid_compositions), dtype=np.int64)
        X_pool = self._rows_to_feature_matrix(idxs)
        mu = np.asarray(self._gpr.predict(X_pool, return_cov=False), dtype=np.float64).ravel()

        # Save full pool concept-id mapping separately (can be large).
        pool_map_path = output_dir / "gp_pool_concept_ids.jsonl"
        with open(pool_map_path, "w") as f:
            for i, comp in enumerate(self._valid_compositions):
                concept_ids_full = list(comp.get("applied_base_ids", comp.get("concept_ids", [])))
                rec = {
                    "pool_index": int(i),
                    "composition_key": "|".join(sorted(concept_ids_full)),
                    "concept_ids": concept_ids_full,
                    "composition_size": int(comp.get("size", len(concept_ids_full))),
                }
                f.write(json.dumps(rec) + "\n")

        order = np.argsort(mu)[::-1][:top_k]
        top_rows: List[Dict[str, Any]] = []
        for rank, rel_i in enumerate(order, start=1):
            i = int(rel_i)
            comp = self._valid_compositions[i]
            concept_ids = list(comp.get("applied_base_ids", comp.get("concept_ids", [])))
            composition_key = "|".join(sorted(concept_ids))
            top_rows.append(
                {
                    "rank": rank,
                    "pool_index": i,
                    "predicted_failure_mean": float(mu[i]),
                    "composition_key": composition_key,
                    "composition_size": int(comp.get("size", len(comp.get("applied_base_ids", [])))),
                    "already_evaluated": bool(self._is_evaluated[i]),
                }
            )

        top_path = output_dir / "gp_phase2_top10.json"
        with open(top_path, "w") as f:
            json.dump(top_rows, f, indent=2)

        logger.info("Saved final GP model to %s", model_path)
        logger.info("Saved GP top-%d phase-2 combinations to %s", top_k, top_path)
        logger.info("Saved full GP pool concept-id map to %s", pool_map_path)

        if self._wandb is not None and getattr(self._wandb, "run", None) is not None:
            self._wandb.log(
                {
                    "gp/final_model_path": str(model_path),
                    "gp/top10_path": str(top_path),
                    "gp/pool_concept_ids_path": str(pool_map_path),
                }
            )
            try:
                table = self._wandb.Table(
                    columns=[
                        "rank",
                        "pool_index",
                        "predicted_failure_mean",
                        "composition_key",
                        "composition_size",
                        "already_evaluated",
                    ]
                )
                for row in top_rows:
                    table.add_data(
                        row["rank"],
                        row["pool_index"],
                        row["predicted_failure_mean"],
                        row["composition_key"],
                        row["composition_size"],
                        row["already_evaluated"],
                    )
                self._wandb.log({"gp/top10_table": table})
            except Exception:
                logger.exception("Failed to log GP top-10 table to wandb")

        return {
            "model_path": str(model_path),
            "top10_path": str(top_path),
            "pool_concept_ids_path": str(pool_map_path),
            "top_rows": top_rows,
        }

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
        self._final_artifacts_saved = False
        self._phase_stats: Dict[str, Dict[str, float]] = {
            "beam": {
                "n_valid_proposals": 0.0,
                "sum_mean_failure": 0.0,
                "sum_failures": 0.0,
                "sum_samples": 0.0,
            },
            "gp": {
                "n_valid_proposals": 0.0,
                "sum_mean_failure": 0.0,
                "sum_failures": 0.0,
                "sum_samples": 0.0,
            },
        }

    def propose(
        self,
        concept_catalog: List["Concept"],
        engine: "CompositionEngine",
    ) -> EvalRequest:
        if self.is_done():
            raise StopIteration("Max iterations reached")

        budget = self.config.beam_phase_scenes
        logger.info(
            f"Hybrid.propose: phase={'GP' if self._gp_phase_active else 'beam'} "
            f"scenes_evaluated={self.scenes_evaluated} beam_budget={budget} "
            f"catalog_size={len(concept_catalog)}"
        )
        if not self._gp_phase_active and self.scenes_evaluated < budget:
            try:
                return self._beam.propose(concept_catalog, engine)
            except StopIteration as e:
                # Strict hybrid semantics: do not switch to GP before beam budget is met.
                logger.error(
                    f"Hybrid: beam StopIteration after {self.scenes_evaluated}/{budget} "
                    f"scenes — refusing to switch to GP early. Reason: {e}"
                )
                raise RuntimeError(
                    "Beam phase terminated before beam_phase_scenes budget was reached "
                    f"({self.scenes_evaluated}/{budget}). "
                    "Refusing to switch to GP early."
                ) from e

        if not self._gp_switch_completed:
            logger.info("Hybrid: switching to GP-Thompson phase")
            self._run_gp_switch(concept_catalog, engine)
            self._gp_phase_active = True

        return self._gp.propose(concept_catalog, engine)

    def _update_internal(self, result: StepResult) -> None:
        phase_key = "gp" if self._gp_phase_active else "beam"
        stats = self._phase_stats[phase_key]
        for pr in result.proposal_results:
            if pr.server_error or pr.all_parse_errors:
                continue
            stats["n_valid_proposals"] += 1.0
            stats["sum_mean_failure"] += float(pr.mean_failure)
            stats["sum_failures"] += float(pr.mean_failure) * float(pr.n_samples)
            stats["sum_samples"] += float(pr.n_samples)

        if not self._gp_phase_active:
            self._beam._update_internal(result)
        else:
            self._gp._update_internal(result)

    def _mean_fr_decomposition(self) -> Dict[str, Any]:
        def summarize(d: Dict[str, float]) -> Dict[str, float]:
            n = float(d["n_valid_proposals"])
            sum_mf = float(d["sum_mean_failure"])
            sum_fail = float(d["sum_failures"])
            sum_samp = float(d["sum_samples"])
            return {
                "n_valid_proposals": int(n),
                "mean_fr_unweighted": (sum_mf / n) if n > 0 else 0.0,
                "mean_fr_sample_weighted": (sum_fail / sum_samp) if sum_samp > 0 else 0.0,
                "sum_failures": sum_fail,
                "sum_samples": int(sum_samp),
            }

        beam = summarize(self._phase_stats["beam"])
        gp = summarize(self._phase_stats["gp"])

        total_n = beam["n_valid_proposals"] + gp["n_valid_proposals"]
        total_sum_samples = beam["sum_samples"] + gp["sum_samples"]
        total_sum_failures = beam["sum_failures"] + gp["sum_failures"]
        # Reconstruct unweighted numerator from stored running sums
        total_sum_mean_failure = (
            float(self._phase_stats["beam"]["sum_mean_failure"])
            + float(self._phase_stats["gp"]["sum_mean_failure"])
        )
        overall = {
            "n_valid_proposals": int(total_n),
            "mean_fr_unweighted": (total_sum_mean_failure / total_n) if total_n > 0 else 0.0,
            "mean_fr_sample_weighted": (
                total_sum_failures / total_sum_samples
            ) if total_sum_samples > 0 else 0.0,
            "sum_failures": total_sum_failures,
            "sum_samples": int(total_sum_samples),
        }
        return {"beam_phase": beam, "gp_phase": gp, "overall": overall}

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
            "hybrid_final_artifacts_saved": self._final_artifacts_saved,
            "hybrid_phase_stats": self._phase_stats,
            "hybrid_beam_sub": self._beam._get_checkpoint_state(),
            "hybrid_gp_sub": self._gp._get_checkpoint_state(),
        })
        return base

    def _restore_checkpoint_state(self, state: Dict[str, Any]) -> None:
        super()._restore_checkpoint_state(state)
        self._gp_phase_active = state.get("hybrid_gp_phase_active", False)
        self._gp_switch_completed = state.get("hybrid_gp_switch_completed", False)
        self._final_artifacts_saved = state.get("hybrid_final_artifacts_saved", False)
        self._phase_stats = state.get("hybrid_phase_stats", self._phase_stats)
        if "hybrid_beam_sub" in state:
            self._beam._restore_checkpoint_state(state["hybrid_beam_sub"])
        if "hybrid_gp_sub" in state:
            self._gp._restore_checkpoint_state(state["hybrid_gp_sub"])

    def save_checkpoint(self, checkpoint_dir: Path) -> None:
        """
        Save normal checkpoint and, at end of search, export final GP artifacts.
        """
        super().save_checkpoint(checkpoint_dir)
        if self.is_done() and not self._final_artifacts_saved:
            try:
                out_dir = Path(checkpoint_dir) / "hybrid_gp_phase2_artifacts"
                meta = self._gp.export_phase2_artifacts(out_dir, top_k=10)
                decomp = self._mean_fr_decomposition()
                decomp_path = out_dir / "phase_mean_fr_decomposition.json"
                with open(decomp_path, "w") as f:
                    json.dump(decomp, f, indent=2)
                logger.info("Saved mean_FR decomposition to %s", decomp_path)

                if self._gp._wandb is not None and getattr(self._gp._wandb, "run", None) is not None:
                    self._gp._wandb.log(
                        {
                            "gp/beam_mean_fr_unweighted": decomp["beam_phase"]["mean_fr_unweighted"],
                            "gp/beam_mean_fr_sample_weighted": decomp["beam_phase"]["mean_fr_sample_weighted"],
                            "gp/gp_mean_fr_unweighted": decomp["gp_phase"]["mean_fr_unweighted"],
                            "gp/gp_mean_fr_sample_weighted": decomp["gp_phase"]["mean_fr_sample_weighted"],
                            "gp/overall_mean_fr_unweighted": decomp["overall"]["mean_fr_unweighted"],
                            "gp/overall_mean_fr_sample_weighted": decomp["overall"]["mean_fr_sample_weighted"],
                            "gp/phase_decomposition_path": str(decomp_path),
                        }
                    )
                if meta is not None:
                    self._final_artifacts_saved = True
            except Exception:
                logger.exception("Failed exporting final GP phase-2 artifacts")
