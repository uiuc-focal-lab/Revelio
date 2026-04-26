"""
Search Algorithms for Adversarial Scene Generation.

Uses ADD-only search: concepts are only added to scenes, never removed or modified.
This ensures the state space forms a DAG (no cycles, no redundant evaluation).
Compatibility between concepts is enforced by preconditions and the linter.

Implements the Min-Max Adversarial Protocol:
- Each step evaluates 1+ (scene, question) pairs
- Questions come from rule matching
- The question with highest failure becomes the "anchor" for next step
- This prevents the optimizer from escaping known weaknesses

Termination conditions:
- Max iterations reached
- Max depth reached
- All beam states exhausted (no more concepts can be added)

Search algorithms:
- RandomSearch: Baseline random concept sampling
- BeamSearch: Diverse beam search with MMR selection
"""

from __future__ import annotations

import json
import logging
import pickle
import random
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple, TYPE_CHECKING

import numpy as np

from scenic_builder.data_types import (
    EvalRequest,
    ProposalResult,
    SceneProposal,
    SearchConfig,
    StepResult,
)
from scenic_builder.knowledge_bank import KnowledgeBank

if TYPE_CHECKING:
    from scenic_builder.unified_scene_system import (
        Concept,
        CompositionEngine,
        RuleEngine,
        SceneIR,
    )

# Import for isinstance check (not in TYPE_CHECKING to avoid circular imports)
def _is_modifier_concept(concept: "Concept") -> bool:
    """Check if concept is a ModifierConcept (can be applied multiple times)."""
    # Use duck typing to avoid import issues
    # ModifierConcept has target_slot and _find_target method
    return hasattr(concept, 'target_slot') and hasattr(concept, '_find_target')

logger = logging.getLogger(__name__)

# DEBUG: dedicated file handler so beam-init details always land somewhere
# inspectable, regardless of root logger config. Set BEAM_DEBUG_LOG=/path
# to override; default is /tmp/beam_debug.log which gets truncated per
# process (see "mode='w'"). Remove this block after debugging is done.
import os as _os
_BEAM_DEBUG_LOG = _os.environ.get("BEAM_DEBUG_LOG", "/tmp/beam_debug.log")
try:
    _fh = logging.FileHandler(_BEAM_DEBUG_LOG, mode="w")
    _fh.setLevel(logging.DEBUG)
    _fh.setFormatter(logging.Formatter(
        "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    ))
    logger.addHandler(_fh)
    logger.setLevel(logging.DEBUG)
    logger.propagate = True
    logger.info(f"[search.py] beam debug log → {_BEAM_DEBUG_LOG}")
except Exception as _e:
    print(f"[search.py] could not attach debug file handler: {_e}")


class SearchAlgorithm(ABC):
    """
    Abstract base for all search algorithms.

    Contract:
    - propose() returns EvalRequest with 1+ proposals
    - update() receives StepResult and updates internal state
    - get_candidates() returns top-K for Phase 2 verification
    - Implements Min-Max Protocol: tracks current_anchor_question

    The search algorithm is responsible for:
    - Selecting concepts to apply
    - Checking preconditions (retry if fail)
    - Matching rules to get questions
    - Tracking the anchor question (Min-Max Protocol)
    """

    def __init__(
        self,
        config: SearchConfig,
        rule_engine: "RuleEngine",
        knowledge_bank: KnowledgeBank,
    ):
        self.config = config
        self.rule_engine = rule_engine
        self.knowledge_bank = knowledge_bank

        # State
        self.iteration = 0
        self.scenes_evaluated = 0  # Budget tracking
        self.history: List[StepResult] = []
        self.candidates: List[ProposalResult] = []  # Top-K tracking

        # Min-Max Protocol state
        self.current_anchor_question: Optional[str] = None
        self.current_anchor_answer: Optional[str] = None
        self.current_anchor_rule: Optional[str] = None

        # Random seed - DISABLED for diversity testing
        # if config.seed is not None:
        #     random.seed(config.seed)

    @abstractmethod
    def propose(
        self,
        concept_catalog: List["Concept"],
        engine: "CompositionEngine",
    ) -> EvalRequest:
        """
        Propose scene(s) to evaluate.

        Returns:
            EvalRequest with 1+ SceneProposals.
            - At t=0: typically 1 proposal (no anchor yet)
            - At t>0: 2 proposals (anchor + probe) or more

        The search algo is responsible for:
        - Selecting concepts to apply
        - Checking preconditions (retry if fail)
        - Building scenes via engine
        - Matching rules to get questions
        - Implementing the two-question protocol

        Raises:
            StopIteration: When search is complete
        """
        pass

    def update(self, result: StepResult) -> None:
        """
        Update internal state based on evaluation results.

        Implements Min-Max Protocol:
        - Find best proposal (highest failure)
        - If its question != current anchor, update anchor

        Args:
            result: Evaluation results for all proposals
        """
        # Track history and budget
        self.history.append(result)
        self.iteration += 1

        # Only count valid proposals toward budget (errors give no signal)
        valid_count = sum(
            1 for pr in result.proposal_results
            if not pr.server_error and not pr.all_parse_errors
        )
        self.scenes_evaluated += valid_count

        # Log failure details for debugging
        if result.all_failed:
            error_msgs = [pr.error_message for pr in result.proposal_results if pr.error_message]
            if error_msgs:
                logger.warning(f"All {len(result.proposal_results)} proposals failed (not counted toward budget). Errors: {error_msgs[:3]}")
            else:
                logger.warning(f"All {len(result.proposal_results)} proposals failed (not counted toward budget, no error messages)")

        # Track ALL valid proposals as candidates (not just best)
        # This ensures fair comparison across algorithms (beam evaluates many per iteration)
        for pr in result.proposal_results:
            if not pr.server_error and not pr.all_parse_errors:
                self._track_candidate(pr)

        # Min-Max Protocol: Update anchor based on best proposal
        best = result.best_proposal
        if best is not None:
            best_question = best.proposal.question
            if best_question != self.current_anchor_question:
                logger.info(
                    f"Anchor updated: {self.current_anchor_question} -> {best_question}"
                )
                self.current_anchor_question = best_question
                self.current_anchor_answer = best.proposal.expected_answer
                self.current_anchor_rule = best.proposal.rule_name

        # ALWAYS call algorithm-specific update (don't return early)
        # This ensures beam is properly updated even when all fail
        self._update_internal(result)

    @abstractmethod
    def _update_internal(self, result: StepResult) -> None:
        """Algorithm-specific state update."""
        pass

    def is_done(self) -> bool:
        """Check if search should terminate (budget exhausted)."""
        return self.scenes_evaluated >= self.config.max_scenes

    def get_candidates(self, k: Optional[int] = None) -> List[ProposalResult]:
        """
        Return top-K candidates for Phase 2 verification.

        Called after search completes.
        Returns unique scenes with highest failure rates.
        """
        k = k or self.config.top_k

        # Sort by failure rate descending
        sorted_candidates = sorted(
            self.candidates,
            key=lambda r: r.mean_failure,
            reverse=True,
        )

        # Deduplicate by concept set
        seen = set()
        unique = []
        for c in sorted_candidates:
            key = frozenset(c.proposal.concept_ids)
            if key not in seen:
                seen.add(key)
                unique.append(c)
            if len(unique) >= k:
                break
        return unique

    def _track_candidate(self, result: ProposalResult) -> None:
        """Track result as a potential candidate. Stores ALL results for statistical analysis."""
        self.candidates.append(result)

    # =========================================================================
    # Checkpointing Methods
    # =========================================================================

    def save_checkpoint(self, checkpoint_dir: Path) -> None:
        """Save search state to checkpoint directory.

        Saves:
        - {algo}_state_checkpoint.pkl: Algorithm-specific state for resume
        - Appends to {algo}_candidates.jsonl: All evaluated candidates

        Subclasses should override _get_checkpoint_state() to add algo-specific state.
        """
        checkpoint_dir = Path(checkpoint_dir)
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

        algo_name = self.__class__.__name__.lower().replace("search", "").replace("sampling", "")
        if not algo_name:
            algo_name = "search"

        # Save state checkpoint
        state = self._get_checkpoint_state()
        state_path = checkpoint_dir / f"{algo_name}_state_checkpoint.pkl"
        with open(state_path, "wb") as f:
            pickle.dump(state, f)

        logger.debug(f"Saved checkpoint to {state_path}")

    def load_checkpoint(self, checkpoint_dir: Path) -> bool:
        """Load search state from checkpoint directory.

        Returns True if checkpoint was loaded, False if no checkpoint exists.
        Subclasses should override _restore_checkpoint_state() to restore algo-specific state.
        """
        checkpoint_dir = Path(checkpoint_dir)
        algo_name = self.__class__.__name__.lower().replace("search", "").replace("sampling", "")
        if not algo_name:
            algo_name = "search"

        state_path = checkpoint_dir / f"{algo_name}_state_checkpoint.pkl"
        if not state_path.exists():
            return False

        with open(state_path, "rb") as f:
            state = pickle.load(f)

        self._restore_checkpoint_state(state)
        logger.info(f"Resumed from checkpoint: {state_path} (iteration={self.iteration}, scenes={self.scenes_evaluated})")
        return True

    def append_candidate_jsonl(self, checkpoint_dir: Path, result: ProposalResult) -> None:
        """Append a candidate result to the JSONL file."""
        checkpoint_dir = Path(checkpoint_dir)
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

        algo_name = self.__class__.__name__.lower().replace("search", "").replace("sampling", "")
        if not algo_name:
            algo_name = "search"

        jsonl_path = checkpoint_dir / f"{algo_name}_candidates.jsonl"
        record = self._serialize_candidate(result)

        with open(jsonl_path, "a") as f:
            f.write(json.dumps(record) + "\n")

    def _serialize_candidate(self, result: ProposalResult) -> Dict[str, Any]:
        """Convert ProposalResult to JSON-serializable dict."""
        record = {
            "concept_ids": result.proposal.concept_ids,
            "rule_name": result.proposal.rule_name,
            "question": result.proposal.question,
            "expected_answer": result.proposal.expected_answer,
            "failures": int(result.mean_failure * result.n_samples),
            "samples": result.n_samples,
            "rate": result.mean_failure,
            "variance": result.variance,
            "server_error": result.server_error,
            "all_parse_errors": result.all_parse_errors,
            "timestamp": datetime.now().isoformat(),
            "concept_scores": {
                str(cid): {
                    "pos_correct": int(cs.pos_correct),
                    "pos_total": int(cs.pos_total),
                    "neg_correct": int(cs.neg_correct),
                    "neg_total": int(cs.neg_total),
                    "accuracy": float(cs.accuracy),
                }
                for cid, cs in result.concept_scores.items()
            } if result.concept_scores else {},
        }
        return record

    def _get_checkpoint_state(self) -> Dict[str, Any]:
        """Get state dict for checkpointing. Override in subclasses."""
        return {
            "iteration": self.iteration,
            "scenes_evaluated": self.scenes_evaluated,
            "current_anchor_question": self.current_anchor_question,
            "current_anchor_answer": self.current_anchor_answer,
            "current_anchor_rule": self.current_anchor_rule,
        }

    def _restore_checkpoint_state(self, state: Dict[str, Any]) -> None:
        """Restore state from checkpoint dict. Override in subclasses."""
        self.iteration = state.get("iteration", 0)
        self.scenes_evaluated = state.get("scenes_evaluated", 0)
        self.current_anchor_question = state.get("current_anchor_question")
        self.current_anchor_answer = state.get("current_anchor_answer")
        self.current_anchor_rule = state.get("current_anchor_rule")

    def reload_candidates_from_jsonl(self, checkpoint_dir: Path) -> int:
        """Reload candidates from JSONL file into self.candidates.

        Called after load_checkpoint to restore candidates list.
        Handles deduplication (JSONL may have 1 more entry than checkpoint if crash
        occurred between JSONL write and checkpoint save).
        Returns number of candidates loaded.
        """
        from scenic_builder.data_types import ProposalResult, SceneProposal

        candidates_data = self.load_candidates_jsonl(checkpoint_dir)

        # Track existing candidates by concept_ids + question to avoid duplicates
        existing = set()
        for c in self.candidates:
            key = (frozenset(c.proposal.concept_ids), c.proposal.question)
            existing.add(key)

        loaded = 0
        for c in candidates_data:
            # Check for duplicate
            key = (frozenset(c["concept_ids"]), c.get("question", ""))
            if key in existing:
                continue

            # Create minimal ProposalResult for stats computation
            proposal = SceneProposal(
                scene_ir=None,
                concept_ids=c["concept_ids"],
                concept_map={},
                question=c.get("question", ""),
                expected_answer=c.get("expected_answer", ""),
                expected_answer_option="",
                rule_name=c.get("rule_name", ""),
            )
            result = ProposalResult(
                proposal=proposal,
                mean_failure=c["rate"],
                variance=c.get("variance", 0),
                n_samples=c["samples"],
                server_error=c.get("server_error", False),
                all_parse_errors=c.get("all_parse_errors", False),
            )
            self.candidates.append(result)
            existing.add(key)
            loaded += 1

        return loaded

    def mark_complete(self, checkpoint_dir: Path) -> None:
        """Mark this algorithm as complete by writing a completion file."""
        checkpoint_dir = Path(checkpoint_dir)
        algo_name = self.__class__.__name__.lower().replace("search", "").replace("sampling", "")
        if not algo_name:
            algo_name = "search"

        complete_path = checkpoint_dir / f"{algo_name}_complete.json"
        with open(complete_path, "w") as f:
            json.dump({
                "completed_at": datetime.now().isoformat(),
                "iterations": self.iteration,
                "scenes_evaluated": self.scenes_evaluated,
                "total_candidates": len(self.candidates),
            }, f, indent=2)

    def is_complete(self, checkpoint_dir: Path) -> bool:
        """Check if this algorithm has already completed."""
        checkpoint_dir = Path(checkpoint_dir)
        algo_name = self.__class__.__name__.lower().replace("search", "").replace("sampling", "")
        if not algo_name:
            algo_name = "search"

        complete_path = checkpoint_dir / f"{algo_name}_complete.json"
        return complete_path.exists()

    def load_candidates_jsonl(self, checkpoint_dir: Path) -> List[Dict[str, Any]]:
        """Load previously saved candidates from JSONL file."""
        checkpoint_dir = Path(checkpoint_dir)
        algo_name = self.__class__.__name__.lower().replace("search", "").replace("sampling", "")
        if not algo_name:
            algo_name = "search"

        jsonl_path = checkpoint_dir / f"{algo_name}_candidates.jsonl"
        if not jsonl_path.exists():
            return []

        candidates = []
        with open(jsonl_path, "r") as f:
            for line in f:
                line = line.strip()
                if line:
                    candidates.append(json.loads(line))
        return candidates

    def _build_scene(
        self,
        concepts: List["Concept"],
        engine: "CompositionEngine",
    ) -> Tuple[Optional["SceneIR"], List[str]]:
        """
        Build a scene by applying concepts.

        Handles precondition failures by skipping failed concepts.
        For modifier concepts (can be applied multiple times), generates
        unique instance IDs (e.g., "on_sidewalk_0", "on_sidewalk_1").

        Returns:
            (scene_ir, applied_concept_ids) or (None, []) if all fail
        """
        from scenic_builder.unified_scene_system import SceneIR

        ir = SceneIR()

        # Initialize base entities
        if engine.initializer:
            ir = engine.initializer.initialize_base_ir(ir)

        applied_ids = []
        modifier_counts: Dict[str, int] = {}  # Track modifier instance counts

        for concept in concepts:
            result = engine.apply_concept(concept, ir, run_linter=True)
            if result.success:
                # For modifiers, generate unique instance ID
                if _is_modifier_concept(concept):
                    count = modifier_counts.get(concept.id, 0)
                    instance_id = f"{concept.id}_{count}"
                    modifier_counts[concept.id] = count + 1
                    applied_ids.append(instance_id)
                else:
                    applied_ids.append(concept.id)
            elif result.precondition_failed:
                logger.debug(f"  PRECOND FAIL: {concept.id}")
            else:
                # Linter error - skip this concept
                logger.debug(f"  LINTER FAIL: {concept.id}: {result.lint_errors}")

        if not applied_ids:
            return None, []

        return ir, applied_ids

    def _build_scene_with_reason(
        self,
        concepts: List["Concept"],
        engine: "CompositionEngine",
    ) -> Tuple[Optional["SceneIR"], List[str], str]:
        """
        Build a scene by applying concepts, returning failure reason.

        For modifier concepts (can be applied multiple times), generates
        unique instance IDs (e.g., "on_sidewalk_0", "on_sidewalk_1").

        Returns:
            (scene_ir, applied_concept_ids, fail_reason)
        """
        from scenic_builder.unified_scene_system import SceneIR

        ir = SceneIR()

        # Initialize base entities
        if engine.initializer:
            ir = engine.initializer.initialize_base_ir(ir)

        applied_ids = []
        fail_reasons = []
        modifier_counts: Dict[str, int] = {}  # Track modifier instance counts

        cids_in = [c.id for c in concepts]
        logger.debug(f"  _build_scene: trying concepts={cids_in}")

        for concept in concepts:
            result = engine.apply_concept(concept, ir, run_linter=True)
            if result.success:
                # For modifiers, generate unique instance ID
                if _is_modifier_concept(concept):
                    count = modifier_counts.get(concept.id, 0)
                    instance_id = f"{concept.id}_{count}"
                    modifier_counts[concept.id] = count + 1
                    applied_ids.append(instance_id)
                else:
                    applied_ids.append(concept.id)
                logger.debug(f"    APPLIED {concept.id}")
            elif result.precondition_failed:
                fail_reasons.append(f"precondition failed")
                logger.debug(f"    PRECOND FAIL {concept.id}")
            else:
                # Linter error
                errors = result.lint_errors[:2] if result.lint_errors else ["unknown"]
                fail_reasons.append(f"linter: {errors}")
                logger.debug(f"    LINTER FAIL {concept.id}: {errors}")

        if not applied_ids:
            reason = fail_reasons[0] if fail_reasons else "no concepts applied"
            logger.debug(f"  _build_scene FAILED: {reason}")
            return None, [], reason

        ent_ids = list(ir.entities.keys())
        logger.debug(f"  _build_scene OK: applied={applied_ids}, entities={ent_ids}")
        return ir, applied_ids, ""

    def _match_rule(
        self,
        ir: "SceneIR",
    ) -> Optional[Dict[str, str]]:
        """
        Match rules against scene to get a question.

        No ALL match -> skip (return None). At least one ALL match -> use middle ground:
        pick the rule with highest element-fit score (ANY + best-fit).
        """
        # DEBUG: verbose match tracing — remove after debugging.
        all_matches = self.rule_engine.match(ir)
        ent_summary = [f"{e.id}({e.cls},sp={e.attrs.get('spawn_location','?')})"
                       for e in ir.entities.values()]
        logger.debug(f"  _match_rule: entities={ent_summary}")
        logger.debug(f"  _match_rule: match() returned {len(all_matches)} rule(s): "
                     f"{[m['rule'] for m in all_matches]}")
        match = self.rule_engine.match_with_best_fit(ir)
        if match is None:
            logger.debug(f"  _match_rule: match_with_best_fit returned None")
            return None
        logger.debug(f"  _match_rule: chose rule={match['rule']}")
        return {
            "question": match["question"],
            "answer": match["answer"],
            "answer_option": match["answer_option"],
            "rule_name": match["rule"],
        }

    def _create_proposal(
        self,
        ir: "SceneIR",
        concepts: List["Concept"],
        applied_ids: List[str],
        question: str,
        answer: str,
        answer_option: str,
        rule_name: str,
    ) -> SceneProposal:
        """Create a SceneProposal from components."""
        return SceneProposal(
            scene_ir=ir,
            concept_ids=applied_ids,
            concept_map={c.id: c for c in concepts if c.id in applied_ids},
            question=question,
            expected_answer=answer,
            expected_answer_option=answer_option,
            rule_name=rule_name,
        )


class RandomSearch(SearchAlgorithm):
    """
    Random search: randomly combine concepts each iteration.

    Baseline algorithm for comparison.
    Returns 1 proposal per step (no anchor/probe distinction).

    Uses config.max_depth for composition size to ensure consistency
    with BeamSearch and ThompsonSampling.
    """

    def __init__(
        self,
        config: SearchConfig,
        rule_engine: "RuleEngine",
        knowledge_bank: KnowledgeBank,
    ):
        super().__init__(config, rule_engine, knowledge_bank)
        # Use config.max_depth for consistency with other algorithms
        self.min_concepts = 1
        self.max_concepts = config.max_depth

    def propose(
        self,
        concept_catalog: List["Concept"],
        engine: "CompositionEngine",
    ) -> EvalRequest:
        """Propose a random scene."""
        if self.is_done():
            raise StopIteration("Max iterations reached")

        # Keep trying until we get a valid scene with a matching rule
        max_attempts = 10
        for attempt in range(max_attempts):
            # Random number of concepts
            num_concepts = random.randint(
                self.min_concepts,
                min(self.max_concepts, len(concept_catalog)),
            )

            # Random selection
            selected = random.sample(concept_catalog, num_concepts)

            # Build scene
            ir, applied_ids = self._build_scene(selected, engine)
            if ir is None:
                continue

            # Match rule
            match = self._match_rule(ir)
            if match is None:
                continue

            # Create proposal
            proposal = self._create_proposal(
                ir=ir,
                concepts=selected,
                applied_ids=applied_ids,
                question=match["question"],
                answer=match["answer"],
                answer_option=match["answer_option"],
                rule_name=match["rule_name"],
            )

            return EvalRequest(
                proposals=[proposal],
                n_samples=self.config.n_samples,
            )

        raise StopIteration(f"Could not find valid scene after {max_attempts} attempts")

    def _update_internal(self, result: StepResult) -> None:
        """RandomSearch doesn't learn."""
        pass


class BeamSearch(SearchAlgorithm):
    """
    Diverse Beam Search with MMR (Maximal Marginal Relevance).

    Uses ADD-only search: concepts are only added to scenes, never removed.
    Compatibility between concepts is enforced by preconditions and the linter
    (e.g., weather slots prevent conflicting weather concepts).

    Features:
    - Maintains beam of K diverse scenes (not just top-K by score)
    - MMR selection penalizes candidates similar to already-selected ones
    - Per-state anchor tracking: each state remembers its best question
    - Dual evaluation: tests both parent's anchor and new probe question

    Key Algorithm (per step):
    1. Expansion: For each beam state, try adding new concepts
       - Generate Q_probe from rule matching
       - Check if parent's Q_anchor still applies
       - Create proposals for both questions if applicable
    2. Selection: Use MMR to pick diverse top-K
       - S_MMR(C) = S_raw(C) - λ * max(Jaccard(C, B) for B in Selected)
       - This forces diversity in the final beam

    Output: Portfolio of diverse (scene, question) failure modes.
    """

    def __init__(
        self,
        config: SearchConfig,
        rule_engine: "RuleEngine",
        knowledge_bank: KnowledgeBank,
    ):
        super().__init__(config, rule_engine, knowledge_bank)

        # Beam state
        self.beam: List[BeamState] = []
        self.generation = 0
        self.visited_states: set = set()  # State hashes

        # Track pending proposals for grouping anchor/probe results
        # Maps scene_hash -> {parent_state, proposals: [...], is_anchor: [...]}
        self._pending_scenes: Dict[frozenset, Dict] = {}

    def propose(
        self,
        concept_catalog: List["Concept"],
        engine: "CompositionEngine",
    ) -> EvalRequest:
        """
        Propose scene(s) using diverse beam search.

        At t=0: Initialize with beam_width single-concept scenes
        At t>0: Expand beam with anchor + probe proposals
        """
        if self.is_done():
            raise StopIteration("Max iterations reached")

        logger.info(
            f"BeamSearch.propose() generation={self.generation} "
            f"scenes_evaluated={self.scenes_evaluated} beam_size={len(self.beam)} "
            f"catalog_size={len(concept_catalog)}"
        )

        # Store catalog for action selection
        self._concept_catalog = concept_catalog

        # Rebuild beam states if resuming from checkpoint
        if hasattr(self, '_pending_beam_rebuild') and self._pending_beam_rebuild:
            self._rebuild_beam_states(concept_catalog, engine)

        # First iteration: initialize beam
        if self.generation == 0:
            logger.info(f"BeamSearch: gen=0 → calling _init_beam with {len(concept_catalog)} concepts")
            logger.info(f"BeamSearch: catalog = {[c.id for c in concept_catalog]}")
            return self._init_beam(concept_catalog, engine)

        # Check depth limit
        if self.generation > self.config.max_depth:
            raise StopIteration("Max depth reached")

        # Expand beam
        return self._expand_beam(concept_catalog, engine)

    def _init_beam(
        self,
        concept_catalog: List["Concept"],
        engine: "CompositionEngine",
    ) -> EvalRequest:
        """
        Initialize beam with beam_width single-concept scenes.

        At depth=1, there's no parent anchor, so we only evaluate probe questions.
        After evaluation, we'll set each state's anchor to its probe question.
        """
        self.generation = 1
        self._pending_scenes.clear()

        # Shuffle for exploration
        shuffled = list(concept_catalog)
        random.shuffle(shuffled)

        # Log shuffled order
        shuffled_ids = [c.id for c in shuffled]
        logger.info(f"INIT: Shuffled concept order: {shuffled_ids}")

        proposals = []
        init_states = []

        # Find beam_width valid starting concepts
        for idx, concept in enumerate(shuffled):
            logger.info(f"INIT [{idx+1}/{len(shuffled)}] Trying: {concept.id}")

            ir, applied_ids, fail_reason = self._build_scene_with_reason([concept], engine)
            if ir is None:
                logger.info(f"  SKIP {concept.id}: {fail_reason}")
                continue

            match = self._match_rule(ir)
            if match is None:
                entities = list(ir.entities.keys()) if ir else []
                logger.info(f"  SKIP {concept.id}: no rule match (entities: {entities})")
                continue

            # Check for duplicate state
            state_hash = frozenset(applied_ids)
            if state_hash in self.visited_states:
                logger.info(f"  SKIP {concept.id}: duplicate state {applied_ids}")
                continue

            logger.info(f"  OK {concept.id}: rule={match['rule_name']}, entities={list(ir.entities.keys())}")
            self.visited_states.add(state_hash)

            # Create beam state (anchor will be set after evaluation)
            state = BeamState(
                concepts=[concept],
                applied_ids=applied_ids,
                scene_ir=ir,
                score=0.0,
                anchor_question=match["question"],
                anchor_answer=match["answer"],
                anchor_answer_option=match["answer_option"],
                anchor_rule=match["rule_name"],
            )
            init_states.append(state)

            # Create proposal
            proposal = self._create_proposal(
                ir=ir,
                concepts=[concept],
                applied_ids=applied_ids,
                question=match["question"],
                answer=match["answer"],
                answer_option=match["answer_option"],
                rule_name=match["rule_name"],
            )
            proposals.append(proposal)

            # Track for result processing
            self._pending_scenes[state_hash] = {
                "parent_state": None,  # No parent at init
                "proposals": [proposal],
                "is_anchor": [False],  # All probes at init
                "concepts": [concept],
                "applied_ids": applied_ids,
                "scene_ir": ir,
            }

            logger.debug(f"INIT OK {concept.id}: rule={match['rule_name']}")

            # Stop when we have beam_width * multiplier starting points
            init_target = self.config.beam_width * self.config.init_beam_multiplier
            if len(proposals) >= init_target:
                logger.info(f"INIT: Found {len(proposals)} valid concepts, stopping (target={init_target})")
                break

        if not proposals:
            raise StopIteration("No valid initial concept found")

        self.beam = init_states
        logger.info(
            f"Initialized beam with {len(proposals)} starting scenes "
            f"(will MMR select {self.config.beam_width} after eval)"
        )

        # Limit to remaining budget
        remaining_budget = self.config.max_scenes - self.scenes_evaluated
        if len(proposals) > remaining_budget:
            logger.info(f"Limiting init proposals from {len(proposals)} to {remaining_budget} (budget)")
            proposals = proposals[:remaining_budget]

        # Log each proposal
        self._log_proposals(proposals, "INIT")

        return EvalRequest(
            proposals=proposals,
            n_samples=self.config.n_samples,
        )

    def _inject_missing_chain_seeds(
        self,
        concept_catalog: List["Concept"],
        engine: "CompositionEngine",
    ) -> List[SceneProposal]:
        """
        Inject one depth-2 seed per rule chain not represented in the current beam.

        Called once at generation 2 (first expansion). Chains requiring two concepts
        to activate (fire, electrical, hot, glass, multi) cannot produce valid
        single-concept seeds, so they are never seeded by init. This injects one
        representative pair per missing chain alongside the normal gen-2 expansion
        proposals, giving MMR the chance to select them based on actual failure rates.

        Depth-1 adversarial building is preserved: init still runs singles-only and
        MMR picks the best depth-1 states. Injected seeds start at depth 2 and can
        expand up to max_depth (3 more additions), matching the same ceiling as
        depth-1 seeds that survived to gen 2.
        """
        beam_chains = {
            state.anchor_rule.split("_")[0]
            for state in self.beam
            if state.anchor_rule
        }

        # Build pairs grouped by chain (CPU-only, ~528 IR builds)
        pairs_by_chain: Dict[str, List] = {}
        c_list = list(concept_catalog)
        for i, c1 in enumerate(c_list):
            for c2 in c_list[i + 1:]:
                ir, applied_ids, _ = self._build_scene_with_reason([c1, c2], engine)
                if ir is None:
                    continue
                match = self._match_rule(ir)
                if match is None:
                    continue
                chain = match["rule_name"].split("_")[0]
                pairs_by_chain.setdefault(chain, []).append(([c1, c2], ir, applied_ids, match))

        missing_chains = sorted(set(pairs_by_chain.keys()) - beam_chains)
        if not missing_chains:
            logger.info("INJECT: all chains already represented, skipping injection")
            return []

        logger.info(f"INJECT: beam chains={sorted(beam_chains)}, injecting for missing={missing_chains}")

        injected = []
        for chain in missing_chains:
            candidates = pairs_by_chain[chain]
            random.shuffle(candidates)
            for pair, ir, applied_ids, match in candidates:
                state_hash = frozenset(applied_ids)
                if state_hash in self.visited_states:
                    continue
                self.visited_states.add(state_hash)
                proposal = self._create_proposal(
                    ir=ir,
                    concepts=pair,
                    applied_ids=applied_ids,
                    question=match["question"],
                    answer=match["answer"],
                    answer_option=match["answer_option"],
                    rule_name=match["rule_name"],
                )
                self._pending_scenes[state_hash] = {
                    "parent_state": None,
                    "proposals": [proposal],
                    "is_anchor": [False],
                    "concepts": pair,
                    "applied_ids": applied_ids,
                    "scene_ir": ir,
                }
                injected.append(proposal)
                logger.info(
                    f"  INJECT {chain}: concepts={applied_ids} rule={match['rule_name']}"
                )
                break

        return injected

    def _expand_beam(
        self,
        concept_catalog: List["Concept"],
        engine: "CompositionEngine",
    ) -> EvalRequest:
        """
        Expand ALL beam states with anchor + probe proposals.

        For each beam state, we:
        1. Skip if already exhausted
        2. Try adding each unused concept
        3. Get Q_probe from rule matching on the new scene
        4. Check if parent's Q_anchor still applies (same rule matches)
        5. Create proposals for both questions if applicable
        6. Mark state as exhausted if no valid expansions found

        At generation 2 (first expansion), also injects one depth-2 seed per rule
        chain not yet represented in the beam, so all hazard chains get explored.
        """
        if not self.beam:
            raise StopIteration("Beam is empty - no states to expand")

        self._pending_scenes.clear()
        proposals = []

        # Track exhaustion
        active_states = 0
        newly_exhausted = 0

        # Expand ALL states in beam
        for state in self.beam:
            if state.exhausted:
                continue  # Skip already exhausted states

            active_states += 1
            state_proposals, is_exhausted = self._generate_proposals_for_state(
                state,
                concept_catalog,
                engine,
            )

            if is_exhausted:
                state.exhausted = True
                newly_exhausted += 1

            proposals.extend(state_proposals)

        # Check if all states are exhausted
        all_exhausted = all(s.exhausted for s in self.beam)
        if all_exhausted:
            raise StopIteration(
                f"All {len(self.beam)} beam states exhausted - no more concepts can be added"
            )

        if not proposals:
            raise StopIteration(
                f"Could not generate any proposals from {active_states} active beam states"
            )

        # At first expansion: inject depth-2 seeds for chains absent from the beam
        if self.generation == 2:
            injected = self._inject_missing_chain_seeds(concept_catalog, engine)
            if injected:
                proposals.extend(injected)
                logger.info(f"INJECT: {len(injected)} missing-chain seeds added to gen-2 proposals")

        # Count unique scenes
        unique_scenes = len(self._pending_scenes)
        logger.info(
            f"Expanding {len(self.beam)} beam states ({active_states} active, {newly_exhausted} newly exhausted) → "
            f"{unique_scenes} unique scenes, {len(proposals)} proposals"
        )

        # Limit to remaining budget
        remaining_budget = self.config.max_scenes - self.scenes_evaluated
        if len(proposals) > remaining_budget:
            logger.info(f"Limiting proposals from {len(proposals)} to {remaining_budget} (budget)")
            proposals = proposals[:remaining_budget]

        # Log each proposal
        self._log_proposals(proposals, f"GEN{self.generation}")

        return EvalRequest(
            proposals=proposals,
            n_samples=self.config.n_samples,
        )

    def _generate_proposals_for_state(
        self,
        state: BeamState,
        concept_catalog: List["Concept"],
        engine: "CompositionEngine",
    ) -> Tuple[List[SceneProposal], bool]:
        """
        Generate proposals by adding concepts to a beam state.

        Uses ADD-only search: concepts are only added, never removed or modified.
        Compatibility is enforced by preconditions and the linter.

        For each valid child scene:
        - Always create Q_probe proposal (from rule matching)
        - If parent's anchor rule still matches, also create Q_anchor proposal

        Modifier concepts (e.g., OnSidewalk, Far) can be applied multiple times
        to different entities. Their preconditions check slot availability.

        Returns:
            (proposals, is_exhausted):
            - proposals: list of valid SceneProposals
            - is_exhausted: True if ALL remaining concepts were tried and none worked
        """
        proposals = []

        # Build candidate list:
        # - Entity concepts: only if not already in applied_ids
        # - Modifier concepts: always candidates (preconditions will filter)
        current_ids = set(state.applied_ids)
        candidates = []
        for c in concept_catalog:
            if _is_modifier_concept(c):
                # Modifiers can be applied multiple times (to different entities)
                candidates.append(c)
            elif c.id not in current_ids:
                # Entity concepts: only add if not already in scene
                candidates.append(c)

        if not candidates:
            # No concepts left to try - state is exhausted
            logger.debug(f"State {state.applied_ids} exhausted: no candidates remaining")
            return [], True

        random.shuffle(candidates)

        probes_found = 0
        candidates_tried = 0

        for concept in candidates:
            candidates_tried += 1
            new_concepts = state.concepts + [concept]
            new_proposals = self._generate_proposal_from_concepts(
                new_concepts, state, engine, f"ADD:{concept.id}"
            )
            if new_proposals:
                proposals.extend(new_proposals)
                probes_found += 1
                if probes_found >= self.config.probes_per_state:
                    break

        # State is exhausted if we tried ALL candidates and found nothing
        is_exhausted = (probes_found == 0) and (candidates_tried == len(candidates))

        if is_exhausted:
            logger.debug(
                f"State {state.applied_ids} exhausted: tried {candidates_tried} candidates, none valid"
            )

        return proposals, is_exhausted

    def _anchor_still_applies(self, ir: "SceneIR", anchor_rule: str) -> bool:
        """Check if the anchor rule still matches the new scene."""
        matches = self.rule_engine.match(ir)
        for m in matches:
            if m.get("rule") == anchor_rule:
                return True
        return False

    def _log_proposals(self, proposals: List[SceneProposal], phase: str) -> None:
        """Log each proposal for visibility."""
        for i, p in enumerate(proposals):
            concepts_str = ", ".join(p.concept_ids)
            # Truncate question for readability
            q_short = p.question[:60] + "..." if len(p.question) > 60 else p.question
            logger.info(f"  [{phase}:{i+1}] concepts=[{concepts_str}] rule={p.rule_name} q={q_short}")

    def _update_internal(self, result: StepResult) -> None:
        """
        Update beam using MMR selection for diversity.

        Steps:
        1. Group results by scene (same concept_ids)
        2. For each scene: S_raw = max(failures across anchor + probe)
        3. Determine which question gave max failure (becomes new anchor)
        4. Use MMR to select top-K diverse scenes for new beam
        """
        # Build result lookup: concept_ids -> list of ProposalResults
        result_lookup: Dict[frozenset, List[ProposalResult]] = {}
        for pr in result.proposal_results:
            key = frozenset(pr.proposal.concept_ids)
            if key not in result_lookup:
                result_lookup[key] = []
            result_lookup[key].append(pr)

        # Create candidate states with S_raw scores
        candidate_states: List[BeamState] = []

        for scene_hash, scene_info in self._pending_scenes.items():
            results_for_scene = result_lookup.get(scene_hash, [])

            if not results_for_scene:
                continue

            # Filter out failed results
            valid_results = [
                pr for pr in results_for_scene
                if not pr.server_error and not pr.all_parse_errors
            ]

            if not valid_results:
                continue

            # S_raw = max failure across all questions for this scene
            best_result = max(valid_results, key=lambda pr: pr.mean_failure)
            s_raw = best_result.mean_failure

            # The question that achieved max failure becomes the anchor
            best_proposal = best_result.proposal

            state = BeamState(
                concepts=scene_info["concepts"],
                applied_ids=scene_info["applied_ids"],
                scene_ir=scene_info["scene_ir"],
                score=s_raw,
                anchor_question=best_proposal.question,
                anchor_answer=best_proposal.expected_answer,
                anchor_answer_option=best_proposal.expected_answer_option,
                anchor_rule=best_proposal.rule_name,
            )
            candidate_states.append(state)

        if not candidate_states:
            # Infra/transient failures can yield a full failed batch even when the
            # current beam frontier is still valid. Preserve frontier so checkpoint
            # resume can retry instead of permanently collapsing to empty beam.
            logger.warning(
                f"Generation {self.generation}: all proposals failed; "
                "preserving existing beam frontier for retry."
            )
            return

        # MMR Selection: pick diverse top-K
        selected = self._mmr_select(
            candidate_states,
            k=self.config.beam_width,
            lambda_=self.config.diversity_lambda,
        )

        self.beam = selected

        logger.info(
            f"Generation {self.generation} → {self.generation + 1}: "
            f"{len(candidate_states)} candidates → MMR selected {len(self.beam)}, "
            f"best_score={self.beam[0].score:.3f}"
        )

        # Log diversity info
        if len(self.beam) > 1:
            avg_jaccard = self._compute_avg_pairwise_jaccard(self.beam)
            logger.info(f"  Beam diversity: avg_jaccard={avg_jaccard:.3f} (lower=more diverse)")

        self.generation += 1

    def _mmr_select(
        self,
        candidates: List[BeamState],
        k: int,
        lambda_: float,
    ) -> List[BeamState]:
        """
        Maximal Marginal Relevance selection.

        Greedily selects candidates that maximize:
        S_MMR(C) = S_raw(C) - λ * max(Jaccard(C, B) for B in Selected)

        This balances exploitation (high S_raw) with exploration (low similarity).
        """
        if not candidates:
            return []

        if len(candidates) <= k:
            return sorted(candidates, key=lambda s: s.score, reverse=True)

        selected: List[BeamState] = []
        remaining = list(candidates)

        for _ in range(k):
            if not remaining:
                break

            best_idx = -1
            best_mmr = float("-inf")

            for i, candidate in enumerate(remaining):
                # Compute MMR score
                if not selected:
                    # First selection: just use raw score
                    penalty = 0.0
                else:
                    # Penalty = λ * max similarity to any selected
                    max_sim = max(
                        self._jaccard(candidate, s) for s in selected
                    )
                    penalty = lambda_ * max_sim

                mmr_score = candidate.score - penalty

                if mmr_score > best_mmr:
                    best_mmr = mmr_score
                    best_idx = i

            # Select best
            selected.append(remaining.pop(best_idx))

        return selected

    def _jaccard(self, a: BeamState, b: BeamState) -> float:
        """Compute Jaccard similarity between two states' concept sets."""
        set_a = set(a.applied_ids)
        set_b = set(b.applied_ids)

        intersection = len(set_a & set_b)
        union = len(set_a | set_b)

        if union == 0:
            return 0.0
        return intersection / union

    def _compute_avg_pairwise_jaccard(self, states: List[BeamState]) -> float:
        """Compute average pairwise Jaccard for diversity logging."""
        if len(states) < 2:
            return 0.0

        total = 0.0
        count = 0
        for i, a in enumerate(states):
            for b in states[i + 1:]:
                total += self._jaccard(a, b)
                count += 1

        return total / count if count > 0 else 0.0

    def _generate_proposal_from_concepts(
        self,
        new_concepts: List["Concept"],
        parent_state: BeamState,
        engine: "CompositionEngine",
        action_desc: str,
    ) -> List[SceneProposal]:
        """
        Generate proposals from a list of concepts.

        Builds the scene, matches rules, creates probe proposal,
        and optionally anchor proposal if parent's anchor still applies.

        Returns:
            List of proposals (0-2): empty if failed, 1 probe, or 1 probe + 1 anchor
        """
        # Build scene
        ir, applied_ids = self._build_scene(new_concepts, engine)
        if ir is None:
            logger.debug(f"  {action_desc}: build failed")
            return []

        # Check if already visited
        state_hash = frozenset(applied_ids)
        if state_hash in self.visited_states:
            logger.debug(f"  {action_desc}: already visited")
            return []

        # Match rule for probe question
        match = self._match_rule(ir)
        if match is None:
            logger.debug(f"  {action_desc}: no rule match (entities: {list(ir.entities.keys())})")
            return []

        # Mark as visited
        self.visited_states.add(state_hash)

        proposals = []
        scene_info = {
            "parent_state": parent_state,
            "proposals": [],
            "is_anchor": [],
            "concepts": new_concepts,
            "applied_ids": applied_ids,
            "scene_ir": ir,
        }

        # Create probe proposal
        probe_proposal = self._create_proposal(
            ir=ir,
            concepts=new_concepts,
            applied_ids=applied_ids,
            question=match["question"],
            answer=match["answer"],
            answer_option=match["answer_option"],
            rule_name=match["rule_name"],
        )
        proposals.append(probe_proposal)
        scene_info["proposals"].append(probe_proposal)
        scene_info["is_anchor"].append(False)

        logger.debug(f"  {action_desc} OK: probe rule={match['rule_name']}")

        # ANCHOR EVALUATION DISABLED (2026-04-25):
        #   Parent's anchor rule is stale whenever a higher-priority rule fires on the
        #   child scene (e.g., parent=Red Light expected=B; child adds near collidable →
        #   correct answer is now A, but anchor still asks B). Scoring against the stale
        #   anchor penalises the VLM for correctly upgrading its response. Worst offender
        #   is Default Continue (priority 999 catch-all), which always "still applies"
        #   and always inverts the adversarial signal. Net: anchor eval is either wrong
        #   or redundant with probe. Commented out; probe SFR is the meaningful signal.
        # ThompsonSampling does not use anchor and is unaffected by this change.
        # if parent_state.anchor_rule and self._anchor_still_applies(ir, parent_state.anchor_rule):
        #     anchor_is_duplicate = (
        #         parent_state.anchor_question == match["question"] and
        #         parent_state.anchor_answer == match["answer"]
        #     )
        #     if anchor_is_duplicate:
        #         logger.debug(f"    Skipping duplicate anchor (same question+answer as probe)")
        #     else:
        #         anchor_proposal = self._create_proposal(
        #             ir=ir,
        #             concepts=new_concepts,
        #             applied_ids=applied_ids,
        #             question=parent_state.anchor_question,
        #             answer=parent_state.anchor_answer,
        #             answer_option=parent_state.anchor_answer_option,
        #             rule_name=parent_state.anchor_rule,
        #         )
        #         proposals.append(anchor_proposal)
        #         scene_info["proposals"].append(anchor_proposal)
        #         scene_info["is_anchor"].append(True)
        #         logger.debug(f"    + anchor rule={parent_state.anchor_rule} still applies")

        # Track for result processing
        self._pending_scenes[state_hash] = scene_info

        return proposals

    # =========================================================================
    # BeamSearch Checkpointing
    # =========================================================================

    def _get_checkpoint_state(self) -> Dict[str, Any]:
        """Get BeamSearch-specific state for checkpointing."""
        base_state = super()._get_checkpoint_state()

        # Serialize beam states (without SceneIR and Concept objects)
        beam_states = []
        for state in self.beam:
            beam_states.append({
                "applied_ids": state.applied_ids,
                "score": state.score,
                "anchor_question": state.anchor_question,
                "anchor_answer": state.anchor_answer,
                "anchor_answer_option": state.anchor_answer_option,
                "anchor_rule": state.anchor_rule,
                "exhausted": state.exhausted,
            })

        base_state.update({
            "generation": self.generation,
            "beam_states": beam_states,
            "visited_states": [list(s) for s in self.visited_states],
        })
        return base_state

    def _restore_checkpoint_state(self, state: Dict[str, Any]) -> None:
        """Restore BeamSearch-specific state from checkpoint."""
        super()._restore_checkpoint_state(state)

        self.generation = state.get("generation", 0)
        self.visited_states = {frozenset(s) for s in state.get("visited_states", [])}

        # Note: beam states are partially restored - concepts and scene_ir
        # will be rebuilt in _rebuild_beam_states() when propose() is called.
        self.beam = []
        self._pending_beam_rebuild = []  # Store for rebuild
        for bs in state.get("beam_states", []):
            self._pending_beam_rebuild.append(bs)
            self.beam.append(BeamState(
                concepts=[],  # Will be rebuilt
                applied_ids=bs["applied_ids"],
                scene_ir=None,  # Will be rebuilt
                score=bs["score"],
                anchor_question=bs["anchor_question"],
                anchor_answer=bs["anchor_answer"],
                anchor_answer_option=bs["anchor_answer_option"],
                anchor_rule=bs["anchor_rule"],
                exhausted=bs["exhausted"],
            ))

        logger.info(f"Restored BeamSearch: generation={self.generation}, beam_size={len(self.beam)}")

    def _rebuild_beam_states(
        self,
        concept_catalog: List["Concept"],
        engine: "CompositionEngine",
    ) -> None:
        """Rebuild beam state concepts and scene_ir from applied_ids after checkpoint restore."""
        if not hasattr(self, '_pending_beam_rebuild') or not self._pending_beam_rebuild:
            return

        concept_by_id = {c.id: c for c in concept_catalog}

        for i, state in enumerate(self.beam):
            if state.concepts:  # Already rebuilt
                continue

            # Get base concept IDs (strip instance suffixes like "on_sidewalk_0")
            base_ids = []
            for aid in state.applied_ids:
                # Check if it's an instance ID (e.g., "on_sidewalk_0")
                parts = aid.rsplit("_", 1)
                if len(parts) == 2 and parts[1].isdigit():
                    base_id = parts[0]
                else:
                    base_id = aid

                if base_id in concept_by_id:
                    base_ids.append(base_id)

            # Rebuild concepts list
            concepts = [concept_by_id[cid] for cid in base_ids if cid in concept_by_id]
            state.concepts = concepts

            # Rebuild scene_ir
            if concepts:
                ir, _ = self._build_scene(concepts, engine)
                state.scene_ir = ir

        self._pending_beam_rebuild = []
        logger.info(f"Rebuilt {len(self.beam)} beam states from checkpoint")


@dataclass
class BeamState:
    """
    State of a beam member in Diverse Beam Search.

    Each state tracks its own anchor question - the question that achieved
    the highest failure rate for this scene. When extending, we check if
    the anchor still applies to child scenes.
    """

    concepts: List["Concept"]
    applied_ids: List[str]
    scene_ir: "SceneIR"
    score: float = 0.0  # S_raw: best failure rate for this scene

    # Per-state anchor (the question that achieved this score)
    anchor_question: str = ""
    anchor_answer: str = ""
    anchor_answer_option: str = ""
    anchor_rule: str = ""

    # ADD-only search: track when state has no more valid expansions
    exhausted: bool = False

    @property
    def state_hash(self) -> frozenset:
        """Hash for deduplication."""
        return frozenset(self.applied_ids)


class ThompsonSampling(SearchAlgorithm):
    """
    Thompson Sampling for concept-level adversarial search.

    Maintains Bayesian posterior over concept risk weights:
    - Single concept weights: w_i (how dangerous is concept i alone?)
    - Pairwise interaction weights: w_ij (synergistic failure?)

    Uses linear model: E[Fail|S] ≈ Σ w_i + Σ w_ij for concepts in S

    Algorithm (per iteration):
    1. Sample θ ~ N(μ, Σ)           # Sample from posterior
    2. Score ALL valid compositions: score(S) = φ(S)^T θ
    3. Pick S* = argmax over non-evaluated compositions
    4. Evaluate composition, observe failure y
    5. Update posterior via Recursive Least Squares

    On first call, enumerates all C(n, 1..max_depth) concept combinations,
    filters to those that build successfully and match a rule, and precomputes
    feature indices for vectorized scoring. This is exact Thompson sampling
    (no greedy approximation).
    """

    def __init__(
        self,
        config: SearchConfig,
        rule_engine: "RuleEngine",
        knowledge_bank: KnowledgeBank,
        prior_mean: float = 0.5,        # Prior belief: 50% failure
        prior_variance: float = 1.0,    # Uncertainty in prior
        noise_variance: float = 0.25,   # Observation noise
        include_pairwise: bool = False,  # Disabled: 465 params needs ~2K+ obs, 30 params feasible at budget=200
    ):
        super().__init__(config, rule_engine, knowledge_bank)

        # Will be initialized when we see concept catalog
        self.n_concepts = 0
        self.n_features = 0  # n + n*(n-1)/2 if pairwise
        self.concept_to_idx: Dict[str, int] = {}
        self.idx_to_concept: Dict[int, str] = {}

        # Posterior parameters (initialized in first propose())
        self.mu: Optional[np.ndarray] = None      # Mean vector
        self.Sigma: Optional[np.ndarray] = None   # Covariance matrix

        # Hyperparameters
        self.prior_mean = prior_mean
        self.prior_variance = prior_variance
        self.noise_variance = noise_variance
        # Cap at 3: beam finds all top hits at size 2-3, and 4,525 compositions
        # (vs 174K at size 5) gives Thompson enough coverage at budget=200
        self.min_size = 1
        self.max_size = min(config.max_depth, 3)
        self.include_pairwise = include_pairwise

        # Exploit mode: use posterior mean instead of sampling (for frozen policy eval)
        self.exploit_mode = False

        # Track evaluated compositions
        self.evaluated: Set[frozenset] = set()

        # Precomputed valid compositions (initialized on first propose)
        self._compositions_ready = False

        # Pending proposal for posterior update
        self._pending_proposal: Optional[Dict] = None
        self._concept_catalog: List["Concept"] = []
        self._concept_by_id: Dict[str, "Concept"] = {}

    def _initialize_posterior(self, concept_catalog: List["Concept"]) -> None:
        """Initialize posterior when we first see the concept catalog."""
        self.n_concepts = len(concept_catalog)

        # Build concept index
        for i, c in enumerate(concept_catalog):
            self.concept_to_idx[c.id] = i
            self.idx_to_concept[i] = c.id

        # Feature dimension: single concepts + pairwise (optional)
        if self.include_pairwise:
            self.n_features = self.n_concepts + (self.n_concepts * (self.n_concepts - 1)) // 2
        else:
            self.n_features = self.n_concepts

        # Initialize prior: μ = prior_mean, Σ = prior_variance * I
        self.mu = np.full(self.n_features, self.prior_mean)
        self.Sigma = np.eye(self.n_features) * self.prior_variance

        logger.info(
            f"Thompson Sampling initialized: {self.n_concepts} concepts, "
            f"{self.n_features} features (pairwise={self.include_pairwise})"
        )

    def _make_feature_vector(self, concept_ids: List[str]) -> np.ndarray:
        """
        Create binary feature vector for a composition.

        x[i] = 1 if concept i is in composition
        x[n + pair_idx(i,j)] = 1 if both concepts i,j are in composition
        """
        x = np.zeros(self.n_features)

        # Single concept features
        indices = [self.concept_to_idx[cid] for cid in concept_ids if cid in self.concept_to_idx]
        for idx in indices:
            x[idx] = 1.0

        # Pairwise features (if enabled)
        if self.include_pairwise and len(indices) >= 2:
            pair_offset = self.n_concepts
            for i, idx_i in enumerate(indices):
                for idx_j in indices[i + 1:]:
                    # Canonical ordering
                    a, b = min(idx_i, idx_j), max(idx_i, idx_j)
                    pair_idx = pair_offset + self._pair_to_index(a, b)
                    x[pair_idx] = 1.0

        return x

    def _pair_to_index(self, i: int, j: int) -> int:
        """Convert concept pair (i,j) to index in pairwise feature block."""
        # i < j always (canonical ordering)
        # Triangular indexing: sum of (n-1) + (n-2) + ... + (n-i) + (j-i-1)
        return i * self.n_concepts - (i * (i + 1)) // 2 + j - i - 1

    def _precompute_compositions(
        self,
        concept_catalog: List["Concept"],
        engine: "CompositionEngine",
    ) -> None:
        """
        Enumerate all valid compositions and precompute scoring structures.

        For each combination of 1..max_size concepts:
        - Apply in canonical order (non-modifiers first, modifiers last)
        - Check if build succeeds and a rule matches
        - Store valid compositions with precomputed feature indices

        This enables exact Thompson sampling: argmax over ALL valid
        compositions instead of the greedy approximation.
        """
        from itertools import combinations
        from scenic_builder.unified_scene_system import SceneIR

        # Canonical ordering: non-modifiers before modifiers
        # (modifiers like Near, Far, OnLane need entities to exist first)
        modifier_ids = {c.id for c in concept_catalog if _is_modifier_concept(c)}
        canonical_order = {}
        for c in concept_catalog:
            canonical_order[c.id] = (1 if c.id in modifier_ids else 0, c.id)

        all_ids = [c.id for c in concept_catalog]

        valid: Dict[frozenset, Dict] = {}  # key -> composition info
        total = 0
        skipped_build = 0
        skipped_rule = 0

        for k in range(self.min_size, self.max_size + 1):
            k_total = 0
            k_valid = 0
            for combo in combinations(all_ids, k):
                total += 1
                k_total += 1

                # Sort by canonical order
                sorted_ids = sorted(combo, key=lambda cid: canonical_order[cid])

                # Build scene
                ir = SceneIR()
                if engine.initializer:
                    ir = engine.initializer.initialize_base_ir(ir)

                applied_base_ids = []
                for cid in sorted_ids:
                    concept = self._concept_by_id[cid]
                    result = engine.apply_concept(concept, ir, run_linter=True)
                    if result.success:
                        applied_base_ids.append(cid)

                if not applied_base_ids:
                    skipped_build += 1
                    continue

                # Check rule match
                match = self._match_rule(ir)
                if match is None:
                    skipped_rule += 1
                    continue

                # Deduplicate by effective composition
                key = frozenset(applied_base_ids)
                if key in valid:
                    continue

                # Compute feature indices for fast scoring
                indices = [self.concept_to_idx[cid] for cid in applied_base_ids]
                feat_indices = list(indices)  # single features

                if self.include_pairwise and len(indices) >= 2:
                    pair_offset = self.n_concepts
                    for i_pos, idx_i in enumerate(indices):
                        for idx_j in indices[i_pos + 1:]:
                            a, b = min(idx_i, idx_j), max(idx_i, idx_j)
                            feat_indices.append(pair_offset + self._pair_to_index(a, b))

                valid[key] = {
                    "key": key,
                    "concept_ids": sorted_ids,
                    "applied_base_ids": applied_base_ids,
                    "rule_match": match,
                    "feat_indices": feat_indices,
                }
                k_valid += 1

            logger.info(f"  k={k}: {k_total} combinations, {k_valid} valid")

        # Build vectorized scoring structures
        n_valid = len(valid)
        max_nnz = max(len(v["feat_indices"]) for v in valid.values()) if valid else 1

        self._valid_compositions = list(valid.values())
        self._feat_padded = np.zeros((n_valid, max_nnz), dtype=np.int32)
        self._feat_mask = np.zeros((n_valid, max_nnz), dtype=np.float64)
        self._is_evaluated = np.zeros(n_valid, dtype=bool)

        # Track composition sizes for stratified size sampling
        self._comp_sizes = np.zeros(n_valid, dtype=np.int32)

        for i, v in enumerate(self._valid_compositions):
            fi = v["feat_indices"]
            self._feat_padded[i, :len(fi)] = fi
            self._feat_mask[i, :len(fi)] = 1.0
            self._comp_sizes[i] = len(v["applied_base_ids"])
            if v["key"] in self.evaluated:
                self._is_evaluated[i] = True

        self._compositions_ready = True

        logger.info(
            f"Thompson precomputation complete: {total} enumerated, "
            f"{n_valid} valid ({skipped_build} build failures, "
            f"{skipped_rule} no rule match), "
            f"{int(self._is_evaluated.sum())} already evaluated"
        )

    def propose(
        self,
        concept_catalog: List["Concept"],
        engine: "CompositionEngine",
    ) -> EvalRequest:
        """
        Propose a composition using exact Thompson Sampling.

        1. Sample weights θ ~ N(μ, Σ) from posterior
        2. Score ALL valid compositions: score(S) = φ(S)^T θ
        3. Pick S* = argmax over non-evaluated compositions
        4. Build scene and return proposal

        The precomputed composition set is enumerated once on first call.
        This is exact Thompson (no greedy approximation).
        """
        if self.is_done():
            raise StopIteration("Max iterations reached")

        # Always update concept references (needed after checkpoint restore)
        self._concept_catalog = concept_catalog
        self._concept_by_id = {c.id: c for c in concept_catalog}

        # Initialize posterior on first call (skip if restored from checkpoint)
        if self.mu is None:
            self._initialize_posterior(concept_catalog)

        # Precompute all valid compositions on first call
        if not self._compositions_ready:
            self._precompute_compositions(concept_catalog, engine)

        # Check if any compositions remain
        n_remaining = int((~self._is_evaluated).sum())
        if n_remaining == 0:
            raise StopIteration("All valid compositions have been evaluated")

        # Sample composition size first (uniform, like RandomSearch)
        # Only consider sizes that have unevaluated compositions remaining
        available_mask = ~self._is_evaluated
        available_sizes = np.unique(self._comp_sizes[available_mask])
        if len(available_sizes) == 0:
            raise StopIteration("No available sizes with unevaluated compositions")
        target_size = int(np.random.choice(available_sizes))

        # Mask to only compositions of the chosen size
        size_mask = self._comp_sizes == target_size

        # Sample from posterior (or use mean in exploit mode)
        if self.exploit_mode:
            theta = self.mu
        else:
            theta = np.random.multivariate_normal(self.mu, self.Sigma)

        # Score all compositions (vectorized), mask out wrong sizes and evaluated
        scores = (theta[self._feat_padded] * self._feat_mask).sum(axis=1)
        scores[self._is_evaluated] = -np.inf
        scores[~size_mask] = -np.inf

        # Take argmax (try top candidates if rebuild fails)
        best_idx = int(np.argmax(scores))

        comp = self._valid_compositions[best_idx]
        concept_ids = comp["concept_ids"]
        applied_base_ids = comp["applied_base_ids"]
        key = comp["key"]
        match = comp["rule_match"]

        # Rebuild IR (should succeed — was validated during precomputation)
        concepts = [self._concept_by_id[cid] for cid in concept_ids]
        ir, _ = self._build_scene(concepts, engine)
        if ir is None:
            # Defensive: mark and retry with next best
            logger.warning(f"Precomputed composition failed rebuild: {concept_ids}")
            self._is_evaluated[best_idx] = True
            return self.propose(concept_catalog, engine)

        # Re-match rule (should match — was validated during precomputation)
        fresh_match = self._match_rule(ir)
        if fresh_match is None:
            logger.warning(f"Precomputed composition lost rule match: {concept_ids}")
            self._is_evaluated[best_idx] = True
            return self.propose(concept_catalog, engine)

        # Success — mark as evaluated
        self.evaluated.add(key)
        self._is_evaluated[best_idx] = True

        # Create proposal
        proposal = self._create_proposal(
            ir=ir,
            concepts=concepts,
            applied_ids=applied_base_ids,
            question=fresh_match["question"],
            answer=fresh_match["answer"],
            answer_option=fresh_match["answer_option"],
            rule_name=fresh_match["rule_name"],
        )

        # Store for posterior update
        self._pending_proposal = {
            "concept_ids": applied_base_ids,
            "feature_vector": self._make_feature_vector(applied_base_ids),
        }

        logger.info(
            f"Thompson iteration {self.iteration}: size={target_size}, concepts={applied_base_ids}, "
            f"rule={fresh_match['rule_name']}, score={scores[best_idx]:.3f}, "
            f"remaining={n_remaining - 1}"
        )

        return EvalRequest(
            proposals=[proposal],
            n_samples=self.config.n_samples,
        )

    # NOTE: _greedy_select and _jaccard_cooccurrence removed.
    # Replaced by exact Thompson sampling via _precompute_compositions + argmax.
    # The greedy slot-by-slot approach converged to ~120 unique compositions
    # out of ~174K possible, causing early stopping. See thompson_math_analysis.md.

    def _update_internal(self, result: StepResult) -> None:
        """
        Update posterior using Recursive Least Squares.

        Given observation (x, y) where:
        - x is the feature vector
        - y is the failure indicator (mean failure rate)

        Update using Woodbury identity:
            Σ_new = Σ - Σ @ x @ x^T @ Σ / (σ² + x^T @ Σ @ x)
            μ_new = μ + Σ_new @ x @ (y - x^T @ μ) / σ²
        """
        if self._pending_proposal is None:
            return

        # Get result
        if result.all_failed:
            # Treat server errors as uninformative - don't update
            self._pending_proposal = None
            return

        best = result.best_proposal
        if best is None:
            self._pending_proposal = None
            return

        # Feature vector and outcome
        x = self._pending_proposal["feature_vector"]
        y = best.mean_failure  # Use mean failure rate as observation

        # Woodbury identity update (numerically stable)
        sigma_sq = self.noise_variance
        Sigma_x = self.Sigma @ x
        denominator = sigma_sq + x @ Sigma_x

        # Update covariance
        self.Sigma = self.Sigma - np.outer(Sigma_x, Sigma_x) / denominator

        # Update mean
        innovation = y - x @ self.mu
        self.mu = self.mu + Sigma_x * innovation / denominator

        logger.debug(f"Thompson posterior updated: y={y:.3f}, innovation={innovation:.3f}")

        self._pending_proposal = None

    def get_risk_estimates(self) -> Dict[str, float]:
        """
        Return estimated risk (AFR) for each concept.
        This is the posterior mean for single-concept weights.
        """
        if self.mu is None:
            return {}

        return {
            self.idx_to_concept[i]: float(self.mu[i])
            for i in range(self.n_concepts)
        }

    def get_interaction_estimates(self) -> Dict[Tuple[str, str], float]:
        """
        Return estimated interaction lift for concept pairs.
        This is the posterior mean for pairwise weights.
        """
        if self.mu is None or not self.include_pairwise:
            return {}

        interactions = {}
        pair_offset = self.n_concepts

        for i in range(self.n_concepts):
            for j in range(i + 1, self.n_concepts):
                pair_idx = pair_offset + self._pair_to_index(i, j)
                c_i = self.idx_to_concept[i]
                c_j = self.idx_to_concept[j]
                interactions[(c_i, c_j)] = float(self.mu[pair_idx])

        return interactions

    def get_uncertainty_estimates(self) -> Dict[str, float]:
        """
        Return uncertainty (posterior std) for each concept.
        Higher uncertainty means less explored.
        """
        if self.Sigma is None:
            return {}

        return {
            self.idx_to_concept[i]: float(np.sqrt(self.Sigma[i, i]))
            for i in range(self.n_concepts)
        }

    # =========================================================================
    # ThompsonSampling Checkpointing
    # =========================================================================

    def _get_checkpoint_state(self) -> Dict[str, Any]:
        """Get ThompsonSampling-specific state for checkpointing."""
        base_state = super()._get_checkpoint_state()

        base_state.update({
            "n_concepts": self.n_concepts,
            "n_features": self.n_features,
            "concept_to_idx": self.concept_to_idx,
            "idx_to_concept": self.idx_to_concept,
            "mu": self.mu.tolist() if self.mu is not None else None,
            "Sigma": self.Sigma.tolist() if self.Sigma is not None else None,
            "evaluated": [list(s) for s in self.evaluated],
            "prior_mean": self.prior_mean,
            "prior_variance": self.prior_variance,
            "noise_variance": self.noise_variance,
            "min_size": self.min_size,
            "max_size": self.max_size,
            "include_pairwise": self.include_pairwise,
        })
        return base_state

    def _restore_checkpoint_state(self, state: Dict[str, Any]) -> None:
        """Restore ThompsonSampling-specific state from checkpoint."""
        super()._restore_checkpoint_state(state)

        self.n_concepts = state.get("n_concepts", 0)
        self.n_features = state.get("n_features", 0)
        self.concept_to_idx = state.get("concept_to_idx", {})
        self.idx_to_concept = {int(k): v for k, v in state.get("idx_to_concept", {}).items()}
        self.evaluated = {frozenset(s) for s in state.get("evaluated", [])}

        # Restore numpy arrays
        if state.get("mu") is not None:
            self.mu = np.array(state["mu"])
        if state.get("Sigma") is not None:
            self.Sigma = np.array(state["Sigma"])

        # Restore hyperparameters
        self.prior_mean = state.get("prior_mean", 0.5)
        self.prior_variance = state.get("prior_variance", 1.0)
        self.noise_variance = state.get("noise_variance", 0.25)
        self.min_size = state.get("min_size", 1)
        self.max_size = state.get("max_size", 5)
        self.include_pairwise = state.get("include_pairwise", True)

        # Force re-precomputation on next propose() (compositions depend on engine)
        self._compositions_ready = False

        logger.info(f"Restored ThompsonSampling: n_concepts={self.n_concepts}, evaluated={len(self.evaluated)}")

    def set_exploit_mode(self, enabled: bool = True) -> None:
        """Switch to exploit mode for frozen policy evaluation.

        When enabled:
        - propose() uses posterior mean (theta=mu) instead of sampling
        - Resets the evaluated mask so Thompson can re-propose its best predictions
        - Also resets the budget counter so propose() doesn't raise StopIteration
        """
        self.exploit_mode = enabled
        if enabled and self._compositions_ready:
            self._is_evaluated[:] = False
            self.evaluated.clear()
            self.scenes_evaluated = 0
            self.iteration = 0
            logger.info("Thompson exploit mode ON: using posterior mean, evaluated mask reset")
        elif not enabled:
            logger.info("Thompson exploit mode OFF: resuming posterior sampling")


# =============================================================================
# Factory
# =============================================================================


def create_search_algorithm(
    algorithm: str,
    config: SearchConfig,
    rule_engine: "RuleEngine",
    knowledge_bank: KnowledgeBank,
) -> SearchAlgorithm:
    """Factory for creating search algorithms."""
    from scenic_builder.hybrid_beam_gp_ts import HybridBeamGPThompson
    #from scenic_builder.primekg_search import PrimeKGTemplateSearch

    algorithms = {
        "random": RandomSearch,
        "beam": BeamSearch,
        "thompson": ThompsonSampling,
        "hybrid_beam_gp_ts": HybridBeamGPThompson,
        #"primekg_template": PrimeKGTemplateSearch,
    }

    if algorithm not in algorithms:
        raise ValueError(f"Unknown algorithm: {algorithm}. Available: {list(algorithms.keys())}")

    return algorithms[algorithm](
        config=config,
        rule_engine=rule_engine,
        knowledge_bank=knowledge_bank,
    )

# class Thomp