"""
Search Algorithms for Adversarial Scene Generation.

Implements the Min-Max Adversarial Protocol:
- Each step evaluates 1+ (scene, question) pairs
- Questions come from rule matching
- The question with highest failure becomes the "anchor" for next step
- This prevents the optimizer from escaping known weaknesses

Search algorithms:
- RandomSearch: Baseline random concept sampling
- BeamSearch: Beam search with exploration/exploitation balance
- (Future) ThompsonSampling: Bayesian bandit approach
- (Future) MCTS: Monte Carlo Tree Search
"""

from __future__ import annotations

import logging
import random
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, TYPE_CHECKING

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

logger = logging.getLogger(__name__)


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
        self.history: List[StepResult] = []
        self.candidates: List[ProposalResult] = []  # Top-K tracking

        # Min-Max Protocol state
        self.current_anchor_question: Optional[str] = None
        self.current_anchor_answer: Optional[str] = None
        self.current_anchor_rule: Optional[str] = None

        # Random seed
        if config.seed is not None:
            random.seed(config.seed)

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
        # Track history
        self.history.append(result)

        # Skip if all failed
        if result.all_failed:
            logger.warning(f"Step {self.iteration}: All proposals failed")
            return

        # Get best proposal
        best = result.best_proposal
        if best is None:
            return

        # Track candidate
        self._track_candidate(best)

        # Min-Max Protocol: Update anchor if best question changed
        best_question = best.proposal.question
        if best_question != self.current_anchor_question:
            logger.info(
                f"Anchor updated: {self.current_anchor_question} -> {best_question}"
            )
            self.current_anchor_question = best_question
            self.current_anchor_answer = best.proposal.expected_answer
            self.current_anchor_rule = best.proposal.rule_name

        # Algorithm-specific update
        self._update_internal(result)

    @abstractmethod
    def _update_internal(self, result: StepResult) -> None:
        """Algorithm-specific state update."""
        pass

    def is_done(self) -> bool:
        """Check if search should terminate."""
        return self.iteration >= self.config.max_iterations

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
        """Track result as a potential candidate."""
        self.candidates.append(result)
        # Keep only top 2*K to limit memory
        if len(self.candidates) > 2 * self.config.top_k:
            self.candidates.sort(key=lambda r: r.mean_failure, reverse=True)
            self.candidates = self.candidates[: self.config.top_k]

    def _build_scene(
        self,
        concepts: List["Concept"],
        engine: "CompositionEngine",
    ) -> Tuple[Optional["SceneIR"], List[str]]:
        """
        Build a scene by applying concepts.

        Handles precondition failures by skipping failed concepts.

        Returns:
            (scene_ir, applied_concept_ids) or (None, []) if all fail
        """
        from scenic_builder.unified_scene_system import SceneIR

        ir = SceneIR()

        # Initialize base entities
        if engine.initializer:
            ir = engine.initializer.initialize_base_ir(ir)

        applied_ids = []
        for concept in concepts:
            result = engine.apply_concept(concept, ir, run_linter=True)
            if result.success:
                applied_ids.append(concept.id)
            elif result.precondition_failed:
                logger.debug(f"Precondition failed for {concept.id}, skipping")
            else:
                # Linter error - skip this concept
                logger.debug(f"Linter error for {concept.id}: {result.lint_errors}")

        if not applied_ids:
            return None, []

        return ir, applied_ids

    def _match_rule(
        self,
        ir: "SceneIR",
    ) -> Optional[Dict[str, str]]:
        """
        Match rules against scene to get a question.

        Returns:
            Dict with 'question', 'answer', 'rule_name' or None
        """
        matches = self.rule_engine.match(ir)
        if not matches:
            return None

        # Use first matching rule
        match = matches[0]
        return {
            "question": match.get("question", ""),
            "answer": match.get("answer", ""),
            "rule_name": match.get("rule", "unknown"),
        }

    def _create_proposal(
        self,
        ir: "SceneIR",
        concepts: List["Concept"],
        applied_ids: List[str],
        question: str,
        answer: str,
        rule_name: str,
    ) -> SceneProposal:
        """Create a SceneProposal from components."""
        return SceneProposal(
            scene_ir=ir,
            concept_ids=applied_ids,
            concept_map={c.id: c for c in concepts if c.id in applied_ids},
            question=question,
            expected_answer=answer,
            rule_name=rule_name,
        )


class RandomSearch(SearchAlgorithm):
    """
    Random search: randomly combine concepts each iteration.

    Baseline algorithm for comparison.
    Returns 1 proposal per step (no anchor/probe distinction).
    """

    def __init__(
        self,
        config: SearchConfig,
        rule_engine: "RuleEngine",
        knowledge_bank: KnowledgeBank,
        min_concepts: int = 1,
        max_concepts: int = 5,
    ):
        super().__init__(config, rule_engine, knowledge_bank)
        self.min_concepts = min_concepts
        self.max_concepts = max_concepts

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
    Beam search with Min-Max Protocol and exploration/exploitation balance.

    Features:
    - Maintains beam of K best scenes
    - At each step, proposes anchor question + probe question(s)
    - Higher exploration early (more diverse starting points)
    - Exploration decays over depth

    Min-Max Protocol:
    - At t=0: Return 1 proposal (first concept)
    - At t>0: Return 2 proposals:
      1. Best scene from beam + anchor question
      2. Extended scene + probe question (from new concept)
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

        # Exploration parameters
        self.current_exploration_weight = config.exploration_weight

    def propose(
        self,
        concept_catalog: List["Concept"],
        engine: "CompositionEngine",
    ) -> EvalRequest:
        """
        Propose scene(s) using beam search.

        At t=0: Initialize with single-concept scenes, return 1 proposal
        At t>0: Expand beam, return anchor + probe proposals
        """
        if self.is_done():
            raise StopIteration("Max iterations reached")

        # First iteration: initialize beam
        if self.generation == 0:
            return self._init_beam(concept_catalog, engine)

        # Check depth limit
        if self.generation >= self.config.max_depth:
            raise StopIteration("Max depth reached")

        # Expand beam
        return self._expand_beam(concept_catalog, engine)

    def _init_beam(
        self,
        concept_catalog: List["Concept"],
        engine: "CompositionEngine",
    ) -> EvalRequest:
        """Initialize beam with single-concept scenes."""
        self.generation = 1

        # Shuffle for exploration
        shuffled = list(concept_catalog)
        random.shuffle(shuffled)

        # Try concepts until we get a valid scene
        for concept in shuffled:
            ir, applied_ids = self._build_scene([concept], engine)
            if ir is None:
                continue

            match = self._match_rule(ir)
            if match is None:
                continue

            # Initialize beam state
            state = BeamState(
                concepts=[concept],
                applied_ids=applied_ids,
                scene_ir=ir,
                score=0.0,
            )
            self.beam = [state]
            self.visited_states.add(state.state_hash)

            # Create proposal (no anchor yet, just probe)
            proposal = self._create_proposal(
                ir=ir,
                concepts=[concept],
                applied_ids=applied_ids,
                question=match["question"],
                answer=match["answer"],
                rule_name=match["rule_name"],
            )

            return EvalRequest(
                proposals=[proposal],
                n_samples=self.config.n_samples,
            )

        raise StopIteration("No valid initial concept found")

    def _expand_beam(
        self,
        concept_catalog: List["Concept"],
        engine: "CompositionEngine",
    ) -> EvalRequest:
        """Expand beam and create anchor + probe proposals."""
        proposals = []

        # Get best beam member
        if not self.beam:
            raise StopIteration("Beam is empty")

        best_state = max(self.beam, key=lambda s: s.score)

        # Proposal 1: Anchor question on best scene
        if self.current_anchor_question:
            anchor_proposal = self._create_proposal(
                ir=best_state.scene_ir,
                concepts=best_state.concepts,
                applied_ids=best_state.applied_ids,
                question=self.current_anchor_question,
                answer=self.current_anchor_answer or "",
                rule_name=self.current_anchor_rule or "anchor",
            )
            proposals.append(anchor_proposal)

        # Proposal 2+: Probe questions from expanding with new concepts
        probe_proposals = self._generate_probe_proposals(
            best_state,
            concept_catalog,
            engine,
        )
        proposals.extend(probe_proposals)

        if not proposals:
            raise StopIteration("Could not generate any proposals")

        return EvalRequest(
            proposals=proposals,
            n_samples=self.config.n_samples,
        )

    def _generate_probe_proposals(
        self,
        state: "BeamState",
        concept_catalog: List["Concept"],
        engine: "CompositionEngine",
    ) -> List[SceneProposal]:
        """Generate probe proposals by adding new concepts."""
        probes = []
        current_ids = set(state.applied_ids)

        # Shuffle candidates
        candidates = [c for c in concept_catalog if c.id not in current_ids]
        random.shuffle(candidates)

        # Try adding concepts
        for concept in candidates:
            new_concepts = state.concepts + [concept]
            ir, applied_ids = self._build_scene(new_concepts, engine)

            if ir is None:
                continue

            # Check if state already visited
            state_hash = frozenset(applied_ids)
            if state_hash in self.visited_states:
                continue

            match = self._match_rule(ir)
            if match is None:
                continue

            proposal = self._create_proposal(
                ir=ir,
                concepts=new_concepts,
                applied_ids=applied_ids,
                question=match["question"],
                answer=match["answer"],
                rule_name=match["rule_name"],
            )
            probes.append(proposal)

            # Limit probes
            if len(probes) >= self.config.beam_width:
                break

        return probes

    def _update_internal(self, result: StepResult) -> None:
        """Update beam based on results."""
        # Update beam with successful proposals
        new_beam = []

        for pr in result.proposal_results:
            if pr.server_error or pr.all_parse_errors:
                continue

            state = BeamState(
                concepts=list(pr.proposal.concept_map.values()),
                applied_ids=pr.proposal.concept_ids,
                scene_ir=pr.proposal.scene_ir,
                score=pr.mean_failure,
            )

            # Mark as visited
            self.visited_states.add(state.state_hash)
            new_beam.append(state)

        # Merge with existing beam, keep top K
        all_states = self.beam + new_beam
        all_states.sort(key=lambda s: s.score, reverse=True)
        self.beam = all_states[: self.config.beam_width]

        # Advance generation
        self.generation += 1

        # Decay exploration
        self.current_exploration_weight *= self.config.exploration_decay

        logger.info(
            f"Generation {self.generation}: "
            f"beam_size={len(self.beam)}, "
            f"best_score={self.beam[0].score if self.beam else 0:.3f}"
        )


@dataclass
class BeamState:
    """State of a beam member."""

    concepts: List["Concept"]
    applied_ids: List[str]
    scene_ir: "SceneIR"
    score: float = 0.0

    @property
    def state_hash(self) -> frozenset:
        """Hash for deduplication."""
        return frozenset(self.applied_ids)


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
    algorithms = {
        "random": RandomSearch,
        "beam": BeamSearch,
    }

    if algorithm not in algorithms:
        raise ValueError(f"Unknown algorithm: {algorithm}. Available: {list(algorithms.keys())}")

    return algorithms[algorithm](
        config=config,
        rule_engine=rule_engine,
        knowledge_bank=knowledge_bank,
    )
