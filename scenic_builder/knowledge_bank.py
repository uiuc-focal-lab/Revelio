"""
Knowledge Bank - Tracks metrics across a search run.

Ephemeral: Created fresh for each experiment.

Tracks:
- Atomic Vulnerability R(c): Per-concept failure rate from pos/neg
- Pairwise Failure P(Fail|A∪B): For Lift calculation

Usage:
    bank = KnowledgeBank()

    # After evaluating scene with concepts [A, B, C]:
    bank.update_atomic("A", concept_a_failure_rate)
    bank.update_atomic("B", concept_b_failure_rate)
    bank.update_pairwise(["A", "B", "C"], rule_question_failure_rate)

    # Query metrics:
    r_a = bank.get_atomic("A")
    lift_ab = bank.get_lift("A", "B")
"""

from __future__ import annotations

import itertools
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, FrozenSet, List


@dataclass
class RunningMean:
    """
    Online mean computation using Welford's algorithm.

    Numerically stable incremental mean and variance.
    """
    count: int = 0
    mean: float = 0.0
    m2: float = 0.0  # Sum of squared differences from mean

    def update(self, value: float) -> None:
        """Update with a new observation."""
        self.count += 1
        delta = value - self.mean
        self.mean += delta / self.count
        delta2 = value - self.mean
        self.m2 += delta * delta2

    @property
    def variance(self) -> float:
        """Sample variance."""
        if self.count < 2:
            return 0.0
        return self.m2 / (self.count - 1)

    def __repr__(self) -> str:
        return f"RunningMean(count={self.count}, mean={self.mean:.4f})"


class KnowledgeBank:
    """
    Tracks metrics across a single experiment/search run.

    Ephemeral: Created fresh for each experiment.

    Metrics:
    - Atomic Vulnerability R(c): Per-concept failure rate from pos/neg statements
    - Pairwise Failure P(Fail|A∪B): Failure rate for scenes containing both A and B
    - Lift(A,B): Synergistic failure = P(Fail|A∪B) - max(P(Fail|A), P(Fail|B))
    """

    def __init__(self):
        # R(c): concept_id -> running mean of concept's pos/neg failure
        self.atomic_vulnerability: Dict[str, RunningMean] = defaultdict(RunningMean)

        # P(Fail|A∪B): frozenset({A, B}) -> running mean of rule question failure
        self.pairwise_failure: Dict[FrozenSet[str], RunningMean] = defaultdict(RunningMean)

        # Also track single-concept failure from rule questions
        # (different from atomic, which is from pos/neg)
        self.single_failure: Dict[str, RunningMean] = defaultdict(RunningMean)

    def update_atomic(self, concept_id: str, failure_rate: float) -> None:
        """
        Update Atomic Vulnerability for a concept.

        Args:
            concept_id: The concept identifier
            failure_rate: 1 - concept_score.accuracy (failure rate from pos/neg)
        """
        self.atomic_vulnerability[concept_id].update(failure_rate)

    def update_pairwise(self, concept_ids: List[str], failure_rate: float) -> None:
        """
        Update pairwise failure rates for all pairs in the scene.

        Also updates single-concept failure rates.

        Args:
            concept_ids: All concepts in the evaluated scene
            failure_rate: mean_failure from rule question evaluation
        """
        # Update single-concept rates
        for cid in concept_ids:
            self.single_failure[cid].update(failure_rate)

        # Update pairwise rates
        for pair in itertools.combinations(concept_ids, 2):
            self.pairwise_failure[frozenset(pair)].update(failure_rate)

    def get_atomic(self, concept_id: str) -> float:
        """
        Get R(c) for a concept.

        Returns:
            Atomic vulnerability (failure rate from pos/neg), or 0 if unseen.
        """
        if concept_id not in self.atomic_vulnerability:
            return 0.0
        return self.atomic_vulnerability[concept_id].mean

    def get_single_failure(self, concept_id: str) -> float:
        """
        Get failure rate for scenes containing this concept.

        Returns:
            Average failure rate, or 0 if unseen.
        """
        if concept_id not in self.single_failure:
            return 0.0
        return self.single_failure[concept_id].mean

    def get_pairwise(self, a: str, b: str) -> float:
        """
        Get P(Fail|A∪B).

        Returns:
            Pairwise failure rate, or 0 if unseen.
        """
        pair = frozenset([a, b])
        if pair not in self.pairwise_failure:
            return 0.0
        return self.pairwise_failure[pair].mean

    def get_lift(self, a: str, b: str) -> float:
        """
        Compute Lift(A,B) = P(Fail|A∪B) - max(P(Fail|A), P(Fail|B))

        Measures synergistic failure beyond individual baselines.

        Returns:
            Lift value, or 0 if insufficient data.
        """
        pair = frozenset([a, b])
        if pair not in self.pairwise_failure:
            return 0.0

        p_ab = self.pairwise_failure[pair].mean
        p_a = self.single_failure.get(a, RunningMean()).mean
        p_b = self.single_failure.get(b, RunningMean()).mean

        return p_ab - max(p_a, p_b)

    def get_top_vulnerabilities(self, k: int = 10) -> List[Dict[str, Any]]:
        """Return top-K concepts by atomic vulnerability."""
        items = [
            {"concept_id": cid, "vulnerability": rm.mean, "count": rm.count}
            for cid, rm in self.atomic_vulnerability.items()
        ]
        return sorted(items, key=lambda x: x["vulnerability"], reverse=True)[:k]

    def get_top_lifts(self, k: int = 10) -> List[Dict[str, Any]]:
        """Return top-K concept pairs by Lift."""
        lifts = []
        for pair in self.pairwise_failure.keys():
            pair_list = list(pair)
            if len(pair_list) == 2:
                a, b = pair_list
                lift = self.get_lift(a, b)
                lifts.append({
                    "concepts": [a, b],
                    "lift": lift,
                    "pairwise_failure": self.get_pairwise(a, b),
                    "count": self.pairwise_failure[pair].count,
                })
        return sorted(lifts, key=lambda x: x["lift"], reverse=True)[:k]

    def get_summary(self) -> Dict[str, Any]:
        """Return summary for logging/analysis."""
        return {
            "atomic_vulnerabilities": {
                cid: {"mean": rm.mean, "count": rm.count}
                for cid, rm in self.atomic_vulnerability.items()
            },
            "top_vulnerabilities": self.get_top_vulnerabilities(k=10),
            "top_lifts": self.get_top_lifts(k=10),
            "total_concepts_seen": len(self.atomic_vulnerability),
            "total_pairs_seen": len(self.pairwise_failure),
        }

    def __repr__(self) -> str:
        return (
            f"KnowledgeBank("
            f"concepts={len(self.atomic_vulnerability)}, "
            f"pairs={len(self.pairwise_failure)})"
        )
