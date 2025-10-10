from __future__ import annotations

import copy
import hashlib
import json
import os
import random
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from scenic_builder.rules import RULES_EXT
from scenic_builder.service_client import (
    ScenicEvalConfig,
    ScenicEvalResult,
    call_scenic_eval,
)
from scenic_builder.unified_scene_system import (
    CapabilitySet,
    CompositionEngine,
    Concept,
    Linter,
    RuleEngine,
    SceneIR,
    ScenicEmitter,
    collect_prompt_snippets,
)


@dataclass
class BeamState:
    ir: SceneIR
    applied: List[str]
    score: float
    service_accuracy: Optional[float] = None
    service_details: Optional[Dict[str, Any]] = None
    service_prompt: Optional[str] = None
    service_expected: Optional[str] = None
    concept_snippets: List[str] = None


@dataclass
class StepLog:
    depth: int
    parent_path: List[str]
    action: str
    score: float
    accuracy: Optional[float] = None
    service_error: Optional[Dict[str, Any]] = None
    scenic_artifact: Optional[str] = None
    service_details: Optional[Dict[str, Any]] = None
    prompt: Optional[str] = None
    expected_answer: Optional[str] = None


def _wrap_plan_remove(concept: Concept, target_id: str) -> Concept:
    class RemoveWrapper(type(concept)):
        def instantiate(self_inner, ir2, builder):
            return concept.plan_remove(ir2, builder, target_id)

    return RemoveWrapper(concept.id, concept.name, **concept.params)


def _wrap_plan_modify(concept: Concept, target_id: str) -> Concept:
    class ModifyWrapper(type(concept)):
        def instantiate(self_inner, ir2, builder):
            return concept.plan_modify(ir2, builder, target_id)

    return ModifyWrapper(concept.id, concept.name, **concept.params)


def _score(ir: SceneIR, rule_engine: RuleEngine) -> float:
    matches = rule_engine.match(ir)
    return _score_with_matches(ir, matches)


def _score_with_matches(ir: SceneIR, matches: List[Dict[str, str]]) -> float:
    rule_points = 1.0 * len(matches)
    richness = 0.05 * len(ir.entities)
    jitter = random.random() * 0.1  # small randomness to break ties
    return round(rule_points + richness + jitter, 3)


def _clone_ir(ir: SceneIR) -> SceneIR:
    return copy.deepcopy(ir)


def _materialize_scenic(text: str, root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        suffix=".scenic",
        prefix="beam_",
        dir=str(root),
        delete=False,
        encoding="utf-8",
    ) as tmp:
        tmp.write(text)
        return Path(tmp.name)


class ConceptMemory:
    """Simple JSON-backed memory of concept class performance.

    Stores running mean and count per concept class name.
    """

    def __init__(self, path: Optional[str] = None):
        self.path = path
        self.stats: Dict[str, Dict[str, float]] = {}
        if path:
            self._load()

    def _load(self):
        if self.path and os.path.exists(self.path):
            try:
                with open(self.path, "r") as f:
                    self.stats = json.load(f)
            except Exception:
                self.stats = {}

    def save(self):
        if not self.path:
            return
        try:
            with open(self.path, "w") as f:
                json.dump(self.stats, f)
        except Exception:
            pass

    def key(self, concept: Concept) -> str:
        return concept.__class__.__name__

    def has(self, concept: Concept) -> bool:
        return self.key(concept) in self.stats

    def mean(self, concept: Concept) -> float:
        rec = self.stats.get(self.key(concept))
        return float(rec["mean"]) if rec else 0.0

    def update(self, concept: Concept, score: float):
        k = self.key(concept)
        rec = self.stats.get(k, {"mean": 0.0, "n": 0.0})
        n = rec["n"] + 1.0
        mean = rec["mean"] + (score - rec["mean"]) / n
        self.stats[k] = {"mean": mean, "n": n}


def run_gcd_beam_search(
    *,
    seed: Optional[int] = None,
    beam_width: int = 3,
    max_depth: int = 3,
    concept_catalog: List[Concept],
    scenic_capabilities: Optional[CapabilitySet] = None,
    evaluate_rigid: Optional[Callable[[SceneIR], List[str]]] = None,
    stochastic: bool = False,
    selection_noise: float = 0.2,
    # Exploit/Explore scheduling
    exploit_k0: int = 2,
    exploit_k_delta: int = 1,
    exploit_k_max: int = 6,
    explore_m0: int = 4,
    explore_m_delta: int = 1,
    memory_path: Optional[str] = os.path.join(os.path.dirname(__file__), "memory.json"),
    expensive_evaluator: Optional[
        Callable[[SceneIR, List[Concept]], Dict[str, float]]
    ] = None,
    scenic_eval_config: Optional[ScenicEvalConfig] = None,
    temp_dir: Optional[str] = None,
) -> Tuple[BeamState, str, List[StepLog]]:
    if seed is not None:
        random.seed(seed)
    rule_engine = RuleEngine(RULES_EXT)
    linter = Linter()
    if scenic_capabilities is None:
        scenic_capabilities = CapabilitySet(has_road_direction=False)
    scenic_emitter = ScenicEmitter(scenic_capabilities)
    engine = CompositionEngine(
        emitter=scenic_emitter, linter=linter, rule_engine=rule_engine
    )
    memory = ConceptMemory(memory_path)

    eval_cache: Dict[str, ScenicEvalResult] = {}
    temp_root_path: Optional[Path] = None
    if scenic_eval_config is not None:
        temp_root_path = (
            Path(temp_dir) if temp_dir else Path(__file__).resolve().parent / "tmp"
        )

    logs: List[StepLog] = []

    def build_candidate(
        ir_candidate: SceneIR,
        action_label: str,
        parent_state: BeamState,
        depth_index: int,
        concept: Concept,
    ) -> Optional[BeamState]:
        matches = rule_engine.match(ir_candidate)
        prompt_context = collect_prompt_snippets(ir_candidate, [concept])
        base_score = _score_with_matches(ir_candidate, matches)
        score_val = base_score
        accuracy: Optional[float] = None
        details: Optional[Dict[str, Any]] = None
        scenic_text: Optional[str] = None
        prompt: Optional[str] = None
        expected: Optional[str] = None

        concept_snippets = list(parent_state.concept_snippets or [])
        for snippet in prompt_context:
            if snippet not in concept_snippets:
                concept_snippets.append(snippet)
        new_concept_snippets = concept_snippets
        if scenic_eval_config is not None:
            scenic_output = scenic_emitter.lower_and_render(ir_candidate)
            scenic_text = scenic_output.artifact
            prompt_parts = list(concept_snippets)
            if matches:
                top_match = matches[0]
                prompt_parts.append(top_match.get("question"))
                expected = top_match.get("answer")
            if prompt_parts:
                prompt = "\n".join(prompt_parts)
            else:
                details = {"warning": "no_rule_match"}

            if prompt and expected:
                cache_key = hashlib.sha1(
                    (scenic_text + prompt + expected).encode("utf-8")
                ).hexdigest()
                result = eval_cache.get(cache_key)
                if result is None:
                    assert temp_root_path is not None
                    tmp_file = _materialize_scenic(scenic_text, temp_root_path)
                    try:
                        result = call_scenic_eval(
                            scenic_eval_config,
                            tmp_file,
                            prompt=prompt,
                            expected_answer=expected,
                        )
                    finally:
                        try:
                            tmp_file.unlink()
                        except FileNotFoundError:
                            pass
                    eval_cache[cache_key] = result
                if result.accuracy < 0:
                    logs.append(
                        StepLog(
                            depth=depth_index,
                            parent_path=parent_state.applied,
                            action=action_label,
                            score=float("-inf"),
                            accuracy=-1.0,
                            service_error=result.details,
                            scenic_artifact=scenic_text,
                            service_details=result.details,
                            prompt=prompt,
                            expected_answer=expected,
                        )
                    )
                    return None
                accuracy = result.accuracy
                details = result.details
                score_val = base_score - accuracy
            elif (
                scenic_eval_config.default_prompt
                and scenic_eval_config.default_expected_answer
            ):
                prompt = scenic_eval_config.default_prompt
                expected = scenic_eval_config.default_expected_answer
                cache_key = hashlib.sha1(
                    (scenic_text + prompt + expected).encode("utf-8")
                ).hexdigest()
                result = eval_cache.get(cache_key)
                if result is None:
                    assert temp_root_path is not None
                    tmp_file = _materialize_scenic(scenic_text, temp_root_path)
                    try:
                        result = call_scenic_eval(
                            scenic_eval_config,
                            tmp_file,
                            prompt=prompt,
                            expected_answer=expected,
                        )
                    finally:
                        try:
                            tmp_file.unlink()
                        except FileNotFoundError:
                            pass
                    eval_cache[cache_key] = result
                if result.accuracy < 0:
                    logs.append(
                        StepLog(
                            depth=depth_index,
                            parent_path=parent_state.applied,
                            action=action_label,
                            score=float("-inf"),
                            accuracy=-1.0,
                            service_error=result.details,
                            scenic_artifact=scenic_text,
                            service_details=result.details,
                            prompt=prompt,
                            expected_answer=expected,
                        )
                    )
                    return None
                accuracy = result.accuracy
                details = result.details
                score_val = base_score - accuracy

        candidate_state = BeamState(
            ir=ir_candidate,
            applied=parent_state.applied + [action_label],
            score=score_val,
            service_accuracy=accuracy,
            service_details=details,
            service_prompt=prompt,
            service_expected=expected,
            concept_snippets=new_concept_snippets or concept_snippets,
        )
        logs.append(
            StepLog(
                depth=depth_index,
                parent_path=parent_state.applied,
                action=action_label,
                score=score_val,
                accuracy=accuracy,
                scenic_artifact=scenic_text,
                service_details=details,
                prompt=prompt,
                expected_answer=expected,
            )
        )
        return candidate_state

    base_ir = SceneIR()
    initial_ir = engine.apply_concepts([], base_ir=base_ir)
    initial_state = BeamState(
        ir=initial_ir,
        applied=[],
        score=_score(initial_ir, rule_engine),
        concept_snippets=[],
    )
    beam: List[BeamState] = [initial_state]

    for _depth in range(max_depth):
        candidates: List[BeamState] = []
        for state in beam:
            # Compute rigid lockset for this state
            rigid_ids: List[str] = evaluate_rigid(state.ir) if evaluate_rigid else []
            lockset: Set[Tuple[str, str]] = set()
            for cid in rigid_ids:
                ws = state.ir.concept_writes.get(cid)
                if ws:
                    lockset |= ws
            # Select exploit/explore concepts for this depth
            # Partition
            exploit_pool = [c for c in concept_catalog if memory.has(c)]
            explore_pool = [c for c in concept_catalog if not memory.has(c)]
            # Compute k/m for this depth index relative to outer loop _depth
            k = min(exploit_k0 + _depth * exploit_k_delta, exploit_k_max)
            m = max(explore_m0 - _depth * explore_m_delta, 0)
            # Rank exploit by mean desc
            exploit_pool.sort(key=lambda c: memory.mean(c), reverse=True)
            exploit_sel = exploit_pool[:k]
            # Randomly sample explore m
            explore_sel = (
                random.sample(explore_pool, min(m, len(explore_pool)))
                if explore_pool
                else []
            )
            concepts = exploit_sel + explore_sel
            # Randomize order per state to increase variety
            random.shuffle(concepts)
            for c in concepts:
                ir_copy = _clone_ir(state.ir)
                ir_new = engine.apply_concepts([c], base_ir=ir_copy)
                # If this concept writes into any rigid-locked fields, skip
                ws_new = ir_new.concept_writes.get(c.id, set())
                if lockset & ws_new:
                    continue
                issues = linter.run(ir_new)
                if any(i.level == "ERROR" for i in issues):
                    continue
                candidate_state = build_candidate(
                    ir_new, f"{c.id}:add", state, _depth, c
                )
                if candidate_state:
                    candidates.append(candidate_state)

                # Remove candidates for this concept's targets
                targets = c.find_targets(state.ir)
                targets = list(targets)
                random.shuffle(targets)
                for eid in targets:
                    # plan remove
                    ir_r = _clone_ir(state.ir)
                    # Build a tiny concept wrapper to emit a remove plan using concept hooks
                    rem = _wrap_plan_remove(c, eid)
                    ir_r2 = engine.apply_concepts([rem], base_ir=ir_r)
                    ws_rem = ir_r2.concept_writes.get(c.id, set())
                    if lockset & ws_rem:
                        continue
                    issues_r = linter.run(ir_r2)
                    if any(i.level == "ERROR" for i in issues_r):
                        continue
                    cand_remove = build_candidate(
                        ir_r2, f"{c.id}:remove({eid})", state, _depth, rem
                    )
                    if cand_remove:
                        candidates.append(cand_remove)

                    # plan modify (default remove+add)
                    ir_m = _clone_ir(state.ir)

                    modc = _wrap_plan_modify(c, eid)
                    ir_m2 = engine.apply_concepts([modc], base_ir=ir_m)
                    ws_mod = ir_m2.concept_writes.get(c.id, set())
                    if lockset & ws_mod:
                        continue
                    issues_m = linter.run(ir_m2)
                    if any(i.level == "ERROR" for i in issues_m):
                        continue
                    cand_modify = build_candidate(
                        ir_m2, f"{c.id}:modify({eid})", state, _depth, modc
                    )
                    if cand_modify:
                        candidates.append(cand_modify)
        if not candidates:
            break
        # Stochastic selection: add small noise before selecting top-k
        if stochastic and candidates:
            noisy = [
                (s.score + random.random() * selection_noise, s) for s in candidates
            ]
            noisy.sort(key=lambda x: x[0], reverse=True)
            beam = [s for _, s in noisy[:beam_width]]
        else:
            candidates.sort(key=lambda s: s.score, reverse=True)
            beam = candidates[:beam_width]

    evaluated_states = [s for s in beam if s.service_accuracy is not None]
    if evaluated_states:
        worst = min(evaluated_states, key=lambda s: s.service_accuracy)
    else:
        worst = max(beam, key=lambda s: s.score)

    result = engine.emit(worst.ir)
    memory.save()
    return worst, result.artifact, logs
