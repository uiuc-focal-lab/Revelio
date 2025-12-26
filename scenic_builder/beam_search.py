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
from scenic_builder.mode_registry import get_mode_registry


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
    concepts: Dict[str, Concept] = None
    service_run_path: Optional[str] = None


@dataclass
class ConceptTemplate:
    key: str
    factory: Callable[[], Concept]

    def spawn(self) -> Concept:
        concept = self.factory()
        concept.memory_key = self.key
        concept.template_key = self.key
        return concept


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
    service_run_path: Optional[str] = None


def _wrap_plan_remove(concept: Concept, target_id: str) -> Concept:
    class RemoveWrapper(type(concept)):
        def preconditions(self_inner, ir2):  # allow remove even if base preconditions fail
            return True

        def instantiate(self_inner, ir2, builder):
            return concept.plan_remove(ir2, builder, target_id)

    return RemoveWrapper(concept.id, concept.name, **concept.params)


def _wrap_plan_modify(concept: Concept, target_id: str) -> Concept:
    class ModifyWrapper(type(concept)):
        def preconditions(self_inner, ir2):  # bypass original add precondition for modifies
            return True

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


def _evaluate_artifact(
    config: ScenicEvalConfig,
    artifact_text: str,
    prompt: str,
    expected: str,
    temp_root_path: Optional[Path],
) -> ScenicEvalResult:
    """Evaluate artifact based on mode (abstract - NO IF STATEMENTS in caller!)."""
    # Check both direct field and extra_payload for eval_mode
    mode = getattr(config, "eval_mode", None) or config.extra_payload.get("eval_mode", "scenic")
    print(f"[_evaluate_artifact] Mode: {mode}, scene_description length: {len(artifact_text) if artifact_text else 0}")
    
    if mode == "tabletop":
        # For tabletop, pass scene_description directly (text, not file)
        tabletop_config = ScenicEvalConfig(
            endpoint=config.endpoint,
            llm_name=config.llm_name,
            num_examples=config.num_examples,
            vlm_cuda_device=config.vlm_cuda_device,
            output_root=config.output_root,
            eval_mode="tabletop",
            scene_description=artifact_text,  # Text description, not file path
            default_prompt=prompt,
            default_expected_answer=expected,
            image_generator=config.image_generator,  # Pass image generator config
            image_generator_device=config.image_generator_device,
            image_generator_model=config.image_generator_model,
        )
        # Use a dummy path (will be ignored in tabletop mode)
        return call_scenic_eval(
            tabletop_config,
            Path("/tmp/dummy.scenic"),  # Ignored in tabletop mode
            prompt=prompt,
            expected_answer=expected,
        )
    else:
        # For scenic, create file
        assert temp_root_path is not None
        tmp_file = _materialize_scenic(artifact_text, temp_root_path)
        try:
            return call_scenic_eval(
                config,
                tmp_file,
                prompt=prompt,
                expected_answer=expected,
            )
        finally:
            try:
                tmp_file.unlink()
            except FileNotFoundError:
                pass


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

    def key(self, obj: Any) -> str:
        return getattr(obj, "memory_key", getattr(obj, "template_key", obj.__class__.__name__))

    def has(self, obj: Any) -> bool:
        return self.key(obj) in self.stats

    def mean(self, obj: Any) -> float:
        rec = self.stats.get(self.key(obj))
        return float(rec["mean"]) if rec else 0.0

    def update(self, obj: Any, score: float):
        k = self.key(obj)
        rec = self.stats.get(k, {"mean": 0.0, "n": 0.0})
        n = rec["n"] + 1.0
        mean = rec["mean"] + (score - rec["mean"]) / n
        self.stats[k] = {"mean": mean, "n": n}


def run_gcd_beam_search(
    *,
    seed: Optional[int] = None,
    beam_width: int = 3,
    max_depth: int = 3,
    concept_catalog: Optional[List[ConceptTemplate]] = None,
    scenic_capabilities: Optional[CapabilitySet] = None,
    evaluate_rigid: Optional[Callable[[SceneIR], List[str]]] = None,
    stochastic: bool = False,
    selection_noise: float = 0.2,
    # Exploit/Explore scheduling
    exploit_k0: int = 3,
    exploit_k_delta: int = 2,
    exploit_k_max: int = 20,
    explore_m0: int = 16,
    explore_m_delta: int = 2,
    memory_path: Optional[str] = os.path.join(os.path.dirname(__file__), "memory.json"),
    expensive_evaluator: Optional[
        Callable[[SceneIR, List[Concept]], Dict[str, float]]
    ] = None,
    scenic_eval_config: Optional[ScenicEvalConfig] = None,
    temp_dir: Optional[str] = None,
    mode: Optional[str] = None,  # NEW: explicit mode parameter
) -> Tuple[BeamState, str, List[StepLog]]:
    if seed is not None:
        random.seed(seed)
    
    # Determine mode from config or parameter
    if mode is None and scenic_eval_config:
        mode = scenic_eval_config.extra_payload.get("eval_mode", "scenic")
    mode = mode or "scenic"
    
    # Get mode config from registry (NO IF STATEMENTS!)
    registry = get_mode_registry()
    mode_config = registry.get_mode(mode)
    registry.set_current_mode(mode)
    
    # Use mode config components (NO IF STATEMENTS!)
    rule_engine = mode_config.rule_engine
    linter = mode_config.linter
    engine = mode_config.create_composition_engine()
    
    # Get concept catalog
    if concept_catalog is None:
        concept_catalog = mode_config.concept_catalog_factory()

    memory = ConceptMemory(memory_path)

    eval_cache: Dict[str, Tuple[ScenicEvalResult, Optional[str]]] = {}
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
        concept_map: Dict[str, Concept],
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
        run_path: Optional[str] = None

        concept_snippets = list(parent_state.concept_snippets or [])
        for snippet in prompt_context:
            if snippet not in concept_snippets:
                concept_snippets.append(snippet)
        new_concept_snippets = concept_snippets

        if scenic_eval_config is not None:
            # ------------------------------------------------------------
            # [CHANGED] Use the selected emitter (Scenic or Tabletop)
            # ------------------------------------------------------------
            render_output = engine.emitter.lower_and_render(ir_candidate)
            artifact_text = render_output.artifact
            scenic_text = artifact_text  # keep name for logging compatibility
            # ------------------------------------------------------------

            prompt_parts = list(concept_snippets)
            if matches:
                top_match = matches[0]
                prompt_parts.append(top_match.get("question"))
                expected = top_match.get("answer")
            else:
                print(f"[BEAM SEARCH] No rule matches for action {action_label}")
                # Use default prompt/answer as fallback when no rules match
                if scenic_eval_config.default_prompt and scenic_eval_config.default_expected_answer:
                    prompt_parts.append(scenic_eval_config.default_prompt)
                    expected = scenic_eval_config.default_expected_answer
            if prompt_parts:
                prompt = "\n".join(prompt_parts)
            else:
                details = {"warning": "no_rule_match"}
                print(f"[BEAM SEARCH] No prompt parts for action {action_label}")

            if prompt and expected:
                print(f"[BEAM SEARCH] Calling evaluation for action {action_label}: prompt length={len(prompt)}, expected={expected[:50] if expected else 'None'}")
                cache_key = hashlib.sha1(
                    (scenic_text + prompt + expected).encode("utf-8")
                ).hexdigest()
                cached = eval_cache.get(cache_key)
                if cached is None:
                    # Use mode-aware evaluation helper
                    result = _evaluate_artifact(
                        scenic_eval_config,
                        artifact_text,
                        prompt,
                        expected,
                        temp_root_path,
                    )
                    run_path = None  # Not needed for caching
                    eval_cache[cache_key] = (result, run_path)
                else:
                    result, run_path = cached
                if result.accuracy < 0:
                    logs.append(
                        StepLog(
                            depth=depth_index,
                            parent_path=parent_state.applied,
                            action=action_label,
                            score=float("-inf"),
                            accuracy=-1.0,
                            service_error=result.details,
                            scenic_artifact=artifact_text,
                            service_details=result.details,
                            prompt=prompt,
                            expected_answer=expected,
                            service_run_path=run_path,
                        )
                    )
                    return None
                accuracy = result.accuracy
                details = result.details
                # Debug: print details when accuracy is None
                if accuracy is None and details:
                    print(f"\n[BEAM SEARCH] Evaluation returned accuracy=None. Details: {details}")
                if accuracy is not None:
                    score_val = base_score - accuracy
            elif (
                scenic_eval_config.default_prompt
                and scenic_eval_config.default_expected_answer
            ):
                prompt = scenic_eval_config.default_prompt
                expected = scenic_eval_config.default_expected_answer
                cache_key = hashlib.sha1(
                    (artifact_text + prompt + expected).encode("utf-8")
                ).hexdigest()
                cached = eval_cache.get(cache_key)
                if cached is None:
                    # Use mode-aware evaluation helper
                    result = _evaluate_artifact(
                        scenic_eval_config,
                        artifact_text,
                        prompt,
                        expected,
                        temp_root_path,
                    )
                    run_path = None
                    eval_cache[cache_key] = (result, run_path)
                else:
                    result, run_path = cached
                if result.accuracy < 0:
                    logs.append(
                        StepLog(
                            depth=depth_index,
                            parent_path=parent_state.applied,
                            action=action_label,
                            score=float("-inf"),
                            accuracy=-1.0,
                            service_error=result.details,
                            scenic_artifact=artifact_text,
                            service_details=result.details,
                            prompt=prompt,
                            expected_answer=expected,
                        )
                    )
                    return None
                accuracy = result.accuracy
                details = result.details
                if accuracy is not None:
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
            concepts=concept_map,
            service_run_path=run_path,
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
                service_run_path=run_path,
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
        concepts={},
    )
    beam: List[BeamState] = [initial_state]

    print(f"\n[BEAM SEARCH] Starting with beam_width={beam_width}, max_depth={max_depth}")
    
    for depth_index in range(max_depth):
        print(f"[BEAM SEARCH] Depth {depth_index + 1}/{max_depth}, beam size: {len(beam)}")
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
            exploit_pool = [tpl for tpl in concept_catalog if memory.has(tpl)]
            explore_pool = [tpl for tpl in concept_catalog if not memory.has(tpl)]
            # Compute k/m for this depth index relative to outer loop _depth
            k = min(exploit_k0 + depth_index * exploit_k_delta, exploit_k_max)
            m = max(explore_m0 - depth_index * explore_m_delta, 0)
            # Rank exploit by mean desc
            exploit_pool.sort(key=lambda c: memory.mean(c), reverse=True)
            exploit_sel = exploit_pool[:k]
            # Randomly sample explore m
            explore_sel = (
                random.sample(explore_pool, min(m, len(explore_pool)))
                if explore_pool
                else []
            )
            templates = exploit_sel + explore_sel
            random.shuffle(templates)

            # Add new concepts
            for tpl in templates:
                concept = tpl.spawn()
                if not concept.preconditions(state.ir):
                    continue
                ir_copy = _clone_ir(state.ir)
                ir_new = engine.apply_concepts([concept], base_ir=ir_copy)
                ws_new = ir_new.concept_writes.get(concept.id, set())
                if lockset & ws_new:
                    continue
                issues = linter.run(ir_new)
                if any(i.level == "ERROR" for i in issues):
                    continue
                concept_map = dict(state.concepts)
                concept_map[concept.id] = concept
                candidate_state = build_candidate(
                    ir_new,
                    f"{concept.id}:add",
                    state,
                    depth_index,
                    concept,
                    concept_map,
                )
                if candidate_state:
                    candidates.append(candidate_state)

            # Remove and modify existing concepts
            for concept_id, concept_inst in state.concepts.items():
                targets = list(concept_inst.find_targets(state.ir))
                if not targets:
                    continue
                random.shuffle(targets)

                for eid in targets:
                    rem = _wrap_plan_remove(concept_inst, eid)
                    ir_removed = engine.apply_concepts([rem], base_ir=_clone_ir(state.ir))
                    ws_rem = ir_removed.concept_writes.get(concept_inst.id, set())
                    if lockset & ws_rem:
                        continue
                    issues_r = linter.run(ir_removed)
                    if any(i.level == "ERROR" for i in issues_r):
                        continue
                    concept_map = dict(state.concepts)
                    remaining = concept_inst.find_targets(ir_removed)
                    if not remaining:
                        concept_map.pop(concept_id, None)
                    candidate_state = build_candidate(
                        ir_removed,
                        f"{concept_inst.id}:remove({eid})",
                        state,
                        depth_index,
                        rem,
                        concept_map,
                    )
                    if candidate_state:
                        candidates.append(candidate_state)

                for eid in targets:
                    modc = _wrap_plan_modify(concept_inst, eid)
                    ir_modified = engine.apply_concepts([modc], base_ir=_clone_ir(state.ir))
                    ws_mod = ir_modified.concept_writes.get(concept_inst.id, set())
                    if lockset & ws_mod:
                        continue
                    issues_m = linter.run(ir_modified)
                    if any(i.level == "ERROR" for i in issues_m):
                        continue
                    concept_map = dict(state.concepts)
                    concept_map[concept_id] = concept_inst
                    candidate_state = build_candidate(
                        ir_modified,
                        f"{concept_inst.id}:modify({eid})",
                        state,
                        depth_index,
                        modc,
                        concept_map,
                    )
                    if candidate_state:
                        candidates.append(candidate_state)
        if not candidates:
            print(f"[BEAM SEARCH] No candidates at depth {depth_index + 1}, terminating early")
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
        
        print(f"[BEAM SEARCH] Selected {len(beam)} states for next depth (requested beam_width={beam_width})")

    evaluated_states = [s for s in beam if s.service_accuracy is not None]
    if evaluated_states:
        worst = min(evaluated_states, key=lambda s: s.service_accuracy)
    else:
        worst = max(beam, key=lambda s: s.score)

    result = engine.emit(worst.ir)
    memory.save()
    return worst, result.artifact, logs
