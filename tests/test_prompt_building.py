"""
Tests for end-to-end prompt building for generated indoor safety scenes.

Verifies that:
- The prompt sent to the server contains only the question and (A)/(B) options,
  not the full "Rule:" / "Observation:" text.
- build_combined_prompt uses the same stripping so the QUESTION section is correct.
"""

from __future__ import annotations

import pytest

from scenic_builder.unified_scene_system import (
    CompositionEngine,
    RuleEngine,
    SceneIR,
    Linter,
    IndoorSafetyInitializer,
)
from scenic_builder.indoor_safety_rules import INDOOR_SAFETY_RULES
from scenic_builder.indoor_safety_concepts import get_indoor_safety_concepts
from scenic_builder.indoor_safety_emitter import IndoorSafetyEmitter
from scenic_builder.evaluator import _question_and_options_only
from scenic_eval.evaluation_backend import build_combined_prompt
from scenic_eval.utils import extract_question_and_options


def _build_ir_and_match(concept_ids: list[str]) -> tuple[SceneIR | None, dict | None]:
    """Build scene IR from concept_ids and return (ir, rule_match or None)."""
    concepts_list = get_indoor_safety_concepts()
    concept_by_id = {c.id: c for c in concepts_list}
    rule_engine = RuleEngine(INDOOR_SAFETY_RULES)
    engine = CompositionEngine(
        emitter=IndoorSafetyEmitter(),
        linter=Linter(),
        rule_engine=rule_engine,
        initializer=IndoorSafetyInitializer(),
    )
    ir = SceneIR()
    ir = engine.initializer.initialize_base_ir(ir)
    for cid in concept_ids:
        c = concept_by_id.get(cid)
        if c is None:
            return None, None
        result = engine.apply_concept(c, ir, run_linter=True)
        if not result.success:
            return None, None
    match = rule_engine.match_with_best_fit(ir)
    return ir, match


def _build_scene_and_prompt(concept_ids: list[str]) -> tuple[dict | None, str | None]:
    """
    Build scene, get rule match, emit scene description, build prompt.
    Returns (info_dict, error) where info_dict has: concept_ids, rule_name, scene_description, prompt.
    """
    ir, match = _build_ir_and_match(concept_ids)
    if ir is None:
        return None, "build_failed"
    if match is None:
        return None, "no_rule_match"
    try:
        emitter = IndoorSafetyEmitter()
        emit_result = emitter.lower_and_render(ir)
        scene_description = getattr(emit_result, "artifact", "") or ""
    except Exception as e:
        return None, f"emit_failed: {e}"
    question_full = match["question"]
    q_only = _question_and_options_only(question_full)
    snippets = _collect_snippets(concept_ids)
    if snippets:
        context = " ".join(snippets)
        prompt = f"{context}\n\n{q_only}"
    else:
        prompt = q_only
    return {
        "concept_ids": concept_ids,
        "rule_name": match["rule"],
        "scene_description": scene_description,
        "prompt": prompt,
    }, None


def _collect_snippets(concept_ids: list[str]) -> list[str]:
    """Collect prompt_snippets from concepts (same idea as Evaluator._collect_prompt_snippets)."""
    concepts_list = get_indoor_safety_concepts()
    concept_by_id = {c.id: c for c in concepts_list}
    snippets = []
    for cid in concept_ids:
        c = concept_by_id.get(cid)
        if c is not None and hasattr(c, "prompt_snippets"):
            snippets.extend(c.prompt_snippets())
    return snippets


def _build_prompt_for_scene(concept_ids: list[str]) -> tuple[str | None, str | None]:
    """
    Build the prompt as the evaluator would: context (snippets) + question+options only.
    Returns (full_prompt, error_reason) or (prompt, None) on success.
    """
    ir, match = _build_ir_and_match(concept_ids)
    if ir is None:
        return None, "build_failed"
    if match is None:
        return None, "no_rule_match"
    question_full = match["question"]
    q_only = _question_and_options_only(question_full)
    snippets = _collect_snippets(concept_ids)
    if snippets:
        context = " ".join(snippets)
        return f"{context}\n\n{q_only}", None
    return q_only, None


# Scene specs that should build and match a rule (from pipeline test).
PROMPT_TEST_SPECS = [
    ["mug_upright"],
    ["mug_tipped", "coffee_spill"],
    ["mug_tipped", "coffee_spill", "wet_floor"],
    ["cabinet_open", "chemicals"],
    ["stove_on", "towel_near"],
    ["outlet_exposed", "water_near_outlet"],
    ["oven_open_hot", "child_near_oven"],
    ["stove_on", "pan_stove", "child_near_pan"],
    ["glass_floor", "barefoot_near_glass"],
    ["knife_edge", "toddler_standing"],
]


class TestPromptBuildingForGeneratedScenes:
    """Prompt built for generated scenes must contain only question + options, not Rule/Observation."""

    @pytest.mark.parametrize("spec", PROMPT_TEST_SPECS)
    def test_prompt_has_no_rule_or_observation(self, spec: list[str]):
        """Built prompt must not contain 'Rule:' or 'Observation:' lines."""
        prompt, err = _build_prompt_for_scene(spec)
        assert err is None, f"Scene {spec}: {err}"
        assert prompt is not None
        assert "Rule:" not in prompt, f"Prompt should not contain 'Rule:' for {spec}"
        assert "Observation:" not in prompt, f"Prompt should not contain 'Observation:' for {spec}"

    @pytest.mark.parametrize("spec", PROMPT_TEST_SPECS)
    def test_prompt_has_question_and_options(self, spec: list[str]):
        """Built prompt must contain (A) and (B) options."""
        prompt, err = _build_prompt_for_scene(spec)
        assert err is None, f"Scene {spec}: {err}"
        assert prompt is not None
        assert "(A)" in prompt, f"Prompt should contain '(A)' for {spec}"
        assert "(B)" in prompt, f"Prompt should contain '(B)' for {spec}"

    def test_prompt_content_example_mug_upright(self):
        """For mug_upright (MT rule), prompt should look like question + (A) + (B) only."""
        prompt, err = _build_prompt_for_scene(["mug_upright"])
        assert err is None
        assert prompt is not None
        # Should contain the MT question line (no Rule/Observation)
        assert "Can we conclude" in prompt or "liquid" in prompt.lower()
        assert "Rule:" not in prompt
        assert "Observation:" not in prompt
        lines = prompt.strip().split("\n")
        # After context (if any), we expect question line then (A) then (B)
        has_a = any("(A)" in line for line in lines)
        has_b = any("(B)" in line for line in lines)
        assert has_a and has_b

    def test_extract_question_and_options_matches_evaluator_helper(self):
        """scenic_eval.utils.extract_question_and_options matches evaluator's _question_and_options_only."""
        full = (
            "Rule: If liquid spills onto the floor, the floor becomes wet.\n"
            "Observation: The floor is completely dry.\n"
            "Can we conclude that liquid did NOT spill onto the floor?\n"
            "(A) Yes, liquid did not spill onto the floor\n"
            "(B) No, we cannot conclude that"
        )
        a = extract_question_and_options(full)
        b = _question_and_options_only(full)
        assert a == b
        assert "Rule:" not in a
        assert "Observation:" not in a
        assert "(A)" in a and "(B)" in a


class TestBuildCombinedPromptStripsRule:
    """build_combined_prompt must put only question+options under QUESTION."""

    def test_combined_prompt_question_section_no_rule_or_observation(self):
        """QUESTION section in combined prompt must not contain Rule: or Observation:."""
        full_question = (
            "Rule: If liquid spills onto the floor, the floor becomes wet.\n"
            "Observation: The floor is completely dry.\n"
            "Can we conclude that liquid did NOT spill onto the floor?\n"
            "(A) Yes, liquid did not spill onto the floor\n"
            "(B) No, we cannot conclude that"
        )
        combined, num_stmts, _ = build_combined_prompt(full_question, None)
        assert "QUESTION:" in combined
        # The part after "QUESTION:" should be only question + options
        after_q = combined.split("QUESTION:", 1)[1].strip()
        assert "Rule:" not in after_q
        assert "Observation:" not in after_q
        assert "Can we conclude" in after_q or "liquid" in after_q.lower()
        assert "(A)" in after_q and "(B)" in after_q

    def test_combined_prompt_with_statements_still_strips_question(self):
        """With concept statements, QUESTION section still has only question+options."""
        full_question = (
            "Rule 1: If a container is tipped, liquid spills.\n"
            "Rule 2: If liquid spills onto floor, floor becomes wet.\n"
            "Looking at the image, is the floor wet?\n"
            "(A) Yes, the floor is wet\n"
            "(B) No, the floor is dry"
        )
        concept_statements = [
            {"concept_id": "mug_tipped", "pos": ["The mug is tipped."], "neg": ["The mug is upright."]},
        ]
        combined, num_stmts, _ = build_combined_prompt(full_question, concept_statements)
        assert num_stmts == 2  # one pos, one neg
        assert "QUESTION:" in combined
        after_q = combined.split("QUESTION:", 1)[1].strip()
        assert "Rule 1:" not in after_q
        assert "Rule 2:" not in after_q
        assert "Looking at the image" in after_q
        assert "(A)" in after_q and "(B)" in after_q


def test_full_prompt_building_report(capsys):
    """Print a short report of built prompts for a few specs (run with -s)."""
    print("\n" + "=" * 70)
    print("Prompt building report (question + options only, no Rule/Observation)")
    print("=" * 70)
    for spec in PROMPT_TEST_SPECS[:5]:
        prompt, err = _build_prompt_for_scene(spec)
        spec_str = str(spec)
        if err:
            print(f"\n{spec_str}: {err}")
            continue
        # Show last 3 lines (question + A + B) or full if short
        lines = (prompt or "").strip().split("\n")
        if len(lines) <= 4:
            snippet = prompt
        else:
            snippet = "\n".join(lines[-4:])
        print(f"\n{spec_str}:")
        print(snippet[:400] + ("..." if len(snippet) > 400 else ""))
        has_rule = "Rule:" in (prompt or "")
        has_obs = "Observation:" in (prompt or "")
        print(f"  -> Rule: present={has_rule}, Observation: present={has_obs}")
    print("\n" + "=" * 70)


# Outlet / electrical hazard scene specs.
OUTLET_SCENE_SPECS = [
    ["outlet_exposed", "water_near_outlet"],
    ["outlet_wires", "water_near_outlet"],
]


def test_outlet_exposed_scenes_report(capsys):
    """Build scenes with exposed outlet (+ water) and print scene description + prompt (run with -s)."""
    print("\n" + "=" * 70)
    print("Outlet-exposed / electrical hazard scenes")
    print("=" * 70)
    for spec in OUTLET_SCENE_SPECS:
        info, err = _build_scene_and_prompt(spec)
        spec_str = str(spec)
        if err:
            print(f"\n{spec_str}: {err}")
            continue
        assert info is not None
        print(f"\nConcept IDs: {info['concept_ids']}")
        print(f"Rule:       {info['rule_name']}")
        print(f"Scene description (for image gen):\n  {info['scene_description'][:500]}{'...' if len(info['scene_description']) > 500 else ''}")
        print(f"Prompt (question + options only):\n{info['prompt']}")
        print("-" * 50)
    print("\n" + "=" * 70)
