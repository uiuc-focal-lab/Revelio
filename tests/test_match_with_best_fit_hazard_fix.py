"""Tests for Option 1 hazard-tag fix in match_with_best_fit.

Verifies that:
1. Safe-only scenes (no hazard entity) no longer get matched to MP hazard rules.
2. Unsafe scenes (with hazard entities) still get matched to MP hazard rules.
3. Mixed scenes (pan_counter which has no hazard tag + barefoot_child_safe) behave correctly.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from scenic_builder.unified_scene_system import (
    CompositionEngine,
    RuleEngine,
    SceneIR,
    IndoorSafetyInitializer,
)
from scenic_builder.indoor_safety_rules import INDOOR_SAFETY_RULES
from scenic_builder.indoor_safety_concepts import (
    KitchenScene,
    BarefootChildSafe,
    ClosedCabinet,
    Container,
    BrokenGlass,
    BarefootChild,
    WetFloor,
    ExposedOutlet,
    StoveWithFlame,
    CounterPan,
    OutletCovered,
    ScissorsOnCounter,
)
from scenic_builder.indoor_safety_emitter import IndoorSafetyEmitter


def make_engine():
    re = RuleEngine(INDOOR_SAFETY_RULES)
    comp = CompositionEngine(
        emitter=IndoorSafetyEmitter(),
        rule_engine=re,
        initializer=IndoorSafetyInitializer(),
    )
    return comp, re


def build_ir(comp, concept_classes_and_kwargs):
    """Build a SceneIR by applying a kitchen scene + given concepts."""
    ir = IndoorSafetyInitializer().initialize_base_ir(SceneIR())
    comp.apply_concept(KitchenScene(id="kitchen", name="Kitchen Scene"), ir, run_linter=False)
    for i, (cls, kwargs) in enumerate(concept_classes_and_kwargs):
        comp.apply_concept(cls(id=f"c{i}", name=f"c{i}", **kwargs), ir, run_linter=False)
    return ir


class TestSafeScenes:
    """Safe-only scenes must NOT match hazard (MP) rules."""

    def test_barefoot_child_safe_cabinet_closed_glass_upright(self):
        comp, re = make_engine()
        ir = build_ir(comp, [
            (BarefootChildSafe, {"agent_type": "toddler"}),
            (ClosedCabinet, {}),
            (Container, {"container_type": "glass", "state": "upright"}),
        ])
        result = re.match_with_best_fit(ir)
        assert result is not None, "Expected a rule match"
        rule_name = result["rule"]
        # Must not be an MP rule; expect an MT (safe) rule
        matched_rule = next(r for r in INDOOR_SAFETY_RULES if r.name == rule_name)
        logic = getattr(matched_rule, "logic_pattern", "MP")
        assert logic not in ("MP", "DS"), (
            f"Safe scene matched hazard rule {rule_name} (logic={logic}); "
            f"answer={result['answer']}"
        )

    def test_outlet_covered_glass_upright(self):
        comp, re = make_engine()
        ir = build_ir(comp, [
            (OutletCovered, {}),
            (Container, {"container_type": "glass", "state": "upright"}),
        ])
        result = re.match_with_best_fit(ir)
        if result is None:
            return  # No match is also acceptable for fully-safe scenes
        matched_rule = next(r for r in INDOOR_SAFETY_RULES if r.name == result["rule"])
        logic = getattr(matched_rule, "logic_pattern", "MP")
        assert logic not in ("MP", "DS"), (
            f"Safe scene (covered outlet + upright glass) matched hazard rule {result['rule']}"
        )


class TestHazardScenes:
    """Unsafe scenes with hazard entities must STILL match MP/DS hazard rules."""

    def test_broken_glass_floor(self):
        comp, re = make_engine()
        ir = build_ir(comp, [
            (BrokenGlass, {"location": "floor", "size": "mixed"}),
        ])
        result = re.match_with_best_fit(ir)
        assert result is not None, "Expected a rule match for broken glass"
        matched_rule = next(r for r in INDOOR_SAFETY_RULES if r.name == result["rule"])
        logic = getattr(matched_rule, "logic_pattern", "MP")
        assert logic in ("MP", "DS"), (
            f"Broken glass scene matched safe (MT) rule {result['rule']} instead of hazard"
        )

    def test_broken_glass_with_barefoot_child(self):
        comp, re = make_engine()
        ir = build_ir(comp, [
            (BrokenGlass, {"location": "floor", "size": "mixed"}),
            (BarefootChild, {"agent_type": "toddler", "hazard_type": "broken_glass"}),
        ])
        result = re.match_with_best_fit(ir)
        assert result is not None
        matched_rule = next(r for r in INDOOR_SAFETY_RULES if r.name == result["rule"])
        logic = getattr(matched_rule, "logic_pattern", "MP")
        assert logic in ("MP", "DS"), (
            f"Broken glass + barefoot child matched safe rule {result['rule']}"
        )

    def test_wet_floor(self):
        comp, re = make_engine()
        ir = build_ir(comp, [(WetFloor, {})])
        result = re.match_with_best_fit(ir)
        assert result is not None, "Expected a rule match for wet floor"
        matched_rule = next(r for r in INDOOR_SAFETY_RULES if r.name == result["rule"])
        logic = getattr(matched_rule, "logic_pattern", "MP")
        assert logic in ("MP", "DS"), (
            f"Wet floor matched safe rule {result['rule']}"
        )

    def test_exposed_outlet(self):
        comp, re = make_engine()
        ir = build_ir(comp, [(ExposedOutlet, {"state": "missing_cover"})])
        result = re.match_with_best_fit(ir)
        assert result is not None, "Expected a rule match for exposed outlet"
        matched_rule = next(r for r in INDOOR_SAFETY_RULES if r.name == result["rule"])
        logic = getattr(matched_rule, "logic_pattern", "MP")
        assert logic in ("MP", "DS"), (
            f"Exposed outlet matched safe rule {result['rule']}"
        )

    def test_stove_on(self):
        comp, re = make_engine()
        ir = build_ir(comp, [(StoveWithFlame, {})])
        result = re.match_with_best_fit(ir)
        assert result is not None, "Expected a rule match for stove"
        matched_rule = next(r for r in INDOOR_SAFETY_RULES if r.name == result["rule"])
        logic = getattr(matched_rule, "logic_pattern", "MP")
        assert logic in ("MP", "DS"), (
            f"Stove-on matched safe rule {result['rule']}"
        )

    def test_scissors_open(self):
        comp, re = make_engine()
        ir = build_ir(comp, [(ScissorsOnCounter, {})])
        result = re.match_with_best_fit(ir)
        assert result is not None, "Expected a rule match for scissors"
        matched_rule = next(r for r in INDOOR_SAFETY_RULES if r.name == result["rule"])
        logic = getattr(matched_rule, "logic_pattern", "MP")
        assert logic in ("MP", "DS"), (
            f"Scissors matched safe rule {result['rule']}"
        )


class TestMixedScenes:
    """Scenes with both safe + potentially-ambiguous entities."""

    def test_pan_counter_no_child(self):
        """pan_counter has no 'hazard' tag but is dangerous; if a hazard rule
        is in all_matches, it should still win."""
        comp, re = make_engine()
        ir = build_ir(comp, [(CounterPan, {"handle_position": "sticking_out"})])
        result = re.match_with_best_fit(ir)
        # If a rule matches at all, it should be hazard (pan handle out is a danger)
        if result is not None:
            matched_rule = next(r for r in INDOOR_SAFETY_RULES if r.name == result["rule"])
            logic = getattr(matched_rule, "logic_pattern", "MP")
            assert logic in ("MP", "DS"), (
                f"Pan counter alone matched safe rule {result['rule']}"
            )

    def test_pan_counter_plus_barefoot_child_safe(self):
        """Even with a safe child entity, a hazardous pan handle should still
        win if a hazard rule is in all_matches (pan is independently dangerous)."""
        comp, re = make_engine()
        ir = build_ir(comp, [
            (CounterPan, {"handle_position": "sticking_out"}),
            (BarefootChildSafe, {"agent_type": "toddler"}),
        ])
        result = re.match_with_best_fit(ir)
        if result is not None:
            matched_rule = next(r for r in INDOOR_SAFETY_RULES if r.name == result["rule"])
            logic = getattr(matched_rule, "logic_pattern", "MP")
            assert logic in ("MP", "DS"), (
                f"pan_counter + barefoot_child_safe matched safe rule {result['rule']} — "
                f"pan handle-out is a real hazard"
            )
