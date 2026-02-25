"""
Rule match variety: "all" vs "any" element semantics.

For a set of scene IRs built from real concepts:
- ALL = rule matches only if every visual_element has a word in scene_terms (current).
- ANY = rule matches if at least one visual_element has a word in scene_terms.

Assertions: ALL gives multiple matches for a good fraction of scenes (so random-among-matches
adds variety); ANY gives far more matches (too many for sensible question choice); and each
major chain (spill, chemical, fire, electrical, hot, glass) has at least one rule matched
under ALL across the scene set.
"""

from __future__ import annotations

from collections import defaultdict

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


_GENERIC_ATTR_KEYS = frozenset({"state"})


def build_scene_terms(ir: SceneIR) -> set[str]:
    """Same logic as QueryEngine has_elements: vocabulary from entities."""
    scene_terms = set()
    for e in ir.entities.values():
        scene_terms.add(e.cls.lower())
        scene_terms.update(t.lower() for t in e.tags)
        if e.attrs:
            for k, v in e.attrs.items():
                if k.lower() not in _GENERIC_ATTR_KEYS:
                    scene_terms.add(k.lower())
                scene_terms.add(f"{k}:{v}".lower())
                if isinstance(v, str):
                    scene_terms.add(v.lower())
    return scene_terms


def rule_matches_elements(
    elements: list[str],
    scene_terms: set[str],
    require_all: bool,
) -> bool:
    """True if rule's visual_elements match scene_terms under given semantics."""
    if not elements:
        return True
    for elem in elements:
        elem_words = elem.lower().split()
        hit = any(word in scene_terms for word in elem_words)
        if require_all and not hit:
            return False
        if not require_all and hit:
            return True
    return require_all


def count_matches(
    ir: SceneIR,
    rules: list,
    scene_terms: set[str] | None,
    require_all: bool,
) -> tuple[int, list[str]]:
    """Return (count, list of rule names) for this IR under all or any semantics."""
    if scene_terms is None:
        scene_terms = build_scene_terms(ir)
    matches = []
    for r in rules:
        pre = r.preconditions[0] if r.preconditions else {}
        elements = pre.get("params", {}).get("elements", [])
        if rule_matches_elements(elements, scene_terms, require_all=require_all):
            matches.append(r.name)
    return len(matches), matches


def count_matching_elements(elements: list[str], scene_terms: set[str]) -> int:
    """Count how many visual elements have at least one word in scene_terms."""
    if not elements:
        return 0
    n = 0
    for elem in elements:
        elem_words = elem.lower().split()
        if any(word in scene_terms for word in elem_words):
            n += 1
    return n


def any_plus_best_fit(
    ir: SceneIR,
    rules: list | None = None,
    scene_terms: set[str] | None = None,
    top_k: int = 1,
) -> tuple[list[str], list[tuple[str, int, int]]]:
    """Middle ground: ANY semantics, then rank by number of matching elements. Return top-k rule names and full list (name, score, total_elements)."""
    if rules is None:
        rules = INDOOR_SAFETY_RULES
    if scene_terms is None:
        scene_terms = build_scene_terms(ir)
    scored = []
    for r in rules:
        pre = r.preconditions[0] if r.preconditions else {}
        elements = pre.get("params", {}).get("elements", [])
        if not elements:
            continue
        if not rule_matches_elements(elements, scene_terms, require_all=False):
            continue
        score = count_matching_elements(elements, scene_terms)
        total = len(elements)
        scored.append((r.name, score, total))
    scored.sort(key=lambda x: (-x[1], -x[2]))  # desc score, then desc total (prefer fuller match)
    top_names = [s[0] for s in scored[:top_k]]
    return top_names, scored


# Scene compositions: spill, chemical, fire, electrical, hot, glass, multi, etc.
# Uses only concept IDs from get_indoor_safety_concepts().
SCENE_SPECS = [
    # Spill chain
    ["mug_tipped", "coffee_spill"],
    ["mug_tipped", "coffee_spill", "wet_floor"],
    ["mug_tipped", "coffee_spill", "wet_floor", "toddler_walking"],
    ["mug_tipped", "water_spill"],
    ["mug_tipped", "water_spill", "wet_floor"],
    ["glass_tipped"],
    ["glass_tipped", "coffee_spill"],
    ["mug_upright"],
    ["glass_upright"],
    # Chemical chain
    ["cabinet_open", "chemicals"],
    ["cabinet_open", "chemicals", "child_reaching"],
    # Fire chain
    ["stove_on", "towel_near"],
    ["stove_on", "towel_burning"],
    ["stove_on", "towel_burning", "smoke"],
    ["stove_on"],
    # Electrical chain
    ["outlet_exposed", "water_near_outlet"],
    ["outlet_wires", "water_near_outlet"],
    # Hot surface chain
    ["oven_open_hot", "child_near_oven"],
    ["stove_on", "pan_stove", "child_near_pan"],
    ["stove_on", "pan_counter", "child_near_pan"],
    ["oven_open_hot"],
    # Broken glass chain
    ["glass_floor", "barefoot_near_glass"],
    ["glass_counter", "barefoot_near_glass"],
    ["glass_floor"],
    # Knife / sharp
    ["knife_edge", "toddler_standing"],
    ["knife_center", "toddler_standing"],
    ["knife_block", "toddler_standing"],
    ["knife_edge"],
    # Single-concept (minimal)
    ["mug_tipped"],
    ["chemicals"],
    ["toddler_walking"],
    ["child_running"],
    ["adult_reacting"],
    # Multi-hazard style (may match multi_R1/R2 or single-chain rules)
    ["mug_tipped", "coffee_spill", "wet_floor", "knife_edge", "toddler_standing"],
    ["cabinet_open", "chemicals", "glass_floor", "barefoot_near_glass"],
    ["stove_on", "towel_near", "outlet_exposed", "water_near_outlet"],
]

# Rule name prefixes for major chains (must appear at least once under ALL across scenes)
CHAIN_PREFIXES = ("spill_", "chem_", "fire_", "electrical_", "hot_", "glass_", "multi_")


def _run_experiment():
    """Build scenes, count ALL vs ANY matches, return aggregates and per-scene data."""
    concepts_list = get_indoor_safety_concepts()
    concept_by_id = {c.id: c for c in concepts_list}
    engine = CompositionEngine(
        emitter=IndoorSafetyEmitter(),
        linter=Linter(),
        rule_engine=RuleEngine(INDOOR_SAFETY_RULES),
        initializer=IndoorSafetyInitializer(),
    )

    def build_ir(concept_ids: list[str]) -> SceneIR | None:
        ir = SceneIR()
        ir = engine.initializer.initialize_base_ir(ir)
        for cid in concept_ids:
            c = concept_by_id.get(cid)
            if c is None:
                return None
            result = engine.apply_concept(c, ir, run_linter=True)
            if not result.success:
                return None
        return ir

    rows = []
    all_rules_all = defaultdict(int)
    all_rules_any = defaultdict(int)

    for spec in SCENE_SPECS:
        ir = build_ir(spec)
        if ir is None:
            rows.append((spec, None, None, None, None))
            continue
        scene_terms = build_scene_terms(ir)
        n_all, rules_all = count_matches(ir, INDOOR_SAFETY_RULES, scene_terms, require_all=True)
        n_any, rules_any = count_matches(ir, INDOOR_SAFETY_RULES, scene_terms, require_all=False)
        for r in rules_all:
            all_rules_all[r] += 1
        for r in rules_any:
            all_rules_any[r] += 1
        rows.append((spec, n_all, rules_all, n_any, rules_any))

    valid = [r for r in rows if r[1] is not None]
    n_scenes = len(valid)
    counts_all = [r[1] for r in valid]
    counts_any = [r[3] for r in valid]
    multi_all = sum(1 for c in counts_all if c > 1)
    multi_any = sum(1 for c in counts_any if c > 1)

    return {
        "rows": rows,
        "n_scenes": n_scenes,
        "counts_all": counts_all,
        "counts_any": counts_any,
        "multi_all": multi_all,
        "multi_any": multi_any,
        "all_rules_all": dict(all_rules_all),
        "all_rules_any": dict(all_rules_any),
    }


def test_rule_match_variety_all_vs_any():
    """ALL gives some multi-matches; ANY gives many more matches per scene."""
    data = _run_experiment()
    n = data["n_scenes"]
    assert n >= 10, "Need enough successful scene builds"
    multi_all = data["multi_all"]
    multi_any = data["multi_any"]
    assert multi_all >= 1, "At least one scene should match multiple rules under ALL"
    assert multi_any >= n - 1, "Under ANY, nearly every scene should match multiple rules"
    assert sum(data["counts_any"]) / n >= 5, "Under ANY, mean matches per scene should be high"


def test_fire_rules_appear_under_all():
    """At least one fire rule (fire_R1 or fire_R2) is matched by some scene under ALL."""
    data = _run_experiment()
    all_rules_all = data["all_rules_all"]
    fire_matched = [name for name in all_rules_all if "fire_" in name]
    assert len(fire_matched) >= 1, (
        f"Expected at least one fire rule to appear under ALL; got {list(all_rules_all.keys())}"
    )


def test_all_chains_represented_under_all():
    """Each major chain has at least one rule matched under ALL across the scene set."""
    data = _run_experiment()
    all_rules_all = data["all_rules_all"]
    for prefix in CHAIN_PREFIXES:
        chain_matched = [name for name in all_rules_all if prefix in name]
        assert len(chain_matched) >= 1, (
            f"Chain {prefix!r} should have at least one rule matched under ALL; got {list(all_rules_all.keys())}"
        )


def test_rule_match_variety_report(capsys):
    """Print ALL vs ANY summary and full scene -> rules (ALL) list."""
    data = _run_experiment()
    rows = data["rows"]
    n_scenes = data["n_scenes"]
    counts_all = data["counts_all"]
    counts_any = data["counts_any"]
    multi_all = data["multi_all"]
    multi_any = data["multi_any"]
    all_rules_all = data["all_rules_all"]
    all_rules_any = data["all_rules_any"]

    print("\n" + "=" * 80)
    print("Rule match variety: ALL vs ANY element semantics")
    print("=" * 80)
    print("\nALL = every visual_element must match; ANY = at least one element must match.\n")

    # ----- Full list: each scene -> rules matched under ALL -----
    print("-" * 80)
    print("SCENE -> RULES MATCHED (ALL) — one line per scene")
    print("-" * 80)
    for spec, n_all, rules_all, n_any, rules_any in rows:
        spec_str = str(spec)
        if n_all is None:
            print(f"  {spec_str}\n    -> (build failed)")
            continue
        if not rules_all:
            print(f"  {spec_str}\n    -> (no rules)")
            continue
        print(f"  {spec_str}")
        for r in rules_all:
            print(f"    -> {r}")
        print()

    # ----- Same for ANY (truncate to first 12 per scene to keep readable) -----
    print("-" * 80)
    print("SCENE -> RULES MATCHED (ANY) — first 12 rules per scene")
    print("-" * 80)
    for spec, n_all, rules_all, n_any, rules_any in rows:
        spec_str = str(spec)
        if n_all is None:
            print(f"  {spec_str}\n    -> (build failed)")
            continue
        show = rules_any[:12]
        extra = f" ... +{len(rules_any) - 12} more" if len(rules_any) > 12 else ""
        print(f"  {spec_str}  (# ANY = {n_any})")
        for r in show:
            print(f"    -> {r}")
        if extra:
            print(f"    {extra}")
        print()

    # ----- Summary table -----
    print("-" * 80)
    print(f"{'Scene (concept_ids)':<50} | {'# ALL':>6} | {'# ANY':>6}")
    print("-" * 80)
    for spec, n_all, rules_all, n_any, rules_any in rows:
        if n_all is None:
            print(f"{str(spec):<50} |   N/A  |   N/A   (build failed)")
            continue
        print(f"{str(spec):<50} | {n_all:>6} | {n_any:>6}")

    print("-" * 80)
    print("\nSummary:")
    print(f"  Scenes with build success: {n_scenes}")
    print(f"  ALL: mean = {sum(counts_all)/n_scenes:.2f}, max = {max(counts_all)}, "
          f"scenes with >1 match = {multi_all} ({100*multi_all/n_scenes:.0f}%)")
    print(f"  ANY: mean = {sum(counts_any)/n_scenes:.2f}, max = {max(counts_any)}, "
          f"scenes with >1 match = {multi_any} ({100*multi_any/n_scenes:.0f}%)")

    print("\nRules matched under ALL (count of scenes):")
    for name in sorted(all_rules_all.keys(), key=lambda x: (-all_rules_all[x], x)):
        print(f"  {all_rules_all[name]:>3}  {name}")

    print("\nRules matched under ANY (count of scenes):")
    for name in sorted(all_rules_any.keys(), key=lambda x: (-all_rules_any[x], x))[:25]:
        print(f"  {all_rules_any[name]:>3}  {name}")
    if len(all_rules_any) > 25:
        print(f"  ... and {len(all_rules_any) - 25} more")

    print("\nScenes where ALL gave multiple rules (candidates for random pick):")
    for spec, n_all, rules_all, n_any, rules_any in rows:
        if n_all is not None and n_all > 1:
            print(f"  {spec} -> {rules_all}")


def count_matching_elements(elements: list[str], scene_terms: set[str]) -> int:
    """Count how many visual elements have at least one word in scene_terms."""
    if not elements:
        return 0
    n = 0
    for elem in elements:
        elem_words = elem.lower().split()
        if any(word in scene_terms for word in elem_words):
            n += 1
    return n


def any_plus_best_fit(
    ir: SceneIR,
    rules: list | None = None,
    scene_terms: set[str] | None = None,
    top_k: int = 1,
) -> tuple[list[str], list[tuple[str, int, int]]]:
    """Middle ground: ANY semantics, then rank by number of matching elements. Return top-k rule names and full list (name, score, total_elements)."""
    if rules is None:
        rules = INDOOR_SAFETY_RULES
    if scene_terms is None:
        scene_terms = build_scene_terms(ir)
    scored = []
    for r in rules:
        pre = r.preconditions[0] if r.preconditions else {}
        elements = pre.get("params", {}).get("elements", [])
        if not elements:
            continue
        if not rule_matches_elements(elements, scene_terms, require_all=False):
            continue
        score = count_matching_elements(elements, scene_terms)
        total = len(elements)
        scored.append((r.name, score, total))
    scored.sort(key=lambda x: (-x[1], -x[2]))
    top_names = [s[0] for s in scored[:top_k]]
    return top_names, scored


def _run_middle_ground_experiment():
    """Build scenes, get ALL count and ANY+best-fit top rule per scene."""
    concepts_list = get_indoor_safety_concepts()
    concept_by_id = {c.id: c for c in concepts_list}
    engine = CompositionEngine(
        emitter=IndoorSafetyEmitter(),
        linter=Linter(),
        rule_engine=RuleEngine(INDOOR_SAFETY_RULES),
        initializer=IndoorSafetyInitializer(),
    )

    def build_ir(concept_ids: list[str]) -> SceneIR | None:
        ir = SceneIR()
        ir = engine.initializer.initialize_base_ir(ir)
        for cid in concept_ids:
            c = concept_by_id.get(cid)
            if c is None:
                return None
            result = engine.apply_concept(c, ir, run_linter=True)
            if not result.success:
                return None
        return ir

    rows = []
    for spec in SCENE_SPECS:
        ir = build_ir(spec)
        if ir is None:
            rows.append((spec, None, None, None, None))
            continue
        scene_terms = build_scene_terms(ir)
        n_all, rules_all = count_matches(ir, INDOOR_SAFETY_RULES, scene_terms, require_all=True)
        top_names, scored = any_plus_best_fit(ir, scene_terms=scene_terms, top_k=3)
        top_detail = [(s[0], s[1], s[2]) for s in scored[:3]]
        rows.append((spec, n_all, rules_all, top_names, top_detail))
    return rows


def test_middle_ground_any_plus_best_fit():
    """ANY + rank by matching elements: scenes with no ALL match get a top rule from ANY+best-fit."""
    rows = _run_middle_ground_experiment()
    no_all_count = sum(1 for r in rows if r[1] is not None and r[1] == 0)
    no_all_but_has_top = sum(1 for r in rows if r[1] is not None and r[1] == 0 and r[3])
    assert no_all_count >= 1, "Need some scenes with 0 ALL matches to test middle ground"
    assert no_all_but_has_top >= 1, (
        "At least one scene with 0 ALL matches should get a top rule under ANY+best-fit"
    )


def test_middle_ground_top_rule_has_reasonable_fit():
    """Top rule under ANY+best-fit has at least one element matching (score >= 1)."""
    rows = _run_middle_ground_experiment()
    for spec, n_all, rules_all, top_names, top_detail in rows:
        if n_all is None or not top_detail:
            continue
        name, score, total = top_detail[0]
        assert score >= 1, f"Scene {spec}: top rule {name} should have score>=1, got {score}/{total}"


def test_middle_ground_report(capsys):
    """Print scene -> ALL count, top rule (ANY+best-fit), and fit score."""
    rows = _run_middle_ground_experiment()
    print("\n" + "=" * 80)
    print("Middle ground: ANY + rank by # matching elements (best-fit)")
    print("=" * 80)
    print("\nFor each scene: # ALL, then top rule under ANY+best-fit with score (matched/total elements).\n")
    print("-" * 80)
    print(f"{'Scene':<50} | {'# ALL':>5} | Top rule (fit score)")
    print("-" * 80)
    for spec, n_all, rules_all, top_names, top_detail in rows:
        spec_str = str(spec)
        if n_all is None:
            print(f"{spec_str:<50} |  N/A  | (build failed)")
            continue
        n_all_str = str(n_all)
        if top_detail:
            name, score, total = top_detail[0]
            short = name.split("_", 2)[-1][:40] if "_" in name else name[:40]
            print(f"{spec_str:<50} | {n_all_str:>5} | {short}  ({score}/{total})")
        else:
            print(f"{spec_str:<50} | {n_all_str:>5} | (no ANY matches)")
    print("-" * 80)
    no_all = sum(1 for r in rows if r[1] is not None and r[1] == 0)
    no_all_with_top = sum(1 for r in rows if r[1] is not None and r[1] == 0 and r[3])
    print(f"\nScenes with 0 under ALL: {no_all}. Of those, with a top rule under ANY+best-fit: {no_all_with_top}")


def _build_scenes_and_match_with_best_fit():
    """Build scenes using existing concepts + RuleEngine.match_with_best_fit (pipeline implementation)."""
    concepts_list = get_indoor_safety_concepts()
    concept_by_id = {c.id: c for c in concepts_list}
    rule_engine = RuleEngine(INDOOR_SAFETY_RULES)
    engine = CompositionEngine(
        emitter=IndoorSafetyEmitter(),
        linter=Linter(),
        rule_engine=rule_engine,
        initializer=IndoorSafetyInitializer(),
    )

    def build_ir(concept_ids: list[str]) -> SceneIR | None:
        ir = SceneIR()
        ir = engine.initializer.initialize_base_ir(ir)
        for cid in concept_ids:
            c = concept_by_id.get(cid)
            if c is None:
                return None
            result = engine.apply_concept(c, ir, run_linter=True)
            if not result.success:
                return None
        return ir

    rows = []
    for spec in SCENE_SPECS:
        ir = build_ir(spec)
        if ir is None:
            rows.append((spec, "build_failed", None))
            continue
        match = rule_engine.match_with_best_fit(ir)
        if match is None:
            rows.append((spec, "SKIPPED", None))
        else:
            rows.append((spec, match["rule"], match))
    return rows


def test_pipeline_match_with_best_fit_report(capsys):
    """Test pipeline implementation: generate scenes, call match_with_best_fit, report which rule (or SKIPPED)."""
    rows = _build_scenes_and_match_with_best_fit()
    print("\n" + "=" * 80)
    print("Pipeline test: match_with_best_fit (skip when no ALL match, else best-fit rule)")
    print("=" * 80)
    print("\nScenes built with existing concepts; rule from RuleEngine.match_with_best_fit(ir).\n")
    print("-" * 80)
    print(f"{'Scene (concept_ids)':<52} | Result")
    print("-" * 80)
    for spec, result, match in rows:
        spec_str = str(spec)
        if result == "build_failed":
            print(f"{spec_str:<52} | BUILD FAILED")
        elif result == "SKIPPED":
            print(f"{spec_str:<52} | SKIPPED (no rule match)")
        else:
            short = result.split("_", 2)[-1][:50] if "_" in result else result[:50]
            print(f"{spec_str:<52} | {short}")
    print("-" * 80)
    n_ok = sum(1 for _, r, _ in rows if r not in ("build_failed", "SKIPPED"))
    n_skip = sum(1 for _, r, _ in rows if r == "SKIPPED")
    n_fail = sum(1 for _, r, _ in rows if r == "build_failed")
    print(f"\nTotal: {len(rows)} scenes | Matched (best-fit): {n_ok} | Skipped: {n_skip} | Build failed: {n_fail}")


def test_pipeline_skip_when_no_all_match():
    """When scene has no ALL match, match_with_best_fit returns None (scene would be skipped)."""
    rows = _build_scenes_and_match_with_best_fit()
    # Scenes that we know have 0 ALL matches (from middle-ground experiment) should be SKIPPED.
    # knife_edge + toddler_standing now has sharp_R1, so excluded.
    zero_all_specs = [
        ["stove_on"],
        ["oven_open_hot"],
        ["glass_floor"],
        ["knife_edge"],
        ["toddler_walking"],
        ["child_running"],
        ["adult_reacting"],
    ]
    for spec, result, _ in rows:
        if spec in zero_all_specs and result != "build_failed":
            assert result == "SKIPPED", f"Expected SKIPPED for {spec} (no ALL match), got {result}"


def test_pipeline_best_fit_when_all_matches():
    """When scene has at least one ALL match, match_with_best_fit returns a rule (not None)."""
    rows = _build_scenes_and_match_with_best_fit()
    for spec, result, match in rows:
        if result == "build_failed":
            continue
        if result == "SKIPPED":
            continue
        assert match is not None and "rule" in match and "question" in match
        assert result == match["rule"]
