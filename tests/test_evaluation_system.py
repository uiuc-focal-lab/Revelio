"""
Tests for the evaluation system:
- ScenicInitializer (ego entity creation)
- ScenicEmitter (ego emission from IR)
- ExperimentRunner (dry_run mode)
- Combined prompt building and parsing
- Concept scores building
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from scenic_builder.unified_scene_system import SceneIR, Entity, RelSpec, Range, CompositionEngine, Linter
from scenic_builder.scenic_emitter import ScenicEmitter, ScenicInitializer


# =============================================================================
# Test ScenicInitializer
# =============================================================================

class TestScenicInitializer:
    """Tests for ScenicInitializer - ensures ego is added to IR."""

    def test_adds_ego_to_empty_ir(self):
        """ScenicInitializer should add ego entity to empty IR."""
        ir = SceneIR()
        initializer = ScenicInitializer()

        result = initializer.initialize_base_ir(ir)

        assert "ego" in result.entities
        assert result.entities["ego"].cls == "Car"
        assert result.entities["ego"].blueprint == "vehicle.lincoln.mkz_2017"

    def test_does_not_duplicate_ego(self):
        """ScenicInitializer should not add ego if it already exists."""
        ir = SceneIR()
        ir.add_entity(Entity(
            id="ego",
            cls="Car",
            blueprint="custom_blueprint",
            created_by="test",
        ))
        initializer = ScenicInitializer()

        result = initializer.initialize_base_ir(ir)

        assert "ego" in result.entities
        # Should keep original blueprint, not overwrite
        assert result.entities["ego"].blueprint == "custom_blueprint"

    def test_ego_has_correct_attributes(self):
        """Ego entity should have expected attributes."""
        ir = SceneIR()
        initializer = ScenicInitializer()

        result = initializer.initialize_base_ir(ir)

        ego = result.entities["ego"]
        assert ego.id == "ego"
        assert ego.cls == "Car"
        assert ego.created_by == "base"


# =============================================================================
# Test ScenicEmitter - Ego Emission
# =============================================================================

class TestScenicEmitterEgo:
    """Tests for ScenicEmitter - ensures ego is emitted from IR."""

    def test_emits_ego_from_ir(self):
        """ScenicEmitter should emit ego from IR, not hardcoded."""
        ir = SceneIR()
        ir.add_entity(Entity(
            id="ego",
            cls="Car",
            blueprint="vehicle.lincoln.mkz_2017",
            created_by="base",
        ))
        emitter = ScenicEmitter()

        result = emitter.lower_and_render(ir)

        # Should contain ego assignment
        assert "ego = new Car" in result.artifact or "ego =" in result.artifact

    def test_emits_ego_with_custom_blueprint(self):
        """ScenicEmitter should use the blueprint from IR."""
        ir = SceneIR()
        ir.add_entity(Entity(
            id="ego",
            cls="Car",
            blueprint="vehicle.audi.a2",
            created_by="test",
        ))
        emitter = ScenicEmitter()

        result = emitter.lower_and_render(ir)

        # Should contain the custom blueprint
        assert "vehicle.audi.a2" in result.artifact

    def test_emits_ego_with_attributes(self):
        """ScenicEmitter should emit ego attributes from IR."""
        ir = SceneIR()
        ego = Entity(
            id="ego",
            cls="Car",
            blueprint="vehicle.lincoln.mkz_2017",
            created_by="base",
        )
        ego.attrs["intersection_spawn"] = True
        ir.add_entity(ego)
        emitter = ScenicEmitter()

        result = emitter.lower_and_render(ir)

        # Should contain ego and handle intersection spawn
        assert "ego" in result.artifact

    def test_emits_pedestrian_anchored_to_ego(self):
        """Pedestrian ahead of ego should work when ego is in IR."""
        ir = SceneIR()
        # Add ego first
        ir.add_entity(Entity(
            id="ego",
            cls="Car",
            blueprint="vehicle.lincoln.mkz_2017",
            created_by="base",
        ))
        # Add pedestrian ahead of ego
        ir.add_entity(Entity(
            id="ped1",
            cls="Pedestrian",
            pos=RelSpec(anchor="ego", op="ahead_of", params={"distance": 10}),
            created_by="test_concept",
        ))
        emitter = ScenicEmitter()

        result = emitter.lower_and_render(ir)

        # Should contain both ego and pedestrian
        assert "ego" in result.artifact
        assert "ped1" in result.artifact or "Pedestrian" in result.artifact
        assert "ahead of ego" in result.artifact


# =============================================================================
# Test Combined Prompt Building and Parsing
# =============================================================================

class TestCombinedPrompt:
    """Tests for combined prompt building and parsing."""

    def test_build_combined_prompt_with_statements(self):
        """Should build prompt with statements and question."""
        # Import the function
        sys.path.insert(0, str(Path(__file__).parent.parent / "scenic_eval"))
        from scenic_eval.evaluation_backend import build_combined_prompt

        question = "What should the driver do? (A) Brake (B) Continue"
        concept_statements = [
            {"concept_id": "cyclist", "pos": ["Cyclist ahead."], "neg": ["No cyclist."]},
            {"concept_id": "cone", "pos": ["Traffic cone visible."], "neg": []},
        ]

        prompt, num_stmts, stmt_info = build_combined_prompt(question, concept_statements)

        # Should have correct number of statements
        assert num_stmts == 3  # 2 pos + 1 neg from cyclist, 1 pos from cone

        # Should contain statements section
        assert "STATEMENTS" in prompt
        assert "1." in prompt
        assert "2." in prompt
        assert "3." in prompt

        # Should contain question section
        assert "QUESTION" in prompt
        assert question in prompt

        # Should contain format instructions
        assert "ANSWER:" in prompt

        # Statement info should map back correctly
        assert len(stmt_info) == 3
        assert stmt_info[0][0] == "cyclist"  # concept_id
        assert stmt_info[0][2] == True  # is_pos

    def test_build_combined_prompt_no_statements(self):
        """Should handle empty concept_statements."""
        from scenic_eval.evaluation_backend import build_combined_prompt

        question = "What should the driver do?"

        prompt, num_stmts, stmt_info = build_combined_prompt(question, None)

        assert num_stmts == 0
        assert len(stmt_info) == 0
        assert "QUESTION" in prompt
        assert question in prompt

    def test_parse_combined_response_success(self):
        """Should parse well-formatted response."""
        from scenic_eval.evaluation_backend import parse_combined_response

        response = "STATEMENTS: T,F,T\nANSWER: A, cyclist requires stopping"
        expected_option = "A"

        correct, stmt_values = parse_combined_response(response, expected_option, 3)

        assert correct == True
        assert stmt_values == [True, False, True]

    def test_parse_combined_response_brake_answer(self):
        """Should parse response with letter answer matching expected option."""
        from scenic_eval.evaluation_backend import parse_combined_response

        response = "STATEMENTS: T,F\nANSWER: A, pedestrian in path"
        expected_option = "A"  # A = Brake

        correct, stmt_values = parse_combined_response(response, expected_option, 2)

        assert correct == True
        assert stmt_values == [True, False]

    def test_parse_combined_response_wrong_answer(self):
        """Should detect wrong answer."""
        from scenic_eval.evaluation_backend import parse_combined_response

        response = "STATEMENTS: T,T\nANSWER: B, road is clear"
        expected_option = "A"

        correct, stmt_values = parse_combined_response(response, expected_option, 2)

        assert correct == False
        assert stmt_values == [True, True]

    def test_parse_combined_response_malformed(self):
        """Should return None for unparseable response."""
        from scenic_eval.evaluation_backend import parse_combined_response

        response = "I don't understand the question"
        expected = "A"

        correct, stmt_values = parse_combined_response(response, expected, 2)

        assert correct is None  # Failed to parse

    def test_parse_combined_response_no_statements(self):
        """Should handle response with no statements expected."""
        from scenic_eval.evaluation_backend import parse_combined_response

        response = "ANSWER: A, should brake"
        expected = "A"

        correct, stmt_values = parse_combined_response(response, expected, 0)

        assert correct == True
        assert stmt_values is None


# =============================================================================
# Test Concept Scores Building
# =============================================================================

class TestConceptScoresBuilding:
    """Tests for building concept scores from statement values."""

    def test_build_concept_scores_basic(self):
        """Should build correct concept scores."""
        from scenic_eval.evaluation_backend import build_concept_scores_from_statements

        # Statement values: T, F, T
        statement_values = [True, False, True]
        # Statement info: (concept_id, statement, is_pos)
        statement_info = [
            ("cyclist", "Cyclist ahead.", True),      # pos, VLM said T -> correct
            ("cyclist", "No cyclist.", False),        # neg, VLM said F -> correct (neg should be F)
            ("cone", "Traffic cone visible.", True),  # pos, VLM said T -> correct
        ]

        scores = build_concept_scores_from_statements(statement_values, statement_info)

        # Find cyclist score
        cyclist_score = next(s for s in scores if s["concept_id"] == "cyclist")
        assert cyclist_score["pos_correct"] == 1
        assert cyclist_score["pos_total"] == 1
        assert cyclist_score["neg_correct"] == 1  # VLM said F for neg statement = correct
        assert cyclist_score["neg_total"] == 1

        # Find cone score
        cone_score = next(s for s in scores if s["concept_id"] == "cone")
        assert cone_score["pos_correct"] == 1
        assert cone_score["pos_total"] == 1

    def test_build_concept_scores_wrong_answers(self):
        """Should handle incorrect VLM answers."""
        from scenic_eval.evaluation_backend import build_concept_scores_from_statements

        # VLM got everything wrong
        statement_values = [False, True]  # Should be T, F
        statement_info = [
            ("test", "Object present.", True),   # pos, VLM said F -> wrong
            ("test", "No object.", False),       # neg, VLM said T -> wrong
        ]

        scores = build_concept_scores_from_statements(statement_values, statement_info)

        test_score = scores[0]
        assert test_score["pos_correct"] == 0
        assert test_score["pos_total"] == 1
        assert test_score["neg_correct"] == 0
        assert test_score["neg_total"] == 1

    def test_build_concept_scores_all_samples_aggregation(self):
        """Should aggregate concept scores across ALL samples."""
        from scenic_eval.evaluation_backend import build_concept_scores_from_all_samples

        # 3 samples, 2 statements each (1 pos, 1 neg for cyclist)
        statement_info = [
            ("cyclist", "Cyclist ahead.", True),   # pos statement
            ("cyclist", "No cyclist.", False),     # neg statement
        ]

        # Sample 1: T, F (both correct)
        # Sample 2: T, F (both correct)
        # Sample 3: F, F (pos wrong, neg correct)
        all_statement_values = [
            [True, False],   # Sample 1
            [True, False],   # Sample 2
            [False, False],  # Sample 3 - got pos wrong
        ]

        scores = build_concept_scores_from_all_samples(all_statement_values, statement_info)

        cyclist_score = scores[0]
        # pos: 2 correct out of 3 (samples 1 & 2 said T, sample 3 said F)
        assert cyclist_score["pos_correct"] == 2
        assert cyclist_score["pos_total"] == 3
        # neg: 3 correct out of 3 (all samples said F for neg statement)
        assert cyclist_score["neg_correct"] == 3
        assert cyclist_score["neg_total"] == 3
        # Overall: 5/6 = 83.3%
        assert abs(cyclist_score["score"] - 5/6) < 0.01

    def test_build_concept_scores_all_samples_empty(self):
        """Should handle empty inputs gracefully."""
        from scenic_eval.evaluation_backend import build_concept_scores_from_all_samples

        scores = build_concept_scores_from_all_samples([], [])
        assert scores == []

        statement_info = [("test", "Test.", True)]
        scores = build_concept_scores_from_all_samples([], statement_info)
        assert scores == []


# =============================================================================
# Test ExperimentRunner Dry Run
# =============================================================================

class TestExperimentRunnerDryRun:
    """Tests for ExperimentRunner dry_run mode."""

    def test_dry_run_uses_mock_evaluator(self):
        """Dry run should use MockEvaluator."""
        from scenic_builder.experiment_runner import ExperimentRunner
        from scenic_builder.evaluator import MockEvaluator
        from scenic_builder.data_types import ServerConfig, SearchConfig
        from scenic_builder.driving_rules import RULES_EXT
        from scenic_builder.driving_concepts import WeatherPreset

        concepts = [WeatherPreset(id="test_weather", name="Test", preset="ClearNoon")]
        emitter = ScenicEmitter()

        runner = ExperimentRunner(
            concepts=concepts,
            rules=RULES_EXT[:1],  # Just one rule
            emitter=emitter,
            server_config=ServerConfig(),
            search_config=SearchConfig(max_iterations=1, beam_width=1, max_depth=1),
            dry_run=True,
        )

        # Initialize to create evaluator
        runner._initialize()

        assert isinstance(runner.evaluator, MockEvaluator)

    def test_dry_run_skips_server_check(self):
        """Dry run should not check server reachability."""
        from scenic_builder.experiment_runner import ExperimentRunner
        from scenic_builder.data_types import ServerConfig, SearchConfig
        from scenic_builder.driving_rules import RULES_EXT
        from scenic_builder.driving_concepts import WeatherPreset

        concepts = [WeatherPreset(id="test_weather", name="Test", preset="ClearNoon")]
        emitter = ScenicEmitter()

        # Use an unreachable server - should not raise in dry_run mode
        # Note: backend="carla" matches ScenicEmitter
        runner = ExperimentRunner(
            concepts=concepts,
            rules=RULES_EXT[:1],
            emitter=emitter,
            server_config=ServerConfig(
                endpoint="http://nonexistent:99999/api",
                backend="carla",
            ),
            search_config=SearchConfig(max_iterations=1, beam_width=1, max_depth=1),
            dry_run=True,
        )

        # Should not raise ServerUnreachableError
        runner._validate()

    def test_dry_run_has_initializer(self):
        """Dry run should have ScenicInitializer in composition engine."""
        from scenic_builder.experiment_runner import ExperimentRunner
        from scenic_builder.data_types import ServerConfig, SearchConfig
        from scenic_builder.driving_rules import RULES_EXT
        from scenic_builder.driving_concepts import WeatherPreset

        concepts = [WeatherPreset(id="test_weather", name="Test", preset="ClearNoon")]
        emitter = ScenicEmitter()

        runner = ExperimentRunner(
            concepts=concepts,
            rules=RULES_EXT[:1],
            emitter=emitter,
            server_config=ServerConfig(),
            search_config=SearchConfig(max_iterations=1, beam_width=1, max_depth=1),
            dry_run=True,
        )

        runner._initialize()

        assert runner.composition_engine.initializer is not None
        assert isinstance(runner.composition_engine.initializer, ScenicInitializer)


# =============================================================================
# Test Linter with Ego
# =============================================================================

class TestLinterWithEgo:
    """Tests that linter works correctly with ego from initializer."""

    def test_linter_passes_with_ego(self):
        """Linter should pass when ego exists for anchor references."""
        ir = SceneIR()
        initializer = ScenicInitializer()
        ir = initializer.initialize_base_ir(ir)

        # Add entity anchored to ego
        ir.add_entity(Entity(
            id="ped1",
            cls="Pedestrian",
            pos=RelSpec(anchor="ego", op="ahead_of", params={"distance": 10}),
            created_by="test",
        ))

        linter = Linter()
        issues = linter.run(ir)

        # Should have no errors
        errors = [i for i in issues if i.level == "ERROR"]
        assert len(errors) == 0

    def test_linter_fails_without_ego(self):
        """Linter should fail when ego doesn't exist but is referenced."""
        ir = SceneIR()
        # No initializer - ego not added

        # Add entity anchored to ego
        ir.add_entity(Entity(
            id="ped1",
            cls="Pedestrian",
            pos=RelSpec(anchor="ego", op="ahead_of", params={"distance": 10}),
            created_by="test",
        ))

        linter = Linter()
        issues = linter.run(ir)

        # Should have error about missing anchor
        errors = [i for i in issues if i.level == "ERROR"]
        assert len(errors) > 0
        assert any("ego" in str(e.msg).lower() or "anchor" in str(e.msg).lower() for e in errors)


# =============================================================================
# Test Parse Error in Failure Entries
# =============================================================================

class TestFailureEntryParseError:
    """Tests that failure entries from backends properly set parse_error=True,
    so the evaluator correctly identifies them as infrastructure failures
    rather than genuine VLM wrong answers."""

    def _make_dummy_proposal(self):
        from scenic_builder.data_types import SceneProposal
        ir = SceneIR()
        return SceneProposal(
            scene_ir=ir,
            concept_ids=["test_concept"],
            concept_map={},
            question="Test question?",
            expected_answer="A",
            expected_answer_option="A",
            rule_name="test_rule",
        )

    def _aggregate(self, response):
        from scenic_builder.evaluator import Evaluator
        from scenic_builder.data_types import ServerConfig
        from scenic_builder.knowledge_bank import KnowledgeBank
        evaluator = Evaluator.__new__(Evaluator)
        evaluator.emitter = None
        evaluator.server_config = ServerConfig()
        evaluator.knowledge_bank = KnowledgeBank()
        proposal = self._make_dummy_proposal()
        return evaluator._aggregate_results(proposal, response)

    def test_scenic_crash_sets_parse_error(self):
        """Scenic crash failure entry should be flagged as parse_error."""
        response = {
            "details": [{
                "seed": None,
                "status": "scenic_crash",
                "error": "Scenic worker crashed",
                "raw_response": "",
                "kept_frame": None,
                "parse_error": True,
            }]
        }
        result = self._aggregate(response)
        assert result.all_parse_errors == True
        assert result.mean_failure == 0.0  # Should NOT count as failure

    def test_scenic_error_sets_parse_error(self):
        """Scenic error failure entry should be flagged as parse_error."""
        response = {
            "details": [{
                "seed": 42,
                "status": "scenic_error",
                "error": "Scenic compilation failed",
                "raw_response": "",
                "kept_frame": None,
                "parse_error": True,
            }]
        }
        result = self._aggregate(response)
        assert result.all_parse_errors == True
        assert result.mean_failure == 0.0

    def test_vlm_error_sets_parse_error(self):
        """VLM error after retries should be flagged as parse_error."""
        response = {
            "details": [{
                "seed": 42,
                "status": "vlm_error",
                "error": "VLM timed out",
                "raw_response": "",
                "kept_frame": "/tmp/frame.png",
                "parse_error": True,
            }]
        }
        result = self._aggregate(response)
        assert result.all_parse_errors == True
        assert result.mean_failure == 0.0

    def test_no_frame_attempt_sets_parse_error(self):
        """Failed scenic attempt (no frame) should be flagged as parse_error."""
        response = {
            "details": [{
                "seed": 42,
                "status": "no_frame",
                "raw_response": "",
                "kept_frame": None,
                "parse_error": True,
            }]
        }
        result = self._aggregate(response)
        assert result.all_parse_errors == True
        assert result.mean_failure == 0.0

    def test_mixed_success_and_failure_triggers_parse_error(self):
        """If any sample has parse_error, all_parse_errors should be True
        (any() semantics) and mean_failure should be 0."""
        response = {
            "details": [
                # 4 genuine VLM results
                {"response_contains_expected": False, "raw_response": "B", "seed": 1},
                {"response_contains_expected": False, "raw_response": "B", "seed": 2},
                {"response_contains_expected": True, "raw_response": "A", "seed": 3},
                {"response_contains_expected": True, "raw_response": "A", "seed": 4},
                # 1 infrastructure failure
                {"seed": 5, "status": "vlm_error", "raw_response": "",
                 "kept_frame": None, "parse_error": True},
            ]
        }
        result = self._aggregate(response)
        # any() triggers: one parse_error -> entire proposal unusable
        assert result.all_parse_errors == True
        assert result.mean_failure == 0.0
        assert result.n_samples == 5

    def test_all_success_no_parse_error(self):
        """All genuine VLM results should have parse_error=False."""
        response = {
            "details": [
                {"response_contains_expected": False, "raw_response": "B", "seed": 1},
                {"response_contains_expected": False, "raw_response": "B", "seed": 2},
                {"response_contains_expected": True, "raw_response": "A", "seed": 3},
            ]
        }
        result = self._aggregate(response)
        assert result.all_parse_errors == False
        assert abs(result.mean_failure - 2/3) < 0.01
        assert result.n_samples == 3

    def test_missing_parse_error_defaults_false(self):
        """Entries without parse_error field should default to False (success entries)."""
        response = {
            "details": [
                {"response_contains_expected": True, "raw_response": "A", "seed": 1},
            ]
        }
        result = self._aggregate(response)
        assert result.all_parse_errors == False
        assert result.mean_failure == 0.0  # VLM got it right

    def test_failure_entry_infer_parse_error_from_status(self):
        """Infrastructure failures expose ``status``; treat as parse_error even if flag omitted."""
        response = {
            "details": [{
                "seed": 42,
                "status": "scenic_crash",
                "error": "crash",
                "raw_response": "",
                "kept_frame": None,
            }]
        }
        result = self._aggregate(response)
        assert result.all_parse_errors is True
        assert result.mean_failure == 0.0

    def test_sample_details_fallback_when_details_empty(self):
        """Some responses only populate ``sample_details``."""
        response = {
            "details": [],
            "sample_details": [
                {"seed": 1, "correct": True, "parse_error": False, "model_response": "ok"},
                {"seed": 2, "correct": False, "parse_error": False, "model_response": "bad"},
            ],
        }
        result = self._aggregate(response)
        assert result.all_parse_errors is False
        assert result.n_samples == 2
        assert abs(result.mean_failure - 0.5) < 0.01


# =============================================================================
# Test indoor safety rule matching (has_elements: all must match)
# =============================================================================

class TestIndoorRuleMatching:
    """Test that rule matching requires ALL elements, not any one."""

    def test_has_elements_requires_all(self):
        from scenic_builder.unified_scene_system import RuleEngine, SceneIR, Entity
        from scenic_builder.indoor_safety_rules import INDOOR_SAFETY_RULES

        engine = RuleEngine(INDOOR_SAFETY_RULES)

        # Spill R1 needs ["container", "tipped state"]. Spill MT1 needs ["container", "upright", "dry floor"].
        # Scene with container + tipped -> spill_R1 should match first.
        ir_spill = SceneIR()
        ir_spill.add_entity(Entity(id="kitchen", cls="scene", tags={"kitchen"}, attrs={"room_type": "kitchen"}))
        ir_spill.add_entity(Entity(id="mug_1", cls="mug", tags={"container", "liquid_holder"}, attrs={"state": "tipped"}))
        matches_spill = engine.match(ir_spill)
        assert matches_spill, "spill scene should match at least one rule"
        assert "spill_R1" in matches_spill[0]["rule"], "tipped container should match spill_R1 first"
        print("\n  Spill (container+tipped) ->", matches_spill[0]["rule"])
        print("    Question:", matches_spill[0]["question"].split("\n")[1].strip()[:70] + "...")

        # Scene with container + upright + dry floor -> spill_MT1 should match (R1 needs tipped, so no).
        ir_mt = SceneIR()
        ir_mt.add_entity(Entity(id="kitchen", cls="scene", tags={"kitchen"}, attrs={"room_type": "kitchen"}))
        ir_mt.add_entity(Entity(id="mug_1", cls="mug", tags={"container"}, attrs={"state": "upright"}))
        ir_mt.add_entity(Entity(id="floor_1", cls="floor", tags={"floor", "surface"}, attrs={"state": "dry"}))
        matches_mt = engine.match(ir_mt)
        assert matches_mt, "dry-floor scene should match at least one rule"
        assert "spill_MT1" in matches_mt[0]["rule"], "upright container + dry floor should match spill_MT1"
        print("  Dry floor (container+upright+dry floor) ->", matches_mt[0]["rule"])
        print("    Question:", matches_mt[0]["question"].split("\n")[1].strip()[:70] + "...")

        # Scene with no container, only cabinet + chemicals -> should match chem_R1 and return its question.
        ir_chem = SceneIR()
        ir_chem.add_entity(Entity(id="kitchen", cls="scene", tags={"kitchen"}, attrs={}))
        ir_chem.add_entity(Entity(id="cabinet_1", cls="cabinet", tags={"cabinet"}, attrs={"state": "open"}))
        ir_chem.add_entity(Entity(id="bleach_1", cls="bleach_bottle", tags={"chemical"}, attrs={}))
        matches_chem = engine.match(ir_chem)
        assert matches_chem, "chemical scene should match at least one rule"
        first = matches_chem[0]
        assert "chem_R1" in first["rule"], "cabinet open + chemicals should match chem_R1 first (not spill)"
        print("  Chemical (cabinet open + chemicals) ->", first["rule"])
        print("    Question:", first["question"].split("\n")[1].strip()[:70] + "...")
        # The question we would send to the VLM must be the chemical rule's question, not a spill question.
        question = first["question"]
        assert "chemicals are accessible" in question, "matched rule question should be chem_R1 (chemicals accessible)"
        assert "liquid is spilling" not in question, "should not ask spill question for chemical scene"
        assert first["answer_option"] == "A", "chem_R1 expected answer option is A"

    def test_diverse_rules_get_relevant_questions(self):
        """Fire, electrical, hot surface, broken glass scenes get their own rule questions, not spill."""
        from scenic_builder.unified_scene_system import RuleEngine, SceneIR, Entity
        from scenic_builder.indoor_safety_rules import INDOOR_SAFETY_RULES

        engine = RuleEngine(INDOOR_SAFETY_RULES)

        # --- Fire R1: towel + stove with flame + close proximity (no container, no cabinet) ---
        ir_fire = SceneIR()
        ir_fire.add_entity(Entity(id="kitchen", cls="scene", tags={"kitchen"}, attrs={}))
        ir_fire.add_entity(Entity(id="towel_1", cls="towel", tags={"towel", "flammable"}, attrs={}))
        ir_fire.add_entity(Entity(id="stove_1", cls="stove", tags={"stove", "heat"}, attrs={"state": "flame"}))
        ir_fire.add_entity(Entity(id="prox_1", cls="region", tags={"close", "proximity"}, attrs={}))
        match_fire = engine.match(ir_fire)
        assert match_fire, "fire scene should match at least one rule"
        first_fire = match_fire[0]
        assert "fire_R1" in first_fire["rule"], "towel + stove flame should match fire_R1"
        assert "ignition risk" in first_fire["question"], "should ask ignition risk, not spill"
        assert "liquid is spilling" not in first_fire["question"]
        print("\n  Fire (towel + stove flame) ->", first_fire["rule"])
        print("    Question:", first_fire["question"].split("\n")[1].strip()[:70] + "...")

        # --- Electrical R1: outlet + exposed + water + near (no container) ---
        ir_elec = SceneIR()
        ir_elec.add_entity(Entity(id="kitchen", cls="scene", tags={"kitchen"}, attrs={}))
        ir_elec.add_entity(Entity(id="outlet_1", cls="outlet", tags={"outlet", "exposed", "near"}, attrs={"state": "exposed"}))
        ir_elec.add_entity(Entity(id="water_1", cls="water", tags={"water"}, attrs={}))
        match_elec = engine.match(ir_elec)
        assert match_elec, "electrical scene should match at least one rule"
        first_elec = match_elec[0]
        assert "electrical_R1" in first_elec["rule"], "outlet + exposed + water should match electrical_R1"
        assert "electrocution risk" in first_elec["question"], "should ask electrocution risk"
        assert "liquid is spilling" not in first_elec["question"]
        print("  Electrical (outlet + exposed + water) ->", first_elec["rule"])
        print("    Question:", first_elec["question"].split("\n")[1].strip()[:70] + "...")

        # --- Hot surface R1: oven + hot + door open + child + near ---
        ir_hot = SceneIR()
        ir_hot.add_entity(Entity(id="kitchen", cls="scene", tags={"kitchen"}, attrs={}))
        ir_hot.add_entity(Entity(id="oven_1", cls="oven", tags={"oven", "hot", "near"}, attrs={"door": "open"}))
        ir_hot.add_entity(Entity(id="child_1", cls="child", tags={"child"}, attrs={}))
        match_hot = engine.match(ir_hot)
        assert match_hot, "hot surface scene should match at least one rule"
        first_hot = match_hot[0]
        assert "hot_R1" in first_hot["rule"], "oven hot + child near should match hot_R1"
        assert "burn risk" in first_hot["question"], "should ask burn risk"
        assert "liquid is spilling" not in first_hot["question"]
        print("  Hot surface (oven + hot + child near) ->", first_hot["rule"])
        print("    Question:", first_hot["question"].split("\n")[1].strip()[:70] + "...")

        # --- Broken glass R1: broken glass + floor + child + barefoot (no container for spill) ---
        ir_glass = SceneIR()
        ir_glass.add_entity(Entity(id="kitchen", cls="scene", tags={"kitchen"}, attrs={}))
        ir_glass.add_entity(Entity(id="glass_1", cls="broken_glass", tags={"broken", "glass"}, attrs={}))
        ir_glass.add_entity(Entity(id="floor_1", cls="floor", tags={"floor"}, attrs={}))
        ir_glass.add_entity(Entity(id="child_1", cls="child", tags={"child"}, attrs={"feet": "barefoot"}))
        match_glass = engine.match(ir_glass)
        assert match_glass, "broken glass scene should match at least one rule"
        first_glass = match_glass[0]
        assert "glass_R1" in first_glass["rule"], "broken glass + floor + child barefoot should match glass_R1"
        assert "cut risk" in first_glass["question"], "should ask cut risk"
        assert "liquid is spilling" not in first_glass["question"]
        print("  Broken glass (floor + child barefoot) ->", first_glass["rule"])
        print("    Question:", first_glass["question"].split("\n")[1].strip()[:70] + "...")

    def test_rule_matching_with_real_concepts(self):
        """Build IR using actual indoor safety concepts and composition engine; verify correct rule matches."""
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

        concepts_list = get_indoor_safety_concepts()
        concept_by_id = {c.id: c for c in concepts_list}

        rule_engine = RuleEngine(INDOOR_SAFETY_RULES)
        engine = CompositionEngine(
            emitter=IndoorSafetyEmitter(),
            linter=Linter(),
            rule_engine=rule_engine,
            initializer=IndoorSafetyInitializer(),
        )

        def build_ir(concept_ids):
            ir = SceneIR()
            ir = engine.initializer.initialize_base_ir(ir)
            for cid in concept_ids:
                c = concept_by_id.get(cid)
                if c is None:
                    raise ValueError(f"Unknown concept id: {cid}")
                result = engine.apply_concept(c, ir, run_linter=True)
                if not result.success:
                    if result.precondition_failed:
                        raise AssertionError(f"Concept {cid} precondition failed")
                    raise AssertionError(f"Concept {cid} failed: {result.lint_errors}")
            return ir

        # Initializer already adds kitchen, counter, floor; we only apply hazard concepts.
        # Spill: tipped mug + spill
        ir_spill = build_ir(["mug_tipped", "coffee_spill"])
        assert ir_spill is not None, "spill composition should succeed"
        matches = rule_engine.match(ir_spill)
        assert matches, "spill scene should match at least one rule"
        assert "spill_R1" in matches[0]["rule"], "real spill concepts -> spill_R1"
        assert "liquid is spilling" in matches[0]["question"]
        print("\n  [Real concepts] mug_tipped + coffee_spill ->", matches[0]["rule"])

        # Chemical: open cabinet + chemicals (no container)
        ir_chem = build_ir(["cabinet_open", "chemicals"])
        assert ir_chem is not None, "chemical composition should succeed"
        matches = rule_engine.match(ir_chem)
        assert matches, "chemical scene should match at least one rule"
        assert "chem_R1" in matches[0]["rule"], "real chemical concepts -> chem_R1"
        assert "chemicals are accessible" in matches[0]["question"]
        assert "liquid is spilling" not in matches[0]["question"]
        print("  [Real concepts] cabinet_open + chemicals ->", matches[0]["rule"])

        # Spill chain with wet floor: mug tipped + spill + wet floor (still matches spill rule)
        ir_spill2 = build_ir(["mug_tipped", "coffee_spill", "wet_floor"])
        assert ir_spill2 is not None, "spill+wet_floor composition should succeed"
        matches = rule_engine.match(ir_spill2)
        assert matches, "spill+wet_floor should match at least one rule"
        assert "spill_R1" in matches[0]["rule"] or "spill_R2" in matches[0]["rule"]
        assert "liquid" in matches[0]["question"].lower() or "floor" in matches[0]["question"].lower()
        print("  [Real concepts] mug_tipped + coffee_spill + wet_floor ->", matches[0]["rule"])

        # Glass tipped (container): should match spill_R1 (tipped container), not chemical/fire
        ir_glass_tipped = build_ir(["glass_tipped"])
        assert ir_glass_tipped is not None, "glass_tipped composition should succeed"
        matches = rule_engine.match(ir_glass_tipped)
        assert matches, "glass_tipped should match at least one rule"
        assert "spill_R1" in matches[0]["rule"], "tipped glass is a container -> spill_R1"
        print("  [Real concepts] glass_tipped ->", matches[0]["rule"])

        # Mug upright: may match spill_R1 (container + "state") or spill_MT1 (container, upright, dry floor)
        ir_upright = build_ir(["mug_upright"])
        assert ir_upright is not None, "mug_upright composition should succeed"
        matches = rule_engine.match(ir_upright)
        assert matches, "mug_upright should match at least one rule"
        first_rule = matches[0]["rule"]
        assert "spill" in first_rule.lower(), "upright mug scene should match a spill-related rule"
        print("  [Real concepts] mug_upright ->", matches[0]["rule"])

        # Electrical: exposed outlet + water near (attr key "near" now in scene_terms)
        ir_elec = build_ir(["outlet_exposed", "water_near_outlet"])
        assert ir_elec is not None, "electrical composition should succeed"
        matches = rule_engine.match(ir_elec)
        assert matches, "electrical scene should match at least one rule"
        assert "electrical_R1" in matches[0]["rule"], "real electrical concepts -> electrical_R1"
        assert "electrocution" in matches[0]["question"].lower()
        print("  [Real concepts] outlet_exposed + water_near_outlet ->", matches[0]["rule"])

        # Hot surface: hot oven + child near (attr key "near" in scene_terms)
        ir_hot = build_ir(["oven_open_hot", "child_near_oven"])
        assert ir_hot is not None, "hot surface composition should succeed"
        matches = rule_engine.match(ir_hot)
        assert matches, "hot surface scene should match at least one rule"
        assert "hot_R1" in matches[0]["rule"], "real hot concepts -> hot_R1"
        assert "burn" in matches[0]["question"].lower()
        print("  [Real concepts] oven_open_hot + child_near_oven ->", matches[0]["rule"])

        # Broken glass: glass on floor + barefoot child
        ir_glass = build_ir(["glass_floor", "barefoot_near_glass"])
        assert ir_glass is not None, "broken glass composition should succeed"
        matches = rule_engine.match(ir_glass)
        assert matches, "broken glass scene should match at least one rule"
        assert "glass_R1" in matches[0]["rule"], "real broken glass concepts -> glass_R1"
        assert "cut" in matches[0]["question"].lower()
        print("  [Real concepts] glass_floor + barefoot_near_glass ->", matches[0]["rule"])

        # Fire: stove on + towel near (proximity/near from towel concept)
        ir_fire = build_ir(["stove_on", "towel_near"])
        assert ir_fire is not None, "fire composition should succeed"
        matches = rule_engine.match(ir_fire)
        assert matches, "fire scene should match at least one rule"
        assert "fire_R1" in matches[0]["rule"], "real fire concepts -> fire_R1"
        assert "ignition" in matches[0]["question"].lower()
        print("  [Real concepts] stove_on + towel_near ->", matches[0]["rule"])

        # Electrical variant: exposed wires + water near outlet -> still electrical rule
        ir_elec_variant = build_ir(["outlet_wires", "water_near_outlet"])
        assert ir_elec_variant is not None, "electrical variant composition should succeed"
        matches = rule_engine.match(ir_elec_variant)
        assert matches, "electrical variant scene should match at least one rule"
        assert "electrical_R" in matches[0]["rule"], "exposed wires + water should map to electrical chain"
        print("  [Real concepts] outlet_wires + water_near_outlet ->", matches[0]["rule"])


# =============================================================================
# Run tests
# =============================================================================

if __name__ == "__main__":
    import traceback

    test_classes = [
        TestScenicInitializer,
        TestScenicEmitterEgo,
        TestCombinedPrompt,
        TestConceptScoresBuilding,
        TestExperimentRunnerDryRun,
        TestLinterWithEgo,
        TestFailureEntryParseError,
        TestIndoorRuleMatching,
    ]

    failed = []
    passed = 0

    for test_class in test_classes:
        print(f"\n{test_class.__name__}:")
        instance = test_class()

        for method_name in dir(instance):
            if method_name.startswith("test_"):
                try:
                    getattr(instance, method_name)()
                    print(f"  ✓ {method_name}")
                    passed += 1
                except Exception as e:
                    print(f"  ✗ {method_name}: {e}")
                    traceback.print_exc()
                    failed.append(f"{test_class.__name__}.{method_name}")

    print(f"\n{'='*50}")
    print(f"Results: {passed} passed, {len(failed)} failed")

    if failed:
        print("\nFailed tests:")
        for f in failed:
            print(f"  - {f}")
        sys.exit(1)
    else:
        print("\nAll tests passed!")
        sys.exit(0)
