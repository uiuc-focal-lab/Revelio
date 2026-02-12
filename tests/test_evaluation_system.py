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

    def test_old_failure_entry_without_parse_error_is_bug(self):
        """Demonstrates the bug: failure entries WITHOUT parse_error field
        would be treated as genuine VLM failures. This is what we fixed."""
        # Simulate OLD behavior (no parse_error field in failure entry)
        response = {
            "details": [{
                "seed": 42,
                "status": "scenic_crash",
                "error": "crash",
                "raw_response": "",
                "kept_frame": None,
                # NO parse_error field — old buggy behavior
            }]
        }
        result = self._aggregate(response)
        # Without parse_error field, d.get("parse_error", False) returns False
        # so all_parse_errors = any([False]) = False
        # and the crash gets counted as correct=False (genuine VLM failure)
        assert result.all_parse_errors == False  # Bug: should be True
        assert result.mean_failure == 1.0  # Bug: crash counted as 100% failure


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
