"""
Scenic Builder - Adversarial Scene Generation Framework
========================================================

A framework for finding adversarial scenes that cause VLM failures.

Architecture (Explicit Wiring):
    Concepts → Search → Emitter → Server Backend → VLM → Results

Components are explicitly wired in your experiment script:
- concepts: List of Concept instances (search space)
- rules: List of Rule instances (question generation)
- emitter: Translates SceneIR to artifact (ScenicEmitter, IndoorSafetyEmitter)
- server_config: Backend configuration (endpoint, VLM, image generator)

Quick Start:
    from scenic_builder.indoor_safety_concepts import get_indoor_safety_concepts
    from scenic_builder.indoor_safety_rules import INDOOR_SAFETY_RULES
    from scenic_builder.indoor_safety_emitter import IndoorSafetyEmitter
    from scenic_builder import ExperimentRunner, ServerConfig, SearchConfig

    runner = ExperimentRunner(
        concepts=get_indoor_safety_concepts(),
        rules=INDOOR_SAFETY_RULES,
        emitter=IndoorSafetyEmitter(),
        server_config=ServerConfig(endpoint="http://localhost:8000/run_scenic_eval"),
        search_config=SearchConfig(max_iterations=50),
    )
    result = runner.run()

For more examples, see examples/run_indoor_safety_experiment.py
"""

# =============================================================================
# Core Data Types
# =============================================================================
from .data_types import (
    # Evaluation types
    SceneProposal,
    EvalRequest,
    SampleResult,
    ConceptScore,
    ProposalResult,
    StepResult,
    # Search result types
    SearchResult,
    VerifiedCandidate,
    ExperimentResult,
    # Configuration types
    SearchConfig,
    VerificationConfig,
    ServerConfig,
)

# =============================================================================
# Search Algorithms
# =============================================================================
from .search import (
    SearchAlgorithm,
    RandomSearch,
    BeamSearch,
    create_search_algorithm,
)
from .hybrid_beam_gp_ts import HybridBeamGPThompson, GPThompsonSampling

# =============================================================================
# Knowledge Bank
# =============================================================================
from .knowledge_bank import KnowledgeBank, RunningMean

# =============================================================================
# Evaluator
# =============================================================================
from .evaluator import Evaluator, MockEvaluator

# =============================================================================
# Experiment Runner
# =============================================================================
from .experiment_runner import (
    ExperimentRunner,
    ConfigurationError,
    ServerUnreachableError,
)

# =============================================================================
# Scene System
# =============================================================================
from .unified_scene_system import (
    # Core types
    SceneIR,
    Entity,
    Concept,
    Range,
    # Rules
    Rule,
    RuleEngine,
    # Composition
    ApplyResult,
    CompositionEngine,
    Linter,
    # Emitters
    Emitter,
)

# =============================================================================
# Emitters (domain-specific)
# =============================================================================
from .indoor_safety_emitter import IndoorSafetyEmitter
from .scenic_emitter import ScenicEmitter, ScenicInitializer

# =============================================================================
# Public API
# =============================================================================
__all__ = [
    # Main entry point
    "ExperimentRunner",
    # Errors
    "ConfigurationError",
    "ServerUnreachableError",
    # Data types
    "SceneProposal",
    "EvalRequest",
    "ProposalResult",
    "StepResult",
    "SearchResult",
    "ExperimentResult",
    "VerifiedCandidate",
    # Configuration
    "SearchConfig",
    "VerificationConfig",
    "ServerConfig",
    # Search
    "SearchAlgorithm",
    "RandomSearch",
    "BeamSearch",
    "create_search_algorithm",
    "HybridBeamGPThompson",
    "GPThompsonSampling",
    # Knowledge tracking
    "KnowledgeBank",
    # Evaluation
    "Evaluator",
    "MockEvaluator",
    # Scene system
    "SceneIR",
    "Entity",
    "Concept",
    "Rule",
    "RuleEngine",
    "CompositionEngine",
    "Emitter",
    "ApplyResult",
    # Emitters
    "IndoorSafetyEmitter",
    "ScenicEmitter",
]
