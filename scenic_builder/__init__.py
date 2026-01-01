"""
Scenic Builder - Adversarial Scene Generation Framework
========================================================

A framework for finding adversarial scenes that cause VLM failures.

Architecture (Explicit Wiring):
    Concepts → Search → Emitter → Server Backend → VLM → Results

Components are explicitly wired in your experiment script:
- concepts: List of Concept instances (search space)
- rules: List of Rule instances (question generation)
- emitter: Translates SceneIR to artifact (ScenicEmitter, TabletopEmitter)
- server_config: Backend configuration (endpoint, VLM, image generator)

Quick Start:
    from scenic_builder.tabletop_concepts import get_tabletop_concepts
    from scenic_builder.tabletop_rules import TABLETOP_RULES
    from scenic_builder.tabletop_emitter import TabletopEmitter
    from scenic_builder import ExperimentRunner, ServerConfig, SearchConfig

    runner = ExperimentRunner(
        concepts=get_tabletop_concepts(),
        rules=TABLETOP_RULES,
        emitter=TabletopEmitter(),
        server_config=ServerConfig(endpoint="http://localhost:8000/run_scenic_eval"),
        search_config=SearchConfig(max_iterations=50),
    )
    result = runner.run()

For more examples, see examples/run_tabletop_experiment.py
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
from .tabletop_emitter import TabletopEmitter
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
    "TabletopEmitter",
    "ScenicEmitter",
]
