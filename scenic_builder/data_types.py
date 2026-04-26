"""Core data types for the adversarial scene generation system."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from scenic_builder.unified_scene_system import Concept, SceneIR


@dataclass
class SceneProposal:
    """A (scene, question) pair to evaluate."""
    scene_ir: "SceneIR"
    concept_ids: List[str]
    concept_map: Dict[str, "Concept"]
    question: str
    expected_answer: str
    expected_answer_option: str  # The letter option (A/B/C/D)
    rule_name: str
    artifact: Optional[str] = None


@dataclass
class EvalRequest:
    """Batch of proposals to evaluate."""
    proposals: List[SceneProposal]
    n_samples: int = 5


@dataclass
class SampleResult:
    """Result from one stochastic sample."""
    correct: bool
    vlm_response: str
    parse_error: bool = False
    seed: Optional[int] = None
    frame_path: Optional[str] = None


@dataclass
class ConceptScore:
    """Understanding score for one concept's pos/neg statements."""
    concept_id: str
    pos_correct: int = 0
    pos_total: int = 0
    neg_correct: int = 0
    neg_total: int = 0

    @property
    def accuracy(self) -> float:
        total = self.pos_total + self.neg_total
        return (self.pos_correct + self.neg_correct) / total if total else 1.0

    @property
    def failure_rate(self) -> float:
        return 1.0 - self.accuracy


@dataclass
class ProposalResult:
    """Aggregated result for one SceneProposal over N samples."""
    proposal: SceneProposal
    mean_failure: float
    variance: float
    n_samples: int
    sample_results: List[SampleResult] = field(default_factory=list)
    concept_scores: Dict[str, ConceptScore] = field(default_factory=dict)
    server_error: bool = False
    all_parse_errors: bool = False
    error_message: Optional[str] = None


@dataclass
class StepResult:
    """Result of evaluating one EvalRequest."""
    proposal_results: List[ProposalResult]

    @property
    def best_failure(self) -> float:
        valid = [r.mean_failure for r in self.proposal_results
                 if not r.server_error and not r.all_parse_errors]
        return max(valid) if valid else 0.0

    @property
    def best_proposal(self) -> Optional[ProposalResult]:
        valid = [r for r in self.proposal_results
                 if not r.server_error and not r.all_parse_errors]
        return max(valid, key=lambda r: r.mean_failure) if valid else None

    @property
    def all_failed(self) -> bool:
        return all(r.server_error or r.all_parse_errors for r in self.proposal_results)


@dataclass
class SearchResult:
    """Result from Phase 1 search."""
    candidates: List[ProposalResult]
    history: List[StepResult]
    iterations: int
    knowledge_bank_summary: Dict[str, Any] = field(default_factory=dict)


@dataclass
class VerifiedCandidate:
    """A candidate that passed Phase 2 statistical verification."""
    proposal: SceneProposal
    mean_failure: float
    p_value: float
    baseline_failure: float


@dataclass
class ExperimentResult:
    """Final result of the full experiment."""
    search_result: SearchResult
    verified_candidates: List[VerifiedCandidate]
    baseline_failure: Optional[float] = None
    knowledge_bank_summary: Dict[str, Any] = field(default_factory=dict)
    comprehensive: Optional[Dict[str, Any]] = None  # Full stats with all p-values


@dataclass
class SearchConfig:
    """Configuration for search algorithms.

    Uses ADD-only search: concepts are only added, never removed or modified.
    The state space forms a DAG, preventing cycles and redundant evaluation.
    """
    # Budget control
    max_scenes: int = 200  # Total scenes (compositions) to evaluate
    n_samples: int = 5     # VLM samples per scene (phase 1)
    top_k: int = 10        # Top candidates for phase 2 verification
    phase2_samples: int = 20  # VLM samples per top-k scene (phase 2)
    seed: Optional[int] = None

    # Hybrid beam → GP-Thompson (scenic_builder.hybrid_beam_gp_ts): beam Phase-1
    # evaluations before switching to GP Thompson on the discrete pool.
    # Should be <= max_scenes. If >= max_scenes, the GP phase never runs.
    beam_phase_scenes: int = 100

    # Beam search - tuned for 200 scene budget (exploit > explore)
    beam_width: int = 3          # Narrow beam for focused exploitation
    max_depth: int = 4           # Max concepts per composition
    probes_per_state: int = 5    # Concepts to try per beam state
    diversity_lambda: float = 0.3  # Low diversity = more exploitation (0=greedy, 1=max diversity)
    init_beam_multiplier: int = 2  # Initial beam = multiplier * beam_width, then MMR selects


@dataclass
class VerificationConfig:
    """Configuration for Phase 2 verification (deprecated - use SearchConfig)."""
    enabled: bool = True
    n_samples: int = 20  # Updated default
    baseline_scenes: int = 30
    significance_level: float = 0.05


@dataclass
class SceneStats:
    """Statistical results for one scene."""
    concept_ids: List[str]
    rule_name: str
    failures: int
    samples: int
    rate: float
    binomial_p: float
    fisher_p: float


@dataclass
class Phase1Summary:
    """Summary statistics for phase 1 (all scenes)."""
    total_scenes: int
    total_samples: int
    background_rate: float
    # Counts at different thresholds
    significant_p05_binomial: int
    significant_p01_binomial: int
    significant_p001_binomial: int
    significant_p05_fisher: int
    significant_p01_fisher: int
    significant_p001_fisher: int
    significant_fdr05_binomial: int
    significant_fdr05_fisher: int


@dataclass
class Phase2SceneStats(SceneStats):
    """Extended stats for phase 2 scenes (includes phase 1 data)."""
    phase1_failures: int = 0
    phase1_samples: int = 0
    phase1_rate: float = 0.0
    mannwhitney_stat: Optional[float] = None
    mannwhitney_p: Optional[float] = None


@dataclass
class Phase2Summary:
    """Summary statistics for phase 2 (top-k verification)."""
    scenes_tested: int
    # Counts at different thresholds
    verified_p05_binomial: int
    verified_p01_binomial: int
    verified_p001_binomial: int
    verified_p05_fisher: int
    verified_p01_fisher: int
    verified_p001_fisher: int
    verified_fdr05_binomial: int
    verified_fdr05_fisher: int


@dataclass
class ComprehensiveResults:
    """Full experiment results with all statistics."""
    config: Dict[str, Any]
    background: Dict[str, Any]  # {total_failures, total_samples, rate}
    phase1: Dict[str, Any]  # {summary: Phase1Summary, scenes: List[SceneStats]}
    phase2: Dict[str, Any]  # {summary: Phase2Summary, scenes: List[Phase2SceneStats]}
    algorithm_name: str
    timestamp: str


@dataclass
class ServerConfig:
    """
    Configuration for the evaluation server/backend.

    backend must match emitter type:
    - 'carla' expects ScenicEmitter
    - 'image_generator' expects TabletopEmitter

    Note: GPU device assignment is handled by the server at startup.
    Configure server with VLM_DEVICES and IMAGE_GEN_DEVICES env vars.
    """
    endpoint: str = "http://localhost:8000/run_scenic_eval"
    backend: str = "image_generator"

    # VLM settings
    llm_name: str = "hf:google/gemma-3-4b-it"
    vlm_quantization: str = "fp16"  # 'fp16', 'int8', or 'int4' for 4-bit
    thinking_level: str = "minimal"  # Gemini 3: 'minimal', 'low', 'medium', 'high'
    max_new_tokens: int = 128
    output_root: str = "runs"

    # Image generator backend
    image_generator: str = "placeholder"
    image_generator_model: Optional[str] = None

    # CARLA backend
    carla_rpc_port: int = 2000
    carla_image: str = "carlasim/carla:0.9.12"
    carla_name: str = "carla-sim"

    # Client-side HTTP read timeout for POST /run_scenic_eval (CARLA + many VLM samples can exceed 10 min).
    eval_http_timeout_seconds: float = 600.0

    # Search algorithm name — logged to server_request.log per run
    algorithm: Optional[str] = None

    def get_expected_emitter_type(self) -> str:
        """Get expected emitter type for backend. Returns 'unknown' to skip validation for image_generator."""
        # image_generator backend accepts multiple emitters (IndoorSafetyEmitter, etc.)
        return {"carla": "ScenicEmitter", "image_generator": "unknown"}.get(self.backend, "unknown")
