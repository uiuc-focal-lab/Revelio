"""Ablation runner for the driving experiment.

Wraps `examples/run_driving_experiment.py` with CLI overrides for the three
SearchConfig knobs we vary in the appendix:
    --beam-width N          (default 5)
    --beam-phase-scenes N   (default 100; for hybrid_beam_gp_ts)
    --n-samples N           (default 5)
    --max-scenes N          (default 200)
    --algorithms a,b,...    (default "beam,hybrid_beam_gp_ts")
    --output-tag SLUG       (appended to results dir name to keep ablations isolated)

Other env vars (VLM_MODEL, THINKING_LEVEL, SERVER_PORT, CARLA_PORT, ...) are read
from the environment exactly as `examples/run_driving_experiment.py` does.

Usage:
    # §A.1 beam width β=1 (greedy)
    THINKING_LEVEL=medium VLM_MODEL=gemini:gemini-3-flash-preview \\
      python run_driving_ablation.py --beam-width 1 --algorithms beam --output-tag bw1

    # §A.2 GPTS phase budget B_BS=250  (=> beam_phase_scenes=50, since B = scenes*samples)
    THINKING_LEVEL=medium VLM_MODEL=gemini:gemini-3-flash-preview \\
      python run_driving_ablation.py --beam-phase-scenes 50 --algorithms hybrid_beam_gp_ts --output-tag gpts_b250

    # §A.3 n_obs=10 with reduced scene budget so total inferences stays at 1000
    THINKING_LEVEL=medium VLM_MODEL=gemini:gemini-3-flash-preview \\
      python run_driving_ablation.py --n-samples 10 --max-scenes 100 \\
        --algorithms beam,hybrid_beam_gp_ts --output-tag nobs10
"""
from __future__ import annotations
import argparse
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--beam-width", type=int, default=None)
    parser.add_argument("--beam-phase-scenes", type=int, default=None)
    parser.add_argument("--n-samples", type=int, default=None)
    parser.add_argument("--max-scenes", type=int, default=None)
    parser.add_argument("--algorithms", type=str, default=None,
                        help="Comma-separated list, e.g. 'beam' or 'beam,hybrid_beam_gp_ts'")
    parser.add_argument("--output-tag", type=str, required=True,
                        help="Slug appended to results dir (avoid clobbering main runs)")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--no-skip-phase2", action="store_true",
                        help="Run Phase 2 (default: skipped)")
    args = parser.parse_args()

    # Load the experiment module — it reads env vars at import time and builds SEARCH_CONFIG
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "rde", REPO / "examples" / "run_driving_experiment.py")
    rde = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rde)
    from dataclasses import replace

    # Apply CLI overrides to SEARCH_CONFIG
    overrides = {}
    if args.beam_width is not None:        overrides["beam_width"] = args.beam_width
    if args.beam_phase_scenes is not None: overrides["beam_phase_scenes"] = args.beam_phase_scenes
    if args.n_samples is not None:         overrides["n_samples"] = args.n_samples
    if args.max_scenes is not None:        overrides["max_scenes"] = args.max_scenes
    if overrides:
        rde.SEARCH_CONFIG = replace(rde.SEARCH_CONFIG, **overrides)
        print(f"[ablation] SEARCH_CONFIG overrides: {overrides}")

    # Override ALGORITHMS
    if args.algorithms:
        rde.ALGORITHMS = [a.strip() for a in args.algorithms.split(",") if a.strip()]
        print(f"[ablation] ALGORITHMS = {rde.ALGORITHMS}")

    # Re-route results dir to keep ablations isolated
    rde.RESULTS_DIR = Path(str(rde.RESULTS_DIR) + f"_ablation_{args.output_tag}")
    print(f"[ablation] RESULTS_DIR = {rde.RESULTS_DIR}")
    rde.RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Hand off to main(). Translate our flags into argv for its argparse.
    fake_argv = ["run_driving_experiment.py"]
    if args.dry_run: fake_argv.append("--dry-run")
    if args.no_skip_phase2: fake_argv.append("--no-skip-phase2")
    sys.argv = fake_argv
    rde.main()


if __name__ == "__main__":
    main()
