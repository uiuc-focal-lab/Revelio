#!/usr/bin/env python
"""
Prototype: driving domain Phase-1 search with hybrid_beam_gp_ts only.

Runs beam for ``beam_phase_scenes`` evaluations, then GP Thompson sampling on
the discrete composition pool (see scenic_builder/hybrid_beam_gp_ts.py).

Requires scikit-learn for the GP phase:
    pip install scikit-learn

This script talks to the same eval server as run_driving_experiment.py (not --dry-run).
The client uses ``http://localhost:{SERVER_PORT}/run_scenic_eval`` (default port 12345), which
targets the same process as ``uvicorn ... --port 12345`` showing ``127.0.0.1`` — ensure
``SERVER_PORT`` matches your uvicorn port.

By default, **search parameters match** ``run_driving_experiment.py`` ``SEARCH_CONFIG`` (same beam
width, depth, probes, etc. as a working beam run), plus ``beam_phase_scenes`` for the hybrid.
Use ``--compact`` for a smaller, faster-to-iterate beam configuration.

If the server is down, startup will fail with ServerUnreachableError.

If Phase 1 reports **0 scenes**, beam search could not find any single-concept scene that
both builds in the composition engine and matches a rule (same as full driving experiment).
That usually means CARLA + server are not running, the endpoint is wrong, or the mock/dry
path does not produce rule matches. Check logs for ``No valid initial concept found`` /
INIT SKIP lines.

Usage:
    # Dry run (no CARLA / no server)
    python examples/run_driving_hybrid_gp_prototype.py --dry-run

    # Live run (same server env as run_driving_experiment.py)
    GOOGLE_API_KEYS="..." CARLA_GPU=0 uvicorn scenic_eval.server:app --port 12345
    python examples/run_driving_hybrid_gp_prototype.py

Environment (same defaults as run_driving_experiment.py):
    SERVER_PORT, CARLA_PORT, THINKING_LEVEL, VLM_MODEL, OUTPUT_ROOT
"""

from __future__ import annotations

import importlib.util
import json
import logging
import random
import sys
from dataclasses import replace
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def _load_driving_experiment_module():
    """Load run_driving_experiment.py as a module (reuse concepts, rules, server config)."""
    path = Path(__file__).resolve().parent / "run_driving_experiment.py"
    spec = importlib.util.spec_from_file_location("_run_driving_experiment_proto", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Prototype: hybrid_beam_gp_ts on driving domain (Phase 1 only)")
    parser.add_argument("--dry-run", action="store_true", help="Mock evaluator (no server)")
    parser.add_argument("--no-checkpoint", action="store_true", help="Disable checkpoint directory")
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default=None,
        help="Existing checkpoint directory to resume from (overrides timestamped default)",
    )
    parser.add_argument("--max-scenes", type=int, default=None, help="Override SearchConfig.max_scenes")
    parser.add_argument(
        "--beam-phase-scenes",
        type=int,
        default=None,
        help="Override SearchConfig.beam_phase_scenes (beam budget before GP)",
    )
    parser.add_argument("--beam-width", type=int, default=None, help="Override SearchConfig.beam_width") 
    parser.add_argument(
        "--compact",
        action="store_true",
        help="Use smaller beam settings (not the same as run_driving_experiment.py)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Global random seed for reproducible reruns (python/numpy/torch + SearchConfig.seed)",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")

    try:
        import importlib

        importlib.import_module("sklearn")
    except ImportError:
        print(
            "ERROR: scikit-learn is required for hybrid_beam_gp_ts. Install with:\n"
            "  pip install scikit-learn",
            file=sys.stderr,
        )
        sys.exit(1)

    rde = _load_driving_experiment_module()
    from scenic_builder.data_types import SearchConfig, VerificationConfig
    from scenic_builder import ExperimentRunner
    import numpy as np
    import torch

    # Global seed for reproducibility across sampling paths.
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    concepts = rde.get_driving_concepts()
    rules = rde.RULES_EXT
    emitter = rde.ScenicEmitter()

    logging.info(f"[hybrid_proto] loaded {len(concepts)} concepts, {len(rules)} rules")
    logging.info(f"[hybrid_proto] concepts: {[c.id for c in concepts]}")
    logging.info(f"[hybrid_proto] rules: {[r.name for r in rules]}")

    base = rde.SEARCH_CONFIG
    if args.compact:
        max_scenes = args.max_scenes if args.max_scenes is not None else 48
        beam_phase = args.beam_phase_scenes if args.beam_phase_scenes is not None else max(8, max_scenes // 3)
        search_config = SearchConfig(
            max_scenes=max_scenes,
            n_samples=base.n_samples,
            top_k=min(5, base.top_k),
            phase2_samples=base.phase2_samples,
            seed=args.seed,
            beam_phase_scenes=beam_phase,
            beam_width=3,
            max_depth=4,
            probes_per_state=8,
            diversity_lambda=0.4,
            init_beam_multiplier=2,
        )
    else:
        max_scenes = args.max_scenes if args.max_scenes is not None else base.max_scenes
        beam_phase = (
            args.beam_phase_scenes
            if args.beam_phase_scenes is not None
            else base.beam_phase_scenes
        )
        if beam_phase > max_scenes:
            beam_phase = max_scenes
        search_config = replace(
            base,
            max_scenes=max_scenes,
            beam_phase_scenes=beam_phase,
            seed=args.seed,
        )
        beam_width = args.beam_width if args.beam_width is not None else base.beam_width
        search_config = replace(
            search_config,
            beam_width=beam_width,
        )

    results_dir = Path("results/driving_hybrid_gp_prototype")
    results_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if args.no_checkpoint:
        checkpoint_dir = None
    elif args.checkpoint_dir:
        checkpoint_dir = Path(args.checkpoint_dir)
    else:
        checkpoint_dir = results_dir / f"experiment_{timestamp}"
    if checkpoint_dir:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print("DRIVING HYBRID (beam → GP Thompson) — PROTOTYPE")
    print(f"{'='*60}")
    print(f"Algorithm: hybrid_beam_gp_ts")
    print(f"Search: {'compact' if args.compact else 'same as run_driving_experiment.py SEARCH_CONFIG'}")
    print(f"max_scenes={search_config.max_scenes}, beam_phase_scenes={search_config.beam_phase_scenes}")
    print(f"seed={args.seed}")
    print(f"Endpoint: {rde.SERVER_CONFIG.endpoint}")
    print(f"Model: {rde.SERVER_CONFIG.llm_name} (thinking={rde.THINKING_LEVEL})")
    if checkpoint_dir:
        print(f"Checkpoint: {checkpoint_dir}")
    if args.dry_run:
        print("MODE: dry-run")

    runner = ExperimentRunner(
        concepts=concepts,
        rules=rules,
        emitter=emitter,
        server_config=rde.SERVER_CONFIG,
        search_config=search_config,
        verification_config=VerificationConfig(enabled=False),
        algorithm="hybrid_beam_gp_ts",
        dry_run=args.dry_run,
        checkpoint_dir=str(checkpoint_dir) if checkpoint_dir else None,
    )

    result = runner.run()

    comp = result.comprehensive or {}
    p1 = comp.get("phase1", {}).get("summary", {})
    bg = comp.get("background", {})

    print(f"\n{'='*60}")
    print("PHASE 1 SUMMARY")
    print(f"{'='*60}")
    print(f"Scenes evaluated: {p1.get('total_scenes', 0)}")
    print(f"Background rate (this run): {bg.get('rate', 0):.1%} ({bg.get('total_failures', 0)}/{bg.get('total_samples', 0)} samples)")

    n_scenes = int(p1.get("total_scenes", 0) or 0)
    n_cand = len(result.search_result.candidates)

    out_path = results_dir / f"prototype_{timestamp}.json"
    payload = {
        "timestamp": timestamp,
        "algorithm": "hybrid_beam_gp_ts",
        "config": {
            "max_scenes": search_config.max_scenes,
            "beam_phase_scenes": search_config.beam_phase_scenes,
            "n_samples": search_config.n_samples,
            "beam_width": search_config.beam_width,
            "max_depth": search_config.max_depth,
            "seed": args.seed,
        },
        "phase1_summary": p1,
        "background": bg,
        "num_candidates": len(result.search_result.candidates),
        "iterations": result.search_result.iterations,
    }
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"\nWrote {out_path}")

    top_rates = sorted(
        (pr.mean_failure for pr in result.search_result.candidates if not pr.server_error),
        reverse=True,
    )[:10]
    if top_rates:
        print(f"Top failure rates (up to 10): {[f'{r:.0%}' for r in top_rates]}")

    if n_scenes == 0 and n_cand == 0:
        print(
            "\n*** No scenes were evaluated (exit code 1). Common causes:\n"
            "  - Eval server not running, or SERVER_PORT does not match uvicorn --port (client uses localhost, same as 127.0.0.1).\n"
            "  - Beam init: no concept produced a valid scene + rule match (see INFO logs: INIT SKIP).\n"
            "  - For a quick smoke test without CARLA/server: add --dry-run (may still yield 0 if rules never match).\n"
        )
        sys.exit(1)


if __name__ == "__main__":
    main()
