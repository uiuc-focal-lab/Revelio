#!/usr/bin/env python
"""
Tabletop VLM Evaluation Experiment

Usage:
    uvicorn scenic_eval.server:app --port 8000  # Start server
    python examples/run_tabletop_experiment.py --max-iterations 20
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from scenic_builder.tabletop_concepts import get_tabletop_concepts
from scenic_builder.tabletop_rules import TABLETOP_RULES
from scenic_builder.tabletop_emitter import TabletopEmitter
from scenic_builder import ExperimentRunner, ServerConfig, SearchConfig, VerificationConfig


def main():
    parser = argparse.ArgumentParser(description="Run tabletop VLM experiment")
    parser.add_argument("--endpoint", default="http://localhost:8000/run_scenic_eval")
    parser.add_argument("--model", default="google/gemma-3-4b-it")
    parser.add_argument("--algorithm", choices=["beam", "random"], default="beam")
    parser.add_argument("--max-iterations", type=int, default=20)
    parser.add_argument("--n-samples", type=int, default=5)
    parser.add_argument("--image-generator", default="placeholder",
                        choices=["placeholder", "dalle3", "gemini", "stable-diffusion"])
    parser.add_argument("--no-verification", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    # Components (customize here)
    concepts = get_tabletop_concepts()  # e.g., [c for c in concepts if "knife" in c.id]
    rules = TABLETOP_RULES
    emitter = TabletopEmitter()

    server_config = ServerConfig(
        endpoint=args.endpoint,
        backend="image_generator",
        llm_name=f"hf:{args.model}" if not args.model.startswith("hf:") else args.model,
        image_generator=args.image_generator,
    )
    search_config = SearchConfig(
        max_iterations=args.max_iterations,
        n_samples=args.n_samples,
        seed=args.seed,
    )
    verification_config = VerificationConfig(enabled=not args.no_verification)

    print(f"\nConcepts: {len(concepts)} | Rules: {len(rules)} | Algo: {args.algorithm}\n")

    runner = ExperimentRunner(
        concepts=concepts,
        rules=rules,
        emitter=emitter,
        server_config=server_config,
        search_config=search_config,
        verification_config=verification_config,
        algorithm=args.algorithm,
    )
    result = runner.run()

    # Results
    print(f"\n--- Results ({result.search_result.iterations} iterations) ---")

    if result.search_result.candidates:
        print("\nTop candidates:")
        for i, c in enumerate(result.search_result.candidates[:5], 1):
            print(f"  {i}. {c.mean_failure:.1%} - {c.proposal.concept_ids}")

    if result.verified_candidates:
        print(f"\nVerified ({len(result.verified_candidates)}):")
        for vc in result.verified_candidates[:3]:
            print(f"  {vc.mean_failure:.1%} (p={vc.p_value:.4f}) - {vc.proposal.concept_ids}")

    kb = result.knowledge_bank_summary
    if kb.get("top_vulnerabilities"):
        print("\nTop vulnerabilities:")
        for v in kb["top_vulnerabilities"][:3]:
            print(f"  {v['concept_id']}: {v['vulnerability']:.1%}")


if __name__ == "__main__":
    main()
