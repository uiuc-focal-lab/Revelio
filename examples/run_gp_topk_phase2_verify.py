#!/usr/bin/env python3
"""
Re-evaluate top-K driving compositions with Phase-2 style sampling (many VLM samples
per scene, binomial vs pooled background), matching ``run_driving_experiment.run_phase2_verification``.

**Mode A — GPR re-rank (same ranking as** ``GPThompsonSampling.export_phase2_artifacts`` **in**
``scenic_builder/hybrid_beam_gp_ts.py``): load ``hybridbeamgpthompson_state_checkpoint.pkl``,
rebuild the discrete pool, rank all rows by trained GP mean, take top ``--top-k``.

**Mode B — Artifact file:** pass ``--phase2-top-json`` (e.g. ``hybrid_gp_phase2_artifacts/gp_phase2_top10.json``).
Uses ``composition_key`` / ``predicted_failure_mean`` from the file; no checkpoint or GPR required.
Resolves each row against a freshly enumerated pool (same ``SEARCH_CONFIG`` as
``run_driving_experiment.py``) so scenes match the export.

Background rate: ``--background-rate``, or ``--candidates-jsonl``, or
``<experiment_dir>/hybridbeamgpthompson_candidates.jsonl`` (``experiment_dir`` = ``--checkpoint-dir``
or inferred from the top-JSON path).

Usage::

    python examples/run_gp_topk_phase2_verify.py \\
        --checkpoint-dir results/driving_hybrid_gp_prototype/exp_12371 \\
        --n-samples 20 --top-k 10

    python examples/run_gp_topk_phase2_verify.py \\
        --phase2-top-json results/.../hybrid_gp_phase2_artifacts/gp_phase2_top10.json \\
        --n-samples 20 --dry-run

Long CARLA + VLM runs: set ``EVAL_HTTP_TIMEOUT_SECONDS`` (default ``3600`` when using
``run_driving_experiment``'s ``SERVER_CONFIG``) so the client does not abort at 600s.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import math
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.stats import binomtest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def _load_driving_experiment_module():
    path = Path(__file__).resolve().parent / "run_driving_experiment.py"
    spec = importlib.util.spec_from_file_location("_run_driving_experiment_gp_p2", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _wilson_ci(successes: int, trials: int, z: float = 1.96) -> Tuple[float, float]:
    """Wilson score interval for binomial proportion (avoids statsmodels dependency)."""
    if trials <= 0:
        return 0.0, 0.0
    phat = successes / trials
    denom = 1.0 + z**2 / trials
    center = (phat + z**2 / (2 * trials)) / denom
    margin = (z / denom) * math.sqrt((phat * (1 - phat) + z**2 / (4 * trials)) / trials)
    return max(0.0, center - margin), min(1.0, center + margin)


def _composition_key_from_comp(comp: Dict[str, Any]) -> str:
    """Same string as ``GPThompsonSampling.export_phase2_artifacts`` / pool JSONL."""
    ids = list(comp.get("applied_base_ids", comp.get("concept_ids", [])))
    return "|".join(sorted(ids))


def _background_from_candidates_jsonl(jsonl_path: Path) -> Tuple[float, int, int]:
    """Aggregate failure rate over all valid candidate rows in JSONL."""
    if not jsonl_path.exists():
        return 0.5, 0, 0
    total_fail = 0
    total_samp = 0
    with open(jsonl_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rec.get("server_error") or rec.get("all_parse_errors"):
                continue
            n = int(rec.get("samples", 0))
            if n <= 0:
                continue
            rate = float(rec.get("rate", 0.0))
            total_fail += int(round(rate * n))
            total_samp += n
    if total_samp <= 0:
        return 0.5, 0, 0
    return total_fail / total_samp, total_fail, total_samp


def _infer_experiment_dir_from_phase2_top_json(top_json: Path) -> Path:
    """``.../exp_XXX/hybrid_gp_phase2_artifacts/gp_phase2_top10.json`` -> ``exp_XXX``."""
    if top_json.parent.name == "hybrid_gp_phase2_artifacts":
        return top_json.parent.parent
    return top_json.parent


def _load_phase2_top_json(path: Path) -> List[Dict[str, Any]]:
    with open(path, "r") as f:
        data = json.load(f)
    if isinstance(data, dict) and "top" in data:
        data = data["top"]
    if not isinstance(data, list):
        raise ValueError(f"Expected a JSON list in {path}")
    return data


def _pool_index_for_composition_key(gp, composition_key: str) -> Optional[int]:
    for i, comp in enumerate(gp._valid_compositions):
        if _composition_key_from_comp(comp) == composition_key:
            return i
    return None


def _build_proposal_from_pool_index(gp, pool_idx: int, engine):
    """Rebuild SceneProposal for a precomputed pool row (no evaluated-mask mutation)."""
    comp = gp._valid_compositions[pool_idx]
    concept_ids = comp["concept_ids"]
    applied_base_ids = comp["applied_base_ids"]
    concepts = [gp._concept_by_id[cid] for cid in concept_ids]
    ir, _ = gp._build_scene(concepts, engine)
    if ir is None:
        return None, "build_scene_failed"
    fresh_match = gp._match_rule(ir)
    if fresh_match is None:
        return None, "no_rule_match"
    proposal = gp._create_proposal(
        ir=ir,
        concepts=concepts,
        applied_ids=applied_base_ids,
        question=fresh_match["question"],
        answer=fresh_match["answer"],
        answer_option=fresh_match["answer_option"],
        rule_name=fresh_match["rule_name"],
    )
    return proposal, None


def _phase2_eval_failure_fields(pr) -> Dict[str, Any]:
    """Why ``Evaluator`` marked this proposal unusable (server vs parse vs empty response)."""
    if pr is None:
        return {
            "eval_outcome": "no_proposal_result",
            "error_message": None,
            "server_error": False,
            "all_parse_errors": False,
            "raw_n_samples": 0,
        }
    n = len(pr.sample_results)
    n_parse = sum(1 for s in pr.sample_results if s.parse_error)
    if pr.server_error:
        return {
            "eval_outcome": "server_error",
            "error_message": pr.error_message,
            "server_error": True,
            "all_parse_errors": bool(pr.all_parse_errors),
            "raw_n_samples": int(n),
            "parse_error_samples": int(n_parse),
        }
    if pr.all_parse_errors:
        first = pr.sample_results[0] if pr.sample_results else None
        return {
            "eval_outcome": "all_parse_errors_or_empty_details",
            "error_message": pr.error_message,
            "server_error": False,
            "all_parse_errors": True,
            "raw_n_samples": int(n),
            "parse_error_samples": int(n_parse),
            "first_sample_parse_error": bool(first.parse_error) if first else None,
        }
    return {"eval_outcome": "unknown", "error_message": pr.error_message}


def _usable_eval_counts(pr) -> Tuple[int, int, int]:
    """
    Tolerant Phase-2 counting:
    - keep only non-parse samples
    - return (failures_on_usable, usable_samples, parse_error_samples)
    """
    if pr is None:
        return 0, 0, 0
    usable = [s for s in pr.sample_results if not s.parse_error]
    failures = sum(1 for s in usable if not s.correct)
    parse_n = sum(1 for s in pr.sample_results if s.parse_error)
    return int(failures), int(len(usable)), int(parse_n)


def _prepare_gp_pool(search, concepts, engine) -> None:
    """Ensure GP sub-algorithm has catalog + enumerated pool."""
    gp = search._gp
    gp._concept_catalog = concepts
    gp._concept_by_id = {c.id: c for c in concepts}
    if gp.mu is None:
        gp._initialize_posterior(concepts)
    if not gp._compositions_ready:
        gp._precompute_compositions(concepts, engine)


def _top_pool_indices_by_gp_mean(gp, top_k: int) -> List[Tuple[int, float]]:
    if gp._gpr is None or not gp._valid_compositions:
        raise RuntimeError("GPR or composition pool missing; cannot rank.")
    idxs = np.arange(len(gp._valid_compositions), dtype=np.int64)
    X_pool = gp._rows_to_feature_matrix(idxs)
    mu = np.asarray(gp._gpr.predict(X_pool, return_cov=False), dtype=np.float64).ravel()
    order = np.argsort(mu)[::-1][:top_k]
    return [(int(i), float(mu[i])) for i in order]


def _resolve_background(
    args: argparse.Namespace,
    checkpoint_dir: Optional[Path],
    phase2_top_json: Optional[Path],
    logger: logging.Logger,
) -> Tuple[float, int, int]:
    if args.background_rate is not None:
        bg_rate = float(args.background_rate)
        return bg_rate, int(round(bg_rate * 1000)), 1000

    jsonl: Optional[Path] = None
    if args.candidates_jsonl:
        jsonl = Path(args.candidates_jsonl)
    elif checkpoint_dir is not None:
        cand = checkpoint_dir / "hybridbeamgpthompson_candidates.jsonl"
        if cand.exists():
            jsonl = cand
    elif phase2_top_json is not None:
        exp_dir = _infer_experiment_dir_from_phase2_top_json(phase2_top_json)
        cand = exp_dir / "hybridbeamgpthompson_candidates.jsonl"
        if cand.exists():
            jsonl = cand

    if jsonl is None:
        logger.warning(
            "No candidates JSONL found; using background_rate=0.5. "
            "Pass --background-rate or --candidates-jsonl."
        )
        return 0.5, 0, 0

    bg_rate, bg_fail, bg_samp = _background_from_candidates_jsonl(jsonl)
    return bg_rate, bg_fail, bg_samp


def _default_artifact_root(ckpt: Optional[Path], top_json_path: Optional[Path]) -> Path:
    if top_json_path is not None:
        return top_json_path.parent
    if ckpt is not None:
        return ckpt / "hybrid_gp_phase2_artifacts"
    return Path.cwd()


def _sample_rows(pr) -> List[Dict[str, Any]]:
    if pr is None:
        return []
    rows: List[Dict[str, Any]] = []
    for s in pr.sample_results:
        rows.append(
            {
                "seed": s.seed,
                "correct": bool(s.correct),
                "parse_error": bool(s.parse_error),
                "frame_path": s.frame_path,
                "vlm_response": s.vlm_response,
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="GP top-K Phase-2 style verification (driving)")
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default=None,
        help="Experiment dir with hybridbeamgpthompson_state_checkpoint.pkl (required for GPR re-rank mode)",
    )
    parser.add_argument(
        "--phase2-top-json",
        type=str,
        default=None,
        help="Path to gp_phase2_top10.json (or compatible list); uses file ranks and predicted_failure_mean",
    )
    parser.add_argument(
        "--gpr-model",
        type=str,
        default=None,
        help="Optional path to gp_final_model.pkl (GPR mode only); default tries hybrid_gp_phase2_artifacts/gp_final_model.pkl under checkpoint-dir",
    )
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--n-samples", type=int, default=20)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--candidates-jsonl",
        type=str,
        default=None,
        help="Explicit path to hybridbeamgpthompson_candidates.jsonl for background rate",
    )
    parser.add_argument(
        "--background-rate",
        type=float,
        default=None,
        help="Override background rate for binomial test",
    )
    parser.add_argument(
        "--output-json",
        type=str,
        default=None,
        help="Write results JSON to this path",
    )
    parser.add_argument(
        "--artifact-dir",
        type=str,
        default=None,
        help="Directory for full run artifacts (logs + per-sample details + summary JSON)",
    )
    args = parser.parse_args()

    run_ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    pre_ckpt: Optional[Path] = Path(args.checkpoint_dir) if args.checkpoint_dir else None
    pre_top_json: Optional[Path] = Path(args.phase2_top_json) if args.phase2_top_json else None
    artifact_root = Path(args.artifact_dir) if args.artifact_dir else _default_artifact_root(pre_ckpt, pre_top_json)
    run_dir = artifact_root / f"gp_phase2_verify_{run_ts}"
    run_dir.mkdir(parents=True, exist_ok=True)

    log_path = run_dir / "run.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s: %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(log_path),
        ],
    )
    logger = logging.getLogger("gp_topk_phase2")
    logger.info("Writing verification artifacts to %s", run_dir)

    ckpt: Optional[Path] = Path(args.checkpoint_dir) if args.checkpoint_dir else None
    top_json_path: Optional[Path] = Path(args.phase2_top_json) if args.phase2_top_json else None

    if top_json_path is None and ckpt is None:
        raise SystemExit("Provide --phase2-top-json and/or --checkpoint-dir (see --help).")

    use_artifact_top = top_json_path is not None

    if use_artifact_top and not top_json_path.exists():
        raise SystemExit(f"Missing --phase2-top-json: {top_json_path}")

    if not use_artifact_top:
        if ckpt is None:
            raise SystemExit("GPR re-rank mode requires --checkpoint-dir.")
        state_pkl = ckpt / "hybridbeamgpthompson_state_checkpoint.pkl"
        if not state_pkl.exists():
            raise SystemExit(f"Missing checkpoint: {state_pkl}")

    rde = _load_driving_experiment_module()
    stack = rde.build_driving_hybrid_eval_stack()
    concepts = stack["concepts"]
    emitter = stack["emitter"]
    kb = stack["knowledge_bank"]
    engine = stack["engine"]

    from scenic_builder.data_types import EvalRequest
    from scenic_builder.evaluator import Evaluator, MockEvaluator
    from scenic_builder.search import create_search_algorithm

    search = create_search_algorithm(
        "hybrid_beam_gp_ts",
        stack["SEARCH_CONFIG"],
        stack["rule_engine"],
        kb,
    )

    gpr_path: Optional[str] = None
    if not use_artifact_top:
        assert ckpt is not None
        if not search.load_checkpoint(ckpt):
            raise SystemExit(f"load_checkpoint failed for {ckpt}")

        gpr_path = args.gpr_model
        if gpr_path is None:
            cand = ckpt / "hybrid_gp_phase2_artifacts" / "gp_final_model.pkl"
            if cand.exists():
                gpr_path = str(cand)
        if gpr_path:
            import pickle

            with open(gpr_path, "rb") as f:
                search._gp._gpr = pickle.load(f)
            logger.info("Loaded GPR from %s", gpr_path)
        else:
            gpr_path = None

    _prepare_gp_pool(search, concepts, engine)

    bg_rate, bg_fail, bg_samp = _resolve_background(args, ckpt, top_json_path, logger)
    logger.info(
        "Background for binomial tests: %.4f (%d failures / %d samples)",
        bg_rate,
        bg_fail,
        bg_samp,
    )

    if args.dry_run:
        evaluator = MockEvaluator(
            server_config=stack["SERVER_CONFIG"],
            emitter=emitter,
            knowledge_bank=kb,
        )
    else:
        evaluator = Evaluator(
            server_config=stack["SERVER_CONFIG"],
            emitter=emitter,
            knowledge_bank=kb,
        )

    gp = search._gp
    results: List[Dict[str, Any]] = []
    source: str

    if use_artifact_top:
        assert top_json_path is not None
        rows = _load_phase2_top_json(top_json_path)
        rows = sorted(rows, key=lambda r: int(r.get("rank", 0)))
        rows = rows[: args.top_k]
        source = "phase2_top_json"

        for row in rows:
            rank = int(row.get("rank", len(results) + 1))
            composition_key = row.get("composition_key")
            if not composition_key:
                raise SystemExit(f"Row missing composition_key: {row}")
            pool_idx = _pool_index_for_composition_key(gp, composition_key)
            if pool_idx is None:
                logger.warning("No pool row for composition_key=%s (catalog/config mismatch?)", composition_key)
                results.append(
                    {
                        "rank": rank,
                        "pool_index": row.get("pool_index"),
                        "composition_key": composition_key,
                        "gp_predicted_failure_mean": float(row.get("predicted_failure_mean", 0.0)),
                        "error": "composition_not_in_pool",
                    }
                )
                continue

            file_pool = row.get("pool_index")
            if file_pool is not None and int(file_pool) != pool_idx:
                logger.warning(
                    "pool_index in file (%s) != resolved index (%s) for key %s; using resolved index",
                    file_pool,
                    pool_idx,
                    composition_key,
                )

            gp_mu = float(row.get("predicted_failure_mean", 0.0))
            proposal, err = _build_proposal_from_pool_index(gp, pool_idx, engine)
            if proposal is None:
                logger.warning("Skip pool_idx=%s: %s", pool_idx, err)
                results.append(
                    {
                        "rank": rank,
                        "pool_index": pool_idx,
                        "composition_key": composition_key,
                        "gp_predicted_failure_mean": gp_mu,
                        "error": err,
                    }
                )
                continue

            req = EvalRequest(proposals=[proposal], n_samples=args.n_samples)
            step = evaluator.evaluate(req)
            pr = step.proposal_results[0] if step.proposal_results else None
            failures, samples, parse_n = _usable_eval_counts(pr)
            if pr is None or pr.server_error or samples == 0:
                diag = _phase2_eval_failure_fields(pr)
                results.append(
                    {
                        "rank": rank,
                        "pool_index": pool_idx,
                        "gp_predicted_failure_mean": gp_mu,
                        "concept_ids": list(proposal.concept_ids),
                        "composition_key": composition_key,
                        "rule_name": proposal.rule_name,
                        "scene_artifact": proposal.artifact,
                        "sample_results": _sample_rows(pr),
                        "error": "eval_failed",
                        **diag,
                    }
                )
                logger.warning(
                    "Eval unusable rank=%s pool=%s outcome=%s msg=%s n=%s parse_err=%s",
                    rank,
                    pool_idx,
                    diag.get("eval_outcome"),
                    diag.get("error_message"),
                    diag.get("raw_n_samples"),
                    diag.get("parse_error_samples"),
                )
                continue

            rate = failures / samples if samples > 0 else 0.0
            lo, hi = _wilson_ci(failures, samples)
            pval = float(binomtest(failures, samples, bg_rate, alternative="greater").pvalue)

            results.append(
                {
                    "rank": rank,
                    "pool_index": pool_idx,
                    "gp_predicted_failure_mean": gp_mu,
                    "concept_ids": list(proposal.concept_ids),
                    "composition_key": "|".join(sorted(proposal.concept_ids)),
                    "rule_name": proposal.rule_name,
                    "scene_artifact": proposal.artifact,
                    "sample_results": _sample_rows(pr),
                    "phase2_failures": failures,
                    "phase2_samples": samples,
                    "phase2_parse_error_samples": parse_n,
                    "phase2_failure_rate": float(rate),
                    "wilson_ci_lower": float(lo),
                    "wilson_ci_upper": float(hi),
                    "binomial_p_vs_background": pval,
                    "background_rate": float(bg_rate),
                    "artifact_already_evaluated": row.get("already_evaluated"),
                }
            )
            logger.info(
                "[%d] pool=%d concepts=%s rate=%.2f%% CI=[%.2f%%,%.2f%%] p=%.4f gp_mu=%.4f",
                rank,
                pool_idx,
                proposal.concept_ids,
                100.0 * rate,
                100.0 * lo,
                100.0 * hi,
                pval,
                gp_mu,
            )
    else:
        assert ckpt is not None
        source = "gpr_pool_mean_rank"
        top_list = _top_pool_indices_by_gp_mean(gp, args.top_k)

        for rank, (pool_idx, gp_mu) in enumerate(top_list, start=1):
            proposal, err = _build_proposal_from_pool_index(gp, pool_idx, engine)
            if proposal is None:
                logger.warning("Skip pool_idx=%d: %s", pool_idx, err)
                results.append(
                    {
                        "rank": rank,
                        "pool_index": pool_idx,
                        "gp_predicted_failure_mean": gp_mu,
                        "error": err,
                    }
                )
                continue

            req = EvalRequest(proposals=[proposal], n_samples=args.n_samples)
            step = evaluator.evaluate(req)
            pr = step.proposal_results[0] if step.proposal_results else None
            failures, samples, parse_n = _usable_eval_counts(pr)
            if pr is None or pr.server_error or samples == 0:
                diag = _phase2_eval_failure_fields(pr)
                results.append(
                    {
                        "rank": rank,
                        "pool_index": pool_idx,
                        "gp_predicted_failure_mean": gp_mu,
                        "concept_ids": list(proposal.concept_ids),
                        "composition_key": "|".join(sorted(proposal.concept_ids)),
                        "rule_name": proposal.rule_name,
                        "scene_artifact": proposal.artifact,
                        "sample_results": _sample_rows(pr),
                        "error": "eval_failed",
                        **diag,
                    }
                )
                logger.warning(
                    "Eval unusable rank=%s pool=%s outcome=%s msg=%s n=%s parse_err=%s",
                    rank,
                    pool_idx,
                    diag.get("eval_outcome"),
                    diag.get("error_message"),
                    diag.get("raw_n_samples"),
                    diag.get("parse_error_samples"),
                )
                continue

            rate = failures / samples if samples > 0 else 0.0
            lo, hi = _wilson_ci(failures, samples)
            pval = float(binomtest(failures, samples, bg_rate, alternative="greater").pvalue)

            results.append(
                {
                    "rank": rank,
                    "pool_index": pool_idx,
                    "gp_predicted_failure_mean": gp_mu,
                    "concept_ids": list(proposal.concept_ids),
                    "composition_key": "|".join(sorted(proposal.concept_ids)),
                    "rule_name": proposal.rule_name,
                    "scene_artifact": proposal.artifact,
                    "sample_results": _sample_rows(pr),
                    "phase2_failures": failures,
                    "phase2_samples": samples,
                    "phase2_parse_error_samples": parse_n,
                    "phase2_failure_rate": float(rate),
                    "wilson_ci_lower": float(lo),
                    "wilson_ci_upper": float(hi),
                    "binomial_p_vs_background": pval,
                    "background_rate": float(bg_rate),
                }
            )
            logger.info(
                "[%d/%d] pool=%d concepts=%s rate=%.2f%% CI=[%.2f%%,%.2f%%] p=%.4f gp_mu=%.4f",
                rank,
                len(top_list),
                pool_idx,
                proposal.concept_ids,
                100.0 * rate,
                100.0 * lo,
                100.0 * hi,
                pval,
                gp_mu,
            )

    out: Dict[str, Any] = {
        "mode": source,
        "run_dir": str(run_dir),
        "run_log": str(log_path),
        "checkpoint_dir": str(ckpt) if ckpt else None,
        "phase2_top_json": str(top_json_path) if top_json_path else None,
        "gpr_model": gpr_path,
        "top_k": args.top_k,
        "n_samples": args.n_samples,
        "background_rate": bg_rate,
        "background_failures": bg_fail,
        "background_samples": bg_samp,
        "scenes": results,
    }

    text = json.dumps(out, indent=2)
    print(text)
    outp = Path(args.output_json) if args.output_json else (run_dir / "gp_phase2_top10_verify.json")
    outp.parent.mkdir(parents=True, exist_ok=True)
    with open(outp, "w") as f:
        f.write(text)
    logger.info("Wrote %s", outp)


if __name__ == "__main__":
    main()
