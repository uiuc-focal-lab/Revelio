#!/usr/bin/env python3
"""
Analyze per-concept scores, lift, and knowledge bank metrics from experiment results.

Extracts data from two sources:
1. JSONL candidates (if concept_scores field present — minimal experiment onward)
2. vlm.log files (fallback for older experiments without concept_scores in JSONL)

Outputs:
- Per-concept atomic vulnerability (perception accuracy from statements)
- Per-concept decision failure rate (how often scenes with this concept fail)
- Pairwise failure rates and lift (synergistic failures)
- Perception vs reasoning analysis
"""

import argparse
import glob
import itertools
import json
import os
import pickle
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path


def load_candidates_from_jsonl(jsonl_path):
    """Load candidates from JSONL file."""
    candidates = []
    with open(jsonl_path) as f:
        for line in f:
            candidates.append(json.loads(line))
    return candidates


def extract_concept_scores_from_vlm_logs(runs_dir, run_range=None):
    """Extract per-concept scores from vlm.log files.

    Returns list of dicts with keys: concept_ids, rate, concept_scores
    """
    dirs = sorted(glob.glob(f"{runs_dir}/scenic_*"))
    if run_range:
        dirs = dirs[run_range[0]:run_range[1]]

    results = []
    for d in dirs:
        vlm_log = os.path.join(d, "vlm.log")
        if not os.path.exists(vlm_log) or os.path.getsize(vlm_log) == 0:
            continue
        with open(vlm_log) as f:
            content = f.read()

        correct = content.count("CORRECT")
        wrong = content.count("WRONG")
        parse_err = content.count("PARSE_ERROR")
        total = correct + wrong + parse_err
        if total == 0:
            continue

        failure_rate = (wrong + parse_err) / total

        # Parse concept scores: "concept_id: pos=X/Y, neg=X/Y, score=Z%"
        concept_scores = {}
        for m in re.finditer(
            r"  (\S+): pos=(\d+)/(\d+), neg=(\d+)/(\d+), score=([\d.]+)%",
            content,
        ):
            cid = m.group(1)
            concept_scores[cid] = {
                "pos_correct": int(m.group(2)),
                "pos_total": int(m.group(3)),
                "neg_correct": int(m.group(4)),
                "neg_total": int(m.group(5)),
                "accuracy": float(m.group(6)) / 100.0,
            }

        results.append({
            "concept_ids": list(concept_scores.keys()),
            "rate": failure_rate,
            "concept_scores": concept_scores,
        })
    return results


def analyze_experiment(candidates, label=""):
    """Analyze a list of candidate dicts with concept_scores."""
    valid = [c for c in candidates
             if not c.get("server_error") and not c.get("all_parse_errors")]

    if not valid:
        print(f"  No valid candidates for {label}")
        return {}

    # --- Per-concept atomic vulnerability (from statement accuracy) ---
    concept_atomic = defaultdict(list)  # concept -> list of accuracies
    # --- Per-concept decision failure rate ---
    concept_decision = defaultdict(list)  # concept -> list of scene failure rates
    # --- Pairwise decision failure ---
    pair_failure = defaultdict(list)  # frozenset pair -> list of scene failure rates
    # --- Single concept decision failure ---
    single_failure = defaultdict(list)

    for c in valid:
        rate = c["rate"]
        cids = c.get("concept_ids", [])
        cs = c.get("concept_scores", {})

        for cid in cids:
            concept_decision[cid].append(rate)
            single_failure[cid].append(rate)
            if cid in cs:
                concept_atomic[cid].append(cs[cid]["accuracy"])

        for pair in itertools.combinations(sorted(cids), 2):
            pair_failure[frozenset(pair)].append(rate)

    results = {
        "label": label,
        "n_valid": len(valid),
        "concept_atomic": {},
        "concept_decision": {},
        "lifts": [],
    }

    # --- Print atomic vulnerability ---
    print(f"\n{'='*80}")
    print(f"  {label} — Per-Concept Analysis ({len(valid)} valid candidates)")
    print(f"{'='*80}")

    print(f"\n  {'Concept':>25} {'Percep Acc':>10} {'Percep Vuln':>11} "
          f"{'Dec Fail':>10} {'N(percep)':>9} {'N(dec)':>7}")
    print(f"  {'-'*73}")

    # Combine and sort by decision failure rate
    all_concepts = set(concept_atomic.keys()) | set(concept_decision.keys())
    rows = []
    for cid in sorted(all_concepts):
        acc = statistics.mean(concept_atomic[cid]) if cid in concept_atomic else None
        vuln = (1 - acc) if acc is not None else None
        dec_fail = statistics.mean(concept_decision[cid]) if cid in concept_decision else 0
        n_percep = len(concept_atomic.get(cid, []))
        n_dec = len(concept_decision.get(cid, []))
        rows.append((cid, acc, vuln, dec_fail, n_percep, n_dec))
        results["concept_atomic"][cid] = {
            "perception_accuracy": acc,
            "perception_vulnerability": vuln,
            "decision_failure_rate": dec_fail,
            "n_perception": n_percep,
            "n_decision": n_dec,
        }

    rows.sort(key=lambda x: x[3], reverse=True)
    for cid, acc, vuln, dec_fail, n_percep, n_dec in rows:
        acc_s = f"{acc*100:5.1f}%" if acc is not None else "  N/A"
        vuln_s = f"{vuln*100:5.1f}%" if vuln is not None else "   N/A"
        print(f"  {cid:>25} {acc_s:>10} {vuln_s:>11} {dec_fail*100:9.1f}% {n_percep:>9} {n_dec:>7}")

    # --- Perception vs Reasoning classification ---
    print(f"\n  Perception vs Reasoning Failure Classification:")
    print(f"  {'Concept':>25} {'Type':>15} {'Percep Vuln':>11} {'Dec Fail':>10}")
    print(f"  {'-'*63}")
    for cid, acc, vuln, dec_fail, n_percep, n_dec in rows:
        if vuln is None or n_percep < 3:
            continue
        if vuln > 0.3 and dec_fail > 0.2:
            ftype = "BOTH"
        elif vuln > 0.3:
            ftype = "PERCEPTION"
        elif dec_fail > 0.2:
            ftype = "REASONING"
        else:
            ftype = "ok"
        if ftype != "ok":
            vuln_s = f"{vuln*100:.1f}%"
            print(f"  {cid:>25} {ftype:>15} {vuln_s:>11} {dec_fail*100:9.1f}%")

    # --- Top lifts ---
    print(f"\n  Top 15 Pairwise Lifts:")
    print(f"  {'Concept A':>22} {'Concept B':>22} {'P(F|A∪B)':>10} "
          f"{'P(F|A)':>8} {'P(F|B)':>8} {'Lift':>8} {'N':>5}")
    print(f"  {'-'*78}")

    lifts = []
    for pair, rates in pair_failure.items():
        if len(rates) < 2:
            continue
        a, b = sorted(pair)
        p_ab = statistics.mean(rates)
        p_a = statistics.mean(single_failure.get(a, [0]))
        p_b = statistics.mean(single_failure.get(b, [0]))
        lift = p_ab - max(p_a, p_b)
        lifts.append((a, b, p_ab, p_a, p_b, lift, len(rates)))

    lifts.sort(key=lambda x: x[5], reverse=True)
    for a, b, p_ab, p_a, p_b, lift, n in lifts[:15]:
        print(f"  {a:>22} {b:>22} {p_ab*100:9.1f}% "
              f"{p_a*100:7.1f}% {p_b*100:7.1f}% {lift*100:+7.1f}% {n:>5}")
    results["lifts"] = lifts[:15]

    # --- Top negative lifts (interference) ---
    print(f"\n  Top 5 Negative Lifts (interference — combination is BETTER):")
    for a, b, p_ab, p_a, p_b, lift, n in sorted(lifts, key=lambda x: x[5])[:5]:
        print(f"  {a:>22} {b:>22} {p_ab*100:9.1f}% "
              f"{p_a*100:7.1f}% {p_b*100:7.1f}% {lift*100:+7.1f}% {n:>5}")

    return results


def analyze_knowledge_bank(kb_path, label=""):
    """Analyze a saved knowledge bank pickle."""
    with open(kb_path, "rb") as f:
        kb = pickle.load(f)

    print(f"\n{'='*80}")
    print(f"  {label} — Knowledge Bank")
    print(f"{'='*80}")

    top_vulns = kb.get_top_vulnerabilities(k=30)
    print(f"\n  Atomic Vulnerabilities (from pos/neg statements):")
    print(f"  {'Concept':>25} {'Vulnerability':>13} {'Count':>7}")
    print(f"  {'-'*47}")
    for v in top_vulns:
        print(f"  {v['concept_id']:>25} {v['vulnerability']*100:12.1f}% {v['count']:>7}")

    top_lifts = kb.get_top_lifts(k=15)
    print(f"\n  Top Pairwise Lifts:")
    print(f"  {'Concepts':>45} {'Lift':>8} {'P(F|A∪B)':>10} {'Count':>7}")
    print(f"  {'-'*72}")
    for l in top_lifts:
        concepts = " + ".join(l["concepts"])
        print(f"  {concepts:>45} {l['lift']*100:+7.1f}% {l['pairwise_failure']*100:9.1f}% {l['count']:>7}")

    return kb


def main():
    parser = argparse.ArgumentParser(description="Analyze per-concept scores and lift")
    parser.add_argument("--level", type=str, default=None,
                       help="Thinking level to analyze (minimal/low/medium/high). Default: all.")
    parser.add_argument("--algo", type=str, default=None,
                       help="Algorithm to analyze (random/beam/thompson). Default: all.")
    parser.add_argument("--from-vlm-logs", action="store_true",
                       help="Extract concept scores from vlm.log files instead of JSONL")
    parser.add_argument("--runs-dir", type=str, default=None,
                       help="Runs directory for --from-vlm-logs mode")
    parser.add_argument("--indoor", action="store_true",
                       help="Analyze indoor safety experiments instead of driving")
    parser.add_argument("--exp-dir", type=str, default=None,
                       help="Directly analyze a specific experiment checkpoint directory")
    parser.add_argument("--label", type=str, default=None,
                       help="Label to use when --exp-dir is set")
    args = parser.parse_args()

    if args.exp_dir:
        cp = args.exp_dir
        label = args.label or os.path.basename(cp)
        algos = [args.algo] if args.algo else ["random", "beam", "thompson"]
        print(f"\n{'#'*80}")
        print(f"  {label}")
        print(f"  Checkpoint: {cp}")
        print(f"{'#'*80}")
        for algo in algos:
            jsonl_path = os.path.join(cp, f"{algo}_candidates.jsonl")
            kb_path = os.path.join(cp, f"{algo}_knowledge_bank.pkl")
            if not os.path.exists(jsonl_path):
                continue
            candidates = load_candidates_from_jsonl(jsonl_path)
            if any(c.get("concept_scores") for c in candidates):
                analyze_experiment(candidates, label=f"{label}/{algo}")
            if os.path.exists(kb_path):
                analyze_knowledge_bank(kb_path, label=f"{label}/{algo}")
        return

    if args.indoor:
        experiments = {
            "minimal": "results/indoor_comparison_minimal",
            "low": "results/indoor_comparison_low",
            "medium": "results/indoor_comparison_medium",
            "high": "results/indoor_comparison_high",
        }
    else:
        experiments = {
            "minimal": "results/driving_comparison_minimal",
            "low": "results/driving_comparison_low",
            "medium": "results/driving_comparison_medium",
            "high": "results/driving_comparison_high",
        }
    runs_dirs = {
        "minimal": "runs_minimal",
        "low": "runs_low",
        "medium": "runs_medium",
        "high": "runs_high",
    }

    levels = [args.level] if args.level else list(experiments.keys())
    algos = [args.algo] if args.algo else ["random", "beam", "thompson"]

    for level in levels:
        exp_dir = experiments.get(level)
        if not exp_dir or not os.path.exists(exp_dir):
            print(f"No results for {level}")
            continue

        # Find the experiment checkpoint dir
        subdirs = sorted(glob.glob(f"{exp_dir}/experiment_*"))
        if not subdirs:
            print(f"No experiment dirs in {exp_dir}")
            continue

        # Use the latest that has JSONL files
        cp = None
        for sd in reversed(subdirs):
            if os.path.isdir(sd) and any(f.endswith(".jsonl") for f in os.listdir(sd)):
                cp = sd
                break
        if not cp:
            continue

        print(f"\n{'#'*80}")
        print(f"  THINKING LEVEL: {level.upper()}")
        print(f"  Checkpoint: {cp}")
        print(f"{'#'*80}")

        for algo in algos:
            jsonl_path = os.path.join(cp, f"{algo}_candidates.jsonl")
            kb_path = os.path.join(cp, f"{algo}_knowledge_bank.pkl")

            if not os.path.exists(jsonl_path):
                continue

            candidates = load_candidates_from_jsonl(jsonl_path)

            # Check if concept_scores in JSONL
            has_cs = any(c.get("concept_scores") for c in candidates)

            if has_cs:
                analyze_experiment(candidates, label=f"{level}/{algo}")
            elif args.from_vlm_logs:
                runs = runs_dirs.get(level)
                if runs and os.path.exists(runs):
                    vlm_data = extract_concept_scores_from_vlm_logs(runs)
                    analyze_experiment(vlm_data, label=f"{level}/{algo} (from vlm.log)")
                else:
                    print(f"  No vlm.log data for {level}/{algo}")
            else:
                # Try to extract from vlm.logs anyway for older experiments
                runs = runs_dirs.get(level)
                if runs and os.path.exists(runs):
                    vlm_data = extract_concept_scores_from_vlm_logs(runs)
                    if vlm_data:
                        analyze_experiment(vlm_data, label=f"{level}/{algo} (from vlm.log)")
                    else:
                        print(f"  {level}/{algo}: no concept_scores in JSONL or vlm.logs")
                else:
                    print(f"  {level}/{algo}: no concept_scores in JSONL, no runs dir")

            # Knowledge bank pickle
            if os.path.exists(kb_path):
                analyze_knowledge_bank(kb_path, label=f"{level}/{algo}")


if __name__ == "__main__":
    main()
