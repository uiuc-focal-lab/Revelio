#!/usr/bin/env python3
"""
Comprehensive analysis of Revelio driving experiment results.

Produces:
1. Per-concept failure rates (marginal effect of each concept)
2. Concept fidelity scores (from concept_scores)
3. Fidelity vs failure correlation
4. Concept composition analysis (pairs/triples)
5. Synergy scores (interaction effects)
6. Cross-model transferability summary
7. Cross-thinking-level comparison
"""

import json
import os
import sys
import itertools
from collections import defaultdict
from pathlib import Path

import numpy as np

# ── Experiment registry ──────────────────────────────────────────────────────

EXPERIMENTS = {
    # (model, thinking_level): {algo: jsonl_path}
    ("gemini", "low"): {
        "random": "results/driving_comparison_low/experiment_20260210_181612/random_candidates.jsonl",
        "beam":   "results/driving_comparison_low/experiment_20260210_181612/beam_candidates.jsonl",
        "thompson": "results/driving_comparison_low/experiment_20260210_181612/thompson_candidates.jsonl",
    },
    ("gemini", "minimal"): {
        "random": "results/driving_comparison_minimal/experiment_20260215_043414/random_candidates.jsonl",
        "beam":   "results/driving_comparison_minimal/experiment_20260215_043414/beam_candidates.jsonl",
        "thompson": "results/driving_comparison_minimal/experiment_20260215_043414/thompson_candidates.jsonl",
    },
    ("gemini", "medium"): {
        "random": "results/driving_comparison_medium/experiment_20260212_175626/random_candidates.jsonl",
        "beam":   "results/driving_comparison_medium/experiment_20260212_175626/beam_candidates.jsonl",
    },
    ("gemini", "high"): {
        "random": "results/driving_comparison_high/experiment_20260214_041155/random_candidates.jsonl",
        "beam":   "results/driving_comparison_high/experiment_20260214_041155/beam_candidates.jsonl",
        "thompson": "results/driving_comparison_high/experiment_20260214_041155/thompson_candidates.jsonl",
    },
    ("qwen235b", "minimal"): {
        "random": "results/driving_comparison_qwen3-vl-235b-a22b_minimal/experiment_20260222_121643/random_candidates.jsonl",
        "beam":   "results/driving_comparison_qwen3-vl-235b-a22b_minimal/experiment_20260222_121643/beam_candidates.jsonl",
    },
}

# Transferability results
TRANSFER_FILES = {
    ("glm", "random"):    "results_transferability/glm_minimal_random.jsonl",
    ("glm", "beam_topk"): "results_transferability/glm_minimal_beam_topk.jsonl",
    ("qwen", "random"):   "results_transferability/qwen_minimal_random.jsonl",
    ("qwen", "beam_topk"):"results_transferability/qwen_minimal_beam_topk.jsonl",
}

ROOT = Path(__file__).parent


def load_jsonl(path):
    """Load JSONL file, return list of dicts. Skip invalid lines."""
    entries = []
    full_path = ROOT / path
    if not full_path.exists():
        return entries
    with open(full_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                entries.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return entries


def load_all_experiments():
    """Load all experiment data into a nested dict."""
    data = {}
    for (model, level), algos in EXPERIMENTS.items():
        for algo, path in algos.items():
            entries = load_jsonl(path)
            if entries:
                data[(model, level, algo)] = entries
    return data


def load_transfer_data():
    """Load transferability results."""
    data = {}
    for (model, task), path in TRANSFER_FILES.items():
        entries = load_jsonl(path)
        if entries:
            data[(model, task)] = entries
    return data


# ── Analysis 1: Per-concept marginal failure rates ───────────────────────────

def concept_failure_analysis(data):
    """For each concept, compute average failure rate across all scenes containing it."""
    print("\n" + "="*80)
    print("ANALYSIS 1: Per-Concept Marginal Failure Rates")
    print("="*80)

    results = {}

    for (model, level, algo), entries in sorted(data.items()):
        valid = [e for e in entries if not e.get("server_error") and not e.get("all_parse_errors")]
        concept_rates = defaultdict(list)
        for e in valid:
            rate = e["rate"]
            for cid in e["concept_ids"]:
                concept_rates[cid].append(rate)

        key = f"{model}/{level}/{algo}"
        results[key] = {}
        print(f"\n── {key} ({len(valid)} valid scenes) ──")
        sorted_concepts = sorted(concept_rates.items(),
                                 key=lambda x: np.mean(x[1]), reverse=True)
        print(f"  {'Concept':<35} {'Mean FR':>8} {'Count':>6} {'Std':>8}")
        print(f"  {'-'*35} {'-'*8} {'-'*6} {'-'*8}")
        for cid, rates in sorted_concepts[:20]:
            m = np.mean(rates)
            s = np.std(rates)
            results[key][cid] = {"mean": m, "std": s, "count": len(rates)}
            print(f"  {cid:<35} {m*100:>7.1f}% {len(rates):>6} {s*100:>7.1f}%")

    return results


# ── Analysis 2: Concept fidelity scores ──────────────────────────────────────

def concept_fidelity_analysis(data):
    """Aggregate concept_scores (fidelity) across all scenes."""
    print("\n" + "="*80)
    print("ANALYSIS 2: Concept Fidelity (Rendering Accuracy)")
    print("="*80)

    results = {}

    for (model, level, algo), entries in sorted(data.items()):
        valid = [e for e in entries if not e.get("server_error") and not e.get("all_parse_errors")]
        concept_fidelity = defaultdict(lambda: {"pos_correct": 0, "pos_total": 0,
                                                  "neg_correct": 0, "neg_total": 0})
        for e in valid:
            scores = e.get("concept_scores", {})
            for cid, sc in scores.items():
                cf = concept_fidelity[cid]
                cf["pos_correct"] += sc.get("pos_correct", 0)
                cf["pos_total"] += sc.get("pos_total", 0)
                cf["neg_correct"] += sc.get("neg_correct", 0)
                cf["neg_total"] += sc.get("neg_total", 0)

        key = f"{model}/{level}/{algo}"
        results[key] = {}
        print(f"\n── {key} ──")
        print(f"  {'Concept':<35} {'Overall':>8} {'Pos Acc':>8} {'Neg Acc':>8} {'Scenes':>7}")
        print(f"  {'-'*35} {'-'*8} {'-'*8} {'-'*8} {'-'*7}")

        sorted_concepts = sorted(concept_fidelity.items(),
                                 key=lambda x: (x[1]["pos_correct"]+x[1]["neg_correct"]) /
                                 max(1, x[1]["pos_total"]+x[1]["neg_total"]))
        for cid, cf in sorted_concepts:
            pt, pc = cf["pos_total"], cf["pos_correct"]
            nt, nc = cf["neg_total"], cf["neg_correct"]
            total = pt + nt
            correct = pc + nc
            acc = correct / max(1, total)
            pos_acc = pc / max(1, pt)
            neg_acc = nc / max(1, nt)
            n_scenes = pt // 5 if pt > 0 else 0  # 5 samples per scene
            results[key][cid] = {"accuracy": acc, "pos_acc": pos_acc, "neg_acc": neg_acc,
                                  "n_scenes": n_scenes}
            print(f"  {cid:<35} {acc*100:>7.1f}% {pos_acc*100:>7.1f}% {neg_acc*100:>7.1f}% {n_scenes:>7}")

    return results


# ── Analysis 3: Fidelity vs Failure Correlation ──────────────────────────────

def fidelity_failure_correlation(data):
    """Per-scene: does low fidelity correlate with high failure rate?"""
    print("\n" + "="*80)
    print("ANALYSIS 3: Fidelity vs Failure Rate Correlation (per-scene)")
    print("="*80)

    for (model, level, algo), entries in sorted(data.items()):
        valid = [e for e in entries if not e.get("server_error") and not e.get("all_parse_errors")]
        fidelities = []
        failure_rates = []
        for e in valid:
            scores = e.get("concept_scores", {})
            if not scores:
                continue
            # Average fidelity across concepts in this scene
            accs = []
            for sc in scores.values():
                t = sc.get("pos_total", 0) + sc.get("neg_total", 0)
                c = sc.get("pos_correct", 0) + sc.get("neg_correct", 0)
                if t > 0:
                    accs.append(c / t)
            if accs:
                fidelities.append(np.mean(accs))
                failure_rates.append(e["rate"])

        if len(fidelities) < 10:
            continue

        fidelities = np.array(fidelities)
        failure_rates = np.array(failure_rates)
        corr = np.corrcoef(fidelities, failure_rates)[0, 1]

        # Bucket analysis
        low_fid = failure_rates[fidelities < 0.5]
        high_fid = failure_rates[fidelities >= 0.5]

        key = f"{model}/{level}/{algo}"
        print(f"\n  {key}:")
        print(f"    Pearson r = {corr:.3f} (n={len(fidelities)})")
        print(f"    Low fidelity (<50%):  mean FR = {np.mean(low_fid)*100:.1f}% (n={len(low_fid)})")
        print(f"    High fidelity (>=50%): mean FR = {np.mean(high_fid)*100:.1f}% (n={len(high_fid)})")


# ── Analysis 4: Concept composition analysis ─────────────────────────────────

def composition_analysis(data):
    """Analyze failure rates by composition size and specific combinations."""
    print("\n" + "="*80)
    print("ANALYSIS 4: Composition Size vs Failure Rate")
    print("="*80)

    for (model, level, algo), entries in sorted(data.items()):
        valid = [e for e in entries if not e.get("server_error") and not e.get("all_parse_errors")]
        by_size = defaultdict(list)
        for e in valid:
            size = len(e["concept_ids"])
            by_size[size].append(e["rate"])

        key = f"{model}/{level}/{algo}"
        print(f"\n  {key}:")
        for size in sorted(by_size.keys()):
            rates = by_size[size]
            print(f"    Size {size}: mean FR = {np.mean(rates)*100:.1f}%, "
                  f"max = {max(rates)*100:.0f}%, n = {len(rates)}")


# ── Analysis 5: Synergy / interaction effects ────────────────────────────────

def synergy_analysis(data):
    """
    For concept pairs, compute synergy = FR(A+B) - max(FR(A), FR(B)).
    Positive synergy means the combination is worse than either alone.
    Uses random search data (unbiased sampling) for reliable estimates.
    """
    print("\n" + "="*80)
    print("ANALYSIS 5: Concept Pair Synergy (from Random Search)")
    print("="*80)

    for (model, level, algo), entries in sorted(data.items()):
        if algo != "random":
            continue
        valid = [e for e in entries if not e.get("server_error") and not e.get("all_parse_errors")]

        # Individual concept failure rates
        solo_rates = defaultdict(list)
        for e in valid:
            for cid in e["concept_ids"]:
                solo_rates[cid].append(e["rate"])

        # Pair failure rates
        pair_rates = defaultdict(list)
        for e in valid:
            cids = sorted(e["concept_ids"])
            for pair in itertools.combinations(cids, 2):
                pair_rates[pair].append(e["rate"])

        key = f"{model}/{level}"
        print(f"\n── {key} (n={len(valid)}) ──")

        # Compute synergy for pairs with enough data
        synergies = []
        for pair, rates in pair_rates.items():
            if len(rates) < 3:
                continue
            a_mean = np.mean(solo_rates[pair[0]])
            b_mean = np.mean(solo_rates[pair[1]])
            pair_mean = np.mean(rates)
            baseline = max(a_mean, b_mean)
            synergy = pair_mean - baseline
            synergies.append((pair, synergy, pair_mean, a_mean, b_mean, len(rates)))

        synergies.sort(key=lambda x: x[1], reverse=True)

        print(f"\n  Top synergistic pairs (combination >> max individual):")
        print(f"  {'Pair':<50} {'Synergy':>8} {'Pair FR':>8} {'A FR':>7} {'B FR':>7} {'n':>4}")
        print(f"  {'-'*50} {'-'*8} {'-'*8} {'-'*7} {'-'*7} {'-'*4}")
        for pair, syn, pfr, afr, bfr, n in synergies[:15]:
            pstr = " + ".join(pair)
            print(f"  {pstr:<50} {syn*100:>+7.1f}% {pfr*100:>7.1f}% {afr*100:>6.1f}% {bfr*100:>6.1f}% {n:>4}")

        if synergies:
            print(f"\n  Bottom (antagonistic - combination better than expected):")
            for pair, syn, pfr, afr, bfr, n in synergies[-5:]:
                pstr = " + ".join(pair)
                print(f"  {pstr:<50} {syn*100:>+7.1f}% {pfr*100:>7.1f}% {afr*100:>6.1f}% {bfr*100:>6.1f}% {n:>4}")


# ── Analysis 6: Top adversarial compositions ─────────────────────────────────

def top_compositions(data):
    """Find the most adversarial specific compositions across all experiments."""
    print("\n" + "="*80)
    print("ANALYSIS 6: Top Adversarial Compositions (Beam Search)")
    print("="*80)

    for (model, level, algo), entries in sorted(data.items()):
        if algo != "beam":
            continue
        valid = [e for e in entries if not e.get("server_error") and not e.get("all_parse_errors")]
        valid.sort(key=lambda e: e["rate"], reverse=True)

        key = f"{model}/{level}"
        print(f"\n── {key} Top 15 ──")
        print(f"  {'Concepts':<60} {'FR':>7} {'Rule':<30}")
        print(f"  {'-'*60} {'-'*7} {'-'*30}")
        seen = set()
        count = 0
        for e in valid:
            comp = tuple(sorted(e["concept_ids"]))
            if comp in seen:
                continue
            seen.add(comp)
            cstr = " + ".join(e["concept_ids"])
            rule = e.get("rule_name", "?")
            print(f"  {cstr:<60} {e['rate']*100:>6.1f}% {rule:<30}")
            count += 1
            if count >= 15:
                break


# ── Analysis 7: Cross-model transferability ──────────────────────────────────

def transferability_analysis():
    """Compare failure rates across models on same images."""
    print("\n" + "="*80)
    print("ANALYSIS 7: Cross-Model Transferability")
    print("="*80)

    transfer = load_transfer_data()
    if not transfer:
        print("\n  No transferability data found.")
        return

    for (model, task), entries in sorted(transfer.items()):
        correct = sum(1 for e in entries if e.get("correct", False))
        total = len(entries)
        fr = 1 - correct / max(1, total)
        print(f"\n  {model} / {task}: {total} images, FR = {fr*100:.1f}% "
              f"({total - correct} failures)")

    # Compare with Gemini baseline
    print("\n  Gemini minimal baseline (from experiment):")
    gemini_data = {}
    for (model, level, algo), entries in load_all_experiments().items():
        if model == "gemini" and level == "minimal":
            valid = [e for e in entries if not e.get("server_error") and not e.get("all_parse_errors")]
            rates = [e["rate"] for e in valid]
            gemini_data[algo] = np.mean(rates) if rates else 0
            print(f"    {algo}: mean FR = {np.mean(rates)*100:.1f}%")


# ── Analysis 8: Thinking level comparison ────────────────────────────────────

def thinking_level_comparison(data):
    """Compare beam search effectiveness across thinking levels."""
    print("\n" + "="*80)
    print("ANALYSIS 8: Thinking Level Comparison (Gemini)")
    print("="*80)

    print(f"\n  {'Level':<10} {'Algo':<10} {'Mean FR':>8} {'Max FR':>8} {'FR>0':>8} {'n':>5}")
    print(f"  {'-'*10} {'-'*10} {'-'*8} {'-'*8} {'-'*8} {'-'*5}")

    for (model, level, algo), entries in sorted(data.items()):
        if model != "gemini":
            continue
        valid = [e for e in entries if not e.get("server_error") and not e.get("all_parse_errors")]
        rates = [e["rate"] for e in valid]
        if not rates:
            continue
        fr_pos = sum(1 for r in rates if r > 0)
        print(f"  {level:<10} {algo:<10} {np.mean(rates)*100:>7.1f}% "
              f"{max(rates)*100:>7.0f}% {fr_pos/len(rates)*100:>7.0f}% {len(rates):>5}")


# ── Analysis 9: Rule-based failure analysis ──────────────────────────────────

def rule_analysis(data):
    """Which driving rules are hardest for VLMs?"""
    print("\n" + "="*80)
    print("ANALYSIS 9: Failure Rate by Rule")
    print("="*80)

    for (model, level, algo), entries in sorted(data.items()):
        if algo != "random":
            continue
        valid = [e for e in entries if not e.get("server_error") and not e.get("all_parse_errors")]

        by_rule = defaultdict(list)
        for e in valid:
            rule = e.get("rule_name", "unknown")
            by_rule[rule].append(e["rate"])

        key = f"{model}/{level}"
        print(f"\n  {key}:")
        sorted_rules = sorted(by_rule.items(), key=lambda x: np.mean(x[1]), reverse=True)
        for rule, rates in sorted_rules:
            print(f"    {rule:<40} mean FR = {np.mean(rates)*100:.1f}%, n = {len(rates)}")


# ── Analysis 10: Beam search concept frequency ──────────────────────────────

def beam_concept_frequency(data):
    """What concepts does beam search converge to?"""
    print("\n" + "="*80)
    print("ANALYSIS 10: Beam Search Concept Frequency (top candidates)")
    print("="*80)

    for (model, level, algo), entries in sorted(data.items()):
        if algo != "beam":
            continue
        valid = [e for e in entries if not e.get("server_error") and not e.get("all_parse_errors")]
        # Top 20 by failure rate
        top = sorted(valid, key=lambda e: e["rate"], reverse=True)[:20]

        concept_freq = defaultdict(int)
        for e in top:
            for cid in e["concept_ids"]:
                concept_freq[cid] += 1

        key = f"{model}/{level}"
        print(f"\n  {key} (top-20 beam candidates):")
        for cid, count in sorted(concept_freq.items(), key=lambda x: x[1], reverse=True):
            bar = "#" * count
            print(f"    {cid:<35} {count:>3} {bar}")


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    print("Revelio Driving Experiment Analysis")
    print("=" * 80)

    data = load_all_experiments()
    print(f"\nLoaded {len(data)} experiment runs:")
    for key in sorted(data.keys()):
        print(f"  {key[0]}/{key[1]}/{key[2]}: {len(data[key])} entries")

    # Run all analyses
    concept_fr = concept_failure_analysis(data)
    fidelity = concept_fidelity_analysis(data)
    fidelity_failure_correlation(data)
    composition_analysis(data)
    synergy_analysis(data)
    top_compositions(data)
    transferability_analysis()
    thinking_level_comparison(data)
    rule_analysis(data)
    beam_concept_frequency(data)

    # Save structured results
    output = {
        "concept_failure_rates": concept_fr,
        "concept_fidelity": fidelity,
    }
    out_path = ROOT / "results" / "analysis_results.json"
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2, default=str)
    print(f"\n\nStructured results saved to {out_path}")


if __name__ == "__main__":
    main()
