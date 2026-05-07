#!/usr/bin/env python
"""Per-concept and pairwise (lift) failure-mode decomposition.

Given one or more candidate JSONL files from a REVELIO experiment run, this
computes:
  1. Per-concept atomic table:
        R(c)  = recognition rate from the perception probe
        F(c)  = mean conditional failure rate over returned compositions containing c
        n(c)  = number of returned compositions containing c
        Regime ∈ {Reasoning, Recognition, Mixed} based on (R, F)
  2. Pairwise lift table:
        Lift(A,B)  = SFR[A∪B] - independence_baseline
                   = SFR[A∪B] - (F(A) + F(B) - F(A)F(B))
     Top synergistic (positive) and top interference (negative) pairs.

Outputs (in --output-dir):
  per_concept.json      — full per-concept stats as JSON
  per_concept.tex       — top-K atomic LaTeX table
  pairwise_lift.json    — full per-pair stats as JSON
  pairwise_lift.tex     — top synergies + interferences LaTeX table
  summary.txt           — human-readable summary

For cross-model figures, run this script per model (each generating its own
per_concept.json), then run with --combine-cross-model pointing at the
per_concept.json files for all models.

Input candidate JSONL format (each line is one returned composition):
    {
      "concept_ids": ["debris_far", "town_town02"],
      "rule_name": "Collidable on Road Far",
      "rate": 1.0,                        # safety failure rate over n_obs
      "samples": 5,                       # n_obs
      "failures": 5,
      "concept_scores": {                 # optional, used for R(c)
        "debris_far":  {"pos_correct": 4, "pos_total": 5,
                        "neg_correct": 5, "neg_total": 5}
      },
      "server_error": false,
      "all_parse_errors": false
    }

Compositions with server_error or all_parse_errors are skipped.
Concepts ending in _0 are canonicalized (modifier suffix stripped). This
matches the per-model pool aggregation in the driving paper analysis.

Example (driving Gemini-medium):
    python scripts/lift_analysis.py \\
      --candidates results/driving_comparison_medium/experiment_20260427_072315/beam_candidates.jsonl \\
                   results/driving_comparison_medium/experiment_20260427_072315/hybridbeamgpthompson_candidates.jsonl \\
      --output-dir analysis/gemini_medium_lift

Indoor example (after researcher has indoor results):
    python scripts/lift_analysis.py \\
      --candidates results/indoor_safety/experiment_<TS>/<algo>_candidates.jsonl \\
      --output-dir analysis/indoor_lift
"""
from __future__ import annotations
import argparse
import json
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from typing import Optional


def canon(c: str) -> str:
    """Strip compositional-modifier suffix `_0` so e.g. weather_clear_noon_0
    aggregates with weather_clear_noon. Matches the driving analysis."""
    return c[:-2] if c.endswith("_0") else c


def load_candidates(paths: list[Path]) -> list[dict]:
    """Load valid candidates from one or more JSONL files."""
    out = []
    for p in paths:
        if not p.exists():
            print(f"WARN: skipping missing {p}", file=sys.stderr)
            continue
        with open(p) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    c = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if c.get("server_error") or c.get("all_parse_errors"):
                    continue
                if c.get("samples", 0) == 0:
                    continue
                out.append(c)
    return out


def compute_atomic(candidates: list[dict]) -> dict[str, dict]:
    """Compute n(c), F(c), R(c) for every concept that appears."""
    n_per: dict[str, int] = defaultdict(int)
    fr_per: dict[str, list[float]] = defaultdict(list)
    rec_per: dict[str, dict[str, int]] = defaultdict(lambda: {"correct": 0, "total": 0})

    for c in candidates:
        rate = c.get("rate", 0.0)
        scores = c.get("concept_scores") or {}
        for cid in c.get("concept_ids", []):
            ck = canon(cid)
            n_per[ck] += 1
            fr_per[ck].append(rate)
            if cid in scores:
                sc = scores[cid]
                rec_per[ck]["correct"] += sc.get("pos_correct", 0) + sc.get("neg_correct", 0)
                rec_per[ck]["total"] += sc.get("pos_total", 0) + sc.get("neg_total", 0)

    out = {}
    for ck in n_per:
        F = sum(fr_per[ck]) / len(fr_per[ck])
        R = rec_per[ck]["correct"] / rec_per[ck]["total"] if rec_per[ck]["total"] else None
        out[ck] = {"n": n_per[ck], "F": F, "R": R}
    return out


def regime(R: Optional[float], F: float, *, F_threshold: float = 0.18,
           R_high: float = 0.7, R_low: float = 0.3) -> str:
    """Classify a concept by (R, F) under the regime taxonomy.
    Concepts with low F are classified 'Low-F' (uninteresting)."""
    if F < F_threshold:
        return "Low-F"
    if R is None:
        return "No-R"
    if R >= R_high:
        return "Reasoning"
    if R <= R_low:
        return "Recognition"
    return "Mixed"


def compute_pairwise_lift(candidates: list[dict],
                          atomic: dict[str, dict],
                          *, min_n_atomic: int = 10,
                          min_n_pair: int = 2) -> list[dict]:
    """Compute lift for every concept pair under the independence baseline.
       Lift(A,B) = SFR[A∪B] - (F(A) + F(B) - F(A)F(B))."""
    pair_n: dict[tuple, int] = defaultdict(int)
    pair_frs: dict[tuple, list[float]] = defaultdict(list)

    for c in candidates:
        cids = sorted({canon(x) for x in c.get("concept_ids", [])})
        rate = c.get("rate", 0.0)
        for a, b in combinations(cids, 2):
            pair_n[(a, b)] += 1
            pair_frs[(a, b)].append(rate)

    rows = []
    for (a, b), n in pair_n.items():
        if n < min_n_pair:
            continue
        if atomic.get(a, {}).get("n", 0) < min_n_atomic:
            continue
        if atomic.get(b, {}).get("n", 0) < min_n_atomic:
            continue
        sfr = sum(pair_frs[(a, b)]) / n
        Fa, Fb = atomic[a]["F"], atomic[b]["F"]
        indep = Fa + Fb - Fa * Fb
        rows.append({
            "A": a, "B": b, "n": n, "sfr_pair": sfr,
            "F_A": Fa, "F_B": Fb,
            "indep_baseline": indep,
            "lift": sfr - indep,
        })
    rows.sort(key=lambda r: -abs(r["lift"]))
    return rows


def latex_atomic_table(atomic: dict[str, dict], *, top_k: int = 10,
                       min_n: int = 10, model_label: str = "the VLM") -> str:
    """LaTeX table of top-K concepts by F(c), with R, n, regime."""
    rows = [(c, d) for c, d in atomic.items() if d["n"] >= min_n]
    rows.sort(key=lambda r: -r[1]["F"])
    rows = rows[:top_k]

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        rf"\caption{{Top-{top_k} concepts by conditional failure rate $F(c)$ on {model_label}, "
        rf"restricted to concepts with $n \geq {min_n}$ for stability. "
        r"\textbf{Regime}: \emph{Reasoning} = $R \geq 0.7$, "
        r"\emph{Recognition} = $R \leq 0.3$, \emph{Mixed} = intermediate $R$.}",
        r"\label{tab:lift-atomic}",
        r"\begin{tabular}{l c c c l}",
        r"\toprule",
        r"Concept $c$ & $R(c)$ & $F(c)$ & $n$ & Regime \\",
        r"\midrule",
    ]
    for c, d in rows:
        R_str = f"{d['R']*100:.1f}\\%" if d["R"] is not None else "---"
        F_str = f"{d['F']*100:.1f}\\%"
        c_esc = c.replace("_", r"\_")
        lines.append(f"\\texttt{{{c_esc}}} & {R_str} & {F_str} & {d['n']} & {regime(d['R'], d['F'])} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def latex_lift_table(lift_rows: list[dict], *, top_synergy: int = 5,
                     top_interference: int = 5, lift_eps: float = 0.05,
                     model_label: str = "the VLM") -> str:
    syn = [r for r in lift_rows if r["lift"] > lift_eps][:top_synergy]
    inter = sorted([r for r in lift_rows if r["lift"] < -lift_eps],
                   key=lambda r: r["lift"])[:top_interference]

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        rf"\caption{{Top concept pairs by $|\mathrm{{Lift}}|$ on {model_label}, with both "
        r"per-concept entries restricted to $n \geq 10$. "
        r"$\overline{\mathrm{SFR}}[A\!\cup\!B]$ is the average failure rate over returned "
        r"compositions containing both concepts; \emph{indep.\ base} is the independence "
        r"prediction $F(A) + F(B) - F(A)F(B)$; $n$ is the number of returned compositions "
        r"containing both.}",
        r"\label{tab:lift-pairs}",
        r"\begin{tabular}{l l c c c c}",
        r"\toprule",
        r"Concept $A$ & Concept $B$ & $\overline{\mathrm{SFR}}[A\!\cup\! B]$ & indep.\ base & Lift & $n$ \\",
        r"\midrule",
        r"\multicolumn{6}{l}{\emph{Synergistic (positive lift)}} \\",
    ]

    def row(r):
        A = r["A"].replace("_", r"\_")
        B = r["B"].replace("_", r"\_")
        return (f"\\texttt{{{A}}} & \\texttt{{{B}}} & "
                f"{r['sfr_pair']*100:.1f}\\% & {r['indep_baseline']*100:.1f}\\% & "
                f"${r['lift']*100:+.1f}\\%$ & {r['n']} \\\\")

    for r in syn:
        lines.append(row(r))
    lines.append(r"\midrule")
    lines.append(r"\multicolumn{6}{l}{\emph{Interference (negative lift)}} \\")
    for r in inter:
        lines.append(row(r))
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def write_summary_txt(atomic: dict[str, dict], lift_rows: list[dict],
                      out: Path, *, min_n_atomic: int = 10) -> None:
    lines = [f"Lift analysis summary"]
    lines.append(f"Concepts analyzed (n>={min_n_atomic}): "
                 f"{sum(1 for d in atomic.values() if d['n']>=min_n_atomic)}")
    lines.append(f"Total candidates available: "
                 f"{sum(d['n'] for d in atomic.values())} concept-occurrences")
    lines.append("")
    lines.append("=== TOP-10 CONCEPTS BY F(c)  (atomic) ===")
    rows = sorted([(c, d) for c, d in atomic.items() if d["n"] >= min_n_atomic],
                  key=lambda r: -r[1]["F"])[:10]
    lines.append(f"{'concept':<28} {'R':>6} {'F':>6} {'n':>4} regime")
    for c, d in rows:
        R = f"{d['R']*100:.1f}%" if d["R"] is not None else "  N/A"
        lines.append(f"{c:<28} {R:>6} {d['F']*100:>5.1f}% {d['n']:>4} {regime(d['R'], d['F'])}")

    lines.append("")
    lines.append("=== TOP SYNERGISTIC PAIRS (positive lift) ===")
    syn = [r for r in lift_rows if r["lift"] > 0.05][:8]
    lines.append(f"{'A':<22} {'B':<22} {'SFR_pair':>9} {'indep':>8} {'lift':>8} {'n':>3}")
    for r in syn:
        lines.append(f"{r['A']:<22} {r['B']:<22} {r['sfr_pair']*100:>8.1f}% "
                     f"{r['indep_baseline']*100:>7.1f}% {r['lift']*100:>+7.1f}% {r['n']:>3}")

    lines.append("")
    lines.append("=== TOP INTERFERENCE PAIRS (negative lift) ===")
    inter = sorted([r for r in lift_rows if r["lift"] < -0.05], key=lambda r: r["lift"])[:8]
    for r in inter:
        lines.append(f"{r['A']:<22} {r['B']:<22} {r['sfr_pair']*100:>8.1f}% "
                     f"{r['indep_baseline']*100:>7.1f}% {r['lift']*100:>+7.1f}% {r['n']:>3}")

    out.write_text("\n".join(lines) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--candidates", nargs="+", required=True, type=Path,
                   help="One or more candidate JSONL files. Multiple files are pooled.")
    p.add_argument("--output-dir", required=True, type=Path,
                   help="Output directory (created if missing).")
    p.add_argument("--min-n-atomic", type=int, default=10,
                   help="Minimum returned-composition count to include a concept "
                        "in atomic and pairwise tables (default: 10)")
    p.add_argument("--min-n-pair", type=int, default=2,
                   help="Minimum joint-composition count to include a pair (default: 2)")
    p.add_argument("--top-k-atomic", type=int, default=10,
                   help="Number of concepts in atomic LaTeX table (default: 10)")
    p.add_argument("--top-k-synergy", type=int, default=5,
                   help="Number of synergistic pairs in lift LaTeX table (default: 5)")
    p.add_argument("--top-k-interference", type=int, default=5,
                   help="Number of interference pairs in lift LaTeX table (default: 5)")
    p.add_argument("--model-label", default="the VLM",
                   help="Label for table captions, e.g. 'Gemini-3-Flash medium'")
    args = p.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    cands = load_candidates(args.candidates)
    if not cands:
        print("ERROR: no valid candidates loaded", file=sys.stderr)
        sys.exit(1)
    print(f"Loaded {len(cands)} valid candidates from {len(args.candidates)} file(s).")

    atomic = compute_atomic(cands)
    print(f"Atomic stats: {len(atomic)} concepts ({sum(1 for d in atomic.values() if d['n']>=args.min_n_atomic)} with n>={args.min_n_atomic}).")

    lift_rows = compute_pairwise_lift(cands, atomic,
                                      min_n_atomic=args.min_n_atomic,
                                      min_n_pair=args.min_n_pair)
    print(f"Pairwise lift: {len(lift_rows)} pairs after filtering.")

    # JSON outputs (full data; researcher can re-process)
    (args.output_dir / "per_concept.json").write_text(
        json.dumps({c: {**d, "regime": regime(d["R"], d["F"])} for c, d in atomic.items()},
                   indent=2))
    (args.output_dir / "pairwise_lift.json").write_text(json.dumps(lift_rows, indent=2))

    # LaTeX outputs
    (args.output_dir / "per_concept.tex").write_text(
        latex_atomic_table(atomic, top_k=args.top_k_atomic,
                           min_n=args.min_n_atomic, model_label=args.model_label))
    (args.output_dir / "pairwise_lift.tex").write_text(
        latex_lift_table(lift_rows, top_synergy=args.top_k_synergy,
                         top_interference=args.top_k_interference,
                         model_label=args.model_label))

    write_summary_txt(atomic, lift_rows, args.output_dir / "summary.txt",
                      min_n_atomic=args.min_n_atomic)

    print(f"\nWrote outputs to {args.output_dir}/")
    for f in ("per_concept.json", "per_concept.tex", "pairwise_lift.json",
              "pairwise_lift.tex", "summary.txt"):
        print(f"  - {f}")


if __name__ == "__main__":
    main()
