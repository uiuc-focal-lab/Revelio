#!/usr/bin/env python
"""Cross-model atomic concept analysis: 3-panel heatmap (F | rank | R).

Takes the per_concept.json outputs from `lift_analysis.py` for each model,
computes a row of metrics per (concept, model), and renders a single 3-panel
figure. All three panels use the same convention: darker red = more concerning
(high F, top rank, or low R).

Usage:
    python scripts/lift_cross_model_heatmap.py \\
        --model "Gemini (min)"   analysis/gemini_min/per_concept.json \\
        --model "Gemini (med)"   analysis/gemini_med/per_concept.json \\
        --model "Sonnet"         analysis/sonnet/per_concept.json \\
        --model "Haiku"          analysis/haiku/per_concept.json \\
        --output-dir analysis/cross_model

Pass each model with `--model "Display Label" path/to/per_concept.json`.

Filters:
  --min-coverage 3   concepts must appear in at least N models (with n>=min_n)
  --min-n 5          per-model n threshold for inclusion
  --impute-r         fill missing R cells with the across-model mean (italicized
                     in the figure; disclose in caption)

Outputs:
  cross_model_heatmap.png      figure
  cross_model_data.json        machine-readable matrix + row/col labels
  cross_model_top5_per_model.txt   companion top-5-per-model table

This is the script that produced the driving paper figure
(`concept_cross_model_heatmap.png`).
"""
from __future__ import annotations
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    print("ERROR: matplotlib required. Install with: pip install matplotlib", file=sys.stderr)
    sys.exit(1)


def load_per_concept(path: Path) -> dict[str, dict]:
    with open(path) as f:
        return json.load(f)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", action="append", nargs=2, metavar=("LABEL", "PATH"),
                   required=True,
                   help="Repeat once per model: label + path/to/per_concept.json")
    p.add_argument("--output-dir", required=True, type=Path)
    p.add_argument("--min-coverage", type=int, default=3,
                   help="Concepts must appear in this many models (default: 3)")
    p.add_argument("--min-n", type=int, default=5,
                   help="Per-model n threshold for inclusion in coverage count (default: 5)")
    p.add_argument("--impute-r", action="store_true",
                   help="Fill missing R cells with across-model mean for that concept "
                        "(italicized in figure; you should disclose this in caption).")
    args = p.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Load per-model per-concept stats
    per_model: dict[str, dict[str, dict]] = {}
    for label, path in args.model:
        per_model[label] = load_per_concept(Path(path))
        print(f"Loaded {label}: {len(per_model[label])} concepts from {path}")

    # Pick concepts that pass coverage filter
    all_concepts = set()
    for d in per_model.values():
        all_concepts.update(d.keys())
    ok = [c for c in all_concepts
          if sum(1 for d in per_model.values()
                 if c in d and d[c].get("n", 0) >= args.min_n) >= args.min_coverage]
    # Sort by mean F across models that have it
    ok.sort(key=lambda c: -np.mean([d[c]["F"] for d in per_model.values()
                                     if c in d and d[c].get("F") is not None]))
    print(f"\n{len(ok)} concepts pass coverage filter (>="
          f"{args.min_coverage} models with n>={args.min_n})")

    models = list(per_model.keys())
    nC, nM = len(ok), len(models)

    # Build matrices
    F_mat = np.full((nC, nM), np.nan)
    R_mat = np.full((nC, nM), np.nan)
    for i, c in enumerate(ok):
        for j, m in enumerate(models):
            d = per_model[m].get(c, {})
            if d.get("n", 0) >= args.min_n:
                if d.get("F") is not None:
                    F_mat[i, j] = d["F"] * 100
                if d.get("R") is not None:
                    R_mat[i, j] = d["R"] * 100

    # Rank within each model column (1 = hardest)
    RANK_mat = np.full((nC, nM), np.nan)
    for j in range(nM):
        col = F_mat[:, j]
        valid_idx = np.where(~np.isnan(col))[0]
        sorted_idx = valid_idx[np.argsort(-col[valid_idx])]
        for r, i in enumerate(sorted_idx, 1):
            RANK_mat[i, j] = r

    # Optional R imputation (cross-model mean per concept) — italicize in figure
    imputed_mask = np.zeros_like(R_mat, dtype=bool)
    if args.impute_r:
        for i, c in enumerate(ok):
            valid = R_mat[i, :][~np.isnan(R_mat[i, :])]
            if len(valid) == 0:
                continue
            mean_R = float(valid.mean())
            for j in range(nM):
                if not np.isnan(F_mat[i, j]) and np.isnan(R_mat[i, j]):
                    R_mat[i, j] = mean_R
                    imputed_mask[i, j] = True

    # Plot 3-panel heatmap
    fig, axes = plt.subplots(1, 3, figsize=(13, max(7, nC * 0.32)))
    cmap = plt.cm.Reds.copy(); cmap.set_bad("lightgray")

    def plot_panel(ax, mat, title, vmin, vmax, fmt_cell, cell_red_above, italic_mask=None):
        im = ax.imshow(mat, aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_xticks(range(nM))
        ax.set_xticklabels(models, fontsize=9, rotation=35, ha="right")
        ax.set_yticks(range(nC)); ax.set_yticklabels(ok, fontsize=8)
        for i in range(nC):
            for j in range(nM):
                v = mat[i, j]
                if not np.isnan(v):
                    color = "white" if v > cell_red_above else "black"
                    style = "italic" if italic_mask is not None and italic_mask[i, j] else "normal"
                    ax.text(j, i, fmt_cell(v), ha="center", va="center",
                            color=color, fontsize=7, fontstyle=style)
                else:
                    ax.text(j, i, "–", ha="center", va="center", color="gray", fontsize=7)
        ax.set_title(title, fontsize=10)
        return im

    im1 = plot_panel(axes[0], F_mat,
                     "$F(c, m)$  —  failure rate (%)\n(red = high failure)",
                     0, 100, lambda v: f"{v:.0f}", 55)
    plt.colorbar(im1, ax=axes[0], shrink=0.6, label="F  %")

    RANK_inv = np.where(np.isnan(RANK_mat), np.nan, (nC + 1) - RANK_mat)
    im2 = plot_panel(axes[1], RANK_inv,
                     "Rank within model\n(red = top-hardest for this model)",
                     1, nC, lambda v: f"{int((nC + 1) - v)}", nC * 0.55)
    cb2 = plt.colorbar(im2, ax=axes[1], shrink=0.6, label="rank (1 = hardest)")
    cb2.set_ticks([1, nC // 4, nC // 2, 3 * nC // 4, nC])
    cb2.set_ticklabels([str(nC), str(nC - nC // 4 + 1), str(nC // 2 + 1), str(nC // 4 + 1), "1"])

    R_inv = np.where(np.isnan(R_mat), np.nan, 100 - R_mat)
    im3 = plot_panel(axes[2], R_inv,
                     "$R(c, m)$  —  recognition rate (%)\n(red = poor recognition)",
                     0, 100, lambda v: f"{100 - v:.0f}", 55,
                     italic_mask=imputed_mask if args.impute_r else None)
    cb3 = plt.colorbar(im3, ax=axes[2], shrink=0.6, label="R  %")
    cb3.set_ticks([0, 25, 50, 75, 100])
    cb3.set_ticklabels(["100", "75", "50", "25", "0"])

    plt.suptitle("Cross-model concept analysis — failure rate, rank, recognition",
                 fontsize=12, y=1.005)
    plt.tight_layout()

    out_png = args.output_dir / "cross_model_heatmap.png"
    plt.savefig(out_png, dpi=150, bbox_inches="tight")
    print(f"\nSaved figure: {out_png}")

    # Save matrices + concept list
    payload = {
        "models": models,
        "concepts": ok,
        "F_pct": F_mat.tolist(),
        "R_pct": R_mat.tolist(),
        "rank": RANK_mat.tolist(),
        "imputed_R_mask": imputed_mask.tolist(),
        "config": {"min_coverage": args.min_coverage, "min_n": args.min_n,
                   "imputed_R": args.impute_r},
    }
    out_json = args.output_dir / "cross_model_data.json"
    out_json.write_text(json.dumps(payload, indent=2,
                                    default=lambda o: None if isinstance(o, float) and np.isnan(o) else o))
    print(f"Saved data: {out_json}")

    # Top-5 per model companion table
    out_top5 = args.output_dir / "cross_model_top5_per_model.txt"
    with open(out_top5, "w") as f:
        f.write("Top-5 hardest concepts per model (by F):\n\n")
        for j, m in enumerate(models):
            pairs = [(ok[i], F_mat[i, j]) for i in range(nC) if not np.isnan(F_mat[i, j])]
            pairs.sort(key=lambda x: -x[1])
            f.write(f"{m}:\n")
            for c, v in pairs[:5]:
                f.write(f"  {c:<28} {v:>5.1f}%\n")
            f.write("\n")
    print(f"Saved top-5 table: {out_top5}")


if __name__ == "__main__":
    main()
