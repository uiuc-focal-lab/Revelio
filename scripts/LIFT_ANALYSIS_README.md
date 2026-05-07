# Lift analysis scripts

Replicate the per-concept and pairwise (lift) failure-mode decomposition from
the Revelio paper appendix on a new domain (e.g. indoor safety).

## Contents

- `lift_analysis.py` — per-model atomic + pairwise analysis (compute R, F, lift)
- `lift_cross_model_heatmap.py` — three-panel cross-model heatmap (F | rank | R)

Both are self-contained Python scripts. They consume the same candidate JSONL
files that Revelio writes during a search run, so any new model/domain run
already produces the right inputs.

## Required input format

A single line in the candidate JSONL file is one returned scene composition:

```json
{
  "concept_ids": ["debris_far", "town_town02"],
  "rule_name": "Collidable on Road Far",
  "rate": 1.0,
  "samples": 5,
  "failures": 5,
  "concept_scores": {
    "debris_far":   {"pos_correct": 4, "pos_total": 5, "neg_correct": 5, "neg_total": 5},
    "town_town02":  {"pos_correct": 0, "pos_total": 0, "neg_correct": 0, "neg_total": 0}
  },
  "server_error": false,
  "all_parse_errors": false
}
```

Required keys per line: `concept_ids`, `rate`, `samples`, `failures`.
Optional but used: `concept_scores` (per-concept perception probe results
from the run; needed for `R(c)`).

The driving runs write this format to
`results/<run-dir>/experiment_<TS>/<algo>_candidates.jsonl`.
The same path will hold the indoor candidates after running the indoor experiment.

## Per-model analysis

Compute the atomic + pairwise lift tables for one model:

```bash
python scripts/lift_analysis.py \
  --candidates path/to/<algo1>_candidates.jsonl \
               path/to/<algo2>_candidates.jsonl \
  --output-dir analysis/<model_name> \
  --model-label "Model Name (thinking)"
```

Multiple `--candidates` files are pooled (e.g. beam + GPTS for one model).

Outputs:

- `per_concept.json` — full per-concept stats (used by the cross-model script)
- `per_concept.tex` — top-10 atomic table, drop-in LaTeX
- `pairwise_lift.json` — full per-pair lift stats
- `pairwise_lift.tex` — top synergies + interferences, drop-in LaTeX
- `summary.txt` — human-readable summary of the top atomic + pair entries

Lift is computed under the **independence baseline**:

```
Lift(A, B) = SFR[A∪B] - (F(A) + F(B) - F(A) F(B))
```

so positive lift = synergy beyond independence, negative lift = interference.

### Tunable knobs

- `--min-n-atomic 10` — minimum returned-composition count to include a concept
  in the atomic and pairwise tables. Lower = noisier per-concept estimates.
- `--min-n-pair 2` — minimum joint count to include a pair.
- `--top-k-atomic 10` / `--top-k-synergy 5` / `--top-k-interference 5`
  — table sizes.

The defaults match the driving paper appendix exactly.

## Cross-model heatmap

After running `lift_analysis.py` per model, build the three-panel cross-model
heatmap (F | rank-within-model | R), with same row order across panels:

```bash
python scripts/lift_cross_model_heatmap.py \
  --model "Gemini (min)"      analysis/gemini_min/per_concept.json \
  --model "Gemini (med)"      analysis/gemini_med/per_concept.json \
  --model "Gemini (high)"     analysis/gemini_high/per_concept.json \
  --model "Sonnet"            analysis/sonnet/per_concept.json \
  --model "Haiku"             analysis/haiku/per_concept.json \
  --model "Qwen"              analysis/qwen/per_concept.json \
  --output-dir analysis/cross_model
```

Outputs:

- `cross_model_heatmap.png` — three-panel figure
- `cross_model_data.json` — full matrix + labels
- `cross_model_top5_per_model.txt` — top-5-per-model companion table

Panel-color convention: **darker red = more concerning** in every panel
(high failure rate, top rank, or low recognition rate). The reader needs only
this single rule to interpret the figure.

### Tunable knobs

- `--min-coverage 3` — concepts must appear in this many models with `--min-n`
- `--min-n 5` — per-model count threshold for inclusion
- `--impute-r` — fill missing R cells with the across-model mean for that
  concept (the missing cells render in italic font; you should disclose this
  in the figure caption)

## Verification

The `lift_analysis.py` script reproduces the driving appendix tables exactly:

```bash
# Should match latex_lift_section.tex Table 'rq2-concepts' and 'rq2-lift'
python scripts/lift_analysis.py \
  --candidates results/driving_comparison_medium/experiment_20260427_072315/beam_candidates.jsonl \
               results/driving_comparison_medium/experiment_20260427_072315/hybridbeamgpthompson_candidates.jsonl \
  --output-dir /tmp/verify --model-label "Gemini-3-Flash medium"

cat /tmp/verify/summary.txt
```

You should see `town_town02 33.3%`, `obstruction_near 27.0%` etc. as the top
atomic concepts, and `obstruction_far + town_town02 lift=-44.0%` and similar
entries among the interferences.

## Notes for indoor

If the indoor concept catalog uses different naming conventions, the
`canon()` function in `lift_analysis.py` only strips the `_0` suffix (used by
driving compositional modifiers). If indoor uses different suffixes, adjust
`canon()` accordingly. Otherwise the same scripts work as-is once indoor
candidate JSONLs exist.
