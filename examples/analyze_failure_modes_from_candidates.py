#!/usr/bin/env python3
"""
Analyze failure-mode rate from phase-1 candidates JSONL.

Reports:
1) Percentage of the final N successfully evaluated concept sets whose
   failure rate is above a threshold.
2) Mean mutual Jaccard distance across those identified failure modes.

Example:
  python examples/analyze_failure_modes_from_candidates.py \
    --candidates-jsonl "results/.../hybridbeamgpthompson_candidates.jsonl" \
    --final-n 200 \
    --threshold 0.6
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Sequence


def _load_jsonl(path: Path) -> List[Dict]:
    rows: List[Dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def _rate(row: Dict) -> float:
    if "rate" in row:
        return float(row["rate"])
    failures = float(row.get("failures", 0))
    samples = float(row.get("samples", 0))
    return failures / samples if samples > 0 else 0.0


def _is_successfully_evaluated(row: Dict) -> bool:
    return (
        not bool(row.get("server_error", False))
        and not bool(row.get("all_parse_errors", False))
        and int(row.get("samples", 0) or 0) > 0
    )


def _jaccard_distance(a: Sequence[str], b: Sequence[str]) -> float:
    sa = set(a)
    sb = set(b)
    union = sa | sb
    if not union:
        return 0.0
    return 1.0 - (len(sa & sb) / len(union))


def _mean_mutual_jaccard(rows: Sequence[Dict]) -> float:
    n = len(rows)
    if n < 2:
        return 0.0
    total = 0.0
    pairs = 0
    for i in range(n):
        for j in range(i + 1, n):
            total += _jaccard_distance(rows[i].get("concept_ids", []), rows[j].get("concept_ids", []))
            pairs += 1
    return total / pairs if pairs else 0.0


def main() -> None:
    ap = argparse.ArgumentParser(description="Analyze failure-mode rate from candidates JSONL.")
    ap.add_argument("--candidates-jsonl", required=True, help="Path to candidates JSONL file")
    ap.add_argument("--final-n", type=int, default=200, help="Use final N successfully evaluated rows (default: 200)")
    ap.add_argument("--threshold", type=float, default=0.6, help="Failure-rate threshold in [0,1] (default: 0.6)")
    args = ap.parse_args()

    path = Path(args.candidates_jsonl)
    if not path.exists():
        raise SystemExit(f"Candidates file not found: {path}")

    rows = _load_jsonl(path)
    successful = [r for r in rows if _is_successfully_evaluated(r)]
    if not successful:
        raise SystemExit("No successfully evaluated rows found.")

    final_n = max(1, int(args.final_n))
    threshold = float(args.threshold)
    final_rows = successful[-final_n:]

    failure_modes = [r for r in final_rows if _rate(r) > threshold]
    pct_failure_modes = 100.0 * len(failure_modes) / len(final_rows)
    mean_jaccard = _mean_mutual_jaccard(failure_modes)
    overall_failure_rate = sum(r.get("failures", 0) for r in final_rows) / sum(r.get("samples", 0) for r in final_rows) if sum(r.get("samples", 0) for r in final_rows) > 0 else 0.0


    out = {
        "candidates_jsonl": str(path),
        "total_rows": len(rows),
        "successful_rows_total": len(successful),
        "final_n_requested": final_n,
        "final_n_used": len(final_rows),
        "threshold": threshold,
        "failure_mode_count": len(failure_modes),
        "failure_mode_percent": pct_failure_modes,
        "failure_mode_mean_mutual_jaccard_distance": mean_jaccard,
        "overall_failure_rate": overall_failure_rate,
    }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

