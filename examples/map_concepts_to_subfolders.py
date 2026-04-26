#!/usr/bin/env python3
"""
Build concept <-> subfolder mappings by reading each subfolder's log file
(``server_request.log`` by default).

No fuzzy scoring is used. Concept IDs are extracted directly from log lines
such as:
  "... obstruction_near: pos=5/5, neg=5/5 ..."
or inline concept lists if present.

Examples:
  python examples/map_concepts_to_subfolders.py \
      --images-root runs_12370_model_x

  python examples/map_concepts_to_subfolders.py \
      --images-root runs_12370_model_x \
      --recursive \
      --log-name server_request.log \
      --output-json mapping.json

  python examples/map_concepts_to_subfolders.py \
      --images-root runs_12370_model_x \
      --recursive \
      --concept obstruction_near
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Set


_SCORE_LINE_RE = re.compile(r"([a-zA-Z0-9_]+)\s*:\s*pos\s*=\s*\d+/\d+\s*,\s*neg\s*=\s*\d+/\d+")
_CONCEPT_LIST_RE = re.compile(r"concepts?\s*=\s*\[([^\]]+)\]", flags=re.IGNORECASE)
_CONCEPTS_LINE_RE = re.compile(r"Concepts:\s*\[([^\]]*)\]")
_ACCURACY_LINE_RE = re.compile(r"Accuracy:\s*([0-9]+(?:\.[0-9]+)?)%\s*\((\d+)\s*/\s*(\d+)\)")


def _extract_concepts_from_log(text: str) -> List[str]:
    found: Set[str] = set()

    # Pattern 0: "Concepts: ['obstruction_near', 'bus_stop']"
    for m in _CONCEPTS_LINE_RE.finditer(text):
        raw = m.group(1)
        parts = [p.strip().strip("'\"") for p in raw.split(",")]
        for p in parts:
            if p and re.match(r"^[a-zA-Z0-9_]+$", p):
                found.add(p)

    # Pattern 1: "obstruction_near: pos=5/5, neg=5/5"
    for m in _SCORE_LINE_RE.finditer(text):
        found.add(m.group(1).strip())

    # Pattern 2: "concepts=[bus_stop, cone, obstruction_near]"
    for m in _CONCEPT_LIST_RE.finditer(text):
        raw = m.group(1)
        parts = re.split(r"[,\s]+", raw)
        for p in parts:
            p = p.strip().strip("'\"")
            if p and re.match(r"^[a-zA-Z0-9_]+$", p):
                found.add(p)

    return sorted(found)


def _extract_failure_rate_from_log(text: str) -> Optional[float]:
    """
    Extract failure rate from an accuracy summary line in server_request.log.

    Example:
      "Accuracy: 20.0% (1/5)" -> failure_rate = 0.8
    """
    m = _ACCURACY_LINE_RE.search(text)
    if not m:
        return None
    try:
        acc_pct = float(m.group(1))
    except ValueError:
        return None
    acc = acc_pct / 100.0
    # Clamp for safety against malformed logs.
    acc = max(0.0, min(1.0, acc))
    return 1.0 - acc


def _discover_subfolders(root: Path, recursive: bool, log_name: str) -> List[Path]:
    if recursive:
        logs = sorted(root.rglob(log_name))
        return sorted({p.parent for p in logs})
    # Immediate children only
    return sorted([p for p in root.iterdir() if p.is_dir()])


def main() -> None:
    ap = argparse.ArgumentParser(description="Map concepts to subfolders via request/eval logs")
    ap.add_argument("--images-root", required=True, help="Directory containing concept subfolders")
    ap.add_argument(
        "--log-name",
        default="server_request.log",
        help="Log filename to parse (default: server_request.log)",
    )
    ap.add_argument(
        "--recursive",
        action="store_true",
        help="Find log files recursively under --images-root (useful for nested run dirs)",
    )
    ap.add_argument(
        "--concept",
        action="append",
        default=[],
        help="Filter: return subfolders containing this concept (repeat flag for multiple concepts)",
    )
    ap.add_argument(
        "--output-json",
        default=None,
        help="Output JSON path (default: <images-root>/concept_subfolder_mapping.json)",
    )
    args = ap.parse_args()

    root = Path(args.images_root)
    if not root.exists() or not root.is_dir():
        raise SystemExit(f"--images-root must be an existing directory: {root}")

    subfolder_paths = _discover_subfolders(root, args.recursive, args.log_name)
    subfolders = [p.name for p in subfolder_paths]
    if not subfolders:
        raise SystemExit(f"No subfolders found under {root}")

    subfolder_to_concepts: Dict[str, List[str]] = {}
    concept_to_subfolders: Dict[str, List[str]] = {}
    concept_to_subfolders_with_failure: Dict[str, List[Dict[str, Optional[float]]]] = {}
    concept_set_to_subfolders: Dict[str, List[str]] = {}
    subfolder_to_failure_rate: Dict[str, Optional[float]] = {}
    unmatched_subfolders: List[str] = []

    for sub in subfolder_paths:
        sub_name = sub.name
        log_path = sub / args.log_name
        if not log_path.exists():
            unmatched_subfolders.append(sub_name)
            continue

        log_text = log_path.read_text(errors="ignore")
        concepts = _extract_concepts_from_log(log_text)
        if not concepts:
            unmatched_subfolders.append(sub_name)
            continue
        failure_rate = _extract_failure_rate_from_log(log_text)

        subfolder_to_concepts[sub_name] = concepts
        subfolder_to_failure_rate[sub_name] = failure_rate
        for c in concepts:
            concept_to_subfolders.setdefault(c, []).append(sub_name)
            concept_to_subfolders_with_failure.setdefault(c, []).append(
                {
                    "subfolder": sub_name,
                    "failure_rate": failure_rate,
                }
            )
        key = "|".join(sorted(concepts))
        concept_set_to_subfolders.setdefault(key, []).append(sub_name)

    for c in list(concept_to_subfolders.keys()):
        concept_to_subfolders[c] = sorted(concept_to_subfolders[c])
    for c in list(concept_to_subfolders_with_failure.keys()):
        concept_to_subfolders_with_failure[c] = sorted(
            concept_to_subfolders_with_failure[c],
            key=lambda d: d["subfolder"],
        )
    for k in list(concept_set_to_subfolders.keys()):
        concept_set_to_subfolders[k] = sorted(concept_set_to_subfolders[k])

    concept_filter = [c.strip() for c in args.concept if c and c.strip()]
    concept_filter_matches: Dict[str, List[str]] = {}
    concept_filter_paths: Dict[str, List[str]] = {}
    concept_filter_matches_with_failure: Dict[str, List[Dict[str, Optional[float]]]] = {}
    for c in concept_filter:
        matches = sorted(concept_to_subfolders.get(c, []))
        concept_filter_matches[c] = matches
        concept_filter_paths[c] = [str(root / m) for m in matches]
        concept_filter_matches_with_failure[c] = [
            {
                "subfolder": m,
                "path": str(root / m),
                "failure_rate": subfolder_to_failure_rate.get(m),
            }
            for m in matches
        ]

    entries = [
        {
            "subfolder": sub_name,
            "fr": subfolder_to_failure_rate.get(sub_name),
            "concepts": subfolder_to_concepts[sub_name],
        }
        for sub_name in sorted(subfolder_to_concepts.keys())
    ]

    # Optional filtered view on the same compact schema.
    filtered_entries = []
    if concept_filter:
        requested = set(concept_filter)
        for e in entries:
            if requested.issubset(set(e["concepts"])):
                filtered_entries.append(e)

    out = {
        "images_root": str(root),
        "recursive": bool(args.recursive),
        "log_name": args.log_name,
        "n_subfolders": len(subfolders),
        "n_entries": len(entries),
        "entries": entries,
        "unmatched_subfolders": unmatched_subfolders,
        "concept_filter": concept_filter,
        "filtered_entries": filtered_entries,
    }

    out_path = Path(args.output_json) if args.output_json else (root / "concept_subfolder_mapping.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2))

    print(json.dumps(out, indent=2))
    print(f"\nWrote mapping to: {out_path}")


if __name__ == "__main__":
    main()

