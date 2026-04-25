"""Serialization utilities for saving/loading Phase 1 results."""

import json
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from scenic_builder.data_types import (
    ProposalResult,
    SampleResult,
    ConceptScore,
    SceneProposal,
    SearchResult,
    StepResult,
)
from scenic_builder.unified_scene_system import (
    SceneIR,
    Entity,
    RelSpec,
    Range,
    HeadingSpec,
    Constraint,
    Region,
    Behavior,
)


def _serialize_value(v: Any) -> Any:
    """Recursively serialize a value to JSON-compatible format."""
    if v is None:
        return None
    if isinstance(v, (str, int, float, bool)):
        return v
    if isinstance(v, set):
        return {"__set__": list(v)}
    if isinstance(v, tuple):
        return {"__tuple__": list(v)}
    if isinstance(v, Range):
        return {"__type__": "Range", "min": v.min, "max": v.max}
    if isinstance(v, RelSpec):
        return {
            "__type__": "RelSpec",
            "anchor": v.anchor,
            "op": v.op,
            "frame": v.frame,
            "params": _serialize_value(v.params),
        }
    if isinstance(v, HeadingSpec):
        return {
            "__type__": "HeadingSpec",
            "kind": v.kind,
            "value": v.value,
        }
    if isinstance(v, Entity):
        return {
            "__type__": "Entity",
            "id": v.id,
            "cls": v.cls,
            "attrs": _serialize_value(v.attrs),
            "tags": _serialize_value(v.tags),
            "blueprint": v.blueprint,
            "pos": _serialize_value(v.pos),
            "heading": _serialize_value(v.heading),
            "created_by": v.created_by,
            "modified_by": v.modified_by,
        }
    if isinstance(v, Constraint):
        return {
            "__type__": "Constraint",
            "expr": v.expr,
            "strength": v.strength,
            "added_by": v.added_by,
            # Skip ast - complex to serialize and not needed for re-evaluation
        }
    if isinstance(v, Region):
        return {
            "__type__": "Region",
            "name": v.name,
            "kind": v.kind,
            "params": _serialize_value(v.params),
        }
    if isinstance(v, Behavior):
        return {
            "__type__": "Behavior",
            "name": v.name,
            "args": _serialize_value(v.args),
            "added_by": v.added_by,
        }
    if isinstance(v, SceneIR):
        return {
            "__type__": "SceneIR",
            "entities": {k: _serialize_value(e) for k, e in v.entities.items()},
            "regions": {k: _serialize_value(r) for k, r in v.regions.items()},
            "constraints": [_serialize_value(c) for c in v.constraints],
            "behaviors": [_serialize_value(b) for b in v.behaviors],
            "type_counters": v.type_counters,
            "metadata": _serialize_value(v.metadata),
        }
    if isinstance(v, dict):
        return {str(k): _serialize_value(val) for k, val in v.items()}
    if isinstance(v, list):
        return [_serialize_value(x) for x in v]
    # Fallback for other types
    return str(v)


def _deserialize_value(v: Any) -> Any:
    """Recursively deserialize a value from JSON format."""
    if v is None:
        return None
    if isinstance(v, (str, int, float, bool)):
        return v
    if isinstance(v, dict):
        if "__set__" in v:
            return set(v["__set__"])
        if "__tuple__" in v:
            return tuple(v["__tuple__"])
        t = v.get("__type__")
        if t == "Range":
            return Range(min=v["min"], max=v["max"])
        if t == "RelSpec":
            return RelSpec(
                anchor=v["anchor"],
                op=v["op"],
                frame=v.get("frame", "anchor"),
                params=_deserialize_value(v.get("params", {})),
            )
        if t == "HeadingSpec":
            return HeadingSpec(kind=v["kind"], value=v.get("value"))
        if t == "Entity":
            return Entity(
                id=v["id"],
                cls=v["cls"],
                attrs=_deserialize_value(v.get("attrs", {})),
                tags=_deserialize_value(v.get("tags", set())),
                blueprint=v.get("blueprint"),
                pos=_deserialize_value(v.get("pos")),
                heading=_deserialize_value(v.get("heading")),
                created_by=v.get("created_by"),
                modified_by=v.get("modified_by", []),
            )
        if t == "Constraint":
            return Constraint(
                expr=v.get("expr"),
                strength=v.get("strength", "hard"),
                added_by=v.get("added_by"),
            )
        if t == "Region":
            return Region(
                name=v["name"],
                kind=v["kind"],
                params=_deserialize_value(v.get("params", {})),
            )
        if t == "Behavior":
            return Behavior(
                name=v["name"],
                args=_deserialize_value(v.get("args", {})),
                added_by=v.get("added_by"),
            )
        if t == "SceneIR":
            ir = SceneIR()
            ir.entities = {k: _deserialize_value(e) for k, e in v.get("entities", {}).items()}
            ir.regions = {k: _deserialize_value(r) for k, r in v.get("regions", {}).items()}
            ir.constraints = [_deserialize_value(c) for c in v.get("constraints", [])]
            ir.behaviors = [_deserialize_value(b) for b in v.get("behaviors", [])]
            ir.type_counters = v.get("type_counters", {})
            ir.metadata = _deserialize_value(v.get("metadata", {}))
            return ir
        # Regular dict
        return {k: _deserialize_value(val) for k, val in v.items()}
    if isinstance(v, list):
        return [_deserialize_value(x) for x in v]
    return v


def serialize_candidate(result: ProposalResult) -> Dict[str, Any]:
    """Serialize a ProposalResult to a JSON-compatible dict."""
    return {
        "proposal": {
            "scene_ir": _serialize_value(result.proposal.scene_ir),
            "concept_ids": result.proposal.concept_ids,
            "question": result.proposal.question,
            "expected_answer": result.proposal.expected_answer,
            "expected_answer_option": result.proposal.expected_answer_option,
            "rule_name": result.proposal.rule_name,
            "artifact": result.proposal.artifact,
        },
        "mean_failure": result.mean_failure,
        "variance": result.variance,
        "n_samples": result.n_samples,
        "sample_results": [
            {
                "correct": sr.correct,
                "vlm_response": sr.vlm_response,
                "parse_error": sr.parse_error,
                "seed": sr.seed,
                "frame_path": sr.frame_path,
            }
            for sr in result.sample_results
        ],
        "concept_scores": {
            k: {
                "concept_id": cs.concept_id,
                "pos_correct": cs.pos_correct,
                "pos_total": cs.pos_total,
                "neg_correct": cs.neg_correct,
                "neg_total": cs.neg_total,
            }
            for k, cs in result.concept_scores.items()
        },
        "server_error": result.server_error,
        "all_parse_errors": result.all_parse_errors,
        "error_message": result.error_message,
    }


def deserialize_candidate(data: Dict[str, Any]) -> ProposalResult:
    """Deserialize a ProposalResult from JSON dict."""
    prop_data = data["proposal"]
    proposal = SceneProposal(
        scene_ir=_deserialize_value(prop_data["scene_ir"]),
        concept_ids=prop_data["concept_ids"],
        concept_map={},  # Not needed for verification
        question=prop_data["question"],
        expected_answer=prop_data["expected_answer"],
        expected_answer_option=prop_data.get("expected_answer_option", "A"),
        rule_name=prop_data["rule_name"],
        artifact=prop_data.get("artifact"),
    )
    return ProposalResult(
        proposal=proposal,
        mean_failure=data["mean_failure"],
        variance=data["variance"],
        n_samples=data["n_samples"],
        sample_results=[
            SampleResult(
                correct=sr["correct"],
                vlm_response=sr["vlm_response"],
                parse_error=sr.get("parse_error", False),
                seed=sr.get("seed"),
                frame_path=sr.get("frame_path"),
            )
            for sr in data.get("sample_results", [])
        ],
        concept_scores={
            k: ConceptScore(
                concept_id=cs["concept_id"],
                pos_correct=cs["pos_correct"],
                pos_total=cs["pos_total"],
                neg_correct=cs["neg_correct"],
                neg_total=cs["neg_total"],
            )
            for k, cs in data.get("concept_scores", {}).items()
        },
        server_error=data.get("server_error", False),
        all_parse_errors=data.get("all_parse_errors", False),
        error_message=data.get("error_message"),
    )


def save_phase1_results(
    path: Path,
    candidates: List[ProposalResult],
    iterations: int,
    knowledge_bank_summary: Dict[str, Any],
    config: Optional[Dict[str, Any]] = None,
) -> None:
    """Save Phase 1 search results to JSON file."""
    data = {
        "phase": 1,
        "iterations": iterations,
        "num_candidates": len(candidates),
        "candidates": [serialize_candidate(c) for c in candidates],
        "knowledge_bank_summary": knowledge_bank_summary,
        "config": config or {},
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
    print(f"Saved {len(candidates)} candidates to {path}")


def load_phase1_results(path: Path) -> Dict[str, Any]:
    """Load Phase 1 search results from JSON file."""
    with open(path) as f:
        data = json.load(f)
    candidates = [deserialize_candidate(c) for c in data["candidates"]]
    return {
        "candidates": candidates,
        "iterations": data["iterations"],
        "knowledge_bank_summary": data.get("knowledge_bank_summary", {}),
        "config": data.get("config", {}),
    }
