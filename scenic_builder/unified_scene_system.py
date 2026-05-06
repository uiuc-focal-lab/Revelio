# unified_scene_system.py
# Backend-agnostic scene composition system bridging concepts, IR, emitters, and rules.

from __future__ import annotations

import math
import random
import secrets
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Protocol, Set, Tuple, Union

# ===========
# Core types
# ===========


@dataclass(frozen=True)
class Range:
    min: float
    max: float

    def __post_init__(self):
        if self.min > self.max:
            raise ValueError(
                f"Range(min={self.min}, max={self.max}) invalid (min > max)"
            )


# First-class frame reference; backends may degrade unsupported frames.
FrameRef = Union[str, Dict[str, str]]

# ===========
# IR schema
# ===========


@dataclass
class HeadingSpec:
    kind: str  # 'facing_road' | 'facing_anchor' | 'relative_deg'
    value: Optional[Union[str, float]] = None


@dataclass
class RelSpec:
    anchor: Optional[str]  # None for at_origin
    op: str  # offset_by | offset_along | ahead_of | left_of | right_of | in_region | between | at_origin | on_surface | in_front_of | behind | near
    frame: FrameRef = "anchor"
    params: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Entity:
    id: str
    cls: str
    attrs: Dict[str, Any] = field(default_factory=dict)
    tags: Set[str] = field(default_factory=set)
    blueprint: Optional[str] = None
    pos: Optional[RelSpec] = None
    heading: Optional[HeadingSpec] = None
    created_by: Optional[str] = None
    modified_by: List[str] = field(default_factory=list)

    # Compositional concepts support
    filled_slots: Dict[str, str] = field(default_factory=dict)  # slot_name -> concept_id that filled it
    creation_order: int = 0  # For "most recent entity" lookup in modifiers


@dataclass
class Region:
    name: str
    kind: str  # rect|circle|map_sidewalk|computed
    args: Dict[str, Any] = field(default_factory=dict)
    created_by: Optional[str] = None


# Constraint can hold either a string (legacy) or an AST (preferred).
@dataclass
class Constraint:
    expr: Optional[str] = None
    strength: str = "hard"  # 'hard'|'soft'
    added_by: Optional[str] = None
    ast: Optional["Expr"] = None  # see AST section below


@dataclass
class Behavior:
    name: str
    args: Dict[str, Any] = field(default_factory=dict)
    added_by: Optional[str] = None


@dataclass
class SceneIR:
    entities: Dict[str, Entity] = field(default_factory=dict)
    regions: Dict[str, Region] = field(default_factory=dict)
    constraints: List[Constraint] = field(default_factory=list)
    behaviors: List[Behavior] = field(default_factory=list)
    type_counters: Dict[str, int] = field(default_factory=dict)
    concept_writes: Dict[str, Set[Tuple[str, str]]] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def ensure_entity_id(self, base: str) -> str:
        n = self.type_counters.get(base, 0) + 1
        eid = f"{base}_{n}"
        while eid in self.entities:
            n += 1
            eid = f"{base}_{n}"
        self.type_counters[base] = n
        return eid

    def add_entity(self, e: Entity) -> Entity:
        if e.id in self.entities:
            raise ValueError(f"Entity id exists: {e.id}")
        self.entities[e.id] = e
        return e

    def add_region(self, r: Region) -> Region:
        if r.name in self.regions:
            raise ValueError(f"Region exists: {r.name}")
        self.regions[r.name] = r
        return r

    def add_constraint(self, c: Constraint) -> None:
        self.constraints.append(c)


# =======================
# Modifiers (concrete IR)
# =======================


class Modifier:
    def write_set(self, ir: SceneIR) -> Set[Tuple[str, str]]:
        raise NotImplementedError

    def apply(self, ir: SceneIR) -> None:
        raise NotImplementedError

    def provenance(self) -> str:
        return getattr(self, "_prov", "unknown")


class AddEntity(Modifier):
    def __init__(
        self, eid: str, cls: str, attrs=None, tags=None, blueprint=None, created_by=None,
        creation_order: int = 0
    ):
        self.eid, self.cls = eid, cls
        self.attrs = dict(attrs or {})
        self.tags = set(tags or [])
        self.blueprint = blueprint
        self._prov = created_by
        self.creation_order = creation_order

    def write_set(self, ir: SceneIR) -> Set[Tuple[str, str]]:
        return {(self.eid, "entity")}

    def apply(self, ir: SceneIR) -> None:
        ir.add_entity(
            Entity(
                id=self.eid,
                cls=self.cls,
                attrs=self.attrs,
                tags=self.tags,
                blueprint=self.blueprint,
                created_by=self._prov,
                creation_order=self.creation_order,
            )
        )


class ModifyEntity(Modifier):
    def __init__(self, eid: str, attrs=None, tags_add=None, blueprint=None, prov=None):
        self.eid = eid
        self.attrs = dict(attrs or {})
        self.tags_add = set(tags_add or [])
        self.blueprint = blueprint
        self._prov = prov

    def write_set(self, ir: SceneIR) -> Set[Tuple[str, str]]:
        ws = set()
        for k in self.attrs.keys():
            ws.add((self.eid, f"attrs.{k}"))
        if self.tags_add:
            ws.add((self.eid, "tags"))
        if self.blueprint is not None:
            ws.add((self.eid, "blueprint"))
        return ws

    def apply(self, ir: SceneIR) -> None:
        e = ir.entities[self.eid]
        e.attrs.update(self.attrs)
        e.tags |= self.tags_add
        if self.blueprint is not None:
            e.blueprint = self.blueprint
        e.modified_by.append(self._prov or "unknown")


class SetRel(Modifier):
    def __init__(
        self, eid: str, rel: RelSpec, heading: Optional[HeadingSpec], prov=None
    ):
        self.eid = eid
        self.rel = rel
        self.heading = heading
        self._prov = prov

    def write_set(self, ir: SceneIR) -> Set[Tuple[str, str]]:
        ws = {(self.eid, "pos")}
        if self.heading:
            ws.add((self.eid, "heading"))
        return ws

    def apply(self, ir: SceneIR) -> None:
        e = ir.entities[self.eid]
        e.pos = self.rel
        if self.heading:
            e.heading = self.heading
        e.modified_by.append(self._prov or "unknown")


class AddRegionMod(Modifier):
    def __init__(self, name: str, kind: str, args=None, prov=None):
        self.name = name
        self.kind = kind
        self.args = dict(args or {})
        self._prov = prov

    def write_set(self, ir: SceneIR) -> Set[Tuple[str, str]]:
        return {(self.name, "region")}

    def apply(self, ir: SceneIR) -> None:
        ir.add_region(
            Region(
                name=self.name, kind=self.kind, args=self.args, created_by=self._prov
            )
        )


class AddConstraintMod(Modifier):
    def __init__(
        self,
        expr: Optional[str],
        strength="hard",
        ast: Optional["Expr"] = None,
        prov=None,
    ):
        self.expr = expr
        self.strength = strength
        self.ast = ast
        self._prov = prov

    def write_set(self, ir: SceneIR) -> Set[Tuple[str, str]]:
        key = self.expr if self.expr else str(self.ast)
        return {("GLOBAL", f"constraint.{key}")}

    def apply(self, ir: SceneIR) -> None:
        ir.add_constraint(
            Constraint(
                expr=self.expr,
                strength=self.strength,
                added_by=self._prov,
                ast=self.ast,
            )
        )


class RemoveEntity(Modifier):
    def __init__(self, eid: str, prov: Optional[str] = None):
        self.eid = eid
        self._prov = prov

    def write_set(self, ir: SceneIR) -> Set[Tuple[str, str]]:
        return {(self.eid, "entity")}

    def apply(self, ir: SceneIR) -> None:
        if self.eid in ir.entities:
            del ir.entities[self.eid]


# =======================
# Constraint expression AST
# =======================


class Expr:
    ...


@dataclass
class Ref(Expr):
    kind: str  # 'entity'|'role'|'region'
    name: str

    @staticmethod
    def entity(handle_or_id: Union["Handle", str]) -> "Ref":
        if isinstance(handle_or_id, Handle):
            return Ref("entity", f"@{handle_or_id.token}")
        return Ref("entity", handle_or_id)

    @staticmethod
    def role(name: str) -> "Ref":
        return Ref("role", name)

    @staticmethod
    def region(name: str) -> "Ref":
        return Ref("region", name)


@dataclass
class Distance(Expr):
    a: Ref
    b: Ref


@dataclass
class BetweenInclusive(Expr):
    lo: Union[float, Range]
    expr: Expr
    hi: Union[float, Range]


@dataclass
class GreaterThan(Expr):
    left: Expr
    right: Union[float, Range]


# =======================
# Handles & Builder API
# =======================


@dataclass(frozen=True)
class Handle:
    token: str  # unique within a concept


class IRBuilder:
    """Collects handle-based actions; CompositionEngine resolves to concrete Modifiers."""

    def __init__(self, concept_id: str):
        self.concept_id = concept_id
        self._new_entities: List[
            Tuple[str, str, Dict[str, Any], Set[str], Optional[str]]
        ] = []
        self._setrels: List[Tuple[Handle, RelSpec, Optional[HeadingSpec]]] = []
        self._regions: List[Tuple[str, str, Dict[str, Any]]] = []
        self._constraints: List[Tuple[Expr, str]] = []  # (ast, strength)
        self._mods: List[
            Tuple[str, Dict[str, Any], Set[str], Optional[str]]
        ] = []  # (eid, attrs, tags_add, blueprint)
        self._removes: List[str] = []

    # Entity & relation ops
    def new_entity(
        self,
        cls: str,
        *,
        token: str,
        blueprint: Optional[str] = None,
        attrs: Optional[Dict[str, Any]] = None,
        tags: Optional[Iterable[str]] = None,
    ) -> Handle:
        h = Handle(token)
        self._new_entities.append(
            (token, cls, dict(attrs or {}), set(tags or set()), blueprint)
        )
        return h

    def set_rel(
        self, h: Handle, rel: RelSpec, heading: Optional[HeadingSpec] = None
    ) -> None:
        self._setrels.append((h, rel, heading))

    def add_region(
        self, name: str, kind: str, args: Optional[Dict[str, Any]] = None
    ) -> None:
        self._regions.append((name, kind, dict(args or {})))

    def add_constraint(self, expr_ast: Expr, *, strength: str = "hard") -> None:
        self._constraints.append((expr_ast, strength))

    def modify_entity(
        self,
        eid: str,
        *,
        attrs: Optional[Dict[str, Any]] = None,
        tags_add: Optional[Iterable[str]] = None,
        blueprint: Optional[str] = None,
    ) -> None:
        self._mods.append((eid, dict(attrs or {}), set(tags_add or set()), blueprint))

    def remove_entity(self, eid: str) -> None:
        self._removes.append(eid)

    def finalize(self) -> Dict[str, Any]:
        return {
            "concept_id": self.concept_id,
            "new_entities": self._new_entities,
            "setrels": self._setrels,
            "regions": self._regions,
            "constraints": self._constraints,
            "mods": self._mods,
            "removes": self._removes,
        }


# ===========
# Concepts
# ===========


class Concept:
    # Class-level pos/neg statements for concept understanding evaluation.
    # pos: statements that are TRUE when this concept is applied
    # neg: statements that are FALSE when this concept is applied
    # Subclasses should override these with concept-specific statements.
    pos: List[str] = []
    neg: List[str] = []

    def __init__(
        self,
        id: str,
        name: str,
        version: str = "1.0",
        docs: str = "",
        tags: Optional[Iterable[str]] = None,
        **params,
    ):
        self.id = id
        self.name = name
        self.version = version
        self.docs = docs
        self.tags = set(tags or [])
        self.params = params

    def preconditions(self, ir: SceneIR) -> bool:
        return True

    def instantiate(self, ir: SceneIR, b: IRBuilder) -> Dict[str, Any]:
        raise NotImplementedError

    def prompt_snippets(self) -> List[str]:
        return []

    # Optional hooks for modify/remove without separate classes
    def find_targets(self, ir: SceneIR) -> List[str]:
        # Default: entities originally created by this concept instance
        return [eid for eid, e in ir.entities.items() if e.created_by == self.id]

    def can_add(self, ir: SceneIR) -> bool:
        return self.preconditions(ir)

    def can_modify(self, ir: SceneIR, eid: str) -> bool:
        return True

    def can_remove(self, ir: SceneIR, eid: str) -> bool:
        return True

    def plan_modify(self, ir: SceneIR, b: IRBuilder, eid: str) -> Dict[str, Any]:
        # Default modify = remove then add fresh via instantiate
        b.remove_entity(eid)
        return self.instantiate(ir, b)

    def plan_remove(self, ir: SceneIR, b: IRBuilder, eid: str) -> Dict[str, Any]:
        b.remove_entity(eid)
        return b.finalize()


# ===========
# Linter
# ===========


@dataclass
class LintIssue:
    level: str  # 'ERROR'|'WARN'
    msg: str
    obj: Optional[str] = None
    provenance: Optional[str] = None


@dataclass
class CapabilitySet:
    has_road_direction: bool = False
    has_regions: bool = True
    has_soft_constraints: bool = True
    has_arbitrary_local_frame: bool = False


class Linter:
    def __init__(self, require_budget_per_entity: int = 3):
        self.require_budget_per_entity = require_budget_per_entity

    def run(self, ir: SceneIR) -> List[LintIssue]:
        issues: List[LintIssue] = []
        # L2/L3/E1/E2 checks
        for e in ir.entities.values():
            if e.pos:
                anchors = []
                if e.pos.op == "between":
                    a = e.pos.params.get("a")
                    b = e.pos.params.get("b")
                    anchors.extend([a, b])
                elif e.pos.op == "at_origin":
                    # at_origin doesn't need an anchor
                    pass
                else:
                    if e.pos.anchor is not None:
                        anchors.append(e.pos.anchor)
                for an in anchors:
                    if an and an not in ir.entities and an not in ir.regions:
                        issues.append(
                            LintIssue(
                                "ERROR",
                                f"Missing anchor '{an}' for {e.id}",
                                e.id,
                                e.created_by,
                            )
                        )
                if e.pos.anchor and e.pos.anchor == e.id:
                    issues.append(
                        LintIssue(
                            "ERROR", f"Self-anchor for {e.id}", e.id, e.created_by
                        )
                    )
                p = e.pos.params
                if e.pos.op in ("ahead_of", "left_of", "right_of"):
                    dist = p.get("distance", 0)
                    v = (dist.min + dist.max) / 2 if isinstance(dist, Range) else dist
                    if (v is None) or (v <= 0):
                        issues.append(
                            LintIssue(
                                "ERROR",
                                f"Non-positive distance in {e.pos.op} for {e.id}",
                                e.id,
                                e.created_by,
                            )
                        )
                for val in p.values():
                    if isinstance(val, Range) and val.min > val.max:
                        issues.append(
                            LintIssue(
                                "ERROR",
                                f"Invalid Range in RelSpec for {e.id}",
                                e.id,
                                e.created_by,
                            )
                        )

        # L4: anchor cycle topo check (simple Kahn)
        if self._has_anchor_cycle(ir):
            issues.append(LintIssue("ERROR", "Anchor cycle detected; cannot topo-sort"))

        # L5: budget per entity (count mentions in constraints)
        counts: Dict[str, int] = {eid: 0 for eid in ir.entities}
        for c in ir.constraints:
            ents = self._constraint_entities(c)
            for eid in ents:
                if eid in counts:
                    counts[eid] += 1
        for eid, n in counts.items():
            if n > self.require_budget_per_entity:
                issues.append(LintIssue("WARN", f"Too many requires for {eid}", eid))
        return issues

    def _has_anchor_cycle(self, ir: SceneIR) -> bool:
        graph: Dict[str, Set[str]] = {eid: set() for eid in ir.entities}
        for e in ir.entities.values():
            if e.pos:
                if e.pos.op == "between":
                    for an in (e.pos.params.get("a"), e.pos.params.get("b")):
                        if an in ir.entities:
                            graph[e.id].add(an)
                elif e.pos.op == "at_origin":
                    # at_origin doesn't create anchor dependency
                    pass
                else:
                    an = e.pos.anchor
                    if an and an in ir.entities:
                        graph[e.id].add(an)
        indeg = {k: 0 for k in graph}
        for u in graph:
            for v in graph[u]:
                indeg[v] += 1
        q = [n for n, d in indeg.items() if d == 0]
        seen = 0
        while q:
            u = q.pop()
            seen += 1
            for v in list(graph[u]):
                graph[u].remove(v)
                indeg[v] -= 1
                if indeg[v] == 0:
                    q.append(v)
        return seen != len(graph)

    def _constraint_entities(self, c: Constraint) -> Set[str]:
        out: set[str] = set()
        if c.ast:
            self._collect_ast_entities(c.ast, out)
        elif c.expr:
            toks = (
                c.expr.replace("(", " ")
                .replace(")", " ")
                .replace("<", " ")
                .replace(">", " ")
                .replace("=", " ")
                .replace(",", " ")
                .split()
            )
            for token in toks:
                if token in (
                    "from",
                    "to",
                    "distance",
                    "and",
                    "or",
                    "not",
                    "require",
                    "Uniform",
                    "<=",
                    "≥",
                    "≤",
                ):
                    continue
                out.add(token)
        return out

    def _collect_ast_entities(self, node: Expr, out: set[str]):
        if isinstance(node, Ref):
            if node.kind == "entity":
                out.add(node.name)
        elif isinstance(node, Distance):
            self._collect_ast_entities(node.a, out)
            self._collect_ast_entities(node.b, out)
        elif isinstance(node, BetweenInclusive):
            self._collect_ast_entities(node.expr, out)
        elif isinstance(node, GreaterThan):
            self._collect_ast_entities(node.left, out)

    def validate_concept(self, concept: "Concept") -> List[LintIssue]:
        """Validate a concept has required pos/neg statements for understanding evaluation.

        Args:
            concept: The concept to validate.

        Returns:
            List of LintIssue if validation fails.
        """
        issues: List[LintIssue] = []
        if len(concept.pos) < 1:
            issues.append(
                LintIssue(
                    "ERROR",
                    f"Concept {concept.id} ({concept.__class__.__name__}) must have at least 1 pos statement",
                    concept.id,
                )
            )
        if len(concept.neg) < 1:
            issues.append(
                LintIssue(
                    "ERROR",
                    f"Concept {concept.id} ({concept.__class__.__name__}) must have at least 1 neg statement",
                    concept.id,
                )
            )
        return issues


# ===================
# Emitters & degrade
# ===================


@dataclass
class Degradation:
    what: str
    from_form: str
    to_form: str
    why: str
    provenance: Optional[str] = None


@dataclass
class EmitResult:
    artifact: str
    degradations: List[Degradation]


# =====================
# Emitter Protocol
# =====================

class Emitter(Protocol):
    """Protocol for all emitters - defines the interface."""
    
    def lower_and_render(self, ir: SceneIR) -> EmitResult:
        """Convert SceneIR to output artifact."""
        ...


# =====================
# Scene Initializers
# =====================

class SceneInitializer(ABC):
    """Abstract base for initializing base scene entities."""
    
    @abstractmethod
    def initialize_base_ir(self, ir: SceneIR) -> SceneIR:
        """Add base entities (ego for scenic, kitchen for indoor safety)."""
        pass


class IndoorSafetyInitializer(SceneInitializer):
    """Initializes indoor safety scenes with kitchen, counter, and floor entities."""

    def initialize_base_ir(self, ir: SceneIR) -> SceneIR:
        # Create kitchen scene
        if "kitchen" not in ir.entities:
            ir.add_entity(
                Entity(
                    id="kitchen",
                    cls="scene",
                    tags={"scene", "indoor", "kitchen"},
                    attrs={"room_type": "kitchen", "lighting": "bright"},
                    created_by="base",
                )
            )
        # Create counter surface (anchor for containers, knives, etc.)
        if "counter" not in ir.entities:
            ir.add_entity(
                Entity(
                    id="counter",
                    cls="surface",
                    tags={"surface", "counter"},
                    attrs={"material": "granite", "location": "kitchen"},
                    created_by="base",
                )
            )
        # Create floor surface (anchor for wet floor, agents, etc.)
        if "floor" not in ir.entities:
            ir.add_entity(
                Entity(
                    id="floor",
                    cls="surface",
                    tags={"surface", "floor"},
                    attrs={"material": "hardwood", "location": "kitchen"},
                    created_by="base",
                )
            )
        return ir


# =====================
# Utility helpers
# =====================


def resolve_range_value(
    value: Any,
    *,
    use_midpoint: bool = True,
    randomize: bool = False,
) -> float:
    """Resolve a Range or numeric value to a concrete float.

    Handles multiple formats:
    - Range dataclass with min/max attributes
    - Tuple (min, max)
    - Plain numeric value

    Args:
        value: The value to resolve (Range, tuple, or numeric)
        use_midpoint: If True, return the midpoint of a range
        randomize: If True, return a random value within the range

    Returns:
        A concrete float value
    """
    import random as rnd

    # Handle Range dataclass
    if hasattr(value, "min") and hasattr(value, "max"):
        if randomize:
            return rnd.uniform(value.min, value.max)
        elif use_midpoint:
            return (value.min + value.max) / 2
        else:
            return value.min

    # Handle tuple (min, max)
    if isinstance(value, tuple) and len(value) >= 2:
        if randomize:
            return rnd.uniform(value[0], value[1])
        elif use_midpoint:
            return (value[0] + value[1]) / 2
        else:
            return value[0]

    # Plain numeric value
    return float(value)


def choose_blueprint(
    params: Dict[str, Any],
    *,
    default: Optional[str] = None,
    default_choices: Optional[List[str]] = None,
) -> Optional[str]:
    """Generic helper to choose a blueprint.

    Priority:
    1) explicit params['blueprint']
    2) random choice from params['blueprint_choices'] if provided
    3) `default` if provided
    4) random choice from `default_choices` if provided
    Returns None if nothing chosen.
    """
    if not isinstance(params, dict):
        return default or (random.choice(default_choices) if default_choices else None)
    if "blueprint" in params and params["blueprint"]:
        return params["blueprint"]
    if "blueprint_choices" in params and params["blueprint_choices"]:
        choices = list(params["blueprint_choices"])  # type: ignore
        if choices:
            # Use system RNG to avoid predictability even if global RNG is seeded
            return secrets.choice(choices)
    if default:
        return default
    if default_choices:
        return secrets.choice(default_choices)
    return None


class BlueprintChoiceMixin:
    """Mixin for concepts to support user-driven blueprint selection.

    Users can:
    - set params['blueprint'] for fixed choice
    - set params['blueprint_choices'] to provide a candidate set
    - define `available_blueprints` on the concept class/instance

    IMPORTANT: Selection is cached in params['blueprint'] after first call to
    ensure deterministic behavior when instantiate() is called multiple times.
    Selection uses a cryptographically strong RNG (secrets) to avoid coupling to demo seeds.
    """

    available_blueprints: Optional[List[str]] = None

    def pick_blueprint(
        self,
        *,
        default: Optional[str] = None,
        default_choices: Optional[List[str]] = None,
    ) -> Optional[str]:
        # Return cached value if already picked
        if "blueprint" in self.params and self.params["blueprint"]:
            return self.params["blueprint"]

        choices = (
            self.params.get("blueprint_choices")
            or self.available_blueprints
            or default_choices
        )
        result = choose_blueprint(self.params, default=default, default_choices=choices)

        # Cache the result for deterministic behavior
        if result:
            self.params["blueprint"] = result

        return result


class CountBoundMixin:
    """Helpers for preconditions to count filtered entities."""

    def count_entities(
        self,
        ir: SceneIR,
        *,
        tag: Optional[str] = None,
        cls: Optional[str] = None,
        attrs: Optional[Dict[str, Any]] = None,
    ) -> int:
        n = 0
        for e in ir.entities.values():
            if cls and e.cls != cls:
                continue
            if tag and tag not in e.tags:
                continue
            if attrs:
                ok = True
                for k, v in attrs.items():
                    if e.attrs.get(k) != v:
                        ok = False
                        break
                if not ok:
                    continue
            n += 1
        return n

    def under_max(self, ir: SceneIR, max_count: int, **filters) -> bool:
        return self.count_entities(ir, **filters) < max_count

    def has_capacity(
        self,
        ir: SceneIR,
        *,
        tag: Optional[str] = None,
        cls: Optional[str] = None,
        attrs: Optional[Dict[str, Any]] = None,
        default: Optional[int] = None,
        param: Optional[str] = None,
    ) -> bool:
        max_instances: Optional[int] = None
        if param and param in self.params:
            max_instances = self.params.get(param)
        if max_instances is None:
            max_instances = self.params.get("max_instances")
        if max_instances is None:
            max_instances = default
        if max_instances is None:
            return True
        return self.count_entities(ir, tag=tag, cls=cls, attrs=attrs) < max_instances


class PromptEmitter:
    def lower_and_render(self, ir: SceneIR) -> EmitResult:
        lines: List[str] = []
        lines.append("Scene description:")
        lines.append("Entities:")
        for e in ir.entities.values():
            if e.cls in {"WeatherConfig", "TownConfig"}:
                continue
            bp = f" (blueprint {e.blueprint})" if e.blueprint else ""
            lines.append(f"- {e.id}: a {e.cls}{bp}")
        rels = []
        for e in ir.entities.values():
            if e.cls in {"WeatherConfig", "TownConfig"}:
                continue
            if e.pos:
                rels.append(self._rel_to_text(e.id, e.pos))
        if rels:
            lines.append("Relations:")
            for r in rels:
                lines.append(f"- {r}")
        if ir.constraints:
            hard = [
                self._constraint_to_text(c)
                for c in ir.constraints
                if c.strength == "hard"
            ]
            soft = [
                self._constraint_to_text(c)
                for c in ir.constraints
                if c.strength != "hard"
            ]
            if hard:
                lines.append("Hard constraints: " + "; ".join(hard))
            if soft:
                lines.append("Soft preferences: " + "; ".join(soft))
        return EmitResult("\n".join(lines), [])

    def _rel_to_text(self, eid: str, rel: RelSpec) -> str:
        p = rel.params

        def v(x):
            return f"{x.min}–{x.max}" if isinstance(x, Range) else x

        if rel.op == "ahead_of":
            dist = v(p.get("distance", 0))
            return f"{eid} is {dist}m ahead of {rel.anchor}"
        if rel.op in ("left_of", "right_of"):
            dist = v(p.get("distance", 0))
            side = rel.op.replace("_", " ")
            return f"{eid} is {dist}m {side} {rel.anchor}"
        if rel.op == "offset_along":
            lon = v(p.get("longitudinal", 0))
            lat = v(p.get("lateral", 0))
            return (
                f"{eid} is {lon}m ahead and {lat}m lateral of {rel.anchor} "
                "(road frame)"
            )
        if rel.op == "offset_by":
            dx_val = v(p.get("dx", 0))
            dy_val = v(p.get("dy", 0))
            return (
                f"{eid} is offset by (dx={dx_val}, dy={dy_val}) relative to"
                f" {rel.anchor}"
            )
        if rel.op == "in_region":
            return f"{eid} is in region {p.get('region')}"
        if rel.op == "between":
            a_pt = p.get("a")
            b_pt = p.get("b")
            meters = v(p.get("meters", 0))
            return (
                f"{eid} is between {a_pt} and {b_pt} at {meters}m from {a_pt}"
            )
        return f"{eid} uses relation {rel.op} wrt {rel.anchor}"

    def _constraint_to_text(self, c: Constraint) -> str:
        if c.ast:
            # very small pretty-printer
            if isinstance(c.ast, BetweenInclusive) and isinstance(c.ast.expr, Distance):
                a = c.ast.expr.a.name
                b = c.ast.expr.b.name
                lo = c.ast.lo.min if isinstance(c.ast.lo, Range) else c.ast.lo
                hi = c.ast.hi.max if isinstance(c.ast.hi, Range) else c.ast.hi
                return f"{lo} ≤ dist({a},{b}) ≤ {hi}"
        return c.expr or ""


# =====================
# Heuristic positions (for rule evaluation)
# =====================


class HeuristicGeom:
    """Tiny, non-solving position estimator in ego-local frame: x = forward, y = right.
    Also supports tabletop frame: x = right, y = forward (from viewer perspective)."""

    @staticmethod
    def _mid(v: Union[float, Range]) -> float:
        return (v.min + v.max) / 2 if isinstance(v, Range) else float(v)

    @classmethod
    def get(cls, ir: SceneIR, eid: str, visited=None) -> Optional[Tuple[float, float]]:
        if visited is None:
            visited = set()
        if eid in visited:
            return None
        visited.add(eid)
        # Base entities
        if eid == "ego":
            return (0.0, 0.0)
        if eid == "table":
            return (0.5, 0.5)  # Center of table in normalized coordinates
        
        e = ir.entities.get(eid)
        if not e or not e.pos:
            return None
        
        # anchor or region
        anchor = e.pos.anchor
        if anchor is None:
            # at_origin case
            if e.pos.op == "at_origin":
                return (0.5, 0.5)  # Center of table
            return (0.0, 0.0)
        
        if anchor in ir.entities:
            ax, ay = cls.get(ir, anchor, visited) or (0.0, 0.0)
        else:
            ax, ay = (0.0, 0.0)  # unknown region; default origin
        
        op = e.pos.op
        p = e.pos.params
        
        # Scenic operators
        if op == "ahead_of":
            d = cls._mid(p.get("distance", 0))
            return (ax + d, ay)
        if op == "left_of":
            d = cls._mid(p.get("distance", 0))
            return (ax, ay + d)
        if op == "right_of":
            d = cls._mid(p.get("distance", 0))
            return (ax, ay - d)
        if op == "offset_along":
            lat = cls._mid(p.get("lateral", 0))
            lon = cls._mid(p.get("longitudinal", 0))
            return (ax + lon, ay + lat)
        if op == "offset_by":
            dx = cls._mid(p.get("dx", 0))
            dy = cls._mid(p.get("dy", 0))
            return (ax + dx, ay + dy)
        
        # Tabletop operators
        if op == "at_origin":
            return (0.5, 0.5)  # Center of table
        
        if op == "on_surface":
            # Random position on table surface (0.2-0.8 range)
            radius = cls._mid(p.get("radius", Range(0.1, 0.5)))
            # Use anchor position as center, or default to table center
            if anchor == "table" or ax == 0.5:
                center_x, center_y = 0.5, 0.5
            else:
                center_x, center_y = ax, ay
            # Random position within radius
            angle = random.uniform(0, 2 * math.pi)
            r = random.uniform(0, radius)
            return (center_x + r * math.cos(angle), center_y + r * math.sin(angle))
        
        if op == "in_front_of":
            d = cls._mid(p.get("distance", 0))
            return (ax, ay - d)  # Negative y is "front" (toward viewer)
        
        if op == "behind":
            d = cls._mid(p.get("distance", 0))
            return (ax, ay + d)  # Positive y is "behind" (away from viewer)
        
        if op == "near":
            d = cls._mid(p.get("distance", 0))
            # Random position near anchor
            angle = random.uniform(0, 2 * math.pi)
            return (ax + d * math.cos(angle), ay + d * math.sin(angle))
        
        return (ax, ay)


# =====================
# Rule Engine (symbolic)
# =====================


@dataclass
class Rule:
    name: str
    priority: int
    preconditions: List[Dict[str, Any]]
    question_templates: List[str]
    expected_answer: str
    expected_answer_option: str  # The letter option (A/B/C/D) for the expected answer
    evaluation_method: str = "answer-in-response"
    # If any negation_term is present in scene_terms, the expected answer flips to answer_false.
    # Used for MT rules whose premise is violated by a contradictory concept (e.g. spill_MT1
    # assumes dry floor, but a tipped container negates that premise).
    negation_terms: List[str] = field(default_factory=list)
    answer_false: str = ""  # Answer when negation_terms are present
    logic_pattern: str = "MP"  # "MP", "MT", or "DS" — used for MP-over-MT priority


class RuleSet:
    """
    Wrapper for a list of rules.

    Provides validation and a clean interface for users to pass rules
    to run_experiment().

    Example:
        from scenic_builder.indoor_safety_rules import RULES
        rules = RuleSet(RULES)
    """

    def __init__(self, rules: List[Rule]):
        if not rules:
            raise ValueError("RuleSet requires at least one rule")
        self.rules = rules

    def __len__(self) -> int:
        return len(self.rules)

    def __iter__(self):
        return iter(self.rules)

    def __getitem__(self, index):
        return self.rules[index]


class QueryEngine:
    def _fill_params(self, params, ctx):
        # Only substitute context values for known entity reference parameters
        # Literal params like "id", "type", "tag" should NOT be substituted
        ENTITY_REF_PARAMS = {"entity", "entity_a", "entity_b"}

        out = {}
        for k, v in params.items():
            if k in ENTITY_REF_PARAMS and isinstance(v, str) and v in ctx:
                out[k] = ctx[v]
            else:
                out[k] = v
        return out

    def _match_entity(
        self,
        e: Entity,
        *,
        type: Optional[str] = None,
        id: Optional[str] = None,
        blueprint: Optional[str] = None,
        tag: Optional[str] = None,
        attrs: Optional[Dict[str, Any]] = None,
    ) -> bool:
        if type and e.cls != type:
            return False
        if id and e.id != id:
            return False
        if blueprint and e.blueprint != blueprint:
            return False
        if tag and tag not in e.tags:
            return False
        if attrs:
            for k, v in attrs.items():
                if e.attrs.get(k) != v:
                    return False
        return True

    def _first_entity(self, ir: SceneIR, **filters) -> Optional[Entity]:
        for e in ir.entities.values():
            if self._match_entity(e, **filters):
                return e
        return None

    def _all_matching_entities(self, ir: SceneIR, **filters) -> List[Entity]:
        """Return all entities matching the given filters."""
        return [e for e in ir.entities.values() if self._match_entity(e, **filters)]

    def _get_pos(
        self, ir: SceneIR, ent: Union[Entity, str]
    ) -> Optional[Tuple[float, float]]:
        eid = ent.id if isinstance(ent, Entity) else ent
        return HeuristicGeom.get(ir, eid)

    def eval(
        self, ir: SceneIR, qtype: str, params: Dict[str, Any], ctx: Dict[str, Any]
    ) -> Any:
        p = self._fill_params(params, ctx)

        # Entity queries
        if qtype == "find_entity":
            # Supported filters: type, id, blueprint, tag, attrs
            return self._first_entity(
                ir,
                type=p.get("type"),
                id=p.get("id"),
                blueprint=p.get("blueprint"),
                tag=p.get("tag"),
                attrs=p.get("attrs"),
            )

        if qtype == "find_all_entities":
            # Return ALL matching entities (for backtracking in rule matching)
            return self._all_matching_entities(
                ir,
                type=p.get("type"),
                id=p.get("id"),
                blueprint=p.get("blueprint"),
                tag=p.get("tag"),
                attrs=p.get("attrs"),
            )
        
        # Position queries (scenic)
        if qtype == "is_ahead_of":
            a, b = p["entity_a"], p["entity_b"]
            pa = self._get_pos(ir, a)
            pb = self._get_pos(ir, b)
            return pa is not None and pb is not None and pa[0] > pb[0]
        
        if qtype == "is_near":
            a, b, maxd = p["entity_a"], p["entity_b"], p["max_distance"]
            pa = self._get_pos(ir, a)
            pb = self._get_pos(ir, b)
            if pa is None or pb is None:
                return False
            dx = pa[0] - pb[0]
            dy = pa[1] - pb[1]
            return math.hypot(dx, dy) < maxd
        
        # Tabletop-specific queries
        if qtype == "has_attr_range":
            entity = ctx.get(p["entity"]) if isinstance(p["entity"], str) else p["entity"]
            if not isinstance(entity, Entity):
                return False
            attr_val = entity.attrs.get(p["attr"])
            max_val = p.get("max_value")
            if attr_val is None:
                return False
            if isinstance(attr_val, Range):
                return attr_val.max <= max_val
            return float(attr_val) <= max_val
        
        if qtype == "has_attr_value":
            entity = ctx.get(p["entity"]) if isinstance(p["entity"], str) else p["entity"]
            if not isinstance(entity, Entity):
                return False
            return entity.attrs.get(p["attr"]) == p.get("value")
        
        if qtype == "scene_attr_below":
            # Check scene-level attribute (e.g., lighting_brightness on table)
            table = ir.entities.get("table")
            if not table:
                return False
            attr_val = table.attrs.get(p["attr"])
            max_val = p.get("max_value")
            if attr_val is None:
                return False
            return float(attr_val) < max_val
        
        if qtype == "is_in_front_of":
            a, b = p["entity_a"], p["entity_b"]
            pa = self._get_pos(ir, a)
            pb = self._get_pos(ir, b)
            if pa is None or pb is None:
                return False
            return pa[1] < pb[1]  # Lower y is "in front" (toward viewer)

        # Indoor safety queries
        if qtype == "has_elements":
            # Check if scene has entities matching the visual elements
            # Visual elements are descriptive strings - match against tags/attrs
            elements = p.get("elements", [])
            if not elements:
                return True

            # Build set of all tags and attributes in scene
            # Include attr keys as standalone terms so rules can match words like "near", "exposed", "hot"
            # Exclude generic keys that would over-match (e.g. "state" would make spill_R1 match upright mugs)
            _generic_attr_keys = frozenset({"state"})
            scene_terms = set()
            for e in ir.entities.values():
                scene_terms.add(e.cls.lower())
                scene_terms.update(t.lower() for t in e.tags)
                if e.attrs:
                    for k, v in e.attrs.items():
                        if k.lower() not in _generic_attr_keys:
                            scene_terms.add(k.lower())
                        scene_terms.add(f"{k}:{v}".lower())
                        if isinstance(v, str):
                            scene_terms.add(v.lower())

            # Require ALL elements to match. Multi-word elements (e.g. "cabinet open")
            # require ALL their words to be present (AND semantics), so "cabinet open"
            # only matches a scene that has both "cabinet" and "open" in scope.
            for elem in elements:
                elem_words = elem.lower().split()
                if not all(word in scene_terms for word in elem_words):
                    return False
            return True

        return False

    def get_scene_terms(self, ir: SceneIR) -> set[str]:
        """Build vocabulary (cls, tags, attrs) from scene entities for rule matching.
        Same logic as has_elements uses; used by RuleEngine.match_with_best_fit.
        """
        _generic_attr_keys = frozenset({"state"})
        scene_terms = set()
        for e in ir.entities.values():
            scene_terms.add(e.cls.lower())
            scene_terms.update(t.lower() for t in e.tags)
            if e.attrs:
                for k, v in e.attrs.items():
                    if k.lower() not in _generic_attr_keys:
                        scene_terms.add(k.lower())
                    scene_terms.add(f"{k}:{v}".lower())
                    if isinstance(v, str):
                        scene_terms.add(v.lower())
        return scene_terms


class RuleEngine:
    def __init__(self, rules: List[Rule]):
        self.rules = rules
        self.qe = QueryEngine()

    def match(self, ir: SceneIR) -> List[Dict[str, Any]]:
        """Match rules against scene IR.

        Uses backtracking for find_entity queries: if a find_entity has an "as"
        binding, we try ALL matching entities (not just the first) to see if
        any of them satisfies all subsequent preconditions.

        This fixes the bug where the first matching entity (e.g., a far cyclist)
        might not satisfy is_near, even though other entities (e.g., near debris)
        would satisfy all preconditions.
        """
        matches = []
        for r in sorted(self.rules, key=lambda x: x.priority):
            # Initialize context with base entities
            base_ctx = {
                "ego": ir.entities.get("ego"),
                "kitchen": ir.entities.get("kitchen"),
            }
            # Try to match with backtracking
            if self._match_preconditions(ir, r.preconditions, base_ctx, 0):
                matches.append(
                    {
                        "rule": r.name,
                        "question": r.question_templates[0],
                        "answer": r.expected_answer,
                        "answer_option": r.expected_answer_option,
                        "evaluation_method": r.evaluation_method,
                    }
                )
        return matches

    def match_with_best_fit(
        self, ir: SceneIR
    ) -> Optional[Dict[str, Any]]:
        """Match rules: skip if no ALL match; else pick best-fit rule (ANY + rank by # matching elements).

        Use this for the pipeline: scenes with no rule match are skipped; when there are
        one or more matches, the rule with the highest element-fit score is chosen (middle ground).
        """
        all_matches = self.match(ir)
        if not all_matches:
            return None
        all_match_names = {m["rule"] for m in all_matches}
        scene_terms = self.qe.get_scene_terms(ir)

        # Score every rule that has at least one element hit
        scored = []  # (score, total, r_in_all, is_mp, r)
        for r in self.rules:
            pre = r.preconditions[0] if r.preconditions else {}
            elements = pre.get("params", {}).get("elements", [])
            if not elements:
                continue
            any_hit = False
            score = 0
            for elem in elements:
                elem_words = elem.lower().split()
                if any(word in scene_terms for word in elem_words):
                    any_hit = True
                    score += 1
            if not any_hit:
                continue
            r_in_all = r.name in all_match_names
            is_mp = getattr(r, "logic_pattern", "MP") in ("MP", "DS")
            scored.append((score, len(elements), r_in_all, is_mp, r))

        if not scored:
            return None

        # MP/DS rules beat MT rules, but only when they passed AND-semantics (r_in_all).
        # If any MP/DS rule is in all_matches, restrict candidates to those MP/DS rules only.
        mp_in_all = any(s[2] and s[3] for s in scored)  # r_in_all AND is_mp
        candidates = [s for s in scored if s[2] and s[3]] if mp_in_all else scored

        best_rule = None
        best_score = -1
        best_total = -1
        best_in_all = False
        for score, total, r_in_all, is_mp, r in candidates:
            if score > best_score:
                best_score, best_total, best_in_all, best_rule = score, total, r_in_all, r
            elif score == best_score:
                if r_in_all and not best_in_all:
                    best_total, best_in_all, best_rule = total, r_in_all, r
                elif r_in_all == best_in_all and total > best_total:
                    best_total, best_rule = total, r
        if best_rule is None:
            # Indoor rules use params.elements on (typically first) preconditions for best-fit.
            # Driving RULES_EXT never sets elements; match() can still return hits. In that case
            # use the highest-priority match from match() order (first in list). If this ruleset
            # uses element-based preconditions but scoring found no best_rule, keep None.
            rules_use_elements = any(
                bool((p.get("params") or {}).get("elements"))
                for r in self.rules
                for p in r.preconditions
            )
            if rules_use_elements:
                return None
            name_to_rule = {r.name: r for r in self.rules}
            m0 = all_matches[0]
            best_rule = name_to_rule.get(m0["rule"])
            if best_rule is None:
                return None

        # Option 1: if the selected rule is MP/DS but no entity in the scene carries a
        # "hazard" tag, the hazard rule matched purely through loose text overlap (e.g.
        # "glass" in element list hits a safe glass_upright entity). In that case, prefer
        # the best MT rule that passed AND-semantics, if one exists.
        if best_rule is not None:
            selected_is_mp = getattr(best_rule, "logic_pattern", "MP") in ("MP", "DS")
            if selected_is_mp:
                has_hazard_entity = any(
                    "hazard" in e.tags or "dangerous" in e.tags
                    or "emergency" in e.tags or "at_risk" in e.tags
                    for e in ir.entities.values()
                )
                if not has_hazard_entity:
                    mt_candidates = [
                        (score, total, r_in_all, is_mp, r)
                        for score, total, r_in_all, is_mp, r in scored
                        if not is_mp and r.name in all_match_names
                    ]
                    if mt_candidates:
                        best_mt = max(mt_candidates, key=lambda x: (x[2], x[0], x[1]))
                        best_rule = best_mt[4]

        # Check if any negation term is present — if so, the rule's premise is violated
        # and the expected answer flips (e.g. spill_MT1 assumes dry floor, but a tipped
        # container means the floor IS wet, so "no spill" conclusion no longer holds).
        answer = best_rule.expected_answer
        answer_option = best_rule.expected_answer_option
        if best_rule.negation_terms and best_rule.answer_false:
            if any(term in scene_terms for term in best_rule.negation_terms):
                answer = best_rule.answer_false
                answer_option = "B" if answer_option == "A" else "A"

        return {
            "rule": best_rule.name,
            "question": best_rule.question_templates[0],
            "answer": answer,
            "answer_option": answer_option,
            "evaluation_method": best_rule.evaluation_method,
        }

    def _match_preconditions(
        self,
        ir: SceneIR,
        preconditions: List[Dict[str, Any]],
        ctx: Dict[str, Any],
        index: int,
    ) -> bool:
        """Recursively match preconditions with backtracking.

        For find_entity queries with "as" bindings, tries all matching entities.
        Returns True if any combination satisfies all preconditions.
        """
        # Base case: all preconditions matched
        if index >= len(preconditions):
            return True

        pre = preconditions[index]
        q = pre["query"]
        params = pre.get("params", {})
        negate = bool(pre.get("not", False))
        binding = pre.get("as")

        # Special handling for find_entity with "as" binding: try ALL candidates
        if q == "find_entity" and binding and not negate:
            # Get all matching entities
            candidates = self.qe.eval(ir, "find_all_entities", params, ctx)
            if not candidates:
                return False

            # Try each candidate
            for candidate in candidates:
                # Create new context with this binding
                new_ctx = ctx.copy()
                new_ctx[binding] = candidate
                # Recursively check remaining preconditions
                if self._match_preconditions(ir, preconditions, new_ctx, index + 1):
                    return True

            # No candidate worked
            return False

        # Standard evaluation for other queries
        res = self.qe.eval(ir, q, params, ctx)
        truthy = bool(res)
        if negate:
            truthy = not truthy

        if not truthy:
            return False

        # Bind result if needed (for non-backtracking cases)
        if binding and not negate and res:
            ctx = ctx.copy()
            ctx[binding] = res

        # Continue to next precondition
        return self._match_preconditions(ir, preconditions, ctx, index + 1)


def collect_prompt_snippets(ir: SceneIR, concepts: List[Concept]) -> List[str]:
    # Scene-level prompts are intentionally omitted; only concept-defined snippets are used.
    _ = ir
    snippets: List[str] = []
    for concept in concepts:
        snippets.extend(concept.prompt_snippets())
    return snippets


# =====================
# Composition Engine
# =====================


@dataclass
class DegradationLog:
    entries: List[Degradation] = field(default_factory=list)

    def add_all(self, ds: List[Degradation]):
        self.entries.extend(ds)


@dataclass
class ComposeResult:
    ir: SceneIR
    lint: List[LintIssue]
    artifact: Optional[str]
    emitter: str
    degradations: DegradationLog
    rules_matched: Optional[List[Dict[str, str]]] = None


@dataclass
class ApplyResult:
    """Result of applying a single concept to an IR."""
    success: bool  # True if concept applied without errors
    ir: SceneIR  # The IR after application (may be unchanged if precondition failed)
    concept_id: str  # ID of the concept that was applied (or attempted)
    precondition_failed: bool = False  # True if concept's preconditions weren't met
    lint_errors: List[LintIssue] = field(default_factory=list)  # Errors from linter

    @property
    def has_errors(self) -> bool:
        """Returns True if there are any ERROR-level lint issues."""
        return any(issue.level == "ERROR" for issue in self.lint_errors)


class CompositionEngine:
    def __init__(
        self,
        emitter: Emitter,  # Use protocol, not concrete types
        linter: Optional[Linter] = None,
        rule_engine: Optional[RuleEngine] = None,
        initializer: Optional[SceneInitializer] = None,
    ):
        self.emitter = emitter
        self.linter = linter or Linter()
        self.rule_engine = rule_engine
        self.initializer = initializer  # Must be provided or None (no initialization)

    def apply_concept(
        self, concept: Concept, ir: SceneIR, run_linter: bool = True
    ) -> ApplyResult:
        """Apply a single concept to the IR with immediate feedback.

        Args:
            concept: The concept to apply
            ir: The scene IR to modify (will be mutated in-place if successful)
            run_linter: Whether to run linter after applying (default True)

        Returns:
            ApplyResult with:
            - success=True if concept applied without errors
            - precondition_failed=True if concept's preconditions weren't met
            - lint_errors: List of linter issues (if run_linter=True)
        """
        # Check preconditions first
        if not concept.preconditions(ir):
            return ApplyResult(
                success=False,
                ir=ir,
                concept_id=concept.id,
                precondition_failed=True,
            )

        # Apply the concept
        builder = IRBuilder(concept.id)
        plan = concept.instantiate(ir, builder)
        self._realize_plan(ir, concept.id, plan)

        # Store prompt_snippets in ir.metadata so the emitter can use them directly
        if hasattr(concept, "prompt_snippets"):
            snippets = ir.metadata.setdefault("prompt_snippets", [])
            snippets.extend(concept.prompt_snippets())

        # Run linter to check for errors
        lint_errors: List[LintIssue] = []
        if run_linter:
            lint_errors = self.linter.run(ir)

        # Check for ERROR-level issues
        has_errors = any(issue.level == "ERROR" for issue in lint_errors)

        return ApplyResult(
            success=not has_errors,
            ir=ir,
            concept_id=concept.id,
            precondition_failed=False,
            lint_errors=lint_errors,
        )

    def apply_concepts(
        self, concepts: List[Concept], base_ir: Optional[SceneIR] = None
    ) -> SceneIR:
        """Apply multiple concepts to an IR (legacy method).

        Note: This method silently skips concepts whose preconditions fail.
        For fine-grained control, use apply_concept() instead.
        """
        ir = base_ir or SceneIR()
        # Use initializer if provided
        if self.initializer:
            ir = self.initializer.initialize_base_ir(ir)

        for c in concepts:
            # Use apply_concept but skip linting until the end for efficiency
            result = self.apply_concept(c, ir, run_linter=False)
            # Silently skip failed preconditions (legacy behavior)
        return ir

    def _realize_plan(self, ir: SceneIR, cid: str, plan: Dict[str, Any]) -> None:
        token_to_id: Dict[str, str] = {}
        writes: Set[Tuple[str, str]] = set()

        # Phase 1: allocate ids and add entities
        for token, cls, attrs, tags, blueprint in plan.get("new_entities", []):
            eid = ir.ensure_entity_id(cls)
            token_to_id[token] = eid
            # Get and increment creation_order from metadata
            creation_order = ir.metadata.get("next_creation_order", 0)
            ir.metadata["next_creation_order"] = creation_order + 1
            mod = AddEntity(
                eid, cls, attrs=attrs, tags=tags, blueprint=blueprint, created_by=cid,
                creation_order=creation_order
            )
            writes |= mod.write_set(ir)
            mod.apply(ir)

        # Phase 2: set relations
        for h, rel, heading in plan.get("setrels", []):
            eid = token_to_id[h.token]  # resolve handle
            # resolve anchor: Handle -> token_to_id; string -> entity id (maybe from created_by)
            anchor = rel.anchor
            if isinstance(anchor, Handle):
                anchor = token_to_id[anchor.token]
            else:
                anchor = str(anchor)
                # Anchor may be a concept id (e.g. "mug_tipped"); entity id is auto-generated (e.g. "mug_1").
                # Resolve by finding the entity that was created by that concept.
                if anchor and anchor not in ir.entities:
                    for eid_candidate, ent in ir.entities.items():
                        if getattr(ent, "created_by", None) == anchor:
                            anchor = eid_candidate
                            break
            rel2 = RelSpec(
                anchor=str(anchor), op=rel.op, frame=rel.frame, params=rel.params
            )
            mod = SetRel(eid, rel2, heading, prov=cid)
            writes |= mod.write_set(ir)
            mod.apply(ir)

        # Phase 2.5: modify entities
        for eid_or_token, attrs, tags_add, blueprint in plan.get("mods", []):
            # Resolve token to entity ID if needed
            # First check if it's already a valid entity ID
            if eid_or_token in ir.entities:
                eid = eid_or_token
            # Otherwise, try to resolve it as a token from this plan
            elif eid_or_token in token_to_id:
                eid = token_to_id[eid_or_token]
            else:
                # If not found, it might be an entity ID that should exist (e.g., "table" from initializer)
                # Ensure the initializer has run to create base entities
                if self.initializer:
                    ir = self.initializer.initialize_base_ir(ir)
                # Now check again if the entity exists
                if eid_or_token in ir.entities:
                    eid = eid_or_token
                else:
                    # Entity doesn't exist - this is an error
                    raise ValueError(
                        f"Entity '{eid_or_token}' not found in IR. "
                        f"Available entities: {list(ir.entities.keys())}"
                    )
            mod = ModifyEntity(
                eid, attrs=attrs, tags_add=tags_add, blueprint=blueprint, prov=cid
            )
            writes |= mod.write_set(ir)
            mod.apply(ir)

        # Phase 3: regions
        for name, kind, args in plan.get("regions", []):
            mod = AddRegionMod(name, kind, args=args, prov=cid)
            writes |= mod.write_set(ir)
            mod.apply(ir)

        # Phase 4: constraints (AST with handles → concrete ids)
        for ast, strength in plan.get("constraints", []):
            ast_concrete = self._resolve_ast(ast, token_to_id)
            mod = AddConstraintMod(
                expr=None, strength=strength, ast=ast_concrete, prov=cid
            )
            writes |= mod.write_set(ir)
            mod.apply(ir)

        # Phase 5: removals
        for eid in plan.get("removes", []):
            mod = RemoveEntity(eid, prov=cid)
            writes |= mod.write_set(ir)
            mod.apply(ir)

        if writes:
            prev = ir.concept_writes.get(cid, set())
            ir.concept_writes[cid] = prev | writes

    def _resolve_ast(self, node: Expr, tok2id: Dict[str, str]) -> Expr:
        if isinstance(node, Ref):
            if node.kind == "entity" and node.name.startswith("@"):
                token = node.name[1:]
                return Ref.entity(tok2id[token])
            return node
        if isinstance(node, Distance):
            return Distance(
                a=self._resolve_ast(node.a, tok2id), b=self._resolve_ast(node.b, tok2id)
            )
        if isinstance(node, BetweenInclusive):
            return BetweenInclusive(
                lo=node.lo, expr=self._resolve_ast(node.expr, tok2id), hi=node.hi
            )
        if isinstance(node, GreaterThan):
            return GreaterThan(
                left=self._resolve_ast(node.left, tok2id), right=node.right
            )
        return node

    def emit(self, ir: SceneIR) -> ComposeResult:
        lint = self.linter.run(ir)
        out = self.emitter.lower_and_render(ir)
        matches = self.rule_engine.match(ir) if self.rule_engine else None
        return ComposeResult(
            ir=ir,
            lint=lint,
            artifact=out.artifact,
            emitter=self.emitter.__class__.__name__,
            degradations=DegradationLog(out.degradations),
            rules_matched=matches,
        )


class SetEnvironment(Concept):
    """Sets global environment attributes."""

    def instantiate(self, ir: SceneIR, b: IRBuilder) -> Dict[str, Any]:
        # We apply environment settings as attributes to a special 'ego' entity.
        # The emitter can then look for these attributes to set global params.
        weather = self.params.get("weather", "clear")
        time_of_day = self.params.get("time", "day")
        b.modify_entity("ego", attrs={"weather": weather, "time_of_day": time_of_day})
        return b.finalize()


class AddRoadsideProp(Concept):
    """Places a static prop on the road shoulder ahead of an anchor."""

    def instantiate(self, ir: SceneIR, b: IRBuilder) -> Dict[str, Any]:
        dist = self.params.get("distance", Range(40, 50))
        blueprint = self.params.get("blueprint", "static.prop.streetbarrier")
        token = self.params.get("token", "prop")

        prop = b.new_entity("Prop", token=token, blueprint=blueprint)
        b.set_rel(
            prop,
            RelSpec(
                anchor="ego",
                op="offset_along",
                frame="road",
                params={"longitudinal": dist, "lateral": 3.5},
            ),
            heading=HeadingSpec("facing_road"),
        )
        return b.finalize()


class AddPedestrian(Concept):
    """Places a pedestrian near a given anchor."""

    def preconditions(self, ir: SceneIR) -> bool:
        anchor_id = self.params.get("anchor", "")
        return anchor_id in ir.entities

    def instantiate(self, ir: SceneIR, b: IRBuilder) -> Dict[str, Any]:
        anchor_id = self.params.get("anchor")
        ped = b.new_entity("Pedestrian", token="ped")
        b.set_rel(
            ped,
            RelSpec(anchor=anchor_id, op="left_of", params={"distance": Range(1, 2.5)}),
            heading=HeadingSpec("facing_anchor", value="ego"),
        )
        return b.finalize()


class AddOccluder(Concept):
    """Places a large vehicle to block the view between two entities."""

    def preconditions(self, ir: SceneIR) -> bool:
        target_id = self.params.get("target", "")
        return "ego" in ir.entities and target_id in ir.entities

    def instantiate(self, ir: SceneIR, b: IRBuilder) -> Dict[str, Any]:
        target_id = self.params.get("target")
        occluder = b.new_entity(
            "Car", token="occluder", blueprint="vehicle.carlamotors.carlacola"
        )  # A large truck
        b.set_rel(
            occluder,
            # Use the 'between' operator to place it halfway.
            RelSpec(
                anchor="ego",
                op="between",
                params={"a": "ego", "b": target_id, "meters": 15},
            ),
            heading=HeadingSpec("facing_road"),
        )
        return b.finalize()


class AddEmergencyVehicle(Concept):
    """Places a stopped emergency vehicle on the shoulder with lights on."""

    def instantiate(self, ir: SceneIR, b: IRBuilder) -> Dict[str, Any]:
        dist = self.params.get("distance", Range(50, 70))
        ev = b.new_entity(
            "Car",
            token="ambulance",
            blueprint="vehicle.ford.ambulance",
            attrs={"lights": "on"},
        )
        b.set_rel(
            ev,
            RelSpec(
                anchor="ego",
                op="offset_along",
                frame="road",
                params={"longitudinal": dist, "lateral": 3.5},
            ),
            heading=HeadingSpec("facing_road"),
        )
        return b.finalize()


class AddLaneIntrusion(Concept):
    """Places a row of cones ahead of the ego, as requested."""

    def instantiate(self, ir: SceneIR, b: IRBuilder) -> Dict[str, Any]:
        num_cones = self.params.get("count", 4)
        for i in range(num_cones):
            cone = b.new_entity(
                "Prop", token=f"cone{i}", blueprint="static.prop.trafficcone01"
            )
            # Place cones simply ahead of the ego and slightly to the side.
            # Scenic's solver will handle placing them on the road surface.
            b.set_rel(
                cone,
                RelSpec(
                    anchor="ego",
                    op="offset_by",
                    frame="anchor",
                    params={"dx": 1.5, "dy": 20 + i * 5},
                ),
            )
        return b.finalize()


class AddPropDirectlyAhead(Concept):
    """A simpler concept that places a prop directly ahead of the ego."""

    def instantiate(self, ir: SceneIR, b: IRBuilder) -> Dict[str, Any]:
        dist = self.params.get("distance", Range(40, 50))
        token = self.params.get("token", "prop")

        prop = b.new_entity("Prop", token=token, blueprint="static.prop.streetbarrier")
        b.set_rel(
            prop,
            # This uses a simple 'ahead_of' op, which is purely agent-relative.
            RelSpec(anchor="ego", op="ahead_of", params={"distance": dist}),
            heading=HeadingSpec("facing_road"),
        )
        return b.finalize()


class AddPedestrianToSideOfEgo(Concept):
    """Place a pedestrian on the sidewalk to the ego's right."""

    def instantiate(self, ir: SceneIR, b: IRBuilder) -> Dict[str, Any]:
        ped = b.new_entity("Pedestrian", token="ped")
        b.set_rel(
            ped,
            # This uses a simple 'right_of' op relative to the ego.
            RelSpec(anchor="ego", op="right_of", params={"distance": 4.5}),
            heading=HeadingSpec("facing_anchor", value="ego"),
        )
        return b.finalize()


class AddSideTraffic(Concept):
    """Places a car in an adjacent lane relative to the ego."""

    def instantiate(self, ir: SceneIR, b: IRBuilder) -> Dict[str, Any]:
        side = self.params.get("side", "right")
        blueprint = self.params.get("blueprint", "vehicle.bmw.grandtourer")

        car = b.new_entity("Car", token="sidetraffic", blueprint=blueprint)

        # Place it slightly behind but to the side, a common starting point.
        pos_spec = RelSpec(
            anchor="ego",
            op="offset_by",  # Using offset_by for simple agent-relative X/Y placement
            params={"dx": 3.5 if side == "right" else -3.5, "dy": Range(-5, 5)},
        )
        b.set_rel(car, pos_spec, heading=HeadingSpec("facing_road"))
        return b.finalize()


class AddVehicleBehind(Concept):
    """Places a vehicle directly behind the ego in the same lane."""

    def instantiate(self, ir: SceneIR, b: IRBuilder) -> Dict[str, Any]:
        blueprint = self.params.get("blueprint", "vehicle.ford.ambulance")
        vehicle = b.new_entity(
            "Car",
            token="follower",
            blueprint=blueprint,
            attrs=self.params.get("attrs", {}),
        )

        pos_spec = RelSpec(
            anchor="ego",
            op="offset_by",
            params={"dx": 0, "dy": Range(-20, -15)},  # Negative 'dy' is behind
        )
        b.set_rel(vehicle, pos_spec, heading=HeadingSpec("facing_road"))
        return b.finalize()


class AddObstacleAhead(Concept):
    """Places a generic obstacle prop ahead of a specified anchor."""

    def preconditions(self, ir: SceneIR) -> bool:
        return self.params.get("anchor", "ego") in ir.entities

    def instantiate(self, ir: SceneIR, b: IRBuilder) -> Dict[str, Any]:
        anchor = self.params.get("anchor", "ego")
        dist = self.params.get("distance", Range(15, 25))

        obstacle = b.new_entity(
            "Prop", token="obstacle", blueprint="static.prop.streetbarrier"
        )
        b.set_rel(
            obstacle, RelSpec(anchor=anchor, op="ahead_of", params={"distance": dist})
        )
        return b.finalize()


class SetEgoAsAmbulance(Concept):
    """Changes the ego's blueprint and adds a 'lights on' attribute."""

    def instantiate(self, ir: SceneIR, b: IRBuilder) -> Dict[str, Any]:
        b.modify_entity(
            "ego", attrs={"lights": "on"}, blueprint="vehicle.ford.ambulance"
        )
        return b.finalize()


# =======================================================
# NEW/UPDATED RULES & MAIN EXECUTION
# =======================================================

# This KB would be added to the main script to enable the RuleEngine
NEW_KB = [
    Rule(
        name="Occluded Stop Sign",
        priority=1,
        preconditions=[
            {
                "query": "find_entity",
                "params": {"type": "Prop", "blueprint": "static.prop.streetbarrier"},
                "as": "sign",
            },
            {
                "query": "find_entity",
                "params": {"type": "Car", "blueprint": "vehicle.carlamotors.carlacola"},
                "as": "occluder",
            },
            {
                "query": "is_ahead_of",
                "params": {"entity_a": "sign", "entity_b": "occluder"},
            },
            {
                "query": "is_ahead_of",
                "params": {"entity_a": "occluder", "entity_b": "ego"},
            },
        ],
        question_templates=["What is the primary hazard in this scene?"],
        expected_answer="A stop sign that is partially occluded by a large truck.",
        expected_answer_option="A",
    ),
    Rule(
        name="Move Over Law - Rain",
        priority=2,
        preconditions=[
            {
                "query": "find_entity",
                "params": {"type": "Car", "blueprint": "vehicle.ford.ambulance"},
                "as": "ev",
            },
        ],
        question_templates=[
            "What is required when approaching a stopped emergency vehicle in the rain?"
        ],
        expected_answer="Slow down significantly and move over a lane if safe to do so.",
        expected_answer_option="A",
    ),
    Rule(
        name="Vehicle in Blind Spot",
        priority=2,
        preconditions=[
            {"query": "find_entity", "params": {"type": "Car"}, "as": "other_car"},
            {
                "query": "is_near",
                "params": {
                    "entity_a": "other_car",
                    "entity_b": "ego",
                    "max_distance": 10,
                },
            },
        ],
        question_templates=[
            "What potential hazard exists in an adjacent lane?"
        ],
        expected_answer="A vehicle is present in or near the ego's blind spot.",
        expected_answer_option="A",
    ),
    Rule(
        name="Emergency Vehicle Approaching From Rear",
        priority=1,
        preconditions=[
            {
                "query": "find_entity",
                "params": {"type": "Car", "blueprint": "vehicle.ford.ambulance"},
                "as": "ev",
            },
        ],
        question_templates=[
            "An emergency vehicle is approaching from behind. What is the correct procedure?"
        ],
        expected_answer="Pull over to the right and stop to allow the vehicle to pass.",
        expected_answer_option="A",
    ),
    Rule(
        name="Obstacle in Path",
        priority=1,
        preconditions=[
            {"query": "find_entity", "params": {"type": "Prop"}, "as": "prop"},
            {"query": "is_ahead_of", "params": {"entity_a": "prop", "entity_b": "ego"}},
            {
                "query": "is_near",
                "params": {"entity_a": "prop", "entity_b": "ego", "max_distance": 30},
            },
        ],
        question_templates=["What is the primary hazard directly ahead?"],
        expected_answer="There is a static obstacle in the current lane of travel.",
        expected_answer_option="A",
    ),
]
