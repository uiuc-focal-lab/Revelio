"""
Scenic Emitter - Converts SceneIR to Scenic DSL code for CARLA simulation.

This module contains the Scenic-specific emitter and initializer,
separated from the core unified scene system for better modularity.
"""

from __future__ import annotations

from typing import Any, List, Optional, Set, Tuple

from scenic_builder.unified_scene_system import (
    Constraint,
    Degradation,
    EmitResult,
    Entity,
    HeadingSpec,
    Range,
    RelSpec,
    SceneInitializer,
    SceneIR,
    # AST types for constraint rendering
    BetweenInclusive,
    Distance,
    Expr,
    GreaterThan,
    Ref,
)


class ScenicInitializer(SceneInitializer):
    """Initializes scenic scenes with ego vehicle and implicit entities.

    Creates:
    - ego: The ego vehicle (creation_order=0)
    - weather: Implicit weather entity with preset=None (creation_order=1)

    The weather entity is used by weather modifiers (MakeClearNoon, MakeRain, etc.)
    If no weather modifier is applied, preset stays None and no weather code is emitted.
    """

    def initialize_base_ir(self, ir: SceneIR) -> SceneIR:
        # Ego vehicle (creation_order=0)
        if "ego" not in ir.entities:
            ego = Entity(
                id="ego",
                cls="Car",
                blueprint="vehicle.lincoln.mkz_2017",
                created_by="base",
                tags={"ego"},  # Note: ego should NOT have entity/* tags - those are for modifier-targetable entities
                creation_order=0,
            )
            ir.add_entity(ego)

        # Implicit weather entity (creation_order=1)
        # preset=None means no weather code will be emitted
        if "weather" not in ir.entities:
            weather = Entity(
                id="weather",
                cls="WeatherConfig",
                created_by="base",
                tags={"scene/weather"},
                attrs={"preset": None},
                creation_order=1,
            )
            ir.add_entity(weather)

        # Track next creation order for compositional concepts
        ir.metadata["next_creation_order"] = 2

        return ir


class ScenicEmitter:
    """Emits Scenic DSL code from SceneIR for CARLA simulation."""

    def __init__(
        self,
        header_map: str = "Town01",
        header_path: Optional[str] = None,
    ):
        self.has_road_direction = False  # CARLA/Scenic doesn't support roadDirection
        self.header_map = header_map
        self.header_path = (
            header_path or f"../../Scenic/assets/maps/CARLA/{header_map}.xodr"
        )

    def _map_weather_preset(
        self, weather: Optional[str], tod: Optional[str]
    ) -> Optional[str]:
        """Map weather and time-of-day to CARLA preset name."""
        if not weather or not tod:
            return None
        w = weather.lower()
        t = tod.lower()
        table = {
            ("clear", "day"): "ClearNoon",
            ("overcast", "day"): "CloudyNoon",
            ("wet", "day"): "WetNoon",
            ("rain", "day"): "MidRainyNoon",
            ("clear", "dusk"): "ClearSunset",
            ("overcast", "dusk"): "CloudySunset",
            ("wet", "dusk"): "WetSunset",
            ("rain", "dusk"): "MidRainSunset",
        }
        return table.get((w, t), None)

    def _weather_line(self, ir: SceneIR) -> Optional[str]:
        """Generate weather param line if available."""
        weather_ent = next(
            (e for e in ir.entities.values() if e.cls == "WeatherConfig"), None
        )
        preset = weather_ent.attrs.get("preset") if weather_ent else None
        weather = weather_ent.attrs.get("weather") if weather_ent else None
        tod = weather_ent.attrs.get("time_of_day") if weather_ent else None

        ego = ir.entities.get("ego")
        if not preset and ego:
            preset = ego.attrs.get("weather_preset")
        if not weather and ego:
            weather = ego.attrs.get("weather")
        if not tod and ego:
            tod = ego.attrs.get("time_of_day")

        if not preset:
            preset = self._map_weather_preset(weather, tod)
        return f"param weather = '{preset}'" if preset else None

    def lower_and_render(self, ir: SceneIR) -> EmitResult:
        """Convert SceneIR to Scenic DSL code."""
        lines: List[str] = []
        dgs: List[Degradation] = []

        # Map configuration
        town_ent = next(
            (e for e in ir.entities.values() if e.cls == "TownConfig"), None
        )
        if town_ent:
            map_name = town_ent.attrs.get("town", self.header_map)
            map_path = town_ent.attrs.get(
                "map_path", f"../../Scenic/assets/maps/CARLA/{map_name}.xodr"
            )
        else:
            map_name = self.header_map
            map_path = f"../../Scenic/assets/maps/CARLA/{map_name}.xodr"

        lines.append(f"param map = localPath('{map_path}')")
        lines.append(f"param carla_map = '{map_name}'")

        # Weather preset
        wline = self._weather_line(ir)
        if wline:
            lines.append(wline)

        lines.append("model scenic.simulators.carla.model")
        lines.append("")

        # Ego vehicle setup (for intersection spawning)
        ego = ir.entities.get("ego")
        intersection_spawn = bool(ego.attrs.get("intersection_spawn")) if ego else False
        intersection_behavior = ego.attrs.get("traffic_light_behavior") if ego else None
        # Traffic light distance takes precedence, fallback to general intersection distance
        intersection_min = ego.attrs.get("traffic_light_min_dist") if ego else None
        intersection_max = (
            ego.attrs.get("traffic_light_max_dist") or ego.attrs.get("intersection_max_dist")
        ) if ego else None
        behavior_defs: Set[str] = set()
        if intersection_behavior:
            behavior_defs.add(intersection_behavior)

        if intersection_spawn:
            lines.append("inter = Uniform(*network.intersections)")
            lines.append("startLane = Uniform(*inter.incomingLanes)")
            lines.append("spot = new OrientedPoint in startLane.centerline")
            lines.append("")

        # Behavior definitions
        if behavior_defs:
            for name in sorted(behavior_defs):
                color = "red" if "Red" in name else "green"
                lines.append(f"behavior {name}():")
                lines.append(f'    take SetTrafficLightAction("{color}")')
            lines.append("")

        # Regions (as comments for now)
        for r in ir.regions.values():
            lines.append(
                f"# region {r.name}: kind={r.kind} args={r.args}  # concept: {r.created_by}"
            )
        if ir.regions:
            lines.append("")

        # Emit entities (ego first)
        order = sorted(ir.entities.keys(), key=lambda k: (k != "ego", k))
        extra_requirements: List[str] = []

        for eid in order:
            e = ir.entities[eid]
            # Skip config entities (not actual scene objects)
            if e.cls in {"WeatherConfig", "TownConfig", "TrafficLightControl"}:
                continue

            ctor = f"new {self._map_class(e.cls)}"
            attr_parts: List[str] = []

            if e.blueprint:
                attr_parts.append(f'blueprint "{e.blueprint}"')

            attrs = dict(e.attrs)
            spawn_location = attrs.pop("spawn_location", None)
            use_spot = False
            behavior_name: Optional[str] = None

            if eid == "ego":
                if attrs.pop("intersection_spawn", None):
                    use_spot = True
                behavior_name = attrs.pop("traffic_light_behavior", None)
                attrs.pop("traffic_light_min_dist", None)
                attrs.pop("traffic_light_max_dist", None)
                attrs.pop("traffic_light_state", None)
                attrs.pop("intersection_max_dist", None)

            if behavior_name:
                attr_parts.append(f"behavior {behavior_name}")

            for k, v in attrs.items():
                if v is None:
                    continue
                attr_parts.append(f"{k} {self._format_attr_value(v)}")

            if spawn_location and "regionContainedIn" not in attrs:
                if spawn_location == "lane":
                    attr_parts.append("regionContainedIn network.drivableRegion")
                elif spawn_location in {"sidewalk", "curb"}:
                    attr_parts.append("regionContainedIn network.sidewalkRegion")
                else:
                    attr_parts.append(f"# spawn_location={spawn_location}")

            # Ensure non-ego entities are visible from ego's perspective
            if eid != "ego":
                attr_parts.append("requireVisible True")

            if use_spot:
                ctor = f"{ctor} at spot"

            if attr_parts:
                head = attr_parts[0]
                tail = []
                for part in attr_parts[1:]:
                    if part.startswith("with ") or part.startswith("#"):
                        tail.append(part)
                    else:
                        tail.append(f"with {part}")
                if use_spot:
                    head_text = (
                        head
                        if head.startswith("with ") or head.startswith("#")
                        else f"with {head}"
                    )
                    ctor += ", " + ", ".join([head_text] + tail)
                else:
                    ctor += " with " + ", ".join([head] + tail)

            provenance = e.created_by or ""
            mods = f"; mods:{','.join(e.modified_by)}" if e.modified_by else ""
            skip_specs = use_spot and eid == "ego"

            if (e.pos or e.heading) and not skip_specs:
                lines.append(f"{eid} = {ctor},  # concept: {provenance}{mods}")
                specs = []
                if e.pos:
                    s, dg = self._pos_to_scenic(e.pos, provenance)
                    specs.append(s)
                    dgs.extend(dg)
                if e.heading:
                    hs, hdg = self._heading_to_scenic(e.heading, provenance)
                    if hs:
                        specs.append(hs)
                    dgs.extend(hdg)
                if specs:
                    lines.append("    " + ",\n    ".join(specs))
                lines.append("")
            else:
                lines.append(f"{eid} = {ctor}  # concept: {provenance}")
                lines.append("")

        # Constraints
        for c in ir.constraints:
            s = self._constraint_to_scenic(c)
            if c.strength == "hard":
                lines.append(f"require {s}  # concept: {c.added_by}")
            else:
                lines.append(f"# soft: {s}  # concept: {c.added_by}")

        # Intersection requirements
        if intersection_spawn:
            if intersection_min is not None:
                extra_requirements.append(
                    f"require (distance from ego to inter) > {intersection_min}"
                )
            if intersection_max is not None:
                extra_requirements.append(
                    f"require (distance from ego to inter) < {intersection_max}"
                )

        if extra_requirements:
            lines.extend(extra_requirements)

        return EmitResult("\n".join(lines), dgs)

    def _map_class(self, cls: str) -> str:
        """Map IR class names to Scenic class names."""
        return {
            "Car": "Car",
            "Pedestrian": "Pedestrian",
            "StopSign": "Prop",
            "Prop": "Prop",
            "ObstructionBox": "Prop",
        }.get(cls, "Object")

    def _format_attr_value(self, value: Any) -> str:
        """Format attribute value for Scenic syntax."""
        if isinstance(value, bool):
            return "True" if value else "False"
        if isinstance(value, (int, float)):
            return str(value)
        return f'"{value}"'

    def _u(self, v: Any) -> str:
        """Convert value to Scenic, handling Range."""
        if isinstance(v, Range):
            return f"Range({v.min}, {v.max})"
        return str(v)

    def _pos_to_scenic(
        self, rel: RelSpec, prov: Optional[str]
    ) -> Tuple[str, List[Degradation]]:
        """Convert RelSpec to Scenic position specification."""
        dg: List[Degradation] = []
        anchor = rel.anchor
        p = rel.params

        if rel.op == "ahead_of":
            dist = self._u(p.get("distance", 1.0))
            return (f"ahead of {anchor} by {dist}", dg)

        if rel.op == "left_of" or rel.op == "right_of":
            dist = self._u(p.get("distance", 1.0))
            side = "left" if rel.op == "left_of" else "right"
            return (f"{side} of {anchor} by {dist}", dg)

        if rel.op == "offset_along":
            lat = self._u(p.get("lateral", 0))
            lon = self._u(p.get("longitudinal", 0))
            if self.has_road_direction:
                return (
                    f"offset along roadDirection by ({lat}, {lon}) relative to {anchor}",
                    dg,
                )
            else:
                dg.append(
                    Degradation(
                        "offset_along",
                        "roadDirection",
                        "offset by (anchor frame)",
                        "roadDirection unsupported",
                        prov,
                    )
                )
                return (f"offset by ({lat}, {lon}, 0) relative to {anchor}", dg)

        if rel.op == "offset_by":
            dx = self._u(p.get("dx", 0))
            dy = self._u(p.get("dy", 0))
            dz = self._u(p.get("dz", 0))
            return (f"offset by ({dx}, {dy}, {dz}) relative to {anchor}", dg)

        if rel.op == "in_region":
            reg = p.get("region")
            return (f"position in {reg}", dg)

        if rel.op == "between":
            a = p.get("a")
            b = p.get("b")
            meters = self._u(p.get("meters", 0))
            return (f"# between {a} and {b} at ~{meters}m from {a}", dg)

        return (f"# Unsupported RelSpec '{rel.op}'", dg)

    def _heading_to_scenic(
        self, hs: HeadingSpec, prov: Optional[str]
    ) -> Tuple[Optional[str], List[Degradation]]:
        """Convert HeadingSpec to Scenic heading specification."""
        dg: List[Degradation] = []

        if hs.kind == "facing_road":
            if self.has_road_direction:
                return ("facing roadDirection", dg)
            else:
                dg.append(
                    Degradation(
                        "heading",
                        "facing_road",
                        "omitted",
                        "roadDirection unsupported",
                        prov,
                    )
                )
                return (None, dg)

        if hs.kind == "facing_anchor":
            return (f"facing {hs.value}", dg)

        if hs.kind == "relative_deg":
            return (f"with heading {hs.value}", dg)

        return (None, dg)

    def _constraint_to_scenic(self, c: Constraint) -> str:
        """Convert Constraint to Scenic require expression."""
        if c.ast:
            return self._ast_to_scenic(c.ast)
        return c.expr or ""

    def _ast_to_scenic(self, node: Expr) -> str:
        """Convert constraint AST node to Scenic syntax."""
        if isinstance(node, BetweenInclusive):
            lo = self._u(node.lo)
            hi = self._u(node.hi)
            inner = self._ast_to_scenic(node.expr)
            return f"{lo} <= ({inner}) <= {hi}"

        if isinstance(node, Distance):
            a = self._ref_to_name(node.a)
            b = self._ref_to_name(node.b)
            return f"distance from {a} to {b}"

        if isinstance(node, Ref):
            return self._ref_to_name(node)

        if isinstance(node, GreaterThan):
            return f"{self._ast_to_scenic(node.left)} > {self._u(node.right)}"

        return str(node)

    def _ref_to_name(self, r: Ref) -> str:
        """Convert a Ref node to a Scenic name."""
        if r.kind == "role" or r.kind == "region":
            return r.name
        return r.name
