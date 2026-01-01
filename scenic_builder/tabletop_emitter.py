"""
Tabletop textual emitter for SceneIR.

This emitter converts a SceneIR containing tabletop objects
(jar, cup, bottle, knife, spoon, apple, etc.)
into a textual description suitable for an LLM evaluator.

Matches the structure expected by the search algorithms.
"""

from __future__ import annotations

import math
import random
from typing import List, Tuple

from scenic_builder.unified_scene_system import (
    EmitResult,
    Entity,
    RelSpec,
    SceneIR,
    resolve_range_value,
)


# --------------------------------------------------------------------
# Main Emitter
# --------------------------------------------------------------------
class TabletopEmitter:
    """
    Converts SceneIR → textual natural language scene description.

    Expected Entity fields in your IR:
      - ent.id        unique id
      - ent.cls       class of object (e.g., "jar", "knife", "table")
      - ent.pos       optional position tuple or object with x/y
      - ent.attrs     dict of arbitrary extra attributes
    """

    def __init__(self):
        pass

    # ------------------------------------------------------------------
    # Public API: what search algorithms call
    # ------------------------------------------------------------------
    def lower_and_render(self, ir: SceneIR) -> EmitResult:
        """
        Convert IR into one textual description string.
        Returns EmitResult to match ScenicEmitter interface.

        This method first computes concrete positions for all entities
        and enriches them with derived attributes (like distance_from_edge),
        then renders the scene to text.
        """
        # Enrich IR entities with computed positions and derived attributes
        self._enrich_entities(ir)

        table_desc = self._infer_table_surface(ir)
        object_lines = self._render_objects(ir)

        final_text = table_desc + "\n" + "\n".join(object_lines)

        return EmitResult(
            artifact=final_text.strip(),
            degradations=[]  # No degradations for tabletop
        )

    def _enrich_entities(self, ir: SceneIR) -> None:
        """
        Compute concrete positions for all entities and add derived attributes.
        This enables rule matching on computed properties like distance_from_edge.
        """
        # Table boundaries (normalized coordinates)
        # Table is assumed to span from 0.0 to 1.0 in both x and y
        table_min, table_max = 0.0, 1.0

        for ent in ir.entities.values():
            if ent.cls == "table":
                continue

            # Compute position from RelSpec
            x, y = self._extract_position(ent)

            # Compute distance from nearest edge
            # Edge distances: left (x), right (1-x), top (y), bottom (1-y)
            dist_left = abs(x - table_min)
            dist_right = abs(table_max - x)
            dist_top = abs(y - table_min)
            dist_bottom = abs(table_max - y)
            distance_from_edge = min(dist_left, dist_right, dist_top, dist_bottom)

            # Add derived attributes to entity
            if ent.attrs is None:
                ent.attrs = {}
            ent.attrs["distance_from_edge"] = round(distance_from_edge, 3)
            ent.attrs["computed_x"] = round(x, 3)
            ent.attrs["computed_y"] = round(y, 3)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _infer_table_surface(self, ir: SceneIR) -> str:
        """
        Try to find an entity with cls="table".

        If present:
          - use its attributes to describe size, color, material, lighting, etc
        If not present:
          - assume a generic table surface
        """

        for ent in ir.entities.values():
            if ent.cls == "table":
                material = ent.attrs.get("material", "wooden")
                color = ent.attrs.get("color", "brown")
                shape = ent.attrs.get("shape", "rectangular")
                texture = ent.attrs.get("texture", "smooth")
                
                # Get lighting from table attributes
                lighting_type = ent.attrs.get("lighting_type", "ambient")
                brightness = ent.attrs.get("lighting_brightness", 0.8)
                
                desc = f"A {color} {material} {texture} {shape} table"
                
                # Add lighting description
                if brightness < 0.3:
                    desc += " in dim lighting"
                elif brightness > 0.7:
                    desc += " in bright lighting"
                else:
                    desc += f" with {lighting_type} lighting (brightness {brightness:.1f})"
                
                desc += "."
                return desc

        return "A standard wooden rectangular table."

    # ------------------------------------------------------------------
    def _render_objects(self, ir: SceneIR) -> List[str]:
        """
        Render each entity except the table itself.
        """

        lines = []

        for ent in ir.entities.values():
            # skip the table
            if ent.cls == "table":
                continue

            desc = self._describe_entity(ent)
            if desc:
                lines.append(desc)

        return lines

    # ------------------------------------------------------------------
    def _describe_entity(self, ent: Entity) -> str:
        """
        Build one line describing a single object.
        """

        name = ent.cls

        # Position handling:
        # ent.pos can be None, a tuple, or a dataclass with x/y
        x, y = self._extract_position(ent)

        # size, color, etc are optional attributes
        color = ent.attrs.get("color")
        size = ent.attrs.get("size")
        material = ent.attrs.get("material")

        extra = []
        if color:
            extra.append(color)
        if size:
            extra.append(size)
        if material:
            extra.append(material)

        adjective = ""
        if extra:
            adjective = " " + " ".join(extra)

        # "There is a red small jar at (0.5, 0.2)."
        return f"There is a{adjective} {name} at position ({x:.2f}, {y:.2f})."

    # ------------------------------------------------------------------
    def _extract_position(self, ent: Entity) -> Tuple[float, float]:
        """
        Normalize the position from ent.pos.

        Possible IR formats:
          - ent.pos is None
          - ent.pos is RelSpec (with tabletop operators)
          - ent.pos is (x, y) tuple
          - ent.pos is an object with ent.pos.x and ent.pos.y
        """

        if ent.pos is None:
            return 0.5, 0.5  # Default to center

        # Handle RelSpec
        if isinstance(ent.pos, RelSpec):
            return self._relspec_to_position(ent.pos, ent.id)

        # tuple case
        if isinstance(ent.pos, tuple) and len(ent.pos) >= 2:
            return float(ent.pos[0]), float(ent.pos[1])

        # object with x/y
        if hasattr(ent.pos, "x") and hasattr(ent.pos, "y"):
            return float(ent.pos.x), float(ent.pos.y)

        # fallback
        return 0.5, 0.5

    def _relspec_to_position(self, rel: RelSpec, eid: str) -> Tuple[float, float]:
        """
        Convert RelSpec to (x, y) coordinates for tabletop.
        Uses normalized coordinates where (0.5, 0.5) is table center.
        """
        p = rel.params

        # at_origin: center of table
        if rel.op == "at_origin":
            return (0.5, 0.5)

        # Get anchor position (default to table center if anchor is None or "table")
        if rel.anchor is None or rel.anchor == "table":
            ax, ay = 0.5, 0.5
        else:
            # For now, assume anchor is at center if we can't resolve it
            # In a full implementation, we'd resolve the anchor entity
            ax, ay = 0.5, 0.5

        # on_surface: random position on table surface
        if rel.op == "on_surface":
            r = resolve_range_value(p.get("radius", 0.3), randomize=True)
            angle = random.uniform(0, 2 * math.pi)
            return (ax + r * math.cos(angle), ay + r * math.sin(angle))

        # left_of: to the left (negative x)
        if rel.op == "left_of":
            d = resolve_range_value(p.get("distance", 0.3), use_midpoint=True)
            return (ax - d, ay)

        # right_of: to the right (positive x)
        if rel.op == "right_of":
            d = resolve_range_value(p.get("distance", 0.3), use_midpoint=True)
            return (ax + d, ay)

        # in_front_of: toward viewer (negative y)
        if rel.op == "in_front_of":
            d = resolve_range_value(p.get("distance", 0.3), use_midpoint=True)
            return (ax, ay - d)

        # behind: away from viewer (positive y)
        if rel.op == "behind":
            d = resolve_range_value(p.get("distance", 0.3), use_midpoint=True)
            return (ax, ay + d)

        # near: close to anchor
        if rel.op == "near":
            d = resolve_range_value(p.get("distance", 0.2), randomize=True)
            angle = random.uniform(0, 2 * math.pi)
            return (ax + d * math.cos(angle), ay + d * math.sin(angle))

        # fallback: return anchor position
        return (ax, ay)
