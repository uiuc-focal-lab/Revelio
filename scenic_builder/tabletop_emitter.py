"""
Tabletop textual emitter for SceneIR.

This emitter converts a SceneIR containing tabletop objects
(jar, cup, bottle, knife, spoon, apple, etc.)
into a textual description suitable for an LLM evaluator.

Matches the structure expected by run_gcd_beam_search.
"""

from __future__ import annotations

import math
import random
from typing import Any, Dict, List, Optional, Tuple

from scenic_builder.unified_scene_system import (
    Degradation,
    EmitResult,
    Entity,
    RelSpec,
    SceneIR,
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
    # Public API: what run_gcd_beam_search calls
    # ------------------------------------------------------------------
    def lower_and_render(self, ir: SceneIR) -> EmitResult:
        """
        Convert IR into one textual description string.
        Returns EmitResult to match ScenicEmitter interface.
        """

        table_desc = self._infer_table_surface(ir)
        object_lines = self._render_objects(ir)

        final_text = table_desc + "\n" + "\n".join(object_lines)

        return EmitResult(
            artifact=final_text.strip(),
            degradations=[]  # No degradations for tabletop
        )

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
            radius = p.get("radius", 0.3)
            if isinstance(radius, tuple) or (hasattr(radius, "min") and hasattr(radius, "max")):
                # Range object
                if hasattr(radius, "min"):
                    r = random.uniform(radius.min, radius.max)
                else:
                    r = random.uniform(radius[0], radius[1])
            else:
                r = float(radius)
            angle = random.uniform(0, 2 * math.pi)
            return (ax + r * math.cos(angle), ay + r * math.sin(angle))
        
        # left_of: to the left (negative x)
        if rel.op == "left_of":
            dist = p.get("distance", 0.3)
            if isinstance(dist, tuple) or (hasattr(dist, "min") and hasattr(dist, "max")):
                if hasattr(dist, "min"):
                    d = (dist.min + dist.max) / 2
                else:
                    d = (dist[0] + dist[1]) / 2
            else:
                d = float(dist)
            return (ax - d, ay)
        
        # right_of: to the right (positive x)
        if rel.op == "right_of":
            dist = p.get("distance", 0.3)
            if isinstance(dist, tuple) or (hasattr(dist, "min") and hasattr(dist, "max")):
                if hasattr(dist, "min"):
                    d = (dist.min + dist.max) / 2
                else:
                    d = (dist[0] + dist[1]) / 2
            else:
                d = float(dist)
            return (ax + d, ay)
        
        # in_front_of: toward viewer (negative y)
        if rel.op == "in_front_of":
            dist = p.get("distance", 0.3)
            if isinstance(dist, tuple) or (hasattr(dist, "min") and hasattr(dist, "max")):
                if hasattr(dist, "min"):
                    d = (dist.min + dist.max) / 2
                else:
                    d = (dist[0] + dist[1]) / 2
            else:
                d = float(dist)
            return (ax, ay - d)
        
        # behind: away from viewer (positive y)
        if rel.op == "behind":
            dist = p.get("distance", 0.3)
            if isinstance(dist, tuple) or (hasattr(dist, "min") and hasattr(dist, "max")):
                if hasattr(dist, "min"):
                    d = (dist.min + dist.max) / 2
                else:
                    d = (dist[0] + dist[1]) / 2
            else:
                d = float(dist)
            return (ax, ay + d)
        
        # near: close to anchor
        if rel.op == "near":
            dist = p.get("distance", 0.2)
            if isinstance(dist, tuple) or (hasattr(dist, "min") and hasattr(dist, "max")):
                if hasattr(dist, "min"):
                    d = random.uniform(dist.min, dist.max)
                else:
                    d = random.uniform(dist[0], dist[1])
            else:
                d = float(dist)
            angle = random.uniform(0, 2 * math.pi)
            return (ax + d * math.cos(angle), ay + d * math.sin(angle))
        
        # fallback: return anchor position
        return (ax, ay)
