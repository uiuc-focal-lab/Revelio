"""
Tabletop scene concepts for image generation mode.

This module defines Concept classes for composing tabletop scenes with
common household objects (cups, jars, bottles, fruits, utensils). These
concepts work with the TabletopEmitter to generate textual descriptions
that can be used for image generation and spatial reasoning evaluation.
"""

from __future__ import annotations

from typing import Dict, Any, List

from scenic_builder.unified_scene_system import (
    Concept,
    IRBuilder,
    RelSpec,
    Range,
)


# Tabletop Concepts:
# - Table Surface (background)
# - Lighting conditions
# - Object placement (on/near table)
# - Spatial relationships (left_of, right_of, in_front_of, behind, near)


# ============================================================
# Table Surface
# ============================================================

class TableSurface(Concept):
    """
    Creates a table surface entity. Only one table is allowed.
    """

    # Concept understanding evaluation statements
    pos = [
        "There is a table visible in the scene.",
        "A table surface is present.",
    ]
    neg = [
        "There is no table in this scene.",
        "The scene shows only a floor or ground with no table.",
    ]

    def preconditions(self, ir) -> bool:
        for e in ir.entities.values():
            if e.cls == "table":
                return False
        return True

    def instantiate(self, ir, b: IRBuilder) -> Dict[str, Any]:
        mat = self.params.get("material", "wood")

        table = b.new_entity(
            "table",
            token="table",
            tags={"tabletop", "surface"},
            attrs={"material": mat},
        )
        b.set_rel(table, RelSpec(anchor=None, op="at_origin", params={}))
        return b.finalize()

    def prompt_snippets(self) -> List[str]:
        mat = self.params.get("material", "wood")
        return [f"There is a {mat} table at the center of the scene."]


# ============================================================
# Lighting Condition
# ============================================================

class LightingCondition(Concept):
    """
    Sets global lighting for the tabletop scene.
    """

    def instantiate(self, ir, b: IRBuilder) -> Dict[str, Any]:
        brightness = self.params.get("brightness", 0.8)
        ltype = self.params.get("type", "ambient")

        b.modify_entity(
            "table",
            attrs={
                "lighting_type": ltype,
                "lighting_brightness": brightness,
            },
        )
        return b.finalize()

    def prompt_snippets(self) -> List[str]:
        brightness = self.params.get("brightness", 0.8)
        ltype = self.params.get("type", "ambient")
        return [f"The lighting is {ltype} with brightness {brightness}."]


# ============================================================
# General Tabletop Object
# ============================================================

class GenericTabletopObject(Concept):
    """
    Places a general object on the table.
    """

    # Concept understanding evaluation statements (generic - can be overridden per instance)
    pos = [
        "There is an object on the table.",
    ]
    neg = [
        "The table surface is completely empty.",
    ]

    def instantiate(self, ir, b: IRBuilder) -> Dict[str, Any]:
        obj_name = self.params.get("object_name", self.params.get("name", "object"))  # Support both
        token = self.params.get("token", obj_name)
        color = self.params.get("color")
        material = self.params.get("material")
        # Allow additional tags to be specified (e.g., "knife", "hot", "fragile", "liquid_container")
        additional_tags = self.params.get("tags", set())
        if isinstance(additional_tags, (list, tuple)):
            additional_tags = set(additional_tags)
        elif isinstance(additional_tags, str):
            additional_tags = {additional_tags}

        attrs = {}
        if color:
            attrs["color"] = color
        if material:
            attrs["material"] = material

        # Combine base tags with additional tags
        all_tags = {"tabletop", obj_name} | additional_tags

        ent = b.new_entity(
            "object",
            token=token,
            tags=all_tags,
            attrs=attrs,
        )

        radius = self.params.get("radius", Range(0.1, 0.5))
        b.set_rel(ent, RelSpec(anchor="table", op="on_surface", params={"radius": radius}))
        return b.finalize()

    def prompt_snippets(self) -> List[str]:
        obj_name = self.params.get("object_name", self.params.get("name", "object"))
        color = self.params.get("color")
        material = self.params.get("material")

        desc = f"A {obj_name}"
        if color:
            desc = f"A {color} {obj_name}"
        if material:
            desc = desc + f" made of {material}"
        desc = desc + " is on the table."

        return [desc]


# ============================================================
# Spatial Placement Relative to Table
# ============================================================

class LeftOfTable(Concept):
    def instantiate(self, ir, b: IRBuilder) -> Dict[str, Any]:
        token = self.params.get("token", "left_obj")
        ent = b.new_entity("object", token=token, tags={"tabletop"})
        dist = self.params.get("distance", Range(0.2, 0.6))
        b.set_rel(ent, RelSpec(anchor="table", op="left_of", params={"distance": dist}))
        return b.finalize()

    def prompt_snippets(self) -> List[str]:
        token = self.params.get("token", "left_obj")
        return [f"The object {token} is to the left of the table."]


class RightOfTable(Concept):
    def instantiate(self, ir, b: IRBuilder) -> Dict[str, Any]:
        token = self.params.get("token", "right_obj")
        ent = b.new_entity("object", token=token, tags={"tabletop"})
        dist = self.params.get("distance", Range(0.2, 0.6))
        b.set_rel(ent, RelSpec(anchor="table", op="right_of", params={"distance": dist}))
        return b.finalize()

    def prompt_snippets(self) -> List[str]:
        token = self.params.get("token", "right_obj")
        return [f"The object {token} is to the right of the table."]


class FrontOfTable(Concept):
    def instantiate(self, ir, b: IRBuilder) -> Dict[str, Any]:
        token = self.params.get("token", "front_obj")
        ent = b.new_entity("object", token=token, tags={"tabletop"})
        dist = self.params.get("distance", Range(0.2, 0.6))
        b.set_rel(
            ent,
            RelSpec(anchor="table", op="in_front_of", params={"distance": dist}),
        )
        return b.finalize()

    def prompt_snippets(self) -> List[str]:
        token = self.params.get("token", "front_obj")
        return [f"The object {token} is in front of the table."]


class BackOfTable(Concept):
    def instantiate(self, ir, b: IRBuilder) -> Dict[str, Any]:
        token = self.params.get("token", "back_obj")
        ent = b.new_entity("object", token=token, tags={"tabletop"})
        dist = self.params.get("distance", Range(0.2, 0.6))
        b.set_rel(ent, RelSpec(anchor="table", op="behind", params={"distance": dist}))
        return b.finalize()

    def prompt_snippets(self) -> List[str]:
        token = self.params.get("token", "back_obj")
        return [f"The object {token} is behind the table."]


# ============================================================
# Relative Placement: Near an Object
# ============================================================

class NearObject(Concept):
    """
    Places a new object near an existing object.
    """

    def preconditions(self, ir) -> bool:
        return self.params.get("target") in ir.entities

    def instantiate(self, ir, b: IRBuilder) -> Dict[str, Any]:
        target = self.params["target"]
        token = self.params.get("token", "near_obj")

        ent = b.new_entity("object", token=token, tags={"tabletop"})
        dist = self.params.get("distance", Range(0.1, 0.3))
        b.set_rel(ent, RelSpec(anchor=target, op="near", params={"distance": dist}))
        return b.finalize()

    def prompt_snippets(self) -> List[str]:
        token = self.params.get("token", "near_obj")
        target = self.params.get("target")
        return [f"The object {token} is placed near {target}."]


# ============================================================
# Remove Object
# ============================================================

class RemoveTabletopObject(Concept):
    """
    Removes an object by token or tag.
    """

    def preconditions(self, ir) -> bool:
        token = self.params.get("token")
        tag = self.params.get("tag")

        for e in ir.entities.values():
            if token and e.id == token:
                return True
            if tag and tag in e.tags:
                return True
        return False

    def instantiate(self, ir, b: IRBuilder) -> Dict[str, Any]:
        token = self.params.get("token")
        tag = self.params.get("tag")

        for e in list(ir.entities.values()):
            if token and e.id == token:
                b.remove_entity(e.id)
            elif tag and tag in e.tags:
                b.remove_entity(e.id)

        return b.finalize()

    def prompt_snippets(self) -> List[str]:
        token = self.params.get("token")
        tag = self.params.get("tag")

        if token:
            return [f"The object {token} is removed from the scene."]
        if tag:
            return [f"Objects with tag {tag} are removed from the scene."]
        return ["An object is removed."]


# ============================================================
# Built-in Concept Instances
# ============================================================

def get_tabletop_concepts() -> List[Concept]:
    """
    Get a list of tabletop concept instances.

    Users can use these directly or create their own concepts.
    Each call returns fresh instances.
    """
    return [
        TableSurface(id="table_surface", name="Table Surface", material="wood"),
        LightingCondition(id="lighting", name="Lighting", brightness=0.8, type="ambient"),
        GenericTabletopObject(id="cup", name="Cup", object_name="cup"),
        GenericTabletopObject(id="knife", name="Knife", object_name="knife", tags={"knife"}),
        GenericTabletopObject(id="hot_pot", name="Hot Object", object_name="hot_pot", tags={"hot"}, material="metal"),
        GenericTabletopObject(id="plastic_container", name="Plastic Object", object_name="plastic_container", material="plastic"),
        GenericTabletopObject(id="bottle", name="Liquid Container", object_name="bottle", tags={"liquid_container"}),
        GenericTabletopObject(id="vase", name="Fragile Object", object_name="vase", tags={"fragile"}),
        GenericTabletopObject(id="document", name="Important Object", object_name="document", tags={"important"}),
        GenericTabletopObject(id="box", name="Blocker Object", object_name="box", tags={"blocker"}),
        GenericTabletopObject(id="book", name="Book", object_name="book", tags={"book"}),
        LeftOfTable(id="left_obj", name="Left Object"),
        RightOfTable(id="right_obj", name="Right Object"),
        FrontOfTable(id="front_obj", name="Front Object"),
        BackOfTable(id="back_obj", name="Back Object"),
        NearObject(id="near_obj", name="Near Object", target="table"),
    ]


# Default export
TABLETOP_CONCEPTS = get_tabletop_concepts()
