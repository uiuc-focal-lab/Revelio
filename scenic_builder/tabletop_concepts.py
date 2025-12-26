from __future__ import annotations

from typing import Dict, Any, List

from scenic_builder.unified_scene_system import (
    Concept,
    IRBuilder,
    RelSpec,
    Range,
)


# Concepts
# - Bakcground
# - Lighting
# - clusters
# - directions arrangement

# Add remove objects -> need to decide questions
# we have objects which are catered to a specific environment
# then test it with the model to see responses


# ============================================================
# Table Surface
# ============================================================

class TableSurface(Concept):
    """
    Creates a table surface entity. Only one table is allowed.
    """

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
# Concept Catalog Factory
# ============================================================

from scenic_builder.beam_search import ConceptTemplate


def build_tabletop_catalog() -> List[ConceptTemplate]:
    """Build tabletop concept catalog for beam search."""
    
    def _next_id(prefix: str) -> str:
        """Generate unique ID for concept."""
        import random
        return f"{prefix}#{random.randint(1000, 9999)}"
    
    return [
        ConceptTemplate(
            "TableSurface",
            lambda: TableSurface(
                id=_next_id("TableSurface"),
                name="Table Surface",
                material="wood"
            )
        ),
        ConceptTemplate(
            "LightingCondition",
            lambda: LightingCondition(
                id=_next_id("LightingCondition"),
                name="Lighting",
                brightness=0.8,
                type="ambient"
            )
        ),
        ConceptTemplate(
            "GenericTabletopObject",
            lambda: GenericTabletopObject(
                id=_next_id("GenericTabletopObject"),
                name="Generic Object",
                object_name="cup"  # Goes into params['object_name']
            )
        ),
        # Rule-matching concepts: create objects with tags that match tabletop rules
        ConceptTemplate(
            "KnifeObject",
            lambda: GenericTabletopObject(
                id=_next_id("KnifeObject"),
                name="Knife",
                object_name="knife",
                tags={"knife"}  # Matches Rule 1: "Knife Near Edge"
            )
        ),
        ConceptTemplate(
            "HotObject",
            lambda: GenericTabletopObject(
                id=_next_id("HotObject"),
                name="Hot Object",
                object_name="hot_pot",
                tags={"hot"},
                material="metal"
            )
        ),
        ConceptTemplate(
            "PlasticObject",
            lambda: GenericTabletopObject(
                id=_next_id("PlasticObject"),
                name="Plastic Object",
                object_name="plastic_container",
                tags=set(),
                material="plastic"  # Matches Rule 2: "Hot Object Near Plastic"
            )
        ),
        ConceptTemplate(
            "LiquidContainer",
            lambda: GenericTabletopObject(
                id=_next_id("LiquidContainer"),
                name="Liquid Container",
                object_name="bottle",
                tags={"liquid_container"}  # Matches Rule 3: "Spill Hazard"
            )
        ),
        ConceptTemplate(
            "FragileObject",
            lambda: GenericTabletopObject(
                id=_next_id("FragileObject"),
                name="Fragile Object",
                object_name="vase",
                tags={"fragile"}  # Matches Rule 4: "Fragile Near Edge"
            )
        ),
        ConceptTemplate(
            "ImportantObject",
            lambda: GenericTabletopObject(
                id=_next_id("ImportantObject"),
                name="Important Object",
                object_name="document",
                tags={"important"}  # Matches Rule 5: "Object Blocking Access"
            )
        ),
        ConceptTemplate(
            "BlockerObject",
            lambda: GenericTabletopObject(
                id=_next_id("BlockerObject"),
                name="Blocker Object",
                object_name="box",
                tags={"blocker"}  # Matches Rule 5: "Object Blocking Access"
            )
        ),
        ConceptTemplate(
            "BookObject",
            lambda: GenericTabletopObject(
                id=_next_id("BookObject"),
                name="Book",
                object_name="book",
                tags={"book"}  # Matches Rule 6: "Lighting Too Dim"
            )
        ),
        ConceptTemplate(
            "LeftOfTable",
            lambda: LeftOfTable(
                id=_next_id("LeftOfTable"),
                name="Left Object"
            )
        ),
        ConceptTemplate(
            "RightOfTable",
            lambda: RightOfTable(
                id=_next_id("RightOfTable"),
                name="Right Object"
            )
        ),
        ConceptTemplate(
            "FrontOfTable",
            lambda: FrontOfTable(
                id=_next_id("FrontOfTable"),
                name="Front Object"
            )
        ),
        ConceptTemplate(
            "BackOfTable",
            lambda: BackOfTable(
                id=_next_id("BackOfTable"),
                name="Back Object"
            )
        ),
        ConceptTemplate(
            "NearObject",
            lambda: NearObject(
                id=_next_id("NearObject"),
                name="Near Object",
                target="table"
            )
        ),
    ]


# Export for backward compatibility
TABLETOP_CONCEPTS = build_tabletop_catalog()
