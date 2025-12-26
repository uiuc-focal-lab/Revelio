import copy
import random
import itertools
from pipeline_w_scenic_builder import (
    AbstractConcept, ConcreteConcept, SceneState,
    SceneGraph, LocationQuery
)

# ========== Tabletop Core Classes (same as before) ==========

class Position:
    def __init__(self, x, y):
        self.x = x
        self.y = y

class ObjectType:
    def __init__(self, name):
        self.name = name

class TabletopSceneGraph(SceneGraph):
    def __init__(self):
        super().__init__()
        self.environment = {
            "lighting": "bright",
            "table_texture": "default"
        }

    def resolve_location(self, location_query):
        region = location_query.params.get("region", "center")
        lookup = {
            "left": (0.2, 0.5),
            "right": (0.8, 0.5),
            "center": (0.5, 0.5),
            "front": (0.5, 0.2),
            "back": (0.5, 0.8)
        }
        return lookup.get(region, (0.5, 0.5))

# ========== Concrete Concept for Adding Objects ==========

class AddObjectToTable(ConcreteConcept):
    def __init__(self, name, obj_type, location_query):
        self.name = name
        self.obj_type = obj_type
        self.location_query = location_query
        self.unique_name = f"AddObject({name}:{obj_type} @ {location_query.params.get('region', 'center')})"

    def apply(self, scene_graph):
        new_sg = copy.deepcopy(scene_graph)
        pos = new_sg.resolve_location(self.location_query)
        new_sg.add_entity([
            ObjectType(self.obj_type),
            Position(*pos)
        ], name=self.name)
        return new_sg

# ========== Abstract Concepts ==========

class AddJarLeft(AbstractConcept):
    def instantiate(self, scene_graph):
        return [AddObjectToTable("jar1", "jar", LocationQuery("OnTable", {"region": "left"}))]

class AddCupCenter(AbstractConcept):
    def instantiate(self, scene_graph):
        return [AddObjectToTable("cup1", "cup", LocationQuery("OnTable", {"region": "center"}))]

class AddBottleRight(AbstractConcept):
    def instantiate(self, scene_graph):
        return [AddObjectToTable("bottle1", "bottle", LocationQuery("OnTable", {"region": "right"}))]

class AddRowOfCups(AbstractConcept):
    def instantiate(self, scene_graph):
        return [AddObjectToTable(f"cup_{i}", "cup", LocationQuery("OnTable", {"region": "center"})) for i in range(3)]

class SetLighting(ConcreteConcept):
    def __init__(self, level):
        self.level = level
        self.unique_name = f"SetLighting({level})"

    def apply(self, scene_graph):
        new_sg = copy.deepcopy(scene_graph)
        new_sg.environment["lighting"] = self.level
        return new_sg

class DimLighting(AbstractConcept):
    def instantiate(self, scene_graph):
        return [SetLighting("dim")]

class VeryBrightLighting(AbstractConcept):
    def instantiate(self, scene_graph):
        return [SetLighting("very_bright")]

class SetTabletopTexture(AbstractConcept):
    def __init__(self, texture_name):
        self.texture_name = texture_name
        self.unique_name = f"SetTabletopTexture({texture_name})"

    def instantiate(self, scene_graph):
        return [self.Concrete(self.texture_name)]

    class Concrete(ConcreteConcept):
        def __init__(self, texture_name):
            self.texture_name = texture_name
            self.unique_name = f"SetTabletopTexture({texture_name})"

        def apply(self, scene_graph):
            new_sg = copy.deepcopy(scene_graph)
            new_sg.environment["table_texture"] = self.texture_name
            return new_sg

# ========== Renderer ==========

def render_tabletop_scene(scene_graph):
    lines = []
    for entity in scene_graph.entities.values():
        name = entity["name"]
        obj_type = entity["components"]["ObjectType"].name
        pos = entity["components"]["Position"]
        lines.append(f"{name}: {obj_type} at ({pos.x:.2f}, {pos.y:.2f})")
    lines.append(f"Lighting: {scene_graph.environment.get('lighting', 'unknown')}")
    lines.append(f"Table Texture: {scene_graph.environment.get('table_texture', 'default')}")
    return "\n".join(lines)

# ========== Generator ==========

def generate_tabletop_scenes(seed=42, max_combo_len=3):
    random.seed(seed)

    all_concepts = [
        AddJarLeft(),
        AddCupCenter(),
        AddBottleRight(),
        AddRowOfCups(),
        DimLighting(),
        VeryBrightLighting(),
        SetTabletopTexture("oak"),
        SetTabletopTexture("marble"),
    ]

    all_combos = []
    for r in range(1, max_combo_len + 1):
        all_combos.extend(itertools.combinations(all_concepts, r))

    print(f"Generating {len(all_combos)} tabletop scenes (combinations of 1 to {max_combo_len} concepts)...\n")

    for combo_idx, combo in enumerate(all_combos, 1):
        state = SceneState(scene_graph=TabletopSceneGraph())
        for abstract in combo:
            for concrete in abstract.instantiate(state.scene_graph):
                state = state.add_concept(concrete)
        print(f"\nScene {combo_idx}: {[c.unique_name for c in state.concepts]}")
        print(render_tabletop_scene(state.scene_graph))

# ========== Main ==========

if __name__ == "__main__":
    generate_tabletop_scenes(max_combo_len=2)
