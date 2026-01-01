from scenic_builder.tabletop_emitter import TabletopEmitter
from scenic_builder.unified_scene_system import SceneIR, Entity

def make_test_ir():
    ir = SceneIR()
    # Add a table
    table = Entity(
        id="table1",
        cls="table",
        attrs={"color": "light brown", "shape": "rectangular"},
    )
    ir.entities[table.id] = table

    # Add a jar
    jar = Entity(
        id="jar1",
        cls="jar",
        pos=(0.5, 0.25),
        attrs={"color": "red", "size": "small"}
    )
    ir.entities[jar.id] = jar

    return ir

emitter = TabletopEmitter()
out = emitter.lower_and_render(make_test_ir())
print(out.artifact)
