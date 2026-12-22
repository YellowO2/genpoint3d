import sys

import bpy

source, ready = sys.argv[1:]
bpy.ops.wm.open_mainfile(filepath=source)
depsgraph = bpy.context.evaluated_depsgraph_get()
baked, chosen = {}, {}
for obj in [o for o in bpy.data.objects if o.type == "MESH" and any(m.type == "DECIMATE" for m in o.modifiers)]:
    assert all(m.show_viewport == m.show_render for m in obj.modifiers), obj.name
    recipe = (obj.data.name, *((m.type, getattr(m, "ratio", None)) for m in obj.modifiers))
    if recipe not in baked:
        baked[recipe] = bpy.data.meshes.new_from_object(obj.evaluated_get(depsgraph), preserve_all_data_layers=True, depsgraph=depsgraph)
        print(obj.name, len(obj.data.polygons), "faces to", len(baked[recipe].polygons))
    chosen[obj] = baked[recipe]
for obj, mesh in chosen.items():
    obj.data = mesh
    obj.modifiers.clear()
bpy.data.batch_remove([m for m in bpy.data.meshes if not m.users])
bpy.ops.wm.save_as_mainfile(filepath=ready, compress=True, copy=True)
