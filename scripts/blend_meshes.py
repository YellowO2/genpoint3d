import sys

import bpy
import numpy as np

bpy.ops.wm.open_mainfile(filepath=sys.argv[1])
out_path = sys.argv[2]
meshes = {}
for instance in bpy.context.evaluated_depsgraph_get().object_instances:
    obj = instance.object
    top = (instance.parent if instance.is_instance else obj).original
    if obj.type not in ("MESH", "CURVE") or top.hide_render or obj.original.hide_render:
        continue
    mesh = obj.to_mesh()
    mesh.calc_loop_triangles()
    corners = np.zeros(3 * len(mesh.vertices))
    mesh.vertices.foreach_get("co", corners)
    faces = np.zeros(3 * len(mesh.loop_triangles), dtype=np.int32)
    mesh.loop_triangles.foreach_get("vertices", faces)
    obj.to_mesh_clear()
    if not len(faces):
        continue
    place = np.array(instance.matrix_world)
    meshes.setdefault(top.name, []).append((corners.reshape(-1, 3) @ place[:3, :3].T + place[:3, 3], faces.reshape(-1, 3)))
names = sorted(meshes)
out = {}
for b, name in enumerate(names):
    offsets = np.cumsum([0] + [len(c) for c, _ in meshes[name]])
    out[f"v{b}"] = np.concatenate([c for c, _ in meshes[name]]).astype(np.float32)
    out[f"f{b}"] = np.concatenate([f + o for (_, f), o in zip(meshes[name], offsets)])
np.savez_compressed(out_path, names=np.array(names), **out)
print(f"{len(names)} objects, {sum(len(out[f'f{b}']) for b in range(len(names)))} triangles")
