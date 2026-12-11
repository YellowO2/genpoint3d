import argparse
import sys
from pathlib import Path

import bpy

p = argparse.ArgumentParser()
p.add_argument("source")
p.add_argument("out")
p.add_argument("--show-hidden", action="store_true")
p.add_argument("--keep-hidden", nargs="*", default=[])
p.add_argument("--drop-images", nargs="*", default=[])
args = p.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:])
bpy.ops.wm.open_mainfile(filepath=args.source)
objects = {o.name for o in bpy.context.scene.objects}
if set(args.keep_hidden) - objects:
    raise SystemExit(f"objects to keep hidden not in the scene: {sorted(set(args.keep_hidden) - objects)}")
if args.show_hidden:
    shown = [o for o in bpy.context.scene.objects if o.hide_render and not o.hide_viewport and not o.hide_get() and o.name not in args.keep_hidden]
    for o in shown:
        o.hide_render = False
    print(f"{len(shown)} objects shown in render, kept hidden: {sorted(args.keep_hidden)}")
for name in args.drop_images:
    images = [i for i in bpy.data.images if Path(bpy.path.abspath(i.filepath)).name == name]
    if not images:
        raise SystemExit(f"no image {name} in {args.source}")
    for material in bpy.data.materials:
        if material.node_tree:
            for node in [n for n in material.node_tree.nodes if n.type == "TEX_IMAGE" and n.image in images]:
                material.node_tree.nodes.remove(node)
                print(f"dropped {name} from material {material.name}")
    for image in images:
        bpy.data.images.remove(image)
bpy.ops.wm.save_as_mainfile(filepath=args.out, relative_remap=True)
