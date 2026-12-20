import argparse
from pathlib import Path

import numpy as np

from genpoint3d.model.fourd.data import COLOURED
from show_scene import Gltf, Z_UP_TO_Y_UP


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--decoded", type=Path, required=True, help="build's decoded meshes, <clip>_<body>.npz in each asset's own frame")
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--clip", required=True)
    p.add_argument("--bodies", type=int, nargs="+", default=[0, 1, 2, 3])
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    meshes = np.load(args.cache / f"{args.clip}.meshes.npz")
    gltf = Gltf()
    gltf.doc["nodes"].append({"name": "world (z up)", "rotation": Z_UP_TO_Y_UP, "children": []})
    plain = gltf.material(1.0)
    pairs = []
    for b in args.bodies:
        decoded = args.decoded / f"{args.clip}_{b}.npz"
        if decoded.exists():
            pairs.append((b, np.load(COLOURED / f"{meshes['asset'][b]}.npz"), np.load(decoded)))
    gap = 1.4 * max(float(t["diameter"]) * float(meshes["scale"][b]) for b, t, _ in pairs)
    for k, (b, true, made) in enumerate(pairs):
        scale, turn = float(meshes["scale"][b]), meshes["turn"][b]
        for side, (name, mesh) in enumerate((("true", true), ("ours", made))):
            vertices = mesh["vertices"] * scale @ turn.T
            vertices = vertices - vertices.mean(0) + [k * 2 * gap + side * gap, 0, 0]
            vertices[:, 2] -= vertices[:, 2].min()
            gltf.node(f"{name}/{meshes['asset'][b]}", *gltf.shape(vertices, mesh["faces"], mesh["colours"], mesh["normals"] @ turn.T), plain, None, None)
    gltf.saved(args.out)
    print(f"{args.out}: {len(pairs)} objects, true on the left of each pair, ours on the right, {len(gltf.blob) / 2 ** 20:.0f} MB")


if __name__ == "__main__":
    main()
