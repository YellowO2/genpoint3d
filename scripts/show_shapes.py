import argparse
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from genpoint3d.evaluate.shape.score import UNSEEN_SHARE
from genpoint3d.model.fourd.data import COLOURED
from genpoint3d.model.fourd.shapes import Clip, placed, prefix, seen_points
from show_scene import Gltf

CAMERA_TO_VIEWER = np.diag([1.0, -1.0, -1.0])
SPACING, VIEW_GAP = 1.1, 0.4
UNSEEN_GREY = 128


def facing(direction):
    back = direction / np.linalg.norm(direction)
    right = np.cross([0.0, 1.0, 0.0], back)
    right /= np.linalg.norm(right)
    return np.stack([right, np.cross(back, right), back])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--made", nargs="+", required=True, help="name=folder of <clip>_<body>.npz in each asset's own frame, one column each after the truth")
    p.add_argument("--bodies", nargs="+", required=True, help="<clip>_<body>, one row each")
    p.add_argument("--frames", type=int, default=24)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    made = [m.split("=", 1) for m in args.made]
    clips = {n: Clip(n, args.data) for n in {body.rsplit("_", 1)[0] for body in args.bodies}}
    gltf = Gltf()
    gltf.doc["nodes"].append({"name": "shapes", "children": []})
    plain = gltf.material(1.0)
    for row, body in enumerate(args.bodies):
        name, b = body.rsplit("_", 1)
        clip, b = clips[name], int(b)
        frames = prefix(clip, b, args.frames)
        turn = CAMERA_TO_VIEWER @ clip.in_cam[b, frames[int(clip.cells[b, frames].argmax())], :3, :3]
        true = dict(np.load(COLOURED / f"{clip.assets[b]}.npz"))
        corners, _ = placed(true, clip, b)
        size = float(true["diameter"]) * clip.scales[b]
        never = cKDTree(seen_points(clip, b, frames, inner=True)).query(corners)[0] > UNSEEN_SHARE * size
        true["colours"] = np.where(never[:, None], UNSEEN_GREY, true["colours"]).astype(np.uint8)
        centre = (corners.min(0) + corners.max(0)) / 2
        unseen_view = facing((true["normals"] @ clip.turns[b].T @ turn.T)[never].mean(0))
        print(f"{body} {clip.assets[b]}: {never.mean():.2f} of the true vertices never seen, that side {np.degrees(np.arccos(unseen_view[2, 2])):.0f} deg from the best frame's camera", flush=True)
        columns = [("true", true)] + [(f"ours/{n}", np.load(Path(folder) / f"{body}.npz")) for n, folder in made]
        for column, (label, mesh) in enumerate(columns):
            vertices, faces = placed(mesh, clip, b)
            shape = gltf.shape((vertices - centre) @ turn.T / size, faces, mesh["colours"], mesh["normals"] @ clip.turns[b].T @ turn.T)
            for view, (side, spun) in enumerate((("seen", np.eye(3)), ("unseen", unseen_view))):
                gltf.node(f"{label}/{body} {side}", *shape, plain, None, None)
                gltf.doc["nodes"][-1].update(translation=[(column + view * (len(columns) + VIEW_GAP)) * SPACING, -row * SPACING, 0.0], rotation=Rotation.from_matrix(spun).as_quat().tolist())
    gltf.saved(args.out)
    print(f"{args.out}: a row a body, columns true, {', '.join(n for n, _ in made)}: first as the best frame's camera saw it, then facing its never-seen side; {len(gltf.blob) / 2 ** 20:.0f} MB")


if __name__ == "__main__":
    main()
