import argparse
import json
import struct
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from genpoint3d.data.clips import load, split
from genpoint3d.model.fourd.data import COLOURED

FPS = 12
TRUE_ALPHA = 0.3
Z_UP_TO_Y_UP = [-0.5 ** 0.5, 0.0, 0.0, 0.5 ** 0.5]
CORNERS = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
BOX_FACES = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])


class Gltf:
    def __init__(self):
        self.blob = bytearray()
        self.doc = {"asset": {"version": "2.0"}, "buffers": [{}], "bufferViews": [], "accessors": [], "materials": [], "meshes": [], "nodes": [], "animations": [{"channels": [], "samplers": []}], "scenes": [{"nodes": [0]}], "scene": 0}

    def accessor(self, array, kind, target=None):
        array = np.ascontiguousarray(array)
        while len(self.blob) % 4:
            self.blob.append(0)
        view = {"buffer": 0, "byteOffset": len(self.blob), "byteLength": array.nbytes}
        if target:
            view["target"] = target
        self.blob += array.tobytes()
        self.doc["bufferViews"].append(view)
        code = {np.dtype("float32"): 5126, np.dtype("uint32"): 5125}[array.dtype]
        entry = {"bufferView": len(self.doc["bufferViews"]) - 1, "componentType": code, "count": len(array), "type": kind}
        if kind in ("VEC3", "SCALAR") and array.dtype == np.float32:
            entry["min"] = np.atleast_1d(array.min(0)).tolist()
            entry["max"] = np.atleast_1d(array.max(0)).tolist()
        self.doc["accessors"].append(entry)
        return len(self.doc["accessors"]) - 1

    def material(self, alpha):
        self.doc["materials"].append({"pbrMetallicRoughness": {"baseColorFactor": [1, 1, 1, alpha], "metallicFactor": 0, "roughnessFactor": 0.8}, "doubleSided": True, **({"alphaMode": "BLEND"} if alpha < 1 else {})})
        return len(self.doc["materials"]) - 1

    def shape(self, vertices, faces, colours, normals=None):
        attributes = {"POSITION": self.accessor(vertices.astype(np.float32), "VEC3", 34962), "COLOR_0": self.accessor((colours / 255).astype(np.float32), "VEC3", 34962)}
        if normals is not None:
            attributes["NORMAL"] = self.accessor((normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)).astype(np.float32), "VEC3", 34962)
        return attributes, self.accessor(faces.astype(np.uint32).ravel(), "SCALAR", 34963)

    def node(self, name, attributes, indices, material, poses, times):
        self.doc["meshes"].append({"primitives": [{"attributes": attributes, "indices": indices, "material": material}]})
        self.doc["nodes"].append({"name": name, "mesh": len(self.doc["meshes"]) - 1})
        node = len(self.doc["nodes"]) - 1
        self.doc["nodes"][0]["children"].append(node)
        if poses is None:
            return
        turns = Rotation.from_matrix(poses[:, :3, :3]).as_quat()
        for t in range(1, len(turns)):
            turns[t] *= np.sign(turns[t] @ turns[t - 1]) or 1
        animation = self.doc["animations"][0]
        for path, values, kind in (("translation", poses[:, :3, 3], "VEC3"), ("rotation", turns, "VEC4")):
            animation["samplers"].append({"input": times, "output": self.accessor(values.astype(np.float32), kind), "interpolation": "LINEAR"})
            animation["channels"].append({"sampler": len(animation["samplers"]) - 1, "target": {"node": node, "path": path}})

    def saved(self, path):
        self.doc["buffers"][0]["byteLength"] = len(self.blob)
        if not self.doc["animations"][0]["channels"]:
            del self.doc["animations"]
        text = json.dumps(self.doc, separators=(",", ":")).encode()
        text += b" " * (-len(text) % 4)
        blob = bytes(self.blob) + b"\0" * (-len(self.blob) % 4)
        path.write_bytes(struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(text) + 8 + len(blob)) + struct.pack("<II", len(text), 0x4E4F534A) + text + struct.pack("<II", len(blob), 0x004E4942) + blob)


def mesh_of(shapes, clip, asset):
    folder = shapes / clip
    if folder.is_dir():
        ages = sorted(int(f.name) for f in folder.iterdir() if f.is_dir())
        folder = folder / str(ages[-1]) if ages else folder
    return np.load((folder if folder.is_dir() else shapes) / f"{asset}.npz")


def placed(gltf, mesh, scale, turn):
    normals = mesh["normals"] @ turn.T if "normals" in mesh else None
    return gltf.shape(mesh["vertices"] * scale @ turn.T, mesh["faces"], mesh["colours"], normals)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--stage1", type=Path, required=True, help="one reference's folder of stage 1's output, e.g. .../memory50/refined")
    p.add_argument("--clip", required=True)
    p.add_argument("--shapes", type=Path, default=COLOURED, help="the meshes stage 1 ran with, as its --shapes")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    clip, _ = load(next(path for path in split(args.data, "val") if path.name == args.clip), "true", "tracking")
    found = np.load(args.stage1 / f"{args.clip}.npz")
    meshes = np.load(args.cache / f"{args.clip}.meshes.npz")
    true_poses = np.linalg.inv(clip.world_to_cam[0]) @ np.load(args.cache / f"{args.clip}.poses.npy").astype(np.float64)
    T = true_poses.shape[1]
    gltf = Gltf()
    gltf.doc["nodes"].append({"name": "world (z up)", "rotation": Z_UP_TO_Y_UP, "children": []})
    times = gltf.accessor(np.arange(T, dtype=np.float32) / FPS, "SCALAR")
    ours, truth = gltf.material(1.0), gltf.material(TRUE_ALPHA)
    shown = set()
    for k, (body, start) in enumerate(zip(found["bodies"], found["starts"])):
        asset, scale, turn = meshes["asset"][body - 1], float(meshes["scale"][body - 1]), meshes["turn"][body - 1]
        gltf.node(f"ours/{k} {asset}", *placed(gltf, mesh_of(args.shapes, args.clip, asset), scale, turn), ours, found["poses"][k] @ true_poses[body - 1, start], times)
        if body not in shown:
            gltf.node(f"true/{asset}", *placed(gltf, mesh_of(COLOURED, args.clip, asset), scale, turn), truth, true_poses[body - 1], times)
            shown.add(body)
    for k, (middle, axes, size) in enumerate(zip(found["box_middle"], found["box_axes"], found["box_size"])):
        gltf.node(f"static/flat {k}", *gltf.shape(middle + (CORNERS * size / 2) @ axes.T, BOX_FACES, np.full((8, 3), 150)), ours, None, times)
    if len(found["rest_faces"]):
        gltf.node("static/rest", *gltf.shape(found["rest_vertices"], found["rest_faces"], found["rest_colours"]), ours, None, times)
    gltf.saved(args.out)
    print(f"{args.out}: {len(found['bodies'])} objects found, {len(found['box_size'])} flat static pieces, {len(found['rest_faces'])} faces of the rest, {len(shown)} true bodies, {T} frames at {FPS} fps, {len(gltf.blob) / 2 ** 20:.1f} MB")


if __name__ == "__main__":
    main()
