import argparse
import json
import struct
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from genpoint3d.model.fourd.kept_once import points_in_world
from genpoint3d.model.fourd.one_brain import ROAD
from genpoint3d.model.fourd.one_shape import SHARPER, moments, prepared
from genpoint3d.model.fourd.world import ground

FPS = 12
JUMP = 1.08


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


# a grid of pixels as one sheet, cut where the thing changes or the depth jumps; it reaches one pixel into the pieces another frame shows, so no seam is left
def sheet(where, depth, name, mine, picture):
    height, width = depth.shape
    index = np.arange(height * width).reshape(height, width)
    corners = np.stack([index[:-1, :-1], index[1:, :-1], index[:-1, 1:], index[1:, 1:]], -1).reshape(-1, 4)
    far, own = depth.ravel()[corners], name.ravel()[corners]
    whole = (own == own[:, :1]).all(1) & mine.ravel()[corners].any(1) & (far.max(1) < JUMP * far.min(1))
    faces = np.concatenate([corners[whole][:, [0, 1, 2]], corners[whole][:, [2, 1, 3]]])
    used, faces = np.unique(faces, return_inverse=True)
    return where.reshape(-1, 3)[used], faces.reshape(-1, 3), picture.reshape(-1, 3)[used]


# box: what our model made of a clip: every thing from the frame it looks biggest in, the still ones once, the ones that move carried by their moves
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--clips", type=Path, required=True, help="what the brain said, as one_shape.py saves it"); p.add_argument("--clip", required=True); p.add_argument("--given", type=int, default=6); p.add_argument("--farthest", type=float, default=60); p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    b = prepared(args.clips, args.clip, args.given)
    home = torch.linalg.inv(b["world_to_camera"][0])
    depth, pictures = b["rest"].exp(), ((b["picture"].permute(0, 2, 3, 1) + 1) * 127.5).cpu().numpy()
    world = points_in_world(depth, b["rays"], b["world_to_camera"]).cpu().numpy().astype(np.float64)
    pieces, owner = b["pieces"][:, 1::SHARPER, 1::SHARPER], b["owner"]
    names, moves, depth, kinds = b["labels"].cpu().numpy(), b["fitted"].cpu().numpy().astype(np.float64), depth.cpu().numpy(), b["kinds"].cpu().numpy()
    ground_points = world[(kinds[names] == ROAD) & (depth < 30)] if (kinds == ROAD).any() else world[(names == np.bincount(names.ravel()).argmax()) & (depth < 30)]
    up, _ = ground(ground_points[::20], home[:3, 3].cpu().numpy(), 4)
    gltf = Gltf()
    gltf.doc["nodes"].append({"name": "world", "rotation": Rotation.align_vectors([[0, 1, 0]], up[None])[0].as_quat().tolist(), "children": []})
    times = gltf.accessor((moments(args.clip, args.given) / FPS).astype(np.float32), "SCALAR")
    paint, moved = gltf.material(1.0), set(np.flatnonzero(np.abs(moves - np.eye(4)).max((1, 2, 3)) > 1e-4))
    mine = ((pieces >= 0) & (owner[pieces.clamp_min(0)] == torch.arange(args.given, device=owner.device)[:, None, None])).cpu().numpy() & (depth < args.farthest)
    eye, ahead = home[:3, 3].cpu().numpy(), home[:3, 2].cpu().numpy()
    for name, spot in (("eye", eye - 3 * ahead + 2 * up), ("target", eye + 15 * ahead)):
        gltf.doc["nodes"][0]["children"].append(len(gltf.doc["nodes"])); gltf.doc["nodes"].append({"name": name, "translation": spot.tolist()})
    for t in range(args.given):
        still = ~np.isin(names[t], list(moved))
        gltf.node(f"static/frame {t}", *gltf.shape(*sheet(world[t], depth[t], ~still, mine[t] & still, pictures[t])), paint, None, times)
        for body in moved & set(np.unique(names[t][mine[t]])):
            vertices, faces, colours = sheet(world[t], depth[t], names[t], mine[t] & (names[t] == body), pictures[t])
            if len(faces):
                middle, back = np.eye(4), moves[body] @ np.linalg.inv(moves[body, t])
                middle[:3, 3] = vertices.mean(0)
                gltf.node(f"ours/{body}", *gltf.shape(vertices - middle[:3, 3], faces, colours), paint, back @ middle, times)
    gltf.saved(args.out)
    print(f"{args.out}: {len(moved)} things move, {len(gltf.blob) / 2 ** 20:.1f} MB")


if __name__ == "__main__":
    main()
