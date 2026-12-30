# Training stage 3: real scanned things, one to three of them standing on the floor
import json
from functools import lru_cache
from pathlib import Path
from xml.etree import ElementTree

import cv2
import numpy as np
import open3d
import trimesh
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

GSO, LIST = Path.home() / "data/gso", json.loads(Path(__file__).with_suffix(".json").read_text())
KIND_SHARES = dict(flat=0.2, long=0.1, round=0.08, hollow=0.3, chunky=0.18, shoe=0.14)
MOST_THINGS, LONGEST_SIDE, UPRIGHT, NEAR_UPRIGHT, LEAST_ODDS = 3, (0.5, 1.3), 0.7, 0.9, 0.01
PICTURE, SURFACE_POINTS, SHINE, SAME_SPOT, LEAST_PIECE, APART, OUTLINE_STEP = 2048, 16384, 0.2, 2e-3, 0.03, 0.01, 2


@lru_cache(16)
def scan(name):
    lines = [line.split() for line in (GSO / name / "visual_geometry.obj").read_text().splitlines()]
    corners, spots = (np.array([line[1:] for line in lines if line and line[0] == key], float) for key in ("v", "vt"))
    faces = np.array([[corner.split("/")[:2] for corner in line[1:]] for line in lines if line and line[0] == "f"], int) - 1
    pairs, own = np.unique(faces.reshape(-1, 2), axis=0, return_inverse=True)
    normals = trimesh.Trimesh(corners, faces[..., 0], process=False).vertex_normals
    middle, longest = (corners.min(0) + corners.max(0)) / 2, np.ptp(corners, 0).max()
    return ((corners - middle) / longest)[pairs[:, 0]], normals[pairs[:, 0]], spots[pairs[:, 1]] * [1, -1] + [0, 1], own.reshape(-1, 3), middle / longest, longest


def in_loose_pieces(points, faces):
    mesh = trimesh.Trimesh(points, faces, process=False)
    mesh.merge_vertices(merge_tex=True, merge_norm=True)
    piece = trimesh.graph.connected_component_labels(mesh.face_adjacency, node_count=len(mesh.faces))
    large = [mesh.vertices[np.unique(mesh.faces[piece == i])] for i in np.flatnonzero(np.bincount(piece, mesh.area_faces) > LEAST_PIECE * mesh.area)]
    return len(large) > 1 and any(min(cKDTree(other).query(one)[0].min() for other in large if other is not one) > APART for one in large)


@lru_cache(16)
def ways_to_stand(name):
    points, _, _, faces, middle, longest = scan(name)
    if in_loose_pieces(points, faces):
        return np.eye(3)[None], np.ones(1)
    weight = np.array(ElementTree.parse(GSO / name / "object.urdf").find(".//inertial/origin").get("xyz").split(), float)
    ways, odds = trimesh.convex.convex_hull(points).compute_stable_poses(center_mass=weight / longest - middle, threshold=LEAST_ODDS)
    return ways[:, :3, :3], odds


@lru_cache(4)
def picture(name):
    return cv2.resize(cv2.imread(str(GSO / name / "texture.png")), (PICTURE, PICTURE), interpolation=cv2.INTER_AREA)[..., ::-1]


def standing(rng, name):
    (points, normals, spots, faces, *_), (ways, odds) = scan(name), ways_to_stand(name)
    best = np.argmax(ways[:, 2, 2])
    way = ways[best if ways[best, 2, 2] > NEAR_UPRIGHT and rng.random() < UPRIGHT else rng.choice(len(ways), p=odds / odds.sum())]
    turn = Rotation.from_euler("z", rng.uniform(0, 360), degrees=True).as_matrix() @ way
    points = points * np.exp(rng.uniform(*np.log(LONGEST_SIDE)))
    return name, np.array([*np.ptp(points, 0), 0, 0, 1, 0, 0]), turn, np.array([0, 0, -(points @ turn[2]).min()]), (points, normals, spots, faces)


def some_things(rng, seed, part):
    things, picks = [], np.random.default_rng(seed)
    for kind in picks.choice(list(KIND_SHARES), picks.integers(1, MOST_THINGS + 1), p=list(KIND_SHARES.values())):
        alike = LIST[part][kind][picks.integers(len(LIST[part][kind]))]
        things.append(standing(rng, alike[picks.integers(len(alike))]))
    return things


def solid(corners, faces):
    scene = open3d.t.geometry.RaycastingScene()
    scene.add_triangles(np.float32(corners), np.uint32(faces))
    return scene


def true_outlines(solids, eye, look, lens, side):
    across = np.arange(-side, 2 * side, OUTLINE_STEP) + OUTLINE_STEP / 2 - side / 2
    ways = np.stack([*(np.stack(np.meshgrid(across, across)) / lens), np.ones((len(across),) * 2)], -1) @ look
    rays = np.float32(np.concatenate([np.broadcast_to(eye, ways.shape), ways], -1))
    return np.array([np.isfinite(one.cast_rays(rays)["t_hit"].numpy()).sum() for one in solids]) * OUTLINE_STEP ** 2


def skins(things, lens, side):
    scene, points, normals, seen = open3d.t.geometry.RaycastingScene(), [], [], []
    for corners, faces in things:
        scene.add_triangles(np.float32(corners), np.uint32(faces))
    for seed, (corners, faces) in enumerate(things):
        mesh = trimesh.Trimesh(corners, faces, process=False)
        spots, face = trimesh.sample.sample_surface(mesh, SURFACE_POINTS, seed=seed)
        facing = mesh.face_normals[face]
        first = scene.cast_rays(np.float32(np.concatenate([np.zeros_like(spots), spots], 1)))["t_hit"].numpy()
        x, y, z = spots.T
        inside = (z > 0) & (np.maximum(abs(x), abs(y)) * lens < z * side / 2)
        seen.append(inside & ((1 - first) * np.linalg.norm(spots, axis=1) < SAME_SPOT * np.ptp(corners, 0).max()) & ((facing * spots).sum(1) < 0))
        points.append(spots)
        normals.append(facing)
    return dict(points=np.float32(points), normals=np.float16(normals), seen=np.array(seen))


def placed_as(names, turns, middles, sizes):
    shifts = middles - np.array([turn @ scan(name)[4] * size for name, turn, size in zip(names, turns, sizes)])
    return dict(assets=np.array(names), thing_turns=turns, thing_shifts=shifts, thing_sizes=sizes)
