# the static scene box: floor, walls and everything else that never moves, from the depth outside every object's mask: flat parts as thin boxes (as CRISP), the rest fused into one mesh (TSDF), both fixed colliders for the engine
import numpy as np
import open3d as o3d
from scipy.ndimage import binary_dilation

from genpoint3d.data.clips import in_camera

NEAR = 0.01
VOXEL = 0.1
THICK = 0.05
FAR = 60.0
SMALLEST = 0.02
PLANES = 8
GAP = 0.3


def static_depth(clip, owned):
    H, W = clip.depth.shape[1:3]
    h, w = owned.shape[1:]
    grown = binary_dilation(owned, np.ones((1, 3, 3), bool))[:, np.arange(H)[:, None] * h // H, np.arange(W)[None] * w // W]
    depth = np.asarray(clip.depth, np.float32)
    return np.where(grown | ~np.isfinite(depth) | (depth > FAR), 0, depth)


def world_points(clip, depth, t):
    v, u = np.nonzero(depth[t] > 0)
    cam = in_camera(np.stack([u + 0.5, v + 0.5], 1), depth[t][v, u], clip.intrinsics)
    to_world = np.linalg.inv(clip.world_to_cam[t])
    return cam @ to_world[:3, :3].T + to_world[:3, 3]


def planes(points):
    left = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points)).voxel_down_sample(NEAR)
    total, found = len(left.points), []
    for _ in range(PLANES):
        if len(left.points) < SMALLEST * total:
            break
        plane, inliers = left.segment_plane(NEAR, 3, 1000)
        if len(inliers) < SMALLEST * total:
            break
        found.append((np.asarray(plane[:3]), plane[3], np.asarray(left.select_by_index(inliers).points)))
        left = left.select_by_index(inliers, invert=True)
    return found


def facing(n, d, camera):
    return (n, d) if n @ camera + d > 0 else (-n, -d)


def slabs(found, camera, total):
    boxes = []
    for n, d, on in found:
        n, d = facing(n, d, camera)
        cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(on)).voxel_down_sample(GAP / 3)
        on = np.asarray(cloud.points)
        labels = np.asarray(cloud.cluster_dbscan(GAP, 3))
        for k in range(labels.max() + 1):
            piece = on[labels == k]
            if len(piece) * (GAP / 3 / NEAR) ** 2 < SMALLEST * total / 4:
                continue
            flat = piece - np.outer(piece @ n + d, n)
            centre = flat.mean(0)
            spread = np.linalg.svd(flat - centre, full_matrices=False)[2]
            a = spread[0] - (spread[0] @ n) * n
            a /= np.linalg.norm(a)
            axes = np.stack([a, np.cross(n, a), n], 1)
            local = (flat - centre) @ axes
            low, high = local.min(0), local.max(0)
            middle = centre + axes @ ((low + high) / 2 * [1, 1, 0]) - n * THICK / 2
            boxes.append((middle, axes, np.array([high[0] - low[0], high[1] - low[1], THICK])))
    return boxes


def on_slab(points, boxes, near=NEAR):
    flat = np.zeros(len(points), bool)
    for middle, axes, size in boxes:
        local = (points - middle) @ axes
        flat |= (np.abs(local[:, :2]) <= size[:2] / 2).all(1) & (np.abs(local[:, 2] - THICK / 2) < near)
    return flat


def rest_mesh(clip, depth, boxes):
    H, W = depth.shape[1:]
    K = clip.intrinsics.copy()
    K[:2, 2] -= 0.5
    K = o3d.core.Tensor(K, o3d.core.float64)
    grid = o3d.t.geometry.VoxelBlockGrid(("tsdf", "weight", "color"), (o3d.core.float32,) * 3, ((1,), (1,), (3,)), voxel_size=VOXEL, block_resolution=8, block_count=50000)
    rgb = np.asarray(clip.frames)
    for t in range(len(depth)):
        colour = np.ascontiguousarray(rgb[t][np.arange(H)[:, None] * rgb.shape[1] // H, np.arange(W)[None] * rgb.shape[2] // W]).astype(np.float32) / 255
        image, painted = o3d.t.geometry.Image(o3d.core.Tensor(np.ascontiguousarray(depth[t]))), o3d.t.geometry.Image(o3d.core.Tensor(colour))
        to_camera = o3d.core.Tensor(clip.world_to_cam[t], o3d.core.float64)
        blocks = grid.compute_unique_block_coordinates(image, K, to_camera, 1.0, FAR)
        grid.integrate(blocks, image, painted, K, K, to_camera, 1.0, FAR)
    mesh = grid.extract_triangle_mesh(weight_threshold=1.0).to_legacy()
    vertices, faces = np.asarray(mesh.vertices), np.asarray(mesh.triangles)
    flat = on_slab(vertices, boxes, VOXEL)
    faces = faces[~flat[faces].all(1)]
    return vertices, faces, (np.asarray(mesh.vertex_colors) * 255).clip(0, 255).astype(np.uint8)


def static_scene(clip, owned):
    depth = static_depth(clip, owned)
    points = np.concatenate([world_points(clip, depth, t) for t in range(len(depth))])
    camera = np.linalg.inv(clip.world_to_cam[0])[:3, 3]
    found = planes(points)
    boxes = slabs(found, camera, len(points))
    vertices, faces, colours = rest_mesh(clip, depth, boxes)
    return {"box_middle": np.array([b[0] for b in boxes]).reshape(-1, 3), "box_axes": np.array([b[1] for b in boxes]).reshape(-1, 3, 3), "box_size": np.array([b[2] for b in boxes]).reshape(-1, 3),
            "rest_vertices": vertices, "rest_faces": faces, "rest_colours": colours}


def ground(clip):
    camera = np.linalg.inv(clip.world_to_cam[0])[:3, 3]
    depth = np.where(np.isfinite(clip.depth) & (clip.depth < FAR), clip.depth, 0)
    found = planes(np.concatenate([world_points(clip, depth, t) for t in (0, len(depth) // 2, len(depth) - 1)]))
    n, d, _ = max(found, key=lambda plane: len(plane[2]))
    up, d = facing(n, d, camera)
    return up, -d
