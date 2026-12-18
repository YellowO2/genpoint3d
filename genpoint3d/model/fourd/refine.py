# correct box: FoundationPose's refiner and scorer as released, run from two starts (the last pose, and the last turn moved to the found mask's centre), the scorer keeps the best (WAPR's tracking loop)
import logging
from functools import cache
from pathlib import Path

import estimater
import numpy as np
import nvdiffrast.torch as dr
import torch
import trimesh
from scipy.spatial import ConvexHull
from scipy.spatial.distance import pdist
from estimater import FoundationPose, PoseRefinePredictor, ScorePredictor

from genpoint3d.inputs.surface import texture, true_mesh

SHRINK = 10.0
GSO = Path.home() / "scratch" / "gso"
ITERATIONS = 2


def tabletop_depth_filters():
    for name in ("erode_depth", "bilateral_filter_depth"):
        released = getattr(estimater, name)
        setattr(estimater, name, lambda depth, released=released, **kw: released(depth / SHRINK, **kw) * SHRINK)


def hull_diameter(model_pts, n_sample=None):
    return pdist(model_pts[ConvexHull(model_pts).vertices]).max()


def coloured_mesh(asset, scale, turn):
    mesh = true_mesh(asset, scale, str(GSO))
    corner_uv, image = texture(asset, str(GSO))
    uv = np.zeros((len(mesh.vertices), 2))
    uv[mesh.faces.reshape(-1)] = corner_uv.reshape(-1, 2)
    H, W = image.shape[:2]
    colours = image[((1 - uv[:, 1]) * (H - 1)).astype(int), (uv[:, 0] * (W - 1)).astype(int)]
    return trimesh.Trimesh(mesh.vertices @ turn.T, mesh.faces, process=False, vertex_colors=np.concatenate([colours, np.full((len(colours), 1), 255)], 1).astype(np.uint8))


class Refine:
    def __init__(self, meshes_path):
        logging.getLogger().setLevel(logging.WARNING)
        tabletop_depth_filters()
        estimater.compute_mesh_diameter = hull_diameter
        saved = np.load(meshes_path)
        self.assets, self.scales, self.turns = saved["asset"], saved["scale"], saved["turn"]
        self.refiner, self.scorer, self.glctx = PoseRefinePredictor(), ScorePredictor(), dr.RasterizeCudaContext()

    @cache
    def ready(self, body):
        mesh = coloured_mesh(str(self.assets[body - 1]), float(self.scales[body - 1]), self.turns[body - 1])
        return FoundationPose(model_pts=mesh.vertices, model_normals=mesh.vertex_normals, mesh=mesh, scorer=self.scorer,
                              refiner=self.refiner, glctx=self.glctx, debug_dir="/tmp/foundationpose")

    def __call__(self, body, starts, t, clip, mask):
        est = self.ready(body)
        K = clip.intrinsics
        H, W = clip.depth.shape[1:]
        full = mask[(np.arange(H) * mask.shape[0] // H)[:, None], (np.arange(W) * mask.shape[1] // W)[None]]
        depth = torch.as_tensor(np.nan_to_num(clip.depth[t], nan=0.0, posinf=0.0, neginf=0.0), device="cuda", dtype=torch.float)
        depth = estimater.bilateral_filter_depth(estimater.erode_depth(depth, radius=2, device="cuda"), radius=2, device="cuda")
        centred = np.linalg.inv(est.get_tf_to_centered_mesh().cpu().numpy())
        in_cam = [clip.world_to_cam[t] @ start @ centred for start in starts]
        moved = in_cam[0].copy()
        moved[:3, 3] = est.guess_translation(depth=depth.cpu().numpy(), mask=full, K=K)
        xyz = estimater.depth2xyzmap_batch(depth[None], torch.as_tensor(K, device="cuda", dtype=torch.float)[None], zfar=np.inf)[0]
        rgb = np.asarray(clip.frames[t])
        poses, _ = est.refiner.predict(mesh=est.mesh, mesh_tensors=est.mesh_tensors, rgb=rgb, depth=depth, K=K, ob_in_cams=np.stack([*in_cam, moved]).astype(np.float32),
                                       normal_map=None, xyz_map=xyz, glctx=est.glctx, mesh_diameter=est.diameter, iteration=ITERATIONS, get_vis=False)
        scores, _ = est.scorer.predict(mesh=est.mesh, rgb=rgb, depth=depth, K=K, ob_in_cams=poses.data.cpu().numpy(), normal_map=None,
                                       mesh_tensors=est.mesh_tensors, glctx=est.glctx, mesh_diameter=est.diameter, get_vis=False)
        best = (poses[int(torch.as_tensor(scores).argmax())] @ est.get_tf_to_centered_mesh()).data.cpu().numpy().astype(np.float64)
        torch.set_default_tensor_type(torch.FloatTensor)
        return np.linalg.inv(clip.world_to_cam[t]) @ best
