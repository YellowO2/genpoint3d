# start box: FoundationPose's register as released (its 252 view hypotheses, refiner and scorer) places the true mesh in a found mask, from the frame's RGB and depth
import logging
from pathlib import Path

import estimater
import numpy as np
import nvdiffrast.torch as dr
import torch
import trimesh
from estimater import FoundationPose, PoseRefinePredictor, ScorePredictor

from genpoint3d.inputs.surface import true_mesh

SHRINK = 10.0
GSO = Path.home() / "scratch" / "gso"


def tabletop_depth_filters():
    for name in ("erode_depth", "bilateral_filter_depth"):
        released = getattr(estimater, name)
        setattr(estimater, name, lambda depth, released=released, **kw: released(depth / SHRINK, **kw) * SHRINK)


class Place:
    def __init__(self, meshes_path):
        logging.getLogger().setLevel(logging.WARNING)
        tabletop_depth_filters()
        saved = np.load(meshes_path)
        self.assets, self.scales, self.turns = saved["asset"], saved["scale"], saved["turn"]
        self.estimator = None
        self.placed = {}

    def mesh(self, body):
        mesh = true_mesh(str(self.assets[body - 1]), float(self.scales[body - 1]), str(GSO))
        return trimesh.Trimesh(mesh.vertices @ self.turns[body - 1].T, mesh.faces, process=False)

    def __call__(self, body, mask, t, clip):
        key = (body, t, mask.tobytes())
        if key not in self.placed:
            self.placed[key] = self.registered(body, mask, t, clip)
        return self.placed[key]

    def registered(self, body, mask, t, clip):
        mesh = self.mesh(body)
        if self.estimator is None:
            self.estimator = FoundationPose(model_pts=mesh.vertices, model_normals=mesh.vertex_normals, mesh=mesh, scorer=ScorePredictor(),
                                            refiner=PoseRefinePredictor(), glctx=dr.RasterizeCudaContext(), debug_dir="/tmp/foundationpose")
        self.estimator.reset_object(model_pts=mesh.vertices, model_normals=mesh.vertex_normals, mesh=mesh)
        H, W = clip.depth.shape[1:]
        full = mask[(np.arange(H) * mask.shape[0] // H)[:, None], (np.arange(W) * mask.shape[1] // W)[None]]
        depth = np.nan_to_num(clip.depth[t], nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        in_cam = self.estimator.register(K=clip.intrinsics, rgb=np.asarray(clip.frames[t]), depth=depth, ob_mask=full, iteration=5)
        torch.set_default_tensor_type(torch.FloatTensor)
        return np.linalg.inv(clip.world_to_cam[t]) @ in_cam
