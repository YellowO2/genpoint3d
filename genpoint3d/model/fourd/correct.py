# correct box: render the object at each start, crop the frame around it, a refiner says how much to turn and move (2 rounds), a scorer keeps the best start (FoundationPose's refiner and scorer networks and weights, WAPR's tracking loop)
from functools import cache, lru_cache
from pathlib import Path

import kornia
import numpy as np
import nvdiffrast.torch as dr
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from pytorch3d.transforms import so3_exp_map
from scipy.spatial import ConvexHull
from scipy.spatial.distance import pdist

from learning.models.refine_network import RefineNet
from learning.models.score_network import ScoreNetMultiPair
from genpoint3d.inputs.surface import texture, true_mesh
from genpoint3d.model.fourd.data import COLOURED

GSO = Path.home() / "scratch" / "gso"
WEIGHTS = Path.home() / "foundationpose_src" / "FoundationPose" / "weights"
SIZE = 160
ROUNDS = 2
REFINE_CROP, SCORE_CROP = 1.2, 1.1
MOVE_SCALE = 0.3490658503988659
GL_FROM_CV = torch.diag(torch.tensor([1.0, -1.0, -1.0, 1.0]))


def unit_mesh(asset):
    path = COLOURED / f"{asset}.npz"
    if not path.exists():
        mesh = true_mesh(asset, 1.0, str(GSO))
        corner_uv, image = texture(asset, str(GSO))
        uv = np.zeros((len(mesh.vertices), 2))
        uv[mesh.faces.reshape(-1)] = corner_uv.reshape(-1, 2)
        H, W = image.shape[:2]
        colours = image[((1 - uv[:, 1]) * (H - 1)).astype(int), (uv[:, 0] * (W - 1)).astype(int)]
        vertices = np.asarray(mesh.vertices)
        COLOURED.mkdir(parents=True, exist_ok=True)
        unfinished = COLOURED / f".{asset}.npz"
        np.savez(unfinished, vertices=vertices, faces=mesh.faces, normals=mesh.vertex_normals, colours=colours,
                 diameter=pdist(vertices[ConvexHull(vertices).vertices]).max())
        unfinished.rename(path)
    return dict(np.load(path))


def network(kind, weights):
    net = kind(cfg=OmegaConf.create({"use_BN": True, "rot_rep": "axis_angle"}), c_in=6).cuda().eval()
    saved = torch.load(weights)
    net.load_state_dict(saved.get("model", saved))
    return net


@cache
def networks(refiner_weights=None, scorer_weights=None):
    return (network(RefineNet, refiner_weights or WEIGHTS / "2023-10-28-18-33-37" / "model_best.pth"),
            network(ScoreNetMultiPair, scorer_weights or WEIGHTS / "2024-01-11-20-02-45" / "model_best.pth"), dr.RasterizeCudaContext())


def frame(rgb, depth, K):
    K = torch.tensor(K, dtype=torch.float32, device="cuda")
    depth = torch.tensor(np.nan_to_num(depth, nan=0.0, posinf=0.0, neginf=0.0), dtype=torch.float32, device="cuda")
    H, W = depth.shape
    v, u = torch.meshgrid(torch.arange(H, device="cuda"), torch.arange(W, device="cuda"), indexing="ij")
    xyz = torch.stack([(u - K[0, 2]) * depth / K[0, 0], (v - K[1, 2]) * depth / K[1, 1], depth])
    xyz = torch.where(depth < 0.001, torch.zeros_like(xyz), xyz)[None]
    return torch.tensor(np.asarray(rgb), dtype=torch.float32, device="cuda").permute(2, 0, 1)[None], xyz, K


def steps(out, radius):
    return out["trans"].float() * radius, torch.tanh(out["rot"].float()) * MOVE_SCALE


def stepped(poses, move, turn):
    poses = poses.clone()
    poses[:, :3, 3] += move
    poses[:, :3, :3] = so3_exp_map(turn).transpose(1, 2) @ poses[:, :3, :3]
    return poses


def projection(K, H, W):
    near, far = 0.001, 100.0
    return torch.tensor([[2 * K[0, 0] / W, -2 * K[0, 1] / W, (W - 2 * K[0, 2]) / W, 0],
                         [0, 2 * K[1, 1] / H, (2 * K[1, 2] - H) / H, 0],
                         [0, 0, (-far - near) / (far - near), -2 * far * near / (far - near)],
                         [0, 0, -1, 0]], dtype=torch.float32, device="cuda")


def crop_windows(poses, K, radius):
    offsets = torch.tensor([[0, 0, 0], [radius, 0, 0], [-radius, 0, 0], [0, radius, 0], [0, -radius, 0]], device="cuda")
    points = poses[:, None, :3, 3] + offsets[None]
    uv = points @ K.T
    uv = uv[..., :2] / uv[..., 2:]
    half = (uv - uv[:, :1]).abs().flatten(1).amax(1)
    left, top = (uv[:, 0, 0] - half).round(), (uv[:, 0, 1] - half).round()
    right, bottom = (uv[:, 0, 0] + half).round(), (uv[:, 0, 1] + half).round()
    to_crop = torch.eye(3, device="cuda").repeat(len(poses), 1, 1)
    to_crop[:, 0, 0], to_crop[:, 1, 1] = SIZE / (right - left), SIZE / (bottom - top)
    to_crop[:, 0, 2], to_crop[:, 1, 2] = -left * SIZE / (right - left), -top * SIZE / (bottom - top)
    return to_crop


class Correct:
    def __init__(self, meshes_path, refiner_weights=None, shapes=COLOURED, scorer_weights=None):
        saved = np.load(meshes_path)
        self.shapes = shapes
        self.ages = sorted(int(f.name) for f in shapes.iterdir() if f.is_dir())
        self.assets, self.scales, self.turns = saved["asset"], saved["scale"], saved["turn"]
        self.refiner, self.scorer, self.glctx = networks(refiner_weights, scorer_weights)

    def age(self, frames_seen):
        return max(a for a in self.ages if a <= frames_seen) if self.ages else None

    @lru_cache(maxsize=64)
    def body(self, b, age=None):
        folder = self.shapes / str(age) if age else self.shapes
        unit, scale, turn = np.load(folder / f"{self.assets[b - 1]}.npz"), float(self.scales[b - 1]), self.turns[b - 1]
        vertices = unit["vertices"] * scale @ turn.T
        centre = (vertices.max(0) + vertices.min(0)) / 2
        tensors = {"pos": torch.tensor(vertices - centre, dtype=torch.float32, device="cuda"),
                   "faces": torch.tensor(unit["faces"], dtype=torch.int32, device="cuda"),
                   "normals": torch.tensor(unit["normals"] @ turn.T, dtype=torch.float32, device="cuda"),
                   "colour": torch.tensor(unit["colours"], dtype=torch.float32, device="cuda") / 255}
        return tensors, float(unit["diameter"]) * scale, centre

    def render(self, mesh, poses, K, H, W, to_crop):
        corners = torch.tensor([[0.0, 0.0, 1.0], [SIZE - 1.0, SIZE - 1.0, 1.0]], device="cuda")
        box = (torch.linalg.inv(to_crop)[:, None] @ corners[None, :, :, None])[..., 0]
        box = box[..., :2] / box[..., 2:]
        left, right, top, bottom = box[:, 0, 0], box[:, 1, 0], H - box[:, 0, 1], H - box[:, 1, 1]
        zoom = torch.eye(4, device="cuda").repeat(len(poses), 1, 1)
        zoom[:, 0, 0], zoom[:, 1, 1] = W / (right - left), H / (top - bottom)
        zoom[:, 3, 0], zoom[:, 3, 1] = (W - right - left) / (right - left), (H - top - bottom) / (top - bottom)
        homogeneous = F.pad(mesh["pos"], (0, 1), value=1.0)
        clip = (projection(K.cpu().numpy(), H, W) @ GL_FROM_CV.cuda() @ poses)[:, None] @ homogeneous[None, :, :, None]
        clip = clip[..., 0] @ zoom
        raster, _ = dr.rasterize(self.glctx, clip.contiguous(), mesh["faces"], resolution=[SIZE, SIZE])
        in_cam = (poses[:, None, :3, :3] @ mesh["pos"][None, :, :, None])[..., 0] + poses[:, None, :3, 3]
        normals = F.normalize((poses[:, None, :3, :3] @ mesh["normals"][None, :, :, None])[..., 0], dim=-1)
        xyz, _ = dr.interpolate(in_cam.contiguous(), raster, mesh["faces"])
        colour, _ = dr.interpolate(mesh["colour"][None].contiguous(), raster, mesh["faces"])
        light, _ = dr.interpolate((-normals[..., 2:]).clip(0, 1).contiguous(), raster, mesh["faces"])
        colour = ((colour * 0.8 + light * colour * 0.5).clip(0, 1) * raster[..., 3:].clamp(0, 1)).flip(1)
        return colour.permute(0, 3, 1, 2), xyz.flip(1).permute(0, 3, 1, 2)

    def pairs(self, mesh, poses, rgb, xyz, K, radius, crop, floor):
        H, W = xyz.shape[-2:]
        to_crop = crop_windows(poses, K, radius * crop)
        colourA, xyzA = self.render(mesh, poses, K, H, W, to_crop)
        colourB = kornia.geometry.transform.warp_perspective(rgb.expand(len(poses), -1, -1, -1), to_crop, dsize=(SIZE, SIZE), mode="bilinear", align_corners=False) / 255
        xyzB = kornia.geometry.transform.warp_perspective(xyz.expand(len(poses), -1, -1, -1), to_crop, dsize=(SIZE, SIZE), mode="nearest", align_corners=False)
        sides = []
        for colour, points in ((colourA, xyzA), (colourB, xyzB)):
            empty = points[:, 2:] < floor
            points = (points - poses[:, :3, 3, None, None]) / radius
            points = torch.where(empty | (points.abs() >= 2), torch.zeros_like(points), points)
            sides.append(torch.cat([colour, points], 1))
        return sides

    @torch.inference_mode()
    def __call__(self, b, starts, t, clip, mask, frames_seen):
        mesh, diameter, centre = self.body(b, self.age(frames_seen))
        radius = diameter / 2
        rgb, xyz, K = frame(clip.frames[t], clip.depth[t], clip.intrinsics)
        to_centre = np.eye(4)
        to_centre[:3, 3] = centre
        in_cam = [clip.world_to_cam[t] @ s @ to_centre for s in starts]
        in_cam += self.mask_centred(in_cam[0], xyz[0, 2].cpu().numpy(), mask, clip.intrinsics)
        poses = torch.tensor(np.stack(in_cam), dtype=torch.float32, device="cuda")
        for _ in range(ROUNDS):
            A, B = self.pairs(mesh, poses, rgb, xyz, K, radius, REFINE_CROP, 0.001)
            with torch.autocast("cuda"):
                out = self.refiner(A, B)
            poses = stepped(poses, *steps(out, radius))
        A, B = self.pairs(mesh, poses, rgb, xyz, K, radius, SCORE_CROP, 0.1)
        with torch.autocast("cuda"):
            best = int(self.scorer(A, B, L=len(A))["score_logit"].float().argmax())
        return np.linalg.inv(clip.world_to_cam[t]) @ poses[best].double().cpu().numpy() @ np.linalg.inv(to_centre)

    @staticmethod
    def mask_centred(pose, depth, mask, K):
        H, W = depth.shape
        full = mask[(np.arange(H) * mask.shape[0] // H)[:, None], (np.arange(W) * mask.shape[1] // W)[None]] > 0
        if not (full & (depth >= 0.001)).any():
            return []
        v, u = np.nonzero(full)
        moved = pose.copy()
        moved[:3, 3] = np.linalg.inv(K) @ np.array([(u.min() + u.max()) / 2, (v.min() + v.max()) / 2, 1.0]) * np.median(depth[full & (depth >= 0.001)])
        return [moved]


def made(asset):
    unit_mesh(asset)


def main():
    from multiprocessing import Pool
    from genpoint3d.model.fourd.data import KUBRIC_VAL, MOVI
    assets = sorted({str(a) for folder in (MOVI, KUBRIC_VAL) for f in folder.glob("*.meshes.npz") for a in np.load(f)["asset"]})
    print(len(assets), "assets", flush=True)
    with Pool(30) as pool:
        for n, _ in enumerate(pool.imap_unordered(made, assets), 1):
            if n % 100 == 0:
                print(n, flush=True)


if __name__ == "__main__":
    main()
