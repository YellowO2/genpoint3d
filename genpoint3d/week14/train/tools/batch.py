import torch

from genpoint3d.data.traj_scale import RADIUS
from genpoint3d.evaluate.score import transform
from genpoint3d.week14.train.tools.camera import image_projection, unproject
from genpoint3d.week14.train.tools.select import cell_centres

NEIGHBOURS = 20
RIGID_TOL = 0.02


def to_device(batch: dict, device) -> dict:
    b = {k: v.to(device) for k, v in batch.items()}
    for k in ("context", "id_card", "patch_xyz"):
        b[k] = b[k].float()
    return b


def random_view(T: int, min_context: int, max_gap: int) -> torch.Tensor:
    if not 1 <= min_context < T - 1:
        raise ValueError(f"--min-context {min_context} must be in [1, {T - 2}]: "
                         "frame 0 always keeps its image")
    t = torch.arange(T)
    cut = int(torch.randint(min_context, T + 1, ()))
    length = int(torch.randint(2, min(max(max_gap, 2), T - min_context - 1) + 1, ()))
    start = min_context + int(torch.rand(()) * (T - length - min_context))
    gap = bool(torch.rand(()) < 0.5) and max_gap > 0
    lost = (t >= start) & (t < start + length) if gap else t >= cut
    shapes = torch.tensor([[[1, 0], [0, 0]], [[1, 1], [0, 0]], [[1, 1], [1, 0]], [[1, 1], [1, 1]]], dtype=torch.bool)
    grid = torch.rot90(shapes[int(torch.randint(4, ()))], int(torch.randint(4, ())))
    return ~(lost[:, None, None] & grid)


def whole_frames(view: torch.Tensor) -> torch.Tensor:
    return view.flatten(-2).all(-1)


def visual_mask(b: dict, cutoff: torch.Tensor | None) -> torch.Tensor:
    B, T = b["traj"].shape[:2]
    device = b["traj"].device
    if cutoff is None:
        return torch.ones(B, T, 2, 2, dtype=torch.bool, device=device)
    if not (cutoff >= 1).all():
        raise ValueError("a cutoff below 1 would hide frame 0, the query frame")
    seen = torch.arange(T, device=device)[None] < cutoff[:, None]
    return seen[:, :, None, None].expand(B, T, 2, 2).clone()


def black_out(frames: torch.Tensor, view: torch.Tensor) -> torch.Tensor:
    H, W = frames.shape[2:4]
    seen = view.repeat_interleave(H // 2, 2).repeat_interleave(W // 2, 3)
    return frames * seen[..., None].to(frames.dtype)


def seen_at(view: torch.Tensor, uv: torch.Tensor) -> torch.Tensor:
    r, c = (uv[..., 1] >= 0.5).long(), (uv[..., 0] >= 0.5).long()
    return view.flatten(2).gather(2, r * 2 + c)


def apd_weight(b: dict, traj: torch.Tensor) -> torch.Tensor:
    q = b["query_t"]
    gt_cam = transform(to_metres(traj, b), b["extrinsics"])
    depth = gt_cam[..., 2].gather(1, q[:, None]).clamp_min(0.1)
    fx, fy = b["intrinsics"][..., 0, 0], b["intrinsics"][..., 1, 1]
    focal = (fx * fy).sqrt().gather(1, q)[:, None]
    w = focal / depth * b["norm_scale"][:, None, None]
    return (w / w.mean().clamp(min=1e-8)).expand_as(traj[..., 0])


def hidden_weight(vis: torch.Tensor, weight: torch.Tensor | None,
                  hidden: float) -> tuple[torch.Tensor, torch.Tensor | None]:
    if not hidden:
        return vis, weight
    w = torch.where(vis, 1.0, hidden)
    return torch.ones_like(vis), w if weight is None else w * weight


def to_metres(pts: torch.Tensor, b: dict) -> torch.Tensor:
    ts = b["norm_traj_scale"][:, None, None, None]
    scale = b["norm_scale"][:, None, None, None]
    scene = pts * ts + b["norm_offset"]
    return scene * scale + b["norm_mean"][:, None, None, :]


def nearest(p: torch.Tensor, k: int, among: torch.Tensor | None = None) -> torch.Tensor:
    N = p.shape[1]
    d = torch.cdist(p, p).masked_fill(torch.eye(N, dtype=torch.bool, device=p.device), float("inf"))
    if among is not None:
        d = d.masked_fill(~among[:, None], float("inf"))
    return d.topk(min(k, N - 1), dim=-1, largest=False).indices


def same_group(b: dict, idx: torch.Tensor | None = None) -> torch.Tensor:
    p = to_metres(b["traj"], b)
    B, T, N, _ = p.shape
    if idx is None:
        idx = torch.arange(N, device=p.device).expand(B, N, N)
        d = torch.cdist(p.flatten(0, 1), p.flatten(0, 1)).view(B, T, N, N)
    else:
        m = idx.shape[-1]
        mate = p.gather(2, idx.reshape(B, 1, N * m, 1).expand(B, T, N * m, 3)).reshape(B, T, N, m, 3)
        d = (mate - p[:, :, :, None]).norm(dim=-1)
    m = idx.shape[-1]
    same = (d - d[:, :1]).abs().amax(dim=1) < RIGID_TOL
    if "segment" in b:
        seg = b["segment"]
        labelled = (seg >= 0).all(-1)
        same = torch.where(labelled[:, None, None], seg[:, :, None] == seg.gather(1, idx.flatten(1)).view(B, N, m), same)
    return same


def group_pairs(b: dict, frames: tuple[int, int], k: int = NEIGHBOURS, far: int = 8) -> tuple[torch.Tensor, torch.Tensor]:
    p = to_metres(b["traj"], b)[:, frames[0]]
    B, N, _ = p.shape
    idx = nearest(p, k, b["query_t"] < frames[1])
    if far:
        rand = torch.randint(0, N - 1, (B, N, far), device=p.device)
        idx = torch.cat([idx, rand + (rand >= torch.arange(N, device=p.device)[None, :, None]).long()], -1)
    return idx, same_group(b, idx)


def rigid_pairs(b: dict, k: int = NEIGHBOURS, moved: float = 0.05) -> tuple[torch.Tensor, torch.Tensor]:
    p = to_metres(b["traj"], b)
    idx = nearest(p[:, 0], 2 * k)
    move = (p - p[:, :1]).norm(dim=-1).amax(dim=1) > moved
    ok = same_group(b, idx) & move[:, :, None] & move.gather(1, idx.flatten(1)).view(idx.shape)
    order = (~ok).float().argsort(dim=-1, stable=True)[..., :k]
    return idx.gather(2, order), ok.gather(2, order)


def fine_inputs(model, b: dict, amp: bool = False, grad: bool = False) -> dict:
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
        fmap = model.fine.encode(b["frames"])
    proj = image_projection(b["intrinsics"], b["extrinsics"], b["hw"], b["norm_scale"], b["norm_mean"])
    return {"fine_map": fmap.requires_grad_(grad), "fine_proj": proj,
            "fine_xyz": cell_xyz(b["depth"].float(), proj), "query_t": b["query_t"],
            "gravity": b["gravity"], "down": b["down"], "down_known": b["down_known"]}


def cell_xyz(depth: torch.Tensor, proj: torch.Tensor) -> torch.Tensor:
    B, T, h, w = depth.shape
    uv = cell_centres(h, w, depth.device).reshape(1, 1, -1, 2)
    xyz = unproject(uv.expand(B, T, -1, -1), depth.flatten(2).clamp(max=RADIUS), proj.float())
    return xyz.transpose(2, 3).reshape(B, T, 3, h, w)
