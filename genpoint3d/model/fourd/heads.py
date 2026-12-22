# version 5 of the design, for the race: Pi4 with separate heads (objects with masks and moves, layers for the backs, depth, camera), the ends of Pi4's two decoders learning with them
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from torch.utils.checkpoint import checkpoint

from genpoint3d.model.fourd.data import MOVI
from genpoint3d.model.fourd.drawn import HIDDEN, degrees, depth_scores, rotation_from_6d
from genpoint3d.model.fourd.objects import BRAIN, DRAWN_FRAMES, FRAMES, GRID, MARKS, QUERIES, SEEN_CELLS, WIDTH, Clips, Pi4Ends, from_sixteen, mask_key, matched, moved, options, outline_losses, outline_scores, overlap, painter, ready, share, sincos, train, turn_scores
from genpoint3d.model.fourd.scene import saved_scenes, surface_of
from genpoint3d.model.fourd.pi4_layers import BEHIND, BLOCKS, CAMERA, LAYERS, SIZE, STEP, part

VOTED = 96
SUREST = 0.1
BACKS_COUNT = 0.25
TRUE_OVER_PI4 = 6.3
PRETRAINED = (*BRAIN, "depth.", "camera.")


class ObjectsHead(nn.Module):
    def __init__(self, layers=4, heads=8):
        super().__init__()
        self.level, self.level_geometry = nn.LayerNorm(1024), nn.LayerNorm(1024)
        self.read, self.read_geometry = nn.Linear(1024, WIDTH), nn.Linear(1024, WIDTH, bias=False)
        nn.init.zeros_(self.read_geometry.weight)
        self.frame = nn.Embedding(FRAMES, WIDTH)
        self.register_buffer("position", torch.cat([sincos(GRID, WIDTH // 2)[:, None].expand(GRID, GRID, -1), sincos(GRID, WIDTH // 2)[None].expand(GRID, GRID, -1)], -1).reshape(GRID * GRID, WIDTH))
        self.queries = nn.Embedding(QUERIES, WIDTH)
        self.decoder = nn.TransformerDecoder(nn.TransformerDecoderLayer(WIDTH, heads, 4 * WIDTH, dropout=0.0, activation="gelu", batch_first=True, norm_first=True), layers)
        self.painter, self.is_object, self.mask_key = painter(), nn.Linear(WIDTH, 1), mask_key()
        self.move = nn.Sequential(nn.Linear(3 * WIDTH, WIDTH), nn.GELU(), nn.Linear(WIDTH, 9))

    def forward(self, motion, geometry):
        motion, geometry = self.level(motion), self.level_geometry(geometry)
        first, added = self.read(motion), self.read_geometry(geometry)
        memory = first + added + self.position + self.frame.weight[:, None]
        with torch.autocast("cuda", torch.bfloat16):
            pixels = self.painter(torch.cat([motion, geometry], -1).reshape(FRAMES, GRID, GRID, 2048).permute(0, 3, 1, 2)).float()
            queries = self.decoder(self.queries.weight[None], memory.flatten(0, 1)[None])[0].float()
        masks = torch.einsum("qc,tchw->qthw", self.mask_key(queries), pixels) / WIDTH ** 0.5
        small = F.adaptive_avg_pool2d(masks, GRID).sigmoid().flatten(2)
        looked = torch.einsum("qtn,tnc->qtc", small, memory) / small.sum(-1, keepdim=True).clamp_min(1e-3)
        move = self.move(torch.cat([queries[:, None].expand(-1, FRAMES, -1), looked, looked - looked[:, :1]], -1))
        return dict(geometry_share=share(added.detach(), first.detach()), is_object=self.is_object(queries)[:, 0], masks=masks, rotations=rotation_from_6d(move[..., :6]), shifts=move[..., 6:])


class Heads(Pi4Ends):
    def __init__(self):
        super().__init__()
        weights = load_file(hf_hub_download("yyfz233/Pi4", "model.safetensors"))
        self.objects = ObjectsHead()
        self.read_motion = nn.Linear(1024, 1024, bias=False)
        nn.init.zeros_(self.read_motion.weight)
        self.camera = CAMERA.CameraHead()
        self.camera.load_state_dict(part(weights, "camera_head."))
        self.depth, self.layers = [BLOCKS.ConvPyramid((512, 256, 128, 64, 32), 3) for _ in range(2)]
        for head in (self.depth, self.layers):
            head.load_state_dict(part(weights, "point_head.points."))
        self.layers.output = nn.Conv2d(32, 3 * BEHIND, 1)
        nn.init.zeros_(self.layers.output.weight); nn.init.zeros_(self.layers.output.bias)

    def forward(self, mid, late):
        return [self.answers(motion, geometry) for motion, geometry in zip(*self.understood(mid, late))]

    def answers(self, motion, geometry):
        positions = BLOCKS.patch_positions(FRAMES, GRID, GRID, geometry.device)
        whole = torch.cat([geometry[:, :5], geometry[:, 5:] + (added := self.read_motion(motion))], 1)
        return self.objects(motion, geometry[:, 5:]) | dict(whole=whole, motion_share=share(added.detach(), geometry[:, 5:].detach()), poses=self.camera(whole, positions))

    def surfaces(self, made, frames):
        by_frame = [BLOCKS.feature_pyramid(one[None, 5:], SIZE, SIZE, 5) for one in made["whole"][frames]]
        log_depth, behind = [torch.cat([checkpoint(lambda *p, head=head: head(p)[0], *one, use_reentrant=False) for one in by_frame]) for head in (self.depth, self.layers)]
        log_depth, behind = log_depth[:, 2], behind.permute(0, 2, 3, 1)
        return log_depth, 1 + STEP * behind[..., :BEHIND].clamp(max=5).exp().cumsum(-1), behind[..., BEHIND:2 * BEHIND], behind[..., 2 * BEHIND:].float().exp().clamp_min(SUREST)


class HeadClips(Clips):
    def __init__(self, names, some, every_scan=False):
        super().__init__(names, every_scan)
        self.some = some

    def __getitem__(self, i):
        tokens, truth = super().__getitem__(i)
        name, layers = self.names[i], np.load(MOVI / f"{self.names[i]}.layers384.npz")
        some = torch.tensor(DRAWN_FRAMES) if self.some is None else torch.randperm(FRAMES)[:self.some].sort().values
        labels = np.load(MOVI / f"{name}.labels384.npy", mmap_mode="r")[some.numpy()]
        return tokens, truth | dict(some=some, full_labels=torch.from_numpy(labels.copy()), unit=torch.from_numpy(np.r_[np.nan, layers["sizes"]][labels]).float(), full_depth=torch.from_numpy(np.load(MOVI / f"{name}.depth384.npy", mmap_mode="r")[some.numpy()].copy()),
                                    crossings=torch.from_numpy(np.stack([layers[f"z{t}"] for t in some.tolist()])).float(), count=torch.from_numpy(np.stack([layers[f"count{t}"] for t in some.tolist()])).long())


def back_errors(ratios, real, spread, truth, taught):
    on = taught & (truth["count"] >= 1) & truth["unit"].isfinite()
    truly = torch.arange(1, LAYERS, device=on.device) < truth["count"][..., None]
    error = (truth["crossings"][..., :1] * ratios - truth["crossings"][..., 1:]).abs() / truth["unit"].nan_to_num(1)[..., None]
    behind, asked = truly & on[..., None], on[..., None].expand_as(truly)
    average = lambda values, chosen: (values * chosen).sum() / chosen.sum().clamp_min(1)
    error = error.nan_to_num(0)
    return average(error, behind), average(10 * error / spread + spread.log(), behind), average(F.binary_cross_entropy_with_logits(real, truly.float(), reduction="none"), asked), average(((real > 0) == truly).float(), asked)


def camera_errors(poses, truth, unit):
    since = torch.linalg.inv(poses) @ poses[0]
    turn = degrees(since[:, :3, :3], truth["camera"][:, :3, :3])
    return (since[:, :3, :3] - truth["camera"][:, :3, :3]).square().sum((-1, -2)).mean(), (since[:, :3, 3] * unit - truth["camera"][:, :3, 3]).norm(dim=-1).mean() / truth["depth"][truth["depth"] > 0].median(), turn.mean()


def errors(model, truth, made):
    truth = {k: v.cuda(non_blocking=True) for k, v in truth.items()}
    some, true_masks = truth["some"], truth["labels"][None] == truth["bodies"][:, None, None, None] + 1
    rows, columns = matched(made["is_object"], made["masks"], true_masks.float())
    if model.outline_alone:
        return outline_losses(made, true_masks, rows, columns) if model.training else outline_scores(made["masks"][rows], true_masks[columns])
    log_depth, *backs = model.surfaces(made, some)
    taught = ~torch.isin(truth["full_labels"], truth["bodies"][truth["held_out"]] + 1)
    valid = truth["full_depth"] > 0
    off = log_depth[valid] - truth["full_depth"][valid].log()
    unit = (-off.median()).exp()
    back, back_unlike, back_real, right = back_errors(*backs, truth, taught)
    camera_turn, camera_move, camera_degrees = camera_errors(made["poses"], truth, unit)
    points, rotations = truth["points"][columns], truth["rotations"][columns]
    move = (moved(points / unit.detach(), made["rotations"][rows], made["shifts"][rows]) * unit.detach() - moved(points, rotations, truth["shifts"][columns])).norm(dim=-1).mean(2) / truth["size"][columns][:, None]
    if not model.training:
        found = torch.where(made["is_object"] > 0)[0]
        cells = true_masks[columns].sum((-1, -2))
        return {"outline IoU": overlap(owners(made["masks"], found)[None, some] == rows[:, None, None, None], true_masks[columns][:, some]), **outline_scores(made["masks"][rows], true_masks[columns]), "move": move.mean(),
                **turn_scores(made["rotations"][rows], rotations, cells), "camera turn deg": camera_degrees, "camera move": camera_move, "objects' geometry share": made["geometry_share"], "other heads' motion share": made["motion_share"], "back": back, "real right": right, "new scans back": back_errors(*backs, truth, ~taught)[0],
                **depth_scores(log_depth[:, 2::4, 2::4].exp().flatten(1), truth, some)}
    cells = true_masks[columns].sum((-1, -2))
    weight = (truth["centres"][columns][..., 2] > 0.5) * torch.where(truth["seen"][columns], 1.0, HIDDEN)
    still = torch.eye(3, device=cells.device).expand_as(rotations)
    counts = ((cells[:, :1] >= SEEN_CELLS) & (cells >= SEEN_CELLS)) * torch.where(degrees(still, rotations) < 10, 0.1, 1.0)
    return outline_losses(made, true_masks, rows, columns) | {"move": (move * weight).sum() / weight.sum(),
            "turn": ((made["rotations"][rows] - rotations).square().sum((-1, -2)) * counts).sum() / counts.sum().clamp_min(1),
            "depth": 10 * (off + unit.log()).abs()[taught[valid]].mean(), "back": BACKS_COUNT * back_unlike, "real": BACKS_COUNT * back_real, "camera turn": 10 * camera_turn, "camera move": 10 * camera_move}


def owners(masks, found):
    if not len(found):
        return torch.full(masks.shape[1:], -1, device=found.device)
    strongest, which = masks[found].max(0)
    return torch.where(strongest > 0, found[which], -1)


@torch.no_grad()
def scene(model, made, truth):
    rays, found = truth["every_ray"], torch.where(made["is_object"] > 0)[0]
    parts = [model.surfaces(made, some) for some in torch.arange(FRAMES, device=rays.device).split(4)]
    log_depth, ratios, real, spread = [torch.cat(part) for part in zip(*parts)]
    depth, owner = log_depth.exp(), torch.stack([owners(F.interpolate(masks[:, None], size=(SIZE, SIZE), mode="bilinear", align_corners=False)[:, 0], found) for masks in made["masks"].unbind(1)])
    camera = torch.linalg.inv(made["poses"]) @ made["poses"][0]
    moves = torch.eye(4, device=rays.device).repeat(len(found), FRAMES, 1, 1)
    moves[..., :3, :3], moves[..., :3, 3] = made["rotations"][found], made["shifts"][found]
    to_camera = camera @ moves
    solid = torch.cat([torch.ones_like(real[..., :1]), (real > 0).float()], -1).cumprod(-1).bool()
    crossings = depth[..., None] * torch.cat([torch.ones_like(ratios[..., :1]), ratios], -1)
    meshes = {way: [voted(owner == q, crossings, solid, 1 / spread[..., 0], F.pad(rays, (0, 1), value=1.0), torch.linalg.inv(to_camera[k]), way) for k, q in enumerate(found)] for way in ("all frames", "best frame")}
    coarse = owners(made["masks"], found)
    return dict(depth=depth[:, 2::4, 2::4], owner=torch.stack([coarse == q for q in found]).float().argmax(0).masked_fill(coarse < 0, -1) if len(found) else coarse, camera=camera, to_camera=to_camera, meshes=meshes)


def voted(mine, crossings, solid, sure, directions, to_start, way):
    if way == "best frame":
        kept = torch.zeros_like(mine); best = mine.sum((1, 2)).argmax(); kept[best] = mine[best]; mine = kept
    if mine.sum() < 16 * SEEN_CELLS:
        return None
    pairs = [(crossings[..., 2 * k], torch.where(solid[..., 2 * k + 1], crossings[..., 2 * k + 1], crossings[..., 2 * k] * 1.01), solid[..., 2 * k]) for k in range(LAYERS // 2)]
    points = []
    for near, far, on in pairs:
        t, v, u = (mine & on).nonzero().unbind(1)
        here = directions[v, u][:, None] * torch.stack([near[t, v, u], far[t, v, u]], 1)[..., None]
        points.append((torch.einsum("nij,nkj->nki", to_start[t, :3, :3], here) + to_start[t, None, :3, 3]).flatten(0, 1))
    low, high = [torch.stack([line.float().kthvalue(max(1, int(len(line) * share))).values for line in torch.cat(points).T]) for share in (0.01, 0.99)]
    side = (high - low).max() * 1.2; corner = (low + high) / 2 - side / 2
    line = (torch.arange(VOTED, device=mine.device) + 0.5) / VOTED
    centres = torch.stack(torch.meshgrid(line, line, line, indexing="ij"), -1).reshape(-1, 3) * side + corner
    votes, covered = torch.zeros(len(centres), device=mine.device), torch.zeros(len(centres), device=mine.device)
    edges = [(line[1:] + line[:-1]) / 2 for line in (directions[0, :, 0], directions[:, 0, 1])]
    edges = [torch.cat([2 * line[:1] - line[1:2], line, 2 * line[-1:] - line[-2:-1]]).contiguous() for line in edges]
    for t in range(FRAMES):
        if mine[t].any():
            to_camera = torch.linalg.inv(to_start[t]); here = centres @ to_camera[:3, :3].T + to_camera[:3, 3]
            u, v = [torch.bucketize((here[:, k] / here[:, 2].clamp_min(1e-6)).contiguous(), line) - 1 for k, line in enumerate(edges)]
            on = (here[:, 2] > 0) & (u >= 0) & (u < SIZE) & (v >= 0) & (v < SIZE)
            v, u = v.clamp(0, SIZE - 1), u.clamp(0, SIZE - 1)
            behind = on & mine[t, v, u]
            counts = behind * sure[t, v, u]
            votes += counts * torch.stack([real[t, v, u] & (near[t, v, u] <= here[:, 2]) & (here[:, 2] <= far[t, v, u]) for near, far, real in pairs]).any(0)
            covered += counts
    return surface_of((votes / covered.clamp_min(1e-6)).reshape(VOTED, VOTED, VOTED).cpu().numpy() - 0.5, corner.cpu().numpy(), float(side))


def main():
    p = options()
    p.add_argument("--frames", type=int, default=4, help="frames a clip whose depth and backs are taught each step")
    args = p.parse_args()
    model = Heads().cuda()
    if args.init:
        lacking = model.objects.load_state_dict(from_sixteen(args.init, model.objects), strict=False)
        assert not lacking.unexpected_keys and all(k.startswith(("read_geometry.", "painter.", "mask_key.", "level")) for k in lacking.missing_keys), lacking
        with torch.no_grad():
            for kept in (model.objects.move[-1].weight, model.objects.move[-1].bias):
                kept[6:] /= TRUE_OVER_PI4
    if args.scenes:
        return saved_scenes(args, model, lambda names: HeadClips(names, None), scene)
    train(args, model, lambda some, learning=False: HeadClips(some, args.frames if learning else None, bool(args.clips)), errors, ready(args), MARKS, PRETRAINED)


if __name__ == "__main__":
    main()
