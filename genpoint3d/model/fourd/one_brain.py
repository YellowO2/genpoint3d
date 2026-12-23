# box: Pi4 as one brain (its geometry decoder and its depth, camera and scale readers learning together with a segmentation reader that gives every pixel its object's name tag)
import argparse
import importlib
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from scipy.optimize import linear_sum_assignment
from torch.utils.checkpoint import checkpoint
from genpoint3d.model.fourd.data import MOVI, copied_from
from genpoint3d.model.fourd.pi4_layers import BLOCKS, GRID, SIZE, STEPS, Pi4Extended, depth_and_camera_errors, part

METRIC = importlib.import_module("pi4_parts.heads.metric")
TAG = 8
LEAST = 50
PULL, PUSH, PULL_ACROSS, PUSH_ACROSS = 0.15, 1.1, 0.3, 1.0
NEAREST = 5
ALIKE = 0.8
MOVED = 0.1
ALIKE_NEIGHBOURS = 0.9
PASS = 0.98
SHARP = 0.1
VAL = [f"f{i:06d}" for i in range(980, 1000)]
TERMS = ("depth", "edges", "turn", "move", "rays", "size", "tags", "map")


class OneBrain(Pi4Extended):
    def __init__(self, learning=STEPS, keep=False):
        super().__init__()
        del self.layers
        self.learning, self.keep = learning, keep
        weights = load_file(hf_hub_download("yyfz233/Pi4", "model.safetensors"))
        self.scale = METRIC.MetricHead()
        self.scale.load_state_dict(part(weights, "metric_head."))
        self.tags = BLOCKS.ConvPyramid((512, 256, 128, 64, 32), 3)
        self.tags.load_state_dict(part(weights, "point_head.points."))
        self.tags.output = nn.Conv2d(32, TAG, 1)

    def maps(self, notes):
        pyramid = BLOCKS.feature_pyramid(notes[None], SIZE, SIZE, 5)
        made = self.depth(pyramid)[0][0]
        return made[:2], made[2], F.normalize(self.tags(pyramid)[0][0], dim=0)

    def forward(self, start, ts):
        positions = BLOCKS.patch_positions(len(start), GRID, GRID, start.device)
        notes = self.geometry(start, positions, self.learning)
        rays, depths, tags = zip(*[self.maps(notes[t, 5:]) if self.keep else checkpoint(self.maps, notes[t, 5:], use_reentrant=False) for t in ts])
        return torch.stack(rays), torch.stack(depths), torch.stack(tags), self.camera(notes, positions), self.scale(notes[:, 5:], positions[:, 5:], 1)[0]


def true_rays(K, hw):
    y, x = np.meshgrid(*[copied_from(SIZE, full) for full in hw], indexing="ij")
    spread = lambda v: v[:, None, None]
    return np.stack([(x - spread(K[:, 0, 2])) / spread(K[:, 0, 0]), (y - spread(K[:, 1, 2])) / spread(K[:, 1, 1])], 1).astype(np.float32)


def clip(name, given, ts):
    read = lambda kind: np.load(MOVI / f"{name}.{kind}384.npy", mmap_mode="r")
    camera = np.load(MOVI / f"{name}.camera.npz")
    return {"start": read("pi4enc")[given], "depth": read("depth")[ts].astype(np.float32), "labels": read("labels")[ts].astype(np.int64),
            "rays": true_rays(camera["intrinsics"][ts], camera["hw"]), "world_to_camera": camera["extrinsics"][given].astype(np.float32)}


def on_gpu(b):
    return {k: torch.from_numpy(np.ascontiguousarray(v)).cuda() for k, v in b.items()}


def middles(tags, labels):
    bodies, places, counts = labels.flatten().unique(return_inverse=True, return_counts=True)
    summed = torch.zeros(len(bodies), TAG, device=tags.device).index_add(0, places, tags.flatten(1).T)
    means = F.normalize(summed, dim=1)
    spread = (tags.flatten(1).T - means[places]).square().sum(1).add(1e-8).sqrt()
    pulled = torch.zeros(len(bodies), device=tags.device).index_add(0, places, (spread - PULL).relu()) / counts
    enough = counts >= LEAST
    return means[enough], bodies[enough], pulled[enough].mean()


def tag_loss(tags, labels):
    means, bodies, pulled = zip(*[middles(*one) for one in zip(tags, labels)])
    pushed = []
    for mine in means:
        if len(mine) > 1:
            apart = torch.cdist(mine, mine) + 9 * torch.eye(len(mine), device=mine.device)
            pushed.append((PUSH - apart.topk(min(NEAREST, len(mine) - 1), largest=False).values).relu().mean())
    frames = torch.cat([torch.full_like(b, t) for t, b in enumerate(bodies)])
    means, bodies = torch.cat(means), torch.cat(bodies)
    apart, across, same = torch.cdist(means, means), frames[:, None] != frames, bodies[:, None] == bodies
    return torch.stack(pulled).mean() + torch.stack(pushed).mean() + 2 * (apart[across & same] - PULL_ACROSS).relu().mean() + (PUSH_ACROSS - apart[across & ~same]).relu().mean()


def map_loss(tags, labels):
    bodies, places = labels.flatten().unique(return_inverse=True)
    each = tags.transpose(0, 1).flatten(1).T
    means = F.normalize(torch.zeros(len(bodies), TAG, device=tags.device).index_add(0, places, each), dim=1)
    logits = each @ means.T / SHARP
    made, true = logits.softmax(1), F.one_hot(places, len(bodies)).float()
    return F.cross_entropy(logits, places) + (1 - (2 * (made * true).sum(0) + 1) / (made.sum(0) + true.sum(0) + 1)).mean()


def edge_loss(log_depth, true):
    valid = true > 0
    off = log_depth - torch.where(valid, true, 1).log()
    return sum((off.diff(dim=side)[valid.narrow(side, 1, SIZE - 1) & valid.narrow(side, 0, SIZE - 1)]).abs().mean() for side in (1, 2))


def losses(model, b, ts):
    rays, log_depth, tags, poses, scale = model(b["start"], ts)
    depth, turn, move = depth_and_camera_errors(log_depth, poses, b)
    valid = b["depth"] > 0
    size = (scale.log() + (log_depth[valid] - b["depth"][valid].log()).median().detach()).abs()
    return torch.stack([depth, edge_loss(log_depth, b["depth"]), turn, move, (rays - b["rays"]).abs().mean(), 0.1 * size, tag_loss(tags, b["labels"]), map_loss(tags, b["labels"])])


def calm(tags):
    down, across = [(tags * tags.roll(-1, side)).sum(1) > ALIKE_NEIGHBOURS for side in (2, 3)]
    return down & across & down.roll(1, 1) & across.roll(1, 2)


def gathered(tags):
    each = tags.transpose(0, 1).flatten(1).T
    left, found, dice = each[calm(tags).flatten()], [], torch.Generator(tags.device).manual_seed(0)
    while len(left) >= LEAST:
        seeds = left[torch.randperm(len(left), generator=dice, device=tags.device)[:128]]
        middle = seeds[(seeds @ left.T > ALIKE).sum(1).argmax()]
        for _ in range(3):
            middle = F.normalize(left[left @ middle > ALIKE].mean(0), dim=0)
        mine = left @ middle > ALIKE
        if mine.sum() < LEAST:
            break
        found.append(middle); left = left[~mine]
    return (each @ torch.stack(found).T).argmax(1).reshape(len(tags), SIZE, SIZE) if found else torch.zeros(len(tags), SIZE, SIZE, dtype=torch.long, device=tags.device)


def overlap(names, labels):
    all_bodies, seen = labels.unique(return_counts=True); wanted = (all_bodies > 0) & (seen >= LEAST)
    made, true = names.unique(return_inverse=True)[1], torch.searchsorted(all_bodies, labels)
    shared = torch.bincount(made * len(all_bodies) + true, minlength=(made.max() + 1) * len(all_bodies)).reshape(-1, len(all_bodies))
    iou = (shared / (shared.sum(1, keepdim=True) + shared.sum(0) - shared))[:, wanted].cpu().numpy()
    a, t = linear_sum_assignment(-iou)
    found = np.zeros(int(wanted.sum())); found[t] = iou[a, t]
    return all_bodies[wanted].cpu().numpy(), found


def borders(depth):
    far, near = [F.max_pool2d(side * depth[:, None], 3, 1, 1)[:, 0] * side for side in (1, -1)]
    return far - near > 0.1 * near


@torch.no_grad()
def measured(model, names, given=np.arange(24), some=np.arange(24)):
    model.eval(); scores = []
    for name in names:
        b = on_gpu(clip(name, given, given[some]))
        rays, log_depth, tags, poses, scale = model(b["start"], some)
        depth, turn, move = depth_and_camera_errors(log_depth, poses, b)
        off = log_depth - b["depth"].log(); off = (off - off[b["depth"] > 0].median()).abs()
        things = (b["labels"] > 0) & (b["depth"] > 0)
        bodies, iou = overlap(gathered(tags).flatten(), b["labels"].flatten())
        places = np.load(MOVI / f"{name}.poses.npy")[bodies - 1, :, :3, 3]
        moving = np.abs(places - places[:, :1]).max((1, 2)) > MOVED
        scores.append([depth.item(), off[things].mean().item(), off[borders(b["depth"])].mean().item(), np.degrees(turn.item()), move.item(), (rays - b["rays"]).abs().mean().item(), abs((scale.log() + (log_depth - b["depth"].log())[b["depth"] > 0].median()).item()), *[iou[one].mean() if one.any() else np.nan for one in (moving, ~moving)], iou.mean()])
    model.train()
    return np.array(scores)


NAMES = ("depth", "on objects", "at object borders", "camera turn deg", "camera move", "rays", "size", "IoU moving", "IoU still", "objects over the clip, IoU")


def shown(tag, scores):
    return f"{tag}: " + ", ".join(f"{n} {v:.4f}" for n, v in zip(NAMES, np.nanmean(scores, 0)))


def train(args):
    if not args.clips:
        reached = np.load(args.overfit)[:, -1].mean()
        assert reached >= PASS, f"the overfit reached {reached:.3f}, not {PASS}: no real training yet"
    torch.manual_seed(args.seed); rng = np.random.default_rng(args.seed)
    model = OneBrain(args.rounds, args.keep).cuda()
    if args.init:
        model.load_state_dict(torch.load(args.init, map_location="cuda"))
    model.requires_grad_(not args.tags_only); model.tags.requires_grad_(True)
    kept = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("tags.")]
    new = list(model.tags.parameters())
    optimiser = torch.optim.AdamW([{"params": [p for p in some if (p.ndim > 1) == wide], "lr": lr, "weight_decay": 0.05 if wide and not args.clips else 0} for some, lr in ((new, args.new_lr), (kept, args.lr)) for wide in (True, False) if some])
    warmup = max(1, args.steps // 20)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimiser, lambda s: min(1, (s + 1) / warmup) * (0.5 * (1 + np.cos(np.pi * s / args.steps)) if args.decay else 1))
    clips = args.clips or [n for n in sorted(p.name.split(".")[0] for p in MOVI.glob("*.pi4enc384.npy")) if n not in VAL][:args.count]
    val = args.val or args.clips or VAL
    args.batch = len(clips) if args.clips else args.batch
    args.out.mkdir(parents=True, exist_ok=True)
    print(len(clips), "train clips,", len(val), "val clips", flush=True)
    same = np.linspace(0, 23, args.given).round().astype(int), np.linspace(0, args.given - 1, args.frames).round().astype(int)
    scored = same if args.clips else ()
    order = [n for _ in range(args.steps * args.batch // len(clips) + 1) for n in rng.permutation(clips)]
    done = 0
    if args.resume:
        saved = torch.load(args.resume, map_location="cpu"); done = saved["step"]
        model.load_state_dict(saved["model"]); optimiser.load_state_dict(saved["optimiser"]); schedule.load_state_dict(saved["schedule"])
    print(shown(f"step {done} val", measured(model, val, *scored)), flush=True)
    picks = [same if args.clips else (np.sort(rng.choice(24, args.given, replace=False)), np.sort(rng.choice(args.given, args.frames, replace=False))) for _ in order]
    recent, began = [], time.time()
    with ThreadPoolExecutor(4) as pool:
        for step in range(done + 1, args.steps + 1):
            now = range((step - 1) * args.batch, step * args.batch)
            if step == done + 1:
                coming = [pool.submit(clip, order[i], picks[i][0], picks[i][0][picks[i][1]]) for i in now]
            loaded, coming = coming, [pool.submit(clip, order[j], picks[j][0], picks[j][0][picks[j][1]]) for j in (i + args.batch for i in now) if j < len(order)]
            for i, one in zip(now, loaded):
                terms = losses(model, on_gpu(one.result()), picks[i][1])
                (terms.sum() / args.batch).backward(); recent.append(terms.detach())
            nn.utils.clip_grad_norm_(kept, 1.0) if kept else None; nn.utils.clip_grad_norm_(new, 1.0)
            optimiser.step(); schedule.step(); optimiser.zero_grad()
            if step % args.show == 0:
                print(f"step {step}: " + ", ".join(f"{n} {v:.4f}" for n, v in zip(TERMS, torch.stack(recent).mean(0).tolist())) + f" ({(time.time() - began) / (step - done):.2f} s a step, {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB)", flush=True)
                recent = []
            if step % args.every == 0:
                scores = measured(model, val, *scored)
                np.save(args.out / f"step{step}.npy", scores); print(shown(f"step {step} val", scores), flush=True)
                if not args.clips:
                    print(shown(f"step {step} train", measured(model, clips[::len(clips) // 5][:5])), flush=True)
                torch.save(model.state_dict(), args.out / "saving.pt"); (args.out / "saving.pt").replace(args.out / "one_brain.pt")
                torch.save({"model": model.state_dict(), "optimiser": optimiser.state_dict(), "schedule": schedule.state_dict(), "step": step}, args.out / "saving.pt"); (args.out / "saving.pt").replace(args.out / "resume.pt")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--clips", nargs="+", help="overfit these"); p.add_argument("--overfit", type=Path, help="the scores of the overfit that passed, needed for the real training"); p.add_argument("--val", nargs="+"); p.add_argument("--tags-only", action="store_true", help="only the segmentation reader learns"); p.add_argument("--count", type=int)
    p.add_argument("--steps", type=int, required=True); p.add_argument("--batch", type=int, default=8, help="clips a step; an overfit takes all of its clips"); p.add_argument("--given", type=int, default=12, help="frames of the clip the brain sees in a step"); p.add_argument("--frames", type=int, default=6, help="of those, the frames whose maps are corrected")
    p.add_argument("--lr", type=float, default=1.5e-5); p.add_argument("--new-lr", type=float, default=2e-4); p.add_argument("--decay", action="store_true")
    p.add_argument("--show", type=int, default=25); p.add_argument("--every", type=int, default=250); p.add_argument("--seed", type=int, default=0); p.add_argument("--init", type=Path); p.add_argument("--resume", type=Path, help="continue this run from its resume.pt"); p.add_argument("--keep", action="store_true", help="the depth and segmentation readers run once a step, not twice, for more memory"); p.add_argument("--rounds", type=int, default=STEPS, help="the last rounds of the geometry decoder that learn"); p.add_argument("--out", type=Path, required=True)
    train(p.parse_args())


if __name__ == "__main__":
    main()
