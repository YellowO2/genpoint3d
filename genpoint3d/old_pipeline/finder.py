# find box: each frame, object queries read Pi4's motion-decoder features, and each pixel the track head's fine look map, the raw flow from the last frame and where each tracked object should be and what it looked like when last found (its fine look map averaged over its mask then; in training a third of hints land up to 24 cells off, so the look must carry it; a fifth of these hints, and the look with them, also hold a touching neighbour, which the mask must leave out); one mask per tracked object, and one per new object (Mask2Former's panoptic merge: a mask kept only if it keeps half its pixels; trained with its poly learning-rate decay)
import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import binary_dilation
from scipy.optimize import linear_sum_assignment
from torch import nn


OUT = 96
QUERIES = 24
TRACKS = 24
WIDTH = 256
LAYERS = 3
DROPPED = 0.3
SHIFT = 4
OVERLAP = 0.5
JOINED = 0.2
LOOK = 64
FAR = 0.3
REACH = 24
GAP = 3
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class SavedFlows:
    def __init__(self, path):
        self.saved = np.load(path)

    def __getitem__(self, pair):
        v = self.saved[f"{pair[0]}_{pair[1]}"]
        return v[:2].transpose(1, 2, 0).astype(np.float32), v[2].astype(np.float32)


class Finder(nn.Module):
    def __init__(self, channels, grid):
        super().__init__()
        self.grid = grid
        self.project = nn.Linear(channels + 3, WIDTH)
        self.position = nn.Parameter(torch.randn(grid * grid, WIDTH) * 0.02)
        self.image = nn.Sequential(nn.Conv2d(6 + LOOK, 64, 3, padding=1), nn.GELU(), nn.Conv2d(64, WIDTH, 3, padding=1))
        self.pixel = nn.Sequential(nn.Conv2d(WIDTH, WIDTH, 3, padding=1), nn.GELU(), nn.Conv2d(WIDTH, WIDTH, 1))
        self.queries = nn.Parameter(torch.randn(QUERIES, WIDTH) * 0.02)
        self.tracked = nn.Linear(WIDTH, WIDTH)
        self.remember = nn.Linear(LOOK, WIDTH)
        nn.init.zeros_(self.remember.weight)
        nn.init.zeros_(self.remember.bias)
        self.layers = nn.ModuleList(nn.TransformerDecoderLayer(WIDTH, 8, 4 * WIDTH, batch_first=True, norm_first=True) for _ in range(LAYERS))
        self.norm = nn.LayerNorm(WIDTH)
        self.is_object = nn.Linear(WIDTH, 1)
        self.mask = nn.Sequential(nn.Linear(WIDTH, WIDTH), nn.GELU(), nn.Linear(WIDTH, WIDTH))

    def forward(self, features, looks, rgb, flow, expected, memory):
        coarse = F.adaptive_avg_pool2d(flow, self.grid).flatten(2).transpose(1, 2)
        tokens = self.project(torch.cat([features.flatten(1, 2), coarse], -1)) + self.position
        grid = tokens.transpose(1, 2).reshape(len(tokens), WIDTH, self.grid, self.grid)
        pixels = self.pixel(F.interpolate(grid, size=(OUT, OUT), mode="bilinear", align_corners=False) + self.image(torch.cat([rgb, flow, looks], 1)))
        area = expected.sum((2, 3))
        pooled = torch.einsum("bkhw,bchw->bkc", expected, pixels) / area.clamp(min=1)[..., None]
        query = torch.cat([self.queries.expand(len(tokens), -1, -1), self.tracked(pooled) + self.remember(memory)], 1)
        ignored = torch.cat([torch.zeros(len(area), QUERIES, dtype=torch.bool, device=area.device), area == 0], 1)
        out = []
        for layer in self.layers:
            query = layer(query, tokens, tgt_key_padding_mask=ignored)
            q = self.norm(query)
            out.append((self.is_object(q)[..., 0], torch.einsum("bqc,bchw->bqhw", self.mask(q), pixels)))
        return out


def small_rgb(rgb):
    x = torch.from_numpy(np.asarray(rgb)).permute(0, 3, 1, 2).float().div(255)
    return (F.interpolate(x, size=(OUT, OUT), mode="area") - MEAN) / STD


def flow_at(flows, t):
    out = np.zeros((3, OUT, OUT), np.float32)
    if t == 0:
        return out
    flow, seen = flows[(t - 1, t)]
    H, W = seen.shape
    v, u = np.mgrid[0:H, 0:W]
    keep = (seen >= 0.5) & (flow[..., 0] >= 0) & (flow[..., 0] < W) & (flow[..., 1] >= 0) & (flow[..., 1] < H)
    cell = (flow[keep][:, 1] * OUT // H).astype(int) * OUT + (flow[keep][:, 0] * OUT // W).astype(int)
    count = np.bincount(cell, minlength=OUT * OUT)
    for c, moved in enumerate((flow[..., 0] - u, flow[..., 1] - v)):
        out[c] = (np.bincount(cell, moved[keep], OUT * OUT) / np.maximum(count, 1)).reshape(OUT, OUT) / 16
    out[2] = (count > 0).reshape(OUT, OUT)
    return out


def saved_flow(folder, name):
    path = folder / f"{name}.flow{OUT}.npy"
    if not path.exists():
        flows = SavedFlows(folder / f"{name}.flows384all.npz")
        T = len(np.load(folder / f"{name}.labels.npy", mmap_mode="r"))
        np.save(path, np.stack([flow_at(flows, t) for t in range(T)]).astype(np.float16))
    return np.load(path)


def objects_in(labels):
    ids = np.array([k for k in np.unique(labels) if k > 0 and (labels == k).sum() >= 2], int)
    return ids, torch.from_numpy(np.stack([labels == k for k in ids]) if len(ids) else np.zeros((0, OUT, OUT), bool)).float()


def expected_from_truth(labels, t, rng):
    expected = np.zeros((TRACKS, OUT, OUT), np.float32)
    tracked = np.zeros(TRACKS, int)
    partner = np.zeros(TRACKS, int)
    if t == 0:
        return expected, tracked, partner
    source = labels[t - 1] if rng.random() < 0.5 else labels[t]
    ids = [k for k in objects_in(source)[0] if rng.random() > DROPPED][:TRACKS]
    for slot, k in enumerate(ids):
        hint = source == k
        if rng.random() < JOINED:
            near = np.unique(source[binary_dilation(hint, iterations=2) & ~hint])
            near = near[(near > 0) & (near != k)]
            if len(near):
                partner[slot] = rng.choice(near)
                hint = hint | (source == partner[slot])
        reach = REACH if rng.random() < FAR else SHIFT
        expected[slot] = np.roll(hint, tuple(rng.integers(-reach, reach + 1, 2)), (0, 1))
        tracked[slot] = k
    return expected, tracked, partner


def dice(logits, target):
    p = logits.sigmoid().flatten(1)
    t = target.flatten(1)
    return 1 - (2 * p @ t.T + 1) / (p.sum(1)[:, None] + t.sum(1)[None] + 1)


def mask_bce(masks, target):
    return F.binary_cross_entropy_with_logits(masks.flatten(1)[:, None].expand(-1, len(target), -1), target.flatten(1)[None].expand(len(masks), -1, -1), reduction="none").mean(2)


def free_cost(is_object, masks, target, free):
    return 5 * mask_bce(masks[:QUERIES], target[free]) + 5 * dice(masks[:QUERIES], target[free]) - 2 * is_object[:QUERIES].sigmoid()[:, None]


def frame_loss(is_object, masks, ids, target, tracked, cost):
    weight = torch.full_like(is_object, 0.1)
    weight[QUERIES + np.flatnonzero(tracked)] = 1
    queries, objects = [], []
    for slot in np.flatnonzero(tracked):
        hit = np.flatnonzero(ids == tracked[slot])
        if len(hit):
            queries.append(QUERIES + slot)
            objects.append(hit[0])
    free = [k for k in range(len(ids)) if ids[k] not in tracked]
    if free:
        q, k = linear_sum_assignment(cost)
        queries += q.tolist()
        objects += [free[i] for i in k]
    label = torch.zeros_like(is_object)
    if not queries:
        return 2 * F.binary_cross_entropy_with_logits(is_object, label, weight=weight)
    label[queries] = 1
    weight[queries] = 1
    m, t = masks[queries], target[objects]
    return 2 * F.binary_cross_entropy_with_logits(is_object, label, weight=weight) + 5 * mask_bce(m, t).diagonal().mean() + 5 * dice(m, t).diagonal().mean()


def batch_loss(outputs, goal, tracked):
    targets = [masks.cuda() for _, masks in goal]
    frees = [[k for k in range(len(ids)) if ids[k] not in tracked[i]] for i, (ids, _) in enumerate(goal)]
    costs = [free_cost(o[i], m[i], targets[i], frees[i]) if frees[i] else o.new_zeros(QUERIES, 0) for o, m in outputs for i in range(len(goal))]
    flat = torch.cat([c.detach().flatten() for c in costs]).cpu().numpy()
    ends = np.cumsum([0] + [c.numel() for c in costs])
    pairs = [(o, m, i) for o, m in outputs for i in range(len(goal))]
    return sum(frame_loss(o[i], m[i], goal[i][0], targets[i], tracked[i], flat[a:b].reshape(QUERIES, -1)) for (o, m, i), a, b in zip(pairs, ends, ends[1:])) / (len(goal) * LAYERS)


def loaded(folder, names):
    features, looks, rgb, labels, flows = [], [], [], [], []
    for name in names:
        features.append(np.load(folder / f"{name}.pi4motion384.npy", mmap_mode="r"))
        looks.append(np.load(folder / f"{name}.looks{OUT}.npy", mmap_mode="r"))
        rgb.append(small_rgb(np.load(folder / f"{name}.npy", mmap_mode="r")))
        labels.append(np.load(folder / f"{name}.labels.npy"))
        flows.append(torch.from_numpy(saved_flow(folder, name)))
    return features, looks, torch.cat(rgb).cuda().half(), np.concatenate(labels), torch.cat(flows).cuda()


def picked(features, frames):
    return torch.from_numpy(np.stack([features[f // 24][f % 24] for f in frames.tolist()]))


def fine(looks, frames):
    return F.layer_norm(picked(looks, frames).cuda().float().permute(0, 2, 3, 1), (LOOK,)).permute(0, 3, 1, 2)


def grown(model, saved):
    own = model.state_dict()
    for k, v in saved.items():
        if v.shape != own[k].shape:
            v = torch.cat([v, torch.zeros_like(own[k][:, v.shape[1]:])], 1)
        own[k] = v
    model.load_state_dict(own)


def found(model, features, looks, rgb, flow, expected, memory):
    device = next(model.parameters()).device
    expected = expected.to(device)
    with torch.no_grad():
        is_object, masks = model(features.to(device).float(), looks.to(device), rgb.to(device), flow.to(device).float(), expected, memory.to(device))[-1]
    score = is_object.sigmoid()
    prob = masks.sigmoid()
    keep = (score > 0.5) & torch.cat([torch.ones(len(expected), QUERIES, dtype=torch.bool, device=device), expected.sum((2, 3)) > 0], 1)
    top = torch.where(keep[..., None, None], prob * score[..., None, None], torch.zeros_like(prob)).argmax(1, keepdim=True)
    own = (top == torch.arange(prob.shape[1], device=device)[None, :, None, None]) & (prob >= 0.5) & keep[..., None, None]
    whole = (prob >= 0.5).sum((2, 3))
    kept = own & (own.sum((2, 3)) >= OVERLAP * whole).logical_and(whole > 0)[..., None, None]
    return (kept * torch.arange(1, prob.shape[1] + 1, device=device)[None, :, None, None]).amax(1).cpu().numpy()


class Find:
    def __init__(self, model_path, folder, name):
        self.features = np.load(folder / f"{name}.pi4motion384.npy", mmap_mode="r")
        self.looks = np.load(folder / f"{name}.looks{OUT}.npy", mmap_mode="r")
        self.rgb = small_rgb(np.load(folder / f"{name}.npy", mmap_mode="r"))
        self.flow = torch.from_numpy(saved_flow(folder, name))
        self.model = Finder(self.features.shape[-1], self.features.shape[1]).cuda()
        grown(self.model, torch.load(model_path, map_location="cuda"))
        self.model.eval()

    def look_of(self, t, mask):
        return remembered(fine([self.looks], torch.tensor([t])), torch.from_numpy(mask[None, None]).float().cuda())[0, 0]

    def __call__(self, t, expected, memories):
        slots = np.stack(expected)[None].astype(np.float32) if expected else np.zeros((1, 0, OUT, OUT), np.float32)
        memory = torch.stack(memories)[None] if memories else torch.zeros(1, 0, LOOK)
        labels = found(self.model, torch.from_numpy(np.array(self.features[t]))[None], fine([self.looks], torch.tensor([t])), self.rgb[t : t + 1], self.flow[t : t + 1], torch.from_numpy(slots), memory)[0]
        return [labels == QUERIES + 1 + slot for slot in range(len(expected))], [labels == k for k in range(1, QUERIES + 1) if (labels == k).any()]


def found_share(segments, labels):
    rows = []
    for s, l in zip(segments, labels):
        for k in np.unique(l):
            if k == 0:
                continue
            g = l == k
            iou = max((((s == j) & g).sum() / ((s == j) | g).sum() for j in np.unique(s[g]) if j > 0), default=0.0)
            rows.append((g.sum(), iou))
    rows = np.array(rows)
    report = {"all": round(float((rows[:, 1] >= 0.5).mean()), 3), "objects": len(rows)}
    for name, lo, hi in (("over 40 cells", 40, 1e9), ("10 to 40 cells", 10, 40), ("under 10 cells", 0, 10)):
        sel = (rows[:, 0] >= lo) & (rows[:, 0] < hi)
        report[name] = round(float((rows[sel, 1] >= 0.5).mean()), 3) if sel.any() else None
    return report


def remembered(looks, masks):
    return torch.einsum("bkhw,bchw->bkc", masks, looks) / masks.sum((2, 3)).clamp(min=1)[..., None]


def batch_from(features, looks, rgb, flows, labels, frames, rng):
    made = [expected_from_truth(labels[f - f % 24 : f - f % 24 + 24], f % 24, rng) for f in frames.tolist()]
    before = torch.tensor([f - min(int(rng.integers(1, GAP + 1)), f % 24) for f in frames.tolist()])
    masks = torch.from_numpy(np.stack([((labels[b][None] == tracked[:, None, None]) | ((labels[b][None] == partner[:, None, None]) & (partner > 0)[:, None, None])) & (tracked > 0)[:, None, None] for b, (_, tracked, partner) in zip(before.tolist(), made)])).float().cuda()
    return (picked(features, frames).cuda().float(), fine(looks, frames), rgb[frames].float(), flows[frames].float(),
            torch.from_numpy(np.stack([e for e, _, _ in made])).cuda(), remembered(fine(looks, before), masks), [t for _, t, _ in made])


def val_report(model, features, looks, rgb, labels, flows):
    model.eval()
    rng = np.random.default_rng(0)
    every = torch.arange(len(rgb))
    report = {}
    for name, frames in (("frame 0", every[every % 24 == 0]), ("later frames, a third untracked", every[every % 24 > 0])):
        segments = []
        for chunk in frames.split(64):
            f, lk, r, fl, expected, memory, _ = batch_from(features, looks, rgb, flows, labels, chunk, rng)
            segments.append(found(model, f, lk, r, fl, expected, memory))
        report[name] = found_share(np.concatenate(segments), labels[frames.numpy()])
    model.train()
    return report


def train(train_names, val_names, steps, out, init):
    from genpoint3d.model.fourd.data import KUBRIC_VAL, MOVI
    features, looks, rgb, labels, flows = loaded(MOVI, train_names)
    val = loaded(KUBRIC_VAL, val_names)
    model = Finder(features[0].shape[-1], features[0].shape[1]).cuda()
    if init:
        grown(model, torch.load(init))
    optimizer = torch.optim.AdamW(model.parameters(), 1e-4, weight_decay=0.05)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: (1 - step / (steps + 1)) ** 0.9)
    rng = np.random.default_rng(0)
    start = time.time()
    for step in range(steps + 1):
        if step in (20, 200):
            print(step, f"{(time.time() - start) / step:.3f} s a step", flush=True)
        frames = torch.randint(len(rgb), (16,))
        f, lk, r, fl, expected, memory, tracked = batch_from(features, looks, rgb, flows, labels, frames, rng)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            outputs = [(o.float(), m.float()) for o, m in model(f, lk, r, fl, expected, memory)]
        loss = batch_loss(outputs, [objects_in(labels[b]) for b in frames.tolist()], tracked)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
        if step % (steps // 10) == 0:
            print(step, round(float(loss), 4), val_report(model, *val), flush=True)
            torch.save(model.state_dict(), out)


def main():
    from genpoint3d.model.fourd.data import movi_clips
    p = argparse.ArgumentParser()
    p.add_argument("--clips", type=int, default=300)
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--init", type=Path, help="finder weights to start from")
    args = p.parse_args()
    train(movi_clips()[: args.clips], [f"{i:06d}" for i in range(10)], args.steps, args.out, args.init)


if __name__ == "__main__":
    main()
