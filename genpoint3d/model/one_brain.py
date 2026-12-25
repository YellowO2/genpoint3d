# box: Pi4 as one brain (its geometry decoder and its depth, camera and scale readers learning together with a map reader that gives every pixel its object's name tag, and a kind reader that says once per object what it is)
import argparse
import importlib
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from scipy.optimize import linear_sum_assignment
from torch.utils.checkpoint import checkpoint
from genpoint3d.model.data import MOVI, STREET, STREET_MANY, STREET_SMALL, STREET_TRUTH, copied_from
from genpoint3d.model.pi4_layers import BLOCKS, SIZE, STEPS, Pi4Extended, depth_and_camera_errors, part, turn_error

METRIC = importlib.import_module("pi4_parts.heads.metric")
WHICH = 32
MEANING = 1024
SAME_KIND = 3
PATCH = 16
MAP_CHANNELS, PICTURE_CHANNELS = (512, 256, 128, 64, 32), (32, 48, 96, 192)
THIN, LONG = 5, 40
LEAST = 50
PLAIN = 0.3
SPECK = 25
SMALL = 75
PULL, PUSH, PULL_ACROSS, PUSH_ACROSS = 0.15, 1.1, 0.3, 1.0
NEAREST = 5
ALIKE = 0.8
MOVED = 0.1
ALIKE_NEIGHBOURS = 0.9
PASS = 0.98
SHARP = 0.1
VAL = [f"f{i:06d}" for i in range(980, 1000)]
FIRST_STREETS = ["scene_000809", "scene_002052", "scene_001789", "scene_003155", "scene_002133"]
STREETS_UNSEEN = (Path(__file__).parents[1] / "data/splits/street_unseen.txt").read_text().split()
STREET_VAL = STREETS_UNSEEN[:30]
MOVI_FRAMES, STREET_FRAMES, MANY_FRAMES = 24, 20, 6
CROWDED = 500
ROAD, PAINT = 24, [8, 11, 41, 55, 57, 59, 61, 63]
CARS_PEOPLE_POLES = [1, 2, 4, 5, 6, 7, 13, 14, 22, 35, 36, 38, 47, 104]


# box: the picture itself, looked at at four sizes and given back to the map reader at each step of its sharpening, as ViTMatte
class Picture(nn.Module):
    def __init__(self):
        super().__init__()
        step = lambda came, goes, stride: nn.Sequential(nn.Conv2d(came, goes, 3, stride, 1), nn.GroupNorm(8, goes), nn.GELU(), nn.Conv2d(goes, goes, 3, 1, 1), nn.GroupNorm(8, goes), nn.GELU())
        self.steps = nn.ModuleList(step(came, goes, 1 if came == 3 else 2) for came, goes in zip((3, *PICTURE_CHANNELS), PICTURE_CHANNELS))
        self.joins = nn.ModuleList(nn.Conv2d(came, goes, 1) for came, goes in zip(PICTURE_CHANNELS, MAP_CHANNELS[:0:-1]))
        for join in self.joins:
            nn.init.zeros_(join.weight); nn.init.zeros_(join.bias)

    def forward(self, picture):
        seen = []
        for step, join in zip(self.steps, self.joins):
            picture = step(picture); seen.append(join(picture))
        return seen[::-1]


def sharpened(head, pyramid, seen):
    return sharpened_from(head, head.res_blocks[0](head.input_blocks[0](pyramid[0].float())), pyramid, seen)


def sharpened_from(head, made, pyramid, seen):
    for finer, place, mix, where, one in zip(head.resamplers, head.input_blocks[1:], head.res_blocks[1:], pyramid[1:], seen):
        made = mix(finer(made) + place(where.float()) + one)
    return made


class OneBrain(Pi4Extended):
    def __init__(self, learning=STEPS):
        super().__init__()
        self.learning = learning
        weights = load_file(hf_hub_download("yyfz233/Pi4", "model.safetensors"))
        self.scale = METRIC.MetricHead()
        self.scale.load_state_dict(part(weights, "metric_head."))
        self.map = BLOCKS.ConvPyramid(MAP_CHANNELS, 3)
        self.map.load_state_dict(part(weights, "point_head.points."))
        self.map.output = nn.Conv2d(32, WHICH, 1)
        self.sure = nn.Sequential(nn.Conv2d(32, 32, 3, padding=1), nn.GELU(), nn.Conv2d(32, 1, 1))
        self.middle = nn.Sequential(nn.Conv2d(32, 32, 3, padding=1), nn.GELU(), nn.Conv2d(32, 3, 1))
        self.reach = nn.Sequential(nn.GroupNorm(1, 1026), nn.Conv2d(1026, 256, 1), nn.GELU(), nn.Conv2d(256, 2, 1))
        for last in (self.middle[-1], self.reach[-1]):
            nn.init.zeros_(last.weight); nn.init.zeros_(last.bias)
        self.picture = Picture()
        self.kind = nn.Sequential(nn.LayerNorm(1024), nn.Linear(1024, MEANING))

    # box: the map reader: every pixel's name tag, how sure it is of it (how alike the tag is to its thing's own), and how much it is the middle of its thing and where that middle is (Panoptic-DeepLab); the way to the middle is read from the brain's coarse notes, which see the whole picture, and set right at every pixel
    def read(self, pyramid, picture):
        made = sharpened(self.map, pyramid, self.picture(picture))
        middle = self.middle(made)
        far = F.interpolate(self.reach(pyramid[0].float()), size=made.shape[2:], mode="bilinear", align_corners=False)
        return F.normalize(self.map.output(made), dim=1), self.sure(made)[:, 0], torch.cat([middle[:, :1], middle[:, 1:] + far], 1)

    def tags(self, pyramid, picture):
        return self.read(pyramid, picture)[0]

    def maps(self, notes, picture):
        pyramid = BLOCKS.feature_pyramid(notes[None], *picture.shape[1:], 5)
        made = self.depth(pyramid)[0][0]
        return made[:2], made[2], self.tags(pyramid, picture[None])[0]

    def forward(self, start, ts, pictures, keep=False):
        height, width = pictures.shape[2:]
        positions = BLOCKS.patch_positions(len(start), height // PATCH, width // PATCH, start.device)
        notes = self.geometry(start, positions, self.learning)
        rays, depths, tags = zip(*[self.maps(notes[t, 5:], one) if keep else checkpoint(self.maps, notes[t, 5:], one, use_reentrant=False) for t, one in zip(ts, pictures)])
        return torch.stack(rays), torch.stack(depths), notes[ts, 5:], torch.stack(tags), self.camera(notes, positions), self.scale(notes[:, 5:], positions[:, 5:], 1)[0]


# a brain saved before the map reader said how sure it is and where the middles are: everything but those parts
def brain_from(path, device):
    brain = OneBrain()
    told = brain.load_state_dict(torch.load(path, map_location=device), strict=False)
    assert not told.unexpected_keys and all(k.startswith(("sure.", "middle.", "reach.", "confidence.")) for k in told.missing_keys), told
    return brain.to(device)


def true_rays(K, hw, size, first=0):
    y, x = np.meshgrid(*[copied_from(small, full) + first for small, full in zip(size, hw)], indexing="ij")
    spread = lambda v: v[:, None, None]
    return np.stack([(x - spread(K[:, 0, 2])) / spread(K[:, 0, 0]), (y - spread(K[:, 1, 2])) / spread(K[:, 1, 1])], 1).astype(np.float32)


def as_picture(rgb):
    return (rgb.astype(np.float32) / 127.5 - 1).transpose(0, 3, 1, 2)


def movi_clip(name, given, ts):
    read = lambda kind: np.load(MOVI / f"{name}.{kind}384.npy", mmap_mode="r")
    camera = np.load(MOVI / f"{name}.camera.npz")
    return {"start": read("pi4enc")[given], "picture": as_picture(np.load(MOVI / f"{name}.npy", mmap_mode="r")[ts]), "depth": read("depth")[ts].astype(np.float32), "labels": read("labels")[ts].astype(np.int64),
            "rays": true_rays(camera["intrinsics"][ts], camera["hw"], (SIZE, SIZE)), "world_to_camera": camera["extrinsics"][given].astype(np.float32)}


def centred(meanings):
    middle = np.load(STREET / "middle.npz")
    return np.pad((meanings - middle["mean"]) / middle["spread"], ((1, 0), (0, 0)))


# paint on the road (lanes, arrows, crossings, empty parking places) is the road
def unpainted(labels, kinds):
    road = np.flatnonzero(kinds == ROAD)
    return np.where(np.isin(kinds, PAINT), road[0], np.arange(len(kinds)))[labels] if len(road) else labels


def street_clip(name, given, ts):
    read = lambda kind: np.load(STREET / f"{name}.{kind}.npy", mmap_mode="r")
    saved, depth = np.load(STREET / f"{name}.clip.npz"), read("depth")[ts]
    return {"start": read("start")[given], "picture": as_picture(read("rgb")[ts]), "depth": depth, "labels": unpainted(read("labels")[ts].astype(np.int64) + 1, np.r_[0, saved["kinds"]]), "kinds": np.r_[0, saved["kinds"]], "meanings": centred(saved["meanings"]),
            "rays": true_rays(np.repeat(saved["K"][None], len(ts), 0), saved["hw"], depth.shape[1:], saved["hw"][0] // depth.shape[1] // 2), "world_to_camera": saved["world_to_camera"][given].astype(np.float32)}


def street_pictures(name, ts, size):
    with np.load(STREET_SMALL / f"{name}.npz") as small:
        return as_picture(np.stack([cv2.cvtColor(cv2.resize(cv2.imdecode(small[f"rgb{t}"], cv2.IMREAD_COLOR), size[::-1], interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB) for t in ts]))


def many_clip(name, given, ts):
    saved = np.load(STREET_MANY / f"{name}.npz")
    labels = unpainted(saved["labels"][ts].astype(np.int64) + 1, np.r_[0, saved["kinds"]])
    truth = STREET_TRUTH / f"{name}.npz"
    depth = {"depth": np.load(truth)["depth"][ts][:, 1::2, 1::2].astype(np.float32)} if truth.exists() else {}
    return depth | {"start": saved["start"][given], "picture": street_pictures(name, ts, labels.shape[1:]), "labels": labels, "kinds": np.r_[0, saved["kinds"]], "meanings": centred(saved["meanings"]),
            "rays": true_rays(np.repeat(saved["K"][None], len(ts), 0), saved["hw"], labels.shape[1:], saved["hw"][0] // labels.shape[1] // 2), "world_to_camera": saved["world_to_camera"][given].astype(np.float32)}


def source(name):
    return (movi_clip, MOVI_FRAMES) if name.startswith("f") else (street_clip, STREET_FRAMES) if (STREET / f"{name}.start.npy").exists() else (many_clip, MANY_FRAMES)


def clip(name, given, ts):
    return source(name)[0](name, given, ts)


def on_gpu(b):
    return {k: torch.from_numpy(np.ascontiguousarray(v)).cuda() for k, v in b.items()}


def middles(tags, labels):
    bodies, places, counts = labels.flatten().unique(return_inverse=True, return_counts=True)
    summed = torch.zeros(len(bodies), WHICH, device=tags.device).index_add(0, places, tags.flatten(1).T)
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


# one frame's part of the map loss, made again on the way back so that only one frame's table is held at a time
def frame_parts(each, places, means, alike):
    logits = each @ means.T / SHARP
    made = logits.softmax(1)
    shared = torch.zeros(len(means), device=each.device).index_add(0, places, made.gather(1, places[:, None])[:, 0])
    wrong = F.cross_entropy(logits + np.log(SAME_KIND) * alike[places], places, reduction="none")
    return torch.zeros(len(means), device=each.device).index_add(0, places, wrong), shared, made.sum(0)


# every object weighs the same however big it is, and a little of the plain mean over the pixels keeps the big ones whole
def map_loss(tags, labels, kinds):
    bodies, places, counts = labels.flatten().unique(return_inverse=True, return_counts=True)
    each = tags.transpose(0, 1).flatten(1).T
    means = F.normalize(torch.zeros(len(bodies), WHICH, device=tags.device).index_add(0, places, each), dim=1)
    alike = (kinds[bodies][:, None] == kinds[bodies]) & ~torch.eye(len(bodies), dtype=torch.bool, device=tags.device)
    parts = [checkpoint(frame_parts, *one, means, alike, use_reentrant=False) for one in zip(each.chunk(len(tags)), places.chunk(len(tags)))]
    wrong, shared, made = [sum(one) for one in zip(*parts)]
    return (wrong / counts)[counts >= LEAST].mean() + PLAIN * wrong.sum() / len(places) + (1 - (2 * shared + 1) / (made + counts + 1)).mean()


def gathered_notes(notes, names):
    T, height, width = names.shape
    bodies, places = names.unique(return_inverse=True)
    t, y, x = torch.meshgrid(*[torch.arange(n, device=names.device) for n in names.shape], indexing="ij")
    patch = (t * (height // PATCH) + y // PATCH) * (width // PATCH) + x // PATCH
    share = torch.bincount((places * notes.shape[0] * notes.shape[1] + patch).flatten(), minlength=len(bodies) * notes.shape[0] * notes.shape[1]).reshape(len(bodies), -1).float()
    enough = share.sum(1) >= LEAST
    return bodies[enough], (share / share.sum(1, keepdim=True))[enough] @ notes.flatten(0, 1)


def kind_loss(model, notes, labels, meanings):
    bodies, own = gathered_notes(notes, labels)
    said, true = model.kind(own), meanings[bodies]
    return F.mse_loss(said, true) + (1 - F.cosine_similarity(said, true)).mean()


def edge_loss(log_depth, true):
    valid = true > 0
    off = log_depth - torch.where(valid, true, 1).log()
    return sum((off.diff(dim=side)[valid.narrow(side, 1, valid.shape[side] - 1) & valid.narrow(side, 0, valid.shape[side] - 1)]).abs().mean() for side in (1, 2))


# a clip teaches only what it has the truth of: some streets have no depth, MOVi has no kinds
def losses(model, b, ts):
    rays, log_depth, notes, tags, poses, scale = model(b["start"], ts, b["picture"], keep=len(b["start"]) <= MANY_FRAMES and b["labels"].max() < CROWDED)
    terms = {"rays": (rays - b["rays"]).abs().mean(), "tags": tag_loss(tags, b["labels"]), "map": map_loss(tags, b["labels"], b.get("kinds", torch.arange(int(b["labels"].max()) + 1, device=tags.device)))}
    if "depth" in b:
        terms["depth"], terms["turn"], terms["move"] = depth_and_camera_errors(log_depth, poses, b)
        valid = b["depth"] > 0
        terms["edges"] = edge_loss(log_depth, b["depth"])
        terms["size"] = 0.1 * (scale.log() + (log_depth[valid] - b["depth"][valid].log()).median().detach()).abs()
    else:
        terms["turn"] = turn_error(poses, b["world_to_camera"])
    if "kinds" in b:
        terms["kind"] = kind_loss(model, notes, b["labels"], b["meanings"])
    return terms


def alike_neighbours(tags):
    down, across = [(tags * tags.roll(-1, side)).sum(1) > ALIKE_NEIGHBOURS for side in (2, 3)]
    return sum(one.int() for one in (down, across, down.roll(1, 1), across.roll(1, 2))).flatten()


# box: the rule that makes the groups; a pixel the map is unsure of starts no group and makes no group big enough, and joins the most alike group at the end
def gathered(tags, unsure=None):
    each, neighbours, found, dice = tags.transpose(0, 1).flatten(1).T, alike_neighbours(tags), [], torch.Generator(tags.device).manual_seed(0)
    sure = torch.ones_like(neighbours, dtype=torch.bool) if unsure is None else ~unsure.flatten()
    for enough in (4, 2):
        left = each[(neighbours >= enough) & sure]
        for middle in found:
            left = left[left @ middle <= ALIKE]
        while len(left) >= SPECK:
            seeds = left[torch.randperm(len(left), generator=dice, device=tags.device)[:128]]
            middle = seeds[(seeds @ left.T > ALIKE).sum(1).argmax()]
            for _ in range(3):
                middle = F.normalize(left[left @ middle > ALIKE].mean(0), dim=0)
            mine = left @ middle > ALIKE
            if mine.sum() < SPECK:
                break
            found.append(middle); left = left[~mine]
    if not found:
        return torch.zeros(len(tags), *tags.shape[2:], dtype=torch.long, device=tags.device)
    nearest = lambda middles: torch.stack([(some @ middles.T).argmax(1) for some in each.chunk(len(tags))])
    found = torch.stack(found); names = nearest(found)
    big = torch.stack([torch.bincount(one[kept], minlength=len(found)) for one, kept in zip(names, sure.reshape(len(names), -1))]).amax(0) >= SMALL
    return (nearest(found[big]) if big.any() else names).reshape(len(tags), *tags.shape[2:])


def overlap(names, labels):
    all_bodies, seen = labels.unique(return_counts=True); wanted = (all_bodies > 0) & (seen >= LEAST)
    judged = (wanted | (all_bodies == 0))[torch.searchsorted(all_bodies, labels)]
    names, labels = names[judged], labels[judged]
    made, true = names.unique(return_inverse=True)[1], torch.searchsorted(all_bodies, labels)
    shared = torch.bincount(made * len(all_bodies) + true, minlength=(made.max() + 1) * len(all_bodies)).reshape(-1, len(all_bodies))
    iou = (shared / (shared.sum(1, keepdim=True) + shared.sum(0) - shared))[:, wanted].cpu().numpy()
    a, t = linear_sum_assignment(-iou)
    found = np.zeros(int(wanted.sum())); found[t] = iou[a, t]
    return all_bodies[wanted].cpu().numpy(), found


# objects that take 200 pixels or more in a frame, forgiving one pixel along every outline in all of these: found, in two pieces or more, sharing a name with another, keeping one name over the frames
def roughly(names, labels, kinds):
    grown = lambda mask: F.max_pool2d(mask[:, None].float(), 3, 1, 1)[:, 0] > 0
    made, bodies = [one.unique(return_inverse=True)[1] for one in (names, labels)]
    L = int(bodies.max()) + 1
    shared = torch.bincount((made * L + bodies).flatten(), minlength=(int(made.max()) + 1) * L).reshape(-1, L).float()
    biggest = torch.stack([torch.bincount(one.flatten(), minlength=L) for one in bodies]).amax(0)
    biggest[bodies[labels == 0][:1]] = 0
    judged, wanted = [], np.isin(kinds[labels.unique()].cpu().numpy(), CARS_PEOPLE_POLES)
    for body in (biggest >= 200).nonzero()[:, 0].tolist():
        best = shared[:, body].argmax()
        mine, its = bodies == body, made == best
        near_mine, near_its = grown(mine), grown(its)
        right = ((its & near_mine).sum() + (mine & near_its).sum()) / 2
        seen = [made[t][mine[t]].mode().values for t in range(len(mine)) if mine[t].sum() >= 20]
        found = (right / (its.sum() + mine.sum() - right) > 0.5).item()
        split, merged = [(torch.bincount(one) > share * mine.sum()).any().item() for one, share in ((made[mine & ~near_its], 0.15), (bodies[its & ~near_mine], 0.3))]
        judged.append([found if wanted[body] else np.nan, split if wanted[body] else np.nan, merged if wanted[body] else np.nan, found, split, merged, (torch.stack(seen) == torch.stack(seen).mode().values).float().mean() if len(seen) > 1 else 1.0])
    return torch.tensor(judged, dtype=torch.float).nanmean(0).tolist() if judged else [np.nan] * 7


def borders(depth):
    far, near = [F.max_pool2d(side * depth[:, None], 3, 1, 1)[:, 0] * side for side in (1, -1)]
    return far - near > 0.1 * near


# the share of pixels given the right kind, each object found by the model naming its own
def kinds_right(model, notes, names, b):
    found, own_notes = gathered_notes(notes, names)
    near = F.normalize(model.kind(own_notes), dim=1) @ F.normalize(b["meanings"], dim=1).T
    near[:, torch.isin(torch.arange(len(b["meanings"]), device=near.device), b["labels"], invert=True)] = -1
    said = torch.full((int(names.max()) + 1,), -1, device=near.device).scatter(0, found, b["kinds"][near.argmax(1)].to(torch.long))
    known = b["labels"] > 0
    return (said[names] == b["kinds"][b["labels"]])[known].float().mean().item()


def thin_bend(off, depth, labels):
    bends = []
    for o, z, frame in zip(off, depth, labels):
        for body in frame.unique():
            mine = (frame == body) & (z > 0)
            rows = mine.any(1).sum()
            if rows >= THIN * mine.sum(1).max() and rows >= LONG:
                bends.append(o[mine].std().item())
    return np.median(bends) if bends else np.nan


def moves(name, bodies):
    if not name.startswith("f"):
        return np.full(len(bodies), False), np.full(len(bodies), False)
    places = np.load(MOVI / f"{name}.poses.npy")[bodies - 1, :, :3, 3]
    moving = np.abs(places - places[:, :1]).max((1, 2)) > MOVED
    return moving, ~moving


def depth_scores(b, rays, log_depth, poses, scale):
    depth, turn, move = depth_and_camera_errors(log_depth, poses, b)
    signed = log_depth - b["depth"].log(); signed = signed - signed[b["depth"] > 0].median(); off = signed.abs()
    things = (b["labels"] > 0) & (b["depth"] > 0)
    return [depth.item(), off[things].mean().item(), off[borders(b["depth"])].mean().item(), np.degrees(turn.item()), move.item(), (rays - b["rays"]).abs().mean().item(), abs((scale.log() + (log_depth - b["depth"].log())[b["depth"] > 0].median()).item()), thin_bend(signed, b["depth"], b["labels"])]


# some streets have no true depth
@torch.no_grad()
def measured(model, names, moments=None):
    model.eval(); scores = []
    for name in names:
        length = source(name)[1]
        given, some = moments or (np.linspace(0, length - 1, length if name.startswith("f") else MANY_FRAMES).round().astype(int), np.arange(length if name.startswith("f") else MANY_FRAMES))
        b = on_gpu(clip(name, given, given[some]))
        rays, log_depth, notes, tags, poses, scale = model(b["start"], some, b["picture"])
        groups = gathered(tags)
        bodies, iou = overlap(groups.flatten(), b["labels"].flatten())
        scores.append([*(depth_scores(b, rays, log_depth, poses, scale) if "depth" in b else 8 * [np.nan]), *[iou[one].mean() if one.any() else np.nan for one in moves(name, bodies)], kinds_right(model, notes, groups, b) if "kinds" in b else np.nan, iou.mean(), *roughly(groups, b["labels"], b.get("kinds", torch.zeros(int(b["labels"].max()) + 1, device=tags.device)))])
    model.train()
    return np.array(scores)


NAMES = ("depth", "on objects", "at object borders", "camera turn deg", "camera move", "rays", "size", "thin objects bend", "IoU moving", "IoU still", "what it is, right", "objects over the clip, IoU", "cars, people, poles found", "cars, people, poles split", "cars, people, poles merged", "found", "split", "merged", "keeps its name")


def shown(tag, scores):
    return f"{tag}: " + ", ".join(f"{n} {v:.4f}" for n, v in zip(NAMES, [column[np.isfinite(column)].mean() if np.isfinite(column).any() else np.nan for column in scores.T]))


def train(args):
    if not args.clips and not args.streets:
        reached = np.load(args.overfit)[:, NAMES.index("objects over the clip, IoU")].mean()
        assert reached >= PASS, f"the overfit reached {reached:.3f}, not {PASS}: no real training yet"
    torch.manual_seed(args.seed); rng = np.random.default_rng(args.seed)
    model = OneBrain(args.rounds).cuda()
    if args.init:
        told = model.load_state_dict(torch.load(args.init, map_location="cuda"), strict=False)
        assert not told.unexpected_keys and all(k.startswith(("picture.", "sure.", "middle.", "reach.")) for k in told.missing_keys), told
    model.requires_grad_(not args.map_only); [one.requires_grad_(True) for one in (model.map, model.picture, model.kind)]
    kept = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith(("map.", "picture.", "kind."))]
    readers, picture = [*model.map.parameters(), *model.kind.parameters()], [*model.picture.parameters()]
    new = readers + picture
    optimiser = torch.optim.AdamW([{"params": [p for p in some if (p.ndim > 1) == wide], "lr": lr, "weight_decay": 0.05 if wide and not args.clips else 0} for some, lr in ((readers, args.new_lr), (picture, 5 * args.new_lr), (kept, args.lr)) for wide in (True, False) if some])
    warmup = max(1, args.steps // 20)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimiser, lambda s: min(1, (s + 1) / warmup) * (0.5 * (1 + np.cos(np.pi * s / args.steps)) if args.decay else 1))
    streets = FIRST_STREETS + sorted({p.name.split(".")[0] for folder, some in ((STREET, "*.start.npy"), (STREET_MANY, "scene_*.npz")) for p in folder.glob(some)} - {*FIRST_STREETS, *STREETS_UNSEEN})
    movis = [n for n in sorted(p.name.split(".")[0] for p in MOVI.glob("*.pi4enc384.npy")) if n not in VAL][:args.count]
    clips = args.clips or (streets if args.streets else movis)
    val = args.val or args.clips or (STREET_VAL if args.streets else VAL)
    args.batch = len(clips) if args.clips else args.batch
    args.out.mkdir(parents=True, exist_ok=True)
    print(len(clips), "train clips,", len(val), "val clips", flush=True)
    same = np.linspace(0, args.length - 1, args.given).round().astype(int), np.linspace(0, args.given - 1, args.frames).round().astype(int)
    scored = same if args.clips else None
    done = 0
    if args.resume:
        saved = torch.load(args.resume, map_location="cpu"); done = saved["step"]
        model.load_state_dict(saved["model"]); optimiser.load_state_dict(saved["optimiser"]); schedule.load_state_dict(saved["schedule"])
        rng = np.random.default_rng(args.seed + done)
    shuffled = lambda some, count: [n for _ in range(count // len(some) + 1) for n in rng.permutation(some)][:count]
    order = shuffled(clips, args.steps * args.batch)
    if args.movi_every:
        order[::args.movi_every] = shuffled(movis, len(order[::args.movi_every]))
        with_depth = [n for n in streets if (STREET / f"{n}.start.npy").exists() or (STREET_TRUTH / f"{n}.npz").exists()]
        order[1::2 * args.movi_every] = shuffled(with_depth, len(order[1::2 * args.movi_every]))
    taught = streets[5:15] if args.streets else clips[::max(1, len(clips) // 5)][:5]
    if not args.resume:
        print(shown("step 0 val", measured(model, val, scored)), flush=True)
    picks = [same if args.clips else (np.sort(rng.choice(source(n)[1], seen, replace=False)), np.sort(rng.choice(seen, args.frames, replace=False))) for n in order for seen in [min(args.given, source(n)[1])]]
    recent, began = {}, time.time()
    with ThreadPoolExecutor(4) as pool:
        for step in range(done + 1, args.steps + 1):
            now = range((step - 1) * args.batch, step * args.batch)
            if step == done + 1:
                coming = [pool.submit(clip, order[i], picks[i][0], picks[i][0][picks[i][1]]) for i in now]
            loaded, coming = coming, [pool.submit(clip, order[j], picks[j][0], picks[j][0][picks[j][1]]) for j in (i + args.batch for i in now) if j < len(order)]
            for i, one in zip(now, loaded):
                terms = losses(model, on_gpu(one.result()), picks[i][1])
                total = sum(terms.values())
                assert total.isfinite(), f"{order[i]}: {terms}"
                (total / args.batch).backward()
                for n, v in terms.items():
                    recent.setdefault(n, []).append(v.detach())
            nn.utils.clip_grad_norm_(kept, 1.0) if kept else None; nn.utils.clip_grad_norm_(new, 1.0)
            optimiser.step(); schedule.step(); optimiser.zero_grad()
            if step % args.show == 0:
                print(f"step {step}: " + ", ".join(f"{n} {torch.stack(v).mean():.4f}" for n, v in recent.items()) + f" ({(time.time() - began) / (step - done):.2f} s a step, {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB)", flush=True)
                recent = {}
            if step % args.every == 0:
                scores = measured(model, val, scored)
                np.save(args.out / f"step{step}.npy", scores); print(shown(f"step {step} val", scores), flush=True)
                if not args.clips:
                    print(shown(f"step {step} train", measured(model, taught, scored)), flush=True)
                torch.save(model.state_dict(), args.out / "saving.pt"); (args.out / "saving.pt").replace(args.out / "one_brain.pt")
                torch.save({"model": model.state_dict(), "optimiser": optimiser.state_dict(), "schedule": schedule.state_dict(), "step": step}, args.out / "saving.pt"); (args.out / "saving.pt").replace(args.out / "resume.pt")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--clips", nargs="+", help="overfit these"); p.add_argument("--overfit", type=Path, help="the scores of the overfit that passed, needed for the real training"); p.add_argument("--val", nargs="+"); p.add_argument("--streets", action="store_true", help="learn from every prepared street clip, scored on STREET_VAL"); p.add_argument("--movi-every", type=int, help="among the streets, one clip in this many is a MOVi clip, and one in twice as many a street with true depth"); p.add_argument("--map-only", action="store_true", help="only the map reader and the kind reader learn"); p.add_argument("--count", type=int)
    p.add_argument("--steps", type=int, required=True); p.add_argument("--batch", type=int, default=8, help="clips a step; an overfit takes all of its clips"); p.add_argument("--length", type=int, default=24, help="frames in an overfit clip"); p.add_argument("--given", type=int, default=12, help="frames of the clip the brain sees in a step"); p.add_argument("--frames", type=int, default=6, help="of those, the frames whose maps are corrected")
    p.add_argument("--lr", type=float, default=1.5e-5); p.add_argument("--new-lr", type=float, default=2e-4); p.add_argument("--decay", action="store_true")
    p.add_argument("--show", type=int, default=25); p.add_argument("--every", type=int, default=250); p.add_argument("--seed", type=int, default=0); p.add_argument("--init", type=Path); p.add_argument("--resume", type=Path, help="continue this run from its resume.pt"); p.add_argument("--rounds", type=int, default=STEPS, help="the last rounds of the geometry decoder that learn"); p.add_argument("--out", type=Path, required=True)
    train(p.parse_args())


if __name__ == "__main__":
    main()
