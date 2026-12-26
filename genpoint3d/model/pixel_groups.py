# box: version 11, the model on the whiteboard: the frozen Pi4 reads the video once; the pixel head gives every pixel a depth, a tag and one confidence; the old rule sorts the tags into groups, each one rigid body with a move in every frame; the losses grade the shapes and the motion, and the pairs loss the tags, by the user's rule
# The user's losses (keep to these)
#
# The user's words, verbatim (26 Dec 2026):
# - "our motion predicts where a center, predicts a position for that rigid object. It's position and rotation, right? So we also then produce a shape of the object itself."
# - "as long as we grade it relative to the center it predicts, then as long as we grade it relative to the object, such that we are predicting the shape of the object itself, then it shouldn't experience this cheating case severely, because the cheating case only helps to cheat if you can't accurately guess the position of the object"
# - "I'm just judging the shape of the object instead of the edges, okay? Like I'm ignoring the edges noise already because I know those can be removed by confidence."
# - "the truth is, as humans, even when you look at one frame, we know that the traffic pole isn't a smeared mass for the parts that can't be seen"
#
# What it means: a depth graded pixel by pixel lets the model cheat when it is unsure how far an object is: it smears the object over the distances it might be at, so some points always land near. A person instead commits to one clean shape at one guessed distance. So the losses are:
# - Shape: in each frame, each object's points measured from its own predicted centre, against the true points of the same pixels measured from their true centre. A clean shape at the wrong distance pays nothing here.
# - Place: the object's centre against the true centre, graded on its own, so a wrong distance pays once.
# - Motion: the object's move and turn, graded by carrying the true points into the other frames.
# - No per-pixel depth loss. Edge pixels are left to the confidence, filtered out afterwards.
import argparse
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from genpoint3d.model.kept_once import lens, nearest_wins
from genpoint3d.model.matches import Matches
from genpoint3d.model.object_reader import SKY, turned
from genpoint3d.model.one_brain import MAP_CHANNELS, STREETS_UNSEEN, PATCH, WHICH, Picture, gathered, sharpened_from
from genpoint3d.model.one_shape import NEAREST, POLE, SLACK, each_piece, moments, moves, street
from genpoint3d.model.pi4_layers import BLOCKS, Pi4Extended

STREETS = ["scene_002052", "scene_003155"]
HELD = 20
FRAMES = 6
LIKENESS = 0.1
MOTION, WIDTH = 1024, 256
CHECKED = 8000
PAIRS = 2048
COUNTS = 200
SHUT = -4.0
OUTLINE = 0.05
SURE_START = 0.0
PAIRS_WEIGHT = 0.2
BIG, FOUND, TORN = 200, 0.5, 0.2
TRAINED_LR = 0.1
FREE_LR = 0.03
POSITION_LR = 1e-3
WARMUP = 100
OUT = Path.home() / "outputs/pixel_groups"


# what the frozen Pi4 says of a street, once: its geometry notes, its motion notes, where its camera is in every frame, seen from the first, and its own depth, which sets the camera's scale
@torch.no_grad()
def seen_once(brain, matches, name):
    path = OUT / "said" / f"{name}.{FRAMES}.pt"
    if not path.exists():
        b = street(name, moments(name, FRAMES))
        T, (height, width) = len(b["start"]), b["picture"].shape[2:]
        positions = BLOCKS.patch_positions(T, height // PATCH, width // PATCH, "cuda")
        notes = brain.geometry(b["start"].float(), positions)
        poses = brain.camera(notes, positions)
        depth = torch.stack([brain.depth(BLOCKS.feature_pyramid(one[None].float(), height, width, 5))[0][0][2] for one in notes[:, 5:]])
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(dict(notes=notes[:, 5:].half().cpu(), motion=matches.notes(b["start"], notes, b["picture"]).half().cpu(), cameras=(torch.linalg.inv(poses[0]) @ poses).cpu(), pi4_depth=depth.cpu()), path)
    return {k: v.cuda() for k, v in torch.load(path).items()}


# a street with its truth, which only the losses and the scores see; the true lens stands in for Pi4's while it overfits, and the scale of Pi4's frozen depth against the truth is set once
def with_truth(brain, matches, name):
    b = street(name, moments(name, FRAMES)) | seen_once(brain, matches, name)
    b["true_labels"], b["true_kinds"], b["true_cameras"], b["true_rays"] = b["labels"], b["kinds"], b["world_to_camera"], b["rays"]
    b["moves"], b["moves_known"], b["moved"] = moves(b)
    valid = b["depth"] > 0
    shift = (b["pi4_depth"][valid] - b["depth"][valid].log()).median()
    b["cameras"] = torch.cat([b["cameras"][:, :3, :3], b["cameras"][:, :3, 3:] * (-shift).exp()], 2)
    b["shift"] = shift
    return b


# box: Pixel head: Pi4's own depth decoder, learning, reads the frozen brain's geometry and motion notes and, at each step of the sharpening, the picture itself; one linear projection each on its last features gives every pixel its depth (Pi4's own), its tag and one confidence for both, as D4RT's heads share its one decoder
class PixelHead(nn.Module):
    def __init__(self, brain):
        super().__init__()
        self.head, self.picture, self.motion = BLOCKS.ConvPyramid(MAP_CHANNELS, 3), Picture(), nn.Linear(MOTION, MOTION)
        self.head.load_state_dict(brain.depth.state_dict())
        self.sure, self.tag = nn.Conv2d(MAP_CHANNELS[-1], 1, 1), nn.Conv2d(MAP_CHANNELS[-1], WHICH, 1)
        for zero in (self.motion.weight, self.motion.bias, self.sure.weight):
            nn.init.zeros_(zero)
        nn.init.constant_(self.sure.bias, SURE_START)

    def forward(self, notes, motion, pictures):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pyramid = BLOCKS.feature_pyramid(notes.float() + self.motion(motion.float()), *pictures.shape[2:], 5)
            made = sharpened_from(self.head, self.head.res_blocks[0](self.head.input_blocks[0](pyramid[0])), pyramid, self.picture(pictures))
        with torch.autocast("cuda", enabled=False):
            made = made.float()
            return self.head.output(made)[:, 2], self.sure(made)[:, 0], F.normalize(self.tag(made), dim=1)


# box: Groups (code): the old rule sorts the pixels by their tags, all of them in training, only the sure ones when the model is used; each group's own tag is the middle of its pixels' tags
@torch.no_grad()
def sorted_by_rule(tags, unsure=None):
    return middles_of(gathered(tags, unsure).unique(return_inverse=True)[1], tags)


@torch.no_grad()
def middles_of(names, tags):
    middles = torch.zeros(int(names.max()) + 1, WHICH, device=tags.device).index_add(0, names.flatten(), tags.permute(0, 2, 3, 1).reshape(-1, WHICH))
    return names, F.normalize(middles, dim=1)


# in training each pixel is partly in every group, the more the more alike their tags, so the motion loss can teach the tags
# box: Group notes (code): Pi4's motion notes averaged over each group's pixels in every patch, one per frame; and where each group's middle is, from all its points
def group_notes(names, points, count, motion):
    def frame(name, point):
        share = F.one_hot(name, count).float()
        patch = F.avg_pool2d(share.permute(2, 0, 1)[None], PATCH)[0].flatten(1)
        return patch, torch.einsum("hwg,hwc->gc", share, point)

    patches, placed = zip(*[frame(name, point) for name, point in zip(names, points)])
    patches, placed = torch.stack(patches), torch.stack(placed, 1)
    seen = patches.sum(-1).T * PATCH * PATCH
    notes = torch.einsum("tgn,tnc->gtc", patches, motion.float()) / patches.sum(-1).T[..., None].clamp_min(1e-6)
    pivots = (placed.sum(1) / seen.sum(1, keepdim=True).clamp_min(1e-6)).detach()
    paths = torch.where(seen[..., None] > 0, placed / seen[..., None].clamp_min(1e-6) - pivots[:, None], 0).detach()
    return notes, seen > 0, paths, pivots


def time_code(frames, width):
    rate = 10000 ** (-torch.arange(0, width, 2) / width)
    angle = torch.arange(frames)[:, None] * rate[None]
    return torch.stack([angle.sin(), angle.cos()], -1).flatten(1)


# each group's visible middle in every frame, a frame where it is not seen taking the nearest frame where it is
def followed(seen, paths):
    frames = torch.arange(seen.shape[1], device=seen.device)
    gap = (frames[:, None] - frames[None]).abs().float()[None].expand(len(seen), -1, -1).masked_fill(~seen[:, None], torch.inf)
    return torch.gather(paths, 1, gap.argmin(-1)[..., None].expand(-1, -1, 3))


# box: Position head: each group's frames look at each other (attention along the clip): its note, where its middle was, and the time; a frame where it is not seen reads the frames where it is; how it turned; whether it moves at all, a gate that lets its visible middle through, shut at the start and either open or shut when the model is used; and how far its middle went beyond that
class PositionHead(nn.Module):
    def __init__(self, gated):
        super().__init__()
        self.gated = gated
        self.read, self.place, self.unseen = nn.Sequential(nn.LayerNorm(MOTION), nn.Linear(MOTION, WIDTH)), nn.Linear(3, WIDTH), nn.Parameter(torch.zeros(WIDTH))
        self.along = nn.TransformerEncoder(nn.TransformerEncoderLayer(WIDTH, 4, 4 * WIDTH, dropout=0.0, activation="gelu", batch_first=True, norm_first=True), 2, enable_nested_tensor=False)
        self.say = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, 9))
        nn.init.zeros_(self.say[-1].weight); nn.init.zeros_(self.say[-1].bias)
        if gated:
            self.gate = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, 1))
            nn.init.constant_(self.gate[-1].bias, SHUT)
        self.register_buffer("time", time_code(FRAMES, WIDTH), persistent=False)

    def forward(self, notes, seen, paths):
        tokens = torch.where(seen[..., None], self.read(notes), self.unseen) + self.place(paths / 10) + self.time[:notes.shape[1]]
        along = self.along(tokens)
        said = self.say(along)
        if not self.gated:
            return turned(said[..., 3:]), said[..., :3], None
        moving = self.gate(along.mean(1))[:, 0]
        opened = torch.sigmoid(moving) if self.training else (moving > 0).float()
        return turned(said[..., 3:]), opened[:, None, None] * followed(seen, paths) + said[..., :3], moving


class PixelGroups(nn.Module):
    def __init__(self, brain, true=(), gated=False):
        super().__init__()
        self.pixels, self.position, self.true = PixelHead(brain), PositionHead(gated), set(true)

    def forward(self, b):
        with torch.set_grad_enabled(self.training and "groups" not in self.true):
            depth, sure, tags = self.pixels(b["notes"], b["motion"], b["picture"])
        valid, shift = b["depth"] > 0, b["shift"]
        cameras = b["cameras"]
        if self.true & {"points", "depth"}:
            depth = torch.where(valid, b["depth"].clamp_min(1e-6).log() + shift, depth)
        if self.true & {"points", "cameras"}:
            cameras = (b["true_cameras"][0] @ torch.linalg.inv(b["true_cameras"]))[:, :3]
        points = torch.einsum("tij,thwj->thwi", cameras[:, :, :3], F.pad(b["true_rays"], (0, 0, 0, 0, 0, 1), value=1.0).permute(0, 2, 3, 1) * (depth - shift).exp()[..., None]) + cameras[:, None, None, :, 3]
        if "tags" in self.true:
            tags = F.normalize(torch.randn(int(b["true_labels"].max()) + 1, tags.shape[1], device=tags.device), dim=1)[b["true_labels"]].permute(0, 3, 1, 2)
        names, middles = middles_of(b["true_labels"], tags) if "groups" in self.true else sorted_by_rule(tags)
        notes, seen, paths, pivots = group_notes(names, points, len(middles), b["motion"])
        turn, went, moving = self.position(notes, seen, paths) if "moves" not in self.true else (turned(self.moves[b["index"]][:len(middles), :, 3:]), self.moves[b["index"]][:len(middles), :, :3], None)
        if "standing" in self.true:
            turn, went, moving = torch.eye(3, device=turn.device).expand_as(turn), torch.zeros_like(went), None
        return dict(moving=moving, depth=depth - shift, sure=sure, tags=tags, points=points, names=names, middles=middles, pivots=pivots, seen=seen, turn=turn, went=went, cameras=cameras)


# each pixel's point carried from its own frame into every frame by the move of each group
def carried(said, points, some):
    frame, row, column = some
    turn, went, pivots = said["turn"], said["went"], said["pivots"]
    own = points[:, None] - pivots[None] - went.permute(1, 0, 2)[frame]
    back = torch.einsum("ngji,ngj->ngi", turn.permute(1, 0, 2, 3)[frame], own)
    return torch.einsum("gtij,ngj->ntgi", turn, back) + (pivots[:, None] + went).permute(1, 0, 2)[None]


# where each of those pixels truly is in every frame, seen from the first camera: still things stay, boxed things go with their box
def truly_carried(b, some):
    frame, row, column = some
    first = b["true_cameras"][0]
    rays = F.pad(b["true_rays"], (0, 0, 0, 0, 0, 1), value=1.0).permute(0, 2, 3, 1)[some] * b["depth"][some][:, None]
    world = torch.einsum("nij,nj->ni", torch.linalg.inv(b["true_cameras"])[frame], F.pad(rays, (0, 1), value=1.0))
    body = b["true_labels"][some]
    gone = torch.einsum("ntjk,nk->ntj", b["moves"][body] @ torch.linalg.inv(b["moves"][body, frame])[:, None], world)
    away = torch.einsum("tij,ntj->nti", b["true_cameras"], gone)[..., :3].norm(dim=-1)
    return torch.einsum("ij,ntj->nti", first, gone)[..., :3], away, b["moves_known"][body]


def true_points(b, some):
    cameras = (b["true_cameras"][0] @ torch.linalg.inv(b["true_cameras"]))[some[0], :3]
    return torch.einsum("nij,nj->ni", cameras[:, :, :3], F.pad(b["true_rays"], (0, 0, 0, 0, 0, 1), value=1.0).permute(0, 2, 3, 1)[some] * b["depth"][some][:, None]) + cameras[:, :, 3]


def checked_pixels(b, even=False):
    there = ((b["depth"] > 0) & (b["true_kinds"][b["true_labels"]] != SKY)).nonzero(as_tuple=True)
    if not even:
        pick = torch.randint(len(there[0]), (CHECKED,), device=b["depth"].device)
        return tuple(one[pick] for one in there)
    names = b["true_labels"][there]
    each = 1 / torch.bincount(names).float()[names]
    moving = b["moved"][names]
    weight = torch.where(moving, each / each[moving].sum(), each / each[~moving].sum())
    return tuple(one[torch.multinomial(weight, CHECKED, replacement=True)] for one in there)


# box: the motion loss: each pixel's true point is carried by its group's move and turn into every frame and checked against where it truly goes, so no depth error is mixed in; it teaches only the position head; pixels picked evenly per true object, half from movers
def motion_off(said, b):
    some = checked_pixels(b, even=True)
    there, away, known = truly_carried(b, some)
    each = ((carried(said, true_points(b, some), some) - there[:, :, None]).norm(dim=-1) / away.clamp_min(NEAREST)[..., None]).log1p()
    off = each[torch.arange(len(each), device=each.device), :, said["names"][some]]
    moving = b["moved"][b["true_labels"][some]][:, None].expand_as(known)[known]
    off = off[known]
    return (off.mean() + each_piece(off, b["true_labels"][some][:, None].expand_as(known)[known], 1)) / 2, off[moving].mean().detach()


def truly_moving(said, b):
    count, valid = len(said["moving"]), b["depth"] > 0
    names = said["names"][valid]
    return torch.zeros(count, device=names.device).index_add(0, names, b["moved"][b["true_labels"][valid]].float()) / torch.bincount(names, minlength=count).clamp_min(1) > 0.5


# box: the gate loss: whether each group moves at all, taught from whether most of its pixels truly move; movers and still groups weigh the same
def gate_off(said, b):
    truly = truly_moving(said, b)
    each = F.binary_cross_entropy_with_logits(said["moving"], truly.float(), reduction="none")
    return torch.stack([each[truly].mean(), each[~truly].mean()]).nanmean()


# box: the pairs loss, the user's rule: a group is never wider than a game object; each pixel's tag is pulled to the tags of pixels on the same thing and pushed from every other thing (supervised contrastive)
def pairs_off(said, b):
    some = tuple(one[:PAIRS] for one in checked_pixels(b, even=True))
    frame, row, column = some
    place = (frame * b["depth"].shape[1] + row) * b["depth"].shape[2] + column
    body = b["true_labels"][some]
    moving, usable = b["moved"][body], b["moves_known"][body, frame]
    fair = usable[:, None] & usable[None] & (place[:, None] != place[None])
    same = fair & (body[:, None] == body[None])
    tags = said["tags"].permute(0, 2, 3, 1)[some]
    alike = (tags @ tags.T / LIKENESS).masked_fill(~fair, -torch.inf).log_softmax(-1)
    off, counted = -alike.masked_fill(~same, 0).sum(1) / same.sum(1).clamp_min(1), same.any(1)
    return torch.stack([off[moving & counted].mean(), off[~moving & counted].mean()]).nanmean()


# box: the drawn-depth loss: every group's pixels, carried by its moves into every other frame and drawn there as a game engine draws, the nearest in front, against that frame's true depth map away from its outlines (where even the truth drawn disagrees); it teaches the depth and the position head together
def drawn_off(said, b):
    off, labels = drawn_wrong(said, b)
    return (off.mean() + each_piece(off, labels, 1)) / 2


def drawn_wrong(said, b):
    turn, went, pivots = said["turn"], said["went"], said["pivots"]
    moves = torch.eye(4, device=turn.device).repeat(*turn.shape[:2], 1, 1)
    moves[..., :3, :3], moves[..., :3, 3] = turn, pivots[:, None] + went - torch.einsum("gtij,gj->gti", turn, pivots)
    cameras = torch.linalg.inv(F.pad(said["cameras"], (0, 0, 0, 1)) + F.pad(torch.ones(1, device=turn.device), (3, 0)).diag()[None])
    back = torch.linalg.inv(moves) @ torch.linalg.inv(cameras)[None]
    there, wrong = (b["depth"] > 0) & (b["true_kinds"][b["true_labels"]] != SKY), []
    far = torch.where(b["depth"] > 0, b["depth"], 1e9).log()[:, None]
    inside = (F.max_pool2d(far, 3, 1, 1) + F.max_pool2d(-far, 3, 1, 1))[:, 0] < OUTLINE
    focal, middle = lens(b["true_rays"])
    for frame in range(len(there)):
        others = there.clone()
        others[frame] = False
        at = others.nonzero(as_tuple=True)
        drawn = nearest_wins(said["depth"][at], at, said["names"][at], moves, cameras, back, b["true_rays"], focal, middle, [frame])[0][0]
        graded = there[frame] & inside[frame] & drawn.isfinite()
        wrong.append(((drawn[graded].clamp_min(1e-3).log() - b["depth"][frame][graded].log()).abs(), b["true_labels"][frame][graded]))
    return tuple(map(torch.cat, zip(*wrong)))


# box: the depth loss: every pixel's depth, with its distance, against the true depth map; with even, every true object the same as all pixels together, as the motion loss picks them
def depth_off(said, b, even):
    valid = b["depth"] > 0
    off = (said["depth"] - b["depth"].clamp_min(1e-6).log()).abs()[valid]
    return (off.mean() + each_piece(off, b["true_labels"][valid], 1)) / 2 if even else off.mean()


# box: the shape and place losses, the user's: in each frame, seen from that frame's camera so only depth answers for them; shape: each group's points in a frame from its own centre against the true points of the same pixels from their centre, as much as each pixel is sure (DUSt3R); place: each group's centre against the true centre of its pixels, paid by each of its pixels, weighted as the shape is; every group over the whole clip weighs the same
def shape_and_place_off(said, b):
    there = (b["depth"] > 0) & (b["true_kinds"][b["true_labels"]] != SKY)
    rays = F.pad(b["true_rays"], (0, 0, 0, 0, 0, 1), value=1.0).permute(0, 2, 3, 1)[there]
    ours, truly = rays * said["depth"][there].exp()[:, None], rays * b["depth"][there][:, None]
    group = said["names"][there]
    piece = there.nonzero(as_tuple=True)[0] * (int(said["names"].max()) + 1) + group
    piece = piece.unique(return_inverse=True)[1]
    size = torch.bincount(piece)
    our_middle, true_middle = [torch.zeros(len(size), 3, device=rays.device).index_add(0, piece, points) / size[:, None] for points in (ours, truly)]
    shape = (((ours - our_middle[piece]) - (truly - true_middle[piece])).norm(dim=-1) / truly.norm(dim=-1).clamp_min(NEAREST)).log1p()
    lifted = F.softplus(said["sure"][there])
    shape = shape * lifted.exp() - SLACK * lifted
    place = ((our_middle - true_middle).norm(dim=-1) / true_middle.norm(dim=-1).clamp_min(NEAREST)).log1p()[piece]
    return each_piece(shape, group, 1), each_piece(place, group, 1)


# how bent things come out: the 10-90% spread of the log depth error inside each pole in each frame, and inside each 16 px tile of the biggest thing (the ground), away from outlines (a 3x3 window) and within 60 m; a straight answer at the wrong distance spreads nothing; and the depth within 5% once the street's own median error is taken out, so a whole street sliding in distance is told apart from a worse shape
def bends(depth, b):
    labels = b["true_labels"]
    inside = (F.max_pool2d(labels[:, None].float(), 3, 1, 1) == -F.max_pool2d(-labels[:, None].float(), 3, 1, 1))[:, 0] & (b["depth"] > 0) & (b["depth"] < 60)
    off = depth - b["depth"].clamp_min(1e-6).log()
    on_poles, poles = (b["true_kinds"][labels] == POLE) & inside, []
    for t, one in torch.unique(torch.stack((on_poles.nonzero()[:, 0], labels[on_poles]), 1), dim=0).tolist():
        mine = inside[t] & (labels[t] == one)
        if mine.sum() >= 20:
            poles.append((off[t][mine].quantile(0.9) - off[t][mine].quantile(0.1)).item())
    ground = labels[b["depth"] > 0].mode().values
    T, height, width = off.shape
    tiles = torch.where(inside & (labels == ground), off, torch.nan)[:, :height // 16 * 16, :width // 16 * 16].reshape(T, height // 16, 16, width // 16, 16).permute(0, 1, 3, 2, 4).reshape(-1, 256)
    tiles = tiles[(~tiles.isnan()).sum(1) >= 100]
    valid = b["depth"] > 0
    slide = off[valid].median()
    return {"pole bends": poles, "floor bends": (tiles.nanquantile(0.9, dim=1) - tiles.nanquantile(0.1, dim=1)).tolist(), "street slide %": 100 * slide.item(), "depth within 5% slide out": ((off[valid] - slide).abs() < 0.05).float().mean().item()}


def pooled(said_of, key):
    every = torch.tensor([one for said in said_of for one in said[key]])
    return f"{100 * every.median().item():.2f} over {len(every)}" if len(every) else "none"


@torch.no_grad()
def scores(model, b):
    said = model(b)
    valid, sure = b["depth"] > 0, said["sure"] > 0
    within = ((said["depth"] - b["depth"].clamp_min(1e-6).log()).abs() < 0.05)[valid]
    seen_things = torch.bincount(b["true_labels"][valid])
    within_each = (torch.zeros_like(seen_things, dtype=torch.float).index_add(0, b["true_labels"][valid], within.float()) / seen_things.clamp_min(1))[seen_things >= COUNTS]
    with torch.random.fork_rng(devices=[valid.device]):
        torch.manual_seed(0)
        some = checked_pixels(b, even=True)
    there, away, known = truly_carried(b, some)
    known = known & (torch.arange(FRAMES, device=valid.device)[None] != some[0][:, None])
    off = (carried(said, said["points"][some], some)[torch.arange(CHECKED, device=valid.device), :, said["names"][some]] - there).norm(dim=-1)
    moving = b["moved"][b["true_labels"][some]][:, None].expand_as(known)
    seen = said["seen"][said["names"][some]]
    names, count = said["names"], len(b["moved"])
    shared = torch.bincount((names * count + b["true_labels"]).flatten(), minlength=(int(names.max()) + 1) * count).reshape(-1, count).float()
    size = torch.bincount(b["true_labels"].flatten(), minlength=count).float()
    best = (shared / (shared.sum(1, keepdim=True) + size[None] - shared).clamp_min(1)).amax(0)
    movers = b["moved"] & (size >= BIG)
    mixed, pixel_moves = (shared.argmax(1)[names] != b["true_labels"])[valid], b["moved"][b["true_labels"]][valid]
    torn = int(((shared[:, movers] / size[movers].clamp_min(1)) >= TORN).sum(0).ge(2).sum())
    labels = b["true_labels"][some][:, None].expand_as(known)
    each = sorted(round(off[known & (labels == one)].median().item(), 2) for one in movers.nonzero()[:, 0] if (known & (labels == one)).any())
    truly = truly_moving(said, b) if said["moving"] is not None else None
    gate = {} if truly is None else {"movers opened": (said["moving"][truly] > 0).float().mean().nan_to_num().item(), "still shut": (said["moving"][~truly] <= 0).float().mean().item(),
            "movers logit": said["moving"][truly].mean().nan_to_num().item(), "still logit": said["moving"][~truly].mean().item()}
    drawn, drawn_labels = drawn_wrong(said, b)
    drawn_moving = b["moved"][drawn_labels]
    flat, gaps = said["tags"].permute(0, 2, 3, 1), []
    for one in movers.nonzero()[:, 0]:
        mine = b["true_labels"] == one
        middle = F.normalize(flat[mine].mean(0), dim=0)
        near = F.max_pool2d(mine.float()[:, None], 31, 1, 15)[:, 0].bool() & ~mine & valid
        gaps.append(((flat[mine] @ middle).mean() - (flat[near] @ middle).mean()).item())
    return gate | bends(said["depth"], b) | {"each mover off m": each, "mover tag gap": round(sum(gaps) / len(gaps), 3), "depth within 5%": within.float().mean().item(), "depth within 5% each": within_each.mean().item(), "sure %": sure.float().mean().item(), "groups": int(names.max()) + 1, "mixed %": mixed.float().mean().item(), "movers mixed %": mixed[pixel_moves].float().mean().nan_to_num().item(), "still mixed %": mixed[~pixel_moves].float().mean().item(),
            "movers found": f"{int((best[movers] >= FOUND).sum())}/{int(movers.sum())}", "movers torn": torn, "drawn still within 5%": (drawn[~drawn_moving] < 0.05).float().mean().item(), "drawn still median": drawn[~drawn_moving].median().item(), "drawn movers median": drawn[drawn_moving].median().nan_to_num().item(),
            "moving off m": off[known & moving].median().item(), "moving seen m": off[known & moving & seen].median().nan_to_num().item(), "moving seen %": (off / away.clamp_min(NEAREST))[known & moving & seen].median().nan_to_num().item(), "still off %": (off / away.clamp_min(NEAREST))[known & ~moving].median().item(), "moving hidden m": off[known & moving & ~seen].median().nan_to_num().item(), "still off m": off[known & ~moving].median().item()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--streets", nargs="+", default=STREETS); p.add_argument("--steps", type=int, default=500); p.add_argument("--every", type=int, default=50)
    p.add_argument("--lr", type=float, default=3e-4); p.add_argument("--out", type=Path, required=True)
    p.add_argument("--true", nargs="*", default=[], choices=["groups", "tags", "points", "depth", "cameras", "moves", "shapes", "standing"])
    p.add_argument("--init", type=Path)
    p.add_argument("--parts", nargs="+", default=[""])
    p.add_argument("--optimiser", type=Path)
    p.add_argument("--many", type=int, default=0)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--gate", action="store_true")
    p.add_argument("--even-depth", action="store_true")
    p.add_argument("--losses", nargs="+", default=["shape", "motion", "pairs"], choices=["shape", "motion", "pairs", "depth", "drawn"])
    args = p.parse_args()
    torch.manual_seed(0)
    args.out.mkdir(parents=True, exist_ok=True)
    brain = Pi4Extended().cuda().eval()
    matches = Matches().cuda().eval()
    clips = [with_truth(brain, matches, name) for name in args.streets]
    if args.many:
        assert "moves" not in args.true
        cached = sorted(path.name.split(".")[0] for path in (OUT / "said").glob(f"*.{FRAMES}.pt") if path.name.split(".")[0] not in args.streets)
        held, learned = [name for name in STREETS_UNSEEN if name in cached], args.streets + [name for name in cached if name not in STREETS_UNSEEN][:args.many]
        (args.out / "held.txt").write_text("\n".join(held))
    model = PixelGroups(brain, args.true, args.gate).cuda()
    if args.init:
        saved, shapes = {k: v for k, v in torch.load(args.init).items() if k.startswith(tuple(args.parts))}, {k: v.shape for k, v in model.state_dict().items()}
        changed = [k for k, v in saved.items() if k in shapes and shapes[k] != v.shape]
        assert all(k.startswith("position.") for k in changed), changed
        print("position head left new, changed shape:", changed)
        model.load_state_dict({k: v for k, v in saved.items() if k not in shapes or shapes[k] == v.shape}, strict=False)
    for index, b in enumerate(clips):
        b["index"] = str(index)
    model.moves = nn.ParameterDict({b["index"]: torch.zeros(int(b["true_labels"].max()) + 1, FRAMES, 9, device="cuda") for b in clips})
    del brain, matches
    torch.cuda.empty_cache()
    gentle = ("pixels.head.", "pixels.motion.")
    learning = [(name, p) for name, p in model.named_parameters() if ("groups" not in args.true or name.startswith("position.")) and not name.startswith("moves.")]
    trained = [p for name, p in learning if name.startswith(gentle)]
    position = [p for name, p in learning if name.startswith("position.")]
    new = [p for name, p in learning if not name.startswith(gentle + ("position.",))]
    optimiser = torch.optim.AdamW([{"params": trained, "lr": args.lr * TRAINED_LR}, {"params": new, "lr": args.lr}, {"params": position, "lr": POSITION_LR}, {"params": list(model.moves.parameters()), "lr": FREE_LR}])
    warming = torch.optim.lr_scheduler.LambdaLR(optimiser, lambda step: min(1.0, (step + 1) / WARMUP))
    if args.optimiser:
        optimiser.load_state_dict(torch.load(args.optimiser))
    if args.many:
        order, reader = torch.randperm(len(learned)).tolist(), ThreadPoolExecutor(4)
        ahead = deque(reader.submit(with_truth, None, None, learned[order[seen % len(learned)]]) for seen in range(args.batch))
    started = time.time()
    for step in range(args.steps + 1):
        if step % args.every == 0:
            model.eval()
            for name, b in zip(args.streets, clips):
                print(f"step {step} {name}:", {k: round(v, 4) if isinstance(v, float) else v for k, v in scores(model, b).items() if k not in ("pole bends", "floor bends")}, flush=True)
            if args.many:
                for word, names in (("unseen", held), ("learned", learned[len(args.streets):][:HELD])):
                    said_of = [scores(model, with_truth(None, None, name)) for name in names]
                    print(f"step {step} {len(names)} {word} streets:", {k: round(float(torch.tensor([float(one[k]) for one in said_of]).nanmean()), 4) for k in ("movers opened", "still shut", "movers logit", "still logit")[:4 * args.gate] + ("depth within 5%", "depth within 5% each", "drawn still within 5%", "drawn movers median", "moving off m", "moving seen m", "moving seen %", "moving hidden m", "still off m", "still off %", "groups", "mixed %", "movers mixed %", "still mixed %", "movers torn", "depth within 5% slide out", "street slide %")},
                          "pole bend % (pooled)", pooled(said_of, "pole bends"), "floor bend % (pooled)", pooled(said_of, "floor bends"),
                          "movers found", f"{sum(int(one['movers found'].split('/')[0]) for one in said_of)}/{sum(int(one['movers found'].split('/')[1]) for one in said_of)}", flush=True)
            torch.save(model.state_dict(), args.out / f"model_{step}.pt")
            torch.save(optimiser.state_dict(), args.out / f"optimiser_{step}.pt")
            model.train()
        if step == args.steps:
            break
        optimiser.zero_grad()
        for one in range(args.batch):
            seen = step * args.batch + one
            if args.many:
                ahead.append(reader.submit(with_truth, None, None, learned[order[(seen + args.batch) % len(learned)]]))
            b = ahead.popleft().result() if args.many else clips[seen % len(clips)]
            said = model(b)
            zero = torch.zeros((), device="cuda")
            shape, place = (zero, zero) if "groups" in args.true or "shape" not in args.losses else shape_and_place_off(said | ({"names": b["true_labels"]} if "shapes" in args.true else {}), b)
            motion, movers = motion_off(said, b) if "motion" in args.losses else (zero, zero)
            pairs = zero if "groups" in args.true or "pairs" not in args.losses else pairs_off(said, b)
            flat = depth_off(said, b, args.even_depth) if "depth" in args.losses else zero
            drawn = drawn_off(said, b) if "drawn" in args.losses else zero
            gate = gate_off(said, b) if "motion" in args.losses and said["moving"] is not None else zero
            total = shape + place + motion + PAIRS_WEIGHT * pairs + flat + drawn + gate
            assert total.isfinite(), f"step {step}: loss {total.item()}"
            (total / args.batch).backward()
            if one < args.batch - 1:
                del said
        gradient = nn.utils.clip_grad_norm_(model.parameters(), float("inf")); optimiser.step(); warming.step()
        if step % 10 == 0:
            parts = {}
            for name, weight in model.named_parameters():
                if weight.grad is not None:
                    part = name.split(".")[1] if name.startswith("pixels.") else name.split(".")[0]
                    parts[part] = parts.get(part, 0) + weight.grad.square().sum().item()
            print("gradients by part", {part: f"{total ** 0.5:.1e}" for part, total in parts.items()}, flush=True)
            nearest = (said["tags"].permute(0, 2, 3, 1)[checked_pixels(b)] @ said["middles"].T / LIKENESS).softmax(-1).amax(-1).mean()
            print(f"step {step}: depth {flat.item():.4f} drawn {drawn.item():.4f} shape {shape.item():.4f} place {place.item():.4f} motion {motion.item():.4f} (movers {movers.item():.4f}) gate {gate.item():.4f} pairs {pairs.item():.4f} groups {said['middles'].shape[0]}, share in its nearest group {nearest.item():.2f}, tag gradient {0 if model.pixels.tag.weight.grad is None else model.pixels.tag.weight.grad.norm().item():.2e}, gradient {gradient.item():.2e}, {(time.time() - started) / (step + 1):.2f} s a step, {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
        del said


if __name__ == "__main__":
    main()
