# box: from the formatter to the two heads: one object's cutouts from all frames are read together, and it says its own shape, and its centre and turn in every frame
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from genpoint3d.model.kept_once import points_in_world
from genpoint3d.model.matches import PATCH
from genpoint3d.model.one_brain import MAP_CHANNELS, Picture, sharpened
from genpoint3d.model.pi4_layers import BLOCKS, CAMERA

SKY = 29
WIDTH, HEADS, ROUNDS, WAVES = 256, 8, 4, 6
AT_ONCE = 1024
SMALLEST = 0.1
NEARBY = 10
FARTHER, ASIDE, SPEED, SPEEDS_UP = 0.04, 0.01, 1.5, 0.2
BIG = 200
LEAST = 50
FIRST = 5
REACH = 0.1
GENTLY = 0.1
HINT_HIDDEN = 0.1


def summed(values, names, count):
    return torch.zeros(count, *values.shape[1:], device=values.device).index_add(0, names, values)


def medians(values, names, count):
    many = torch.bincount(names, minlength=count)
    at = (many.cumsum(0) - many + many // 2).clamp_max(len(names) - 1)
    said = []
    for one in values.T:
        order = one.argsort()
        said.append(one[order[names[order].argsort(stable=True)]][at])
    return torch.stack(said, 1)


def waves(x):
    turns = x[..., None] * torch.pi * 2.0 ** torch.arange(-2, WAVES - 2, device=x.device)
    return torch.cat([turns.sin(), turns.cos()], -1).flatten(-2)


# box: Formatter: Find's map cuts every object out of every frame; each patch of it is put where it is in the world, by the depth and the camera
def formatted(b):
    return started(cut_out(b))


def cut_out(b):
    labels, cameras = b["labels"], b["world_to_camera"]
    T, height, width = labels.shape
    across = width // PATCH
    spots = T * (height // PATCH) * across
    world = points_in_world(b["rest"].exp(), b["rays"], cameras)
    eyes = torch.linalg.inv(cameras)[:, :3, 3]
    t, row, column = (b["kinds"][labels] != SKY).nonzero(as_tuple=True)
    spot = (t * (height // PATCH) + row // PATCH) * across + column // PATCH
    cutouts, which, many = (labels[t, row, column] * spots + spot).unique(return_inverse=True, return_counts=True)
    bodies, whose = (cutouts // spots).unique(return_inverse=True)
    note = cutouts % spots
    frame, count = note // (spots // T), len(bodies)
    point = medians(world[t, row, column], which, len(cutouts))
    in_frame = whose * T + frame
    pixels = summed(many.float(), in_frame, count * T).reshape(count, T)
    pixels = pixels * (pixels >= pixels.amax(1, keepdim=True).clamp_max(LEAST))
    seen_middle = medians(world[t, row, column], in_frame[which], count * T).reshape(count, T, 3)
    size = medians((world[t, row, column] - seen_middle[whose, frame][which]).norm(dim=1, keepdim=True), whose[which], count)[:, 0].clamp_min(SMALLEST)
    places, trust = matched_places(b, bodies, seen_middle, pixels) if "fit" in b else (seen_middle, pixels)
    return dict(cutouts=cutouts, spots=spots, bodies=bodies, whose=whose, note=note, frame=frame, count=count, size=size, point=point, pixels=pixels, seen_middle=seen_middle, places=places, trust=trust, eyes=eyes, big=pixels.amax(1) >= BIG,
                view=F.normalize(point - eyes[frame], dim=1), share=many / PATCH ** 2)


# where every object starts: the middle of all that is seen of it, and the calmest path through it
def started(f):
    pixels = f["pixels"]
    middle = (f["seen_middle"] * pixels[..., None]).sum(1) / pixels.sum(1, keepdim=True)
    trust = torch.where(f["trust"].any(1, keepdim=True), f["trust"], pixels)
    return f | dict(seen=pixels > 0, path=calm(f["places"], trust, f["eyes"]), middle=middle, reach=(REACH * (middle[:, None] - f["eyes"]).norm(dim=-1).mean(1)).clamp_min(SMALLEST), place=(f["point"] - middle[f["whose"]]) / f["size"][f["whose"], None])


# where Pi4's matches put the middle of each thing that could move, in every frame with enough of them, counted from where it is seen in the first of those
def matched_places(b, bodies, seen_middle, pixels):
    fit, at = b["fit"], torch.searchsorted(bodies, b["fit"]["bodies"])
    known = fit["known"] & (pixels[at] > 0)
    first = known.int().argmax(1)
    moves = fit["moves"] @ torch.linalg.inv(fit["moves"][torch.arange(len(at), device=at.device), first])[:, None]
    places = torch.einsum("ntij,nj->nti", moves[..., :3, :3], seen_middle[at, first]) + moves[..., :3, 3]
    some = known.any(1)
    return seen_middle.index_copy(0, at[some], places[some]), pixels.index_copy(0, at[some], (pixels[at] * known)[some])


# the calmest path through where an object is seen: how far away it is said to be is trusted less than where it is in the picture, a frame that shows little of it less, and it neither jumps nor races, so while hidden it goes on as it went
def calm(seen_middle, pixels, eyes):
    count, T = pixels.shape
    ray = seen_middle - eyes
    away = ray.norm(dim=-1).clamp_min(1)[..., None, None]
    along, eye = (ray[..., None] @ ray[..., None, :]) / away ** 2, torch.eye(3, device=pixels.device)
    trust = (along / FARTHER ** 2 + (eye - along) / ASIDE ** 2) / away ** 2 * (pixels / pixels.amax(1, keepdim=True))[..., None, None]
    speed = torch.eye(T, device=pixels.device).diff(dim=0)
    stiff = speed.T @ speed / SPEED ** 2 + speed.diff(dim=0).T @ speed.diff(dim=0) / SPEEDS_UP ** 2
    system = torch.einsum("st,ij->sitj", stiff, eye) + torch.einsum("nsij,st->nsitj", trust, torch.eye(T, device=pixels.device))
    return torch.linalg.solve(system.reshape(count, 3 * T, 3 * T).double(), (trust @ seen_middle[..., None]).reshape(count, 3 * T).double()).float().reshape(count, T, 3)


# box: Look and Think: every note of an object looks at every other note of it, then updates itself
class Round(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = nn.TransformerEncoderLayer(WIDTH, HEADS, 4 * WIDTH, dropout=0.0, activation="gelu", batch_first=True, norm_first=True)

    def forward(self, notes, other):
        with torch.autocast("cuda", torch.bfloat16):
            return self.layer(notes[None], src_mask=other)[0].float()


# box: Object reader: joins each patch's geometry, motion, place, view and frame number into one note, and gives back one note for the whole object, one for each frame and one for each patch
class ObjectReader(nn.Module):
    def __init__(self):
        super().__init__()
        self.geometry, self.motion = nn.Sequential(nn.LayerNorm(1024), nn.Linear(1024, WIDTH)), nn.Sequential(nn.LayerNorm(1024), nn.Linear(1024, WIDTH))
        self.place, self.view, self.moment = nn.Linear(3 * 2 * WAVES, WIDTH), nn.Linear(4 * 2 * WAVES, WIDTH), nn.Linear(2 * WAVES, WIDTH)
        self.whole, self.frame, self.unseen, self.size = nn.Parameter(torch.randn(WIDTH) * 0.02), nn.Parameter(torch.randn(WIDTH) * 0.02), nn.Parameter(torch.randn(WIDTH) * 0.02), nn.Linear(5 * 2 * WAVES, WIDTH)
        self.rounds = nn.ModuleList(Round() for _ in range(ROUNDS))

    def forward(self, geometry, motion, f):
        T, count = len(geometry), f["count"]
        hint = torch.rand(count, device=geometry.device) >= HINT_HIDDEN if self.training else torch.ones(count, dtype=torch.bool, device=geometry.device)
        moments = self.moment(waves(torch.arange(T, device=geometry.device)[:, None] / T))
        patches = self.geometry(geometry.flatten(0, 1)[f["note"]].float()) + self.motion(motion.flatten(0, 1)[f["note"]].float()) + self.view(waves(torch.cat([f["view"], f["share"][:, None]], 1))) + moments[f["frame"]]
        patches = patches + self.place(waves(f["place"].asinh())) * hint[f["whose"], None]
        gone = ((f["path"] - f["middle"][:, None]) / f["reach"][:, None, None]).asinh()
        frames = self.frame + moments + self.place(waves(gone)) * hint[:, None, None] + self.unseen * ~f["seen"][..., None]
        whole = self.whole + self.size(waves(torch.cat([torch.stack([f["size"], f["reach"]], 1).log(), (f["middle"] / NEARBY).asinh()], 1)))
        objects = torch.arange(count, device=geometry.device)
        owner, order = torch.cat([objects, objects.repeat_interleave(T), f["whose"]]).sort(stable=True)
        notes = torch.cat([whole, frames.flatten(0, 1), patches])[order]
        size = torch.bincount(owner)
        part = ((size.cumsum(0) - size) // AT_ONCE)[owner]
        made = []
        for one in part.unique_consecutive():
            some, mine = notes[part == one], owner[part == one]
            for look in self.rounds:
                some = look(some, mine[:, None] != mine)
            made.append(some)
        notes = torch.empty_like(notes).index_copy(0, order, torch.cat(made))
        return notes[:count], notes[count:count * (T + 1)].reshape(count, T, WIDTH), notes[count * (T + 1):]


def small_start(outputs):
    head = nn.Sequential(nn.LayerNorm(2 * WIDTH), nn.Linear(2 * WIDTH, WIDTH), nn.GELU(), nn.Linear(WIDTH, outputs))
    nn.init.zeros_(head[-1].weight); nn.init.zeros_(head[-1].bias)
    return head


def turned(six):
    first = F.normalize(six[..., :3] + six.new_tensor([1.0, 0, 0]), dim=-1)
    second = six[..., 3:] + six.new_tensor([0, 1.0, 0])
    second = F.normalize(second - (first * second).sum(-1, keepdim=True) * first, dim=-1)
    return torch.stack([first, second, torch.linalg.cross(first, second)], -1)


# box: Position head: from the whole object's note and each frame's note, its centre and turn in every frame, the hidden ones too; whether it moves at all is an answer of its own, from the whole object's note; what moves starts from the calmest path through where it is seen, what does not starts from standing still
class PositionHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.say, self.moves = small_start(9), nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, WIDTH), nn.GELU(), nn.Linear(WIDTH, 1))

    def forward(self, whole, frames, f):
        said = self.say(torch.cat([whole[:, None].expand_as(frames), frames], -1))
        goes = self.moves(whole)[:, 0]
        centre = f["middle"][:, None] + goes.detach().sigmoid()[:, None, None] * (f["path"] - f["middle"][:, None]) + said[..., :3] * f["reach"][:, None, None]
        return centre, turned(said[..., 3:]), goes


# box: Sticker head: from the whole object's note and each patch's note, how much nearer or farther each pixel of that patch of its surface is than the depth map says
class StickerHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.say = small_start(PATCH ** 2)

    def forward(self, whole, patches, f):
        return GENTLY * self.say(torch.cat([whole[f["whose"]], patches], -1))


# box: which object: the whole object note, laid on every pixel that the map gives to the object, at each step of the depth map's sharpening
class WhichObject(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm, self.joins = nn.LayerNorm(WIDTH), nn.ModuleList(nn.Linear(WIDTH, goes) for goes in MAP_CHANNELS[1:])
        for join in self.joins:
            nn.init.zeros_(join.weight); nn.init.zeros_(join.bias)

    def forward(self, objects, label, sizes):
        at = [F.interpolate(label[None, None].float(), tuple(size))[0, 0].long() for size in sizes]
        return [join(self.norm(objects))[one].permute(2, 0, 1)[None] for join, one in zip(self.joins, at)]


# box: Depth map: Pi4's own depth head, which goes on learning; it reads the frozen brain's geometry notes and, at each step of its sharpening, the picture itself and what the object reader knows of the whole object each pixel belongs to, one frame at a time, and says every pixel's direction and depth
class DepthMap(nn.Module):
    def __init__(self):
        super().__init__()
        self.head, self.picture, self.object = BLOCKS.ConvPyramid(MAP_CHANNELS, 3), Picture(), WhichObject()

    def forward(self, geometry, pictures, objects=None, labels=None):
        def read(one, picture, label=None):
            seen = self.picture(picture[None])
            if label is not None:
                seen = [a + b for a, b in zip(seen, self.object(objects, label, [one.shape[2:] for one in seen]))]
            return self.head.output(sharpened(self.head, BLOCKS.feature_pyramid(one[None].float(), *picture.shape[1:], 5), seen))[0]
        made = torch.stack([checkpoint(read, *each, use_reentrant=False) for each in (zip(geometry, pictures) if labels is None else zip(geometry, pictures, labels))])
        return made[:, 2], made[:, :2]


# box: Camera: Pi4's own camera head, which goes on learning; it reads all the notes of the frozen brain and says where the camera stood in every frame, seen from the first
class Camera(nn.Module):
    def __init__(self):
        super().__init__()
        self.head = CAMERA.CameraHead()

    def forward(self, first, geometry, size):
        poses = self.head(torch.cat([first, geometry], 1).float(), BLOCKS.patch_positions(len(first), *[n // PATCH for n in size], first.device))
        return torch.linalg.inv(poses[0]) @ poses


# from the first frame it is seen in to every frame
def moves_said(centre, turn, first):
    here = torch.arange(len(centre), device=centre.device)
    spin = turn @ turn[here, first].mT[:, None]
    shift = centre - torch.einsum("ntij,nj->nti", spin, centre[here, first])
    return torch.cat([torch.cat([spin, shift[..., None]], -1), centre.new_tensor([0, 0, 0, 1.0]).expand(*centre.shape[:2], 1, 4)], -2)


class Objects(nn.Module):
    def __init__(self, matched=False):
        super().__init__()
        self.matched = matched
        self.depth, self.camera, self.reader, self.position, self.sticker = DepthMap(), Camera(), ObjectReader(), PositionHead(), StickerHead()

    def seen(self, b):
        f = b["at_first"]
        whole = self.reader(b["notes"], b["motion"], f)[0]
        return self.depth(b["notes"], b["picture"], whole.new_zeros(len(b["kinds"]), WIDTH).index_copy(0, f["bodies"], whole), b["labels"])

    def placed(self, b):
        f = b["formatted"]
        whole, frames, patches = self.reader(b["notes"], b["motion"], f)
        centre, turn, goes = self.position(whole, frames, f)
        moves = torch.eye(4, device=centre.device).repeat(len(b["kinds"]), len(b["notes"]), 1, 1).index_copy(0, f["bodies"], moves_said(centre, turn, f["seen"].int().argmax(1)))
        return moves, centre, goes, whole, patches

    def made(self, b, depth):
        s, (moves, centre, goes, whole, patches) = b["sheet"], self.placed(b)
        start = torch.where(s["first"], depth[s["pixel"]], s["start"])
        return start - self.sticker(whole, patches, b["formatted"])[s["cutout"], s["inside"]] * s["first"], moves, centre, goes

    def forward(self, b):
        depth, rays = self.seen(b)
        depth = depth - b["shift"]
        poses = self.camera(b["first"], b["notes"], b["rest"].shape[1:])
        poses = torch.cat([poses[:, :3, :3], poses[:, :3, 3:] * (-b["shift"]).exp()], 2)
        poses = torch.cat([poses, poses.new_tensor([[[0, 0, 0, 1.0]]]).expand(len(poses), -1, -1)], 1)
        stickers, moves, centre, goes = self.made(b, depth)
        return stickers, moves, centre, depth, rays, poses, goes
