# box: from the formatter to the two heads: one object's cutouts from all frames are read together, and it says its own shape, and its centre and turn in every frame
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from genpoint3d.model.kept_once import points_in_world
from genpoint3d.model.matches import PATCH

SKY = 29
WIDTH, HEADS, ROUNDS, WAVES = 256, 8, 4, 6
AT_ONCE = 4096
SMALLEST = 0.1
BIG = 200
GENTLY = 0.1
HINT_HIDDEN = 0.1


def summed(values, names, count):
    return torch.zeros(count, *values.shape[1:], device=values.device).index_add(0, names, values)


def waves(x):
    turns = x[..., None] * torch.pi * 2.0 ** torch.arange(-2, WAVES - 2, device=x.device)
    return torch.cat([turns.sin(), turns.cos()], -1).flatten(-2)


# box: Formatter: Find's map cuts every object out of every frame; each patch of it is put where it is in the world, by the depth and the camera
def formatted(b):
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
    point = summed(world[t, row, column], which, len(cutouts)) / many[:, None]
    in_frame = whose * T + frame
    pixels = summed(many.float(), in_frame, count * T).reshape(count, T)
    seen_middle = (summed(point * many[:, None], in_frame, count * T) / pixels.flatten()[:, None].clamp_min(1)).reshape(count, T, 3)
    moment = torch.arange(T, device=labels.device)
    nearest = ((moment[:, None] - moment).abs() + 1000 * (pixels == 0)[:, None]).argmin(2)
    seen_middle = seen_middle.gather(1, nearest[..., None].expand(-1, -1, 3))
    middle = (seen_middle * pixels[..., None]).sum(1) / pixels.sum(1, keepdim=True)
    size = (summed((point - seen_middle[whose, frame]).square().sum(1) * many, whose, count) / pixels.sum(1)).sqrt().clamp_min(SMALLEST)
    return dict(cutouts=cutouts, spots=spots, bodies=bodies, whose=whose, note=note, frame=frame, count=count, seen=pixels > 0, big=pixels.amax(1) >= BIG, seen_middle=seen_middle, middle=middle, size=size,
                place=(point - middle[whose]) / size[whose, None], view=F.normalize(point - eyes[frame], dim=1), share=many / PATCH ** 2)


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
        self.geometry, self.motion = [nn.Sequential(nn.LayerNorm(1024), nn.Linear(1024, WIDTH)) for _ in range(2)]
        self.place, self.view, self.moment = nn.Linear(3 * 2 * WAVES, WIDTH), nn.Linear(4 * 2 * WAVES, WIDTH), nn.Linear(2 * WAVES, WIDTH)
        self.whole, self.frame, self.unseen, self.size = nn.Parameter(torch.randn(WIDTH) * 0.02), nn.Parameter(torch.randn(WIDTH) * 0.02), nn.Parameter(torch.randn(WIDTH) * 0.02), nn.Linear(2 * WAVES, WIDTH)
        self.rounds = nn.ModuleList(Round() for _ in range(ROUNDS))

    def forward(self, geometry, motion, f):
        T, count = len(geometry), f["count"]
        hint = torch.rand(count, device=geometry.device) >= HINT_HIDDEN if self.training else torch.ones(count, dtype=torch.bool, device=geometry.device)
        moments = self.moment(waves(torch.arange(T, device=geometry.device)[:, None] / T))
        patches = self.geometry(geometry.flatten(0, 1)[f["note"]].float()) + self.motion(motion.flatten(0, 1)[f["note"]].float()) + self.view(waves(torch.cat([f["view"], f["share"][:, None]], 1))) + moments[f["frame"]]
        patches = patches + self.place(waves(f["place"])) * hint[f["whose"], None]
        gone = (f["seen_middle"] - f["middle"][:, None]) / f["size"][:, None, None]
        frames = self.frame + moments + self.place(waves(gone)) * hint[:, None, None] + self.unseen * ~f["seen"][..., None]
        whole = self.whole + self.size(waves(f["size"].log()[:, None]))
        objects = torch.arange(count, device=geometry.device)
        owner, order = torch.cat([objects, objects.repeat_interleave(T), f["whose"]]).sort(stable=True)
        notes = torch.cat([whole, frames.flatten(0, 1), patches])[order]
        size = torch.bincount(owner)
        part = ((size.cumsum(0) - size) // AT_ONCE)[owner]
        made = []
        for one in part.unique_consecutive():
            some, mine = notes[part == one], owner[part == one]
            for look in self.rounds:
                some = checkpoint(look, some, mine[:, None] != mine, use_reentrant=False)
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


# box: Position head: from the whole object's note and each frame's note, its centre and turn in every frame, the hidden ones too; it starts from the middle of what is seen of it, or from standing still
class PositionHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.say = small_start(10)

    def forward(self, whole, frames, f):
        said = self.say(torch.cat([whole[:, None].expand_as(frames), frames], -1))
        follows = said[..., 9].mean(1).sigmoid()[:, None, None]
        centre = f["middle"][:, None] + follows * (f["seen_middle"] - f["middle"][:, None]) + said[..., :3] * f["size"][:, None, None]
        return centre, turned(said[..., 3:9])


# box: Sticker head: from the whole object's note and each patch's note, how much nearer or farther that patch of its surface is than the depth map says
class StickerHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.say = small_start(1)

    def forward(self, whole, patches, f):
        return GENTLY * self.say(torch.cat([whole[f["whose"]], patches], -1))[:, 0]


# from the first frame it is seen in to every frame
def moves_said(centre, turn, first):
    here = torch.arange(len(centre), device=centre.device)
    spin = turn @ turn[here, first].mT[:, None]
    shift = centre - torch.einsum("ntij,nj->nti", spin, centre[here, first])
    return torch.cat([torch.cat([spin, shift[..., None]], -1), centre.new_tensor([0, 0, 0, 1.0]).expand(*centre.shape[:2], 1, 4)], -2)


class Objects(nn.Module):
    def __init__(self):
        super().__init__()
        self.reader, self.position, self.sticker = ObjectReader(), PositionHead(), StickerHead()

    def forward(self, b):
        f, s = b["formatted"], b["sheet"]
        whole, frames, patches = self.reader(b["notes"], b["motion"], f)
        centre, turn = self.position(whole, frames, f)
        moves = torch.eye(4, device=centre.device).repeat(len(b["kinds"]), len(b["notes"]), 1, 1).index_copy(0, f["bodies"], moves_said(centre, turn, f["seen"].int().argmax(1)))
        return s["start"] - self.sticker(whole, patches, f)[s["cutout"]] * s["first"], moves, centre
