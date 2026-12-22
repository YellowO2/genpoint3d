# box: the object decoder of version 8 (blank objects become finished ones in six rounds; after each round every object says where it is, and the next round looks from there), on the brain of today
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from torch.utils.checkpoint import checkpoint

from genpoint3d.model.fourd.drawn import COARSE, SEEN_CELLS, TYPICAL_LOG_RATIO, Shape, as_first_seen, cell_centres, own_unit, place_losses, placed, shape_losses
from genpoint3d.model.fourd.objects import BRAIN, FRAMES, GRID, MARKS, QUERIES, Clips, Pi4Ends, options, ready, scene, scores, train
from genpoint3d.model.fourd.scene import saved_scenes

WIDTH = 256
HEADS = 8
ROUNDS = 6
CELLS = COARSE ** 3
EDGE = 32 / 35
WAVES = 8
PULLED = 4
ONE_PATCH = 2 * EDGE / GRID
HINTS = 10
OFF_PLACE = 0.5
OFF_DISTANCE = 0.4


def looked(ask, keys, values, allowed=None):
    split = lambda x: x.unflatten(-1, (HEADS, -1)).transpose(-3, -2)
    return F.scaled_dot_product_attention(split(ask), split(keys), split(values), attn_mask=allowed).transpose(-3, -2).flatten(-2)


# box: pull towards the patches near the object (half the heads; the others look freely)
def pull(near):
    return torch.stack([near] * PULLED + [torch.zeros_like(near)] * (HEADS - PULLED), 1)[:, :, None].to(torch.bfloat16)


class Look(nn.Module):
    # box: look at the notes (a path dot at its own frame's, a shape cell and the size dot at every frame's)
    def __init__(self):
        super().__init__()
        self.before, self.ask, self.out = nn.LayerNorm(WIDTH), nn.Linear(WIDTH, WIDTH), nn.Linear(WIDTH, WIDTH)
        self.read, self.where = nn.Linear(2048, 2 * WIDTH), nn.Linear(8 * WAVES, 2 * WIDTH)

    def forward(self, objects, notes, frames, where, near):
        keys, values = (self.read(notes) + frames + self.where(where)).chunk(2, -1)
        cells, path, size = self.ask(self.before(objects)).split([CELLS, FRAMES, 1], 1)
        every = looked(torch.cat([cells, size], 1), keys, values, pull(near))
        own = looked(path.flatten(0, 1)[:, None], *[k.unflatten(1, (FRAMES, -1)).flatten(0, 1) for k in (keys, values)], pull(near.reshape(-1, GRID * GRID))).reshape_as(path)
        return objects + self.out(torch.cat([every[:, :CELLS], own, every[:, CELLS:]], 1))


class Talk(nn.Module):
    # box: the parts of one object talk; the objects talk
    def __init__(self):
        super().__init__()
        self.before, self.read, self.out = nn.LayerNorm(WIDTH), nn.Linear(WIDTH, 3 * WIDTH), nn.Linear(WIDTH, WIDTH)

    def forward(self, tokens, allowed=None):
        return tokens + self.out(looked(*self.read(self.before(tokens)).chunk(3, -1), allowed))


class Round(nn.Module):
    def __init__(self):
        super().__init__()
        self.look, self.within, self.between = Look(), Talk(), Talk()
        self.think = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, 4 * WIDTH), nn.GELU(), nn.Linear(4 * WIDTH, WIDTH))

    def forward(self, objects, notes, frames, where, near, allowed):
        with torch.autocast("cuda", torch.bfloat16):
            objects = self.within(self.look(objects, notes, frames, where, near))
            path = self.between(objects[:, CELLS:].flatten(0, 1)[None], allowed)[0].reshape(len(objects), -1, WIDTH)
            objects = torch.cat([objects[:, :CELLS], path], 1)
            return (objects + self.think(objects)).float()


def says(parts, size):
    return nn.ModuleList(nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, WIDTH), nn.GELU(), nn.Linear(WIDTH, size)) for _ in range(parts))


def waves(offsets):
    turns = offsets[..., None] * torch.pi * 2.0 ** torch.arange(-3, WAVES - 3, device=offsets.device)
    return torch.cat([turns.sin(), turns.cos()], -1).flatten(-2)


class Decoder(Pi4Ends):
    hinted = True

    def __init__(self):
        super().__init__()
        self.level, self.level_geometry = nn.LayerNorm(1024), nn.LayerNorm(1024)
        self.frames = nn.Parameter(torch.randn(FRAMES, 1, 2 * WIDTH))
        self.objects, self.parts = nn.Parameter(torch.randn(QUERIES + 1, 1, WIDTH)), nn.Parameter(torch.randn(CELLS + FRAMES + 1, WIDTH))
        self.hint = nn.Parameter(torch.randn(1, 1, WIDTH))
        self.starts = nn.Parameter(torch.rand(QUERIES, 2) * 1.6 - 0.8)
        self.rounds = nn.ModuleList(Round() for _ in range(ROUNDS))
        self.told_place, self.told_size = nn.Linear(9, WIDTH), nn.Linear(3, WIDTH)
        self.place, self.size = nn.ModuleList(says(2, 9) for _ in range(ROUNDS)), says(ROUNDS, 3)
        for last in (say[-1] for both in [*self.place, self.size] for say in both):
            nn.init.normal_(last.weight, std=0.01); nn.init.zeros_(last.bias)
        self.is_object, self.after = nn.Linear(WIDTH, 1), nn.LayerNorm(WIDTH)
        cells = cell_centres()
        self.shape, self.still_shape = Shape(0.3 * (cells.norm(dim=-1) - 0.6)), Shape(-0.3 * cells[..., 1])
        line = ((torch.arange(GRID) + 0.5) / GRID * 2 - 1) * EDGE
        self.register_buffer("patches", torch.stack([line.expand(GRID, GRID), line[:, None].expand(GRID, GRID)], -1).reshape(1, 1, -1, 2))

    def forward(self, mid, late, truths=None):
        motion, geometry = self.understood(mid, late)
        truths = [as_first_seen({k: v.cuda(non_blocking=True) for k, v in truth.items()}) for truth in truths] if truths else [None] * len(mid)
        return [self.answer(notes, truth) | dict(truth=truth) for notes, truth in zip(torch.cat([self.level(motion), self.level_geometry(geometry[:, :, 5:])], -1), truths)]

    def answer(self, notes, truth):
        hinted, hints = nearly_true(truth) if truth else (None, notes.new_zeros(0, 3))
        objects = torch.cat([self.objects[:-1], self.hint.expand(len(hints), -1, -1), self.objects[-1:]]) + self.parts
        spot = torch.cat([F.pad(self.starts, (0, 1)), hints, notes.new_tensor([[0, 0.4, 0]])])[:, None].expand(-1, FRAMES, -1)
        turn = notes.new_tensor([1.0, 0, 0, 0, 1, 0]).expand(len(objects), FRAMES, -1)
        place, size = torch.cat([turn, spot], -1), notes.new_zeros(len(objects), 3)
        told_truth = torch.zeros(len(objects), dtype=torch.bool, device=notes.device); told_truth[QUERIES:-1] = True
        told_truth = told_truth.repeat_interleave(FRAMES + 1)
        allowed = told_truth[:, None] | ~told_truth if len(hints) else None
        frames, said = self.frames.expand(-1, GRID * GRID, -1).flatten(0, 1), []
        for one, say_place, say_size in zip(self.rounds, self.place, self.size):
            place, size = place.detach(), size.detach()
            told = torch.cat([objects[:, :CELLS], objects[:, CELLS:-1] + self.told_place(place), objects[:, -1:] + self.told_size(size)[:, None]], 1)
            objects = checkpoint(one, told, notes.flatten(0, 1), frames, *self.seen_from(place), allowed, use_reentrant=False)
            place = place + torch.cat([say_place[0](objects[:-1, CELLS:-1]), say_place[1](objects[-1:, CELLS:-1])])
            size = size + F.pad(say_size(objects[:-1, -1]), (0, 0, 0, 1))
            said.append(placed(place[..., :6], place[..., 6:], size) | dict(is_object=self.is_object(objects[:QUERIES, -1])[:, 0]))
        return dict(said=said, hinted=hinted, cells=self.after(objects[:, :CELLS]), is_object=said[-1]["is_object"])

    def seen_from(self, place):
        middle, width = place[..., None, 6:8], (-TYPICAL_LOG_RATIO - place[..., None, 8:]).exp()
        middle, width = torch.cat([middle[:-1], torch.zeros_like(middle[-1:])]), torch.cat([width[:-1], torch.ones_like(width[-1:])])
        away = self.patches - middle
        near = -2 * (away / width.clamp_min(ONE_PATCH)).square().sum(-1)
        near = torch.cat([near[:-1], torch.zeros_like(near[-1:])])
        return torch.cat([waves(away), waves((away / width).asinh())], -1).flatten(1, 2), near.flatten(1, 2)

    def say(self, made, which):
        rows = with_ground(which, made)
        fields = ([self.shape(made["cells"][which])] if len(which) else []) + [self.still_shape(made["cells"][-1:])]
        return chosen(made["said"][-1], rows) | dict(fields=torch.cat(fields))


def with_ground(rows, made):
    return torch.cat([rows, rows.new_tensor([len(made["cells"]) - 1])])


def seen_enough(truth):
    return (truth["labels"][None] == truth["bodies"][:, None, None, None] + 1).sum((-1, -2)) >= SEEN_CELLS


# box: hints, while training: some objects start near a true place, so they always know which object they are
@torch.no_grad()
def nearly_true(truth):
    seen = seen_enough(truth)
    bodies = torch.where(seen.any(1))[0]
    bodies = bodies[torch.randperm(len(bodies), device=bodies.device)[:HINTS]]
    centre = truth["centres"][bodies, torch.multinomial(seen[bodies].float(), 1)[:, 0]]
    far = centre[:, 2:].clamp_min(0.5)
    width, off = truth["sizes"][bodies, None] / far, 2 * torch.rand_like(centre) - 1
    return bodies, torch.cat([2 * centre[:, :2] / far + OFF_PLACE * width * off[:, :2], -width.log() - TYPICAL_LOG_RATIO + OFF_DISTANCE * off[:, 2:]], -1)


def chosen(said, rows):
    return {k: said[k][rows] for k in ("boxes", "sizes", "turns", "centres")}


# box: pair each true object with one blank
@torch.no_grad()
def paired(said, truth):
    seen = seen_enough(truth)
    bodies = torch.where(seen.any(1))[0]
    seen, true, sizes = seen[bodies].float(), truth["centres"][bodies], truth["sizes"][bodies]
    look = lambda centres, sizes: torch.cat([centres[..., :2] / centres[..., 2:].clamp_min(0.5), (sizes[:, None] / centres[..., 2].clamp_min(0.5)).log()[..., None] / 4], -1)
    apart = (look(said["centres"][:QUERIES], said["sizes"][:QUERIES])[:, None] - look(true, sizes)[None]).abs().sum(-1)
    cost = 5 * (apart * seen).sum(-1) / seen.sum(-1) - said["is_object"].sigmoid()[:, None]
    rows, columns = linear_sum_assignment(cost.cpu().numpy())
    return torch.as_tensor(rows, device=cost.device), bodies[torch.as_tensor(columns, device=cost.device)]


def errors(model, truth, made):
    truth = made["truth"] or as_first_seen({k: v.cuda(non_blocking=True) for k, v in truth.items()})
    rows, columns = paired(made["said"][-1], truth)
    said = model.say(made, rows)
    unit = own_unit(said, truth, columns)
    if not model.training:
        found = torch.where(made["is_object"] > 0)[0]
        right = torch.isin(torch.arange(QUERIES, device=rows.device), rows) == (made["is_object"] > 0)
        return scores(said, model.say(made, found), found, truth, rows, columns, unit) | {"real right": right.float().mean()}
    wanted = torch.zeros_like(made["is_object"]); wanted[rows] = 1
    placing = lambda rows, columns: [place_losses(one := chosen(said, with_ground(rows, made)), truth, columns, own_unit(one, truth, columns)) for said in made["said"]]
    rounds = placing(rows, columns) + placing(QUERIES + torch.arange(len(made["hinted"]), device=rows.device), made["hinted"])
    real = sum(F.binary_cross_entropy_with_logits(said["is_object"], wanted) for said in made["said"])
    return shape_losses(said, truth, columns, unit) | {k: sum(one[k] for one in rounds) for k in rounds[0]} | {"class": real}


def main():
    args = options().parse_args()
    model = Decoder().cuda()
    if args.init:
        model.load_state_dict({k: v for k, v in torch.load(args.init).items() if k.startswith(BRAIN)}, strict=False)
    if args.scenes:
        return saved_scenes(args, model, Clips, scene)
    train(args, model, lambda names, learning=False: Clips(names, bool(args.clips)), errors, ready(args), MARKS, BRAIN)


if __name__ == "__main__":
    main()
