# box: version 11, the model on the whiteboard: the frozen Pi4 reads the video once; the pixel head gives every pixel a depth, a tag and one confidence; the old rule sorts the tags into groups, each one rigid body with a move in every frame; the losses grade the shapes and the motion, never the groups
import argparse
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from genpoint3d.model.matches import Matches
from genpoint3d.model.object_reader import SKY, turned
from genpoint3d.model.one_brain import MAP_CHANNELS, PATCH, WHICH, Picture, gathered, sharpened_from
from genpoint3d.model.one_shape import NEAREST, SLACK, each_piece, moments, moves, shapes_off, street
from genpoint3d.model.pi4_layers import BLOCKS, POINT, Pi4Extended

STREETS = ["scene_002052", "scene_003155"]
FRAMES = 6
LIKENESS = 0.1
MOTION, WIDTH = 1024, 256
TAG_NOTES, TAG_WIDTH = 128, 64
CHECKED = 8000
PAIRS = 2048
SAME = 0.02
COUNTS = 200
BIG, FOUND, TORN = 200, 0.5, 0.2
TRAINED_LR = 0.1
FREE_LR = 0.03
POSITION_LR = 10
CLIP = 1.0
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


# box: Pixel head: Pi4's own depth and confidence heads, learning, read the frozen brain's geometry and motion notes and, at each step of the sharpening, the picture itself; for every pixel its depth, its tag, and one confidence for both; the tag has its own branch on the notes and the sharpened depth features, which it cannot bend
class PixelHead(nn.Module):
    def __init__(self, brain):
        super().__init__()
        self.head, self.sure, self.picture = BLOCKS.ConvPyramid(MAP_CHANNELS, 3), POINT.ConfidenceHead(), Picture()
        self.head.load_state_dict(brain.depth.state_dict()); self.sure.load_state_dict(brain.confidence.state_dict())
        self.sharp = nn.Sequential(nn.Conv2d(MAP_CHANNELS[-1], MAP_CHANNELS[-1], 3, padding=1), nn.GELU(), nn.Conv2d(MAP_CHANNELS[-1], 1, 1))
        nn.init.zeros_(self.sharp[-1].weight); nn.init.zeros_(self.sharp[-1].bias)
        self.notes = nn.Linear(2 * MOTION, TAG_NOTES)
        self.tag = nn.Sequential(nn.Conv2d(TAG_NOTES + MAP_CHANNELS[-1], TAG_WIDTH, 3, padding=1), nn.GELU(), nn.Conv2d(TAG_WIDTH, WHICH, 1))
        self.motion = nn.Linear(MOTION, MOTION)
        nn.init.zeros_(self.motion.weight); nn.init.zeros_(self.motion.bias)

    def forward(self, notes, motion, pictures):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pyramid = BLOCKS.feature_pyramid(notes.float() + self.motion(motion.float()), *pictures.shape[2:], 5)
            first = self.head.res_blocks[0](self.head.input_blocks[0](pyramid[0]))
            made = sharpened_from(self.head, first, pyramid, self.picture(pictures))
            T, height, width = len(notes), pictures.shape[2] // PATCH, pictures.shape[3] // PATCH
            seen = self.notes(torch.cat([notes.float(), motion.float()], -1)).transpose(1, 2).reshape(T, TAG_NOTES, height, width)
            seen = F.interpolate(seen, size=made.shape[2:], mode="bilinear", align_corners=False)
            said = self.head.output(made)[:, 2], (self.sure(first, pyramid) + self.sharp(made))[:, 0], self.tag(torch.cat([seen, made.detach()], 1))
        return said[0].float(), said[1].float(), F.normalize(said[2].float(), dim=1)


# box: Groups (code): the old rule sorts the pixels by their tags, all of them in training, only the sure ones when the model is used; each group's own tag is the middle of its pixels' tags
@torch.no_grad()
def sorted_by_rule(tags, unsure=None):
    names = gathered(tags, unsure).unique(return_inverse=True)[1]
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
    patches = torch.stack(patches)
    notes = torch.einsum("tgn,tnc->gtc", patches, motion.float()) / patches.sum(-1).T[..., None].clamp_min(1e-6)
    weight = patches.sum((0, 2))[:, None] * PATCH * PATCH
    return notes, (sum(placed) / weight.clamp_min(1e-6)).detach()


# box: Position head: from each group's note in each frame, how it turned and how far its middle went; every group starts standing still
class PositionHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.say = nn.Sequential(nn.LayerNorm(MOTION), nn.Linear(MOTION, WIDTH), nn.GELU(), nn.Linear(WIDTH, 9))
        nn.init.zeros_(self.say[-1].weight); nn.init.zeros_(self.say[-1].bias)

    def forward(self, notes):
        said = self.say(notes)
        return turned(said[..., 3:]), said[..., :3]


class PixelGroups(nn.Module):
    def __init__(self, brain, true=()):
        super().__init__()
        self.pixels, self.position, self.true = PixelHead(brain), PositionHead(), set(true)

    def forward(self, b):
        with torch.set_grad_enabled(self.training and "groups" not in self.true):
            depth, sure, tags = self.pixels(b["notes"], b["motion"], b["picture"])
        valid, shift = b["depth"] > 0, b["shift"]
        cameras = b["cameras"]
        if "points" in self.true:
            depth = torch.where(valid, b["depth"].clamp_min(1e-6).log() + shift, depth)
            cameras = (b["true_cameras"][0] @ torch.linalg.inv(b["true_cameras"]))[:, :3]
        points = torch.einsum("tij,thwj->thwi", cameras[:, :, :3], F.pad(b["true_rays"], (0, 0, 0, 0, 0, 1), value=1.0).permute(0, 2, 3, 1) * (depth - shift).exp()[..., None]) + cameras[:, None, None, :, 3]
        names, middles = sorted_by_rule(tags)
        if "groups" in self.true:
            names, count = b["true_labels"], int(b["true_labels"].max()) + 1
            tags, middles = F.one_hot(names, count).permute(0, 3, 1, 2).float(), torch.eye(count, device=names.device)
        notes, pivots = group_notes(names, points, len(middles), b["motion"])
        turn, went = self.position(notes) if "moves" not in self.true else (turned(self.moves[b["index"]][..., 3:]), self.moves[b["index"]][..., :3])
        return dict(depth=depth - shift, sure=sure, tags=tags, points=points, names=names, middles=middles, pivots=pivots, turn=turn, went=went)


# each pixel carried from its own frame into every frame by the move of each group; the pixel's own point is held, so a wrong move teaches only the groups and the position head, never the depth
def carried(said, some):
    frame, row, column = some
    turn, went, pivots = said["turn"], said["went"], said["pivots"]
    own = said["points"][some].detach()[:, None] - pivots[None] - went.permute(1, 0, 2)[frame]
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


# box: the motion loss: each pixel is carried by its group's move and checked against its true motion in every frame; it teaches only the position head; as much as it is sure (DUSt3R); pixels picked evenly per true object, half from movers
def motion_off(said, b):
    some = checked_pixels(b, even=True)
    there, away, known = truly_carried(b, some)
    each = ((carried(said, some) - there[:, :, None]).norm(dim=-1) / away.clamp_min(NEAREST)[..., None]).log1p()
    off = each[torch.arange(len(each), device=each.device), :, said["names"][some]]
    lifted = F.softplus(said["sure"][some].detach())[:, None]
    moving = b["moved"][b["true_labels"][some]][:, None].expand_as(known)[known]
    off = (off * lifted.exp() - SLACK * lifted)[known]
    return (off.mean() + each_piece(off, b["true_labels"][some][:, None].expand_as(known)[known], COUNTS)) / 2, off[moving].mean().detach()


# box: the pairs loss: each pixel's tag is pulled to the tags of all the pixels whose true move would carry it right, and pushed from the rest (supervised contrastive), so a mover's pixels gather, whole, before any group of theirs exists
def pairs_off(said, b):
    some = tuple(one[:PAIRS] for one in checked_pixels(b, even=True))
    frame, row, column = some
    place = (frame * b["depth"].shape[1] + row) * b["depth"].shape[2] + column
    rays = F.pad(b["true_rays"], (0, 0, 0, 0, 0, 1), value=1.0).permute(0, 2, 3, 1)[some] * b["depth"][some][:, None]
    world = torch.einsum("nij,nj->ni", torch.linalg.inv(b["true_cameras"])[frame], F.pad(rays, (0, 1), value=1.0))
    bodies, which = b["true_labels"][some].unique(return_inverse=True)
    moved = b["moves"][bodies]
    there = torch.einsum("ktij,kmj->mkti", moved, torch.einsum("kmij,mj->kmi", torch.linalg.inv(moved[:, frame]), world))
    truly = there[torch.arange(len(which), device=which.device), which]
    away = torch.einsum("tij,mtj->mti", b["true_cameras"], truly)[..., :3].norm(dim=-1)
    each = ((there - truly[:, None])[..., :3].norm(dim=-1) / away.clamp_min(NEAREST)[:, None]).log1p()
    known = (b["moves_known"][bodies][None] & b["moves_known"][bodies[which]][:, None]).float()
    apart = ((each * known).sum(-1) / known.sum(-1).clamp_min(1))[:, which]
    fair = ((known.sum(-1) > 0) & b["moves_known"][bodies][:, frame].T)[:, which] & (place[:, None] != place[None])
    tags = said["tags"].permute(0, 2, 3, 1)[some]
    alike = (tags @ tags.T / LIKENESS).masked_fill(~fair, -torch.inf).log_softmax(-1)
    same = fair & (apart < SAME)
    off, counted = -(alike.masked_fill(~same, 0) * same).sum(1) / same.sum(1).clamp_min(1), same.any(1)
    moving = b["moved"][bodies[which]]
    return torch.stack([off[moving & counted].mean(), off[~moving & counted].mean()]).nanmean()


# box: the shape loss: every group's points lie on the true surface, every true object covered, each the same, as much as it is sure (DUSt3R), in one_shape.shapes_off; the groups stand where the old map's pieces stood, each of the kind most of its pixels truly are
def shape_off(said, b):
    count = int(b["true_labels"].max()) + 1
    whose = torch.bincount((said["names"] * count + b["true_labels"]).flatten(), minlength=(int(said["names"].max()) + 1) * count).reshape(-1, count).argmax(1)
    return shapes_off(said["depth"], said["sure"], b | dict(labels=said["names"], kinds=b["true_kinds"][whose]))


@torch.no_grad()
def scores(model, b):
    said = model(b)
    valid, sure = b["depth"] > 0, said["sure"] > 0
    within = ((said["depth"] - b["depth"].clamp_min(1e-6).log()).abs() < 0.05)[valid]
    some = checked_pixels(b)
    there, _, known = truly_carried(b, some)
    off = (carried(said, some)[torch.arange(CHECKED, device=valid.device), :, said["names"][some]] - there).norm(dim=-1)
    moving = b["moved"][b["true_labels"][some]][:, None].expand_as(known)
    names, count = said["names"], int(b["true_labels"].max()) + 1
    shared = torch.bincount((names * count + b["true_labels"]).flatten(), minlength=(int(names.max()) + 1) * count).reshape(-1, count).float()
    size = torch.bincount(b["true_labels"].flatten(), minlength=count).float()
    best = (shared / (shared.sum(1, keepdim=True) + size[None] - shared).clamp_min(1)).amax(0)
    movers = b["moved"] & (size >= BIG)
    torn = int(((shared[:, movers] / size[movers].clamp_min(1)) >= TORN).sum(0).ge(2).sum())
    labels = b["true_labels"][some][:, None].expand_as(known)
    each = sorted(round(off[known & (labels == one)].median().item(), 2) for one in movers.nonzero()[:, 0] if (known & (labels == one)).any())
    flat, gaps = said["tags"].permute(0, 2, 3, 1), []
    for one in movers.nonzero()[:, 0]:
        mine = b["true_labels"] == one
        middle = F.normalize(flat[mine].mean(0), dim=0)
        near = F.max_pool2d(mine.float()[:, None], 31, 1, 15)[:, 0].bool() & ~mine & valid
        gaps.append(((flat[mine] @ middle).mean() - (flat[near] @ middle).mean()).item())
    return {"each mover off m": each, "mover tag gap": round(sum(gaps) / len(gaps), 3), "depth within 5%": within.float().mean().item(), "sure %": sure.float().mean().item(), "groups": int(names.max()) + 1,
            "movers found": f"{int((best[movers] >= FOUND).sum())}/{int(movers.sum())}", "movers torn": torn, "moving off m": off[known & moving].median().item(), "still off m": off[known & ~moving].median().item()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--streets", nargs="+", default=STREETS); p.add_argument("--steps", type=int, default=500); p.add_argument("--every", type=int, default=50)
    p.add_argument("--lr", type=float, default=3e-4); p.add_argument("--out", type=Path, required=True)
    p.add_argument("--true", nargs="*", default=[], choices=["groups", "points", "moves", "shapes"])
    p.add_argument("--losses", nargs="+", default=["shape", "motion", "pairs"], choices=["shape", "motion", "pairs"])
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    brain = Pi4Extended().cuda().eval()
    matches = Matches().cuda().eval()
    clips = [with_truth(brain, matches, name) for name in args.streets]
    model = PixelGroups(brain, args.true).cuda()
    for index, b in enumerate(clips):
        b["index"] = str(index)
    model.moves = nn.ParameterDict({b["index"]: torch.zeros(int(b["true_labels"].max()) + 1, FRAMES, 9, device="cuda") for b in clips})
    del brain, matches
    torch.cuda.empty_cache()
    gentle = ("pixels.head.", "pixels.sure.", "pixels.motion.")
    learning = [(name, p) for name, p in model.named_parameters() if ("groups" not in args.true or name.startswith("position.")) and not name.startswith("moves.")]
    trained = [p for name, p in learning if name.startswith(gentle)]
    position = [p for name, p in learning if name.startswith("position.")]
    new = [p for name, p in learning if not name.startswith(gentle + ("position.",))]
    optimiser = torch.optim.AdamW([{"params": trained, "lr": args.lr * TRAINED_LR}, {"params": new, "lr": args.lr}, {"params": position, "lr": args.lr * POSITION_LR}, {"params": list(model.moves.parameters()), "lr": FREE_LR}])
    started = time.time()
    for step in range(args.steps + 1):
        if step % args.every == 0:
            model.eval()
            for name, b in zip(args.streets, clips):
                print(f"step {step} {name}:", {k: round(v, 4) if isinstance(v, float) else v for k, v in scores(model, b).items()}, flush=True)
            torch.save(model.state_dict(), args.out / ("model.pt" if step % 100 else f"model_{step}.pt"))
            model.train()
        if step == args.steps:
            break
        b = clips[step % len(clips)]
        said = model(b)
        shape = torch.zeros((), device="cuda") if "groups" in args.true else shape_off(said | ({"names": b["true_labels"]} if "shapes" in args.true else {}), b)
        motion, movers = motion_off(said, b)
        pairs = torch.zeros((), device="cuda") if "groups" in args.true else pairs_off(said, b)
        total = sum(loss for name, loss in (("shape", shape), ("motion", motion), ("pairs", pairs)) if name in args.losses)
        assert total.isfinite(), f"step {step}: loss {total.item()}"
        optimiser.zero_grad(); total.backward(); gradient = nn.utils.clip_grad_norm_(model.parameters(), CLIP); optimiser.step()
        if step % 10 == 0:
            parts = {}
            for name, weight in model.named_parameters():
                if weight.grad is not None:
                    part = name.split(".")[1] if name.startswith("pixels.") else name.split(".")[0]
                    parts[part] = parts.get(part, 0) + weight.grad.square().sum().item()
            print("gradients by part, clipped", {part: f"{total ** 0.5:.1e}" for part, total in parts.items()}, flush=True)
            nearest = (said["tags"].permute(0, 2, 3, 1)[checked_pixels(b)] @ said["middles"].T / LIKENESS).softmax(-1).amax(-1).mean()
            print(f"step {step}: shape {shape.item():.4f} motion {motion.item():.4f} (movers {movers.item():.4f}) pairs {pairs.item():.4f} groups {said['middles'].shape[0]}, share in its nearest group {nearest.item():.2f}, tag gradient {0 if model.pixels.tag[-1].weight.grad is None else model.pixels.tag[-1].weight.grad.norm().item():.2e}, gradient {gradient.item():.2e}, {(time.time() - started) / (step + 1):.2f} s a step, {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)


if __name__ == "__main__":
    main()
