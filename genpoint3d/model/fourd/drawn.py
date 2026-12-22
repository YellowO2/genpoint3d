# box: draw (each slot's shape put at its place, the nearest surface seen), the shapes the slots say, and what the drawing teaches
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import open3d as o3d
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from genpoint3d.model.fourd.data import COLOURED, MOVI

SHAPES = MOVI.parent / "gso_shapes128"
CELLS = 128
COARSE = 8
SEEN_CELLS = 8
HIDDEN = 0.1
HALF = 0.55
MARGIN = 0.02
ROOM = 1.1
STEPS = 384
THINNEST = 0.5
ROUNDED_OFF = 0.001
BLOCK = 8
SOFT = 0.005
EMPTY_COUNTS = 0.1
NEVER_SEEN_COUNTS = 0.0625
PLACE_COUNTS = 5
LIKELY = 0.3
RAYS = 1536
STILL_LOG_BOX = 4.0
TYPICAL_LOG_BOX = 0.0
TYPICAL_LOG_RATIO = 0.8


def rotation_from_6d(six):
    a, b = F.normalize(six[..., :3], dim=-1), six[..., 3:]
    b = F.normalize(b - (a * b).sum(-1, keepdim=True) * a, dim=-1)
    return torch.stack([a, b, torch.cross(a, b, dim=-1)], -1)


def degrees(made, true):
    cosine = ((made.transpose(-1, -2) @ true).diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2
    return torch.rad2deg(cosine.detach().clamp(-1, 1).acos())


def cell_centres(cells=None):
    cells = cells or CELLS
    line = (torch.arange(cells) + 0.5) / cells * 2 - 1
    return torch.stack(torch.meshgrid(line, line, line, indexing="ij"), -1)


class Shape(nn.Module):
    def __init__(self, start):
        super().__init__()
        step = lambda a, b, times: nn.Sequential(nn.ConvTranspose3d(a, b, times + 2, times, 1), nn.GroupNorm(8, b), nn.GELU(), nn.Conv3d(b, b, 3, padding=1), nn.GroupNorm(8, b), nn.GELU())
        self.grow = nn.ModuleList([step(256, 128, 2), step(128, 32, 4)])
        self.last = nn.Conv3d(32, 8, 3, padding=1)
        nn.init.zeros_(self.last.weight); nn.init.zeros_(self.last.bias)
        self.register_buffer("first", start)

    def forward(self, tokens):
        with torch.autocast("cuda", torch.bfloat16):
            grown = tokens.transpose(1, 2).reshape(len(tokens), -1, COARSE, COARSE, COARSE)
            for step in self.grow:
                grown = checkpoint(step, grown, use_reentrant=False)
        n = grown.shape[-1]
        return self.last(grown.float()).reshape(-1, 2, 2, 2, n, n, n).permute(0, 4, 1, 5, 2, 6, 3).reshape(-1, 2 * n, 2 * n, 2 * n) + self.first


class ShapeTokens(nn.Module):
    def __init__(self, width, layers=3, heads=8):
        super().__init__()
        self.before, self.after = nn.LayerNorm(width), nn.LayerNorm(width)
        self.place = nn.Parameter(torch.randn(COARSE ** 3, width))
        self.layers = nn.ModuleList(nn.TransformerDecoderLayer(width, heads, 4 * width, dropout=0.0, activation="gelu", batch_first=True, norm_first=True) for _ in range(layers))

    def forward(self, codes, memory):
        tokens = self.before(codes)[:, None] + self.place
        for layer in self.layers:
            tokens = checkpoint(self.looked, layer, tokens, memory, use_reentrant=False)
        return self.after(tokens.float())

    @staticmethod
    def looked(layer, tokens, memory):
        with torch.autocast("cuda", torch.bfloat16):
            tokens = tokens + layer._sa_block(layer.norm1(tokens), None, None)
            tokens = tokens + layer._mha_block(layer.norm2(tokens.flatten(0, 1)[None]), memory[None], None, None).reshape_as(tokens)
            return tokens + layer._ff_block(layer.norm3(tokens))


class Said(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.tokens = ShapeTokens(width)
        self.pose, self.still_pose = [nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.GELU(), nn.Linear(width, 13)) for _ in range(2)]
        where = cell_centres()
        self.shape, self.still_shape = Shape(0.3 * (where.norm(dim=-1) - 0.6)), Shape(-0.3 * where[..., 1])
        for pose, start in (self.pose, [0.0, 0, 0]), (self.still_pose, [0, 0.4, 0]):
            nn.init.normal_(pose[-1].weight, std=0.01)
            with torch.no_grad():
                pose[-1].bias.copy_(torch.tensor([1.0, 0, 0, 0, 1, 0, 0, 0, 0, 0, *start]))

    def forward(self, objects, still, memory):
        slots, pose = torch.cat([objects, still[None]]), torch.cat([self.pose(objects), self.still_pose(still)[None]])
        trust = pose[..., 6].softmax(-1)
        codes, log_box = (trust[..., None] * slots).sum(1), (trust[..., None] * pose[..., 7:10]).sum(1)
        tokens = self.tokens(codes, memory)
        fields = ([self.shape(tokens[:-1])] if len(objects) else []) + [self.still_shape(tokens[-1:])]
        return dict(fields=torch.cat(fields), **placed(pose[..., :6], pose[..., 10:], log_box))


def placed(turn, place, log_box):
    boxes = torch.cat([log_box[:-1] + TYPICAL_LOG_BOX, log_box[-1:] + STILL_LOG_BOX]).exp()
    sizes = 2 * boxes.norm(dim=-1)
    distance = (sizes[:-1, None].log() + TYPICAL_LOG_RATIO + place[:-1, :, 2]).exp()
    centres = torch.cat([0.5 * place[:-1, :, :2], torch.ones_like(distance)[..., None]], -1) * distance[..., None]
    return dict(boxes=boxes, sizes=sizes, turns=rotation_from_6d(turn), centres=torch.cat([centres, 0.05 * sizes[-1] * place[-1:]]))


def read_at(fields, where):
    return F.grid_sample(fields[:, None], where.flip(-1).reshape(len(fields), -1, 1, 1, 3), align_corners=False, padding_mode="border").reshape(where.shape[:-1])


def in_box(made, directions, which):
    turns, boxes = made["turns"][:, which], made["boxes"][:, None]
    return torch.einsum("okji,kj->oki", turns, directions) / boxes, torch.einsum("okji,okj->oki", turns, made["centres"][:, which]) / boxes


def gap_along(made, directions, which, depths):
    along, start = in_box(made, directions, which)
    where = along[:, :, None] * depths[..., None] - start[:, :, None]
    kept, share = where.clamp(-1, 1), (made["boxes"] / made["sizes"][:, None])[:, None, None]
    return read_at(made["fields"], kept) + ((where - kept) * share).square().sum(-1).add(1e-12).sqrt()


def span(made, directions, which):
    along, start = in_box(made, directions, which)
    along = torch.where(along.abs() < 1e-6, 1e-6, along)
    ends = torch.stack([(start - ROOM) / along, (start + ROOM) / along])
    near = ends.amin(0).amax(-1).clamp_min(0.001 * made["sizes"][-1])
    return near, ends.amax(0).amin(-1).maximum(near)


def drawn(made, rays, which):
    directions = F.pad(rays, (0, 1), value=1.0)
    at = lambda depth: gap_along(made, directions, which, depth[..., None])[..., 0]
    with torch.no_grad():
        near, far = span(made, directions, which)
        depths = near[..., None] * (far / near)[..., None] ** torch.linspace(0, 1, STEPS, device=rays.device)
        found = gap_along(made, directions, which, depths)
        crosses = (found[..., :-1] > 0) & (found[..., 1:] <= 0)
        hit, first = crosses.any(-1), crosses.float().argmax(-1, keepdim=True)
        start, end = depths.gather(-1, first)[..., 0], depths.gather(-1, first + 1)[..., 0]
        for _ in range(8):
            half = (start + end) / 2
            outside = at(half) > 0
            start, end = torch.where(outside, half, start), torch.where(outside, end, half)
        depth, size = (start + end) / 2, made["sizes"][:, None]
        step = 0.003 * size
        slope = ((at(depth + step) - at(depth - step)) / (2 * step)).minimum(-0.1 / size)
    return torch.where(hit, depth - at(depth) / slope, torch.inf)


def depth_map(made, rays, frames):
    whole, which = rays.repeat(len(frames), 1), frames.repeat_interleave(len(rays))
    nearest = [drawn(made, some, k).min(0) for some, k in zip(whole.split(2304), which.split(2304))]
    return [torch.cat(part).reshape(len(frames), -1) for part in zip(*nearest)]


def as_first_seen(truth):
    first = ((truth["labels"][None] == truth["bodies"][:, None, None, None] + 1).sum((-1, -2)) >= SEEN_CELLS).float().argmax(1)
    fields, diameters, turn = truth["shapes"], truth["diameters"][:, None], truth["turns"][torch.arange(len(first), device=first.device), first]
    turns, cell = truth["turns"] @ turn[:, None].transpose(-1, -2), 2 * HALF / CELLS
    where = HALF * cell_centres().to(turn.device)
    inside = [where[field < cell / 2] @ own.T for field, own in zip(fields, turn)]
    low, high = [torch.stack([end(points, 0).values for points in inside]) for end in (torch.min, torch.max)]
    middle, boxes = (low + high) / 2, (high - low) / 2 + MARGIN
    sizes, wall = 2 * boxes.norm(dim=-1), THINNEST * (2 * boxes / CELLS).square().mean(-1).sqrt()[:, None]
    places = (cell_centres().to(turn.device).reshape(1, -1, 3) * boxes[:, None] + middle[:, None]) @ turn / HALF
    deepest = -F.max_pool3d(-fields[:, None], 5, 1, 2)[:, 0]
    thicker = read_at(fields, places) - (wall + read_at(deepest, places)).clamp_min(0).minimum(wall) - ROUNDED_OFF
    boxes, centres = boxes * diameters, truth["centres"] + torch.einsum("ktij,kj->kti", turns, middle * diameters)
    owner = torch.where((truth["labels"][None] == truth["bodies"][:, None, None, None] + 1).any(0), (truth["labels"][None] == truth["bodies"][:, None, None, None] + 1).float().argmax(0), -1)
    surface, through = observed(turns, centres, boxes, owner, truth["depth"], truth["rays"])
    return truth | dict(shapes=(thicker / sizes[:, None]).reshape(-1, CELLS, CELLS, CELLS), turns=turns, boxes=boxes, sizes=sizes * diameters[:, 0], centres=centres, surface=surface, through=through, slant=slant(truth["depth"], truth["labels"], truth["rays"]))


def observed(turns, centres, boxes, owner, depth, rays):
    n, T = CELLS // BLOCK * 2, len(depth)
    places = cell_centres(n).to(depth.device).reshape(1, -1, 3) * boxes[:, None]
    reach = 2 * boxes.norm(dim=-1)[:, None, None] / n
    here = torch.einsum("ktij,knj->ktni", turns, places) + centres[:, :, None]
    lines = [(line[1:] + line[:-1]) / 2 for line in (rays[0, :, 0], rays[:, 0, 1])]
    lines = [torch.cat([2 * line[:1] - line[1:2], line, 2 * line[-1:] - line[-2:-1]]).contiguous() for line in lines]
    column, row = [torch.bucketize((here[..., k] / here[..., 2].clamp_min(1e-3)).contiguous(), line) - 1 for k, line in enumerate(lines)]
    inside = (here[..., 2] > 0) & (column >= 0) & (column < rays.shape[1]) & (row >= 0) & (row < rays.shape[0])
    column, row, frame = column.clamp(0, rays.shape[1] - 1), row.clamp(0, rays.shape[0] - 1), torch.arange(T, device=depth.device)[None, :, None]
    ahead = here[..., 2] - depth[frame, row, column]
    surface = (inside & (owner[frame, row, column] == torch.arange(len(boxes), device=depth.device)[:, None, None]) & (ahead.abs() < reach)).any(1)
    through = (inside & (depth[frame, row, column] > 0) & (ahead < -reach)).any(1)
    in_blocks = lambda cells, joined: joined(cells.reshape(-1, 1, n, n, n).float())[:, 0] > 0.5
    surface = in_blocks(surface, lambda c: F.max_pool3d(c, 2))
    return surface, ~surface & in_blocks(through, lambda c: -F.max_pool3d(-c, 2))


def slant(depth, labels, rays):
    points = F.pad(rays, (0, 1), value=1.0) * depth[..., None]
    across, down = points[:, 1:-1, 2:] - points[:, 1:-1, :-2], points[:, 2:, 1:-1] - points[:, :-2, 1:-1]
    normal = F.normalize(torch.linalg.cross(across, down), dim=-1)
    still = (labels == 0) & (depth > 0)
    flat = still[:, 1:-1, 1:-1] & still[:, 1:-1, 2:] & still[:, 1:-1, :-2] & still[:, 2:, 1:-1] & still[:, :-2, 1:-1]
    leaning = (normal * F.pad(rays, (0, 1), value=1.0)[1:-1, 1:-1]).sum(-1).abs()
    return F.pad(leaning.masked_fill(~flat, -1), (1, 1, 1, 1), value=-1)


def filled(fields):
    n = CELLS // BLOCK
    blocks = -fields.reshape(-1, n, BLOCK, n, BLOCK, n, BLOCK).permute(0, 1, 3, 5, 2, 4, 6).flatten(4) / SOFT
    return [F.logsigmoid(sign * blocks).logsumexp(-1) - 3 * np.log(BLOCK) for sign in (1, -1)]


def every_cell(blocks):
    return blocks.repeat_interleave(BLOCK, 1).repeat_interleave(BLOCK, 2).repeat_interleave(BLOCK, 3)


def shape_loss(made, true, surface, through):
    near = ((true.abs() < 0.1).float() + 0.1) * every_cell(surface)
    seen = 10 * ((made - true).abs() * near).sum((1, 2, 3)) / near.sum((1, 2, 3)).clamp_min(1)
    (full, empty), (truly_full, truly_empty) = filled(made), filled(true)
    counts = torch.where(through, EMPTY_COUNTS, 1.0) * ~surface
    unlike = truly_full.exp() * (truly_full - full) + truly_empty.exp() * (truly_empty - empty)
    return seen, (unlike * counts).sum((1, 2, 3)) / counts.sum((1, 2, 3)).clamp_min(1)


def with_likely(fields, surface, through):
    return fields - SOFT * np.log(1 / LIKELY - 1) * every_cell(~surface & ~through)


def own_unit(made, truth, objects):
    true = truth["centres"][objects][..., 2]
    seen = truth["seen"][objects] & (true > 0.5)
    return (true[seen].log() - made["centres"][:-1, :, 2][seen].log()).median().exp()


def moves(made):
    turns, shifts = made["turns"], made["centres"]
    into_still = turns[-1].transpose(-1, -2)
    turns, shifts = into_still @ turns, torch.einsum("tij,ktj->kti", into_still, shifts - shifts[-1])
    since = turns @ turns[:, :1].transpose(-1, -2)
    shifts = shifts - torch.einsum("ktij,kj->kti", since, shifts[:, 0])
    first, start = made["turns"][-1, 0], made["centres"][-1, 0]
    since = first @ since @ first.T
    return since[:-1], (torch.einsum("ij,ktj->kti", first, shifts) + start - torch.einsum("ktij,j->kti", since, start))[:-1]


def deepest_before(made, directions, which, depth):
    with torch.no_grad():
        near, far = [end.minimum(0.98 * depth) for end in span(made, directions, which)]
        depths = near[..., None] + (far - near)[..., None] * (torch.arange(STEPS, device=depth.device) + 0.5) / STEPS
        best = depths.gather(-1, gap_along(made, directions, which, depths).argmin(-1, keepdim=True))
    return gap_along(made, directions, which, best)[..., 0]


def camera_loss(made, truth, unit):
    still = ((truth["labels"][0] == 0) & (truth["depth"][0] > 0)).nonzero()
    row, column = still[torch.randint(len(still), (256,), device=still.device)].unbind(1)
    points = F.pad(truth["rays"][row, column], (0, 1), value=1.0) * truth["depth"][0][row, column][:, None]
    true = torch.einsum("tij,nj->tni", truth["camera"][:, :3, :3], points) + truth["camera"][:, None, :3, 3]
    turns, shifts = made["turns"][-1], made["centres"][-1]
    made_points = torch.einsum("tij,nj->tni", turns @ turns[0].T, points / unit - shifts[0]) + shifts[:, None]
    return ((made_points * unit - true).norm(dim=-1) / true.norm(dim=-1).clamp_min(1)).clamp_max(1).mean()


def shape_losses(made, truth, objects, unit):
    depth, labels = truth["depth"] / unit, truth["labels"]
    taught = ~truth["held_out"][objects]
    untaught = torch.isin(labels, truth["bodies"][truth["held_out"]] + 1)
    weight = ~untaught * torch.where(labels > 0, (labels == 0).sum() / (labels > 0).sum().clamp_min(1), 1.0) * (depth > 0)
    chosen = torch.multinomial(weight.flatten(), RAYS, replacement=True)
    which, row, column = chosen // labels[0].numel(), chosen % labels[0].numel() // labels.shape[-1], chosen % labels.shape[-1]
    depth, label, rays = depth[which, row, column], labels[which, row, column], truth["rays"][row, column]
    owners = torch.cat([truth["bodies"][objects] + 1, torch.zeros_like(objects[:1])])
    mine, known = owners[:, None] == label, torch.isin(label, owners)
    directions = F.pad(rays, (0, 1), value=1.0)
    size = made["sizes"][:, None]
    relative = size / torch.where(owners[:, None] > 0, size.detach(), depth)
    at = lambda distance: gap_along(made, directions, which, distance[None, :, None].expand(len(owners), -1, -1))[..., 0] * relative
    behind = size / torch.where(owners[:, None] > 0, size.detach(), torch.where((label > 0) & known, (size.detach() * mine).sum(0), depth))
    averaged = lambda error, chosen: ((error * chosen).sum(1) / chosen.sum(1).clamp_min(1))[chosen.any(1)].mean()
    own = drawn(made, rays, which)[mine]
    hit = own.isfinite()
    off = (own[hit].clamp_min(1e-3).log() - depth.expand_as(mine)[mine][hit].log()).abs().clamp_max(0.3)
    aside = 0.4 * torch.rand_like(depth) - 0.2
    leaning = truth["slant"][which, row, column]
    around = (at(depth * (1 + aside))[-1] + aside * leaning).abs()[leaning >= 0]
    seen_shape, never_seen = shape_loss(made["fields"][:-1], truth["shapes"][objects], truth["surface"][objects], truth["through"][objects])
    return {"surface": averaged(at(depth).abs().clamp_max(1), mine),
            "front": averaged(F.relu(-deepest_before(made, directions, which, depth) * behind).clamp_max(1), known & torch.cat([taught, taught.new_ones(1)])[:, None]),
            "still": 5 * around.clamp_max(1).sum() / max(len(around), 1),
            "drawn": 3 * off.sum() / hit.sum().clamp_min(1),
            "shape": (seen_shape * taught).sum() / taught.sum().clamp_min(1), "never seen": NEVER_SEEN_COUNTS * (never_seen * taught).sum() / taught.sum().clamp_min(1)}


def place_losses(made, truth, objects, unit):
    centres, sizes = truth["centres"][objects], truth["sizes"][objects]
    ahead, far = centres[..., 2] > 0.5, centres[..., 2].clamp_min(0.5)
    counts = ahead * torch.where(truth["seen"][objects], 1.0, HIDDEN)
    each = lambda error: (error * counts).sum() / counts.sum()
    said = made["centres"][:-1]
    return {"object turn": PLACE_COUNTS * each((made["turns"][:-1] - truth["turns"][objects]).square().sum((-1, -2))),
            "size": PLACE_COUNTS * (made["boxes"][:-1].log() - (truth["boxes"][objects] / unit).log()).abs().mean(),
            "distance": 3 * each((said[..., 2].log() - (far / unit).log()).abs()),
            "centre": PLACE_COUNTS * each(((said[..., :2] / said[..., 2:] - centres[..., :2] / far[..., None]).norm(dim=-1) * far / sizes[:, None]).clamp(max=5)),
            "camera": 3 * camera_loss(made, truth, unit)}


def depth_scores(maps, truth, frames):
    true, labels, pi4 = truth["depth"][frames].flatten(1), truth["labels"][frames].flatten(1), truth["pi4_depth"][frames].flatten(1)
    scores = {"holes %": 100 * maps.isinf().float().mean()}
    clear, seen = truth["clear"][:, frames], truth["seen"][:, frames]
    for name, depth in {"drawn": maps.nan_to_num(posinf=maps[maps.isfinite()].max() if maps.isfinite().any() else 1.0), "Pi4": pi4}.items():
        depth = depth * (true / depth)[true > 0].median()
        off = depth.clamp_min(1e-3).log() - true.clamp_min(1e-3).log()
        whole, pixels = [torch.full(clear.shape, torch.nan, device=off.device) for _ in range(2)]
        for b, body in enumerate(truth["bodies"]):
            for k in range(len(frames)):
                own = off[k][(labels[k] == body + 1) & (true[k] > 0)]
                if len(own):
                    whole[b, k], pixels[b, k] = own.median().abs(), own.abs().mean()
        for group, chosen in {"clear": seen & clear, "part hidden": seen & ~clear}.items():
            scores[f"{name} distance % {group}"] = 100 * whole[chosen].nanmean()
            scores[f"{name} pixels % {group}"] = 100 * pixels[chosen].nanmean()
        scores[f"{name} still %"] = 100 * off[(labels == 0) & (true > 0)].abs().mean()
    return scores


def shape_scores(made, truth, objects, unit):
    true, fields, seen = truth["shapes"][objects] < 0, made["fields"][:-1] < 0, truth["seen"][objects]
    apart = (made["fields"][:-1] - truth["shapes"][objects]).abs()
    either = [(f.abs() < 0.5 / CELLS) & every_cell(truth["surface"][objects]) for f in (made["fields"][:-1], truth["shapes"][objects])]
    surface = sum((apart * near).sum((1, 2, 3)) / near.sum((1, 2, 3)).clamp_min(1) for near in either) / 2
    both, new = (fields & true).sum((1, 2, 3)), truth["held_out"][objects]
    alike, covered = both / (fields | true).sum((1, 2, 3)).clamp_min(1), both / true.sum((1, 2, 3)).clamp_min(1)
    never, (guess, share) = ~truth["surface"][objects] & ~truth["through"][objects], [filled(f)[0].exp() for f in (made["fields"][:-1], truth["shapes"][objects])]
    solid = never & (share > 0.5)
    hidden = {"never seen off": (guess - share).abs()[never].mean()} | {f"never seen covered at {least}": (guess > least)[solid].float().mean() for least in (0.5, LIKELY)} | {f"never seen wrongly filled at {least}": (guess > least)[never & (share < 0.1)].float().mean() for least in (0.5, LIKELY)}
    return hidden | {"surface off %": 100 * surface[~new].mean(), "shape IoU": alike[~new].mean(), "shape covered": covered[~new].mean(), "new scans IoU": alike[new].mean(), "new scans covered": covered[new].mean(),
            "object turn deg": degrees(made["turns"][:-1], truth["turns"][objects])[seen].mean(),
            "object never turning deg": degrees(torch.eye(3, device=seen.device).expand_as(truth["turns"][objects]), truth["turns"][objects])[seen].mean(),
            "size %": 100 * (made["boxes"][:-1].log() - (truth["boxes"][objects] / unit).log()).abs().mean()}


def true_shape(path):
    mesh = np.load(path)
    vertices, faces = mesh["vertices"].astype(np.float32), mesh["faces"].astype(np.uint32)
    centre, diameter = (vertices.min(0) + vertices.max(0)) / 2, float(mesh["diameter"])
    scene = o3d.t.geometry.RaycastingScene(nthreads=1)
    scene.add_triangles(o3d.core.Tensor((vertices - centre) / diameter), o3d.core.Tensor(faces))
    field = scene.compute_signed_distance(o3d.core.Tensor((HALF * cell_centres()).numpy()), nthreads=1, nsamples=5).numpy()
    np.savez(SHAPES / path.name, field=field.astype(np.float16), centre=centre, diameter=diameter)


if __name__ == "__main__":
    SHAPES.mkdir(exist_ok=True)
    with ProcessPoolExecutor(8) as pool:
        print(len(list(pool.map(true_shape, sorted(COLOURED.glob("*.npz"))))), "shapes")
