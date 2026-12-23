# box: every object is kept once, on the pixels of the frame where it looks biggest (too big ones cut into tiles), and drawn from there into every frame
import argparse

import numpy as np
import torch
import torch.nn.functional as F

from genpoint3d.model.fourd.data import STREET
from genpoint3d.model.fourd.one_brain import on_gpu, street_clip

SAMPLES = 768
NEAREST, FARTHEST = 1.0, 1000.0
THICK = 0.5
CLOSED = 2
BEHIND = 1.02
MOVERS = (0, 1, 2, 4, 5, 6, 7, 13, 14, 22, 36, 47)
AROUND = 4
SAME_SURFACE = 0.1
REASONS = ("out of view there", "hidden there by another", "hidden there by itself", "seen there")


def points_in_world(depth, rays, cameras):
    seen = F.pad(rays.permute(0, 2, 3, 1), (0, 1), value=1.0) * depth[..., None]
    return torch.einsum("tji,thwj->thwi", cameras[:, :3, :3], seen - cameras[:, None, None, :3, 3])


# box: cut what is too big into tiles
def pieces(labels, world, valid, tile):
    objects = labels.flatten().unique(return_inverse=True)[1]
    count, points, there = objects.max() + 1, world.flatten(0, 2), valid.flatten()
    ends = [torch.full((count, 3), start, device=points.device).scatter_reduce(0, objects[there, None].expand(-1, 3), points[there], how) for start, how in ((torch.inf, "amin"), (-torch.inf, "amax"))]
    big = (ends[1] - ends[0]).amax(1) > tile
    cell = torch.where(big[objects][:, None], (points / tile).floor(), 0).long()
    made = torch.cat([objects[:, None], cell], 1).unique(dim=0, return_inverse=True)[1].reshape(labels.shape)
    return torch.where(valid, made, -1)


# box: which frame shows each piece biggest
def biggest(piece):
    counts = torch.stack([torch.bincount(one[one >= 0], minlength=piece.max() + 1) for one in piece])
    return counts.argmax(0)


# box: draw the pieces kept in one frame into another, by walking along each pixel's ray
def drawn_from(near, kept, thick, focal, middle, turn, shift, rays, sharper=1):
    height, width = kept.shape
    steps = torch.linspace(1 / NEAREST, 1 / FARTHEST, sharper * SAMPLES, device=rays.device)
    directions = F.pad(rays, (0, 1), value=1.0) @ turn.T
    near, kept = near.flatten(), kept.flatten()
    at = lambda r, c: (r.clamp(0, height - 1) * width + c.clamp(0, width - 1)).long()

    def met(which, smooth):
        there = directions[:, None] + shift * steps[which][..., None]
        ahead = there[..., 2].clamp_min(1e-6)
        x, y = [there[..., i] / ahead * focal[i] + middle[i] for i in (0, 1)]
        inside = (there[..., 2] > 1e-6) & (x > -0.5) & (x < width - 0.5) & (y > -0.5) & (y < height - 0.5)
        place = at(y.round(), x.round())
        owner, surface = torch.where(inside, kept[place], -1), near[place]
        if smooth:
            total, weights, left, top = 0, 0, x.floor(), y.floor()
            for dy in (0, 1):
                for dx in (0, 1):
                    place = at(top + dy, left + dx)
                    weight = (1 - (x - left - dx).abs()) * (1 - (y - top - dy).abs()) * (kept[place] == owner) * ((near[place] / surface.clamp_min(1e-6)).log().abs() < SAME_SURFACE)
                    total, weights = total + weight * near[place], weights + weight
            surface = torch.where(weights > 0, total / weights.clamp_min(1e-6), surface)
        mine = steps[which] / ahead
        gap = torch.where(owner >= 0, surface - mine, -torch.inf)
        same = owner[:, 1:] == owner[:, :-1]
        smooth_there = (surface[:, 1:].clamp_min(1e-6) / surface[:, :-1].clamp_min(1e-6)).log().abs() < SAME_SURFACE
        away = 1 / mine
        solid = away[:, 1:] - 1 / surface[:, 1:].clamp_min(1e-6) < thick[owner[:, 1:].clamp_min(0)] + (away[:, 1:] - away[:, :-1]).abs()
        return gap, owner, (gap[:, 1:] >= 0) & (gap[:, :-1] < 0) & same & smooth_there, (gap[:, 1:] >= 0) & ~(same & smooth_there) & solid

    _, _, crossed, entered = met(torch.arange(sharper * SAMPLES, device=rays.device)[None], False)
    hit, first = (crossed | entered).any(1), (crossed | entered).float().argmax(1, keepdim=True)
    window = (first + torch.arange(-sharper * AROUND, sharper * AROUND + 2, device=rays.device)).clamp(0, sharper * SAMPLES - 1)
    gap, owner, crossed, entered = met(window, True)
    found, k = (crossed | entered).any(1), (crossed | entered).float().argmax(1, keepdim=True)
    before, after = gap.gather(1, k)[:, 0], gap.gather(1, k + 1)[:, 0]
    share = torch.where(crossed.gather(1, k)[:, 0], before / (before - after), 1.0)
    start, end = steps[window.gather(1, k)[:, 0]], steps[window.gather(1, k + 1)[:, 0]]
    return torch.where(hit & found, 1 / (start + share * (end - start)), torch.inf), torch.where(hit & found, owner.gather(1, k + 1)[:, 0], -1)


# as thick as it is wide, up to THICK
def thickness(depth, piece, owner, focal):
    made = []
    for p, f in enumerate(owner.tolist()):
        rows, columns = (piece[f] == p).nonzero(as_tuple=True)
        across = len(rows) / max(len(rows.unique()), len(columns.unique()), 1)
        made.append(min(THICK, across * depth[f][rows, columns].median().item() / focal[f, 0].item()))
    return torch.tensor(made, device=depth.device)


def lens(rays):
    height, width = rays.shape[2:]
    first, last = rays[:, :, 0, 0], rays[:, :, -1, -1]
    focal = torch.tensor([width - 1, height - 1], device=rays.device) / (last - first)
    return focal, -first * focal


# a hole with the same piece on both sides of it is filled from them
def closed(near, name, seen):
    for _ in range(CLOSED):
        for axis, reach in ((1, 1), (2, 1), (1, 2), (2, 2)):
            for back in range(1, reach + 1):
                before, after = [(near.roll(k, axis), name.roll(k, axis)) for k in (back, back - reach - 1)]
                fill = (name < 0) & (before[1] >= 0) & (before[1] == after[1]) & (seen != before[1])
                near, name = torch.where(fill, (before[0] + after[0]) / 2, near), torch.where(fill, before[1], name)
    return near, name


# box: each piece's own sheet, wider than the picture: what its frame sees, then what only other frames see (past the edge, or behind something)
def sheets(depth, world, piece, owner, rays, cameras, wider, filled):
    T, height, width = piece.shape
    pad = [int(wider * n) for n in (height, width)]
    size = (height + 2 * pad[0], width + 2 * pad[1])
    focal, middle = lens(rays)
    middle = middle + torch.tensor([pad[1], pad[0]], device=rays.device)
    frames = torch.arange(T, device=rays.device)[:, None, None]
    mine = (piece >= 0) & (owner[piece.clamp_min(0)] == frames)
    near, kept = torch.zeros(T, *size, device=rays.device), torch.full((T, *size), -1, device=rays.device)
    inner = np.s_[:, pad[0]:pad[0] + height, pad[1]:pad[1] + width]
    clear_to = torch.full_like(near, torch.inf)
    clear_to[inner] = torch.where(depth > 0, 1 / depth.clamp_min(1e-3), 0) * BEHIND
    near[inner], kept[inner] = torch.where(mine, 1 / depth.clamp_min(1e-3), 0), torch.where(mine, piece, -1)
    if not filled:
        return [(near, kept)], focal, middle
    others = (piece >= 0) & ~mine
    name, home = piece[others], owner[piece[others]]
    seen = torch.einsum("nij,nj->ni", cameras[home, :3, :3], world[others]) + cameras[home, :3, 3]
    ahead = seen[:, 2] > 0.1
    name, home, seen = name[ahead], home[ahead], seen[ahead]
    column, row = (seen[:, :2] / seen[:, 2:] * focal[home] + middle[home]).round().long().unbind(1)
    more_near, more_kept = torch.zeros_like(near).flatten(), torch.full_like(kept, -1).flatten()
    inside = (column >= 0) & (column < size[1]) & (row >= 0) & (row < size[0])
    place, value, name = ((home * size[0] + row) * size[1] + column)[inside], (1 / seen[:, 2])[inside], name[inside]
    new = (kept.flatten()[place] != name) & (value < clear_to.flatten()[place])
    place, value, name = place[new], value[new], name[new]
    more_near.scatter_reduce_(0, place, value, "amax")
    top = value == more_near[place]
    more_kept[place[top]] = name[top]
    more_near, more_kept = closed(more_near.reshape(near.shape), more_kept.reshape(kept.shape), kept)
    more_kept = torch.where(more_near < clear_to, more_kept, -1)
    return [(near, kept), (more_near, more_kept)], focal, middle


def drawn(kept_sheets, thick, focal, middle, rays, cameras, into=None, sharper=1):
    T, _, height, width = rays.shape
    into = range(T) if into is None else into
    front, whose = torch.full((len(into), height, width), torch.inf, device=rays.device), torch.full((len(into), height, width), -1, device=rays.device)
    for near, kept in kept_sheets:
        for f in range(T):
            for place, t in enumerate(into):
                turn = cameras[f, :3, :3] @ cameras[t, :3, :3].T
                shift = cameras[f, :3, 3] - turn @ cameras[t, :3, 3]
                made, name = zip(*[drawn_from(near[f], kept[f], thick, focal[f], middle[f], turn, shift, some, sharper) for some in rays[t].flatten(1).T.split(32768 // sharper)])
                made, name = torch.cat(made).reshape(height, width), torch.cat(name).reshape(height, width)
                nearer = made < front[place]
                front[place], whose[place] = torch.where(nearer, made, front[place]), torch.where(nearer, name, whose[place])
    return front, whose


# an object moves when its own points, put where its biggest frame should see them, are not there
def moving(b, world, valid):
    objects, places = b["labels"].unique(return_inverse=True)
    whole = torch.where(valid, places, -1)
    owner = biggest(whole)
    why = reason(world, b["depth"], whole, owner, b["world_to_camera"], b["rays"])
    away = valid & (owner[places] != torch.arange(len(places), device=places.device)[:, None, None])
    agrees = right_there(world, b["depth"], whole, owner, b["world_to_camera"], b["rays"])
    share = lambda m: torch.bincount(places[m], minlength=len(objects))
    share_right, enough = share(away & agrees) / share(away & (why > 0)).clamp_min(1), share(away & (why > 0)) >= 50
    can = torch.isin(b["kinds"][objects], torch.tensor(MOVERS, device=places.device))
    return (can & enough & (share_right < 0.85))[places] & valid


# why a pixel can be missing: could its surface be seen at all in the frame its piece was kept from?
def seen_at_home(world, depth, piece, owner, cameras, rays):
    T, height, width = piece.shape
    there = owner[piece.clamp_min(0)]
    seen = torch.einsum("thwij,thwj->thwi", cameras[there][..., :3, :3], world) + cameras[there][..., :3, 3]
    focal, middle = lens(rays)
    column, row = (seen[..., :2] / seen[..., 2:].clamp_min(1e-6) * focal[there] + middle[there]).round().long().unbind(-1)
    out = (seen[..., 2] < 0.1) | (column < 0) | (column >= width) | (row < 0) | (row >= height)
    row, column = row.clamp(0, height - 1), column.clamp(0, width - 1)
    return out, piece[there, row, column] == piece, depth[there, row, column] / seen[..., 2].clamp_min(1e-6)


def reason(*known):
    out, same, ratio = seen_at_home(*known)
    return torch.where(out, 0, torch.where(~same, 1, torch.where(ratio < 0.95, 2, 3)))


def right_there(*known):
    out, same, ratio = seen_at_home(*known)
    return ~out & same & ((ratio - 1).abs() < 0.03)


# the most this way of keeping things can reach: every true value put in, every frame drawn back
@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--clips", nargs="+", default=sorted(f.name.split(".")[0] for f in STREET.glob("*.clip.npz")))
    p.add_argument("--tiles", type=float, nargs="+", default=[4, 8, 16, 1e6]); p.add_argument("--wider", type=float, default=0.5); p.add_argument("--filled", type=int, nargs="+", default=[0, 1]); p.add_argument("--picture"); p.add_argument("--given", type=int, default=6)
    args = p.parse_args()
    given = np.linspace(0, 19, args.given).round().astype(int)
    for name in args.clips:
        b = on_gpu(street_clip(name, given, given))
        valid, cameras = b["depth"] > 0, b["world_to_camera"]
        world, kinds = points_in_world(b["depth"], b["rays"], cameras), b["kinds"][b["labels"]]
        moved = (torch.linalg.inv(cameras)[-1, :3, 3] - torch.linalg.inv(cameras)[0, :3, 3]).norm().item()
        runs = moving(b, world, valid)
        print(f"{name}: {runs.sum() / valid.sum():.3f} of the pixels are on moving things, kinds {b['kinds'][b['labels'][runs].unique()].unique().tolist()}, left out")
        valid = valid & ~runs
        for tile, filled in [(tile, filled) for tile in args.tiles for filled in args.filled]:
            piece = pieces(b["labels"], world, valid, tile)
            owner = biggest(piece)
            kept, focal, middle = sheets(b["depth"], world, piece, owner, b["rays"], cameras, args.wider if filled else 0, filled)
            made, whose = drawn(kept, thickness(b["depth"], piece, owner, focal), focal, middle, b["rays"], cameras)
            off = (made.log() - b["depth"].clamp_min(1e-3).log()).abs()
            around = F.unfold(torch.where(valid, b["depth"], 0)[:, None], 3, padding=1).reshape(len(piece), 9, *piece.shape[1:]).clamp_min(1e-3).log()
            by_one = ((made.clamp(1e-3, 1e6).log()[:, None] - around).abs().amin(1) < 0.05)[valid].float().mean().item()
            home = (owner[piece.clamp_min(0)] == torch.arange(len(piece), device=piece.device)[:, None, None]) & valid
            away = valid & ~home
            right = lambda m, bar: (off[m] < bar).float().mean().item()
            print(f"{name} {tuple(valid.shape)} camera {moved:.0f} m, tile {tile:g}, {'sheets filled in' if filled else 'one frame only'}: {len(owner)} pieces, {(torch.bincount(piece[valid]) < 100).sum().item()} under 100 px; within 5% all {right(valid, 0.05):.3f}, own frame {right(home, 0.05):.3f}, other frames {right(away, 0.05):.3f} (within 2% {right(away, 0.02):.3f}); all if one pixel off is fine {by_one:.3f}; nothing drawn {(made[away] == torch.inf).float().mean():.3f}, too near {((made.log() - b['depth'].clamp_min(1e-3).log())[away] < -0.05).float().mean():.3f}", flush=True)
            why = reason(world, b["depth"], piece, owner, cameras, b["rays"])
            print("  other frames, share and right:", ", ".join(f"{r} {((why == i) & away).sum() / away.sum():.3f} {right((why == i) & away, 0.05):.2f}" for i, r in enumerate(REASONS)), flush=True)
        if args.picture:
            np.savez(args.picture, rgb=np.load(STREET / f"{name}.rgb.npy")[given], made=made.cpu(), true=b["depth"].cpu(), valid=valid.cpu(), kinds=kinds.cpu(), away=away.cpu())
        bad = [(k.item(), (away & (kinds == k)).sum().item() / away.sum().item(), right(away & (kinds == k), 0.05)) for k in kinds[away].unique()]
        print("  kind, share, right:", ", ".join(f"{k} {s:.3f} {r:.2f}" for k, s, r in sorted(bad, key=lambda x: -x[1] * (1 - x[2]))[:10]), flush=True)


if __name__ == "__main__":
    main()
