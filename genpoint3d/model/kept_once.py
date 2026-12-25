# box: every object is kept once, on the pixels of the frame where it looks biggest (too big ones cut into tiles), and drawn from there into every frame
import numpy as np
import torch
import torch.nn.functional as F

SAMPLES = 768
NEAREST, FARTHEST = 1.0, 1000.0
THICK = 0.5
CLOSED = 2
BEHIND = 1.02
ROOM = 3
AROUND = 4
SAME_SURFACE = 0.1
CRUMB = 80
NEAR = 20
WIDEST = 5
IN_FRONT = 0.3


def points_in_world(depth, rays, cameras):
    seen = F.pad(rays.permute(0, 2, 3, 1), (0, 1), value=1.0) * depth[..., None]
    return torch.einsum("tji,thwj->thwi", cameras[:, :3, :3], seen - cameras[:, None, None, :3, 3])


# box: cut what is too big into tiles, twice as wide at twice the distance, never a thing that could move; a crumb of a tile is left out
def pieces(labels, world, valid, tile, whole, eyes):
    objects = labels.flatten().unique(return_inverse=True)[1]
    count, points, there = objects.max() + 1, world.flatten(0, 2), valid.flatten()
    ends = [torch.full((count, 3), start, device=points.device).scatter_reduce(0, objects[there, None].expand(-1, 3), points[there], how) for start, how in ((torch.inf, "amin"), (-torch.inf, "amax"))]
    away = torch.stack([(points - eye).norm(dim=1) for eye in eyes]).amin(0)
    level = (away / NEAR).clamp_min(1).log2().floor()
    big = ((ends[1] - ends[0]).amax(1) > tile) & (torch.bincount(objects, whole.flatten().float()) == 0)
    cell = torch.where(big[objects][:, None], torch.cat([(points / (tile * 2 ** level[:, None])).floor(), level[:, None]], 1), 0).long()
    made = torch.cat([objects[:, None], cell], 1).unique(dim=0, return_inverse=True)[1].reshape(labels.shape)
    counts, of = torch.bincount(made[valid], minlength=made.max() + 1), torch.zeros(made.max() + 1, dtype=torch.long, device=made.device).scatter_(0, made.flatten(), objects)
    largest = torch.zeros_like(counts).scatter_reduce(0, of, counts, "amax")[of]
    kept = (counts >= CRUMB) | (counts == largest) & (counts > 0)
    return torch.where(valid & kept[made], (kept.cumsum(0) - 1)[made], -1)


# box: which frame shows each piece biggest
def biggest(piece):
    counts = torch.stack([torch.bincount(one[one >= 0], minlength=piece.max() + 1) for one in piece])
    return counts.argmax(0)


# box: draw the pieces kept in one frame into another, by walking along each pixel's ray to the object the map says is there
def drawn_from(near, kept, thick, focal, middle, turn, shift, rays, sharper, whose, want):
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
        owner, surface = torch.where(inside & (whose[kept[place]] == want[:, None]), kept[place], -1), near[place]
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


# a pixel its own sticker just misses takes the nearest pixel of the same object
def unmissed(front, labels, missed):
    width = labels.shape[2]
    for t in range(len(front)):
        for body in labels[t][missed[t]].unique():
            gone, there = [(m & (labels[t] == body)).flatten().nonzero()[:, 0] for m in (missed[t], front[t].isfinite())]
            if len(there):
                spot = lambda some: torch.stack([some // width, some % width], 1).float()
                nearest = torch.cat([torch.cdist(spot(some), spot(there)).argmin(1) for some in gone.split(2048)])
                front[t].view(-1)[gone] = front[t].flatten()[there[nearest]]
    return front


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


# box: each piece's own sheet, wider than the picture: what its frame sees, then, for what stands still, what only other frames see (past the edge, or behind something)
def sheets(depth, world, piece, owner, rays, homes, wider, whole):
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
    others = (piece >= 0) & ~mine & ~whole
    name, home = piece[others], owner[piece[others]]
    seen = torch.einsum("nij,nj->ni", homes[name, :3, :3], world[others]) + homes[name, :3, 3]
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


# box: put every sticker where it is in each frame (still ones together, each moving thing with its own move) and draw it
def drawn(kept_sheets, thick, focal, middle, rays, cameras, whose, moves, labels, into, sharper):
    _, _, height, width = rays.shape
    front = torch.full((len(into), height * width), torch.inf, device=rays.device)
    movers = whose[(moves[whose] != torch.eye(4, device=rays.device)).flatten(1).any(1)].unique()
    still = ~torch.isin(whose, movers)
    lens_of = lambda t: ((torch.tensor([width - 1, height - 1], device=rays.device) / (rays[t, :, -1, -1] - rays[t, :, 0, 0])), rays[t, :, 0, 0])

    def put(near, kept, f, home, seen_from, place, pixels):
        back = home @ torch.linalg.inv(seen_from)
        made = [drawn_from(near, kept, thick, focal[f], middle[f], back[:3, :3], back[:3, 3], rays[into[place]].flatten(1).T[some], sharper, whose, labels[into[place]].flatten()[some])[0] for some in pixels.split(32768 // sharper)]
        front[place, pixels] = torch.minimum(front[place, pixels], torch.cat(made))

    every = torch.arange(height * width, device=rays.device)
    for near, kept in kept_sheets:
        for f in range(len(near)):
            there = kept[f] >= 0
            stays = torch.where(there & still[kept[f].clamp_min(0)], kept[f], -1)
            for place, t in enumerate(into):
                put(near[f], stays, f, cameras[f], cameras[t], place, every)
            for body in whose[kept[f][there].unique()].unique():
                if body not in movers:
                    continue
                mine = there & (whose[kept[f].clamp_min(0)] == body)
                row, column = mine.nonzero(as_tuple=True)
                points = F.pad((torch.stack([column, row], 1) - middle[f]) / focal[f], (0, 1), value=1.0) / near[f][mine][:, None]
                for place, t in enumerate(into):
                    home, seen_from = cameras[f] @ moves[body, f], cameras[t] @ moves[body, t]
                    go = seen_from @ torch.linalg.inv(home)
                    seen = points @ go[:3, :3].T + go[:3, 3]
                    seen = seen[seen[:, 2] > 0.1]
                    if not len(seen):
                        continue
                    scale, first = lens_of(t)
                    spot = (seen[:, :2] / seen[:, 2:] - first) * scale
                    low, high = (spot.amin(0) - ROOM).floor().long().tolist(), (spot.amax(0) + ROOM).ceil().long().tolist()
                    inside = (every % width >= low[0]) & (every % width <= high[0]) & (every // width >= low[1]) & (every // width <= high[1])
                    if inside.any():
                        put(near[f], torch.where(mine, kept[f], -1), f, home, seen_from, place, inside.nonzero()[:, 0])
    return front.reshape(len(into), height, width)


# box: Draw, as a game engine: every point of every sticker is put where its object is in that frame, and at each pixel the nearest one wins; a point covers as many pixels as it has grown by coming nearer
def nearest_wins(log_depth, at, body, moves, cameras, back, rays, focal, middle, into):
    home, row, column = at
    height, width = rays.shape[2:]
    spots, reach = height * width, WIDEST // 2
    beside = torch.arange(-reach, reach + 1, device=rays.device)
    beside = torch.cartesian_prod(beside, beside)
    here = F.pad(rays[home, :, row, column], (0, 1), value=1.0)

    def seen(some, t):
        go = (cameras[t] @ moves[:, t])[:, None] @ back
        point = here[some] * log_depth[some].exp()[:, None]
        return torch.einsum("nij,nj->ni", go[body[some], home[some], :3, :3], point) + go[body[some], home[some], :3, 3]

    depths, winners = [], []
    for t in into:
        with torch.no_grad():
            point = seen(slice(None), t)
            ahead = (point[:, 2] > IN_FRONT).nonzero()[:, 0]
            point = point[ahead]
            spot, grown = point[:, :2] / point[:, 2:] * focal[t] + middle[t], (log_depth[ahead].exp() / point[:, 2]).clamp(1, WIDEST)
            covered = spot.round()[:, None] + beside
            some, which = (((covered - spot[:, None]).abs() <= grown[:, None, None] / 2).all(-1) & (covered >= 0).all(-1) & (covered[..., 0] < width) & (covered[..., 1] < height)).nonzero(as_tuple=True)
            pixel, away = (covered[some, which, 1] * width + covered[some, which, 0]).long(), point[some, 2]
            nearest = torch.full((spots,), torch.inf, device=rays.device).scatter_reduce(0, pixel, away, "amin")
            top = away == nearest[pixel]
            winner = torch.full((spots,), -1, device=rays.device).index_put((pixel[top],), ahead[some[top]])
        hit = (winner >= 0).nonzero()[:, 0]
        depths.append(torch.full((spots,), torch.inf, device=rays.device).index_put((hit,), seen(winner[hit], t)[:, 2]).reshape(height, width)); winners.append(winner.reshape(height, width))
    return torch.stack(depths), torch.stack(winners)
