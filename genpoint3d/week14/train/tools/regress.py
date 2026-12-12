from dataclasses import dataclass
from itertools import groupby
from typing import Callable, Optional

import torch
from torch import nn

from genpoint3d.data.traj_scale import GRAVITY_REF
from genpoint3d.week14.train.tools.batch import whole_frames
from genpoint3d.week14.train.tools.kabsch import MIN_POSE_POINTS, misfit, robust_kabsch, turn_matrix, turn_vector
from genpoint3d.week14.train.tools.likeness import SAME, likeness
from genpoint3d.week14.train.tools.visibility import visibility_error


def _windows(T: int, window: int, overlap: int) -> list[tuple[int, int]]:
    if not window or window >= T:
        return [(0, T)]
    out, start = [], 0
    while True:
        start = min(start, T - window)
        out.append((start, start + window))
        if start + window >= T:
            return out
        start += window - overlap


def _cut(t: Optional[torch.Tensor], start: int, end: int) -> Optional[torch.Tensor]:
    return None if t is None else t[:, start:end]


def _reach(g: torch.Tensor, done: int, end: int) -> torch.Tensor:
    if done == 0 or done >= end:
        return g
    last = g[:, done - 1:done]
    speed = last - g[:, done - 2:done - 1] if done >= 2 else torch.zeros_like(last)
    k = torch.arange(1, end - done + 1, device=g.device, dtype=g.dtype)[None, :, None, None]
    return torch.cat([g[:, :done], last + k * speed, g[:, end:]], dim=1)


def _reach_back(g: torch.Tensor, first: torch.Tensor, start: int) -> torch.Tensor:
    T = g.shape[1]
    f = first.clamp(max=T - 1)
    at = lambda i: g.gather(1, i[:, None, :, None].expand(-1, 1, -1, 3))
    p0 = at(f)
    speed = torch.where((first + 1 < T)[:, None, :, None], at((f + 1).clamp(max=T - 1)) - p0, torch.zeros_like(p0))
    t = torch.arange(T, device=g.device)[None, :, None]
    fill = (t >= start) & (t < first[:, None]) & (first < T)[:, None]
    back = (first[:, None] - t).to(g.dtype)[..., None]
    return torch.where(fill[..., None], p0 - back * speed, g)


def _corrected(out: torch.Tensor, q: torch.Tensor, ray: torch.Tensor) -> torch.Tensor:
    t = torch.arange(out.shape[1], device=out.device)[None, :, None]
    along = (out * ray[:, None]).sum(-1, keepdim=True) * ray[:, None].to(out.dtype)
    return torch.where((t == q[:, None])[..., None], along, out)


def _rays(cond: dict, anchor: torch.Tensor) -> torch.Tensor:
    q = cond["query_t"]
    P = cond["fine_proj"].float().gather(1, q[..., None, None].expand(-1, -1, 3, 4))
    centre = -torch.linalg.solve(P[..., :3], P[..., 3:])[..., 0]
    return torch.nn.functional.normalize(anchor.float() - centre, dim=-1)


def _handed_over(cond: dict) -> torch.Tensor:
    q, view = cond["query_t"], cond.get("visual_mask")
    if view is None:
        return torch.ones_like(q, dtype=torch.bool)
    return whole_frames(view).gather(1, q)


def _window_points(q: torch.Tensor, seen: torch.Tensor, start: int, end: int, every: bool):
    inside = (q >= start) & (q < end)
    alive = seen if every else seen & (q < end)
    at = torch.where(inside, q - start, torch.full_like(q, -1))
    return alive, at


def objects(groups: torch.Tensor, member: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    B, N, _ = groups.shape
    g = groups.float()
    a = likeness(g[:, :, None], g[:, None]) * (member[:, :, None] & member[:, None, :])
    which = torch.full((B, N), -1, dtype=torch.long, device=groups.device)
    rows = [[] for _ in range(B)]
    for b in range(B):
        free = member[b].clone()
        while free.any():
            seed = int(torch.nonzero(free)[0])
            take = free & (a[b, seed] > SAME)
            take[seed] = True
            free &= ~take
            if take.sum() >= MIN_POSE_POINTS:
                which[b, take] = len(rows[b])
                rows[b].append(a[b, seed] * take)
    weight = torch.zeros(B, max(max(len(r) for r in rows), 1), N, device=groups.device)
    for b, r in enumerate(rows):
        if r:
            weight[b, :len(r)] = torch.stack(r)
    return weight, which


def _carried(R: torch.Tensor, shift: torch.Tensor, good: torch.Tensor, centre: torch.Tensor,
             fall: Optional[torch.Tensor], noise: torch.Tensor,
             radius: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B, T, K = good.shape
    t = torch.arange(T, device=R.device)[None, :, None]
    last = torch.where(good, t, -1).cummax(1).values
    nxt = torch.where(good, t, T).flip(1).cummin(1).values.flip(1)
    before = torch.cat([torch.full_like(last[:, :1], -1), last[:, :-1]], 1)
    after = torch.cat([nxt[:, 1:], torch.full_like(nxt[:, :1], T)], 1)
    at = lambda x, i: x.gather(1, i.clamp(0, T - 1).reshape(B, T, K, *([1] * (x.dim() - 3))).expand_as(x))
    C = (R @ centre[:, None, :, :, None])[..., 0] + shift

    def from_side(ref: torch.Tensor, away: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        partner = at(away, ref)
        third = at(away, partner)
        two = (partner >= 0) & (partner < T)
        three = two & (third >= 0) & (third < T)
        Cr, Cp, C3, Rr = at(C, ref), at(C, partner), at(C, third), at(R, ref)
        tr, tp, t3 = ref.float(), partner.float(), third.float()
        dt = torch.where(two, tr - tp, torch.ones_like(tr))[..., None]
        spin = turn_vector(Rr @ at(R, partner).transpose(-1, -2)) / dt
        acc = torch.zeros_like(C)
        if fall is not None:
            g = fall[:, None, None].expand_as(C)
            gap = lambda a, b: torch.where(three, a - b, torch.ones_like(a))[..., None]
            second = 2 * ((C3 - Cp) / gap(t3, tp) - (Cp - Cr) / gap(tp, tr)) / gap(t3, tr)
            free = three & ((second * g).sum(-1) > 0.5 * (g * g).sum(-1))
            acc = torch.where(free[..., None], g, acc)
        speed = (Cr - Cp) / dt + acc * (tr - (tr + tp) / 2)[..., None]
        bar = 2 * (at(noise, ref) + at(noise, partner))
        moves = two & ((Cr - Cp).norm(dim=-1) > bar)
        turns = two & ((spin * dt).norm(dim=-1) * radius[:, None] > bar)
        speed, spin = speed * moves[..., None], spin * turns[..., None]
        k = (t - ref).float()[..., None]
        return turn_matrix(spin * k) @ Rr, Cr + speed * k + 0.5 * acc * k * k

    (Rf, Cf), (Rb, Cb) = from_side(last, before), from_side(nxt, after)
    fwd, bwd = last >= 0, nxt < T
    gap = fwd & bwd & ~good
    apart = torch.where(gap, (Cf - Cb).norm(dim=-1), torch.full_like(Cf[..., 0], float("inf")))
    start = last.clamp_min(0)
    nearest = torch.full_like(apart, float("inf")).scatter_reduce(1, start, apart, "amin").gather(1, start)
    met = torch.where(gap & (apart <= nearest), t, -1).cummax(1).values
    met = torch.cat([torch.full_like(met[:, :1], -1), met[:, :-1]], 1)
    late = (gap & (met > last)) | ~fwd
    Rt = torch.where(late[..., None, None], Rb, Rf)
    Ct = torch.where(late[..., None], Cb, Cf)
    return Rt, Ct - (Rt @ centre[:, None, :, :, None])[..., 0], fwd | bwd


@dataclass
class Bodies:
    which: torch.Tensor
    joined: torch.Tensor
    shape: torch.Tensor
    centre: torch.Tensor
    turn: torch.Tensor
    shift: torch.Tensor
    fitted: torch.Tensor
    placed: torch.Tensor


def object_places(pos: torch.Tensor, q: torch.Tensor, groups: torch.Tensor, member: torch.Tensor,
                  seen: torch.Tensor, robust: int = 0, fresh: float = 0.0, tips: Optional[torch.Tensor] = None,
                  fall: Optional[torch.Tensor] = None, passes: int = 12,
                  play: Optional[Callable] = None) -> tuple[torch.Tensor, torch.Tensor, Bodies]:
    B, T, N, _ = pos.shape
    dev = pos.device
    with torch.autocast(device_type=dev.type, enabled=False):
        pos, seen = pos.float(), seen.float()
        weight, which = objects(groups, member)
        on, mine = weight > 0, which.clamp_min(0)
        b, n, t = torch.arange(B, device=dev)[:, None], torch.arange(N, device=dev)[None], torch.arange(T, device=dev)
        per_point = lambda x: x.gather(2, mine.reshape(B, 1, N, *([1] * (x.dim() - 3))).expand(B, T, N, *x.shape[3:]))
        first = torch.where(on, q[:, None], T).kthvalue(min(MIN_POSE_POINTS, N), -1).values
        q = torch.where(which >= 0, torch.maximum(q, first.gather(1, mine)), q)
        qc = q.clamp(max=T - 1)
        at_query = lambda x: x[b, qc, n]
        start = (which >= 0) & (q == first.gather(1, mine)) & (q < T)
        backs = ((t[None, :, None] > q[:, None]) | ((t[None, :, None] == q[:, None]) & start[:, None])) \
            & (which >= 0)[:, None]
        joined, shape, given_at = start, at_query(pos), at_query(pos)
        turn = None
        for _ in range(passes):
            w = seen * backs * joined[:, None]
            if fresh and turn is not None:
                cos = (((turn * at_query(turn)[:, None]).sum((-1, -2)) - 1) / 2).clamp(-1, 1)
                w = w / (1 + torch.rad2deg(torch.acos(cos)) / fresh).pow(2)
            wk = weight[:, None] * w[:, :, None]
            Rk, msk, mdk, _ = robust_kabsch(wk, shape[:, None, None], pos[:, :, None], robust)
            Rk = Rk.detach()
            count = (on[:, None] & (backs & joined[:, None])[:, :, None]).float().mul(seen[:, :, None]).sum(-1)
            ok = count >= MIN_POSE_POINTS
            R, ms, md, ok_n = per_point(Rk), per_point(msk), per_point(mdk), per_point(ok)
            last = torch.where(ok_n, t[None, :, None], -1).cummax(1).values.clamp_min(0)
            turn = R.gather(1, last[..., None, None].expand_as(R))
            joins = (which >= 0) & (q < T) & at_query(ok_n) & ~start
            back = (at_query(R).transpose(-1, -2) @ (given_at - at_query(md))[..., None])[..., 0] + at_query(ms)
            placed = torch.where(joins[..., None], back.detach(), shape)
            grew, moved = (joins & ~joined).any(), (placed - shape).norm(dim=-1).max()
            shape, joined = placed, joined | joins
            if not grew and moved < 1e-4:
                break
        shift = mdk - (Rk @ msk[..., None])[..., 0]
        body = weight * joined[:, None]
        middle = torch.einsum("bkn,bnc->bkc", body, shape) / body.sum(-1, keepdim=True).clamp_min(1e-6)
        centre = middle
        if tips is not None:
            inside = (R.transpose(-1, -2) @ (tips.float() - per_point(shift))[..., None])[..., 0]
            w = body[:, None] * (seen * ok_n)[:, :, None]
            total = w.sum((1, 3))[..., None]
            said = torch.einsum("btkn,btnc->bkc", w, inside) / total.clamp_min(1e-6)
            centre = torch.where(total > 0, said, centre)
        off = misfit(Rk, msk, mdk, shape[:, None, None], pos[:, :, None]).detach()
        backing = wk.sum(-1).pow(2) / wk.pow(2).sum(-1).clamp_min(1e-12)
        noise = ((wk * off * off).sum(-1) / wk.sum(-1).clamp_min(1e-6)).sqrt() / backing.clamp_min(1).sqrt()
        spread = (shape[:, None] - middle[:, :, None]).pow(2).sum(-1)
        radius = ((body * spread).sum(-1) / body.sum(-1).clamp_min(1e-6)).sqrt()
        carry = play or (lambda *fit: _carried(*fit[:7]))
        Rc, shiftc, has = carry(Rk, shift, ok, centre, fall, noise, radius, shape, body)
        placed = joined[:, None] & per_point(has)
        out = torch.where(placed[..., None], (per_point(Rc) @ shape[:, None, :, :, None])[..., 0] + per_point(shiftc), pos)
        return out, per_point(count) * placed, Bodies(which, joined, shape, centre, Rc, shiftc, ok, has)


def object_proposal(pos: torch.Tensor, q: torch.Tensor, groups: torch.Tensor, member: torch.Tensor,
                    seen: torch.Tensor, start: int, end: int, robust: int = 0, fresh: float = 0.0,
                    tips: Optional[torch.Tensor] = None, fall: Optional[torch.Tensor] = None) -> torch.Tensor:
    places, support, _ = object_places(pos, q, groups, member, seen, robust, fresh, tips, fall)
    off = (places - pos.float())[:, start:end]
    s = support[:, start:end, :, None]
    return torch.cat([off, s / (s + 1)], -1)


def _schedule(schedule: str) -> list[tuple[str, int]]:
    if not schedule or set(schedule) - {"f", "b"} or schedule[0] != "f":
        raise ValueError(f"a schedule is f and b, starting with f: {schedule!r}")
    return [(c, len(list(run))) for c, run in groupby(schedule)]


def _clock(i: int, rounds: int, B: int, device) -> torch.Tensor:
    return torch.full((B,), i / (rounds - 1) if rounds > 1 else 1.0, device=device)


@dataclass
class _Round:
    i: int
    start: int
    end: int
    g: torch.Tensor
    logits: Optional[torch.Tensor]
    groups: Optional[torch.Tensor]
    alive: torch.Tensor
    down: torch.Tensor
    arrow: Optional[torch.Tensor]


class Sweeps:
    def __init__(self, model: nn.Module, anchor: torch.Tensor, T: int, schedule: str,
                 window: int, overlap: int, cond: dict) -> None:
        self.model, self.anchor, self.cond = model, anchor, cond
        self.plan = _schedule(schedule)
        self.R = sum(n for _, n in self.plan)
        self.spans = _windows(T, window, overlap)
        B, N = anchor.shape[:2]
        self.whole = torch.zeros(B, T, N, 3, device=anchor.device)
        self.vis = torch.zeros(B, T, N, device=anchor.device)
        self.looked = torch.zeros(B, T, N, dtype=torch.bool, device=anchor.device)
        self.groups = None
        self.arrow = torch.zeros(B, T, N, 3, device=anchor.device)
        self.seen = _handed_over(cond)
        self.rays = _rays(cond, anchor)
        self.known = torch.zeros(B, N, dtype=torch.bool, device=anchor.device)
        self.first = torch.full((B, N), T, dtype=torch.long, device=anchor.device)
        self.told = cond["down_known"]
        self.down = cond["down"].float()
        self.down_known = self.told

    def belief(self) -> torch.Tensor:
        view = self.cond.get("visual_mask")
        shown = 1.0 if view is None else view.flatten(-2).any(-1)[..., None]
        return torch.sigmoid(self.vis) * self.looked * shown

    def fall(self) -> torch.Tensor:
        return self.cond["gravity"].float()[:, None] * GRAVITY_REF * self.down

    def tips(self, guess: torch.Tensor) -> torch.Tensor:
        return self.model.lookup_pos(guess + self.arrow, self.anchor)

    def proposal(self, g: torch.Tensor, groups: torch.Tensor, start: int, end: int) -> torch.Tensor:
        guess = torch.cat([self.whole[:, :start], g, self.whole[:, end:]], 1)
        return object_proposal(**self.fit_inputs(guess, groups), start=start, end=end)

    def fit_inputs(self, guess: torch.Tensor, groups: torch.Tensor) -> dict:
        m = self.model
        return dict(pos=m.lookup_pos(guess, self.anchor), q=self.cond["query_t"], groups=groups,
                    member=self.seen & self.known, seen=self.belief(), robust=m.fit_robust, fresh=m.fit_fresh,
                    tips=self.tips(guess), fall=self.fall())

    def __iter__(self):
        model, anchor = self.model, self.anchor
        B, N = anchor.shape[:2]
        dev = anchor.device
        done = r0 = 0
        for sweep, n in self.plan:
            back = sweep == "b"
            for start, end in (reversed(self.spans) if back else self.spans):
                self.whole = _reach_back(self.whole, self.first, start) if back else _reach(self.whole, done, end)
                g = self.whole[:, start:end]
                alive, at = _window_points(self.cond["query_t"], self.seen, start, end, every=back or r0 > 0)
                frames = None if len(self.spans) == 1 else (start, end)
                before = self.whole[:, start - 1:start] if start else None
                for i in range(r0, r0 + n):
                    vis = self.vis[:, start:end]
                    rigid = None
                    if self.groups is not None:
                        with torch.no_grad():
                            rigid = self.proposal(g.detach(), self.groups, start, end)
                    step, logits, emb, down, arrow = model(
                        g.detach(), _clock(i, self.R, B, dev), anchor, alive=alive, vis_prev=vis,
                        group_prev=self.groups, group_known=self.known, frames=frames, x_before=before,
                        rigid=rigid, **{**self.cond, "down": self.down, "down_known": self.down_known})
                    self.down = torch.where(self.told[:, None], self.down, down.detach())
                    self.down_known = torch.ones_like(self.told)
                    kept = self.groups if self.groups is not None else torch.zeros_like(emb)
                    self.groups = torch.where(alive[..., None], emb.detach(), kept)
                    self.known = self.known | alive
                    self.vis[:, start:end] = torch.where(alive[:, None], logits.detach(), self.vis[:, start:end])
                    self.looked[:, start:end] |= alive[:, None]
                    self.arrow[:, start:end] = torch.where(alive[:, None, :, None], arrow.detach().float(),
                                                           self.arrow[:, start:end])
                    own = g.detach() + _corrected(step, at, self.rays)
                    g = torch.where(alive[:, None, :, None], own, g.detach())
                    yield _Round(i, start, end, g, logits, emb, alive, down, arrow)
                self.whole = torch.cat([self.whole[:, :start], g.detach(), self.whole[:, end:]], dim=1)
                self.first = torch.where(alive, self.first.clamp(max=start), self.first)
                if not back:
                    done = end
            r0 += n


def _error(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor,
           weight: Optional[torch.Tensor]) -> torch.Tensor:
    err = (pred - target).norm(dim=-1)
    w = mask.float()
    if weight is not None:
        w = w * weight
    return (err * w).sum() / w.sum().clamp(min=1e-8)


def _motion_error(g, x1, mask, weight):
    s = x1.shape[1] - 1
    w = None if weight is None else (weight[:, :-1] + weight[:, 1:]) / 2
    return _error(g.diff(dim=1) * s, x1.diff(dim=1) * s, mask[:, 1:] & mask[:, :-1], w)


def _rigid_error(g, x1, idx, ok):
    B, T, N, _ = g.shape
    k = idx.shape[-1]
    e = g - x1
    mate = e.gather(2, idx.reshape(B, 1, N * k, 1).expand(B, T, N * k, 3)).reshape(B, T, N, k, 3)
    err = (e[:, :, :, None] - mate).norm(dim=-1)
    w = ok[:, None].to(err.dtype).expand_as(err)
    return (err * w).sum() / w.sum().clamp(min=1e-8)


def _angle(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    sin = torch.linalg.cross(a, b).pow(2).sum(-1).add(1e-12).sqrt()
    return torch.atan2(sin, (a * b).sum(-1))


def _group_error(emb: torch.Tensor, idx: torch.Tensor, same: torch.Tensor, alive: torch.Tensor) -> torch.Tensor:
    v = emb.float()
    B, N, m = idx.shape
    vj = v.gather(1, idx.reshape(B, N * m, 1).expand(B, N * m, v.shape[-1])).view(B, N, m, -1)
    a = likeness(v[:, :, None], vj).clamp(1e-4, 1 - 1e-4)
    off = alive[:, :, None] & alive.gather(1, idx.flatten(1)).view(B, N, m)
    pos, neg = same & off, ~same & off
    p = -(a.log() * pos).sum() / pos.sum().clamp_min(1)
    n = -((1 - a).log() * neg).sum() / neg.sum().clamp_min(1)
    return (p + n) / 2


def regress_loss(
    model: nn.Module,
    x1: torch.Tensor,
    anchor: torch.Tensor,
    mask: torch.Tensor,
    weight: Optional[torch.Tensor] = None,
    gamma: float = 0.8,
    backward: Optional[float] = None,
    visible: Optional[torch.Tensor] = None,
    vis_weight: float = 0.0,
    vel_weight: float = 0.0,
    pairs: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
    rigid_weight: float = 0.0,
    groups: Optional[Callable[[int, int], tuple[torch.Tensor, torch.Tensor]]] = None,
    group_weight: float = 0.0,
    down_true: Optional[torch.Tensor] = None,
    down_scored: Optional[torch.Tensor] = None,
    down_weight: float = 0.0,
    centre_true: Optional[torch.Tensor] = None,
    centre_known: Optional[torch.Tensor] = None,
    centre_weight: float = 0.0,
    window: int = 0,
    overlap: int = 0,
    schedule: str = "",
    **cond,
) -> tuple[torch.Tensor, dict]:
    run = Sweeps(model, anchor, x1.shape[1], schedule, window, overlap, cond)
    w = [gamma ** (run.R - 1 - i) for i in range(run.R)]
    w = [v / sum(w) for v in w]
    share = 1 / len(run.spans)
    total = vis_total = centre_total = x1.new_zeros(())
    for r in run:
        g, x1_w = r.g, x1[:, r.start:r.end]
        keep = r.alive[:, None].expand(-1, g.shape[1], -1)
        mask_w, weight_w = _cut(mask, r.start, r.end) & keep, _cut(weight, r.start, r.end)
        loss = w[r.i] * _error(g, x1_w, mask_w, weight_w)
        if vel_weight:
            loss = loss + w[r.i] * vel_weight * _motion_error(g, x1_w, mask_w, weight_w)
        if rigid_weight:
            idx, ok = pairs
            ok_w = ok & r.alive[:, :, None] & r.alive.gather(1, idx.flatten(1)).view_as(idx)
            loss = loss + w[r.i] * rigid_weight * _rigid_error(g, x1_w, idx, ok_w)
        if group_weight:
            loss = loss + w[r.i] * group_weight * _group_error(r.groups, *groups(r.start, r.end), r.alive)
        if centre_weight:
            known = centre_known[:, None] & keep
            centre = w[r.i] * centre_weight * _error(g.detach() + r.arrow.float(), centre_true[:, r.start:r.end], known,
                                                     None)
            centre_total = centre_total + share * centre.detach()
            loss = loss + centre
        if down_weight and down_scored.any():
            off = _angle(r.down, down_true.float())
            loss = loss + w[r.i] * down_weight * (off * down_scored).sum() / down_scored.sum()
        loss = share * loss
        vis_loss = x1.new_zeros(())
        if visible is not None:
            vis_loss = share * w[r.i] * visibility_error(r.logits, _cut(visible, r.start, r.end), r.alive)
        if backward is not None:
            with torch.autocast(device_type=x1.device.type, enabled=False):
                ((loss + vis_weight * vis_loss) * backward).backward()
            loss, vis_loss = loss.detach(), vis_loss.detach()
        total = total + loss
        vis_total = vis_total + vis_loss
    if backward is None:
        total = total + vis_weight * vis_total
    return total, {"loss": total.detach(), "visibility": vis_total.detach(), "tracks": run.whole,
                   "logits": run.vis, "groups": run.groups, "down": run.down,
                   "arrows": run.arrow, "centre": centre_total,
                   "fit": run.fit_inputs(run.whole, run.groups)}


@torch.no_grad()
def refine(model: nn.Module, anchor: torch.Tensor, num_frames: int, window: int = 0, overlap: int = 0, schedule: str = "ffbb",
           **cond) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    run = Sweeps(model, anchor, num_frames, schedule, window, overlap, cond)
    for _ in run:
        pass
    return run.whole, run.vis
