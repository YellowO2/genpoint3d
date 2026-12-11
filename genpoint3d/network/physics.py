"""Step 2, play: coded physics moves each body a frame on, by gravity, its inertia and the floor."""

from dataclasses import dataclass, replace

import torch

from genpoint3d.train.tools.kabsch import turn_matrix, turn_vector

SUBSTEPS = 16
ITERATIONS = 10
BOUNCE_SPEED = 0.2
MARGIN = 0.001


@dataclass(frozen=True)
class Matter:
    corners: torch.Tensor
    real: torch.Tensor
    mass: torch.Tensor
    inertia: torch.Tensor
    friction: torch.Tensor
    bounce: torch.Tensor
    floor_z: float
    gravity: torch.Tensor


@dataclass(frozen=True)
class State:
    turn: torch.Tensor
    centre: torch.Tensor
    speed: torch.Tensor
    spin: torch.Tensor
    awake: torch.Tensor


def along(n, r, inverse_inertia, mass):
    arm = torch.linalg.cross(r, n.expand_as(r))
    return 1 / mass[:, None] + (torch.linalg.cross((inverse_inertia[:, None] @ arm[..., None])[..., 0], r) * n).sum(-1)


def settle(matter: Matter, state: State, h: float) -> tuple:
    v, w, R = state.speed, state.spin, state.turn
    inverse_inertia = R @ torch.linalg.inv(matter.inertia) @ R.transpose(-1, -2)
    r = (R[:, None] @ matter.corners[..., None])[..., 0]
    gap = state.centre[:, None, 2] + r[..., 2] - matter.floor_z
    touch = (matter.real & (gap < MARGIN) & (state.awake[:, None] > 0)).to(v.dtype)
    share = touch / touch.sum(-1, keepdim=True).clamp_min(1)
    x, y, z = torch.eye(3, dtype=v.dtype, device=v.device)
    k_n, k_x, k_y = (along(n, r, inverse_inertia, matter.mass) for n in (z, x, y))
    point = lambda: v[:, None] + torch.linalg.cross(w[:, None].expand_as(r), r)
    start = point()[..., 2]
    target = -matter.bounce[:, None] * start * ((-start - BOUNCE_SPEED) / BOUNCE_SPEED).clamp(0, 1)
    held = torch.zeros_like(start)
    slid = torch.zeros_like(r[..., :2])
    for _ in range(ITERATIONS):
        u = point()
        now = (held + share * (target - u[..., 2]) / k_n).clamp_min(0)
        d_n, held = now - held, now
        limit = matter.friction[:, None, None] * held[..., None]
        grip = slid - share[..., None] * u[..., :2] / torch.stack([k_x, k_y], -1)
        scale = (limit / grip.norm(dim=-1, keepdim=True).clamp_min(1e-12)).clamp(max=1)
        now = grip * scale
        d_t, slid = now - slid, now
        push = torch.cat([d_t, d_n[..., None]], -1) * touch[..., None]
        v = v + push.sum(1) / matter.mass[:, None]
        w = w + (inverse_inertia @ torch.linalg.cross(r, push).sum(1)[..., None])[..., 0]
    return v, w, r


def frame_on(matter: Matter, state: State, fps: float, push=0.0, twist=0.0) -> State:
    h = 1 / (fps * SUBSTEPS)
    awake = state.awake[:, None]
    s = replace(state, speed=state.speed * awake, spin=state.spin * awake)
    for _ in range(SUBSTEPS):
        s = replace(s, speed=s.speed + awake * (matter.gravity + push) * h, spin=s.spin + awake * twist * h)
        v, w, r = settle(matter, s, h)
        turn = turn_matrix(w * h) @ s.turn
        centre = s.centre + v * h
        r = (turn[:, None] @ matter.corners[..., None])[..., 0]
        low = torch.where(matter.real, centre[:, None, 2] + r[..., 2], torch.full_like(r[..., 2], float("inf"))).amin(-1)
        centre = centre + torch.stack([torch.zeros_like(low), torch.zeros_like(low), (matter.floor_z - low).clamp_min(0) * awake[:, 0]], -1)
        s = State(turn, centre, v, w, s.awake)
    return s


def played_back(matter: Matter, R, C, has, ok, noise, radius, fps):
    T, K = ok.shape
    first = torch.where(ok.any(0), ok.float().argmax(0), T)
    for k in range(K):
        f = int(first[k])
        if f == 0 or f >= T:
            continue
        v, w = torch.zeros(3, dtype=R.dtype), torch.zeros(3, dtype=R.dtype)
        later = torch.nonzero(ok[f + 1:, k])[:, 0]
        if len(later):
            n = f + 1 + int(later[0])
            move, spin = C[n, k] - C[f, k], turn_vector(R[n, k] @ R[f, k].T)
            bar = 2 * (noise[n, k] + noise[f, k])
            v = move * fps / (n - f) * (move.norm() > bar)
            w = spin * fps / (n - f) * (spin.norm() * radius[k] > bar)
        corners = matter.corners[k][matter.real[k]]
        for t in range(f - 1, -1, -1):
            tau = (t - f) / fps
            turn = turn_matrix(w * tau) @ R[f, k]
            centre = C[f, k] + v * tau + 0.5 * matter.gravity * tau ** 2
            low = centre[2] + (corners @ turn.T)[:, 2].min() if len(corners) else centre[2]
            centre[2] += (matter.floor_z - low).clamp_min(0)
            R[t, k], C[t, k] = turn, centre
        has[:f, k] = True
    return R, C, has


def played(matter: Matter, com: torch.Tensor, R: torch.Tensor, shift: torch.Tensor, ok: torch.Tensor, noise: torch.Tensor,
           fps: float) -> tuple:
    T, K = ok.shape
    ks = torch.arange(K)
    radius = (matter.corners.norm(dim=-1) * matter.real).sum(-1) / matter.real.sum(-1).clamp_min(1)
    C = (R @ com[None, :, :, None])[..., 0] + shift
    outR, outC, has = R.clone(), C.clone(), ok.clone()
    prev = torch.full((K,), -1)
    zero = torch.zeros(K, 3, dtype=R.dtype)
    state = State(torch.eye(3, dtype=R.dtype).repeat(K, 1, 1), zero, zero, zero, torch.ones(K, dtype=R.dtype))
    for t in range(T):
        if t:
            state = frame_on(matter, state, fps)
        started = prev >= 0
        go = ~ok[t] & started
        outR[t, go], outC[t, go] = state.turn[go], state.centre[go]
        has[t] |= started
        fit = ok[t]
        if not fit.any():
            continue
        p = prev.clamp_min(0)
        dt = (t - prev).clamp_min(1).to(R.dtype)[:, None]
        move = C[t] - outC[p, ks]
        spin = turn_vector(R[t] @ outR[p, ks].transpose(-1, -2))
        bar = 2 * (noise[t] + noise[p, ks])
        moves = started & (move.norm(dim=-1) > bar)
        turns = started & (spin.norm(dim=-1) * radius > bar)
        f = fit[:, None]
        state = State(torch.where(f[..., None], R[t], state.turn), torch.where(f, C[t], state.centre),
                      torch.where(f, move / dt * fps * moves[:, None], state.speed),
                      torch.where(f, spin / dt * fps * turns[:, None], state.spin), state.awake)
        prev = torch.where(fit, t, prev)
    outR, outC, has = played_back(matter, outR, outC, has, ok, noise, radius, fps)
    return outR, outC - (outR @ com[None, :, :, None])[..., 0], has
