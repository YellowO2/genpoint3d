import gc, subprocess, sys, time, torch
import genpoint3d.model.player as P
import genpoint3d.model.scene as S
from genpoint3d.model.shape_slots import turn_from_6d
few, save, steps = sys.argv[1], sys.argv[2], int(sys.argv[3])
data = P.Lessons(few, 16, "kind_dinov3")
def right_way_round():
    truth = P.Truth(data, torch.ones(len(data.names), 1, 1, device="cuda"))
    rows = torch.arange(len(data.form), device="cuda"); true = truth.build(rows)
    raw, place = P.moved(true, .1 * torch.randn(len(rows), 15, device="cuda")); want = truth.nearest(raw, rows)
    back = P.moved(P.Build(raw, place, true.there, true.kind), move_between(raw, place, want, truth.place[rows]))
    other = lined_up(truth.raw[rows, 5], true.kind, raw)
    print(f"CHECK miss before {truth.off(raw, place, want, rows).mean():.4f}, after the true difference {truth.off(*back, want, rows).mean():.5f}; a true shape written another way and lined up again is off by {S.form_off(other, want)[true.kind != P.FORMS.index('ball')].max():.5f}", flush=True)
real, luck = P.Teacher.paired, (P.ONCE_MORE, P.MISSING)
known = lambda self, sure, there, raw, place, rows, batch, marks=None: batch * P.QUESTIONS + self.whose[rows]
rest = {k: v for k, v in P.PULLS.items() if k != "mend"}
RUNGS = [("A1 known pairs, moves lesson alone, the moves told what they are told now", "now", True, dict(mend=1.)), ("A2 the moves told the true difference", "true", True, dict(mend=1.)), ("A3 the moves told said anew less how it stands", "anew", True, dict(mend=1.)),
         ("B pairing found, missing and double shapes, moves lesson alone", None, False, dict(mend=1.)), ("C and keep and drop", None, False, dict(mend=1., keep=rest["keep"], new=rest["new"])), ("D all lessons, moves at .25 as in the run", None, False, P.PULLS)]
SIDES = [torch.eye(3)[list(o)] * torch.tensor(g) for o in S.itertools.permutations(range(3)) for g in S.itertools.product((1., -1.), repeat=3)]
SIDES = torch.stack([one for one in SIDES if one.det() > 0]).cuda()
EITHER = torch.eye(3, device="cuda").repeat(24, 1, 1); EITHER[1::2] = torch.diag(torch.tensor([1., -1., -1.], device="cuda"))
BOX = P.FORMS.index("box")

def lined_up(raw, kind, stood):
    own = torch.where((kind == BOX)[..., None, None, None], SIDES, EITHER)
    turn = turn_from_6d(raw[..., 8:14])
    turned = turn[..., None, :, :] @ own
    ways = torch.cat([torch.einsum("...gij,...i->...gj", own.abs(), raw[..., :3]), raw[..., None, 3:8].expand(*own.shape[:-2], 5), turned[..., 0], turned[..., 1]], -1).detach()
    way = (turn.detach().transpose(-1, -2) @ turn_from_6d(P.nearest_way(ways, kind, stood)[..., 8:14])).detach()
    sides = torch.where((kind == BOX)[..., None], torch.einsum("...ij,...i->...j", way.abs(), raw[..., :3]), raw[..., :3])
    turned = turn @ way
    return torch.cat([sides, raw[..., 3:8], turned[..., 0], turned[..., 1]], -1)

def move_between(raw, place, want, at):
    large = place[..., 2:3].exp(); off = at - place
    lean = turn_from_6d(raw[..., 8:14]).transpose(-1, -2) @ turn_from_6d(want[..., 8:14])
    angle = ((lean.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2).clamp(-.999, 1 - 1e-6).acos().detach()[..., None]
    axis = torch.stack([lean[..., 2, 1] - lean[..., 1, 2], lean[..., 0, 2] - lean[..., 2, 0], lean[..., 1, 0] - lean[..., 0, 1]], -1) / 2
    return torch.cat([off[..., :2] / large, off[..., 3:] / large, off[..., 2:3], axis * angle / angle.sin(), want[..., :8] - raw[..., :8]], -1)

class Told(P.Fix):
    def __init__(self, player, how):
        super().__init__()
        self.how, self.player, self.teacher, self.pictures = how, [player], None, None
        self.near, self.say = P.two(15), P.quiet_two(3 * P.WIDTH, 15)

    def forward(self, x, stands):
        build = self.build
        with torch.autocast("cuda", enabled=False):
            if self.how == "true":
                raw, place = build.raw.clone(), build.place.clone()
                if self.teacher:
                    rows, batch = data.rows_of(self.pictures); q = self.teacher.whose[rows]
                    raw[batch, q], place[batch, q] = self.teacher.truth.nearest(raw[batch, q], rows), self.teacher.truth.place[rows]
            else:
                raw, place = P.added(self.player[0].answers(x.float(), self.own), build.kind)
                raw = lined_up(raw, build.kind, build.raw)
            off = move_between(build.raw, build.place, raw, place) * build.there[..., None]
            self.off = off
        return self.say(torch.cat([self.calm(x), stands, self.near((off / .1).asinh())], -1))

plain_turn, plain_lesson = P.Player.turn, P.Teacher.turn
def turn(self, notes, points, lens, own, build, view):
    self.fix.build, self.fix.own = build, own
    return plain_turn(self, notes, points, lens, own, build, view)
def lesson(self, some):
    self.player.fix.pictures = self.games.pictures[some]
    return plain_lesson(self, some)
P.Player.turn, P.Teacher.turn = turn, lesson

@torch.no_grad()
def read(teacher, pictures, shown=True, stand=True, moves=1):
    P.ONCE_MORE, P.MISSING = 0, 0
    with torch.random.fork_rng(devices=["cuda"]):
        torch.manual_seed(7); build = teacher.nudged(pictures)
    rows, batch = data.rows_of(pictures); q, kind = teacher.whose[rows], torch.zeros_like(build.kind); kind[batch, q] = data.form[rows]
    hooks = [] if stand else [m.register_forward_hook(lambda m, i, o: o * 0) for m in [teacher.player.now] + ([teacher.player.fix.near] if isinstance(teacher.player.fix, Told) else [])]; teacher.player.fix.pictures = pictures
    around, told = teacher.around(pictures), []
    loose = data.kind[rows] > 0
    for move in range(moves + 1):
        raw, place = build.raw[batch, q], build.place[batch, q]
        told.append(teacher.truth.off(raw, place, teacher.truth.nearest(raw, rows), rows)[loose].mean().item())
        if move < moves:
            on = torch.full((len(pictures),), shown, device="cuda")
            said, amounts, *_ = teacher.player.turn(*data.photo(pictures), teacher.own[pictures], build, around.view(teacher.see, torch.zeros_like(pictures), around.drawing(build), on, on))
            build_kind = build.kind; raw, place = P.moved(build, amounts); build = P.Build(torch.where(build.there[..., None], raw, build.raw), torch.where(build.there[..., None], place, build.place), build.there, build.kind)
            if move == 0:
                raw_anew, place_anew = P.added(said, build_kind)
                raw_anew, place_anew = raw_anew[batch, q], place_anew[batch, q]
                anew = teacher.truth.off(raw_anew, place_anew, teacher.truth.nearest(raw_anew, rows), rows)[loose].mean().item()
    for hook in hooks: hook.remove()
    return anew, *told

right_way_round(); passes = {}
for name, how, sure_pairs, pulls in RUNGS:
    if how is None:
        how = next((one for one in ("anew", "now") if passes.get(one)), None)
        if how is None: break
    began = time.time(); torch.manual_seed(0)
    player = P.Player(save, data.notes[1].shape[-1])
    if how != "now": player.fix = Told(player, how)
    player.cuda()
    P.ONCE_MORE, P.MISSING = (0, 0) if sure_pairs else luck
    P.Teacher.paired = real
    teacher = P.Teacher(data, player, P.Eyes(), 1, 64, ("nudged",)); player.fix.teacher = teacher
    print(f"the moves are told: {how}")
    P.Teacher.paired = known if sure_pairs else real
    highest = P.RATE / 2; fast = torch.optim.AdamW(player.parameters(), lr=highest, weight_decay=.05); rate = torch.optim.lr_scheduler.OneCycleLR(fast, highest, steps, pct_start=.05)
    taught, unseen = torch.arange(16, device="cuda"), torch.arange(16, 32, device="cuda")
    print(f"RUNG {name}: {pulls}, ready in {time.time() - began:.0f}s", flush=True)
    learning = time.time()
    for step in range(steps + 1):
        if step:
            P.ONCE_MORE, P.MISSING = (0, 0) if sure_pairs else luck
            parts = teacher.turn(torch.randperm(64, device="cuda")[:16]); weighed = {k: pulls[k] * v for k, v in parts.items() if k in pulls}
            if step in (10, 50, 100, 200): print(f"  PULL {step}: {P.shares(player, weighed) if len(weighed) > 1 else 'one lesson'} | {teacher.told}", flush=True)
            fast.zero_grad(); sum(weighed.values()).backward(); torch.nn.utils.clip_grad_norm_(player.parameters(), 1., error_if_nonfinite=True); fast.step(); rate.step()
            if step == 1: print("  first step done", flush=True)
        if step % 25 == 0:
            anew, before, *after = read(teacher, taught, moves=3); blind, still, new = read(teacher, taught, shown=False)[2], read(teacher, taught, stand=False)[2], read(teacher, unseen)
            print(f"  step {step} miss off the floor: before {before:.2f}, after 1/2/3 moves " + "/".join(f"{x:.2f}" for x in after) + f", said anew {anew:.2f} | drawing blanked {blind:.2f}, how it stands blanked {still:.2f} | unseen photos {new[1]:.2f} to {new[2]:.2f}, said anew {new[0]:.2f} | {time.time() - began:.0f}s", flush=True)
            passed = after[0] <= before / 2
            if passed: break
    died = not passed
    print("  speed: %.0f turns a second with the reads, power state and clock %s" % (16 * step / (time.time() - learning), subprocess.run(["nvidia-smi", "--query-gpu=pstate,clocks.sm,power.draw", "--format=csv,noheader"], capture_output=True, text=True, check=True).stdout.strip()), flush=True)
    print(f"{'PASSED' if passed else 'DIED'} {name}", flush=True)
    if sure_pairs: passes[how] = passed
    elif died: break
    del player, teacher, fast, rate, parts, weighed; gc.collect(); torch.cuda.empty_cache()
