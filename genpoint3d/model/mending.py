# python -m genpoint3d.model.mending <taught pieces, commas> <unseen pieces, commas> <photo network.pt> <loop.pt> <out folder> <steps> <steps already taught> [folder of the photos: zoom, every shape also looked at close up] [read.pt of the loop with no zoom, commas: set against it photo by photo]: the loop goes on from the photo network's own first look at made-up photos, knocked by any size (a third not at all), and is taught the exact move to the truth; read on photos never taught, shown its drawing and with it blanked, and by the size of the knock
import sys, time, cv2, torch
from pathlib import Path
from genpoint3d.model import player as p
from genpoint3d.model import whole_picture as w
from genpoint3d.model.scene import Build, moved, nearest_way, written
from genpoint3d.model.shape_slots import superfrustum, turn_from_6d
taught, unseen, begun, loop, out, steps, already, folder, unzoomed = sys.argv[1].split(","), sys.argv[2].split(","), *sys.argv[3:5], Path(sys.argv[5]), int(sys.argv[6]), int(sys.argv[7]), (*sys.argv, None)[8], sys.argv[9].split(",") if sys.argv[9:] else []
out.mkdir(parents=True, exist_ok=True)
print("card free GB", torch.cuda.mem_get_info()[0] / 2**30, flush=True)
data, eyes = p.Lessons(taught + unseen, None), p.Eyes()
small_eyes = p.Eyes(*p.SMALL_EYES[:2]) if folder else None
fresh_player = lambda: (torch.manual_seed(0), p.Player(begun, sum(x.shape[-1] for x in data.notes[0]) - p.NOTE, bool(folder)).cuda())[1]
ways, places = written(torch.cat([data.ways, data.at[:, None].expand(-1, data.ways.shape[1], -1)], -1), data.place[:, None].expand(-1, data.ways.shape[1], -1))
places = places[:, 0]

@torch.no_grad()
def slots_found():
    player, chosen = fresh_player(), [[], []]
    for pictures in torch.arange(len(data.names), device="cuda").split(20):
        lens = data.true_lens[data.first_frame[pictures]]
        raws, sures, place, exists, marks, wide = said = p.Whole.forward(player, *data.photo(pictures))
        raw, stood = written(raws.gather(2, sures.argmax(-1)[..., None, None].expand(-1, -1, 1, 17))[:, :, 0], place)
        rows, batch = data.rows_of(pictures)
        there = w.in_the_picture(said, lens)[0]
        which = w.matched(data, there, rows, batch)
        off = w.places_off(there[2].flatten(0, 1)[which], data.place[rows])
        good = (exists.flatten()[which] > 0) & (data.huge[rows] | (data.kind[rows] < 3) & (off[:, 0] < .5))
        for i, picture in enumerate(pictures.tolist()):
            loose = (~data.huge[rows] & (batch == i)).sum()
            if good[batch == i].all() and 2 <= loose <= 10:
                chosen[picture >= data.set_photo[len(taught)]].append((picture, rows[batch == i], which[batch == i] - i * p.QUESTIONS, wide[i, 0], raw[i], stood[i], torch.from_numpy(cv2.imread(f"{folder}/{data.names[picture]}.png")[..., ::-1].copy()) if folder else torch.empty(0)))
    print("photos with every shape found:", [len(x) for x in chosen], flush=True)
    assert min(map(len, chosen)) >= 40
    return chosen

class Set:
    def __init__(self, chosen):
        self.some = torch.tensor([x[0] for x in chosen], device="cuda")
        self.of, self.rows, self.slot = torch.arange(len(chosen), device="cuda").repeat_interleave(torch.tensor([len(x[1]) for x in chosen], device="cuda")), torch.cat([x[1] for x in chosen]), torch.cat([x[2] for x in chosen])
        self.own, self.lens = torch.stack([x[3] for x in chosen])[:, None, None], data.true_lens[data.first_frame[self.some]]
        off, true = (self.own * self.lens[:, None, None]).log()[self.of, 0], places[self.rows]
        self.place = torch.cat([true[:, :2] * off.exp(), true[:, 2:3] + off, true[:, 3:]], -1)
        raw, place, there = ways[self.rows, 0].new_zeros(len(self.some), p.QUESTIONS, 14), self.place.new_zeros(len(self.some), p.QUESTIONS, 4), torch.zeros(len(self.some), p.QUESTIONS, dtype=torch.bool, device="cuda")
        raw[..., 8], raw[..., 12] = 1, 1
        raw[self.of, self.slot], place[self.of, self.slot], there[self.of, self.slot] = ways[self.rows, 0], self.place, True
        self.first = Build(torch.stack([x[4] for x in chosen]), torch.stack([x[5] for x in chosen]), there, there.long() * 0)
        self.answer, self.loose, self.photo = Build(raw, place, there, there.long() * 0), ~data.huge[self.rows], p.frames_of(data, self.some)
        self.pictures = torch.stack([x[6] for x in chosen]).cuda()

    def seen(self, build):
        return p.in_the_world(build, self.own, self.lens)

    def knocked(self, seed, size):
        luck = torch.Generator("cuda").manual_seed(seed)
        drawn = lambda wide: torch.randn(len(self.some), p.QUESTIONS, wide, device="cuda", generator=luck)
        far = .5 + .5 * torch.rand(len(self.some), p.QUESTIONS, 1, device="cuda", generator=luck)
        either = lambda: drawn(1).sign()
        aside, axis = (torch.nn.functional.normalize(x, dim=-1) for x in (drawn(2), drawn(3)))
        knock = torch.cat([far * aside, .3 * either(), torch.tensor(40.).deg2rad() * axis, (torch.tensor(4 / 3).log() * either()).expand(-1, -1, 3), torch.zeros(len(self.some), p.QUESTIONS, 5, device="cuda")], -1)
        loose = torch.zeros(len(self.some), p.QUESTIONS, 1, device="cuda").index_put_((self.of, self.slot), self.loose[:, None].float())
        with torch.no_grad():
            return Build(*moved(self.first, knock * loose * size[:, None, None]), self.answer.there, self.answer.kind)

    # how far every shape stands from its answer now: sideways and in distance by its size, in size and sides by the log, in radians, in knobs
    def left(self, build):
        raw, place = build.raw[self.of, self.slot], build.place[self.of, self.slot]
        want, large = nearest_way(ways[self.rows], data.form[self.rows], raw), self.place[:, 2:3].exp()
        apart = lambda x: (x.square().sum(-1) + 1e-6).sqrt()
        return dict(slide=apart((place - self.place)[:, :2] / large), distance=((place - self.place)[:, 3:] / large)[:, 0].abs(), size=(place - self.place)[:, 2].abs(),
                    turn=apart((turn_from_6d(raw[:, 8:14]) - turn_from_6d(want[:, 8:14])).flatten(1)) / 2 ** .5, sides=(raw[:, :3] - want[:, :3]).abs().mean(-1), knobs=(raw[:, 3:8] - want[:, 3:8]).abs().mean(-1))

    def things(self):
        knobs, turns, middles = (x[self.of, self.slot][self.loose] for x in self.seen(self.answer).shapes())
        size = p.longest(knobs)
        unit = torch.cat([knobs[:, :3] / size[:, None], knobs[:, 3:4], knobs[:, 4:5] / size[:, None], knobs[:, 5:]], -1)
        across = torch.linspace(-p.ROOM, p.ROOM, 48, device="cuda")
        grid = torch.stack(torch.meshgrid(across, across, across, indexing="ij"), -1).flatten(0, 2)
        fields, skins = torch.stack([superfrustum(grid, x[None]).view(48, 48, 48) for x in unit]), []
        for x in unit:
            spots = (torch.rand(40000, 3, device="cuda") - .5) * (x[:3] + 2 * x[4] + .1)
            spots = spots[superfrustum(spots, x[None]).abs() < .04]
            for _ in range(4):
                spots = spots.detach().requires_grad_()
                away = superfrustum(spots, x[None])
                way, = torch.autograd.grad(away.sum(), spots)
                spots = spots - away[:, None] * way / way.square().sum(-1, keepdim=True).clamp_min(1e-3)
            spots = spots.detach()
            spots = spots[superfrustum(spots, x[None]).abs() < .005]
            assert len(spots) > 500, len(spots)
            skins.append(spots[torch.randint(len(spots), (2048,), device="cuda")])
        many = len(unit)
        return dict(skins=torch.stack(skins), fields=fields, turns=turns, stands=middles, sizes=size, taught=torch.ones(many, dtype=torch.bool, device="cuda"), pixels=torch.full((many,), 1000, device="cuda"), picture=self.some[self.of[self.loose]], asset=torch.arange(many, device="cuda"))

many, new = slots_found()
sets = Set(many[:20]), Set(new)
made = [x.things() for x in sets]
made[1]["asset"] += len(made[0]["asset"])
data.things = {k: torch.cat([x[k] for x in made]) for k in made[0]}
print("shapes to put back:", [x.loose.sum().item() for x in sets], flush=True)
kept, old = {}, {}
for path in unzoomed:
    said = torch.load(path, weights_only=False)
    assert said["names"][1] == [data.names[i] for i in sets[1].some.tolist()]
    old |= said["kept"]

first, sizes = [], (.1, .3, 1.)

by_photo = lambda score, one: torch.stack([score[score[:, 0] == i, 2].mean() for i in one.some.tolist()])

@torch.no_grad()
def told(name, one, build):
    score, left = p.close(data, one.seen(build), one.some), one.left(build)
    left["slide in patches"] = (build.place[one.of, one.slot] - one.place)[:, :2].norm(dim=-1) / one.own[one.of, 0, 0] * p.SIDE
    left = {k: v[one.loose].cpu() for k, v in left.items()}
    kept[name] = score, left, {k: v.cpu() for k, v in vars(build).items()}
    print(f"  {name}: 10%, 5%, room {[round(x, 3) for x in score[:, 1:].mean(0).tolist()]} left, median: " + ", ".join(f"{k} {v.median():.3f}" for k, v in left.items()), flush=True)
    return by_photo(score, one)

def game(player, one, build, turns, shown):
    for _ in range(turns):
        with torch.no_grad():
            drawing = p.drawing_of(build, one.own, *one.photo[2:], eyes)
            close = p.close_look(build, one.own, one.pictures, small_eyes, shown) if folder else None
        build = player(one.photo, one.own, build, drawing if shown else p.blank(drawing), close)
        yield build
        build = Build(build.raw.detach(), build.place.detach(), build.there, build.kind)

@torch.no_grad()
def read(step):
    torch.save(dict(player=player.state_dict(), pull=pull.state_dict()), out / "last.pt")
    torch.cuda.empty_cache()
    since, ends, began = time.time(), [], []
    for title, one, build, shown in (("taught photos", sets[0], sets[0].first, True), ("unseen photos", sets[1], sets[1].first, True), ("unseen photos, blanked", sets[1], sets[1].first, False)):
        for turn, now in enumerate(game(player, one, build, p.TURNS_READ, shown)):
            end = told(f"step {step} {title} turn {turn + 1}", one, now)
            if turn == 0:
                began.append(end)
        ends.append(end)
    for name, build in [(f"knocked {size}", sets[1].knocked(10 ** 6, torch.full((len(new),), size, device="cuda"))) for size in sizes] + [("begun from the truth", sets[1].answer)]:
        told(f"step {step} unseen photos, {name}, after the last turn", sets[1], list(game(player, sets[1], build, p.TURNS_READ, True))[-1])
    others = {"the first look": first[1], "blanked": ends[2], "its own turn 1": began[1]}
    if unzoomed:
        others["the loop with no zoom"] = by_photo(old[f"step {step} unseen photos turn {p.TURNS_READ}"][0], sets[1])
    for name, other in others.items():
        gain = ends[1] - other
        print(f"step {step}, unseen 5% by photo at the last turn {ends[1].mean():.3f}, {name} {other.mean():.3f}: gain {gain.mean():.3f}, spread {gain.std() / len(gain) ** .5:.3f}", flush=True)
    torch.save(dict(names=[[data.names[i] for i in x.some.tolist()] for x in sets], own=[x.own.cpu() for x in sets], kept=kept), out / "read.pt")
    print(f"step {step}, read took {time.time() - since:.0f}s", flush=True)
    return {name: (ends[1] - other).mean().item() for name, other in others.items()}

for title, one in zip(("taught", "unseen"), sets):
    assert told(f"{title} photos, the answer", one, one.answer).mean() > .97 and sum(v.mean() for v in one.left(one.answer).values()) < .02
    first.append(told(f"{title} photos, the first look", one, one.first))
for size in sizes:
    told(f"unseen photos, the first look knocked {size}", sets[1], sets[1].knocked(10 ** 6, torch.full((len(new),), size, device="cuda")))

player, luck, order, sums, spent = fresh_player(), torch.Generator().manual_seed(already), [], [], 0
player.load_state_dict({k: v for k, v in player.state_dict().items() if k.startswith("close.")} | torch.load(loop))
known = {id(x) for x in player.known}
groups = [dict(params=player.known, lr=p.RATE / p.KNOWN_SLOWER), dict(params=[x for x in player.parameters() if id(x) not in known], lr=p.RATE)]
pull = torch.optim.AdamW(groups, weight_decay=.05)
rate = torch.optim.lr_scheduler.OneCycleLR(pull, [x["lr"] for x in groups], steps, pct_start=.05)
for _ in range(already):
    rate.step()
reads = {already: read(already)}
for step in range(already + 1, steps + 1):
    since = time.time()
    if len(order) < 20:
        order = torch.randperm(len(many), generator=luck).tolist()
    ours, order = Set([many[i] for i in order[:20]]), order[20:]
    size = torch.where(torch.rand(20, generator=luck) < 1 / 3, 0, .03 ** torch.rand(20, generator=luck)).cuda()
    pull.zero_grad()
    for build in game(player, ours, ours.knocked(step, size), p.TURNS_TAUGHT, True):
        off = sum(x.mean() for x in ours.left(build).values())
        off.backward(), sums.append(off.item())
    torch.nn.utils.clip_grad_norm_(player.parameters(), 1., error_if_nonfinite=True)
    pull.step(), rate.step()
    spent += time.time() - since
    if step % 25 == 0:
        print(f"step {step}, {spent / (step - already):.2f}s: lesson turn 1 {sum(sums[::2]) / 25:.3f}, turn 2 {sum(sums[1::2]) / 25:.3f}", flush=True)
        sums = []
    if step % 100 == 0 or step == steps:
        reads[step] = read(step)
        if step == 200 and reads[200]["the first look"] < 0 and reads[200]["the first look"] <= reads[100]["the first look"]:
            print("STOPPED: still under the first look and not rising", flush=True)
            break
        if unzoomed and step == 400 and reads[400]["the loop with no zoom"] <= 0:
            print("STOPPED: not above the loop with no zoom at the same step", flush=True)
            break
