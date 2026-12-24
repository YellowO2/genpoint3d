# box: a test of the map: Mask2Former's own video decoder, matcher and loss mend the grouping rule's groups; each query starts as one group, claims one whole object or says it is none, and every pixel goes to one of the claimed objects; the brain is frozen
import argparse
import copy
import importlib
import pickle
import sys
import time
import types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from genpoint3d.model.data import STREET_MANY
from genpoint3d.model.grouping_loss import NAMES, average, loaded, save_notes, tags_of
from genpoint3d.model.one_brain import LEAST, MANY_FRAMES, MAP_CHANNELS, STREET_VAL, STREETS_UNSEEN, WHICH, OneBrain, gathered, on_gpu, overlap, roughly
from genpoint3d.model.pi4_layers import BLOCKS

SOURCE = Path.home() / "src"
QUERIES, WIDTH, LAYERS, POINTS = 200, 256, 9, 12544
WEIGHTS = {"loss_ce": 2, "loss_mask": 5, "loss_dice": 5}
SURE, KEPT = 0.8, 0.8
INSIDE, OUTSIDE = 6, -10


def official(name):
    if "mask2former_video" not in sys.modules:
        sys.path[:0] = [str(SOURCE / "detectron2")]
        sys.path.append(str(SOURCE / "detectron2_needs"))
        importlib.import_module("detectron2.projects.point_rend.point_features")
        for package in ("mask2former", "mask2former.modeling", "mask2former.modeling.transformer_decoder", "mask2former.utils", "mask2former_video", "mask2former_video.modeling", "mask2former_video.modeling.transformer_decoder"):
            sys.modules[package] = types.ModuleType(package)
            sys.modules[package].__path__ = [str(SOURCE / "mask2former" / package.replace(".", "/"))]
    return importlib.import_module(name)


class OnlyArrays(pickle.Unpickler):
    def find_class(self, module, name):
        assert (module.split(".")[0], name) in {("numpy", "_reconstruct"), ("numpy", "ndarray"), ("numpy", "dtype"), ("numpy", "scalar"), ("collections", "OrderedDict"), ("_codecs", "encode")}, f"{module}.{name}"
        return super().find_class(module, name)


# box: what the queries start as: each one of the rule's biggest groups, by its average tag, its middle, its size and when it is seen; the rest are blank
@torch.no_grad()
def rule_groups(reader, notes, pictures):
    with torch.autocast("cuda", enabled=False):
        tags = tags_of(reader, notes, pictures)
        names, places, counts = gathered(tags).unique(return_inverse=True, return_counts=True)
        T, H, W = places.shape
        biggest = counts.argsort(descending=True)[:QUERIES]
        middles = average(tags.transpose(0, 1).flatten(1).T, places.flatten(), len(names))[biggest]
        own = torch.stack([F.avg_pool2d((places == one).float(), 2) for one in biggest.tolist()], 1)
        share = own.flatten(2).sum(2)
        t, y, x = torch.meshgrid(*[torch.linspace(-1, 1, n, device=tags.device) for n in (T, H // 2, W // 2)], indexing="ij")
        weight = own.sum((0, 2, 3)).clamp(min=1e-6)
        middle = torch.stack([(own * one[:, None]).sum((0, 2, 3)) / weight for one in (t, y, x)], 1)
        said = torch.cat([middles, middle, weight.log()[:, None] / 10, (share > 0).float().T], 1)
        blank = QUERIES - len(biggest)
        return F.pad(said, (0, 0, 0, blank)), F.pad(OUTSIDE + (INSIDE - OUTSIDE) * own, (0, 0, 0, 0, 0, blank), value=OUTSIDE)


class Given(nn.Module):
    weight = None


# box: Mask2Former's video decoder; the masks it says are the groups its queries start as plus what it learns
def mending_decoder():
    whole = official("mask2former_video.modeling.transformer_decoder.video_mask2former_transformer_decoder").VideoMultiScaleMaskedTransformerDecoder

    class Mending(whole):
        def forward_prediction_heads(self, output, mask_features, attn_mask_target_size):
            decoder_output = self.decoder_norm(output).transpose(0, 1)
            outputs_mask = torch.einsum("bqc,btchw->bqthw", self.mask_embed(decoder_output), mask_features) + self.own
            seen = F.interpolate(outputs_mask.detach().flatten(0, 1), size=attn_mask_target_size, mode="bilinear", align_corners=False).unflatten(0, outputs_mask.shape[:2])
            attn_mask = (seen.sigmoid().flatten(2).unsqueeze(1).repeat(1, self.num_heads, 1, 1).flatten(0, 1) < 0.5).bool()
            return self.class_embed(decoder_output), outputs_mask, attn_mask

    return Mending(WIDTH, True, num_classes=1, hidden_dim=WIDTH, num_queries=QUERIES, nheads=8, dim_feedforward=2048, dec_layers=LAYERS, pre_norm=False, mask_dim=WIDTH, enforce_input_project=False, num_frames=MANY_FRAMES)


class ObjectQueries(nn.Module):
    def __init__(self, brain):
        super().__init__()
        self.rule = [copy.deepcopy(brain).requires_grad_(False)]
        self.map, self.picture = brain.map, brain.picture
        self.scales = nn.ModuleList(nn.Sequential(nn.Conv2d(c, WIDTH, 1), nn.GroupNorm(32, WIDTH)) for c in (MAP_CHANNELS[0], *MAP_CHANNELS[:2]))
        self.pixels = nn.Conv2d(MAP_CHANNELS[3], WIDTH, 1)
        nn.init.zeros_(self.pixels.weight); nn.init.zeros_(self.pixels.bias)
        self.start, self.place = [nn.Linear(WHICH + 4 + MANY_FRAMES, WIDTH) for _ in range(2)]
        self.decoder = mending_decoder()
        self.decoder.query_feat, self.decoder.query_embed = Given(), Given()

    def start_from(self, file):
        with open(file, "rb") as f:
            saved = OnlyArrays(f, encoding="latin1").load()["model"]
        ours = self.decoder.state_dict()
        given = {k: torch.from_numpy(np.asarray(v)) for k, v in ((k.removeprefix("sem_seg_head.predictor."), v) for k, v in saved.items() if k.startswith("sem_seg_head.predictor."))}
        taken = {k: v for k, v in given.items() if k in ours and v.shape == ours[k].shape}
        assert set(ours) - set(taken) == {"class_embed.weight", "class_embed.bias"}, set(ours) - set(taken)
        self.decoder.load_state_dict(ours | taken)
        nn.init.zeros_(self.decoder.class_embed.weight); self.decoder.class_embed.bias.data = torch.tensor([1.5, -1.5], device=self.decoder.class_embed.bias.device)

    def forward(self, notes, pictures):
        said, own = rule_groups(self.rule[0], notes, pictures)
        self.decoder.own = own.transpose(0, 1)[None].to(torch.bfloat16)
        self.decoder.query_feat.weight, self.decoder.query_embed.weight = self.start(said), self.place(said)
        pyramid = BLOCKS.feature_pyramid(notes, *pictures.shape[2:], 4)
        made = self.map.res_blocks[0](self.map.input_blocks[0](pyramid[0].float()))
        layers = [made]
        for finer, place, mix, where, seen in zip(self.map.resamplers[:3], self.map.input_blocks[1:4], self.map.res_blocks[1:4], pyramid[1:], self.picture(pictures)):
            layers.append(mix(finer(layers[-1]) + place(where.float()) + seen))
        return self.decoder([scale(one) for scale, one in zip(self.scales, (F.avg_pool2d(made, 2), made, layers[1]))], self.pixels(layers[3]))


# box: a query that says it is an object, and keeps most of what it claims once each pixel has picked one, is an object; each pixel then goes to the one of these that claims it most (Mask2Former's panoptic merge, with no pixel left out)
def answered(out, size, sure=SURE):
    score = out["pred_logits"][0].float().softmax(-1)[:, 0]
    kept = (score > sure).nonzero()[:, 0]
    if not len(kept):
        kept = score.argmax()[None]
    claimed = F.interpolate(out["pred_masks"][0][kept].float(), size, mode="bilinear", align_corners=False).sigmoid()
    first = (score[kept][:, None, None, None] * claimed).argmax(0)
    own = torch.stack([(first == i).sum() / (claimed[i] >= 0.5).sum().clamp(min=1) for i in range(len(kept))])
    whole = own >= KEPT if (own >= KEPT).any() else own == own.max()
    return (score[kept][whole][:, None, None, None] * claimed[whole]).argmax(0)


def true_objects(labels):
    bodies, counts = labels.unique(return_counts=True)
    bodies = bodies[(bodies > 0) & (counts >= LEAST)]
    return [{"labels": torch.zeros(len(bodies), dtype=torch.long, device=labels.device), "masks": labels[None] == bodies[:, None, None, None]}]


# box: the loss after every layer, as in Mask2Former, one layer held at a time
def corrected(out, truth, criterion, share):
    layers, told = [out, *out["aux_outputs"]], []
    for layer in layers:
        said = {k: layer[k].detach().requires_grad_() for k in ("pred_logits", "pred_masks")}
        with torch.autocast("cuda", torch.bfloat16):
            losses = criterion(said, truth)
        sum(losses[k] * w for k, w in WEIGHTS.items()).mul(share).backward()
        told.append(said); last = losses if layer is out else last
    torch.autograd.backward([layer[k] for layer in layers for k in ("pred_logits", "pred_masks")], [said[k].grad for said in told for k in ("pred_logits", "pred_masks")])
    return torch.stack([last[k].detach() for k in WEIGHTS])


@torch.no_grad()
def measured(model, names, folder):
    scores = {sure: [] for sure in (SURE, 0.5)}
    for name in names:
        b = on_gpu(loaded(name, folder))
        with torch.autocast("cuda", torch.bfloat16):
            out = model(b["notes"], b["picture"])
        for sure, some in scores.items():
            groups = answered(out, b["labels"].shape[1:], sure)
            some.append([*roughly(groups, b["labels"], b["kinds"]), overlap(groups.flatten(), b["labels"].flatten())[1].mean(), len(groups.unique()), (b["labels"].unique(return_counts=True)[1] >= LEAST).sum().item()])
    return "\n".join(f"  sure {sure}: " + ", ".join(f"{n} {v:.3f}" for n, v in zip(NAMES, np.nanmean(np.array(some), 0))) for sure, some in scores.items())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--map", type=Path, required=True, help="one_brain.py's weights"); p.add_argument("--reader", type=Path, required=True, help="grouping_loss.py's map reader to start from"); p.add_argument("--coco", type=Path, required=True, help="Mask2Former's COCO weights, as its video recipe starts from")
    p.add_argument("--clips", nargs="+", help="learn these by heart"); p.add_argument("--streets", type=int, default=1200); p.add_argument("--steps", type=int, required=True); p.add_argument("--batch", type=int, default=4); p.add_argument("--every", type=int, default=200); p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--folder", type=Path, default=Path.home() / "outputs/one_brain/brain_notes"); p.add_argument("--resume", type=Path, help="continue this run from its resume.pt"); p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    torch.manual_seed(0); rng = np.random.default_rng(0)
    brain = OneBrain().cuda(); brain.load_state_dict(torch.load(args.map, map_location="cuda"))
    trained = torch.load(args.reader, map_location="cuda"); brain.map.load_state_dict(trained["map"]); brain.picture.load_state_dict(trained["picture"])
    names = args.clips or [str(n) for n in rng.permutation(sorted({q.stem for q in STREET_MANY.glob("scene_*.npz")} - {*STREETS_UNSEEN}))[:args.streets]]
    save_notes(brain, [*names, *STREET_VAL], args.folder)
    model = ObjectQueries(brain).cuda(); model.start_from(args.coco); del brain; torch.cuda.empty_cache()
    model.map.res_blocks[4:].requires_grad_(False); model.map.output.requires_grad_(False)
    matcher = official("mask2former_video.modeling.matcher").VideoHungarianMatcher(WEIGHTS["loss_ce"], WEIGHTS["loss_mask"], WEIGHTS["loss_dice"], POINTS)
    criterion = official("mask2former_video.modeling.criterion").VideoSetCriterion(1, matcher, WEIGHTS, 0.1, ["labels", "masks"], POINTS, 3.0, 0.75).cuda()
    learning = [q for q in model.parameters() if q.requires_grad]
    optimiser = torch.optim.AdamW(learning, args.lr, weight_decay=0 if args.clips else 0.05)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimiser, lambda s: min(1, (s + 1) / 10) * (1 if args.clips else (1 - s / args.steps) ** 0.9))
    args.out.mkdir(parents=True, exist_ok=True)
    order = [n for _ in range(args.steps * args.batch // len(names) + 1) for n in rng.permutation(names)][:args.steps * args.batch]
    done = 0
    if args.resume:
        saved = torch.load(args.resume, map_location="cpu"); done = saved["step"]
        model.load_state_dict(saved["model"]); optimiser.load_state_dict(saved["optimiser"]); schedule.load_state_dict(saved["schedule"])
    order = order[done * args.batch:]
    recent, began = [], time.time()
    with ThreadPoolExecutor(4) as pool:
        coming = [pool.submit(loaded, n, args.folder) for n in order[:6]]
        for i, name in enumerate(order):
            b = on_gpu(coming.pop(0).result())
            if i + 6 < len(order):
                coming.append(pool.submit(loaded, order[i + 6], args.folder))
            with torch.autocast("cuda", torch.bfloat16):
                out = model(b["notes"], b["picture"])
            recent.append(corrected(out, true_objects(b["labels"]), criterion, 1 / args.batch)); del out
            assert recent[-1].isfinite().all(), name
            if (i + 1) % args.batch:
                continue
            step = done + (i + 1) // args.batch
            nn.utils.clip_grad_norm_(learning, 0.01)
            optimiser.step(); schedule.step(); optimiser.zero_grad()
            if step % 25 == 0:
                print(f"step {step}: object or not, pixels, dice of the last layer", *[f"{v:.4f}" for v in torch.stack(recent).mean(0).tolist()], f"({(time.time() - began) / (step - done):.2f} s a step, {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB)", flush=True); recent = []
            if step % args.every == 0:
                if not args.clips:
                    print(f"step {step} val:\n" + measured(model, STREET_VAL, args.folder), flush=True)
                print(f"step {step} learned:\n" + measured(model, names[:15], args.folder), flush=True)
                torch.save(model.state_dict(), args.out / f"step{step}.pt")
                torch.save({"model": model.state_dict(), "optimiser": optimiser.state_dict(), "schedule": schedule.state_dict(), "step": step}, args.out / "resume.pt")


if __name__ == "__main__":
    main()
