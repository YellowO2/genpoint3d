# box: a test of the map: the slots group the tags in place of the grouping rule; Mask2Former's own video decoder, matcher and loss, each slot looks at the tags and answers with one tag or says it is nothing, and every pixel goes to the slot most like its own tag; the brain is frozen, the tags too unless --tags-learn
import argparse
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
from torch.utils.checkpoint import checkpoint
from genpoint3d.model.data import STREET_MANY
from genpoint3d.model.grouping_loss import NAMES, loaded, save_notes, tags_of
from genpoint3d.model.one_brain import LEAST, MANY_FRAMES, STREET_VAL, STREETS_UNSEEN, WHICH, OneBrain, on_gpu, overlap, roughly

SOURCE = Path.home() / "src"
QUERIES, WIDTH, LAYERS, POINTS = 200, 256, 9, 12544
WEIGHTS = {"loss_ce": 2, "loss_mask": 5, "loss_dice": 5}
SURE, KEPT = 0.8, 0.8
COARSER, SIZES = (16, 8, 4), (0, 200, 1000, 5000, np.inf)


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


class ObjectQueries(nn.Module):
    def __init__(self, brain):
        super().__init__()
        self.reader, self.map, self.picture = [brain], brain.map, brain.picture
        self.scales = nn.ModuleList(nn.Sequential(nn.Conv2d(WHICH, WIDTH, 1), nn.GroupNorm(32, WIDTH)) for _ in COARSER)
        decoder = official("mask2former_video.modeling.transformer_decoder.video_mask2former_transformer_decoder").VideoMultiScaleMaskedTransformerDecoder
        self.decoder = decoder(WIDTH, True, num_classes=1, hidden_dim=WIDTH, num_queries=QUERIES, nheads=8, dim_feedforward=2048, dec_layers=LAYERS, pre_norm=False, mask_dim=WHICH + 1, enforce_input_project=False, num_frames=MANY_FRAMES)
        self.decoder.mask_embed.register_forward_hook(lambda layer, given, made: setattr(self, "answers", made))

    def start_from(self, file):
        with open(file, "rb") as f:
            saved = OnlyArrays(f, encoding="latin1").load()["model"]
        ours = self.decoder.state_dict()
        given = {k: torch.from_numpy(np.asarray(v)) for k, v in ((k.removeprefix("sem_seg_head.predictor.").replace("static_query", "query_feat"), v) for k, v in saved.items() if k.startswith("sem_seg_head.predictor."))}
        taken = {k: v for k, v in given.items() if k in ours and v.shape == ours[k].shape}
        assert set(ours) - set(taken) == {f"{layer}.{kind}" for layer in ("class_embed", "mask_embed.layers.2") for kind in ("weight", "bias")}, set(ours) - set(taken)
        self.decoder.load_state_dict(ours | taken)

    def forward(self, notes, pictures):
        with torch.autocast("cuda", enabled=False):
            tags = torch.cat([checkpoint(tags_of, self.reader[0], note, picture, use_reentrant=False) for note, picture in zip(notes.split(1), pictures.split(1))])
            pixels = F.pad(tags * WHICH ** 0.5, (0, 0, 0, 0, 0, 1), value=1)
        out = self.decoder([scale(F.avg_pool2d(tags, size)) for scale, size in zip(self.scales, COARSER)], F.avg_pool2d(pixels, 2))
        return out if torch.is_grad_enabled() else out | {"pred_masks": torch.einsum("bqc,tchw->bqthw", self.answers, pixels.to(self.answers.dtype))}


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


def true_ones(labels):
    bodies, counts = labels.unique(return_counts=True)
    return bodies[(bodies > 0) & (counts >= LEAST)]


def true_objects(labels):
    bodies = true_ones(labels)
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
    scores, sizes = {sure: [] for sure in (SURE, 0.5)}, []
    for name in names:
        b = on_gpu(loaded(name, folder))
        with torch.autocast("cuda", torch.bfloat16):
            out = model(b["notes"], b["picture"])
        views = torch.stack([(b["labels"] == body).sum((1, 2)).max() for body in true_ones(b["labels"])]).cpu().numpy()
        for sure, some in scores.items():
            groups = answered(out, b["labels"].shape[1:], sure)
            ious = overlap(groups.flatten(), b["labels"].flatten())[1]
            if sure == SURE:
                sizes.append(np.stack([views, ious > 0.5], 1))
            some.append([*roughly(groups, b["labels"], b["kinds"]), ious.mean(), len(groups.unique()), (b["labels"].unique(return_counts=True)[1] >= LEAST).sum().item()])
    views, right = np.concatenate(sizes).T
    return "  over 0.5 IoU by biggest view, under 200, 1,000, 5,000 px and larger: " + ", ".join(f"{right[(views >= low) & (views < high)].mean():.3f}" for low, high in zip(SIZES, SIZES[1:])) + "\n" + "\n".join(f"  sure {sure}: " + ", ".join(f"{n} {v:.3f}" for n, v in zip(NAMES, np.nanmean(np.array(some), 0))) for sure, some in scores.items())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--map", type=Path, required=True, help="one_brain.py's weights"); p.add_argument("--reader", type=Path, required=True, help="grouping_loss.py's map reader to start from"); p.add_argument("--coco", type=Path, required=True, help="Mask2Former's COCO weights, as its video recipe starts from")
    p.add_argument("--tags-learn", action="store_true"); p.add_argument("--init", type=Path, help="start from the weights of an earlier run")
    p.add_argument("--clips", nargs="+", help="learn these by heart"); p.add_argument("--streets", type=int, default=1200); p.add_argument("--steps", type=int, required=True); p.add_argument("--batch", type=int, default=4); p.add_argument("--every", type=int, default=200); p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--folder", type=Path, default=Path.home() / "outputs/one_brain/brain_notes"); p.add_argument("--resume", type=Path, help="continue this run from its resume.pt"); p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    torch.manual_seed(0); rng = np.random.default_rng(0)
    brain = OneBrain().cuda(); brain.load_state_dict(torch.load(args.map, map_location="cuda"))
    trained = torch.load(args.reader, map_location="cuda"); brain.map.load_state_dict(trained["map"]); brain.picture.load_state_dict(trained["picture"])
    names = args.clips or [str(n) for n in rng.permutation(sorted({q.stem for q in STREET_MANY.glob("scene_*.npz")} - {*STREETS_UNSEEN}))[:args.streets]]
    brain.requires_grad_(False); brain.map.requires_grad_(args.tags_learn); brain.picture.requires_grad_(args.tags_learn); save_notes(brain, [*names, *STREET_VAL], args.folder)
    model = ObjectQueries(brain).cuda(); model.start_from(args.coco)
    if args.init:
        model.load_state_dict(torch.load(args.init, map_location="cuda"))
    torch.cuda.empty_cache()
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
