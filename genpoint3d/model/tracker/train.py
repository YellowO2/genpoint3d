import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torchvision.ops import generalized_box_iou_loss, sigmoid_focal_loss

from genpoint3d.data.clips import split, stream
from genpoint3d.data.kubric_models import poses
from genpoint3d.evaluate.score import OUTPUTS, SEED, mean, objects_to_points, scored, seed_everything, summary, table
from genpoint3d.inputs.object_truth import true_mesh
from genpoint3d.model.tracker.data import DEPTH, STRIDE, cached, cell_depth, clip_inputs, collate, example, scene, starts_from
from genpoint3d.model.tracker.network import CNN_PIXEL, GRID, SAVES_MEMORY, Tracker, crop, on_image_at, sampled

INPUT, MODE = "true", "tracking"
VAL_ON = ("moving_seen",)
LR, WEIGHT_DECAY, GRAD_CLIP, WARMUP = 2e-4, 1e-4, 10.0, 0.03
GIOU_WEIGHT = 0.2
FOCAL_WEIGHT, DICE_WEIGHT = 20.0, 1.0
FLOW_WEIGHT, TRUST_WEIGHT, CELL_ON, SAME_POINT, FLOW_MAX, TRUSTED_RADII = 0.1, 1.0, 0.9, 0.1, 24.0, 0.02
ROUND_GAMMA = 0.8
MATCH_WEIGHT, POINT_NEAR = 0.1, 0.3
POST_LR = 0.1
OWN_REUSED, REPLAY_SIZE = 10, 16
WORKERS = 8
TWINS, GSO = "movi_objects", "data/gso"


CLIP = ("context", "patch_xyz", "cnn", "xyz_map", "camera", "focal", "unit", "radius", "alive", "shape", "shape_noise")
STARTS = ("frame_position", "frame_rotation", "last_move", "last_turn", "reference_position", "reference_rotation")


def on(x, device):
    if isinstance(x, dict):
        return {k: on(v, device) for k, v in x.items()}
    return tuple(on(v, device) for v in x) if isinstance(x, tuple) else x.to(device, non_blocking=True)


class Examples(torch.utils.data.Dataset):
    def __init__(self, names, fixed, images):
        self.names, self.fixed, self.images = names, fixed, images

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        return example(self.names[i], self.fixed, self.images)


def losses(out, radius, camera, xyz_map, shape, centres, rotations, boxes, boxed, everywhere):
    truth = crop(everywhere.float(), out["window"][0].float(), GRID).diagonal(dim1=1, dim2=3).transpose(1, 2)
    mask = out["mask"][0].flatten(-2).float()
    focal = sigmoid_focal_loss(mask, truth, reduction="mean")
    p = mask.sigmoid()
    dice = (1 - (2 * (p * truth).sum(-1) + 1) / (p.sum(-1) + truth.sum(-1) + 1)).mean()
    said, true = mask > 0, truth > 0.5
    mask_iou = (said & true).sum() / (said | true).sum().clamp_min(1)
    rounds = out["rounds_position"].shape[3]
    later = ROUND_GAMMA ** torch.arange(rounds - 1, -1, -1, device=radius.device)
    stages = [out["predicted"][0], out["coarse"][0], *out["rounds_position"][0].unbind(2)]
    off = [((p.float() - centres[0]).norm(dim=-1) / radius).mean() * (1.0 if k < 2 else later[k - 2]) for k, p in enumerate(stages)]
    box, true_box = out["box"][0][boxed].float(), boxes[boxed]
    box_loss = (box - true_box).abs().sum(-1).mean() + GIOU_WEIGHT * generalized_box_iou_loss(box, true_box, reduction="mean")
    turn_loss = ((out["rounds_rotation"][0].float() - rotations[:, :, None]).norm(dim=(-2, -1)).mean((0, 1)) * later).sum()
    flow_loss, trust_loss = (sum(weight * x for weight, x in zip(later, parts)) for parts in zip(*(
        flow_error(where, offset, trust, xyz, window, radius, centres[0], rotations, camera, xyz_map, everywhere, out["key"][0]) for where, offset, trust, xyz, window in
        zip(*(out[k][0].unbind(2) for k in ("rounds_where", "rounds_offset", "rounds_trust", "rounds_xyz", "rounds_window"))))))
    *model_parts, within = zip(*(model_error(match, point, trust, xyz, window, radius, centres[0], rotations, everywhere, shape / radius[:, None, None], out["point_seen"][0]) for match, point, trust, xyz, window in
        zip(*(out[k][0].unbind(2) for k in ("rounds_match", "rounds_point", "rounds_model_trust", "rounds_xyz", "rounds_window")))))
    match_loss, point_loss, model_trust_loss = (sum(weight * x for weight, x in zip(later, parts)) for parts in model_parts)
    loss = (FOCAL_WEIGHT * focal + DICE_WEIGHT * dice + sum(off) + turn_loss + box_loss + FLOW_WEIGHT * flow_loss + TRUST_WEIGHT * trust_loss
            + MATCH_WEIGHT * match_loss + point_loss + TRUST_WEIGHT * model_trust_loss)
    return loss, (focal.item(), dice.item(), mask_iou.item(), *(x.item() for x in off), turn_loss.item(), box_loss.item(), flow_loss.item(), trust_loss.item(),
                  match_loss.item(), point_loss.item(), model_trust_loss.item(), within[-1].item())


def model_error(match, point, trust, xyz, window, radius, centres, rotations, everywhere, points, point_seen):
    on = crop(everywhere.float(), window.float(), GRID).diagonal(dim1=1, dim2=3).transpose(1, 2) > CELL_ON
    piece = torch.einsum("tsji,tsnj->tsni", rotations, xyz.float() - centres[:, :, None]) / radius[:, None, None]
    distance, nearest = torch.cdist(piece, points.float().expand(len(piece), -1, -1, -1)).min(-1)
    valid = on & (distance < POINT_NEAR) & point_seen.gather(2, nearest)
    label = torch.where(valid, nearest, match.shape[-1] - 1)
    miss = point.float() - piece
    trusted = (valid & (miss.norm(dim=-1) < TRUSTED_RADII)).float()
    return (nn.functional.cross_entropy(match.float().flatten(0, 2), label.flatten()), miss.abs().sum(-1)[valid].sum() / valid.sum().clamp_min(1),
            nn.functional.binary_cross_entropy_with_logits(trust.float(), trusted), trusted.sum() / valid.sum().clamp_min(1))


def flow_error(where, offset, trust, xyz, window, radius, centres, rotations, camera, xyz_map, everywhere, key):
    T, S = xyz.shape[:2]
    objects = torch.arange(S, device=xyz.device)
    on = crop(everywhere.float(), window.float(), GRID).diagonal(dim1=1, dim2=3).transpose(1, 2) > CELL_ON
    piece = torch.einsum("tsji,tsnj->tsni", rotations, xyz.float() - centres[:, :, None])
    width = xyz_map.new_tensor(xyz_map.shape[-1:-3:-1]).float()
    errors, trusts = [], []
    for k, then in enumerate((torch.arange(T, device=xyz.device).sub(1).clamp(min=0)[:, None].expand(-1, S), key)):
        X = torch.einsum("tsij,tsnj->tsni", rotations[then, objects], piece) + centres[then, objects][:, :, None]
        uv = on_image_at(camera[then].float(), X) + CNN_PIXEL / width
        seen = ((sampled(xyz_map[then].float(), uv).permute(0, 2, 3, 1) - X).norm(dim=-1) < SAME_POINT * radius[:, None]) & ((uv >= 0) & (uv <= 1)).all(-1)
        target = (uv - where[:, :, k].float()) * width
        valid = on & seen & (target.abs() < FLOW_MAX).all(-1)
        miss = (offset[:, :, k].float() - target[:, :, None]).abs()
        looks = ROUND_GAMMA ** torch.arange(miss.shape[2] - 1, -1, -1, device=miss.device)
        errors.append(sum(weight * m.sum(-1)[valid].sum() for weight, m in zip(looks, miss.unbind(2))) / valid.sum().clamp_min(1))
        moved = where[:, :, k].float() + offset[:, :, k, -1].detach().float() / width
        lifted = sampled(xyz_map[then].float(), moved).permute(0, 2, 3, 1)
        trusted = (valid & ((lifted - X).norm(dim=-1) < TRUSTED_RADII * radius[:, None])).float()
        trusts.append(nn.functional.binary_cross_entropy_with_logits(trust[:, :, k].float(), trusted))
    return sum(errors), sum(trusts)


class Model:
    def __init__(self, rounds, cnn=None, fixed=False, compiled=False, root=None):
        self.root = root and Path(root)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.net = Tracker(rounds, trains_cnn=cnn is not None)
        if isinstance(cnn, str):
            self.net.encoder.load_state_dict({k[len("fnet."):]: v for k, v in torch.load(cnn, map_location="cpu").items() if k.startswith("fnet.")})
        if compiled:
            self.net.compile_blocks()
        self.net.to(self.device)
        self.fixed = fixed
        self.replay = []

    def trains_for(self, pre, post):
        def stage(step, steps):
            return min(1.0, (step + 1) / max(1.0, WARMUP * steps)) * (1 + math.cos(math.pi * step / max(1, steps))) / 2
        self.optimiser = torch.optim.AdamW(self.net.parameters(), lr=LR, weight_decay=0.0 if self.fixed else WEIGHT_DECAY, fused=self.device.type == "cuda")
        self.schedule = torch.optim.lr_scheduler.LambdaLR(self.optimiser, lambda step: stage(step, pre) if step < pre else POST_LR * stage(step - pre, post))

    def autocast(self):
        return torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda")

    def train_step(self, examples, own_share):
        if own_share and (not self.replay or random.random() < 1 / OWN_REUSED):  # own poses from a replay of past rollouts, a tenth fresh each step (Aurora)
            fresh = collate([on(batch, self.device) for batch, *_ in examples])
            with torch.no_grad(), self.autocast():
                own = self.net.rollout(*(fresh[k] for k in CLIP), fresh["start_position"])
            self.replay = self.replay[1 - REPLAY_SIZE:] + [(examples, on(own, "cpu"))]
        elif own_share:
            examples, own = random.choice(self.replay)
        examples = [on(x, self.device) for x in examples]
        own = on(own, self.device) if own_share else None
        parts = []
        for b, (batch, *labels) in enumerate(examples):  # one clip at a time, the gradients summed: no padding (gradient accumulation)
            if own_share:
                S = batch["radius"].shape[1]
                starts = starts_from(own["position"][b, :, :S].float(), own["rotation"][b, :, :S].float(), batch["start_position"][0])
                mine = torch.rand(batch["frame_position"].shape[1], device=self.device) < own_share
                batch = batch | {k: torch.where(mine.view(1, -1, *[1] * (batch[k].dim() - 2)), starts[k][None].to(batch[k].dtype), batch[k]) for k in STARTS}
            with self.autocast():
                out = self.net(*(batch[k] for k in CLIP + STARTS))
            loss, part = losses(out, batch["radius"][0], batch["camera"][0], batch["xyz_map"][0], batch["shape"][0], *labels)
            (loss / len(examples)).backward()
            parts.append(part)
        parts = np.mean(parts, 0).tolist()
        gradient = torch.nn.utils.clip_grad_norm_(self.net.parameters(), GRAD_CLIP).item()
        self.optimiser.step()
        self.optimiser.zero_grad(set_to_none=True)
        self.schedule.step()
        return (*parts, gradient)

    @torch.no_grad()
    def predict(self, clip):
        T = len(clip.frames)
        s = scene(clip.name, T, images=self.net.encoder is not None)
        cells = np.load(s["frames_dir"] / f"{clip.name}{DEPTH}")[:T]
        if not np.allclose(cells, cell_depth(clip.depth, cells.shape[-1] * STRIDE), rtol=1e-5):
            raise ValueError(f"clip {clip.name}: the cache's depth is not the depth the harness gave")
        batch = clip_inputs(s, self.device)
        with self.autocast():
            out = self.net.rollout(*(batch[k] for k in CLIP), batch["start_position"])
        twin = np.load(self.root / TWINS / f"{clip.name}.npz")
        objects = s["ids"].numpy() - 1
        pose = np.tile(np.eye(4), (T, len(objects), 1, 1))
        pose[..., :3, :3] = out["rotation"][0].double().cpu().numpy() @ poses(twin)[0][objects, 0]
        pose[..., :3, 3] = out["position"][0].double().cpu().numpy() * float(s["unit"])
        pose = np.linalg.inv(clip.world_to_cam[0]) @ pose
        meshes = {i: true_mesh(str(twin["asset"][k]), float(twin["scale"][k]), self.root / GSO) for i, k in enumerate(objects)}
        return objects_to_points(clip, meshes, pose[:clip.length]),np.ones((clip.length, len(clip.query_t)), bool)


def val_number(entry):
    return mean([entry["summary"][name][0] for name in VAL_ON])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--train-clips", type=int)
    p.add_argument("--val-clips", type=int)
    p.add_argument("--rounds", type=int, required=True, help="compare-and-correct rounds per frame")
    p.add_argument("--train-cnn", help="TAPIP3D's CNN (genpoint3d/external/tapip3d/extract_finder.py), trained with the rest from the frames; without it the cached frozen CNN maps are read")
    p.add_argument("--save-memory", action="store_true", help="gradient checkpointing of the blocks and the move reader: less memory, slower; for the laptop")
    p.add_argument("--compile", action="store_true", help="torch.compile each block (torch 2.15 on the laptop; NSCC's torch 2.11 fails in the backward pass)")
    p.add_argument("--overfit", type=int, help="this many train clips to train and val on, for the overfit checks (1, then about 32)")
    p.add_argument("--train-for", type=int, required=True, help="clips seen in pre-training (each frame from the true pose plus noise); the learning rate warms up and decays to zero over them")
    p.add_argument("--post-for", type=int, required=True, help="clips seen in post-training after it: the share of frames from its own poses rises from 0 to 1, at a tenth of the learning rate, with its own warmup and decay")
    p.add_argument("--clips", type=int, default=1, help="clips per step")
    p.add_argument("--init", help="a model.pt to start from (warm start)")
    p.add_argument("--eval-every", type=int, required=True, help="clips seen between vals")
    args = p.parse_args()
    SAVES_MEMORY[0] = args.save_memory
    pre, post, eval_every = args.train_for // args.clips, args.post_for // args.clips, args.eval_every // args.clips
    if (pre * args.clips, post * args.clips, eval_every * args.clips) != (args.train_for, args.post_for, args.eval_every):
        raise SystemExit("--train-for, --post-for and --eval-every must be whole numbers of steps (multiples of --clips)")
    steps = pre + post
    out = OUTPUTS / args.run
    if out.exists():
        raise SystemExit(f"{out} exists: name the run anew")
    seed_everything()
    train = [p for p in split(args.data, "train") if cached(p.name)][:args.overfit or args.train_clips]
    print(f"{len(train)} train clips with a cache", flush=True)
    val = train if args.overfit else split(args.data, "val")[:args.val_clips]
    model = Model(args.rounds, args.train_cnn, fixed=bool(args.overfit), compiled=args.compile, root=args.data)
    model.trains_for(pre, post)
    if args.init:
        weights = torch.load(args.init, map_location=model.device)
        loaded = model.net.load_state_dict(weights, strict=False)
        print(f"--init weights this model no longer has, dropped: {loaded.unexpected_keys}", flush=True)
        print(f"warm start from {args.init}; new parts start fresh: {loaded.missing_keys}", flush=True)
    out.mkdir(parents=True)
    log = {"run": args.run, "train_for": args.train_for, "post_for": args.post_for, "eval_every": args.eval_every, "train_clips": len(train),
           "overfit": args.overfit, "rounds": args.rounds, "train_cnn": args.train_cnn, "clips_per_step": args.clips, "init": args.init, "train_input": INPUT, "input": INPUT, "mode": MODE, "evals": []}
    order = np.random.default_rng(SEED).integers(len(train), size=steps * args.clips).tolist()
    loader = torch.utils.data.DataLoader(Examples([p.name for p in train], model.fixed, args.train_cnn is not None), batch_size=args.clips, sampler=order, collate_fn=list,
                                         num_workers=WORKERS, persistent_workers=True, pin_memory=True)
    parts, started, best, waited, busy, ready = [], time.time(), None, 0.0, [], time.time()
    for step, examples in enumerate(loader, 1):
        waited += time.time() - ready
        parts.append(model.train_step(examples, (step - pre) / post if step > pre else 0.0))
        if model.device.type == "cuda" and step % 10 == 0:
            busy.append(torch.cuda.utilization())
        ready = time.time()
        if step == 1:
            print(f"step 1 loss {np.round(parts[0], 4).tolist()}", flush=True)
        if step % eval_every:
            continue
        trained = time.time()
        per_clip = {clip.name: scored(model, clip, truth, INPUT, False) for clip, truth in stream(val, INPUT, MODE)}
        on_train = summary(list(per_clip.values()) if args.overfit else [scored(model, clip, truth, INPUT, False) for clip, truth in stream(train[:len(val)], INPUT, MODE)])
        entry = {"step": step, "clips_seen": step * args.clips, "loss": np.mean(parts, 0).round(4).tolist(), "summary": summary(list(per_clip.values())), "train_summary": on_train, "clips": per_clip,
                 "train_s": trained - started, "data_wait_s": waited, "val_s": time.time() - trained,
                 "gradient_p90": float(np.percentile([x[-1] for x in parts], 90)), "clipped": float(np.mean([x[-1] > GRAD_CLIP for x in parts])),
                 "gpu_busy": float(np.mean(busy)) if busy else None, "gpu_peak_gb": torch.cuda.max_memory_allocated() / 1e9 if busy else None}
        log["evals"].append(entry)
        parts, started, waited, busy = [], time.time(), 0.0, []
        if best is None or val_number(entry) > val_number(best):
            best = entry
            torch.save(model.net.state_dict(), out / "model.pt")
        log["best_step"] = best["step"]
        if step == steps:
            log["stopped"] = step
        (out / "log.json").write_text(json.dumps(log))
        print(f"step {step}  clips seen {step * args.clips}  learning rate {model.schedule.get_last_lr()[0]:.2e}  gradient p90 {entry['gradient_p90']:.2f}, clipped {entry['clipped']:.0%}  loss mask focal/dice/iou/centre off pred/coarse/each round/turn/box/flow/trust/match/point/model trust/share within 0.02 radii/gradient {entry['loss']}  val number {val_number(entry):.4f}  same on train clips {mean([on_train[k][0] for k in VAL_ON]):.4f}  train {entry['train_s']:.0f} s  "
              f"val {entry['val_s']:.0f} s  data wait {waited:.0f} s  gpu busy {entry['gpu_busy']}%  peak {entry['gpu_peak_gb']} GB\n" + table({args.run: entry["summary"]}), flush=True)
        if "stopped" in log:
            print(f"stopped at step {step}: best val {val_number(best):.4f} at step {best['step']} kept in {out / 'model.pt'}", flush=True)
            break


if __name__ == "__main__":
    main()
