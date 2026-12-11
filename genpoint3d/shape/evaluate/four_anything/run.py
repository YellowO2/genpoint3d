import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

import anything4d
import sam3d_objects.model.backbone.tdfy_dit.modules.sparse.attention.full_attn
from anything4d.pipeline.pose_smoothing import smooth_layout
from anything4d.pipeline.video_to_4d import VideoTo4DPipeline
from pytorch3d.transforms import quaternion_to_matrix
from sam3d_objects.data.dataset.tdfy.transforms_3d import compose_transform

WORKSPACE, CKPT, SEED, SMOOTH = "checkpoints/sam3d_objscale", "checkpoints/4danything", 42, 5


def load_pipe():
    ss_cfg, slat_cfg = json.load(open("anything4d/configs/backbone_ss.json")), json.load(open("anything4d/configs/backbone_slat.json"))
    for c in (ss_cfg, slat_cfg):
        c["model"]["warm_start_ckpt"] = c.get("warm_start_ckpt")
    return VideoTo4DPipeline.from_pretrained(workspace_dir=WORKSPACE, ss_model_cfg=ss_cfg["model"], slat_model_cfg=slat_cfg["model"],
                                             ss_ckpt=f"{CKPT}/ss.pt", slat_ckpt=f"{CKPT}/slat.pt", use_pointmap=True, device="cuda", shared_noise="all")


def pointmap(depth, K):
    H, W = depth.shape
    v, u = np.mgrid[0:H, 0:W]
    x, y = (u + 0.5 - K[0, 2]) / K[0, 0] * depth, (v + 0.5 - K[1, 2]) / K[1, 1] * depth
    return np.stack([-x, -y, depth]).astype(np.float32)


def shape_and_layout(pipe, clip, segment, frames):
    images = [clip["frames"][t] for t in frames]
    masks = [(clip["seg"][t] == segment).astype(np.uint8) * 255 for t in frames]
    pointmaps = [pointmap(clip["depth"][t], clip["intrinsics"]) for t in frames]
    with torch.no_grad(), pipe.device:
        ss_input = pipe._batch_inputs(images, masks, pipe.ss_preprocessor, pointmaps=pointmaps)
        torch.manual_seed(SEED)
        ss = pipe.sample_sparse_structure(ss_input, num_frames=len(frames))
        layout = smooth_layout(pipe._decode_layout(ss, len(frames), scene=(ss_input["pointmap_scale"], ss_input["pointmap_shift"])), SMOOTH)
        matrix = [compose_transform(scale=p["scale"], rotation=quaternion_to_matrix(p["rotation"][None]), translation=p["translation"][None])
                  .get_matrix()[0].float().cpu().numpy() for p in layout]
    return ss["coords"].cpu().numpy().astype(np.int16), np.stack(matrix)


def main():
    root, part, parts, names = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), [Path(c).name for c in sys.argv[4:]]
    (root / "a4d").mkdir(exist_ok=True)
    start = time.time()
    pipe = load_pipe()
    print(f"pipeline loaded in {time.time() - start:.0f} s, {torch.cuda.memory_allocated() / 1e9:.1f} GB", flush=True)
    for file in [root / "clips" / f"{name}.npz" for name in names[part::parts]]:
        done = root / "a4d" / file.name
        if done.exists():
            continue
        clip, out = np.load(file), {}
        out["body"] = clip["body"]
        for k, segment in enumerate(clip["segment"]):
            frames = np.flatnonzero(clip["seen"][:, k])
            torch.cuda.reset_peak_memory_stats()
            begin = time.time()
            out[f"coords{k}"], out[f"matrix{k}"] = shape_and_layout(pipe, clip, segment, frames)
            out[f"frames{k}"] = frames
            print(f"{file.stem} body {clip['body'][k]}: {len(frames)} frames, {(out[f'coords{k}'][:, 0] == 0).sum()} voxels in frame 0, "
                  f"{time.time() - begin:.0f} s, peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)
        np.savez(done, **out)


if __name__ == "__main__":
    main()
