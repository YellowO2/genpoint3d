import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch
from PIL import Image

import anything4d  # noqa: F401
import sam3d_objects.model.backbone.tdfy_dit.modules.sparse.attention.full_attn  # noqa: F401
from anything4d.pipeline.reconstruct import run_decoder
from anything4d.pipeline.video_to_4d import VideoTo4DPipeline

WORKSPACE, CKPT = "checkpoints/sam3d_objscale", "checkpoints/4danything"


def load_pipe():
    ss_cfg, slat_cfg = json.load(open("anything4d/configs/backbone_ss.json")), json.load(open("anything4d/configs/backbone_slat.json"))
    for c in (ss_cfg, slat_cfg):
        c["model"]["warm_start_ckpt"] = c.get("warm_start_ckpt")
    return VideoTo4DPipeline.from_pretrained(workspace_dir=WORKSPACE, ss_model_cfg=ss_cfg["model"], slat_model_cfg=slat_cfg["model"],
                                             ss_ckpt=f"{CKPT}/ss.pt", slat_ckpt=f"{CKPT}/slat.pt", use_pointmap=True, device="cuda", shared_noise="all")


def run_body(pipe, folder, stride):
    P = folder / "precompute"
    kept = np.arange(len(list((P / "frames").iterdir())))[::stride]
    names = [P / "frames" / f"{i:04d}.png" for i in kept]
    imgs = [np.asarray(Image.open(n).convert("RGB")) for n in names]
    msks = [np.asarray(Image.open(P / "masks" / n.name).convert("L")) > 127 for n in names]
    pms = list(np.load(P / "pointmaps.npz")["pointmaps"].astype(np.float32)[kept])
    torch.cuda.reset_peak_memory_stats()
    start = time.time()
    out = pipe.run_video(imgs, [m.astype(np.uint8) * 255 for m in msks], pointmaps=pms, seed=42, decode_formats=["gaussian"], pose_smooth_window=5)
    coords, feats, layout = out["slat"].coords.detach().cpu().numpy(), out["slat"].feats.detach().float().cpu().numpy(), out["layout"]
    del out
    backbone_seconds = time.time() - start
    model, canonical, frames, _ = run_decoder(coords, feats, len(imgs), WORKSPACE, f"{CKPT}/decoder.pt", 0)
    camera = np.stack([VideoTo4DPipeline.place_in_camera_space(g, layout[t]["rotation"][None], layout[t]["translation"][None], layout[t]["scale"], "cuda")
                       .get_xyz.detach().float().cpu().numpy() for t, g in enumerate(frames)])
    opacity = canonical.get_opacity.detach().float().cpu().numpy().reshape(-1)
    seconds, peak = time.time() - start, torch.cuda.max_memory_allocated() / 1e9
    del model, canonical, frames
    torch.cuda.empty_cache()
    np.savez_compressed(folder / "result.npz", camera=camera.astype(np.float32), opacity=opacity, kept=kept)
    return {"seconds": seconds, "backbone_seconds": backbone_seconds, "peak_gb": peak, "frames": len(imgs), "stride": stride, "gaussians": int(camera.shape[1])}


def main():
    root, part, parts, stride = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    names = (root / "names.txt").read_text().split()[part::parts]
    start = time.time()
    pipe = load_pipe()
    print(f"pipeline loaded in {time.time() - start:.0f} s, {torch.cuda.memory_allocated() / 1e9:.1f} GB", flush=True)
    for name in names:
        folder = root / "bodies" / name
        done = folder / "result.json"
        if done.exists() and (stride == 1 or "error" not in json.loads(done.read_text())):
            continue
        try:
            info = run_body(pipe, folder, stride)
        except Exception:
            info = {"error": traceback.format_exc(limit=3)}
            torch.cuda.empty_cache()
        (folder / "result.json").write_text(json.dumps(info))
        print(name, json.dumps(info), flush=True)


if __name__ == "__main__":
    main()
