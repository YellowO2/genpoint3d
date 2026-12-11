"""Step 3 check: ShapeR as released, its balance preset (16 views, 25 steps), on each sample; its mesh, seconds and peak GPU memory."""

import argparse
import json
import os
import random
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import omegaconf
import torch
import trimesh
from scipy.spatial import cKDTree

SHAPER = Path(os.environ.get("SHAPER_SRC", Path.home() / "scratch" / "shaper_src_ok")) / "ShapeR"
WEIGHTS = SHAPER / "checkpoints"
VIEWS, TOKEN_MULTIPLIER, STEPS, FACES = 16, 4, 25, 125000
CHECK_SAMPLES = 100000


def pinhole_or_fisheye(rectify):
    def rectify_images(images, masks, camera_params):
        if camera_params.shape[-2:] != (4, 4):
            return rectify(images, masks, camera_params)
        return images.numpy(), ((masks[..., 0].numpy() > 0) * 255).astype(np.uint8), camera_params.numpy().copy()
    return rectify_images


def load():
    os.chdir(SHAPER)
    sys.path.insert(0, str(SHAPER))
    dino = Path("/tmp/dinov2/checkpoints/dinov2_vitl14_reg4_pretrain.pth")
    dino.parent.mkdir(parents=True, exist_ok=True)
    if not dino.exists():
        shutil.copy(WEIGHTS / dino.name, dino)
    import dataset.image_processor as image_processor
    from model.text import hf_embedder
    image_processor.rectify_images = pinhole_or_fisheye(image_processor.rectify_images)
    hf_embedder.load_t5 = lambda device, max_length=256: hf_embedder.HFEmbedder(str(WEIGHTS / "t5-v1_1-xl"), is_clip=False, max_length=max_length, torch_dtype=torch.bfloat16).to(device)
    hf_embedder.load_clip = lambda device: hf_embedder.HFEmbedder(str(WEIGHTS / "clip-vit-large-patch14"), is_clip=True, max_length=77, torch_dtype=torch.bfloat16).to(device)
    from model.flow_matching.shaper_denoiser import ShapeRDenoiser
    from model.vae3d.autoencoder import MichelangeloLikeAutoencoderWrapper
    device = torch.device("cuda")
    config = omegaconf.OmegaConf.load(WEIGHTS / "config.yaml")
    model = ShapeRDenoiser(config).to(device)
    model.convert_to_bfloat16()
    model.load_state_dict(torch.load(WEIGHTS / "019-0-bfloat16.ckpt", map_location=device, weights_only=False), strict=False)
    vae = MichelangeloLikeAutoencoderWrapper(str(WEIGHTS / "vae-088-0-bfloat16.ckpt"), device)
    text = hf_embedder.TextFeatureExtractor(device=device).to(torch.bfloat16)
    model = torch.compile(model, fullgraph=True).eval()
    vae.model.use_udf_extraction = True
    vae.model.udf_iso = 0.375
    scales = vae.model.get_token_scales()
    chance = np.zeros_like(scales)
    chance[6] = 1.0
    vae.model.set_inference_scale_probabilities(chance)
    token_shape = (1, int(scales[np.argmax(chance)].item()) * TOKEN_MULTIPLIER, vae.get_embed_dim())
    shifted = getattr(config.fm_transformer, "time_sampler", "lognorm") == "flux"
    return config, model, vae, text, token_shape, shifted, device


def gap_share(made, true_vertices, true_faces):
    true = trimesh.sample.sample_surface(trimesh.Trimesh(true_vertices, true_faces, process=False), CHECK_SAMPLES, seed=0)[0]
    made = trimesh.sample.sample_surface(made, CHECK_SAMPLES, seed=0)[0]
    size = float((true.max(0) - true.min(0)).max())
    return 0.5 * (cKDTree(made).query(true)[0].mean() + cKDTree(true).query(made)[0].mean()) / size


def main():
    p = argparse.ArgumentParser()
    p.add_argument("samples", nargs="+", type=Path)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    samples = [s.resolve() for s in args.samples]
    config, model, vae, text, token_shape, shifted, device = load()
    from dataset.shaper_dataset import InferenceDataset
    from postprocessing.helper import remove_floating_geometry
    for sample in samples:
        out = sample.with_name(f"{sample.stem}_shaper_s{args.seed}.npz")
        if out.exists():
            continue
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        started = time.time()
        data = InferenceDataset(config, paths=[str(sample)], override_num_views=VIEWS)
        batch = data.custom_collate([data[0]])
        batch = InferenceDataset.move_batch_to_device(batch, device, dtype=torch.bfloat16)
        with torch.no_grad():
            latents = model.infer_latents(batch, token_shape=token_shape, text_feature_extractor=text, num_steps=STEPS, use_shifted_sampling=shifted)
            mesh = vae.infer_mesh_from_latents(latents)[0]
        mesh = remove_floating_geometry(mesh)
        if len(mesh.faces) > FACES:
            mesh = mesh.simplify_quadric_decimation(face_count=FACES)
        mesh = data.rescale_back(0, mesh, False)
        torch.cuda.synchronize()
        seconds, peak_gb = time.time() - started, torch.cuda.max_memory_allocated() / 1e9
        np.savez(out, vertices=np.asarray(mesh.vertices), faces=np.asarray(mesh.faces))
        info = {"sample": str(sample), "seconds": seconds, "peak_gb": peak_gb, "views": int(batch["images"].shape[1]), "points": len(batch["semi_dense_points_orig"][0])}
        if "vertices" in batch:
            info["chamfer_share_vs_own_truth"] = gap_share(mesh, batch["vertices"][0] / float(batch["scale"][0]), batch["faces"][0])
        out.with_suffix(".json").write_text(json.dumps(info))
        print(json.dumps(info), flush=True)


if __name__ == "__main__":
    main()
