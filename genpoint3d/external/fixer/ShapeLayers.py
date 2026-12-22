"""Step 3.1, the shape layers: 3D-Fixer's structure stage."""

import os

import torch
import torch.nn.functional as F
from einops import rearrange, repeat
from torch import nn
from torchvision import transforms
from threeDFixer import models
from threeDFixer.moge.model.v2 import MoGeModel
from threeDFixer.pipelines.samplers import FlowEulerGuidanceIntervalSampler

from genpoint3d.external.fixer.Body import FEATURE_SIZE

STAGES = ("coarse", "fine")
CHANNELS = 1024
SIGMA_MIN = 1e-5
SAMPLING = {"steps": 25, "cfg_strength": 5.0, "cfg_interval": (0.5, 1.0), "rescale_t": 3.0}
TRUE_DEPTH_RATIO = 0.0
TRELLIS = "microsoft/TRELLIS-image-large/ckpts"
DINO, MOGE, PATCH = "dinov2_vitl14_reg", "../moge-2-vitl/model.pt", 14
IMAGE_TOKENS = ("instance_masked", "instance", "scene")


def widened(layer):
    wide = nn.Linear(2 * layer.in_features, layer.out_features).to(layer.weight.device)
    with torch.no_grad():
        wide.weight.zero_()
        wide.weight[:, : layer.in_features] = layer.weight
        wide.bias.copy_(layer.bias)
    return wide


class _PlusLatent(nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.points = layer
        self.look = nn.Linear(layer.in_features, layer.out_features, bias=False).to(layer.weight.device)
        nn.init.zeros_(self.look.weight)

    def forward(self, h):
        points, latent = h.chunk(2, -1)
        return self.points(points) + self.look(latent)


class _Stage(nn.Module):
    def __init__(self, control):
        super().__init__()
        control.convert_to_fp32()
        control.dtype = torch.float32
        control.input_layer_mask_partial = widened(control.input_layer_mask_partial)
        self.control = control
        self.feature = nn.Linear(FEATURE_SIZE, 3 * CHANNELS)
        nn.init.zeros_(self.feature.weight)
        nn.init.zeros_(self.feature.bias)
        self.sees_latent = False

    def see_latent(self):
        self.control.input_layer_vox_partial = _PlusLatent(self.control.input_layer_vox_partial)
        self.sees_latent = True

    def forward(self, x_t, t, cond, forzen_denoiser, est_depth_ratio):
        added = self.feature(cond["feature"]).view(-1, 3, CHANNELS)
        tokens = [cond[name] + added[:, i: i + 1] if name in cond else added[:, i: i + 1] for i, name in enumerate(IMAGE_TOKENS)]
        points = torch.cat([cond["points"], x_t], 1) if self.sees_latent else cond["points"]
        fixer_cond = {"cond_partial_vox": points, "cond_partial_vox_mask": cond["mask"], "cond_instance_masked": tokens[0],
                      "cond_instance": tokens[1], "cond_scene": tokens[2]}
        return self.control(x_t, t, fixer_cond, forzen_denoiser=forzen_denoiser, est_depth_ratio=est_depth_ratio)


class _ImageEncoders(nn.Module):
    def __init__(self, weights):
        super().__init__()
        self.dino = torch.hub.load("facebookresearch/dinov2", DINO, pretrained=True).eval().requires_grad_(False)
        self.moge = MoGeModel.from_pretrained(os.path.join(weights, MOGE)).eval().requires_grad_(False)
        self.normalise = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

    def dino_tokens(self, image):
        features = self.dino(self.normalise(image), is_training=True)["x_prenorm"]
        return F.layer_norm(features, features.shape[-1:])

    def moge_tokens(self, image):
        count = (image.shape[-2] // PATCH) * (image.shape[-1] // PATCH)
        features = rearrange(self.moge.infer_feature_tokens(image, num_tokens=count, tokens_layer=0), "b c h w -> b (h w) c")
        return F.layer_norm(features, features.shape[-1:])

    @torch.no_grad()
    def forward(self, instance, scene):
        instance_rgb, instance_alpha = instance.split([3, 1], dim=1)
        scene_rgb, scene_alpha = scene.split([3, 1], dim=1)
        masked, whole, alpha, scene_mask = self.dino_tokens(torch.cat([instance_rgb * instance_alpha, instance_rgb, repeat(instance_alpha, "b c ... -> b (n c) ...", n=3),
                                                                       repeat(scene_alpha, "b c ... -> b (n c) ...", n=3)])).chunk(4)
        return {"instance_masked": masked, "instance": torch.cat([whole, alpha], 1), "scene": torch.cat([self.moge_tokens(scene_rgb), scene_mask], 1)}


class ShapeLayers(nn.Module):
    def __init__(self, weights, image=False):
        super().__init__()
        self.image = _ImageEncoders(weights) if image else None
        self.flow = models.from_pretrained(os.path.join(weights, "ckpts/ss_flow_img_dit_L_16l8_fp16")).eval().requires_grad_(False)
        self.encoder = models.from_pretrained(os.path.join(weights, TRELLIS, "ss_enc_conv3d_16l8_fp16")).eval().requires_grad_(False)
        self.decoder = models.from_pretrained(os.path.join(weights, TRELLIS, "ss_dec_conv3d_16l8_fp16")).eval().requires_grad_(False)
        self.stages = nn.ModuleDict({stage: _Stage(models.from_pretrained(os.path.join(weights, f"ckpts/scene_ss_{stage}_flow_img_dit_L_16l8_fp16")))
                                     for stage in STAGES})
        self.sampler = FlowEulerGuidanceIntervalSampler(SIGMA_MIN)
        self.sampling = dict(SAMPLING)
        self.depth_ratio = TRUE_DEPTH_RATIO

    def checkpointed(self):
        for block in [*self.flow.blocks, *self.stages["coarse"].control.blocks, *self.stages["fine"].control.blocks]:
            block.use_checkpoint = True

    @torch.no_grad()
    def encode(self, occupancy):
        return self.encoder(occupancy.float(), sample_posterior=False)

    def velocity(self, stage, x_t, t, cond):
        ratio = torch.full((len(x_t),), self.depth_ratio * 1000, device=x_t.device)
        with torch.autocast("cuda", dtype=torch.float16):
            return self.stages[stage](x_t, t * 1000, cond, forzen_denoiser=self.flow, est_depth_ratio=ratio).float()

    def conditions(self, batch, device):
        cond = {"points": self.encode(batch["points"].to(device)), "mask": batch["mask"].to(device), "feature": batch["feature"].to(device)}
        if self.image is not None and "instance" in batch:
            cond.update(self.image(batch["instance"].to(device), batch["scene"].to(device)))
        return cond

    def sample(self, stage, stage_input, seed):
        device = next(self.decoder.parameters()).device
        return self.sampled(stage, self.conditions({k: v[None] for k, v in vars(stage_input).items() if v is not None}, device), seed)

    @torch.no_grad()
    def sampled(self, stage, cond, seed):
        device = next(self.decoder.parameters()).device
        noise = torch.randn(1, self.flow.in_channels, *(self.flow.resolution,) * 3, generator=torch.Generator(device).manual_seed(seed), device=device)
        ratio = torch.full((1,), self.depth_ratio * 1000, device=device)
        with torch.autocast("cuda", dtype=torch.float16):
            latent = self.sampler.sample(self.stages[stage], noise, cond=cond, neg_cond={k: torch.zeros_like(v) for k, v in cond.items()},
                                         forzen_denoiser=self.flow, est_depth_ratio=ratio, verbose=False, **self.sampling).samples
            return (self.decoder(latent.float()) > 0)[0, 0].cpu().numpy()
