# box: Pi4's decoders and its camera and depth readers, from the published weights
import importlib
import sys
import types
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from torch.utils.checkpoint import checkpoint

STEPS, LATE, REGISTERS = 16, 6, 5
PI4 = Path.home() / "src/Pi4/pi4/models"
for package, folder in [("pi4_parts", PI4), ("pi4_parts.heads", PI4 / "heads")]:
    sys.modules[package] = types.ModuleType(package); sys.modules[package].__path__ = [str(folder)]
BLOCKS = importlib.import_module("pi4_parts.layers")
DECODERS = importlib.import_module("pi4_parts.decoder")
ENCODER = importlib.import_module("pi4_parts.encoder")
CAMERA = importlib.import_module("pi4_parts.heads.camera")
POINT = importlib.import_module("pi4_parts.heads.point")


def time_gates(weights, prefix, step):
    hidden = F.silu(weights[f"{prefix}.encoding"][step] @ weights[f"{prefix}.proj.0.weight"].T + weights[f"{prefix}.proj.0.bias"])
    return (hidden @ weights[f"{prefix}.proj.2.weight"].T + weights[f"{prefix}.proj.2.bias"] + 1).reshape(3, 1, 1, 1024)


def published():
    return load_file(hf_hub_download("yyfz233/Pi4", "model.safetensors"))


def part(weights, prefix):
    return {k.removeprefix(prefix): v for k, v in weights.items() if k.startswith(prefix)}


# box: Pi4 up to its motion notes and its camera
class Pi4Reader(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder, self.geometry_decoder, self.motion_decoder, self.camera_head = ENCODER.Encoder(), DECODERS.GeometryDecoder(), DECODERS.MotionDecoder(), CAMERA.CameraHead()
        self.load_state_dict({k: v for k, v in published().items() if k.split(".")[0] in dict(self.named_children())})


# box: Pi4's last two motion passes, trained at their own rate
class LastPasses(nn.Module):
    def __init__(self):
        super().__init__()
        self.motion = DECODERS.MotionDecoder()
        self.motion.load_state_dict(part(published(), "motion_decoder."))
        for steered in (self.motion.frame_condition, self.motion.global_condition, self.motion.frame_gates, self.motion.global_gates):
            steered.requires_grad_(False)

    def forward(self, late, geometry):
        B, T, N, C = late.shape
        side = int((N - REGISTERS) ** 0.5)
        positions = BLOCKS.patch_positions(B * T, side, side, late.device)
        by_frame, by_clip = geometry.float().reshape(B * T, N, C), geometry.float().reshape(B, T * N, C)
        features, motion = late.float(), self.motion
        light = lambda block, *inputs, **steering: checkpoint(block, *inputs, use_reentrant=False, **steering)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for index in range(LATE, 8):
                features = light(motion.frame_block, features.reshape(B * T, N, C), positions, gates=motion.frame_gates(index, B * T), modulation=motion.frame_condition(by_frame, index))
                features = light(motion.global_block, features.reshape(B, T * N, C), gates=motion.global_gates(index, B), modulation=motion.global_condition(by_clip, index))
            return light(motion.readout, features.reshape(B * T, N, C), positions).float()[:, REGISTERS:].reshape(B, T, N - REGISTERS, C)


class Pi4Extended(nn.Module):
    def __init__(self):
        super().__init__()
        weights = published()
        for name in ["frame_block", "global_block", "readout"]:
            block = BLOCKS.Block(1024, 16, normalize=True, scaled=True)
            block.load_state_dict(part(weights, f"geometry_decoder.{name}."))
            setattr(self, name, block)
        for name in ["frame_gates", "global_gates"]:
            self.register_buffer(name, torch.stack([time_gates(weights, f"geometry_decoder.{name}", step) for step in range(STEPS)]))
        self.camera = CAMERA.CameraHead()
        self.camera.load_state_dict(part(weights, "camera_head."))
        self.depth = BLOCKS.ConvPyramid((512, 256, 128, 64, 32), 3)
        self.depth.load_state_dict(part(weights, "point_head.points."))
        self.confidence = POINT.ConfidenceHead()
        self.confidence.load_state_dict(part(weights, "point_head.confidence."))

    def geometry(self, start, positions):
        T, N, C = start.shape
        features = start.float()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for step in range(STEPS):
                features = self.frame_block(features.reshape(T, N, C), positions, None, self.frame_gates[step])
                features = self.global_block(features.reshape(1, T * N, C), None, None, self.global_gates[step])
            return self.readout(features.reshape(T, N, C), positions).float()
