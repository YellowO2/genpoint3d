# box: Pi4's geometry decoder and its camera and depth readers, from the published weights
import importlib
import sys
import types
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

STEPS = 16
PI4 = Path.home() / "src/Pi4/pi4/models"
for package, folder in [("pi4_parts", PI4), ("pi4_parts.heads", PI4 / "heads")]:
    sys.modules[package] = types.ModuleType(package); sys.modules[package].__path__ = [str(folder)]
BLOCKS = importlib.import_module("pi4_parts.layers")
CAMERA = importlib.import_module("pi4_parts.heads.camera")
POINT = importlib.import_module("pi4_parts.heads.point")


def time_gates(weights, prefix, step):
    hidden = F.silu(weights[f"{prefix}.encoding"][step] @ weights[f"{prefix}.proj.0.weight"].T + weights[f"{prefix}.proj.0.bias"])
    return (hidden @ weights[f"{prefix}.proj.2.weight"].T + weights[f"{prefix}.proj.2.bias"] + 1).reshape(3, 1, 1, 1024)


def part(weights, prefix):
    return {k.removeprefix(prefix): v for k, v in weights.items() if k.startswith(prefix)}


class Pi4Extended(nn.Module):
    def __init__(self):
        super().__init__()
        weights = load_file(hf_hub_download("yyfz233/Pi4", "model.safetensors"))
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
