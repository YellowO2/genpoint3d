# box: Pi4's encoder, decoders and camera reader, from the published weights
import importlib
import sys
import types
from pathlib import Path
import torch.nn as nn
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

REGISTERS = 5
PI4 = Path.home() / "src/Pi4/pi4/models"
for package, folder in [("pi4_parts", PI4), ("pi4_parts.heads", PI4 / "heads")]:
    sys.modules[package] = types.ModuleType(package); sys.modules[package].__path__ = [str(folder)]
BLOCKS = importlib.import_module("pi4_parts.layers")
DECODERS = importlib.import_module("pi4_parts.decoder")
ENCODER = importlib.import_module("pi4_parts.encoder")
CAMERA = importlib.import_module("pi4_parts.heads.camera")


def published():
    return load_file(hf_hub_download("yyfz233/Pi4", "model.safetensors"))


# box: Pi4 up to its motion notes, its point head's notes and its camera
class Pi4Reader(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder, self.geometry_decoder, self.motion_decoder, self.camera_head = ENCODER.Encoder(), DECODERS.GeometryDecoder(), DECODERS.MotionDecoder(), CAMERA.CameraHead()
        self.load_state_dict({k: v for k, v in published().items() if k.split(".")[0] in dict(self.named_children())})
