# box: the brain, Pi4's geometry and motion halves run on from its encoder's saved tokens; the last loops of each half learn, the ones before stay as released
import copy
import importlib

import torch
import torch.nn as nn
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from torch.utils.checkpoint import checkpoint

from genpoint3d.model.fourd.pi4_layers import BLOCKS, GRID, part

DECODERS = importlib.import_module("pi4_parts.decoder")
REGISTERS = 5


class Half(nn.Module):
    def __init__(self, decoder, loops, learning):
        super().__init__()
        self.first_learning, self.loops = loops - learning, loops
        self.learns = decoder
        self.before = copy.deepcopy(decoder).requires_grad_(False) if learning < loops else None
        for steering in [decoder.frame_gates, decoder.global_gates]:
            steering.requires_grad_(False)

    @staticmethod
    def loop(half, features, geometry, positions, index):
        T, N, C = features.shape
        steered = lambda condition, shape: condition(geometry.reshape(shape), index) if geometry is not None else None
        features = half.frame_block(features, positions, gates=half.frame_gates(index, T), modulation=steered(getattr(half, "frame_condition", None), (T, N, C)))
        whole = (1, T * N, C)
        return half.global_block(features.reshape(whole), gates=half.global_gates(index, 1), modulation=steered(getattr(half, "global_condition", None), whole)).reshape(T, N, C)

    def forward(self, features, positions, geometry=None):
        with torch.autocast("cuda", torch.bfloat16):
            with torch.no_grad():
                for index in range(self.first_learning):
                    features = self.loop(self.before, features, geometry, positions, index)
            for index in range(self.first_learning, self.loops):
                features = checkpoint(self.loop, self.learns, features, geometry, positions, index, use_reentrant=False)
            return self.learns.readout(features, positions).float()


class Brain(nn.Module):
    def __init__(self, geometry_loops=16, motion_loops=8):
        super().__init__()
        weights = load_file(hf_hub_download("yyfz233/Pi4", "model.safetensors"))
        geometry, motion = DECODERS.GeometryDecoder(), DECODERS.MotionDecoder()
        geometry.load_state_dict(part(weights, "geometry_decoder.")); motion.load_state_dict(part(weights, "motion_decoder."))
        del geometry.register_tokens
        self.geometry, self.motion = Half(geometry, 16, geometry_loops), Half(motion, 8, motion_loops)

    def forward(self, encoded):
        encoded = encoded.float()
        positions = BLOCKS.patch_positions(len(encoded), GRID, GRID, encoded.device)
        geometry = self.geometry(encoded, positions)
        return geometry, self.motion(encoded, positions, geometry)[:, REGISTERS:]
