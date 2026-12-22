"""Step 3 data: one Kubric clip's seen bodies, each a body example."""

from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from genpoint3d.external.fixer.Body import FEATURE_SIZE, Body
from genpoint3d.external.fixer.make.BodyExample import BodyExample
from genpoint3d.external.fixer.make.carve import carve
from genpoint3d.external.fixer.make.depth_pro_2 import depth_pro_2
from genpoint3d.external.fixer.make.fused_points import fused_points
from genpoint3d.external.fixer.make.load_scene import load_scene
from genpoint3d.external.fixer.make.seen_bodies import seen_bodies


def best_view(clip_folder, segments, index):
    shown = segments == index + 1
    t = int(shown.sum((1, 2)).argmax())
    image = cv2.imread(str(Path(clip_folder) / "frames" / f"{t:03d}.png"), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"{clip_folder}: frame {t}")
    scale = image.shape[0] // shown.shape[1]
    mask = shown[t].repeat(scale, 0).repeat(scale, 1)
    if mask.shape != image.shape[:2]:
        raise ValueError(f"{clip_folder}: frame {image.shape} and segments {shown.shape} do not match")
    return np.ascontiguousarray(image[..., ::-1]), mask


def make(clip_folder, twin_file, depth_folder=None):
    scene = load_scene(clip_folder, twin_file)
    if depth_folder:
        scene = depth_pro_2(scene, Path(depth_folder))
    examples = []
    for seen in seen_bodies(scene):
        seen = replace(seen, inside=seen.inside & np.isfinite(scene.depth))
        points = fused_points(scene, seen)
        body = Body(points, np.zeros(FEATURE_SIZE, np.float32), carve(scene, seen, points), *best_view(clip_folder, scene.segments, seen.index))
        examples.append(BodyExample(f"{scene.name}_{seen.index:02d}", body, scene.assets[seen.index], float(scene.sizes[seen.index]), seen.frames))
    return examples


def with_view(example, clip_folder, segments):
    index = int(example.name.rsplit("_", 1)[1])
    return replace(example, body=replace(example.body, **dict(zip(("image", "image_mask"), best_view(clip_folder, segments, index)))))
