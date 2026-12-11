"""Step 1's model: ViPE, with Depth Pro 2 H+ as its depth model."""

import tempfile

import numpy as np
import torch
from vipe import make_pipeline
from vipe.config import parse_typed_config
from vipe.streams.base import ProcessedVideoStream, VideoFrame, VideoStream

from genpoint3d.priors.Priors import Priors

DEPTH_MODEL = "depthpro2-h"
DEPTH_ALIGN = f"adaptive_unidepth-l_{DEPTH_MODEL}"


class _Frames(VideoStream):
    def __init__(self, frames: np.ndarray, fps: float) -> None:
        super().__init__()
        self.frames = frames
        self.rate = fps

    def frame_size(self) -> tuple[int, int]:
        return self.frames.shape[1], self.frames.shape[2]

    def fps(self) -> float:
        return self.rate

    def name(self) -> str:
        return "video"

    def __len__(self) -> int:
        return len(self.frames)

    def __iter__(self):
        for t, frame in enumerate(self.frames):
            yield VideoFrame(raw_frame_idx=t, rgb=torch.from_numpy(frame).cuda().float() / 255)


class Vipe:
    def __init__(self) -> None:
        self.unused_output = tempfile.TemporaryDirectory(prefix="vipe_")
        config = parse_typed_config("default", hydra_args=[
            "pipeline=default",
            f"pipeline.slam.keyframe_depth={DEPTH_MODEL}",
            f"pipeline.post.depth_align_model={DEPTH_ALIGN}",
            f"pipeline.output.path={self.unused_output.name}",
            "pipeline.output.save_artifacts=false",
            "pipeline.output.save_viz=false",
        ])
        self.pipeline = make_pipeline(config.pipeline)
        self.pipeline.return_output_streams = True

    def __call__(self, frames: np.ndarray, fps: float) -> Priors:
        if frames.dtype != np.uint8 or frames.ndim != 4 or frames.shape[-1] != 3:
            raise ValueError(f"frames must be (T, H, W, 3) uint8, got {frames.dtype} {frames.shape}")
        stream = ProcessedVideoStream(_Frames(frames, fps), []).cache(desc="Reading frames")
        cam_to_world, depth, intrinsics = [], [], set()
        for frame in self.pipeline.run(stream).output_streams[0]:
            cam_to_world.append(frame.pose.matrix().double().cpu().numpy())
            depth.append(frame.metric_depth.float().cpu().numpy())
            intrinsics.add(tuple(frame.intrinsics[:4].double().cpu().tolist()))
        if len(depth) != len(frames) or len(intrinsics) != 1:
            raise RuntimeError(f"ViPE gave {len(depth)} frames for {len(frames)}, {len(intrinsics)} intrinsics")
        fx, fy, cx, cy = intrinsics.pop()
        depth = np.stack(depth)
        if depth.shape[1:] != frames.shape[1:3]:
            raise RuntimeError(f"ViPE depth is {depth.shape[1:]}, frames are {frames.shape[1:3]}")
        return Priors(np.linalg.inv(np.stack(cam_to_world)), np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]]), depth)
