import io
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from PIL import Image

from genpoint3d.harness.score import transform
from genpoint3d.tools.kubric_models import FLIP
from genpoint3d.tools.traj_scale import MOVI_FPS

SPLITS = Path(__file__).parent / "splits"
PREFETCH = 4
AHEAD = 0.25
ADT_FPS = 30.0


@dataclass(frozen=True)
class Clip:
    name: str
    frames: np.ndarray
    length: int
    fps: float
    intrinsics: np.ndarray
    query_xy: np.ndarray
    query_t: np.ndarray


@dataclass(frozen=True)
class Truth:
    tracks: np.ndarray
    visible: np.ndarray
    world_to_cam: np.ndarray
    intrinsics: np.ndarray
    size: tuple
    fps: float
    given: int
    points: np.ndarray


def kubric(folder):
    folder = Path(folder)
    d = np.load(folder / f"{folder.name}.npy", allow_pickle=True).item()
    T = len(d["intrinsics"])
    frames = np.stack([np.asarray(Image.open(folder / "frames" / f"{t:03d}.png").convert("RGB")) for t in range(T)])
    H, W = frames.shape[1:3]
    if np.abs(d["intrinsics"] - d["intrinsics"][0]).max() > 0:
        raise ValueError(f"{folder.name}: the intrinsics change within the clip")
    K = np.abs(d["intrinsics"][0]).astype(np.float64) * np.array([[W], [H], [1.0]])
    w2c = np.linalg.inv(d["matrix_world"].astype(np.float64))
    w2c[:, :3] = np.einsum("ij,tjk->tik", FLIP, w2c[:, :3])
    world = d["traj_3d"].transpose(1, 0, 2).astype(np.float64)
    cam = transform(world, w2c)
    uv = d["coords"].transpose(1, 0, 2)
    visible = ~d["occluded"].T & (uv[..., 0] >= 0) & (uv[..., 0] < W) & (uv[..., 1] >= 0) & (uv[..., 1] < H)
    asked = visible.any(0)
    query_t = visible[:, asked].argmax(0)
    query_xy = uv[query_t, np.nonzero(asked)[0]].astype(np.float64)
    fps = float(d["fps"]) if "fps" in d else MOVI_FPS
    clip = Clip(folder.name, frames, T, fps, K, query_xy, query_t)
    return clip, Truth(cam[:, asked], visible[:, asked], w2c, K, (H, W), fps, T, np.nonzero(asked)[0])


def adt(clip_file, camera_file):
    c, q = np.load(clip_file), np.load(camera_file)
    frames = np.stack([np.asarray(Image.open(io.BytesIO(b)).convert("RGB")) for b in c["images_jpeg_bytes"]])
    fx, fy, cx, cy = c["fx_fy_cx_cy"]
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
    visible = c["visibility"].astype(bool)
    if not visible.any(0).all():
        raise ValueError(f"{clip_file}: a track is never seen")
    xyt = c["queries_xyt"]
    clip = Clip(Path(clip_file).stem, frames, len(frames), ADT_FPS, K, xyt[:, :2].astype(np.float64), xyt[:, 2].astype(int))
    return clip, Truth(c["tracks_XYZ"], visible, q["extrinsics_w2c"], K, frames.shape[1:3], ADT_FPS, len(frames),
                       np.arange(visible.shape[1]))


def with_ahead(clip, truth):
    given = clip.length - round(clip.length * AHEAD)
    asked = (clip.query_t < given) & truth.visible[:given].any(0)
    clip = replace(clip, frames=clip.frames[:given], query_xy=clip.query_xy[asked], query_t=clip.query_t[asked])
    return clip, replace(truth, tracks=truth.tracks[:, asked], visible=truth.visible[:, asked], given=given,
                         points=truth.points[asked])


def load(path):
    path = Path(path)
    if path.suffix == ".npz":
        return with_ahead(*adt(path, path.parent.parent / "queries" / path.name))
    return with_ahead(*kubric(path))


def split(data, name):
    data = Path(data)
    listed = (SPLITS / f"{name}.txt").read_text().split()
    if name == "adt":
        return [data / "adt" / "clips" / f"{n}.npz" for n in listed]
    return [data / "kubric" / n for n in listed]


def test_folder(path):
    clips = sorted(p for p in Path(path).iterdir() if p.is_dir())
    names = [p.name for p in clips]
    if names != sorted((SPLITS / "test.txt").read_text().split()):
        raise SystemExit(f"{path} does not hold exactly the clips of splits/test.txt")
    used = set((SPLITS / "train.txt").read_text().split()) | set((SPLITS / "val.txt").read_text().split())
    if used & set(names):
        raise SystemExit(f"{path} holds train or val clips")
    return clips


def stream(paths):
    with ThreadPoolExecutor(PREFETCH) as pool:
        ahead = deque()
        for path in paths:
            ahead.append(pool.submit(load, path))
            if len(ahead) == PREFETCH:
                yield ahead.popleft().result()
        while ahead:
            yield ahead.popleft().result()
