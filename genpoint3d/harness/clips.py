import io
import json
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from PIL import Image

from genpoint3d.harness.score import INPUTS, to_first_camera, transform
from genpoint3d.prepare.KubricSequenceDataset import KubricSequenceDataset
from genpoint3d.inputs.Priors import Priors
from genpoint3d.tools.kubric_models import FLIP
from genpoint3d.tools.traj_scale import MOVI_FPS

SPLITS = Path(__file__).parent / "splits"
PREFETCH = 4
AHEAD = 0.25
TAPVID3D_FPS = {"adt": 30.0, "pstudio": 30.0, "drivetrack": 10.0}
MINIVAL = Path("tapvid3d_minival")
MODES = ("tracking", "forecasting")


@dataclass(frozen=True)
class Clip:
    name: str
    frames: np.ndarray
    length: int
    fps: float
    intrinsics: np.ndarray
    world_to_cam: np.ndarray
    query_xy: np.ndarray
    query_t: np.ndarray
    depth: np.ndarray | None
    query_xyz: np.ndarray | None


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
    segment: np.ndarray | None


def true_starts(clip, truth):
    return to_first_camera(truth.tracks, truth.world_to_cam)[clip.query_t, np.arange(len(clip.query_t))]


def depth_at(depth, t, xy):
    px = np.floor(xy).astype(int)
    H, W = depth.shape[1:3]
    if not ((px >= 0) & (px < [W, H])).all():
        raise ValueError(f"a pixel lies outside the {W} x {H} depth map")
    z = depth[t, px[:, 1], px[:, 0]]
    if not (np.isfinite(z) & (z > 0)).all():
        raise ValueError("a pixel has no depth")
    return z


def in_camera(xy, z, intrinsics):
    return np.concatenate([xy, np.ones((len(z), 1))], 1) @ np.linalg.inv(intrinsics).T * z[:, None]


def lifted(clip):
    cam = in_camera(clip.query_xy, depth_at(clip.depth, clip.query_t, clip.query_xy), clip.intrinsics)
    to_world = np.linalg.inv(clip.world_to_cam[clip.query_t])
    world = np.einsum("nij,nj->ni", to_world[:, :3, :3], cam) + to_world[:, :3, 3]
    return transform(world, clip.world_to_cam[0])


def with_start(clip, truth, setting):
    xyz = true_starts(clip, truth) if setting == "true" else lifted(clip)
    return replace(clip, query_xyz=xyz), truth


def kubric(folder):
    folder = Path(folder)
    d = np.load(folder / f"{folder.name}.npy", allow_pickle=True).item()
    T, F = d["traj_3d"].shape[1], d["coords"].shape[1]
    if not (F <= T == len(d["matrix_world"]) == len(d["intrinsics"]) and d["occluded"].shape[1] == F):
        raise ValueError(f"{folder.name}: {F} image frames of coords and {d['occluded'].shape[1]} of occluded, "
                         f"{T} of traj_3d, {len(d['matrix_world'])} cameras, {len(d['intrinsics'])} intrinsics")
    if T > F and "fps" not in d:
        raise ValueError(f"{folder.name}: its truth runs past its images but it does not say its fps")
    if (folder / "frames" / f"{F:03d}.png").exists():
        raise ValueError(f"{folder.name}: more images than its {F} frames of coords")
    frames = np.stack([np.asarray(Image.open(folder / "frames" / f"{t:03d}.png").convert("RGB")) for t in range(F)])
    H, W = frames.shape[1:3]
    if np.abs(d["intrinsics"] - d["intrinsics"][0]).max() > 0:
        raise ValueError(f"{folder.name}: the intrinsics change within the clip")
    K = np.abs(d["intrinsics"][0]).astype(np.float64) * np.array([[W], [H], [1.0]])
    w2c = np.linalg.inv(d["matrix_world"].astype(np.float64))
    w2c[:, :3] = np.einsum("ij,tjk->tik", FLIP, w2c[:, :3])
    world = d["traj_3d"].transpose(1, 0, 2).astype(np.float64)
    cam = transform(world, w2c)
    uv = d["coords"].transpose(1, 0, 2)
    seen = ~d["occluded"].T & (uv[..., 0] >= 0) & (uv[..., 0] < W) & (uv[..., 1] >= 0) & (uv[..., 1] < H)
    visible = np.concatenate([seen, np.zeros((T - F, seen.shape[1]), bool)])
    asked = visible.any(0)
    query_t = visible[:, asked].argmax(0)
    query_xy = uv[query_t, np.nonzero(asked)[0]].astype(np.float64)
    fps = float(d["fps"]) if "fps" in d else MOVI_FPS
    clip = Clip(folder.name, frames, T, fps, K, w2c, query_xy, query_t, None, None)
    return clip, Truth(cam[:, asked], visible[:, asked], w2c, K, (H, W), fps, T, np.nonzero(asked)[0], d["segment"])


def subset_of(clip_file):
    return Path(clip_file).parent.parent.name


def camera_file(clip_file):
    clip_file = Path(clip_file)
    return clip_file.parent.parent / "queries" / clip_file.name


TAPVID3D_CAMERAS = {"adt": lambda f, c: np.load(camera_file(f))["extrinsics_w2c"],
                    "drivetrack": lambda f, c: c["extrinsics_w2c"],
                    "pstudio": lambda f, c: np.tile(np.eye(4), (len(c["images_jpeg_bytes"]), 1, 1))}


def tapvid3d(clip_file):
    subset, c = subset_of(clip_file), np.load(clip_file)
    frames = np.stack([np.asarray(Image.open(io.BytesIO(b)).convert("RGB")) for b in c["images_jpeg_bytes"]])
    fx, fy, cx, cy = c["fx_fy_cx_cy"]
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
    w2c = TAPVID3D_CAMERAS[subset](Path(clip_file), c).astype(np.float64)
    visible = c["visibility"].astype(bool)
    if not visible.any(0).all():
        raise ValueError(f"{clip_file}: a track is never seen")
    xyt = c["queries_xyt"]
    fps = TAPVID3D_FPS[subset]
    clip = Clip(Path(clip_file).stem, frames, len(frames), fps, K, w2c, xyt[:, :2].astype(np.float64),
                xyt[:, 2].astype(int), None, None)
    return clip, Truth(c["tracks_XYZ"], visible, w2c, K, frames.shape[1:3], fps, len(frames), np.arange(visible.shape[1]), None)


def given_count(clip, mode):
    imaged = len(clip.frames)
    if imaged > clip.length:
        raise ValueError(f"{clip.name}: {imaged} images for {clip.length} frames of truth")
    return imaged if mode == "tracking" or imaged < clip.length else clip.length - round(clip.length * AHEAD)


def with_mode(clip, truth, mode):
    given = given_count(clip, mode)
    length = given if mode == "tracking" else clip.length
    asked = (clip.query_t < given) & truth.visible[:given].any(0)
    clip = replace(clip, frames=clip.frames[:given], length=length, depth=clip.depth[:given],
                   world_to_cam=clip.world_to_cam[:given], query_xy=clip.query_xy[asked], query_t=clip.query_t[asked],
                   query_xyz=clip.query_xyz[asked])
    return clip, replace(truth, tracks=truth.tracks[:length, asked], visible=truth.visible[:length, asked],
                         world_to_cam=truth.world_to_cam[:length], given=given, points=truth.points[asked])


def is_tapvid3d(path):
    return Path(path).suffix == ".npz"


def vipe_file(path):
    path = Path(path)
    return path.parent.parent / "vipe" / f"{path.stem}.npz" if is_tapvid3d(path) else path / "vipe.npz"


def needed_files(path, setting):
    files = [Path(path)]
    if is_tapvid3d(path) and subset_of(path) == "adt":
        files.append(camera_file(path))
    if setting == "estimated":
        files.append(vipe_file(path))
    return files


def check_inputs(paths, setting, mode):
    if setting not in INPUTS or mode not in MODES:
        raise SystemExit(f"input setting {setting!r} and mode {mode!r}, not one of {INPUTS} and one of {MODES}")
    if setting == "true" and any(is_tapvid3d(p) for p in paths):
        raise SystemExit("TAPVid-3D clips carry no true depth, so they have no true setting")
    missing = [str(f) for p in paths for f in needed_files(p, setting) if not f.exists()]
    if missing:
        raise SystemExit(f"{len(missing)} input files missing for the {setting} setting, first {missing[0]}")


def true_inputs(path, truth):
    return Priors(truth.world_to_cam, truth.intrinsics, KubricSequenceDataset.load_depths(str(path.parent), path.name))


def estimated_inputs(path, truth):
    return Priors(**np.load(vipe_file(path)))


def with_inputs(path, setting):
    path = Path(path)
    clip, truth = tapvid3d(path) if is_tapvid3d(path) else kubric(path)
    given = {"true": true_inputs, "estimated": estimated_inputs}[setting](path, truth)
    if given.depth.shape != clip.frames.shape[:3] or len(given.world_to_cam) < len(clip.frames):
        raise ValueError(f"{clip.name}: {setting} depth {given.depth.shape} and {len(given.world_to_cam)} cameras "
                         f"for frames {clip.frames.shape[:3]}")
    return replace(clip, depth=given.depth, intrinsics=given.intrinsics, world_to_cam=given.world_to_cam), truth


def load(path, setting, mode):
    return with_mode(*with_start(*with_inputs(path, setting), setting), mode)


def keep_settings(folder, settings):
    marked = Path(folder) / "settings"
    if marked.exists() and marked.read_text() != settings:
        raise SystemExit(f"{folder} holds scores from {marked.read_text()}, not {settings}")
    marked.write_text(settings)


def settings_of(folder):
    marked = Path(folder) / "settings"
    if not marked.exists():
        raise SystemExit(f"{folder} does not record which settings its scores came from")
    return marked.read_text()


def split(data, name, clips="kubric"):
    data = Path(data)
    if clips != "kubric":
        return sorted(p for p in (data / clips).iterdir() if (p / f"{p.name}.npy").exists() and (p / "manifest.json").exists()
                      and json.loads((p / "manifest.json").read_text())["split"] == name)
    listed = (SPLITS / f"{name}.txt").read_text().split()
    if name == "adt":
        return [data / "adt" / "clips" / f"{n}.npz" for n in listed]
    if name.startswith("minival_"):
        return [data / MINIVAL / name.removeprefix("minival_") / "clips" / f"{n}.npz" for n in listed]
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


def stream(paths, setting, mode):
    check_inputs(paths, setting, mode)
    with ThreadPoolExecutor(PREFETCH) as pool:
        ahead = deque()
        for path in paths:
            ahead.append(pool.submit(load, path, setting, mode))
            if len(ahead) == PREFETCH:
                yield ahead.popleft().result()
        while ahead:
            yield ahead.popleft().result()
