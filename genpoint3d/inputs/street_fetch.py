# box: the street clips straight from RealDriveSim's server: a few frames of every clip, made small before they are saved
import argparse
import io
import json
import random
import threading
import time
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import requests
from requests.adapters import HTTPAdapter, Retry

SERVER = "https://ts.dlr.de/data-lake/realdrivesim/normal-weather/"
KINDS = ("rgb", "semantic_segmentation_2d", "instance_segmentation_2d", "scene_metadata", "calibration")
FRAMES = np.linspace(0, 19, 6).round().astype(int)
KIND = 2 ** 24
SMALLER = 2
QUALITY = 95
TRIES = 8


def poses_in(scene):
    images = sorted((d["datum"]["image"] for d in scene["data"] if "image" in d["datum"]), key=lambda i: i["filename"])
    poses = np.tile(np.eye(4), (len(images), 1, 1))
    for pose, image in zip(poses, images):
        q, t = image["pose"]["rotation"], image["pose"]["translation"]
        w, x, y, z = np.array([q["qw"], q["qx"], q["qy"], q["qz"]]) / np.linalg.norm([q["qw"], q["qx"], q["qy"], q["qz"]])
        pose[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]]
        pose[:3, 3] = t["x"], t["y"], t["z"]
    return poses


def intrinsics_in(saved):
    K = saved["intrinsics"][saved["names"].index("CS_FRONT")]
    return np.array([[K["fx"], 0, K["cx"]], [0, K["fy"], K["cy"]], [0, 0, 1]])


def objects_in(kind, which):
    kind, which = kind.astype(np.int64), which.astype(np.int64)
    return kind[..., 2] * KIND + which[..., 2] + 256 * which[..., 1] + 65536 * which[..., 0]


class Remote(io.RawIOBase):
    def __init__(self, kind):
        self.url, self.at, self.net = SERVER + kind + ".zip", 0, requests.Session()
        self.net.mount("https://", HTTPAdapter(max_retries=Retry(5, backoff_factor=1)))
        self.size = int(self.net.head(self.url, allow_redirects=True, timeout=60).headers["Content-Length"])

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.at

    def seek(self, offset, whence=0):
        self.at = (0, self.at, self.size)[whence] + offset
        return self.at

    def readinto(self, room):
        n = min(len(room), self.size - self.at)
        if n <= 0:
            return 0
        got = self.net.get(self.url, headers={"Range": f"bytes={self.at}-{self.at + n - 1}"}, timeout=120)
        assert got.status_code == 206, got.status_code
        room[:n] = got.content
        self.at += n
        return n


def listed():
    found = {}
    for kind in KINDS:
        for item in zipfile.ZipFile(io.BufferedReader(Remote(kind), 1 << 22)).infolist():
            if not item.is_dir() and ("CS_FRONT" in item.filename or kind in KINDS[3:]):
                found.setdefault(item.filename.split("/")[1], {}).setdefault(kind, []).append(item)
    return {name: {kind: sorted(items, key=lambda i: i.filename) for kind, items in kinds.items()} for name, kinds in found.items() if len(kinds) == len(KINDS)}


# one request a file: the local header is 30 bytes, the name and an extra field, then the packed bytes
def read(kind, item, net):
    start, spare = item.header_offset, 30 + len(item.filename.encode()) + 256
    got = net.get(SERVER + kind + ".zip", headers={"Range": f"bytes={start}-{start + spare + item.compress_size - 1}"}, timeout=120)
    assert got.status_code == 206, got.status_code
    head = got.content[:30]
    begin = 30 + int.from_bytes(head[26:28], "little") + int.from_bytes(head[28:30], "little")
    packed = got.content[begin:begin + item.compress_size]
    whole = packed if item.compress_type == zipfile.ZIP_STORED else zlib.decompress(packed, -15)
    assert zlib.crc32(whole) == item.CRC, item.filename
    return whole


def saved_clip(name, kinds, out, net):
    image = lambda kind, f: cv2.imdecode(np.frombuffer(read(kind, kinds[kind][f], net), np.uint8), cv2.IMREAD_COLOR if kind == "rgb" else cv2.IMREAD_UNCHANGED)
    scene = next(i for i in kinds["scene_metadata"] if Path(i.filename).name.startswith("scene_"))
    pose = poses_in(json.loads(read("scene_metadata", scene, net)))[FRAMES]
    K = intrinsics_in(json.loads(read("calibration", kinds["calibration"][0], net)))
    full = [objects_in(image("semantic_segmentation_2d", f), image("instance_segmentation_2d", f)) for f in FRAMES]
    bodies, labels = np.unique(np.stack(full)[:, ::SMALLER, ::SMALLER], return_inverse=True)
    hw = full[0].shape
    colours = [cv2.resize(image("rgb", f), (hw[1] // SMALLER, hw[0] // SMALLER), interpolation=cv2.INTER_AREA) for f in FRAMES]
    jpegs = [cv2.imencode(".jpg", c, [cv2.IMWRITE_JPEG_QUALITY, QUALITY])[1] for c in colours]
    making = out / f"{name}.making.npz"
    np.savez_compressed(making, labels=labels.reshape(len(FRAMES), hw[0] // SMALLER, hw[1] // SMALLER).astype(np.int16), kinds=bodies // KIND, K=K, world_to_camera=np.linalg.inv(pose), hw=hw, frames=FRAMES, **{f"rgb{i}": j for i, j in enumerate(jpegs)})
    making.replace(out / f"{name}.npz")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True); p.add_argument("--count", type=int); p.add_argument("--threads", type=int, default=3); p.add_argument("--without", nargs="*", default=[])
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    clips = listed()
    names = sorted(set(clips) - set(args.without))
    random.Random(0).shuffle(names)
    names = [n for n in names[:args.count] if not (args.out / f"{n}.npz").exists()]
    print(len(clips), "clips there,", len(names), "to fetch", flush=True)
    mine, began, done = threading.local(), time.time(), []

    def fetched(name):
        mine.net = getattr(mine, "net", None) or requests.Session()
        for tried in range(TRIES):
            try:
                saved_clip(name, clips[name], args.out, mine.net)
                done.append(name)
                if len(done) % 20 == 0:
                    print(len(done), "clips,", round((time.time() - began) / len(done), 2), "s a clip", flush=True)
                return
            except (requests.RequestException, AssertionError) as problem:
                print(name, "again:", type(problem).__name__, problem, flush=True)
                time.sleep(5 * (tried + 1))
        print(name, "not fetched", flush=True)

    with ThreadPoolExecutor(args.threads) as pool:
        list(pool.map(fetched, names))
    print("all fetched:", len(done), "of", len(names), flush=True)


if __name__ == "__main__":
    main()
