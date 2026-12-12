"""Step 3 look over a whole clip: each body found once at its first sight, then every frame its pose played on and looked at."""

import argparse
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_erosion
from scipy.spatial.transform import Rotation

from genpoint3d.model.shape.Body import FEATURE_SIZE
from genpoint3d.model.shape.tools.cubes import GRID
from genpoint3d.model.shape.tools.true_mesh import true_mesh


@lru_cache(maxsize=None)
def clip_arrays(folder):
    folder = Path(folder)
    return {name: np.load(folder / f"{name}.npy", mmap_mode="r") for name in ("frames", "depth", "seg")} | dict(np.load(folder / "bodies.npz"))


def seen_points(saved, k, t):
    K, depth = saved["intrinsics"], np.asarray(saved["depth"][t])
    shown = saved["seg"][t] == saved["segment"][k]
    v, u = np.nonzero(binary_erosion(shown) & np.isfinite(depth))
    z = depth[v, u].astype(np.float64)
    cam = np.stack([(u + 0.5 - K[0, 2]) / K[0, 0] * z, (v + 0.5 - K[1, 2]) / K[1, 1] * z, z], -1)
    to_world = np.linalg.inv(saved["world_to_cam"][t])
    return cam @ to_world[:3, :3].T + to_world[:3, 3], shown


def placed(R, centre):
    pose = np.eye(4)
    pose[:3, :3], pose[:3, 3] = R, centre
    return pose


def played_on(pose, speed, spin, seconds):
    return placed(Rotation.from_rotvec(spin * seconds).as_matrix() @ pose[:3, :3], pose[:3, 3] + speed * seconds)


def law_speed(poses, looked, t, fps):
    before = np.flatnonzero(looked[:t])
    if len(before) < 2:
        return np.zeros(3), np.zeros(3)
    a, b = before[-2:]
    seconds = (b - a) / fps
    return (poses[b, :3, 3] - poses[a, :3, 3]) / seconds, Rotation.from_matrix(poses[b, :3, :3] @ poses[a, :3, :3].T).as_rotvec() / seconds


class TrueLook:
    def __init__(self, saved, gso):
        self.saved, self.gso = saved, gso

    def find(self, k, first, points, shown):
        corners, _ = true_mesh(str(self.saved["names"][k]), float(self.saved["sizes"][k]), self.gso)
        true = self.saved["pose"][first, k]
        world = corners @ true[:3, :3].T + true[:3, 3]
        low, high = world.min(0), world.max(0)
        return placed(np.eye(3), (low + high) / 2), float((high - low).max())

    def look(self, bodies):
        out = []
        for body in bodies:
            k, t = body["k"], body["t"]
            true = self.saved["pose"][t, k] @ np.linalg.inv(self.saved["pose"][body["first"], k]) @ body["first_pose"]
            correction = np.linalg.inv(body["played"]) @ true
            out.append({"turn": correction[:3, :3], "move": correction[:3, 3] / body["side"] * GRID, "speed": np.zeros(3), "spin": np.zeros(3)})
        return out


class ZeroLook:
    def __init__(self, looker):
        self.find = looker.find

    def look(self, bodies):
        return [{"turn": np.eye(3), "move": np.zeros(3), "speed": np.zeros(3), "spin": np.zeros(3)} for _ in bodies]


def rollout(saved, looker):
    T, fps = len(saved["seen"]), float(saved["fps"])
    rolled = {}
    for k in np.flatnonzero(saved["seen"].any(0)):
        first = int(np.flatnonzero(saved["seen"][:, k])[0])
        found = looker.find(k, first, *seen_points(saved, k, first))
        if found is None:
            print(f"body {k}: found nothing at frame {first}", flush=True)
            continue
        pose, side = found
        print(f"body {k}: found at frame {first}, side {side:.2f}", flush=True)
        poses = np.repeat(pose[None], T, 0)
        looked = np.zeros(T, bool)
        looked[first] = True
        rolled[k] = {"first": first, "first_pose": pose, "side": side, "poses": poses, "looked": looked,
                     "speed": np.zeros(3), "spin": np.zeros(3), "last_seen": first}
    for t in range(1, T):
        bodies = []
        for k, body in rolled.items():
            if t <= body["first"]:
                continue
            played = played_on(body["poses"][t - 1], body["speed"], body["spin"], 1 / fps)
            body["poses"][t] = played
            if saved["inside"][t, k] == 0:
                continue
            speed, spin = law_speed(body["poses"], body["looked"], t, fps)
            R = played[:3, :3]
            feature = np.zeros(FEATURE_SIZE, np.float32)
            feature[:8] = [1.0, *(R.T @ speed), *(R.T @ spin), (t - body["last_seen"]) / fps]
            bodies.append({"k": k, "t": t, "first": body["first"], "first_pose": body["first_pose"], "played": played, "side": body["side"],
                           "feature": feature})
        print(f"frame {t}: {len(bodies)} bodies looked", flush=True)
        for asked, said in zip(bodies, looker.look(bodies) if bodies else []):
            body = rolled[asked["k"]]
            body["poses"][t] = asked["played"] @ placed(said["turn"], said["move"] / GRID * asked["side"])
            R = asked["played"][:3, :3]
            body["speed"], body["spin"] = R @ (asked["feature"][1:4] + said["speed"]), R @ (asked["feature"][4:7] + said["spin"])
            if saved["seen"][t, asked["k"]]:
                body["looked"][t], body["last_seen"] = True, t
    return rolled


def save_rolled(rolled, file):
    out = {"found": np.array(sorted(rolled), int)}
    for k, body in rolled.items():
        out |= {f"pose{k}": body["poses"], f"good{k}": body["looked"]}
    np.savez(file, **out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("clips", nargs="+", type=Path, help="clip folders written by look.prep")
    p.add_argument("--gso", required=True)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--true", action="store_true", help="true shapes and true poses in place of the find and the look")
    p.add_argument("--weights", help="3D-Fixer's weights folder")
    p.add_argument("--coarse", help="the taught coarse stage the find samples with")
    p.add_argument("--look", help="the taught look")
    p.add_argument("--first-sight", action="store_true")
    p.add_argument("--sees-latent", action="store_true")
    p.add_argument("--zero-look", action="store_true", help="keep the find, but correct nothing: the floor a look must beat")
    args = p.parse_args()
    (args.out / "rolled").mkdir(parents=True, exist_ok=True)
    if not args.true:
        from genpoint3d.model.NetLook import NetLook
        net = NetLook(args.weights, args.coarse, args.look, args.first_sight, args.sees_latent)
    for folder in args.clips:
        saved = clip_arrays(str(folder))
        looker = TrueLook(saved, args.gso) if args.true else net.on(saved)
        looker = ZeroLook(looker) if args.zero_look else looker
        rolled = rollout(saved, looker)
        save_rolled(rolled, args.out / "rolled" / f"{folder.name}.npz")
        print(f"{folder.name}: {len(rolled)} bodies found, looked frames {[int(b['looked'].sum()) for b in rolled.values()]}", flush=True)


if __name__ == "__main__":
    main()
