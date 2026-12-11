import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from genpoint3d.harness.clips import kubric
from genpoint3d.shape.evaluate.hull import hull
from genpoint3d.shape.evaluate.score import score, surface
from genpoint3d.shape.load_example import load_example
from genpoint3d.shape.make.load_scene import load_scene
from genpoint3d.shape.make.seen_bodies import seen_bodies
from genpoint3d.shape.tools.true_mesh import true_mesh

SAME_BODIES, EXTRA_BODIES, SMALL_PX, MIN_OPACITY, ICP_STEPS = 20, 10, (20, 60), 0.1, 30


def spread(items, count):
    return [items[i] for i in np.linspace(0, len(items) - 1, count).astype(int)]


def pixel_extent(inside):
    sides = []
    for frame in inside:
        v, u = np.nonzero(frame)
        if len(v):
            sides.append(max(v.max() - v.min(), u.max() - u.min()) + 1)
    return float(np.median(sides))


def write_body(scene, frames, seen, out):
    P = out / "precompute"
    (P / "frames").mkdir(parents=True, exist_ok=True)
    (P / "masks").mkdir(parents=True, exist_ok=True)
    scale = scene.depth.shape[1] // scene.segments.shape[1]
    used = np.nonzero(seen.inside.sum((1, 2)) >= 20)[0]
    K = scene.intrinsics
    H, W = scene.depth.shape[1:]
    if frames.shape[1:3] != (H, W):
        raise ValueError(f"{scene.name}: frames {frames.shape} and depth {scene.depth.shape} differ")
    v, u = np.mgrid[0:H, 0:W]
    pointmaps, pixels, cam_to_body = [], [], []
    for i, t in enumerate(used):
        mask = (scene.segments[t] == seen.index + 1).repeat(scale, 0).repeat(scale, 1)
        Image.fromarray(frames[t]).save(P / "frames" / f"{i:04d}.png")
        Image.fromarray(mask.astype(np.uint8) * 255).save(P / "masks" / f"{i:04d}.png")
        z = scene.depth[t].astype(np.float32)
        x, y = (u + 0.5 - K[0, 2]) / K[0, 0] * z, (v + 0.5 - K[1, 2]) / K[1, 1] * z
        pointmaps.append(np.stack([-x, -y, z]).astype(np.float32))
        pixels.append(int(mask.sum()))
        c2w = np.linalg.inv(scene.world_to_cam[t])
        w2b = np.eye(4)
        w2b[:3, :3] = scene.turns[seen.index, t].T
        w2b[:3, 3] = -scene.turns[seen.index, t].T @ scene.places[seen.index, t]
        cam_to_body.append(w2b @ c2w)
    Kn = np.tile(np.array([[K[0, 0] / W, 0, K[0, 2] / W], [0, K[1, 1] / H, K[1, 2] / H], [0, 0, 1]], np.float32), (len(used), 1, 1))
    np.savez_compressed(P / "pointmaps.npz", pointmaps=np.stack(pointmaps), intrinsics=Kn)
    np.savez(out / "body.npz", frames=used, pixels=np.array(pixels), cam_to_body=np.stack(cam_to_body), px=pixel_extent(seen.inside[used]))


def prep(args):
    val = sorted(p.stem for p in Path(args.val).glob("*.npz"))
    same = spread(val, SAME_BODIES)
    extents, scenes = {}, {}
    for clip in sorted({n.split("_")[0] for n in val}):
        scene = load_scene(Path(args.kubric) / clip, Path(args.twins) / f"{clip}.npz")
        for seen in seen_bodies(scene):
            extents[f"{clip}_{seen.index:02d}"] = pixel_extent(seen.inside[seen.inside.sum((1, 2)) >= 20])
    small = [n for n in val if n not in same and n in extents and SMALL_PX[0] <= extents[n] <= SMALL_PX[1]]
    picked = same + spread(small, min(EXTRA_BODIES, len(small)))
    print(f"{len(val)} val bodies; image size px of the 20: {[round(extents[n]) for n in same]}; {len(small)} other bodies at {SMALL_PX} px", flush=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "names.txt").write_text("\n".join(picked) + "\n")
    for clip in sorted({n.split("_")[0] for n in picked}):
        scene = load_scene(Path(args.kubric) / clip, Path(args.twins) / f"{clip}.npz")
        frames = kubric(Path(args.kubric) / clip)[0].frames
        for seen in seen_bodies(scene):
            name = f"{clip}_{seen.index:02d}"
            if name in picked:
                write_body(scene, frames, seen, out / "bodies" / name)
                print(f"{name}: {extents[name]:.0f} px", flush=True)


def kabsch(a, b):
    ca, cb = a.mean(0), b.mean(0)
    U, _, Vt = np.linalg.svd((a - ca).T @ (b - cb))
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    return R, cb - R @ ca


def icp(made, seen):
    for _ in range(ICP_STEPS):
        index = cKDTree(made).query(seen)[1]
        R, t = kabsch(made[index], seen)
        made = made @ R.T + t
    return made


def score_all(args):
    out = Path(args.out)
    fixer = {r["body"]: r for r in json.loads(Path(args.fixer).read_text())} if args.fixer and Path(args.fixer).exists() else {}
    rows = []
    for name in (out / "names.txt").read_text().split():
        folder = out / "bodies" / name
        body = np.load(folder / "body.npz")
        example = load_example(Path(args.val) / f"{name}.npz")
        seen, size = example.body.points.astype(np.float64), example.size
        true = surface(*true_mesh(example.asset, size, args.gso))
        hull_score = score(surface(*hull(seen)), true, seen, size)
        row = {"body": name, "px": float(body["px"]), "size_m": size, "frames": len(body["frames"]), "hull": hull_score.__dict__}
        if name in fixer and not fixer[name]["empty"]:
            f = fixer[name]
            row["fixer"] = {"chamfer_share": f["chamfer_share"], "iou": f["iou"], "unseen_chamfer_share": f["unseen_chamfer_share"], "unseen_covered": f["unseen_covered"]}
        result = folder / "result.npz"
        info = json.loads((folder / "result.json").read_text()) if (folder / "result.json").exists() else {"error": "not run"}
        row.update({k: info[k] for k in ("seconds", "backbone_seconds", "peak_gb", "stride", "error") if k in info})
        if result.exists():
            saved = np.load(result)
            kept = saved["kept"] if "kept" in saved else np.arange(len(body["pixels"]))
            best = int(kept[np.argmax(body["pixels"][kept])])
            cam = saved["camera"][int(np.argmax(body["pixels"][kept]))].astype(np.float64)[saved["opacity"] > MIN_OPACITY] * np.array([-1.0, -1.0, 1.0])
            T = body["cam_to_body"][best]
            placed = cam @ T[:3, :3].T + T[:3, 3]
            row["a4d_placed"] = score(placed, true, seen, size).__dict__
            row["a4d_icp"] = score(icp(placed, seen), true, seen, size).__dict__
        rows.append(row)
        print(json.dumps(row), flush=True)
    (out / "scores.json").write_text(json.dumps(rows, indent=1))
    lines = []
    for label, keep in (("all", lambda r: True), ("20-60 px", lambda r: SMALL_PX[0] <= r["px"] <= SMALL_PX[1]), ("the 20 earlier bodies", lambda r: r["body"] in spread(sorted(p.stem for p in Path(args.val).glob("*.npz")), SAME_BODIES))):
        done = [r for r in rows if keep(r) and not np.isnan(r["hull"]["unseen_chamfer_share"])]
        if not done:
            lines.append(f"{label}: no bodies done")
            continue
        paired = [r for r in done if all(m in r for m in ("fixer", "a4d_icp"))] or done
        line = f"{label}, {len(done)} bodies (of {sum(keep(r) for r in rows)}), means over the {len(paired)} that have every method:"
        for method in ("hull", "fixer", "a4d_placed", "a4d_icp"):
            have = [r for r in paired if method in r]
            if have:
                m = lambda k: np.mean([r[method][k] for r in have])
                line += f" | {method} n={len(have)} unseen chamfer {m('unseen_chamfer_share'):.4f} covered {m('unseen_covered'):.3f} whole chamfer {m('chamfer_share'):.4f} IoU {m('iou'):.3f}"
        ran = [r for r in done if "a4d_icp" in r]
        wins = sum(r["a4d_icp"]["unseen_chamfer_share"] < r["hull"]["unseen_chamfer_share"] for r in ran)
        line += f" | 4DAnything (ICP) beats hull on unseen chamfer {wins}/{len(ran)}"
        timed = [r for r in done if "seconds" in r]
        if timed:
            line += f" | {np.mean([r['seconds'] for r in timed]):.0f} s and {np.max([r['peak_gb'] for r in timed]):.1f} GB peak a body"
        lines.append(line)
    lines.append(f"failed or not run: {[r['body'] + ': ' + r.get('error', '') for r in rows if 'a4d_icp' not in r]}")
    (out / "summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["prep", "score"])
    p.add_argument("--kubric")
    p.add_argument("--twins")
    p.add_argument("--val", required=True)
    p.add_argument("--gso")
    p.add_argument("--fixer", help="the 3D-Fixer evaluate json on the same names")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    prep(args) if args.mode == "prep" else score_all(args)


if __name__ == "__main__":
    main()
