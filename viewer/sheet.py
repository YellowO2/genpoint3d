# one still picture for the user, one model a picture, drawn by MuJoCo with a sun, as the photos are: a row a photo, with the photo, what our model built in a red frame, and the real shapes: on omen, MUJOCO_GL=egl python viewer/sheet.py out.jpg <saved builds, commas> <saved real shapes> <folder> ..., where real.npz are scanned things and true.npz made shapes
import sys
from pathlib import Path

import cv2
import mujoco as mj
import numpy as np

WIDE, FINER, GAP, HEADER, FRAME, RED = 640, 2, 12, 64, 6, [40, 40, 220]
SUNS, SPREAD, SUN, SHADE, SKY = 12, .02, .6, .5, [.93, .94, .96]
TITLES = {"first": "First look", "answer": "Best answer"}


def bodies(saved):
    corner_ends, wall_ends = np.cumsum(saved["corner_counts"])[:-1], np.cumsum(saved["wall_counts"])[:-1]
    return list(zip(np.split(saved["corners"], corner_ends), np.split(saved["normals"], corner_ends), np.split(saved["walls"], wall_ends), [c[0] / 255 for c in np.split(saved["corner_colours"], corner_ends)], saved["poses"][:, 0]))


def floor_of(saved):
    points, _, _, _, pose = max(bodies(saved), key=lambda body: np.ptp(body[0], 0).max())
    up = pose[:3, :3] @ np.linalg.svd(points - points.mean(0), full_matrices=False)[2][-1]
    return -up * np.sign(up[1])


def picture_of(saved):
    spec, up, reach = mj.MjSpec(), floor_of(saved), 2 * np.median(saved["poses"][:, 0, 2, 3])
    spec.visual.global_.offwidth = spec.visual.global_.offheight = FINER * WIDE
    spec.visual.quality.shadowsize, spec.visual.quality.offsamples = 8192, 8
    spec.visual.map.znear, spec.visual.map.zfar, spec.visual.map.shadowclip = .005, 20, 1
    spec.stat.extent, spec.stat.center = reach, [0, 0, reach / 2]
    spec.visual.headlight.ambient, spec.visual.headlight.diffuse, spec.visual.headlight.specular = [SHADE] * 3, [0] * 3, [0] * 3
    spec.add_texture(name="sky", type=mj.mjtTexture.mjTEXTURE_SKYBOX, builtin=mj.mjtBuiltin.mjBUILTIN_FLAT, rgb1=SKY, rgb2=SKY, width=64, height=64)
    rng = np.random.default_rng(0)
    for _ in range(SUNS):
        near = up + [-.55, 0, -.25] + rng.normal(0, SPREAD, 3)
        spec.worldbody.add_light(type=mj.mjtLightType.mjLIGHT_DIRECTIONAL, pos=np.array([0, 0, reach / 2]) + 2 * reach * near, dir=-near, diffuse=[SUN / SUNS] * 3, specular=[0] * 3, castshadow=True)
    for i, (points, normals, walls, colour, pose) in enumerate(bodies(saved)):
        spec.add_mesh(name=f"shape{i}", uservert=points.ravel(), userface=walls.ravel(), usernormal=normals.ravel(), userfacenormal=walls.ravel(), inertia=mj.mjtMeshInertia.mjMESH_INERTIA_SHELL)
        turn = np.empty(4)
        mj.mju_mat2Quat(turn, pose[:3, :3].astype(float).ravel())
        spec.worldbody.add_geom(type=mj.mjtGeom.mjGEOM_MESH, meshname=f"shape{i}", rgba=[*colour, 1], contype=0, conaffinity=0, pos=pose[:3, 3], quat=turn)
    height = saved["pictures"].shape[1]
    spec.worldbody.add_camera(name="eye", quat=[0, 1, 0, 0], fovy=np.degrees(2 * np.arctan(height / 2 / saved["K"][1, 1])))
    model = spec.compile()
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    with mj.Renderer(model, FINER * WIDE, FINER * WIDE) as renderer:
        renderer.update_scene(data, camera="eye")
        return cv2.cvtColor(cv2.resize(renderer.render(), (WIDE, WIDE), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2BGR)


def row_of(folder, built, real):
    saved = [dict(np.load(folder / f"{name}.npz")) for name in (*built.split(","), real)]
    *ours, true = [picture_of(one) for one in saved]
    for one in ours:
        cv2.rectangle(one, (0, 0), (WIDE - 1, WIDE - 1), RED, 2 * FRAME)
    photo = cv2.resize(saved[0]["pictures"][0][..., ::-1], (WIDE, WIDE), interpolation=cv2.INTER_CUBIC)
    return np.hstack([cv2.copyMakeBorder(tile, 0, GAP, 0, GAP, cv2.BORDER_CONSTANT, value=[255] * 3) for tile in (photo, *ours, true)])


def header(built):
    titles = [("Photo (input)", [30] * 3), *[(TITLES.get(name, "Our model built"), RED) for name in built.split(",")], ("Real shapes", [30] * 3)]
    tiles = np.full((HEADER, len(titles) * (WIDE + GAP), 3), 255, np.uint8)
    for i, (title, colour) in enumerate(titles):
        cv2.putText(tiles, title, (i * (WIDE + GAP) + 12, HEADER - 18), cv2.FONT_HERSHEY_SIMPLEX, 1.1, colour, 2, cv2.LINE_AA)
    return tiles


def main(out, built, real, *folders):
    cv2.imwrite(out, np.vstack([header(built), *[row_of(Path(folder), built, real) for folder in folders]]), [cv2.IMWRITE_JPEG_QUALITY, 90])


if __name__ == "__main__":
    main(*sys.argv[1:])
