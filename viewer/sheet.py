# one still picture of saved scenes, drawn by MuJoCo with a sun, as the photos are: a header saying what each column is, then a row a photo, with the photo, each result from its camera, then each from the side: on omen, MUJOCO_GL=egl python viewer/sheet.py out.jpg "built_16000=what it built,true=true answer" ~/outputs/show/<clip> ...000,true local/show/b000190 local/show/b000191
import sys
from pathlib import Path

import cv2
import mujoco as mj
import numpy as np

TURN, TILT, AWAY, WIDE, FINER, GAP, HEADER = np.radians(55), np.radians(25), 1.6, 480, 2, 8, 56
SUNS, SPREAD, SUN, SHADE, SKY = 12, .02, .6, .5, [.93, .94, .96]


def bodies(saved):
    corner_ends, wall_ends = np.cumsum(saved["corner_counts"])[:-1], np.cumsum(saved["wall_counts"])[:-1]
    return list(zip(np.split(saved["corners"], corner_ends), np.split(saved["normals"], corner_ends), np.split(saved["walls"], wall_ends), [c[0] / 255 for c in np.split(saved["corner_colours"], corner_ends)], saved["poses"][:, 0]))


def floor_of(saved):
    points, _, _, _, pose = max(bodies(saved), key=lambda body: np.ptp(body[0], 0).max())
    up = pose[:3, :3] @ np.linalg.svd(points - points.mean(0), full_matrices=False)[2][-1]
    return -up * np.sign(up[1])


def side_eye(saved):
    middle = np.median(saved["poses"][~saved["blocks_side"], 0, :3, 3], axis=0)
    back = np.array([-np.sin(TURN) * np.cos(TILT), np.sin(TILT), np.cos(TURN) * np.cos(TILT)])
    right = np.cross([0, 1, 0], back) / np.cos(TILT)
    return middle - AWAY * middle[2] * back, np.stack([right, np.cross(back, right), back])


def picture_of(saved, eye, look, hidden):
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
        if hidden[i]:
            continue
        spec.add_mesh(name=f"shape{i}", uservert=points.ravel(), userface=walls.ravel(), usernormal=normals.ravel(), userfacenormal=walls.ravel(), inertia=mj.mjtMeshInertia.mjMESH_INERTIA_SHELL)
        turn = np.empty(4)
        mj.mju_mat2Quat(turn, pose[:3, :3].astype(float).ravel())
        spec.worldbody.add_geom(type=mj.mjtGeom.mjGEOM_MESH, meshname=f"shape{i}", rgba=[*colour, 1], contype=0, conaffinity=0, pos=pose[:3, 3], quat=turn)
    held = np.empty(4)
    mj.mju_mat2Quat(held, (look * np.array([1, -1, -1])[:, None]).T.astype(float).ravel())
    height = saved["pictures"].shape[1]
    spec.worldbody.add_camera(name="eye", pos=eye, quat=held, fovy=np.degrees(2 * np.arctan(height / 2 / saved["K"][1, 1])))
    model = spec.compile()
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    with mj.Renderer(model, FINER * WIDE, FINER * WIDE) as renderer:
        renderer.update_scene(data, camera="eye")
        return cv2.resize(renderer.render(), (WIDE, WIDE), interpolation=cv2.INTER_AREA)[..., ::-1]


def row_of(folder, names):
    saved = [dict(np.load(folder / f"{name}.npz")) for name in names]
    photo = cv2.resize(saved[0]["pictures"][0][..., ::-1], (WIDE, WIDE), interpolation=cv2.INTER_CUBIC)
    from_photo = [picture_of(one, np.zeros(3), np.eye(3), np.zeros(len(one["poses"]), bool)) for one in saved]
    from_side = [picture_of(one, *side_eye(saved[-1]), one["blocks_side"]) for one in saved]
    tiles = [cv2.copyMakeBorder(tile, 0, GAP, 0, GAP, cv2.BORDER_CONSTANT, value=[255] * 3) for tile in (photo.copy(), *from_photo, *from_side)]
    cv2.putText(tiles[0], folder.name, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, .8, [255] * 3, 2, cv2.LINE_AA)
    return np.hstack(tiles)


def header_of(titles):
    tiles = []
    for title in ["photo", *titles, *[f"{title}, from the side" for title in titles]]:
        tile = np.full((HEADER, WIDE + GAP, 3), 255, np.uint8)
        cv2.putText(tile, title, (12, HEADER - 18), cv2.FONT_HERSHEY_SIMPLEX, .9, [30] * 3, 2, cv2.LINE_AA)
        tiles.append(tile)
    return np.hstack(tiles)


def main(out, columns, *folders):
    names, titles = zip(*(column.split("=") for column in columns.split(",")))
    cv2.imwrite(out, np.vstack([header_of(titles), *[row_of(Path(folder), names) for folder in folders]]), [cv2.IMWRITE_JPEG_QUALITY, 90])


if __name__ == "__main__":
    main(*sys.argv[1:])
