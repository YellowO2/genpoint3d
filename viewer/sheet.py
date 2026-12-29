# one still picture of saved scenes, drawn by Rerun: a row a photo, with the photo, each result from its camera, then each from the side: .venv/bin/python viewer/sheet.py out.jpg built_first_810_2000,true local/show/b000190 local/show/b000191
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import rerun as rr
import rerun.blueprint as rrb

from view import PAPER, logged_meshes

TURN, TILT, AWAY, WIDE, WAIT, BAR_ABOVE, BAR_BELOW = np.radians(55), np.radians(25), 1.6, 420, 4, 36, 28


def side_eye(saved):
    middle = np.median(saved["poses"][~saved["blocks_side"], 0, :3, 3], axis=0)
    away = AWAY * middle[2] * np.array([np.sin(TURN) * np.cos(TILT), -np.sin(TILT), -np.cos(TURN) * np.cos(TILT)])
    return rrb.EyeControls3D(position=middle + away, look_target=middle, eye_up=(0, -1, 0))


def row_of(folder, names, viewer):
    saved = {name: np.load(folder / f"{name}.npz") for name in names}
    recording = rr.RecordingStream(f"sheet_{folder.name}")
    recording.connect_grpc(viewer.url)
    eye = side_eye(saved["true"])
    with recording:
        for name, one in saved.items():
            logged_meshes(name, one)
        cameras = [rrb.Spatial2DView(origin=f"/{name}/camera", contents=f"/{name}/**", name=f"{name}, {len(one['poses'])} shapes", background=PAPER) for name, one in saved.items()]
        sides = [rrb.Spatial3DView(origin=f"/{name}", contents=["+ $origin/**", "- $origin/camera/**", *(f"- $origin/body{i}" for i in np.flatnonzero(one["blocks_side"]))], name=f"{name}, from the side", eye_controls=eye, background=PAPER, line_grid=False) for name, one in saved.items()]
        views = [rrb.Spatial2DView(origin="/picture", name=folder.name), *cameras, *sides]
        rr.send_blueprint(rrb.Blueprint(rrb.Horizontal(*views), collapse_panels=True), make_active=True)
        recording.flush()
    time.sleep(WAIT)
    with tempfile.TemporaryDirectory() as kept:
        viewer.save_screenshot(f"{kept}/row.png")
        return cv2.imread(f"{kept}/row.png")[BAR_ABOVE:-BAR_BELOW]


def main(out, names, *folders):
    names = names.split(",")
    with rr.Viewer.spawn(headless=True, port=9879, executable_path=str(Path(sys.executable).parent / "rerun"), extra_args=["--window-size", f"{WIDE * (1 + 2 * len(names))}x{WIDE + 60}"]) as viewer:
        time.sleep(2 * WAIT)
        cv2.imwrite(out, np.vstack([row_of(Path(folder), names, viewer) for folder in folders]), [cv2.IMWRITE_JPEG_QUALITY, 88])


if __name__ == "__main__":
    main(*sys.argv[1:])
