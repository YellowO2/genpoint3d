# opens saved results side by side in Rerun, one timeline for all: .venv/bin/python viewer/view.py local/show/scene_002835/*.npz
import argparse
import sys
from pathlib import Path

import numpy as np
import rerun as rr
import rerun.blueprint as rrb

BACK, ABOVE, AHEAD = 3, 2, 15
FPS = 2
DOT = 1.1
PAPER = 245, 245, 243


def logged(name, saved):
    rr.log(name, rr.ViewCoordinates.RDF, static=True)
    ends = np.cumsum(saved["counts"])
    height, width = saved["pictures"].shape[1:3]
    points, colours, pictures = saved["points"], saved["colours"], saved["pictures"]
    for t, (end, count, camera) in enumerate(zip(ends, saved["counts"], saved["cameras"])):
        rr.set_time("frame", sequence=t)
        seen = points[end - count:end]
        rr.log(f"{name}/points", rr.Points3D(seen, colors=colours[end - count:end], radii=np.linalg.norm(seen - camera[:3, 3], axis=1) / saved["K"][0, 0] * DOT, point_shading="flat"))
        rr.log(f"{name}/camera", rr.Transform3D(translation=camera[:3, 3], mat3x3=camera[:3, :3]), rr.Pinhole(image_from_camera=saved["K"], resolution=[width, height], image_plane_distance=1))
        rr.log("picture", rr.Image(pictures[t]).compress(jpeg_quality=90))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("results", type=Path, nargs="+"); p.add_argument("--out", type=Path, help="write a .rrd here instead of opening the window")
    args = p.parse_args()
    names = [one.stem for one in args.results]
    eye = rrb.EyeControls3D(position=(0, -ABOVE, -BACK), look_target=(0, 0, AHEAD), eye_up=(0, -1, 0))
    views = [rrb.Spatial3DView(origin=f"/{name}", name=name, eye_controls=eye, background=PAPER, line_grid=False) for name in names]
    layout = rrb.Blueprint(rrb.Grid(*views, rrb.Spatial2DView(origin="/picture", name="picture")), rrb.BlueprintPanel(state="collapsed"), rrb.SelectionPanel(state="collapsed"), rrb.TimePanel(timeline="frame", fps=FPS, loop_mode="all", state="collapsed"))
    rr.init("genpoint3d")
    rr.save(args.out, default_blueprint=layout) if args.out else rr.spawn(executable_path=str(Path(sys.executable).parent / "rerun"), default_blueprint=layout)
    for name, path in zip(names, args.results):
        logged(name, np.load(path))


if __name__ == "__main__":
    main()
