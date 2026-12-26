# opens saved results side by side in Rerun, one timeline for all; points saved with their confidence come in four quarters, each with its own eye in the left panel: .venv/bin/python viewer/view.py local/show/scene_002835/*.npz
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
QUARTERS = "least_sure_quarter", "second_quarter", "third_quarter", "most_sure_quarter"


def logged(name, saved):
    rr.log(name, rr.ViewCoordinates.RDF, static=True)
    ends = np.cumsum(saved["counts"])
    height, width = saved["pictures"].shape[1:3]
    points, colours, pictures = saved["points"], saved["colours"], saved["pictures"]
    edges = np.quantile(saved["sure"], [0.25, 0.5, 0.75]) if "sure" in saved else None
    for t, (end, count, camera) in enumerate(zip(ends, saved["counts"], saved["cameras"])):
        rr.set_time("frame", sequence=t)
        seen, shown = points[end - count:end], colours[end - count:end]
        radii = np.linalg.norm(seen - camera[:3, 3], axis=1) / saved["K"][0, 0] * DOT
        if "sure" in saved:
            quarter = np.searchsorted(edges, saved["sure"][end - count:end])
            for i, part in enumerate(QUARTERS):
                rr.log(f"{name}/points/{part}", rr.Points3D(seen[quarter == i], colors=shown[quarter == i], radii=radii[quarter == i], point_shading="flat"))
        else:
            rr.log(f"{name}/points", rr.Points3D(seen, colors=shown, radii=radii, point_shading="flat"))
        rr.log(f"{name}/camera", rr.Transform3D(translation=camera[:3, 3], mat3x3=camera[:3, :3]), rr.Pinhole(image_from_camera=saved["K"], resolution=[width, height], image_plane_distance=1))
        rr.log("picture", rr.Image(pictures[t]).compress(jpeg_quality=90))


def logged_meshes(name, saved):
    rr.log(name, rr.ViewCoordinates.RDF, static=True)
    corner_ends, wall_ends = np.cumsum(saved["corner_counts"]), np.cumsum(saved["wall_counts"])
    for body, (corner_end, corner_count, wall_end, wall_count) in enumerate(zip(corner_ends, saved["corner_counts"], wall_ends, saved["wall_counts"])):
        corners = slice(corner_end - corner_count, corner_end)
        rr.log(f"{name}/body{body}", rr.Mesh3D(vertex_positions=saved["corners"][corners], vertex_normals=saved["normals"][corners], vertex_colors=saved["corner_colours"][corners], triangle_indices=saved["walls"][wall_end - wall_count:wall_end]), static=True)
    height, width = saved["pictures"].shape[1:3]
    for t, camera in enumerate(saved["cameras"]):
        rr.set_time("frame", sequence=t)
        for body, pose in enumerate(saved["poses"][:, t]):
            rr.log(f"{name}/body{body}", rr.Transform3D(translation=pose[:3, 3], mat3x3=pose[:3, :3]))
        rr.log(f"{name}/camera", rr.Transform3D(translation=camera[:3, 3], mat3x3=camera[:3, :3]), rr.Pinhole(image_from_camera=saved["K"], resolution=[width, height], image_plane_distance=1))
        rr.log("picture", rr.Image(saved["pictures"][t]).compress(jpeg_quality=90))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("results", type=Path, nargs="+"); p.add_argument("--out", type=Path, help="write a .rrd here instead of opening the window")
    args = p.parse_args()
    names = [one.stem for one in args.results]
    eye = rrb.EyeControls3D(position=(0, -ABOVE, -BACK), look_target=(0, 0, AHEAD), eye_up=(0, -1, 0))
    views = [rrb.Spatial3DView(origin=f"/{name}", name=name, eye_controls=eye, background=PAPER, line_grid=False) for name in names]
    layout = rrb.Blueprint(rrb.Grid(*views, rrb.Spatial2DView(origin="/picture", name="picture")), rrb.BlueprintPanel(state="expanded"), rrb.SelectionPanel(state="collapsed"), rrb.TimePanel(timeline="frame", fps=FPS, loop_mode="all", state="collapsed"))
    rr.init("genpoint3d")
    rr.save(args.out) if args.out else rr.spawn(executable_path=str(Path(sys.executable).parent / "rerun"))
    rr.send_blueprint(layout)
    for name, path in zip(names, args.results):
        saved = np.load(path)
        logged_meshes(name, saved) if "walls" in saved else logged(name, saved)


if __name__ == "__main__":
    main()
