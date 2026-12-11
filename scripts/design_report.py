import argparse
import base64
import html
import io
import os
import re
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import cv2
import matplotlib
import mujoco as mj
import numpy as np
import torch
from PIL import Image, ImageDraw
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

import check_room as r
from genpoint3d.train.tools.farthest_first import add_points, spacing

c = r.c

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES = 240
SKY_DEPTH = 1e3
WORLD_RES = 800
CUT_INDEX = 0
VALUE_COLUMN = 52
RULE_GAP, RULE_LIMIT = 0.025, 1000
BODY_COLORS = np.array([[0.90, 0.31, 0.24], [0.24, 0.51, 0.90], [0.24, 0.71, 0.35], [0.90, 0.67, 0.16], [0.63, 0.35, 0.78]])
PERSON_COLOR, ROOM_COLOR = [0.85, 0.66, 0.55], [0.86, 0.86, 0.83]
FORECAST_NOISE = ((0, 0.985, 0.0, 0.997, 0.0), (0.1, 0.671, 0.007, 0.84, 0.008), (0.2, 0.626, 0.012, 0.811, 0.017), (0.3, 0.579, 0.011, 0.797, 0.006), (0.4, 0.554, 0.016, 0.784, 0.011), (0.5, 0.549, 0.008, 0.769, 0.005), (0.6, 0.54, 0.009, 0.754, 0.011), (0.7, 0.515, 0.012, 0.748, 0.01), (0.8, 0.503, 0.008, 0.735, 0.01), (0.9, 0.492, 0.021, 0.72, 0.007), (1, 0.487, 0.019, 0.724, 0.007))
FORECAST_LINES = (("cut at 0.2 s", "1.8 s", 1, "#257de0", "circle"), ("cut at 0.5 s", "1.5 s", 3, "#f47230", "square"))
CSS = """body{font-family:sans-serif;max-width:1100px;margin:2em auto;padding:0 1em;color:#222}h2{margin-top:2em;border-bottom:1px solid #ccc}
table{border-collapse:collapse;margin:0.5em 0;font-size:0.9em}td,th{border:1px solid #ccc;padding:3px 8px;text-align:right}th:first-child,td:first-child{text-align:left}
img,video{max-width:100%;display:block;margin:0.5em 0}.row{display:flex;gap:1em;align-items:center}.row>*{min-width:0;flex:0 1 auto}.row img{max-height:360px;width:auto}p{max-width:800px}pre{font-size:0.8em;background:#f6f6f6;padding:0.6em;overflow-x:auto}.small{font-size:0.85em;color:#555}"""


def figure_src(fig):
    fig.tight_layout()
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=90)
    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


def video(frames, folder, name, alt):
    path = folder / f"{name}.webm"
    height, width = frames[0].shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"VP90"), c.FPS, (width, height))
    assert writer.isOpened(), f"cannot open a VP9 writer for {path}"
    for frame in frames:
        writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    writer.release()
    return f'<video controls loop muted playsinline preload="auto" width="{width}" src="{folder.name}/{path.name}" aria-label="{alt}"></video>'


def png_src(frame):
    buffer = io.BytesIO()
    Image.fromarray(frame).save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


def img(src, alt):
    return f'<img src="{src}" alt="{alt}">'


def labelled(frame, text):
    image = Image.fromarray(frame)
    ImageDraw.Draw(image).text((6, 4), text, fill=(255, 255, 255), stroke_width=2, stroke_fill=(0, 0, 0))
    return np.array(image)


def small(frame):
    return cv2.resize(frame, (RES, RES), interpolation=cv2.INTER_AREA)


def depth_frames(render, k):
    depth = render["depth"][: k + 1]
    hit = depth < SKY_DEPTH
    near, far = np.percentile(depth[hit], [1, 99])
    colors = plt.get_cmap("turbo")(np.clip((depth - near) / (far - near), 0, 1))[..., :3] * hit[..., None]
    return [labelled(small((255 * x).astype(np.uint8)), f"frame {f}") for f, x in enumerate(colors)]


def clip_frames(folder):
    return [small(cv2.cvtColor(cv2.imread(str(folder / "frames" / f"{f:03d}.png")), cv2.COLOR_BGR2RGB)) for f in range(c.FRAMES)]


def free_camera(eye, rot):
    forward = rot[2]
    camera = mj.MjvCamera()
    camera.type = mj.mjtCamera.mjCAMERA_FREE
    camera.distance = 1.0
    camera.lookat[:] = eye + forward
    camera.azimuth = float(np.degrees(np.arctan2(forward[1], forward[0])))
    camera.elevation = float(np.degrees(np.arcsin(forward[2])))
    return camera


def bone_count(scene):
    return 0 if scene["person"] is None else len(r.BONE_NAMES)


def bone_weights(bones):
    return r.smplx_weights([np.flatnonzero(r.BONE_OF_JOINT == j) for j in range(bones)]) if bones else np.zeros((0, 0))


def engine_model(scene, record):
    spec = mj.MjSpec()
    spec.visual.global_.fovy = c.FOV
    spec.visual.headlight.ambient[:], spec.visual.headlight.diffuse[:] = 0.5, 0.6
    spec.visual.rgba.haze[:] = 1
    spec.visual.global_.offwidth, spec.visual.global_.offheight = WORLD_RES, WORLD_RES
    room_vertices, room_faces = r.one_mesh(record["room_meshes"])
    spec.add_mesh(name="room", uservert=room_vertices.ravel(), userface=room_faces.ravel().astype(np.int32), inertia=r.SHELL)
    spec.worldbody.add_geom(type=r.MESH, meshname="room", rgba=[*ROOM_COLOR, 1], contype=0, conaffinity=0)
    for i, (vertices, faces) in record["visual"].items():
        spec.add_mesh(name=f"thing{i}", uservert=np.asarray(vertices, dtype=np.float64).ravel(), userface=np.asarray(faces, dtype=np.int32).ravel(), inertia=r.SHELL)
        spec.worldbody.add_body(name=f"thing{i}", mocap=True).add_geom(type=r.MESH, meshname=f"thing{i}", rgba=[*BODY_COLORS[i % 5], 1], contype=0, conaffinity=0)
    rest, bind = r.bind_pose(scene)
    bones = bone_count(scene)
    for j in range(bones):
        spec.worldbody.add_body(name=f"bone{j}", mocap=True)
    if bones:
        weights = bone_weights(bones)
        used = [np.flatnonzero(weights[:, j] > 0) for j in range(bones)]
        spec.add_skin(name="person", vert=rest.ravel(), face=record["faces"].ravel(), bodyname=[f"bone{j}" for j in range(bones)], bindpos=bind[:, :3, 3].ravel(),
                      bindquat=np.tile([1.0, 0, 0, 0], bones), vertid=[list(u) for u in used], vertweight=[list(weights[u, j]) for j, u in enumerate(used)], rgba=[*PERSON_COLOR, 1])
    return spec.compile()


def render_engine(m, scene, poses, frames, size):
    d = mj.MjData(m)
    things = [m.body(f"thing{i}").mocapid[0] for i in range(len(scene["things"]))]
    bones = [m.body(f"bone{j}").mocapid[0] for j in range(bone_count(scene))]
    out = []
    with mj.Renderer(m, size, size) as renderer:
        for f in frames:
            for slot, pose in zip(things + bones, [*poses[f], *scene["skeleton"][f, :bone_count(scene)]]):
                d.mocap_pos[slot] = pose[:3, 3]
                d.mocap_quat[slot] = np.roll(c.quaternion(pose[:3, :3]), 1)
            mj.mj_forward(m, d)
            renderer.update_scene(d, camera=free_camera(scene["eye"][f], scene["rot"][f]))
            out.append(renderer.render().copy())
    return out


def project(points, scene, f, size):
    return c.pixels(c.to_cam(points, scene["eye"][f], scene["rot"][f])) * size / c.SIZE


def outward_faces(vertices):
    hull = ConvexHull(vertices)
    used = np.unique(hull.simplices)
    remap = np.zeros(len(vertices), int)
    remap[used] = np.arange(len(used))
    faces = hull.simplices.copy()
    tri = vertices[faces]
    flip = (np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]) * hull.equations[:, :3]).sum(1) < 0
    faces[flip] = faces[flip][:, [0, 2, 1]]
    return vertices[used], remap[faces]


def voxel_mesh(occupied, low, side):
    n = len(occupied)
    padded = np.pad(occupied, 1)
    quads = []
    for axis in range(3):
        u, v = (axis + 1) % 3, (axis + 2) % 3
        for sign in (1, -1):
            shifted = np.roll(padded, -sign, axis)
            exposed = np.argwhere(padded & ~shifted)[:, :] - 1
            exposed = exposed[(exposed >= 0).all(1) & (exposed < n).all(1)]
            plane = exposed[:, axis] + (1 if sign == 1 else 0)
            corners = []
            for du, dv in ((0, 0), (1, 0), (1, 1), (0, 1)):
                x = np.zeros_like(exposed)
                x[:, axis], x[:, u], x[:, v] = plane, exposed[:, u] + du, exposed[:, v] + dv
                corners.append(x)
            if sign == -1:
                corners = corners[::-1]
            quads.append(np.stack(corners, 1))
    quads = np.concatenate(quads)
    ids = (quads[..., 0] * (n + 1) + quads[..., 1]) * (n + 1) + quads[..., 2]
    unique, inverse = np.unique(ids, return_inverse=True)
    inverse = inverse.reshape(ids.shape)
    coords = np.stack([unique // (n + 1) ** 2, unique // (n + 1) % (n + 1), unique % (n + 1)], 1)
    return low + coords * side / n, np.concatenate([inverse[:, [0, 1, 2]], inverse[:, [0, 2, 3]]])


def mesh_panel(parts, colors, centre, extent, dots=()):
    spec = mj.MjSpec()
    for j, (vertices, faces) in enumerate(parts):
        spec.add_mesh(name=f"m{j}", uservert=vertices.flatten(), userface=faces.flatten().astype(np.int32))
        spec.worldbody.add_geom(type=mj.mjtGeom.mjGEOM_MESH, meshname=f"m{j}", rgba=[*colors[j % len(colors)], 1], contype=0, conaffinity=0)
    for point in dots:
        spec.worldbody.add_geom(type=mj.mjtGeom.mjGEOM_SPHERE, size=[0.018 * extent, 0, 0], pos=point, rgba=[*BODY_COLORS[0], 1], contype=0, conaffinity=0)
    spec.visual.headlight.ambient[:], spec.visual.headlight.diffuse[:] = 0.5, 0.8
    m = spec.compile()
    camera = mj.MjvCamera()
    camera.type = mj.mjtCamera.mjCAMERA_FREE
    camera.lookat[:] = centre
    camera.distance, camera.azimuth, camera.elevation = 2.3 * extent, 140, -25
    with mj.Renderer(m, 360, 360) as renderer:
        d = mj.MjData(m)
        mj.mj_forward(m, d)
        renderer.update_scene(d, camera=camera)
        image = renderer.render().copy()
        renderer.enable_depth_rendering()
        renderer.update_scene(d, camera=camera)
        depth = renderer.render()
        image[depth >= depth.max() * 0.999] = 255
        return image


def shape_figure(scene, record, b, k, home):
    name = scene["things"][b]["name"]
    corners, walls = c.mesh_file(c.fetch(name, home) / "visual_geometry.obj")
    fraction, low, side = c.shape_grid(corners, walls, 64)
    mc_vertices, mc_faces = c.grid_mesh(fraction, low, side)
    pieces, _ = c.shape_path(name, home, c.PATHS[64])
    mine = np.flatnonzero((record["body"] == b) & np.isin(record["cls"], ("moving", "resting")) & record["seen"][:k + 1].any(0))
    local = (record["tracks"][0, mine] - scene["poses"][0, b, :3, 3]) @ scene["poses"][0, b, :3, :3]
    centre, extent = low + side / 2, side
    palette = [BODY_COLORS[i % 5] for i in range(5)] + [[0.5, 0.5, 0.5], [0.8, 0.4, 0.6], [0.3, 0.7, 0.7]]
    grey = [[0.62, 0.66, 0.72]]
    panels = [(f"{len(mine)} points", [], grey, local), ("64^3 grid", [voxel_mesh(fraction > 0.5, low, side)], grey, ()),
              ("mesh", [(mc_vertices, mc_faces)], grey, ()), ("convex pieces", [outward_faces(p) for p in pieces], palette, ())]
    fig, axes = plt.subplots(1, len(panels), figsize=(3.2 * len(panels), 3.5))
    for ax, (title, parts, colors, dots) in zip(axes, panels):
        ax.imshow(mesh_panel(parts, colors, centre, extent, dots))
        ax.set_title(title, fontsize=9)
        ax.axis("off")
    return figure_src(fig)


def camera_figure(scene):
    fig = plt.figure(figsize=(5, 4.2))
    ax = fig.add_subplot(projection="3d")
    eye = scene["eye"][:c.FRAMES]
    ax.plot(*eye.T, color="#257de0")
    for f in range(0, c.FRAMES, 30):
        ax.quiver(*eye[f], *(0.25 * scene["rot"][f][2]), color="#f47230")
    for f in (0, c.FRAMES - 1):
        ax.text(*eye[f], f"frame {f}", fontsize=7)
    things = scene["poses"][0, :, :3, 3]
    ax.scatter(*things.T, color=[BODY_COLORS[i % 5] for i in range(len(things))], s=20)
    ax.set_xlabel("x m", fontsize=8)
    ax.set_ylabel("y m", fontsize=8)
    ax.set_zlabel("z m", fontsize=8)
    ax.tick_params(labelsize=7)
    return figure_src(fig)


def rule_points(scene, record, k):
    cam = np.einsum("tnj,tij->tni", record["tracks"][: k + 1] - scene["eye"][: k + 1, None], scene["rot"][: k + 1])
    uv, seen = torch.from_numpy(c.pixels(cam)).float(), torch.from_numpy(record["seen"][: k + 1])
    z = torch.from_numpy(cam[..., 2]).float()

    def taken(born):
        out = torch.zeros(seen.shape[1], dtype=torch.bool)
        out[[i for _, i in born]] = True
        return out

    def candidates(f, born):
        ids = torch.nonzero(seen[f] & ~taken(born))[:, 0]
        return uv[f, ids], ids, spacing(z[f, ids], float(c.FOCAL), c.SIZE, RULE_GAP)

    def covering(f, born):
        return uv[f, [i for _, i in born if seen[f, i]]]

    return np.array(sorted(i for _, i in add_points(list(range(k + 1)), RULE_LIMIT, candidates, covering)))


def points_video(frames, scene, record, points):
    count, bones = len(scene["things"]), bone_count(scene)
    cls, body = record["cls"][points], record["body"][points]
    group = np.where(cls == "room", count + bones, np.where(cls == "person", count + body, body))
    colors = np.array([BODY_COLORS[i % 5] for i in range(count)] + list(plt.cm.tab20(np.arange(bones) % 20)[:, :3]) + [[0.45, 0.45, 0.45]])
    out = []
    for f, frame in enumerate(frames):
        image = frame.copy()
        uv = project(record["tracks"][f, points], scene, f, image.shape[0])
        ahead = c.to_cam(record["tracks"][f, points], scene["eye"][f], scene["rot"][f])[:, 2] > c.NEAR
        for q in np.flatnonzero(ahead):
            color = tuple(int(255 * x) for x in colors[group[q]])
            cv2.circle(image, (int(round(16 * uv[q, 0])), int(round(16 * uv[q, 1]))), 48, color, -1 if record["seen"][f, points[q]] else 1, cv2.LINE_AA, 4)
        out.append(labelled(image, f"frame {f}"))
    return out


def numbers(v, digits):
    return "(" + ", ".join(f"{round(float(x), digits) + 0.0:.{digits}f}" for x in v) + ")"


def colour_of(folder, render, b):
    pixels = np.concatenate([np.array(Image.open(folder / "frames" / f"{f:03d}.png"))[render["seg"][f] == b + 1] for f in range(0, c.FRAMES, 10)])
    return "mean of its pixels, RGB " + str(tuple(int(x) for x in pixels.mean(0)))


def step2_values(folder, scene, record, points, render, b, f):
    t, count, bones = scene["things"][b], len(scene["things"]), bone_count(scene)
    com = c.com_track(scene["poses"], scene["ipos"])
    cls = record["cls"][points]
    first = np.flatnonzero(record["body"][points] == b)[0]
    return {"Network output": f"example (body {b}, {t['name']}, frame {f})",
            "  points         each seen point": f"{len(points)}, added as the old model does: a point where seen surface has none within 5 cm ({np.isin(cls, ('moving', 'resting')).sum()} on objects, {(cls == 'person').sum()} on the person, {(cls == 'room').sum()} on the room)",
            "    position     per frame": f"{numbers(record['tracks'][f, points[first]], 3)} m, point {first}",
            "    group        which body it is on": f"{b}",
            "  joints       which bodies connect, and how": "none here",
            "  skin         mesh bending with jointed bodies": "none here",
            "  groups": f"{count + bones + 1} ({count} objects + {bones} person bones + the room)",
            "      position": f"{numbers(com[f, b], 3)} m",
            "      rotation": f"{numbers(Rotation.from_matrix(scene['poses'][f, b, :3, :3]).as_quat(), 2)}, quaternion x y z w",
            "      speed": f"{numbers(scene['speed'][f, b], 2)} m/s, from the truth here",
            "      spin": f"{numbers(scene['spin'][f, b], 2)} rad/s, from the truth here",
            "    points       its points": f"{int(((record['body'][points] == b) & np.isin(cls, ('moving', 'resting'))).sum())}",
            "      mass": f"{t['mass']:.3f} kg",
            "      friction": f"{t['friction']:.2f}",
            "      bounciness": f"{t['bounce']:.2f}",
            "      colour": colour_of(folder, render, b),
            "      static or not": "no" if b in c.clip_moving_bodies(scene) else "yes"}


def step2_block(lines, values):
    used = set()
    out = []
    for line in lines:
        key = line[:VALUE_COLUMN].rstrip()
        if key in values:
            out.append(key.ljust(VALUE_COLUMN) + values[key])
            used.add(key)
        else:
            out.append(line)
    assert used == set(values), f"no line in the md for {set(values) - used}"
    return "<pre>" + html.escape("\n".join(out)) + "</pre>"


def inline(text):
    text = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", html.escape(text))
    return re.sub(r"\*(.+?)\*", r"<em>\1</em>", text)


def md_page(md, items, values):
    body, paragraph, lines = [], [], md.splitlines()
    flush = lambda: (body.append(f"<p>{inline(' '.join(paragraph))}</p>") if paragraph else None, paragraph.clear())
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if line.startswith("```"):
            flush()
            end = next(j for j in range(i + 1, len(lines)) if lines[j].strip().startswith("```"))
            body.append(step2_block(lines[i + 1:end], values))
            i = end
        elif line.startswith("#"):
            flush()
            level = len(line) - len(line.lstrip("#"))
            body.append(f"<h{level}>{html.escape(line[level:].strip())}</h{level}>")
        elif line.startswith("[") and line.endswith("]"):
            flush()
            row = []
            while i < len(lines) and lines[i].strip().startswith("[") and lines[i].strip().endswith("]"):
                assert lines[i].strip() in items, f"no item for the placeholder {lines[i].strip()}"
                row.append(items.pop(lines[i].strip()))
                i += 1
            i -= 1
            body.append(row[0] if len(row) == 1 else f'<div class="row">{"".join(row)}</div>')
        elif line.startswith(("**Input:**", "**Output:**")):
            flush()
            paragraph.append(line)
            flush()
        elif line:
            paragraph.append(line)
        else:
            flush()
        i += 1
    flush()
    assert not items, f"items with no placeholder: {list(items)}"
    return "\n".join(body)


def marker(shape, x, y, color):
    if shape == "circle":
        return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="{color}" stroke="#fff" stroke-width="2"/>'
    return f'<rect x="{x - 4.5:.1f}" y="{y - 4.5:.1f}" width="9" height="9" rx="1.5" fill="{color}" stroke="#fff" stroke-width="2"/>'


def forecast_chart():
    width, height, left, right, top, bottom = 680, 330, 60, 120, 44, 56
    plot_w, plot_h = width - left - right, height - top - bottom
    high = max(row[0] for row in FORECAST_NOISE)
    x = lambda level: left + 20 + level / high * (plot_w - 40)
    y = lambda v: top + (1 - v) * plot_h
    parts = []
    for tick in (0, 0.25, 0.5, 0.75, 1):
        parts.append(f'<line x1="{left}" x2="{left + plot_w}" y1="{y(tick):.1f}" y2="{y(tick):.1f}" stroke="{"#c8c8c8" if tick == 0 else "#ececec"}" stroke-width="1"/>')
        parts.append(f'<text x="{left - 8}" y="{y(tick) + 4:.1f}" text-anchor="end" font-size="11" fill="#666">{tick:g}</text>')
    for row in FORECAST_NOISE:
        parts.append(f'<text x="{x(row[0]):.1f}" y="{top + plot_h + 18}" text-anchor="middle" font-size="11" fill="#666">{row[0]:g}</text>')
    parts.append(f'<text x="{left + plot_w / 2}" y="{height - 8}" text-anchor="middle" font-size="12" fill="#666">noise (mm)</text>')
    parts.append(f'<text transform="translate(16 {top + plot_h / 2}) rotate(-90)" text-anchor="middle" font-size="12" fill="#666">APD</text>')
    legend_x = left
    for name, remaining, column, color, shape in FORECAST_LINES:
        parts.append(f'<line x1="{legend_x}" x2="{legend_x + 22}" y1="14" y2="14" stroke="{color}" stroke-width="2" stroke-linecap="round"/>' + marker(shape, legend_x + 11, 14, color))
        parts.append(f'<text x="{legend_x + 30}" y="18" font-size="12" fill="#222">video {name}, forecast the remaining {remaining}</text>')
        legend_x += 310
    for name, remaining, column, color, shape in FORECAST_LINES:
        points = [(x(row[0]), y(row[column])) for row in FORECAST_NOISE]
        parts.append(f'<polyline points="{" ".join(f"{px:.1f},{py:.1f}" for px, py in points)}" fill="none" stroke="{color}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>')
        for (px, py), row in zip(points, FORECAST_NOISE):
            spread = row[column + 1] * plot_h
            parts.append(f'<line x1="{px:.1f}" x2="{px:.1f}" y1="{py - spread:.1f}" y2="{py + spread:.1f}" stroke="{color}" stroke-width="1.5" opacity="0.5"/>')
            tip = f"{name}, noise {row[0]:g} mm: APD {row[column]:.3f} +- {row[column + 1]:.3f}"
            parts.append(f'<g>{marker(shape, px, py, color)}<circle cx="{px:.1f}" cy="{py:.1f}" r="11" fill="transparent"><title>{tip}</title></circle></g>')
    return f'<svg viewBox="0 0 {width} {height}" width="{width}" role="img" aria-label="Forecast APD of moving points against the noise level, for a video cut at 0.2 s and at 0.5 s" font-family="sans-serif">{"".join(parts)}</svg>'


def replay_video(scene, record, input_frames, folder, home, k):
    pieces = [c.pieces_for(t["name"], home, "true", None) for t in scene["things"]]
    fitted, _ = c.fit_poses(scene, k, c.points_world(scene, scene["poses"]))
    replayed = c.play_world(c.chain_world(scene, fitted, k, pieces), k, home)[0]
    play_error = float(1000 * c.pose_error(replayed, scene["poses"][k + 1:], scene))
    poses = np.concatenate([fitted, replayed])
    m = engine_model(scene, record)
    engine = render_engine(m, scene, poses, range(c.FRAMES), RES)
    frames = [np.concatenate([labelled(a, f"input, frame {f}" if f <= k else f"truth, frame {f}"), labelled(b, f"engine replay, frame {f}" if f > k else f"given poses, frame {f}")], 1)
              for f, (a, b) in enumerate(zip(input_frames, engine))]
    return video(frames, folder, "step4_replay", "input beside the engine replay from the cutoff"), play_error, render_engine(m, scene, poses, [k], WORLD_RES)[0], poses, engine


def query_tracks(scene, record, poses, k):
    rest, bind = r.bind_pose(scene)
    bones = scene["skeleton"][:c.FRAMES, :bone_count(scene)]
    person = r.skin_person(record, bone_weights(bone_count(scene)), bones, rest, bind)
    query, frame_of = r.pick_queries(record, k, np.random.default_rng([scene["seed"], k]))
    pred, _, _ = r.readout(scene, record, r.one_mesh(record["room_meshes"]), (np.zeros((0, 3)), np.zeros((0, 3), int)), record["visual"], poses, person, query, frame_of)
    return query, pred, r.scores(scene, record, k, query, pred)


def track_flow(frames, scene, pred, seen, k, tail=10):
    cam = np.stack([c.to_cam(pred[f], scene["eye"][f], scene["rot"][f]) for f in range(c.FRAMES)])
    uv = c.pixels(cam) * RES / c.SIZE
    ahead = cam[..., 2] > c.NEAR
    first = seen.argmax(0)
    start = uv[first, np.arange(pred.shape[1])]
    hue = plt.get_cmap("gist_rainbow")(np.argsort(np.argsort(start[:, 0] + 0.5 * start[:, 1])) / pred.shape[1])[:, :3]
    out = []
    for f, frame in enumerate(frames):
        image = frame.copy()
        for q in range(pred.shape[1]):
            color = tuple(int(255 * x) for x in hue[q])
            for g in range(max(0, f - tail), f):
                if ahead[g, q] and ahead[g + 1, q]:
                    a, b = uv[g, q], uv[g + 1, q]
                    cv2.line(image, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), color, 1, cv2.LINE_AA)
        for q in range(pred.shape[1]):
            if ahead[f, q]:
                color = tuple(int(255 * x) for x in hue[q])
                cv2.circle(image, (int(uv[f, q, 0]), int(uv[f, q, 1])), 2, color, -1 if seen[f, q] else 1, cv2.LINE_AA)
        out.append(labelled(image, f"frame {f}"))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--clip", required=True)
    p.add_argument("--room", required=True)
    p.add_argument("--cache", required=True)
    p.add_argument("--md", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--home", default=str(Path.home() / "data/gso"))
    args = p.parse_args()
    c.set_clip_length(r.SECONDS)
    home, clip = Path(args.home), Path(args.clip)
    folder = Path(args.out).with_suffix("")
    folder.mkdir(exist_ok=True)
    kind, seed = clip.name.rsplit("_", 1)
    scene, record = r.cached_truth(kind, int(seed), home, args.room, Path(args.cache))
    assert np.array_equal(np.load(clip / "scene.npz")["poses"], scene["poses"]), "the cached scene differs from the rendered one"
    k = scene["cutoffs"][CUT_INDEX]
    b = c.clip_moving_bodies(scene)[0]
    render = np.load(clip / "render.npz")
    input_frames = clip_frames(clip)
    points = rule_points(scene, record, k)
    replay, play_error, world_frame, poses, engine_frames = replay_video(scene, record, input_frames, folder, home, k)
    query, pred, apd = query_tracks(scene, record, poses, k)
    items = {"[video: input]": video([labelled(x, f"frame {f}") for f, x in enumerate(input_frames[:k + 1])], folder, "input", "input video"),
             "[picture: camera path]": img(camera_figure(scene), "camera path"),
             "[video: depth]": video(depth_frames(render, k), folder, "depth", "depth per frame"),
             "[video: points by body]": video(points_video(input_frames[:k + 1], scene, record, points), folder, "points_by_body", "points by body"),
             "[picture: shape steps]": img(shape_figure(scene, record, b, k, home), "shape steps"),
             "[picture: the world in the physics engine]": img(png_src(world_frame), "the world in the physics engine"),
             "[video]": replay,
             "[video: query tracks]": video(track_flow(engine_frames, scene, pred, record["seen"][:, query], k), folder, "query_tracks", "query tracks"),
             "[chart: error vs forecast APD exponential]": forecast_chart()}
    body = md_page(Path(args.md).read_text(), items, step2_values(clip, scene, record, points, render, b, k))
    title = html.escape(Path(args.md).read_text().splitlines()[0].lstrip("# "))
    Path(args.out).write_text(f'<!DOCTYPE html><html><head><meta charset="utf-8"><title>{title}</title><style>{CSS}</style></head><body>\n{body}\n</body></html>')
    numbers_seen = {n: round(v, 3) for n, v in apd.items() if not n.endswith("_n") and ("seen" in n or "static" in n or "hidden" in n)}
    print(f"{Path(args.out).stat().st_size / 1e6:.1f} MB, cutoff {k}, play error mm {play_error:.2e}, query APD {numbers_seen}, media {sorted(x.name for x in folder.iterdir())}")


if __name__ == "__main__":
    main()
