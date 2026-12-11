import argparse
import json
import logging
import os
import shutil
import tempfile
import time
from pathlib import Path

os.environ["NO_GCE_CHECK"] = "true"
import bpy
import kubric as kb
import numpy as np
import tensorflow as tf
from kubric.renderer import Blender
from mathutils import Matrix
from PIL import Image

from kubric_tracks import point_tracks

GSO = "gs://kubric-public/assets/GSO/GSO.json"
HDRI = "gs://kubric-public/assets/HDRI_haven/HDRI_haven.json"
SENSOR = 32.0
VOID_DEPTH = 20.0
TEXTURE_LIMIT = "1024"
LOOK, TARGET_GREY, PROBE_PERCENT, PROBE_SAMPLES, EXPOSURE_STEPS, STEP_STOPS = "AgX - Medium High Contrast", 0.15, 25, 16, 3, 3.0
BLACK_LEVEL, CLIPPED_LEVEL, MOST_BLACK, MOST_CLIPPED, LEAST_GREY, MOST_BLACK_SKY, LEAST_SKY = 8, 254, 0.3, 0.2, 30.0, 0.5, 0.002

p = argparse.ArgumentParser()
p.add_argument("clips", nargs="+")
p.add_argument("--rooms", required=True)
p.add_argument("--props", required=True)
p.add_argument("--resolution", type=int, default=512)
p.add_argument("--spp", type=int, default=64)
p.add_argument("--tracks", type=int, required=True)
p.add_argument("--device", choices=["OPTIX", "CUDA", "CPU"], default="OPTIX")
p.add_argument("--assets", default=str(Path.home() / "data/kubric_assets"))
args = p.parse_args()
logging.basicConfig(level=logging.INFO)


def fetched(url, local):
    if not local.exists():
        local.parent.mkdir(parents=True, exist_ok=True)
        part = local.with_name(f"{local.name}.{os.getpid()}.part")
        tf.io.gfile.copy(url, str(part), overwrite=True)
        os.replace(part, local)
    return local


def mirrored(url):
    source = kb.AssetSource.from_manifest(fetched(url, Path(args.assets) / url.rsplit("/", 1)[1]))
    remote = str(source.data_dir)
    source.data_dir = kb.as_path(Path(args.assets) / Path(url).stem)

    def create(asset_id, **kwargs):
        fetched(f"{remote}/{asset_id}.tar.gz", Path(source.data_dir) / f"{asset_id}.tar.gz")
        return source.create(asset_id=asset_id, **kwargs)
    return create


def cpus():
    return int(os.environ["NCPUS"]) if "NCPUS" in os.environ else len(os.sched_getaffinity(0))


def use_device(device):
    if device == "CPU":
        bpy.context.scene.cycles.device = "CPU"
        bpy.context.scene.render.threads_mode = "FIXED"
        bpy.context.scene.render.threads = cpus()
        return
    cycles = bpy.context.preferences.addons["cycles"].preferences
    cycles.compute_device_type = device
    cycles.get_devices()
    for d in cycles.devices:
        d.use = d.type == device
    assert any(d.use for d in cycles.devices), f"no {device} device"
    bpy.context.scene.cycles.device = "GPU"


gso_create, hdri_create = mirrored(GSO), mirrored(HDRI)
print(f"cycles on {args.device}, {cpus()} cpus", flush=True)


def keyframed(obj, matrices):
    for f in range(len(matrices)):
        obj.position = matrices[f, :3, 3]
        obj.quaternion = kb.Quaternion(matrix=matrices[f, :3, :3])
        obj.keyframe_insert("position", f + 1)
        obj.keyframe_insert("quaternion", f + 1)


def furniture(name, poses, anchor, k):
    holder = bpy.data.objects.new(f"furniture_{k}", None)
    bpy.context.scene.collection.objects.link(holder)
    holder.parent = anchor
    for f, matrix in enumerate(poses):
        holder.matrix_basis = Matrix(matrix.tolist())
        holder.keyframe_insert("location", frame=f + 1)
        holder.keyframe_insert("rotation_euler", frame=f + 1)
    with bpy.data.libraries.load(str(Path(args.props) / name / f"{name}_1k.blend")) as (src, dst):
        dst.objects = src.objects
    for obj in dst.objects:
        if obj is None:
            continue
        bpy.context.scene.collection.objects.link(obj)
        if obj.parent is None:
            obj.parent = holder
        obj.pass_index = 0


def lit(light, sun_name, fill_name):
    turn, tilt, sun_scale, fill_scale = light
    if sun_name != "None":
        sun = bpy.data.objects[sun_name]
        sun.rotation_euler.x += np.radians(tilt)
        sun.rotation_euler.z += np.radians(turn)
        sun.data.energy *= sun_scale
        sun.data.color = (1.0, 1.0, 1.0)
        sun.hide_render = bool(sun_scale == 0)
    if fill_name != "None":
        bpy.data.objects[fill_name].data.energy *= fill_scale


def auto_exposure(scratch, frame):
    s = bpy.context.scene
    s.view_settings.view_transform, s.view_settings.look = "AgX", LOOK
    s.view_settings.exposure = 0.0
    keep = (s.render.resolution_percentage, s.cycles.samples, s.render.use_compositing, s.render.filepath, s.cycles.use_denoising)
    s.render.resolution_percentage, s.cycles.samples, s.render.use_compositing, s.cycles.use_denoising = PROBE_PERCENT, PROBE_SAMPLES, False, False
    s.frame_set(frame)
    s.render.filepath = str(scratch / "probe.png")
    for _ in range(EXPOSURE_STEPS):
        bpy.ops.render.render(write_still=True)
        shown = np.asarray(Image.open(scratch / "probe.png").convert("RGB"), np.float64) / 255
        h, w = shown.shape[:2]
        y, x = np.mgrid[:h, :w]
        weight = np.exp(-(((x - w / 2) / (0.35 * w)) ** 2 + ((y - h / 2) / (0.35 * h)) ** 2))
        grey = float((shown ** 2.2 @ [0.2126, 0.7152, 0.0722] * weight).sum() / weight.sum())
        stops = np.log2(TARGET_GREY / max(grey, 1e-12))
        s.view_settings.exposure += float(np.clip(stops, -STEP_STOPS, STEP_STOPS))
    s.render.resolution_percentage, s.cycles.samples, s.render.use_compositing, s.render.filepath, s.cycles.use_denoising = keep
    return s.view_settings.exposure, float(stops) - float(np.clip(stops, -STEP_STOPS, STEP_STOPS)), grey


def image_check(rgb, sky):
    brightest = rgb.max(-1)
    black, clipped, grey = (brightest <= BLACK_LEVEL).mean((1, 2)), (brightest >= CLIPPED_LEVEL).mean((1, 2)), rgb.mean((1, 2, 3))
    sky_share = sky.mean((1, 2))
    black_sky = ((brightest <= BLACK_LEVEL) & sky).mean((1, 2)) / np.maximum(sky_share, 1e-9)
    black_sky[sky_share < LEAST_SKY] = 0.0
    failed = [f"frame {f}: {black[f]:.0%} black" for f in np.flatnonzero(black > MOST_BLACK)[:1]] + \
             [f"frame {f}: {clipped[f]:.0%} clipped" for f in np.flatnonzero(clipped > MOST_CLIPPED)[:1]] + \
             [f"frame {f}: mean grey {grey[f]:.0f} of 255" for f in np.flatnonzero(grey < LEAST_GREY)[:1]] + \
             [f"frame {f}: {black_sky[f]:.0%} of the sky seen through windows is black" for f in np.flatnonzero(black_sky > MOST_BLACK_SKY)[:1]]
    return failed, dict(most_black_share=float(black.max()), most_clipped_share=float(clipped.max()), least_mean_grey=float(grey.min()),
                        most_black_sky_share=float(black_sky.max()))


def rejected(folder, reasons, **record):
    out = folder.parent
    (out / "skipped").mkdir(exist_ok=True)
    (out / "rejected").mkdir(exist_ok=True)
    (out / "skipped" / f"{folder.name}.json").write_text(json.dumps(dict(clip=folder.name, stage="render", reasons=reasons, **record)))
    shutil.move(folder, out / "rejected" / folder.name)
    print(f"REJECTED {folder.name}: {'; '.join(reasons)}; moved to {out / 'rejected'}", flush=True)


def blender_camera(eye, rot):
    out = np.tile(np.eye(4), (len(eye), 1, 1))
    out[:, :3, :3] = np.stack([rot[:, 0], -rot[:, 1], -rot[:, 2]], -1)
    out[:, :3, 3] = eye
    return out


def carried(traj, segment, query_t, poses):
    T = len(poses)
    out = np.repeat(traj[:, :1], T, axis=1)
    for s in np.unique(segment[segment > 0]):
        rows = np.flatnonzero(segment == s)
        at_query = poses[query_t[rows], s - 1]
        local = np.einsum("nji,nj->ni", at_query[:, :3, :3], traj[rows, query_t[rows]] - at_query[:, :3, 3])
        out[rows] = np.einsum("tij,nj->nti", poses[:, s - 1, :3, :3], local) + poses[None, :, s - 1, :3, 3]
    return out.astype(np.float32)


def write_tracks(folder, clip, scene, objects, data, depth, seg, frames):
    span = range(1, frames + 1)
    intrinsics = np.asarray(scene.camera.intrinsics, np.float32)
    cams = []
    for f in span:
        with scene.camera.at_frame(f):
            cams.append(np.asarray(scene.camera.matrix_world, np.float32))
    played_cams = blender_camera(clip["eye"], clip["rot"])
    gap = np.abs(played_cams[:frames] - np.stack(cams)).max()
    assert gap < 1e-4, f"over the {frames} rendered frames the played camera differs from Blender's by {gap}"
    boxes = []
    for obj in objects:
        per_frame = []
        for f in span:
            with obj.at_frame(f):
                per_frame.append(obj.bbox_3d)
        boxes.append(np.stack(per_frame))
    tracks = point_tracks(depth, np.where(seg > len(objects), 0, seg).astype(np.int32), data["object_coordinates"].astype(np.float32) / 65535. - 0.5,
                          data["normal"].astype(np.float32) / 65535. * 2. - 1., boxes, [o.get_values_over_time("quaternion") for o in objects], intrinsics, np.stack(cams),
                          args.tracks, np.random.RandomState(int(clip["seed"])), centres=[o.get_values_over_time("position") for o in objects], valid=depth < VOID_DEPTH)
    n = np.arange(len(tracks["queries"]))
    err = np.linalg.norm(tracks["coords"][n, tracks["queries"][:, 0]] - (tracks["queries"][:, [2, 1]] + 0.5), axis=-1)
    traj = carried(tracks["traj_3d"], tracks["segment"], tracks["queries"][:, 0], clip["poses"])
    carry_gap = np.linalg.norm(traj[:, :frames] - tracks["traj_3d"], axis=-1).max()
    assert carry_gap < 1e-3, f"over the {frames} rendered frames, tracks carried by the MuJoCo poses differ from Blender's by {carry_gap:.2e} m"
    print(f"tracks: {len(n)} points, query reprojection error median {np.median(err):.3f} px, max {err.max():.3f} px; carried by the poses to {len(traj[0])} frames; "
          f"over the {frames} rendered frames they differ from Blender's by {carry_gap:.1e} m", flush=True)
    depth_range = np.array([depth.min(), depth.max()], np.float32)
    depth_u16 = np.round((depth - depth_range[0]) / (depth_range[1] - depth_range[0]) * 65535).astype(np.uint16)
    for f in range(frames):
        Image.fromarray(depth_u16[f]).save(folder / "frames" / f"{f:03d}_depth.png")
    played = len(clip["eye"])
    np.save(folder / f"{folder.name}.npy", dict(coords=tracks["coords"], occluded=tracks["occluded"], traj_3d=traj, intrinsics=np.repeat(intrinsics[None], played, 0),
                                               matrix_world=played_cams.astype(np.float32), depth_range=depth_range, queries=tracks["queries"], fps=scene.frame_rate, segment=tracks["segment"],
                                               centre_3d=tracks["centre_3d"], rendered_frames=frames))
    return dict(tracks=len(n), query_reprojection_max_px=float(err.max()), carry_gap_m=float(carry_gap))


def render(folder, scratch):
    started = time.time()
    clip = np.load(folder / "scene.npz")
    if "tables" in clip.files or "room" not in clip.files:
        raise SystemExit(f"{folder}: scenes without a room, or with tables or a person (scripts/check_true_world.py's clips) are no longer rendered here")
    frames = int(clip["rendered_frames"])
    scene = kb.Scene(resolution=(args.resolution, args.resolution), frame_start=1, frame_end=frames, frame_rate=int(clip["fps"]))
    renderer = Blender(scene, scratch, use_denoising=True, samples_per_pixel=args.spp, custom_scene=str(Path(args.rooms) / str(clip["room_blend"])))
    sky = hdri_create(asset_id=str(clip["sky"])).filename
    sky_turn = (0.0, 0.0, float(np.radians(clip["sky_turn_deg"])))
    renderer._set_ambient_light_hdri(sky, sky_turn)
    renderer._set_background_hdri(sky, sky_turn)
    for ray in ("camera", "diffuse", "glossy", "transmission", "scatter"):
        setattr(bpy.context.scene.world.cycles_visibility, ray, True)
    use_device(args.device)
    bpy.context.scene.render.use_compositing = True
    bpy.context.scene.render.film_transparent = False
    bpy.context.scene.render.use_simplify = True
    bpy.context.scene.render.use_persistent_data = True
    bpy.context.scene.render.image_settings.file_format = "PNG"
    bpy.context.scene.render.image_settings.color_depth = "8"
    bpy.context.scene.cycles.texture_limit_render = TEXTURE_LIMIT
    anchor = bpy.data.objects.new("mujoco_world", None)
    bpy.context.scene.collection.objects.link(anchor)
    anchor.location = (*clip["room_centre"], float(clip["floor_z"]))

    scene.camera = kb.PerspectiveCamera(focal_length=SENSOR / 2 / np.tan(np.radians(float(clip["fov"]) / 2)), sensor_width=SENSOR)
    keyframed(scene.camera, blender_camera(clip["eye"][:frames], clip["rot"][:frames]))
    objects = []
    for i, name in enumerate(clip["names"]):
        obj = gso_create(str(name), segmentation_id=i + 1)
        scene += obj
        keyframed(obj, clip["poses"][:frames, i])
        objects.append(obj)
    for asset in scene.assets:
        if isinstance(asset.linked_objects.get(renderer), bpy.types.Object):
            asset.linked_objects[renderer].parent = anchor
    for k, name in enumerate(clip["props"]):
        furniture(str(name), clip["prop_poses"][:frames, k], anchor, k)
    lit(clip["light"], str(clip["sun"]), str(clip["fill"]))
    exposure, stops_left, probe_grey = auto_exposure(scratch, int(clip["exposure_frame"]) + 1)
    print(f"exposure {exposure:+.2f} stops on frame {int(clip['exposure_frame'])} under {clip['sky']}", flush=True)
    if stops_left:
        return rejected(folder, [f"still {stops_left:+.1f} stops off after {EXPOSURE_STEPS} exposure steps (probe grey {probe_grey:.2e})"], exposure_stops=exposure)

    set_up = time.time()
    data = renderer.render(return_layers=("rgba", "depth", "segmentation", "normal", "object_coordinates"))
    rendered = time.time()
    for sub in ("frames_clean", "frames"):
        if (folder / sub).exists():
            shutil.rmtree(folder / sub)
        (folder / sub).mkdir()
    for f in range(frames):
        Image.fromarray(data["rgba"][f, ..., :3]).save(folder / "frames_clean" / f"{f:03d}.png")
    failed, image = image_check(data["rgba"][..., :3].astype(np.float32), data["depth"][..., 0] >= VOID_DEPTH)
    print(f"image check: {'FAILED ' + '; '.join(failed) if failed else 'passed'} ({', '.join(f'{k} {v:.3g}' for k, v in image.items())})", flush=True)
    if failed:
        return rejected(folder, failed, exposure_stops=exposure, **image)
    depth, seg = data["depth"][..., 0].astype(np.float32), data["segmentation"][..., 0].astype(np.uint8)
    void = float((depth >= VOID_DEPTH).mean())
    depth = np.minimum(depth, VOID_DEPTH)
    np.savez_compressed(folder / "render.npz", depth=depth, seg=seg, room=str(clip["room"]))
    track_record = write_tracks(folder, clip, scene, objects, data, depth, seg, frames)
    (folder / "film.done").unlink(missing_ok=True)
    manifest_path = folder / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["render"] = dict(exposure_stops=exposure, sky=str(clip["sky"]), view=LOOK, samples=args.spp, **image, resolution=args.resolution, void_pixel_share=void, void_depth_m=VOID_DEPTH,
                              seconds=time.time() - started, **track_record)
    manifest_path.write_text(json.dumps(manifest, indent=1))
    print(f"{folder.name}: {frames} frames in {clip['room']}, {void:.2%} pixels through a window set to {VOID_DEPTH} m; set-up {set_up - started:.1f} s, "
          f"render {rendered - set_up:.1f} s, writing and tracks {time.time() - rendered:.1f} s", flush=True)


for clip_folder in args.clips:
    scratch = Path(tempfile.mkdtemp())
    render(Path(clip_folder), scratch)
    shutil.rmtree(scratch)
