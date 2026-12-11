import argparse
import base64
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

from genpoint3d.harness.clips import MODES, load
from genpoint3d.harness.score import STATIC_M, checked, in_cameras, scale_of, to_first_camera

FLIP = np.diag([1.0, -1.0, -1.0, 1.0])


def save(out, tracks, visible, body_vertices=None, body_faces=None, vertex_body=None, body_poses=None):
    bodies = {} if body_poses is None else dict(body_vertices=body_vertices, body_faces=body_faces, vertex_body=vertex_body, body_poses=body_poses)
    np.savez(out, tracks=tracks, visible=visible, **bodies)


def jpeg(frame):
    out = io.BytesIO()
    Image.fromarray(frame).save(out, "JPEG", quality=80)
    return base64.b64encode(out.getvalue()).decode()


def mm(x):
    return np.round(np.asarray(x) * 1000).astype(int).tolist()


def flat_poses(poses):
    return np.round(np.einsum("ij,...jk->...ik", FLIP, poses).reshape(*poses.shape[:-2], 16), 5).tolist()


def bodies_of(output):
    if "body_poses" not in output:
        return []
    out = []
    for k in range(output["body_poses"].shape[1]):
        mine = np.flatnonzero(output["vertex_body"] == k)
        faces = output["body_faces"][np.isin(output["body_faces"][:, 0], mine)]
        out.append({"v": np.round(output["body_vertices"][mine], 4).tolist(), "f": np.searchsorted(mine, faces).tolist(),
                    "pose": flat_poses(output["body_poses"][:, k])})
    return out


def data(clip, truth, setting, output):
    tracks, visible = output["tracks"], output["visible"].astype(bool)
    checked(tracks, visible, truth)
    scale = scale_of(in_cameras(tracks[:truth.given], clip.world_to_cam[:truth.given]), visible, truth, setting)
    world = to_first_camera(truth.tracks, truth.world_to_cam)
    first_to_cam = clip.world_to_cam @ np.linalg.inv(clip.world_to_cam[0])
    eye = (truth.world_to_cam[0] @ np.linalg.inv(truth.world_to_cam))[:, :3, 3]
    start = clip.query_xy / np.array(clip.frames.shape[2:0:-1])
    return {"fps": clip.fps, "given": int(truth.given), "size": list(clip.frames.shape[2:0:-1]),
            "K": clip.intrinsics.tolist(), "toCam": np.round(first_to_cam.reshape(-1, 16), 6).tolist(),
            "video": [jpeg(f) for f in clip.frames], "eye": mm(eye * [1, -1, -1]),
            "pred": mm(tracks), "scale": scale, "predSeen": visible.astype(int).tolist(),
            "truth": mm(world), "truthSeen": truth.visible.astype(int).tolist(),
            "born": clip.query_t.tolist(), "hue": np.round((start[:, 0] + 0.5 * start[:, 1]) / 1.5, 3).tolist(),
            "still": (np.linalg.norm(world - np.median(world, 0), axis=-1).max(0) < STATIC_M).astype(int).tolist(),
            "bodies": bodies_of(output)}


def page(views):
    return PAGE.replace("__DATA__", json.dumps(views, separators=(",", ":")))


PAGE = """<!doctype html><meta charset=utf-8><title>4D view</title>
<style>body{margin:0;background:#111;color:#ddd;font:13px sans-serif;overflow:hidden}
#bar{padding:6px 8px;display:flex;gap:12px;align-items:center;flex-wrap:wrap;height:44px;box-sizing:border-box}
#left{position:fixed;left:0;top:44px;width:40vw}#left img,#left canvas{position:absolute;left:0;top:0;width:100%}
#three{position:fixed;left:40vw;top:44px}#note{position:fixed;left:8px;bottom:8px;color:#999}</style>
<div id=bar><select id=which></select><button id=play>play</button>
<label>frame <input id=t type=range min=0 value=0> <span id=tn></span></label>
<label><input id=truth type=checkbox checked> truth</label><label><input id=lines type=checkbox> error lines</label>
<label><input id=still type=checkbox checked> still points</label><label><input id=bodies type=checkbox checked> bodies</label>
<label><input id=follow type=checkbox> from the camera</label><label>size <input id=size type=range min=1 max=12 value=4></label></div>
<div id=left><img id=video><canvas id=over></canvas></div><div id=three></div>
<div id=note>Points: the model's output, each its own colour, dim where it says hidden. Truth: green, dim where hidden. Video: the frames given; dots are the output, rings where it says hidden. Drag to turn, right-drag to move, wheel to zoom.</div>
<script type=importmap>{"imports":{"three":"https://unpkg.com/three@0.178.0/build/three.module.js","three/addons/":"https://unpkg.com/three@0.178.0/examples/jsm/"}}</script>
<script type=module>
import * as THREE from 'three';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';
const V = __DATA__, $ = i => document.getElementById(i), TRAIL = 8;
const renderer = new THREE.WebGLRenderer({antialias: true});
renderer.setPixelRatio(Math.min(devicePixelRatio, 1.5));
$('three').appendChild(renderer.domElement);
const scene = new THREE.Scene(), camera = new THREE.PerspectiveCamera(50, 1, 0.01, 1000), controls = new OrbitControls(camera, renderer.domElement);
scene.background = new THREE.Color(0x111111);
scene.add(new THREE.HemisphereLight(0xffffff, 0x333333, 2.5));
const sun = new THREE.DirectionalLight(0xffffff, 1.5); sun.position.set(1, 3, 2); scene.add(sun);
const cloud = (size) => new THREE.Points(new THREE.BufferGeometry(), new THREE.PointsMaterial({vertexColors: true, size}));
const pred = cloud(0.02), truth = cloud(0.012);
const lines = new THREE.LineSegments(new THREE.BufferGeometry(), new THREE.LineBasicMaterial({color: 0xffffff, transparent: true, opacity: 0.3}));
const path = new THREE.Line(new THREE.BufferGeometry(), new THREE.LineBasicMaterial({color: 0x8888ff}));
const here = new THREE.Mesh(new THREE.ConeGeometry(0.04, 0.1, 4), new THREE.MeshBasicMaterial({color: 0x8888ff, wireframe: true}));
scene.add(pred, truth, lines, path, here);
[pred, truth, lines, path].forEach(o => o.frustumCulled = false);
let bodies = [], v;
V.forEach((x, i) => $('which').add(new Option(x.name, i)));
const m3 = (p, s = 1) => [p[0] * s / 1000, -p[1] * s / 1000, -p[2] * s / 1000];
const colour = (i, dim) => new THREE.Color().setHSL(v.hue[i] * 0.85, 0.85, 0.55).multiplyScalar(dim);
function setCloud(obj, pts, cols) {
  obj.geometry.dispose(); obj.geometry = new THREE.BufferGeometry();
  obj.geometry.setAttribute('position', new THREE.Float32BufferAttribute(pts.flat(), 3));
  obj.geometry.setAttribute('color', new THREE.Float32BufferAttribute(cols.flat(), 3));
}
function show() {
  const t = +$('t').value, keep = [], showStill = $('still').checked;
  $('tn').textContent = t + (t < v.given ? '' : ' (not given)');
  v.born.forEach((b, i) => { if (b <= t && (showStill || !v.still[i])) keep.push(i); });
  setCloud(pred, keep.map(i => m3(v.pred[t][i], v.scale)), keep.map(i => colour(i, v.predSeen[t][i] ? 1 : 0.35).toArray()));
  setCloud(truth, keep.map(i => m3(v.truth[t][i])), keep.map(i => v.truthSeen[t][i] ? [0.2, 1, 0.2] : [0.1, 0.4, 0.1]));
  pred.material.size = +$('size').value / 200; truth.material.size = +$('size').value / 330;
  truth.visible = $('truth').checked;
  lines.geometry.dispose(); lines.geometry = new THREE.BufferGeometry();
  lines.geometry.setAttribute('position', new THREE.Float32BufferAttribute(keep.flatMap(i => [...m3(v.pred[t][i], v.scale), ...m3(v.truth[t][i])]), 3));
  lines.visible = $('lines').checked;
  bodies.forEach((b, k) => { b.matrix.fromArray(v.bodies[k].pose[t]).transpose(); b.visible = $('bodies').checked; });
  here.position.set(...v.eye[t].map(x => x / 1000));
  if ($('follow').checked) follow(t);
  drawVideo(t, keep);
}
function follow(t) {
  const c = v.toCam[Math.min(t, v.toCam.length - 1)], R = [[c[0], c[1], c[2]], [c[4], c[5], c[6]], [c[8], c[9], c[10]]], s = [c[3], c[7], c[11]];
  const col = j => [R[0][j], R[1][j], R[2][j]], centre = [0, 1, 2].map(j => -col(j).reduce((a, x, i) => a + x * s[i], 0));
  const fwd = [R[2][0], R[2][1], R[2][2]], down = [R[1][0], R[1][1], R[1][2]], f = p => [p[0], -p[1], -p[2]];
  camera.position.set(...f(centre)); camera.up.set(...f(down.map(x => -x)));
  camera.lookAt(...f(centre.map((x, j) => x + fwd[j])));
  camera.fov = 2 * Math.atan(v.size[1] / 2 / v.K[1][1]) * 180 / Math.PI; camera.updateProjectionMatrix();
}
function project(c, K, p) {
  const x = c[0] * p[0] + c[1] * p[1] + c[2] * p[2] + c[3] * 1000, y = c[4] * p[0] + c[5] * p[1] + c[6] * p[2] + c[7] * 1000, z = c[8] * p[0] + c[9] * p[1] + c[10] * p[2] + c[11] * 1000;
  return z > 10 ? [K[0][0] * x / z + K[0][2], K[1][1] * y / z + K[1][2]] : null;
}
function drawVideo(t, keep) {
  const cv = $('over'), g = cv.getContext('2d');
  cv.width = v.size[0]; cv.height = v.size[1];
  g.clearRect(0, 0, cv.width, cv.height);
  if (t >= v.given) { $('video').style.visibility = 'hidden'; return; }
  $('video').style.visibility = 'visible'; $('video').src = 'data:image/jpeg;base64,' + v.video[t];
  for (const i of keep) {
    g.strokeStyle = g.fillStyle = colour(i, 1).getStyle();
    g.beginPath();
    for (let s = Math.max(v.born[i], t - TRAIL); s <= t; s++) {
      const a = project(v.toCam[s], v.K, v.pred[s][i]);
      if (a) s === Math.max(v.born[i], t - TRAIL) ? g.moveTo(...a) : g.lineTo(...a);
    }
    g.globalAlpha = 0.5; g.stroke(); g.globalAlpha = 1;
    const a = project(v.toCam[t], v.K, v.pred[t][i]);
    if (!a) continue;
    g.beginPath(); g.arc(a[0], a[1], 2, 0, 7);
    v.predSeen[t][i] ? g.fill() : g.stroke();
  }
}
function pick() {
  v = V[$('which').value];
  $('t').max = v.pred.length - 1; $('t').value = 0;
  bodies.forEach(b => scene.remove(b));
  bodies = v.bodies.map((b, k) => {
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.Float32BufferAttribute(b.v.flat(), 3)); geo.setIndex(b.f.flat()); geo.computeVertexNormals();
    const mesh = new THREE.Mesh(geo, new THREE.MeshStandardMaterial({color: new THREE.Color().setHSL(k * 0.13 % 1, 0.5, 0.6), transparent: true, opacity: 0.6, side: THREE.DoubleSide}));
    mesh.matrixAutoUpdate = false; scene.add(mesh); return mesh;
  });
  setCloud(path, v.eye.map(p => p.map(x => x / 1000)), v.eye.map(() => [0.5, 0.5, 1]));
  const born = Math.min(...v.born), first = v.born.map((b, i) => b == born ? m3(v.pred[born][i], v.scale) : null).filter(p => p), mid = [0, 1, 2].map(k => first.reduce((s, p) => s + p[k], 0) / Math.max(first.length, 1));
  camera.position.set(0, 0, 0); camera.up.set(0, 1, 0); controls.target.set(...mid); controls.update();
  show();
}
function size() {
  const w = innerWidth * 0.6, h = innerHeight - 44;
  renderer.setSize(w, h); camera.aspect = w / h; camera.updateProjectionMatrix();
}
let timer = null;
$('play').onclick = () => {
  if (timer) { clearInterval(timer); timer = null; $('play').textContent = 'play'; return; }
  $('play').textContent = 'pause';
  timer = setInterval(() => { $('t').value = (+$('t').value + 1) % (+$('t').max + 1); show(); }, 1000 / v.fps);
};
$('which').onchange = pick;
['t', 'truth', 'lines', 'still', 'bodies', 'size'].forEach(i => $(i).oninput = show);
$('follow').oninput = () => { controls.enabled = !$('follow').checked; if (!$('follow').checked) pick(); else show(); };
addEventListener('resize', size);
size(); pick();
renderer.setAnimationLoop(() => { if (controls.enabled) controls.update(); renderer.render(scene, camera); });
</script>"""


def main():
    p = argparse.ArgumentParser()
    p.add_argument("clip", type=Path)
    p.add_argument("output", type=Path, nargs="+")
    p.add_argument("--setting", default="true", choices=("true", "estimated"))
    p.add_argument("--mode", default="tracking", choices=MODES)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    clip, truth = load(args.clip, args.setting, args.mode)
    views = []
    for path in args.output:
        view = data(clip, truth, args.setting, np.load(path))
        view["name"] = f"{clip.name}: {path.stem}"
        views.append(view)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(page(views))
    print(f"written {args.out}")


if __name__ == "__main__":
    main()
