import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import open3d
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

SIDE, LENS, FAR = 128, 420., 4.


def lathe():
    make = open3d.t.geometry.TriangleMesh
    box = lambda x, y, z: make.create_box(x, y, z).translate([-x / 2, -y / 2, -z / 2])
    turn = lambda m, a: m.clone().rotate(open3d.core.Tensor(open3d.geometry.get_rotation_matrix_from_xyz(np.radians(a))), [0, 0, 0])
    tall = turn(make.create_cylinder(.08, 1., 60, 40), [90, 0, 0])
    return {"ball": make.create_sphere(.45, 60), "thin box, straight on": box(.7, .7, .15), "deep box, straight on": box(.7, .7, .7),
            "box, turned": turn(box(.7, .5, .5), [25, 35, 0]), "pole": tall, "pole, leaning away": turn(tall, [35, 0, 0])}


def cast(mesh):
    scene = open3d.t.geometry.RaycastingScene()
    scene.add_triangles(mesh.translate([0, 0, FAR]))
    across = (np.arange(SIDE) + .5 - SIDE / 2) / LENS
    rays = np.stack([*np.meshgrid(across, across), np.ones((SIDE, SIDE))], -1).reshape(-1, 3)
    hits = scene.list_intersections(np.float32(np.concatenate([rays * 0, rays], 1)))
    ends, far, ids = hits["ray_splits"].numpy(), hits["t_hit"].numpy(), hits["primitive_ids"].numpy()
    corners, faces = mesh.vertex.positions.numpy(), mesh.triangle.indices.numpy()
    flat = np.cross(*[corners[faces[:, k]] - corners[faces[:, 0]] for k in (1, 2)])
    z, n = np.full((2, SIDE * SIDE), np.nan), np.full((2, SIDE * SIDE, 3), np.nan)
    for r in np.flatnonzero(ends[1:] - ends[:-1] > 1):
        some = np.arange(ends[r], ends[r + 1])
        for k, pick in enumerate((some[far[some].argmin()], some[far[some].argmax()])):
            z[k, r], n[k, r] = far[pick], flat[ids[pick]]
    return z.reshape(2, SIDE, SIDE), n.reshape(2, SIDE, SIDE, 3), rays.reshape(SIDE, SIDE, 3)


def rebuild(z, n, rays, noise, thick, rng):
    mask = np.isfinite(z[0])
    n = n / np.linalg.norm(n, axis=-1, keepdims=True)
    if noise:
        soft = lambda a: np.stack([np.real(np.fft.ifft2(np.fft.fft2(a[..., k]) * near)) for k in range(3)], -1)
        f = np.fft.fftfreq(SIDE)
        near = np.exp(-(f[:, None] ** 2 + f ** 2) * 2 * (np.pi * 6) ** 2)
        for k in (0, 1):
            wave = soft(rng.normal(size=(SIDE, SIDE, 3)))
            n[k] = n[k] + wave / wave.std() * np.tan(np.radians(noise)) / np.sqrt(2)
    slope = -n[..., :2] / np.where(abs((n * rays).sum(-1)) < .03, .03 * np.sign((n * rays).sum(-1) + 1e-9), (n * rays).sum(-1))[..., None] / LENS
    index = np.full((2, SIDE, SIDE), -1)
    index[:, mask] = np.arange(2 * mask.sum()).reshape(2, -1)
    rows, cols, vals, right, strength = [], [], [], [], []

    def says(a, b, value, w):
        first = len(right) and sum(map(len, right))
        rows.extend([first + np.arange(len(a))] * 2), cols.extend([a, b]), vals.extend([-np.ones(len(a)) * w, np.ones(len(a)) * w]), right.append(value * w)

    for k in (0, 1):
        for axis in (0, 1):
            cut = lambda a, s: np.take(a, range(s, SIDE - 1 + s), axis)
            ok = cut(mask, 0) & cut(mask, 1)
            says(cut(index[k], 0)[ok], cut(index[k], 1)[ok], ((cut(slope[k][..., 1 - axis], 0) + cut(slope[k][..., 1 - axis], 1)) / 2)[ok], 1.)
    if thick:
        says(index[0][mask], index[1][mask], np.log(z[1] / z[0])[mask], .3)
    else:
        pad = np.pad(mask, 1)
        rim = mask & ~(pad[:-2, 1:-1] & pad[2:, 1:-1] & pad[1:-1, :-2] & pad[1:-1, 2:])
        says(index[0][rim], index[1][rim], np.zeros(rim.sum()), 1.)
    many = 2 * mask.sum()
    A = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), (sum(map(len, right)), many)).tocsr()
    x = spsolve((A.T @ A + 1e-9 * coo_matrix((np.ones(many), (range(many),) * 2))).tocsc(), A.T @ np.concatenate(right))
    out = np.full(z.shape, np.nan)
    out[:, mask] = x.reshape(2, -1)
    out += np.nanmedian(np.log(z) - out)
    return np.exp(out)


def overlap(a, t):
    both = np.clip(np.minimum(a[1], t[1]) - np.maximum(a[0], t[0]), 0, None)
    return np.nansum(both) / np.nansum(np.maximum(a[1], t[1]) - np.minimum(a[0], t[0]))


if __name__ == "__main__":
    shapes, rng = lathe(), np.random.default_rng(0)
    ways = [("true shape", None, None), ("true normals\nonly", 0, False), ("true normals\n+ thickness", 0, True), ("normals 10° off\nonly", 10, False), ("normals 10° off\n+ thickness", 10, True)]
    fig = plt.figure(figsize=(12, 13))
    for r, (name, mesh) in enumerate(shapes.items()):
        z, n, rays = cast(mesh)
        for c, (title, noise, thick) in enumerate(ways):
            a = z if noise is None else rebuild(z, n, rays, noise, thick, rng)
            ax = fig.add_subplot(len(shapes), len(ways), r * len(ways) + c + 1, projection="3d")
            for k, colour in ((0, "#3b82c4"), (1, "#e08a3c")):
                p = rays * a[k][..., None]
                ax.plot_surface(p[..., 0], p[..., 2], -p[..., 1], color=colour, rstride=2, cstride=2, linewidth=0, shade=True)
            ax.set(xlim=(-.55, .55), ylim=(FAR - .55, FAR + .55), zlim=(-.55, .55)), ax.view_init(18, -35), ax.set_axis_off(), ax.set_box_aspect((1, 1, 1), zoom=1.5)
            if noise is not None:
                print(name, title.replace("\n", " "), round(overlap(a, z), 3), flush=True)
                ax.text2D(.5, .0, f"{overlap(a, z):.0%} overlap", transform=ax.transAxes, ha="center", fontsize=10)
            else:
                ax.text2D(.5, .0, name, transform=ax.transAxes, ha="center", fontsize=10, weight="bold")
            if r == 0:
                ax.set_title(title, fontsize=11)
    fig.tight_layout()
    fig.savefig("rebuild.png", dpi=110)
