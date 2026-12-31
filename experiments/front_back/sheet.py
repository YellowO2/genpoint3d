import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT, OUT, SIDE = Path.home() / "scratch/cache/front_back", Path.home() / "outputs/front_back", 384
WAYS = [("usual_0", "usual marking"), ("apart_normals_0", "yours\n(shape apart + normals)"), ("long_doubt_0", "yours + doubt,\ntrained 3x longer")]
load = lambda name: np.load(ROOT / f"{name}.npy", mmap_mode="r")
photo, told, front, back = map(load, ("photo", "told", "front", "back"))
meta = np.load(ROOT / "info.npz", allow_pickle=True)
said = [np.load(OUT / f"{w}.npz", allow_pickle=True) for w, _ in WAYS]
rows = sorted(int(k[5:]) for k in said[0].files if k.startswith("said_"))
things = [i for i in meta["info"] if i[0] in rows and i[3] != "taught" and (told[i[0]] == i[1]).sum() > 3500]
picks = [things[k] for k in np.random.default_rng(int(sys.argv[1])).choice(len(things), 8, replace=False)]
fig = plt.figure(figsize=(13.5, 21))
for r, (row, label, name, _, size, far) in enumerate(picks):
    mask, f = told[row] == label, meta["lens"][row]
    ys, xs = np.nonzero(mask)
    y, x, half = (ys.min() + ys.max()) // 2, (xs.min() + xs.max()) // 2, int(max(np.ptp(ys), np.ptp(xs)) * .6) + 4
    ax = fig.add_subplot(len(picks), 5, r * 5 + 1)
    ax.imshow(np.pad(photo[row], ((half, half), (half, half), (0, 0)))[y:y + 2 * half, x:x + 2 * half]), ax.axis("off")
    across = (np.arange(SIDE) + .5 - SIDE / 2) / f
    rays = np.stack([*np.meshgrid(across, across), np.ones((SIDE, SIDE))], -1)
    true = np.where(mask, np.stack([front[row], back[row]]), np.nan)
    centre = None
    for c, (z, title) in enumerate([(true, "true shape")] + [(s[f"said_{row}"], t) for s, (_, t) in zip(said, WAYS)]):
        z = np.where(mask, z if c == 0 else np.exp(z), np.nan)
        z = z * np.exp(np.nanmedian(np.log(true) - np.log(z)))
        cut = (slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1))
        ax = fig.add_subplot(len(picks), 5, r * 5 + 2 + c, projection="3d")
        for k, colour in ((0, "#3b82c4"), (1, "#e08a3c")):
            p = (rays * z[k][..., None])[cut]
            if centre is None:
                centre = np.nanmean(p.reshape(-1, 3), 0) + [0, 0, size * .15]
            step = max(1, min(p.shape[:2]) // 45)
            ax.plot_surface(p[..., 0], p[..., 2], -p[..., 1], color=colour, rstride=step, cstride=step, linewidth=0, shade=True)
        w = size * .55
        ax.set(xlim=(centre[0] - w, centre[0] + w), ylim=(centre[2] - w, centre[2] + w), zlim=(-centre[1] - w, -centre[1] + w))
        ax.view_init(20, -30), ax.set_axis_off(), ax.set_box_aspect((1, 1, 1), zoom=1.45)
        if c:
            both = np.clip(np.minimum(z[1], true[1]) - np.maximum(z[0], true[0]), 0, None)
            ax.text2D(.5, 0, f"{np.nansum(both) / np.nansum(np.maximum(z[1], true[1]) - np.minimum(z[0], true[0])):.0%} overlap", transform=ax.transAxes, ha="center")
        if r == 0:
            ax.set_title(title)
fig.tight_layout()
fig.savefig(f"sheet_{sys.argv[1]}.png", dpi=90)
