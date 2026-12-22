"""Step 3 data: write body examples, one file each."""

from pathlib import Path

import numpy as np


def save_examples(examples, out_folder):
    out_folder = Path(out_folder)
    out_folder.mkdir(parents=True, exist_ok=True)
    for example in examples:
        body = example.body
        view = {} if body.image is None else {"image": body.image, "image_mask": np.packbits(body.image_mask)}
        np.savez_compressed(out_folder / f"{example.name}.npz", points=body.points, feature=body.feature, empty=np.packbits(body.empty.cells),
                            empty_centre=body.empty.cube.centre, empty_side=body.empty.cube.side, asset=example.asset, size=example.size,
                            frames_seen=example.frames_seen, **view)
