"""Step 3 data: read one body example written by make."""

from pathlib import Path

import numpy as np

from genpoint3d.external.fixer.Body import Body
from genpoint3d.external.fixer.Cube import Cube
from genpoint3d.external.fixer.EmptyCells import RESOLUTION, EmptyCells
from genpoint3d.external.fixer.make.BodyExample import BodyExample


def load_example(file):
    saved = np.load(file)
    cells = np.unpackbits(saved["empty"])[: RESOLUTION ** 3].astype(bool).reshape((RESOLUTION,) * 3)
    image, image_mask = None, None
    if "image" in saved:
        image = saved["image"]
        image_mask = np.unpackbits(saved["image_mask"])[: image.shape[0] * image.shape[1]].astype(bool).reshape(image.shape[:2])
    body = Body(saved["points"], saved["feature"], EmptyCells(cells, Cube(saved["empty_centre"], float(saved["empty_side"]))), image, image_mask)
    return BodyExample(Path(file).stem, body, str(saved["asset"]), float(saved["size"]), int(saved["frames_seen"]))
