import numpy as np
from PIL import Image


def thumbnail(image: Image.Image) -> np.ndarray:
    g = np.asarray(image.convert("L").resize((32, 32), Image.BILINEAR), np.float32).ravel()
    return (g - g.mean()) / (g.std() + 1e-6)
