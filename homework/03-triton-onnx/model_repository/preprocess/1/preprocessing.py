import base64
import io

import numpy as np
from PIL import Image


def preprocess(encoded: str | bytes) -> np.ndarray:
    """Decode base64 JPEG and apply the model's evaluation transform."""
    with Image.open(io.BytesIO(base64.b64decode(encoded, validate=True))) as image:
        image = image.convert("RGB")
        width, height = image.size
        if width <= height:
            size = (256, int(256 * height / width))
        else:
            size = (int(256 * width / height), 256)
        image = image.resize(size, Image.Resampling.BICUBIC)
        left = round((image.width - 224) / 2)
        top = round((image.height - 224) / 2)
        image = image.crop((left, top, left + 224, top + 224))
        pixels = np.asarray(image, dtype=np.float32).transpose(2, 0, 1) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]
    return np.ascontiguousarray((pixels - mean) / std)
