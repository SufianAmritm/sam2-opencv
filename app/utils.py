import io
import re

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError

MAX_FILE_SIZE = 10 * 1024 * 1024
HEX_COLOR_PATTERN = re.compile(r"^#[0-9a-fA-F]{6}$")


def decode_image(contents: bytes, content_type: str | None) -> np.ndarray:
    """Decode uploaded JPEG or PNG bytes into BGR image."""
    if len(contents) > MAX_FILE_SIZE:
        raise ValueError("Image exceeds 10 MB limit")

    if content_type not in {"image/jpeg", "image/png"}:
        raise ValueError("Only JPEG and PNG images are supported")

    try:
        image = Image.open(io.BytesIO(contents))
        image.verify()
        image = Image.open(io.BytesIO(contents)).convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError("Invalid image file") from exc

    rgb = np.array(image)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def encode_jpeg(image_bgr: np.ndarray) -> bytes:
    """Encode BGR image into JPEG bytes."""
    ok, encoded = cv2.imencode(".jpg", image_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    if not ok:
        raise ValueError("Failed to encode JPEG")
    return encoded.tobytes()


def hex_to_bgr(hex_color: str) -> tuple[int, int, int]:
    """Convert hex color into OpenCV BGR tuple."""
    if not HEX_COLOR_PATTERN.match(hex_color):
        raise ValueError("Color must be a hex value like #A8D8EA")

    red = int(hex_color[1:3], 16)
    green = int(hex_color[3:5], 16)
    blue = int(hex_color[5:7], 16)
    return blue, green, red
