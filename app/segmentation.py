import os
import sys
from contextlib import nullcontext
from pathlib import Path

import cv2
import numpy as np

from app.utils import hex_to_bgr

PROJECT_ROOT = Path(__file__).resolve().parent.parent
LOCAL_SAM2_ROOT = PROJECT_ROOT / "sam2"
LOCAL_SAM2_VENV_SITE_PACKAGES = (
    LOCAL_SAM2_ROOT
    / ".venv"
    / "lib"
    / f"python{sys.version_info.major}.{sys.version_info.minor}"
    / "site-packages"
)
DEFAULT_MODEL_SIZE = "small"
DEFAULT_QUALITY_MODE = "balanced"
DEFAULT_CUDA_PRECISION = "auto"
MODEL_SETTINGS = {
    "small": {
        "checkpoint": PROJECT_ROOT / "checkpoints" / "sam2_hiera_small.pt",
        "config": "configs/sam2/sam2_hiera_s.yaml",
    },
    "large": {
        "checkpoint": PROJECT_ROOT / "checkpoints" / "sam2_hiera_large.pt",
        "config": "configs/sam2/sam2_hiera_l.yaml",
    },
}
QUALITY_SETTINGS = {
    "fast": {
        "max_inference_size": 768,
    },
    "balanced": {
        "max_inference_size": 1024,
    },
    "quality": {
        "max_inference_size": 1536,
    },
    "max": {
        "max_inference_size": 2048,
    },
}
CUDA_PRECISION_SETTINGS = {"auto", "bf16", "fp16", "fp32"}


def configure_sam2_paths() -> None:
    """Add local SAM2 checkout and dependencies to import path."""
    for path in (LOCAL_SAM2_ROOT, LOCAL_SAM2_VENV_SITE_PACKAGES):
        if path.exists():
            path_value = str(path)
            if path_value not in sys.path:
                sys.path.insert(0, path_value)


class Sam2Segmenter:
    """SAM2 image segmenter loaded once for repeated point prompts."""

    def __init__(self, checkpoint: Path, model_config: str) -> None:
        configure_sam2_paths()

        import torch
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor

        if not checkpoint.exists():
            raise FileNotFoundError(f"SAM2 checkpoint not found: {checkpoint}")

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.torch = torch
        self.cuda_precision = resolve_cuda_precision(torch, self.device)
        configure_torch_backend(torch, self.device)
        model = build_sam2(model_config, str(checkpoint), device=self.device)
        model.eval()
        self.predictor = SAM2ImagePredictor(model)

    def segment_at_point(self, image_bgr: np.ndarray, x: float, y: float) -> np.ndarray:
        """Segment image using one positive point prompt."""
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

        point_coords = np.array([[x, y]], dtype=np.float32)
        point_labels = np.array([1], dtype=np.int32)

        with self.torch.inference_mode():
            with self.autocast_context():
                self.predictor.set_image(image_rgb)
                masks, scores, _ = self.predictor.predict(
                    point_coords=point_coords,
                    point_labels=point_labels,
                    multimask_output=True,
                )

        if masks is None or len(masks) == 0:
            raise RuntimeError("SAM2 returned no masks")

        best_index = int(np.argmax(scores))
        mask = masks[best_index].astype(np.uint8) * 255

        if not np.any(mask):
            raise RuntimeError("SAM2 returned empty mask")

        return mask

    def autocast_context(self):
        """Return CUDA autocast context for configured precision."""
        if self.device != "cuda" or self.cuda_precision == "fp32":
            return nullcontext()

        if self.cuda_precision == "bf16":
            return self.torch.autocast("cuda", dtype=self.torch.bfloat16)

        return self.torch.autocast("cuda", dtype=self.torch.float16)


_segmenter: Sam2Segmenter | None = None
_load_error: str | None = None


def resolve_model_settings() -> tuple[Path, str]:
    """Resolve SAM2 checkpoint and config from environment."""
    model_size = os.getenv("SAM2_MODEL_SIZE", DEFAULT_MODEL_SIZE)
    settings = MODEL_SETTINGS.get(model_size)

    if settings is None:
        valid_sizes = ", ".join(sorted(MODEL_SETTINGS))
        raise ValueError(f"SAM2_MODEL_SIZE must be one of: {valid_sizes}")

    checkpoint = Path(str(settings["checkpoint"]))
    model_config = str(settings["config"])

    if not checkpoint.is_absolute():
        checkpoint = PROJECT_ROOT / checkpoint

    return checkpoint, model_config


def resolve_quality_settings() -> int:
    """Resolve SAM2 inference size from quality environment."""
    quality_mode = os.getenv("SAM2_QUALITY_MODE", DEFAULT_QUALITY_MODE)
    settings = QUALITY_SETTINGS.get(quality_mode)

    if settings is None:
        valid_modes = ", ".join(sorted(QUALITY_SETTINGS))
        raise ValueError(f"SAM2_QUALITY_MODE must be one of: {valid_modes}")

    max_inference_size = int(str(settings["max_inference_size"]))

    if max_inference_size <= 0:
        raise ValueError("SAM2_MAX_INFERENCE_SIZE must be greater than zero")

    return max_inference_size


def resolve_cuda_precision(torch, device: str) -> str:
    """Resolve CUDA precision mode from environment."""
    precision = os.getenv("SAM2_CUDA_PRECISION", DEFAULT_CUDA_PRECISION)

    if precision not in CUDA_PRECISION_SETTINGS:
        valid_modes = ", ".join(sorted(CUDA_PRECISION_SETTINGS))
        raise ValueError(f"SAM2_CUDA_PRECISION must be one of: {valid_modes}")

    if device != "cuda":
        return "fp32"

    if precision != "auto":
        return precision

    if torch.cuda.is_bf16_supported():
        return "bf16"

    return "fp16"


def configure_torch_backend(torch, device: str) -> None:
    """Configure PyTorch CUDA backend for inference."""
    if device != "cuda":
        return

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True


def load_segmenter() -> None:
    """Load singleton SAM2 segmenter and store startup error."""
    global _segmenter, _load_error

    try:
        checkpoint, model_config = resolve_model_settings()
        _segmenter = Sam2Segmenter(checkpoint, model_config)
        _load_error = None
    except Exception as exc:
        _segmenter = None
        _load_error = str(exc)


def get_segmenter() -> Sam2Segmenter:
    """Return loaded SAM2 segmenter."""
    if _segmenter is None:
        message = _load_error or "SAM2 model is not loaded"
        raise RuntimeError(message)
    return _segmenter


def prepare_image(image_bgr: np.ndarray) -> tuple[np.ndarray, float]:
    """Resize image for SAM2 inference and return scale."""
    height, width = image_bgr.shape[:2]
    max_inference_size = resolve_quality_settings()
    scale = min(max_inference_size / max(height, width), 1.0)

    if scale >= 1.0:
        return image_bgr, scale

    next_width = int(width * scale)
    next_height = int(height * scale)
    resized = cv2.resize(
        image_bgr, (next_width, next_height), interpolation=cv2.INTER_AREA
    )
    return resized, scale


def validate_coordinates(image_bgr: np.ndarray, x: float, y: float) -> None:
    """Validate click coordinates against image bounds."""
    height, width = image_bgr.shape[:2]
    if x < 0 or y < 0 or x >= width or y >= height:
        raise ValueError("Coordinates are outside image bounds")


def recolor_surface(
    image_bgr: np.ndarray, mask: np.ndarray, hex_color: str
) -> np.ndarray:
    """Apply target color while preserving HSV brightness."""
    target_bgr = hex_to_bgr(hex_color)
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    target_hsv = cv2.cvtColor(np.uint8([[target_bgr]]), cv2.COLOR_BGR2HSV)[0][0].astype(
        np.float32
    )

    area = mask > 0
    hsv[area, 0] = target_hsv[0]
    hsv[area, 1] = target_hsv[1]

    return cv2.cvtColor(np.uint8(hsv), cv2.COLOR_HSV2BGR)


def recolor_at_point(
    image_bgr: np.ndarray, x: float, y: float, hex_color: str
) -> np.ndarray:
    """Segment clicked surface and recolor it."""
    validate_coordinates(image_bgr, x, y)
    prepared, scale = prepare_image(image_bgr)
    scaled_x = x * scale
    scaled_y = y * scale
    mask = get_segmenter().segment_at_point(prepared, scaled_x, scaled_y)
    result = recolor_surface(prepared, mask, hex_color)

    if scale >= 1.0:
        return result

    height, width = image_bgr.shape[:2]
    return cv2.resize(result, (width, height), interpolation=cv2.INTER_LINEAR)
