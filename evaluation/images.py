"""Image decoding and the shared face-preprocessing contract.

The preprocessing intentionally reproduces ``scripts/evaluation_models.py``
bit for bit so that migrating the legacy evaluation cannot change a single
score:

1. decode with ``cv2.imdecode(np.fromfile(path))`` (unicode-safe on Windows),
2. shrink so the longest side is at most 640 px,
3. run YuNet, keep the largest detected face,
4. map the box back to the original resolution (``/ scale``),
5. align a 112x112 crop with the SFace aligner for the identity embedding,
6. crop the raw box, convert BGR -> RGB, resize to 224x224 with bilinear,
   scale to [0, 1] and normalise with mean = std = 0.5.

If no face is found the expression crop falls back to the full image and the
caller records ``face_detected = False``; a detection failure is never turned
into a privacy success.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .config import EXPRESSION_MEAN, EXPRESSION_STD

EXPRESSION_SIZE = (224, 224)
DEFAULT_MAX_SIDE = 640


class ImageDecodeError(ValueError):
    """Raised when an image file cannot be decoded."""


@dataclass(frozen=True)
class FaceLocation:
    """Result of face detection in original-image coordinates.

    ``raw`` keeps the 15 values returned by YuNet (box + 5 landmarks) after the
    scale correction, because ``SFace.alignCrop`` needs the landmarks.
    """

    detected: bool
    bbox: tuple[float, float, float, float] | None
    scale: float
    image_width: int
    image_height: int
    raw: np.ndarray | None = None

    def as_dict(self) -> dict:
        return {
            "face_detected": self.detected,
            "bbox_xywh": list(self.bbox) if self.bbox else None,
            "detection_scale": self.scale,
            "image_size": [self.image_width, self.image_height],
        }


def decode_image(path: Path) -> np.ndarray:
    """Decode a BGR image from a possibly non-ASCII Windows path."""
    path = Path(path)
    if not path.is_file():
        raise ImageDecodeError(f"file not found: {path}")
    buffer = np.fromfile(str(path), dtype=np.uint8)
    if buffer.size == 0:
        raise ImageDecodeError(f"empty file: {path}")
    image = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    if image is None:
        raise ImageDecodeError(f"cannot decode image: {path}")
    return image


def image_from_bytes(payload: bytes) -> np.ndarray:
    image = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ImageDecodeError("cannot decode image bytes")
    return image


def _to_pil_rgb(crop_bgr: np.ndarray) -> Image.Image:
    return Image.fromarray(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB))


def _normalise(image_rgb: np.ndarray, size=EXPRESSION_SIZE, flip: bool = False) -> np.ndarray:
    """RGB uint8 -> float32 CHW in [-1, 1] with the shared resize rule."""
    pil = Image.fromarray(image_rgb).resize(size, Image.Resampling.BILINEAR)
    array = np.asarray(pil, dtype=np.float32) / 255.0
    array = (array - EXPRESSION_MEAN) / EXPRESSION_STD
    tensor = array.transpose(2, 0, 1)[None]
    if flip:
        tensor = tensor[:, :, :, ::-1]
    return np.ascontiguousarray(tensor)


class Preprocessor:
    """YuNet detector plus the deterministic crop rules described above."""

    def __init__(
        self,
        yunet_path: Path,
        max_side: int = DEFAULT_MAX_SIDE,
        score_threshold: float = 0.7,
        nms_threshold: float = 0.3,
        top_k: int = 5000,
    ):
        self.yunet_path = str(yunet_path)
        self.max_side = int(max_side)
        self.detector = cv2.FaceDetectorYN.create(
            self.yunet_path,
            "",
            (320, 320),
            score_threshold,
            nms_threshold,
            top_k,
        )
        # cv2's detector keeps state: setInputSize is called per image. The
        # evaluator is single-threaded on purpose so this state is safe.

    def locate(self, image: np.ndarray) -> FaceLocation:
        height, width = image.shape[:2]
        scale = min(1.0, float(self.max_side) / max(height, width))
        small = cv2.resize(image, (int(width * scale), int(height * scale)))
        self.detector.setInputSize((small.shape[1], small.shape[0]))
        _, faces = self.detector.detect(small)
        if faces is None or len(faces) == 0:
            return FaceLocation(False, None, scale, width, height)
        face = max(faces, key=lambda item: item[2] * item[3]).copy()
        face[:14] /= scale
        return FaceLocation(
            True,
            tuple(float(v) for v in face[:4]),
            scale,
            width,
            height,
            raw=face.astype(np.float32, copy=True),
        )

    def aligned_112(self, image: np.ndarray, location: FaceLocation, aligner) -> np.ndarray | None:
        """112x112 aligned crop for SFace (``aligner`` is a FaceRecognizerSF)."""
        if not location.detected or location.raw is None:
            return None
        return aligner.alignCrop(image, location.raw)

    def crop_bgr(self, image: np.ndarray, location: FaceLocation) -> np.ndarray:
        if not location.detected or location.bbox is None:
            return image
        height, width = image.shape[:2]
        x, y, box_w, box_h = location.bbox
        x0 = max(0, int(x))
        y0 = max(0, int(y))
        x1 = min(width, int(x + box_w))
        y1 = min(height, int(y + box_h))
        if x1 <= x0 or y1 <= y0:
            return image
        return image[y0:y1, x0:x1]

    def expression_tensor(self, image: np.ndarray, location: FaceLocation, tta: str = "none") -> np.ndarray:
        crop = self.crop_bgr(image, location)
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        return _normalise(rgb, flip=(tta == "hflip"))

    def expression_tensor_whole(self, image: np.ndarray, tta: str = "none") -> np.ndarray:
        """Expression input for an already-cropped image (e.g. FER-2013).

        No detection is performed; the whole image is resized, which is what
        the legacy FER evaluation did.
        """
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        return _normalise(rgb, flip=(tta == "hflip"))


def load_expression_image(path: Path) -> np.ndarray:
    """Load a FER-style image as BGR without running face detection."""
    image = Image.open(path)
    if image.mode != "RGB":
        image = image.convert("RGB")
    return cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
