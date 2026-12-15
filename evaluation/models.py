"""Model wrappers: SFace identity embeddings and the ViT expression classifier.

Both wrappers are lazy about nothing except ONNX Runtime: they load once and
are then reused. Each exposes a :meth:`fingerprint` that records weight hashes,
class order and preprocessing version so a score can always be traced back to
the exact models that produced it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from .config import (
    ASSETS,
    PREPROCESSING_ID,
    TTA_MODES,
    asset_path,
    resolve_expression_class_order,
)
from .images import FaceLocation, ImageDecodeError, Preprocessor, decode_image
from .provenance import portable_path


@dataclass
class Embedding:
    """Result of embedding one image (``vector`` is None when no face)."""

    vector: np.ndarray | None
    location: FaceLocation
    error: str | None = None

    @property
    def detected(self) -> bool:
        return self.vector is not None

    def as_dict(self) -> dict:
        return {
            "face_detected": bool(self.detected),
            "bbox_xywh": list(self.location.bbox) if self.location.bbox else None,
            "image_size": [self.location.image_width, self.location.image_height],
            "embedding_dim": int(self.vector.size) if self.vector is not None else None,
            "error": self.error,
        }


@dataclass
class ExpressionResult:
    """Result of one expression prediction, always with its class order."""

    label: str
    index: int
    probabilities: tuple[float, ...]
    class_order: tuple[str, ...]
    tta: str = "none"
    face_detected: bool = True

    def as_dict(self, include_probabilities: bool = True) -> dict:
        payload = {
            "expression": self.label,
            "expression_index": int(self.index),
            "class_order": list(self.class_order),
            "tta": self.tta,
            "face_detected": bool(self.face_detected),
        }
        if include_probabilities:
            payload["expression_probabilities"] = [float(v) for v in self.probabilities]
        return payload


class IdentityEmbedder:
    """YuNet detection + SFace alignment + L2-normalised 128-d embedding."""

    def __init__(self, yunet_path: Path | None = None, sface_path: Path | None = None, threads: int = 2):
        self.yunet_path = Path(yunet_path) if yunet_path else asset_path("yunet")
        self.sface_path = Path(sface_path) if sface_path else asset_path("sface")
        cv2.setNumThreads(int(threads))
        self.preprocessor = Preprocessor(self.yunet_path)
        self.aligner = cv2.FaceRecognizerSF.create(str(self.sface_path), "")

    # -- metadata ---------------------------------------------------------- #
    @property
    def embedding_dim(self) -> int:
        return 128

    def fingerprint(self) -> dict:
        return {
            "name": "opencv_sface_2021dec",
            "embedding": "L2-normalised 128-d",
            "input": "112x112 aligned BGR (SFace.alignCrop)",
            "preprocessing": PREPROCESSING_ID,
            "weights": {
                "sface": portable_path(self.sface_path),
                "sface_sha256": ASSETS["sface"].sha256,
                "yunet": portable_path(self.yunet_path),
                "yunet_sha256": ASSETS["yunet"].sha256,
            },
        }

    # -- inference --------------------------------------------------------- #
    def embed_image(self, image: np.ndarray, location: FaceLocation | None = None) -> Embedding:
        location = location or self.preprocessor.locate(image)
        if not location.detected:
            return Embedding(None, location)
        aligned = self.preprocessor.aligned_112(image, location, self.aligner)
        if aligned is None:  # pragma: no cover - defensive
            return Embedding(None, location, error="alignment failed")
        vector = self.aligner.feature(aligned).reshape(-1).astype(np.float64)
        norm = float(np.linalg.norm(vector))
        if norm == 0.0:
            return Embedding(None, location, error="zero embedding")
        return Embedding(vector / norm, location)

    def embed_path(self, path: Path) -> Embedding:
        try:
            image = decode_image(path)
        except ImageDecodeError as exc:
            return Embedding(None, FaceLocation(False, None, 1.0, 0, 0), error=str(exc))
        except Exception as exc:  # pragma: no cover - defensive
            return Embedding(None, FaceLocation(False, None, 1.0, 0, 0), error=f"{type(exc).__name__}: {exc}")
        try:
            return self.embed_image(image)
        except Exception as exc:  # pragma: no cover - defensive
            return Embedding(None, FaceLocation(False, None, 1.0, 0, 0), error=f"{type(exc).__name__}: {exc}")


class ExpressionClassifier:
    """INT8 ViT-B/16 FER-2013 classifier over 7 ordered classes."""

    def __init__(self, onnx_path: Path | None = None, config_path: Path | None = None, threads: int = 8):
        self.onnx_path = Path(onnx_path) if onnx_path else asset_path("emotion")
        self.config_path = Path(config_path) if config_path else asset_path("emotion_config")
        self.class_order = resolve_expression_class_order(self.config_path)
        options = ort.SessionOptions()
        options.intra_op_num_threads = int(threads)
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(self.onnx_path), sess_options=options, providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        output_shape = self.session.get_outputs()[0].shape
        if isinstance(output_shape, (list, tuple)) and len(output_shape) == 2 and isinstance(output_shape[1], int):
            if output_shape[1] != len(self.class_order):
                raise ValueError(
                    f"expression model outputs {output_shape[1]} logits but config lists {len(self.class_order)} classes"
                )

    @property
    def num_classes(self) -> int:
        return len(self.class_order)

    def fingerprint(self) -> dict:
        return {
            "name": "vit-face-expression (trpakov/vit-face-expression)",
            "weights": {"onnx": portable_path(self.onnx_path), "sha256": ASSETS["emotion"].sha256},
            "config": {"path": portable_path(self.config_path), "sha256": ASSETS["emotion_config"].sha256},
            "class_order": list(self.class_order),
            "input": "224x224 RGB, mean=std=0.5, bilinear",
            "preprocessing": PREPROCESSING_ID,
        }

    # -- inference --------------------------------------------------------- #
    def logits(self, batch: np.ndarray) -> np.ndarray:
        batch = np.asarray(batch, dtype=np.float32)
        if batch.ndim == 3:
            batch = batch[None]
        if batch.ndim != 4 or batch.shape[1:] != (3, 224, 224):
            raise ValueError(f"unexpected expression input shape {batch.shape}")
        return np.asarray(self.session.run(None, {self.input_name: batch})[0], dtype=np.float64)

    @staticmethod
    def softmax(logits: np.ndarray) -> np.ndarray:
        shifted = logits - logits.max(axis=-1, keepdims=True)
        exponent = np.exp(shifted)
        return exponent / exponent.sum(axis=-1, keepdims=True)

    def predict_batch(self, tensors: list[np.ndarray], tta: str = "none") -> list[ExpressionResult]:
        """Predict a list of already-preprocessed tensors (CHW [1,3,224,224]).

        Each image is run through ONNX Runtime **on its own**, even when a list
        is passed. The quantised ViT contains 50 ``DynamicQuantizeLinear``
        nodes, whose activation scales are computed from the min/max of the
        current batch: batching several images together changes each image's
        prediction. Single-image inference makes a prediction a pure function
        of the image, so per-image tables and summaries cannot disagree just
        because of batch composition.

        The ``tensors`` list is kept as the API so callers can still stream
        images; it is simply executed one at a time.
        """
        if tta not in TTA_MODES:
            raise ValueError(f"unknown TTA mode {tta!r}; choose from {TTA_MODES}")
        results: list[ExpressionResult] = []
        for tensor in tensors:
            probabilities = self.softmax(self.logits(tensor))[0]
            if tta == "hflip":
                flipped = np.ascontiguousarray(tensor[:, :, :, ::-1])
                probabilities = (probabilities + self.softmax(self.logits(flipped))[0]) / 2.0
            index = int(np.argmax(probabilities))
            results.append(
                ExpressionResult(
                    label=self.class_order[index],
                    index=index,
                    probabilities=tuple(float(v) for v in probabilities),
                    class_order=self.class_order,
                    tta=tta,
                )
            )
        return results


@dataclass
class ExpressionModelCard:
    """Small helper for reports."""

    fingerprint: dict
    class_order: tuple[str, ...] = field(default_factory=tuple)

    @classmethod
    def from_classifier(cls, classifier: ExpressionClassifier) -> "ExpressionModelCard":
        return cls(fingerprint=classifier.fingerprint(), class_order=classifier.class_order)
