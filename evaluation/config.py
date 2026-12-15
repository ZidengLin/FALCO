"""Pinned assets, class order and preprocessing contract for the evaluation stack.

Every number produced by this package is only reproducible if the weights,
the resolved class order, the preprocessing and the TTA mode are recorded.
This module is the single place where those values are pinned.

Do not edit a hash to make a check pass. If a weight file is replaced, add a
new :class:`AssetSpec` (and bump ``PREPROCESSING_ID`` when preprocessing
changes) so that old reports keep pointing at the exact bytes they used.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def _env_path(name: str, default: Path) -> Path:
    value = os.environ.get(name)
    return Path(value).expanduser().resolve() if value else default


#: Directory holding ``yunet.onnx``, ``sface.onnx``, ``emotion.onnx`` and the
#: emotion ``config.json``. Override with ``FALCO_EVAL_ASSETS``.
ASSET_DIR = _env_path("FALCO_EVAL_ASSETS", REPO_ROOT / "models" / "pretrained" / "evaluation")

#: Version string written into every report. Bump it whenever the crop,
#: resize, colour handling or normalisation changes.
PREPROCESSING_ID = "yunet-largest-face-640-crop-224-rgb-bilinear-mean0.5std0.5-v1"

#: The expression model's own ``id2label`` order (see ``config.json``). The
#: probabilities returned by the model are only meaningful together with this
#: order, so it is embedded in every prediction record.
EMOTION_CLASS_ORDER = ("angry", "disgust", "fear", "happy", "neutral", "sad", "surprise")

#: ImageNet-style mean/std used by the ViT feature extractor (0.5 / 0.5).
EXPRESSION_MEAN = 0.5
EXPRESSION_STD = 0.5

TTA_MODES = ("none", "hflip")


@dataclass(frozen=True)
class AssetSpec:
    """One pinned model file."""

    role: str
    filename: str
    sha256: str
    bytes: int
    source: str
    note: str = ""

    @property
    def path(self) -> Path:
        return ASSET_DIR / self.filename

    def as_dict(self) -> dict:
        return {
            "role": self.role,
            "path": str(self.path),
            "filename": self.filename,
            "sha256": self.sha256,
            "bytes": self.bytes,
            "source": self.source,
            "note": self.note,
        }


#: Pinned evaluation weights. SHA256 values were computed from the files in
#: ``models/pretrained/evaluation`` on 2026-12-13.
ASSETS: dict[str, AssetSpec] = {
    "yunet": AssetSpec(
        role="yunet",
        filename="yunet.onnx",
        sha256="8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
        bytes=232589,
        source="https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet",
        note="YuNet 2023mar, OpenCV Zoo, MIT",
    ),
    "sface": AssetSpec(
        role="sface",
        filename="sface.onnx",
        sha256="0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79",
        bytes=38696353,
        source="https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface",
        note="SFace 2021dec, 128-d embedding, Apache-2.0",
    ),
    "emotion": AssetSpec(
        role="emotion",
        filename="emotion.onnx",
        sha256="c7215c0fed307f0bfba8241217ef873e35da1ff255687e817b1fec801aaab445",
        bytes=87337514,
        source="https://huggingface.co/onnx-community/vit-face-expression-ONNX",
        note="ViT-B/16 FER-2013, INT8 quantised",
    ),
    "emotion_config": AssetSpec(
        role="emotion_config",
        filename="emotion_config.json",
        sha256="d80a24c10fb9878917064b24b65c59a2abfc8d1c37989e4768354d1180ea35e9",
        bytes=949,
        source="https://huggingface.co/onnx-community/vit-face-expression-ONNX",
        note="defines id2label order",
    ),
    "emotion_preprocessor": AssetSpec(
        role="emotion_preprocessor",
        filename="emotion_preprocessor.json",
        sha256="ae9bb157b9629887cc74913a4e7c12c9308f374f0930e8072320e8f2e1583c5e",
        bytes=353,
        source="https://huggingface.co/onnx-community/vit-face-expression-ONNX",
        note="224x224, mean/std 0.5",
    ),
}

#: Aliases used by the legacy scripts.
LEGACY_ALIASES = {"emotion.onnx": "emotion", "config.json": "emotion_config"}


def asset_path(role: str) -> Path:
    try:
        return ASSETS[role].path
    except KeyError as exc:  # pragma: no cover - defensive
        raise KeyError(f"unknown evaluation asset {role!r}; known: {sorted(ASSETS)}") from exc


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def asset_fingerprints() -> dict:
    """Return the pinned identity of every asset, independent of disk state."""
    return {role: spec.as_dict() for role, spec in ASSETS.items()}


def resolve_expression_class_order(config_path: Path | None = None) -> tuple[str, ...]:
    """Read ``id2label`` from the emotion config and return the ordered names.

    Raises ``ValueError`` when the file disagrees with the pinned order, so a
    silently re-ordered model can never be scored under the wrong labels.
    """
    path = Path(config_path) if config_path else asset_path("emotion_config")
    payload = json.loads(path.read_text(encoding="utf-8"))
    id2label = payload.get("id2label")
    if not isinstance(id2label, dict) or not id2label:
        raise ValueError(f"{path} has no id2label map")
    try:
        order = tuple(id2label[str(i)] for i in range(len(id2label)))
    except KeyError as exc:
        raise ValueError(f"{path} id2label is not keyed by contiguous integers") from exc
    if order != EMOTION_CLASS_ORDER:
        raise ValueError(
            "expression class order mismatch: "
            f"config={order} pinned={EMOTION_CLASS_ORDER}"
        )
    return order
