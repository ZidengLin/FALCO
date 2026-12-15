"""Closed-set identity head: SFace embeddings + a locally trained linear SVM.

The head is *not* a face-recognition model by itself. It is a classifier trained
on a fixed, labelled subset and it only means something together with:

* the feature extractor and its weight hash,
* the exact ordered class list (``classes.json`` -> ``class_order``),
* the feature dimensionality and normalisation,
* the training manifest and split seed.

Those are persisted next to the estimator so that a report cannot silently pair
this head with a different class order or backbone. Loading validates the
mapping; a mismatch raises instead of guessing.
"""

from __future__ import annotations

import json
import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.svm import LinearSVC

from .config import PREPROCESSING_ID, sha256_file


@dataclass
class TrainingReport:
    n_samples: int
    n_classes: int
    n_features: int
    per_class_counts: dict

    def as_dict(self) -> dict:
        return {
            "n_samples": self.n_samples,
            "n_classes": self.n_classes,
            "n_features": self.n_features,
            "per_class_counts": self.per_class_counts,
        }


class IdentityClassifier:
    """A linear head with an explicit ``class_order`` mapping."""

    def __init__(
        self,
        estimator: LinearSVC,
        class_order: tuple[str, ...],
        feature_fingerprint: dict,
        training: dict | None = None,
        hypothesis: str = "closed-set classification over the trained identities",
    ):
        self.estimator = estimator
        self.class_order = tuple(class_order)
        self.feature_fingerprint = dict(feature_fingerprint)
        self.training = dict(training or {})
        self.hypothesis = hypothesis

    # -- construction ------------------------------------------------------ #
    @classmethod
    def fit(
        cls,
        embeddings: np.ndarray,
        labels: list[str],
        feature_fingerprint: dict,
        training: dict | None = None,
        C: float = 1.0,
        seed: int = 2026,
    ) -> "IdentityClassifier":
        embeddings = np.asarray(embeddings, dtype=np.float64)
        if embeddings.ndim != 2:
            raise ValueError("embeddings must be [n, d]")
        labels = [str(label) for label in labels]
        if len(labels) != len(embeddings):
            raise ValueError("labels and embeddings length mismatch")
        if len(set(labels)) < 2:
            raise ValueError("need at least two identities to train a classifier")
        estimator = LinearSVC(C=float(C), random_state=int(seed), max_iter=20000)
        estimator.fit(embeddings, labels)
        class_order = tuple(str(label) for label in estimator.classes_)
        return cls(
            estimator=estimator,
            class_order=class_order,
            feature_fingerprint=feature_fingerprint,
            training={
                **(training or {}),
                "head": {"type": "LinearSVC", "C": float(C), "random_state": int(seed)},
            },
        )

    # -- properties -------------------------------------------------------- #
    @property
    def n_features(self) -> int:
        return int(self.estimator.coef_.shape[1])

    @property
    def n_classes(self) -> int:
        return len(self.class_order)

    def mapping(self) -> dict:
        return {label: index for index, label in enumerate(self.class_order)}

    # -- inference --------------------------------------------------------- #
    def predict(self, embeddings: np.ndarray) -> list[str]:
        embeddings = np.asarray(embeddings, dtype=np.float64)
        if embeddings.ndim == 1:
            embeddings = embeddings[None]
        if embeddings.shape[1] != self.n_features:
            raise ValueError(
                f"feature dimension mismatch: classifier expects {self.n_features}, got {embeddings.shape[1]}"
            )
        return [str(label) for label in self.estimator.predict(embeddings)]

    def decision_scores(self, embeddings: np.ndarray) -> np.ndarray:
        """Per-class decision values (higher = more likely), in ``class_order``."""
        embeddings = np.asarray(embeddings, dtype=np.float64)
        if embeddings.ndim == 1:
            embeddings = embeddings[None]
        if len(self.class_order) == 2:
            scores = self.estimator.decision_function(embeddings)
            return np.stack([-scores, scores], axis=1)
        return np.asarray(self.estimator.decision_function(embeddings), dtype=np.float64)

    # -- persistence ------------------------------------------------------- #
    def save(self, directory: Path) -> dict:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / "classifier.pkl").open("wb") as handle:
            pickle.dump(self.estimator, handle)
        payload = {
            "schema_version": 1,
            "class_order": list(self.class_order),
            "label_to_index": self.mapping(),
            "n_classes": self.n_classes,
            "n_features": self.n_features,
            "feature": self.feature_fingerprint,
            "preprocessing": PREPROCESSING_ID,
            "head": self.training.get("head", {"type": "LinearSVC"}),
            "training": self.training,
            "hypothesis": self.hypothesis,
            "warning": (
                "Closed-set classifier over the trained identity list. It is not a general "
                "face-recognition model and must not be used to claim open-set identification."
            ),
        }
        (directory / "classes.json").write_text(
            json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        payload["classes_json_sha256"] = sha256_file(directory / "classes.json")
        return payload

    @classmethod
    def load(cls, directory: Path) -> "IdentityClassifier":
        directory = Path(directory)
        payload = json.loads((directory / "classes.json").read_text(encoding="utf-8"))
        with (directory / "classifier.pkl").open("rb") as handle:
            estimator = pickle.load(handle)
        class_order = tuple(str(label) for label in payload["class_order"])
        if class_order != tuple(str(label) for label in estimator.classes_):
            raise ValueError("classes.json class_order disagrees with the pickled estimator")
        expected = int(payload["n_features"])
        head = cls(
            estimator=estimator,
            class_order=class_order,
            feature_fingerprint=payload.get("feature", {}),
            training=payload.get("training", {}),
            hypothesis=payload.get("hypothesis", ""),
        )
        if head.n_features != expected:
            raise ValueError(f"n_features mismatch: {head.n_features} != {expected}")
        return head

    def card(self) -> dict:
        return {
            "class_order": list(self.class_order),
            "label_to_index": self.mapping(),
            "n_classes": self.n_classes,
            "n_features": self.n_features,
            "head": self.training.get("head", {"type": "LinearSVC"}),
            "training": self.training,
            "feature": self.feature_fingerprint,
            "preprocessing": PREPROCESSING_ID,
            "hypothesis": self.hypothesis,
        }
