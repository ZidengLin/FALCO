"""Unit tests for the identity head persistence and class mapping."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from evaluation.classifiers import IdentityClassifier


class ClassifierTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.embeddings = np.vstack(
            [rng.normal(loc=offset, scale=0.05, size=(6, 8)) for offset in (0.0, 3.0, -3.0)]
        )
        self.labels = ["alice"] * 6 + ["bob"] * 6 + ["carol"] * 6
        self.feature = {"name": "stub", "sha256": "deadbeef", "preprocessing": "test"}

    def _classifier(self) -> IdentityClassifier:
        return IdentityClassifier.fit(self.embeddings, self.labels, self.feature, {"seed": 1})

    def test_class_order_and_mapping(self):
        classifier = self._classifier()
        self.assertEqual(classifier.class_order, ("alice", "bob", "carol"))
        self.assertEqual(classifier.mapping()["bob"], 1)
        self.assertEqual(classifier.n_features, 8)

    def test_save_and_load_roundtrip(self):
        classifier = self._classifier()
        with tempfile.TemporaryDirectory() as directory:
            payload = classifier.save(Path(directory))
            self.assertIn("class_order", payload)
            loaded = IdentityClassifier.load(Path(directory))
            self.assertEqual(loaded.class_order, classifier.class_order)
            self.assertEqual(loaded.n_features, classifier.n_features)
            predictions = classifier.predict(self.embeddings[:3])
            self.assertEqual(loaded.predict(self.embeddings[:3]), predictions)

    def test_wrong_feature_dimension_raises(self):
        classifier = self._classifier()
        with self.assertRaises(ValueError):
            classifier.predict(np.zeros((2, 4)))

    def test_mismatched_classes_json_raises(self):
        import json

        classifier = self._classifier()
        with tempfile.TemporaryDirectory() as directory:
            classifier.save(Path(directory))
            payload = json.loads((Path(directory) / "classes.json").read_text())
            payload["class_order"] = list(reversed(payload["class_order"]))
            (Path(directory) / "classes.json").write_text(json.dumps(payload))
            with self.assertRaises(ValueError):
                IdentityClassifier.load(Path(directory))


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
