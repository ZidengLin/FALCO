"""Tests for preprocessing contract and the joint aggregation rules."""

from __future__ import annotations

import unittest

import numpy as np

from evaluation.images import _normalise
from evaluation.joint import _aggregate


class PreprocessTests(unittest.TestCase):
    def test_normalise_shape_range_and_flip(self):
        rng = np.random.default_rng(0)
        image = rng.integers(0, 256, size=(48, 48, 3), dtype=np.uint8)
        tensor = _normalise(image)
        self.assertEqual(tensor.shape, (1, 3, 224, 224))
        self.assertGreaterEqual(float(tensor.min()), -1.0)
        self.assertLessEqual(float(tensor.max()), 1.0)
        flipped = _normalise(image, flip=True)
        np.testing.assert_allclose(flipped, tensor[:, :, :, ::-1])


def _row(status="ok", consistent=True, cosine=0.4, correct_before=True, correct_after=False, faces=True):
    return {
        "method": "m",
        "config_id": "c",
        "status": status,
        "input_status": "ok",
        "expression_consistent": consistent,
        "original": {"face_detected": faces, "expression": "happy"},
        "anonymous": {"face_detected": faces, "expression": "happy" if consistent else "sad"},
        "identity": {
            "cosine": cosine,
            "original_correct": correct_before,
            "anonymous_correct": correct_after,
        },
        "identity_label": "alice",
    }


class AggregationTests(unittest.TestCase):
    def test_denominators_ignore_unscored_rows(self):
        rows = [_row(), _row(), {"method": "m", "config_id": "c", "status": "missing_anonymous", "input_status": "ok"}]
        stats = _aggregate(rows, 3)
        self.assertEqual(stats["planned"], 3)
        self.assertEqual(stats["decoded_pairs"], 2)
        self.assertEqual(stats["identity"]["pairs_with_label_and_identity"], 2)
        self.assertEqual(stats["expression"]["consistency"]["denominator"], 2)
        self.assertEqual(stats["identity"]["anonymous_accuracy"]["rate"], 0.0)
        self.assertEqual(stats["anonymous_leakage_bounds_all_planned"]["unknown_identity_pairs"], 1)

    def test_failure_is_not_counted_as_privacy_success(self):
        rows = [{"method": "m", "config_id": "c", "status": "skipped_generation_failed", "input_status": "generation_failed"}]
        stats = _aggregate(rows, 1)
        self.assertEqual(stats["decoded_pairs"], 0)
        self.assertIsNone(stats["identity"]["anonymous_accuracy"]["rate"])
        self.assertEqual(stats["anonymous_leakage_bounds_all_planned"]["lower"], 0.0)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
