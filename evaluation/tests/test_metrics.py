"""Unit tests for the shared metric implementations."""

from __future__ import annotations

import unittest

import numpy as np

from evaluation.metrics import (
    accuracy_from_correct,
    confusion_matrix,
    equal_error_rate,
    expected_calibration_error,
    macro_f1,
    mcnemar_exact,
    pair_scores,
    roc_auc,
    wilson_interval,
)


class MetricTests(unittest.TestCase):
    def test_wilson_interval_matches_known_value(self):
        interval = wilson_interval(8, 10)
        self.assertAlmostEqual(interval["low"], 0.4901, places=3)
        self.assertAlmostEqual(interval["high"], 0.9433, places=3)

    def test_accuracy_reports_counts(self):
        result = accuracy_from_correct(3, 4)
        self.assertEqual(result["numerator"], 3)
        self.assertEqual(result["denominator"], 4)
        self.assertAlmostEqual(result["rate"], 0.75)

    def test_zero_denominator_is_none_not_zero(self):
        self.assertIsNone(accuracy_from_correct(0, 0)["rate"])

    def test_confusion_and_recall(self):
        matrix = confusion_matrix(["a", "a", "b"], ["a", "b", "b"], ["a", "b"])
        self.assertEqual(matrix.tolist(), [[1, 1], [0, 1]])

    def test_macro_f1_perfect(self):
        result = macro_f1(["a", "b"], ["a", "b"], ["a", "b"])
        self.assertAlmostEqual(result["macro_f1"], 1.0)

    def test_eer_zero_for_separable_scores(self):
        genuine = [0.9, 0.85, 0.95]
        impostor = [0.1, 0.2, 0.05]
        result = equal_error_rate(genuine, impostor)
        self.assertEqual(result["eer"], 0.0)
        self.assertAlmostEqual(roc_auc(genuine, impostor), 1.0)

    def test_eer_half_for_identical_distributions(self):
        genuine = [0.5, 0.5, 0.5]
        impostor = [0.5, 0.5, 0.5]
        result = equal_error_rate(genuine, impostor)
        self.assertAlmostEqual(result["eer"], 0.5, places=6)

    def test_pair_scores_split(self):
        embeddings = np.array([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0]])
        genuine, impostor = pair_scores(embeddings, ["a", "a", "b"])
        self.assertEqual(len(genuine), 1)
        self.assertEqual(len(impostor), 2)

    def test_ece_perfectly_calibrated_uniform(self):
        probabilities = np.full((4, 2), 0.5)
        labels = np.array([0, 1, 0, 1])
        self.assertAlmostEqual(expected_calibration_error(probabilities, labels)["ece"], 0.0)

    def test_mcnemar_counts_discordant_only(self):
        result = mcnemar_exact([True, True, False, False], [True, False, True, False])
        self.assertEqual((result["b"], result["c"]), (1, 1))
        self.assertAlmostEqual(result["p_value"], 1.0)

    def test_mcnemar_no_discordant(self):
        result = mcnemar_exact([True, True], [True, True])
        self.assertEqual(result["p_value"], 1.0)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
