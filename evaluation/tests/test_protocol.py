"""Unit tests for manifest validation and status handling."""

from __future__ import annotations

import unittest

from evaluation.protocol import STATUS_OK, validate_manifest


def _record(**overrides):
    record = {
        "sample_id": "s1",
        "method": "falco",
        "config_id": "m0-pool16-steps50",
        "status": STATUS_OK,
        "original_path": "a.jpg",
        "anonymous_path": "b.jpg",
        "error": None,
    }
    record.update(overrides)
    return record


class ProtocolTests(unittest.TestCase):
    def test_valid_record_passes(self):
        self.assertEqual(validate_manifest([_record()]), [])

    def test_missing_error_key_is_reported(self):
        record = _record()
        del record["error"]
        problems = validate_manifest([record])
        self.assertTrue(any("'error'" in problem for problem in problems))

    def test_unknown_status_is_reported(self):
        problems = validate_manifest([_record(status="looks_fine")])
        self.assertTrue(any("unknown status" in problem for problem in problems))

    def test_duplicate_keys_are_reported(self):
        problems = validate_manifest([_record(), _record()])
        self.assertTrue(any("duplicate" in problem for problem in problems))

    def test_empty_manifest_is_rejected(self):
        self.assertTrue(validate_manifest([]))

    def test_missing_required_field(self):
        record = _record()
        del record["config_id"]
        self.assertTrue(any("config_id" in problem for problem in validate_manifest([record])))

    def test_require_files_checks_paths(self):
        problems = validate_manifest([_record()], require_files=True)
        self.assertTrue(any("does not exist" in problem for problem in problems))


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
