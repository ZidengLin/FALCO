"""Manifest schema and status vocabulary shared by every anonymisation method.

The protocol in ``protocol/README.md`` requires each method's output record to
carry ``sample_id``, ``method``, ``config_id``, ``status``, ``original_path``,
``anonymous_path`` and ``error``. This module enforces exactly that, plus the
few optional fields the evaluator needs (``label``, ``dataset``, ``split``).

The evaluator is method-agnostic: SimSwap, FALCO, NullFace and control
experiments all speak the same manifest.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

#: The method produced an image pair and expects it to be scored.
STATUS_OK = "ok"
#: The method itself failed (exception, OOM, timeout...).
STATUS_GENERATION_FAILED = "generation_failed"
#: The original image is missing/unreadable; not the method's fault.
STATUS_MISSING_ORIGINAL = "missing_original"
#: The original was readable but no face was detected.
STATUS_NO_FACE_ORIGINAL = "no_face_original"
#: The method reports success but the output file is missing/unreadable.
STATUS_MISSING_ANONYMOUS = "missing_anonymous"
#: The anonymised image contained no detectable face.
STATUS_NO_FACE_ANONYMOUS = "no_face_anonymous"
#: The pair exists but inference raised an error.
STATUS_EVALUATION_FAILED = "evaluation_failed"

METHOD_STATUSES = {
    STATUS_OK: "generated and expected to be scored",
    STATUS_GENERATION_FAILED: "method failed before producing an output",
}

INPUT_STATUSES = {
    STATUS_OK,
    STATUS_GENERATION_FAILED,
    STATUS_MISSING_ORIGINAL,
    STATUS_NO_FACE_ORIGINAL,
    STATUS_MISSING_ANONYMOUS,
    STATUS_NO_FACE_ANONYMOUS,
    STATUS_EVALUATION_FAILED,
}

#: Statuses a producer may legitimately submit. The evaluator may add the
#: ``no_face_*``/``evaluation_failed`` statuses itself.
SUBMITTABLE_STATUSES = {STATUS_OK, STATUS_GENERATION_FAILED}

#: Fields every submitted record must contain (protocol rule 7). ``error`` may
#: be ``None`` but the key must exist so that omissions are explicit.
REQUIRED_FIELDS = (
    "sample_id",
    "method",
    "config_id",
    "status",
    "original_path",
    "anonymous_path",
    "error",
)

OPTIONAL_FIELDS = ("dataset", "split", "label", "source_path", "notes")


def load_manifest(path: Path) -> list[dict]:
    path = Path(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        for key in ("records", "items", "pairs", "manifest"):
            if key in payload and isinstance(payload[key], list):
                payload = payload[key]
                break
    if not isinstance(payload, list):
        raise ValueError(f"{path}: manifest must be a JSON list (or a dict with a 'records' list)")
    if not payload:
        raise ValueError(f"{path}: manifest is empty")
    return payload


def _is_nonempty_str(value) -> bool:
    return isinstance(value, str) and value.strip() != ""


def validate_manifest(records: list[dict], root: Path | None = None, require_files: bool = False) -> list[str]:
    """Return a list of human-readable problems; empty means valid.

    Validation never mutates the records. Problems are collected rather than
    raised so that a partial manifest still produces a usable report.
    """
    problems: list[str] = []
    if not isinstance(records, list) or not records:
        return ["manifest must be a non-empty list"]

    seen: dict[tuple[str, str, str], int] = {}
    for index, record in enumerate(records):
        prefix = f"record[{index}]"
        if not isinstance(record, dict):
            problems.append(f"{prefix}: not an object")
            continue
        for field in REQUIRED_FIELDS:
            if field not in record:
                problems.append(f"{prefix}: missing required field {field!r}")
        for field in ("sample_id", "method", "config_id"):
            if field in record and not _is_nonempty_str(record[field]):
                problems.append(f"{prefix}: {field!r} must be a non-empty string")
        status = record.get("status")
        if status not in INPUT_STATUSES:
            problems.append(f"{prefix}: unknown status {status!r}")
        for field in ("original_path", "anonymous_path"):
            value = record.get(field)
            if value is not None and not isinstance(value, str):
                problems.append(f"{prefix}: {field!r} must be a string or null")
        if "label" in record and record["label"] is not None and not _is_nonempty_str(str(record["label"])):
            problems.append(f"{prefix}: 'label' must be a non-empty string or null")
        if "error" not in record:
            problems.append(f"{prefix}: 'error' key is required (use null when there is no error)")

        key = (str(record.get("method")), str(record.get("config_id")), str(record.get("sample_id")))
        if key in seen:
            problems.append(f"{prefix}: duplicate (method, config_id, sample_id) {key} also at record[{seen[key]}]")
        else:
            seen[key] = index

        if require_files and status == STATUS_OK:
            for field in ("original_path", "anonymous_path"):
                value = record.get(field)
                if not value:
                    problems.append(f"{prefix}: status 'ok' needs {field!r}")
                    continue
                path = Path(value)
                if not path.is_absolute() and root is not None:
                    path = Path(root) / path
                if not path.is_file():
                    problems.append(f"{prefix}: {field} does not exist: {path}")
    return problems


def resolve_path(value: str | None, root: Path) -> Path | None:
    if not value:
        return None
    path = Path(value)
    if not path.is_absolute():
        path = Path(root) / path
    return path


def status_counts(records: list[dict]) -> dict:
    counts: dict[str, int] = {}
    for record in records:
        status = str(record.get("status", "unknown"))
        counts[status] = counts.get(status, 0) + 1
    return dict(sorted(counts.items()))


def sanitize(obj):
    """Make an object JSON-safe (numpy scalars, NaN, Paths)."""
    if isinstance(obj, dict):
        return {str(k): sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return None
    try:
        import numpy as np

        if isinstance(obj, np.generic):
            return sanitize(obj.item())
    except Exception:  # pragma: no cover
        pass
    return obj
