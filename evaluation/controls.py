"""Sensitivity controls for the joint evaluator.

These are **not** anonymisation methods and must never be reported as such.
They exist to prove that the shared evaluator reacts in the expected direction
before real method outputs arrive:

* ``control-copy``  - identical image; identity retention and expression
  consistency must both be 100%. Any deviation is a bug in the evaluator.
* ``control-blur``  - Gaussian blur at two strengths; identity retention should
  fall, and expression consistency may fall too. Detection failures are
  reported separately, never as successful anonymisation.

Usage::

    python -m evaluation.controls --datasets-root datasets --n 30 \\
        --out outputs/evaluation/controls
    python -m evaluation evaluate --manifest outputs/evaluation/controls/manifest.json \\
        --classifier outputs/evaluation/verification/identity/classifier \\
        --out outputs/evaluation/controls/report --dataset pins --split test
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import cv2
import numpy as np

from .config import REPO_ROOT
from .protocol import load_manifest


def _write_png(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image):
        raise RuntimeError(f"cannot write {path}")


def build_controls(manifest_path: Path, out_dir: Path, n: int = 30, seed: int = 2027) -> Path:
    rows = [row for row in load_manifest(manifest_path) if row.get("status") == "ok" and row.get("split") == "test"]
    rows = sorted(rows, key=lambda row: (row["label"], row["sample_id"]))
    if not rows:
        raise SystemExit("no test rows in the Pins manifest")
    labels = sorted({row["label"] for row in rows})
    random.Random(seed).shuffle(labels)
    selected = []
    for label in labels:
        candidates = [row for row in rows if row["label"] == label]
        if candidates:
            selected.append(candidates[0])
        if len(selected) >= n:
            break

    out_dir = Path(out_dir)
    images_dir = out_dir / "images"
    records = []
    for row in selected:
        source = Path(row["path"])
        image = cv2.imdecode(np.fromfile(str(source), dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            continue
        sample_id = row["sample_id"]
        heavy = cv2.GaussianBlur(image, (31, 31), 0)
        light = cv2.GaussianBlur(image, (11, 11), 0)
        outputs = {
            "control-copy": (sample_id, None),
            "control-blur-light": (sample_id, light),
            "control-blur-heavy": (sample_id, heavy),
        }
        for method, (sid, rendered) in outputs.items():
            config = "identity" if rendered is None else "sigma-auto"
            target = images_dir / method / f"{sid}.png"
            _write_png(target, image if rendered is None else rendered)
            try:
                anonymous_path = target.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
            except ValueError:
                anonymous_path = str(target)
            records.append(
                {
                    "sample_id": sid,
                    "method": method,
                    "config_id": config,
                    "status": "ok",
                    "original_path": row["path"],
                    "anonymous_path": anonymous_path,
                    "error": None,
                    "dataset": "pins",
                    "split": "test",
                    "label": row["label"],
                }
            )
    manifest = out_dir / "manifest.json"
    manifest.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets-root", default=str(REPO_ROOT / "datasets"))
    parser.add_argument("--n", type=int, default=30)
    parser.add_argument("--out", default=str(REPO_ROOT / "outputs" / "evaluation" / "controls"))
    args = parser.parse_args(argv)
    manifest = build_controls(
        Path(args.datasets_root) / "pins_subset" / "manifest.json", Path(args.out), n=args.n
    )
    print(manifest)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
