"""Fetch and prepare the labelled data used to verify the evaluation models.

Two datasets are needed before any anonymisation result can be trusted:

* **FER-2013** test split (7 expression classes) to measure expression
  accuracy, calibration and the TTA delta.
* **Pins Face Recognition** subset (105 identities, 15 train + 5 test each) to
  train and evaluate the closed-set identity head.

Both are fetched from public mirrors. The manifests are the single source of
truth: every row records the path, split, label and file hash. Data and weights
are git-ignored; only the small manifests and reports are committed.

Usage::

    python -m evaluation.prepare_data fer  --datasets-root datasets
    python -m evaluation.prepare_data pins --datasets-root datasets
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import random
import re
import tarfile
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from .config import REPO_ROOT
from .provenance import utc_now_iso

USER_AGENT = "Mozilla/5.0 (compatible; FALCO-course-evaluation/1.0)"
HF_MIRRORS = ("https://hf-mirror.com", "https://huggingface.co")
PINS_REPO = "AI-Solutions-KK/face_recognition_dataset"
FER_REPO = "DerrickUnleashed/FER-2013"

#: FER-2013 CSV label order (0..6). This is the *dataset's* order and differs
#: from the expression model's ``id2label`` order, which is alphabetical
#: (angry, disgust, fear, happy, neutral, sad, surprise). Never pass a CSV
#: integer straight to the model: map it through these names first.
#: Order verified on 2026-12-13 by inspecting per-label samples.
FER_CLASSES = ("angry", "disgust", "fear", "happy", "sad", "surprise", "neutral")


def _get(url: str, timeout: int = 60) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def _get_with_mirrors(path: str, *, repo: str, repo_type: str = "datasets", revision: str = "main") -> bytes:
    last_error = None
    for base in HF_MIRRORS:
        url = f"{base}/{repo_type}/{repo}/resolve/{revision}/{urllib.parse.quote(path)}"
        try:
            return _get(url)
        except Exception as exc:  # pragma: no cover - network dependent
            last_error = exc
    raise RuntimeError(f"cannot download {repo}/{path}: {last_error}")


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


# --------------------------------------------------------------------------- #
# FER-2013
# --------------------------------------------------------------------------- #
def _fer_csv_text() -> str:
    """Return the canonical FER-2013 CSV text (``emotion,pixels,Usage``).

    The mirror's ``test.csv.zip`` only contains pixel columns without labels or
    usage, so the labelled original archive is used instead.
    """
    payload = _get_with_mirrors("fer2013.tar.gz", repo=FER_REPO)
    with tarfile.open(fileobj=io.BytesIO(payload), mode="r:gz") as archive:
        member = next(item for item in archive.getmembers() if item.name.lower().endswith(".csv"))
        handle = archive.extractfile(member)
        assert handle is not None
        return handle.read().decode("utf-8")


def fetch_fer(datasets_root: Path, *, force: bool = False) -> Path:
    root = Path(datasets_root) / "fer2013_test"
    images = root / "images"
    images.mkdir(parents=True, exist_ok=True)
    manifest_path = root / "manifest.json"
    if manifest_path.is_file() and not force:
        print(f"FER manifest exists: {manifest_path}")
        return manifest_path

    print("Downloading FER-2013 (labelled archive) ...", flush=True)
    raw = _fer_csv_text()
    print(f"Parsing FER-2013 csv ({len(raw) / 1e6:.1f} MB) ...", flush=True)

    reader = csv.DictReader(io.StringIO(raw))
    fields = [name.strip() for name in (reader.fieldnames or [])]
    columns = {name.lower(): name for name in fields}
    if not {"emotion", "pixels", "usage"}.issubset(columns):
        raise ValueError(f"unexpected FER csv columns: {reader.fieldnames}")
    rows = []
    skipped = 0
    for row in reader:
        usage = (row.get(columns["usage"], "") or "").strip()
        if usage.lower() != "privatetest":
            continue
        try:
            label = int(float(row[columns["emotion"]]))
            pixels = np.array(row[columns["pixels"]].split(), dtype=np.uint8)
            if pixels.size != 48 * 48 or not 0 <= label < 7:
                skipped += 1
                continue
        except Exception:
            skipped += 1
            continue
        rows.append((label, pixels.reshape(48, 48)))
    print(f"PrivateTest rows: {len(rows)} (skipped malformed {skipped})", flush=True)

    manifest = []
    for index, (label, pixels) in enumerate(rows):
        sample_id = f"fer_test_{index:05d}"
        path = images / f"{sample_id}.png"
        if force or not path.is_file():
            cv2.imwrite(str(path), pixels)
        try:
            relative = path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
        except ValueError:
            relative = str(path)
        manifest.append(
            {
                "sample_id": sample_id,
                "path": relative,
                "label": label,
                "label_name": FER_CLASSES[label],
                "usage": "PrivateTest",
                "sha256": _sha256_file(path),
            }
        )
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    counts = {FER_CLASSES[i]: sum(1 for row in manifest if row["label"] == i) for i in range(7)}
    print(f"FER manifest written: {manifest_path} counts={counts}", flush=True)
    return manifest_path


# --------------------------------------------------------------------------- #
# Pins subset
# --------------------------------------------------------------------------- #
def _pins_file_list() -> tuple[str, list[dict]]:
    meta = json.loads(_get(f"{HF_MIRRORS[0]}/api/datasets/{PINS_REPO}"))
    revision = meta["sha"]
    siblings = meta.get("siblings") or []
    files = [
        item["rfilename"]
        for item in siblings
        if item.get("rfilename", "").lower().endswith((".jpg", ".jpeg", ".png"))
    ]
    if len(files) < 1000:
        raise RuntimeError(f"unexpected Pins file count: {len(files)}")
    return revision, files


def fetch_pins(
    datasets_root: Path,
    *,
    per_identity: int = 20,
    train_per_identity: int = 15,
    seed: int = 2026,
    workers: int = 16,
    force: bool = False,
) -> Path:
    root = Path(datasets_root) / "pins_subset"
    manifest_path = root / "manifest.json"
    root.mkdir(parents=True, exist_ok=True)
    if manifest_path.is_file() and not force:
        print(f"Pins manifest exists: {manifest_path}")
        return manifest_path

    revision, files = _pins_file_list()
    groups: dict[str, list[str]] = {}
    for path in files:
        parts = path.split("/")
        if len(parts) < 2:
            continue
        groups.setdefault(parts[-2], []).append(path)
    print(f"Pins groups: {len(groups)} identities, {sum(len(v) for v in groups.values())} images", flush=True)

    rng = random.Random(seed)
    selected = []
    for folder in sorted(groups):
        # The mirror stores identities in "pins_<name>" folders; the classifier
        # label should be the person's name without the mirror's prefix.
        label = folder[5:] if folder.lower().startswith("pins_") else folder
        slug = re.sub(r"[^0-9A-Za-z]+", "_", label).strip("_")
        candidates = sorted(groups[folder])
        rng.shuffle(candidates)
        for index, source_path in enumerate(candidates[:per_identity]):
            selected.append(
                {
                    "sample_id": f"pins_{slug}_{index:02d}",
                    "label": label,
                    "split": "train" if index < train_per_identity else "test",
                    "source_path": source_path,
                    "path": f"datasets/pins_subset/{folder}/{index:02d}_{Path(source_path).name}",
                }
            )
    print(f"Selected {len(selected)} images ({len(groups)} classes)", flush=True)

    def download(item: dict) -> dict:
        destination = REPO_ROOT / item["path"]
        destination.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(4):
            try:
                if force or not destination.is_file() or destination.stat().st_size < 1000:
                    payload = _get_with_mirrors(item["source_path"], repo=PINS_REPO, revision=revision)
                    if not payload.startswith((b"\xff\xd8", b"\x89PNG")):
                        raise ValueError("not a JPEG/PNG payload")
                    destination.write_bytes(payload)
                image = cv2.imdecode(np.fromfile(str(destination), dtype=np.uint8), cv2.IMREAD_COLOR)
                if image is None:
                    raise ValueError("cannot decode")
                item["sha256"] = _sha256_file(destination)
                item["status"] = "ok"
                return item
            except Exception as exc:
                item["status"] = "failed"
                item["error"] = f"{type(exc).__name__}: {exc}"
                time.sleep(1.0 + attempt)
        return item

    started = time.perf_counter()
    results = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for index, item in enumerate(pool.map(download, selected)):
            results.append(item)
            if (index + 1) % 200 == 0:
                print(f"  downloaded {index + 1}/{len(selected)}", flush=True)
    ok = [item for item in results if item["status"] == "ok"]
    print(
        f"Pins download finished: {len(ok)}/{len(results)} ok in {time.perf_counter() - started:.1f}s",
        flush=True,
    )
    manifest_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    (root / "provenance.json").write_text(
        json.dumps(
            {
                "repository": PINS_REPO,
                "revision": revision,
                "sampling": f"{per_identity} per identity, seed {seed}, {train_per_identity} train + "
                f"{per_identity - train_per_identity} test",
                "created_utc": utc_now_iso(),
                "scope": "public Pins-format mirror subset; not the complete Pins benchmark",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return manifest_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["fer", "pins", "all"])
    parser.add_argument("--datasets-root", default=str(REPO_ROOT / "datasets"))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    root = Path(args.datasets_root)
    if args.dataset in ("fer", "all"):
        fetch_fer(root, force=args.force)
    if args.dataset in ("pins", "all"):
        fetch_pins(root, force=args.force)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
