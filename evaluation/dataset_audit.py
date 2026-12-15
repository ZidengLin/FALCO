"""Audit a downloaded face dataset against what the project actually needs.

The course project uses three datasets:

* CelebA-HQ for anonymisation (FALCO expects ``data/0.jpg`` ... and the three
  ``annotations/*.txt`` files),
* Pins Face Recognition for identity,
* FER-2013 for expression.

A frequent failure is downloading the *original* CelebA (202,599 aligned
76x... JPEGs) and treating it as CelebA-HQ. This audit says exactly which
layout is present, verifies the archive checksums, and states which module can
use it. Nothing is deleted or modified.

Usage::

    python -m evaluation.dataset_audit --celeba-root "<CelebA-root>"
        --out outputs/evaluation/dataset_audit --crc
"""

from __future__ import annotations

import argparse
import io
import json
import zipfile
from pathlib import Path

from PIL import Image

from .provenance import utc_now_iso

CELEBA_MIN_IMAGES = 202599
CELEBA_HQ_MIN_IMAGES = 30000


def audit(root: Path, crc: bool = False) -> dict:
    root = Path(root)
    result = {
        "root": str(root),
        "created_utc": utc_now_iso(),
        "exists": root.is_dir(),
        "layout": {},
        "checks": {},
        "verdict": {},
    }
    if not root.is_dir():
        result["verdict"] = {"usable": False, "reason": "root does not exist"}
        return result

    # ---- CelebA-HQ layout (what FALCO's loader expects) ---------------- #
    hq_data = root / "data"
    hq_annotations = root / "annotations"
    hq_images = sorted(hq_data.glob("*.jpg")) if hq_data.is_dir() else []
    hq_files = {
        "CelebA-HQ-to-CelebA-mapping.txt": (hq_annotations / "CelebA-HQ-to-CelebA-mapping.txt").is_file(),
        "CelebAMask-HQ-attribute-anno.txt": (hq_annotations / "CelebAMask-HQ-attribute-anno.txt").is_file(),
        "list_eval_partition.txt": (hq_annotations / "list_eval_partition.txt").is_file(),
    }
    result["layout"]["celebahq"] = {
        "data_dir": hq_data.is_dir(),
        "images": len(hq_images),
        "annotations": hq_files,
        "complete": bool(hq_images) and len(hq_images) >= CELEBA_HQ_MIN_IMAGES and all(hq_files.values()),
    }

    # ---- original CelebA layout ---------------------------------------- #
    anno = root / "Anno"
    evals = root / "Eval"
    img = root / "Img"
    identity_pairs = [
        line.split()
        for line in (anno / "identity_CelebA.txt").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ] if (anno / "identity_CelebA.txt").is_file() else []
    identity = [pair[0] for pair in identity_pairs]
    identity_labels = {pair[1] for pair in identity_pairs if len(pair) > 1}
    partition = dict(
        line.split() for line in (evals / "list_eval_partition.txt").read_text(encoding="utf-8").splitlines() if line.strip()
    ) if (evals / "list_eval_partition.txt").is_file() else {}
    result["layout"]["celeba"] = {
        "anno_dir": anno.is_dir(),
        "eval_dir": evals.is_dir(),
        "img_dir": img.is_dir(),
        "identity_entries": len(identity),
        "unique_identity_labels": len(identity_labels),
        "partition_entries": len(partition),
        "partition_counts": {
            str(split): sum(1 for value in partition.values() if value == split) for split in ("0", "1", "2")
        },
        "complete_annotations": len(identity) >= CELEBA_MIN_IMAGES and len(partition) >= CELEBA_MIN_IMAGES,
    }

    # ---- archives ------------------------------------------------------- #
    archives = {}
    for path in sorted(img.glob("*")):
        if path.is_file() and path.suffix.lower() in (".zip", ".7z"):
            archives[path.name] = {"bytes": path.stat().st_size}
        elif path.is_dir() and any(path.glob("*.7z.*")):
            parts = sorted(path.glob("*.7z.*"))
            sizes = [part.stat().st_size for part in parts]
            archives[path.name] = {
                "multipart": True,
                "parts": len(parts),
                "names": [part.name for part in parts],
                "all_but_last_equal_size": len(set(sizes[:-1])) <= 1 if sizes else None,
                "first_part_bytes": sizes[0] if sizes else None,
                "last_part_bytes": sizes[-1] if sizes else None,
                "total_bytes": sum(sizes),
                "signature_ok": (
                    parts[0].open("rb").read(6) == b"7z\xbc\xaf\x27\x1c" if parts else None
                ),
            }
    result["archives"] = archives

    # ---- zip integrity (optional, reads the whole archive) ------------- #
    zip_path = img / "img_align_celeba.zip"
    if zip_path.is_file():
        with zipfile.ZipFile(zip_path) as archive:
            names = [info.filename for info in archive.infolist() if not info.is_dir()]
            sample = {}
            for name in names[:2] + names[-2:]:
                with archive.open(name) as handle:
                    image = Image.open(io.BytesIO(handle.read()))
                    sample[name] = {"size": image.size, "mode": image.mode, "format": image.format}
            result["checks"]["zip"] = {
                "entries": len(names),
                "matches_identity_annotations": {name.split("/")[-1] for name in names} == set(identity),
                "crc_ok": (archive.testzip() is None) if crc else None,
                "sample_images": sample,
            }
    result["checks"]["partition_identity_consistent"] = set(partition) == set(identity)

    # ---- verdict -------------------------------------------------------- #
    celebahq = result["layout"]["celebahq"]["complete"]
    celeba = result["layout"]["celeba"]["complete_annotations"] and "zip" in result["checks"]
    if celebahq:
        result["verdict"] = {
            "usable_for_falco": True,
            "dataset": "CelebA-HQ",
            "note": "HQ layout complete; FALCO can be pointed at this root.",
        }
    elif celeba:
        result["verdict"] = {
            "usable_for_falco": False,
            "dataset": "CelebA (original, aligned 202,599)",
            "note": (
                "This is the original CelebA, not CelebA-HQ. FALCO's loader expects data/<id>.jpg "
                "plus annotations/*.txt. The aligned images can support identity/attribute work and "
                "data checks, but they are not the course's CelebA-HQ anonymisation set."
            ),
        }
    else:
        result["verdict"] = {
            "usable_for_falco": False,
            "dataset": "incomplete or unknown",
            "note": "Neither a complete CelebA-HQ layout nor a complete CelebA archive was found.",
        }
    return result


def render_report(result: dict) -> str:
    lines = ["# 数据集审计", "", f"- 根目录：`{result['root']}`", f"- 时间（UTC）：{result['created_utc']}", ""]
    hq = result["layout"].get("celebahq", {})
    ce = result["layout"].get("celeba", {})
    lines += [
        "## 布局",
        "",
        "| 检查 | 结果 |",
        "|---|---|",
        f"| CelebA-HQ `data/` 图片数 | {hq.get('images')} |",
        f"| CelebA-HQ 三个 annotations 文件 | {hq.get('annotations')} |",
        f"| 原版 CelebA identity 条数 | {ce.get('identity_entries')} |",
        f"| 原版 CelebA 唯一身份数 | {ce.get('unique_identity_labels')} |",
        f"| 原版 CelebA 划分条数 | {ce.get('partition_entries')} |",
        f"| 划分计数 | {ce.get('partition_counts')} |",
    ]
    if "zip" in result.get("checks", {}):
        zip_check = result["checks"]["zip"]
        lines += [
            f"| zip 条目数 | {zip_check['entries']} |",
            f"| zip 与标注文件名一致 | {zip_check['matches_identity_annotations']} |",
            f"| zip CRC 全量校验 | {zip_check['crc_ok']} |",
        ]
    lines += ["", "## 归档", "", "| 文件 | 大小/分卷 |", "|---|---|"]
    for name, info in result.get("archives", {}).items():
        if info.get("multipart"):
            lines.append(
                f"| `{name}` | {info['parts']} 卷，共 {info['total_bytes'] / 1e9:.2f} GB，"
                f"末卷 {info['last_part_bytes'] / 1e6:.1f} MB |"
            )
        else:
            lines.append(f"| `{name}` | {info['bytes'] / 1e9:.2f} GB |")
    lines += ["", "## 结论", "", f"- 判定数据集：**{result['verdict'].get('dataset')}**", f"- {result['verdict'].get('note')}", ""]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--celeba-root", required=True)
    parser.add_argument("--out", default="outputs/evaluation/dataset_audit")
    parser.add_argument("--crc", action="store_true", help="run a full CRC check of img_align_celeba.zip (slow)")
    args = parser.parse_args(argv)
    result = audit(Path(args.celeba_root), crc=args.crc)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "dataset_audit.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "dataset_audit.md").write_text(render_report(result), encoding="utf-8")
    print(json.dumps(result["verdict"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
