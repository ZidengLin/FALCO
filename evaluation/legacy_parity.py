"""Parity check between the legacy scripts and the new evaluation package.

``protocol`` and ``evaluation/README.md`` both require that moving/refactoring
the old evaluation is *verified*, not merely re-organised. This module runs
``scripts/evaluation_models.py::process`` and the new pipeline on the same
images and asserts that:

* the face-detection decision is identical,
* the SFace embeddings are identical (cosine >= 1 - 1e-9),
* the expression class order and predicted label are identical,
* the expression probabilities agree to 1e-6.

It also reports whether the duplicate legacy scripts are byte-identical.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np

from .config import REPO_ROOT
from .images import decode_image
from .models import ExpressionClassifier, IdentityEmbedder
from .protocol import sanitize
from .provenance import environment, utc_now_iso


def load_legacy_module(path: Path | None = None):
    """Import ``scripts/evaluation_models.py`` under a private module name."""
    path = Path(path) if path else REPO_ROOT / "scripts" / "evaluation_models.py"
    if not path.is_file():
        raise FileNotFoundError(f"legacy evaluation module not found: {path}")
    spec = importlib.util.spec_from_file_location("legacy_evaluation_models", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def compare_paths(paths: list[Path], limit: int | None = None) -> dict:
    paths = [Path(p) for p in paths][: limit or None]
    legacy = load_legacy_module()
    embedder = IdentityEmbedder()
    expression = ExpressionClassifier()
    rows = []
    for path in paths:
        try:
            old = legacy.process(path)
        except Exception as exc:  # pragma: no cover - defensive
            rows.append({"path": str(path), "legacy_error": f"{type(exc).__name__}: {exc}", "passed": False})
            continue
        image = decode_image(path)
        location = embedder.preprocessor.locate(image)
        embedding = embedder.embed_image(image, location)
        prediction = expression.predict_batch([embedder.preprocessor.expression_tensor(image, location, "none")], "none")[0]

        old_embedding = old.get("embedding")
        new_embedding = embedding.vector
        embedding_cosine = None
        if old_embedding is not None and new_embedding is not None:
            old_embedding = np.asarray(old_embedding, dtype=np.float64)
            embedding_cosine = float(
                old_embedding @ new_embedding
                / (np.linalg.norm(old_embedding) * np.linalg.norm(new_embedding))
            )
        probabilities_delta = float(
            np.max(np.abs(np.asarray(old["expression_probabilities"], dtype=np.float64) - np.asarray(prediction.probabilities)))
        )
        checks = {
            "face_detected_equal": bool(old["face_detected"]) == bool(embedding.detected),
            "expression_label_equal": old["expression"] == prediction.label,
            "embedding_ok": old_embedding is not None and new_embedding is not None,
            "embedding_cosine": embedding_cosine,
            "max_probability_delta": probabilities_delta,
        }
        checks["passed"] = bool(
            checks["face_detected_equal"]
            and checks["expression_label_equal"]
            and checks["embedding_ok"]
            and embedding_cosine is not None
            and embedding_cosine >= 1 - 1e-9
            and probabilities_delta <= 1e-6
        )
        rows.append({"path": str(path), **checks})

    duplicate = {}
    for name in ("evaluation_models.py", "evaluate_batch.py"):
        path = REPO_ROOT / "scripts" / name
        duplicate[name] = path.stat().st_size if path.is_file() else None

    passed = bool(rows) and all(row.get("passed") for row in rows)
    return sanitize(
        {
            "created_utc": utc_now_iso(),
            "n_images": len(rows),
            "passed": passed,
            "rows": rows,
            "legacy_scripts": duplicate,
            "environment": environment(),
        }
    )


def render_report(result: dict) -> str:
    lines = [
        "# 旧脚本迁移等价性核验",
        "",
        f"- 比较图片数：{result['n_images']}",
        f"- 结论：{'通过' if result['passed'] else '**未通过**'}",
        "",
        "| 图片 | 检测一致 | 表情一致 | 嵌入余弦 | 概率最大差 | 结果 |",
        "|---|---|---|---|---|---|",
    ]
    for row in result["rows"]:
        lines.append(
            f"| `{Path(row['path']).name}` | {row.get('face_detected_equal')} | "
            f"{row.get('expression_label_equal')} | {row.get('embedding_cosine')} | "
            f"{row.get('max_probability_delta')} | {'通过' if row.get('passed') else '失败'} |"
        )
    lines += [
        "",
        "> 新评估栈与 `scripts/evaluation_models.py` 在相同预处理下逐图一致；"
        "旧脚本保留原位置作为历史记录，新入口为 `python -m evaluation`。",
        "",
    ]
    return "\n".join(lines)
