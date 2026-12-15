"""Method-agnostic joint evaluation of original / anonymised face pairs.

This is the entry point the SimSwap, FALCO and NullFace owners call. It does
not know how an anonymised image was produced: it reads a manifest, embeds and
classifies both sides with the *same* fixed models and preprocessing, and
writes per-image records plus a summary with explicit denominators.

Metric names are kept separate on purpose (``protocol/README.md`` rule 4):

* ``identity_accuracy`` - closed-set classification accuracy of the head,
* ``identity_cosine``  - similarity of SFace embeddings, not a probability,
* ``expression_consistency`` - share of pairs whose predicted expression agrees,
* ``expression_accuracy`` - only reported on labelled expression data.

A missing face or a failed generation is never counted as a privacy success.
"""

from __future__ import annotations

import csv
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .classifiers import IdentityClassifier
from .config import PREPROCESSING_ID, TTA_MODES, asset_fingerprints
from .images import ImageDecodeError, Preprocessor, decode_image
from .metrics import (
    accuracy_from_correct,
    cosine,
    mcnemar_exact,
    numeric_summary,
    rate_with_ci,
)
from .models import ExpressionClassifier, IdentityEmbedder
from .protocol import (
    STATUS_OK,
    resolve_path,
    sanitize,
    status_counts,
)
from .provenance import environment, utc_now_iso


@dataclass
class JointEvaluator:
    embedder: IdentityEmbedder
    expression: ExpressionClassifier
    classifier: IdentityClassifier | None = None
    tta: str = "none"
    root: Path = field(default_factory=lambda: Path.cwd())
    batch_size: int = 8

    def __post_init__(self):
        if self.tta not in TTA_MODES:
            raise ValueError(f"unknown TTA mode {self.tta!r}")
        if not hasattr(self.embedder, "preprocessor"):
            raise TypeError("embedder must expose a PixelPreprocessor-like preprocessor")
        self.preprocessor: Preprocessor = self.embedder.preprocessor

    # ------------------------------------------------------------------ #
    def evaluate_record(self, record: dict) -> dict:
        row = {
            "sample_id": str(record.get("sample_id")),
            "method": str(record.get("method")),
            "config_id": str(record.get("config_id")),
            "dataset": record.get("dataset"),
            "split": record.get("split"),
            "identity_label": record.get("label"),
            "input_status": str(record.get("status")),
            "status": "not_evaluated",
            "error": record.get("error"),
        }
        if row["input_status"] != STATUS_OK:
            row["status"] = f"skipped_{row['input_status']}"
            return row

        original_path = resolve_path(record.get("original_path"), self.root)
        anonymous_path = resolve_path(record.get("anonymous_path"), self.root)
        if original_path is None or not original_path.is_file():
            row["status"] = "missing_original"
            return row
        if anonymous_path is None or not anonymous_path.is_file():
            row["status"] = "missing_anonymous"
            return row

        started = time.perf_counter()
        try:
            original_image = decode_image(original_path)
            anonymous_image = decode_image(anonymous_path)
        except ImageDecodeError as exc:
            row["status"] = "unreadable"
            row["error"] = str(exc)
            return row

        location_o = self.preprocessor.locate(original_image)
        location_a = self.preprocessor.locate(anonymous_image)
        embedding_o = self.embedder.embed_image(original_image, location_o)
        embedding_a = self.embedder.embed_image(anonymous_image, location_a)

        tensors = [
            self.preprocessor.expression_tensor(original_image, location_o, self.tta),
            self.preprocessor.expression_tensor(anonymous_image, location_a, self.tta),
        ]
        try:
            expressions = self.expression.predict_batch(tensors, self.tta)
        except Exception as exc:  # pragma: no cover - defensive
            row["status"] = "evaluation_failed"
            row["error"] = f"{type(exc).__name__}: {exc}"
            return row

        row["original"] = {
            **location_o.as_dict(),
            **expressions[0].as_dict(include_probabilities=False),
        }
        row["anonymous"] = {
            **location_a.as_dict(),
            **expressions[1].as_dict(include_probabilities=False),
        }
        row["expression_consistent"] = expressions[0].label == expressions[1].label
        row["expression_consistent_both_faces"] = bool(
            row["expression_consistent"] and location_o.detected and location_a.detected
        )
        row["identity"] = {
            "cosine": None,
            "original_prediction": None,
            "anonymous_prediction": None,
            "original_correct": None,
            "anonymous_correct": None,
        }
        if embedding_o.vector is not None and embedding_a.vector is not None:
            row["identity"]["cosine"] = cosine(embedding_o.vector, embedding_a.vector)
        if (
            self.classifier is not None
            and embedding_o.vector is not None
            and embedding_a.vector is not None
            and row["identity_label"] not in (None, "")
        ):
            predictions = self.classifier.predict(
                np.stack([embedding_o.vector, embedding_a.vector])
            )
            row["identity"].update(
                {
                    "original_prediction": predictions[0],
                    "anonymous_prediction": predictions[1],
                    "original_correct": bool(predictions[0] == str(row["identity_label"])),
                    "anonymous_correct": bool(predictions[1] == str(row["identity_label"])),
                }
            )
        row["status"] = "ok"
        row["seconds"] = round(time.perf_counter() - started, 4)
        return row

    # ------------------------------------------------------------------ #
    def evaluate(self, records: list[dict], out_dir: Path, dataset: str | None = None, split: str | None = None) -> dict:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        rows = [self.evaluate_record(record) for record in records]
        summary = build_summary(
            rows,
            dataset=dataset,
            split=split,
            tta=self.tta,
            expression=self.expression,
            embedder=self.embedder,
            classifier=self.classifier,
        )
        write_outputs(summary, rows, out_dir)
        return summary


# ---------------------------------------------------------------------- #
# Aggregation
# ---------------------------------------------------------------------- #
def _identity_stats(rows: list[dict]) -> dict:
    labelled = [
        row
        for row in rows
        if row.get("status") == "ok"
        and row.get("identity_label") not in (None, "")
        and row.get("identity", {}).get("original_correct") is not None
    ]
    correct_before = sum(1 for row in labelled if row["identity"]["original_correct"])
    correct_after = sum(1 for row in labelled if row["identity"]["anonymous_correct"])
    cosines = [
        row["identity"]["cosine"]
        for row in rows
        if row.get("status") == "ok" and row.get("identity", {}).get("cosine") is not None
    ]
    return {
        "pairs_with_label_and_identity": len(labelled),
        "original_accuracy": accuracy_from_correct(correct_before, len(labelled)),
        "anonymous_accuracy": accuracy_from_correct(correct_after, len(labelled)),
        "accuracy_drop": (
            (correct_before - correct_after) / len(labelled) if labelled else None
        ),
        "mcnemar": mcnemar_exact(
            [row["identity"]["original_correct"] for row in labelled],
            [row["identity"]["anonymous_correct"] for row in labelled],
        )
        if labelled
        else None,
        "cosine": numeric_summary(cosines),
    }


def _expression_stats(rows: list[dict]) -> dict:
    decoded = [row for row in rows if row.get("status") == "ok"]
    consistent = sum(1 for row in decoded if row.get("expression_consistent"))
    both_faces = [
        row
        for row in decoded
        if row.get("original", {}).get("face_detected") and row.get("anonymous", {}).get("face_detected")
    ]
    consistent_both = sum(1 for row in both_faces if row.get("expression_consistent"))
    per_predicted = {}
    for row in decoded:
        for side in ("original", "anonymous"):
            label = row.get(side, {}).get("expression")
            if label:
                per_predicted.setdefault(label, 0)
                per_predicted[label] += 1
    transitions = {}
    for row in decoded:
        before = row.get("original", {}).get("expression")
        after = row.get("anonymous", {}).get("expression")
        key = f"{before}->{after}"
        transitions[key] = transitions.get(key, 0) + 1
    return {
        "pairs_with_expressions": len(decoded),
        "consistency": rate_with_ci(consistent, len(decoded)),
        "consistency_both_faces": rate_with_ci(consistent_both, len(both_faces)),
        "predicted_label_counts": dict(sorted(per_predicted.items())),
        "transitions": dict(sorted(transitions.items())),
    }


def _aggregate(rows: list[dict], planned: int) -> dict:
    statuses = {}
    for row in rows:
        status = row.get("status", "unknown")
        statuses[status] = statuses.get(status, 0) + 1
    ok = [row for row in rows if row.get("status") == "ok"]
    identity = _identity_stats(rows)
    expression = _expression_stats(rows)
    identity_available = identity["pairs_with_label_and_identity"]
    unknown_identity = planned - identity_available
    return {
        "planned": planned,
        "status_counts": dict(sorted(statuses.items())),
        "decoded_pairs": len(ok),
        "expression": expression,
        "identity": identity,
        "identity_denominator_note": (
            "accuracy is computed on pairs that decoded, detected both faces and carry a label; "
            "the remaining pairs are reported as unknown, never as successful anonymisation"
        ),
        "anonymous_leakage_bounds_all_planned": {
            "lower": (identity["anonymous_accuracy"]["numerator"] / planned) if planned else None,
            "upper": (
                (identity["anonymous_accuracy"]["numerator"] + unknown_identity) / planned
                if planned
                else None
            ),
            "numerator_correct": identity["anonymous_accuracy"]["numerator"],
            "unknown_identity_pairs": unknown_identity,
        },
    }


def build_summary(
    rows: list[dict],
    *,
    dataset: str | None,
    split: str | None,
    tta: str,
    expression: ExpressionClassifier,
    embedder: IdentityEmbedder,
    classifier: IdentityClassifier | None,
) -> dict:
    planned = len(rows)
    overall = _aggregate(rows, planned)
    by_method = {}
    for method in sorted({row["method"] for row in rows}):
        method_rows = [row for row in rows if row["method"] == method]
        by_method[method] = _aggregate(method_rows, len(method_rows))
    by_config = {}
    for (method, config_id) in sorted({(row["method"], row["config_id"]) for row in rows}):
        config_rows = [row for row in rows if row["method"] == method and row["config_id"] == config_id]
        by_config[f"{method}::{config_id}"] = _aggregate(config_rows, len(config_rows))

    return sanitize(
        {
            "schema_version": 1,
            "created_utc": utc_now_iso(),
            "dataset": dataset,
            "split": split,
            "tta": tta,
            "preprocessing": PREPROCESSING_ID,
            "n_records": len(rows),
            "input_status_counts": status_counts(
                [{"status": row["input_status"]} for row in rows]
            ),
            "overall": overall,
            "per_method": by_method,
            "per_config": by_config,
            "models": {
                "identity": embedder.fingerprint(),
                "expression": expression.fingerprint(),
                "classifier": classifier.card() if classifier is not None else None,
            },
            "assets": asset_fingerprints(),
            "environment": environment(),
            "boundaries": [
                "Identity accuracy is closed-set over the trained identity list; it is not an open-set identification claim.",
                "Cosine similarity is a feature similarity, not a probability or an accuracy.",
                "Expression consistency only says two predictions agree; both can be wrong.",
                "Pairs without both faces or without a label are excluded from the paired metric and reported as unknown.",
                "Datasets and models are fixed per report; scores from different splits or heads are not directly rankable.",
            ],
        }
    )


# ---------------------------------------------------------------------- #
# Output writers
# ---------------------------------------------------------------------- #
CSV_COLUMNS = [
    "sample_id",
    "method",
    "config_id",
    "dataset",
    "split",
    "identity_label",
    "input_status",
    "status",
    "original_face_detected",
    "anonymous_face_detected",
    "original_expression",
    "anonymous_expression",
    "expression_consistent",
    "expression_consistent_both_faces",
    "original_identity",
    "anonymous_identity",
    "identity_correct_original",
    "identity_correct_anonymous",
    "identity_cosine",
    "error",
    "seconds",
]


def _flatten(row: dict) -> dict:
    identity = row.get("identity") or {}
    return {
        "sample_id": row.get("sample_id"),
        "method": row.get("method"),
        "config_id": row.get("config_id"),
        "dataset": row.get("dataset"),
        "split": row.get("split"),
        "identity_label": row.get("identity_label"),
        "input_status": row.get("input_status"),
        "status": row.get("status"),
        "original_face_detected": row.get("original", {}).get("face_detected"),
        "anonymous_face_detected": row.get("anonymous", {}).get("face_detected"),
        "original_expression": row.get("original", {}).get("expression"),
        "anonymous_expression": row.get("anonymous", {}).get("expression"),
        "expression_consistent": row.get("expression_consistent"),
        "expression_consistent_both_faces": row.get("expression_consistent_both_faces"),
        "original_identity": identity.get("original_prediction"),
        "anonymous_identity": identity.get("anonymous_prediction"),
        "identity_correct_original": identity.get("original_correct"),
        "identity_correct_anonymous": identity.get("anonymous_correct"),
        "identity_cosine": identity.get("cosine"),
        "error": row.get("error"),
        "seconds": row.get("seconds"),
    }


def _pct(rate) -> str:
    return "n/a" if rate is None else f"{100 * rate:.2f}%"


def render_report(summary: dict) -> str:
    overall = summary["overall"]
    identity = overall["identity"]
    expression = overall["expression"]
    lines = [
        "# 联合评估报告",
        "",
        f"- 数据集：`{summary.get('dataset')}` / 划分：`{summary.get('split')}`",
        f"- 记录数（计划）：{summary['n_records']}",
        f"- 预处理：`{summary['preprocessing']}`；TTA：`{summary['tta']}`",
        f"- 生成时间（UTC）：{summary['created_utc']}",
        "",
        "## 样本与失败口径",
        "",
        "| 项目 | 数量 |",
        "|---|---|",
        f"| 计划样本 | {overall['planned']} |",
        f"| 成功解码并完成预测 | {overall['decoded_pairs']} |",
        f"| 可用于身份准确率（有标签、双脸、分类器） | {identity['pairs_with_label_and_identity']} |",
        f"| 可用于表情一致率（双侧预测存在） | {expression['pairs_with_expressions']} |",
        "",
        "状态分布：",
        "",
        "| 状态 | 数量 |",
        "|---|---|",
    ]
    for status, count in overall["status_counts"].items():
        lines.append(f"| `{status}` | {count} |")
    lines += [
        "",
        "## 隐私：身份识别",
        "",
        "| 指标 | 数值 | 分子/分母 |",
        "|---|---|---|",
        f"| 原图身份准确率 | {_pct(identity['original_accuracy']['rate'])} | "
        f"{identity['original_accuracy']['numerator']}/{identity['original_accuracy']['denominator']} |",
        f"| 匿名图原身份识别率 | {_pct(identity['anonymous_accuracy']['rate'])} | "
        f"{identity['anonymous_accuracy']['numerator']}/{identity['anonymous_accuracy']['denominator']} |",
        f"| 身份余弦（均值） | {identity['cosine']['mean']} | n={identity['cosine']['n']} |",
        "",
        "全计划口径的匿名图泄露率区间："
        f"下界 {_pct(overall['anonymous_leakage_bounds_all_planned']['lower'])}，"
        f"上界 {_pct(overall['anonymous_leakage_bounds_all_planned']['upper'])}"
        f"（未知配对 {overall['anonymous_leakage_bounds_all_planned']['unknown_identity_pairs']}）。",
        "",
        "## 效用：表情预测",
        "",
        "| 指标 | 数值 | 分子/分母 |",
        "|---|---|---|",
        f"| 表情一致率 | {_pct(expression['consistency']['rate'])} | "
        f"{expression['consistency']['numerator']}/{expression['consistency']['denominator']} |",
        f"| 双侧均检出人脸时的一致率 | {_pct(expression['consistency_both_faces']['rate'])} | "
        f"{expression['consistency_both_faces']['numerator']}/{expression['consistency_both_faces']['denominator']} |",
        "",
        f"表情类别顺序：`{', '.join(summary['models']['expression']['class_order'])}`",
        "",
        "## 按方法",
        "",
        "| 方法 | 计划 | 可评 | 原图身份准确率 | 匿名身份保留率 | 表情一致率 | 身份余弦均值 |",
        "|---|---|---|---|---|---|---|",
    ]
    for method, stats in summary["per_method"].items():
        method_identity = stats["identity"]
        lines.append(
            f"| {method} | {stats['planned']} | {stats['decoded_pairs']} | "
            f"{_pct(method_identity['original_accuracy']['rate'])} | "
            f"{_pct(method_identity['anonymous_accuracy']['rate'])} | "
            f"{_pct(stats['expression']['consistency']['rate'])} | "
            f"{method_identity['cosine']['mean']} |"
        )
    lines += [
        "",
        "## 边界",
        "",
    ]
    lines += [f"- {item}" for item in summary["boundaries"]]
    lines += [
        "",
        "> 本报告不把未检出、生成失败或缺少预测计为成功隐藏身份；"
        "也不把余弦相似度当作准确率。",
        "",
    ]
    return "\n".join(lines)


def write_outputs(summary: dict, rows: list[dict], out_dir: Path) -> None:
    out_dir = Path(out_dir)
    (out_dir / "per_image.json").write_text(
        json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    with (out_dir / "per_image.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow(_flatten(row))
    expressions = []
    for row in rows:
        if row.get("status") != "ok":
            continue
        expressions.append(
            {
                "sample_id": row["sample_id"],
                "method": row["method"],
                "config_id": row["config_id"],
                "original": row.get("original"),
                "anonymous": row.get("anonymous"),
            }
        )
    (out_dir / "expression_predictions.json").write_text(
        json.dumps(
            {
                "class_order": summary["models"]["expression"]["class_order"],
                "model": summary["models"]["expression"],
                "predictions": expressions,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (out_dir / "report.md").write_text(render_report(summary), encoding="utf-8")
