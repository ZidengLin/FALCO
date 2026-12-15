"""Export the four submission tables required for member A's task.

The assignment row asks for:

1. 数据划分 (data splits),
2. 模型信息 (model information),
3. 逐图预测 (per-image predictions),
4. 三项指标汇总表 (the three headline metrics).

This module produces exactly those files from the existing verification run and
manifests, so the tables can be regenerated instead of hand-copied:

    python -m evaluation.export --datasets-root datasets \
        --verification outputs/evaluation/verification \
        --controls outputs/evaluation/controls/report/summary.json \
        --out outputs/evaluation/deliverables

The three headline metrics are the course's privacy/utility metrics
(original identity accuracy, anonymous-image original-identity accuracy,
expression consistency). Method rows are filled by ``evaluation evaluate`` as
the anonymisation modules deliver their outputs; the controls here only prove
the table and the evaluator work.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .classifiers import IdentityClassifier
from .config import PREPROCESSING_ID, REPO_ROOT, TTA_MODES, asset_fingerprints
from .images import _normalise, load_expression_image
from .models import ExpressionClassifier
from .protocol import load_manifest
from .provenance import portable_path, utc_now_iso


def _write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _portable(value):
    """Recursively make absolute repo paths relative for committed reports."""
    root = str(REPO_ROOT.resolve())
    if isinstance(value, dict):
        return {key: _portable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_portable(item) for item in value]
    if isinstance(value, str):
        if value.startswith(root):
            return portable_path(value) if value != root else "."
        return value.replace("\\", "/") if ("\\" in value and ":" not in value) else value
    return value


# --------------------------------------------------------------------------- #
# 1. Data splits
# --------------------------------------------------------------------------- #
def export_splits(datasets_root: Path, out_dir: Path) -> dict:
    fer = load_manifest(Path(datasets_root) / "fer2013_test" / "manifest.json")
    pins = load_manifest(Path(datasets_root) / "pins_subset" / "manifest.json")
    train = [row for row in pins if row.get("split") == "train" and row.get("status") == "ok"]
    test = [row for row in pins if row.get("split") == "test" and row.get("status") == "ok"]

    fer_rows = [
        {
            "sample_id": row["sample_id"],
            "label": row["label"],
            "label_name": row["label_name"],
            "usage": row.get("usage", "PrivateTest"),
            "sha256": row.get("sha256", ""),
        }
        for row in fer
    ]
    _write_csv(
        out_dir / "data_splits" / "fer2013_test_split.csv",
        fer_rows,
        ["sample_id", "label", "label_name", "usage", "sha256"],
    )

    pins_rows = [
        {
            "sample_id": row["sample_id"],
            "label": row["label"],
            "split": row["split"],
            "sha256": row.get("sha256", ""),
            "source_path": row.get("source_path", ""),
            "path": row.get("path", ""),
        }
        for row in pins
        if row.get("status") == "ok"
    ]
    _write_csv(
        out_dir / "data_splits" / "pins_subset_split.csv",
        pins_rows,
        ["sample_id", "label", "split", "sha256", "source_path", "path"],
    )

    fer_counts: dict[str, int] = {}
    for row in fer:
        fer_counts[row["label_name"]] = fer_counts.get(row["label_name"], 0) + 1
    summary = {
        "created_utc": utc_now_iso(),
        "fer2013": {
            "split": "PrivateTest (official FER-2013 test split)",
            "n": len(fer),
            "class_order_in_csv": ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"],
            "class_counts": dict(sorted(fer_counts.items())),
            "note": (
                "FER-2013 CSV integers do NOT match the expression model's id2label order; "
                "label_name is the authoritative field for scoring."
            ),
        },
        "pins_subset": {
            "source": "https://huggingface.co/datasets/AI-Solutions-KK/face_recognition_dataset",
            "sampling": "20 per identity, seed 2026, 15 train + 5 test per identity, 105 identities",
            "n_total": len(pins_rows),
            "n_train": len(train),
            "n_test": len(test),
            "n_classes": len({row["label"] for row in pins_rows}),
            "split_rule": "per-identity shuffled, first 15 -> train, last 5 -> test",
            "note": "public Pins-format mirror subset, not the complete Pins benchmark",
        },
    }
    (out_dir / "data_splits" / "split_summary.json").write_text(
        json.dumps(_portable(summary), indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary


# --------------------------------------------------------------------------- #
# 2. Model information
# --------------------------------------------------------------------------- #
def export_model_info(verification_dir: Path, out_dir: Path) -> dict:
    verification = json.loads((verification_dir / "verification.json").read_text(encoding="utf-8"))
    classes_file = verification_dir / "identity" / "classifier" / "classes.json"
    classifier_card = json.loads(classes_file.read_text(encoding="utf-8")) if classes_file.is_file() else None
    identity = verification.get("identity", {})
    expression = verification.get("expression", {})
    info = {
        "created_utc": utc_now_iso(),
        "preprocessing": PREPROCESSING_ID,
        "tta_modes_supported": list(TTA_MODES),
        "assets": asset_fingerprints(),
        "expression": {
            "model": "ViT-B/16 fine-tuned on FER-2013 (trpakov/vit-face-expression)",
            "weights_file": "models/pretrained/evaluation/emotion.onnx",
            "weights_sha256": verification.get("expression", {}).get("model", {}).get("weights", {}).get("sha256"),
            "class_order": expression.get("model", {}).get("class_order"),
            "class_order_source": "config.json id2label",
            "dataset_label_order": ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"],
            "class_order_warning": (
                "FER-2013 CSV order is not the model's class order. Scoring maps by label_name; "
                "using the raw CSV integer as a model index silently mislabels sad/surprise/neutral."
            ),
            "input": "224x224 RGB, bilinear, mean=std=0.5",
            "tta": "optional horizontal flip averaging (none | hflip)",
        },
        "identity": {
            "backbone": "OpenCV SFace 2021dec (128-d, L2-normalised)",
            "detector": "YuNet 2023mar (largest face, max side 640)",
            "alignment": "SFace alignCrop 112x112",
            "classifier": classifier_card,
            "classifier_file": "outputs/evaluation/verification/identity/classifier (regenerated locally)",
            "hypothesis": "closed-set classification over 105 trained identities; not open-set identification",
        },
        "verification": {
            "identity_accuracy": identity.get("accuracy"),
            "identity_macro_f1": identity.get("macro_f1"),
            "identity_eer": identity.get("verification", {}).get("eer"),
            "identity_auc": identity.get("verification", {}).get("auc"),
            "identity_tar_at_far_1e3": identity.get("verification", {}).get("tar_at_far_1e3"),
            "identity_train_test_hash_overlap": identity.get("dataset", {}).get("exact_train_test_hash_overlap"),
            "expression_accuracy": expression.get("results", {}).get("none", {}).get("accuracy"),
            "expression_macro_f1": expression.get("results", {}).get("none", {}).get("macro_f1"),
            "expression_ece": expression.get("results", {}).get("none", {}).get("ece"),
            "expression_tta": expression.get("tta_comparison"),
            "gates_passed": verification.get("passed"),
        },
        "limits": [
            "Identity accuracy is closed-set over the trained identity list.",
            "Pins subset is a public mirror subset, not the full Pins benchmark.",
            "Expression model is third-party pre-trained weights; its FER-2013 training split was not audited.",
            "Cosine similarity is not a probability or an accuracy.",
        ],
    }
    (out_dir / "model_info.json").write_text(
        json.dumps(_portable(info), indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return info


# --------------------------------------------------------------------------- #
# 3. Per-image predictions
# --------------------------------------------------------------------------- #
def export_identity_predictions(verification_dir: Path, datasets_root: Path, out_dir: Path) -> dict:
    payload = np.load(verification_dir / "identity" / "test_embeddings.npz", allow_pickle=False)
    cache = {str(key): vector for key, vector in zip(payload["keys"].tolist(), payload["vectors"])}
    classifier = IdentityClassifier.load(verification_dir / "identity" / "classifier")
    manifest = load_manifest(Path(datasets_root) / "pins_subset" / "manifest.json")
    test = [row for row in manifest if row.get("split") == "test" and row.get("status") == "ok"]
    rows = []
    missing = 0
    for row in test:
        vector = cache.get(str(row.get("sha256")))
        if vector is None:
            missing += 1
            continue
        prediction = classifier.predict(vector[None])[0]
        scores = np.sort(classifier.decision_scores(vector[None])[0])[::-1]
        margin = float(scores[0] - scores[1]) if len(scores) > 1 else None
        rows.append(
            {
                "sample_id": row["sample_id"],
                "true_identity": row["label"],
                "prediction": prediction,
                "correct": prediction == row["label"],
                "decision_margin": round(margin, 6) if margin is not None else "",
                "sha256": row.get("sha256", ""),
            }
        )
    _write_csv(
        out_dir / "per_image" / "identity_test_predictions.csv",
        rows,
        ["sample_id", "true_identity", "prediction", "correct", "decision_margin", "sha256"],
    )
    correct = sum(1 for row in rows if row["correct"])
    return {"n": len(rows), "correct": correct, "missing_embedding": missing}


def export_expression_predictions(datasets_root: Path, out_dir: Path, batch_size: int = 16) -> dict:
    manifest = load_manifest(Path(datasets_root) / "fer2013_test" / "manifest.json")
    classifier = ExpressionClassifier(threads=8)
    classes = list(classifier.class_order)
    rows = []
    tensors: list[np.ndarray] = []
    pending: list[dict] = []

    def flush():
        if not tensors:
            return
        for row, result in zip(pending, classifier.predict_batch(tensors, "none")):
            probabilities = {f"prob_{name}": round(value, 6) for name, value in zip(classes, result.probabilities)}
            rows.append(
                {
                    "sample_id": row["sample_id"],
                    "label": row["label"],
                    "label_name": row["label_name"],
                    "prediction": result.label,
                    "correct": result.label == row["label_name"],
                    "confidence": round(max(result.probabilities), 6),
                    **probabilities,
                }
            )
        tensors.clear()
        pending.clear()

    for row in manifest:
        image = load_expression_image(Path(row["path"]))
        rgb = np.ascontiguousarray(np.asarray(image)[:, :, ::-1])
        tensors.append(_normalise(rgb))
        pending.append(row)
        if len(tensors) >= batch_size:
            flush()
    flush()

    _write_csv(
        out_dir / "per_image" / "expression_test_predictions.csv",
        rows,
        ["sample_id", "label", "label_name", "prediction", "correct", "confidence"] + [f"prob_{name}" for name in classes],
    )
    correct = sum(1 for row in rows if row["correct"])
    return {"n": len(rows), "correct": correct, "class_order": classes}


# --------------------------------------------------------------------------- #
# 4. Three-metric summary
# --------------------------------------------------------------------------- #
def export_three_metrics(controls_summary: Path, out_dir: Path) -> dict:
    summary = json.loads(Path(controls_summary).read_text(encoding="utf-8"))
    rows = []
    for method, stats in summary.get("per_method", {}).items():
        identity = stats["identity"]
        expression = stats["expression"]
        rows.append(
            {
                "method": method,
                "config_id": "identity" if method == "control-copy" else "sigma-auto",
                "planned_pairs": stats["planned"],
                "valid_identity_pairs": identity["pairs_with_label_and_identity"],
                "original_identity_accuracy": identity["original_accuracy"]["rate"],
                "anonymous_identity_accuracy": identity["anonymous_accuracy"]["rate"],
                "expression_consistency": expression["consistency"]["rate"],
                "expression_pairs": expression["consistency"]["denominator"],
                "mean_identity_cosine": identity["cosine"]["mean"],
                "note": "sensitivity control, not an anonymisation method",
            }
        )
    _write_csv(
        out_dir / "three_metrics" / "three_metrics_controls.csv",
        rows,
        [
            "method",
            "config_id",
            "planned_pairs",
            "valid_identity_pairs",
            "original_identity_accuracy",
            "anonymous_identity_accuracy",
            "expression_consistency",
            "expression_pairs",
            "mean_identity_cosine",
            "note",
        ],
    )
    template_rows = []
    for method in ("simswap", "falco", "nullface"):
        template_rows.append(
            {
                "method": method,
                "config_id": "<fill>",
                "planned_pairs": "",
                "valid_identity_pairs": "",
                "original_identity_accuracy": "",
                "anonymous_identity_accuracy": "",
                "expression_consistency": "",
                "expression_pairs": "",
                "mean_identity_cosine": "",
                "note": "filled by `python -m evaluation evaluate` on the method manifest",
            }
        )
    _write_csv(
        out_dir / "three_metrics" / "three_metrics_template.csv",
        template_rows,
        list(rows[0].keys()),
    )

    lines = [
        "# 三项指标汇总表（隐私 / 效用）",
        "",
        "| 方法 | 配置 | 计划配对 | 有效身份配对 | 原图身份准确率 | 匿名图原身份识别率 | 表情一致率 | 表情分母 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        def pct(value):
            return "n/a" if value is None else f"{100 * value:.2f}%"

        lines.append(
            f"| {row['method']} | {row['config_id']} | {row['planned_pairs']} | {row['valid_identity_pairs']} | "
            f"{pct(row['original_identity_accuracy'])} | {pct(row['anonymous_identity_accuracy'])} | "
            f"{pct(row['expression_consistency'])} | {row['expression_pairs']} |"
        )
    lines += [
        "",
        "> 目前只有敏感性对照（copy / blur），用于证明评估器和表格正确，"
        "**不是** SimSwap/FALCO/NullFace 的方法结果。",
        "> 方法结果由 `python -m evaluation evaluate --manifest <方法清单>.json ...` 生成后，"
        "把 `per_method` 行补进 `three_metrics_template.csv`。",
        "",
        "指标口径：",
        "- 原图身份准确率 = 有标签且双脸可评估的原始图预测正确数 / 配对数；",
        "- 匿名图原身份识别率 = 同一批匿名图仍被识别为原身份的数 / 同一分母；",
        "- 表情一致率 = 原图与匿名图预测表情相同的对数 / 双侧都有预测的配对数。",
        "",
    ]
    (out_dir / "three_metrics" / "three_metrics.md").write_text("\n".join(lines), encoding="utf-8")
    return {"rows": len(rows)}


# --------------------------------------------------------------------------- #
def run(datasets_root: Path, verification_dir: Path, controls_summary: Path, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    splits = export_splits(datasets_root, out_dir)
    info = export_model_info(verification_dir, out_dir)
    identity = export_identity_predictions(verification_dir, datasets_root, out_dir)
    expression = export_expression_predictions(datasets_root, out_dir)
    metrics = export_three_metrics(controls_summary, out_dir)
    report = {
        "created_utc": utc_now_iso(),
        "splits": splits,
        "identity_predictions": identity,
        "expression_predictions": expression,
        "three_metrics": metrics,
        "gates_passed": info["verification"]["gates_passed"],
    }
    (out_dir / "deliverables.json").write_text(
        json.dumps(_portable(report), indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets-root", default=str(REPO_ROOT / "datasets"))
    parser.add_argument("--verification", default=str(REPO_ROOT / "outputs/evaluation/verification"))
    parser.add_argument("--controls", default=str(REPO_ROOT / "outputs/evaluation/controls/report/summary.json"))
    parser.add_argument("--out", default=str(REPO_ROOT / "outputs/evaluation/deliverables"))
    args = parser.parse_args(argv)
    report = run(Path(args.datasets_root), Path(args.verification), Path(args.controls), Path(args.out))
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
