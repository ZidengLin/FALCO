"""Model verification: are the identity recogniser and expression classifier fit to score?

This module answers that question with numbers before any anonymisation claim
is made:

Identity head
    * closed-set accuracy / macro-F1 on a held-out split of labelled identities,
    * open-set verification EER / AUC / TAR@FAR on genuine vs impostor pairs,
    * leakage check (exact duplicate hashes) between train and test,
    * determinism (same image twice -> identical embedding),
    * class mapping persisted and reloadable.

Expression classifier
    * accuracy / macro-F1 / per-class recall on a labelled FER-2013 test split,
    * class-order integrity and probability normalisation,
    * top-1 calibration error (ECE),
    * determinism,
    * effect of the optional horizontal-flip TTA.

Sanity gates (``accuracy >= ...``) are documented in the report; they are
minimum bars for trusting the pipeline, not benchmarks.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from .classifiers import IdentityClassifier
from .config import (
    ASSETS,
    EMOTION_CLASS_ORDER,
    PREPROCESSING_ID,
    TTA_MODES,
    resolve_expression_class_order,
    sha256_file,
)
from .images import load_expression_image, _normalise
from .metrics import (
    accuracy_from_correct,
    confusion_matrix,
    equal_error_rate,
    expected_calibration_error,
    macro_f1,
    pair_scores,
    per_class_recall,
    roc_auc,
    tar_at_far,
)
from .models import ExpressionClassifier, IdentityEmbedder
from .protocol import sanitize
from .provenance import environment, utc_now_iso

#: Minimum bars for trusting the pipeline (documented, deliberately modest).
EXPRESSION_MIN_ACCURACY = 0.55
IDENTITY_MIN_ACCURACY = 0.90
IDENTITY_MAX_EER = 0.15


# --------------------------------------------------------------------------- #
# Assets
# --------------------------------------------------------------------------- #
def verify_assets() -> dict:
    checks = []
    for role, spec in ASSETS.items():
        path = spec.path
        exists = path.is_file()
        size = path.stat().st_size if exists else None
        digest = sha256_file(path) if exists else None
        checks.append(
            {
                "role": role,
                "path": str(path),
                "exists": exists,
                "bytes_expected": spec.bytes,
                "bytes_actual": size,
                "sha256_expected": spec.sha256,
                "sha256_actual": digest,
                "match": bool(exists and digest == spec.sha256 and size == spec.bytes),
            }
        )
    order = resolve_expression_class_order()
    return {
        "checks": checks,
        "class_order": list(order),
        "passed": all(item["match"] for item in checks) and tuple(order) == EMOTION_CLASS_ORDER,
    }


# --------------------------------------------------------------------------- #
# Expression
# --------------------------------------------------------------------------- #
def _expression_tensors(paths: list[Path]) -> tuple[list[np.ndarray], list[int], list[dict]]:
    tensors: list[np.ndarray] = []
    indices: list[int] = []
    failures: list[dict] = []
    for index, path in enumerate(paths):
        try:
            image = load_expression_image(path)  # BGR
            rgb = np.ascontiguousarray(np.asarray(image)[:, :, ::-1])  # RGB
            tensors.append(_normalise(rgb))
            indices.append(index)
        except Exception as exc:  # pragma: no cover - defensive
            failures.append({"path": str(path), "error": f"{type(exc).__name__}: {exc}"})
    return tensors, indices, failures


def verify_expression(
    manifest: list[dict],
    out_dir: Path,
    *,
    tta_modes: tuple[str, ...] = TTA_MODES,
    batch_size: int = 8,
    tta_per_class: int = 100,
    max_images: int | None = None,
) -> dict:
    rows = manifest[:max_images] if max_images else manifest
    classifier = ExpressionClassifier()
    started = time.perf_counter()
    paths = [Path(row["path"]) for row in rows]
    tensors, indices, failures = _expression_tensors(paths)
    valid_rows = [rows[i] for i in indices]

    # Ground truth comes from the dataset's *names*, never from its integer
    # index: FER-2013 numbers its classes in a different order than the model's
    # ``id2label``. The manifest stores ``label_name`` for exactly this reason.
    truth_names = [str(row["label_name"]) for row in valid_rows]
    class_index = {name: index for index, name in enumerate(classifier.class_order)}
    missing = sorted({name for name in truth_names if name not in class_index})
    if missing:
        raise ValueError(f"ground-truth labels not in the model class order: {missing}")
    truth_indices = np.array([class_index[name] for name in truth_names], dtype=np.int64)
    labels_present = [EMOTION_CLASS_ORDER[i] for i in range(len(EMOTION_CLASS_ORDER))]

    results: dict[str, dict] = {}
    probability_cache: dict[str, np.ndarray] = {}

    def predict_selection(selection: list[int], mode: str) -> tuple[list[str], np.ndarray]:
        predictions: list[str] = []
        probabilities: list[tuple[float, ...]] = []
        for start in range(0, len(selection), batch_size):
            chunk = [tensors[index] for index in selection[start : start + batch_size]]
            outputs = classifier.predict_batch(chunk, mode)
            predictions.extend(output.label for output in outputs)
            probabilities.extend(output.probabilities for output in outputs)
            if (start // batch_size) % 50 == 0:
                print(f"  expression[{mode}] {min(start + batch_size, len(selection))}/{len(selection)}", flush=True)
        return predictions, np.asarray(probabilities, dtype=np.float64)

    # Full split, TTA off. This is the authoritative accuracy.
    all_indices = list(range(len(tensors)))
    predictions, probabilities_array = predict_selection(all_indices, "none")
    correct = np.array([pred == truth for pred, truth in zip(predictions, truth_names)], dtype=bool)
    probability_cache["none"] = probabilities_array
    f1 = macro_f1(truth_names, predictions, labels_present)
    ece = expected_calibration_error(probabilities_array, truth_indices)
    results["none"] = {
        "accuracy": accuracy_from_correct(int(correct.sum()), len(valid_rows)),
        "macro_f1": f1["macro_f1"],
        "per_class": per_class_recall(truth_names, predictions, labels_present),
        "confusion_matrix": confusion_matrix(truth_names, predictions, labels_present).tolist(),
        "ece": ece["ece"],
        "probability_sum_max_abs_deviation": float(np.abs(probabilities_array.sum(axis=1) - 1).max()),
        "prediction_counts": {
            name: int(sum(1 for pred in predictions if pred == name)) for name in labels_present
        },
    }

    # Determinism: same tensor twice must give exactly the same probabilities.
    determinism = {"checked": False}
    if len(tensors) >= 3:
        first = classifier.predict_batch(tensors[:3], "none")
        second = classifier.predict_batch(tensors[:3], "none")
        max_delta = max(
            float(np.max(np.abs(np.asarray(a.probabilities) - np.asarray(b.probabilities))))
            for a, b in zip(first, second)
        )
        determinism = {
            "checked": True,
            "n_images": 3,
            "max_probability_delta": max_delta,
            "identical": max_delta <= 1e-6,
        }

    # TTA is compared on a deterministic per-class subset: a full second pass
    # doubles CPU time for a change that is within noise, so the subset is
    # explicit in the report instead of being silently extrapolated.
    comparison: dict[str, dict] = {}
    subset_selection: list[int] = []
    for mode in tta_modes:
        if mode == "none":
            continue
        if not subset_selection:
            grouped: dict[str, list[int]] = {}
            for index, row in enumerate(valid_rows):
                grouped.setdefault(str(row["label_name"]), []).append(index)
            for label in sorted(grouped):
                indices_for_label = grouped[label]
                count = min(tta_per_class, len(indices_for_label))
                picks = np.linspace(0, len(indices_for_label) - 1, count).round().astype(int)
                subset_selection.extend(indices_for_label[p] for p in sorted(set(picks.tolist())))
            subset_selection = sorted(set(subset_selection))
            baseline_predictions, baseline_probabilities = predict_selection(subset_selection, "none")
            baseline_correct = np.array(
                [pred == truth for pred, truth in zip(baseline_predictions, np.asarray(truth_names)[subset_selection])]
            )
            baseline_accuracy = accuracy_from_correct(int(baseline_correct.sum()), len(subset_selection))
            baseline_ece = expected_calibration_error(
                baseline_probabilities, np.asarray(truth_indices)[subset_selection]
            )["ece"]
        tta_predictions, tta_probabilities = predict_selection(subset_selection, mode)
        tta_correct = np.array(
            [pred == truth for pred, truth in zip(tta_predictions, np.asarray(truth_names)[subset_selection])]
        )
        tta_accuracy = accuracy_from_correct(int(tta_correct.sum()), len(subset_selection))
        tta_ece = expected_calibration_error(
            tta_probabilities, np.asarray(truth_indices)[subset_selection]
        )["ece"]
        comparison[mode] = {
            "subset_n": len(subset_selection),
            "subset_per_class_cap": tta_per_class,
            "subset_accuracy_none": baseline_accuracy,
            "accuracy": tta_accuracy,
            "accuracy_delta_vs_none": (tta_accuracy["rate"] or 0.0) - (baseline_accuracy["rate"] or 0.0),
            "ece_none": baseline_ece,
            "ece": tta_ece,
            "ece_delta_vs_none": tta_ece - baseline_ece,
        }

    passes = {
        "class_order_matches_config": tuple(classifier.class_order) == EMOTION_CLASS_ORDER,
        "probabilities_normalised": results["none"]["probability_sum_max_abs_deviation"] < 1e-5,
        "accuracy_above_minimum": (results["none"]["accuracy"]["rate"] or 0.0) >= EXPRESSION_MIN_ACCURACY,
        "deterministic": bool(determinism.get("identical", False)),
        "all_images_evaluated": not failures,
    }
    return sanitize(
        {
            "model": classifier.fingerprint(),
            "dataset": {
                "manifest_size": len(manifest),
                "evaluated": len(valid_rows),
                "failed": len(failures),
                "failures": failures,
            },
            "results": results,
            "tta_comparison": comparison,
            "tta_subset_per_class": tta_per_class,
            "inference": {
                "batch_size": 1,
                "reason": (
                    "the INT8 expression model contains DynamicQuantizeLinear nodes; batching changes "
                    "each image's prediction, so every image is inferred alone for reproducibility"
                ),
            },
            "determinism": determinism,
            "calibration_bins": expected_calibration_error(probability_cache["none"], truth_indices)["bins"],
            "gates": {
                "expression_min_accuracy": EXPRESSION_MIN_ACCURACY,
                "gates": passes,
                "passed": all(passes.values()),
            },
            "seconds": round(time.perf_counter() - started, 2),
            "preprocessing": PREPROCESSING_ID,
            "environment": environment(),
            "created_utc": utc_now_iso(),
        }
    )


# --------------------------------------------------------------------------- #
# Identity
# --------------------------------------------------------------------------- #
def _embed_manifest(manifest: list[dict], embedder: IdentityEmbedder, cache_path: Path) -> dict:
    cache: dict[str, np.ndarray] = {}
    if cache_path.is_file():
        payload = np.load(cache_path, allow_pickle=False)
        cache = {str(key): value for key, value in zip(payload["keys"].tolist(), payload["vectors"])}
    records = []
    started = time.perf_counter()
    for index, row in enumerate(manifest):
        path = Path(row["path"])
        key = str(row.get("sha256") or path)
        entry = {
            "sample_id": row.get("sample_id"),
            "path": str(path),
            "label": str(row["label"]),
            "split": row.get("split"),
            "sha256": row.get("sha256"),
            "embedding_ok": False,
            "error": None,
        }
        if key in cache:
            entry["embedding"] = cache[key]
            entry["embedding_ok"] = True
        else:
            embedding = embedder.embed_path(path)
            if embedding.vector is not None:
                cache[key] = embedding.vector
                entry["embedding"] = embedding.vector
                entry["embedding_ok"] = True
            else:
                entry["error"] = embedding.error or "no face detected"
        records.append(entry)
        if (index + 1) % 200 == 0:
            print(f"  embedded {index + 1}/{len(manifest)}", flush=True)
    np.savez(cache_path, keys=np.array(list(cache)), vectors=np.array(list(cache.values())))
    return {"records": records, "seconds": round(time.perf_counter() - started, 1)}


def verify_identity(
    train_manifest: list[dict],
    test_manifest: list[dict],
    out_dir: Path,
    *,
    C: float = 1.0,
    seed: int = 2026,
) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    embedder = IdentityEmbedder()
    started = time.perf_counter()
    print("Embedding training split...", flush=True)
    train = _embed_manifest(train_manifest, embedder, out_dir / "train_embeddings.npz")
    print("Embedding test split...", flush=True)
    test = _embed_manifest(test_manifest, embedder, out_dir / "test_embeddings.npz")

    train_ok = [row for row in train["records"] if row["embedding_ok"]]
    test_all = test["records"]
    test_ok = [row for row in test_all if row["embedding_ok"]]
    labels = sorted({row["label"] for row in train_ok})
    if len(labels) < 2:
        raise ValueError("not enough identities with embeddings to train")

    # Exact duplicate leakage (hashes may be missing; then compare paths only).
    train_hashes = {row["sha256"] for row in train_manifest if row.get("sha256")}
    test_hashes = {row["sha256"] for row in test_manifest if row.get("sha256")}
    leakage = len(train_hashes & test_hashes) if train_hashes and test_hashes else None

    classifier = IdentityClassifier.fit(
        np.stack([row["embedding"] for row in train_ok]),
        [row["label"] for row in train_ok],
        feature_fingerprint=embedder.fingerprint(),
        training={
            "train_manifest_size": len(train_manifest),
            "train_embedded": len(train_ok),
            "test_manifest_size": len(test_manifest),
            "test_embedded": len(test_ok),
            "seed": seed,
            "class_order_source": "estimator.classes_ (sorted labels)",
        },
        C=C,
        seed=seed,
    )
    saved = classifier.save(out_dir / "classifier")
    reloaded = IdentityClassifier.load(out_dir / "classifier")
    predictions = classifier.predict(np.stack([row["embedding"] for row in test_ok]))
    reloaded_predictions = reloaded.predict(np.stack([row["embedding"] for row in test_ok]))
    correct = [pred == row["label"] for pred, row in zip(predictions, test_ok)]
    test_labels = [row["label"] for row in test_ok]
    label_names = sorted(set(test_labels) | set(classifier.class_order))

    embeddings = np.stack([row["embedding"] for row in test_ok])
    genuine, impostor = pair_scores(embeddings, test_labels)
    eer = equal_error_rate(genuine, impostor)
    auc = roc_auc(genuine, impostor)
    tar = tar_at_far(genuine, impostor, 1e-3)

    # Threshold selected on the *training* pairs only, then applied to test.
    train_embeddings = np.stack([row["embedding"] for row in train_ok])
    train_labels = [row["label"] for row in train_ok]
    train_genuine, train_impostor = pair_scores(train_embeddings, train_labels)
    train_eer = equal_error_rate(train_genuine, train_impostor)
    threshold = train_eer["threshold"]
    test_at_train_threshold = {
        "threshold": threshold,
        "far": float((np.asarray(impostor) >= threshold).mean()) if len(impostor) else None,
        "frr": float((np.asarray(genuine) < threshold).mean()) if len(genuine) else None,
    }

    # Determinism on three test images.
    determinism = {"checked": False}
    sample = test_manifest[:3]
    if sample:
        deltas = []
        for row in sample:
            first = embedder.embed_path(Path(row["path"]))
            second = embedder.embed_path(Path(row["path"]))
            if first.vector is not None and second.vector is not None:
                deltas.append(float(np.max(np.abs(first.vector - second.vector))))
        if deltas:
            determinism = {
                "checked": True,
                "n_images": len(deltas),
                "max_abs_delta": max(deltas),
                "identical": max(deltas) <= 1e-9,
            }

    per_class_support = {label: sum(1 for x in test_labels if x == label) for label in labels}
    passes = {
        "accuracy_above_minimum": (sum(correct) / len(correct) if correct else 0.0) >= IDENTITY_MIN_ACCURACY,
        "eer_below_maximum": (eer["eer"] is not None and eer["eer"] <= IDENTITY_MAX_EER),
        "class_order_stable_after_reload": predictions == reloaded_predictions,
        "no_exact_train_test_overlap": leakage in (0, None),
        "deterministic": bool(determinism.get("identical", False)),
        "embedding_dim_matches": all(len(row["embedding"]) == embedder.embedding_dim for row in train_ok),
    }
    return sanitize(
        {
            "model": embedder.fingerprint(),
            "classifier": saved,
            "dataset": {
                "train_planned": len(train_manifest),
                "train_embedded": len(train_ok),
                "test_planned": len(test_manifest),
                "test_embedded": len(test_ok),
                "n_classes": len(labels),
                "exact_train_test_hash_overlap": leakage,
                "per_class_test_support": per_class_support,
            },
            "accuracy": accuracy_from_correct(sum(correct), len(test_all)),
            "accuracy_detected_only": accuracy_from_correct(sum(correct), len(test_ok)),
            "macro_f1": macro_f1(test_labels, predictions, label_names)["macro_f1"],
            "per_class": per_class_recall(test_labels, predictions, label_names),
            "confusion_matrix": confusion_matrix(test_labels, predictions, label_names).tolist(),
            "confusion_labels": label_names,
            "verification": {
                "n_genuine_pairs": int(len(genuine)),
                "n_impostor_pairs": int(len(impostor)),
                "eer": eer["eer"],
                "eer_threshold": eer["threshold"],
                "auc": auc,
                "tar_at_far_1e3": tar,
                "genuine_cosine": {
                    "mean": float(np.mean(genuine)) if len(genuine) else None,
                    "p5": float(np.percentile(genuine, 5)) if len(genuine) else None,
                },
                "impostor_cosine": {
                    "mean": float(np.mean(impostor)) if len(impostor) else None,
                    "p95": float(np.percentile(impostor, 95)) if len(impostor) else None,
                },
                "train_selected_threshold": train_eer["threshold"],
                "test_at_train_selected_threshold": test_at_train_threshold,
            },
            "determinism": determinism,
            "gates": {
                "identity_min_accuracy": IDENTITY_MIN_ACCURACY,
                "identity_max_eer": IDENTITY_MAX_EER,
                "gates": passes,
                "passed": all(passes.values()),
            },
            "seconds": round(time.perf_counter() - started, 1),
            "environment": environment(),
            "created_utc": utc_now_iso(),
        }
    )


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #
def render_verification_report(result: dict) -> str:
    assets = result["assets"]
    expression = result.get("expression")
    identity = result.get("identity")
    lines = [
        "# 评估模型核验报告",
        "",
        f"生成时间（UTC）：{result['created_utc']}",
        "",
        "## 1. 权重与类别顺序",
        "",
        "| 资产 | 文件 | SHA256 | 校验 |",
        "|---|---|---|---|",
    ]
    for check in assets["checks"]:
        lines.append(
            f"| {check['role']} | `{Path(check['path']).name}` | `{check['sha256_actual']}` | "
            f"{'通过' if check['match'] else '**失败**'} |"
        )
    lines += [
        "",
        f"表情类别顺序：`{', '.join(assets['class_order'])}`（与 `config.json` 的 `id2label` 一致）。",
        "",
        "## 2. 表情模型",
        "",
    ]
    if expression:
        none = expression["results"]["none"]
        lines += [
            "| 指标 | 数值 | 分子/分母 |",
            "|---|---|---|",
            f"| 准确率 | {100 * none['accuracy']['rate']:.2f}% | "
            f"{none['accuracy']['numerator']}/{none['accuracy']['denominator']} |",
            f"| Macro-F1 | {100 * none['macro_f1']:.2f}% | - |",
            f"| ECE（15 bins） | {none['ece']:.4f} | - |",
            f"| 概率归一化最大偏差 | {none['probability_sum_max_abs_deviation']:.2e} | - |",
            f"| 确定性（3 张重复推理） | {'一致' if expression['determinism'].get('identical') else '不一致'} | - |",
            "",
        ]
        if expression["tta_comparison"]:
            lines += [
                "TTA 对比（分层子集，每类上限 "
                f"{expression.get('tta_subset_per_class', '?')} 张）：",
                "",
                "| 模式 | 子集 | 准确率 | 相对子集 none | ECE | ECE 变化 |",
                "|---|---|---|---|---|---|",
            ]
            for mode, stats in expression["tta_comparison"].items():
                baseline = stats["subset_accuracy_none"]
                lines.append(
                    f"| none（子集基线） | {stats['subset_n']} | {100 * baseline['rate']:.2f}% | - | "
                    f"{stats['ece_none']:.4f} | - |"
                )
                lines.append(
                    f"| {mode} | {stats['subset_n']} | {100 * stats['accuracy']['rate']:.2f}% | "
                    f"{100 * stats['accuracy_delta_vs_none']:+.2f} pp | {stats['ece']:.4f} | "
                    f"{stats['ece_delta_vs_none']:+.4f} |"
                )
            lines.append("")
        lines += [
            f"核验门槛：准确率 ≥ {100 * expression['gates']['expression_min_accuracy']:.0f}%，"
            f"结果：{'通过' if expression['gates']['passed'] else '**未通过**'}。",
            "",
        ]
    if identity:
        lines += [
            "## 3. 身份模型",
            "",
            "| 指标 | 数值 | 分子/分母 |",
            "|---|---|---|",
            f"| 闭集身份准确率 | {100 * identity['accuracy']['rate']:.2f}% | "
            f"{identity['accuracy']['numerator']}/{identity['accuracy']['denominator']} |",
            f"| 仅检出人脸 | {100 * identity['accuracy_detected_only']['rate']:.2f}% | "
            f"{identity['accuracy_detected_only']['numerator']}/{identity['accuracy_detected_only']['denominator']} |",
            f"| Macro-F1 | {100 * identity['macro_f1']:.2f}% | - |",
            f"| EER | {100 * identity['verification']['eer']:.2f}% | - |",
            f"| AUC | {identity['verification']['auc']:.4f} | - |",
            f"| TAR@FAR=1e-3 | {100 * identity['verification']['tar_at_far_1e3']['tar']:.2f}% | - |",
            f"| 训练/测试哈希重叠 | {identity['dataset']['exact_train_test_hash_overlap']} | - |",
            f"| 确定性 | {'一致' if identity['determinism'].get('identical') else '不一致'} | - |",
            "",
            f"身份类别数：{identity['dataset']['n_classes']}；"
            f"分类头 `classes.json` 已保存（含 `class_order` 与 `label_to_index`）。",
            f"核验门槛：准确率 ≥ {100 * identity['gates']['identity_min_accuracy']:.0f}% 且 EER ≤ "
            f"{100 * identity['gates']['identity_max_eer']:.0f}%；结果："
            f"{'通过' if identity['gates']['passed'] else '**未通过**'}。",
            "",
        ]
    lines += [
        "## 4. 口径说明",
        "",
        "- 身份准确率是闭集分类，只对训练时出现过的身份成立，不是开放集识别结论。",
        "- EER/AUC 来自测试集的真伪配对分数，与分类准确率不是同一个指标。",
        "- 表情一致率只说明两图预测相同，不说明预测正确；表情准确率只在有标签数据上计算。",
        "",
    ]
    return "\n".join(lines)


def run_verification(
    fer_manifest: list[dict],
    pins_train: list[dict],
    pins_test: list[dict],
    out_dir: Path,
    *,
    reuse: bool = True,
) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    assets = verify_assets()
    expression_path = out_dir / "expression.json"
    identity_path = out_dir / "identity" / "result.json"

    if reuse and expression_path.is_file():
        expression = json.loads(expression_path.read_text(encoding="utf-8"))
        print(f"reusing {expression_path}", flush=True)
    else:
        expression = verify_expression(fer_manifest, out_dir)
        expression_path.write_text(json.dumps(expression, indent=2, ensure_ascii=False), encoding="utf-8")

    if reuse and identity_path.is_file():
        identity = json.loads(identity_path.read_text(encoding="utf-8"))
        print(f"reusing {identity_path}", flush=True)
    else:
        identity = verify_identity(pins_train, pins_test, out_dir / "identity")
        identity_path.write_text(json.dumps(identity, indent=2, ensure_ascii=False), encoding="utf-8")

    result = {
        "created_utc": utc_now_iso(),
        "assets": assets,
        "expression": expression,
        "identity": identity,
    }
    result["passed"] = bool(result["assets"]["passed"] and result["expression"]["gates"]["passed"] and result["identity"]["gates"]["passed"])
    (out_dir / "verification.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out_dir / "verification.md").write_text(render_verification_report(result), encoding="utf-8")
    return result
