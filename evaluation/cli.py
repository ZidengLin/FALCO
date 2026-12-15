"""Command line entry points for the shared evaluation stack.

Examples::

    python -m evaluation assets
    python -m evaluation verify --datasets-root datasets --out outputs/evaluation/verification
    python -m evaluation evaluate --manifest datasets/pairs/falco/manifest.json \\
        --classifier outputs/evaluation/verification/identity/classifier \\
        --out outputs/evaluation/falco --dataset pins --split test --tta none
    python -m evaluation parity --manifest datasets/pins_subset/manifest.json --limit 30 \\
        --out outputs/evaluation/parity
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .classifiers import IdentityClassifier
from .config import PREPROCESSING_ID, REPO_ROOT, asset_fingerprints
from .joint import JointEvaluator
from .legacy_parity import compare_paths, render_report as render_parity
from .models import ExpressionClassifier, IdentityEmbedder
from .prepare_data import fetch_fer, fetch_pins
from .protocol import load_manifest, validate_manifest
from .verify import run_verification


def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--out", required=True, help="output directory")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m evaluation", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    assets = sub.add_parser("assets", help="print the pinned model/asset fingerprints")
    assets.add_argument("--json", action="store_true")

    prepare = sub.add_parser("prepare", help="download FER-2013 / Pins evaluation data")
    prepare.add_argument("dataset", choices=["fer", "pins", "all"])
    prepare.add_argument("--datasets-root", default=str(REPO_ROOT / "datasets"))
    prepare.add_argument("--force", action="store_true")

    verify = sub.add_parser("verify", help="verify identity and expression models")
    _add_common(verify)
    verify.add_argument("--datasets-root", default=str(REPO_ROOT / "datasets"))
    verify.add_argument("--fer-manifest")
    verify.add_argument("--pins-manifest")
    verify.add_argument("--expression-max-images", type=int, default=None)
    verify.add_argument("--no-reuse", action="store_true", help="recompute even if stage results exist")

    evaluate = sub.add_parser("evaluate", help="method-agnostic paired evaluation")
    _add_common(evaluate)
    evaluate.add_argument("--manifest", required=True)
    evaluate.add_argument("--dataset", default=None)
    evaluate.add_argument("--split", default=None)
    evaluate.add_argument("--tta", choices=("none", "hflip"), default="none")
    evaluate.add_argument("--classifier", default=None, help="directory containing classes.json + classifier.pkl")
    evaluate.add_argument("--limit", type=int, default=None)
    evaluate.add_argument("--root", default=str(REPO_ROOT), help="root used to resolve relative paths")

    parity = sub.add_parser("parity", help="compare the new pipeline with the legacy scripts")
    _add_common(parity)
    parity.add_argument("--manifest", required=True)
    parity.add_argument("--limit", type=int, default=30)
    return parser


# --------------------------------------------------------------------------- #
def cmd_assets(args) -> int:
    payload = {
        "preprocessing": PREPROCESSING_ID,
        "assets": asset_fingerprints(),
    }
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


def cmd_prepare(args) -> int:
    root = Path(args.datasets_root)
    if args.dataset in ("fer", "all"):
        fetch_fer(root, force=args.force)
    if args.dataset in ("pins", "all"):
        fetch_pins(root, force=args.force)
    return 0


def _load_pins_split(path: Path) -> tuple[list[dict], list[dict]]:
    rows = load_manifest(path)
    ok = [row for row in rows if row.get("status") == "ok"]
    train = [row for row in ok if row.get("split") == "train"]
    test = [row for row in ok if row.get("split") == "test"]
    if not train or not test:
        raise SystemExit(f"{path}: expected rows with split 'train' and 'test'")
    return train, test


def cmd_verify(args) -> int:
    out = Path(args.out)
    datasets_root = Path(args.datasets_root)
    fer_path = Path(args.fer_manifest) if args.fer_manifest else datasets_root / "fer2013_test" / "manifest.json"
    pins_path = Path(args.pins_manifest) if args.pins_manifest else datasets_root / "pins_subset" / "manifest.json"
    for path in (fer_path, pins_path):
        if not path.is_file():
            raise SystemExit(f"missing manifest: {path} (run `python -m evaluation prepare all` first)")
    fer = load_manifest(fer_path)
    train, test = _load_pins_split(pins_path)
    result = run_verification(fer, train, test, out, reuse=not args.no_reuse)
    summary = {
        "passed": result["passed"],
        "expression_accuracy": result["expression"]["results"]["none"]["accuracy"]["rate"],
        "expression_passed": result["expression"]["gates"]["passed"],
        "identity_accuracy": result["identity"]["accuracy"]["rate"],
        "identity_eer": result["identity"]["verification"]["eer"],
        "identity_passed": result["identity"]["gates"]["passed"],
        "outputs": ["verification.json", "verification.md", "identity/classifier"],
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0 if result["passed"] else 1


def cmd_evaluate(args) -> int:
    records = load_manifest(Path(args.manifest))
    if args.limit:
        records = records[: args.limit]
    root = Path(args.root)
    problems = validate_manifest(records, root=root, require_files=False)
    if problems:
        print("Manifest problems:", file=sys.stderr)
        for problem in problems[:50]:
            print(f"  - {problem}", file=sys.stderr)
        return 2
    classifier = IdentityClassifier.load(Path(args.classifier)) if args.classifier else None
    evaluator = JointEvaluator(
        embedder=IdentityEmbedder(),
        expression=ExpressionClassifier(),
        classifier=classifier,
        tta=args.tta,
        root=root,
    )
    summary = evaluator.evaluate(records, Path(args.out), dataset=args.dataset, split=args.split)
    overall = summary["overall"]
    print(
        json.dumps(
            {
                "planned": overall["planned"],
                "decoded_pairs": overall["decoded_pairs"],
                "expression_consistency": overall["expression"]["consistency"]["rate"],
                "identity_original_accuracy": overall["identity"]["original_accuracy"]["rate"],
                "identity_anonymous_accuracy": overall["identity"]["anonymous_accuracy"]["rate"],
                "out": str(Path(args.out)),
            },
            indent=2,
        )
    )
    return 0


def cmd_parity(args) -> int:
    rows = load_manifest(Path(args.manifest))
    paths = []
    for row in rows:
        if row.get("status", "ok") != "ok":
            continue
        candidate = Path(row.get("path") or "")
        if candidate.is_file():
            paths.append(candidate)
        if len(paths) >= args.limit:
            break
    if not paths:
        raise SystemExit("no usable image paths in manifest")
    result = compare_paths(paths)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "parity.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "parity.md").write_text(render_parity(result), encoding="utf-8")
    print(json.dumps({"passed": result["passed"], "n_images": result["n_images"], "out": str(out)}, indent=2))
    return 0 if result["passed"] else 1


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    handlers = {
        "assets": cmd_assets,
        "prepare": cmd_prepare,
        "verify": cmd_verify,
        "evaluate": cmd_evaluate,
        "parity": cmd_parity,
    }
    return handlers[args.command](args)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
