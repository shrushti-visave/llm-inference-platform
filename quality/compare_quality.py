"""Compare two quality JSONL runs only when model and dataset are identical."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def load(path: Path) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    manifests = [row for row in records if row.get("record_type") == "manifest"]
    cases = {row["case_id"]: row for row in records if row.get("record_type") == "quality_case"}
    if len(manifests) != 1 or not cases:
        raise ValueError(f"{path} must contain one manifest and quality case records")
    return manifests[0], cases


def compare(baseline_path: Path, quantized_path: Path) -> dict[str, Any]:
    baseline_manifest, baseline = load(baseline_path)
    quant_manifest, quantized = load(quantized_path)
    for key in ("model_id", "model_revision", "dataset_sha256"):
        if baseline_manifest.get(key) != quant_manifest.get(key):
            raise ValueError(f"cannot compare runs: {key} differs")
    if baseline_manifest.get("label") == quant_manifest.get("label"):
        raise ValueError("run labels must differ so the comparison identifies two configurations")
    if set(baseline) != set(quantized):
        raise ValueError("cannot compare runs: quality case IDs differ")
    baseline_score = sum(row["exact_match"] for row in baseline.values()) / len(baseline)
    quant_score = sum(row["exact_match"] for row in quantized.values()) / len(quantized)
    diffs = []
    for case_id in sorted(baseline):
        left, right = baseline[case_id], quantized[case_id]
        if left["exact_match"] != right["exact_match"]:
            diffs.append({"case_id": case_id, "baseline": left["exact_match"], "quantized": right["exact_match"]})
    return {
        "model_id": baseline_manifest["model_id"],
        "model_revision": baseline_manifest["model_revision"],
        "dataset_sha256": baseline_manifest["dataset_sha256"],
        "baseline_label": baseline_manifest["label"],
        "quantized_label": quant_manifest["label"],
        "cases": len(baseline),
        "baseline_exact_match_accuracy": baseline_score,
        "quantized_exact_match_accuracy": quant_score,
        "accuracy_delta_quantized_minus_baseline": quant_score - baseline_score,
        "changed_cases": diffs,
        "interpretation": "Small curated exact-answer suite; not a general language quality score.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("quantized", type=Path)
    parser.add_argument("--output", type=Path, default=Path("artifacts/quality-comparison.json"))
    args = parser.parse_args()
    report = compare(args.baseline, args.quantized)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
