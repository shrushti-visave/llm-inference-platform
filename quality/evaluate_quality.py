"""Run a small deterministic exact-answer quality suite against vLLM."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import re
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import requests


def answer_letter(text: str) -> str | None:
    match = re.match(r"^\s*([ABC])(?:\s|[.)]|$)", text.upper())
    return match.group(1) if match else None


def package_version(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def run_case(base_url: str, model: str, case: dict[str, Any], timeout: float) -> dict[str, Any]:
    try:
        response = requests.post(
            base_url.rstrip("/") + "/v1/chat/completions",
            json={"model": model, "messages": case["messages"], "temperature": 0, "max_tokens": 8},
            timeout=timeout,
        )
        response.raise_for_status()
        output = response.json()["choices"][0]["message"]["content"]
        predicted = answer_letter(output)
        return {
            "record_type": "quality_case", "case_id": case["case_id"],
            "category": case["category"], "expected": case["expected"],
            "predicted": predicted, "exact_match": predicted == case["expected"],
            "strict_letter_only": output.strip().upper() == case["expected"],
            "output_text": output, "status_code": response.status_code, "error": None,
        }
    except (requests.RequestException, KeyError, IndexError, TypeError, ValueError) as exc:
        return {
            "record_type": "quality_case", "case_id": case["case_id"],
            "category": case["category"], "expected": case["expected"],
            "predicted": None, "exact_match": False, "strict_letter_only": False,
            "output_text": None, "status_code": getattr(getattr(exc, "response", None), "status_code", None),
            "error": f"{type(exc).__name__}: {exc}",
        }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", default="qwen-1.5b-instruct")
    parser.add_argument("--model-id", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--revision", required=True)
    parser.add_argument("--quantization", choices=["none", "bitsandbytes-4bit"], required=True)
    parser.add_argument("--dataset", type=Path, default=Path("quality/quality_cases.jsonl"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--timeout", type=float, default=120)
    args = parser.parse_args()
    cases = [json.loads(line) for line in args.dataset.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not cases:
        raise SystemExit("quality dataset is empty")
    dataset_hash = hashlib.sha256(args.dataset.read_bytes()).hexdigest()
    manifest = {
        "record_type": "manifest", "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "label": args.quantization, "model": args.model, "model_id": args.model_id,
        "model_revision": args.revision, "dataset_sha256": dataset_hash,
        "python": platform.python_version(), "vllm_version": package_version("vllm"),
        "vllm_bnb_plugin_version": package_version("vllm-bnb-plugin"),
        "temperature": 0, "max_tokens": 8, "cases": len(cases),
    }
    rows = [run_case(args.base_url, args.model, case, args.timeout) for case in cases]
    passed = sum(row["exact_match"] for row in rows)
    summary = {
        "record_type": "summary", "cases": len(rows), "exact_matches": passed,
        "exact_match_accuracy": passed / len(rows),
        "strict_letter_only_count": sum(row["strict_letter_only"] for row in rows),
        "errors": sum(row["error"] is not None for row in rows),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in [manifest, *rows, summary]), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 1 if summary["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
