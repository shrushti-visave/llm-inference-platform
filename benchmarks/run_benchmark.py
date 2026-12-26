"""Small reproducible streaming benchmark client for a local vLLM endpoint.

Run inside the same temporary Colab runtime as vLLM. It writes a manifest and
one JSONL record per request; it never writes prompts or generated text.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import platform
import subprocess
import threading
import time
import uuid
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import requests
from transformers import AutoTokenizer


def package_version(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def gpu_inventory() -> str | None:
    try:
        return subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            text=True,
            stderr=subprocess.STDOUT,
            timeout=10,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def chat_input_tokens(tokenizer: Any, messages: list[dict[str, str]]) -> int:
    return len(tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True))


def gpu_sampler(stop_event: threading.Event, samples: list[dict[str, Any]], run_t0: float, interval: float) -> None:
    """Collect lightweight nvidia-smi samples without blocking request workers."""
    query = ["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used,power.draw", "--format=csv,noheader,nounits"]
    while not stop_event.is_set():
        try:
            result = subprocess.run(query, capture_output=True, text=True, timeout=5, check=True)
            for line in result.stdout.splitlines():
                fields = [field.strip() for field in line.split(",")]
                if len(fields) != 4:
                    continue
                def number(value: str) -> float | None:
                    try:
                        return float(value)
                    except ValueError:
                        return None
                samples.append({
                    "record_type": "gpu_sample",
                    "elapsed_seconds": time.perf_counter() - run_t0,
                    "gpu_index": fields[0],
                    "gpu_utilization_percent": number(fields[1]),
                    "gpu_memory_used_mib": number(fields[2]),
                    "gpu_power_draw_w": number(fields[3]),
                })
        except (OSError, subprocess.SubprocessError):
            pass
        stop_event.wait(interval)


def one_request(
    *, base_url: str, model: str, case: dict[str, Any], tokenizer: Any,
    run_id: str, concurrency: int, repetition: int, warmup: bool, timeout: float,
    run_t0: float,
) -> dict[str, Any]:
    messages = case["messages"]
    prompt_fingerprint = hashlib.sha256(
        json.dumps(messages, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()
    input_tokens = chat_input_tokens(tokenizer, messages)
    request_id = str(uuid.uuid4())
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": int(case["max_tokens"]),
        "min_tokens": int(case["max_tokens"]),
        "ignore_eos": True,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    started = time.perf_counter()
    started_elapsed = started - run_t0
    first_content_at: float | None = None
    chunks = 0
    content_parts: list[str] = []
    status_code: int | None = None
    finish_reason: str | None = None
    output_tokens: int | None = None
    error: str | None = None
    try:
        with requests.post(
            base_url.rstrip("/") + "/v1/chat/completions",
            json=payload,
            headers={"X-Request-ID": request_id},
            stream=True,
            timeout=timeout,
        ) as response:
            status_code = response.status_code
            response.raise_for_status()
            for line in response.iter_lines(decode_unicode=True):
                if not line or not line.startswith("data: "):
                    continue
                data = line[6:]
                if data == "[DONE]":
                    break
                event = json.loads(data)
                if event.get("usage"):
                    output_tokens = event["usage"].get("completion_tokens", output_tokens)
                choices = event.get("choices") or []
                if not choices:
                    continue
                choice = choices[0]
                if choice.get("finish_reason"):
                    finish_reason = choice["finish_reason"]
                text = (choice.get("delta") or {}).get("content")
                if text:
                    now = time.perf_counter()
                    if first_content_at is None:
                        first_content_at = now
                    chunks += 1
                    content_parts.append(text)
    except (requests.RequestException, ValueError, KeyError, TypeError) as exc:
        error = f"{type(exc).__name__}: {exc}"

    ended = time.perf_counter()
    ended_elapsed = ended - run_t0
    generated_text = "".join(content_parts)
    if not generated_text and error is None:
        error = "Empty streaming response"
    if output_tokens is None and generated_text:
        output_tokens = len(tokenizer.encode(generated_text, add_special_tokens=False))
    if output_tokens is not None and output_tokens != int(case["max_tokens"]):
        error = f"Expected {int(case['max_tokens'])} generated tokens, received {output_tokens}"
    ttft = first_content_at - started if first_content_at is not None else None
    e2e = ended - started
    tpot = (e2e - ttft) / (output_tokens - 1) if ttft is not None and output_tokens and output_tokens > 1 else None
    return {
        "record_type": "request",
        "run_id": run_id,
        "request_id": request_id,
        "case_id": case["case_id"],
        "prompt_family": case.get("prompt_family", "unspecified"),
        "prompt_sha256": prompt_fingerprint,
        "input_tokens_estimate": input_tokens,
        "max_output_tokens": int(case["max_tokens"]),
        "output_tokens": output_tokens,
        "concurrency": concurrency,
        "repetition": repetition,
        "warmup": warmup,
        "status_code": status_code,
        "finish_reason": finish_reason,
        "stream_chunks_with_text": chunks,
        "ttft_seconds": ttft,
        "tpot_seconds": tpot,
        "end_to_end_seconds": e2e,
        "started_elapsed_seconds": started_elapsed,
        "ended_elapsed_seconds": ended_elapsed,
        "error": error,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", default="qwen-1.5b-instruct")
    parser.add_argument("--tokenizer", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--revision", required=True, help="Exact Hugging Face commit SHA")
    parser.add_argument("--workload", type=Path, default=Path("benchmarks/workload.jsonl"))
    parser.add_argument("--concurrency", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--warmups", type=int, default=4)
    parser.add_argument("--repetitions", type=int, default=4)
    parser.add_argument("--timeout", type=float, default=180)
    parser.add_argument("--gpu-sample-interval", type=float, default=0.5)
    parser.add_argument("--quantization", choices=["none", "bitsandbytes-4bit"], default="none")
    parser.add_argument("--output", type=Path, default=Path("artifacts/benchmark.jsonl"))
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.warmups < 0 or args.repetitions < 1 or any(value < 1 for value in args.concurrency):
        raise SystemExit("warmups must be >= 0; repetitions and concurrency must be >= 1")
    if args.repetitions < max(args.concurrency):
        raise SystemExit("repetitions must be at least the highest concurrency so each measured cell can reach that level")
    if args.gpu_sample_interval <= 0:
        raise SystemExit("gpu-sample-interval must be positive")
    cases = [json.loads(line) for line in args.workload.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not cases:
        raise SystemExit("workload has no cases")
    for case in cases:
        if not {"case_id", "messages", "max_tokens"}.issubset(case):
            raise SystemExit("each workload row requires case_id, messages, and max_tokens")

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, revision=args.revision)
    for case in cases:
        expected = case.get("expected_input_tokens")
        actual = chat_input_tokens(tokenizer, case["messages"])
        if expected is not None and actual != int(expected):
            raise SystemExit(f"workload case {case['case_id']} declares {expected} input tokens but tokenizer renders {actual}")
    run_id = str(uuid.uuid4())
    run_t0 = time.perf_counter()
    gpu_samples: list[dict[str, Any]] = []
    stop_sampling = threading.Event()
    sampler = threading.Thread(target=gpu_sampler, args=(stop_sampling, gpu_samples, run_t0, args.gpu_sample_interval), daemon=True)
    sampler.start()
    manifest = {
        "record_type": "manifest",
        "run_id": run_id,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "model": args.model,
        "tokenizer": args.tokenizer,
        "revision": args.revision,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "gpu": gpu_inventory(),
        "vllm_version": package_version("vllm"),
        "vllm_bnb_plugin_version": package_version("vllm-bnb-plugin"),
        "bitsandbytes_version": package_version("bitsandbytes"),
        "torch_version": package_version("torch"),
        "concurrency_levels": args.concurrency,
        "warmups_per_case_per_concurrency": args.warmups,
        "repetitions_per_case_per_concurrency": args.repetitions,
        "serving_configuration": {
            "dtype": "half",
            "max_model_len": 8192,
            "gpu_memory_utilization": 0.85,
            "quantization": args.quantization,
            "quantization_config": "vllm-bnb-plugin defaults; versions recorded in manifest",
            "prefix_caching": "not explicitly configured",
        },
        "workload_path": str(args.workload),
        "workload_sha256": hashlib.sha256(args.workload.read_bytes()).hexdigest(),
        "cache_policy": "not explicitly controlled; report server configuration and run in a fresh session",
        "gpu_sampling_interval_seconds": args.gpu_sample_interval,
    }
    records: list[dict[str, Any]] = [manifest]
    for concurrency in args.concurrency:
        for case in cases:
            for warmup, count in ((True, args.warmups), (False, args.repetitions)):
                with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
                    futures = [pool.submit(
                        one_request, base_url=args.base_url, model=args.model, case=case,
                        tokenizer=tokenizer, run_id=run_id, concurrency=concurrency,
                        repetition=i, warmup=warmup, timeout=args.timeout, run_t0=run_t0,
                    ) for i in range(count)]
                    # Each stage completes before the next, so warmups are discarded first.
                    cell = [future.result() for future in futures]
                records.extend(cell)
                if not warmup:
                    ok = sum(row["status_code"] == 200 and row["error"] is None for row in cell)
                    print(f"case={case['case_id']} concurrency={concurrency} completed={ok}/{len(cell)}")

    stop_sampling.set()
    sampler.join(timeout=10)
    records.extend(gpu_samples)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records), encoding="utf-8")
    failures = sum(row.get("record_type") == "request" and row.get("error") is not None for row in records)
    print(f"wrote {len(records) - 1} request records to {args.output}; failures={failures}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
