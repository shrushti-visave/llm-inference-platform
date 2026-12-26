"""Aggregate benchmark JSONL and make comparison charts from measured data only."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any


def percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * p
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] * (upper - position) + ordered[upper] * (position - lower)


def analyze(records: list[dict[str, Any]]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    manifests = [row for row in records if row.get("record_type") == "manifest"]
    requests = [row for row in records if row.get("record_type") == "request" and not row.get("warmup", False)]
    samples = [row for row in records if row.get("record_type") == "gpu_sample"]
    if len(manifests) != 1:
        raise ValueError(f"expected exactly one manifest, found {len(manifests)}")
    groups: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for row in requests:
        groups[(row["case_id"], int(row["concurrency"]))].append(row)

    summary_rows: list[dict[str, Any]] = []
    for (case_id, concurrency), rows in sorted(groups.items()):
        successful = [r for r in rows if r.get("status_code") == 200 and not r.get("error")]
        def values(field: str) -> list[float]:
            return [float(r[field]) for r in successful if r.get(field) is not None]
        starts = [float(r["started_elapsed_seconds"]) for r in rows if r.get("started_elapsed_seconds") is not None]
        ends = [float(r["ended_elapsed_seconds"]) for r in rows if r.get("ended_elapsed_seconds") is not None]
        makespan = max(ends) - min(starts) if starts and ends and max(ends) > min(starts) else None
        in_window = [s for s in samples if starts and ends and min(starts) <= float(s["elapsed_seconds"]) <= max(ends)]
        outputs = sum(int(r.get("output_tokens") or 0) for r in successful)
        row = {
            "case_id": case_id,
            "prompt_family": rows[0].get("prompt_family"),
            "concurrency": concurrency,
            "requests_total": len(rows),
            "requests_successful": len(successful),
            "error_rate": (len(rows) - len(successful)) / len(rows) if rows else None,
            "makespan_seconds": makespan,
            "request_throughput_rps": len(successful) / makespan if makespan and successful else None,
            "output_tokens_per_second": outputs / makespan if makespan and successful else None,
            "ttft_p50_seconds": percentile(values("ttft_seconds"), 0.50),
            "ttft_p95_seconds": percentile(values("ttft_seconds"), 0.95),
            "ttft_p99_seconds": percentile(values("ttft_seconds"), 0.99),
            "tpot_p50_seconds": percentile(values("tpot_seconds"), 0.50),
            "tpot_p95_seconds": percentile(values("tpot_seconds"), 0.95),
            "tpot_p99_seconds": percentile(values("tpot_seconds"), 0.99),
            "e2e_p50_seconds": percentile(values("end_to_end_seconds"), 0.50),
            "e2e_p95_seconds": percentile(values("end_to_end_seconds"), 0.95),
            "e2e_p99_seconds": percentile(values("end_to_end_seconds"), 0.99),
            "gpu_utilization_mean_percent": statistics.fmean([float(s["gpu_utilization_percent"]) for s in in_window if s.get("gpu_utilization_percent") is not None]) if any(s.get("gpu_utilization_percent") is not None for s in in_window) else None,
            "gpu_utilization_peak_percent": max([float(s["gpu_utilization_percent"]) for s in in_window if s.get("gpu_utilization_percent") is not None], default=None),
            "gpu_memory_peak_mib": max([float(s["gpu_memory_used_mib"]) for s in in_window if s.get("gpu_memory_used_mib") is not None], default=None),
        }
        summary_rows.append(row)
    summary = {"manifest": manifests[0], "metrics": summary_rows}
    return summary, summary_rows


def make_charts(rows: list[dict[str, Any]], output_dir: Path) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise SystemExit("Install matplotlib before charting: python -m pip install matplotlib") from exc
    if not rows:
        raise SystemExit("No measured request records found")
    cases = sorted({str(row["case_id"]) for row in rows})
    levels = sorted({int(row["concurrency"]) for row in rows})
    fig, ax = plt.subplots(figsize=(10, 5))
    for case_id in cases:
        subset = {int(r["concurrency"]): r for r in rows if r["case_id"] == case_id}
        for metric, label in (("e2e_p50_seconds", "P50"), ("e2e_p95_seconds", "P95"), ("e2e_p99_seconds", "P99")):
            ax.plot(levels, [subset.get(level, {}).get(metric) for level in levels], marker="o", label=f"{case_id} {label}")
    ax.set_title("End-to-end latency percentiles")
    ax.set_ylabel("Seconds")
    ax.set_xlabel("Concurrency")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize="small")
    fig.tight_layout()
    fig.savefig(output_dir / "latency_percentiles.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    for case_id in cases:
        subset = sorted((r for r in rows if r["case_id"] == case_id), key=lambda r: r["concurrency"])
        ax.plot([r["concurrency"] for r in subset], [r["request_throughput_rps"] for r in subset], marker="o", label=case_id)
    ax.set_title("Request throughput by concurrency")
    ax.set_xlabel("Concurrency")
    ax.set_ylabel("Completed requests / second")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "request_throughput.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    for case_id in cases:
        subset = sorted((r for r in rows if r["case_id"] == case_id), key=lambda r: r["concurrency"])
        ax.plot([r["concurrency"] for r in subset], [r["output_tokens_per_second"] for r in subset], marker="o", label=case_id)
    ax.set_title("Output token throughput by concurrency")
    ax.set_xlabel("Concurrency")
    ax.set_ylabel("Output tokens / second")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "output_token_throughput.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    for case_id in cases:
        subset = sorted((r for r in rows if r["case_id"] == case_id), key=lambda r: r["concurrency"])
        ax.plot([r["concurrency"] for r in subset], [r["gpu_utilization_mean_percent"] for r in subset], marker="o", label=case_id)
    ax.set_title("Mean GPU utilization by concurrency")
    ax.set_xlabel("Concurrency")
    ax.set_ylabel("GPU utilization (%)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "gpu_utilization.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    for case_id in cases:
        subset = sorted((r for r in rows if r["case_id"] == case_id), key=lambda r: r["concurrency"])
        ax.plot([r["concurrency"] for r in subset], [r["gpu_memory_peak_mib"] for r in subset], marker="o", label=case_id)
    ax.set_title("Peak GPU memory by concurrency")
    ax.set_xlabel("Concurrency")
    ax.set_ylabel("MiB")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "gpu_memory_peak.png", dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/analysis"))
    args = parser.parse_args()
    records = [json.loads(line) for line in args.input.read_text(encoding="utf-8").splitlines() if line.strip()]
    summary, rows = analyze(records)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if rows:
        with (args.output_dir / "metrics.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        make_charts(rows, args.output_dir)
    print(f"Wrote analysis to {args.output_dir}; rows={len(rows)}")


if __name__ == "__main__":
    main()
