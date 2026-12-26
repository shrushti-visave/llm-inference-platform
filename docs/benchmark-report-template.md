# Benchmark report (template)

> Status: no measurements recorded. Replace this notice only after raw runs complete. Never fill fields with estimates or expected values.

## Run identity

- Date/time UTC:
- Runtime provider and free-tier/runtime type:
- GPU and VRAM:
- Driver/CUDA:
- Host RAM/CPU:
- Model and exact revision SHA:
- Model license:
- vLLM/PyTorch/Transformers/plugin versions:
- Workload SHA-256:
- Server flags/cache policy:

## Results

| Model configuration | Input tokens | Output tokens | Concurrency | Requests | Error rate | TTFT P50/P95/P99 | TPOT P50/P95/P99 | E2E P50/P95/P99 | Req/s | Output tok/s | Peak sampled VRAM | Mean sampled GPU util | Quality exact-match |
|---|---:|---:|---:|---:|---:|---|---|---|---:|---:|---:|---:|---:|
| Pending actual run | | | | | | | | | | | | | |

## Interpretation

- Compare only rows with identical GPU, model/tokenizer SHA, software versions, prompt/output workload, concurrency, and cache policy.
- State sample count, repetition count, and run-to-run variation.
- Explain the quality result on the supplied 10-case suite as a limited smoke check.
- State any OOM, timeout, restart, or failed request.
- Do not claim a configuration is faster or better unless matching raw results support it.

## Artifacts

- Raw benchmark JSONL:
- Analysis summary JSON:
- Metrics CSV:
- Charts:
- Quality run JSONL(s):
- Quality comparison JSON:
- Environment/version lock:
