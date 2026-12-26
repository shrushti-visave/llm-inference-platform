# Benchmark harness (Milestone 3)

Run from the same temporary Linux runtime as the private vLLM server. This harness is for controlled streaming load measurements, not for public service hosting. Keep the server on loopback and save the resulting JSONL before the free Colab runtime ends.

## Workload and controls

`workload.jsonl` contains fixed chat messages and a fixed output length per case. The harness tokenizes each rendered chat prompt with the tokenizer pinned to the same model commit SHA. vLLM receives `max_tokens` and `min_tokens` set to the case length plus `ignore_eos=true`; a reported output length mismatch is recorded as an error.

For every prompt case and concurrency level, all warm-up requests finish before measured requests start. The measured cell submits at least as many requests as its concurrency setting. Temperature is zero. Runs record the model alias, tokenizer revision, software versions, GPU, serving settings, workload hash, and per-request results. Compare runs only when the recorded hardware and configuration match.

## Run

Upload `run_benchmark.py` and `workload.jsonl` into the Colab runtime (or clone the project if it has a remote). Use the exact model SHA printed by `milestone2_colab.ipynb`:

```bash
python benchmarks/run_benchmark.py \
  --revision YOUR_MODEL_COMMIT_SHA \
  --concurrency 1 2 4 \
  --warmups 4 \
  --repetitions 4 \
  --output artifacts/benchmark.jsonl
```

The script exits nonzero if a request fails or returns a different number of output tokens. Download `artifacts/benchmark.jsonl` before ending the runtime. Do not treat a run as valid if the server has restarted, a different GPU was assigned, or the manifest is missing.

## Raw record fields

The first JSONL record is a `manifest`: run ID, timestamp, model and SHA, package versions, GPU, workload hash, concurrency, repetitions, warm-ups, and serving settings. Each later `request` record includes case ID, prompt SHA-256 (not prompt text), tokenizer-derived input token count, requested and actual output tokens, concurrency, warm-up marker, HTTP status, TTFT, TPOT, end-to-end time, and error.

TTFT is measured from request start to the first non-empty streamed content chunk. TPOT is `(end-to-end latency - TTFT) / (output tokens - 1)`. This is an average per-token estimate from a streamed request, not a per-token timestamp trace. Warm-up records are retained and marked so analysis can exclude them. No performance result is published by this milestone.

## Milestone 4: context sweep, telemetry, and analysis

The workload builder creates synthetic prompts whose rendered chat-template lengths are exactly 128, 1,024, and 4,096 tokens for the pinned tokenizer. It fails rather than silently writing a prompt with a different count. The server must have `--max-model-len 8192`, as in `notebooks/milestone2_colab.ipynb`, to fit the long prompt plus generated output. The benchmark client samples GPU utilization, memory, and power with `nvidia-smi` while requests run; these are periodic samples, so peaks can be missed between samples.

```bash
python benchmarks/build_workload.py \
  --revision YOUR_MODEL_COMMIT_SHA \
  --input-tokens 128 1024 4096 \
  --output-tokens 64 \
  --output benchmarks/workload.jsonl

python benchmarks/run_benchmark.py \
  --revision YOUR_MODEL_COMMIT_SHA \
  --concurrency 1 2 4 \
  --warmups 4 \
  --repetitions 4 \
  --output artifacts/benchmark.jsonl

python -m pip install matplotlib
python benchmarks/analyze_results.py artifacts/benchmark.jsonl \
  --output-dir artifacts/analysis
```

The analysis excludes warm-ups, computes P50/P95/P99 latency, request and output-token throughput, error rate, and GPU telemetry summaries. It writes `summary.json`, `metrics.csv`, and charts. These outputs contain measured data only; do not compare different GPU types or software/model configurations as if they were controlled runs.

## Local checks

These checks do not need a GPU or Docker:

```powershell
python -m py_compile benchmarks/build_workload.py benchmarks/run_benchmark.py benchmarks/analyze_results.py quality/evaluate_quality.py quality/compare_quality.py gateway/app.py tests/test_analysis.py tests/test_quality.py tests/test_gateway.py
python -m unittest discover -s tests -p "test_*.py"
Get-Content notebooks/milestone2_colab.ipynb -Raw | ConvertFrom-Json | Out-Null
Get-Content observability/grafana/dashboards/inference-platform.json -Raw | ConvertFrom-Json | Out-Null
```

The runtime benchmark itself must run in the same Colab session as the loopback vLLM server. It is not a Windows-host benchmark.
