# Benchmark methodology

## Evidence policy

Do not publish a speedup, quality-parity claim, or capacity claim without raw results from matching controlled runs. No benchmark results are included in this repository yet.

## Record before each run

- Date and UTC start time.
- Actual GPU name, VRAM, driver, and runtime CUDA information.
- Host runtime and available system memory.
- vLLM, PyTorch, Transformers, gateway, benchmark, and quantization-plugin versions.
- Model ID, exact Hub commit SHA, tokenizer revision, license, and serving alias.
- vLLM flags: dtype, quantization, maximum model length, GPU-memory utilization, and prefix-cache setting.
- Workload SHA-256, warm-up count, repetition count, concurrency, and timeout.
- Free Colab runtime type and any restart or disconnect during a run.

## Controlled serving workload

`benchmarks/build_workload.py` creates deterministic synthetic chat inputs at 128, 1,024, and 4,096 rendered chat-template tokens. It checks the count against the tokenizer at the recorded model SHA and fails if it cannot make an exact case. The harness requests 64 generated tokens with `min_tokens=64`, `max_tokens=64`, and `ignore_eos=true`; it records actual output length and treats a mismatch as an error.

For each input length, run concurrency 1, 2, and 4. Finish warm-ups before measured requests. Use at least as many measured repetitions as the largest concurrency so a cell can reach its intended level. Temperature is zero. Run FP16 and 4-bit quantization separately on the same GPU and model SHA. Restart the engine between configurations and record all flags. The benchmark client and vLLM server must run in the same Colab runtime because the endpoint is bound to loopback.

The harness records a JSONL manifest and one request record per request. Warm-up records remain in the raw file but are marked and excluded by analysis. It also samples `nvidia-smi` every 0.5 seconds; short utilization or memory peaks between samples may be missed.

## Metric definitions

| Metric | Recorded definition |
|---|---|
| TTFT | Request start until first non-empty streamed content chunk |
| TPOT | `(end-to-end latency - TTFT) / (output tokens - 1)`; average estimate, not individual token timestamps |
| End-to-end latency | Request start until stream completion |
| Latency percentiles | Linear-interpolated P50/P95/P99 over successful measured requests |
| Request throughput | Successful requests divided by the measured cell's wall-clock makespan |
| Output-token throughput | Actual output tokens divided by the measured cell's wall-clock makespan |
| Error rate | Failed or invalid measured requests divided by measured requests |
| GPU utilization | Arithmetic mean and maximum of periodic samples overlapping the measured cell |
| GPU memory | Maximum sampled `memory.used` overlapping the measured cell |

`nvidia-smi` samples are observations, not allocator peaks. vLLM's own metrics and reported KV-cache settings should be retained alongside them.

## Quality comparison

The 10-case suite in `quality/quality_cases.jsonl` uses original short multiple-choice tasks. It reports first-letter exact match and strict one-letter format rate. Run the same suite against FP16 and quantized servers with the same model SHA and vLLM release. `compare_quality.py` checks matching model and dataset hashes. This small suite can reveal regressions on these cases only; it cannot establish general quality parity.

## Run commands

See `benchmarks/README.md` and `quality/README.md` for commands. Preserve raw JSONL, summary JSON, CSV, and chart outputs. Do not edit raw output after a run. If a runtime changes GPU, package versions, or model revision, start a separate run and do not combine its records with the previous configuration.

## Reproducibility gaps to close after the first successful session

1. Pin exact Python packages from the successful Colab runtime in a versioned lock file.
2. Promote the recorded model commit SHA into a checked-in run configuration.
3. Record prompt-cache state and all vLLM startup flags in every benchmark manifest.
4. Repeat each experiment cell multiple times and report across-run variability, not only request-level percentiles from one run.
5. Save actual artifacts and hardware details before making any performance comparison.
