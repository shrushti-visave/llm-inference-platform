# Operations runbook

## Scope

The free Colab runtime is an ephemeral, private demo environment. It does not provide an always-on public API. Start all model and gateway services on loopback in the same runtime. Do not create public tunnels for the demo. Download raw results before shutting down.

## Start a serving session

1. Open `notebooks/milestone2_colab.ipynb` in Colab and select a GPU runtime if one is available.
2. Record the actual `nvidia-smi` output. Do not assume the assigned GPU is a T4.
3. Run the notebook install and model-resolution cells. Save the exact model SHA it prints.
4. Start vLLM on `127.0.0.1:8000` with the recorded model SHA and flags. The supplied notebook uses FP16, `max_model_len=8192`, and `gpu_memory_utilization=0.85`.
5. Confirm `/health` and the streaming/non-streaming smoke requests.
6. Start the gateway on `127.0.0.1:8081` with `ALLOWED_MODELS` set to the server alias.
7. Confirm gateway liveness, readiness, and `/metrics` before running the workload.

## Run measurements

1. Generate the workload with the exact model SHA.
2. Run benchmarks and the quality suite against FP16 and preserve their raw JSONL files.
3. Stop the baseline server cleanly. Preserve the same vLLM version, model revision, GPU, and flags.
4. Install `vllm-bnb-plugin` while preserving the recorded vLLM version, then start the same model with `--quantization bitsandbytes`.
5. Repeat exactly the same workload and quality suite, using quantization labels in the manifests.
6. Run analysis and quality comparison only after both matching raw runs have completed.
7. Download all raw outputs, generated reports, server logs, and version information before ending the runtime.

## Shutdown

- Stop the benchmark client.
- Stop the gateway and allow active streams to finish; Uvicorn is configured with a 30-second graceful timeout.
- Stop vLLM and confirm its process exits.
- Download artifacts and logs.
- End the Colab runtime to release its temporary GPU allocation.

## Optional Docker Compose path

The Compose scaffold is not tested. On a Linux/NVIDIA or Docker Desktop host with working GPU passthrough, copy `.env.example` to `.env`, replace all `SET_*` values with tested image tags/model SHA/passwords, then run `docker compose config` before `docker compose up -d --build`. Confirm each service with `docker compose ps`, gateway `/health/ready`, and the Prometheus targets page. The published gateway and monitoring ports bind to loopback. Shut down with `docker compose down`; model and monitoring data volumes are retained unless explicitly removed.

## Troubleshooting

| Symptom | Check | Action |
|---|---|---|
| No GPU assigned | `nvidia-smi` in the runtime | Select GPU runtime if available; free availability is not guaranteed. Do not record a CPU run as a GPU result. |
| vLLM startup fails | `/content/vllm-server.log`, Python and vLLM versions, GPU name/VRAM | Preserve the log; reduce concurrency first. Do not silently change model revision or quantization mid-run. |
| CUDA out of memory | Current server process, context length, concurrent requests, GPU memory samples | Stop the run, record the failed configuration, then run a separate smaller-context/lower-concurrency configuration. |
| Gateway readiness is 503 | `VLLM_URL`, server health endpoint, server log | Start vLLM first and verify `http://127.0.0.1:8000/health`. |
| Gateway returns 429 | `MAX_INFLIGHT` and benchmark concurrency | This is bounded backpressure. Record the rejection rate; don’t remove the cap for a controlled run. |
| Gateway returns 413 | Body size and input character limits | Shorten the input for a separate workload case; do not change limits halfway through a comparison. |
| Quantized startup fails | vLLM/plugin/bitsandbytes versions and server log | Preserve the failure details. Verify plugin compatibility against the installed vLLM; do not substitute a different quantizer without labeling a new experiment. |
| Colab disconnects | Runtime status and saved files | Treat the run as interrupted. Keep partial raw output marked incomplete and rerun the full cell after restart. |
| Prometheus has no targets | Prometheus target page and same-host ports 8000/8081 | Confirm both `/metrics` endpoints and that Prometheus shares the runtime/network namespace. |

## Data and secrets

The gateway does not log request contents. Keep API keys in environment variables, not notebooks or Git. Metrics labels use bounded model aliases. The current local demo defaults to no gateway API key and loopback binding; set `GATEWAY_API_KEY` and use TLS before any trusted-network deployment.
