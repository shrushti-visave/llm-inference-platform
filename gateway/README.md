# FastAPI gateway

This gateway fronts one local vLLM OpenAI-compatible server. It keeps the inference engine private and provides an allow-list, request-size and output-token limits, bounded in-flight concurrency, request IDs, liveness/readiness probes, Prometheus metrics, and optional OpenTelemetry traces. It does not log prompts or completion bodies.

## Start in the same runtime as vLLM

```bash
python -m pip install -r gateway/requirements.txt
VLLM_URL=http://127.0.0.1:8000 \
ALLOWED_MODELS=qwen-1.5b-instruct \
MAX_INFLIGHT=4 \
python -m uvicorn gateway.app:app --host 127.0.0.1 --port 8081 --timeout-graceful-shutdown 30
```

Keep this bound to loopback in the Colab runtime. Do not use a public tunnel. For a private deployment on a trusted network, set `GATEWAY_API_KEY` and add a TLS-terminating reverse proxy before binding to a non-loopback interface. The gateway forwards `VLLM_API_KEY` to the engine when configured.

Optional model routing uses `MODEL_ROUTE_MAP` as JSON mapping external aliases to vLLM served names. If unset, each name in `ALLOWED_MODELS` maps to itself. Only aliases in the mapping can be submitted.

## Controls

| Setting | Default | Behavior |
|---|---:|---|
| `MAX_INFLIGHT` | 8 | Reject excess requests immediately with HTTP 429; no unbounded app queue |
| `RATE_LIMIT_PER_MINUTE` | 120 | Per bearer-token hash, or source IP when no key is configured; zero disables the limit |
| `MAX_BODY_BYTES` | 131072 | Reject oversized request bodies with HTTP 413 |
| `MAX_INPUT_CHARS` | 64000 | Bound user text characters; vLLM enforces the exact token/context limit |
| `MAX_OUTPUT_TOKENS` | 512 | Reject requests above this generation limit |
| `UPSTREAM_TIMEOUT_SECONDS` | 180 | Bound vLLM connection and read waits |
| `GATEWAY_API_KEY` | unset | When set, require `Authorization: Bearer ...` |

The admission limit is deliberately fail-fast. A concurrency rejection increments `inference_gateway_rejected_total{reason="overloaded"}`; rate rejections use `reason="rate_limited"` and include `Retry-After`. The in-memory rate counter is for this single-process demo and is not shared across multiple gateway workers. Client cancellation closes the upstream streaming response and releases the in-flight slot.

## Endpoints

- `GET /health/live`: gateway process is responding.
- `GET /health/ready`: vLLM `/health` is reachable.
- `POST /v1/chat/completions`: validated and routed OpenAI-compatible chat request.
- `GET /metrics`: Prometheus metrics.

Set `OTEL_EXPORTER_OTLP_ENDPOINT` to enable FastAPI tracing. The OTLP collector is optional; without the variable, tracing is not initialized.
