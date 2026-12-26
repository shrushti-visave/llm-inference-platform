# Architecture

## Deployment target

The development host is Windows. The serving experiment runs in a temporary, free Colab Linux GPU runtime because vLLM does not support native Windows. The current demo keeps every endpoint on loopback in that runtime. The free runtime is not an always-on production service; it may be unavailable or terminate, and artifacts must be downloaded before shutdown.

## Component view

```mermaid
flowchart LR
    IDE[Windows repository and editor] -->|upload source and workload| Runtime[Colab Linux GPU runtime]
    Runtime --> Gateway[FastAPI gateway :8081]
    Gateway --> Engine[vLLM OpenAI-compatible server :8000]
    Engine --> GPU[One assigned GPU]
    Client[Benchmark and quality clients] --> Gateway
    Engine --> Prom[Prometheus scrape endpoint]
    Gateway --> Prom
    GPU --> Telemetry[nvidia-smi sampler]
    Telemetry --> Prom
    Prom --> Grafana[Grafana dashboard]
    Client --> Raw[JSONL artifacts]
    Raw --> IDE
```

All services in the notebook demo share one runtime and communicate over loopback. The GPU type is not guaranteed by the free tier; record the actual device for each run and compare only matching hardware/configuration.

## Request lifecycle

```mermaid
sequenceDiagram
    participant C as Client
    participant G as FastAPI gateway
    participant V as vLLM
    participant S as Scheduler and KV cache
    participant GPU as GPU
    participant M as Metrics

    C->>G: Chat request, model alias, request ID
    G->>G: Authenticate if configured; check body, allow-list, token limits, capacity
    G->>V: Forward validated request and mapped model name
    V->>S: Tokenize and enqueue
    S->>GPU: Prefill prompt
    GPU-->>V: First generated token
    V-->>G: First SSE content chunk
    G-->>C: First SSE content chunk (TTFT observed)
    loop Decode
        S->>GPU: Decode next token(s), reusing KV cache
        GPU-->>V: Token(s)
        V-->>G: SSE chunk(s)
        G-->>C: SSE chunk(s)
    end
    V-->>G: Completion and usage
    G-->>C: Final stream event
    G->>M: Request, TTFT, token, status, and in-flight metrics
    GPU->>M: Periodic utilization, VRAM, and power sample
```

The gateway rejects excess concurrency with HTTP 429 instead of holding an unbounded queue. vLLM owns the internal scheduling, continuous batching, and KV-cache allocation. Prompt character caps at the gateway are an early bound; vLLM remains the exact tokenizer/context-length enforcement point.

## Serving and experiment boundaries

- The starter model is `Qwen/Qwen2.5-1.5B-Instruct`; the notebook resolves and prints an immutable Hub commit SHA. Use the same SHA for follow-up workload and quality runs. Its model card lists Apache-2.0.
- The baseline uses FP16. The planned comparison uses vLLM's in-flight BitsAndBytes 4-bit plugin, changing only quantization after recording the baseline environment.
- The benchmark client uses fixed JSONL prompts, warm-ups, repeated requests, exact rendered input token targets, fixed requested output token counts, and records actual output token counts.
- The quality evaluator uses a small original exact-answer suite. It is a controlled smoke-quality comparison, not a general measure of language quality.
- Prometheus scrapes vLLM and the gateway. Grafana configuration is provided. OpenTelemetry tracing is optional and activates only when an OTLP endpoint is configured.

## Technology choices

| Layer | Selected component | Role |
|---|---|---|
| Model/runtime | Hugging Face Hub, PyTorch, vLLM | Pinned model/tokenizer artifacts and GPU inference |
| Gateway | FastAPI, HTTPX | Model allow-list, request limits, overload behavior, streaming proxy |
| Benchmark | Python, requests, Transformers tokenizer | Controlled concurrency, token lengths, raw timing records |
| Quality check | Original exact-answer JSONL and evaluator | Detect changes on a small fixed task set |
| Metrics | Prometheus client, Prometheus, Grafana | Request/server/GPU visibility |
| Traces | OpenTelemetry FastAPI instrumentation and OTLP HTTP exporter | Optional request tracing |
| Local packaging | Python environment in Colab or Windows for client/docs | Docker is not required for the current free-runtime workflow |

## Current limits

The Colab process and GPU are ephemeral. It is suitable for a private notebook-based demo, not external API hosting. Model package installs are currently resolved at runtime and recorded in artifacts rather than pinned in a lockfile; the lockfile should be generated from a successful run before calling the result reproducible.
