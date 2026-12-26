"""Small FastAPI gateway in front of one vLLM OpenAI-compatible server."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import os
import shutil
import time
import uuid
from collections import deque
from contextlib import asynccontextmanager
from typing import Any

import httpx
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, model_validator
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest


BACKEND_URL = os.getenv("VLLM_URL", "http://127.0.0.1:8000").rstrip("/")
API_KEY = os.getenv("GATEWAY_API_KEY", "")
_model_names = {item.strip() for item in os.getenv("ALLOWED_MODELS", "qwen-1.5b-instruct").split(",") if item.strip()}
MODEL_ROUTES = {name: name for name in _model_names}
if os.getenv("MODEL_ROUTE_MAP"):
    try:
        configured_routes = json.loads(os.environ["MODEL_ROUTE_MAP"])
        if not isinstance(configured_routes, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in configured_routes.items()):
            raise ValueError("MODEL_ROUTE_MAP must be a JSON object of alias-to-served-model strings")
        MODEL_ROUTES = configured_routes
    except (json.JSONDecodeError, ValueError) as exc:
        raise RuntimeError("invalid MODEL_ROUTE_MAP") from exc
MAX_OUTPUT_TOKENS = int(os.getenv("MAX_OUTPUT_TOKENS", "512"))
MAX_INPUT_CHARS = int(os.getenv("MAX_INPUT_CHARS", "64000"))
MAX_BODY_BYTES = int(os.getenv("MAX_BODY_BYTES", "131072"))
MAX_INFLIGHT = int(os.getenv("MAX_INFLIGHT", "8"))
UPSTREAM_TIMEOUT = float(os.getenv("UPSTREAM_TIMEOUT_SECONDS", "180"))
GPU_SAMPLE_INTERVAL = float(os.getenv("GPU_SAMPLE_INTERVAL_SECONDS", "2"))
RATE_LIMIT_PER_MINUTE = int(os.getenv("RATE_LIMIT_PER_MINUTE", "120"))
if MAX_INFLIGHT < 1 or MAX_BODY_BYTES < 1 or MAX_INPUT_CHARS < 1 or MAX_OUTPUT_TOKENS < 1 or GPU_SAMPLE_INTERVAL <= 0 or RATE_LIMIT_PER_MINUTE < 0:
    raise RuntimeError("gateway limits must be positive")

REQUESTS = Counter("inference_gateway_requests_total", "Gateway requests", ["model", "status"])
REQUEST_DURATION = Histogram("inference_gateway_request_duration_seconds", "Full request duration", ["model"])
STREAM_TTFT = Histogram("inference_gateway_stream_ttft_seconds", "Time to first non-empty stream chunk", ["model"])
OUTPUT_TOKENS = Counter("inference_gateway_output_tokens_total", "Generated output tokens", ["model"])
INFLIGHT = Gauge("inference_gateway_inflight_requests", "Requests currently being served")
REJECTED = Counter("inference_gateway_rejected_total", "Requests rejected by gateway", ["reason"])
GPU_UTIL = Gauge("inference_gateway_gpu_utilization_percent", "Latest nvidia-smi GPU utilization", ["gpu"])
GPU_MEMORY = Gauge("inference_gateway_gpu_memory_used_mib", "Latest nvidia-smi GPU memory used", ["gpu"])
GPU_POWER = Gauge("inference_gateway_gpu_power_draw_watts", "Latest nvidia-smi power draw", ["gpu"])
_rate_windows: dict[str, deque[float]] = {}


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")
    role: str = Field(min_length=1, max_length=32)
    content: str = Field(max_length=MAX_INPUT_CHARS)


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model: str = Field(min_length=1, max_length=128)
    messages: list[ChatMessage] = Field(min_length=1, max_length=64)
    max_tokens: int = Field(default=128, ge=1, le=MAX_OUTPUT_TOKENS)
    min_tokens: int | None = Field(default=None, ge=0, le=MAX_OUTPUT_TOKENS)
    ignore_eos: bool = False
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    stream: bool = False
    stream_options: dict[str, bool] | None = None

    @model_validator(mode="after")
    def min_tokens_cannot_exceed_max(self):
        if self.min_tokens is not None and self.min_tokens > self.max_tokens:
            raise ValueError("min_tokens cannot exceed max_tokens")
        return self


async def gpu_sampler(stop: asyncio.Event) -> None:
    while not stop.is_set():
        try:
            proc = await asyncio.create_subprocess_exec(
                "nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used,power.draw",
                "--format=csv,noheader,nounits", stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL,
            )
            stdout, _ = await asyncio.wait_for(proc.communicate(), timeout=5)
            for line in stdout.decode("utf-8", "replace").splitlines():
                fields = [item.strip() for item in line.split(",")]
                if len(fields) != 4:
                    continue
                gpu = fields[0]
                for metric, field in ((GPU_UTIL, fields[1]), (GPU_MEMORY, fields[2]), (GPU_POWER, fields[3])):
                    try:
                        metric.labels(gpu=gpu).set(float(field))
                    except ValueError:
                        pass
        except (OSError, asyncio.TimeoutError):
            pass
        try:
            await asyncio.wait_for(stop.wait(), timeout=GPU_SAMPLE_INTERVAL)
        except asyncio.TimeoutError:
            pass


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.http = httpx.AsyncClient(timeout=httpx.Timeout(UPSTREAM_TIMEOUT, connect=10.0))
    app.state.inflight = 0
    app.state.gpu_stop = asyncio.Event()
    app.state.gpu_task = None
    if shutil.which("nvidia-smi"):
        app.state.gpu_task = asyncio.create_task(gpu_sampler(app.state.gpu_stop))
    endpoint = os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT")
    if endpoint:
        try:
            from opentelemetry import trace
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
            from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
            from opentelemetry.sdk.resources import Resource
            from opentelemetry.sdk.trace import TracerProvider
            from opentelemetry.sdk.trace.export import BatchSpanProcessor

            provider = TracerProvider(resource=Resource.create({"service.name": "llm-inference-gateway"}))
            provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
            trace.set_tracer_provider(provider)
            FastAPIInstrumentor.instrument_app(app)
        except ImportError as exc:
            raise RuntimeError("OTEL_EXPORTER_OTLP_ENDPOINT is set but OpenTelemetry packages are missing") from exc
    try:
        yield
    finally:
        app.state.gpu_stop.set()
        if app.state.gpu_task:
            await app.state.gpu_task
        await app.state.http.aclose()


app = FastAPI(title="Self-Hosted LLM Inference Gateway", version="0.1.0", lifespan=lifespan)


class BodyLimitMiddleware:
    def __init__(self, application, max_bytes: int):
        self.application = application
        self.max_bytes = max_bytes

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope.get("path") != "/v1/chat/completions":
            await self.application(scope, receive, send)
            return
        headers = {key.lower(): value for key, value in scope.get("headers", [])}
        declared = headers.get(b"content-length")
        if declared:
            try:
                if int(declared) > self.max_bytes:
                    REJECTED.labels(reason="body_too_large").inc()
                    response = JSONResponse({"detail": "request body too large"}, status_code=413)
                    await response(scope, receive, send)
                    return
            except ValueError:
                pass
        received = 0

        class TooLarge(Exception):
            pass

        async def limited_receive():
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > self.max_bytes:
                    raise TooLarge()
            return message

        try:
            await self.application(scope, limited_receive, send)
        except TooLarge:
            REJECTED.labels(reason="body_too_large").inc()
            response = JSONResponse({"detail": "request body too large"}, status_code=413)
            await response(scope, receive, send)


app.add_middleware(BodyLimitMiddleware, max_bytes=MAX_BODY_BYTES)


def authorized(authorization: str | None) -> bool:
    if not API_KEY:
        return True
    expected = f"Bearer {API_KEY}"
    return authorization is not None and hmac.compare_digest(authorization, expected)


def acquire_slot(request: Request) -> None:
    if request.app.state.inflight >= MAX_INFLIGHT:
        REJECTED.labels(reason="overloaded").inc()
        raise HTTPException(status_code=429, detail="inference capacity is full; retry later")
    request.app.state.inflight += 1
    INFLIGHT.inc()


def release_slot(request: Request) -> None:
    request.app.state.inflight = max(0, request.app.state.inflight - 1)
    INFLIGHT.dec()


def enforce_rate_limit(request: Request, authorization: str | None) -> None:
    if RATE_LIMIT_PER_MINUTE == 0:
        return
    if authorization:
        identity = hashlib.sha256(authorization.encode("utf-8")).hexdigest()
    else:
        identity = getattr(getattr(request, "client", None), "host", None) or "local"
    now = time.monotonic()
    window = _rate_windows.setdefault(identity, deque())
    while window and now - window[0] >= 60:
        window.popleft()
    if len(window) >= RATE_LIMIT_PER_MINUTE:
        retry_after = max(1, int(60 - (now - window[0])))
        REJECTED.labels(reason="rate_limited").inc()
        raise HTTPException(status_code=429, detail="request rate limit exceeded", headers={"Retry-After": str(retry_after)})
    window.append(now)
    if len(_rate_windows) > 4096:
        expired = [key for key, items in _rate_windows.items() if not items or now - items[-1] >= 60]
        for key in expired:
            _rate_windows.pop(key, None)


@app.get("/health/live")
async def live() -> dict[str, str]:
    return {"status": "alive"}


@app.get("/health/ready")
async def ready(request: Request) -> dict[str, str]:
    try:
        response = await request.app.state.http.get(BACKEND_URL + "/health", timeout=5)
        response.raise_for_status()
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=503, detail="inference engine is not ready") from exc
    return {"status": "ready"}


@app.get("/metrics")
async def metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/v1/chat/completions")
async def chat_completions(
    body: ChatRequest,
    request: Request,
    authorization: str | None = Header(default=None),
) -> Response:
    if not authorized(authorization):
        REJECTED.labels(reason="unauthorized").inc()
        raise HTTPException(status_code=401, detail="invalid API key")
    enforce_rate_limit(request, authorization)
    if body.model not in MODEL_ROUTES:
        REJECTED.labels(reason="model_not_allowed").inc()
        raise HTTPException(status_code=400, detail="model is not allowed")
    input_chars = sum(len(message.content) for message in body.messages)
    if input_chars > MAX_INPUT_CHARS:
        REJECTED.labels(reason="input_too_large").inc()
        raise HTTPException(status_code=413, detail="input exceeds configured character limit")
    acquire_slot(request)
    started = time.perf_counter()
    request_id = request.headers.get("x-request-id") or str(uuid.uuid4())
    payload = body.model_dump(exclude_none=True)
    payload["model"] = MODEL_ROUTES[body.model]
    if body.stream:
        payload["stream_options"] = {"include_usage": True}
    upstream_req = request.app.state.http.build_request(
        "POST", BACKEND_URL + "/v1/chat/completions", json=payload,
        headers={"X-Request-ID": request_id, "Authorization": "Bearer " + os.getenv("VLLM_API_KEY", "EMPTY")},
    )
    try:
        upstream = await request.app.state.http.send(upstream_req, stream=body.stream)
        if upstream.status_code >= 400:
            await upstream.aread()
            upstream_status = upstream.status_code
            await upstream.aclose()
            REQUESTS.labels(model=body.model, status="502").inc()
            raise HTTPException(status_code=502, detail="inference engine rejected the request")
        if not body.stream:
            data = upstream.json()
            usage = data.get("usage") or {}
            if usage.get("completion_tokens") is not None:
                OUTPUT_TOKENS.labels(model=body.model).inc(int(usage["completion_tokens"]))
            REQUESTS.labels(model=body.model, status="200").inc()
            REQUEST_DURATION.labels(model=body.model).observe(time.perf_counter() - started)
            release_slot(request)
            return JSONResponse(data, headers={"X-Request-ID": request_id})

        async def stream_body():
            first_content_at = None
            try:
                async for line in upstream.aiter_lines():
                    if line.startswith("data: ") and line[6:] != "[DONE]":
                        try:
                            event = json.loads(line[6:])
                            if first_content_at is None and any((choice.get("delta") or {}).get("content") for choice in event.get("choices", [])):
                                first_content_at = time.perf_counter()
                                STREAM_TTFT.labels(model=body.model).observe(first_content_at - started)
                            usage = event.get("usage") or {}
                            if usage.get("completion_tokens") is not None:
                                OUTPUT_TOKENS.labels(model=body.model).inc(int(usage["completion_tokens"]))
                        except (ValueError, TypeError, AttributeError):
                            pass
                    yield (line + "\n").encode("utf-8")
                yield b"\n"
            finally:
                await upstream.aclose()
                REQUESTS.labels(model=body.model, status="200").inc()
                REQUEST_DURATION.labels(model=body.model).observe(time.perf_counter() - started)
                release_slot(request)

        return StreamingResponse(stream_body(), media_type="text/event-stream", headers={"X-Request-ID": request_id, "Cache-Control": "no-cache"})
    except HTTPException:
        release_slot(request)
        raise
    except httpx.HTTPError as exc:
        REQUESTS.labels(model=body.model, status="502").inc()
        REQUEST_DURATION.labels(model=body.model).observe(time.perf_counter() - started)
        release_slot(request)
        raise HTTPException(status_code=502, detail="inference engine is unavailable") from exc
    except Exception:
        release_slot(request)
        raise

