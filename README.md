# Self-Hosted LLM Inference Platform

A small infrastructure project for serving open-weight models, measuring latency and throughput, tracking GPU use, and checking quality alongside performance. It is an inference and operations project, not a chatbot.

## Current deployment path

The development machine is Windows. vLLM does not support native Windows, so this project uses a free, temporary Linux GPU runtime in Google Colab for the private serving demo. Docker is not required for the current workflow. The free runtime may not provide a GPU at every start and can end; it is not an always-on API. The vLLM and gateway services bind to loopback and should not be exposed with a public tunnel.

The starter model is `Qwen/Qwen2.5-1.5B-Instruct`, whose model card lists Apache-2.0. The Colab notebook resolves the model to a commit SHA and prints it. Keep that SHA for all workload, quantization, and quality runs.

## Repository map

```text
benchmarks/       fixed workload builder, streaming load client, analysis and charts
gateway/          FastAPI gateway and dependency list
notebooks/        free Colab vLLM smoke check
observability/    Prometheus scrape config and Grafana dashboard/provisioning
quality/          original exact-answer suite and comparison tool
tests/            local unit tests for analysis, quality comparison, and gateway controls
docs/             architecture, methodology, runbook, and empty report template
compose.yaml      optional single-GPU Docker Compose deployment scaffold
```

## Quick start

### 1. Free Colab serving smoke check

Upload `notebooks/milestone2_colab.ipynb` to Colab. Select a GPU runtime if one is available, then run its cells in order. The notebook installs vLLM, records the assigned GPU/software versions and model SHA, starts a loopback vLLM server, and checks health, regular chat, and streaming. Download `milestone2-smoke.json` before ending the runtime.

The notebook is a temporary, private smoke demonstration. For benchmark clients, upload the relevant repository files into the same runtime and keep the vLLM endpoint at `127.0.0.1:8000`.

### 2. Generate and run the controlled benchmark

Use the exact SHA printed by the notebook:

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
  --output artifacts/benchmark-fp16.jsonl

python -m pip install matplotlib
python benchmarks/analyze_results.py artifacts/benchmark-fp16.jsonl \
  --output-dir artifacts/analysis-fp16
```

Run the quality suite and record the matching configuration:

```bash
python quality/evaluate_quality.py \
  --revision YOUR_MODEL_COMMIT_SHA \
  --quantization none \
  --output artifacts/quality-fp16.jsonl
```

After the baseline artifacts are saved, the documented 4-bit BitsAndBytes comparison can be run using the same GPU, model SHA, vLLM release, workload, and server flags, changing only the quantization setting. See [quality comparison instructions](quality/README.md).

### 3. Gateway and metrics

Install `gateway/requirements.txt`, start vLLM, then start the gateway in the same runtime:

```bash
VLLM_URL=http://127.0.0.1:8000 \
ALLOWED_MODELS=qwen-1.5b-instruct \
MAX_INFLIGHT=4 \
python -m uvicorn gateway.app:app --host 127.0.0.1 --port 8081 --timeout-graceful-shutdown 30
```

Check `GET /health/live`, `GET /health/ready`, and `GET /metrics` on port 8081. Prometheus is configured to scrape the gateway and vLLM. Grafana dashboard and provisioning files are in `observability/grafana/`. See [gateway docs](gateway/README.md) and [observability docs](observability/README.md).

### 4. Optional Docker Compose deployment

The Docker deployment scaffold is included for a host with Docker Compose and NVIDIA GPU container support. It has not been run in this environment. After installing Docker/GPU prerequisites and selecting tested image tags, copy `.env.example` to `.env`, set the immutable model SHA, image tags, and Grafana password, then run:

```bash
docker compose config
docker compose up -d --build
docker compose ps
docker compose down
```

The services bind to loopback. Docker is not needed for the free Colab workflow.

## Local checks

These checks run on Windows and do not need Docker or a GPU:

```powershell
python -m pip install -r gateway/requirements.txt
python -m py_compile benchmarks/build_workload.py benchmarks/run_benchmark.py benchmarks/analyze_results.py quality/evaluate_quality.py quality/compare_quality.py gateway/app.py tests/test_analysis.py tests/test_quality.py tests/test_gateway.py
python -m unittest discover -s tests -p "test_*.py"
Get-Content notebooks/milestone2_colab.ipynb -Raw | ConvertFrom-Json | Out-Null
Get-Content observability/grafana/dashboards/inference-platform.json -Raw | ConvertFrom-Json | Out-Null
```

## Evidence and reproducibility

There are currently no measured performance or quality results in this repository. Do not interpret the example workload, smoke-check timings, or empty report template as benchmark evidence. Preserve raw JSONL and environment details for every run. The report template is [here](docs/benchmark-report-template.md); the method is in [benchmark-methodology.md](docs/benchmark-methodology.md).

Package versions are recorded at runtime but are not yet pinned in a checked-in lockfile. Generate and review a lock from a successful runtime before presenting results as fully reproducible. The Colab path is not an always-on production deployment, and the Docker Compose scaffold remains untested.

## Project docs

- [Architecture and request lifecycle](docs/architecture.md)
- [Benchmark methodology](docs/benchmark-methodology.md)
- [Operations runbook](docs/operations-runbook.md)
- [Milestone status](docs/milestone-status.md)
- [Hardware inventory](docs/hardware-inventory.md)
- [Milestone 2 Colab notebook](notebooks/milestone2_colab.ipynb)

