# Hardware and Environment Inventory

Inventory captured 2026-12-26 for Milestone 1. Values below describe the current development host, not a benchmark environment.

## Host

| Item | Observed value |
|---|---|
| OS | Windows 11 (build 22631), x64 |
| CPU model | Not available through current host permissions |
| Logical processors | 16 |
| System RAM | 7.68 GiB |
| Python | 3.13.9 |
| Git | 2.43.0.windows.1 |
| Docker CLI | Not installed or not on PATH |
| WSL status | Access denied while enumerating distributions; availability is unconfirmed |
| Git repository | Not initialized; current folder contains the blueprint only |

## GPU

| Item | Observed value |
|---|---|
| GPU | NVIDIA GeForce RTX 3050 Laptop GPU |
| VRAM | 4096 MiB total; 3962 MiB free at inventory time |
| Driver | 592.82 |
| Driver-reported CUDA version | 13.1 |
| Compute mode | Default |
| Power limit | Not reported by `nvidia-smi` |

The local GPU is useful for CUDA visibility and small smoke checks. Its 4 GiB VRAM does not provide adequate headroom for the planned vLLM model, KV-cache, and concurrency comparisons. Do not treat CPU or local-GPU smoke-check timings as comparable to the eventual rented-GPU benchmark.

## Existing Python packages

| Package | Installed version |
|---|---|
| PyTorch | 2.9.1 |
| Transformers | 4.57.3 |
| FastAPI | 0.122.0 |
| vLLM | Not installed |

These are observations of the current interpreter, not selected project pins. The project environment should be isolated and pinned after the serving GPU and supported software matrix are selected.

## Environment decision

Use a single Linux GPU instance with 24 GiB VRAM for vLLM serving and controlled benchmarks. Keep this Windows host for repository work and client-side development. Recheck GPU availability, driver/runtime compatibility, package versions, and the provider's current rate at the start of the serving milestone. Suggested initial rented-GPU budget: 8–12 active GPU hours; at the currently listed Runpod L4 rate of $0.69/hour, that is approximately $5.52–$8.28 before storage and other charges.

## Commands used

```powershell
[System.Runtime.InteropServices.RuntimeInformation]::OSDescription
[Environment]::ProcessorCount
python --version
git --version
nvidia-smi --query-gpu=name,memory.total,memory.free,driver_version,power.limit --format=csv,noheader
python -m pip show torch transformers vllm fastapi
```

`docker version` was unavailable because the Docker CLI was not found. `wsl --status` and CIM inventory calls were denied, so WSL details and CPU model remain unresolved.
