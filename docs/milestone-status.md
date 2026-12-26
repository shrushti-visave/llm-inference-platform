# Milestone status

This file distinguishes implemented project files from work that needs runtime evidence. “Prepared” does not mean tested or benchmarked.

| Milestone | State | Evidence / remaining work |
|---|---|---|
| 1. Hardware and environment | Inventory recorded | Inventory artifact exists; add model revision/license to a successful runtime record |
| 2. vLLM serving vertical slice | Prepared, runtime confirmation pending | Run Colab notebook and save smoke JSON plus server log if it fails |
| 3. Benchmark harness and schema | Prepared, runtime confirmation pending | Run fixed workload against loopback vLLM and retain JSONL |
| 4. Context, concurrency, telemetry, and charts | Prepared, runtime confirmation pending | Run matching experiment cells; preserve raw samples and actual outputs |
| 5. Quantization and quality comparison | Prepared, runtime confirmation pending | Run FP16 and 4-bit on the same GPU/model SHA; keep both raw files and compare |
| 6. Gateway and observability | Prepared, runtime confirmation pending | Run unit tests and same-runtime gateway/Prometheus smoke checks; inspect Grafana dashboard |
| 7. Optional LoRA or second engine | Deferred by blueprint sequence | Start only after the single-node baseline has real benchmark and quality evidence |
| 8. Documentation and reproducibility | Documentation prepared, evidence incomplete | Fill report only with actual runs; pin packages from a successful environment; deployment packaging remains untested |

No performance or quality improvements are asserted. The report template intentionally contains no measurements.
