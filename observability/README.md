# Observability configuration

`prometheus.yml` scrapes the gateway on `127.0.0.1:8081` and vLLM on `127.0.0.1:8000`. Run both services and Prometheus on the same host/network namespace. For example, with the Prometheus executable available:

```bash
prometheus --config.file=observability/prometheus.yml --web.listen-address=127.0.0.1:9090
```

The Grafana dashboard JSON is under `grafana/dashboards/`; it charts gateway request rate and latency, TTFT, in-flight/rejected requests, output token rate, and GPU utilization and memory. Provisioning YAML is included for the Prometheus datasource and dashboard folder. You can also import the dashboard JSON manually in Grafana.

The gateway samples GPU values with `nvidia-smi` every two seconds when available. These gauges are periodic observations, not peak-safe telemetry. The benchmark JSONL sampler remains the source for the experiment's sampled memory/utilization records. No dashboard data or experiment result is included until you run the stack.

OpenTelemetry tracing is optional and requires an OTLP HTTP collector reachable at `OTEL_EXPORTER_OTLP_ENDPOINT`. The gateway exports traces only when that variable is set.
