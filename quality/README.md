# Milestone 5: quantization and quality comparison

The comparison changes only serving precision. Use the same model ID, exact model commit SHA, tokenizer revision, prompt suite, GPU type, vLLM release, context setting, cache policy, and generation controls. Save separate result files for the full-precision baseline and the 4-bit BitsAndBytes run.

The chosen experiment is **FP16 vs in-flight 4-bit BitsAndBytes**. Current vLLM documentation lists BitsAndBytes support on Turing GPUs, which includes a T4, and documents the `vllm-bnb-plugin` plus `--quantization bitsandbytes` path. Verify actual runtime compatibility in the assigned Colab GPU before accepting the experiment. ([vLLM support matrix and BitsAndBytes instructions](https://docs.vllm.ai/en/stable/features/quantization/bnb/))

`quality_cases.jsonl` is a small, original, deterministic exact-answer suite. It checks arithmetic, simple logic, patterns, and instructions to return one choice letter. `evaluate_quality.py` stores per-case outputs and scores; `compare_quality.py` refuses to compare if the model revision or dataset hash differs. This suite is a smoke-quality check, not a broad measure of model quality. It must not be used to claim general quality parity.

## Run protocol in Colab

1. Run the workload benchmark and quality suite against the FP16 server; save raw JSONL outputs.
2. Stop the FP16 vLLM server. Install the documented plugin while keeping the exact vLLM version from the baseline manifest: set `VLLM_VERSION` to that recorded version, then run `uv pip install --system "vllm==$VLLM_VERSION" vllm-bnb-plugin`. Record the resolved plugin and bitsandbytes versions too.
3. Start the same model commit on the same GPU with all the same server flags, adding `--quantization bitsandbytes`.
4. Rerun the identical benchmark and quality suite, changing only the output paths and quantization label.
5. Save the two benchmark JSONL files and two quality JSONL files, then run the comparison.

Use `--quantization none` for the full-precision benchmark and `--quantization bitsandbytes-4bit` for the quantized benchmark so the configuration is present in each benchmark manifest. The server launch flags stay identical apart from adding `--quantization bitsandbytes` for the second run:

```bash
vllm serve Qwen/Qwen2.5-1.5B-Instruct \
  --revision "$MODEL_SHA" \
  --served-model-name qwen-1.5b-instruct \
  --host 127.0.0.1 --port 8000 \
  --dtype half --max-model-len 8192 --gpu-memory-utilization 0.85 \
  --quantization bitsandbytes
```

Example quality commands:

```bash
python quality/evaluate_quality.py \
  --revision YOUR_MODEL_COMMIT_SHA \
  --quantization none \
  --output artifacts/quality-fp16.jsonl

python quality/evaluate_quality.py \
  --revision YOUR_MODEL_COMMIT_SHA \
  --quantization bitsandbytes-4bit \
  --output artifacts/quality-bnb4.jsonl

python quality/compare_quality.py \
  artifacts/quality-fp16.jsonl artifacts/quality-bnb4.jsonl \
  --output artifacts/quality-comparison.json
```

Run the benchmark client once per server configuration too:

```bash
python benchmarks/run_benchmark.py --revision "$MODEL_SHA" --quantization none \
  --output artifacts/benchmark-fp16.jsonl
python benchmarks/run_benchmark.py --revision "$MODEL_SHA" --quantization bitsandbytes-4bit \
  --output artifacts/benchmark-bnb4.jsonl
```

Record package versions and full server arguments from both runs. Do not claim a speed or quality improvement until repeated, matching runs complete. Quantization can lower weight memory and still run slower; the measured result decides.
