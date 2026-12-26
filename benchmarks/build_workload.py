"""Build a synthetic, fixed-token workload for a pinned chat tokenizer."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from transformers import AutoTokenizer


def rendered_length(tokenizer, content: str) -> int:
    messages = [{"role": "user", "content": content}]
    return len(tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True))


def content_for_length(tokenizer, target: int) -> str:
    """Create deterministic synthetic text whose rendered chat prompt has target tokens."""
    if target < 8:
        raise ValueError("target input token length must be at least 8")

    def candidate(repetitions: int) -> str:
        return "Record: inference systems schedule requests and manage memory. " * repetitions

    # Find the largest repeated block that does not exceed the exact target.
    low, high = 0, target * 2
    while low < high:
        mid = (low + high + 1) // 2
        if rendered_length(tokenizer, candidate(mid)) <= target:
            low = mid
        else:
            high = mid - 1
    content = candidate(low)
    length = rendered_length(tokenizer, content)
    suffixes = [" a", " b", " c", " x", " 1", " 2", " .", " the", " test"]
    while length < target:
        choices = [(rendered_length(tokenizer, content + suffix), suffix) for suffix in suffixes]
        advancing = [(size, suffix) for size, suffix in choices if length < size <= target]
        if not advancing:
            raise ValueError(f"could not synthesize exactly {target} rendered tokens; reached {length}")
        new_length, suffix = max(advancing, key=lambda item: item[0])
        content += suffix
        length = new_length
    return content


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--revision", required=True, help="Exact Hugging Face commit SHA")
    parser.add_argument("--input-tokens", type=int, nargs="+", default=[128, 1024, 4096])
    parser.add_argument("--output-tokens", type=int, default=64)
    parser.add_argument("--output", type=Path, default=Path("benchmarks/workload.jsonl"))
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    rows = []
    for target in args.input_tokens:
        content = content_for_length(tokenizer, target)
        messages = [{"role": "user", "content": content}]
        actual = len(tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True))
        if actual != target:
            raise RuntimeError(f"target {target} rendered as {actual} tokens")
        rows.append({
            "case_id": f"input-{target}",
            "prompt_family": "synthetic_fixed_length",
            "expected_input_tokens": target,
            "messages": messages,
            "max_tokens": args.output_tokens,
        })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    print(f"wrote {len(rows)} exact-token workload cases to {args.output}")
    for row in rows:
        print(f"{row['case_id']}: input={row['expected_input_tokens']} output={row['max_tokens']}")


if __name__ == "__main__":
    main()
