"""Print the README's tables from the result files, so no number is copied by hand."""

import csv
from pathlib import Path

from .results import ResultStore
from .roofline import max_decode_tokens_per_s, percent_of_limit

BACKEND_NAMES = {"hf_eager": "Transformers", "hf_compiled": "Transformers + torch.compile"}


def variants(rows):
    """(backend, precision) pairs in the order they were measured."""
    return list(dict.fromkeys((r["backend"], r["precision"]) for r in rows))


def decode_limit(row):
    return max_decode_tokens_per_s(row["bandwidth_gb_s"], row["weight_bytes_per_step"])


def speed_table(rows, model, prompt_length):
    rows = [r for r in rows if r["model"] == model and r["prompt_length"] == prompt_length]
    largest = max(r["batch_size"] for r in rows)
    lines = [
        "| Backend | Precision | First token (ms) | Decode at batch 1 (tok/s) | Bandwidth limit (tok/s) "
        f"| % of limit | Peak memory at batch 1 (MB) | Total at batch {largest} (tok/s) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for backend, precision in variants(rows):
        by_batch = {r["batch_size"]: r for r in rows if (r["backend"], r["precision"]) == (backend, precision)}
        one, many = by_batch.get(1), by_batch.get(largest)
        if not one or one["status"] != "ok":
            continue
        limit = decode_limit(one)
        memory = f"{one['peak_memory_mb']:,.0f}" if one["peak_memory_mb"] else ""
        if not many:
            total = ""
        else:
            total = {"ok": f"{many['total_tok_s'] or 0:,.0f}", "oom": "out of memory"}.get(many["status"], "error")
        lines.append(
            f"| {BACKEND_NAMES[backend]} | {precision.upper()} | {one['ttft_p50_ms']:.1f} "
            f"| {one['decode_tok_s']:.1f} | {limit:.0f} "
            f"| {percent_of_limit(one['decode_tok_s'], limit):.0f}% | {memory} | {total} |"
        )
    return "\n".join(lines)


def quality_table(path):
    lines = [
        "| Model | Precision | Perplexity | Tokens equal to FP16 | Identical answers | Tokens before first difference |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    with Path(path).open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            lines.append(
                f"| {r['model'].split('/')[-1]} | {r['precision'].upper()} | {float(r['perplexity']):.3f} "
                f"| {float(r['agreement']):.0%} | {float(r['identical_answers']):.0%} "
                f"| {float(r['mean_matching_prefix']):.0f} |"
            )
    return "\n".join(lines)


def print_report(out_dir):
    out_dir = Path(out_dir)
    rows = ResultStore(out_dir / "results.csv").rows()
    for model in dict.fromkeys(r["model"] for r in rows):
        shortest = min(r["prompt_length"] for r in rows if r["model"] == model)
        print(f"### {model.split('/')[-1]}, {shortest}-token prompts\n")
        print(speed_table(rows, model, shortest) + "\n")
    if (out_dir / "quality.csv").exists():
        print("### Quality\n")
        print(quality_table(out_dir / "quality.csv"))
