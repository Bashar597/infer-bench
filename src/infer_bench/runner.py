"""Run the sweep: one setting at a time, saving after each."""

import json
import re
from itertools import groupby
from pathlib import Path

import torch
from transformers import AutoTokenizer
from transformers.utils import cached_file

from .backends import create_backend
from .environment import describe_environment
from .metrics import summarize
from .prompts import PromptSet
from .results import ResultStore
from .roofline import bytes_read_per_step


def measure(backend, prompts, setting, repeats, warmups):
    """Time one setting and return its result row."""
    backend.prepare()
    # Warm-ups use prompts that the timed repeats don't start with. Compilation happens here too.
    for i in range(warmups):
        backend.generate(prompts.batch(setting.batch_size, setting.prompt_length, repeats + i), setting.output_tokens)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    timings = []
    for repeat in range(repeats):
        batch = prompts.batch(setting.batch_size, setting.prompt_length, repeat)
        timings.append(backend.generate(batch, setting.output_tokens)[0])

    row = summarize(timings, setting.batch_size)
    row["peak_memory_mb"] = torch.cuda.max_memory_allocated() / 1e6 if torch.cuda.is_available() else None
    return row


def revision_from_path(path):
    """The exact model version, which the Hugging Face cache keeps in the folder name."""
    match = re.search(r"[/\\]snapshots[/\\]([0-9a-f]+)[/\\]", str(path))
    return match.group(1) if match else None


def _attempt(backend, prompts, setting, config):
    try:
        row = measure(backend, prompts, setting, repeats=config.repeats, warmups=config.warmups)
        return {"status": "ok"} | row
    except torch.OutOfMemoryError as e:
        return {"status": "oom", "error": str(e).split(". ")[0]}
    except Exception as e:  # keep the sweep going, and keep the reason
        return {"status": "error", "error": f"{type(e).__name__}: {e}"[:300].replace("\n", " ")}


def _describe(row):
    if row["status"] != "ok":
        return f"{row['status'].upper()} {row['error']}"
    memory = f" mem={row['peak_memory_mb']:.0f}MB" if row["peak_memory_mb"] else ""
    return f"ttft={row['ttft_p50_ms']:.1f}ms decode={row['decode_tok_s']:.1f}tok/s total={row['total_tok_s']:.1f}tok/s{memory}"


def save_environment(out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    environment = describe_environment()
    (out_dir / "env.json").write_text(json.dumps(environment, indent=2) + "\n", encoding="utf-8")
    return environment


def run_sweep(config, out_dir):
    out_dir = Path(out_dir)
    store = ResultStore(out_dir / "results.csv")
    todo = [s for s in config.settings() if not store.is_done(s)]
    print(f"{len(todo)} of {len(config.settings())} settings left to measure", flush=True)
    if not todo:
        return
    environment = save_environment(out_dir)
    prompts = PromptSet(AutoTokenizer.from_pretrained(config.model), config.book, out_dir / ".cache")

    for (name, precision), group in groupby(todo, key=lambda s: (s.backend, s.precision)):
        backend = create_backend(name)
        backend.load(config.model, precision)
        facts = {
            "repeats": config.repeats,
            "parameters": sum(p.numel() for p in backend.model.parameters()),
            "weight_bytes_per_step": bytes_read_per_step(backend.model),
            "bandwidth_gb_s": config.bandwidth_gb_s,
            "gpu": environment["gpu"],
            "model_revision": revision_from_path(cached_file(config.model, "config.json")),
        }
        for setting in group:
            row = _attempt(backend, prompts, setting, config)
            row |= facts | {"compiled_graphs": backend.compiled_graphs()}
            store.append(setting, row)
            print(
                f"{name} {precision} batch={setting.batch_size} prompt={setting.prompt_length} {_describe(row)}",
                flush=True,
            )
        backend.unload()
