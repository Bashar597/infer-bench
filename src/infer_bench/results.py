"""A CSV file that is written after every setting, so a lost session costs one setting at most."""

import csv
from dataclasses import asdict, fields
from pathlib import Path

from .config import Setting

KEY = [f.name for f in fields(Setting)]
INTEGERS = {"batch_size", "prompt_length", "output_tokens", "repeats", "parameters", "weight_bytes_per_step"}
TEXT = {"model", "backend", "precision", "status", "error", "gpu", "model_revision"}
COLUMNS = KEY + [
    "status",  # ok, oom (ran out of GPU memory) or error
    "ttft_p50_ms",
    "ttft_p95_ms",
    "latency_p50_ms",
    "latency_p95_ms",
    "token_gap_p50_ms",
    "token_gap_p95_ms",
    "decode_tok_s",
    "decode_tok_s_min",
    "decode_tok_s_max",
    "total_tok_s",
    "peak_memory_mb",
    "repeats",
    "parameters",
    "weight_bytes_per_step",
    "bandwidth_gb_s",
    "compiled_graphs",
    "gpu",
    "model_revision",
    "error",
]


def _parse(name, value):
    if name in TEXT:
        return value
    if value == "":
        return None
    return int(value) if name in INTEGERS else float(value)


class ResultStore:
    def __init__(self, path):
        self.path = Path(path)
        self._rows = {}
        if self.path.exists():
            self._load()

    def _load(self):
        text = self.path.read_text(encoding="utf-8")
        if not text.endswith("\n"):  # the last write was cut off, so drop that line
            text = text[: text.rfind("\n") + 1]
            self.path.write_text(text, encoding="utf-8")
        for raw in csv.DictReader(text.splitlines()):
            row = {name: _parse(name, value) for name, value in raw.items()}
            self._remember(row)

    def _remember(self, row):
        key = tuple(row[name] for name in KEY)
        self._rows.pop(key, None)
        self._rows[key] = row

    def rows(self):
        """One row per setting. If a setting was measured again, the latest row is kept."""
        return list(self._rows.values())

    def is_done(self, setting):
        """Out of memory is a real result. An unexpected error is worth another try."""
        row = self._rows.get(tuple(asdict(setting).values()))
        return row is not None and row["status"] in ("ok", "oom")

    def append(self, setting, values):
        row = {name: None for name in COLUMNS} | asdict(setting) | values
        new_file = not self.path.exists() or self.path.stat().st_size == 0
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, COLUMNS, lineterminator="\n")
            if new_file:
                writer.writeheader()
            writer.writerow(row)
        self._remember(row)
