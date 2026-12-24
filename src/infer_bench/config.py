"""Read a YAML config and list every setting it asks for."""

from dataclasses import dataclass
from pathlib import Path

import yaml

BACKENDS = ("hf_eager", "hf_compiled")
PRECISIONS = ("fp32", "fp16", "int8")


@dataclass(frozen=True)
class Setting:
    """One row of the results: a single point in the sweep."""

    model: str
    backend: str
    precision: str
    batch_size: int
    prompt_length: int
    output_tokens: int


@dataclass(frozen=True)
class Sweep:
    backend: str
    precisions: list[str]
    batch_sizes: list[int]
    prompt_lengths: list[int]

    def __post_init__(self):
        if self.backend not in BACKENDS:
            raise ValueError(f"unknown backend {self.backend!r}, choose from {BACKENDS}")
        for precision in self.precisions:
            if precision not in PRECISIONS:
                raise ValueError(f"unknown precision {precision!r}, choose from {PRECISIONS}")


@dataclass(frozen=True)
class Config:
    model: str
    output_tokens: int
    repeats: int
    warmups: int
    book: str  # URL or local path of a Project Gutenberg text file
    bandwidth_gb_s: float  # the GPU's memory bandwidth from its spec sheet
    sweeps: list[Sweep]

    def __post_init__(self):
        if self.repeats < 1:
            raise ValueError("repeats must be at least 1")
        if self.output_tokens < 2:
            raise ValueError("output_tokens must be at least 2, to measure decode speed")

    def settings(self):
        """Every combination, with settings that share a loaded model next to each other."""
        return [
            Setting(self.model, sweep.backend, precision, batch_size, prompt_length, self.output_tokens)
            for sweep in self.sweeps
            for precision in sweep.precisions
            for batch_size in sweep.batch_sizes
            for prompt_length in sweep.prompt_lengths
        ]


def load_config(path):
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    try:
        data["sweeps"] = [Sweep(**sweep) for sweep in data["sweeps"]]
        return Config(**data)
    except TypeError as e:  # an unknown or missing key
        raise ValueError(f"{path}: {e}") from e
