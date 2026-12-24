"""Runs the real command end to end on a tiny random model."""

import csv
import json

import pytest
import torch
import yaml

from infer_bench import runner
from infer_bench.cli import main


@pytest.fixture
def config_path(tiny_model_dir, book_path, tmp_path):
    path = tmp_path / "tiny.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "model": str(tiny_model_dir),
                "output_tokens": 6,
                "repeats": 2,
                "warmups": 1,
                "book": str(book_path),
                "bandwidth_gb_s": 320,
                "sweeps": [
                    {"backend": "hf_eager", "precisions": ["fp32"], "batch_sizes": [1, 2], "prompt_lengths": [8, 16]},
                    {"backend": "hf_compiled", "precisions": ["fp32"], "batch_sizes": [1], "prompt_lengths": [8]},
                ],
            }
        )
    )
    return path


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def test_run_then_resume_then_plot_and_report(config_path, tmp_path, capsys):
    out = tmp_path / "results"
    args = ["run", "--config", str(config_path), "--out", str(out)]
    assert main(args) == 0
    rows = read(out / "results.csv")
    assert [r["status"] for r in rows] == ["ok"] * 5
    assert {r["backend"] for r in rows} == {"hf_eager", "hf_compiled"}
    assert all(float(r["decode_tok_s"]) > 0 for r in rows)
    assert json.loads((out / "env.json").read_text())["torch"] == torch.__version__

    # A second run finds everything done and measures nothing again.
    assert main(args) == 0
    assert read(out / "results.csv") == rows

    # A lost row is the only one measured again.
    lines = (out / "results.csv").read_text().splitlines(keepends=True)
    (out / "results.csv").write_text("".join(lines[:2] + lines[3:]))
    assert main(args) == 0
    assert len(read(out / "results.csv")) == 5

    assert main(["plot", "--out", str(out)]) == 0
    assert {p.name for p in (out / "charts").glob("*.png")} >= {"throughput.png", "ttft.png", "memory.png", "roofline.png"}

    capsys.readouterr()
    assert main(["report", "--out", str(out)]) == 0
    assert "| Backend |" in capsys.readouterr().out


def test_out_of_memory_is_recorded_and_the_sweep_continues(config_path, tmp_path, monkeypatch):
    real = runner.measure

    def measure(backend, prompts, setting, **kwargs):
        if setting.batch_size == 2:
            raise torch.OutOfMemoryError("CUDA out of memory")
        return real(backend, prompts, setting, **kwargs)

    monkeypatch.setattr(runner, "measure", measure)
    assert main(["run", "--config", str(config_path), "--out", str(tmp_path / "r")]) == 0
    statuses = [(r["batch_size"], r["status"]) for r in read(tmp_path / "r" / "results.csv")]
    assert statuses == [("1", "ok"), ("1", "ok"), ("2", "oom"), ("2", "oom"), ("1", "ok")]


def test_quality_compares_precisions(config_path, tmp_path):
    out = tmp_path / "q"
    args = ["quality", "--config", str(config_path), "--out", str(out), "--precisions", "fp32", "fp16"]
    assert main(args) == 0
    rows = {r["precision"]: r for r in read(out / "quality.csv")}
    assert set(rows) == {"fp32", "fp16"}
    assert float(rows["fp16"]["perplexity"]) == pytest.approx(float(rows["fp32"]["perplexity"]), rel=0.05)
    assert 0 <= float(rows["fp32"]["agreement"]) <= 1
