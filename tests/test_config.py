import pytest

from infer_bench.config import Setting, load_config

YAML = """
model: some/model
output_tokens: 16
repeats: 3
warmups: 1
book: book.txt
bandwidth_gb_s: 320
sweeps:
  - {backend: hf_eager, precisions: [fp32, fp16], batch_sizes: [1, 2], prompt_lengths: [8]}
  - {backend: hf_compiled, precisions: [fp16], batch_sizes: [1], prompt_lengths: [8, 16]}
"""


def write(tmp_path, text):
    path = tmp_path / "config.yaml"
    path.write_text(text)
    return path


def test_settings_cover_every_combination_grouped_by_loaded_model(tmp_path):
    settings = load_config(write(tmp_path, YAML)).settings()
    assert settings == [
        Setting("some/model", "hf_eager", "fp32", 1, 8, 16),
        Setting("some/model", "hf_eager", "fp32", 2, 8, 16),
        Setting("some/model", "hf_eager", "fp16", 1, 8, 16),
        Setting("some/model", "hf_eager", "fp16", 2, 8, 16),
        Setting("some/model", "hf_compiled", "fp16", 1, 8, 16),
        Setting("some/model", "hf_compiled", "fp16", 1, 16, 16),
    ]


@pytest.mark.parametrize(
    "old, new, message",
    [
        ("fp32", "fp12", "precision"),
        ("hf_eager", "magic", "backend"),
        ("repeats: 3", "repeats: 0", "repeats"),
        ("output_tokens: 16", "output_tokens: 1", "output_tokens"),
        ("warmups: 1", "warmup: 1", "warmup"),
    ],
)
def test_bad_config_is_rejected_with_a_clear_message(tmp_path, old, new, message):
    with pytest.raises(ValueError, match=message):
        load_config(write(tmp_path, YAML.replace(old, new)))
