import pytest
import torch

from infer_bench.backends import create_backend


@pytest.mark.parametrize("name", ["hf_eager", "hf_compiled"])
def test_every_token_is_timed_and_end_of_text_is_ignored(tiny_model_dir, name):
    backend = create_backend(name)
    backend.load(str(tiny_model_dir), "fp32")
    # Make </s> (token 1) the favourite, which would normally stop the answer at once.
    with torch.no_grad():
        backend.model.lm_head.weight.zero_()
    backend.prepare()
    timing, tokens = backend.generate(torch.full((2, 5), 7), new_tokens=9)
    assert tokens.shape == (2, 9)
    assert len(timing.token_times) == 9
    assert timing.start < timing.token_times[0]
    assert timing.token_times == sorted(timing.token_times)


def test_compiled_backend_really_compiles_and_matches_eager(tiny_model_dir):
    prompt = torch.arange(2, 12).reshape(1, 10)
    answers = {}
    for name in ("hf_eager", "hf_compiled"):
        backend = create_backend(name)
        backend.load(str(tiny_model_dir), "fp32")
        backend.prepare()
        answers[name] = backend.generate(prompt, new_tokens=8)[1]
    assert torch.equal(answers["hf_eager"], answers["hf_compiled"])
    assert backend.compiled_graphs() > 0


def test_graph_count_starts_again_for_each_setting(tiny_model_dir):
    backend = create_backend("hf_compiled")
    backend.load(str(tiny_model_dir), "fp32")
    counts = []
    for length in (6, 12):
        backend.prepare()
        backend.generate(torch.full((1, length), 7), new_tokens=4)
        counts.append(backend.compiled_graphs())
    assert counts == [1, 1]


def test_model_defaults_that_change_the_output_are_dropped(tiny_model_dir):
    """Qwen ships a repetition penalty; benchmarks here use plain greedy decoding."""
    backend = create_backend("hf_eager")
    backend.load(str(tiny_model_dir), "fp32")
    config = backend.model.generation_config
    assert config.do_sample is False
    assert config.repetition_penalty in (None, 1.0)
    assert config.eos_token_id is None


def test_unknown_precision_is_an_error(tiny_model_dir):
    with pytest.raises(ValueError, match="precision"):
        create_backend("hf_eager").load(str(tiny_model_dir), "fp12")
