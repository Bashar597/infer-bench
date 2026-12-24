import pytest
from transformers import AutoTokenizer

from infer_bench.prompts import PromptSet, strip_gutenberg


def test_licence_text_is_removed():
    text = "a\n*** START OF THE PROJECT GUTENBERG EBOOK X ***\nstory\n*** END OF THE PROJECT GUTENBERG EBOOK X ***\nb"
    assert strip_gutenberg(text) == "story"


def test_text_without_markers_is_an_error():
    with pytest.raises(ValueError, match="marker"):
        strip_gutenberg("just some text")


@pytest.fixture
def prompts(tiny_model_dir, book_path, tmp_path):
    return PromptSet(AutoTokenizer.from_pretrained(tiny_model_dir), str(book_path), tmp_path)


@pytest.mark.parametrize("length", [7, 20])
def test_batches_have_the_exact_token_length(prompts, length):
    assert prompts.batch(batch_size=3, length=length, repeat=0).shape == (3, length)


def test_repeats_use_different_prompts(prompts):
    first, second = (prompts.batch(batch_size=2, length=10, repeat=r) for r in (0, 1))
    assert not (first == second).all()


def test_the_same_repeat_gives_the_same_prompts(prompts):
    assert (prompts.batch(2, 10, 3) == prompts.batch(2, 10, 3)).all()


def test_too_short_a_book_is_an_error(prompts):
    with pytest.raises(ValueError, match="tokens"):
        prompts.batch(1, 100, 0)  # 50 prompts of 100 tokens need 5000, the book has 3000
