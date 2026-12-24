import math

import pytest
import torch

from infer_bench.quality import perplexity, token_agreement


def test_agreement_counts_matching_positions():
    a = [[1, 2, 3, 4], [5, 6, 7, 8]]
    b = [[1, 2, 9, 4], [5, 6, 7, 8]]
    result = token_agreement(a, b)
    assert result["agreement"] == pytest.approx(7 / 8)
    assert result["identical_answers"] == pytest.approx(0.5)
    # The first pair differs at position 2, the second never differs (4 tokens).
    assert result["mean_matching_prefix"] == pytest.approx(3)


def test_agreement_needs_equal_lengths():
    with pytest.raises(ValueError):
        token_agreement([[1, 2]], [[1]])


class UniformModel(torch.nn.Module):
    """Gives every one of 10 tokens the same probability, so its perplexity is exactly 10."""

    device = torch.device("cpu")

    def forward(self, input_ids):
        class Output:
            logits = torch.zeros(*input_ids.shape, 10)

        return Output


def test_perplexity_of_a_uniform_model_is_the_vocabulary_size():
    ids = torch.randint(0, 10, (25,))
    assert perplexity(UniformModel(), ids, window=8) == pytest.approx(10)


class NextIsPlusOne(UniformModel):
    """Puts probability 1/2 on 'current + 1' and spreads the rest over the other 9 tokens."""

    def forward(self, input_ids):
        logits = torch.zeros(*input_ids.shape, 10)
        logits.scatter_(-1, ((input_ids + 1) % 10).unsqueeze(-1), math.log(9))

        class Output:
            pass

        Output.logits = logits
        return Output


def test_perplexity_compares_each_token_with_the_one_after_it():
    assert perplexity(NextIsPlusOne(), torch.arange(30) % 10, window=6) == pytest.approx(2)
