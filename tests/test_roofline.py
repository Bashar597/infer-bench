import pytest
import torch

from infer_bench.roofline import bytes_read_per_step, max_decode_tokens_per_s, percent_of_limit


class ToyLM(torch.nn.Module):
    def __init__(self, tied):
        super().__init__()
        self.embed = torch.nn.Embedding(100, 10)  # 1000 parameters
        self.body = torch.nn.Linear(10, 10, bias=False)  # 100 parameters
        self.head = torch.nn.Linear(10, 100, bias=False)  # 1000 parameters
        if tied:
            self.head.weight = self.embed.weight

    def get_input_embeddings(self):
        return self.embed

    def get_output_embeddings(self):
        return self.head


def test_one_gigabyte_of_weights_on_a_320_gb_per_s_gpu():
    assert max_decode_tokens_per_s(320, 1_000_000_000) == pytest.approx(320)


def test_half_a_billion_fp16_parameters():
    # 0.5e9 parameters * 2 bytes = 1e9 bytes; 300e9 / 1e9 = 300 tokens/s.
    assert max_decode_tokens_per_s(300, 500_000_000 * 2) == pytest.approx(300)


def test_percent_of_limit():
    assert percent_of_limit(80, 320) == pytest.approx(25)


def test_tied_weights_are_counted_once():
    # The table is read in full as the output layer: (1000 + 100) * 4 bytes.
    assert bytes_read_per_step(ToyLM(tied=True)) == 4400


def test_separate_input_embedding_is_left_out():
    # Decode looks up one row of the input table, so only body and head count.
    assert bytes_read_per_step(ToyLM(tied=False)) == 4400


def test_bytes_follow_the_real_dtype():
    assert bytes_read_per_step(ToyLM(tied=True).half()) == 2200
