"""A tiny random Llama and its tokenizer, built locally so the tests need no network and no GPU."""

import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

WORDS = ["<unk>", "</s>"] + [f"w{i}" for i in range(98)]


@pytest.fixture(scope="session")
def tiny_model_dir(tmp_path_factory):
    path = tmp_path_factory.mktemp("tiny-llama")
    torch.manual_seed(0)
    config = LlamaConfig(
        vocab_size=len(WORDS),
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=256,
        eos_token_id=1,
        bos_token_id=None,
        pad_token_id=1,
        tie_word_embeddings=False,
    )
    model = LlamaForCausalLM(config)
    model.generation_config.repetition_penalty = 1.3  # like Qwen, which ships one too
    model.save_pretrained(path)

    tokenizer = Tokenizer(models.WordLevel({w: i for i, w in enumerate(WORDS)}, unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, unk_token="<unk>", eos_token="</s>", pad_token="</s>"
    ).save_pretrained(path)
    return path


@pytest.fixture(scope="session")
def book_path(tmp_path_factory):
    """A made-up 'book' with Project Gutenberg style markers around the text."""
    body = " ".join(f"w{i % 98}" for i in range(3000))
    path = tmp_path_factory.mktemp("book") / "book.txt"
    path.write_text(
        "licence header\n*** START OF THE PROJECT GUTENBERG EBOOK TEST ***\n"
        + body
        + "\n*** END OF THE PROJECT GUTENBERG EBOOK TEST ***\nlicence footer\n",
        encoding="utf-8",
    )
    return path
