"""Cut prompts of an exact token length out of a public-domain book."""

import re
import urllib.request
from pathlib import Path

import torch

NUM_PROMPTS = 50


def strip_gutenberg(text):
    """Drop the Project Gutenberg licence text before and after the book itself."""
    match = re.search(r"\*\*\* START OF.*?\*\*\*(.*)\*\*\* END OF", text, re.DOTALL)
    if not match:
        raise ValueError("Project Gutenberg start and end markers not found")
    return match.group(1).strip()


def read_book(source, cache_dir):
    """Read a book from a path, or download it once from a URL. It is never committed."""
    if not source.startswith("https://"):
        return strip_gutenberg(Path(source).read_text(encoding="utf-8-sig"))
    cached = Path(cache_dir) / source.rsplit("/", 1)[-1]
    if not cached.exists():
        request = urllib.request.Request(source, headers={"User-Agent": "infer-bench"})
        with urllib.request.urlopen(request, timeout=60) as response:
            data = response.read()
        cached.parent.mkdir(parents=True, exist_ok=True)
        cached.write_bytes(data)
    return strip_gutenberg(cached.read_text(encoding="utf-8-sig"))


class PromptSet:
    """50 prompts per length, taken one after another from the book."""

    def __init__(self, tokenizer, source, cache_dir):
        text = read_book(source, cache_dir)
        self.tokens = torch.tensor(tokenizer(text, add_special_tokens=False, verbose=False)["input_ids"])

    def prompts(self, length):
        needed = NUM_PROMPTS * length
        if len(self.tokens) < needed:
            raise ValueError(f"the book has {len(self.tokens)} tokens, {needed} are needed")
        return self.tokens[:needed].reshape(NUM_PROMPTS, length)

    def batch(self, batch_size, length, repeat):
        """The prompts for one timed repeat. Each repeat moves on to the next prompts."""
        rows = (torch.arange(batch_size) + repeat * batch_size) % NUM_PROMPTS
        return self.prompts(length)[rows]
