"""Does a lower precision change the answers?"""

import csv
import math
from pathlib import Path

import torch
from transformers import AutoTokenizer

from .backends import create_backend
from .prompts import read_book

QUESTIONS = [
    "Explain in simple words why the sky is blue.",
    "Write a short story about a robot who learns to paint.",
    "What are three differences between a list and a tuple in Python?",
    "Summarize how photosynthesis works.",
    "Give me a recipe for a simple vegetable soup.",
    "What causes the seasons on Earth?",
    "Write a polite email asking a professor for a deadline extension.",
    "Explain what memory bandwidth means to someone new to computers.",
    "List five tips for sleeping better.",
    "What is the difference between speed and velocity?",
    "Describe how a bicycle stays upright.",
    "Write a haiku about winter, then explain it.",
    "How does a refrigerator keep food cold?",
    "Explain recursion with an everyday example.",
    "What should I check before buying a used car?",
    "Why do we have leap years?",
]
ANSWER_TOKENS = 128
PASSAGE_TOKENS = 8192
WINDOW = 1024


def token_agreement(reference, other):
    """Compare two sets of answers, token by token and position by position.

    Greedy answers feed on themselves: after the first different token the two texts go
    their own way. So the length of the matching start is reported as well.
    """
    matches = total = identical = prefix = 0
    for a, b in zip(reference, other, strict=True):
        same = [x == y for x, y in zip(a, b, strict=True)]
        matches += sum(same)
        total += len(same)
        identical += all(same)
        prefix += same.index(False) if False in same else len(same)
    return {
        "agreement": matches / total,
        "identical_answers": identical / len(reference),
        "mean_matching_prefix": prefix / len(reference),
    }


@torch.no_grad()
def perplexity(model, tokens, window):
    """How surprised the model is by a real text. Lower is better.

    The text is cut into separate windows, and every token except the first of each
    window is predicted from the ones before it.
    """
    loss = 0.0
    count = 0
    for chunk in tokens.split(window):
        if len(chunk) < 2:
            continue
        chunk = chunk.unsqueeze(0).to(model.device)
        logits = model(input_ids=chunk).logits[0, :-1].float()
        loss += torch.nn.functional.cross_entropy(logits, chunk[0, 1:], reduction="sum").item()
        count += chunk.shape[1] - 1
    return math.exp(loss / count)


def _question_tokens(tokenizer, question):
    if tokenizer.chat_template:
        messages = [{"role": "user", "content": question}]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return tokenizer(text, add_special_tokens=False, return_tensors="pt")["input_ids"]
    return tokenizer(question, return_tensors="pt")["input_ids"]


def run_quality(config, out_dir, precisions):
    """Compare every precision with FP16, the usual way to run these models."""
    out_dir = Path(out_dir)
    tokenizer = AutoTokenizer.from_pretrained(config.model)
    questions = [_question_tokens(tokenizer, q) for q in QUESTIONS]
    book = read_book(config.book, out_dir / ".cache")
    passage = tokenizer(book, add_special_tokens=False, return_tensors="pt", verbose=False)["input_ids"][0]
    passage = passage[:PASSAGE_TOKENS]

    answers, scores = {}, {}
    for precision in precisions:
        backend = create_backend("hf_eager")
        backend.load(config.model, precision)
        window = min(WINDOW, backend.model.config.max_position_embeddings)
        answers[precision] = [backend.generate(q, ANSWER_TOKENS)[1][0].tolist() for q in questions]
        scores[precision] = perplexity(backend.model, passage, window)
        backend.unload()

    path = out_dir / "quality.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    kept = []
    if path.exists():
        with path.open(encoding="utf-8") as f:
            kept = [row for row in csv.DictReader(f) if row["model"] != config.model]
    rows = [
        {"model": config.model, "precision": p, "perplexity": scores[p]} | token_agreement(answers["fp16"], answers[p])
        for p in precisions
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(kept + rows)
    for row in rows:
        print(f"{row['precision']}: perplexity={row['perplexity']:.3f} agreement with fp16={row['agreement']:.1%}")
