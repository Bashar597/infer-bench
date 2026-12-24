"""The fastest decode speed a GPU's memory allows.

To produce one token, the GPU reads every weight once. So at batch size 1:

    max tokens per second = memory bandwidth / bytes of weights read per token
"""

import time

import torch


def bytes_read_per_step(model):
    """Bytes of weights read for one decode step, using each weight's real dtype.

    Shared weights are counted once. An input embedding that is not shared with the
    output layer is left out, because decode only looks up one row of it.
    """
    total = sum(p.numel() * p.element_size() for p in model.parameters())
    table = model.get_input_embeddings().weight
    if table is not model.get_output_embeddings().weight:
        total -= table.numel() * table.element_size()
    return total


def max_decode_tokens_per_s(bandwidth_gb_s, weight_bytes):
    return bandwidth_gb_s * 1e9 / weight_bytes


def percent_of_limit(measured_tokens_per_s, limit_tokens_per_s):
    return 100 * measured_tokens_per_s / limit_tokens_per_s


def measure_read_bandwidth(gigabytes=2, repeats=10):
    """GB/s this GPU really reaches when it reads a large array (the spec sheet is a peak)."""
    data = torch.ones(int(gigabytes * 1e9 / 4), dtype=torch.float32, device="cuda")
    data.sum()  # warm-up
    best = 0.0
    for _ in range(repeats):
        torch.cuda.synchronize()
        start = time.perf_counter()
        data.sum()
        torch.cuda.synchronize()
        best = max(best, data.numel() * 4 / (time.perf_counter() - start) / 1e9)
    return best
