"""Turn raw token arrival times into time to first token, tokens per second and latency."""

import math
from dataclasses import dataclass
from statistics import median


def percentile(values, q):
    """The q-th percentile (0 to 100), interpolating between neighbouring values."""
    if not values:
        raise ValueError("percentile needs at least one value")
    ordered = sorted(values)
    position = q / 100 * (len(ordered) - 1)
    low, high = math.floor(position), math.ceil(position)
    return ordered[low] + (position - low) * (ordered[high] - ordered[low])


@dataclass
class GenerationTiming:
    """When one generation started and when each new token arrived, in seconds."""

    start: float
    token_times: list[float]

    @property
    def ttft(self):
        return self.token_times[0] - self.start

    @property
    def latency(self):
        return self.token_times[-1] - self.start

    @property
    def token_gaps(self):
        return [b - a for a, b in zip(self.token_times, self.token_times[1:])]

    @property
    def decode_tokens_per_s(self):
        """Speed of one answer. The first token belongs to prefill, so it isn't counted."""
        if len(self.token_times) < 2:
            raise ValueError("decode speed needs at least two new tokens")
        return (len(self.token_times) - 1) / (self.token_times[-1] - self.token_times[0])


def summarize(timings, batch_size):
    """Combine the timed repeats of one setting into the numbers stored in results.csv."""
    ttfts = [t.ttft * 1000 for t in timings]
    latencies = [t.latency * 1000 for t in timings]
    gaps = [gap * 1000 for t in timings for gap in t.token_gaps]
    speeds = [t.decode_tokens_per_s for t in timings]
    decode = median(speeds)
    return {
        "ttft_p50_ms": percentile(ttfts, 50),
        "ttft_p95_ms": percentile(ttfts, 95),
        "latency_p50_ms": percentile(latencies, 50),
        "latency_p95_ms": percentile(latencies, 95),
        "token_gap_p50_ms": percentile(gaps, 50),
        "token_gap_p95_ms": percentile(gaps, 95),
        "decode_tok_s": decode,
        "decode_tok_s_min": min(speeds),
        "decode_tok_s_max": max(speeds),
        "total_tok_s": decode * batch_size,
    }
