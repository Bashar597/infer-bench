import pytest

from infer_bench.metrics import GenerationTiming, percentile, summarize


def test_median_of_odd_list_is_the_middle_value():
    assert percentile([5, 1, 3], 50) == 3


def test_p95_interpolates_between_the_two_slowest_values():
    # Sorted: 10 20 30 40 50. Position 0.95 * 4 = 3.8, so 40 + 0.8 * (50 - 40) = 48.
    assert percentile([50, 10, 40, 20, 30], 95) == pytest.approx(48)


def test_percentile_of_nothing_is_an_error():
    with pytest.raises(ValueError):
        percentile([], 50)


def test_timing_splits_prefill_from_decode():
    # First token after 0.5 s, then 4 more tokens over 2 s.
    timing = GenerationTiming(start=10.0, token_times=[10.5, 11.0, 11.5, 12.0, 12.5])
    assert timing.ttft == pytest.approx(0.5)
    assert timing.latency == pytest.approx(2.5)
    assert timing.decode_tokens_per_s == pytest.approx(2.0)
    assert timing.token_gaps == pytest.approx([0.5, 0.5, 0.5, 0.5])


def test_decode_speed_needs_at_least_two_tokens():
    with pytest.raises(ValueError):
        GenerationTiming(start=0.0, token_times=[1.0]).decode_tokens_per_s


def test_summary_reports_medians_and_multiplies_by_batch_for_the_total():
    timings = [
        GenerationTiming(start=0.0, token_times=[0.1, 0.2, 0.3]),  # 10 tok/s
        GenerationTiming(start=0.0, token_times=[0.2, 0.4, 0.6]),  # 5 tok/s
        GenerationTiming(start=0.0, token_times=[0.3, 0.8, 1.3]),  # 2 tok/s
    ]
    row = summarize(timings, batch_size=4)
    assert row["ttft_p50_ms"] == pytest.approx(200)
    assert row["ttft_p95_ms"] == pytest.approx(290)
    assert row["latency_p50_ms"] == pytest.approx(600)
    assert row["decode_tok_s"] == pytest.approx(5)
    assert row["total_tok_s"] == pytest.approx(20)
    # Gaps in ms: 100 100 200 200 500 500, so the median is 200.
    assert row["token_gap_p50_ms"] == pytest.approx(200)
