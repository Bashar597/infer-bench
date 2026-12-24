from infer_bench.config import Setting
from infer_bench.report import speed_table
from infer_bench.results import ResultStore


def test_speed_table_shows_percent_of_limit_and_oom(tmp_path):
    store = ResultStore(tmp_path / "results.csv")
    facts = {"weight_bytes_per_step": 1_000_000_000, "bandwidth_gb_s": 320}
    ok = {"status": "ok", "ttft_p50_ms": 20.0, "decode_tok_s": 80.0, "total_tok_s": 80.0, "peak_memory_mb": 1000.0}
    store.append(Setting("org/m", "hf_eager", "fp16", 1, 128, 16), facts | ok)
    store.append(Setting("org/m", "hf_eager", "fp16", 32, 128, 16), facts | {"status": "oom"})
    table = speed_table(store.rows(), "org/m", prompt_length=128)
    # The limit is 320 GB/s / 1 GB = 320 tokens/s, and 80 is a quarter of it.
    assert "| Transformers | FP16 | 20.0 | 80.0 | 320 | 25% | 1,000 | out of memory |" in table
