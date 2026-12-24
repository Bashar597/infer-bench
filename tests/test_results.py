from infer_bench.config import Setting
from infer_bench.results import ResultStore

A = Setting("m", "hf_eager", "fp16", 1, 128, 16)
B = Setting("m", "hf_eager", "fp16", 2, 128, 16)


def test_rows_survive_reopening_the_file(tmp_path):
    ResultStore(tmp_path / "r.csv").append(A, {"status": "ok", "decode_tok_s": 12.5})
    store = ResultStore(tmp_path / "r.csv")
    assert store.is_done(A) and not store.is_done(B)
    assert store.rows()[0]["decode_tok_s"] == 12.5
    assert store.rows()[0]["batch_size"] == 1


def test_oom_counts_as_done_but_an_error_is_tried_again(tmp_path):
    store = ResultStore(tmp_path / "r.csv")
    store.append(A, {"status": "oom"})
    store.append(B, {"status": "error", "error": "boom"})
    assert store.is_done(A) and not store.is_done(B)


def test_the_latest_row_wins(tmp_path):
    store = ResultStore(tmp_path / "r.csv")
    store.append(A, {"status": "error", "error": "boom"})
    store.append(A, {"status": "ok", "decode_tok_s": 3.0})
    assert [r["status"] for r in store.rows()] == ["ok"]


def test_a_line_cut_off_by_a_disconnect_is_dropped(tmp_path):
    path = tmp_path / "r.csv"
    store = ResultStore(path)
    store.append(A, {"status": "ok"})
    with path.open("a") as f:
        f.write("m,hf_eager,fp16,2,12")  # the session ended mid-write
    store = ResultStore(path)
    assert not store.is_done(B)
    store.append(B, {"status": "ok"})
    assert store.is_done(A) and store.is_done(B)
    assert len(ResultStore(path).rows()) == 2
