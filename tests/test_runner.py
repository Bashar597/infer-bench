from infer_bench.runner import revision_from_path


def test_revision_is_read_from_the_hub_cache_path():
    path = "/root/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/7ae557604adf67be/config.json"
    assert revision_from_path(path) == "7ae557604adf67be"


def test_a_local_model_has_no_revision():
    assert revision_from_path("/home/me/tiny-llama/config.json") is None
