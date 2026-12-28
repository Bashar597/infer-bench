from infer_bench.plot import label_position, longest_prompt_rows


def test_each_model_uses_its_own_longest_prompt():
    rows = [
        {"model": "small", "prompt_length": 128},
        {"model": "small", "prompt_length": 2048},
        {"model": "large", "prompt_length": 128},
        {"model": "large", "prompt_length": 1024},
    ]
    assert longest_prompt_rows(rows) == [rows[1], rows[3]]


def test_a_bar_label_that_would_cross_the_limit_line_goes_after_it():
    # Labels are taken to be 60 units wide, with a gap of 5.
    assert label_position(speed=40, limit=320, width=60, gap=5) == 45
    assert label_position(speed=40, limit=80, width=60, gap=5) == 85
