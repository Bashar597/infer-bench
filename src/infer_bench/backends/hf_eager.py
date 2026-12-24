"""Plain Hugging Face Transformers: the baseline."""

import gc
import time

import torch
from transformers import AutoModelForCausalLM, BitsAndBytesConfig, GenerationConfig

from ..metrics import GenerationTiming


def free_memory():
    gc.collect()
    torch.cuda.empty_cache()


class TokenClock:
    """A streamer that notes when each new token reaches the CPU.

    generate() copies every token to the CPU before it calls put(), and that copy waits
    for the GPU to finish, so the clock is never read too early.
    """

    def __init__(self):
        self.times = []
        self._saw_prompt = False

    def put(self, tokens):
        if self._saw_prompt:
            self.times.append(time.perf_counter())
        self._saw_prompt = True  # the first call only hands back the prompt

    def end(self):
        pass


class EagerBackend:
    generate_options = {}

    def __init__(self):
        self.model = None

    def load(self, model_id, precision):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        if precision == "int8":
            options = {"quantization_config": BitsAndBytesConfig(load_in_8bit=True), "dtype": torch.float16}
        elif precision in ("fp32", "fp16"):
            options = {"dtype": torch.float32 if precision == "fp32" else torch.float16}
        else:
            raise ValueError(f"unknown precision {precision!r}")
        self.model = AutoModelForCausalLM.from_pretrained(model_id, device_map=device, **options).eval()
        # Start from a blank generation config. The one shipped with a model can add
        # sampling or a repetition penalty, and its end token would cut answers short.
        self.model.generation_config = GenerationConfig(do_sample=False, use_cache=True, pad_token_id=0)

    def prepare(self):
        """Called before each new setting."""
        free_memory()

    def generate(self, input_ids, new_tokens):
        """Greedily generate exactly new_tokens per prompt. Returns the timing and the new tokens."""
        input_ids = input_ids.to(self.model.device)
        clock = TokenClock()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        start = time.perf_counter()
        output = self.model.generate(
            input_ids,
            attention_mask=torch.ones_like(input_ids),
            max_new_tokens=new_tokens,
            streamer=clock,
            **self.generate_options,
        )
        return GenerationTiming(start, clock.times), output[:, input_ids.shape[1] :].cpu()

    def compiled_graphs(self):
        return 0

    def unload(self):
        self.model = None
        free_memory()
