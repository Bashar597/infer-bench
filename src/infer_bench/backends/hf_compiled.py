"""Transformers with a fixed-size KV cache and torch.compile for the decode step."""

import torch
from transformers import CompileConfig

from .hf_eager import EagerBackend


def _compile_config():
    config = CompileConfig()
    config._compile_all_devices = True  # generate() skips the CPU by default; the tests need it
    return config


class CompiledBackend(EagerBackend):
    generate_options = {"cache_implementation": "static", "compile_config": _compile_config()}

    def prepare(self):
        """Forget the graphs of the previous setting.

        Each batch size and cache length needs its own graph. PyTorch stops compiling a
        function after a few recompiles and quietly runs it uncompiled, and generate()
        keeps using the longest cache it has seen. Both would spoil later settings.
        """
        for name in ("_compiled_call", "_last_compile_config", "_previous_max_cache_length"):
            self.model.__dict__.pop(name, None)
        torch.compiler.reset()
        torch._dynamo.utils.counters.clear()  # reset() leaves the statistics alone
        super().prepare()

    def compiled_graphs(self):
        """How many graphs were compiled since prepare(). Zero means compilation did not happen."""
        return torch._dynamo.utils.counters["stats"]["unique_graphs"]

    def unload(self):
        self.prepare()
        super().unload()
