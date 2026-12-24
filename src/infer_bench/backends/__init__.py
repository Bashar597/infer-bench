from .hf_compiled import CompiledBackend
from .hf_eager import EagerBackend

_BACKENDS = {"hf_eager": EagerBackend, "hf_compiled": CompiledBackend}


def create_backend(name):
    return _BACKENDS[name]()
