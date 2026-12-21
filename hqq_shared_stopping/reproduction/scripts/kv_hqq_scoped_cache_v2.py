"""Instance-local optimizer injection into the unchanged native quantizer body.

This removes process-global optimizer rebinding. It does not establish timing
isolation, a complete serving integration, or a new quantization objective.
"""
from types import FunctionType, SimpleNamespace

from hqq.core.quantize import Quantizer
from transformers.cache_utils import HQQQuantizedLayer

def scoped_quantize(tensor, optimizer, mode, **kwargs):
    assert tensor.ndim == 4 and kwargs['axis'] == 1
    assert tensor.shape[-1] % kwargs['group_size'] == 0
    if mode == 'none':
        return Quantizer.quantize(tensor, optimize=False, **kwargs)
    assert mode == 'scheduled'
    requests = int(tensor.shape[0])
    def local_optimizer(**parameters):
        return optimizer(**parameters, requests=requests)
    binding = type('RequestBoundQuantizer', (Quantizer,), {
        'optimize_weights': staticmethod(local_optimizer)})
    original = Quantizer.quantize.__func__
    # The code object and defaults are unchanged. Only this invocation's global
    # name lookup for Quantizer is rebound; no module/class attribute is written.
    local = FunctionType(original.__code__, {**original.__globals__, 'Quantizer': binding},
                         original.__name__, original.__defaults__, original.__closure__)
    local.__kwdefaults__ = original.__kwdefaults__
    assert local.__code__ is original.__code__
    return local(binding, tensor, **kwargs)


class ScopedHQQQuantizedLayer(HQQQuantizedLayer):
    def __init__(self, mode, optimizer, **kwargs):
        super().__init__(**kwargs)
        assert self.axis_key == self.axis_value == 1
        assert mode in ['scheduled', 'none']
        self.mode = mode
        def quantize(tensor, **parameters):
            return scoped_quantize(tensor, optimizer, mode, **parameters)
        self.quantizer = SimpleNamespace(quantize=quantize, cuda=Quantizer.cuda,
                                        dequantize=Quantizer.dequantize)
