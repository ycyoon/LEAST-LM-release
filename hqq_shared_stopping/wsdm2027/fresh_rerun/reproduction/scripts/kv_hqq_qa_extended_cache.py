"""Existing fixed/best and native slow alternatives with invocation-local binding."""
import ast
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import torch
from hqq.core.quantize import Quantizer
import hqq.core.optimize as optimize
from transformers import QuantizedCache
from transformers.cache_utils import HQQQuantizedLayer

from kv_hqq_qa_cache import cache_inventory, make_cache as original_cache, make_layer as original_layer
from kv_hqq_scoped_cache_v2 import scoped_quantize


def load_local_optimizer(path):
    tree = ast.parse(Path(path).read_text())
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'local_optimizer')
    namespace = {'torch': torch, 'optimize': optimize}
    exec(compile(ast.Module(body=[function], type_ignores=[]), path, 'exec'), namespace)
    return namespace['local_optimizer']


def selected_optimizer(local, method, dtype):
    selected = optimize.optimize_weights_proximal_slow if method == 'slow' else partial(local, mode=method, output_dtype=dtype)
    def invoke(*, requests, **parameters):
        return selected(**parameters)
    return invoke


class ExtendedHQQQuantizedLayer(HQQQuantizedLayer):
    def __init__(self, method, local, **kwargs):
        super().__init__(**kwargs)
        assert method in ['fixed', 'best', 'slow']
        def quantize(tensor, **parameters):
            optimizer = selected_optimizer(local, method, tensor.dtype)
            return scoped_quantize(tensor, optimizer, 'scheduled', **parameters)
        self.quantizer = SimpleNamespace(quantize=quantize, cuda=Quantizer.cuda, dequantize=Quantizer.dequantize)


def make_layer(method, bits, group, residual, optimizer):
    if method not in ['fixed', 'best', 'slow']:
        return original_layer(method, bits, group, residual, optimizer)
    return ExtendedHQQQuantizedLayer(method, optimizer, nbits=bits, axis_key=1, axis_value=1,
                                    q_group_size=group, residual_length=residual)


def make_cache(config, method, bits, group, residual, optimizer):
    if method not in ['fixed', 'best', 'slow']:
        return original_cache(config, method, bits, group, residual, optimizer)
    cache = QuantizedCache(backend='hqq', config=config, nbits=bits, axis_key=1, axis_value=1,
                          q_group_size=group, residual_length=residual)
    cache.layers = [make_layer(method, bits, group, residual, optimizer) for _ in cache.layers]
    return cache
