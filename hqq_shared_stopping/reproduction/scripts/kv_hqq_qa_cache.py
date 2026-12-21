"""Native-cache factory and physical payload accounting for the QA study."""
import torch
from transformers import DynamicCache, QuantizedCache
from transformers.cache_utils import QuantoQuantizedLayer

from kv_hqq_scoped_cache_v2 import ScopedHQQQuantizedLayer


def make_layer(method, bits, group, residual, optimizer):
    axis = 0 if method == 'quanto' else 1
    options = dict(nbits=bits, axis_key=axis, axis_value=axis,
                   q_group_size=group, residual_length=residual)
    if method == 'quanto':
        return QuantoQuantizedLayer(**options)
    return ScopedHQQQuantizedLayer(method, optimizer, **options)


def make_cache(config, method, bits, group, residual, optimizer):
    if method == 'full':
        return DynamicCache(config=config)
    cache = QuantizedCache(backend='quanto' if method == 'quanto' else 'hqq',
                          config=config, nbits=bits, q_group_size=group,
                          residual_length=residual,
                          axis_key=0 if method == 'quanto' else 1,
                          axis_value=0 if method == 'quanto' else 1)
    if method != 'quanto':
        cache.layers = [make_layer(method, bits, group, residual, optimizer) for _ in cache.layers]
    return cache


def physical_tensors(value):
    # Quanto wrapper subclasses have no ordinary storage. Descend through their
    # declared tensor fields, including PackedTensor, rather than count a dense view.
    if isinstance(value, torch.Tensor):
        if hasattr(value, '__tensor_flatten__'):
            names, _ = value.__tensor_flatten__()
            for name in names:
                yield from physical_tensors(getattr(value, name))
        else:
            yield value
    elif isinstance(value, dict):
        for child in value.values():
            yield from physical_tensors(child)
    elif isinstance(value, (list, tuple)):
        for child in value:
            yield from physical_tensors(child)


def storage_inventory(value):
    unique = {}
    for tensor in physical_tensors(value):
        storage = tensor.untyped_storage()
        key = (str(tensor.device), storage.data_ptr())
        unique[key] = {'device': str(tensor.device), 'dtype': str(tensor.dtype),
                       'shape': list(tensor.shape), 'bytes': storage.nbytes()}
    return list(unique.values())


def cache_inventory(cache):
    prefix, residual = [], []
    for layer in cache.layers:
        prefix.extend([getattr(layer, '_quantized_keys', None),
                       getattr(layer, '_quantized_values', None)])
        residual.extend([layer.keys, layer.values])
    a, b, total = [storage_inventory(v) for v in [prefix, residual, [prefix, residual]]]
    return {'prefix': a, 'residual': b, 'prefix_bytes': sum(x['bytes'] for x in a),
            'residual_bytes': sum(x['bytes'] for x in b),
            'total_bytes': sum(x['bytes'] for x in total)}
