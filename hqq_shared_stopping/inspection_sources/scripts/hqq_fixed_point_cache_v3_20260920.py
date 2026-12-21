"""Experimental fixed-budget shortcut with the original cache lifecycle."""
from hqq.core.quantize import Quantizer
from transformers import QuantizedCache
from transformers.cache_utils import HQQQuantizedLayer


def packet_from_result(tensor, result, group=64):
    packing = Quantizer.bit_to_packing[4]
    meta = dict(nbits=4, group_size=group, shape=tensor.shape,
                scale=result['scale'], zero=result['zero'], axis=1, packing=packing,
                unpack_view_dtype=Quantizer.unpack_view_dtype[packing],
                view_as_float=False, compute_dtype=tensor.dtype)
    return Quantizer.pack[packing](result['codes']), meta


class FixedPointHQQQuantizedLayer(HQQQuantizedLayer):
    def __init__(self, policy, iterations, **kwargs):
        super().__init__(**kwargs)
        assert self.nbits == 4 and self.axis_key == self.axis_value == 1
        assert self.q_group_size == 64
        assert policy in ['fixed', 'fixed_certified', 'fixed_plateau']
        self.policy, self.iterations = policy, iterations

    def _quantize(self, tensor, axis):
        from hqq_fixed_point_fused_v3_20260920 import solve
        assert axis == 1 and tensor.shape[-1] % self.q_group_size == 0
        result = solve(tensor.contiguous(), self.policy, self.iterations, self.q_group_size)
        return packet_from_result(tensor, result, self.q_group_size)


def fixed_point_cache(model_config, policy, iterations, group=64, residual=128):
    cache = QuantizedCache(backend='hqq', config=model_config, nbits=4,
        axis_key=1, axis_value=1, q_group_size=group, residual_length=residual)
    cache.layers = [FixedPointHQQQuantizedLayer(policy, iterations,
        nbits=4, axis_key=1, axis_value=1, q_group_size=group, residual_length=residual)
        for _ in cache.layers]
    return cache
