"""Instance-local, static per-layer HQQ iteration budgets."""
from functools import partial

from hqq_active_request_20260915 import fixed_optimizer, native_parameters
from kv_hqq_qa_cache import make_layer


def layer_for_steps(steps, group, residual):
    if steps < 0 or int(steps) != steps:
        raise ValueError('Iterations must be a nonnegative integer')
    optimizer = partial(fixed_optimizer, opt_params={**native_parameters(), 'iters': steps})
    return make_layer('none' if steps == 0 else 'scheduled', 4, group, residual, optimizer)


def budget_cache(model_config, budgets, group, residual):
    from transformers import QuantizedCache
    cache = QuantizedCache(backend='hqq', config=model_config, nbits=4,
                          axis_key=1, axis_value=1, q_group_size=group,
                          residual_length=residual)
    if len(budgets) != len(cache.layers):
        raise ValueError('One explicit budget per model layer is required')
    cache.layers = [layer_for_steps(k, group, residual) for k in budgets]
    return cache
