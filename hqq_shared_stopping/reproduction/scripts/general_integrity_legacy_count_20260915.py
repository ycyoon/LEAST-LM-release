"""Invocation-local legacy-HQQ tracing and count intervention for public QA.

The traced legacy body is unchanged. The forced body changes only the loop's
continuation predicate and retains the endpoint from the final executed update.
No HQQ module or Quantizer class attribute is assigned.
"""
import ast
import copy
import inspect
from types import FunctionType

import torch
from hqq.core.quantize import Quantizer


def legacy_body():
    function = inspect.unwrap(Quantizer.optimize_weights)
    assert function.__name__ == 'optimize_weights_proximal_legacy'
    return function


def forced_tree():
    function = legacy_body()
    tree = ast.parse(inspect.getsource(function))
    definition = tree.body[0]
    assert isinstance(definition, ast.FunctionDef)
    definition.decorator_list = []
    old = ast.dump(ast.parse('current_error < best_error', mode='eval').body)
    matches = [node for node in ast.walk(definition) if isinstance(node, ast.If) and ast.dump(node.test) == old]
    assert len(matches) == 1
    test = ast.parse('i + 1 < _forced_count', mode='eval').body
    matches[0].test = test
    ast.fix_missing_locations(tree)
    # Verify this is exactly one comparison substitution in the function body.
    restored = copy.deepcopy(tree)
    replacements = [node for node in ast.walk(restored) if isinstance(node, ast.If) and ast.dump(node.test) == ast.dump(test)]
    assert len(replacements) == 1
    replacements[0].test = ast.parse('current_error < best_error', mode='eval').body
    original = ast.parse(inspect.getsource(function))
    original.body[0].decorator_list = []
    assert ast.dump(restored) == ast.dump(original)
    return tree


def make_optimizer(record, forced_count=None):
    """Return optimizer(**native_parameters, requests=N); fill one trace record."""
    original = legacy_body()
    native_step = original.__globals__['optimize_weights_proximal_legacy_step']
    assert forced_count is None or isinstance(forced_count, int) and 1 <= forced_count <= 20
    record.update(mode='trace' if forced_count is None else 'forced', forced_count=forced_count,
                  executed_updates=0, errors=[], final_update_retained=True)
    def observed_step(*args, **kwargs):
        outputs = native_step(*args, **kwargs)
        W_f = args[0] if args else kwargs['W_f']
        W_r = outputs[0]
        record['errors'].append(float(torch.abs(W_f - W_r).mean().float().item()))
        record['executed_updates'] += 1
        return outputs
    namespace = {**original.__globals__, 'optimize_weights_proximal_legacy_step': observed_step}
    if forced_count is None:
        local = FunctionType(original.__code__, namespace, original.__name__, original.__defaults__, original.__closure__)
        local.__kwdefaults__ = original.__kwdefaults__
        assert local.__code__ is original.__code__
    else:
        namespace['_forced_count'] = forced_count
        exec(compile(forced_tree(), '<public_qa_forced_legacy>', 'exec'), namespace)
        local = namespace[original.__name__]
    invoke = torch.inference_mode()(local)
    def optimizer(*, requests, **parameters):
        assert record['executed_updates'] == 0, 'Optimizer trace must be invocation-local'
        record['requests'] = requests
        record['input_shape'] = list(parameters['tensor'].shape)
        result = invoke(**parameters)
        errors = record['errors']
        record['final_error_nonimproving'] = len(errors) > 1 and not errors[-1] < min(errors[:-1])
        record['stop_reason'] = 'forced_count' if forced_count is not None else (
            'nonimproving_update_retained' if record['final_error_nonimproving'] else 'iteration_limit')
        if forced_count is not None:
            assert record['executed_updates'] == forced_count
        return result
    return optimizer
