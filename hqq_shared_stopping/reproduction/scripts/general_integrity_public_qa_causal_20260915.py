"""Prepare/run a finite count-swap check of one ordinary public QA case.

Prepare is CPU only. Run requires an explicitly assigned single CUDA device,
unchanged source freeze and an unused output directory. No case search occurs.
"""
import argparse
import ast
from datetime import datetime, timezone
import hashlib
import inspect
import json
import os
from pathlib import Path
import traceback
from types import FunctionType, SimpleNamespace

import torch
import yaml
from hqq.core.quantize import Quantizer

from general_integrity_collect_v2_20260915 import Collector, digest
from general_integrity_explicit_mask_20260915 import register
from general_integrity_legacy_count_20260915 import legacy_body, forced_tree, make_optimizer
from kv_hqq_scoped_cache_v2 import scoped_quantize


def stamp():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(2 ** 20), b''):
            h.update(chunk)
    return h.hexdigest()


def write(path, value):
    with Path(path).open('x') as f:
        json.dump(value, f, indent=2, ensure_ascii=False)
        f.write('\n')


def fingerprint(value):
    if isinstance(value, torch.Tensor):
        return dict(dtype=str(value.dtype), shape=list(value.shape), float32_sha256=digest(value))
    if isinstance(value, dict):
        return {k: fingerprint(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [fingerprint(v) for v in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, torch.dtype):
        return str(value)
    raise TypeError(type(value))


def inherited_hashes(cfg):
    files = {}
    for path in cfg['inherited_freezes']:
        for name, expected in json.loads(Path(path).read_text())['files'].items():
            assert name not in files or files[name] == expected
            assert sha(name) == expected, name
            files[name] = expected
        files[path] = sha(path)
    return files


def global_bindings():
    function = legacy_body()
    return (Quantizer.optimize_weights, Quantizer.quantize.__func__,
            function.__globals__['optimize_weights_proximal_legacy_step'])


def endpoint_reference(parameters, count):
    """Independent CPU fixed-count endpoint, retaining the last zero update."""
    assert parameters['device'] == 'cpu'
    W = parameters['tensor'].float()
    scale, zero = parameters['scale'].float(), parameters['zero'].float()
    native = legacy_body()
    defaults = native.__defaults__[-2]
    beta = defaults['beta']
    for _ in range(count):
        _, _, zero, scale = native.__globals__['optimize_weights_proximal_legacy_step'](
            W, scale, zero, parameters['min_max'], beta, defaults['lp_norm'], parameters['axis'])
        beta *= defaults['kappa']
    q = torch.round(parameters['tensor'] * scale + zero).clamp_(*parameters['min_max'])
    return q, scale, zero


def controlled_retention_check(cfg):
    """Exercise a non-improving endpoint deterministically, with local step stubs.

    This is a CPU control-flow fixture, not a quantization result or GPU path.
    Actual proximal arithmetic is separately checked on all random fixtures.
    """
    original = legacy_body()
    outputs, counts = {}, {}
    params = dict(tensor=torch.zeros(cfg['cpu_retention_shape']),
                  scale=torch.ones(cfg['cpu_retention_shape'][0], 1),
                  zero=torch.zeros(cfg['cpu_retention_shape'][0], 1),
                  min_max=[0, 3], axis=1, device='cpu')
    for label, forced in [('native', None), ('forced_two', 2), ('forced_one', 1)]:
        seen = [0]
        def step(W_f, scale, zero, min_max, beta, lp_norm, axis):
            index = seen[0]
            seen[0] += 1
            W_r = W_f + cfg['cpu_retention_error_offsets'][index]
            return W_r, torch.zeros_like(W_f), zero + cfg['cpu_retention_zero_increment'], scale
        namespace = {**original.__globals__, 'optimize_weights_proximal_legacy_step': step}
        if forced is None:
            function = FunctionType(original.__code__, namespace, original.__name__, original.__defaults__, original.__closure__)
        else:
            namespace['_forced_count'] = forced
            exec(compile(forced_tree(), '<cpu_retention_fixture>', 'exec'), namespace)
            function = namespace[original.__name__]
        with torch.inference_mode():
            outputs[label] = function(**params)
        counts[label] = seen[0]
    assert counts == dict(native=2, forced_two=2, forced_one=1)
    assert all(torch.equal(a, b) for a,b in zip(outputs['native'], outputs['forced_two']))
    assert not torch.equal(outputs['native'][2], outputs['forced_one'][2])
    assert torch.equal(outputs['native'][2], torch.full_like(params['zero'], 2 * cfg['cpu_retention_zero_increment']))
    return dict(passed=True, purpose='CPU-only controlled branch coverage, no replacement step in GPU execution',
                executed_updates=counts, errors=cfg['cpu_retention_error_offsets'], final_zero_update_retained=True)


def cpu_checks(cfg, source):
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'Prepare requires CUDA_VISIBLE_DEVICES empty'
    assert not torch.cuda.is_initialized()
    torch.set_num_threads(cfg['cpu_threads'])
    identities = global_bindings()
    checks = []
    nonimproving_preserved = 0
    for seed in cfg['cpu_seeds']:
        tensor = torch.randn(cfg['cpu_shape'], generator=torch.Generator().manual_seed(seed), dtype=torch.float32).bfloat16()
        params = dict(nbits=source['methods'][cfg['method']]['bits'], axis=1, group_size=source['group'],
                      device='cpu', compute_dtype=tensor.dtype)
        native = Quantizer.quantize(tensor, **params)
        trace = {}
        traced = scoped_quantize(tensor, make_optimizer(trace), 'scheduled', **params)
        assert fingerprint(native) == fingerprint(traced)
        count = trace['executed_updates']
        own = {}
        replay = scoped_quantize(tensor, make_optimizer(own, count), 'scheduled', **params)
        assert fingerprint(native) == fingerprint(replay)
        W = tensor.float().reshape(-1, source['group'])
        lo, hi = W.min(1, keepdim=True).values, W.max(1, keepdim=True).values
        vmax = 2 ** params['nbits'] - 1
        denom = hi - lo
        scale = torch.where(denom.abs() <= 1e-4, torch.full_like(denom, 1.0), vmax / denom).clamp(max=2e4)
        parameters = dict(tensor=W, scale=scale, zero=-lo * scale, min_max=[0, vmax], axis=1, device='cpu')
        original_endpoint = Quantizer.optimize_weights(**parameters)
        forced_endpoint = None
        for forced_count in cfg['cpu_all_forced_counts']:
            endpoint_trace = {}
            actual = make_optimizer(endpoint_trace, forced_count)(requests=cfg['cpu_shape'][0], **parameters)
            expected = endpoint_reference(parameters, forced_count)
            assert all(torch.equal(a, b) for a, b in zip(actual, expected)), (seed, forced_count)
            if forced_count == count:
                forced_endpoint = actual
        assert all(torch.equal(a, b) for a, b in zip(original_endpoint, forced_endpoint))
        if trace['final_error_nonimproving']:
            previous = endpoint_reference(parameters, count - 1)
            if not torch.equal(original_endpoint[2], previous[2]):
                nonimproving_preserved += 1
        assert global_bindings() == identities
        after = Quantizer.quantize(tensor, **params)
        assert fingerprint(native) == fingerprint(after)
        checks.append(dict(seed=seed, native_updates=count, final_nonimproving=trace['final_error_nonimproving'],
            packed_and_metadata_exact=True, own_count_exact=True,
            all_forced_counts=cfg['cpu_all_forced_counts'], independent_endpoint_exact=True, native_after_exact=True))
    retention = controlled_retention_check(cfg)
    assert global_bindings() == identities
    assert not torch.cuda.is_initialized()
    return dict(passed=True, device='cpu', cuda_initialized=False, checks=checks,
                random_fixtures_with_distinct_nonimproving_endpoint=nonimproving_preserved,
                controlled_nonimproving_retention=retention, global_bindings_unchanged=True)


def prepare(cfg, cfg_path, source):
    root = Path(cfg['root'])
    files = inherited_hashes(cfg)
    checks = cpu_checks(cfg, source)
    write(root / 'CPU_CHECKS.json', checks)
    (root / 'ORIGINAL_LEGACY.py').open('x').write(inspect.getsource(legacy_body()))
    (root / 'FORCED_LEGACY_AST.py').open('x').write(ast.unparse(forced_tree()) + '\n')
    additional = [cfg_path, cfg['source_config'], cfg['input_path'], cfg['baseline_path'], cfg['reference_source_path']]
    additional += cfg['additional_sources']
    additional += [str(root / name) for name in ['CPU_CHECKS.json', 'ORIGINAL_LEGACY.py', 'FORCED_LEGACY_AST.py', 'PROTOCOL.md']]
    for path in additional:
        files[path] = sha(path)
    write(root / 'SOURCE_FREEZE.json', dict(frozen_utc=stamp(), phase='before_any_causal_GPU_generation',
          files=files, conditions=cfg['conditions'], inherited_sources_unchanged=True,
          cpu_checks_passed=True, interpretation=cfg['interpretation']))
    print(json.dumps(dict(status='prepared_not_executed', cpu_checks=checks, frozen_files=len(files))))


class CausalCollector(Collector):
    def cache(self, key):
        cache, events = super().cache(key)
        assert key == self.causal_cfg['method']
        self.active_quantizations, self.active_traces = [], []
        expected_calls = self.causal_cfg['expected_quantization_calls_per_layer']
        assert len(cache.layers) == self.causal_cfg['expected_layers']
        for layer_index, layer in enumerate(cache.layers):
            if self.condition_mode != 'stock':
                layer_calls = [0]
                def local_quantize(tensor, layer_index=layer_index, calls=layer_calls, **parameters):
                    call_index = calls[0]
                    assert call_index < expected_calls, 'Unexpected residual recompression'
                    calls[0] += 1
                    trace = dict(layer=layer_index, kv=['K', 'V'][call_index], call_index=call_index)
                    self.active_traces.append(trace)
                    forced = None if self.condition_mode == 'trace' else self.forced_counts[layer_index][call_index]
                    return scoped_quantize(tensor, make_optimizer(trace, forced), 'scheduled', **parameters)
                layer.quantizer = SimpleNamespace(quantize=local_quantize, cuda=Quantizer.cuda, dequantize=Quantizer.dequantize)
            original = layer._quantize
            layer_calls = [0]
            def captured(tensor, axis, original=original, layer_index=layer_index, calls=layer_calls):
                call_index = calls[0]
                assert call_index < expected_calls, 'Unexpected residual recompression'
                calls[0] += 1
                assert list(tensor.shape) == self.causal_cfg['expected_event_shape'] and axis == 1
                event = dict(layer=layer_index, kv=['K', 'V'][call_index], call_index=call_index,
                             shape=list(tensor.shape), target_unquantized_sha256=digest(tensor[0]))
                self.active_quantizations.append(event)
                result = original(tensor, axis)
                packed, meta = result
                event.update(packed=fingerprint(packed), metadata=fingerprint(meta),
                    target_dequantized_sha256=digest(Quantizer.dequantize(packed, meta)[0]), completed=True)
                return result
            layer._quantize = captured
        return cache, events


def stable_record(record):
    return {key: record[key] for key in ['target', 'companion', 'audit', 'final_inventory',
                                        'quantization_events', 'generation_steps', 'weight_bytes']}


def trace_counts(record, cfg):
    rows = record['optimizer_traces']
    assert len(rows) == cfg['expected_layers'] * cfg['expected_quantization_calls_per_layer']
    counts = [[None] * cfg['expected_quantization_calls_per_layer'] for _ in range(cfg['expected_layers'])]
    for item in rows:
        i, j = item['layer'], item['call_index']
        assert counts[i][j] is None and item['kv'] == ['K', 'V'][j]
        counts[i][j] = item['executed_updates']
    assert all(isinstance(n, int) and 1 <= n <= 20 for row in counts for n in row)
    return counts


def run(cfg, cfg_path, source):
    out = Path(cfg['run_directory'])
    out.mkdir(exist_ok=False)
    completed, results, collector, phase = [], {}, None, 'verify_before_model_load'
    log = (out / 'EVENTS.jsonl').open('x')
    def event(name, **details):
        log.write(json.dumps(dict(utc=stamp(), event=name, **details)) + '\n')
        log.flush()
    try:
        freeze_path = Path(cfg['root']) / 'SOURCE_FREEZE.json'
        freeze = json.loads(freeze_path.read_text())
        for path, expected in freeze['files'].items():
            assert sha(path) == expected, path
        assert str(cfg_path) in freeze['files']
        assert freeze['conditions'] == cfg['conditions']
        visible = os.environ.get('CUDA_VISIBLE_DEVICES', '')
        assert visible and ',' not in visible, 'Assign exactly one GPU explicitly'
        assert torch.cuda.device_count() == 1
        free, total = torch.cuda.mem_get_info()
        assert free >= (cfg['reservation_mib'] + cfg['gpu_safety_reserve_mib']) * 2 ** 20, 'Insufficient reserved GPU headroom'
        row = json.loads(Path(cfg['input_path']).read_text())
        baseline = json.loads(Path(cfg['baseline_path']).read_text())
        assert row['source_id'] == cfg['source_id'] == baseline['source_id']
        assert row['max_new_tokens'] == cfg['max_new_tokens'] < source['residual_length']
        assert source['methods'][cfg['method']] == dict(method='native', bits=2)
        write(out / 'RUN_MANIFEST.json', dict(started_utc=stamp(), config_sha256=sha(cfg_path),
            source_freeze_sha256=sha(freeze_path), conditions=cfg['conditions'], visible_device=visible,
            gpu_name=torch.cuda.get_device_name(), initial_free_bytes=free, total_bytes=total,
            interpretation=cfg['interpretation']))
        phase = 'load_model'
        register(source['attention'])
        collector = CausalCollector(source, cfg['model'])
        collector.causal_cfg = cfg
        batches, plan = collector.plan(row)
        assert plan == baseline['plan'], 'Input/tokenization/width/positions changed'
        write(out / 'INPUT_PLAN.json', plan)
        initial_bindings = global_bindings()
        def one(name, world, mode, forced=None):
            nonlocal phase
            assert name == cfg['conditions'][len(completed)]
            phase = name
            event('condition_started', condition=name, world=world, mode=mode, forced_counts=forced)
            collector.condition_mode, collector.forced_counts = mode, forced
            record = collector.generate(cfg['method'], batches[world], row)
            record['quantized_prefix_fingerprints'] = collector.active_quantizations
            record['optimizer_traces'] = collector.active_traces
            results[name] = record
            write(out / f'{name}.json', record)
            assert all(len(e) == cfg['expected_quantization_calls_per_layer'] for e in record['quantization_events'])
            assert record['generation_steps'] <= cfg['max_new_tokens']
            assert len(record['quantized_prefix_fingerprints']) == cfg['expected_layers'] * cfg['expected_quantization_calls_per_layer']
            assert all(e['completed'] for e in record['quantized_prefix_fingerprints'])
            assert global_bindings() == initial_bindings
            completed.append(name)
            event('condition_completed', condition=name, record_sha256=sha(out / f'{name}.json'))
            return record
        stock = [one('stock_' + label, world, 'stock') for world, label in enumerate(['A', 'B'])]
        for world in range(2):
            assert stable_record(stock[world]) == stable_record(baseline['native2'][world]), 'Stock baseline no longer reproduces; stop before trace/intervention'
        assert stock[0]['audit']['first_target_logits_sha256'] == stock[1]['audit']['first_target_logits_sha256']
        event('stock_baseline_gate_passed')
        traced = [one('trace_' + label, world, 'trace') for world, label in enumerate(['A', 'B'])]
        for world in range(2):
            assert stable_record(traced[world]) == stable_record(stock[world]), 'Trace changed stock outputs/audit/inventory'
            assert traced[world]['quantized_prefix_fingerprints'] == stock[world]['quantized_prefix_fingerprints'], 'Trace changed packed cache or metadata'
        counts = [trace_counts(record, cfg) for record in traced]
        write(out / 'NATIVE_TRACE_COUNTS.json', dict(world_A=counts[0], world_B=counts[1],
            differing_layer_kv=sum(a != b for aa, bb in zip(counts[0], counts[1]) for a, b in zip(aa, bb))))
        event('trace_equivalence_gate_passed')
        own = [one('own_' + label, world, 'forced', counts[world]) for world, label in enumerate(['A', 'B'])]
        for world in range(2):
            assert stable_record(own[world]) == stable_record(stock[world]), 'Own-count replay failed'
            assert own[world]['quantized_prefix_fingerprints'] == stock[world]['quantized_prefix_fingerprints']
            assert trace_counts(own[world], cfg) == counts[world]
        event('own_count_equivalence_gate_passed')
        cross = [one('cross_' + label, world, 'forced', counts[1-world]) for world, label in enumerate(['A', 'B'])]
        for world in range(2):
            assert trace_counts(cross[world], cfg) == counts[1-world]
            assert cross[world]['audit']['first_target_logits_sha256'] == stock[world]['audit']['first_target_logits_sha256']
        after = [one('stock_after_' + label, world, 'stock') for world, label in enumerate(['A', 'B'])]
        for world in range(2):
            assert stable_record(after[world]) == stable_record(stock[world]), 'Post-intervention native changed'
            assert after[world]['quantized_prefix_fingerprints'] == stock[world]['quantized_prefix_fingerprints']
        comparison = []
        for world in range(2):
            same, other = stock[world], stock[1-world]
            cross_hashes = [e['target_dequantized_sha256'] for e in cross[world]['quantized_prefix_fingerprints']]
            other_hashes = [e['target_dequantized_sha256'] for e in other['quantized_prefix_fingerprints']]
            comparison.append(dict(world=world, count_schedule_from_world=1-world,
                target_exactly_matches_opposite_native=cross[world]['target'] == other['target'],
                target_exactly_matches_own_native=cross[world]['target'] == same['target'],
                target_prefix_layer_kv_matches_opposite_native=[a == b for a,b in zip(cross_hashes,other_hashes)],
                cross_target=cross[world]['target'], own_native_target=same['target'], opposite_native_target=other['target']))
        assert completed == cfg['conditions']
        write(out / 'COMPLETE.json', dict(finished_utc=stamp(), validity_gates_passed=True,
            conditions_completed=completed, comparisons=comparison,
            bidirectional_target_swap=all(r['target_exactly_matches_opposite_native'] for r in comparison),
            interpretation=cfg['interpretation'], results_are_not_required_to_swap_for_a_valid_completed_check=True))
        event('run_completed', validity_gates_passed=True)
    except BaseException as exc:
        write(out / 'FAILURE.json', dict(failed_utc=stamp(), phase=phase, exception_type=type(exc).__name__,
            error=str(exc), traceback=traceback.format_exc(), completed_conditions=completed,
            uncompleted_conditions=[name for name in cfg['conditions'] if name not in completed],
            partial_quantizations=getattr(collector, 'active_quantizations', []),
            partial_optimizer_traces=getattr(collector, 'active_traces', []),
            cross_interpretation_valid=False))
        event('run_failed', phase=phase, error=str(exc))
        raise
    finally:
        log.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--mode', choices=['prepare', 'run'], required=True)
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    source = yaml.safe_load(Path(cfg['source_config']).read_text())
    if args.mode == 'prepare':
        prepare(cfg, args.config, source)
    else:
        run(cfg, args.config, source)


if __name__ == '__main__':
    main()
