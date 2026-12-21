"""Native independent HQQ endpoints with periodic host compaction checks.

Every iteration freezes each request after its native final failing update.
The host reads alive flags only at a configured stride; completed requests may
be computed redundantly until that boundary but their retained state is frozen.
No algorithmic novelty, quality gain, or generation speedup is asserted.
"""
from __future__ import annotations
from a6000_tensor_inputs_20260917 import prepare_case

import argparse
import datetime as dt
import functools
import hashlib
import importlib.util
import itertools
import json
import math
import os
from pathlib import Path
import random
import shutil
import statistics
import subprocess
import time

import torch
import yaml
import hqq.core.optimize as optimize
from hqq.core.quantize import Quantizer


@torch.inference_mode()
def chunked_request_optimizer(tensor, scale, zero, min_max, axis=1, device=None,
                              opt_params=None, verbose=False, *, requests,
                              sync_stride, counts=None, trace=None):
    """Native optimizer interface plus requests and explicit sync_stride.

    Equal-sized contiguous request rows, axis=1. NaN/Inf error comparisons use
    the native strict `<` rule. Inactive rows never resume or alter their saved
    endpoint. Optional trace reports algorithmic operations, not timings.
    """
    if requests < 1 or sync_stride < 1 or axis != 1 or tensor.ndim != 2 or tensor.shape[0] % requests:
        raise ValueError('Positive requests/stride, axis=1, equally sized contiguous request rows required')
    if verbose:
        raise ValueError('verbose mode is unsupported')
    if opt_params is None:
        import inspect
        opt_params = dict(inspect.signature(optimize.optimize_weights_proximal_legacy).parameters['opt_params'].default)
    target_device = tensor.device if device is None else torch.device(device)
    dtype = torch.float16 if target_device.type == 'cuda' else torch.float32
    rows, columns = tensor.shape[0] // requests, tensor.shape[1]
    work = tensor.to(device=target_device, dtype=dtype).reshape(requests, rows, columns)
    scales = scale.to(device=target_device, dtype=dtype).reshape(requests, rows, 1)
    zeros = zero.to(device=target_device, dtype=dtype).reshape(requests, rows, 1)
    final_scale, final_zero = scales, zeros.clone()
    final_counts = torch.zeros(requests, device=target_device, dtype=torch.int32)
    ids = torch.arange(requests, device=target_device)
    active_count = requests
    alive = torch.ones(requests, device=target_device, dtype=torch.bool)
    best = torch.full((requests,), torch.inf, device=target_device, dtype=torch.float32)
    steps = torch.zeros(requests, device=target_device, dtype=torch.int32)
    beta = opt_params['beta']
    host_reads, physical_updates, iteration = 0, 0, 0
    for iteration in range(opt_params['iters']):
        reconstructed, _, candidate, _ = optimize.optimize_weights_proximal_legacy_step(
            work.reshape(-1, columns), scales.reshape(-1, 1), zeros.reshape(-1, 1),
            min_max, beta, opt_params['lp_norm'], axis)
        candidate = candidate.reshape(active_count, rows, 1)
        errors = (work - reconstructed.reshape_as(work)).abs()
        current = torch.stack([errors[index].mean().float() for index in range(active_count)])
        # Preserve the final non-improving update exactly as native legacy does.
        zeros = torch.where(alive[:, None, None], candidate, zeros)
        steps = steps + alive.to(steps.dtype)
        improved = current < best
        best = torch.where(alive & improved, current, best)
        alive = alive & improved
        physical_updates += active_count
        beta *= opt_params['kappa']
        last = iteration + 1 == opt_params['iters']
        boundary = (iteration + 1) % sync_stride == 0
        if boundary or last:
            final_zero.index_copy_(0, ids, zeros)
            final_counts.index_copy_(0, ids, steps)
            if last:
                break  # No host stopping read is necessary at the public cap.
            keep_flags = alive.tolist()
            host_reads += 1
            keep = [index for index, flag in enumerate(keep_flags) if flag]
            if not keep:
                break
            if len(keep) < active_count:
                index = torch.tensor(keep, device=target_device, dtype=torch.long)
                work = work.index_select(0, index)
                scales = scales.index_select(0, index)
                zeros = zeros.index_select(0, index)
                ids = ids.index_select(0, index)
                best = best.index_select(0, index)
                steps = steps.index_select(0, index)
                alive = alive.index_select(0, index)
                active_count = len(keep)
    if counts is not None:
        counts.extend(final_counts.tolist())
    if trace is not None:
        trace.update({'compaction_host_stop_reads': host_reads,
                      'physical_request_updates': physical_updates,
                      'global_iterations_computed': iteration + 1,
                      'diagnostic_counts_read_excluded_from_host_stop_reads': counts is not None})
    final_scale = final_scale.reshape(-1, 1).to(tensor.device)
    final_zero = final_zero.reshape(-1, 1).to(tensor.device)
    codes = (tensor * final_scale + final_zero).round().clamp_(*min_max)
    return codes, final_scale, final_zero


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def load_baseline(path):
    spec = importlib.util.spec_from_file_location('hqq_active_frozen_baseline', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def configurations(path):
    cfg = yaml.safe_load(Path(path).read_text())
    base = yaml.safe_load(Path(cfg['baseline_config']).read_text())
    timing = yaml.safe_load(Path(cfg['timing_config']).read_text())
    return cfg, base, timing


def freeze(config_path, cfg, base):
    root = Path(cfg['provenance_root'])
    destination = root / 'FREEZE.json'
    assert not destination.exists(), 'Preserve prior frozen version; use new amendment paths'
    files = [Path(__file__).resolve(), Path(config_path).resolve(), Path(cfg['baseline_source']).resolve(),
             Path(cfg['baseline_config']).resolve(), Path(cfg['reference_cases']).resolve(),
             Path(cfg['timing_config']).resolve(), Path(base['scheduled_source']).resolve()]
    files += sorted((Path(cfg['hqq_root']) / 'hqq/core').glob('*.py'))
    entries = []
    for index, path in enumerate(files):
        archive = root / 'sources' / f'{index:02d}_{path.name}'
        archive.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, archive)
        entries.append({'path': str(path), 'sha256': sha(path), 'archive': str(archive.resolve())})
    dump(destination, {'frozen_at': now(), 'files': entries, 'primary_stride': cfg['primary_stride'],
                       'all_strides_reported': cfg['strides'], 'correctness_or_timing_executed': False})
    print(json.dumps({'frozen': str(destination), 'files': len(entries), 'sha256': sha(destination)}), flush=True)


def verify_freeze(cfg):
    path = Path(cfg['provenance_root']) / 'FREEZE.json'
    manifest = json.loads(path.read_text())
    assert all(sha(item['path']) == item['sha256'] == sha(item['archive']) for item in manifest['files'])
    return {'path': str(path), 'sha256': sha(path), 'files': len(manifest['files'])}


def gpu_guard(physical, fraction, minimum_free, require_idle=False):
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == str(physical)
    assert 0 < fraction <= .04
    report = subprocess.check_output(['nvidia-smi', '-i', str(physical), '--query-gpu=index,uuid,memory.total,memory.used,utilization.gpu', '--format=csv,noheader,nounits'], text=True).strip()
    index, uuid, total, used, utilization = [part.strip() for part in report.split(',')]
    assert int(index) == physical and float(total) - float(used) >= minimum_free, report
    processes = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid,used_gpu_memory', '--format=csv,noheader,nounits'], text=True)
    on_gpu = [line for line in processes.splitlines() if line.split(',')[0].strip() == uuid]
    if require_idle:
        assert not on_gpu, f'GPU {physical} still has compute processes: {on_gpu}'
    torch.cuda.set_per_process_memory_fraction(fraction)
    return {'gpu_report': report, 'existing_compute_processes': on_gpu, 'memory_fraction_cap': fraction,
            'allocator_cap_mib': float(total) * fraction, 'timing_exclusive_guard': require_idle}


def tensor_equal_with_nonfinite(actual, expected):
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        return False
    if not actual.is_floating_point():
        return bool(torch.equal(actual, expected))
    # torch.equal treats matching NaNs as unequal, so compare exceptional masks
    # and require exact equality on every remaining value (including infinities).
    a_nan, b_nan = torch.isnan(actual), torch.isnan(expected)
    return bool(torch.equal(a_nan, b_nan) and torch.equal(actual[~a_nan], expected[~b_nan]))


def output_check(result, reference, counts, reference_counts, shape, bits, group, baseline):
    names = ['codes', 'inverse_scale', 'zero']
    checks = {name + '_native_exact': tensor_equal_with_nonfinite(value, expected)
              for name, value, expected in zip(names, result, reference)}
    checks['counts_native_exact'] = counts == reference_counts
    packing = Quantizer.bit_to_packing[bits]
    packets = [Quantizer.pack[packing](output[0]) for output in [result, reference]]
    checks['packed_codes_native_exact'] = bool(torch.equal(*packets))
    scales = [1. / output[1] for output in [result, reference]]
    checks['stored_scale_native_exact'] = tensor_equal_with_nonfinite(*scales)
    reconstructions = []
    byte_counts = []
    for output, packet, stored_scale in zip([result, reference], packets, scales):
        meta = {'nbits': bits, 'group_size': group, 'shape': torch.Size(shape), 'scale': stored_scale,
                'zero': output[2], 'axis': 1, 'packing': packing, 'view_as_float': False}
        reconstructions.append(Quantizer.dequantize(packet, meta))
        byte_counts.append(packet.numel() * packet.element_size() + sum(meta[key].numel() * meta[key].element_size() for key in ['scale', 'zero']))
    checks['reconstruction_native_exact'] = tensor_equal_with_nonfinite(*reconstructions)
    checks['resident_bytes_equal'] = byte_counts[0] == byte_counts[1]
    checks['resident_bytes'] = byte_counts[0]
    checks['counts'] = counts
    checks['nonfinite_counts'] = {name: {'nan': int(torch.isnan(value).sum()), 'inf': int(torch.isinf(value).sum())}
                                  for name, value in zip(names, result)}
    checks['packed_codes_sha256'] = baseline.tensor_digest(packets[0])
    checks['nan_equality_rule'] = 'same NaN positions and exact non-NaN values; no sanitization or tolerance'
    return checks


def initial_kwargs(tensor, bits, base, device):
    work = tensor.float().reshape(-1, base['group_size'])
    lower, upper = work.min(dim=1, keepdim=True).values, work.max(dim=1, keepdim=True).values
    denominator = upper - lower
    bounds = [0, 2 ** bits - 1]
    scale = bounds[1] / denominator
    scale = torch.where(denominator.abs() <= base['initialization']['small_denominator'], torch.ones_like(scale), scale)
    scale = scale.clamp(max=base['initialization']['max_inverse_scale'])
    return {'tensor': work, 'scale': scale, 'zero': -lower * scale, 'min_max': bounds,
            'axis': 1, 'device': device, 'opt_params': base['optimizer'], 'requests': tensor.shape[0]}


def cpu_cases(cfg, base):
    options = cfg['cpu_finite']
    combinations = itertools.product(options['requests'], options['input_dtypes'], options['bits'], options['distributions'])
    for index, (requests, dtype, bits, distribution) in enumerate(combinations):
        shape = (requests, 1, options['groups_per_request'], base['group_size'])
        generator = torch.Generator().manual_seed(base['seed'] + index)
        tensor = torch.randn(shape, generator=generator)
        original = next(item for item in base['distributions'] if item['name'] == distribution)
        cycle = original['request_scale_cycle']
        tensor *= torch.tensor([cycle[i % len(cycle)] for i in range(requests)])[:, None, None, None]
        if original.get('outlier_stride'):
            tensor.reshape(-1)[::original['outlier_stride']] *= original['outlier_multiplier']
        tensor = tensor.to(getattr(torch, dtype))
        yield {'phase': 'cpu_finite', 'case': index, 'bits': bits, 'shape': list(shape), 'distribution': distribution,
               'input_dtype': dtype}, tensor, initial_kwargs(tensor, bits, base, 'cpu')


def edge_cases(cfg, base, device):
    options = cfg['edge_cases']
    for index, (bits, kind) in enumerate(itertools.product(options['bits'], options['kinds'])):
        shape = (options['requests'], 1, options['groups_per_request'], base['group_size'])
        generator = torch.Generator(device=device).manual_seed(options['seed'] + index)
        tensor = torch.randn(shape, generator=generator, device=device, dtype=getattr(torch, options['input_dtype']))
        first = tensor[0].reshape(-1)
        if kind == 'constant_zero': tensor[0].zero_()
        elif kind == 'constant_nonzero': tensor[0].fill_(options['constant_value'])
        elif kind == 'nan_one_request': first[0] = torch.nan
        elif kind == 'positive_inf_one_request': first[0] = torch.inf
        elif kind == 'negative_inf_one_request': first[0] = -torch.inf
        elif kind == 'finite_overflow_on_cuda': first[0] = options['overflow_value']
        kwargs = initial_kwargs(tensor, bits, base, device)
        if kind == 'nan_scale_one_request': kwargs['scale'][0] = torch.nan
        if kind == 'nan_zero_one_request': kwargs['zero'][0] = torch.nan
        yield {'phase': device + '_edge', 'case': index, 'kind': kind, 'bits': bits, 'shape': list(shape),
               'input_dtype': options['input_dtype']}, tensor, kwargs


def methods(cfg, base, baseline):
    result = {'serial_native': baseline.serial_native, 'request_scheduled': baseline.load_scheduled(base['scheduled_source']),
              'active_compaction': baseline.active_request_optimizer, 'fixed20': baseline.fixed_optimizer}
    result.update({f'chunked{stride}': functools.partial(chunked_request_optimizer, sync_stride=stride) for stride in cfg['strides']})
    return result


def check_case(metadata, tensor, kwargs, cfg, base, baseline, functions):
    reference_counts = []
    reference = functions['serial_native'](**kwargs, counts=reference_counts)
    record = {**metadata, 'input_sha256': baseline.tensor_digest(tensor), 'native_counts': reference_counts, 'methods': {}}
    for name, function in functions.items():
        counts, trace = [], {}
        if name == 'serial_native':
            output, counts = reference, reference_counts
        else:
            extra = {'trace': trace} if name.startswith('chunked') else {}
            output = function(**kwargs, counts=counts, **extra)
        result = output_check(output, reference, counts, reference_counts, tensor.shape, metadata['bits'], base['group_size'], baseline)
        if trace:
            result['operation_trace'] = trace
            result['logical_request_updates'] = sum(counts)
            result['every_step_active_host_reads_reference'] = max(reference_counts)
        record['methods'][name] = result
        if name != 'fixed20':
            assert all(value for key, value in result.items() if key.endswith('_native_exact')), (metadata, name, result)
        del output
    return record


def correctness(config_path, cfg, base):
    frozen = verify_freeze(cfg)
    output_root = Path(cfg['artifact_root']) / 'correctness'
    output_root.mkdir(parents=True, exist_ok=False)
    baseline = load_baseline(cfg['baseline_source'])
    functions = methods(cfg, base, baseline)
    torch.set_num_threads(cfg['torch_threads'])
    records = []
    with torch.inference_mode(), (output_root / 'CASES.jsonl').open('x') as handle:
        for generator in [cpu_cases(cfg, base), edge_cases(cfg, base, 'cpu')]:
            for metadata, tensor, kwargs in generator:
                record = check_case(metadata, tensor, kwargs, cfg, base, baseline, functions)
                records.append(record)
                handle.write(json.dumps(record, allow_nan=False) + '\n'); handle.flush()
        assert not torch.cuda.is_initialized(), 'CPU checks unexpectedly initialized CUDA'
        guard = gpu_guard(cfg['physical_gpu'], cfg['maximum_memory_fraction'], cfg['minimum_free_mib'])
        dump(output_root / 'ENVIRONMENT.json', {'started_gpu_at': now(), 'source_freeze': frozen, 'guard': guard,
                                              'torch': torch.__version__, 'timing_measured': False})
        prior = {row['case']: row for row in map(json.loads, Path(cfg['reference_cases']).read_text().splitlines())}
        combinations = list(itertools.product(base['shapes'], base['requests'], base['input_dtypes'], base['bits'], base['distributions']))
        for index, (shape, requests, dtype, bits, distribution) in enumerate(combinations):
            tensor, kwargs = prepare_case(base, shape, requests, dtype, bits, distribution, base['seed'] + index)
            assert baseline.tensor_digest(tensor) == prior[index]['input_sha256'], f'Prior 72-case input changed: {index}'
            metadata = {'phase': 'gpu_prior72', 'case': index, 'shape': list(tensor.shape), 'bits': bits,
                        'input_dtype': dtype, 'distribution': distribution['name'], 'same_prior_input_verified': True}
            record = check_case(metadata, tensor, kwargs, cfg, base, baseline, functions)
            records.append(record)
            handle.write(json.dumps(record, allow_nan=False) + '\n'); handle.flush()
            print(json.dumps({'gpu_cases_completed': index + 1, 'gpu_cases_expected': len(combinations),
                              'native_counts': record['native_counts'], 'all_strides_exact': True}), flush=True)
            del tensor, kwargs
        for metadata, tensor, kwargs in edge_cases(cfg, base, 'cuda'):
            record = check_case(metadata, tensor, kwargs, cfg, base, baseline, functions)
            records.append(record)
            handle.write(json.dumps(record, allow_nan=False) + '\n'); handle.flush()
    peak = torch.cuda.max_memory_allocated()
    summary = {'completed_at': now(), 'passed': True, 'primary_stride': cfg['primary_stride'],
               'phase_counts': {phase: sum(record['phase'] == phase for record in records) for phase in sorted({record['phase'] for record in records})},
               'gpu_prior_cases': len(combinations), 'gpu_prior_stride_checks': len(combinations) * len(cfg['strides']),
               'all_strides_exact_native': cfg['strides'], 'peak_allocated_bytes': peak, 'gpu_guard': guard,
               'source_freeze_reverified': verify_freeze(cfg), 'timing_measured': False,
               'fixed20_endpoint_differences_are_allowed': True}
    stride_stats = []
    for stride in cfg['strides']:
        selected = [record for record in records if record['phase'] == 'gpu_prior72']
        stride_stats.append({'stride': stride, 'cases': len(selected),
                             'compaction_host_stop_reads': sum(record['methods'][f'chunked{stride}']['operation_trace']['compaction_host_stop_reads'] for record in selected),
                             'every_step_active_reference_host_reads': sum(max(record['native_counts']) for record in selected),
                             'physical_request_updates': sum(record['methods'][f'chunked{stride}']['operation_trace']['physical_request_updates'] for record in selected),
                             'logical_native_request_updates': sum(sum(record['native_counts']) for record in selected)})
    summary['stride_operation_counts'] = stride_stats
    dump(output_root / 'SUMMARY.json', summary)
    dump(output_root / 'COMPLETE.json', {'passed': True, 'completed_at': now(), 'summary_sha256': sha(output_root / 'SUMMARY.json'),
                                       'cases_sha256': sha(output_root / 'CASES.jsonl')})
    print(json.dumps(summary), flush=True)


def timing(cfg, base, timing_cfg):
    frozen = verify_freeze(cfg)
    correct = Path(cfg['artifact_root']) / 'correctness/COMPLETE.json'
    assert json.loads(correct.read_text())['passed'], 'Correctness must pass before isolated timing'
    guard = gpu_guard(timing_cfg['physical_gpu'], timing_cfg['maximum_memory_fraction'], timing_cfg['minimum_free_mib'],
                      timing_cfg['require_no_existing_compute_processes'])
    output = Path(cfg['artifact_root']) / timing_cfg['artifact_subdirectory']
    output.mkdir(parents=True, exist_ok=False)
    dump(output / 'ENVIRONMENT.json', {'started_at': now(), 'source_freeze': frozen, 'guard': guard, 'scope': timing_cfg['scope'],
                                     'native_serial_empty_cache_retained': True})
    baseline = load_baseline(cfg['baseline_source'])
    functions = methods(cfg, base, baseline)
    assert 'fixed20' in timing_cfg['methods'] and set(timing_cfg['methods']) == set(functions)
    torch.set_num_threads(cfg['torch_threads'])
    rng = random.Random(timing_cfg['seed'])
    combinations = list(itertools.product(base['shapes'], base['requests'], base['input_dtypes'], base['bits'], base['distributions']))
    records = []
    with torch.inference_mode(), (output / 'CASES.jsonl').open('x') as handle:
        for index, (shape, requests, dtype, bits, distribution) in enumerate(combinations):
            tensor, kwargs = prepare_case(base, shape, requests, dtype, bits, distribution, base['seed'] + index)
            for _ in range(timing_cfg['warmups']):
                for name in timing_cfg['methods']:
                    result = functions[name](**kwargs); torch.cuda.synchronize(); del result
            samples = {name: [] for name in timing_cfg['methods']}
            for _ in range(timing_cfg['repeats']):
                order = list(timing_cfg['methods']); rng.shuffle(order)
                for name in order:
                    torch.cuda.synchronize(); start = time.perf_counter()
                    result = functions[name](**kwargs); torch.cuda.synchronize()
                    samples[name].append((time.perf_counter() - start) * 1000); del result
            record = {'case': index, 'bits': bits, 'requests': requests, 'shape': list(tensor.shape), 'input_dtype': dtype,
                      'distribution': distribution['name'], 'input_sha256': baseline.tensor_digest(tensor),
                      'wall_ms_samples': samples, 'wall_ms_medians': {name: statistics.median(values) for name, values in samples.items()}}
            records.append(record); handle.write(json.dumps(record) + '\n'); handle.flush()
            print(json.dumps({'timing_cases_completed': index + 1, 'total': len(combinations)}), flush=True)
            del tensor, kwargs
    ratios = []
    for stride, bits, reference in itertools.product(cfg['strides'], base['bits'], ['serial_native', 'request_scheduled', 'active_compaction', 'fixed20']):
        selected = [record for record in records if record['bits'] == bits]
        values = [record['wall_ms_medians'][reference] / record['wall_ms_medians'][f'chunked{stride}'] for record in selected]
        ratios.append({'stride': stride, 'bits': bits, 'reference': reference, 'cases': len(selected),
                       'geometric_mean_speedup': math.exp(statistics.mean(map(math.log, values))),
                       'candidate_faster_cases': sum(value > 1 for value in values)})
    dump(output / 'SUMMARY.json', {'completed_at': now(), 'primary_stride': cfg['primary_stride'], 'all_strides': cfg['strides'],
                                 'ratios': ratios, 'scope': timing_cfg['scope'], 'source_freeze_reverified': verify_freeze(cfg)})
    dump(output / 'COMPLETE.json', {'passed': True, 'summary_sha256': sha(output / 'SUMMARY.json'), 'cases_sha256': sha(output / 'CASES.jsonl')})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--mode', required=True, choices=['freeze', 'correctness', 'timing'])
    args = parser.parse_args()
    cfg, base, timing_cfg = configurations(args.config)
    if args.mode == 'freeze': freeze(args.config, cfg, base)
    elif args.mode == 'correctness': correctness(args.config, cfg, base)
    else: timing(cfg, base, timing_cfg)


if __name__ == '__main__':
    main()
