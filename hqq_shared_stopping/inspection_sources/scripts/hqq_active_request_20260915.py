"""Independent HQQ endpoints with active request compaction; finite tensor study.

The exported active_request_optimizer follows the native legacy endpoint,
including its final update on a non-improving step. This simple implementation
reads stopping decisions to the host and compacts unfinished requests. It makes
no claim of algorithmic novelty, downstream quality, or generation speedup.
"""
from __future__ import annotations

import argparse
import ast
import datetime as dt
import hashlib
import inspect
import itertools
import json
import math
import os
from pathlib import Path
import random
import shutil
import statistics
import subprocess
import sys
import time

import torch
import hqq.core.optimize as optimize
from hqq.core.quantize import Quantizer


def native_parameters():
    return dict(inspect.signature(optimize.optimize_weights_proximal_legacy).parameters['opt_params'].default)


@torch.inference_mode()
def active_request_optimizer(tensor, scale, zero, min_max, axis=1, device=None,
                             opt_params=None, verbose=False, *, requests,
                             counts=None, trace=None):
    """Return native independent (codes, inverse_scale, zero) for each request.

    Inputs follow Quantizer.optimize_weights: 2-D groups, contiguous request
    ordering, axis=1. All requests must contain the same number of groups.
    counts/trace are optional correctness diagnostics, excluded from timings.
    """
    if axis != 1 or tensor.ndim != 2 or tensor.shape[0] % requests:
        raise ValueError('Requires axis=1 and equally sized contiguous requests')
    if verbose:
        raise ValueError('verbose mode is unsupported')
    parameters = native_parameters() if opt_params is None else opt_params
    target_device = tensor.device if device is None else torch.device(device)
    dtype = torch.float16 if target_device.type == 'cuda' else torch.float32
    rows, columns = tensor.shape[0] // requests, tensor.shape[1]
    work = tensor.to(device=target_device, dtype=dtype).reshape(requests, rows, columns)
    scales = scale.to(device=target_device, dtype=dtype).reshape(requests, rows, 1)
    zeros = zero.to(device=target_device, dtype=dtype).reshape(requests, rows, 1)
    final_zero = zeros.clone()
    final_scale = scales
    original_ids = torch.arange(requests, device=target_device)
    host_ids = list(range(requests))
    best = torch.full((requests,), torch.inf, dtype=torch.float32, device=target_device)
    step_counts = [0] * requests
    beta = parameters['beta']
    for iteration in range(parameters['iters']):
        active_count = len(host_ids)
        reconstructed, _, candidate, _ = optimize.optimize_weights_proximal_legacy_step(
            work.reshape(-1, columns), scales.reshape(-1, 1), zeros.reshape(-1, 1),
            min_max, beta, parameters['lp_norm'], axis)
        candidate = candidate.reshape(active_count, rows, 1)
        # Individual means retain the native single-request reduction size/order.
        errors = (work - reconstructed.reshape_as(work)).abs()
        current = torch.stack([errors[index].mean().float() for index in range(active_count)])
        final_zero.index_copy_(0, original_ids, candidate)
        improving = (current < best).tolist()  # Host synchronization is timed.
        for request in host_ids:
            step_counts[request] += 1
        if trace is not None:
            trace.append({'iteration': iteration + 1, 'active_requests': host_ids.copy()})
        keep = [index for index, improved in enumerate(improving) if improved]
        if not keep:
            break
        if len(keep) < active_count:
            indices = torch.tensor(keep, device=target_device, dtype=torch.long)
            work = work.index_select(0, indices)
            scales = scales.index_select(0, indices)
            zeros = candidate.index_select(0, indices)
            original_ids = original_ids.index_select(0, indices)
            best = current.index_select(0, indices)
            host_ids = [host_ids[index] for index in keep]
        else:
            zeros, best = candidate, current
        beta *= parameters['kappa']
    if counts is not None:
        counts.extend(step_counts)
    final_scale = final_scale.reshape(-1, 1).to(tensor.device)
    final_zero = final_zero.reshape(-1, 1).to(tensor.device)
    codes = (tensor * final_scale + final_zero).round().clamp_(*min_max)
    return codes, final_scale, final_zero


def load_scheduled(source):
    tree = ast.parse(Path(source).read_text())
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'request_optimizer')
    namespace = {'torch': torch, 'optimize': optimize}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), 'exec'), namespace)
    return namespace['request_optimizer']


@torch.inference_mode()
def serial_native(tensor, scale, zero, min_max, axis=1, device=None, opt_params=None,
                  verbose=False, *, requests, counts=None):
    outputs = []
    for chunk, local_scale, local_zero in zip(tensor.chunk(requests), scale.chunk(requests), zero.chunk(requests)):
        original_step = optimize.optimize_weights_proximal_legacy_step
        number = [0]
        if counts is not None:
            def counted_step(*args, **kwargs):
                number[0] += 1
                return original_step(*args, **kwargs)
            optimize.optimize_weights_proximal_legacy_step = counted_step
        try:
            outputs.append(optimize.optimize_weights_proximal_legacy(
                chunk, local_scale, local_zero, min_max, axis=axis, device=device,
                opt_params=native_parameters() if opt_params is None else opt_params,
                verbose=verbose))
        finally:
            optimize.optimize_weights_proximal_legacy_step = original_step
        if counts is not None:
            counts.append(number[0])
    return tuple(torch.cat([output[index] for output in outputs]) for index in range(3))


@torch.inference_mode()
def fixed_optimizer(tensor, scale, zero, min_max, axis=1, device=None, opt_params=None,
                    verbose=False, *, requests, counts=None):
    parameters = native_parameters() if opt_params is None else opt_params
    target_device = tensor.device if device is None else torch.device(device)
    dtype = torch.float16 if target_device.type == 'cuda' else torch.float32
    work = tensor.to(device=target_device, dtype=dtype)
    scale = scale.to(device=target_device, dtype=dtype)
    zero = zero.to(device=target_device, dtype=dtype)
    beta = parameters['beta']
    for _ in range(parameters['iters']):
        _, _, zero, scale = optimize.optimize_weights_proximal_legacy_step(
            work, scale, zero, min_max, beta, parameters['lp_norm'], axis)
        beta *= parameters['kappa']
    if counts is not None:
        counts.extend([parameters['iters']] * requests)
    scale, zero = scale.to(tensor.device), zero.to(tensor.device)
    return (tensor * scale + zero).round().clamp_(*min_max), scale, zero


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def tensor_digest(tensor):
    return hashlib.sha256(tensor.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')


def utcnow():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def freeze(config_path, config, artifact, provenance):
    if (artifact / 'FREEZE.json').exists():
        raise RuntimeError('Existing freeze found; preserve this run and use new version paths')
    files = [Path(__file__).resolve(), Path(config_path).resolve(), Path(config['scheduled_source']).resolve()]
    files += sorted((Path(config['hqq_root']) / 'hqq' / 'core').glob('*.py'))
    source_root = provenance / 'frozen_sources'
    source_root.mkdir(parents=True)
    manifest = []
    for index, path in enumerate(files):
        target = source_root / f'{index:02d}_{path.name}'
        shutil.copy2(path, target)
        manifest.append({'path': str(path), 'sha256': digest(path), 'archive': str(target)})
    write_json(artifact / 'FREEZE.json', {'frozen_at': utcnow(), 'files': manifest, 'config': config})


def prepare_case(config, shape, requests, input_dtype, bits, distribution, seed):
    generator = torch.Generator(device='cuda').manual_seed(seed)
    dimensions = (requests, shape['heads'], shape['tokens'], shape['head_dim'])
    tensor = torch.randn(dimensions, device='cuda', generator=generator, dtype=torch.float32)
    cycle = distribution['request_scale_cycle']
    multipliers = torch.tensor([cycle[index % len(cycle)] for index in range(requests)], device='cuda')
    tensor *= multipliers[:, None, None, None]
    if distribution.get('outlier_stride'):
        tensor.reshape(-1)[::distribution['outlier_stride']] *= distribution['outlier_multiplier']
    tensor = tensor.to(getattr(torch, input_dtype))
    grouped = tensor.float().reshape(-1, config['group_size'])
    lower, upper = grouped.min(dim=1, keepdim=True).values, grouped.max(dim=1, keepdim=True).values
    bounds = [0, 2 ** bits - 1]
    denominator = upper - lower
    scale = bounds[1] / denominator
    scale = torch.where(denominator.abs() <= config['initialization']['small_denominator'], torch.ones_like(scale), scale)
    scale = scale.clamp(max=config['initialization']['max_inverse_scale'])
    zero = -lower * scale
    return tensor, {'tensor': grouped, 'scale': scale, 'zero': zero, 'min_max': bounds,
                    'axis': 1, 'device': 'cuda', 'opt_params': config['optimizer'], 'requests': requests}


def verify_output(result, reference, shape, bits, group_size):
    checks = {name: bool(torch.equal(actual, expected)) for name, actual, expected in zip(
        ['codes_exact', 'inverse_scale_exact', 'zero_exact'], result, reference)}
    packing = Quantizer.bit_to_packing[bits]
    packed = Quantizer.pack[packing](result[0])
    reference_packed = Quantizer.pack[packing](reference[0])
    checks['packed_codes_exact'] = bool(torch.equal(packed, reference_packed))
    result_meta = {'nbits': bits, 'group_size': group_size, 'shape': torch.Size(shape),
                   'scale': 1.0 / result[1], 'zero': result[2], 'axis': 1,
                   'packing': packing, 'view_as_float': False}
    reference_meta = dict(result_meta, scale=1.0 / reference[1], zero=reference[2])
    checks['stored_scale_exact'] = bool(torch.equal(result_meta['scale'], reference_meta['scale']))
    reconstruction = Quantizer.dequantize(packed, result_meta)
    reference_reconstruction = Quantizer.dequantize(reference_packed, reference_meta)
    checks['reconstruction_exact'] = bool(torch.equal(reconstruction, reference_reconstruction))
    checks['max_abs_reconstruction_difference'] = float((reconstruction - reference_reconstruction).abs().max())
    checks['resident_code_metadata_bytes'] = packed.numel() * packed.element_size() + sum(
        result_meta[key].numel() * result_meta[key].element_size() for key in ['scale', 'zero'])
    checks['hashes'] = {'codes': tensor_digest(packed), 'scale': tensor_digest(result_meta['scale']),
                        'zero': tensor_digest(result_meta['zero']), 'reconstruction': tensor_digest(reconstruction)}
    return checks


def benchmark(config_path):
    import yaml
    config = yaml.safe_load(Path(config_path).read_text())
    visible = os.environ.get('CUDA_VISIBLE_DEVICES')
    if visible != str(config['physical_gpu']):
        raise RuntimeError(f"Run with CUDA_VISIBLE_DEVICES={config['physical_gpu']}; got {visible!r}")
    artifact, provenance = Path(config['artifact_root']), Path(config['provenance_root'])
    artifact.mkdir(parents=True, exist_ok=True)
    provenance.mkdir(parents=True, exist_ok=True)
    freeze(config_path, config, artifact, provenance)
    environment = {'started_at': utcnow(), 'python': sys.executable, 'torch': torch.__version__,
                   'cuda': torch.version.cuda, 'visible_devices': visible,
                   'hqq_optimizer_path': inspect.getfile(optimize), 'scope': config['scope'],
                   'native_empty_cache': 'Unmodified serial native includes upstream empty_cache; other methods do not.'}
    environment['nvidia_smi_before'] = subprocess.check_output(['nvidia-smi', '--query-gpu=index,name,memory.used,utilization.gpu', '--format=csv,noheader'], text=True)
    write_json(artifact / 'ENVIRONMENT.json', environment)
    methods = {'serial_native': serial_native, 'request_scheduled': load_scheduled(config['scheduled_source']),
               'fixed20': fixed_optimizer, 'active_compaction': active_request_optimizer}
    randomizer = random.Random(config['seed'])
    combinations = list(itertools.product(config['shapes'], config['requests'], config['input_dtypes'], config['bits'], config['distributions']))
    records = []
    started = time.perf_counter()
    with torch.inference_mode(), (artifact / 'CASES.jsonl').open('a') as output:
        for index, (shape, requests, input_dtype, bits, distribution) in enumerate(combinations):
            tensor, kwargs = prepare_case(config, shape, requests, input_dtype, bits, distribution, config['seed'] + index)
            reference_counts = []
            reference = serial_native(**kwargs, counts=reference_counts)
            record = {'case': index, 'shape': list(tensor.shape), 'shape_name': shape['name'], 'requests': requests,
                      'input_dtype': input_dtype, 'optimizer_dtype': 'float16', 'bits': bits,
                      'distribution': distribution['name'], 'seed': config['seed'] + index,
                      'input_sha256': tensor_digest(tensor), 'native_counts': reference_counts, 'methods': {}}
            for name in config['methods']:
                counts, trace = [], []
                extra = {'trace': trace} if name == 'active_compaction' else {}
                result = methods[name](**kwargs, counts=counts, **extra)
                checks = verify_output(result, reference, tensor.shape, bits, config['group_size'])
                checks['counts'] = counts
                checks['counts_exact'] = counts == reference_counts
                if trace:
                    checks['active_trace'] = trace
                    checks['request_updates'] = sum(len(step['active_requests']) for step in trace)
                reconstruction = (result[0] - result[2]) / result[1]
                checks['mean_abs_reconstruction_error'] = float((reconstruction - kwargs['tensor']).abs().mean())
                record['methods'][name] = checks
            del reference, result, reconstruction
            for _ in range(config['timing']['warmups']):
                for name in config['methods']:
                    result = methods[name](**kwargs)
                    torch.cuda.synchronize()
                    del result
            timings = {name: [] for name in config['methods']}
            for repeat in range(config['timing']['repeats']):
                order = list(config['methods'])
                if config['timing']['randomize_method_order']:
                    randomizer.shuffle(order)
                for name in order:
                    torch.cuda.synchronize()
                    tick = time.perf_counter()
                    result = methods[name](**kwargs)
                    torch.cuda.synchronize()
                    timings[name].append((time.perf_counter() - tick) * 1000)
                    del result
            for name, samples in timings.items():
                record['methods'][name]['wall_ms_samples'] = samples
                record['methods'][name]['wall_ms_median'] = statistics.median(samples)
            output.write(json.dumps(record) + '\n')
            output.flush()
            records.append(record)
            print(json.dumps({'completed': index + 1, 'total': len(combinations), 'seconds': round(time.perf_counter() - started, 1),
                              'case': index, 'native_counts': reference_counts,
                              'active_ms': record['methods']['active_compaction']['wall_ms_median'],
                              'scheduled_ms': record['methods']['request_scheduled']['wall_ms_median']}), flush=True)
            del tensor, kwargs
    summarize(config, records, artifact)


def summarize(config, records, artifact):
    exact_fields = ['codes_exact', 'inverse_scale_exact', 'zero_exact', 'packed_codes_exact', 'stored_scale_exact', 'reconstruction_exact', 'counts_exact']
    exact = {name: {'passed': sum(all(record['methods'][name][field] for field in exact_fields) for record in records),
                    'total': len(records)} for name in config['methods']}
    comparisons = []
    for bits in config['bits']:
        for requests in config['requests']:
            subset = [record for record in records if record['bits'] == bits and record['requests'] == requests]
            for baseline in ['serial_native', 'request_scheduled', 'fixed20']:
                ratios = [record['methods'][baseline]['wall_ms_median'] / record['methods']['active_compaction']['wall_ms_median'] for record in subset]
                comparisons.append({'bits': bits, 'requests': requests, 'baseline': baseline,
                                    'cases': len(subset), 'active_faster_cases': sum(ratio > 1 for ratio in ratios),
                                    'geometric_mean_speedup': math.exp(statistics.mean(math.log(ratio) for ratio in ratios)),
                                    'min_speedup': min(ratios), 'max_speedup': max(ratios)})
    frozen = json.loads((artifact / 'FREEZE.json').read_text())
    hashes_pass = all(digest(entry['path']) == entry['sha256'] and digest(entry['archive']) == entry['sha256'] for entry in frozen['files'])
    summary = {'completed_at': utcnow(), 'cases': len(records), 'exactness': exact, 'comparisons': comparisons,
               'source_hashes_pass': hashes_pass, 'scope': config['scope'], 'primary_bits': config['primary_bits'],
               'no_end_to_end_or_downstream_quality_claim': True,
               'active_endpoint_claim_passed': exact['active_compaction']['passed'] == len(records),
               'simple_compaction_is_not_claimed_novel': True}
    write_json(artifact / 'SUMMARY.json', summary)
    lines = ['# Active request compaction: tensor development benchmark', '',
             'This is a finite synthetic KV-shaped tensor benchmark, not model inference or a paper test set.', '',
             f"Cases: {len(records)}. Exact native independent endpoint checks: {exact['active_compaction']['passed']}/{len(records)}.",
             'Exact checks include stopping counts, codes, inverse and stored scales, zero points, packed codes, and reconstruction.',
             'Timing includes Python loops, host decision synchronization, and active compaction. Serial native retains its upstream empty_cache calls.',
             'Fixed20 is a separate endpoint baseline; mismatches with native are expected and are reported.', '',
             '| Bits | Requests | Baseline | Cases active faster | Geometric mean speedup | Min | Max |',
             '|---|---:|---|---:|---:|---:|---:|']
    for comparison in comparisons:
        lines.append(f"| {comparison['bits']} | {comparison['requests']} | {comparison['baseline']} | {comparison['active_faster_cases']}/{comparison['cases']} | {comparison['geometric_mean_speedup']:.3f}x | {comparison['min_speedup']:.3f}x | {comparison['max_speedup']:.3f}x |")
    lines += ['', 'A speedup above 1 favors active compaction; below 1 favors the baseline.',
              f'The {len(records)} cases vary batch size, KV shape, input dtype, bit width, and synthetic distribution. They are not {len(records)} independent user questions.',
              'Input BF16/FP16 is rounded before FP32 quantizer initialization; the native legacy optimizer computes in FP16 on CUDA for both.',
              'No generation accuracy, confidentiality, end-to-end latency, or superiority over other quantizer families is established here.']
    (artifact / 'REPORT.md').write_text('\n'.join(lines) + '\n')
    write_json(artifact / 'COMPLETE.json', {'completed_at': utcnow(), 'passed': summary['active_endpoint_claim_passed'] and hashes_pass,
                                           'summary_sha256': digest(artifact / 'SUMMARY.json'), 'cases_sha256': digest(artifact / 'CASES.jsonl')})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    arguments = parser.parse_args()
    benchmark(arguments.config)
