"""Materialize and reload exact frozen tensor bytes; timing excludes this work."""
import ctypes
import json
import os
from pathlib import Path
import torch
import yaml

from hqq_active_request_20260915 import tensor_digest


def settings():
    return yaml.safe_load(Path(os.environ['A6000_TENSOR_INPUT_CONFIG']).read_text())


def materialize():
    cfg = settings()
    base = yaml.safe_load(Path(cfg['base_config']).read_text())
    cases = [json.loads(line) for line in Path(cfg['reference_cases']).read_text().splitlines()]
    lib = ctypes.CDLL(str(Path(cfg['library']).resolve()))
    fn = lib.replay_normal
    fn.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_uint64, ctypes.c_int, ctypes.c_void_p]
    fn.restype = ctypes.c_int
    root = Path(cfg['output_root']); root.mkdir(parents=True, exist_ok=False)
    results = []
    for case in cases:
        tensor = torch.empty(case['shape'], device='cuda', dtype=torch.float32)
        grid = min((tensor.numel() + 255) // 256, cfg['original_grid_cap'])
        assert fn(tensor.data_ptr(), tensor.numel(), case['seed'], grid,
                  torch.cuda.current_stream().cuda_stream) == 0
        distribution = next(d for d in base['distributions'] if d['name'] == case['distribution'])
        cycle = distribution['request_scale_cycle']
        multipliers = torch.tensor([cycle[i % len(cycle)] for i in range(case['requests'])], device='cuda')
        tensor *= multipliers[:, None, None, None]
        if distribution.get('outlier_stride'):
            tensor.reshape(-1)[::distribution['outlier_stride']] *= distribution['outlier_multiplier']
        tensor = tensor.to(getattr(torch, case['input_dtype']))
        actual = tensor_digest(tensor)
        record = dict(case=case['case'], seed=case['seed'], expected_sha256=case['input_sha256'],
                      actual_sha256=actual, passed=actual == case['input_sha256'], grid=grid)
        results.append(record)
        (root / 'VERIFICATION.json').write_text(json.dumps(results, indent=2) + '\n')
        assert record['passed'], record
        torch.save(tensor.cpu(), root / f"case_{case['case']:03d}.pt")
        print(json.dumps(record), flush=True)
    (root / 'COMPLETE.json').write_text(json.dumps(dict(passed=True, cases=len(results),
        scope='Exact original input-byte hashes, not architecture-independent optimizer output assertion'), indent=2) + '\n')


def prepare_case(config, shape, requests, input_dtype, bits, distribution, seed):
    cfg = settings()
    assert config == yaml.safe_load(Path(cfg['base_config']).read_text())
    cases = [json.loads(line) for line in Path(cfg['reference_cases']).read_text().splitlines()]
    case = next(c for c in cases if c['seed'] == seed)
    assert (shape['name'], requests, input_dtype, bits, distribution['name']) == (
        case['shape_name'], case['requests'], case['input_dtype'], case['bits'], case['distribution'])
    tensor = torch.load(Path(cfg['output_root']) / f"case_{case['case']:03d}.pt", weights_only=True).cuda()
    assert tensor_digest(tensor) == case['input_sha256']
    # Unchanged original prepare_case initialization after the input-generation block.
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


if __name__ == '__main__':
    materialize()
