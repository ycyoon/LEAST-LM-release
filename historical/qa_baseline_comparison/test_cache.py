"""Validate token isolation and physical storage accounting in the new baseline."""
import sys
from pathlib import Path

import pytest
import torch

from evaluate import make_cache, resident_bytes, fork_cache, layer_values, permitted_difference
from cache_codec import load_codec
import yaml


@pytest.mark.parametrize('group_size', [16, 32, 64])
def test_native_per_token_preserves_permitted_values_through_flush(group_size):
    torch.set_num_threads(2)
    generator = torch.Generator().manual_seed(340910)
    k = torch.randn(1, 2, 67, 128, generator=generator)
    v = torch.randn(1, 2, 67, 128, generator=generator)
    auth = torch.ones(67, dtype=torch.bool)
    auth[13:46] = False  # deliberately not aligned with the quantization group
    altered = [x.clone() for x in [k, v]]
    for x in altered:
        x[:, :, ~auth] += 100
    method = {'kind': 'quanto', 'bits': 4, 'group_size': group_size, 'residual_length': 4}
    a, b = [make_cache([pair], auth, method, {}, None) for pair in [(k, v), altered]]
    for step in range(9):
        for name in ['_quantized_key_cache', '_quantized_value_cache']:
            x, y = [c._dequantize(getattr(c, name)[0]) for c in [a, b]]
            public = torch.cat([auth, torch.ones(x.shape[2] - len(auth), dtype=torch.bool)])
            assert torch.equal(x[:, :, public], y[:, :, public])
        new = torch.randn(1, 2, 1, 128, generator=generator)
        a.update(new, new, 0)
        b.update(new, new, 0)


@pytest.mark.parametrize('group_size', [16, 32, 64])
def test_storage_counts_packed_codes_metadata_and_residual(group_size):
    torch.set_num_threads(2)
    generator = torch.Generator().manual_seed(340911)
    x = torch.randn(1, 2, 67, 128, generator=generator)
    method = {'kind': 'quanto', 'bits': 4, 'group_size': group_size, 'residual_length': 128}
    cache = make_cache([(x, x)], torch.ones(67, dtype=torch.bool), method, {}, None)
    # Keys and values each store 4-bit codes plus FP32 scale and shift per group.
    expected = 2 * (x.numel() // 2 + (x.numel() // group_size) * 8)
    assert resident_bytes(cache) == expected
    new = torch.randn(1, 2, 1, 128, generator=generator)
    cache.update(new, new, 0)
    assert resident_bytes(cache) == expected + 2 * new.numel() * 4


@pytest.mark.parametrize('group_size', [16, 32, 64])
@pytest.mark.parametrize('policy', ['mixed', 'split', 'token'])
def test_kivi_group_choices_and_probe_fork(group_size, policy):
    torch.set_num_threads(2)
    generator = torch.Generator().manual_seed(340912)
    x = torch.randn(1, 2, 131, 128, generator=generator)
    auth = torch.ones(131, dtype=torch.bool)
    auth[13:78] = False
    y = x.clone()
    y[:, :, ~auth] += 100
    cfg = yaml.safe_load(Path('configs/base.yaml').read_text())['codec']
    codec = load_codec(cfg)
    method = {'kind': 'kivi', 'policy': policy, 'bits': 4, 'group_size': group_size}
    a, b = [make_cache([(v, v)], auth, method, cfg, codec) for v in [x, y]]
    difference = permitted_difference(a, b, auth.nonzero().flatten(), 1)['max_abs']
    assert (difference > 0) == (policy == 'mixed')
    cloned = fork_cache(a)
    new = torch.ones(1, 2, 1, 128)
    cloned.update(new, new, 0)
    assert layer_values(a, 0)[0].shape[2] == 131
    assert layer_values(cloned, 0)[0].shape[2] == 132


@pytest.mark.parametrize('kind', ['full', 'quanto'])
def test_native_probe_fork_does_not_modify_ordinary_cache(kind):
    torch.set_num_threads(2)
    x = torch.randn(1, 2, 67, 128)
    method = {'kind': kind, 'bits': 4, 'group_size': 32, 'residual_length': 4}
    auth = torch.ones(67, dtype=torch.bool)
    original = make_cache([(x, x)], auth, method, {}, None)
    fork = fork_cache(original)
    before = tuple(v.clone() for v in layer_values(original, 0))
    for _ in range(9):
        new = torch.randn(1, 2, 1, 128)
        fork.update(new, new, 0)
    assert all(torch.equal(x, y) for x, y in zip(before, layer_values(original, 0)))
    assert layer_values(fork, 0)[0].shape[2] == 76
