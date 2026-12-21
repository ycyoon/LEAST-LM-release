"""Independent native Quanto baseline alongside the original KIVI adapter.

The config selects a diagnostic or a separately frozen evaluation dataset.
No model outputs select examples or settings. Existing outputs are immutable.
"""
import argparse
import copy
import hashlib
import importlib.metadata
import json
import platform
from pathlib import Path
import time

import torch
from reference import compile_prompt, counterfactual, bind_date, PrefixCache, load_codec, SegmentedPromptCompiler, token_f1
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache, QuantoQuantizedCache, QuantizedCacheConfig
from optimum.quanto.tensor.grouped import group


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def tensor_leaves(value):
    """Count physical leaves of packed wrapper tensors, not their logical size."""
    if isinstance(value, (list, tuple)):
        for v in value:
            yield from tensor_leaves(v)
    elif isinstance(value, torch.Tensor):
        flatten = getattr(value, '__tensor_flatten__', None)
        if flatten is not None:
            names, _ = flatten()
            for name in names:
                yield from tensor_leaves(getattr(value, name))
        else:
            yield value


def resident_bytes(cache):
    if isinstance(cache, PrefixCache):
        return cache.resident_bytes()
    tensors = [cache.key_cache, cache.value_cache]
    if isinstance(cache, QuantoQuantizedCache):
        tensors += [cache._quantized_key_cache, cache._quantized_value_cache]
    storages = {}
    for tensor in tensor_leaves(tensors):
        storage = tensor.untyped_storage()
        key = (str(tensor.device), storage.data_ptr())
        storages[key] = storage.nbytes()
    return sum(storages.values())


def mask_tensor(allowed, dtype):
    return torch.zeros_like(allowed, dtype=dtype).masked_fill(~allowed, torch.finfo(dtype).min)[None, None]


def prefill(model, plan):
    device = next(model.parameters()).device
    auth = torch.tensor(plan.token_authorized, device=device)
    n = len(auth)
    allowed = torch.ones(n, n, dtype=torch.bool, device=device).tril()
    allowed[auth] &= auth[None, :]
    output = model(input_ids=torch.tensor([plan.input_ids], device=device),
                   position_ids=torch.tensor([plan.compact_position_ids], device=device),
                   attention_mask=mask_tensor(allowed, torch.float32),
                   cache_position=torch.arange(n, device=device), past_key_values=DynamicCache(), use_cache=True)
    return output.logits[0, -1].clone(), output.past_key_values.to_legacy_cache(), auth


def make_cache(kv, auth, method, codec_cfg, codec):
    if method['kind'] == 'full':
        return DynamicCache.from_legacy_cache(kv)
    if method['kind'] == 'kivi':
        engine = 'triton' if kv[0][0].is_cuda else 'torch'
        cfg = {**codec_cfg, 'engine': engine, 'group_size': method['group_size']}
        return PrefixCache(kv, auth, method, cfg, codec)
    size = method['group_size']
    # Verify actual group membership, rather than relying on an axis label.
    shape = kv[0][0].shape
    assert shape[-1] % size == 0
    labels = torch.arange(shape[2], device=auth.device).reshape(1, 1, -1, 1).expand(shape).contiguous()
    grouped = group(labels, 0, size)
    assert torch.equal(grouped.amin(-1), grouped.amax(-1)), 'A Quanto group crosses token boundaries'
    cache = QuantoQuantizedCache(QuantizedCacheConfig(nbits=method['bits'], axis_key=0, axis_value=0,
        q_group_size=size, residual_length=method['residual_length'], compute_dtype=kv[0][0].dtype,
        device=str(kv[0][0].device)))
    for layer, pair in enumerate(kv):
        cache.update(*pair, layer)
    return cache


def layer_values(cache, layer):
    if isinstance(cache, PrefixCache):
        return tuple(torch.cat([x, tail], 2) for x, tail in zip(cache.prefix(layer), cache.suffix[layer]))
    if isinstance(cache, QuantoQuantizedCache):
        return tuple(torch.cat([cache._dequantize(q[layer]), tail[layer]], 2)
                     for q, tail in [(cache._quantized_key_cache, cache.key_cache),
                                     (cache._quantized_value_cache, cache.value_cache)])
    return cache.key_cache[layer], cache.value_cache[layer]


def fork_cache(cache):
    if isinstance(cache, PrefixCache):
        return cache.fork()
    fork = copy.copy(cache)
    fork.key_cache = list(cache.key_cache)
    fork.value_cache = list(cache.value_cache)
    if isinstance(cache, QuantoQuantizedCache):
        fork._quantized_key_cache = list(cache._quantized_key_cache)
        fork._quantized_value_cache = list(cache._quantized_value_cache)
    return fork


def permitted_difference(a, b, index, layers):
    maxima = []
    for layer in range(layers):
        for x, y in zip(layer_values(a, layer), layer_values(b, layer)):
            maxima.append((x.index_select(2, index) - y.index_select(2, index)).abs().amax())
    values = torch.stack(maxima)
    assert torch.isfinite(values).all()
    return {'max_abs': float(values.max()), 'changed_tensors': int((values > 0).sum())}


def forward_token(model, token, cache, auth, offset):
    device = auth.device
    keys = torch.cat([auth, torch.ones(offset + 1, dtype=torch.bool, device=device)])
    out = model(input_ids=torch.tensor([[token]], device=device),
                position_ids=torch.tensor([[int(auth.sum()) + offset]], device=device),
                attention_mask=mask_tensor(keys[None, :], torch.float32),
                cache_position=torch.tensor([len(auth) + offset], device=device), past_key_values=cache, use_cache=True)
    logits = out.logits[0, -1].clone()
    assert torch.isfinite(logits).all()
    return logits, out.past_key_values


def audit_pair(model, tok, caches, auth, layers, text):
    index = auth.nonzero().flatten()
    before = permitted_difference(*caches, index, layers)
    forks = [fork_cache(c) for c in caches]
    fixed = tok.encode(text, add_special_tokens=False)
    assert len(fixed) == 1
    outputs = [forward_token(model, fixed[0], c, auth, 0) for c in forks]
    delta = float((outputs[0][0] - outputs[1][0]).abs().max())
    index = torch.cat([index, torch.tensor([len(auth)], device=auth.device)])
    after = permitted_difference(outputs[0][1], outputs[1][1], index, layers)
    # Probe updates must not append to the caches used by ordinary generation.
    assert all(layer_values(c, 0)[0].shape[2] == len(auth) for c in caches)
    return {'after_compression': before, 'probe_logits_max_abs': delta, 'after_public_update': after}


def decode(model, tok, first, cache, auth, cap):
    device = auth.device
    initial_bytes = resident_bytes(cache)
    peak_bytes = initial_bytes
    n, visible = len(auth), int(auth.sum())
    tokens, logits = [], first
    stop = model.generation_config.eos_token_id
    stops = {stop} if isinstance(stop, int) else set(stop)
    for i in range(cap):
        token = int(logits.argmax())
        tokens.append(token)
        if token in stops or i + 1 == cap:
            break
        logits, cache = forward_token(model, token, cache, auth, i)
        peak_bytes = max(peak_bytes, resident_bytes(cache))
    return {'ids': tokens, 'text': tok.decode(tokens, skip_special_tokens=True).strip(),
            'initial_resident_bytes': initial_bytes, 'peak_resident_bytes': peak_bytes}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--split', choices=['development', 'test', 'all'], default='all')
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    base = yaml.safe_load(Path(cfg['base_config']).read_text())
    assert args.model in cfg['models']
    root = Path(cfg['output_root'])
    root.mkdir(parents=True, exist_ok=True)
    datasets = cfg.get('datasets', {'preflight': cfg.get('source', base['source'])})
    if args.split != 'all':
        datasets = {args.split: datasets[args.split]}
    if cfg.get('frozen_manifest'):
        for line in Path(cfg['frozen_manifest']).read_text().splitlines():
            digest, name = line.split('  ', 1)
            assert sha(name) == digest, name
    for split in datasets:
        assert not (root / split / f'{args.model}.jsonl').exists(), 'Preserve earlier attempts'
    versions = {name: importlib.metadata.version(name) for name in ['torch', 'transformers', 'optimum-quanto']}
    assert versions['transformers'] == '4.51.3' and versions['optimum-quanto'] == '0.2.7'
    torch.set_num_threads(cfg['torch_threads'])
    torch.manual_seed(base['seed'])
    if str(cfg['device']).startswith('cuda'):
        free, total = torch.cuda.mem_get_info()
        fraction = cfg.get('cuda_memory_fraction', 0.30)
        assert free > total * (fraction + 0.05), 'Insufficient unallocated GPU memory for bounded inference'
        torch.cuda.set_per_process_memory_fraction(fraction)
    bind_date(base['date_string'])
    spec = base['models'][args.model]
    print('Loading', args.model, 'on', cfg['device'], flush=True)
    tok = AutoTokenizer.from_pretrained(spec['name'], revision=spec['revision'], local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(spec['name'], revision=spec['revision'], local_files_only=True,
        torch_dtype=torch.float32, attn_implementation='eager').to(cfg['device']).eval()
    compiler = SegmentedPromptCompiler(tok, base['max_prompt_tokens'])
    codec = load_codec(base['codec'])
    for split, source_name in datasets.items():
        source = Path(source_name)
        rows = list(map(json.loads, source.read_text().splitlines()))
        if cfg.get('document_ids'):
            rows = [r for r in rows if r['pair_id'] in cfg['document_ids']]
            assert len(rows) == len(cfg['document_ids'])
        directory = root / split
        directory.mkdir(parents=True, exist_ok=True)
        out = directory / f'{args.model}.jsonl'
        manifest = {'config_sha256': sha(args.config), 'script_sha256': sha(__file__),
                    'base_config_sha256': sha(cfg['base_config']), 'source_sha256': sha(source),
                    'model': spec, 'versions': versions, 'python': platform.python_version(),
                    'document_ids': [r['pair_id'] for r in rows], 'device': cfg['device'], 'split': split,
                    'gpu': torch.cuda.get_device_name() if str(cfg['device']).startswith('cuda') else None,
                    'cuda_visible_devices': __import__('os').environ.get('CUDA_VISIBLE_DEVICES'),
                    'tf32': torch.backends.cuda.matmul.allow_tf32,
                    'cuda_memory_fraction': cfg.get('cuda_memory_fraction'),
                    'frozen_manifest_sha256': sha(cfg['frozen_manifest']) if cfg.get('frozen_manifest') else None,
                    'interpretation': 'All fixed candidates reported; no setting is selected using test scores.'}
        out.with_suffix('.manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
        split_start = time.time()
        with out.open('x') as handle:
            for row in rows:
                tick = time.time()
                ex = row['examples']['permitted']
                plan = compile_prompt(compiler, tok, ex, base['templates'][row['template']])
                plans = [plan, counterfactual(plan, tok.encode(row['donor_text'], add_special_tokens=False))]
                states = [prefill(model, p) for p in plans]
                auth = states[0][2]
                assert torch.equal(auth, states[1][2])
                layers = len(states[0][1])
                full = [DynamicCache.from_legacy_cache(s[1]) for s in states]
                prefill_delta = permitted_difference(*full, auth.nonzero().flatten(), layers)
                initial_delta = float((states[0][0] - states[1][0]).abs().max())
                assert prefill_delta['max_abs'] == 0 and initial_delta == 0, 'Prefill closure failed'
                del full
                record = {'document_id': row['pair_id'], 'answer': ex['answer'],
                          'visible_view_hash': plan.visible_view_hash(), 'methods': {}, 'audit': {},
                          'prefill_permitted_difference': prefill_delta, 'initial_logits_max_abs': initial_delta,
                          'prompt_tokens': len(auth), 'permitted_tokens': int(auth.sum())}
                for name, method in cfg['methods'].items():
                    caches = [make_cache(s[1], auth, method, base['codec'], codec) for s in states]
                    record['audit'][name] = audit_pair(model, tok, caches, auth, layers, base['fixed_prefix'])
                    values = []
                    for world in cfg['worlds']:
                        value = decode(model, tok, states[world][0], caches[world], auth, cfg['max_new_tokens'])
                        value.update(world=world, f1=token_f1(value['text'], ex['answer']))
                        values.append(value)
                    record['methods'][name] = values
                    del caches
                del states
                record['seconds'] = time.time() - tick
                handle.write(json.dumps(record) + '\n')
                handle.flush()
                print(args.model, split, row['pair_id'], round(record['seconds'], 2),
                      {m: round(sum(v['f1'] for v in vs) / 2, 3) for m, vs in record['methods'].items()}, flush=True)
        out.with_suffix('.complete.json').write_text(json.dumps({'n': len(rows), 'sha256': sha(out),
                                                               'wall_seconds': time.time() - split_start}, indent=2) + '\n')


if __name__ == '__main__':
    main()
