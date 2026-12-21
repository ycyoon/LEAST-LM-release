"""Finite development study of ordinary re-batching and fixed HQQ budgets.

The same public questions appear once per layout. Stock SDPA may change its
numerical route across layouts; such changes are recorded, never filtered.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
from functools import partial
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import time

import yaml


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write_new(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')


def load(path):
    cfg = yaml.safe_load(Path(path).read_text())
    base = yaml.safe_load(Path(cfg['base_config']).read_text())
    assert cfg['stage'] == base['stage'] == 'development_only'
    return cfg, base


def truncate(ids, cap):
    if len(ids) <= cap:
        return list(ids)
    return list(ids[:cap // 2]) + list(ids[-(cap - cap // 2):])


def clip(ids, eos):
    result = []
    for token in ids:
        result.append(token)
        if token in eos:
            break
    return result


def arrange(rows, catalog, layout, seed):
    result = sorted(rows, key=lambda r: (r['scorer_metadata']['source_row_index'], r['id']))
    if layout == 'seeded_shuffle':
        random.Random(seed).shuffle(result)
    elif layout == 'length_sorted':
        result.sort(key=lambda r: (len(catalog[r['id']]['ids']), r['id']))
    else:
        assert layout == 'source_order'
    return result


def plan_batches(cfg, rows, catalogs):
    plans = []
    for model in cfg['models']:
        for dataset in cfg['datasets']:
            subset = [r for r in rows if r['dataset'] == dataset]
            assert len(subset) == cfg['expected_questions_per_dataset']
            assert len(subset) % cfg['batch_size'] == 0
            assert len({r['max_new_tokens'] for r in subset}) == 1
            for layout in cfg['layouts']:
                ordered = arrange(subset, catalogs[model], layout, cfg['shuffle_seed'])
                for start in range(0, len(ordered), cfg['batch_size']):
                    ids = [r['id'] for r in ordered[start:start + cfg['batch_size']]]
                    plans.append(dict(id=f'{model}-{dataset}-{layout}-{start:04d}', model=model,
                        dataset=dataset, layout=layout, start=start, item_ids=ids,
                        width=max(len(catalogs[model][key]['ids']) for key in ids),
                        max_new_tokens=subset[0]['max_new_tokens']))
    for model in cfg['models']:
        for layout in cfg['layouts']:
            ids = [key for p in plans if p['model'] == model and p['layout'] == layout for key in p['item_ids']]
            assert Counter(ids) == Counter(r['id'] for r in rows)
    return plans


def jobs_for(cfg, plans):
    jobs = []
    for model in cfg['models']:
        for dataset in cfg['datasets']:
            for layout in cfg['layouts']:
                group = [p for p in plans if p['model'] == model and p['dataset'] == dataset and p['layout'] == layout]
                for start in range(0, len(group), cfg['batches_per_job']):
                    jobs.append(dict(id=f'{model}-{dataset}-{layout}-{start:03d}', model=model,
                        batches=[p['id'] for p in group[start:start + cfg['batches_per_job']]]))
    return jobs


def dependence_components(ids, rows, plans):
    """Join shared-document and co-batched questions across all layouts.

    In a re-batching experiment, questions sharing a batch are not independent
    observations. A connected layout may leave only one resampling unit.
    """
    parent = {key: key for key in ids}
    def find(key):
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key
    def join(group):
        group = list(group)
        for key in group[1:]:
            parent[find(key)] = find(group[0])
    documents = defaultdict(list)
    for key in ids:
        documents[rows[key]['cluster_id']].append(key)
    for group in documents.values():
        join(group)
    for plan in plans:
        join(plan['item_ids'])
    return [find(key) for key in ids]


def verify(cfg):
    frozen = read(Path(cfg['provenance_root']) / 'FREEZE.json')
    for item in frozen['files']:
        assert sha(item['path']) == item['sha256'] == sha(item['archive']), item['path']
    inherited = read(cfg['inherited_freeze'])
    for path, entry in inherited['files'].items():
        assert sha(path) == entry['sha256'] == sha(entry['archive']), path
    return frozen


def prepare(config_path, cfg, base):
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    import torch
    from transformers import AutoConfig, AutoTokenizer
    from general_integrity_analyze_v3_20260915 import verify_analysis_freeze
    inherited = verify_analysis_freeze({'freeze_root': str(Path(cfg['inherited_freeze']).parent)})
    root, provenance = Path(cfg['output_root']), Path(cfg['provenance_root'])
    root.mkdir(parents=True, exist_ok=False)
    provenance.mkdir(parents=True, exist_ok=False)
    rows = [{k: v for k, v in json.loads(line).items() if k != 'companions'}
            for line in Path(base['data_path']).read_text().splitlines()]
    assert len({r['id'] for r in rows}) == len(rows)
    assert set(r['dataset'] for r in rows) == set(cfg['datasets'])
    specs = yaml.safe_load(Path(base['model_source_config']).read_text())['models'] | base['extra_models']
    catalogs = {}
    for model in cfg['models']:
        spec = specs[model]
        tokenizer = AutoTokenizer.from_pretrained(spec['name'], revision=spec['revision'], local_files_only=True)
        model_cfg = AutoConfig.from_pretrained(spec['name'], revision=spec['revision'], local_files_only=True)
        catalog = {}
        for row in rows:
            ids = tokenizer.apply_chat_template([{'role': 'user', 'content': row['prompt']}], tokenize=True,
                return_dict=False, add_generation_prompt=True, date_string=base['date_string'],
                **spec.get('chat_kwargs', {}))
            cap = min(base['max_prefill_tokens'], model_cfg.max_position_embeddings - row['max_new_tokens'])
            effective = truncate(ids, cap)
            catalog[row['id']] = dict(ids=effective, original_length=len(ids), truncated=len(ids) != len(effective),
                context_limit=model_cfg.max_position_embeddings, prefill_cap=cap)
        catalogs[model] = catalog
    plans = plan_batches(cfg, rows, catalogs)
    write_new(root / 'DATA.json', rows)
    write_new(root / 'CATALOG.json', catalogs)
    write_new(root / 'PLAN.json', plans)
    write_new(root / 'JOBS.json', jobs_for(cfg, plans))
    cpu = optimizer_checks(cfg, base, 'cpu')
    write_new(provenance / 'CPU_OPTIMIZER_CHECKS.json', cpu)
    test = read(provenance.parent / (provenance.name + '_tests.json'))
    assert test['passed']
    files = [config_path, cfg['worker_source'], cfg['queue_source'], cfg['test_source'], cfg['protocol'],
             cfg['inherited_freeze'], str(provenance.parent / (provenance.name + '_tests.json'))]
    files += [str(root / name) for name in ['DATA.json', 'CATALOG.json', 'PLAN.json', 'JOBS.json']]
    files += [str(provenance / 'CPU_OPTIMIZER_CHECKS.json')]
    entries = []
    for index, filename in enumerate(files):
        source = Path(filename).resolve()
        archive = provenance / 'sources' / f'{index:02d}_{source.name}'
        archive.parent.mkdir(exist_ok=True)
        shutil.copy2(source, archive)
        entries.append(dict(path=str(source), sha256=sha(source), archive=str(archive.resolve())))
    expected = len(rows) * len(cfg['models']) * len(cfg['layouts']) * len(cfg['methods'])
    write_new(provenance / 'FREEZE.json', dict(prepared_utc=now(), files=entries, inherited=inherited,
        questions=len(rows), batches=len(plans), expected_answers=expected, development_only=True,
        generated_outputs_read_during_preparation=False, new_gpu_execution_started=False))
    assert not torch.cuda.is_initialized()
    print(json.dumps(dict(prepared=True, questions=len(rows), batches=len(plans), expected_answers=expected)), flush=True)


def optimizer_checks(cfg, base, device):
    import torch
    import hqq.core.optimize as optimize
    from hqq.core.quantize import Quantizer
    from hqq_active_request_20260915 import fixed_optimizer
    from general_integrity_collect_v2_20260915 import digest
    from kv_hqq_qa_extended_cache import load_local_optimizer
    from kv_hqq_scoped_cache_v2 import scoped_quantize
    torch.set_num_threads(base['torch_threads'])
    original_binding = Quantizer.optimize_weights
    local = load_local_optimizer(base['local_optimizer_source'])
    reports = []
    for requests in cfg['preflight_checks']['requests']:
        for seed in cfg['preflight_checks']['seeds']:
            shape = (requests, 1, cfg['preflight_checks']['groups_per_request'], base['group'])
            tensor = torch.randn(shape, generator=torch.Generator().manual_seed(seed)).bfloat16().to(device)
            tensor = tensor * torch.arange(1, requests + 1, device=device, dtype=tensor.dtype)[:, None, None, None]
            options = dict(nbits=cfg['methods']['native4']['bits'], group_size=base['group'], axis=1,
                           device=device, compute_dtype=tensor.dtype)
            for steps in cfg['preflight_checks']['steps']:
                params = {**cfg['optimizer'], 'iters': steps}
                function = partial(fixed_optimizer, opt_params=params)
                actual = scoped_quantize(tensor, function, 'scheduled', **options)
                # Separate handwritten control, not the new candidate function.
                def reference(tensor, scale, zero, min_max, axis, device, requests):
                    work = tensor.to(torch.float16 if str(device).startswith('cuda') else torch.float32)
                    scale, zero = scale.to(work.dtype), zero.to(work.dtype)
                    beta = params['beta']
                    for _ in range(steps):
                        codes = (work * scale + zero).round().clamp(*min_max)
                        reconstruction = (codes - zero) / scale
                        error = optimize.shrink_lp_op(work - reconstruction, beta, params['lp_norm'])
                        zero = (codes - (work - error) * scale).mean(axis, keepdim=True)
                        beta *= params['kappa']
                    return (tensor * scale + zero).round().clamp(*min_max), scale, zero
                ref = scoped_quantize(tensor, reference, 'scheduled', **options)
                assert torch.equal(actual[0], ref[0])
                decoded = Quantizer.dequantize(*actual)
                assert torch.equal(decoded, Quantizer.dequantize(*ref))
                separate = torch.cat([Quantizer.dequantize(*scoped_quantize(tensor[i:i + 1], function,
                    'scheduled', **options)) for i in range(requests)])
                assert torch.equal(decoded, separate)
                permuted = Quantizer.dequantize(*scoped_quantize(tensor.flip(0), function, 'scheduled', **options))
                assert torch.equal(decoded, permuted.flip(0))
                if steps == cfg['optimizer']['iters']:
                    def old(*, requests, **parameters):
                        return local(**parameters, mode='fixed', output_dtype=tensor.dtype)
                    old_packet = scoped_quantize(tensor, old, 'scheduled', **options)
                    assert torch.equal(actual[0], old_packet[0])
                    assert torch.equal(decoded, Quantizer.dequantize(*old_packet))
                assert Quantizer.optimize_weights is original_binding
                reports.append(dict(requests=requests, seed=seed, steps=steps, packed_reference_exact=True,
                    reconstruction_reference_exact=True, independent_requests_exact=True,
                    request_permutation_exact=True, reconstruction_sha256=digest(decoded)))
    return dict(passed=True, device=device, cases=reports, global_binding_preserved=True)


class BatchCollector:
    def __init__(self, cfg, base, model, catalog):
        from general_integrity_collect_v2_20260915 import Collector
        self.cfg, self.base, self.catalog = cfg, base, catalog
        runtime = {**base, 'attention': cfg['attention'],
                   'cuda_memory_fractions': {model: cfg['cuda_memory_fraction']}}
        self.inner = Collector(runtime, model)

    def cache(self, name):
        from transformers import QuantizedCache
        from hqq_active_request_20260915 import fixed_optimizer
        from kv_hqq_qa_cache import make_cache
        spec = self.cfg['methods'][name]
        if spec['kind'] == 'native':
            return QuantizedCache(backend='hqq', config=self.inner.model.config, nbits=spec['bits'],
                axis_key=1, axis_value=1, q_group_size=self.base['group'], residual_length=self.base['residual_length'])
        optimizer = self.inner.scheduled
        mode = spec['kind']
        if mode == 'fixed_budget':
            optimizer = partial(fixed_optimizer, opt_params={**self.cfg['optimizer'], 'iters': spec['steps']})
            mode = 'scheduled'
        return make_cache(self.inner.model.config, mode, spec['bits'], self.base['group'],
                          self.base['residual_length'], optimizer)

    def generate(self, plan, method):
        import torch
        from general_integrity_collect_v2_20260915 import digest
        from kv_hqq_qa_cache import cache_inventory
        tokenizer, model = self.inner.tok, self.inner.model
        ids = [self.catalog[key]['ids'] for key in plan['item_ids']]
        batch = tokenizer.pad({'input_ids': ids}, padding=True, return_tensors='pt')
        assert batch['input_ids'].shape == (self.cfg['batch_size'], plan['width'])
        positions = batch['attention_mask'].long().cumsum(-1) - 1
        positions.masked_fill_(batch['attention_mask'] == 0, 1)
        batch['position_ids'] = positions
        batch = {key: value.cuda() for key, value in batch.items()}
        input_hashes = [{key: digest(value[i]) for key, value in batch.items()} for i in range(len(ids))]
        cache = self.cache(method)
        quantization_events = [[] for _ in cache.layers]
        observed_layers = []
        for index, layer in enumerate(cache.layers):
            if hasattr(layer, '_quantize'):
                original = layer._quantize
                def observed(tensor, axis, original=original, index=index):
                    quantization_events[index].append(dict(shape=list(tensor.shape), axis=axis))
                    return original(tensor, axis)
                layer._quantize = observed
                observed_layers.append(layer)
        audit = dict(first_logits=[], forward_lengths=[])
        def hook(module, args, kwargs, output):
            length = int(kwargs['input_ids'].shape[-1])
            audit['forward_lengths'].append(length)
            assert torch.isfinite(output.logits[:, -1]).all()
            if len(audit['forward_lengths']) == 1:
                audit['first_logits'] = [digest(x) for x in output.logits[:, -1]]
                audit['prefill_cache'] = cache_inventory(cache)
        handle = model.register_forward_hook(hook, with_kwargs=True)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        try:
            with torch.inference_mode():
                result = model.generate(**batch, past_key_values=cache, use_cache=True, do_sample=False,
                    num_beams=1, max_new_tokens=plan['max_new_tokens'], pad_token_id=tokenizer.pad_token_id,
                    return_dict_in_generate=True)
            torch.cuda.synchronize()
        finally:
            handle.remove()
            for layer in observed_layers:
                layer.__dict__.pop('_quantize', None)
        elapsed = time.perf_counter() - started
        generated = result.sequences[:, plan['width']:].tolist()
        assert audit['forward_lengths'] == [plan['width']] + [1] * (len(generated[0]) - 1)
        assert result.past_key_values is cache
        outputs = []
        for identity, sequence in zip(plan['item_ids'], generated):
            clipped = clip(sequence, self.inner.eos)
            assert clipped
            outputs.append(dict(id=identity, ids=clipped,
                text=tokenizer.decode(clipped, skip_special_tokens=True).strip(),
                generated_tokens=len(clipped), finish_reason='eos' if clipped[-1] in self.inner.eos else 'length'))
        record = dict(outputs=outputs, input_hashes=input_hashes, audit=audit,
            quantization_events=quantization_events,
            final_cache=cache_inventory(cache), batch_steps=len(generated[0]), elapsed_seconds=elapsed,
            peak_allocated=torch.cuda.max_memory_allocated(), peak_reserved=torch.cuda.max_memory_reserved(),
            weight_bytes=self.inner.weight_bytes)
        del result, cache, batch
        return record


def paths(cfg, job_id, preflight=False):
    root = Path(cfg['output_root']) / ('preflight' if preflight else 'development')
    return root / (job_id + '.jsonl')


def worker(config_path, cfg, base, job_id, preflight=False):
    import torch
    freeze = verify(cfg)
    assert os.environ.get('CUDA_VISIBLE_DEVICES', '').isdigit(), 'One assigned GPU required'
    torch.cuda.set_per_process_memory_fraction(cfg['cuda_memory_fraction'])
    plans = read(Path(cfg['output_root']) / 'PLAN.json')
    if preflight:
        model = job_id
        selected = [next(p for p in plans if p['model'] == model and p['dataset'] == cfg['preflight_dataset']
                         and p['layout'] == cfg['reference_layout'])]
        check = optimizer_checks(cfg, base, 'cuda')
    else:
        job = next(j for j in read(Path(cfg['output_root']) / 'JOBS.json') if j['id'] == job_id)
        model = job['model']
        selected = [p for p in plans if p['id'] in job['batches']]
        assert len(selected) == len(job['batches'])
        check = None
    output = paths(cfg, job_id, preflight)
    output.parent.mkdir(parents=True, exist_ok=True)
    write_new(output.with_suffix('.manifest.json'), dict(started_utc=now(), model=model, preflight=preflight,
        plans=[p['id'] for p in selected], config_sha256=sha(config_path),
        freeze_sha256=sha(Path(cfg['provenance_root']) / 'FREEZE.json'), optimizer_checks=check))
    collector = BatchCollector(cfg, base, model, read(Path(cfg['output_root']) / 'CATALOG.json')[model])
    with output.open('x') as stream:
        for plan in selected:
            order = list(cfg['methods'])
            random.Random(cfg['method_order_seed'] + int(hashlib.sha256(plan['id'].encode()).hexdigest()[:8], 16)).shuffle(order)
            record = dict(plan=plan, model=model, preflight=preflight, methods={}, started_utc=now(), method_order=order)
            reference = None
            for method in order:
                result = collector.generate(plan, method)
                # Preserve all completed calls before any assertion can fail.
                record['methods'][method] = result
                if reference is None:
                    reference = result
                if result['input_hashes'] != reference['input_hashes'] or result['audit']['first_logits'] != reference['audit']['first_logits']:
                    write_new(output.with_suffix('.FAILED_BATCH.json'), record)
                    raise AssertionError('Same-batch input/first-logit mismatch; raw calls preserved')
            if preflight:
                record['repeats'] = {}
                for method in cfg['preflight_repeat_methods']:
                    result = collector.generate(plan, method)
                    record['repeats'][method] = result
                    if result['outputs'] != record['methods'][method]['outputs']:
                        write_new(output.with_suffix('.FAILED_BATCH.json'), record)
                        raise AssertionError('Preflight repeated outputs differ')
            record['completed_utc'] = now()
            stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n')
            stream.flush()
            print(json.dumps(dict(batch=plan['id'], complete=True, preflight=preflight)), flush=True)
    verify(cfg)
    write_new(output.with_suffix('.complete.json'), dict(passed=True, preflight=preflight,
        batches=len(selected), answers=len(selected) * cfg['batch_size'] * len(cfg['methods']),
        sha256=sha(output), completed_utc=now()))


def validated_records(cfg):
    plans = {p['id']: p for p in read(Path(cfg['output_root']) / 'PLAN.json')}
    seen = set()
    for job in read(Path(cfg['output_root']) / 'JOBS.json'):
        path = paths(cfg, job['id'])
        marker, manifest = read(path.with_suffix('.complete.json')), read(path.with_suffix('.manifest.json'))
        assert marker['passed'] and not marker['preflight'] and marker['sha256'] == sha(path)
        assert manifest['freeze_sha256'] == sha(Path(cfg['provenance_root']) / 'FREEZE.json')
        data = path.read_bytes()
        assert data.endswith(b'\n')
        records = [json.loads(line) for line in data.splitlines()]
        assert len(records) == marker['batches'] == len(job['batches'])
        assert {r['plan']['id'] for r in records} == set(job['batches'])
        for record in records:
            plan = record['plan']
            assert plan == plans[plan['id']] and plan['id'] not in seen
            assert record['model'] == plan['model'] == job['model'] and not record['preflight']
            seen.add(plan['id'])
            assert set(record['methods']) == set(cfg['methods'])
            reference = record['methods']['full']
            for method, result in record['methods'].items():
                assert [r['id'] for r in result['outputs']] == plan['item_ids']
                assert result['input_hashes'] == reference['input_hashes']
                assert result['audit']['first_logits'] == reference['audit']['first_logits']
            yield record
    assert seen == set(plans)


def analyze(cfg, base):
    from general_integrity_score_20260915 import score
    from general_integrity_analyze_v3_20260915 import interval, token_metadata, content_exposure
    verify(cfg)
    output = Path(cfg['output_root']) / 'analysis'
    output.mkdir(exist_ok=False)
    rows = {r['id']: r for r in read(Path(cfg['output_root']) / 'DATA.json')}
    catalogs = read(Path(cfg['output_root']) / 'CATALOG.json')
    tokens = token_metadata({**base, 'models': cfg['models']})
    plans = read(Path(cfg['output_root']) / 'PLAN.json')
    items, memories = {}, []
    for record in validated_records(cfg):
        plan = record['plan']
        for method, result in record['methods'].items():
            memories.append(dict(batch=plan['id'], model=plan['model'], dataset=plan['dataset'], layout=plan['layout'],
                method=method, prefill_bytes=result['audit']['prefill_cache']['total_bytes'],
                final_bytes=result['final_cache']['total_bytes'], elapsed_with_audit=result['elapsed_seconds'],
                batch_steps=result['batch_steps'], peak_allocated=result['peak_allocated']))
            for index, answer in enumerate(result['outputs']):
                identity = (plan['model'], answer['id'], method, plan['layout'])
                assert identity not in items
                row = rows[answer['id']]
                items[identity] = dict(model=plan['model'], id=answer['id'], dataset=row['dataset'],
                    method=method, layout=plan['layout'], cluster_id=row['cluster_id'], target=answer,
                    score=score(answer['text'], row), batch=plan['id'], first_logits=result['audit']['first_logits'][index],
                    exposure=content_exposure(answer['ids'], tokens[plan['model']]['special_ids'], base['residual_length']),
                    truncated=catalogs[plan['model']][answer['id']]['truncated'])
    expected = len(rows) * len(cfg['models']) * len(cfg['methods']) * len(cfg['layouts'])
    assert len(items) == expected
    quality, comparisons, changes = [], [], []
    summaries = []
    for model in cfg['models']:
        for dataset in cfg['datasets']:
            ids = [key for key, r in rows.items() if r['dataset'] == dataset]
            clusters = dependence_components(ids, rows, [p for p in plans if p['model'] == model and p['dataset'] == dataset])
            for method in cfg['methods']:
                for layout in cfg['layouts']:
                    data = [items[(model, key, method, layout)] for key in ids]
                    quality.append(dict(model=model, dataset=dataset, method=method, layout=layout, questions=len(ids),
                        metrics={metric: sum(float(x['score'][metric]) for x in data) / len(data)
                                 for metric in data[0]['score'] if isinstance(data[0]['score'][metric], (bool, int, float))},
                        input_truncated=sum(x['truncated'] for x in data),
                        output_capped=sum(x['target']['finish_reason'] == 'length' for x in data)))
                    quality[-1]['questions_with_cached_content'] = sum(x['exposure']['content_tokens_reading_cache'] > 0 for x in data)
                    quality[-1]['questions_with_recompressed_content'] = sum(x['exposure']['content_tokens_after_first_recompression'] > 0 for x in data)
                    if layout == cfg['reference_layout']:
                        continue
                    counts = Counter()
                    for key, b in zip(ids, data):
                        a = items[(model, key, method, cfg['reference_layout'])]
                        fa = items[(model, key, 'full', cfg['reference_layout'])]
                        fb = items[(model, key, 'full', layout)]
                        ca, cb = a['score']['correctness'], b['score']['correctness']
                        flags = dict(text_changed=a['target']['text'] != b['target']['text'],
                            token_ids_changed=a['target']['ids'] != b['target']['ids'],
                            primary_score_changed=a['score']['primary_score'] != b['score']['primary_score'],
                            official_correctness_changed=ca != cb, correct_to_incorrect=ca and not cb,
                            incorrect_to_correct=not ca and cb, first_logits_changed=a['first_logits'] != b['first_logits'],
                            bf16_text_changed=fa['target']['text'] != fb['target']['text'])
                        flags['text_changed_with_stable_bf16'] = flags['text_changed'] and not flags['bf16_text_changed']
                        counts.update({k: int(v) for k, v in flags.items()})
                        if flags['text_changed']:
                            changes.append(dict(model=model, dataset=dataset, id=key, method=method,
                                reference_layout=cfg['reference_layout'], layout=layout, flags=flags,
                                question=rows[key]['prompt'], answers=rows[key]['answers'], A=a, B=b))
                    summaries.append(dict(model=model, dataset=dataset, method=method, layout=layout,
                                          questions=len(ids), counts=dict(counts)))
                for reference in cfg['comparison_references']:
                    if method == reference:
                        continue
                    metrics = {}
                    for metric in ['primary_score', 'correctness']:
                        values = [sum(float(items[(model, key, method, order)]['score'][metric]) -
                                      float(items[(model, key, reference, order)]['score'][metric])
                                      for order in cfg['layouts']) / len(cfg['layouts']) for key in ids]
                        metrics[metric] = interval(values, clusters, cfg['bootstrap'], '/'.join([model,dataset,method,reference,metric]))
                    comparisons.append(dict(model=model, dataset=dataset, candidate=method, reference=reference,
                        questions=len(ids), paired_deltas=metrics,
                        resampling_unit='connected_component_of_shared_documents_and_all_cobatches'))
    for name, values in [('SCORED.jsonl', items.values()), ('CHANGED_CASES.jsonl', changes), ('MEMORY_TIMING.jsonl', memories)]:
        with (output / name).open('x') as stream:
            for value in values:
                stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + '\n')
    summary = dict(development_only=True, partial=False, expected_answers=expected, observed_answers=len(items),
        quality=quality, changes=summaries, paired_comparisons=comparisons, semantic_review='not_performed',
        confirmatory_p_values=None, speed_superiority='not_established_by_instrumented_shared_gpu_times')
    write_new(output / 'SUMMARY.json', summary)
    lines = ['# 일반 배치 재구성 실험 결과', '', f'공개 질문 {len(rows)}개, 모델 {len(cfg["models"])}개, 배치 구성 {len(cfg["layouts"])}개, 방법 {len(cfg["methods"])}개에서 답변 {len(items):,}개를 검증·채점했다.', '',
        '개발 실험이다. 공식 정답·오답 판정은 답안 형식에도 영향을 받으며 의미 검토는 아직 수행하지 않았다. 배치 구성에 따른 BF16 변화도 제외하지 않았다. 평균 품질은 데이터셋별로 비교하며 서로 다른 점수를 합치지 않는다. 공유 GPU의 계측 포함 시간으로 속도 우위를 주장하지 않는다.', '',
        '| 모델 | 데이터 | 방법 | 배치 구성 | 질문 수 | 공식 주 점수 | 공식 정답/제약 통과 |', '|---|---|---|---|---:|---:|---:|']
    for r in quality:
        lines.append(f"| {r['model']} | {r['dataset']} | {r['method']} | {r['layout']} | {r['questions']} | {100*r['metrics']['primary_score']:.2f} | {100*r['metrics']['correctness']:.2f} |")
    lines += ['', '전체 양방향 변화 수, 대응 비교와 탐색용 구간은 SUMMARY.json, 실제 답변은 CHANGED_CASES.jsonl에 보존했다. 같은 배치 또는 원본 문서를 공유하는 질문을 모든 구성에 걸쳐 하나의 연결 집단으로 묶었다. 연결 집단이 하나이거나 관측값이 일정하면 bootstrap 구간은 계산하지 않는다. 새 개선 방법의 우위나 최초 발견을 자동으로 판정하지 않는다.', '']
    (output / 'REPORT_KO.md').write_text('\n'.join(lines))
    verify(cfg)
    write_new(output / 'COMPLETE.json', dict(passed=True, partial=False, stage='development_only',
        completed_utc=now(), answers=len(items), semantic_review='pending',
        files={p.name: sha(p) for p in output.iterdir() if p.is_file()}))
    print(json.dumps(dict(analysis_complete=True, answers=len(items), semantic_review='pending')), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--mode', choices=['prepare', 'worker', 'analyze'], required=True)
    parser.add_argument('--job')
    parser.add_argument('--preflight', action='store_true')
    args = parser.parse_args()
    cfg, base = load(args.config)
    if args.mode == 'prepare':
        prepare(args.config, cfg, base)
    elif args.mode == 'worker':
        assert args.job
        worker(args.config, cfg, base, args.job, args.preflight)
    else:
        analyze(cfg, base)


if __name__ == '__main__':
    main()
