"""Ordinary public QA with a fixed target row and two independent companions.

Uses stock generation, EOS clipping and complete rolling quantized caches.
No hidden documents, recovery observers or special permission masks are used.
"""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import random
import time

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, QuantizedCache
from transformers.cache_utils import HQQQuantizedLayer
import yaml

from check_kv_hqq_current import load_optimizer
from kv_hqq_qa_extended_cache import make_cache, load_local_optimizer
from kv_hqq_qa_cache import cache_inventory
from hqq_active_request_20260915 import active_request_optimizer


def stamp():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def digest(tensor):
    return hashlib.sha256(tensor.detach().float().cpu().contiguous().numpy().tobytes()).hexdigest()


def ordered_rows(path):
    groups = defaultdict(list)
    for line in Path(path).read_text().splitlines():
        row = json.loads(line)
        assert row['development_only']
        groups[row['dataset']].append(row)
    names = sorted(groups)
    return [groups[name][i] for i in range(max(map(len, groups.values())))
            for name in names if i < len(groups[name])]


class Collector:
    def __init__(self, cfg, name):
        self.cfg, self.name = cfg, name
        specs = yaml.safe_load(Path(cfg['model_source_config']).read_text())['models'] | cfg['extra_models']
        self.spec = specs[name]
        assert torch.__version__ == cfg['versions']['torch']
        assert transformers.__version__ == cfg['versions']['transformers']
        assert importlib.metadata.version('optimum-quanto') == cfg['versions']['optimum-quanto']
        torch.set_num_threads(cfg['torch_threads'])
        torch.manual_seed(cfg['seed'])
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.cuda.set_per_process_memory_fraction(cfg['cuda_memory_fractions'][name])
        self.tok = AutoTokenizer.from_pretrained(self.spec['name'], revision=self.spec['revision'], local_files_only=True)
        self.tok.padding_side = cfg['padding_side']
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(self.spec['name'], revision=self.spec['revision'],
            local_files_only=True, dtype=getattr(torch, cfg['dtype']), attn_implementation=cfg['attention']).cuda().eval()
        eos = self.model.generation_config.eos_token_id
        self.eos = set(eos if isinstance(eos, list) else [eos])
        self.scheduled = load_optimizer(cfg['optimizer_source'])
        self.local = load_local_optimizer(cfg['local_optimizer_source'])
        self.weight_bytes = sum(p.numel() * p.element_size() for p in self.model.parameters())

    def plan(self, row):
        texts = [row] + row['companions']
        assert len(texts) == 3
        max_new = int(row['max_new_tokens'])
        context = int(self.model.config.max_position_embeddings)
        cap = min(self.cfg['max_prefill_tokens'], context - max_new)
        assert cap > 0
        tokens, lengths = [], []
        for item in texts:
            ids = self.tok.apply_chat_template([{'role': 'user', 'content': item['prompt']}],
                tokenize=True, return_dict=False, add_generation_prompt=True, date_string=self.cfg['date_string'],
                **self.spec.get('chat_kwargs', {}))
            assert isinstance(ids, list) and ids and isinstance(ids[0], int)
            lengths.append(len(ids))
            if len(ids) > cap:
                left = cap // 2
                ids = ids[:left] + ids[-(cap - left):]
            tokens.append(ids)
        width = max(map(len, tokens))
        assert width + max_new <= context
        batches = []
        for companion in tokens[1:]:
            batch = self.tok.pad({'input_ids': [tokens[0], companion]}, padding='max_length',
                                 max_length=width, return_tensors='pt')
            positions = batch['attention_mask'].long().cumsum(-1) - 1
            positions.masked_fill_(batch['attention_mask'] == 0, 1)
            batches.append({k: v.cuda() for k, v in batch.items()})
            batches[-1]['position_ids'] = positions.cuda()
        for key in ['input_ids', 'attention_mask', 'position_ids']:
            assert torch.equal(batches[0][key][0], batches[1][key][0]), key
        return batches, dict(original_lengths=lengths, effective_lengths=list(map(len, tokens)),
            truncated=[a != len(b) for a, b in zip(lengths, tokens)], padded_width=width,
            context_limit=context, prefill_cap=cap, max_new_tokens=max_new,
            target_input_sha256=digest(batches[0]['input_ids'][0]),
            target_mask_sha256=digest(batches[0]['attention_mask'][0]),
            target_position_sha256=digest(batches[0]['position_ids'][0]),
            target_ids=tokens[0], companion_ids=[x['id'] for x in row['companions']])

    def cache(self, key):
        spec = self.cfg['methods'][key]
        mode, bits = spec['method'], spec['bits']
        if mode == 'native':
            cache = QuantizedCache(backend='hqq', config=self.model.config, nbits=bits,
                axis_key=1, axis_value=1, q_group_size=self.cfg['group'], residual_length=self.cfg['residual_length'])
            assert all(type(layer) is HQQQuantizedLayer for layer in cache.layers)
        else:
            optimizer = active_request_optimizer if mode == 'active' else self.scheduled if mode == 'scheduled' else self.local
            factory_mode = 'scheduled' if mode == 'active' else mode
            cache = make_cache(self.model.config, factory_mode, bits, self.cfg['group'], self.cfg['residual_length'], optimizer)
        events = [[] for _ in cache.layers]
        for i, layer in enumerate(cache.layers):
            if hasattr(layer, '_quantize'):
                original = layer._quantize
                def observed(tensor, axis, original=original, i=i):
                    events[i].append(dict(shape=list(tensor.shape), axis=int(axis)))
                    return original(tensor, axis)
                layer._quantize = observed
        return cache, events

    @torch.inference_mode()
    def generate(self, key, batch, row):
        cache, events = self.cache(key)
        audit = {'forward_lengths': []}
        def hook(module, args, kwargs, output):
            ids = kwargs.get('input_ids')
            audit['forward_lengths'].append(int(ids.shape[-1]))
            assert torch.isfinite(output.logits[:, -1]).all()
            if len(audit['forward_lengths']) == 1:
                audit['first_target_logits_sha256'] = digest(output.logits[0, -1])
                audit['prefill_inventory'] = cache_inventory(cache)
        handle = self.model.register_forward_hook(hook, with_kwargs=True)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        try:
            result = self.model.generate(**batch, past_key_values=cache, use_cache=True,
                do_sample=False, num_beams=1, max_new_tokens=int(row['max_new_tokens']),
                pad_token_id=self.tok.pad_token_id, return_dict_in_generate=True)
        finally:
            handle.remove()
            # Drop wrapper -> bound method -> layer cycles before deleting cache.
            for layer in cache.layers:
                layer.__dict__.pop('_quantize', None)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        width = batch['input_ids'].shape[-1]
        steps = result.sequences.shape[-1] - width
        assert audit['forward_lengths'] == [width] + [1] * (steps - 1)
        assert result.past_key_values is cache
        outputs = []
        for sequence in result.sequences[:, width:].tolist():
            clipped = []
            for token in sequence:
                clipped.append(token)
                if token in self.eos:
                    break
            assert clipped
            outputs.append(dict(ids=clipped, text=self.tok.decode(clipped, skip_special_tokens=True).strip(),
                finish_reason='eos' if clipped[-1] in self.eos else 'length',
                generated_tokens=len(clipped), cache_read_decisions=max(0, len(clipped) - 1)))
        record = dict(target=outputs[0], companion=outputs[1], audit=audit,
            final_inventory=cache_inventory(cache), quantization_events=events,
            generation_steps=steps, elapsed_seconds=elapsed, weight_bytes=self.weight_bytes,
            peak_allocated=torch.cuda.max_memory_allocated(), peak_reserved=torch.cuda.max_memory_reserved())
        del result, cache
        return record

    def evaluate(self, row, preflight=False):
        batches, plan = self.plan(row)
        keys = list(self.cfg['methods'])
        random.Random(self.cfg['seed'] + int(hashlib.sha256(row['id'].encode()).hexdigest()[:8], 16)).shuffle(keys)
        record = dict(id=row['id'], dataset=row['dataset'], source_id=row['source_id'],
            cluster_id=row['cluster_id'], model=self.name, stage='development',
            plan=plan, methods={}, started_utc=stamp(), preflight=preflight)
        reference = None
        for key in keys:
            worlds = []
            for batch in batches:
                output = self.generate(key, batch, row)
                current = output['audit']['first_target_logits_sha256']
                if reference is None:
                    reference = current
                assert current == reference, 'Initial target logits differ despite identical target row/shape'
                worlds.append(output)
            record['methods'][key] = worlds
            print(self.name, row['id'], key, 'complete', flush=True)
        record['bf16_target_equal'] = record['methods']['full'][0]['target'] == record['methods']['full'][1]['target']
        for world in range(len(batches)):
            assert record['methods']['active4'][world]['target'] == record['methods']['scheduled4'][world]['target'], 'Active scheduling changed reference endpoint output'
        # Record rather than conceal a numerical BF16 companion effect.
        if preflight:
            record['repeats'] = {}
            for key in self.cfg['preflight_repeat_methods']:
                repeated = self.generate(key, batches[0], row)
                expected = record['methods'][key][0]
                assert repeated['target'] == expected['target'], (key, 'target repeat mismatch')
                assert repeated['audit']['first_target_logits_sha256'] == reference
                record['repeats'][key] = dict(target_exact=True, first_logits_exact=True)
        record['finished_utc'] = stamp()
        return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--stage', choices=['preflight', 'development'], required=True)
    parser.add_argument('--start', type=int, default=0)
    parser.add_argument('--stop', type=int, default=1)
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    root = Path(cfg['provenance_root'])
    freeze = root / 'COLLECTION_FREEZE.json'
    for path, expected in json.loads(freeze.read_text())['files'].items():
        assert sha(path) == expected, path
    rows = ordered_rows(cfg['data_path'])
    assert 0 <= args.start < args.stop <= len(rows)
    folder = Path(cfg['output_root']) / args.stage / args.model
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f'{args.start:04d}_{args.stop:04d}.jsonl'
    path.with_suffix('.manifest.json').open('x').write(json.dumps(dict(started_utc=stamp(),
        config_sha256=sha(args.config), freeze_sha256=sha(freeze), model=args.model,
        stage=args.stage, start=args.start, stop=args.stop, expected_rows=args.stop-args.start)) + '\n')
    collector = Collector(cfg, args.model)
    with path.open('x') as handle:
        for row in rows[args.start:args.stop]:
            record = collector.evaluate(row, preflight=args.stage == 'preflight')
            handle.write(json.dumps(record, ensure_ascii=False) + '\n')
            handle.flush()
    path.with_suffix('.complete.json').open('x').write(json.dumps(dict(passed=True,
        rows=args.stop-args.start, sha256=sha(path), finished_utc=stamp())) + '\n')


if __name__ == '__main__':
    main()
