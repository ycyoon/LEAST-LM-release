"""Bounded generation costs and the recorded changed-answer demonstration.

Uses the original collector and vendored HQQ without changing their arithmetic.
Cost measurements have no per-token audit hooks. Shared GPU occupancy is retained.
"""
import argparse
import gc
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import threading
import time
import traceback
from functools import partial

ROOT = Path(__file__).resolve().parent


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, data):
    with Path(path).open('x') as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write('\n')


def occupancy():
    result = subprocess.run(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid,used_gpu_memory',
                             '--format=csv,noheader,nounits'], text=True, capture_output=True)
    return dict(monotonic=time.perf_counter(), returncode=result.returncode,
                output=result.stdout, error=result.stderr)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default=str(ROOT / 'policy_evaluation.json'))
    parser.add_argument('--job', required=True)
    parser.add_argument('--gpu', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--causal-only', action='store_true')
    args = parser.parse_args()
    assert ',' not in args.gpu
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    os.chdir(ROOT)
    sys.path[:0] = [str(ROOT / 'vendor'), str(ROOT / 'scripts')]
    for base, manifest in [(ROOT, ROOT / 'MANIFEST.json'),
                           (ROOT / 'vendor', ROOT / 'vendor/MANIFEST.json')]:
        for name, expected in read(manifest).items():
            assert sha(base / name) == expected, name
    cfg = read(args.config)
    job = next(j for j in cfg['jobs'] if j['id'] == args.job)
    out = Path(args.output).resolve()
    out.mkdir(parents=True, exist_ok=False)
    write(out / 'CONFIG.json', cfg)
    write(out / 'SOURCE.json', dict(script_sha256=sha(__file__), config_sha256=sha(args.config),
                                   inputs_sha256=sha(ROOT / 'inputs.json'), argv=sys.argv))
    stop = threading.Event()

    def monitor():
        with (out / 'OCCUPANCY.jsonl').open('x') as stream:
            while not stop.is_set():
                stream.write(json.dumps(occupancy()) + '\n')
                stream.flush()
                stop.wait(cfg['telemetry_seconds'])

    thread = threading.Thread(target=monitor, daemon=True)
    thread.start()
    try:
        import torch
        import transformers
        from transformers import DynamicCache, LogitsProcessor, QuantizedCache
        import hqq.core.optimize as optimize
        from general_integrity_collect_v2_20260915 import Collector, digest
        from general_integrity_explicit_mask_20260915 import register
        from general_integrity_public_qa_causal_20260915 import global_bindings
        from integrity_strengthening_collect_v3_20260917 import InterventionCollector, case
        from hqq_active_request_20260915 import fixed_optimizer, native_parameters
        from kv_hqq_qa_cache import make_cache

        free, total = torch.cuda.mem_get_info()
        assert free >= cfg['minimum_free_mib'] * 2**20
        write(out / 'ENVIRONMENT.json', dict(python=sys.version, torch=torch.__version__,
            transformers=transformers.__version__, cuda=torch.version.cuda,
            packages={k:importlib.metadata.version(k) for k in ['hqq','optimum-quanto','tokenizers',
                      'numpy','huggingface-hub','safetensors','accelerate']},
            gpu=torch.cuda.get_device_name(), uuid=args.gpu, free_bytes=free, total_bytes=total,
            optimizer_file=str(Path(optimize.__file__).relative_to(ROOT)),
            optimizer_sha256=sha(optimize.__file__), occupancy=occupancy()))
        base = cfg['base']
        register(base['attention'])
        items = {x['id']: x for x in read(ROOT / 'inputs.json')}
        collector = InterventionCollector(base, job['model']) if args.causal_only else Collector(base, job['model'])
        print(json.dumps(dict(event='model_loaded', job=job['id'])), flush=True)
        if args.causal_only:
            assert job['causal_input_id'] is not None
            item = items[job['causal_input_id']]
            write(out / 'ALLOCATION.json', item)
            result = case(collector, item['row'], out / 'case',
                          ['full', 'native4', 'fixed4_steps'], True, global_bindings())
            write(out / 'COMPLETE.json', result)
            return

        def cache_for(method):
            if method == 'full':
                return DynamicCache(config=collector.model.config)
            if method == 'native4':
                return QuantizedCache(backend='hqq', config=collector.model.config, nbits=4,
                    axis_key=1, axis_value=1, q_group_size=base['group'], residual_length=base['residual_length'])
            optimizer = collector.scheduled
            mode = 'none' if method == 'none4' else 'scheduled'
            if method in ['fixed4_steps', 'fixed20_steps']:
                count = 4 if method == 'fixed4_steps' else 20
                optimizer = partial(fixed_optimizer, opt_params={**native_parameters(), 'iters':count})
            return make_cache(collector.model.config, mode, 4, base['group'], base['residual_length'], optimizer)

        class Replay(LogitsProcessor):
            def __init__(self, tokens, width):
                self.tokens, self.width = tokens, width

            def __call__(self, input_ids, scores):
                step = input_ids.shape[-1] - self.width
                assert step < self.tokens.shape[1]
                scores.fill_(float('-inf'))
                return scores.scatter_(1, self.tokens[:, step:step + 1], 0)

        def generate(method, batch, row, tokens=None):
            gc.collect()
            cache = cache_for(method)
            extra = {} if tokens is None else {'logits_processor':[Replay(tokens, batch['input_ids'].shape[1])]}
            limit = int(row['max_new_tokens']) if tokens is None else tokens.shape[1]
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            with torch.inference_mode():
                result = collector.model.generate(**batch, past_key_values=cache, do_sample=False,
                    use_cache=True, num_beams=1, max_new_tokens=limit,
                    pad_token_id=collector.tok.pad_token_id, return_dict_in_generate=True, **extra)
            torch.cuda.synchronize()
            end = time.perf_counter()
            peak = torch.cuda.max_memory_allocated()
            raw = result.sequences[:, batch['input_ids'].shape[1]:].clone()
            if tokens is not None:
                assert torch.equal(raw, tokens), 'Forced-token sequence did not match'
            record = dict(seconds=end-start, start=start, end=end,
                peak_allocated=peak, peak_reserved=torch.cuda.max_memory_reserved(),
                generation_steps=raw.shape[1], output_ids=raw.cpu().tolist())
            del result, cache
            return record, raw

        calls = 0
        valid = True
        with (out / 'CALLS.jsonl').open('x') as stream:
            for position, item_id in enumerate(job['input_ids']):
                item = items[item_id]
                row = item['row']
                batches, plan = collector.plan(row)
                batch = batches[0]
                del batches
                write(out / (item_id + '_PLAN.json'), dict(allocation=item, plan=plan,
                      batch_hashes={k:digest(v) for k,v in batch.items()}))
                reference, tokens = generate('full', batch, row)
                write(out / (item_id + '_BF16.json'), reference)
                expected = {}
                rng = random.Random(cfg['order_seed'] + position)
                for repetition in range(cfg['warmups'] + cfg['repeats']):
                    order = [(m, mode) for m in cfg['methods'] for mode in cfg['modes']]
                    rng.shuffle(order)
                    for method, mode in order:
                        record, generated = generate(method, batch, row, tokens if mode=='replay' else None)
                        key = (method, mode)
                        if key not in expected:
                            expected[key] = record['output_ids']
                        record['repeat_output_equal'] = expected[key] == record['output_ids']
                        if method == 'full':
                            record['bf16_reference_equal'] = reference['output_ids'] == record['output_ids']
                        valid &= record['repeat_output_equal'] and record.get('bf16_reference_equal', True)
                        record.update(item_id=item_id, model=job['model'], dataset=job['dataset'],
                            method=method, mode=mode, repetition=repetition,
                            measured=repetition >= cfg['warmups'], order_index=calls)
                        stream.write(json.dumps(record, allow_nan=False) + '\n')
                        stream.flush()
                        calls += 1
                        print(json.dumps({k:record[k] for k in ['item_id','method','mode','repetition',
                                                              'seconds','generation_steps','repeat_output_equal']}), flush=True)
                        del generated
                del batch, tokens
        expected_calls = len(job['input_ids']) * len(cfg['methods']) * len(cfg['modes']) * (cfg['warmups'] + cfg['repeats'])
        assert calls == expected_calls
        write(out / 'COMPLETE.json', dict(calls=calls, expected_calls=expected_calls,
            outputs_repeat=bool(valid), calls_sha256=sha(out / 'CALLS.jsonl'),
            isolated_timing=False, scope=cfg['runtime_scope']))
    except BaseException:
        write(out / 'FAILURE.json', dict(traceback=traceback.format_exc()))
        raise
    finally:
        stop.set()
        thread.join(timeout=10)


if __name__ == '__main__':
    main()
