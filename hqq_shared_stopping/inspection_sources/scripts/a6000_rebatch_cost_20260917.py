"""Fixed tensor compression costs, after the already scheduled GPU7 timing."""
from __future__ import annotations
import argparse
from functools import partial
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
import yaml

from general_integrity_rebatch_20260915 import load, now, read, sha, verify, write_new
from run_general_integrity_20260915 import inventory
from run_general_integrity_adopt_20260915 import process
from run_general_integrity_rebatch_20260915 import environment


def configs(path):
    cfg = yaml.safe_load(Path(path).read_text())
    study, base = load(cfg['study_config'])
    tensor_cfg = yaml.safe_load(Path(cfg['base_tensor_config']).read_text())
    return cfg, study, base, tensor_cfg


def verify_cost(cfg, study):
    verify(study)
    for entry in read(Path(cfg['provenance_root']) / 'FREEZE.json')['files']:
        assert sha(entry['path']) == entry['sha256'] == sha(entry['archive']), entry['path']


def prepare(path, cfg, study):
    verify(study)
    root = Path(cfg['provenance_root'])
    root.mkdir(parents=True, exist_ok=False)
    Path(cfg['output_root']).mkdir(parents=True, exist_ok=False)
    files = [path, cfg['source'], cfg['base_tensor_config'], cfg['reference_cases'], cfg['reference_source'],
             cfg['study_config'], cfg['parent_launch'], str(Path(study['provenance_root']) / 'FREEZE.json'),
             cfg['optimizer_gpu_validation']]
    assert read(cfg['optimizer_gpu_validation'])['passed']
    entries = []
    for index, filename in enumerate(files):
        source = Path(filename).resolve()
        archive = root / f'{index:02d}_{source.name}'
        shutil.copy2(source, archive)
        entries.append(dict(path=str(source), sha256=sha(source), archive=str(archive.resolve())))
    cases = [json.loads(line) for line in Path(cfg['reference_cases']).read_text().splitlines()]
    cases = [case for case in cases if case['bits'] == cfg['bits']]
    assert len(cases) == cfg['expected_cases']
    write_new(root / 'FREEZE.json', dict(frozen_utc=now(), files=entries, case_ids=[c['case'] for c in cases],
        measured_repeats=cfg['repeats'], warmups=cfg['warmups'], scope=cfg['scope'],
        parent_identity=process(read(cfg['parent_launch'])['pid']),
        new_cost_measurements_read=False))
    print(json.dumps(dict(prepared=True, cases=len(cases), methods=len(cfg['methods']))), flush=True)


def make_layer(method, cfg, study, base, model_dtype):
    from transformers.cache_utils import HQQQuantizedLayer
    from check_kv_hqq_current import load_optimizer
    from hqq_active_request_20260915 import fixed_optimizer
    from kv_hqq_qa_cache import make_layer as factory
    spec = study['methods'][method]
    if spec['kind'] == 'native':
        return HQQQuantizedLayer(nbits=spec['bits'], axis_key=1, axis_value=1,
                                q_group_size=base['group'], residual_length=base['residual_length'])
    mode = spec['kind']
    optimizer = load_optimizer(base['optimizer_source'])
    if mode == 'fixed_budget':
        mode = 'scheduled'
        optimizer = partial(fixed_optimizer, opt_params={**study['optimizer'], 'iters': spec['steps']})
    return factory(mode, spec['bits'], base['group'], base['residual_length'], optimizer)


def collect(cfg, study, base, tensor_cfg, validation=False):
    verify_cost(cfg, study)
    physical = cfg['validation_gpu'] if validation else cfg['physical_gpu']
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == str(physical)
    info = inventory()[physical]
    assert info['total'] - info['used'] >= cfg['minimum_free_mib']
    if not validation:
        assert not info['process_memory'], 'Dedicated timing GPU is not empty'
    import torch
    from hqq_active_request_20260915 import tensor_digest
    from a6000_tensor_inputs_20260917 import prepare_case
    from kv_hqq_qa_cache import storage_inventory
    torch.set_num_threads(base['torch_threads'])
    torch.cuda.set_per_process_memory_fraction(cfg['memory_fraction'])
    cases = [json.loads(line) for line in Path(cfg['reference_cases']).read_text().splitlines()]
    cases = [c for c in cases if c['bits'] == cfg['bits']]
    if validation:
        cases = cases[:cfg['validation_cases']]
    destination = Path(cfg['output_root']) / ('gpu_validation' if validation else 'timing')
    destination.mkdir(exist_ok=False)
    write_new(destination / 'LAUNCH.json', dict(pid=os.getpid(), started_utc=now(), gpu=info,
        validation_only=validation, scope=cfg['scope']))
    records, contention = [], []
    with (destination / 'CASES.jsonl').open('x') as stream:
        for case in cases:
            observed = inventory()[physical]
            foreign = [pid for pid in observed['process_memory'] if pid != os.getpid()]
            if foreign and not validation:
                contention.append(dict(utc=now(), case=case['case'], foreign_pids=foreign))
            shape = next(s for s in tensor_cfg['shapes'] if s['name'] == case['shape_name'])
            distribution = next(d for d in tensor_cfg['distributions'] if d['name'] == case['distribution'])
            tensor, kwargs = prepare_case(tensor_cfg, shape, case['requests'], case['input_dtype'],
                                          case['bits'], distribution, case['seed'])
            del kwargs
            assert tensor_digest(tensor) == case['input_sha256'], 'Original tensor did not reproduce'
            layers = {method: make_layer(method, cfg, study, base, tensor.dtype) for method in cfg['methods']}
            for layer in layers.values():
                layer.lazy_initialization(tensor, tensor)
            samples = {method: [] for method in cfg['methods']}
            qualities = {}
            rounds = 1 if validation else cfg['warmups'] + cfg['repeats']
            order_rng = random.Random(cfg['order_seed'] + case['case'])
            for repetition in range(rounds):
                methods = list(cfg['methods'])
                order_rng.shuffle(methods)
                for method in methods:
                    layer = layers[method]
                    torch.cuda.synchronize()
                    start = time.perf_counter()
                    packet = layer._quantize(tensor, axis=layer.axis_key)
                    torch.cuda.synchronize()
                    elapsed_ms = (time.perf_counter() - start) * 1000
                    if not validation and repetition >= cfg['warmups']:
                        samples[method].append(elapsed_ms)
                    if repetition == 0:
                        decoded = layer._dequantize(packet)
                        assert decoded.shape == tensor.shape and torch.isfinite(decoded).all()
                        qualities[method] = dict(payload_bytes=sum(x['bytes'] for x in storage_inventory(packet)),
                            uncompressed_bytes=tensor.numel() * tensor.element_size(),
                            mean_absolute_error=float((decoded.float() - tensor.float()).abs().mean()),
                            mean_squared_error=float((decoded.float() - tensor.float()).square().mean()),
                            reconstructed_sha256=tensor_digest(decoded))
                        del decoded
                    del packet
            if not validation:
                assert all(len(values) == cfg['repeats'] for values in samples.values())
            record = dict(case=case['case'], shape=case['shape'], input_dtype=case['input_dtype'],
                distribution=case['distribution'], input_sha256=case['input_sha256'], methods={})
            for method in cfg['methods']:
                record['methods'][method] = {**qualities[method], 'compression_wall_ms': samples[method],
                    'median_compression_ms': statistics.median(samples[method]) if samples[method] else None}
            stream.write(json.dumps(record, allow_nan=False) + '\n')
            stream.flush()
            records.append(record)
            del tensor, layers
            print(json.dumps(dict(case=case['case'], validation_only=validation, completed=True)), flush=True)
    assert len(records) == (cfg['validation_cases'] if validation else cfg['expected_cases'])
    verify_cost(cfg, study)
    comparisons = []
    if not validation:
        for candidate in cfg['methods']:
            for reference in cfg['reference_methods']:
                if candidate == reference:
                    continue
                ratios = [r['methods'][reference]['median_compression_ms'] / r['methods'][candidate]['median_compression_ms'] for r in records]
                comparisons.append(dict(candidate=candidate, reference=reference,
                    geometric_mean_speed_ratio=math.exp(sum(math.log(x) for x in ratios) / len(ratios)), cases=len(ratios)))
    write_new(destination / 'SUMMARY.json', dict(validation_only=validation, cases=len(records),
        scope=cfg['scope'], comparison=comparisons, observed_contention=contention,
        full_generation_speedup_established=False, answer_quality_established=False))
    lines = ['# 캐시 압축 비용 비교', '', '합성 KV 텐서의 초기화·최적화·패킹·메타데이터 변환 시간을 측정한다. 모델 생성 속도와 답변 정확도는 이 측정으로 입증하지 않는다.', '',
        f'조건 수: {len(records)}. GPU 검증만 수행: {validation}. 다른 프로세스 관측: {len(contention)}.', '',
        '| 방법 | 비교 기준 | 압축 속도비의 기하평균 |', '|---|---|---:|']
    for item in comparisons:
        lines.append(f"| {item['candidate']} | {item['reference']} | {item['geometric_mean_speed_ratio']:.3f} |")
    lines += ['', '속도비는 기준 시간 / 후보 시간이다. 1보다 크면 후보가 빠르다. 전체 조건과 각 반복 시간·실제 payload·복원 오차는 CASES.jsonl에 보존했다. GPU가 전용이어도 머신의 CPU와 다른 자원은 다른 작업이 사용할 수 있다.', '']
    (destination / 'REPORT_KO.md').write_text('\n'.join(lines))
    write_new(destination / 'COMPLETE.json', dict(passed=True, validation_only=validation, cases=len(records),
        completed_utc=now(), observed_contention=contention, measurements_usable_without_contention=not contention,
        files={p.name: sha(p) for p in destination.iterdir() if p.is_file()}))


def supervise(path, cfg, study, base):
    root = Path(cfg['output_root'])
    state = dict(started_utc=now(), coordinator_pid=os.getpid(), status='waiting_for_prior_timing')
    def save(status, **details):
        state.update(status=status, updated_utc=now(), **details)
        temporary = root / 'STATUS.tmp'
        temporary.write_text(json.dumps(state, indent=2) + '\n')
        temporary.replace(root / 'STATUS.json')
    child = None
    try:
        verify_cost(cfg, study)
        validation = read(root / 'gpu_validation/COMPLETE.json')
        assert validation['passed'] and validation['validation_only']
        for name, expected in validation['files'].items():
            assert sha(root / 'gpu_validation' / name) == expected
        while True:
            parent = read(cfg['parent_status'])
            if parent['status'] in cfg['parent_success_states']:
                completion = read(cfg['parent_completion'])
                assert completion['passed']
                assert sha(Path(cfg['parent_completion']).parent / 'SUMMARY.json') == completion['summary_sha256']
                assert sha(Path(cfg['parent_completion']).parent / 'CASES.jsonl') == completion['cases_sha256']
                break
            assert parent['status'] not in cfg['parent_failure_states'], 'Earlier timing needs attention'
            identity = process(read(cfg['parent_launch'])['pid'])
            if identity is None:
                parent = read(cfg['parent_status'])
                assert parent['status'] in cfg['parent_success_states'], 'Earlier timing supervisor exited'
                continue
            expected = read(Path(cfg['provenance_root']) / 'FREEZE.json')['parent_identity']
            assert identity['command'] == expected['command'] and identity['start_ticks'] == expected['start_ticks']
            save('waiting_for_prior_timing', parent_status=parent['status'])
            time.sleep(cfg['poll_seconds'])
        while True:
            info = inventory()[cfg['physical_gpu']]
            if not info['process_memory'] and info['total'] - info['used'] >= cfg['minimum_free_mib']:
                break
            save('waiting_for_empty_gpu7')
            time.sleep(cfg['poll_seconds'])
        verify_cost(cfg, study)
        command = [base['python'], cfg['source'], '--config', path, '--mode', 'timing']
        with (root / 'TIMING.log').open('x') as log:
            child = subprocess.Popen(command, env=environment(study, base, cfg['physical_gpu']),
                cwd=study['working_directory'], stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                start_new_session=True)
        save('timing_running', pid=child.pid, command=command)
        foreign = []
        while child.poll() is None:
            info = inventory()[cfg['physical_gpu']]
            others = [pid for pid in info['process_memory'] if pid != child.pid]
            if others:
                foreign.append(dict(utc=now(), pids=others))
            time.sleep(cfg['poll_seconds'])
        assert child.returncode == 0, f'Timing child exit {child.returncode}'
        complete = read(root / 'timing/COMPLETE.json')
        assert complete['passed'] and not complete['validation_only']
        for name, expected in complete['files'].items():
            assert sha(root / 'timing' / name) == expected
        save('completed_with_contention' if foreign or complete['observed_contention'] else 'completed',
             completion=complete, coordinator_contention=foreign)
    except Exception as error:
        save('needs_attention', error=f'{type(error).__name__}: {error}', child_pid=None if child is None else child.pid)
        return 1
    return 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--mode', required=True, choices=['prepare', 'validate', 'launch', 'supervise', 'timing'])
    args = parser.parse_args()
    cfg, study, base, tensor_cfg = configs(args.config)
    if args.mode == 'prepare':
        prepare(args.config, cfg, study)
    elif args.mode in ['validate', 'timing']:
        collect(cfg, study, base, tensor_cfg, args.mode == 'validate')
    elif args.mode == 'supervise':
        sys.exit(supervise(args.config, cfg, study, base))
    else:
        verify_cost(cfg, study)
        root = Path(cfg['output_root'])
        assert not (root / 'LAUNCH.json').exists()
        command = [base['python'], cfg['source'], '--config', args.config, '--mode', 'supervise']
        with (root / 'COORDINATOR.log').open('x') as log:
            child = subprocess.Popen(command, env=environment(study, base), cwd=study['working_directory'],
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        write_new(root / 'LAUNCH.json', dict(pid=child.pid, command=command, launched_utc=now()))
        print(json.dumps(dict(pid=child.pid, waiting_for='prior_GPU7_timing')), flush=True)


if __name__ == '__main__':
    main()
