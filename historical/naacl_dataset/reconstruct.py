"""Verify and reconstruct the manuscript's evaluation inputs without a GPU."""
import argparse
from collections import Counter
from dataclasses import asdict
import functools
import hashlib
import json
from pathlib import Path
import tarfile
import tempfile
import urllib.request

import reference_builders as ref

ROOT = Path(__file__).resolve().parent


def read(name):
    return json.loads((ROOT / name).read_text())


def rows(name):
    return [json.loads(line) for line in (ROOT / name).read_text().splitlines()]


def payload(values, unicode=False):
    return ''.join(json.dumps(v, ensure_ascii=not unicode) + '\n' for v in values).encode()


def check_bytes(name, value):
    if (ROOT / name).read_bytes() != value:
        raise ValueError(f'Reconstruction differs: {name}')


def verify():
    lines = (ROOT / 'SHA256SUMS').read_text().splitlines()
    for line in lines:
        expected, name = line.split('  ', 1)
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f'Checksum mismatch: {name}')
    qa = rows('data/qasper_packets.jsonl')
    specs = read('recipes/qasper.json')['specs']
    ids = [s[k]['paper_id'] for s in specs for k in ['permitted', 'restricted']]
    ids += [s['donor_id'] for s in specs]
    assert len(qa) == len(specs) == 64 and len(set(ids)) == 192
    observer = rows('data/observer_records.jsonl')
    assert Counter(r['split'] for r in observer) == {'calibration': 96, 'test': 192}
    assert len({r['record_id'] for r in observer}) == 288
    assert len({s for r in observer for s in r['private_codes']}) == 576
    for r in observer + rows('data/quanto_records.jsonl'):
        a, b = [code.split() for code in r['private_codes']]
        assert len(a) == len(b) == 8 and a[1:] == b[1:]
        assert 0 <= int(a[0]) < 5 <= int(b[0]) <= 9
    quanto = rows('data/quanto_records.jsonl')
    assert len(quanto) == 48 and len({r['base_id'] for r in quanto}) == 24
    assert Counter(r['offset'] for r in quanto) == {0: 24, 16: 24}
    assert not {r['record_id'] for r in observer} & {r['record_id'] for r in quanto}
    def pair(a, b, id_key='input_ids', auth_key='token_authorized'):
        assert a[auth_key] == b[auth_key] and len(a[id_key]) == len(b[id_key])
        changed = [i for i, (x, y) in enumerate(zip(a[id_key], b[id_key])) if x != y]
        assert changed and all(not a[auth_key][i] for i in changed)
        return len(a[id_key])
    compiled_count = 0
    for name, expected in [('qa_inputs.json', 64), ('observer_inputs.json', 864), ('quanto_inputs.json', 48)]:
        compiled = read('data/' + name)
        assert set(compiled) == {'qwen', 'llama3b'}
        for values in compiled.values():
            assert len(values) == expected
            for r in values:
                a, b = r['plans']
                pair(a, b)
                assert a['compact_position_ids'] == b['compact_position_ids']
                if name == 'quanto_inputs.json':
                    hidden = a['hidden_token_indices']
                    assert len(a['input_ids']) % 32 == len(hidden) % 32 == 0
                    assert hidden[0] % 32 == int(r['pair_id'].rsplit('offset', 1)[1])
                compiled_count += 1
    rolling = rows('data/rolling_inputs.jsonl')
    assert len(rolling) == 4
    for r in rolling:
        assert pair(*r['worlds'], id_key='ids', auth_key='auth') == r['target_length']
        assert r['target_length'] in [4093, 8191] and len(r['continuation']) == 384
        assert r['worlds'][0]['positions'] == r['worlds'][1]['positions']
    return {'checksummed_files': len(lines), 'qasper_packets': 64, 'distinct_papers': 192,
            'observer_pairs': {'calibration': 96, 'test': 192}, 'quanto_records': 24,
            'quanto_layouts': 48, 'compiled_pairs': compiled_count, 'rolling_cases': 4}


def synthetic():
    cfg = read('configs/observer.json')
    values = ref.make_rows(cfg)
    for r in values:
        r['pair_id'] = 'quant-' + r['pair_id']
    check_bytes('data/observer_records.jsonl', payload(values))
    cfg = read('configs/quanto.json')
    values = []
    for r in ref.make_rows(cfg):
        for offset in cfg['offsets']:
            values.append({**r, 'pair_id': r['pair_id'].replace('observer-', 'quanto-') + f'-offset{offset}',
                           'base_id': r['pair_id'], 'offset': offset})
    check_bytes('data/quanto_records.jsonl', payload(values))
    return {'synthetic_records_reconstructed_exactly': True}


def qasper(archive):
    cfg = read('configs/kivi_qa.json')
    recipe = read('recipes/qasper.json')
    with tempfile.TemporaryDirectory(prefix='qasper-reconstruction-') as tmp:
        if archive is None:
            archive = Path(tmp) / 'qasper.tgz'
            with urllib.request.urlopen(cfg['source_url'], timeout=60) as response:
                archive.write_bytes(response.read())
        if hashlib.sha256(archive.read_bytes()).hexdigest() != cfg['source_archive_sha256']:
            raise ValueError('Upstream QASPER archive checksum mismatch')
        with tarfile.open(archive) as tar:
            members = [m for m in tar.getmembers() if Path(m.name).name == cfg['source_member']]
            assert len(members) == 1
            source = tar.extractfile(members[0]).read()
        assert hashlib.sha256(source).hexdigest() == recipe['source_sha256']
        papers = json.loads(source)
        values = [ref.materialize(spec, papers, cfg) for spec in recipe['specs']]
        check_bytes('data/qasper_packets.jsonl', payload(values, unicode=True))
    return {'qasper_packets_reconstructed_exactly': 64, 'official_split': recipe['official_split']}


def token_inputs(download, write_missing):
    from transformers import AutoTokenizer, PreTrainedTokenizerBase
    original = PreTrainedTokenizerBase.apply_chat_template
    @functools.wraps(original)
    def fixed_date(self, *args, **kwargs):
        kwargs['date_string'] = '08 Sep 2026'
        return original(self, *args, **kwargs)
    PreTrainedTokenizerBase.apply_chat_template = fixed_date
    cache = {}
    def tokenizer(model):
        key = (model['name'], model['revision'])
        if key not in cache:
            cache[key] = AutoTokenizer.from_pretrained(*key[:1], revision=key[1],
                                                       local_files_only=not download)
        return cache[key]
    def compare_or_write(name, value):
        target = ROOT / name
        if target.exists():
            check_bytes(name, value)
        elif write_missing:
            target.write_bytes(value)
        else:
            raise FileNotFoundError(target)
    result = {}
    qa_cfg = read('configs/kivi_qa.json')
    qa_rows = rows('data/qasper_packets.jsonl')
    compiled = {}
    for key, model in qa_cfg['models'].items():
        tok = tokenizer(model)
        compiler = ref.SegmentedPromptCompiler(tok, qa_cfg['max_prompt_tokens'])
        entries = []
        for row in qa_rows:
            plan = ref.compile_prompt(compiler, tok, row['examples']['permitted'], qa_cfg['templates'][row['template']])
            other = ref.counterfactual(plan, tok.encode(row['donor_text'], add_special_tokens=False))
            probe = tok.encode(qa_cfg['fixed_prefix'], add_special_tokens=False)
            assert len(probe) == 1
            entries.append({'pair_id': row['pair_id'], 'plans': [asdict(plan), asdict(other)],
                            'public_probe_ids': probe})
        compiled[key] = entries
    compare_or_write('data/qa_inputs.json', (json.dumps(compiled) + '\n').encode())
    result['qa_pairs_per_model'] = 64
    for study, filename in [('observer', 'observer'), ('quanto', 'quanto')]:
        cfg = read('configs/' + study + '.json')
        compiled = {}
        for key, model in cfg['models'].items():
            tok = tokenizer(model)
            compiler = ref.SegmentedPromptCompiler(tok, cfg['max_prompt_tokens'])
            entries = []
            for row in rows('data/' + filename + '_records.jsonl'):
                for query in range(len(cfg['questions'])):
                    plans = ref.plans(row, query, compiler, tok, cfg) if study == 'observer' else ref.paired_plans(row, compiler, tok, cfg)
                    entry = {'pair_id': row['pair_id'], 'plans': [asdict(p) for p in plans]}
                    if study == 'observer':
                        entry['query_index'] = query
                    entries.append(entry)
            compiled[key] = entries
        # Preserve the original Quanto file's formatting; compact new exports.
        indent = 2 if study == 'quanto' else None
        compare_or_write('data/' + filename + '_inputs.json', (json.dumps(compiled, indent=indent) + '\n').encode())
        result[study + '_paired_inputs_per_model'] = len(entries)
    rolling_cfg = read('configs/kivi_rolling.json')
    # Supply only portable file paths to the unchanged rolling input builder.
    with tempfile.TemporaryDirectory(prefix='rolling-reconstruction-') as tmp:
        config = Path(tmp) / 'qa.json'
        config.write_text(json.dumps({**qa_cfg, 'source': str(ROOT / 'data/qasper_packets.jsonl')}))
        rolling_cfg['qa_config'] = str(config)
        inputs = ref.build_inputs(rolling_cfg, tokenizer(rolling_cfg['model']))
    check_bytes('data/rolling_inputs.jsonl', payload(inputs))
    result['rolling_inputs_reconstructed_exactly'] = 4
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=['verify', 'synthetic', 'qasper', 'tokens'])
    p.add_argument('--archive', type=Path, help='Use a local original QASPER .tgz instead of downloading it')
    p.add_argument('--download-tokenizers', action='store_true', help='Allow official tokenizer downloads; no model weights')
    p.add_argument('--write-missing', action='store_true', help='Release preparation only: create absent compiled files')
    a = p.parse_args()
    if a.command == 'verify': result = verify()
    elif a.command == 'synthetic': result = synthetic()
    elif a.command == 'qasper': result = qasper(a.archive)
    else: result = token_inputs(a.download_tokenizers, a.write_missing)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
