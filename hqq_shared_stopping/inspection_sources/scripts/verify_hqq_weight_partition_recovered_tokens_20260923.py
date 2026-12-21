from weight_recovery_records_20260923 import validate as validate_recovery, folder as recovered_folder
"""CPU-only audit of token decoding and checkpoint weight identity after completion."""
import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path

import torch
import yaml
from huggingface_hub import snapshot_download
from safetensors import safe_open
from transformers import AutoTokenizer, GenerationConfig


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    ap.add_argument('--recovery', required=True)
    ap.add_argument('--analysis', required=True)
    ap.add_argument('--output', required=True)
    args = ap.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    recovery = validate_recovery(args.recovery,args.config)
    analysis = json.loads((Path(args.analysis) / 'CHECK.json').read_text())
    assert analysis['passed'] and analysis['config_sha256'] == sha(args.config)
    base = yaml.safe_load(Path(cfg['base_config']).read_text())
    specs = yaml.safe_load(Path(base['model_source_config']).read_text())['models']
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(base['torch_threads'])
    checked = {}
    for name in cfg['resources']:
        spec = specs[name]
        snapshot = Path(snapshot_download(spec['name'], revision=spec['revision'], local_files_only=True))
        assert snapshot.name == spec['revision']
        tok = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
        gen = GenerationConfig.from_pretrained(snapshot, local_files_only=True)
        eos = gen.eos_token_id
        eos = set(eos if isinstance(eos, list) else [eos])
        folder = recovered_folder(cfg,name,recovery)
        rows = list(map(json.loads, (folder / 'CALLS.jsonl').read_text().splitlines()))
        answers = 0
        for row in rows:
            for answer in row['outputs']:
                ids = answer['ids']
                assert 0 < len(ids) <= row['plan']['max_new_tokens']
                assert all(t not in eos for t in ids[:-1])
                assert answer['text'] == tok.decode(ids, skip_special_tokens=True).strip()
                assert answer['finish_reason'] == ('eos' if ids[-1] in eos else 'length')
                if answer['finish_reason'] == 'length':
                    assert len(ids) == row['plan']['max_new_tokens']
                answers += 1
        assert answers == sum(cfg['question_counts'].values())*len(cfg['methods'])
        original = json.loads((folder / 'ORIGINAL_WEIGHTS.json').read_text())
        index = json.loads((snapshot / 'model.safetensors.index.json').read_text())['weight_map']
        with ExitStack() as stack:
            readers = {f: stack.enter_context(safe_open(snapshot / f, framework='pt', device='cpu'))
                       for f in {index[n + '.weight'] for n in original}}
            for name_in_model, record in original.items():
                key = name_in_model + '.weight'
                weight = readers[index[key]].get_tensor(key).to(getattr(torch,base['dtype']))
                assert list(weight.shape) == record['shape'] and str(weight.dtype) == record['dtype']
                actual = hashlib.sha256(weight.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
                assert actual == record['sha256'], key
                del weight
        checked[name] = {'answers': answers, 'checkpoint_weight_matrices': len(original),
                         'model': spec['name'], 'revision': spec['revision'],
                         'raw_sha256': sha(folder / 'CALLS.jsonl'), 'token_text_eos_all_exact': True,
                         'all_original_weight_hashes_match_checkpoint': True, 'checkpoint_load_dtype':base['dtype']}
        print(json.dumps({name: checked[name]}), flush=True)
    result = {'passed': True, 'checks': checked, 'config_sha256': sha(args.config),
              'source_sha256': sha(__file__), 'analysis_check_sha256': sha(Path(args.analysis) / 'CHECK.json'),
              'scope': 'Original checkpoint identity and stored token/text/EOS audit; not repeated model inference.'}
    (out / 'CHECK.json').write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
