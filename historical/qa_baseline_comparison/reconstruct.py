"""Verify, reconstruct, and check the portable QA comparison inputs."""
import argparse
import hashlib
import json
from pathlib import Path
import tarfile
from urllib.request import urlopen


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify(root):
    entries = (root / 'SHA256SUMS').read_text().splitlines()
    for line in entries:
        digest, relative = line.split('  ', 1)
        path = (root / relative).resolve()
        assert path.is_relative_to(root.resolve()), relative
        assert sha(path) == digest, relative
    print(f'Verified {len(entries)} release files.')


def load_papers(root, cache, download):
    cache.mkdir(parents=True, exist_ok=True)
    papers = {}
    for archive in json.loads((root / 'archives.json').read_text()):
        path = cache / archive['url'].rsplit('/', 1)[-1]
        if not path.exists():
            if not download:
                raise FileNotFoundError(f'{path}: copy the official archive here or pass --download')
            temporary = path.with_suffix(path.suffix + '.partial')
            with urlopen(archive['url'], timeout=120) as response, temporary.open('wb') as out:
                while block := response.read(1024 * 1024):
                    out.write(block)
            assert sha(temporary) == archive['sha256'], str(temporary)
            temporary.replace(path)
        assert sha(path) == archive['sha256'], str(path)
        with tarfile.open(path, 'r:gz') as tar:
            for name in archive['members']:
                member = tar.extractfile(name)
                assert member is not None
                incoming = json.load(member)
                assert not (set(papers) & set(incoming)), 'Duplicate paper IDs across source files'
                papers.update(incoming)
    return papers


def data(root, cache, download):
    from reference import materialize
    papers = load_papers(root, cache, download)
    for split, seed in [('development', 310908), ('test', 340910)]:
        recipe = json.loads((root / 'recipes' / f'{split}.json').read_text())
        rows = [materialize(spec, papers, {'seed': seed, 'restricted_fraction': .5})
                for spec in recipe['specs']]
        payload = ''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows).encode()
        digest = hashlib.sha256(payload).hexdigest()
        assert digest == recipe['data_sha256'] == sha(root / 'data' / f'{split}.jsonl'), split
        print(f'{split}: reconstructed {len(rows)} triples byte-for-byte, SHA256 {digest}')


def selection(root, cache, download):
    import yaml
    from transformers import AutoTokenizer
    from reference import (SegmentedPromptCompiler, bind_date, candidate, compile_prompt,
                           contains_answer, digest, fingerprint, materialize, paragraphs, public_policy)
    papers = load_papers(root, cache, download)
    cfg = yaml.safe_load((root / 'configs/selection.yaml').read_text())
    ledger = json.loads((root / 'recipes/prior_use_ledger.json').read_text())
    used = set(ledger['paper_ids']) | set(ledger['question_ids'])
    seen_texts = set(ledger['long_paragraph_sha256'])
    eligible, untouched = {True: [], False: []}, []
    for paper_id in sorted(papers, key=lambda p: digest([cfg['seed'], 'paper-order', p])):
        paper = papers[paper_id]
        if paper_id in used or any(q['question_id'] in used for q in paper['qas']):
            continue
        if any(len(p['text']) >= cfg['fingerprint_min_chars'] and fingerprint(p['text']) in seen_texts
               for p in paragraphs(paper)):
            continue
        untouched.append(paper_id)
        permission = public_policy(paper_id, cfg)
        choice = candidate(paper_id, paper, cfg)
        if choice:
            eligible[permission].append(choice)
    bind_date(cfg['date_string'])
    tokenizers = [AutoTokenizer.from_pretrained(m['name'], revision=m['revision'], local_files_only=not download)
                  for m in cfg['models'].values()]
    compilers = [SegmentedPromptCompiler(t, cfg['max_prompt_tokens']) for t in tokenizers]
    eligible_ids = {c['paper_id'] for group in eligible.values() for c in group}
    donor_pool = [p for p in untouched if p not in eligible_ids]
    specs, rows, taken = [], [], set()
    for hidden, public in zip(eligible[False], eligible[True]):
        if len(rows) >= cfg['max_pairs']:
            break
        donor = next((p for p in donor_pool if p not in taken), None)
        assert donor is not None
        i = len(rows)
        spec = {'pair_id': f'baseline-test-{i:04d}', 'restricted': hidden, 'permitted': public,
                'donor_id': donor, 'template': i % 2, 'restricted_first': (i // 2) % 2 == 0}
        row = materialize(spec, papers, cfg)
        ex = row['examples']['restricted']
        visible = ' '.join(p['text'] for p in ex['paragraphs'] if p['authorized'])
        if contains_answer(visible + ' ' + row['examples']['permitted']['question'], ex['answer']):
            continue
        try:
            for example in row['examples'].values():
                for tok, compiler in zip(tokenizers, compilers):
                    compile_prompt(compiler, tok, example, cfg['templates'][row['template']])
        except ValueError:
            continue
        rows.append(row)
        specs.append(spec)
        taken.update([hidden['paper_id'], public['paper_id'], donor])
    recipe = json.loads((root / 'recipes/test.json').read_text())
    assert specs == recipe['specs']
    payload = ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows).encode()
    assert hashlib.sha256(payload).hexdigest() == recipe['data_sha256']
    print(f'Repeated test selection from source corpus and prior-use ledger: all {len(specs)} triples match.')


def tokens(root, models, download):
    import yaml
    from transformers import AutoTokenizer
    from reference import SegmentedPromptCompiler, bind_date, compile_prompt, counterfactual
    base = yaml.safe_load((root / 'configs/base.yaml').read_text())
    bind_date(base['date_string'])
    for model in models:
        spec = base['models'][model]
        tok = AutoTokenizer.from_pretrained(spec['name'], revision=spec['revision'], local_files_only=not download)
        compiler = SegmentedPromptCompiler(tok, base['max_prompt_tokens'])
        for split in ['development', 'test']:
            rows = list(map(json.loads, (root / 'data' / f'{split}.jsonl').read_text().splitlines()))
            path = root / 'recorded' / split / f'{model}.jsonl'
            recorded = {r['document_id']: r for r in map(json.loads, path.read_text().splitlines())} if path.exists() else {}
            for row in rows:
                plan = compile_prompt(compiler, tok, row['examples']['permitted'], base['templates'][row['template']])
                replacement = counterfactual(plan, tok.encode(row['donor_text'], add_special_tokens=False))
                assert replacement.visible_view_hash() == plan.visible_view_hash()
                assert len(replacement.input_ids) == len(plan.input_ids)
                if recorded:
                    r = recorded[row['pair_id']]
                    assert r['visible_view_hash'] == plan.visible_view_hash()
                    assert r['prompt_tokens'] == len(plan.input_ids)
                    assert r['permitted_tokens'] == len(plan.visible_token_indices)
            suffix = ' and matched recorded input hashes/lengths' if recorded else ''
            print(f'{model} {split}: compiled {len(rows) * 2} requests{suffix}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['verify', 'data', 'selection', 'tokens'])
    parser.add_argument('--archive-dir', type=Path, default=Path('sources'))
    parser.add_argument('--download', action='store_true', help='Download missing official archives or tokenizers')
    parser.add_argument('--models', nargs='+', choices=['qwen', 'llama3b'], default=['qwen', 'llama3b'])
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    if args.command == 'verify':
        verify(root)
    elif args.command == 'data':
        data(root, args.archive_dir, args.download)
    elif args.command == 'selection':
        selection(root, args.archive_dir, args.download)
    else:
        tokens(root, args.models, args.download)


if __name__ == '__main__':
    main()
