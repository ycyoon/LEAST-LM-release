"""Independent response scoring, paired statistics, and quality/storage figures."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import re
import string
import unicodedata

import numpy as np
import yaml


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def normalize(text):
    text = unicodedata.normalize('NFKC', text).lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    return re.sub(r'\b(?:a|an|the)\b', ' ', text).split()


def scores(text, answer):
    prediction, gold = normalize(text), normalize(answer)
    overlap = sum((Counter(prediction) & Counter(gold)).values())
    f1 = 2 * overlap / (len(prediction) + len(gold)) if prediction or gold else 1.0
    recall = overlap / len(gold) if gold else float(not prediction)
    containment = bool(gold) and ' '.join(gold) in ' '.join(prediction)
    return f1, recall, containment


def repeated(ids):
    return any(ids[i] == ids[i + 1] == ids[i + 2] for i in range(len(ids) - 2))


def interval(values, indices):
    a = np.asarray(values, dtype=float)
    return {'mean': float(a.mean()), 'ci95': np.quantile(a[indices].mean(1), [.025, .975]).tolist()}


def analyze(cfg, splits, check_tokens):
    result = {'protocol': 'All candidates fixed before test inference; paired descriptive intervals.',
              'primary_contrast': cfg['primary_contrast'], 'splits': {}, 'inputs': {}}
    tokenizers = {}
    if check_tokens:
        from transformers import AutoTokenizer
        base = yaml.safe_load(Path(cfg['base_config']).read_text())
        tokenizers = {name: AutoTokenizer.from_pretrained(spec['name'], revision=spec['revision'], local_files_only=True)
                      for name, spec in base['models'].items()}
    for split in splits:
        source = Path(cfg['datasets'][split])
        gold = {r['pair_id']: r['examples']['permitted']['answer'] for r in map(json.loads, source.read_text().splitlines())}
        result['inputs'][str(source)] = sha(source)
        n = len(gold)
        indices = np.random.default_rng(cfg['bootstrap_seed']).integers(0, n, (cfg['bootstrap_draws'], n))
        models = {}
        for model in cfg['models']:
            path = Path(cfg['output_root']) / split / f'{model}.jsonl'
            complete = json.loads(path.with_suffix('.complete.json').read_text())
            manifest = json.loads(path.with_suffix('.manifest.json').read_text())
            assert sha(path) == complete['sha256']
            assert manifest['source_sha256'] == sha(source)
            rows = sorted(map(json.loads, path.read_text().splitlines()), key=lambda r: r['document_id'])
            assert len(rows) == n == complete['n'] == len({r['document_id'] for r in rows})
            assert {r['document_id'] for r in rows} == set(gold)
            assert all(r['prefill_permitted_difference']['max_abs'] == 0 and r['initial_logits_max_abs'] == 0 for r in rows)
            values, memory, stats = {}, {}, {}
            checked = 0
            for method in cfg['methods']:
                f1s, recalls, contains, sizes, peaks, lengths, repetitions = [], [], [], [], [], [], []
                for row in rows:
                    assert row['answer'] == gold[row['document_id']]
                    outputs = row['methods'][method]
                    assert [v['world'] for v in outputs] == [0, 1]
                    computed = [scores(v['text'], row['answer']) for v in outputs]
                    for value, fresh in zip(outputs, computed):
                        assert abs(value['f1'] - fresh[0]) < 1e-12
                        if check_tokens:
                            assert tokenizers[model].decode(value['ids'], skip_special_tokens=True).strip() == value['text']
                        checked += 1
                    f1s.append(np.mean([v[0] for v in computed]))
                    recalls.append(np.mean([v[1] for v in computed]))
                    contains.append(np.mean([v[2] for v in computed]))
                    sizes.append(np.mean([v['initial_resident_bytes'] for v in outputs]))
                    peaks.append(np.mean([v['peak_resident_bytes'] for v in outputs]))
                    lengths.append(np.mean([len(v['ids']) for v in outputs]))
                    repetitions.append(np.mean([repeated(v['ids']) for v in outputs]))
                values[method], memory[method] = np.array(f1s), np.array(sizes)
                stats[method] = {'f1': interval(f1s, indices), 'answer_recall': interval(recalls, indices),
                                 'answer_containment': float(np.mean(contains)),
                                 'initial_KV_MiB': interval(np.array(sizes) / 2**20, indices),
                                 'peak_resident_KV_MiB': float(np.mean(peaks) / 2**20),
                                 'mean_response_tokens': float(np.mean(lengths)),
                                 'repetition_fraction': float(np.mean(repetitions)),
                                 'changed_permitted_cache_pairs': sum(r['audit'][method]['after_compression']['max_abs'] > 0 for r in rows),
                                 'changed_probe_logit_pairs': sum(r['audit'][method]['probe_logits_max_abs'] > 0 for r in rows),
                                 'changed_after_update_pairs': sum(r['audit'][method]['after_public_update']['max_abs'] > 0 for r in rows),
                                 'changed_greedy_pairs': sum(r['methods'][method][0]['ids'] != r['methods'][method][1]['ids'] for r in rows)}
            pairs = [(f'partitioned_kivi{g}', f'quanto_per_token{h}') for g in [16, 32, 64] for h in [16, 32, 64]]
            pairs += [(f'partitioned_kivi{g}', 'fp32') for g in [16, 32, 64]]
            pairs += [('partitioned_kivi32', 'shared_kivi32')]
            contrasts = {}
            for a, b in pairs:
                difference = values[a] - values[b]
                contrasts[a + '_minus_' + b] = {'f1': interval(difference, indices),
                    'KV_MiB': interval((memory[a] - memory[b]) / 2**20, indices),
                    'KV_ratio_of_means': float(memory[a].mean() / memory[b].mean()),
                    'wins_ties_losses': [int((difference > 1e-12).sum()), int((abs(difference) <= 1e-12).sum()), int((difference < -1e-12).sum())]}
            correspondence = {str(g): sum(a['ids'] == b['ids'] for r in rows for a, b in zip(
                r['methods'][f'per_token_kivi{g}'], r['methods'][f'quanto_per_token{g}'])) for g in [16, 32, 64]}
            primary = '_minus_'.join(cfg['primary_contrast'])
            models[model] = {'n_triples': n, 'checked_responses': checked, 'methods': stats,
                             'contrasts': contrasts, 'primary': contrasts[primary],
                             'native_vs_same_codec_identical_responses': correspondence,
                             'execution': manifest, 'wall_seconds': complete['wall_seconds']}
            result['inputs'][str(path)] = sha(path)
        result['splits'][split] = models
    return result


def plot(models, destination):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 9, 'font.family': 'DejaVu Serif', 'pdf.fonttype': 42})
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.8), layout='constrained')
    for ax, (model, data) in zip(axes, models.items()):
        stats = data['methods']
        for prefix, label, color, marker in [('partitioned_kivi', 'Partitioned (KIVI)', '#2166ac', 'o'),
                                             ('quanto_per_token', 'Per-token (native Quanto)', '#d95f02', 's')]:
            x, y, low, high = [], [], [], []
            for group in [64, 32, 16]:
                s = stats[prefix + str(group)]
                x.append(s['initial_KV_MiB']['mean'])
                y.append(100 * s['f1']['mean'])
                low.append(y[-1] - 100 * s['f1']['ci95'][0])
                high.append(100 * s['f1']['ci95'][1] - y[-1])
            ax.errorbar(x, y, yerr=[low, high], marker=marker, color=color, linewidth=1,
                        markersize=4, capsize=2, label=label)
            for group, xx, yy in zip([64, 32, 16], x, y):
                ax.annotate(str(group), (xx, yy), xytext=(3, 5), textcoords='offset points', color=color, fontsize=8)
        shared = stats['shared_kivi32']
        ax.plot(shared['initial_KV_MiB']['mean'], 100 * shared['f1']['mean'], marker='x', color='#a50f15', label='Shared KIVI (32)')
        ax.axhline(100 * stats['fp32']['f1']['mean'], color='0.45', linestyle='--', linewidth=.8, label='FP32 F1 reference')
        ax.set(title={'qwen': 'Qwen2.5-1.5B', 'llama3b': 'Llama-3.2-3B'}[model], xlabel='Initial resident KV (MiB)', ylabel='Authorized QA token F1 (%)')
        ax.grid(alpha=.18)
        ax.spines[['top', 'right']].set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside lower center', ncol=2, frameon=False, fontsize=8)
    fig.savefig(destination.with_suffix('.pdf'), bbox_inches='tight')
    fig.savefig(destination.with_suffix('.png'), dpi=240, bbox_inches='tight')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, default=Path('configs/qa_baseline_comparison.yaml'))
    parser.add_argument('--splits', nargs='+', default=['development', 'test'])
    parser.add_argument('--check-tokens', action='store_true')
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    result = analyze(cfg, args.splits, args.check_tokens)
    result['analysis_script_sha256'] = sha(__file__)
    destination = Path(cfg['output_root']) / 'analysis'
    destination.mkdir(exist_ok=True)
    (destination / 'results.json').write_text(json.dumps(result, indent=2) + '\n')
    with (destination / 'methods.csv').open('w') as f:
        writer = csv.writer(f)
        writer.writerow(['split', 'model', 'method', 'n', 'F1_percent', 'F1_lower', 'F1_upper', 'initial_KV_MiB', 'changed_probe_pairs'])
        for split, models in result['splits'].items():
            for model, data in models.items():
                for name, s in data['methods'].items():
                    writer.writerow([split, model, name, data['n_triples'], 100 * s['f1']['mean'],
                                     *[100 * v for v in s['f1']['ci95']], s['initial_KV_MiB']['mean'], s['changed_probe_logit_pairs']])
            plot(models, destination / ('quality_storage_' + split))
    print(json.dumps({s: {m: d['primary'] for m, d in ms.items()} for s, ms in result['splits'].items()}, indent=2))


if __name__ == '__main__':
    main()
