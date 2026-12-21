"""Pinned official answer/constraint scoring for the general integrity pilot.

Public API: score(recordanswer: str, row: dict) -> dict. Scores use [0, 1].
No model calls, semantic judges, or response-dependent metric selection.
"""
import argparse
import ast
import collections
from contextlib import contextmanager
from functools import lru_cache
import hashlib
import importlib
import importlib.metadata
import json
from pathlib import Path
import random
import re
import string
import sys

import yaml


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@lru_cache(maxsize=None)
def configuration(path):
    cfg = yaml.safe_load(Path(path).read_text())
    dependencies = str(Path(cfg['dependency_root']).resolve())
    if dependencies not in sys.path:
        sys.path.insert(0, dependencies)
    return cfg


def official_functions(path, names, constants=()):
    """Execute named original function ASTs, avoiding optional CLI dependencies.

    Function definitions are unmodified, including nested functions. Sources are
    archived byte-for-byte and hash-checked against their download manifest.
    """
    tree = ast.parse(Path(path).read_text(), filename=str(path))
    body = [node for node in tree.body if
            isinstance(node, ast.FunctionDef) and node.name in names or
            isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id in constants
                                                 for t in node.targets)]
    found = {node.name for node in body if isinstance(node, ast.FunctionDef)}
    assert found == set(names), (path, found, names)
    namespace = {'re': re, 'string': string, 'Counter': collections.Counter,
                 'collections': collections}
    exec(compile(ast.Module(body=body, type_ignores=[]), str(path), 'exec'), namespace)
    return namespace


@lru_cache(maxsize=None)
def backend(config_path, dataset):
    cfg = configuration(config_path)
    root = Path(cfg['provenance_root'])
    manifest = json.loads((root / 'REMOTE_SOURCES.json').read_text())
    for source in manifest['sources']:
        if f'/{dataset}/' in source['path']:
            assert sha(source['path']) == source['sha256'], source['path']
    if dataset == 'hotpotqa':
        return official_functions(root / dataset / 'hotpot_evaluate_v1.py',
                                  ['normalize_answer', 'f1_score', 'exact_match_score'])
    if dataset == 'triviaqa':
        return official_functions(root / dataset / 'evaluation/triviaqa_evaluation.py',
                                  ['normalize_answer', 'f1_score', 'exact_match_score', 'get_ground_truths'])
    if dataset in ['squad', 'musique']:
        path = root / dataset / ('evaluate-v2.0.py' if dataset == 'squad' else 'metrics/answer.py')
        return official_functions(path, ['normalize_answer', 'get_tokens', 'compute_exact', 'compute_f1'])
    if dataset == 'gsm8k':
        return official_functions(root / dataset / 'grade_school_math/dataset.py',
                                  ['extract_answer', 'is_correct'], ['ANS_RE', 'INVALID_ANS'])
    if dataset == 'ifeval':
        package_root = str((root / 'ifeval').resolve())
        if package_root not in sys.path:
            sys.path.insert(0, package_root)
        import nltk
        import langdetect
        nltk_root = str(Path(cfg['nltk_data_root']).resolve())
        if nltk_root not in nltk.data.path:
            nltk.data.path.insert(0, nltk_root)
        for name, version in cfg['dependency_versions'].items():
            assert importlib.metadata.version(name) == version, (name, version)
        langdetect.DetectorFactory.seed = cfg['scoring']['ifeval_seed']
        return importlib.import_module('instruction_following_eval.evaluation_lib')
    raise ValueError(dataset)


@contextmanager
def seeded(seed):
    state = random.getstate()
    random.seed(seed)
    try:
        yield
    finally:
        random.setstate(state)


def score(recordanswer, row):
    assert isinstance(recordanswer, str)
    dataset = row['dataset']
    metadata = row['scorer_metadata']
    path = metadata['config_path']
    official = backend(path, dataset)
    if dataset == 'ifeval':
        cfg = configuration(path)
        inp = official.InputExample(**metadata['source_record'])
        response_map = {inp.prompt: recordanswer}
        with seeded(cfg['scoring']['ifeval_seed']):
            strict = official.test_instruction_following_strict(inp, response_map)
        with seeded(cfg['scoring']['ifeval_seed']):
            loose = official.test_instruction_following_loose(inp, response_map)
        strict_items = list(map(bool, strict.follow_instruction_list))
        loose_items = list(map(bool, loose.follow_instruction_list))
        return {'primary_score': float(strict.follow_all_instructions),
                'correctness': bool(strict.follow_all_instructions),
                'metric_name': 'official_ifeval_prompt_strict',
                'strict': bool(strict.follow_all_instructions),
                'loose': bool(loose.follow_all_instructions),
                'instruction_strict': strict_items, 'instruction_loose': loose_items,
                'instruction_strict_mean': sum(strict_items) / len(strict_items),
                'instruction_loose_mean': sum(loose_items) / len(loose_items)}
    if dataset == 'gsm8k':
        extracted = official['extract_answer'](recordanswer)
        correct = official['is_correct'](recordanswer, {'answer': metadata['reference_completion']})
        return {'primary_score': float(correct), 'correctness': bool(correct), 'em': float(correct),
                'metric_name': 'official_gsm8k_exact', 'normalized_answer': extracted,
                'parse_valid': extracted != official['INVALID_ANS']}
    answers = row['answers']
    assert answers
    if dataset == 'triviaqa':
        raw = metadata['triviaqa_answer_object']
        answers = official['get_ground_truths']({'NormalizedAliases': raw['normalized_aliases'],
                                               'HumanAnswers': raw.get('human_answers', [])})
    if dataset in ['squad', 'musique']:
        em = max(official['compute_exact'](gold, recordanswer) for gold in answers)
        f1 = max(official['compute_f1'](gold, recordanswer) for gold in answers)
    else:
        em = max(official['exact_match_score'](recordanswer, gold) for gold in answers)
        if dataset == 'hotpotqa':
            f1 = max(official['f1_score'](recordanswer, gold)[0] for gold in answers)
        else:
            f1 = max(official['f1_score'](recordanswer, gold) for gold in answers)
    return {'primary_score': float(f1), 'correctness': bool(em), 'em': float(em), 'f1': float(f1),
            'metric_name': 'official_answer_f1',
            'normalized_answer': official['normalize_answer'](recordanswer)}


def self_test(config_path):
    cfg = configuration(str(Path(config_path).resolve()))
    rows = [json.loads(line) for line in (Path(cfg['output_root']) / 'development.jsonl').read_text().splitlines()]
    cases, counts = [], collections.Counter()
    references = {}
    ifeval_dir = Path(cfg['provenance_root']) / 'ifeval/instruction_following_eval/data'
    for line in (ifeval_dir / 'input_response_data_gpt4_20231107_145030.jsonl').read_text().splitlines():
        raw = json.loads(line)
        references[raw['prompt']] = raw['response']
    for target in rows:
        for row in [target] + target['companions']:
            dataset = row['dataset']
            empty = score('', row)
            assert not empty['correctness'], (row['id'], empty)
            if dataset == 'ifeval':
                reference = references.get(row['prompt'])
                has_author_reference = reference is not None
                if reference is None:
                    # Current official inputs include prompts absent from the older
                    # bundled outputs; keep these inputs and test a fixed string.
                    reference = 'A sample response. This sentence is for evaluation.'
                output = score(reference, row)
                repeat = score(reference, row)
                assert output == repeat, row['id']
                assert output['instruction_strict_mean'] <= output['instruction_loose_mean']
                # The bundled author output is only a fixed scorer validation input,
                # never a source for allocation, prompt tuning or outcome selection.
                official = backend(row['scorer_metadata']['config_path'], dataset)
                inp = official.InputExample(**row['scorer_metadata']['source_record'])
                with seeded(cfg['scoring']['ifeval_seed']):
                    direct = official.test_instruction_following_strict(inp, {inp.prompt: reference})
                assert output['strict'] == direct.follow_all_instructions
            else:
                reference = row['scorer_metadata']['reference_completion'] if dataset == 'gsm8k' else row['answers'][0]
                output = score(reference, row)
                assert output['correctness'] and output['primary_score'] == 1., (row['id'], output)
                assert not score('zxqv__not_an_answer__987654321', row)['correctness']
            counts[dataset] += 1
            cases.append({'id': row['id'], 'empty_correct': empty['correctness'], 'reference_score': output,
                          'validation_input': ('author_bundled_response' if has_author_reference else 'fixed_synthetic_response')
                          if dataset == 'ifeval' else 'official_gold'})
    # Important dataset-specific normalization and GSM formatting differences.
    hotpot = backend(str(Path(config_path).resolve()), 'hotpotqa')
    assert hotpot['f1_score']('yes', 'yes indeed')[0] == 0.
    trivia = backend(str(Path(config_path).resolve()), 'triviaqa')
    squad = backend(str(Path(config_path).resolve()), 'squad')
    assert trivia['exact_match_score']('Jean-Luc', 'Jean Luc')
    assert not squad['compute_exact']('Jean-Luc', 'Jean Luc')
    gsm = backend(str(Path(config_path).resolve()), 'gsm8k')
    assert gsm['extract_answer']('Answer: 123') == gsm['INVALID_ANS']
    assert gsm['extract_answer']('Work. #### 1,234') == '1234'
    result = {'passed': True, 'allocated_rows_checked': len(cases), 'counts': dict(counts),
              'wrapper_sha256': sha(__file__), 'config_sha256': sha(config_path),
              'development_data_sha256': sha(Path(cfg['output_root']) / 'development.jsonl'),
              'tests': ['all references/empty/nonanswer', 'official IFEval direct call agreement',
                        'IFEval repeat determinism', 'dataset-specific punctuation', 'GSM required marker'],
              'ifeval_reference_outputs_scope': 'author-bundled outputs for scorer validation only; no selection uses them',
              'cases': cases}
    out = Path(cfg['provenance_root']) / 'SCORER_VALIDATION.json'
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'cases'}))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if not args.self_test:
        parser.error('Use --self-test or import score(recordanswer, row).')
    self_test(args.config)


if __name__ == '__main__':
    main()
