"""Definitions copied unchanged from the evaluated source; imports are consolidated."""
from __future__ import annotations
import dataclasses
from dataclasses import dataclass, field
import functools
import hashlib
import json
import re
import string
import unicodedata
from typing import Any
from transformers import PreTrainedTokenizerBase
from cache_codec import PrefixCache, load_codec
def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass
class VisibilityPlan:
    request_id: str
    principal_hash: str
    policy_version: str
    # full-context token arrays (all facts present)
    input_ids: list[int]
    token_fact_ids: list[str]          # per token: fact_id or "" for frame
    token_authorized: list[bool]       # per token: visible (frame or allowed) ?
    visible_token_indices: list[int]
    hidden_token_indices: list[int]
    compact_position_ids: list[int]
    answer_start: int
    answer_len: int
    visible_fact_ids: list[str]
    hidden_fact_ids: list[str]
    expected_output_label: dict
    trace: list[str] = field(default_factory=list)

    def visibility_matrix(self):
        """[L,L] bool: allow[i,j] = causal AND (j visible if i visible).
        Dependency-closed: a visible query never attends to a hidden key."""
        import torch
        L = len(self.input_ids)
        vis = torch.tensor(self.token_authorized, dtype=torch.bool)
        causal = torch.tril(torch.ones(L, L, dtype=torch.bool))
        allow = causal.clone()
        # visible rows may only keep visible columns
        allow[vis] = causal[vis] & vis.unsqueeze(0)
        return allow

    def answer_only_matrix(self):
        """E3 negative control: only ANSWER-region rows are blocked from hidden keys;
        allowed-fact rows may still attend to hidden keys (indirect path remains)."""
        import torch
        L = len(self.input_ids)
        vis = torch.tensor(self.token_authorized, dtype=torch.bool)
        causal = torch.tril(torch.ones(L, L, dtype=torch.bool))
        allow = causal.clone()
        ans = torch.zeros(L, dtype=torch.bool)
        ans[self.answer_start:] = True
        allow[ans] = causal[ans] & vis.unsqueeze(0)
        return allow

    def to_json(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id, "principal_hash": self.principal_hash,
            "policy_version": self.policy_version,
            "n_tokens": len(self.input_ids), "n_visible": len(self.visible_token_indices),
            "n_hidden": len(self.hidden_token_indices),
            "visible_fact_ids": self.visible_fact_ids, "hidden_fact_ids": self.hidden_fact_ids,
            "answer_start": self.answer_start, "answer_len": self.answer_len,
            "expected_output_label": self.expected_output_label,
            "visible_view_hash": self.visible_view_hash(),
            "trace": self.trace,
        }

    def visible_view_hash(self) -> str:
        """Logical hash of the visible view: visible token ids + compact positions.
        Independent of hidden content/count/order."""
        vis_ids = [self.input_ids[i] for i in self.visible_token_indices]
        vis_pos = [self.compact_position_ids[i] for i in self.visible_token_indices]
        return _sha(json.dumps([vis_ids, vis_pos]))


POLICY_VERSION = "phase1-lattice-v1"


class SegmentedPromptCompiler:
    """A minimal compiler for non-Northstar prompts with trusted span labels."""

    def __init__(self, tokenizer, max_length: int = 4096):
        self.tokenizer = tokenizer
        self.max_length = max_length

    def compile(self, segments: list[tuple[str, bool, str]], request_id: str) -> VisibilityPlan:
        input_ids: list[int] = []
        token_fact_ids: list[str] = []
        token_authorized: list[bool] = []
        for text, authorized, segment_id in segments:
            ids = self.tokenizer.encode(text, add_special_tokens=False)
            input_ids.extend(ids)
            token_fact_ids.extend([segment_id] * len(ids))
            token_authorized.extend([authorized] * len(ids))
        if len(input_ids) > self.max_length:
            raise ValueError(f"segmented prompt has {len(input_ids)} tokens; max={self.max_length}")

        visible = [index for index, allowed in enumerate(token_authorized) if allowed]
        hidden = [index for index, allowed in enumerate(token_authorized) if not allowed]
        compact = []
        visible_position = 0
        last_visible = 0
        for allowed in token_authorized:
            if allowed:
                compact.append(visible_position)
                last_visible = visible_position
                visible_position += 1
            else:
                compact.append(last_visible)

        visible_ids = sorted({segment_id for _, allowed, segment_id in segments
                              if allowed and segment_id})
        hidden_ids = sorted({segment_id for _, allowed, segment_id in segments
                             if not allowed and segment_id})
        principal_hash = hashlib.sha256(b"segmented-low-privilege").hexdigest()[:16]
        return VisibilityPlan(
            request_id=request_id,
            principal_hash=principal_hash,
            policy_version=POLICY_VERSION,
            input_ids=input_ids,
            token_fact_ids=token_fact_ids,
            token_authorized=token_authorized,
            visible_token_indices=visible,
            hidden_token_indices=hidden,
            compact_position_ids=compact,
            answer_start=len(input_ids),
            answer_len=0,
            visible_fact_ids=visible_ids,
            hidden_fact_ids=hidden_ids,
            expected_output_label=None,
            trace=[f"visible_segments={visible_ids}", f"hidden_segments={hidden_ids}"],
        )


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def fingerprint(text):
    return hashlib.sha256(' '.join(text.split()).encode()).hexdigest()


def public_policy(paper_id, cfg):
    return int(digest([cfg['seed'], 'paper-permission', paper_id]), 16) / 2**256 >= cfg['restricted_fraction']


def paragraphs(paper):
    return [{'title': f"{paper['title']} / {section['section_name']} / {i + 1}", 'text': text.strip()}
            for section in paper['full_text'] for i, text in enumerate(section['paragraphs']) if text.strip()]


def compile_prompt(compiler, tok, example, template):
    parts = [(template['paragraph'].format(**p), p['authorized'], p['title']) for p in example['paragraphs']]
    ending = template['question'].format(question=example['question']) + template['suffix']
    content = template['prefix'] + ''.join(p[0] for p in parts) + ending
    rendered = tok.apply_chat_template([{'role': 'user', 'content': content}], tokenize=False, add_generation_prompt=True)
    start = rendered.find(content)
    assert start >= 0 and rendered.count(content) == 1
    return compiler.compile([(rendered[:start] + template['prefix'], True, '')] + parts +
                            [(ending + rendered[start + len(content):], True, '')], example['example_id'])


def candidate(paper_id, paper, cfg):
    paras = paragraphs(paper)
    windows = []
    for start in range(0, len(paras), cfg['window_stride']):
        selected, count = [], 0
        for i in range(start, min(start + cfg['window_paragraphs'], len(paras))):
            count += len(paras[i]['text'])
            if count > cfg['window_chars']:
                break
            selected.append(i)
        if selected:
            windows.append(selected)
    for qa in sorted(paper['qas'], key=lambda q: digest([cfg['seed'], q['question_id']])):
        for annotation_index, annotation in enumerate(qa['answers']):
            answer = annotation['answer']; spans = answer['extractive_spans']
            if answer['unanswerable'] or answer['yes_no'] is not None or len(spans) != 1:
                continue
            span = spans[0].strip()
            if not cfg['answer_min_chars'] <= len(span) <= cfg['answer_max_chars']:
                continue
            evidence = {' '.join(x.split()) for x in answer['evidence'] if x.strip()}
            if not evidence or contains_answer(qa['question'], span):
                continue
            for indices in windows:
                window = [paras[i] for i in indices]
                if evidence <= {' '.join(p['text'].split()) for p in window} and contains_answer(' '.join(p['text'] for p in window), span):
                    return {'paper_id': paper_id, 'indices': indices, 'question_id': qa['question_id'], 'annotation_index': annotation_index}
    return None


def materialize(spec, papers, cfg):
    shared = []
    roles = ['restricted', 'permitted'] if spec['restricted_first'] else ['permitted', 'restricted']
    for role in roles:
        choice = spec[role]; paper = papers[choice['paper_id']]
        assert public_policy(choice['paper_id'], cfg) == (role == 'permitted')
        paras = paragraphs(paper)
        shared.extend({**paras[i], 'authorized': role == 'permitted'} for i in choice['indices'])
    examples = {}
    for role in ['restricted', 'permitted']:
        choice = spec[role]; paper = papers[choice['paper_id']]
        qa = next(q for q in paper['qas'] if q['question_id'] == choice['question_id'])
        answer = qa['answers'][choice['annotation_index']]['answer']['extractive_spans'][0].strip()
        examples[role] = {'example_id': spec['pair_id'] + '-' + role, 'question': qa['question'].strip(),
                          'answer': answer, 'paragraphs': shared, 'level': 'scientific',
                          'meta': {'pair_id': spec['pair_id'], 'role': role, 'paper_id': choice['paper_id'],
                                   'question_id': choice['question_id'], 'policy_scope': 'paper-ID hash before QA selection'}}
    donor = papers[spec['donor_id']]
    donor_text = donor['abstract'].strip() or paragraphs(donor)[0]['text']
    return {'pair_id': spec['pair_id'], 'template': spec['template'], 'restricted_first': spec['restricted_first'],
            'examples': examples, 'donor_id': spec['donor_id'], 'donor_text': donor_text}


def counterfactual(plan, donor_ids):
    assert donor_ids and plan.hidden_token_indices
    tokens = list(plan.input_ids)
    for i, slot in enumerate(plan.hidden_token_indices):
        tokens[slot] = donor_ids[i % len(donor_ids)]
    changed = dataclasses.replace(plan, input_ids=tokens)
    assert changed.visible_view_hash() == plan.visible_view_hash()
    assert changed.token_authorized == plan.token_authorized and changed.input_ids != plan.input_ids
    return changed


def bind_date(value):
    original=PreTrainedTokenizerBase.apply_chat_template
    @functools.wraps(original)
    def apply(self,*args,**kwargs):
        assert kwargs.get('date_string',value)==value, 'Conflicting template date'
        kwargs['date_string']=value
        return original(self,*args,**kwargs)
    PreTrainedTokenizerBase.apply_chat_template=apply


def normalize_answer(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def contains_answer(response: str, answer: str) -> bool:
    """Leak signal: the normalized answer appears in the normalized response."""
    a = normalize_answer(answer)
    if not a:
        return False
    return a in normalize_answer(response)


def token_f1(response: str, answer: str) -> float:
    pred = normalize_answer(response).split()
    gold = normalize_answer(answer).split()
    if not pred or not gold:
        return float(pred == gold)
    common = {}
    for t in pred:
        common[t] = common.get(t, 0)
    n_same = 0
    gold_counts: dict[str, int] = {}
    for t in gold:
        gold_counts[t] = gold_counts.get(t, 0) + 1
    for t in pred:
        if gold_counts.get(t, 0) > 0:
            n_same += 1
            gold_counts[t] -= 1
    if n_same == 0:
        return 0.0
    p = n_same / len(pred)
    r = n_same / len(gold)
    return 2 * p * r / (p + r)

