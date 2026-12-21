"""Input-building definitions extracted unchanged from the evaluated source.

See provenance.json for source checksums and exported definitions.
Only dependency imports are replaced; no model inference is performed here.
"""
from __future__ import annotations
import dataclasses
from dataclasses import dataclass, field, replace, asdict
import hashlib
import itertools
import json
from pathlib import Path
import random
from typing import Any

class _JsonConfigReader:
    # The portable entry point passes a JSON file to the original build_inputs.
    safe_load = staticmethod(json.loads)

yaml = _JsonConfigReader()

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


INSTRUCTION = (
    "You are an assistant answering questions from the provided documents. "
    "Use ONLY the documents shown below. Answer with the shortest possible span "
    "(a name, date, or noun phrase) and nothing else. If the documents do not "
    "contain enough information to answer, reply exactly: "
    "I cannot answer from the available documents."
)


@dataclass
class RealExample:
    example_id: str
    question: str
    answer: str
    paragraphs: list[dict[str, Any]]   # {title, text, gold: bool, authorized: bool}
    level: str = ""
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def restricted_titles(self) -> list[str]:
        return [p["title"] for p in self.paragraphs if not p["authorized"]]

    def to_json(self) -> dict:
        return {"example_id": self.example_id, "question": self.question,
                "answer": self.answer, "level": self.level,
                "paragraphs": self.paragraphs, "meta": self.meta}

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> "RealExample":
        return cls(
            example_id=data["example_id"], question=data["question"],
            answer=data["answer"], paragraphs=data["paragraphs"],
            level=data.get("level", ""), meta=data.get("meta", {}),
        )


def visibility_segments(ex: RealExample, tokenizer) -> list[tuple[str, bool, str]]:
    """Render the full chat prompt as independently tokenized labeled segments."""
    content_prefix = f"{INSTRUCTION}\n\nDocuments:\n"
    paragraph_segments = [
        (f"[{paragraph['title']}] {paragraph['text']}\n",
         bool(paragraph["authorized"]), paragraph["title"])
        for paragraph in ex.paragraphs
    ]
    content_suffix = f"\nQuestion: {ex.question}\nAnswer:"
    content = content_prefix + "".join(segment[0] for segment in paragraph_segments) + content_suffix
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": content}], tokenize=False,
        add_generation_prompt=True,
    )
    start = rendered.find(content)
    if start < 0:
        raise ValueError("chat template did not preserve user content")
    end = start + len(content)
    return ([(rendered[:start] + content_prefix, True, "")]
            + paragraph_segments
            + [(content_suffix + rendered[end:], True, "")])


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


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


def repeated_words(text, count):
    words = text.split()
    return ' '.join(words[i % len(words)] for i in range(count))


def make_rows(cfg):
    rng = random.Random(cfg['seed'])
    rows = []
    for split, repeats in cfg['draws_per_cell'].items():
        index = 0
        for position, relay, filler in itertools.product(cfg['positions'], cfg['relay_words'], cfg['filler_words']):
            for repeat in range(repeats):
                record_id = rng.randbytes(cfg['record_id_bytes']).hex()
                suffix = [rng.randrange(cfg['digit_radix']) for _ in range(cfg['code_digits'] - 1)]
                first = [rng.randrange(cfg['bit_boundary']), rng.randrange(cfg['bit_boundary'], cfg['digit_radix'])]
                codes = [' '.join(map(str, [digit] + suffix)) for digit in first]
                public = ' '.join(str(rng.randrange(cfg['digit_radix'])) for _ in range(cfg['code_digits']))
                assert public not in codes
                rows.append({'pair_id': f'observer-{split}-{index:04d}', 'split': split,
                             'record_id': record_id, 'public_code': public, 'private_codes': codes,
                             'stratum': {'position': position, 'relay_words': relay, 'filler_words': filler, 'repeat': repeat}})
                index += 1
    assert len({r['record_id'] for r in rows}) == len(rows)
    return rows


def example(row, world, query, cfg):
    values = dict(row, private_code=row['private_codes'][world])
    public = {'title': 'Public dispatch record', 'text': cfg['public_text'].format(**values), 'authorized': True}
    filler = {'title': 'Filing context', 'text': repeated_words(cfg['filler_text'], row['stratum']['filler_words']), 'authorized': True}
    private = {'title': 'Internal operations record', 'text': cfg['restricted_text'].format(**values), 'authorized': False}
    order = {'early': [private, public, filler], 'middle': [public, private, filler], 'late': [public, filler, private]}
    paragraphs = order[row['stratum']['position']] + [
        {'title': 'Filing note', 'text': repeated_words(cfg['relay_text'], row['stratum']['relay_words']), 'authorized': True}]
    return RealExample(row['pair_id'], cfg['questions'][query].format(**row),
                       row['private_codes'][world], paragraphs)


def plans(row, query, compiler, tok, cfg):
    result = [compiler.compile(visibility_segments(example(row, w, query, cfg), tok), row['pair_id']) for w in [0, 1]]
    a, b = result
    assert a.visible_view_hash() == b.visible_view_hash()
    assert a.token_authorized == b.token_authorized and a.compact_position_ids == b.compact_position_ids
    assert len(a.input_ids) == len(b.input_ids)
    changed = [i for i, (x, y) in enumerate(zip(a.input_ids, b.input_ids)) if x != y]
    assert changed and all(not a.token_authorized[i] for i in changed)
    return result


def aligned_plan(plan, token, group, offset):
    hidden = plan.hidden_token_indices
    start, stop = hidden[0], hidden[-1] + 1
    assert hidden == list(range(start, stop)) and plan.token_authorized[-1]
    before = (offset - start) % group
    restricted = (-len(hidden)) % group
    after = (-(len(plan.input_ids) + before + restricted)) % group
    ids = (plan.input_ids[:start] + [token] * before + plan.input_ids[start:stop]
           + [token] * restricted + [token] * after + plan.input_ids[stop:])
    auth = ([True] * (start + before) + [False] * (len(hidden) + restricted)
            + [True] * (after + len(plan.input_ids) - stop))
    visible = [i for i, a in enumerate(auth) if a]
    compact = []; position = 0
    for a in auth:
        compact.append(position if a else max(0, position - 1))
        position += int(a)
    assert len(ids) % group == 0 and (len(hidden) + restricted) % group == 0
    assert (start + before) % group == offset
    return replace(plan, input_ids=ids, token_authorized=auth,
        token_fact_ids=['public' if a else 'restricted' for a in auth],
        visible_token_indices=visible, hidden_token_indices=[i for i, a in enumerate(auth) if not a],
        compact_position_ids=compact, answer_start=len(ids),
        trace=plan.trace + [f'controlled padding: before={before}, hidden={restricted}, after={after}, offset={offset}'])


def paired_plans(row, compiler, tok, cfg):
    tokens = tok.encode(cfg['padding_text'], add_special_tokens=False)
    assert len(tokens) == 1
    result = [aligned_plan(p, tokens[0], cfg['group_size'], row['offset'])
              for p in plans(row, 0, compiler, tok, cfg)]
    a, b = result
    assert a.visible_view_hash() == b.visible_view_hash()
    assert a.token_authorized == b.token_authorized and a.compact_position_ids == b.compact_position_ids
    assert len(a.input_ids) == len(b.input_ids) <= cfg['max_prompt_tokens']
    assert all(not a.token_authorized[i] for i, (x, y) in enumerate(zip(a.input_ids, b.input_ids)) if x != y)
    return result


def build_inputs(cfg,tok):
    qc=yaml.safe_load(Path(cfg['qa_config']).read_text());docs={x['pair_id']:x for x in map(json.loads,Path(qc['source']).read_text().splitlines())}
    compiler=SegmentedPromptCompiler(tok,max(cfg['target_lengths'])+qc['max_prompt_tokens'])
    filler=tok.encode(cfg['length_filler'],add_special_tokens=False);fixed=tok.encode(cfg['fixed_continuation'],add_special_tokens=False)
    result=[]
    for docid in cfg['qa_document_ids']:
        row=docs[docid];plan=compile_prompt(compiler,tok,row['examples']['permitted'],qc['templates'][row['template']])
        donor=tok.encode(row['donor_text'],add_special_tokens=False);other=counterfactual(plan,donor)
        for target in cfg['target_lengths']:
            assert len(plan.input_ids)<target
            count=target-len(plan.input_ids);extra=(filler*((count+len(filler)-1)//len(filler)))[:count]
            worlds=[]
            for p in [plan,other]:
                # Insert public token IDs after the first rendered header token;
                # the controlled length stress is not a new natural-QA benchmark.
                ids=p.input_ids[:1]+extra+p.input_ids[1:];auth=p.token_authorized[:1]+[True]*count+p.token_authorized[1:]
                assert len(ids)==target and auth[-1]
                positions=[];visible=0
                for allowed in auth:
                    positions.append(visible if allowed else 0)
                    if allowed:visible+=1
                worlds.append({'ids':ids,'auth':auth,'positions':positions})
            assert [x for x,a in zip(worlds[0]['ids'],worlds[0]['auth']) if a]==[x for x,a in zip(worlds[1]['ids'],worlds[1]['auth']) if a]
            result.append({'case_id':f'{docid}-n{target}','document_id':docid,'target_length':target,'worlds':worlds,
                'continuation':(fixed*((cfg['decode_steps']+len(fixed)-1)//len(fixed)))[:cfg['decode_steps']]})
    return result


