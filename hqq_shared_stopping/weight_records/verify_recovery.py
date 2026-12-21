"""Verify the supplied repeated B4 control; do not add it to study counts."""
import json
from pathlib import Path
import zipfile

root = Path(__file__).resolve().parent
c = json.loads((root / 'RECOVERY_CONTROL.json').read_text())
assert c['excluded_from_research_answers'] and c['original_worker_exit_code'] is None
assert c['previous'] == c['repeated']
r = c['previous']
with zipfile.ZipFile(root / 'records.zip') as archive:
    calls = [json.loads(line) for line in archive.read(r['model'] + '/CALLS.jsonl').splitlines()]
    original = next(x for x in calls if x['method'] == r['method'] and x['plan']['id'] == r['plan']['id'])
    assert all(original[k] == v for k,v in r.items())
    assert c['prefix_calls'] + c['suffix_calls'] == len(calls)
print(json.dumps(dict(passed=True, repeated_answers=len(r['outputs']), excluded_from_research_answers=True,
    scope='Stored exact-repeat control against supplied research records; not new GPU execution or external replication.')))
