"""Validate a preserved interrupted prefix and its separately completed suffix."""
import hashlib
import json
from pathlib import Path


def validate(path, config_path):
    record = json.loads(Path(path).read_text())
    assert record['passed'] and record['old_exit_code'] is None
    assert hashlib.sha256(Path(config_path).read_bytes()).hexdigest() == record['config_sha256']
    for name, digest in record['files'].items():
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == digest, name
    prefix = Path(record['prefix']).read_bytes()
    suffix = Path(record['suffix']).read_bytes()
    assert Path(record['assembled_root'], 'CALLS.jsonl').read_bytes() == prefix + suffix
    assert len(prefix.splitlines()) == record['prefix_calls']
    assert len(suffix.splitlines()) == record['suffix_calls']
    assert json.loads(Path(record['continuation_exit']).read_text())['exit_code'] == 0
    assert json.loads(Path(record['continuity_check']).read_text())['passed']
    return record


def folder(config, model, recovery):
    return Path(recovery['assembled_root']) if recovery and model == recovery['model'] else Path(config['output_root']) / model
