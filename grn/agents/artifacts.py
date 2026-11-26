"""Track the current agent inputs so removed pairs and stale factors stay out."""
import hashlib
import json
import os
from pathlib import Path

INDEX = '_active.json'


def signature(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    allow_nan=False).encode()).hexdigest()


def write_index(directory, entries):
    os.makedirs(directory, exist_ok=True)
    target = Path(directory, INDEX)
    temporary = target.with_suffix('.tmp')
    temporary.write_text(json.dumps([{'file': name, 'signature': sig}
                                    for name, sig in entries], indent=2))
    temporary.replace(target)


def matches(path, expected):
    try:
        return json.loads(Path(path).read_text()).get('_input_signature') == expected
    except (OSError, ValueError):
        return False


def load_active(directory):
    index = Path(directory, INDEX)
    if not index.exists():
        # No index: read every pack in the directory.
        return [json.loads(p.read_text()) for p in sorted(Path(directory).glob('*.json'))
                if not p.name.startswith('_')]
    records = []
    for entry in json.loads(index.read_text()):
        path = Path(directory, entry['file'])
        if not matches(path, entry['signature']):
            raise ValueError(f'missing or stale agent output: {path}; rerun its producer')
        records.append(json.loads(path.read_text()))
    return records
