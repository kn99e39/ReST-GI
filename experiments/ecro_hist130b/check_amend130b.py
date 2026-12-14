"""WL130B amended protocol check: every implementation / imported file must have its frozen sha256 (protocol130b.json), except files
an amendment (protocol/amendment*.json, key 'code_sha256_override') re-freezes, which must have the amended sha256.
  python check_amend130b.py   -> exit 1 on any mismatch
"""
import json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import make_protocol130b as MP  # noqa: E402

p = json.loads((HERE / 'protocol' / 'protocol130b.json').read_text(encoding='utf-8'))
want = {**p['code_sha256'], **p['imported_sha256']}
for a in sorted((HERE / 'protocol').glob('amendment*.json')):
    want.update(json.loads(a.read_text(encoding='utf-8')).get('code_sha256_override', {}))
now = {**MP.code_hashes(), **MP.imported_hashes()}
bad = {f: (want.get(f), now.get(f)) for f in set(want) | set(now) if want.get(f) != now.get(f)}
print(json.dumps({'protocol': p['protocol'], 'amendments': [a.name for a in sorted((HERE / 'protocol').glob('amendment*.json'))],
                  'mismatch': bad}, indent=1))
sys.exit(1 if bad else 0)
