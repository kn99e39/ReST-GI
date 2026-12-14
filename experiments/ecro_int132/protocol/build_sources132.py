"""Writes sources132.json: LF-normalised sha256 of every frozen WL132 file (code, protocol, design) and the relation file."""
import hashlib, json
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
E = REPO / 'experiments' / 'ecro_int132'
files = sorted([p for p in E.rglob('*') if p.is_file() and p.suffix in ('.py', '.sh', '.ps1', '.md', '.json') and '__pycache__' not in p.parts
                and p.name != 'sources132.json'])
files += [REPO / 'docs' / 'plans' / 'UNIFIED_ECRO_FRAMEWORK_WL132.md']
out = {'note': 'sha256 of file bytes with CRLF -> LF; relation file: raw bytes', 'files': {}}
for p in files:
    out['files'][p.relative_to(REPO).as_posix()] = hashlib.sha256(p.read_bytes().replace(b'\r\n', b'\n')).hexdigest()
rel = REPO / 'results' / 'int132' / 'relation132_lr3.pt'
out['relation_lr3'] = {'path': 'results/int132/relation132_lr3.pt', 'file_sha256': hashlib.sha256(rel.read_bytes()).hexdigest(),
                       'digest': '9a857cc4820e6836ddd9ed310cc839cf1d330c9efafca746eb6799740b2568c3'}
(E / 'protocol' / 'sources132.json').write_text(json.dumps(out, indent=1) + '\n', encoding='utf-8', newline='\n')
print(len(out['files']), 'files')
