"""External benchmark dataset acquisition (non-numbered infrastructure batch; no scene is modified).

For every source in sources.json (or the ids given on the command line):
  archive          resumable download (curl -C -) into <root>/original/<id>/archive/, the final URL / HTTP headers recorded, sha256,
                   extraction into <root>/original/<id>/extracted/ (zip members kept byte-for-byte; extraction is skipped if done);
  git              clone + checkout of the pinned commit into <root>/original/<id>/repo (submodules not fetched; their pins recorded);
  registered_local an existing local copy is NOT duplicated: its path, git commit / cleanliness (if a repository) and file hashes are
                   recorded in place;
  git_listing      remote listing only (GitHub tree API: path, git blob id, size) at the pinned commit; nothing downloaded.
Writes datasets/external_benchmarks/manifests/<id>.json (per-file size + sha256, source, version, acquisition date, status). Re-running verifies
existing files against the manifest instead of re-downloading (status INTEGRITY_OK / INTEGRITY_MISMATCH).

  python acquire_external.py [--verify] [ID ...]
"""
import datetime, hashlib, json, os, subprocess, sys, urllib.request, zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = json.loads((HERE / 'sources.json').read_text())
ROOT = Path(SRC['storage_root'])
MAN = HERE / 'manifests'


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def tree(base, rels=('.',)):
    out = {}
    for r in rels:
        p = (base / r)
        files = [p] if p.is_file() else sorted(x for x in p.rglob('*') if x.is_file() and '.git' not in x.relative_to(base).parts)
        for f in files:
            out[f.relative_to(base).as_posix()] = {'bytes': f.stat().st_size, 'sha256': sha256(f)}
    return out


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')


def run(cmd, cwd=None):
    return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)


def acquire_archive(s, m):
    d = ROOT / 'original' / s['id']; a = d / 'archive'; a.mkdir(parents=True, exist_ok=True)
    fn = s.get('filename') or s['url'].rsplit('/', 1)[-1]; f = a / fn
    url = s['url']
    r = run(['curl', '-s', '-o', os.devnull, '-w', '%{redirect_url}', url])
    final = r.stdout.strip() or url
    hd = run(['curl', '-sIL', '--max-time', '60', final]).stdout
    m['final_url_at_acquisition'] = final.split('?')[0] + ('?<signed token omitted>' if '?' in final else '')
    m['http_headers'] = {k.strip().lower(): v.strip() for k, v in (l.split(':', 1) for l in hd.splitlines() if ':' in l)
                         if k.strip().lower() in ('content-length', 'last-modified', 'etag', 'content-type')}
    if not (f.exists() and m.get('archive', {}).get('sha256') and f.stat().st_size == m['archive']['bytes']):
        r = run(['curl', '-L', '--fail', '--retry', '5', '-C', '-', '-o', str(f), final])
        if r.returncode not in (0,):
            m['status'] = 'DOWNLOAD_FAILED'; m['error'] = r.stderr[-500:]; return m
    exp = m['http_headers'].get('content-length')
    if exp and int(exp) != f.stat().st_size:
        m['status'] = 'INCOMPLETE_DOWNLOAD'; m['bytes_on_disk'] = f.stat().st_size; return m
    m['archive'] = {'file': f.relative_to(ROOT).as_posix(), 'bytes': f.stat().st_size, 'sha256': sha256(f)}
    x = d / 'extracted'
    with zipfile.ZipFile(f) as z:
        bad = z.testzip()
        m['zip_test'] = 'ok' if bad is None else f'corrupt member {bad}'
        names = [i for i in z.infolist() if not i.is_dir()]
        if not (x / '.extracted_ok').exists():
            z.extractall(x); (x / '.extracted_ok').write_text(now())
        m['zip_members'] = len(names); m['zip_uncompressed_bytes'] = sum(i.file_size for i in names)
    files = tree(x); files.pop('.extracted_ok', None)
    m['files'] = files; m['file_count'] = len(files); m['total_bytes'] = sum(v['bytes'] for v in files.values())
    m['status'] = 'ACQUIRED' if m['zip_test'] == 'ok' and m['file_count'] == m['zip_members'] else 'EXTRACTION_MISMATCH'
    return m


def acquire_git(s, m):
    d = ROOT / 'original' / s['id'] / 'repo'
    if not (d / '.git').exists():
        d.parent.mkdir(parents=True, exist_ok=True)
        r = run(['git', '-c', 'core.autocrlf=false', 'clone', '--no-checkout', s['url'], str(d)])
        if r.returncode:
            m['status'] = 'DOWNLOAD_FAILED'; m['error'] = r.stderr[-500:]; return m
    r = run(['git', '-c', 'core.autocrlf=false', 'checkout', '-q', s['commit']], cwd=d)
    if r.returncode:
        m['status'] = 'CHECKOUT_FAILED'; m['error'] = r.stderr[-500:]; return m
    head = run(['git', 'rev-parse', 'HEAD'], cwd=d).stdout.strip()
    m['commit_checked_out'] = head
    m['commit_date'] = run(['git', 'log', '-1', '--format=%cI', head], cwd=d).stdout.strip()
    m['submodule_pins'] = run(['git', 'ls-tree', '-r', head, '--format=%(objectmode) %(objectname) %(path)'], cwd=d).stdout.split('\n')
    m['submodule_pins'] = [l for l in m['submodule_pins'] if l.startswith('160000')]
    m['files'] = tree(d); m['file_count'] = len(m['files']); m['total_bytes'] = sum(v['bytes'] for v in m['files'].values())
    m['status'] = 'ACQUIRED' if head == s['commit'] else 'WRONG_COMMIT'
    return m


def acquire_local(s, m):
    p = Path(s['path'])
    if not p.exists():
        m['status'] = 'LOCAL_MISSING'; return m
    if (p / '.git').exists() or run(['git', 'rev-parse', '--git-dir'], cwd=p).returncode == 0:
        head = run(['git', 'rev-parse', 'HEAD'], cwd=p).stdout.strip()
        dirty = run(['git', 'status', '--porcelain', '--'] + s['subtree'], cwd=p).stdout.strip()
        m.update(commit_checked_out=head, subtree_clean=(dirty == ''), dirty_paths=dirty.splitlines()[:50])
        if s.get('commit') and head != s['commit']:
            m['status'] = 'LOCAL_WRONG_COMMIT'; return m
    m['files'] = tree(p, s['subtree']); m['file_count'] = len(m['files']); m['total_bytes'] = sum(v['bytes'] for v in m['files'].values())
    m['status'] = 'REGISTERED_LOCAL' if m.get('subtree_clean', True) else 'REGISTERED_LOCAL_DIRTY'
    return m


def acquire_listing(s, m):
    url = f"https://api.github.com/repos/{s['repo']}/git/trees/{s['commit']}?recursive=1"
    d = json.loads(urllib.request.urlopen(url, timeout=60).read())
    items = [x for x in d['tree'] if x['type'] == 'blob' and any(x['path'].startswith(p) for p in s['prefix'])]
    m['remote_files'] = {x['path']: {'bytes': x.get('size'), 'git_blob': x['sha']} for x in items}
    m['file_count'] = len(items); m['total_bytes'] = sum(x.get('size') or 0 for x in items); m['truncated'] = d.get('truncated')
    m['status'] = 'LISTED_NOT_DOWNLOADED'
    return m


def main():
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    MAN.mkdir(exist_ok=True)
    for s in SRC['sources']:
        if args and s['id'] not in args:
            continue
        mp = MAN / f"{s['id']}.json"
        m = json.loads(mp.read_text()) if mp.exists() else {}
        prev = dict(m.get('files', {}))
        m.update(id=s['id'], kind=s['kind'], source=s, script='datasets/external_benchmarks/acquire_external.py', run_utc=now())
        m.setdefault('first_acquired_utc', now())
        try:
            m = {'archive': acquire_archive, 'git': acquire_git, 'registered_local': acquire_local, 'git_listing': acquire_listing}[s['kind']](s, m)
        except Exception as e:  # noqa: BLE001  (recorded, the batch continues with the other sources)
            m['status'] = 'ERROR'; m['error'] = repr(e)[:500]
        if prev and m.get('files'):
            diff = [k for k in set(prev) | set(m['files']) if prev.get(k) != m['files'].get(k)]
            m['integrity_vs_previous_manifest'] = 'INTEGRITY_OK' if not diff else f'INTEGRITY_MISMATCH ({len(diff)} files)'
        mp.write_text(json.dumps(m, indent=1))
        print(s['id'], m.get('status'), m.get('file_count'), m.get('total_bytes'), m.get('integrity_vs_previous_manifest', ''), flush=True)


if __name__ == '__main__':
    main()
