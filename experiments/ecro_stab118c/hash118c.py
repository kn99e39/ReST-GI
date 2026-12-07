"""sha256 manifest of a directory tree (relative paths, sizes), multi-process.   python hash118c.py <root> <subdir> <out.txt> [workers]"""
import glob, hashlib, os, sys
from concurrent.futures import ProcessPoolExecutor


def h(p):
    s = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''):
            s.update(b)
    return s.hexdigest(), os.path.getsize(p), p


if __name__ == '__main__':
    root, sub, out = sys.argv[1:4]
    w = int(sys.argv[4]) if len(sys.argv) > 4 else 12
    os.chdir(root)
    fs = sorted(f for f in glob.glob(sub + '/**/*', recursive=True) if os.path.isfile(f))
    with ProcessPoolExecutor(w) as ex:
        r = list(ex.map(h, fs))
    with open(out, 'w', newline='\n') as f:
        for d, sz, p in r:
            f.write(f"{d}  {sz}  {p.replace(os.sep, '/')}\n")
    print(len(r))
