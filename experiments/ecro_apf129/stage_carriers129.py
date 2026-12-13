"""WL129: build and store the frozen A1 carriers of the given cases (T0, A1.config of the protocol, B1 count), with timings.

  python stage_carriers129.py RESULTS_ROOT CASE [CASE ...]
"""
import sys
import time
from pathlib import Path

import common129 as CM
import moduleE129 as ME


def main(root, cases):
    root = Path(root)
    rep = {}
    for case in cases:
        pk = root / 'carriers' / f'A1_{case}.pkl'
        existed = pk.exists()
        t0 = time.perf_counter()
        sc, objs, b1, a1 = ME.load_case(case, root)
        rep[case] = dict(N=int(b1.tab.N), A1_N=int(a1.tab.N), seconds_load_and_build=time.perf_counter() - t0, prebuilt=existed,
                         sha256=CM.sha_file(pk), n_split=int(a1.n_split), maxdepth=int(a1.MAXDEPTH), metadata_bytes=int(a1.metadata_bytes()))
        CM.log(case, rep[case])
        CM.save_json(root / 'carriers' / 'carriers.json', rep)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2:])
