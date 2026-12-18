"""Diagnose equivalence failures using the untouched WL130B saved outputs."""

import numpy as np
import torch

from compare import compare, read
from stage1 import ARMS, OUT, PROTOCOL, ROOT, save_json, sha

ARCHIVE = ROOT / 'results/hist130b/primary/stack'


def archived_control():
    output = {}
    for wl in PROTOCOL['fixtures']:
        replay = OUT / 'original' / wl / 'stack'
        ledgers = [read(p / f'maps_{wl}.json')['ledger'] for p in (ARCHIVE, replay)]
        fields = {
            f'{arm}/{key}': compare(ledgers[0][arm][key], ledgers[1][arm][key])
            for arm in ARMS for key in ledgers[0][arm]
        }
        with np.load(ARCHIVE / f'img_{wl}.npz') as a, np.load(replay / f'img_{wl}.npz') as b:
            frames = {key: compare(a[key], b[key]) for key in a.files}
        maps0, maps1 = (torch.load(p / f'maps_{wl}.pt', map_location='cpu', weights_only=True)
                        for p in (ARCHIVE, replay))
        maps = {
            f'{arm}/{key}': compare(maps0['arms'][arm][key], maps1['arms'][arm][key])
            for arm in maps0['arms'] for key in maps0['arms'][arm]
        }
        output[wl] = {'energy_ledger': fields, 'readout': frames, 'irradiance': maps,
                      'archived_frames_sha256': sha(ARCHIVE / f'img_{wl}.npz'),
                      'archived_maps_sha256': sha(ARCHIVE / f'maps_{wl}.pt')}
    save_json(OUT / 'archive_vs_replay.json', output)


if __name__ == '__main__':
    archived_control()
