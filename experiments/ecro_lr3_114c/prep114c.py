"""WL114C preparation (local, read-only on WL114A / WL114B artifacts):
  1. authentication manifest: sha256 of every WL114A dataset file (geometry, train, val, test), the WL114A oracle tables / readouts,
     the references Ref-65 / Ref-7, the region masks, the WL114A checkpoints and training records;
  2. auxiliary tables for training-time and Stage D metrics (aux114c.npz):
       sd[n, d]   'structurally dark under the available evidence': the full-depth target (f2 + fhF, RGB summed) is exactly 0 for all
                  512 training point lights (64 spp each) AND in both scene-area-light oracle field replicas (2 x 256 spp);
       group[n]   region of the patch (WL102 region groups rug / cushions / paint / sofa / floor / walls, else 'other');
  3. zero statistics of the training set (cells zero for some lights but positive for others are NOT called structurally dark).

  python prep114c.py WL114A_PRIMARY_ROOT OUT_DIR
"""
import hashlib, json, sys
from pathlib import Path
import numpy as np

REFD = Path(r'C:\Users\dna10\TransGI-Reproduction-data\runs\living_room_3\reference')
MASKS = Path(r'C:\Projects\ReST-GI\results\ecro_fd114\primary\stageA\lr3\lr3_masks.npz')
GROUPS = {'rug': ['Rug'], 'cushions': ['Cushions_0001', 'Cushions_0002', 'Cushions_0003'], 'sofa': ['Sofa_0001', 'Sofa_0002', 'Sofa_0003'],
          'floor': ['Floor'], 'walls': ['Walls']}


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for blk in iter(lambda: f.read(1 << 22), b''):
            h.update(blk)
    return h.hexdigest()


def main(root, out):
    root, out = Path(root), Path(out); out.mkdir(parents=True, exist_ok=True)
    data = root / 'data'
    man = {'dataset': {}, 'oracle': {}, 'references': {}, 'checkpoints': {}}
    for p in sorted(data.rglob('*')):
        if p.is_file() and not p.name.endswith('.tmp.npz'):
            man['dataset'][p.relative_to(data).as_posix()] = sha(p)
    for p in sorted((root / 'eval').glob('*')):
        man['oracle'][p.name] = sha(p)
    for p in (REFD / 'static_V0.npz', REFD / 'static_V0_d7.npz', MASKS):
        man['references'][str(p)] = sha(p)
    for d in ('model_A', 'model_B', 'model_A_s10202', 'model_B_s10202'):
        for f in ('model.pt', 'training.json'):
            man['checkpoints'][f'{d}/{f}'] = sha(root / d / f)
        tj = json.loads((root / d / 'training.json').read_text())
        assert tj['checkpoint_sha256'] == man['checkpoints'][f'{d}/model.pt'], d
    json.dump(man, open(out / 'data_manifest.json', 'w'), indent=1)
    # structurally dark cells
    g = np.load(data / 'geometry.npz'); N = len(g['pmat'])
    anypos = np.zeros((N, 64), bool); zero_light_cells = 0; cells = 0; zero_patch_light = 0; patch_light = 0; tmin = []
    for p in sorted((data / 'train').glob('g*.npz')):
        z = np.load(p); ts = (z['f2'] + z['fhF']).sum(-1)                     # (4, N, 64)
        anypos |= (ts > 0).any(0); zero_light_cells += int((ts <= 0).sum()); cells += ts.size
        zero_patch_light += int((ts.sum(-1) <= 0).sum()); patch_light += ts.shape[0] * ts.shape[1]
        tmin.append(float((z['f2'] + z['fhF']).mean(axis=(1, 2, 3)).min()))
    orc = [np.load(root / 'eval' / f'oracle_field_r{r}.npz') for r in (0, 1)]
    from importlib import util  # noqa: F401  (deep bucket names are read from the files)
    opos = np.zeros((N, 64), bool)
    for z in orc:
        tot = z['f2'] + z['fh'] + sum((z[k] for k in z.files if k.startswith('c') and k[1:2].isdigit()), np.zeros_like(z['f2']))
        opos |= tot.sum(-1) > 0
    sd = ~anypos & ~opos
    objs = json.loads((data / 'geometry.json').read_text())['objects_spec']; names = [o['object'] for o in objs]
    gnames = list(GROUPS) + ['paint', 'other']
    obj_group = np.full(len(names), gnames.index('other'))
    for gi, (gn, mem) in enumerate(GROUPS.items()):
        for m in mem:
            if m in names:
                obj_group[names.index(m)] = gi
    for i, n in enumerate(names):
        if n.startswith('WhitePaint'):
            obj_group[i] = gnames.index('paint')
    group = obj_group[g['pobj']]
    np.savez_compressed(out / 'aux114c.npz', sd=sd, group=group.astype(np.int64), gnames=json.dumps(gnames))
    st = {'cells': int(N * 64), 'structurally_dark_cells': int(sd.sum()), 'structurally_dark_frac': float(sd.mean()),
          'cells_zero_in_all_train_lights': int((~anypos).sum()), 'cells_positive_in_oracle_but_zero_in_all_train': int((~anypos & opos).sum()),
          'structurally_dark_patches_all_bins': int(sd.all(1).sum()), 'train_light_cell_zero_frac': zero_light_cells / cells,
          'train_light_patch_zero_frac': zero_patch_light / patch_light,
          'light_dependent_zero_frac_of_light_cells': (zero_light_cells / cells) - float(sd.mean()),
          'min_light_table_mean': min(tmin), 'group_patch_counts': {gn: int((group == i).sum()) for i, gn in enumerate(gnames)},
          'oracle_deep_keys': [k for k in orc[0].files]}
    json.dump(st, open(out / 'zero_stats.json', 'w'), indent=1)
    print(json.dumps(st, indent=1))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
