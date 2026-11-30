"""WL114C Stage D, table level (loss-independent; absolute energy fractions for zero categories, no near-zero denominators).
For every checkpoint, on (a) the 16 WL114A validation items x 4 point lights (2 x 128 spp, own-depth targets) and (b) the 16 higher-
precision probe lights (val items 0-3 at 2 x 2,048 spp): train114c.phys_metrics categories SD (structurally dark) / FZ (zero, not SD)
/ LP (per-light bottom quartile of positive cells) / MID / BR (top decile), positive deciles, regions. Plus:
  finite-sample zeros: cells zero in the 2 x 128-spp validation target but positive in the probe (not SD): their count, probe energy
  share, and the model's predicted energy there (pred / probe target);
  localized leakage: largest single-patch predicted energy in SD cells (fraction of the total target) and its region.

  python dark114c.py DATA_ROOT AUX_NPZ HP_DIR OUT_JSON TAG=MODEL_DIR:DEPTH [...]
"""
import json, sys
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import train114c as C  # noqa: E402

T = C.T


def main(data, auxp, hpdir, outp, specs):
    data, hpdir, outp = Path(data), Path(hpdir), Path(outp)
    gs, rows = T.geostate(data)
    ax = np.load(auxp); sd = torch.as_tensor(ax['sd'], device=C.DEV); group = torch.as_tensor(ax['group'], device=C.DEV); gnames = json.loads(str(ax['gnames']))
    hps = sorted(hpdir.glob('hp_val*_spp*.npz'))
    hp_idx = [int(p.name[6:9]) for p in hps]
    res = json.loads(outp.read_text()) if outp.exists() else {}
    # model-independent finite-sample statistics (full-depth and D6 targets)
    fs_cells = {}
    for depth in ('F', 'D6'):
        cnt = dict(zero_val=0, fs=0, sd_pos_hp=0, cells=0); e = dict(fs=0.0, sd=0.0, tot=0.0)
        masks = []
        for p, i in zip(hps, hp_idx):
            tv = C.Item(data / 'val' / f'g{i:03d}.npz', depth); th_ = C.Item(p, depth)
            tsv = torch.as_tensor(tv.f2 + tv.fh, device=C.DEV).sum(-1); tsh = torch.as_tensor(th_.f2 + th_.fh, device=C.DEV).sum(-1)
            sdm = sd[None].expand_as(tsh)
            fs = (tsv <= 0) & (tsh > 0) & ~sdm
            masks.append(fs)
            cnt['zero_val'] += int((tsv <= 0).sum()); cnt['fs'] += int(fs.sum()); cnt['sd_pos_hp'] += int((sdm & (tsh > 0)).sum()); cnt['cells'] += tsh.numel()
            e['fs'] += float(tsh[fs].sum()); e['sd'] += float(tsh[sdm].sum()); e['tot'] += float(tsh.sum())
        fs_cells[depth] = masks
        res.setdefault('finite_sample', {})[depth] = {**cnt, 'fs_frac_of_val_zero_cells': cnt['fs'] / max(cnt['zero_val'], 1),
                                                     'fs_probe_energy_frac': e['fs'] / e['tot'], 'sd_probe_energy_frac': e['sd'] / e['tot'],
                                                     'probe_lights': 4 * len(hps), 'probe_spp': '2 x 2048'}
    for spec in specs:
        tag, rest = spec.split('=', 1); mdir, depth = rest.rsplit(':', 1); mdir = Path(mdir)
        if tag in res.get('models', {}):                  # resume: a model already analysed is not recomputed
            continue
        model = C.M.ECRO().to(C.DEV); model.mat_states = rows
        model.load_state_dict(torch.load(mdir / 'model.pt', map_location=C.DEV)); model.eval()
        val = [C.Item(p, depth) for p in sorted((data / 'val').glob('g*.npz'))]
        hpi = [C.Item(p, depth) for p in hps]
        r = {'depth': depth, 'model_dir': str(mdir), 'val': C.phys_metrics(model, gs, val, sd, group, gnames), 'probe': C.phys_metrics(model, gs, hpi, sd, group, gnames)}
        with torch.no_grad():
            f = model.factors(T.input_state(gs)); pf = tf = 0.0; patch_sd = torch.zeros(gs.N, device=C.DEV, dtype=torch.float64); tot = 0.0
            for it, fs in zip(hpi, fs_cells[depth]):
                s, t2, th = it.tensors(); pr = model.apply(f, gs, s).sum(-1); ts = (t2 + th).sum(-1)
                pf += float(pr[fs].sum()); tf += float(ts[fs].sum()); tot += float(ts.sum())
                patch_sd += (pr * sd[None].float()).sum(dim=(0, 2)).double()
            k = int(torch.argmax(patch_sd))
        r['finite_sample_zero_cells'] = {'pred_over_probe_target': pf / max(tf, 1e-30), 'pred_frac_of_total': pf / tot, 'probe_target_frac_of_total': tf / tot}
        r['localized_sd_leakage'] = {'max_patch_frac_of_total': float(patch_sd[k]) / tot, 'patch': k, 'region': gnames[int(group[k])],
                                     'top10_patches_frac_of_total': float(patch_sd.sort(descending=True).values[:10].sum()) / tot}
        res.setdefault('models', {})[tag] = r
        print('DARK', tag, json.dumps({'SD_probe': round(r['probe']['categories']['SD']['pred_frac_of_total'], 5),
                                       'LP_probe_bias': round(r['probe']['categories']['LP'].get('bias_rel', float('nan')), 4),
                                       'val_whole': round(r['val']['whole_rel_l1'], 4), 'probe_whole': round(r['probe']['whole_rel_l1'], 4)}), flush=True)
        del model; torch.cuda.empty_cache()
    json.dump(res, open(outp, 'w'), indent=1)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5:])
