"""WL114C Stage C renders (local RTX 5080, Mitsuba 3.6.4 TransGI venv; eval114a's code path unchanged): for every checkpoint, the learned
table for the scene area light (SceneLights(64), never seen in training; generator factors + apply), converged readouts 2 x 512 spp
(seeds 5001 / 5002, paired with the WL114A oracle readouts, eval114a.readout), the 4-spp operating point (20 frames, seeds 4000 + i,
first frame stored, warm median wall time). The WL114A oracle readouts are not re-rendered (hash-checked by analyze114c).

  python eval114c.py DATA_ROOT OUT_DIR TAG=MODEL_DIR [TAG=MODEL_DIR ...]
  TAG=table:<npz>:<key>  renders a stored table instead of a model (Amendment 1: the WL114A oracle tables re-rendered on the
                         evaluation machine, so that every readout of the comparison comes from one platform)
  WL114C_XML             scene path override (default eval114a.XML, the local Windows path)
"""
import hashlib, json, os, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'ecro_lr3_114a')); sys.path.insert(0, str(HERE.parent / 'ecro86')); sys.path.insert(0, str(HERE.parent / 'ecro_lr3_102'))
os.environ.pop('WL102_AREA_FLOOR', None)
import eval114a as E  # noqa: E402
P, dr = E.P, E.dr


def main(data, out, specs):
    import torch
    import model86 as M
    import train102 as TRN
    data, out = Path(data), Path(out); out.mkdir(parents=True, exist_ok=True)
    xml = os.environ.get('WL114C_XML', E.XML)
    ctx = P.Ctx(P.load_scene(xml)); L = P.SceneLights(64)
    meta = json.loads((out / 'eval_meta.json').read_text()) if (out / 'eval_meta.json').exists() else {}
    dev = torch.device('cuda')
    gs, rows = TRN.geostate(data)
    s = ctx.source(L)
    W, H = ctx.scene.sensors()[0].film().crop_size()
    for spec in specs:
        tag, mdir = spec.split('=', 1)
        if tag in meta and (out / f'{tag}_spp4.npz').exists():
            continue
        if mdir.startswith('table:'):
            tp, key = mdir[len('table:'):].rsplit(':', 1)            # works for /home/... and C:/... paths
            tp = Path(tp); Bn = np.load(tp)[key].astype(np.float32); src = {'table_file': str(tp), 'key': key, 'table_sha256': hashlib.sha256(tp.read_bytes()).hexdigest()}
            model = None
        else:
            mdir = Path(mdir)
            model = M.ECRO().to(dev); model.mat_states = rows
            model.load_state_dict(torch.load(mdir / 'model.pt', map_location=dev)); model.eval()
            with torch.no_grad():
                f = model.factors(TRN.input_state(gs)); B = model.apply(f, gs, torch.as_tensor(s, device=dev)[None])[0]
            Bn = B.detach().cpu().numpy().astype(np.float32)
            src = {'model_dir': str(mdir), 'model_sha256': hashlib.sha256((mdir / 'model.pt').read_bytes()).hexdigest()}
        np.savez_compressed(out / f'table_{tag}.npz', B=Bn, s=s)
        t0 = time.perf_counter(); E.readout(ctx, L, Bn, out, tag); t_read = time.perf_counter() - t0
        Bf = P.fl(Bn); frames = []
        for i in range(E.NF):
            acc, Tm = ctx.render(L, 4, 4000 + i, 'ecro', B=Bf, b=4); frames.append(Tm['wall_s'])
            if i == 0:
                np.savez_compressed(out / f'{tag}_spp4.npz', **P.pack(acc, W, H, 4))
        meta[tag] = {**src, 'xml': xml, 'mitsuba': P.mi.__version__, 'gpu': torch.cuda.get_device_name(0),
                     'readout_2x512_s': t_read, 'frame_4spp_wall_s_median_warm': float(np.median(frames[2:])), 'table_sum': float(Bn.sum()),
                     'table_finite': bool(np.isfinite(Bn).all()), 'table_min': float(Bn.min())}
        json.dump(meta, open(out / 'eval_meta.json', 'w'), indent=1)
        print('EVAL', tag, json.dumps(meta[tag]), flush=True)
        del model; torch.cuda.empty_cache()


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
    sys.stdout.flush(); os._exit(0)
