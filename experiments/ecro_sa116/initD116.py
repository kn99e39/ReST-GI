"""WL116 Stage D execution helper (no scientific change): write the ECRO-CARM initial state dicts for CAM1 / CAM2 and every ladder rung
with the torch build that initialised the matched controls (local torch 2.7.1: B1 / B2 / CAR1 / CAR2), so that training on a machine
with another torch build starts from the IDENTICAL initialisation. Records the ECRO-CAR-part sha256 and the B shared-parameter check.
  python initD116.py OUT_DIR
"""
import hashlib, json, sys
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
for d in (HERE, HERE.parent / 'ecro_sr115', HERE.parent / 'ecro_sss113', HERE.parent / 'ecro86', HERE.parent / 'ecro_material100', HERE.parent / 'ecro_fd114'):
    sys.path.insert(0, str(d))
import common116 as C  # noqa: E402
import model115 as MC  # noqa: E402
import model116 as MM  # noqa: E402
import tracer116 as T6  # noqa: E402

sha = lambda ps: hashlib.sha256(b''.join(p.detach().cpu().numpy().tobytes() for p in ps)).hexdigest()


def main(out):
    out = Path(out); out.mkdir(parents=True, exist_ok=True); rec = {'torch': torch.__version__}
    for arm, seed in C.ARM_SEEDS.items():
        torch.manual_seed(seed); np.random.seed(seed); ref = MC.ECROCAR(); r_sha = sha(ref.parameters())
        bref = json.loads((C.WL114_ROOT / 'stageC' / ('B1' if arm == 'CAM1' else 'B2') / 'training.json').read_text())['init_param_sha256']
        for rung in T6.LADDER:
            torch.manual_seed(seed); np.random.seed(seed)
            m = MM.ECROCARM(rung)
            car = [p for n_, p in m.named_parameters() if not n_.startswith('head_m')]
            shared = [p for n_, p in m.named_parameters() if not (n_.startswith('head_r') or n_ == 'child_emb' or n_.startswith('head_m'))]
            p = out / f'init_{arm}_{rung}.pt'
            torch.save(m.state_dict(), p)
            rec[f'{arm}_{rung}'] = {'file': p.name, 'sha256': C.sha(p), 'car_part_sha256': sha(car), 'car_ref_sha256': r_sha,
                                    'car_equal': sha(car) == r_sha, 'shared_equal_B': sha(shared) == bref}
    C.jd(rec, out / 'init_manifest.json')
    print(json.dumps({k: (v['car_equal'], v['shared_equal_B']) for k, v in rec.items() if k != 'torch'}), flush=True)


if __name__ == '__main__':
    main(sys.argv[1])
