"""WL112 Stage B: primary-vertex readout of the learned once-scattered table Bq (inst_r112.bq_table) for the 48 ladder
views, plus the same lookup through the patch-permuted Bq (control D uses the identical permutation as for B).

python rq_r112.py      -> OUT/ladder/<v>_rq.npz (rq, rqp: (3, H, W) fp32), OUT/ladder/bq_table.json (hash)
"""
import numpy as np

import common_r112 as K
import engine_r111 as E
import inst_r112 as I
import ladder_r112 as L
import seq_r111 as SQ
import stageA_r111a as SA

torch = E.torch
C = K.C


def main():
    out = K.OUT / "ladder"
    eng0, audit = SA.setup()
    eng = I.InstEngine(eng0.rt, eng0.Bd, eng0.B)
    eng.state, eng.revision = eng0.state, eng0.revision
    Bq, Bqd = eng.bq_table()
    perm = L.permutation(eng.rt)
    Bqp = Bq.view(-1, I.NB, 3)[torch.as_tensor(perm, device=Bq.device)].contiguous()
    Bqpd = I.R.t2d(Bqp.view(-1))
    cams = SQ.wl105_cameras()
    names = sorted(k for k in cams if k.startswith("T")) + sorted(k for k in cams if k.startswith("Q"))
    for n in names:
        cam = E.cam_dict(cams[n])
        rq = eng.readout(cam, 4, table=Bqd)["R1"].cpu().numpy()
        rqp = eng.readout(cam, 4, table=Bqpd)["R1"].cpu().numpy()
        np.savez(out / f"{n}_rq.npz", rq=rq, rqp=rqp)
    C.write(out / "bq_table.json", {"Bq_sha256": C.array_sha(Bq.cpu().numpy()), "B_sha256": C.array_sha(eng.B.cpu().numpy()),
                                    "views": names, "admission": audit})
    print("RQ_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
