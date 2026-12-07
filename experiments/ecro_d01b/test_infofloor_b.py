"""WL119B pre-freeze test of the decoder-floor estimator (infofloor_b) on synthetic data with the Stage C noise structure (numpy only):
every light's target field is computed with the SAME noisy operator realisation per chain set (common random numbers across lights),
four independent sets A, B, C, D. Cases:
  1 the target is an exact linear function of the input: the noise-corrected floor must be ~0 while the raw floor is not;
  2 the target depends on a hidden variable the input does not carry: the corrected floor must recover the known information loss.
  python test_infofloor_b.py   (exit 1 on failure)"""
import math, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(1, str(HERE.parent / 'ecro_d01'))
import infofloor_b as IF  # noqa: E402

FAILS = []


def check(name, cond, info=''):
    print(('PASS ' if cond else 'FAIL ') + name + (f'  [{info}]' if info else ''))
    if not cond:
        FAILS.append(name)


def make(case, seed=0, n_light=2048, n_in=96, n_out=128, op_noise=0.05):
    rng = np.random.default_rng(seed)
    X = np.abs(rng.normal(size=(n_out, n_in))) / n_in                                 # true nonnegative operator
    S = np.abs(rng.normal(size=(n_light, n_in))) * (rng.random((n_light, n_in)) < 0.3)  # sparse nonnegative inputs
    H = np.abs(rng.normal(size=(n_light, 8)))                                         # hidden variable (case 2)
    Y = np.abs(rng.normal(size=(n_out, 8))) / 8
    hidden = case == 2
    out = {}
    for k in 'ABCD':
        Xk = X * (1 + op_noise * rng.normal(size=X.shape))                            # one operator realisation per chain set (CRN)
        F = S @ Xk.T
        if hidden:
            F = F + 0.3 * (H @ Y.T) * F.mean() / max((H @ Y.T).mean(), 1e-12)
        out[k] = F
    true = S @ X.T + (0.3 * (H @ Y.T) * (S @ X.T).mean() / max((H @ Y.T).mean(), 1e-12) if hidden else 0)
    sA = S * (1 + 0.01 * rng.normal(size=S.shape)); sB = S * (1 + 0.01 * rng.normal(size=S.shape))
    return sA, sB, out, true


def floor(sA, sB, F, n_train=1536):
    trn = np.arange(n_train); te = np.arange(n_train, len(sA))
    Fm = 0.5 * (F['C'] + F['D'])
    lam, _ = IF.cv_lambda(sA[trn], Fm[trn], [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1])
    WC, WD = IF.fit_pair(sA[trn], F['C'][trn], F['D'][trn], lam)
    P, N = IF.predict(sB[te], WC, WD)
    return IF.debiased(P, P, F['A'][te], F['B'][te], (N, N))


def main():
    sA, sB, F, true = make(1)
    r = floor(sA, sB, F)
    check('case 1 (exactly linear): corrected floor ~ 0', r['bin'] < 0.02, f"corrected {r['bin']:.4f}, raw {r['bin_raw']:.4f}")
    check('case 1: raw floor carries the target noise (raw > 2 x corrected)', r['bin_raw'] > 2 * r['bin'], f"raw {r['bin_raw']:.4f}")
    sA, sB, F, true = make(2)
    # the best linear decoder from S cannot see H: its error vs the true field is the information loss
    trn = np.arange(1536); te = np.arange(1536, len(sA))
    W = np.linalg.lstsq(np.vstack([sA[trn], 0 * sA[:1]]), np.vstack([true[trn], 0 * true[:1]]), rcond=None)[0]
    Pt = sB[te] @ W
    loss = math.sqrt(((Pt - true[te]) ** 2).sum() / (true[te] ** 2).sum())
    r = floor(sA, sB, F)
    check('case 2 (hidden variable): corrected floor recovers the information loss', abs(r['bin'] - loss) < 0.25 * loss + 0.01,
          f"corrected {r['bin']:.4f}, oracle loss {loss:.4f}, raw {r['bin_raw']:.4f}")
    print('ALL PASS' if not FAILS else f'{len(FAILS)} FAILED: {FAILS}')
    sys.exit(1 if FAILS else 0)


if __name__ == '__main__':
    main()
