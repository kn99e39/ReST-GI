"""Positive local tensor-product spline used by WL124.

The domain is one existing active CAR 4x4 sub-cell. The spline has no degree
of freedom in angle or in the transport activation. At any query four
nonnegative bilinear weights sum to one.
"""
import numpy as np


def indices_weights(xy, knots):
    """Sparse row-major index and weights for NumPy coordinate arrays."""
    q = np.clip(np.asarray(xy), 0.0, 1.0) * (knots - 1)
    lo = np.minimum(np.floor(q).astype(np.int64), knots - 2)
    u, v = (q - lo).T
    k = lo[:, 0] + lo[:, 1] * knots
    return (np.stack([k, k + 1, k + knots, k + knots + 1], -1),
            np.stack([(1-u)*(1-v), u*(1-v), (1-u)*v, u*v], -1))


def design(xy, knots):
    ids, w = indices_weights(xy, knots)
    mat = np.zeros((len(ids), knots**2), dtype=np.float64)
    mat[np.arange(len(ids))[:, None], ids] = w
    return mat


def cell_design(cells, knots):
    """Exact rectangular footprint averages of nodal hats for uniform area."""
    cuts = np.linspace(0, 1, cells+1)
    nodes = np.linspace(0, 1, knots)
    one = np.zeros((cells, knots), np.float64)
    for k, (l, r) in enumerate(zip(cuts[:-1], cuts[1:])):
        ps = np.r_[l, nodes[(nodes>l)&(nodes<r)], r]
        val = np.maximum(1-(knots-1)*np.abs(ps[:,None]-nodes),0)
        one[k] = ((val[1:]+val[:-1])*0.5*np.diff(ps)[:,None]).sum(0)/(r-l)
    return np.einsum('ya,xb->yxab',one,one).reshape(cells*cells,knots*knots)


def grid_index(xy, n=4):
    uv = np.minimum(np.floor(np.clip(np.asarray(xy),0,1)*n).astype(np.int64),n-1)
    return uv[:,0]+n*uv[:,1]


def positive_lsq(a, b, weights=None, steps=240):
    """Batched nonnegative least squares with monotone accelerated projection.

    a [samples, coeff] (or [records, samples, coeff]), b [records, samples, channels].
    Weights belong to the observed physical measure, not to the model.
    """
    a=np.asarray(a,np.float64)
    b=np.asarray(b,np.float64)
    w=np.ones(b.shape[:-1],np.float64) if weights is None else np.asarray(weights,np.float64)
    wa=a*w[...,None]
    g=np.einsum('...sk,...sl->...kl',wa,a)
    r=np.einsum('...sk,...sc->...kc',wa,b)
    lip=np.linalg.eigvalsh(g)[...,-1,None,None].clip(1e-24)
    x=np.maximum(np.linalg.pinv(g,rcond=1e-10)@r,0)
    z=x.copy()
    t=1.0
    for _ in range(steps):
        nxt=np.maximum(z-(g@z-r)/lip,0)
        t1=(1+np.sqrt(1+4*t*t))*0.5
        # Restart on overshoot. The fixed solve remains deterministic.
        restart=((z-nxt)*(nxt-x)).sum(axis=(-2,-1),keepdims=True)>0
        z=np.where(restart,nxt,nxt+((t-1)/t1)*(nxt-x))
        x,t=nxt,t1
    grad=g@x-r
    residual=np.maximum(np.abs(np.where(x>1e-12,grad,np.minimum(grad,0))).max(axis=(-2,-1)),0)
    normal=np.abs(r).max(axis=(-2,-1)).clip(1e-30)
    return x, residual/normal


def torch_lookup(xy, knots):
    import torch
    q=xy.clamp(0,1)*(knots-1)
    lo=q.floor().long().clamp(max=knots-2)
    u,v=(q-lo).unbind(-1)
    k=lo[...,0]+knots*lo[...,1]
    return (torch.stack((k,k+1,k+knots,k+knots+1),-1),
            torch.stack(((1-u)*(1-v),u*(1-v),(1-u)*v,u*v),-1))
