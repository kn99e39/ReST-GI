
"""Positive boundary-aware moment states and conservative sparse transfer.

Coordinates are (surface u, surface v, elevation, azimuth) in one coarse
domain. A geometry-fit plane splits that domain. Two linear hats on each
side can approximate ramps independently, with an actual jump at the plane.
A state stores flux moments; decoded nodal radiance is moment / basis measure.
"""
from dataclasses import dataclass

import torch


# A small fixed dictionary of L1-normalized plane normals. The index and
# one split coordinate are the entire per-domain boundary state.
DIRECTIONS = (
    (0,0,1,0), (0,0,0,1), (1,0,0,0), (0,1,0,0),
    (1,0,1,0), (1,0,-1,0), (0,1,1,0), (0,1,-1,0),
    (1,0,0,1), (1,0,0,-1), (0,1,0,1), (0,1,0,-1),
    (0,0,1,1), (0,0,1,-1), (1,1,0,0), (1,-1,0,0),
)
COUNTS = {"coarse":1,"native":4,"refined":8,"fixed":4,"ibft2":2,"ibft4":4}


def directions(device, dtype):
    n=torch.tensor(DIRECTIONS,device=device,dtype=dtype)
    return n/n.abs().sum(1,keepdim=True)


@dataclass
class Boundary:
    index: torch.Tensor                     # uint8 on device
    threshold: torch.Tensor                 # fp16 on device

    @property
    def nbytes(self):
        return self.index.nbytes+self.threshold.nbytes


def fit_boundary(q,geometry,min_fraction=.125):
    """Choose geometry-predictive splits from [domain, sample, ...].

    Geometry features can distinguish escape, surface class and endpoint.
    They contain neither current light, photon flux, training labels nor camera.
    Between-side variance reduction selects the plane, with a fixed support gate.
    """
    n=directions(q.device,q.dtype)
    cuts=q.new_tensor((.25,.375,.5,.625,.75))
    index=[]
    threshold=[]
    for points,geom in zip(q.split(256),geometry.split(256)):
        z=(points-.5)@n.T+.5
        mask=(z[:,:,:,None]>=cuts).flatten(2).to(q.dtype)
        frac=mask.mean(1)
        geom=geom.to(q.dtype)
        d=geom-geom.mean(1,keepdim=True)
        cov=mask.transpose(1,2)@d/points.shape[1]
        gain=cov.square().sum(-1)/(frac*(1-frac)).clamp_min(1e-8)
        keep=(frac>=min_fraction)&(frac<=1-min_fraction)
        score=torch.where(keep,gain,-1.)
        best=score.argmax(1)
        best=torch.where(score.amax(1)>1e-9,best,torch.full_like(best,2))
        index.append((best//len(cuts)).to(torch.uint8))
        threshold.append(cuts[best%len(cuts)].to(torch.float16))
    return Boundary(torch.cat(index),torch.cat(threshold))


def stencil(kind,dom,q,boundary=None):
    """Return two logical coefficient IDs and weights, or one for scalar arms."""
    k=COUNTS[kind]
    q=q.clamp(0,1)
    if kind in ("native","refined","coarse"):
        addr = (q[:,2:]>=.5).long()
        j=addr[:,0]*2+addr[:,1] if k>1 else torch.zeros_like(dom)
        if k==8:
            j=j*2+(q[:,0]>=.5).long()
        return (dom*k+j)[:,None],torch.ones_like(q[:,:1])
    if kind=="fixed":
        s=q[:,2]
        h=.5
    else:
        n=directions(q.device,q.dtype)[boundary.index[dom].long()]
        s=((q-.5)*n).sum(1)+.5
        h=boundary.threshold[dom].to(q.dtype)
    side=(s>=h).long()
    if kind=="ibft2":
        return (dom*k+side)[:,None],torch.ones_like(q[:,:1])
    a=torch.where(side.bool(),(s-h)/(1-h),s/h).clamp(0,1)
    row=dom*k+side*2
    return torch.stack((row,row+1),1),torch.stack((1-a,a),1)


def moment(ids,weights,sample,n):
    """Integrate sample flux or measure times the basis function."""
    shape=sample.shape[1:]
    wt=weights[(...,)+(None,)*len(shape)]
    vals=wt*sample[:,None]
    return vals.new_zeros((n,*shape)).index_add_(0,ids.reshape(-1),vals.flatten(0,1))


def reconstruct(ids,weights,nodal):
    """Evaluate pre-normalized coefficients with their reconstruction basis."""
    ndim=nodal.ndim-1
    return (nodal[ids]*weights[(...,)+(None,)*ndim]).sum(1)


def decode(moments,measure):
    """Lumped (positive) projection. Exact zero for unsampled coefficients."""
    den=measure[(...,)+(None,)*(moments.ndim-1)]
    return torch.where(den>0,moments/den.clamp_min(1e-30),0.)


@dataclass
class Transfer:
    matrix: torch.Tensor
    source_measure: torch.Tensor

    def __call__(self,b):
        return torch.sparse.mm(self.matrix,b)

    @property
    def nbytes(self):
        m=self.matrix
        return (m.crow_indices().nbytes+m.col_indices().nbytes+m.values().nbytes+
                self.source_measure.nbytes)


def transfer(source,targets,n_in,n_out,sample_measure):
    """Build the expectation of basis-overlap pushforward under a fixed map.

    source: [sample] basis stencil, targets: sequence of
    (source lane, output stencil, branch gain). A delta contributes at the
    mapped coordinate, never as a regular directional density. Escapes
    remain in the denominator. Output is already a receiving flux moment.
    """
    src_ids,src_weights=source
    total=moment(src_ids,src_weights,sample_measure,n_in)
    entries=[]
    values=[]
    for lanes,(dest,weight),gain in targets:
        idx=src_ids[lanes]
        m=sample_measure[lanes,None]*src_weights[lanes]
        normal=total[idx]
        m=torch.where(normal>0,m/normal.clamp_min(1e-30),0)
        outer=weight[:,:,None]*(m*gain[:,None])[:,None]
        keep=outer>0
        entries.append((dest[:,:,None]*n_in+idx[:,None,:]).expand_as(outer)[keep])
        values.append(outer[keep])
    if entries:
        key=torch.cat(entries)
        val=torch.cat(values)
    else:
        key=torch.empty(0,dtype=torch.long,device=total.device)
        val=total.new_empty(0)
    ii=torch.stack((key//n_in,key%n_in))
    coo=torch.sparse_coo_tensor(ii,val,(n_out,n_in)).coalesce()
    csr=coo.to_sparse_csr()
    resident=torch.sparse_csr_tensor(csr.crow_indices().to(torch.int32),
                                    csr.col_indices().to(torch.int32),csr.values(),
                                    size=csr.shape)
    return Transfer(resident,total)
