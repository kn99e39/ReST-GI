"""Frozen CAR transport backbone, trainable output coefficient generator."""
import torch
import torch.nn as nn
import torch.nn.functional as Fn

from backend124 import RP, NB
from basis124 import torch_lookup

ARMS={"pc16":(4,False),"fsr9":(3,True),"fsr16":(4,True)}


class Refinement(nn.Module):
    """One source-independent decoder. The only learned changes are this head and its node code."""
    def __init__(self, model, arm, seed):
        super().__init__()
        self.knots,self.functional=ARMS[arm]
        p=model.head_r[0].in_features
        d=model.head_a[0].out_features
        t=d+16+8+8+3+5
        assert p==t
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.mlp=RP.M.mlp(p,d,3*model.R,2)
            self.node_code=nn.Parameter(torch.randn(self.knots**2,8)*.1)
            with torch.no_grad():
                self.mlp[-1].bias.fill_(-2.0)

    def node_desc(self, children):
        """Sample only geometry descriptors at the spline nodes.

        The archived 4x4 array is a deterministic geometry sample field.
        Positions between its centre locations use clamped bilinear coordinates.
        No transport target or current source is present in this arithmetic.
        """
        if not self.functional:
            return children
        k=self.knots
        uv=torch.linspace(0,1,k,device=children.device)
        y,x=torch.meshgrid(uv,uv,indexing="ij")
        xy=torch.stack((x.flatten(),y.flatten()),-1)
        a=((4*xy-.5)/3).clamp(0,1)
        ids,w=torch_lookup(a,4)
        return (children[:,ids]*w[None,:,:,None]).sum(2)

    def factor(self, token, direction_and_embed, sub_embed, parent_desc, node_desc, node_id):
        x=torch.cat((token,direction_and_embed,sub_embed,self.node_code[node_id],parent_desc,node_desc),-1)
        return Fn.softplus(self.mlp(x)).unflatten(-1,(3,-1))

    def training_query(self, b, ownership):
        """Evaluate an actual point for separately supervised single/global response."""
        if self.functional:
            ids,w=torch_lookup(b["xy"],self.knots)
        else:
            ij=(b["xy"].clamp(0,1)*4).floor().long().clamp(max=3)
            ids=(ij[:,0]+4*ij[:,1])[:,None]
            w=torch.ones_like(ids,dtype=b["xy"].dtype)
        count=ids.shape[1]
        repeat=lambda v:v.repeat_interleave(count,dim=0)
        node=b["nodes"][torch.arange(len(ids),device=ids.device)[:,None],ids].flatten(0,1)
        fac=self.factor(repeat(b["token"]),repeat(b["be"]),repeat(b["se"]),
                        repeat(b["pd"]),node,ids.flatten())
        rgb=torch.einsum("ncr,nkcr->nkc",fac,repeat(ownership))
        return (rgb.reshape(-1,count,2,3)*w[:,:,None,None]).sum(1)

    @torch.no_grad()
    def contract(self, token, be, sub_embed, parent_desc, node_desc, activation, limit=32768):
        """Stream factor tiles into a compact GPU RGB coefficient table.

        Factors have the original rank. Each tile is immediately contracted
        before camera readout and released. No enlarged child-radiance grid is built.
        """
        ac,nodes,k=token.shape[0],self.knots**2,NB
        # Split the first affine map exactly as the historical optimized
        # generator does. Project each direction and each active node once.
        layer=self.mlp[0]
        width=token.shape[-1]
        geo=torch.cat((token[:,None].expand(-1,nodes,-1),
                       sub_embed[:,None].expand(-1,nodes,-1),
                       self.node_code[None].expand(ac,-1,-1),
                       parent_desc[:,None].expand(-1,nodes,-1),node_desc),-1)
        geo_w=torch.cat((layer.weight[:,:width],layer.weight[:,width+16:]),1)
        spatial=Fn.linear(geo,geo_w,layer.bias).flatten(0,1)
        angular=Fn.linear(be,layer.weight[:,width:width+16])
        result=torch.empty((ac*nodes*k,3),device=token.device,dtype=token.dtype)
        yy=activation.repeat_interleave(nodes,dim=0)
        for i in range(0,len(result),limit):
            rows=torch.arange(i,min(i+limit,len(result)),device=token.device)
            loc=rows//k
            h=Fn.silu(spatial[loc]+angular[rows%k])
            fac=Fn.softplus(self.mlp[4](Fn.silu(self.mlp[2](h)))).unflatten(-1,(3,-1))
            result[i:i+len(rows)]=(fac*yy[loc]).sum(-1)
        return result.view(ac,nodes,k,3)


def parts(f,gs,s):
    """Original Gen117 activation ownership, using its exact weighted gather."""
    u=torch.einsum("nmcr,lnmc->lncr",f["c"],s)
    aq=torch.einsum("ndcr,lncr->lndc",f["a"],u).flatten(1,2)
    idx=(gs.hit.clamp_min(0)*NB+gs.dbin).reshape(-1)
    from backend124 import KA
    v=aq[:,idx].reshape(len(s),gs.N,NB,KA,3)
    v=v*(gs.hit>=0).reshape(1,gs.N,NB,KA,1)
    rw=RP.M.ray_weights()
    w=torch.as_tensor(rw,device=v.device).view(1,1,NB,KA,1)
    e=(v*w).sum(3)
    y1=torch.einsum("nmcr,lnmc->lncr",f["c"],e)
    q=torch.einsum("ncpr,lncr,n->lcp",f["Q"],u,gs.area)
    yg=torch.einsum("ncrp,lcp->lncr",f["P"],q)
    return y1,yg
