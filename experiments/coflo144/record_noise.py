"""Noise of the stored Global targets, from two independent records (CPU).

    python record_noise.py RECORDS_FOLDER
"""

import math
import sys

import torch
torch.set_num_threads(4)
D = sys.argv[1].rstrip("/") + "/"
def bins(n):
    d=torch.load(D+n,map_location="cpu",weights_only=False,mmap=True); o=[]
    for t,u in ((d["target"],d["unit"]),(d["boundary"]["target"],d["boundary"]["unit"])):
        o.append(torch.cat([t[i:i+64].float().sum(2,dtype=torch.float64) for i in range(0,len(t),64)])*u)
    i=d["info"]; print(n,"flux kept",(o[0].sum((0,1))/torch.tensor(i["target_total"])).tolist(),"seconds",i["seconds"],"dark patches",[int((x.sum((1,2))==0).sum()) for x in o],[len(x) for x in o],flush=True)
    b=d["boundary"]["patches"]; return o,b
(a,ba),(b,_)=bins("train_0.pt"),bins("validation.pt")
s=torch.ones(len(a[0]),dtype=bool); s[ba]=False
for name,x,y in (("surface",a[0][s],b[0][s]),("boundary",a[1],b[1])):
    p=lambda x,y: (float((x-y).norm()/math.sqrt(2)/y.norm()),[round(float((x-y)[...,c].norm()/math.sqrt(2)/y[...,c].norm()),4) for c in range(3)])
    print(name,"bin noise",p(x,y),"patch noise",p(x.sum(1),y.sum(1)),"total RGB",y.sum((0,1)).tolist())
