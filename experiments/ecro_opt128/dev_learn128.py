"""WL128 development (non-evidence): short C3 training per fixture (dev seed), validation statistics."""
import json, sys
import torch
import scene128 as S
import learn128 as L

name = sys.argv[1]; steps = int(sys.argv[2]); ntr = int(sys.argv[3])
pl = S.placement(name)
net, rep = L.train(pl, seed=9001, n_train=ntr, n_val=1 << 18, steps=steps, log=print)
print(json.dumps({k: rep[k] for k in ('seconds', 'data_seconds', 'n_params')}))
for k, v in rep['val'].items():
    print(k, {a: round(b, 4) for a, b in v.items()})
torch.save(net.state_dict(), f'../../results/opt128/dev/c3_{name}_dev.pt')
