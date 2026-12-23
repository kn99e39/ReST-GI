"""RNA environment smoke: load both released Lego checkpoints through the WL35 `neumat` alias,
count parameters and run one CUDA tensor op. Run inside WSL Ubuntu-22.04 with the RNA venv:

    cd /mnt/c/Projects/RNA_relightable-neural-assets
    PYTHONPATH=. .venv/bin/python /mnt/c/Projects/ReST-GI/experiments/external_baselines/rna/smoke_ckpt.py
"""
import sys

import rna
import rna.config
import torch

sys.modules.setdefault("neumat", rna)
sys.modules.setdefault("neumat.config", rna.config)

for name in ("lego", "lego_rt"):
    ck = torch.load(f"data/ckpts/{name}.ckpt", map_location="cpu", weights_only=False)
    n = sum(v.numel() for v in ck["state_dict"].values() if hasattr(v, "numel"))
    print(name, "epoch", ck.get("epoch"), "params", n)
x = torch.randn(1024, 1024, device="cuda")
print("cuda ok", torch.cuda.get_device_name(0), float((x @ x).abs().mean()) > 0)
