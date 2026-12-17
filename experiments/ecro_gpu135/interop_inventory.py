import argparse
import json
from pathlib import Path
import mitsuba as mi
import drjit as dr
import torch

mi.set_variant("cuda_ad_rgb")
producer = mi.Float
report = {"mitsuba": mi.__version__, "drjit": dr.__version__, "torch": torch.__version__,
          "drjit_cuda_dlpack": hasattr(producer, "__dlpack__"),
          "drjit_cuda_dlpack_device": hasattr(producer, "__dlpack_device__"),
          "torch_dlpack_consumer": hasattr(torch, "from_dlpack"),
          "scope": "Current interface inventory. Historical legacy export process failure retained in WL134C."}
parser = argparse.ArgumentParser()
parser.add_argument("out", type=Path)
args = parser.parse_args()
args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
print(report)
