"""NIRCPython runtime smoke: import the Falcor 7 python module from the NIRC venv, create a headless
D3D12 device, load the shipped Cornell Box pyscene and check torch CUDA. Run via run_nirc_local.bat."""
import os, sys
import torch
import falcor
print("falcor", getattr(falcor, "__version__", "?"), "torch", torch.__version__, torch.cuda.get_device_name(0))
dev = falcor.Device(type=falcor.DeviceType.D3D12)
print("device", dev.info.adapter_name if hasattr(dev, "info") else dev)
tb = falcor.Testbed(width=256, height=256, create_window=False, device=dev)
scene = os.path.join(r"C:\Projects\NIRC_NIRCPython\scripts\ours\models", "CornellBox", "cornell_box.pyscene")
tb.load_scene(scene)
print("scene loaded", tb.scene is not None)
