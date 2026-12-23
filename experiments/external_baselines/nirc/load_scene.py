"""Headless Falcor 7 scene-load check: python load_scene.py <scene file> [...]. Prints load time and stats per scene."""
import sys, time
import falcor
dev = falcor.Device(type=falcor.DeviceType.D3D12)
for path in sys.argv[1:]:
    tb = falcor.Testbed(width=64, height=64, create_window=False, device=dev)
    t = time.time()
    try:
        tb.load_scene(path)
        s = tb.scene
        print(f"LOADED {time.time()-t:.1f}s {path} | {s.stats if hasattr(s,'stats') else ''}"[:600], flush=True)
    except Exception as e:
        print(f"FAILED {path}: {e}"[:600], flush=True)
