# Mogwai script: ReSTIR PT (Falcor 4.4) demo graph on a chosen scene, capturing EXR/PNG frames, then exit.
# Usage (cwd C:/Projects/ReSTIR_PT, interactive desktop session needed for the swapchain):
#   Bin\x64\Release\Mogwai.exe --script=<this file> --logfile=<log>
# Env XB_SCENE:  scene path (absolute, or relative to Falcor's data search paths). Default: the shipped
#                VeachAjar/VeachAjarAnimated.pyscene that ReSTIRPTDemo.py loads.
# Env XB_OUT:    output directory (default ./xb_out).  XB_NAME: capture base filename (default restirpt).
# Env XB_FRAMES: comma list of frames to capture (default 10,60,120).  XB_RES: WxH (default 1920x1080).
import os

_demo = os.path.join(os.getcwd(), "Source", "Mogwai", "Data", "ReSTIRPTDemo.py")
exec(open(_demo).read())  # builds graph_ReSTIRPT, adds it and loads VeachAjarAnimated

scene = os.environ.get("XB_SCENE", "")
if scene:
    m.loadScene(scene)

out_dir = os.environ.get("XB_OUT", os.path.join(os.getcwd(), "xb_out"))
frames = [int(f) for f in os.environ.get("XB_FRAMES", "10,60,120").split(",")]
w, h = (int(x) for x in os.environ.get("XB_RES", "1920x1080").split("x"))
os.makedirs(out_dir, exist_ok=True)

m.resizeSwapChain(w, h)
m.frameCapture.outputDir = out_dir
m.frameCapture.baseFilename = os.environ.get("XB_NAME", "restirpt")
m.frameCapture.addFrames(m.activeGraph, frames)
m.clock.exitFrame = max(frames) + 1
