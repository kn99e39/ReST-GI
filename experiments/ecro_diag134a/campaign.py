"""Run WL134A evidence serially, recording workstation GPU conditions and command exits."""

import argparse
import csv
import ctypes
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import monotonic, sleep

HERE = Path(__file__).resolve().parent
NSYS = Path("C:/Program Files/NVIDIA Corporation/Nsight Systems 2026.1.3/target-windows-x64/nsys.exe")
WORKLOADS = ("sphere_bounce", "sphere_fix", "prism_fix", "lens_fix", "camera")


def nvidia(fields, kind):
    result = subprocess.run(["nvidia-smi", f"--query-{kind}={fields}", "--format=csv,noheader,nounits"],
                            capture_output=True, text=True, timeout=12, check=True,
                            creationflags=subprocess.CREATE_NO_WINDOW)
    return [[x.strip() for x in row] for row in csv.reader(result.stdout.splitlines()) if row]


def descendants(parent):
    """Snapshot PIDs for this worker tree to exclude the campaign's own GPU contexts."""
    class Entry(ctypes.Structure):
        _fields_ = [("size", ctypes.c_uint32), ("usage", ctypes.c_uint32), ("pid", ctypes.c_uint32),
                    ("heap", ctypes.c_size_t), ("module", ctypes.c_uint32), ("threads", ctypes.c_uint32),
                    ("parent", ctypes.c_uint32), ("priority", ctypes.c_long), ("flags", ctypes.c_uint32),
                    ("name", ctypes.c_wchar * 260)]

    k32 = ctypes.windll.kernel32
    k32.CreateToolhelp32Snapshot.restype = ctypes.c_void_p
    k32.Process32FirstW.argtypes = k32.Process32NextW.argtypes = (ctypes.c_void_p, ctypes.POINTER(Entry))
    k32.CloseHandle.argtypes = (ctypes.c_void_p,)
    handle = k32.CreateToolhelp32Snapshot(2, 0)
    entry = Entry()
    entry.size = ctypes.sizeof(entry)
    relation = {}
    if handle != ctypes.c_void_p(-1).value:
        try:
            present = k32.Process32FirstW(handle, ctypes.byref(entry))
            while present:
                relation[entry.pid] = entry.parent, entry.name
                present = k32.Process32NextW(handle, ctypes.byref(entry))
        finally:
            k32.CloseHandle(handle)
    family = {parent}
    while True:
        added = {pid for pid, (owner, _) in relation.items() if owner in family} - family
        if not added:
            return family, relation
        family.update(added)


def gpu_sample(parent):
    family, processes = descendants(parent)
    gpu = nvidia("utilization.gpu,clocks.sm,memory.used", "gpu")[0]
    contexts = nvidia("pid,process_name,used_gpu_memory", "compute-apps")
    foreign, desktop, unknown = [], [], []
    for pid, name, mem in contexts:
        pid = int(pid)
        if pid in family:
            continue
        exe = processes.get(pid, (None, ""))[1].lower()
        if mem.isdigit() or any(s in exe or s in name.lower() for s in ("python", "mitsuba", "blender", "wsl", "nsys")):
            foreign.append([pid, exe or name, mem])
        elif exe:
            desktop.append([pid, exe, mem])
        else:
            unknown.append([pid, name, mem])
    return {"utc": datetime.now(timezone.utc).isoformat(), "gpu_pct": int(gpu[0]), "sm_mhz": int(gpu[1]),
            "used_mib": int(gpu[2]), "foreign_compute": foreign, "other_desktop_processes": desktop,
            "unidentified_contexts": unknown}


def record(stream, entry):
    print(json.dumps(entry), file=stream, flush=True)


def step(out, name, command, stream, monitoring=True):
    if monitoring:
        quiet, limit = 0, monotonic() + 180
        while quiet < 3:
            sample = gpu_sample(os.getpid())
            record(stream, {"step": name, "phase": "gate", **sample})
            quiet = quiet + 1 if not sample["foreign_compute"] and sample["gpu_pct"] <= 10 else 0
            if monotonic() >= limit:
                raise RuntimeError(f"No quiet, uncontended GPU gate for {name}")
            sleep(1)
    print(name, flush=True)
    with (out / f"{name}.log").open("w", encoding="utf-8") as log:
        proc = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                creationflags=subprocess.CREATE_NO_WINDOW)
        record(stream, {"step": name, "command": command, "pid": proc.pid})
        if monitoring:
            while proc.poll() is None:
                record(stream, {"step": name, "phase": "running", **gpu_sample(proc.pid)})
                sleep(2)
        result = proc.wait()
    record(stream, {"step": name, "exit": result})
    if result:
        raise RuntimeError(f"{name} exited {result}. Inspect {out / (name + '.log')}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("modes", nargs="*", default=["tier1", "complete", "trace", "sink"])
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    env = {"D01_LOOP_RECORD": "0", "PYTHONDONTWRITEBYTECODE": "1", "PYTHONIOENCODING": "utf-8"}
    os.environ.update(env)
    runner = [sys.executable, "-u", str(HERE / "diagnose.py")]
    with (out / "campaign.jsonl").open("a", encoding="utf-8") as stream:
        record(stream, {"environment_overrides": env, "profiler": str(NSYS)})
        for mode in args.modes:
            if mode in ("tier1", "complete", "sink"):
                step(out, mode, runner + [mode, str(out / f"{mode}.json")], stream)
            elif mode == "locked_bounce":
                atoms = out / "bounce_atoms.pt"
                step(out, "lock_bounce", runner + ["lock_bounce", str(atoms)], stream)
                extra = ["--only", "sphere_bounce", "--locked-atoms", str(atoms)]
                step(out, "bounce_tier1", runner + ["tier1", str(out / "bounce_tier1.json"), *extra], stream)
                root = out / "trace_locked_bounce"
                command = [str(NSYS), "profile", "--trace=cuda,nvtx", "--sample=none", "--cpuctxsw=none",
                           "--cuda-memory-usage=true", "--force-overwrite=true", "--output", str(root),
                           *runner, "trace", str(root.with_suffix(".json")), *extra]
                step(out, root.name, command, stream)
                command = [str(NSYS), "export", "--type=sqlite", "--force-overwrite=true", "--output",
                           str(root.with_suffix(".sqlite")), str(root.with_suffix(".nsys-rep"))]
                step(out, "export_locked_bounce", command, stream, monitoring=False)
            elif mode in ("causal", "causal_trace"):
                entry = [sys.executable, "-u", str(HERE / "causal.py")]
                if mode == "causal":
                    step(out, mode, entry + [str(out / "causal.json")], stream)
                else:
                    root = out / "trace_causal"
                    command = [str(NSYS), "profile", "--trace=cuda,nvtx", "--sample=none", "--cpuctxsw=none",
                               "--cuda-memory-usage=true", "--force-overwrite=true", "--output", str(root),
                               *entry, str(root.with_suffix(".json")), "--trace"]
                    step(out, root.name, command, stream)
                    command = [str(NSYS), "export", "--type=sqlite", "--force-overwrite=true", "--output",
                               str(root.with_suffix(".sqlite")), str(root.with_suffix(".nsys-rep"))]
                    step(out, "export_causal", command, stream, monitoring=False)
            elif mode in ("trace", "deep_sphere_bounce", *WORKLOADS) or mode.startswith("export_"):
                exporting_only = mode.startswith("export_")
                name_or_export = mode.removeprefix("export_")
                for name in WORKLOADS if mode == "trace" else (name_or_export,):
                    workload = name.removeprefix("deep_")
                    if workload not in WORKLOADS:
                        raise ValueError(name)
                    root = out / f"trace_{name}"
                    target = runner + ["trace", str(root.with_suffix(".json")), "--only", workload]
                    if workload != name:
                        target.append("--deep")
                    command = [str(NSYS), "profile", "--trace=cuda,nvtx", "--sample=none", "--cpuctxsw=none",
                               "--cuda-memory-usage=true", "--force-overwrite=true", "--output", str(root), *target]
                    if not exporting_only:
                        step(out, root.name, command, stream)
                    command = [str(NSYS), "export", "--type=sqlite", "--force-overwrite=true", "--output",
                               str(root.with_suffix(".sqlite")), str(root.with_suffix(".nsys-rep"))]
                    step(out, f"export_{name}", command, stream, monitoring=False)
            else:
                raise ValueError(mode)


if __name__ == "__main__":
    main()
