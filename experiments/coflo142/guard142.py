"""WL142: run a harness script unchanged under memory guards.

On Windows both host and GPU allocations are charged to the commit limit of the system, and the PC is shared with other
sessions. A job object caps the committed memory of this process (GUARD_GB, default 24), a watchdog ends the process
when host free memory falls below 12 GB or the commit left to the system below 6 GB, and the CUDA allocator of the
process is capped at a fraction of the card so that GPU memory cannot spill into shared system memory. The script's
numbers are not touched; the guard log records the memory of the process every 20 s.

    python guard142.py <guard log> <gpu fraction> <script> [script arguments]
"""
import ctypes, os, runpy, sys, threading, time
from ctypes import wintypes as W

LOG = open(sys.argv[1], "a", buffering=1)


def say(*a):
    LOG.write(time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a) + "\n"); LOG.flush(); os.fsync(LOG.fileno())


class MEM(ctypes.Structure):
    _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong)] + [(n, ctypes.c_ulonglong) for n in
               ("ullTotalPhys", "ullAvailPhys", "ullTotalPageFile", "ullAvailPageFile", "ullTotalVirtual", "ullAvailVirtual", "x")]


def free_gb():
    m = MEM(); m.dwLength = ctypes.sizeof(MEM)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.ullAvailPhys / 2 ** 30


def limit_process(gb):
    k = ctypes.WinDLL("kernel32", use_last_error=True)

    class BASIC(ctypes.Structure):
        _fields_ = [("PerProcessUserTimeLimit", ctypes.c_longlong), ("PerJobUserTimeLimit", ctypes.c_longlong), ("LimitFlags", W.DWORD),
                    ("MinimumWorkingSetSize", ctypes.c_size_t), ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", W.DWORD),
                    ("Affinity", ctypes.c_size_t), ("PriorityClass", W.DWORD), ("SchedulingClass", W.DWORD)]

    class IO(ctypes.Structure):
        _fields_ = [(n, ctypes.c_ulonglong) for n in ("a", "b", "c", "d", "e", "f")]

    class EXT(ctypes.Structure):
        _fields_ = [("Basic", BASIC), ("Io", IO), ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
                    ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t)]
    k.CreateJobObjectW.restype = W.HANDLE
    k.GetCurrentProcess.restype = W.HANDLE
    k.SetInformationJobObject.argtypes = [W.HANDLE, ctypes.c_int, ctypes.c_void_p, W.DWORD]
    k.AssignProcessToJobObject.argtypes = [W.HANDLE, W.HANDLE]
    job = k.CreateJobObjectW(None, None)
    info = EXT()
    info.Basic.LimitFlags = 0x100
    info.ProcessMemoryLimit = int(gb * 2 ** 30)
    return bool(k.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info)) and k.AssignProcessToJobObject(job, k.GetCurrentProcess()))


def commit_gb():
    """(committed bytes of this process, commit still available to the system), GB."""
    class PMC(ctypes.Structure):
        _fields_ = [("cb", W.DWORD), ("PageFaultCount", W.DWORD)] + [(n, ctypes.c_size_t) for n in (
            "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage", "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage",
            "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage", "PrivateUsage")]
    c = PMC(); c.cb = ctypes.sizeof(PMC)
    k = ctypes.WinDLL("kernel32"); k.GetCurrentProcess.restype = W.HANDLE
    ps = ctypes.WinDLL("psapi"); ps.GetProcessMemoryInfo.argtypes = [W.HANDLE, ctypes.c_void_p, W.DWORD]
    ps.GetProcessMemoryInfo(k.GetCurrentProcess(), ctypes.byref(c), c.cb)
    m = MEM(); m.dwLength = ctypes.sizeof(MEM)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return c.PrivateUsage / 2 ** 30, m.ullAvailPageFile / 2 ** 30


def watch():
    peak, top, last = 1e9, 0.0, 0.0
    while True:
        f = free_gb()
        own, room = commit_gb()
        if f < 12 or room < 6:
            say("WATCHDOG: host free GB", round(f, 1), "system commit left GB", round(room, 1), "own commit GB", round(own, 1), ": process ends"); os._exit(4)
        if f < peak - 4 or own > top + 2 or time.time() - last > 20:
            peak, top, last = min(peak, f), max(top, own), time.time()
            say("host free GB", round(f, 1), "own commit GB", round(own, 1), "system commit left GB", round(room, 1))
        time.sleep(0.2)


if __name__ == "__main__":
    fraction, script = float(sys.argv[2]), sys.argv[3]
    say("guarded start", script, sys.argv[4:], "job limit GB", os.environ.get("GUARD_GB", "24"), ":", limit_process(float(os.environ.get("GUARD_GB", "24"))), "host free GB", round(free_gb(), 1))
    threading.Thread(target=watch, daemon=True).start()
    import torch
    torch.cuda.set_per_process_memory_fraction(fraction)
    sys.argv = [script] + sys.argv[4:]
    sys.path.insert(0, os.path.dirname(os.path.abspath(script)))
    try:
        runpy.run_path(script, run_name="__main__")
    except BaseException as e:
        say("guarded end with", type(e).__name__, str(e)[:300]); raise
    say("guarded end ok, peak GPU GB", round(torch.cuda.max_memory_allocated() / 2 ** 30, 2))
