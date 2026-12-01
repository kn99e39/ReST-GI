"""WL117 Amendment 1 (execution only): installed as sitecustomize.py into the WL117 local venv C:/Users/dna10/rest_rt117_venv.

On Windows, a process that has loaded Dr.Jit >= 1 (Mitsuba 3.9.1 / Dr.Jit 1.5.0) and ends with os._exit(0) terminates with the fail-fast
status 0xC0000409 (Git Bash reports rc 127) AFTER every output has been written (2026-12-01). os._exit = ExitProcess, which still runs
the DLLs' process-detach / static destructors (the crash); a normal interpreter exit also crashes once frozen programs / CUDA graphs
exist. The WL117 / WL101 scripts end with os._exit(0) (a Dr.Jit 0.4.6 shutdown precaution on Linux), so their successful runs were
logged as FAILED. In that case only, this wrapper flushes stdio and ends the process with TerminateProcess(self, code), which skips the
DLL detach handlers (files written with closed handles are already in the OS cache). Dr.Jit 0.4.6 processes and other platforms keep
the original os._exit. Nothing that runs before the exit changes.
"""
import os
import sys

if os.name == 'nt':
    _orig_exit = os._exit

    def _wl117_exit(code=0):
        dj = sys.modules.get('drjit')
        major = 0
        try:
            major = int(str(getattr(dj, '__version__', '0')).split('.')[0]) if dj is not None else 0
        except ValueError:
            pass
        if major >= 1:
            try:
                sys.stdout.flush(); sys.stderr.flush()
            except Exception:                                   # noqa: BLE001
                pass
            import ctypes
            from ctypes import wintypes
            k32 = ctypes.WinDLL('kernel32', use_last_error=True)
            k32.GetCurrentProcess.restype = wintypes.HANDLE
            k32.TerminateProcess.argtypes = [wintypes.HANDLE, wintypes.UINT]
            k32.TerminateProcess.restype = wintypes.BOOL
            k32.TerminateProcess(k32.GetCurrentProcess(), int(code) & 0xFFFFFFFF)
        _orig_exit(code)

    os._exit = _wl117_exit
