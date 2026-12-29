"""Kernels written in CUDA C++, compiled once at run time.

Dr.Jit 0.4 cannot keep a recorded kernel: Python records it again at every launch, half a millisecond for a small one and
several for a large one. Beside a second of GPU work that is nothing; a state build after an edit consists of some dozens of
kernels that run for a tenth of a millisecond each, and the recording was most of its time (WL148A). What needs rays stays in
Dr.Jit. Other kernels that a build launches are written in CUDA C++, in *.cu files beside the modules that use them:

    program = Program(Path(__file__).with_name("example.cu"))
    program.scale(len(x), x, 2.)                                # KERNEL scale(unsigned n, float* x, float s) { LANE(n); x[lane] *= s; }

A source includes kernel.cuh (KERNEL, LANE, vectors) or shapes.cuh of this folder.

The compiler is NVRTC, which comes with torch, so nothing has to be installed. A program is compiled for the present device when
its first kernel is asked for (some tenths of a second) and kept on disk, by its text, the compiler and the device.

A launch goes to torch's current stream and returns at once. It stands in order with torch's operations like one of them; and with
Dr.Jit's kernels as those do: torch's stream is the device's default stream, for which the others wait.

Arguments follow the declaration in the source, which is read here: a tensor for a pointer (on the device, contiguous, of the
declared type), a number for a number, a Struct for a structure, None for a pointer that the kernel does not follow. Whatever does
not fit is an error in Python, not a crash of the device. ``real`` in a source is float or, for the comparisons of the tests,
double (Program(.., real="double"))."""

import ctypes
import hashlib
import os
import re
import sys
import tempfile
import threading
from pathlib import Path

import torch
from torch.utils.weak import WeakTensorKeyDictionary

GROUP = 256                                             # lanes of a block
C = {"int": (ctypes.c_int32, (torch.int32,)), "unsigned": (ctypes.c_uint32, (torch.int32,)), "float": (ctypes.c_float, (torch.float32,)),
     "double": (ctypes.c_double, (torch.float64,)), "long long": (ctypes.c_int64, (torch.int64,)), "unsigned char": (ctypes.c_uint8, (torch.uint8, torch.bool)),
     "unsigned short": (ctypes.c_uint16, (torch.int16, torch.uint16, torch.float16)),
     "bool": (ctypes.c_uint8, (torch.bool,))}            # type in the source -> of a number, of a tensor's elements
_programs, _where, _thread, _lock = {}, {}, threading.local(), threading.RLock()
_on_host = WeakTensorKeyDictionary()


# ---------------------------------------------------------------------------------------------------- the libraries
def _open(names, folders=()):
    for name in names:
        for path in (*(str(Path(f) / name) for f in folders), name):
            try:
                return ctypes.CDLL(path)
            except OSError:
                pass
    raise RuntimeError(f"none of these libraries was found: {', '.join(names)} (searched in {', '.join(map(str, folders))} and the system's places)")


class _Libraries:
    """The driver's library and the compiler's, opened when they are needed."""

    def __init__(self):
        self._driver = self._compiler = None

    @property
    def driver(self):
        if self._driver is None:
            self._driver = _open(["nvcuda.dll"] if sys.platform == "win32" else ["libcuda.so.1", "libcuda.so"])
        return self._driver

    @property
    def compiler(self):
        if self._compiler is None:
            home = Path(torch.__file__).parent
            if sys.platform == "win32":
                folders = [home / "lib"]
                names = sorted((p.name for p in (home / "lib").glob("nvrtc64_*_0.dll")), reverse=True) or ["nvrtc64_120_0.dll"]
            else:
                folders = [home / "lib", *home.parent.glob("nvidia/cuda_nvrtc/lib"), *home.parent.glob("nvidia/*/lib")]
                names = sorted({p.name for f in folders for p in f.glob("libnvrtc.so.*")} | {p.name for p in (home / "lib").glob("libnvrtc-*.so*")}, key=len)
                names = [n for n in names if "builtins" not in n] + ["libnvrtc.so.12", "libnvrtc.so"]
            self._compiler = _open(names, folders)
        return self._compiler


LIB = _Libraries()


def _driver_call(name, *args):
    code = getattr(LIB.driver, name)(*args)
    if code:
        text = ctypes.c_char_p()
        LIB.driver.cuGetErrorString(code, ctypes.byref(text))
        raise RuntimeError(f"{name}: {(text.value or b'unknown error').decode()} ({code})")


def _compiler_call(name, *args):
    code = getattr(LIB.compiler, name)(*args)
    if code:
        LIB.compiler.nvrtcGetErrorString.restype = ctypes.c_char_p
        raise RuntimeError(f"{name}: {LIB.compiler.nvrtcGetErrorString(code).decode()} ({code})")


_streams = {}


def stream():
    """The handle of torch's current stream. (torch.cuda.current_stream makes an object at every question: 2 us, of the 12 us that a launch takes the host.)"""
    ask = getattr(torch._C, "_cuda_getCurrentStream", None)
    if ask is None or not getattr(_thread, "ready", False):
        return ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
    which = ask(torch._C._cuda_getDevice())
    if which not in _streams:
        _streams[which] = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
    return _streams[which]


def upload(x, dtype):
    """Numbers of the host as a tensor on the device. The copy stands in order on torch's stream and waits for nothing."""
    return torch.as_tensor(x, dtype=dtype).contiguous().to("cuda", non_blocking=True)


_TOLD = Path(__file__).with_name("told.cu")


class Told:
    """Numbers of the device on their way to the host: Told(x) sends a tensor off, numbers() waits until the device has come to that place in the present stream (not to what was sent after it, or by another
    stream) and gives them as an array, which holds until ``again`` is used for the next ones. A kernel writes them (told.cu): the copies of all streams stand in one line, and one that waits for its
    stream holds up those of the others behind it (Dining Room: an answer of 60 us came after 1.2 ms)."""

    def __init__(self, x, again=None):
        if again is not None and again.memory.numel() >= x.numel() and again.memory.dtype == x.dtype:
            self.memory = again.memory
        else:
            self.memory = torch.empty(max(x.numel(), 1), dtype=x.dtype)
            self.memory = self.memory.pin_memory() if x.is_cuda else self.memory
        self.shape, self.there = tuple(x.shape), None
        x, memory = x.reshape(-1), self.memory[:x.numel()]
        if x.is_cuda and x.dtype in (torch.int32, torch.bool, torch.uint8):
            run = Program(_TOLD)
            (run.tell_numbers if x.dtype == torch.int32 else run.tell_bytes)(x.numel(), x.contiguous(), memory)
        else:
            memory.copy_(x, non_blocking=True)
        if x.is_cuda:
            self.there = torch.cuda.Event()
            self.there.record()

    def numbers(self):
        if self.there is not None:
            self.there.synchronize()
            self.there = None
        count = 1
        for n in self.shape:
            count *= n
        return self.memory[:count].numpy().reshape(self.shape)


def on_host(x):
    """The numbers of a tensor as an array on the host. Fetching them waits for the device, so they are kept for as long as the tensor lives: for the lists
    and masks a scene is set up with (the patches of an object, the group of every patch), which nobody writes to."""
    if x not in _on_host:
        _on_host[x] = x.cpu().numpy()
    return _on_host[x]


def run_of(rows):
    """The first of these rows (an index tensor) where they count up by one, so that what they stand for lies together; else None."""
    at = on_host(rows)
    return int(at[0]) if len(at) and at[-1] - at[0] == len(at) - 1 and (at[1:] - at[:-1] == 1).all() else None


# ---------------------------------------------------------------------------------------------------- compilation
def cache_folder():
    """Where compiled programs are kept: COFLO_KERNELS, else a folder of the user."""
    if os.environ.get("COFLO_KERNELS"):
        return Path(os.environ["COFLO_KERNELS"])
    if sys.platform == "win32":
        return Path(os.environ.get("LOCALAPPDATA") or tempfile.gettempdir()) / "coflo" / "kernels"
    return Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "coflo" / "kernels"


def _target():
    """The compiler's option for the present device, and whether it makes machine code for it (else the driver finishes the work)."""
    want = "%d%d" % torch.cuda.get_device_capability()
    count = ctypes.c_int()
    _compiler_call("nvrtcGetNumSupportedArchs", ctypes.byref(count))
    known = (ctypes.c_int * count.value)()
    _compiler_call("nvrtcGetSupportedArchs", known)
    if int(want) in known:
        return f"-arch=sm_{want}", True
    return f"-arch=compute_{max(k for k in known if k <= int(want))}", False


def _compile(text, name, options, machine):
    program = ctypes.c_void_p()
    _compiler_call("nvrtcCreateProgram", ctypes.byref(program), text.encode(), name.encode(), 0, None, None)
    try:
        code = LIB.compiler.nvrtcCompileProgram(program, len(options), (ctypes.c_char_p * len(options))(*(o.encode() for o in options)))
        size = ctypes.c_size_t()
        if code:
            _compiler_call("nvrtcGetProgramLogSize", program, ctypes.byref(size))
            log = ctypes.create_string_buffer(size.value)
            _compiler_call("nvrtcGetProgramLog", program, log)
            raise RuntimeError(f"{name} does not compile:\n{log.value.decode(errors='replace')}")
        what = "CUBIN" if machine else "PTX"
        _compiler_call(f"nvrtcGet{what}Size", program, ctypes.byref(size))
        out = ctypes.create_string_buffer(size.value)
        _compiler_call(f"nvrtcGet{what}", program, out)
        return out.raw
    finally:
        LIB.compiler.nvrtcDestroyProgram(ctypes.byref(program))


def _compiled(text, name, options, target=None):
    """The compiled text, from the disk where it is there. target: an architecture to compile for in PTX, in place of the present device."""
    major, minor = ctypes.c_int(), ctypes.c_int()
    _compiler_call("nvrtcVersion", ctypes.byref(major), ctypes.byref(minor))
    arch, machine = _target() if target is None else (target, False)
    options = [arch, *options]
    path = cache_folder() / (hashlib.sha256("\n".join((text, *options, f"{major.value}.{minor.value}")).encode()).hexdigest()[:40] + ".bin")
    if path.is_file():
        code = path.read_bytes()
        if code:
            return code
    code = _compile(text, name, options, machine)
    try:                                                # another process may write the same file: whole or not at all
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(f".{os.getpid()}")
        part.write_bytes(code)
        os.replace(part, path)
    except OSError:
        pass                                            # a folder that cannot be written costs the next start a compilation
    return code


# ---------------------------------------------------------------------------------------------------- declarations
class _Member:
    """A parameter or a structure's member: its name and what may be given for it."""

    def __init__(self, name, kind, pointer, real, structs):
        kind = real if kind == "real" else kind
        self.name, self.kind, self.pointer = name, kind, pointer
        self.struct = structs.get(kind)
        if self.struct is None and kind not in C:
            raise ValueError(f"{name}: the type {kind!r} is not one that can be passed ({', '.join(C)}, real or a structure of the source)")
        self.ctype = ctypes.c_void_p if pointer else self.struct.layout if self.struct is not None else C[kind][0]
        self.elements = C[kind][1] if pointer and self.struct is None else None
        self.value = self._pointer if pointer else self._structure if self.struct is not None else self._number
        self.range = {"int": (-1 << 31, 1 << 31), "unsigned": (0, 1 << 32), "unsigned char": (0, 256), "unsigned short": (0, 1 << 16), "bool": (0, 2)}.get(kind, (-1 << 63, 1 << 63))

    # value(x): x as the C value. (A frame asks this some 1,700 times: what is as it should be is let through first, and only else is it asked what is wrong)
    def _pointer(self, x):
        if x is None:
            return None
        if type(x) is torch.Tensor and x.is_cuda and x.is_contiguous() and (self.elements is None or x.dtype in self.elements):
            return x.data_ptr()
        return self._any(x)

    def _structure(self, x):
        if type(x) is Struct and x._declared is self.struct and x._whole:
            return x._data
        return self._any(x)

    def _number(self, x):
        if type(x) is int and self.kind not in ("float", "double") and self.range[0] <= x < self.range[1]:
            return x
        return self._any(x)

    def _any(self, x):
        if self.pointer:
            if x is None:
                return None
            if not torch.is_tensor(x) or not (x.is_cuda or x.is_pinned()) or not x.is_contiguous() or (self.elements is not None and x.dtype not in self.elements):
                what = f"{x.dtype} on {x.device}{'' if x.is_contiguous() else ', not contiguous'}" if torch.is_tensor(x) else type(x).__name__
                raise TypeError(f"{self.name}: a contiguous tensor of {self.kind} on the device is expected, not {what}")
            return x.data_ptr()
        if self.struct is not None:
            if not isinstance(x, Struct) or x._declared is not self.struct:
                raise TypeError(f"{self.name}: a structure {self.kind} of this program is expected")
            if x.missing():
                raise TypeError(f"{self.kind}: {', '.join(x.missing())} not set")
            return x._data
        if torch.is_tensor(x):                          # (reading it would wait for the device)
            raise TypeError(f"{self.name}: a number is expected, not a tensor")
        if self.kind in ("float", "double"):
            return float(x)
        x = int(x)
        low, high = self.range
        if not low <= x < high:
            raise ValueError(f"{self.name}: {x} is not a number of the type {self.kind}")
        return x


def _members(text, separator, real, structs):
    """The declarations in ``text``: 'const float* a, int n' (parameters) or 'const float *a, *b; int n;' (members)."""
    out = []
    for part in filter(None, (" ".join(p.split()) for p in text.split(separator))):
        m = re.fullmatch(r"(?:const )?(unsigned char|unsigned short|unsigned int|unsigned|long long|\w+)((?: |\*).*)", part)
        if m is None:
            raise ValueError(f"cannot read the declaration {part!r}")
        kind = "unsigned" if m[1] == "unsigned int" else m[1]
        for one in m[2].split(","):
            name = one.replace("*", " ").replace("const", " ").strip()
            if not re.fullmatch(r"\w+", name):
                raise ValueError(f"cannot read the declaration {part!r}")
            out.append(_Member(name, kind, "*" in one, real, structs))
    return out


class _Declared:
    """A structure of a source."""

    def __init__(self, name, members):
        self.name, self.members = name, {m.name: m for m in members}
        self.layout = type(name, (ctypes.Structure,), {"_fields_": [(m.name, m.ctype) for m in members]})


class Struct:
    """A structure to pass to kernels, member by member. It keeps the tensors it points to. Members can be set again; one that was never
    set is an error at the launch."""

    def __init__(self, declared, /, **values):
        data = declared.layout()
        self.__dict__.update(_declared=declared, _data=data, _given={}, _whole=False, _at=ctypes.addressof(data))       # _at: where it lies, for a launch
        self.set(**values)

    def set(self, **values):
        members, name = self._declared.members, self._declared.name
        for k, x in values.items():
            if k not in members:
                raise TypeError(f"{name} has no member {k}")
            setattr(self._data, k, members[k].value(x))
            self._given[k] = x
        if not self._whole and len(self._given) == len(members):
            self.__dict__["_whole"] = True
        return self

    def missing(self):
        return [k for k in self._declared.members if k not in self._given]


# ---------------------------------------------------------------------------------------------------- programs
class Kernel:
    """One kernel of a program. kernel(lanes, *arguments): ``lanes`` is the first parameter in the source, ``unsigned n``."""

    def __init__(self, name, function, members):
        self.name, self.function, self.members = name, function, members
        self.values = [m.ctype() for m in members]                                      # written at every launch, copied by it
        self.pointers = (ctypes.c_void_p * len(members))(*(ctypes.addressof(v) for v in self.values))
        self.launch = LIB.driver.cuLaunchKernel
        self.whole = [m.struct is not None and not m.pointer for m in members]          # a structure is read where it lies

    def __call__(self, lanes, *args):
        if len(args) != len(self.members) - 1:
            raise TypeError(f"{self.name} takes {len(self.members) - 1} arguments ({', '.join(m.name for m in self.members[1:])}), not {len(args)}")
        given = [m.value(x) for m, x in zip(self.members, (lanes, *args))]
        if not lanes:
            return
        with _lock:
            for k, x in enumerate(given):
                if self.whole[k]:
                    self.pointers[k] = args[k - 1]._at
                else:
                    self.values[k].value = x
            if not getattr(_thread, "ready", False):                                    # the device's context, in a thread that has not used it yet
                torch.cuda.synchronize()
                _thread.ready = True
            code = self.launch(self.function, (lanes + GROUP - 1) // GROUP, 1, 1, GROUP, 1, 1, 0, stream(), self.pointers, None)
        if code:
            text = ctypes.c_char_p()
            LIB.driver.cuGetErrorString(code, ctypes.byref(text))
            raise RuntimeError(f"launch of {self.name}: {(text.value or b'unknown error').decode()} ({code})")


def _whole(path, there):
    """The text of a source, with the files that it includes (#include "../physical/shapes.cuh") in their places, each of them once.
    there: the files that the text holds already."""
    out = [f'#line 1 "{path.name}"']
    for number, line in enumerate(path.read_text(encoding="utf8").splitlines(), 1):
        name = re.fullmatch(r'\s*#include\s+"([\w./]+)"\s*', line)
        if name is None:
            out.append(line if line != "#pragma once" else "")
            continue
        file = (path.parent / name[1]).resolve()
        if file not in there:
            there.add(file)
            out.append(_whole(file, there))
        out.append(f'#line {number + 1} "{path.name}"')
    return "\n".join(out)


class _Program:
    def __init__(self, path, real, defines):
        self.path, self.real = Path(path), real
        self.text = _whole(self.path, set())
        self.options = ["-std=c++17", "-ftz=true", f"-Dreal={real}", *(f"-D{k}={v}" for k, v in sorted(defines.items()))]
        plain = re.sub(r"//[^\n]*|/\*.*?\*/", " ", self.text, flags=re.S)
        self.structs, self.kernels, self.module = {}, {}, None
        self.declared = {name: parameters for name, parameters in re.findall(r"\bKERNEL\s+(\w+)\s*\(([^)]*)\)", plain)}
        used = " ".join(self.declared.values())
        for name, body in re.findall(r"\bstruct\s+(\w+)\s*\{([^{}]*)\}\s*;", plain):
            if re.search(rf"\b{name}\b", used):
                self.structs[name] = _Declared(name, _members(body, ";", real, self.structs))
        self.members = {name: _members(parameters, ",", real, self.structs) for name, parameters in self.declared.items()}
        for name, members in self.members.items():
            if not members or members[0].kind != "unsigned" or members[0].pointer:
                raise ValueError(f"{name}: the first parameter is the number of lanes, unsigned n")

    def struct(self, name, /, **values):
        return Struct(self.structs[name], **values)

    def __getattr__(self, name):
        if name.startswith("_") or name not in self.__dict__.get("members", ()):
            raise AttributeError(name)
        with _lock:
            if name not in self.kernels:
                torch.cuda.init()
                torch.cuda.synchronize()                                                # the context of the present thread
                if self.module is None:
                    module, code = ctypes.c_void_p(), _compiled(self.text, self.path.name, self.options)
                    _driver_call("cuModuleLoadData", ctypes.byref(module), code)
                    self.module = module
                function = ctypes.c_void_p()
                _driver_call("cuModuleGetFunction", ctypes.byref(function), self.module, name.encode())
                self.kernels[name] = Kernel(name, function, self.members[name])
        return self.kernels[name]


def Program(path, real="float", **defines):
    """The kernels of a source file for the present device. The same file with the same settings is one program."""
    if real not in ("float", "double"):
        raise ValueError(real)
    name = str(path)
    if name not in _where:                                                      # (to resolve a path takes 0.1 ms, and some ask at every frame)
        _where[name] = str(Path(path).resolve())
    key = (_where[name], real, tuple(sorted(defines.items())))
    with _lock:
        if key not in _programs:
            _programs[key] = _Program(path, real, defines)
        return _programs[key]
