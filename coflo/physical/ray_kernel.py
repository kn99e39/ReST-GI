"""Kernels in CUDA C++ that trace rays against meshes.

A kernel of a source (coflo.physical.cuda_kernel) that asks whether a segment meets a mesh (shapes.cuh, ``meets``) runs as the ray
generation program of an OptiX pipeline, so that the ray tracing units of the GPU find the answer:

    see = ray_kernel(program, "see")
    see(n, *arguments)                                      # as program.see(n, *arguments)

The source is the same; it is compiled once more, with RAYS defined. What a ray asks is given to it by a ``handle``: of a ``Mesh``, or of a
``Group``, many meshes at their places, for which it needs no more than one ray either.

The scene's own ray test (Mitsuba, Dr.Jit) traces on the same units, but can only be reached from a kernel that is recorded in Python at
every launch. What is needed to go around it is there: OptiX comes with the driver, and Dr.Jit's library hands out the context that it has made
and the addresses of the OptiX functions. The structures below are those of its version of OptiX (mitsuba/render/optix_api.h in the
installed package; the driver keeps to the version it was asked for).
"""

import ctypes
import sys
from ctypes import POINTER, Structure, byref, c_char_p, c_int, c_size_t, c_uint, c_void_p, sizeof
from pathlib import Path

import torch

from . import cuda_kernel
from .cuda_kernel import _compiled, _driver_call

TRIANGLES, INSTANCES, BUILD, COMPACT, FAST, COMPACTED_SIZE = 0x2141, 0x2143, 0x2161, 2, 4, 0x2181      # of the build of a mesh, of a group
RAYGEN, MISS, HIT = 0x2421, 0x2422, 0x2424                                        # kinds of programs
FLAGS = 1 | 4 | 8                                                                  # of a ray: no any-hit program, ends at the first hit, no closest-hit program


def _structure(name, *fields):
    return type(name, (Structure,), {"_fields_": [(f"f{k}", t) for k, t in enumerate(fields)]})


ModuleOptions = _structure("ModuleOptions", c_int, c_int, c_int, c_void_p, c_uint, c_uint, c_void_p)
PipelineOptions = _structure("PipelineOptions", c_int, c_uint, c_int, c_int, c_uint, c_char_p, c_uint)
LinkOptions = _structure("LinkOptions", c_uint, c_int)
GroupOptions = _structure("GroupOptions", c_void_p)
GroupDescription = _structure("GroupDescription", c_int, c_uint, c_void_p, c_char_p, c_void_p, c_char_p, c_void_p, c_char_p)
BindingTable = _structure("BindingTable", c_void_p, c_void_p, c_void_p, c_uint, c_uint, c_void_p, c_uint, c_uint, c_void_p, c_uint, c_uint)
BuildOptions = _structure("BuildOptions", c_uint, c_int, ctypes.c_ushort, ctypes.c_ushort, ctypes.c_float, ctypes.c_float)
BufferSizes = _structure("BufferSizes", c_size_t, c_size_t, c_size_t)
EmittedProperty = _structure("EmittedProperty", c_void_p, c_int)
Triangles = _structure("Triangles", POINTER(c_void_p), c_uint, c_int, c_uint, c_void_p, c_uint, c_int, c_uint, c_void_p, POINTER(c_uint), c_uint,
                       c_void_p, c_uint, c_uint, c_uint, c_int)
Instances = _structure("Instances", c_void_p, c_uint)
Instance = _structure("Instance", ctypes.c_float * 12, c_uint, c_uint, c_uint, c_uint, ctypes.c_ulonglong, c_uint * 2)


class BuildInput(Structure):
    class Of(ctypes.Union):
        _fields_ = [("triangles", Triangles), ("instances", Instances), ("pad", ctypes.c_char * 1024)]
    _fields_ = [("kind", c_int), ("of", Of)]


class _Optix:
    """The functions of OptiX by name, called with the device's context."""

    def __init__(self):
        self._core, self._functions = None, {}

    @property
    def context(self):
        if self._core is None:
            import drjit
            from drjit.cuda import UInt32
            drjit.eval(UInt32(1) + drjit.arange(UInt32, 2))                             # Dr.Jit has the device now
            core = ctypes.CDLL(str(Path(drjit.__file__).with_name("drjit-core.dll" if sys.platform == "win32" else "libdrjit-core.so")))
            core.jit_optix_context.restype, core.jit_optix_context.argtypes = c_void_p, []
            core.jit_optix_lookup.restype, core.jit_optix_lookup.argtypes = c_void_p, [c_char_p]
            self._context, self._core = c_void_p(core.jit_optix_context()), core
        return self._context

    def __call__(self, name, *args):
        if name not in self._functions:
            self.context
            at = self._core.jit_optix_lookup(name.encode())
            if not at:
                raise RuntimeError(f"{name} is not among the functions of OptiX that Dr.Jit has loaded")
            self._functions[name] = ctypes.CFUNCTYPE(c_int)(at)
        code = self._functions[name](*args)
        if code:
            raise RuntimeError(f"{name}: OptiX error {code}")


OPTIX = _Optix()


def _made(name, what, *args, count=None):
    """An object that a function of OptiX makes from ``args``: its last three arguments are the text it has to say, that text's length and the object
    (count: that many). """
    out, text = (c_void_p * (count or 1))(), ctypes.create_string_buffer(1 << 14)
    try:
        OPTIX(name, OPTIX.context, *args, text, byref(c_size_t(len(text))), out)            # (the length comes back as that of the whole text)
    except RuntimeError as e:
        raise RuntimeError(f"{what}: {e}\n{text.value.decode(errors='replace')}") from None
    return c_void_p(out[0]) if count is None else out


def _stream():
    return c_void_p(torch.cuda.current_stream().cuda_stream)


def _bytes(n):
    return torch.empty(n, dtype=torch.uint8, device="cuda")


def _built(given, flags, wanted=None):
    """The structure that a ray goes through, for a BuildInput: (its memory, its handle). wanted: what the build shall tell of itself."""
    options, sizes, handle = BuildOptions(flags, BUILD, 0, 0, 0., 0.), BufferSizes(), ctypes.c_ulonglong()
    OPTIX("optixAccelComputeMemoryUsage", OPTIX.context, byref(options), byref(given), c_uint(1), byref(sizes))
    room, scratch = _bytes(sizes.f0), _bytes(sizes.f1)
    OPTIX("optixAccelBuild", OPTIX.context, _stream(), byref(options), byref(given), c_uint(1), c_void_p(scratch.data_ptr()), c_size_t(sizes.f1),
          c_void_p(room.data_ptr()), c_size_t(sizes.f0), byref(handle), None if wanted is None else byref(wanted), c_uint(wanted is not None))
    return room, handle


class Mesh:
    """Triangles, from their corners [T, 3, 3], as the ray tracing units want them. ``handle`` names them in a kernel, as long as this object is
    there."""

    def __init__(self, corners):
        vertices = corners.to(torch.float32).reshape(-1, 3).contiguous()
        given, size = BuildInput(TRIANGLES), torch.zeros(1, dtype=torch.int64, device="cuda")
        given.of.triangles = Triangles((c_void_p * 1)(vertices.data_ptr()), len(vertices), 0x2121, 12, None, 0, 0, 0, None, (c_uint * 1)(1), 1, None, 0, 0, 0, 0)
        room, handle = _built(given, COMPACT | FAST, EmittedProperty(size.data_ptr(), COMPACTED_SIZE))
        self.memory = _bytes(int(size))
        if len(self.memory) < len(room):
            OPTIX("optixAccelCompact", OPTIX.context, _stream(), handle, c_void_p(self.memory.data_ptr()), c_size_t(len(self.memory)), byref(handle))
        else:
            self.memory = room
        self.handle = handle.value


class Group:
    """Meshes at their places in a world, all of which one ray asks. place(matrices) puts them there, by the rows [3, 4] that lead from the frame of
    each one to the world, and makes the ``handle``, which holds until the next call and as long as this object is there. The meshes stay as they are,
    so that a call costs what sorting some boxes costs."""

    def __init__(self, meshes):
        self.meshes, self.handle = list(meshes), 0

    def place(self, matrices):
        rows = torch.as_tensor(matrices, dtype=torch.float32).reshape(len(self.meshes), 12).tolist()
        records = (Instance * len(rows))(*(Instance((ctypes.c_float * 12)(*m), k, 0, 255, 0, mesh.handle) for k, (m, mesh) in enumerate(zip(rows, self.meshes))))
        records = cuda_kernel.upload(torch.frombuffer(records, dtype=torch.uint8), torch.uint8)
        given = BuildInput(INSTANCES)
        given.of.instances = Instances(records.data_ptr(), len(rows))
        self.memory, handle = _built(given, FAST)
        self.handle = handle.value


# ---------------------------------------------------------------------------------------------------- the source around a kernel
def _trace():
    """``passes``: the call that traces a ray, as the compiler of OptiX knows it: 32 numbers go in and out, of which one is used."""
    many = lambda a, b: ", ".join(f"%{k}" for k in range(a, b))
    out, into = ", ".join(f'"=r"(p[{k}])' for k in range(32)), ", ".join(f'"r"(p[{k}])' for k in range(32))
    return f"""
FN unsigned launch_index() {{ unsigned k; asm("call (%0), _optix_get_launch_index_x, ();" : "=r"(k) :); return k; }}
FN bool passes(unsigned long long what, vec o, vec d, real from, real to) {{       // no triangle at o + s d, from < s < to
    unsigned p[32] = {{}};
    const float ox = float(o.x), oy = float(o.y), oz = float(o.z), dx = float(d.x), dy = float(d.y), dz = float(d.z), t0 = float(from), t1 = float(to);
    asm volatile("call ({many(0, 32)}), _optix_trace_typed_32, ({many(32, 81)});" : {out}
        : "r"(0), "l"(what), "f"(ox), "f"(oy), "f"(oz), "f"(dx), "f"(dy), "f"(dz), "f"(t0), "f"(t1), "f"(0.f), "r"(255), "r"({FLAGS}), "r"(0), "r"(1), "r"(0), "r"(1), {into} :);
    return p[0] != 0;
}}
"""


def _around(program, name):
    """The program's text with the kernel as a ray generation program, whose arguments are the launch's."""
    parameters = [" ".join(p.split()) for p in program.declared[name].split(",")]
    names = [p.replace("*", " ").split()[-1] for p in parameters]
    head = program.text.replace("//RAYS", _trace(), 1)
    return f"""{head}
struct Arguments {{ {' '.join(p + ';' for p in parameters)} }};
extern "C" {{ __constant__ Arguments arguments; }}
extern "C" __global__ void __raygen__{name}() {{ {name}({', '.join('arguments.' + n for n in names)}); }}
extern "C" __global__ void __miss__nothing() {{ asm volatile("call _optix_set_payload, (%0, %1);" : : "r"(0), "r"(1) :); }}
"""


_kernels = {}


def ray_kernel(program, name):
    """The kernel ``name`` of a program (cuda_kernel.Program) with rays: called as program.name, one for all who ask."""
    if (program, name) not in _kernels:
        _kernels[program, name] = RayKernel(program, name)
    return _kernels[program, name]


class RayKernel:

    def __init__(self, program, name):
        self.name, self.members = name, program.members[name]
        text = _compiled(_around(program, name), program.path.name, [*program.options, "-DRAYS", "-rdc=true"], "-arch=compute_70")
        what = f"{program.path.name}, {name} with rays"
        options = PipelineOptions(0, 1 | 2, 1, 2, 0, b"arguments", 1 << 31)             # a ray asks a mesh or a group, one number comes back, triangles
        module = _made("optixModuleCreateFromPTX", what, byref(ModuleOptions(0, 0, 0x2350, None, 0, 0, None)), byref(options), text, c_size_t(len(text) - 1))
        descriptions = (GroupDescription * 3)(GroupDescription(RAYGEN, 0, module, f"__raygen__{name}".encode()), GroupDescription(MISS, 0, module, b"__miss__nothing"), GroupDescription(HIT))
        groups = _made("optixProgramGroupCreate", what, descriptions, c_uint(3), byref(GroupOptions()), count=3)
        self.pipeline = _made("optixPipelineCreate", what, byref(options), byref(LinkOptions(1, 0x2350)), groups, c_uint(3))
        records = (ctypes.c_char * 96)()
        for k, group in enumerate(groups):
            OPTIX("optixSbtRecordPackHeader", c_void_p(group), byref(records, 32 * k))
        self.records = torch.frombuffer(bytearray(records), dtype=torch.uint8).cuda()
        at = self.records.data_ptr()
        self.table = BindingTable(at, None, at + 32, 32, 1, at + 64, 32, 1, None, 0, 0)
        self.values = type("Arguments", (Structure,), {"_fields_": [(m.name, m.ctype) for m in self.members]})()
        self.arguments = _bytes(sizeof(self.values))

    def __call__(self, lanes, *args):
        if len(args) != len(self.members) - 1:
            raise TypeError(f"{self.name} takes {len(self.members) - 1} arguments, not {len(args)}")
        given = [m.value(x) for m, x in zip(self.members, (lanes, *args))]
        if not lanes:
            return
        with cuda_kernel._lock:                                                         # the copy and the launch stand in order on the stream
            for m, x in zip(self.members, given):
                setattr(self.values, m.name, x)
            stream, size = _stream(), c_size_t(sizeof(self.values))
            _driver_call("cuMemcpyHtoDAsync_v2", c_void_p(self.arguments.data_ptr()), byref(self.values), size, stream)
            OPTIX("optixLaunch", self.pipeline, stream, c_void_p(self.arguments.data_ptr()), size, byref(self.table), c_uint(lanes), c_uint(1), c_uint(1))
