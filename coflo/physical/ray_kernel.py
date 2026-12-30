"""Kernels in CUDA C++ that trace rays against meshes.

A kernel of a source (coflo.physical.cuda_kernel) that asks whether a segment meets a mesh (shapes.cuh, ``meets``) runs as the ray
generation program of an OptiX pipeline, so that the ray tracing units of the GPU find the answer:

    see = ray_kernel(program, "see")
    see(n, *arguments)                                      # as program.see(n, *arguments)

The source is the same; it is compiled once more, with RAYS defined. What a ray asks is given to it by a ``handle``: of a ``Mesh``, or of a
``Group``, many meshes at their places, for which it needs no more than one ray either.

A kernel asks in two ways (kernel.cuh): ``passes(handle, o, d, from, to)``, whether nothing lies on o + s d, from < s < to; and
``nearest(handle, o, d, from, to)``, the first triangle there: a ``Hit`` with the distance s, the triangle, the weights of its second and third
corner at the point, and the number of the mesh in its group. A source that calls ``nearest`` anywhere gets a program for the hit and room for
what it reports; one that does not is compiled as before. A sixth argument of either asks some meshes of a group alone: those whose kind (Group.place) has a bit
in common with it.

The scene's own ray test (Mitsuba, Dr.Jit) traces on the same units, but can only be reached from a kernel that is recorded in Python at
every launch. What is needed to go around it is there: OptiX comes with the driver, and Dr.Jit's library hands out the context that it has made
and the addresses of the OptiX functions. The structures below are those of its version of OptiX (mitsuba/render/optix_api.h in the
installed package; the driver keeps to the version it was asked for).
"""

import ctypes
import os
import re
import sys
from ctypes import POINTER, Structure, byref, c_char_p, c_int, c_size_t, c_uint, c_void_p, sizeof
from pathlib import Path

import torch

from . import cuda_kernel
from .cuda_kernel import _compiled, _driver_call

TRIANGLES, INSTANCES, BUILD, COMPACT, FAST, COMPACTED_SIZE = 0x2141, 0x2143, 0x2161, 2, 4, 0x2181      # of the build of a mesh, of a group
RAYGEN, MISS, HIT = 0x2421, 0x2422, 0x2424                                        # kinds of programs
FLAGS = 1 | 4 | 8                                                                  # of a ray: no any-hit program, ends at the first hit, no closest-hit program
FIRST = 1                                                                          # of a ray that wants the first hit: no any-hit program
REPORTED = 7                                                                       # numbers that come back from such a ray: none, distance, mesh, triangle, two weights, side
BACK = 0xff                                                                        # .. the side: that from which the corners of a triangle go round clockwise (the other one: 0xfe)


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


ABI = 87                                                                           # of OptiX 8.0: the first one whose rays can be sorted before what follows them (kernel.cuh, ``gather_by``)
TABLE = """
    GetErrorName GetErrorString DeviceContextCreate DeviceContextDestroy DeviceContextGetProperty DeviceContextSetLogCallback DeviceContextSetCacheEnabled
    DeviceContextSetCacheLocation DeviceContextSetCacheDatabaseSizes DeviceContextGetCacheEnabled DeviceContextGetCacheLocation DeviceContextGetCacheDatabaseSizes ModuleCreate
    ModuleCreateWithTasks ModuleGetCompilationState ModuleDestroy BuiltinISModuleGet TaskExecute ProgramGroupCreate ProgramGroupDestroy ProgramGroupGetStackSize PipelineCreate
    PipelineDestroy PipelineSetStackSize AccelComputeMemoryUsage AccelBuild AccelGetRelocationInfo CheckRelocationCompatibility AccelRelocate AccelCompact AccelEmitProperty
    ConvertPointerToTraversableHandle OpacityMicromapArrayComputeMemoryUsage OpacityMicromapArrayBuild OpacityMicromapArrayGetRelocationInfo OpacityMicromapArrayRelocate
    DisplacementMicromapArrayComputeMemoryUsage DisplacementMicromapArrayBuild SbtRecordPackHeader Launch DenoiserCreate DenoiserDestroy DenoiserComputeMemoryResources
    DenoiserSetup DenoiserInvoke DenoiserComputeIntensity DenoiserComputeAverageColor DenoiserCreateWithUserModel
""".split()                                                                        # its functions, in the order in which the driver hands them out (optix_function_table.h)


class _Optix:
    """The functions of OptiX by name, called with the device's context. The driver gives them for the version ABI, with a context of this module's own on the same device; a driver that does not know that version:
    those and the context of Dr.Jit (``sorts`` is False then, and no ray is sorted)."""

    def __init__(self):
        self._core, self._functions, self.sorts = None, {}, False

    def _own(self):
        """The functions of the driver for ABI and a context, or nothing."""
        if sys.platform == "win32":
            system = ctypes.WinDLL("kernel32")
            system.GetModuleHandleW.restype, system.GetModuleHandleW.argtypes = c_void_p, [ctypes.c_wchar_p]
            at = system.GetModuleHandleW("nvoptix.dll")                                 # (Dr.Jit has loaded it, from where the driver lies)
            library = None if not at else ctypes.CDLL("nvoptix.dll", handle=at)
        else:
            library = ctypes.CDLL("libnvoptix.so.1")
        table, context = (c_void_p * len(TABLE))(), c_void_p()
        if library is None or library.optixQueryFunctionTable(c_int(ABI), c_uint(0), None, None, table, c_size_t(sizeof(table))):
            return
        functions = {"optix" + n: ctypes.CFUNCTYPE(c_int)(f) for n, f in zip(TABLE, table)}
        if not functions["optixDeviceContextCreate"](None, None, byref(context)):
            self._functions, self._context, self.sorts = functions, context, True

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
            if os.environ.get("COFLO_OPTIX8", "1") != "0":
                self._own()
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
    context = OPTIX.context
    try:
        OPTIX(name, context, *args, text, byref(c_size_t(len(text))), out)            # (the length comes back as that of the whole text)
    except RuntimeError as e:
        raise RuntimeError(f"{what}: {e}\n{text.value.decode(errors='replace')}") from None
    return c_void_p(out[0]) if count is None else out


_stream = cuda_kernel.stream


def _bytes(n):
    return torch.empty(n, dtype=torch.uint8, device="cuda")


def _built(given, flags, wanted=None):
    """The structure that a ray goes through, for a BuildInput or an array of them: (its memory, its handle). wanted: what the build shall tell of itself."""
    options, sizes, handle = BuildOptions(flags, BUILD, 0, 0, 0., 0.), BufferSizes(), ctypes.c_ulonglong()
    inputs, count = (given, c_uint(len(given))) if isinstance(given, ctypes.Array) else (byref(given), c_uint(1))
    OPTIX("optixAccelComputeMemoryUsage", OPTIX.context, byref(options), inputs, count, byref(sizes))
    room, scratch = _bytes(sizes.f0), _bytes(sizes.f1)
    OPTIX("optixAccelBuild", OPTIX.context, _stream(), byref(options), inputs, count, c_void_p(scratch.data_ptr()), c_size_t(sizes.f1),
          c_void_p(room.data_ptr()), c_size_t(sizes.f0), byref(handle), None if wanted is None else byref(wanted), c_uint(wanted is not None))
    return room, handle


class Mesh:
    """Triangles, from their corners [T, 3, 3], as the ray tracing units want them. ``handle`` names them in a kernel, as long as this object is
    there. A hit names its triangle by its place in ``corners``.

    Mesh(parts=[(vertices, faces, first), ..]) takes triangles as they lie in a scene's buffers, and several sets of them as one thing: vertices
    [V, 3] float32 and faces [T, 3] int32 on the device, contiguous (views into larger buffers will do); a hit names the triangle k of a part as
    first + k. small=False leaves out the pass that makes the structure small, which has to wait for the device: for one that is made anew while
    frames run."""

    def __init__(self, corners=None, *, parts=None, small=True):
        if parts is None:
            vertices = corners.to(torch.float32).reshape(-1, 3).contiguous()
            parts = [(vertices, None, 0)]
        kept, given = [], (BuildInput * len(parts))()
        for one, (vertices, faces, first) in zip(given, parts):
            if vertices.dtype != torch.float32 or not vertices.is_contiguous() or (faces is not None and (faces.dtype != torch.int32 or not faces.is_contiguous())):
                raise TypeError("vertices are contiguous float32 [V, 3], faces contiguous int32 [T, 3]")
            at, no_any_hit = (c_void_p * 1)(vertices.data_ptr()), (c_uint * 1)(1)
            kept += [at, no_any_hit]                                                    # (the build reads them)
            one.kind = TRIANGLES
            one.of.triangles = Triangles(at, len(vertices), 0x2121, 12, None if faces is None else faces.data_ptr(), 0 if faces is None else len(faces),
                                         0 if faces is None else 0x2103, 0 if faces is None else 12, None, no_any_hit, 1, None, 0, 0, int(first), 0)
        self.parts = parts
        if not small:
            self.memory, handle = _built(given, FAST)
            self.handle = handle.value
            return
        size = torch.zeros(1, dtype=torch.int64, device="cuda")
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
    so that a call costs what sorting some boxes costs. kinds: of every mesh a number of 8 bits, for rays that ask some of them alone (default: all bits)."""

    def __init__(self, meshes):
        self.meshes, self.handle = list(meshes), 0

    def place(self, matrices, kinds=None):
        rows = torch.as_tensor(matrices, dtype=torch.float32).reshape(len(self.meshes), 12).tolist()
        kinds = [255] * len(rows) if kinds is None else kinds
        records = (Instance * len(rows))(*(Instance((ctypes.c_float * 12)(*m), k, 0, int(kind), 0, mesh.handle) for k, (m, mesh, kind) in enumerate(zip(rows, self.meshes, kinds, strict=True))))
        records = cuda_kernel.upload(torch.frombuffer(records, dtype=torch.uint8), torch.uint8)
        given = BuildInput(INSTANCES)
        given.of.instances = Instances(records.data_ptr(), len(rows))
        self.memory, handle = _built(given, FAST)
        self.handle = handle.value


# ---------------------------------------------------------------------------------------------------- the source around a kernel
def _trace(hits=False):
    """``passes``: the call that traces a ray, as the compiler of OptiX knows it: 32 numbers go in and out, of which one is used. hits: ``nearest``
    as well, whose ray comes back with REPORTED numbers. A pipeline has one record of the hit program (RayKernel), and a structure can have several
    parts (Mesh(parts=)): the rays of both kinds ask for the first record whatever the part (a step of 0 through the records), with a hit program or without."""
    many = lambda a, b: ", ".join(f"%{k}" for k in range(a, b))
    out, into = ", ".join(f'"=r"(p[{k}])' for k in range(32)), ", ".join(f'"r"(p[{k}])' for k in range(32))
    text = f"""
FN unsigned launch_index() {{ unsigned k; asm("call (%0), _optix_get_launch_index_x, ();" : "=r"(k) :); return k; }}
FN bool passes(unsigned long long what, vec o, vec d, real from, real to, unsigned kinds = 255) {{       // no triangle at o + s d, from < s < to
    unsigned p[32] = {{}};
    const float ox = float(o.x), oy = float(o.y), oz = float(o.z), dx = float(d.x), dy = float(d.y), dz = float(d.z), t0 = float(from), t1 = float(to);
    asm volatile("call ({many(0, 32)}), _optix_trace_typed_32, ({many(32, 81)});" : {out}
        : "r"(0), "l"(what), "f"(ox), "f"(oy), "f"(oz), "f"(dx), "f"(dy), "f"(dz), "f"(t0), "f"(t1), "f"(0.f), "r"(kinds), "r"({FLAGS}), "r"(0), "r"(0), "r"(0), "r"(1), {into} :);
    return p[0] != 0;
}}
"""
    if hits and OPTIX.sorts:
        number = lambda what, name, kind="r": f'asm volatile("call (%0), _optix_hitobject_{name}, ();" : "={kind}"({what}) :);'
        text += f"""FN Hit nearest(unsigned long long what, vec o, vec d, real from, real to, unsigned kinds = 255, unsigned only = 0) {{       // the first triangle at o + s d, from < s < to; only: of those that are met from this
    unsigned p[32] = {{}}, is, mesh, triangle, side, u, v;
    const float ox = float(o.x), oy = float(o.y), oz = float(o.z), dx = float(d.x), dy = float(d.y), dz = float(d.z), t0 = float(from), t1 = float(to);
    float t;
    asm volatile("call ({many(0, 32)}), _optix_hitobject_traverse, ({many(32, 81)});" : {out}
        : "r"(0), "l"(what), "f"(ox), "f"(oy), "f"(oz), "f"(dx), "f"(dy), "f"(dz), "f"(t0), "f"(t1), "f"(0.f), "r"(kinds), "r"({FIRST} | only), "r"(0), "r"(0), "r"(0), "r"(0), {into} :);
    {number("is", "is_hit")}
    if (!is) return {{to, -1, -1, 0, 0, false}};
    {number("t", "get_ray_tmax", "f")} {number("mesh", "get_instance_id")} {number("triangle", "get_primitive_idx")} {number("side", "get_hitkind")}
    asm volatile("call (%0), _optix_hitobject_get_attribute, (%1);" : "=r"(u) : "r"(0) :);
    asm volatile("call (%0), _optix_hitobject_get_attribute, (%1);" : "=r"(v) : "r"(1) :);
    return {{real(t), int(mesh), int(triangle), real(__uint_as_float(u)), real(__uint_as_float(v)), side == {BACK}u}};
}}
FN void gather_by(unsigned hint, unsigned bits) {{ asm volatile("call (), _optix_hitobject_reorder, (%0, %1);" : : "r"(hint), "r"(bits) :); }}
"""
    elif hits:
        text += "FN void gather_by(unsigned, unsigned) {}\n"
        text += f"""FN Hit nearest(unsigned long long what, vec o, vec d, real from, real to, unsigned kinds = 255, unsigned only = 0) {{       // the first triangle at o + s d, from < s < to; only: of those that are met from this side (kernel.cuh)
    unsigned p[32] = {{}};
    const float ox = float(o.x), oy = float(o.y), oz = float(o.z), dx = float(d.x), dy = float(d.y), dz = float(d.z), t0 = float(from), t1 = float(to);
    asm volatile("call ({many(0, 32)}), _optix_trace_typed_32, ({many(32, 81)});" : {out}
        : "r"(0), "l"(what), "f"(ox), "f"(oy), "f"(oz), "f"(dx), "f"(dy), "f"(dz), "f"(t0), "f"(t1), "f"(0.f), "r"(kinds), "r"({FIRST} | only), "r"(0), "r"(0), "r"(0), "r"({REPORTED}), {into} :);
    if (p[0]) return {{to, -1, -1, 0, 0, false}};
    return {{real(__uint_as_float(p[1])), int(p[2]), int(p[3]), real(__uint_as_float(p[4])), real(__uint_as_float(p[5])), p[6] == {BACK}u}};
}}
"""
    return text


def _reports():
    """The program that runs at the first hit of a ray of ``nearest``: it hands back what the ray tracing units know of the hit."""
    back = lambda k, x: f'asm volatile("call _optix_set_payload, (%0, %1);" : : "r"({k}), "r"({x}) :);'
    return f"""
extern "C" __global__ void __closesthit__nearest() {{
    float t, u, v;
    unsigned mesh, triangle, side;
    asm volatile("call (%0), _optix_get_ray_tmax, ();" : "=f"(t) :);
    asm volatile("call (%0), _optix_get_hit_kind, ();" : "=r"(side) :);
    asm volatile("call (%0), _optix_read_instance_id, ();" : "=r"(mesh) :);
    asm volatile("call (%0), _optix_read_primitive_idx, ();" : "=r"(triangle) :);
    asm volatile("call (%0, %1), _optix_get_triangle_barycentrics, ();" : "=f"(u), "=f"(v) :);
    {back(1, "__float_as_uint(t)")} {back(2, "mesh")} {back(3, "triangle")} {back(4, "__float_as_uint(u)")} {back(5, "__float_as_uint(v)")} {back(6, "side")}
}}
"""


def wants_hits(program):
    """Whether a source calls ``nearest`` (kernel.cuh declares it; a call is every other mention outside the comments)."""
    plain = re.sub(r"//[^\n]*|/\*.*?\*/", " ", program.text, flags=re.S)
    return re.search(r"(?<!Hit )\bnearest\s*\(", plain) is not None


def _around(program, name, hits=False):
    """The program's text with the kernel as a ray generation program, whose arguments are the launch's."""
    parameters = [" ".join(p.split()) for p in program.declared[name].split(",")]
    names = [p.replace("*", " ").split()[-1] for p in parameters]
    head = program.text.replace("//RAYS", _trace(hits), 1)
    return f"""{head}
struct Arguments {{ {' '.join(p + ';' for p in parameters)} }};
extern "C" {{ __constant__ Arguments arguments; }}
extern "C" __global__ void __raygen__{name}() {{ {name}({', '.join('arguments.' + n for n in names)}); }}
extern "C" __global__ void __miss__nothing() {{ asm volatile("call _optix_set_payload, (%0, %1);" : : "r"(0), "r"(1) :); }}
{_reports() if hits and not OPTIX.sorts else ''}"""


_kernels = {}


def ray_kernel(program, name):
    """The kernel ``name`` of a program (cuda_kernel.Program) with rays: called as program.name, one for all who ask."""
    if (program, name) not in _kernels:
        _kernels[program, name] = RayKernel(program, name)
    return _kernels[program, name]


class RayKernel:

    def __init__(self, program, name):
        self.name, self.members, self.hits = name, program.members[name], wants_hits(program)
        OPTIX.context                                                                   # (whether rays can be sorted is known from here on)
        reported = self.hits and not OPTIX.sorts
        text = _compiled(_around(program, name, self.hits), program.path.name, [*program.options, "-DRAYS", "-rdc=true"], "-arch=compute_70")
        what = f"{program.path.name}, {name} with rays"
        options = PipelineOptions(0, 1 | 2, REPORTED if reported else 1, 2, 0, b"arguments", 1 << 31)     # a ray asks a mesh or a group, one number comes back (or those of a hit), triangles
        module = _made("optixModuleCreate" if OPTIX.sorts else "optixModuleCreateFromPTX", what, byref(ModuleOptions(0, 0, 0x2350, None, 0, 0, None)), byref(options), text, c_size_t(len(text) - 1))
        at_hit = GroupDescription(HIT, 0, module, b"__closesthit__nearest") if reported else GroupDescription(HIT)
        descriptions = (GroupDescription * 3)(GroupDescription(RAYGEN, 0, module, f"__raygen__{name}".encode()), GroupDescription(MISS, 0, module, b"__miss__nothing"), at_hit)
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
