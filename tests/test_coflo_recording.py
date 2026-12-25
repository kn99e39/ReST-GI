"""The short way for numbers in recorded kernels (coflo.physical.recording): every operation gives what Dr.Jit's own search for
the operands' type gives: the type, the very variables (Dr.Jit gives equal operations on equal operands one number), the
exceptions and the kernels."""
import itertools
import operator
import unittest

import drjit as dr
import mitsuba as mi
import numpy as np
import torch

mi.set_variant("cuda_ad_rgb" if "cuda_ad_rgb" in mi.variants() else "llvm_ad_rgb")

from coflo.physical import recording

NUMBERS = (0, 1, -1, 3, 31, 2 ** 31 - 1, 2 ** 31, 2 ** 32 - 1, 2 ** 32, -2 ** 31 + 1, -2 ** 31, 2 ** 63, 0., 1., -2.5, .1, 1e30, float("inf"), True, False)


def kinds():
    from drjit.cuda import ad, Float32, Float64, Int32, Int64, UInt32, UInt64
    ours = [Float32, Float64, Int32, Int64, UInt32, UInt64, ad.Float32, ad.Float64, ad.Int32, ad.Int64, ad.UInt32, ad.UInt64]
    return ours + [mi.Bool, mi.Vector3f, mi.Point2f, mi.Normal3f, mi.Color3f, mi.Vector3u, mi.Vector3i, mi.Float, mi.UInt32]


def value(t, shift=0):
    if dr.is_mask_v(t):
        return dr.arange(mi.UInt32, 4) > 1 + shift
    size, scalar = (t.Size, t.Value) if t.Depth > 1 else (1, t)
    parts = [scalar(np.array([1, 5, 2, 7]) + k + shift) for k in range(size)]
    return t(*parts) if size > 1 else parts[0]


BINARY = [operator.add, operator.sub, operator.mul, operator.truediv, operator.floordiv, operator.mod, operator.lt, operator.le,
          operator.gt, operator.ge, operator.and_, operator.or_, operator.xor, operator.lshift, operator.rshift, dr.eq, dr.neq,
          dr.minimum, dr.maximum, dr.atan2, dr.power]


BITS = (operator.and_, operator.or_, operator.xor, operator.lshift, operator.rshift)          # .. of floats no kernel can be made


def outcome(call):
    """What a call gives: its result (kept alive, so that no other variable takes its number), the type or the kind of the
    exception, and the numbers of its variables."""
    try:
        r = call()
    except Exception as e:
        return None, "raises " + type(e).__name__, ()
    leaves = [r[k] for k in range(len(r))] if type(r).Depth > 1 else [r]
    return r, type(r), tuple(v.index for v in leaves)


def one_number(r, s):
    """Whether both results are the same number throughout: what does not depend on the array (0 * i) is a new literal each time."""
    a, b = np.array(r), np.array(s)
    return bool((a == a.flat[0]).all()) and np.array_equal(a, b)


@unittest.skipUnless(torch.cuda.is_available(), "the kernels run on the GPU")
class RecordingTest(unittest.TestCase):
    def setUp(self):
        self.assertTrue(recording.install())
        self.addCleanup(recording.install)

    def compare(self, calls):
        """The same outcomes of these (name, call) with and without the short way. Returns how many gave a value."""
        given, differ = 0, []
        for name, call in calls:
            recording.install(False)
            r, type_, variables = outcome(call)
            recording.install(True)
            r2, type2, variables2 = outcome(call)
            given += r is not None
            if type_ != type2 or variables != variables2 and not one_number(r, r2):
                differ.append((name, type_, type2, variables, variables2))
        self.assertEqual(differ, [])
        return given

    def test_an_array_and_a_number(self):
        def calls():
            for t, op, x in itertools.product(kinds(), BINARY, NUMBERS):
                if op in BITS and (t.IsFloat or type(x) is float) or op in BITS[3:] and not 0 <= x < 32:
                    continue
                a = value(t)
                yield (t.__name__, op.__name__, x), lambda: op(a, x)
                if op not in BITS[3:]:
                    yield (x, op.__name__, t.__name__), lambda: op(x, a)
        self.assertGreater(self.compare(calls()), 3000)

    def test_three_operands(self):
        def calls():
            few = (0, 1, -1, 2 ** 31, .5, -2., True)
            for t in kinds():
                a, b, m = value(t), value(t, 1), dr.arange(mi.UInt32, 4) > 1
                for x, y in itertools.product(few, few):
                    for op in (dr.fma, dr.clamp, dr.lerp):
                        yield (op.__name__, t.__name__, x, y), lambda: op(a, x, y)
                    yield ("fma", x, t.__name__, y), lambda: dr.fma(x, a, y)
                    yield ("fma", x, y, t.__name__), lambda: dr.fma(x, y, a)
                for x in few:
                    yield ("select", t.__name__, x), lambda: dr.select(m, a, x)
                    yield ("select", x, t.__name__), lambda: dr.select(m, x, a)
                    yield ("select mask", t.__name__, x), lambda: dr.select(a > 1, x, b)
                    yield ("fma", t.__name__, t.__name__, x), lambda: dr.fma(a, b, x)
                    yield ("fma", t.__name__, x, t.__name__), lambda: dr.fma(a, x, b)
                    yield ("clamp", t.__name__, x, t.__name__), lambda: dr.clamp(a, x, b)
        self.assertGreater(self.compare(calls()), 1000)

    def test_arrays_of_two_types_take_the_way_they_took(self):
        def calls():
            for s, t in itertools.product(kinds(), kinds()):
                a, b = value(s), value(t, 1)
                for op in (operator.add, operator.mul, operator.lt, dr.maximum):
                    yield (s.__name__, op.__name__, t.__name__), lambda: op(a, b)
                yield ("select", s.__name__, t.__name__), lambda: dr.select(dr.arange(mi.UInt32, 4) > 1, a, b)
        self.assertGreater(self.compare(calls()), 500)

    def test_the_kernels_are_the_same_to_the_letter(self):
        def kernels(on):
            recording.install(on)
            dr.sync_thread()
            dr.kernel_history_clear()
            with dr.scoped_set_flag(dr.JitFlag.KernelHistory, True):
                i = dr.arange(mi.UInt32, 1000)
                x = mi.Float(2 * i + 1) * .5 - 3
                v = mi.Vector3f(x, 1 - x, dr.sqrt(dr.maximum(x, 0))) * 2
                n = dr.select((i & 7) < 3, dr.norm(v), 0.)
                j, k = mi.UInt32(0), mi.Float(0)
                loop = mi.Loop("count", lambda: (j, k))
                while loop(j < 5 + (i & 3)):
                    k += dr.clamp(n * j, .1, 4) / (1 + j)
                    j += 1
                dr.eval(k, v)
                dr.sync_thread()
                return [h["hash"] for h in dr.kernel_history() if "hash" in h], k.numpy()
        (a, x), (b, y) = kernels(False), kernels(True)
        self.assertGreater(len(a), 0)
        self.assertEqual(a, b)
        self.assertTrue(np.array_equal(x, y))


if __name__ == "__main__":
    unittest.main()
