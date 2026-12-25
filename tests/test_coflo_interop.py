"""Torch memory handed to Dr.Jit (coflo.physical.interop): the arrays are what Dr.Jit's own function makes, nothing holds
them once they are out of use, and a kernel that still reads them is not disturbed by what torch puts there next."""
import gc
import unittest

import drjit as dr
import mitsuba as mi
import numpy as np
import torch

mi.set_variant("cuda_ad_rgb" if "cuda_ad_rgb" in mi.variants() else "llvm_ad_rgb")

from coflo.physical import interop


@unittest.skipUnless(torch.cuda.is_available(), "the arrays are on the GPU")
class TakenOverTest(unittest.TestCase):
    def setUp(self):
        self.assertTrue(interop.install())
        self.addCleanup(interop.install)

    def both(self, make):
        """What ``make`` gives with Dr.Jit's own function and with ours: numbers and type, or the kind of the exception."""
        given = []
        for on in (False, True):
            interop.install(on)
            try:
                r = make()
                given.append((type(r), np.array(r).tolist()))
            except Exception as e:
                given.append(("raises", type(e).__name__))
        self.assertEqual(given[0], given[1])
        return given[0]

    def test_same_arrays_as_the_librarys_own(self):
        f, i = torch.arange(6, dtype=torch.float32, device="cuda"), torch.arange(6, dtype=torch.int32, device="cuda")
        table = torch.arange(12, dtype=torch.float32, device="cuda").reshape(4, 3)
        self.assertEqual(self.both(lambda: mi.Float(f))[1], [0., 1., 2., 3., 4., 5.])
        self.assertEqual(self.both(lambda: mi.Float(f[2:5]))[1], [2., 3., 4.])
        self.assertEqual(self.both(lambda: mi.Float(f[3:4]))[1], [3.])
        self.assertEqual(self.both(lambda: mi.Float(table[2:3, 1]))[1], [7.])
        self.assertEqual(self.both(lambda: mi.Int32(i))[1], [0, 1, 2, 3, 4, 5])
        self.assertEqual(self.both(lambda: mi.Float(table[:, 1]))[1], [1., 4., 7., 10.])                   # with a stride
        self.assertEqual(self.both(lambda: mi.Vector3f(table))[1], [[0., 1., 2.], [3., 4., 5.], [6., 7., 8.], [9., 10., 11.]])
        self.assertEqual(self.both(lambda: mi.UInt32(i))[0], "raises")                                     # another type of number
        self.assertEqual(self.both(lambda: mi.Float(f.double()))[0], "raises")
        self.assertEqual(self.both(lambda: mi.Float(f.cpu()))[0], "raises")
        self.assertEqual(self.both(lambda: mi.Float(table))[0], "raises")

    def held(self):
        """Bytes in use after a tensor was handed over, read by a kernel and given up, without Python's collector."""
        gc.collect()
        gc.disable()
        self.addCleanup(gc.enable)
        x = torch.ones(1 << 22, device="cuda")
        y = dr.sum(mi.Float(x) * 2)
        dr.eval(y)
        dr.sync_thread()
        del x
        held = torch.cuda.memory_allocated()
        gc.collect()
        gc.enable()
        return held - torch.cuda.memory_allocated()

    def test_nothing_holds_an_array_out_of_use(self):
        interop.install(False)
        self.assertEqual(self.held(), 1 << 24)          # the cycle of Dr.Jit's own function
        interop.install()
        self.assertEqual(self.held(), 0)

    def test_a_running_kernel_keeps_what_it_reads(self):
        """The tensor is given up right after the launch, and torch writes other numbers into the same memory."""
        n = 1 << 20
        reused = 0
        for k in range(6):
            x = torch.full((n,), float(k + 1), device="cuda")
            place = x.data_ptr()
            seen, turns, v = mi.Float(x), mi.UInt32(0), mi.Float(dr.arange(mi.UInt32, n)) * 1e-6
            loop = mi.Loop("slow", lambda: (turns, v))
            while loop(turns < 20000):                  # the numbers are read after it
                v = dr.sin(v + 1e-3)
                turns += 1
            out = dr.gather(mi.Float, seen, dr.arange(mi.UInt32, n) + mi.UInt32(dr.select(v > 9., 1, 0)))
            dr.eval(out)
            del seen, x
            other = torch.full((n,), -7., device="cuda")
            reused += other.data_ptr() == place
            dr.sync_thread()
            self.assertEqual(int((out.torch() != k + 1).sum()), 0)
            del other
        self.assertGreater(reused, 0)                   # else the test did not test anything


if __name__ == "__main__":
    unittest.main()
