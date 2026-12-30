import sys, unittest, re
sys.path.insert(0, sys.argv[1]); from tests import test_coflo_transport_b1 as T
seen = []; C = T.TestResponseOperator; less = C.assertLess
def spy(self, a, b, *m):
    if b == .03: seen.append(round(float(a), 4)); return
    return less(self, a, b, *m)
C.assertLess = spy
for _ in range(20): unittest.TextTestRunner(verbosity=0, stream=open("nul", "w")).run(C("test_lambert_operator_is_passive_and_projected_uniform"))
print(sys.argv[1][-22:], "largest deviation, limit .03:", sorted(seen), flush=True)
