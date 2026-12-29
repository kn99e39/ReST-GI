"""rule.py: WL154B: the relation between clusters with other values of its two numbers that were chosen by hand; the package is not changed. It runs on the code before the change alone (commit e6f78182): the package has no such numbers since.
``CAP``: the radius of the largest cluster that receives, as a multiple of the one that is used (the size at which half of the scene's area lies on patches at least as large); 0: a patch alone receives, inf: no limit."""
import coflo.transport.cluster_relation as cr
CAP = [1.]
_text = open(cr.__file__, encoding="utf8").read()
_old = "        self._fine, self._wide = lobes.numpy() * eps * obin, eps_r * obin\n"
assert _text.count(_old) == 1
cr.CAP = CAP
exec(compile(_text.replace(_old, "        self.room = min(self.room * CAP[0], 1e9) if CAP[0] else -1.\n" + _old), cr.__file__, "exec"), cr.__dict__)
SETTINGS = {"used: 4 bins, cap 1": (4., 1.), "cap 0 (a patch alone receives)": (4., 0.), "cap 0.5": (4., .5), "cap 2": (4., 2.), "no cap": (4., float("inf")), "1 bin": (1., 1.), "2 bins": (2., 1.), "8 bins": (8., 1.), "1 bin, no cap": (1., float("inf")), "2 bins, no cap": (2., float("inf")), "1 bin, a patch alone receives": (1., 0.), "2 bins, a patch alone receives": (2., 0.)}
