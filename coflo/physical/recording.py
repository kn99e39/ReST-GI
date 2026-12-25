"""Kernels recorded from Python without a detour for every number in them.

Dr.Jit 0.4 cannot keep a recorded kernel: every launch records it again, operation by operation, and for many kernels of
this project that takes longer than the GPU's work. An operation between two arrays of one type goes straight to its
implementation (0.6 us). Where an array meets a Python number (``2 * i + 1``, ``dr.select(m, x, 0.)``, ``dr.clamp(x, 0., 1.)``)
the operands first go through a general search for their common type and shape, which takes 4 us and more.

``install`` puts the short way before that search for the usual case: arrays of one type and numbers which that type can
hold. The number is converted as before and nothing else changes, neither the operations nor their order, so the kernels
are the same to the letter; every other case takes the way it took. Importing coflo.physical.interop installs it. Other
versions of Dr.Jit (1.x routes its operations in C++) are left alone.
"""

import drjit as dr

_KINDS = {}                         # array type -> (holds every number, lowest, highest integer it holds, signed integers), or None: not ours


def _kind(t):
    if t not in _KINDS:
        kind = None
        if isinstance(t, type) and issubclass(t, dr.ArrayBase) and not t.IsTensor:
            V = dr.VarType
            if t.IsFloat and t.Type in (V.Float32, V.Float64):
                kind = True, None, None, False
            elif t.IsIntegral:                                                  # the ranges of drjit.router._var_type
                limit = {V.UInt32: (0, 0xffffffff), V.Int32: (-0x7fffffff, 0x7fffffff), V.UInt64: (0, 0xffffffffffffffff),
                         V.Int64: (-0x7fffffffffffffff, 0x7fffffffffffffff)}.get(t.Type)
                kind = None if limit is None else (False, *limit, t.IsSigned)
        _KINDS[t] = kind
    return _KINDS[t]


def _fits(kind, number):
    """Whether an array of this kind keeps its type beside the number (float or int)."""
    return kind is not None and (kind[0] or (type(number) is int and kind[1] <= number <= kind[2]))


def _common(operands):
    """The one array type among the operands, if all others are numbers that it can hold; else None. (Two numbers beside
    signed integers make each other unsigned in the general search, and the result with them; that stays as it is.)"""
    t = None
    for x in operands:
        s = type(x)
        if s is not float and s is not int and s is not t:
            if t is not None:
                return None
            t = s
    kind = _kind(t)
    if kind is None or kind[3] and sum(type(x) is not t for x in operands) > 1:
        return None
    return t if all(type(x) is t or _fits(kind, x) for x in operands) else None


def _promote_with(search):
    def promote(*args):
        if len(args) == 2:
            a, b = args
            s, t = type(a), type(b)
            if t is float or t is int:
                if _fits(_kind(s), b):
                    return a, s(b)
            elif s is float or s is int:
                if _fits(_kind(t), a):
                    return t(a), b
        else:
            t = _common(args)
            if t is not None:
                return [x if type(x) is t else t(x) for x in args]
        return search(*args)
    promote.search = search
    return promote


def _promote_select_with(search):
    def promote(m, a, b):
        t = _common((a, b))
        if t is not None and t.Depth == 1 and type(m) is t.MaskType:            # (a mask of vectors gives the result its own shape's type)
            return m, a if type(a) is t else t(a), b if type(b) is t else t(b)
        return search(m, a, b)
    promote.search = search
    return promote


def install(on=True):
    """Put the short way in place (on=False: take it away again). Returns whether this Dr.Jit has the place for it."""
    import sys
    router = sys.modules.get("drjit.router")
    if router is None or not all(hasattr(router, k) for k in ("_var_promote", "_var_promote_select")):
        return False
    for name, wrap in (("_var_promote", _promote_with), ("_var_promote_select", _promote_select_with)):
        now = getattr(router, name)
        now = getattr(now, "search", now)
        setattr(router, name, wrap(now) if on else now)
    return True
