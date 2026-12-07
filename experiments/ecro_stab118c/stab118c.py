"""WL118C stabilisation candidate (Stage B). Empty until the candidate is frozen: no arm is defined, so train118c runs the unchanged
generator. The frozen candidate replaces this stub in a separate commit, before any candidate evidence."""

ARMS = ()


def init_arm(model, arm):
    return None


def round_update(model, l, u, t, arm):
    raise KeyError(arm)


def head_input(t, arm):
    raise KeyError(arm)
