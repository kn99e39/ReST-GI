"""Times of the stages of work on the device, read when it is over.

The plain way to time a stage is to wait for the device at its end. Host and device then take turns: the host waits while a stage runs,
and the device is idle while the host prepares the next one. A state build after an edit is hundreds of launches in some tens of
milliseconds, and the turns were a third of it (WL148A). Here a stage lies between two events on torch's stream. They cost the host some
microseconds, and the device passes them in the order of its work.

    stages = Stages()
    with stages("source"):
        ...
    stages.lap("response")                      # from the last lap (or the beginning) to here
    stages["source"]                            # in seconds; this waits for the device

The time of a stage is what passes on the device between its two marks: its kernels and, where the host is behind, the wait for the
host. So stages that follow each other add up to the time of the whole. On a host without a device its own clock is taken.
"""

import contextlib
import time
from collections.abc import Mapping

import torch


def _mark():
    if not torch.cuda.is_available():
        return time.perf_counter()
    event = torch.cuda.Event(enable_timing=True)
    event.record()
    return event


class Stages(Mapping):
    """The stages by name, in the order in which they first ended; one that ran more than once is the sum of its times."""

    def __init__(self):
        self._spans, self._seconds, self._last = [], None, _mark()

    @contextlib.contextmanager
    def __call__(self, name):
        first = _mark()
        yield
        self._add(name, first, _mark())

    def _add(self, name, first, last):
        self._spans.append((name, first, last))
        self._seconds = None

    def start(self):
        """The next lap begins here."""
        self._last = _mark()

    def lap(self, name):
        first, self._last = self._last, _mark()
        self._add(name, first, self._last)

    def take(self, other, prefix=""):
        """The stages of ``other`` as stages of this one."""
        for name, first, last in other._spans:
            self._add(prefix + name, first, last)

    def told(self, name, seconds):
        """A stage that was timed by other means."""
        self._add(name, 0., float(seconds))

    def _read(self):
        if self._seconds is None:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            self._seconds = {}
            for name, a, b in self._spans:
                self._seconds[name] = self._seconds.get(name, 0.) + (b - a if isinstance(a, float) else a.elapsed_time(b) / 1000)
        return self._seconds

    def __getitem__(self, name):
        return self._read()[name]

    def __iter__(self):
        return iter(dict.fromkeys(name for name, *_ in self._spans))

    def __len__(self):
        return len(set(name for name, *_ in self._spans))
