"""Scoped reuse of an immediately repeated smooth learned boundary response."""


class SmoothResponse:
    """One camera call owns the cache. Distinct responses keep separate identities."""

    def __init__(self, response):
        if response.dom.alpha != 0 or response.net.rough or response.net.training:
            raise ValueError("Reuse requires a deterministic evaluated smooth learned response.")
        self.response = response
        self._previous = None
        self.calls = 0
        self.rows = 0
        self.reused_calls = 0
        self.reused_rows = 0

    def interact(self, direction, normal, inside, generator):
        count = direction.shape[0]
        self.calls += 1
        self.rows += count
        previous, self._previous = self._previous, None
        if generator is not None:
            return self.response.interact(direction, normal, inside, generator)
        stamp = direction._version, normal._version, inside
        if previous is not None:
            d, n, saved_stamp, result = previous
            if d is direction and n is normal and saved_stamp == stamp:
                self.reused_calls += 1
                self.reused_rows += count
                return result
        result = self.response.interact(direction, normal, inside, generator)
        self._previous = direction, normal, stamp, result
        return result

    def accounting(self):
        return {"calls": self.calls, "rows": self.rows, "evaluated_calls": self.calls - self.reused_calls,
                "evaluated_rows": self.rows - self.reused_rows, "reused_rows": self.reused_rows}
