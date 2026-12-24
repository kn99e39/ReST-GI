"""Per-order RGB flux accounting for boundary propagation."""


class FluxLedger:
    def __init__(self, prototype, max_internal_hits=64):
        z = lambda: prototype.new_zeros(3)
        self.input, self.absorbed, self.masked, self.lost, self.trapped = z(), z(), z(), z(), z()
        self.roulette = z()                                                # flux ended less flux gained by roulette
        self.exit = prototype.new_zeros((max_internal_hits + 1, 3))        # row 0 = R, row 1 + k = T R^k T
        self.orders = 0

    def add(self, o):
        for k in ('input', 'absorbed', 'masked', 'lost', 'trapped', 'roulette', 'exit'):
            setattr(self, k, getattr(self, k) + getattr(o, k))
        self.orders = max(self.orders, o.orders)

    def report(self):
        r = self.input - self.exit.sum(0) - self.absorbed - self.masked - self.lost - self.trapped - self.roulette
        tot = float(self.input.sum().abs().clamp(min=1e-300))
        return {'input': self.input.tolist(), 'exit_total': self.exit.sum(0).tolist(), 'exit_by_order': self.exit.sum(1).tolist(),
                'absorbed': self.absorbed.tolist(), 'masked': self.masked.tolist(), 'lost': self.lost.tolist(),
                'trapped': self.trapped.tolist(), 'roulette': self.roulette.tolist(), 'orders': self.orders,
                'closure_rel': float(r.sum().abs()) / tot, 'closure_rel_rgb': (r.abs() / self.input.abs().clamp(min=1e-300)).tolist()}
