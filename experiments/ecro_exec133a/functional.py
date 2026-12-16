"""Experiment-local execution of the unchanged WL126D functional operators."""

import torch


class FrozenOperator:
    """One published inference value. A replacement supersedes the previous resident value."""

    def __init__(self):
        self._owner = None
        self._dependencies = ()
        self._stamp = None
        self._value = None
        self.hits = 0
        self.misses = 0

    @property
    def resident_bytes(self):
        values = self._value if isinstance(self._value, tuple) else (self._value,)
        return sum(value.nbytes for value in values if value is not None)

    def get(self, module, operation, signature):
        if torch.is_grad_enabled() or any(child.training for child in module.modules()):
            raise ValueError("Frozen operators require evaluation under no_grad.")
        dependencies = (*module.parameters(), *module.buffers())
        device_type = dependencies[0].device.type
        if torch.is_autocast_enabled(device_type):
            raise ValueError("The WL126D operator cache uses the checkpoint precision.")
        stamp = (
            signature,
            torch.get_float32_matmul_precision(),
            torch.are_deterministic_algorithms_enabled(),
            tuple((id(tensor), tensor._version, tensor.device, tensor.dtype) for tensor in dependencies),
        )
        if module is self._owner and stamp == self._stamp:
            self.hits += 1
            return self._value
        value = operation()
        self._owner, self._dependencies, self._stamp, self._value = module, dependencies, stamp, value
        self.misses += 1
        return value


def contract_sender(kernels, incident):
    spatial, angular = kernels
    intermediate = torch.einsum("oir,bijc->borjc", spatial, incident)
    return torch.einsum("borjc,jkrc->bokc", intermediate, angular)


def contract_receiver(weights, incident, albedo):
    output = torch.einsum("nj,brnc->brjc", weights, incident) * albedo[None, :, None, :]
    return output.reshape(*output.shape[:2], 21)


def sender_signature(sender):
    return sender.fin, sender.fout, sender.ang, sender.R, sender.n_ia, sender.n_oa


class Operators:
    """An inference runtime's operator storage, shared across its coupling backends."""

    def __init__(self):
        self.senders = {}
        self.receivers = {}

    def sender(self, slot, sender):
        cache = self.senders.get(slot)
        if cache is None:
            cache = self.senders[slot] = FrozenOperator()
        return cache.get(sender, sender.kernels, sender_signature(sender))

    def receiver(self, functional, receiver):
        cache = self.receivers.get(functional)
        if cache is None:
            cache = self.receivers[functional] = FrozenOperator()
        return cache.get(receiver, receiver.weights, receiver.functional)

    def inventory(self):
        return {
            family: {
                str(slot): {"bytes": cache.resident_bytes, "hits": cache.hits, "misses": cache.misses}
                for slot, cache in entries.items()
            }
            for family, entries in (("sender", self.senders), ("receiver", self.receivers))
        }
