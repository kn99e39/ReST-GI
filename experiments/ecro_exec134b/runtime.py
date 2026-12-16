"""Experiment-local sink execution for the retained WL130 atom compositor."""

import json
import sys
from contextlib import contextmanager
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ecro_diag134a"))
from diagnose import C, O, Workload, clock, digest, parity, prepare, select_batch, snapshot

SETTINGS = json.loads((HERE / "protocol.json").read_text(encoding="utf-8"))
BASE = O.K.compose_atoms


class AddressedSink(O.K.Sink):
    def __init__(self, sink, flags, boundary=None, receiver=None):
        super().__init__(sink.pl, sink.lt, sink.maps, sink.omaps, sink.xb)
        self.flags, self.boundary, self.receiver = flags, boundary, receiver

    def put(self, family, order, position, direction, flux, tir=None, face=None):
        if flux.shape[0] == 0:
            return
        pl = self.pl
        if face is None:
            face = O.K.A.Sink.face_of(self, position)
        if self.boundary is None:
            patch, angular, _, _ = pl.ports.coords(position, face, direction, +1)
        else:
            patch, angular = self.boundary.address(position, face, direction, +1)
        self.xb[order].index_add_(0, patch * O.K.NB + angular, flux)
        ray_o = pl.rigid.to_world_p(position)
        ray_d = pl.rigid.to_world_d(direction)
        if self.receiver is None:
            hit, u, v, _ = O.K.S.G.room_hit(ray_o, ray_d, O.K.O.t3(self.lt["pos"]))
            address = O.K.S.bin_index(hit, u, v)
        else:
            _, _, _, _, address = self.receiver.query(ray_o, ray_d, self.lt)
        use = address >= 0
        index, payload = address[use], flux[use]
        self.maps[family].index_add_(0, index, payload)
        if tir is not None:
            tagged = use & tir
            self.maps[O.K.S.NFAM].index_add_(0, address[tagged], flux[tagged])
        if "A" not in self.flags:
            index, payload = address[use], flux[use]
        self.omaps[order].index_add_(0, O.K.LUT3[index], payload)


class Binding:
    """Own one bound experiment scene. Geometry-dependent descriptors remain object-local."""

    def __init__(self, scene, arm):
        self.pl = scene.pl
        self.arm = arm
        self.boundary, self.receiver, self.fused_normal = None, None, None
        if "B" in arm:
            from addressing import BoundaryAddress

            self.boundary = BoundaryAddress(self.pl.ports)
        if "C" in arm:
            from receiver import ReceiverAddress

            self.receiver = ReceiverAddress(scene)
        if "D" in arm:
            from normal import FusedNormal

            self.fused_normal = FusedNormal(self.boundary)

    def resident(self):
        return {"boundary_bytes": self.boundary.bytes if self.boundary else 0,
                "boundary_identity": self.boundary.identity if self.boundary else None,
                "receiver_bytes": self.receiver.bytes if self.receiver else 0,
                "normal_compile_and_load_ms_first_process_binding": self.fused_normal.compile_ms if self.fused_normal else None}

    def __call__(self, placement, response, sink, *args, **kwargs):
        if placement is not self.pl or sink.pl is not self.pl:
            raise ValueError("The optical addressing binding belongs to a different placement.")
        if self.arm != "O0":
            sink = AddressedSink(sink, self.arm, self.boundary, self.receiver)
        with self.current_normal():
            return BASE(placement, response, sink, *args, **kwargs)

    @contextmanager
    def current_normal(self):
        if self.fused_normal is None:
            yield
            return
        # Limit the local interposition to this one original compose call.
        dom = self.pl.dom
        original = vars(dom).get("normal")
        dom.normal = self.fused_normal
        try:
            yield
        finally:
            if original is None:
                del dom.normal
            else:
                dom.normal = original


def example_run(example, binder):
    return example.run(function=binder)
