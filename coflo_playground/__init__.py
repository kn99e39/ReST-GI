"""Interactive playground on top of the canonical CoFLO package (``coflo``).

A separate renderer: it imports ``coflo`` and the trained Phase C components, and changes nothing in either. It opens
a viewport in the browser where objects, lights and the camera are moved by hand, and reports what each step costs:

  camera frame      TransportCamera.trace_first (emitters and the physical n = 1) + read of the resident
                    transport state at the first hit (n >= 2); `--readout second` and the glass scene read it one
                    hit later (TransportCamera.trace: physical n = 1, 2; state n >= 3)
  geometry edit     scene update -> preview frame with the stale state -> configuration rebuild -> state build
                    (coflo.transport.compose.coflo_response) -> frame with the updated state

Run ``python -m coflo_playground --help``. See README.md in this directory.
"""

__all__ = ["engine", "camera"]
