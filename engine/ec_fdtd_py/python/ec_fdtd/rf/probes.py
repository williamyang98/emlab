"""GPU probe helpers for extracting port voltage V(t) and Ampere-loop current I(t) in EC-FDTD.

Delegates directly to Rust's :class:`ec_fdtd.PortProbe` /
:meth:`ec_fdtd.Simulation.add_microstrip_port` so the Yee staggering and Ampere-loop sign
convention live in a single source of truth in ``ec_fdtd_3d``.
"""

from __future__ import annotations

from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray

from .._ec_fdtd import DEFAULT_PROBE_BATCH_SIZE, PortProbe, Simulation

PortProbeGroup: TypeAlias = PortProbe


def add_microstrip_port_probes(
    sim: Simulation,
    label: str,
    x_index: int,
    trace_y_start: int,
    trace_y_end: int,
    sub_z_start: int,
    sub_z_end: int,
    trace_z_end: int,
    loop_margin_y: int = 2,
    loop_margin_z: int = 2,
    spatial_average_x: bool = True,
    batch_size: int = DEFAULT_PROBE_BATCH_SIZE,
) -> PortProbe:
    """Register GPU probes for voltage V(t) and Ampere-loop current I(t) at plane ``x = x_index``."""
    return sim.add_microstrip_port(
        label=label,
        x_index=x_index,
        trace_y_range=(trace_y_start, trace_y_end),
        sub_z_range=(sub_z_start, sub_z_end),
        trace_z_end=trace_z_end,
        loop_margin_y=loop_margin_y,
        loop_margin_z=loop_margin_z,
        spatial_average_x=spatial_average_x,
        batch_size=batch_size,
    )


def extract_port_vi(
    port: PortProbe,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Wait for all in-flight batches and extract time-domain ``(V(t), I(t))`` in Volts and Amperes."""
    return port.wait_vi()
