"""GPU probe helpers for extracting port voltage V(t) and Ampere-loop current I(t) in EC-FDTD.

EC-FDTD sign & Yee staggering convention (verified against ``kernel_update_voltage.wgsl`` and
``kernel_update_current.wgsl``):

- Edge voltage ``Vz[k, j, i] = integral(Ez dz)`` lives at transverse node ``(x_i, y_j)``.
  Summing ``Vz`` from ground plane to signal trace gives ``V_port = sum(Vz)``.
- Face currents ``Iy[k, j, i]`` and ``Iz[k, j, i]`` live at ``x = x_{i + 1/2}`` and satisfy
  ``I_face = -H * dl_dual``.
- Integrating the discrete curl around a rectangular loop enclosing the signal trace in the
  YZ plane gives the +x-propagating trace current (paired with ``V_port = +sum(Vz)``):

      I_port = -(sum(Iy_top) - sum(Iy_bot) - sum(Iz_right) + sum(Iz_left))

- Averaging the loop over ``i - 1`` (``x_{i - 1/2}``) and ``i`` (``x_{i + 1/2}``) spatially
  co-locates ``I_port`` at the exact plane ``x = x_i`` of ``V_port``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .._ec_fdtd import Simulation


@dataclass(frozen=True)
class PortProbeGroup:
    """GPU probe indices forming one spatially co-located (V, I) port reference plane."""

    label: str
    x_index: int
    v_probe_id: int
    iy_top_id: int
    iy_bot_id: int
    iz_right_id: int
    iz_left_id: int
    spatial_average_x: bool = True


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
) -> PortProbeGroup:
    """Register GPU probes for voltage V(t) and Ampere-loop current I(t) at plane ``x = x_index``.

    Parameters
    ----------
    sim:
        Target ``Simulation`` instance (must have no samples recorded yet).
    label:
        Prefix for registered probe labels.
    x_index:
        X grid-line index of the reference plane. When ``spatial_average_x=True`` (default),
        current faces at ``x_index - 1`` and ``x_index`` are averaged to co-locate I with V.
    trace_y_start, trace_y_end:
        Half-open Y cell range ``[trace_y_start, trace_y_end)`` of the signal trace.
    sub_z_start, sub_z_end:
        Half-open Z cell range ``[sub_z_start, sub_z_end)`` of the substrate between ground and trace.
    trace_z_end:
        Upper Z cell boundary of the signal trace (``sub_z_end + metal_thickness``).
    loop_margin_y:
        Number of cells to expand the Ampere loop beyond the trace edges in +/-Y.
    loop_margin_z:
        Number of cells to extend the top of the Ampere loop above ``trace_z_end``.
    """
    nx, ny, nz = sim.size
    if spatial_average_x and x_index < 1:
        raise ValueError("x_index must be >= 1 when spatial_average_x=True")
    if x_index >= nx:
        raise ValueError(f"x_index ({x_index}) must be < nx ({nx})")

    # Voltage line integral centered horizontally under the signal trace (from ground to trace).
    y_center = (trace_y_start + trace_y_end) // 2
    sub_height = sub_z_end - sub_z_start
    if sub_height <= 0:
        raise ValueError("sub_z_end must be > sub_z_start")

    v_id = sim.add_line_voltage_probe(
        f"{label}:V",
        axis="z",
        offset=(x_index, y_center, sub_z_start),
        length=sub_height,
    )

    # Ampere loop enclosing Vx edges j in [j0, j1] and k in [k0, k1].
    # Place the bottom side inside the substrate just below the trace (k0 - 1 = sub_z_end - 1)
    # and the top side in air above the trace (k1 = trace_z_end + loop_margin_z).
    j0 = max(1, trace_y_start - loop_margin_y)
    j1 = min(ny - 1, trace_y_end + loop_margin_y)
    k0 = sub_z_end
    k1 = min(nz - 1, trace_z_end + loop_margin_z)
    if k0 < 1 or k1 <= k0:
        raise ValueError(f"Invalid vertical Ampere loop bounds k0={k0}, k1={k1} for nz={nz}")

    ix_start = x_index - 1 if spatial_average_x else x_index
    ix_len = 2 if spatial_average_x else 1
    y_span = j1 - j0 + 1
    z_span = k1 - k0 + 1

    # Discrete curl around Vx edges (j in [j0..=j1], k in [k0..=k1]):
    #   I_loop = sum_{j=j0..=j1} Iy[k1, j, i]     (top)
    #          - sum_{j=j0..=j1} Iy[k0-1, j, i]   (bottom)
    #          - sum_{k=k0..=k1} Iz[k, j1, i]     (right)
    #          + sum_{k=k0..=k1} Iz[k, j0-1, i]   (left)
    iy_top_id = sim.add_probe(
        f"{label}:Iy_top",
        field="iy",
        offset=(ix_start, j0, k1),
        size=(ix_len, y_span, 1),
        reduction="sum",
    )
    iy_bot_id = sim.add_probe(
        f"{label}:Iy_bot",
        field="iy",
        offset=(ix_start, j0, k0 - 1),
        size=(ix_len, y_span, 1),
        reduction="sum",
    )
    iz_right_id = sim.add_probe(
        f"{label}:Iz_right",
        field="iz",
        offset=(ix_start, j1, k0),
        size=(ix_len, 1, z_span),
        reduction="sum",
    )
    iz_left_id = sim.add_probe(
        f"{label}:Iz_left",
        field="iz",
        offset=(ix_start, j0 - 1, k0),
        size=(ix_len, 1, z_span),
        reduction="sum",
    )

    return PortProbeGroup(
        label=label,
        x_index=x_index,
        v_probe_id=v_id,
        iy_top_id=iy_top_id,
        iy_bot_id=iy_bot_id,
        iz_right_id=iz_right_id,
        iz_left_id=iz_left_id,
        spatial_average_x=spatial_average_x,
    )


def extract_port_vi(
    probe_matrix: NDArray[np.float32] | NDArray[np.float64],
    port: PortProbeGroup,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Extract time-domain ``(V(t), I(t))`` in Volts and Amperes for a :class:`PortProbeGroup`.

    Positive ``I(t)`` flows in the ``+x`` direction paired with positive ``V(t) = sum(Vz)`` so
    that a ``+x``-traveling wave satisfies ``V(f) / I_aligned(f) = +Z0``.
    """
    data = np.asarray(probe_matrix, dtype=np.float64)
    v_t = data[:, port.v_probe_id]
    scale = 0.5 if port.spatial_average_x else 1.0
    iy_top = scale * data[:, port.iy_top_id]
    iy_bot = scale * data[:, port.iy_bot_id]
    iz_right = scale * data[:, port.iz_right_id]
    iz_left = scale * data[:, port.iz_left_id]
    i_t = -(iy_top - iy_bot - iz_right + iz_left)
    return v_t, i_t
