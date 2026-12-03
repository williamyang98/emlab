"""Builders for uniform and stepped-impedance microstrip FDTD testbenches."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .._ec_fdtd import COPPER_SIGMA, FR4_EPSILON_R, Simulation, WgpuContext
from .formulas import MicrostripAnalytics, microstrip_hammerstad_jensen, microstrip_wheeler
from .network import TwoPortNetworkResult, extract_two_port_network, recommended_gaussian_pulse
from .probes import PortProbeGroup, add_microstrip_port_probes, extract_port_vi


@dataclass(frozen=True)
class MicrostripSpec:
    """Geometric and material specification for a uniform microstrip transmission line."""

    trace_width_cells: int
    substrate_height_cells: int
    cell_size_m: float = 0.2e-3
    metal_thickness_cells: int = 1
    epsilon_r: float = FR4_EPSILON_R
    conductor_sigma: float = COPPER_SIGMA
    pml_x_cells: int = 10
    pml_y_cells: int = 10
    pml_z_cells: int = 8
    bottom_air_cells: int = 2
    top_air_cells: int = 12
    side_margin_cells: int = 10
    source_margin_x: int = 4
    port1_from_source_cells: int = 16
    port_separation_cells: int = 20
    port2_to_pml_cells: int = 10
    loop_margin_y: int = 2
    loop_margin_z: int = 2

    @property
    def width_m(self) -> float:
        return self.trace_width_cells * self.cell_size_m

    @property
    def height_m(self) -> float:
        return self.substrate_height_cells * self.cell_size_m

    @property
    def thickness_m(self) -> float:
        return self.metal_thickness_cells * self.cell_size_m

    @property
    def port_separation_m(self) -> float:
        return self.port_separation_cells * self.cell_size_m

    @property
    def grid_size(self) -> tuple[int, int, int]:
        nx = (
            self.pml_x_cells
            + self.source_margin_x
            + self.port1_from_source_cells
            + self.port_separation_cells
            + self.port2_to_pml_cells
            + self.pml_x_cells
        )
        ny = 2 * self.pml_y_cells + 2 * self.side_margin_cells + self.trace_width_cells
        nz = (
            self.pml_z_cells
            + self.bottom_air_cells
            + self.metal_thickness_cells
            + self.substrate_height_cells
            + self.metal_thickness_cells
            + self.top_air_cells
            + self.pml_z_cells
        )
        return (nx, ny, nz)

    @property
    def ground_z_range(self) -> tuple[int, int]:
        z0 = self.pml_z_cells + self.bottom_air_cells
        return (z0, z0 + self.metal_thickness_cells)

    @property
    def substrate_z_range(self) -> tuple[int, int]:
        z0 = self.ground_z_range[1]
        return (z0, z0 + self.substrate_height_cells)

    @property
    def trace_z_range(self) -> tuple[int, int]:
        z0 = self.substrate_z_range[1]
        return (z0, z0 + self.metal_thickness_cells)

    @property
    def trace_y_range(self) -> tuple[int, int]:
        _, ny, _ = self.grid_size
        y0 = (ny - self.trace_width_cells) // 2
        return (y0, y0 + self.trace_width_cells)

    @property
    def source_x(self) -> int:
        return self.pml_x_cells + self.source_margin_x

    @property
    def port1_x(self) -> int:
        return self.source_x + self.port1_from_source_cells

    @property
    def port2_x(self) -> int:
        return self.port1_x + self.port_separation_cells

    def hammerstad_jensen(self) -> MicrostripAnalytics:
        return microstrip_hammerstad_jensen(
            self.width_m, self.height_m, self.epsilon_r, self.thickness_m
        )

    def wheeler(self) -> MicrostripAnalytics:
        return microstrip_wheeler(
            self.width_m, self.height_m, self.epsilon_r, self.thickness_m
        )


@dataclass(frozen=True)
class SteppedMicrostripSpec:
    """Specification for a 2-port stepped-impedance microstrip (feed Z1 -> section Z2 -> feed Z1)."""

    feed_width_cells: int
    section_width_cells: int
    section_length_cells: int
    substrate_height_cells: int
    cell_size_m: float = 0.2e-3
    metal_thickness_cells: int = 1
    epsilon_r: float = FR4_EPSILON_R
    conductor_sigma: float = COPPER_SIGMA
    pml_x_cells: int = 10
    pml_y_cells: int = 10
    pml_z_cells: int = 8
    bottom_air_cells: int = 2
    top_air_cells: int = 12
    side_margin_cells: int = 10
    source_margin_x: int = 4
    port1_from_source_cells: int = 16
    port1_to_step_cells: int = 10
    step_to_port2_cells: int = 10
    port2_to_pml_cells: int = 10
    loop_margin_y: int = 2
    loop_margin_z: int = 2

    @property
    def max_width_cells(self) -> int:
        return max(self.feed_width_cells, self.section_width_cells)

    @property
    def grid_size(self) -> tuple[int, int, int]:
        nx = (
            self.pml_x_cells
            + self.source_margin_x
            + self.port1_from_source_cells
            + self.port1_to_step_cells
            + self.section_length_cells
            + self.step_to_port2_cells
            + self.port2_to_pml_cells
            + self.pml_x_cells
        )
        ny = 2 * self.pml_y_cells + 2 * self.side_margin_cells + self.max_width_cells
        nz = (
            self.pml_z_cells
            + self.bottom_air_cells
            + self.metal_thickness_cells
            + self.substrate_height_cells
            + self.metal_thickness_cells
            + self.top_air_cells
            + self.pml_z_cells
        )
        return (nx, ny, nz)

    @property
    def ground_z_range(self) -> tuple[int, int]:
        z0 = self.pml_z_cells + self.bottom_air_cells
        return (z0, z0 + self.metal_thickness_cells)

    @property
    def substrate_z_range(self) -> tuple[int, int]:
        z0 = self.ground_z_range[1]
        return (z0, z0 + self.substrate_height_cells)

    @property
    def trace_z_range(self) -> tuple[int, int]:
        z0 = self.substrate_z_range[1]
        return (z0, z0 + self.metal_thickness_cells)

    @property
    def feed_y_range(self) -> tuple[int, int]:
        _, ny, _ = self.grid_size
        y0 = (ny - self.feed_width_cells) // 2
        return (y0, y0 + self.feed_width_cells)

    @property
    def section_y_range(self) -> tuple[int, int]:
        _, ny, _ = self.grid_size
        y0 = (ny - self.section_width_cells) // 2
        return (y0, y0 + self.section_width_cells)

    @property
    def source_x(self) -> int:
        return self.pml_x_cells + self.source_margin_x

    @property
    def port1_x(self) -> int:
        return self.source_x + self.port1_from_source_cells

    @property
    def step_x_range(self) -> tuple[int, int]:
        x0 = self.port1_x + self.port1_to_step_cells
        return (x0, x0 + self.section_length_cells)

    @property
    def port2_x(self) -> int:
        return self.step_x_range[1] + self.step_to_port2_cells

    @property
    def port_separation_m(self) -> float:
        return (self.port2_x - self.port1_x) * self.cell_size_m

    @property
    def section_length_m(self) -> float:
        return self.section_length_cells * self.cell_size_m

    @property
    def feed_length_between_ports_m(self) -> float:
        return (self.port1_to_step_cells + self.step_to_port2_cells) * self.cell_size_m

    def feed_analytics(self) -> MicrostripAnalytics:
        return microstrip_hammerstad_jensen(
            self.feed_width_cells * self.cell_size_m,
            self.substrate_height_cells * self.cell_size_m,
            self.epsilon_r,
            self.metal_thickness_cells * self.cell_size_m,
        )

    def section_analytics(self) -> MicrostripAnalytics:
        return microstrip_hammerstad_jensen(
            self.section_width_cells * self.cell_size_m,
            self.substrate_height_cells * self.cell_size_m,
            self.epsilon_r,
            self.metal_thickness_cells * self.cell_size_m,
        )


@dataclass
class MicrostripTestbench:
    """Assembled microstrip simulation ready for broadband pulse excitation and RF extraction."""

    sim: Simulation
    port1: PortProbeGroup
    port2: PortProbeGroup
    port_separation_m: float

    def run_gaussian(
        self,
        num_steps: int,
        f_max_hz: float,
        batch_size: int = 64,
        record_stride: int = 1,
        z_ref_ohms: float | None = None,
        nfft: int | None = None,
    ) -> tuple[TwoPortNetworkResult, NDArray[np.float32]]:
        """Excite Port 1 with a Gaussian pulse, run on GPU, and extract 2-port RF parameters."""
        pulse = recommended_gaussian_pulse(
            dt=self.sim.dt,
            f_max_hz=f_max_hz,
            num_steps=num_steps,
        )
        self.sim.reset_fields()
        self.sim.run_with_waveforms(pulse, batch_size=batch_size, record_stride=record_stride)
        raw_probes = self.sim.read_probes()

        v1_t, i1_t = extract_port_vi(raw_probes, self.port1)
        v2_t, i2_t = extract_port_vi(raw_probes, self.port2)
        network = extract_two_port_network(
            v1_t=v1_t,
            i1_t=i1_t,
            v2_t=v2_t,
            i2_t=i2_t,
            dt=self.sim.dt,
            port_separation_m=self.port_separation_m,
            z_ref_ohms=z_ref_ohms,
            record_stride=record_stride,
            nfft=nfft,
        )
        return network, raw_probes


def build_microstrip_testbench(
    spec: MicrostripSpec,
    context: WgpuContext | None = None,
) -> MicrostripTestbench:
    """Construct a baked uniform microstrip simulation with launch source and two (V, I) ports."""
    nx, ny, nz = spec.grid_size
    dx = spec.cell_size_m
    sim = Simulation.empty(
        size=(nx, ny, nz),
        cell_spacing=(dx, dx, dx),
        pml=(spec.pml_x_cells, spec.pml_y_cells, spec.pml_z_cells),
        bake=False,
        context=context,
    )

    gnd_z0, gnd_z1 = spec.ground_z_range
    sub_z0, sub_z1 = spec.substrate_z_range
    tr_z0, tr_z1 = spec.trace_z_range
    tr_y0, tr_y1 = spec.trace_y_range

    # Full-width ground plane and dielectric substrate extending into PMLs
    sim.fill_material_box(
        offset=(0, 0, gnd_z0),
        size=(nx, ny, gnd_z1 - gnd_z0),
        sigma_k=spec.conductor_sigma,
    )
    sim.fill_material_box(
        offset=(0, 0, sub_z0),
        size=(nx, ny, sub_z1 - sub_z0),
        epsilon_r=spec.epsilon_r,
    )
    # Signal trace spanning full X into both -x and +x CPMLs
    sim.fill_material_box(
        offset=(0, tr_y0, tr_z0),
        size=(nx, tr_y1 - tr_y0, tr_z1 - tr_z0),
        sigma_k=spec.conductor_sigma,
    )

    # Vertical current sheet source spanning the substrate beneath the signal trace
    sim.add_current_source(
        offset=(spec.source_x, tr_y0, sub_z0),
        size=(1, spec.trace_width_cells + 1, spec.substrate_height_cells),
        direction="z",
        value=1.0,
        label="port1_launch",
    )

    port1 = add_microstrip_port_probes(
        sim,
        label="port1",
        x_index=spec.port1_x,
        trace_y_start=tr_y0,
        trace_y_end=tr_y1,
        sub_z_start=sub_z0,
        sub_z_end=sub_z1,
        trace_z_end=tr_z1,
        loop_margin_y=spec.loop_margin_y,
        loop_margin_z=spec.loop_margin_z,
    )
    port2 = add_microstrip_port_probes(
        sim,
        label="port2",
        x_index=spec.port2_x,
        trace_y_start=tr_y0,
        trace_y_end=tr_y1,
        sub_z_start=sub_z0,
        sub_z_end=sub_z1,
        trace_z_end=tr_z1,
        loop_margin_y=spec.loop_margin_y,
        loop_margin_z=spec.loop_margin_z,
    )

    sim.bake_materials()
    return MicrostripTestbench(
        sim=sim,
        port1=port1,
        port2=port2,
        port_separation_m=spec.port_separation_m,
    )


def build_stepped_microstrip_testbench(
    spec: SteppedMicrostripSpec,
    context: WgpuContext | None = None,
) -> MicrostripTestbench:
    """Construct a baked stepped-impedance microstrip (feed -> mismatched section -> feed)."""
    nx, ny, nz = spec.grid_size
    dx = spec.cell_size_m
    sim = Simulation.empty(
        size=(nx, ny, nz),
        cell_spacing=(dx, dx, dx),
        pml=(spec.pml_x_cells, spec.pml_y_cells, spec.pml_z_cells),
        bake=False,
        context=context,
    )

    gnd_z0, gnd_z1 = spec.ground_z_range
    sub_z0, sub_z1 = spec.substrate_z_range
    tr_z0, tr_z1 = spec.trace_z_range
    feed_y0, feed_y1 = spec.feed_y_range
    sec_y0, sec_y1 = spec.section_y_range
    step_x0, step_x1 = spec.step_x_range

    sim.fill_material_box(
        offset=(0, 0, gnd_z0),
        size=(nx, ny, gnd_z1 - gnd_z0),
        sigma_k=spec.conductor_sigma,
    )
    sim.fill_material_box(
        offset=(0, 0, sub_z0),
        size=(nx, ny, sub_z1 - sub_z0),
        epsilon_r=spec.epsilon_r,
    )

    # Feed line left of step, mismatched central section, feed line right of step
    sim.fill_material_box(
        offset=(0, feed_y0, tr_z0),
        size=(step_x0, feed_y1 - feed_y0, tr_z1 - tr_z0),
        sigma_k=spec.conductor_sigma,
    )
    sim.fill_material_box(
        offset=(step_x0, sec_y0, tr_z0),
        size=(step_x1 - step_x0, sec_y1 - sec_y0, tr_z1 - tr_z0),
        sigma_k=spec.conductor_sigma,
    )
    sim.fill_material_box(
        offset=(step_x1, feed_y0, tr_z0),
        size=(nx - step_x1, feed_y1 - feed_y0, tr_z1 - tr_z0),
        sigma_k=spec.conductor_sigma,
    )

    sim.add_current_source(
        offset=(spec.source_x, feed_y0, sub_z0),
        size=(1, spec.feed_width_cells + 1, spec.substrate_height_cells),
        direction="z",
        value=1.0,
        label="port1_launch",
    )

    port1 = add_microstrip_port_probes(
        sim,
        label="port1",
        x_index=spec.port1_x,
        trace_y_start=feed_y0,
        trace_y_end=feed_y1,
        sub_z_start=sub_z0,
        sub_z_end=sub_z1,
        trace_z_end=tr_z1,
        loop_margin_y=spec.loop_margin_y,
        loop_margin_z=spec.loop_margin_z,
    )
    port2 = add_microstrip_port_probes(
        sim,
        label="port2",
        x_index=spec.port2_x,
        trace_y_start=feed_y0,
        trace_y_end=feed_y1,
        sub_z_start=sub_z0,
        sub_z_end=sub_z1,
        trace_z_end=tr_z1,
        loop_margin_y=spec.loop_margin_y,
        loop_margin_z=spec.loop_margin_z,
    )

    sim.bake_materials()
    return MicrostripTestbench(
        sim=sim,
        port1=port1,
        port2=port2,
        port_separation_m=spec.port_separation_m,
    )
