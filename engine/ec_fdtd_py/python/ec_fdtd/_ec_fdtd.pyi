from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Literal, TypeAlias

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .materials import MaterialEditor

Axis: TypeAlias = Literal["x", "y", "z"]
FieldName: TypeAlias = Literal["vx", "vy", "vz", "ix", "iy", "iz"]
ReductionName: TypeAlias = Literal["sum", "mean", "max_abs", "sum_squares"]
ViewerName: TypeAlias = Literal["volume", "3d", "slice", "2d"]
PmlSpec: TypeAlias = (
    None
    | int
    | tuple[int, int, int]
    | tuple[int, int, int, int, int, int]
)

AIR_EPSILON_R: float
FR4_EPSILON_R: float
VACUUM_MU_R: float
COPPER_SIGMA: float


class WgpuContext:
    def __init__(self, strict_webgpu_limits: bool = False) -> None: ...
    @property
    def max_storage_buffers_per_shader_stage(self) -> int: ...


class DecayStopResult:
    @property
    def steps_run(self) -> int: ...
    @property
    def converged(self) -> bool: ...
    @property
    def peak_energy(self) -> float: ...
    @property
    def final_energy(self) -> float: ...
    @property
    def final_decay_db(self) -> float: ...


class Simulation:
    @classmethod
    def empty(
        cls,
        size: tuple[int, int, int],
        cell_spacing: tuple[float, float, float] = (1.0, 1.0, 1.0),
        pml: PmlSpec = None,
        dt: float | None = None,
        bake: bool = False,
        context: WgpuContext | None = None,
    ) -> Simulation: ...

    @classmethod
    def dipole(
        cls,
        size: tuple[int, int, int] | None = None,
        cell_spacing: tuple[float, float, float] | None = None,
        pml: PmlSpec = None,
        source_length: int | None = None,
        source_direction: Axis | None = None,
        source_amplitude: float | None = None,
        bake: bool = True,
        context: WgpuContext | None = None,
    ) -> Simulation: ...

    @classmethod
    def single_ended_pair(
        cls,
        size: tuple[int, int, int] | None = None,
        cell_spacing: tuple[float, float, float] | None = None,
        pml: PmlSpec = None,
        bottom_air_cells: int | None = None,
        metal_thickness: int | None = None,
        substrate_thickness: int | None = None,
        trace_width: int | None = None,
        port_margin_x: int | None = None,
        substrate_epsilon_r: float | None = None,
        conductor_sigma: float | None = None,
        source_amplitude: float | None = None,
        bake: bool = True,
        context: WgpuContext | None = None,
    ) -> Simulation: ...

    @classmethod
    def differential_pair(
        cls,
        size: tuple[int, int, int] | None = None,
        cell_spacing: tuple[float, float, float] | None = None,
        pml: PmlSpec = None,
        bottom_air_cells: int | None = None,
        metal_thickness: int | None = None,
        substrate_thickness: int | None = None,
        trace_width: int | None = None,
        trace_gap: int | None = None,
        port_margin_x: int | None = None,
        substrate_epsilon_r: float | None = None,
        conductor_sigma: float | None = None,
        source_amplitude: float | None = None,
        bake: bool = True,
        context: WgpuContext | None = None,
    ) -> Simulation: ...

    @property
    def size(self) -> tuple[int, int, int]: ...
    @property
    def dt(self) -> float: ...
    @dt.setter
    def dt(self, value: float) -> None: ...
    @property
    def current_step(self) -> int: ...
    @property
    def num_sources(self) -> int: ...
    @property
    def num_pec_sheets(self) -> int: ...
    @property
    def num_lumped_elements(self) -> int: ...
    @property
    def num_probes(self) -> int: ...
    @property
    def recorded_samples(self) -> int: ...
    @property
    def pml_enabled(self) -> bool: ...

    def calculate_minimum_timestep(self) -> float: ...

    @property
    def epsilon_r(self) -> NDArray[np.float32]: ...
    @epsilon_r.setter
    def epsilon_r(self, arr: ArrayLike) -> None: ...

    @property
    def sigma_k(self) -> NDArray[np.float32]: ...
    @sigma_k.setter
    def sigma_k(self, arr: ArrayLike) -> None: ...

    @property
    def mu_r(self) -> NDArray[np.float32]: ...
    @mu_r.setter
    def mu_r(self, arr: ArrayLike) -> None: ...

    def fill_material_box(
        self,
        offset: tuple[int, int, int],
        size: tuple[int, int, int],
        epsilon_r: float | None = None,
        sigma_k: float | None = None,
        mu_r: float | None = None,
    ) -> None: ...

    def edit_materials(self, bake: bool = True) -> MaterialEditor: ...

    def set_grid_spacing(
        self,
        dx: ArrayLike,
        dy: ArrayLike,
        dz: ArrayLike,
    ) -> None: ...

    def get_grid_lines(
        self,
    ) -> tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.float32]]: ...

    def set_pml(self, pml: PmlSpec) -> None: ...

    def add_pec_sheet(
        self,
        normal: Axis,
        plane_index: int,
        u_range: tuple[int, int],
        v_range: tuple[int, int],
    ) -> int: ...
    def clear_pec_sheets(self) -> None: ...

    def add_lumped_resistor(
        self,
        offset: tuple[int, int, int],
        size: tuple[int, int, int] = (1, 1, 1),
        direction: Axis = "z",
        r_ohms: float = 50.0,
    ) -> int: ...
    def add_lumped_capacitor(
        self,
        offset: tuple[int, int, int],
        size: tuple[int, int, int] = (1, 1, 1),
        direction: Axis = "z",
        c_farads: float = 1e-12,
    ) -> int: ...
    def add_lumped_inductor(
        self,
        offset: tuple[int, int, int],
        size: tuple[int, int, int] = (1, 1, 1),
        direction: Axis = "z",
        l_henries: float = 1e-9,
    ) -> int: ...
    def add_lumped_rlc(
        self,
        offset: tuple[int, int, int],
        size: tuple[int, int, int] = (1, 1, 1),
        direction: Axis = "z",
        r_ohms: float | None = None,
        c_farads: float | None = None,
        l_henries: float | None = None,
    ) -> int: ...
    def add_lumped_pec(
        self,
        offset: tuple[int, int, int],
        size: tuple[int, int, int] = (1, 1, 1),
        direction: Axis = "z",
    ) -> int: ...
    def clear_lumped_elements(self) -> None: ...

    def bake_materials(self) -> None: ...
    def reset_fields(self) -> None: ...

    def add_current_source(
        self,
        offset: tuple[int, int, int],
        size: tuple[int, int, int] = (1, 1, 1),
        direction: Axis = "z",
        value: float = 1.0,
        label: str | None = None,
    ) -> int: ...

    def clear_sources(self) -> None: ...
    def set_source_value(self, source_idx: int, value: float) -> None: ...
    def set_source_values(self, values: Sequence[float] | ArrayLike) -> None: ...

    def add_probe(
        self,
        label: str,
        field: FieldName,
        offset: tuple[int, int, int],
        size: tuple[int, int, int] = (1, 1, 1),
        reduction: ReductionName = "sum",
    ) -> int: ...

    def add_point_probe(
        self,
        label: str,
        field: FieldName,
        pos: tuple[int, int, int],
    ) -> int: ...

    def add_line_voltage_probe(
        self,
        label: str,
        axis: Axis,
        offset: tuple[int, int, int],
        length: int,
    ) -> int: ...

    def add_domain_energy_probe(self, label: str, field: FieldName) -> int: ...
    def add_domain_max_abs_probe(self, label: str, field: FieldName) -> int: ...
    def probe_labels(self) -> list[str]: ...
    def record_probes(self) -> int | None: ...
    def clear_probe_samples(self) -> None: ...
    def clear_probes(self) -> None: ...
    def reserve_probe_samples(self, min_capacity: int) -> None: ...
    def read_probes(self) -> NDArray[np.float32]: ...

    def read_field(self, field: FieldName) -> NDArray[np.float32]: ...
    def write_field(self, field: FieldName, data: ArrayLike) -> None: ...

    def run_steps(
        self,
        steps: int,
        batch_size: int = 64,
        record_stride: int | None = None,
    ) -> None: ...

    def run_with_waveforms(
        self,
        waveforms: ArrayLike,
        batch_size: int = 64,
        record_stride: int | None = None,
    ) -> None: ...

    def run_until_decayed(
        self,
        waveforms: ArrayLike | None = None,
        decay_db: float = -50.0,
        check_every: int = 128,
        min_steps: int | None = None,
        max_steps: int = 4096,
        batch_size: int = 64,
        record_stride: int | None = 1,
    ) -> DecayStopResult: ...

    def apply_sources(self) -> None: ...
    def step_voltage(self) -> None: ...
    def step_current(self) -> None: ...
    def step_once(self) -> None: ...
    def flush(self) -> None: ...
    def sync(self) -> None: ...

    def inspect(
        self,
        title: str = "Python Simulation",
        read_only: bool = False,
        viewer: ViewerName = "volume",
        steps_per_frame: int = 16,
        window_size: tuple[float, float] = (1280.0, 800.0),
    ) -> None: ...

    def run_visualiser(
        self,
        on_step: Callable[[Simulation, int], None],
        title: str = "Python Simulation",
        viewer: ViewerName = "volume",
        steps_per_frame: int = 16,
        window_size: tuple[float, float] = (1280.0, 800.0),
    ) -> None: ...
