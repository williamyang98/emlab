from __future__ import annotations

from collections.abc import Callable, Generator, Mapping, Sequence
from typing import Any, Literal, TypeAlias

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .materials import MaterialEditor

Axis: TypeAlias = Literal["x", "y", "z"]
FieldName: TypeAlias = Literal["vx", "vy", "vz", "ix", "iy", "iz"]
QuantityName: TypeAlias = Literal[
    "voltage",
    "face_current",
    "edge_current",
    "epsilon_r",
    "sigma_k",
    "mu_r",
]
ReductionName: TypeAlias = Literal["sum", "mean", "max_abs", "sum_squares"]
ViewerName: TypeAlias = Literal["volume", "3d", "slice", "2d"]
OverflowPolicyName: TypeAlias = Literal["drop_oldest", "drop_newest", "block"]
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
DEFAULT_COURANT_NUMBER: float


class GpuContext:
    def __init__(self, strict_webgpu_limits: bool = False) -> None: ...
    @property
    def max_storage_buffers_per_shader_stage(self) -> int: ...
    def stream(self, label: str | None = None) -> GpuStream: ...


class GpuStream:
    @property
    def is_submitted(self) -> bool: ...
    def record_event(self) -> GpuEvent: ...
    def submit(self) -> None: ...
    def submit_with_event(self) -> GpuEvent: ...
    def __enter__(self) -> GpuStream: ...
    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None: ...


class EnergyReadback:
    @property
    def is_consumed(self) -> bool: ...
    def try_take(self) -> tuple[float, float] | None: ...
    def on_ready(self, callback: Callable[[], None]) -> None: ...
    def __await__(self) -> Generator[Any, None, tuple[float, float]]: ...
    def wait(self) -> tuple[float, float]: ...


class DecayStopTracker:
    def __init__(
        self,
        decay_db: float = -50.0,
        min_steps: int = 64,
        max_steps: int = 10_000,
        check_every: int = 64,
        batch_size: int = 64,
        record_stride: int | None = None,
        waveform_steps: int | None = None,
    ) -> None: ...
    @property
    def steps_run(self) -> int: ...
    @property
    def peak_energy(self) -> float: ...
    @property
    def latest_energy(self) -> float: ...
    @property
    def decay_db(self) -> float: ...
    def record_energy(
        self,
        steps_encoded: int,
        electric_energy: float,
        magnetic_energy: float,
    ) -> DecayStopResult | None: ...


class GpuEvent:
    @property
    def is_ready(self) -> bool: ...
    def on_ready(self, callback: Callable[[], None]) -> None: ...
    def __await__(self) -> Generator[Any, None, None]: ...
    def wait(self) -> None: ...


class FieldView:
    @property
    def size(self) -> tuple[int, int, int]: ...
    @property
    def dt(self) -> float: ...
    @property
    def physical_min(self) -> tuple[float, float]: ...
    @property
    def physical_extent(self) -> tuple[float, float]: ...
    def field_shape(self, field: FieldName) -> tuple[int, int, int]: ...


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


class StopCondition:
    @staticmethod
    def fixed_steps(steps: int) -> StopCondition: ...
    @staticmethod
    def transits(
        path_length_m: float,
        eps_eff: float,
        transits: float,
        pulse_duration_s: float = 0.0,
    ) -> StopCondition: ...
    @staticmethod
    def reflections(
        line_length_m: float,
        eps_eff: float,
        max_reflections: float,
        pulse_duration_s: float = 0.0,
    ) -> StopCondition: ...
    @staticmethod
    def energy_decay(
        decay_db: float = -50.0,
        min_steps: int = 128,
        max_steps: int = 4096,
        check_every: int = 64,
    ) -> StopCondition: ...
    @staticmethod
    def transits_or_decay(
        path_length_m: float,
        eps_eff: float,
        min_transits: float,
        max_transits: float,
        dt: float,
        pulse_duration_s: float = 0.0,
        decay_db: float = -50.0,
    ) -> StopCondition: ...
    @staticmethod
    def any_of(conditions: Sequence[StopCondition]) -> StopCondition: ...
    @staticmethod
    def all_of(conditions: Sequence[StopCondition]) -> StopCondition: ...
    def max_steps(self, dt: float) -> int: ...
    def describe(self, dt: float) -> str: ...


MetricStatusInput: TypeAlias = bool | Literal["pass", "passed", "ok", "fail", "failed", "error", "pending", "wait", "running"]
MetricRow: TypeAlias = tuple[str, str, str, str, MetricStatusInput]
PlotSeriesInput: TypeAlias = (
    tuple[str, ArrayLike, ArrayLike] | tuple[str, ArrayLike, ArrayLike, bool]
)
PlotInput: TypeAlias = tuple[str, str, str, Sequence[PlotSeriesInput]]


class ProbeReadback:
    @property
    def is_consumed(self) -> bool: ...
    def try_take(self) -> NDArray[np.float32] | None: ...
    def on_ready(self, callback: Callable[[], None]) -> None: ...
    def __await__(self) -> Generator[Any, None, NDArray[np.float32]]: ...
    def wait(self) -> NDArray[np.float32]: ...


class VolumeCamera:
    quantity: QuantityName
    axis: Axis
    scale_db: float
    density: float
    max_steps: int | None
    yaw: float
    pitch: float
    distance: float | None
    target: tuple[float, float, float] | None
    fov_deg: float
    clip_min: tuple[float, float, float]
    clip_max: tuple[float, float, float]
    show_bounds: bool
    background: tuple[float, float, float, float]
    def __init__(
        self,
        quantity: QuantityName = "voltage",
        axis: Axis = "z",
        scale_db: float = 0.0,
        density: float = 0.08,
        max_steps: int | None = None,
        yaw: float = 0.7,
        pitch: float = 0.45,
        distance: float | None = None,
        target: tuple[float, float, float] | None = None,
        fov_deg: float = 45.0,
        clip_min: tuple[float, float, float] = (0.0, 0.0, 0.0),
        clip_max: tuple[float, float, float] = (1.0, 1.0, 1.0),
        show_bounds: bool = True,
        background: tuple[float, float, float, float] = (0.02, 0.03, 0.06, 1.0),
    ) -> None: ...
    @staticmethod
    def fit_to_size(size: tuple[int, int, int]) -> tuple[tuple[float, float, float], float]: ...
    def look_at(
        self,
        position: tuple[float, float, float],
        target: tuple[float, float, float],
    ) -> None: ...
    def copy(self) -> VolumeCamera: ...


class SliceCamera:
    quantity: QuantityName
    axis: Axis
    z_slice: int
    scale_db: float
    zoom: float | None
    offset: tuple[float, float] | None
    background: tuple[float, float, float, float]
    mask_colour: tuple[float, float, float, float]
    def __init__(
        self,
        quantity: QuantityName = "voltage",
        axis: Axis = "z",
        z_slice: int = 0,
        scale_db: float = 0.0,
        zoom: float | None = None,
        offset: tuple[float, float] | None = None,
        background: tuple[float, float, float, float] = (0.02, 0.03, 0.06, 1.0),
        mask_colour: tuple[float, float, float, float] = (0.18, 0.2, 0.24, 1.0),
    ) -> None: ...
    def copy(self) -> SliceCamera: ...


class ImageReadback:
    @property
    def is_consumed(self) -> bool: ...
    def try_take(self) -> NDArray[np.uint8] | None: ...
    def on_ready(self, callback: Callable[[], None]) -> None: ...
    def __await__(self) -> Generator[Any, None, NDArray[np.uint8]]: ...
    def wait(self) -> NDArray[np.uint8]: ...


class OffscreenRenderer:
    def __init__(
        self,
        width: int = 640,
        height: int = 480,
        context: GpuContext | None = None,
    ) -> None: ...
    @property
    def width(self) -> int: ...
    @property
    def height(self) -> int: ...
    def resize(self, width: int, height: int) -> None: ...
    def encode_render_volume(
        self,
        stream: GpuStream,
        sim: Simulation | FieldView,
        camera: VolumeCamera | None = None,
    ) -> ImageReadback: ...
    def encode_render_slice(
        self,
        stream: GpuStream,
        sim: Simulation | FieldView,
        camera: SliceCamera | None = None,
    ) -> ImageReadback: ...
    def begin_render_volume(
        self,
        sim: Simulation | FieldView,
        camera: VolumeCamera | None = None,
    ) -> ImageReadback: ...
    def begin_render_slice(
        self,
        sim: Simulation | FieldView,
        camera: SliceCamera | None = None,
    ) -> ImageReadback: ...
    def render_volume(
        self,
        sim: Simulation | FieldView,
        camera: VolumeCamera | None = None,
    ) -> NDArray[np.uint8]: ...
    def render_slice(
        self,
        sim: Simulation | FieldView,
        camera: SliceCamera | None = None,
    ) -> NDArray[np.uint8]: ...


class ArrayReadback:
    @property
    def step(self) -> int: ...
    @property
    def field(self) -> FieldName: ...
    @property
    def shape(self) -> list[int]: ...
    @property
    def is_consumed(self) -> bool: ...
    def try_take(self) -> NDArray[np.float32] | None: ...
    def on_ready(self, callback: Callable[[], None]) -> None: ...
    def __await__(self) -> Generator[Any, None, NDArray[np.float32]]: ...
    def wait(self) -> NDArray[np.float32]: ...


class StreamFrameReadback:
    @property
    def is_consumed(self) -> bool: ...
    def try_take(self) -> StreamFrame | None: ...
    def on_ready(self, callback: Callable[[], None]) -> None: ...
    def __await__(self) -> Generator[Any, None, StreamFrame]: ...
    def wait(self) -> StreamFrame: ...


class StreamFrame:
    @property
    def step(self) -> int: ...
    @property
    def dropped_before(self) -> int: ...
    @property
    def fields(self) -> dict[str, NDArray[np.float32]]: ...
    def __getitem__(self, key: str) -> NDArray[np.float32]: ...
    def __contains__(self, key: str) -> bool: ...
    def __len__(self) -> int: ...


class FieldStreamer:
    def __init__(
        self,
        max_in_flight: int = 8,
        overflow: OverflowPolicyName = "drop_oldest",
        context: GpuContext | None = None,
    ) -> None: ...
    def add_slice(
        self,
        sim: Simulation | FieldView,
        name: str,
        field: FieldName,
        axis: Axis = "z",
        index: int = 0,
        stride: int | tuple[int, int] | None = None,
    ) -> int: ...
    def add_subvolume(
        self,
        sim: Simulation | FieldView,
        name: str,
        field: FieldName,
        offset: tuple[int, int, int] = (0, 0, 0),
        size: tuple[int, int, int] | None = None,
        stride: int | tuple[int, int, int] | None = None,
    ) -> int: ...
    def add_field(
        self,
        sim: Simulation | FieldView,
        name: str,
        field: FieldName,
    ) -> int: ...
    def clear_channels(self) -> None: ...
    def capture(self, target: Simulation | FieldView, step: int | None = None) -> bool: ...
    def encode_capture(
        self,
        stream: GpuStream,
        target: Simulation | FieldView,
        step: int | None = None,
    ) -> StreamFrameReadback | None: ...
    def on_next_ready(self, callback: Callable[[], None]) -> None: ...
    def poll(self) -> int: ...
    def try_next(self) -> StreamFrame | None: ...
    def take_all_ready(self) -> list[StreamFrame]: ...
    def wait_next(self) -> StreamFrame | None: ...
    def drain(self) -> list[StreamFrame]: ...
    def finish(self) -> None: ...
    def reset_stream(self) -> None: ...
    @property
    def is_finished(self) -> bool: ...
    @property
    def max_in_flight(self) -> int: ...
    @property
    def overflow(self) -> OverflowPolicyName: ...
    @property
    def in_flight(self) -> int: ...
    @property
    def ready_count(self) -> int: ...
    @property
    def captured_frames(self) -> int: ...
    @property
    def dropped_frames(self) -> int: ...
    @property
    def num_channels(self) -> int: ...
    @property
    def channel_names(self) -> list[str]: ...


class Window:
    def __init__(
        self,
        sim: Simulation,
        title: str = "EC-FDTD 3D Running Visualiser",
        viewer: ViewerName = "volume",
        window_size: tuple[float, float] = (1440.0, 900.0),
        suggested_z_slice: int | None = None,
    ) -> None: ...
    @property
    def is_open(self) -> bool: ...
    def sync_setup(self, sim: Simulation) -> None: ...
    def set_simulation(
        self,
        sim: Simulation,
        title: str | None = None,
        suggested_z_slice: int | None = None,
    ) -> None: ...
    def set_title(self, title: str) -> None: ...
    def set_step(self, step: int) -> None: ...
    def set_viewer(self, viewer: ViewerName) -> None: ...
    def set_volume_camera(self, camera: VolumeCamera) -> None: ...
    def set_slice_camera(self, camera: SliceCamera) -> None: ...
    def set_overlays(
        self,
        probes: bool | None = None,
        sources: bool | None = None,
        pec_sheets: bool | None = None,
        lumped_elements: bool | None = None,
        pml_bounds: bool | None = None,
        labels: bool | None = None,
    ) -> None: ...
    def highlight_probe(self, probe_id: int | None = None) -> None: ...
    def highlight_overlay(
        self,
        kind: Literal["probe", "source", "pec", "lumped"] | None = None,
        index: int | None = None,
    ) -> None: ...
    def set_report(
        self,
        summary: str = "",
        info: Sequence[tuple[str, str]] | None = None,
        metrics: Sequence[MetricRow] | None = None,
        plots: Sequence[PlotInput] | None = None,
    ) -> None: ...
    def clear_report(self) -> None: ...
    def poll(
        self,
        sim: Simulation | None = None,
        timeout_ms: float = 0.0,
        redraw: bool = True,
    ) -> bool: ...
    def wait_until_closed(self) -> None: ...
    def close(self) -> None: ...
    def __enter__(self) -> Window: ...
    def __exit__(self, exc_type: Any = None, exc_val: Any = None, exc_tb: Any = None) -> None: ...


class PortProbe:
    @property
    def label(self) -> str: ...
    @property
    def x_index(self) -> int: ...
    @property
    def v_probe_id(self) -> int: ...
    @property
    def iy_top_id(self) -> int: ...
    @property
    def iy_bot_id(self) -> int: ...
    @property
    def iz_right_id(self) -> int: ...
    @property
    def iz_left_id(self) -> int: ...
    @property
    def spatial_average_x(self) -> bool: ...
    def extract_vi(
        self,
        probe_matrix: ArrayLike,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...


class Simulation:
    def __init__(
        self,
        size: tuple[int, int, int],
        cell_spacing: tuple[float, float, float] = (1.0, 1.0, 1.0),
        pml: PmlSpec = None,
        dt: float | None = None,
        bake: bool = False,
        context: GpuContext | None = None,
        courant_number: float = 0.98,
    ) -> None: ...

    @classmethod
    def empty(
        cls,
        size: tuple[int, int, int],
        cell_spacing: tuple[float, float, float] = (1.0, 1.0, 1.0),
        pml: PmlSpec = None,
        dt: float | None = None,
        bake: bool = False,
        context: GpuContext | None = None,
        courant_number: float = 0.98,
    ) -> Simulation: ...

    @property
    def size(self) -> tuple[int, int, int]: ...
    @property
    def dt(self) -> float: ...
    @dt.setter
    def dt(self, value: float) -> None: ...
    @property
    def courant_number(self) -> float: ...
    @courant_number.setter
    def courant_number(self, value: float) -> None: ...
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

    def field_view(self) -> FieldView: ...
    def calculate_minimum_timestep(self, courant_number: float | None = None) -> float: ...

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
        stride: int | tuple[int, int, int] | None = None,
        sample_stride: int = 1,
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

    def add_domain_energy_probe(
        self,
        label: str,
        field: FieldName,
        stride: int | tuple[int, int, int] | None = None,
        sample_stride: int = 1,
    ) -> int: ...
    def add_interior_energy_probe(
        self,
        label: str,
        field: FieldName,
        stride: int | tuple[int, int, int] | None = None,
        sample_stride: int = 1,
    ) -> int: ...
    def add_domain_max_abs_probe(
        self,
        label: str,
        field: FieldName,
        stride: int | tuple[int, int, int] | None = None,
        sample_stride: int = 1,
    ) -> int: ...
    def add_microstrip_port(
        self,
        label: str,
        x_index: int,
        trace_y_range: tuple[int, int],
        sub_z_range: tuple[int, int],
        trace_z_end: int,
        loop_margin_y: int = 2,
        loop_margin_z: int = 2,
        spatial_average_x: bool = True,
    ) -> PortProbe: ...
    def probe_labels(self) -> list[str]: ...
    def record_probes(self) -> int | None: ...
    def clear_probe_samples(self) -> None: ...
    def clear_probes(self) -> None: ...
    def reserve_probe_samples(self, min_capacity: int) -> None: ...
    def stream(self, label: str | None = None) -> GpuStream: ...
    def encode_step_once(self, stream: GpuStream) -> None: ...
    def encode_steps(
        self,
        stream: GpuStream,
        steps: int,
        record_stride: int | None = None,
    ) -> None: ...
    def encode_set_source_value(
        self,
        stream: GpuStream,
        source_index: int,
        value: float,
    ) -> None: ...
    def encode_record_probes(self, stream: GpuStream) -> int | None: ...
    def encode_read_probes(self, stream: GpuStream) -> ProbeReadback | None: ...
    def encode_read_slice(
        self,
        stream: GpuStream,
        field: FieldName,
        axis: Axis = "z",
        index: int = 0,
        stride: int | tuple[int, int] | None = None,
    ) -> ArrayReadback: ...
    def encode_read_field(self, stream: GpuStream, field: FieldName) -> ArrayReadback: ...
    def encode_sample_energies(self, stream: GpuStream) -> EnergyReadback: ...
    def enqueue_decay_step(
        self,
        tracker: DecayStopTracker,
        waveforms: ArrayLike | None = None,
    ) -> tuple[int, EnergyReadback] | DecayStopResult: ...

    def read_probes(self) -> NDArray[np.float32]: ...
    def begin_read_probes(self) -> ProbeReadback | None: ...

    def read_field(self, field: FieldName) -> NDArray[np.float32]: ...
    def begin_read_slice(
        self,
        field: FieldName,
        axis: Axis = "z",
        index: int = 0,
        stride: int | tuple[int, int] | None = None,
    ) -> ArrayReadback: ...
    def begin_read_subvolume(
        self,
        field: FieldName,
        offset: tuple[int, int, int] = (0, 0, 0),
        size: tuple[int, int, int] | None = None,
        stride: int | tuple[int, int, int] | None = None,
    ) -> ArrayReadback: ...
    def begin_read_field(self, field: FieldName) -> ArrayReadback: ...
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

    def run_until_stop(
        self,
        condition: StopCondition,
        waveforms: ArrayLike | None = None,
        batch_size: int = 64,
        record_stride: int | None = 1,
    ) -> DecayStopResult: ...

    def apply_sources(self) -> None: ...
    def step_voltage(self) -> None: ...
    def step_current(self) -> None: ...
    def step_once(self) -> None: ...
    def flush(self) -> None: ...
    def record_event(self) -> GpuEvent: ...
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
