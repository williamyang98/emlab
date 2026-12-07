"""Type stubs for the compiled Rust/PyO3 extension `ec_fdtd._ec_fdtd`."""

from __future__ import annotations

from collections.abc import Callable, Coroutine, Generator, Sequence
from types import TracebackType
from typing import Any, Literal, TypeAlias

import numpy as np
from numpy.typing import ArrayLike, NDArray

Axis: TypeAlias = Literal["x", "y", "z"]
FieldName: TypeAlias = Literal["vx", "vy", "vz", "ix", "iy", "iz", "edge_ix", "edge_iy", "edge_iz"]
FieldVectorName: TypeAlias = Literal["v", "voltage", "i", "current", "edge_current"]
FieldTargetName: TypeAlias = Literal[
    "Vx", "Vy", "Vz", "Ix", "Iy", "Iz",
    "Rx", "Ry", "Rz", "Cx", "Cy", "Cz", "Lx", "Ly", "Lz",
    "vx", "vy", "vz", "ix", "iy", "iz",
    "rx", "ry", "rz", "cx", "cy", "cz", "lx", "ly", "lz",
    "alpha_x", "alpha_y", "alpha_z", "beta_x", "beta_y", "beta_z",
    "phi_x", "phi_y", "phi_z", "epsilon_r", "sigma_k", "mu_r",
]
ReductionName: TypeAlias = Literal["sum", "mean", "max_abs", "sum_squares"]
ViewerName: TypeAlias = Literal["volume", "slice"]
OverflowPolicyName: TypeAlias = Literal["drop_oldest", "drop_newest", "block"]
QuantityName: TypeAlias = Literal[
    "voltage", "face_current", "edge_current", "epsilon_r", "sigma_k", "mu_r"
]
PmlSpec: TypeAlias = int | tuple[int, int, int] | None
ScalarSamples: TypeAlias = tuple[NDArray[np.float64], NDArray[np.float32]]
VectorSamples: TypeAlias = tuple[NDArray[np.float64], NDArray[np.float32]]

AIR_EPSILON_R: float
FR4_EPSILON_R: float
VACUUM_MU_R: float
COPPER_SIGMA: float
DEFAULT_COURANT_NUMBER: float
DEFAULT_PROBE_BATCH_SIZE: int
DEFAULT_PROBE_RING_SLOTS: int


class GpuContext:
    def __init__(
        self,
        strict_webgpu_limits: bool = False,
        staging_pool_mb: int | None = None,
    ) -> None: ...
    def stream(self, label: str | None = None) -> GpuStream: ...
    def poll(self) -> None: ...
    @property
    def max_storage_buffers_per_shader_stage(self) -> int: ...
    @property
    def strict_webgpu_limits(self) -> bool: ...


class GpuEvent:
    @property
    def is_ready(self) -> bool: ...
    def poll(self) -> bool: ...
    def wait(self) -> None: ...
    def on_ready(self, callback: Callable[[], None]) -> None: ...
    def __await__(self) -> Generator[Any, None, None]: ...


class GpuStream:
    def clone(self) -> GpuStream: ...
    def context(self) -> GpuContext: ...
    def render(
        self,
        renderer: VolumeRenderer | SliceRenderer,
        target: RenderTarget,
    ) -> None: ...
    def flush(self) -> None: ...
    def flush_with_event(self) -> GpuEvent: ...
    def record_event(self) -> GpuEvent: ...
    def sync(self) -> None: ...
    def set_auto_flush_threshold(self, ops: int | None = None) -> None: ...
    @property
    def auto_flush_threshold(self) -> int | None: ...
    def __enter__(self) -> GpuStream: ...
    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None: ...


class FieldData:
    @property
    def size(self) -> tuple[int, int, int]: ...
    @property
    def dt(self) -> float: ...
    @property
    def current_step(self) -> int: ...
    @property
    def current_time(self) -> float: ...
    @property
    def pml_enabled(self) -> bool: ...
    def field_shape(self, field: FieldTargetName) -> tuple[int, int, int]: ...
    def grid_lines(self) -> tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.float32]]: ...
    def render(
        self,
        stream: GpuStream,
        renderer: VolumeRenderer | SliceRenderer,
        target: RenderTarget,
    ) -> None: ...


class Setup:
    def __init__(
        self,
        size: tuple[int, int, int],
        cell_spacing: tuple[float, float, float] = (1.0, 1.0, 1.0),
        pml: PmlSpec = None,
        dt: float | None = None,
        courant_number: float | None = None,
    ) -> None: ...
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
    def pml_enabled(self) -> bool: ...
    @property
    def num_pec_sheets(self) -> int: ...
    @property
    def num_lumped_elements(self) -> int: ...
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
    def set_grid_spacing(self, dx: ArrayLike, dy: ArrayLike, dz: ArrayLike) -> None: ...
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
    def copy(self) -> Setup: ...
    def bake_simulation(
        self,
        stream: GpuStream | None = None,
        context: GpuContext | None = None,
    ) -> Simulation: ...


class SourceHandle:
    @property
    def index(self) -> int: ...


class ProbeHandle:
    @property
    def id(self) -> int: ...
    @property
    def label(self) -> str: ...
    @property
    def batch_size(self) -> int: ...
    @property
    def ring_slots(self) -> int: ...
    @property
    def retain_history(self) -> bool: ...
    @property
    def allow_overwrite(self) -> bool: ...
    @property
    def in_flight_batches(self) -> int: ...
    @property
    def dropped_samples(self) -> int: ...
    def history(self) -> ScalarSamples: ...
    def drain_history(self) -> ScalarSamples: ...
    def wait_history(self) -> ScalarSamples: ...
    def clear_history(self) -> None: ...


class VectorProbeHandle:
    @property
    def label(self) -> str: ...
    @property
    def x(self) -> ProbeHandle: ...
    @property
    def y(self) -> ProbeHandle: ...
    @property
    def z(self) -> ProbeHandle: ...
    @property
    def dropped_samples(self) -> int: ...
    def history(self) -> VectorSamples: ...
    def wait_history(self) -> VectorSamples: ...
    def clear_history(self) -> None: ...


class PortProbe:
    @property
    def label(self) -> str: ...
    @property
    def x_index(self) -> int: ...
    @property
    def spatial_average_x(self) -> bool: ...
    @property
    def v_probe(self) -> ProbeHandle: ...
    @property
    def i_probe(self) -> ProbeHandle: ...
    def handles(self) -> list[ProbeHandle]: ...
    def extract_vi(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...
    def wait_vi(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...


class ProbeTicket:
    @property
    def is_empty(self) -> bool: ...
    @property
    def is_consumed(self) -> bool: ...
    def try_take(self) -> ScalarSamples | None: ...
    def on_ready(self, callback: Callable[[], None]) -> None: ...
    def wait(self) -> ScalarSamples | None: ...
    def get_async(self) -> Coroutine[Any, Any, ScalarSamples | None]: ...
    def __await__(self) -> Generator[Any, None, ScalarSamples | None]: ...


class VectorProbeTicket:
    @property
    def is_empty(self) -> bool: ...
    @property
    def is_consumed(self) -> bool: ...
    def try_take(self) -> VectorSamples | None: ...
    def on_ready(self, callback: Callable[[], None]) -> None: ...
    def wait(self) -> VectorSamples | None: ...
    def get_async(self) -> Coroutine[Any, Any, VectorSamples | None]: ...
    def __await__(self) -> Generator[Any, None, VectorSamples | None]: ...


class WriteSpec:
    def __init__(
        self,
        field: FieldTargetName,
        offset: tuple[int, int, int] = (0, 0, 0),
        size: tuple[int, int, int] | None = None,
    ) -> None: ...
    @property
    def offset(self) -> tuple[int, int, int]: ...
    @property
    def size(self) -> tuple[int, int, int] | None: ...


class ReadSpec:
    def __init__(
        self,
        field: FieldTargetName,
        offset: tuple[int, int, int] = (0, 0, 0),
        size: tuple[int, int, int] | None = None,
        stride: int | tuple[int, int] | tuple[int, int, int] | None = None,
        axis: Axis | None = None,
        index: int | None = None,
    ) -> None: ...
    @staticmethod
    def full(field: FieldTargetName) -> ReadSpec: ...
    @staticmethod
    def slice(
        field: FieldTargetName,
        axis: Axis = "z",
        index: int = 0,
        stride: int | tuple[int, int] | None = None,
    ) -> ReadSpec: ...
    @staticmethod
    def subvolume(
        field: FieldTargetName,
        offset: tuple[int, int, int] = (0, 0, 0),
        size: tuple[int, int, int] | None = None,
        stride: int | tuple[int, int, int] | None = None,
    ) -> ReadSpec: ...


class ArrayReadback:
    @property
    def is_consumed(self) -> bool: ...
    def try_take(self) -> NDArray[np.float32] | None: ...
    def on_ready(self, callback: Callable[[], None]) -> None: ...
    def wait(self) -> NDArray[np.float32]: ...
    def __await__(self) -> Generator[Any, None, NDArray[np.float32]]: ...


class ImageReadback:
    @property
    def is_consumed(self) -> bool: ...
    def try_take(self) -> NDArray[np.uint8] | None: ...
    def on_ready(self, callback: Callable[[], None]) -> None: ...
    def wait(self) -> NDArray[np.uint8]: ...
    def __await__(self) -> Generator[Any, None, NDArray[np.uint8]]: ...


class VolumeCamera:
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
        self, position: tuple[float, float, float], target: tuple[float, float, float]
    ) -> None: ...
    def copy(self) -> VolumeCamera: ...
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


class SliceCamera:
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
    quantity: QuantityName
    axis: Axis
    z_slice: int
    scale_db: float
    zoom: float | None
    offset: tuple[float, float] | None
    background: tuple[float, float, float, float]
    mask_colour: tuple[float, float, float, float]


class VolumeRenderer:
    def __init__(self, camera: VolumeCamera | None = None) -> None: ...
    @property
    def camera(self) -> VolumeCamera: ...
    @camera.setter
    def camera(self, value: VolumeCamera) -> None: ...


class SliceRenderer:
    def __init__(self, camera: SliceCamera | None = None) -> None: ...
    @property
    def camera(self) -> SliceCamera: ...
    @camera.setter
    def camera(self, value: SliceCamera) -> None: ...


class RenderTarget:
    def __init__(
        self,
        context: GpuContext,
        width: int = 640,
        height: int = 480,
    ) -> None: ...
    @property
    def size(self) -> tuple[int, int]: ...
    @property
    def width(self) -> int: ...
    @property
    def height(self) -> int: ...
    def resize(self, width: int, height: int) -> None: ...
    def read_to_cpu(self, stream: GpuStream) -> ImageReadback: ...


class StreamFrame:
    @property
    def step(self) -> int: ...
    @property
    def dropped_before(self) -> int: ...
    @property
    def fields(self) -> dict[str, NDArray[np.float32]]: ...
    def __getitem__(self, key: str) -> NDArray[np.float32]: ...
    def keys(self) -> list[str]: ...


class StreamFrameReadback:
    @property
    def is_consumed(self) -> bool: ...
    def try_take(self) -> StreamFrame | None: ...
    def on_ready(self, callback: Callable[[], None]) -> None: ...
    def wait(self) -> StreamFrame: ...
    def __await__(self) -> Generator[Any, None, StreamFrame]: ...


class FieldStreamer:
    def __init__(
        self,
        target: Simulation | FieldData,
        max_in_flight: int = 8,
        overflow: OverflowPolicyName = "drop_oldest",
        stream: GpuStream | None = None,
    ) -> None: ...
    @property
    def max_in_flight(self) -> int: ...
    @property
    def overflow(self) -> OverflowPolicyName: ...
    @property
    def captured_frames(self) -> int: ...
    @property
    def dropped_frames(self) -> int: ...
    @property
    def in_flight(self) -> int: ...
    @property
    def ready_count(self) -> int: ...
    @property
    def num_channels(self) -> int: ...
    @property
    def channel_names(self) -> list[str]: ...
    @property
    def is_finished(self) -> bool: ...
    def stream(self) -> GpuStream: ...
    def add_slice(
        self,
        name: str,
        field: FieldTargetName,
        axis: Axis = "z",
        index: int = 0,
        stride: int | tuple[int, int] | None = None,
    ) -> int: ...
    def add_subvolume(
        self,
        name: str,
        field: FieldTargetName,
        offset: tuple[int, int, int] = (0, 0, 0),
        size: tuple[int, int, int] | None = None,
        stride: int | tuple[int, int, int] | None = None,
    ) -> int: ...
    def add_field(self, name: str, field: FieldTargetName) -> int: ...
    def clear_channels(self) -> None: ...
    def capture(self) -> bool: ...
    def capture_ticket(self) -> StreamFrameReadback | None: ...
    def poll(self) -> int: ...
    def try_next(self) -> StreamFrame | None: ...
    def take_all_ready(self) -> list[StreamFrame]: ...
    def on_next_ready(self, callback: Callable[[], None]) -> bool: ...
    def wait_next(self) -> StreamFrame | None: ...
    def drain(self) -> list[StreamFrame]: ...
    def finish(self) -> None: ...
    def reset_stream(self) -> None: ...


class Window:
    def __init__(
        self,
        sim: Simulation,
        title: str = "Python Simulation",
        viewer: ViewerName = "volume",
        window_size: tuple[float, float] = (1280.0, 800.0),
        suggested_z_slice: int | None = None,
    ) -> None: ...
    @property
    def is_open(self) -> bool: ...
    def set_title(self, title: str) -> None: ...
    def set_step(self, step: int) -> None: ...
    def sync(self, sim: Simulation) -> None: ...
    def set_simulation(
        self,
        sim: Simulation,
        title: str | None = None,
        suggested_z_slice: int | None = None,
    ) -> None: ...
    def set_overlays(
        self,
        probes: bool | None = None,
        sources: bool | None = None,
        pec_sheets: bool | None = None,
        lumped_elements: bool | None = None,
        pml_bounds: bool | None = None,
        labels: bool | None = None,
    ) -> None: ...
    def set_report(
        self,
        summary: str = "",
        info: Sequence[tuple[str, str]] | None = None,
        metrics: Sequence[tuple[str, str, str, str, bool | None]] | None = None,
        plots: Sequence[Any] | None = None,
    ) -> None: ...
    def clear_report(self) -> None: ...
    def set_viewer(self, viewer: ViewerName) -> None: ...
    def set_volume_camera(self, camera: VolumeCamera) -> None: ...
    def set_slice_camera(self, camera: SliceCamera) -> None: ...
    def poll(
        self,
        sim: Simulation | None = None,
        timeout_ms: float = 0.0,
        redraw: bool = True,
    ) -> bool: ...
    def wait_until_closed(self) -> None: ...
    def close(self) -> None: ...
    def __enter__(self) -> Window: ...
    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None: ...


class Simulation:
    @property
    def size(self) -> tuple[int, int, int]: ...
    @property
    def dt(self) -> float: ...
    @property
    def current_step(self) -> int: ...
    @property
    def current_time(self) -> float: ...
    @property
    def num_sources(self) -> int: ...
    @property
    def num_probes(self) -> int: ...
    @property
    def pml_enabled(self) -> bool: ...
    def context(self) -> GpuContext: ...
    def stream(self) -> GpuStream: ...
    def field_data(self) -> FieldData: ...
    def probes(self) -> list[ProbeHandle]: ...
    def add_source(
        self,
        offset: tuple[int, int, int],
        size: tuple[int, int, int] = (1, 1, 1),
        direction: Axis = "z",
        value: float = 0.0,
        label: str = "source",
    ) -> SourceHandle: ...
    def update_source(self, handle: SourceHandle, value: float) -> None: ...
    def update_sources(self, updates: Sequence[tuple[SourceHandle, float]]) -> None: ...
    def step(self) -> None: ...
    def step_voltage(self) -> None: ...
    def apply_sources(self) -> None: ...
    def step_current(self) -> None: ...
    def reset_fields(self) -> None: ...
    def add_probe(
        self,
        label: str,
        field: FieldName,
        offset: tuple[int, int, int],
        size: tuple[int, int, int] = (1, 1, 1),
        reduction: ReductionName = "sum",
        stride: int | tuple[int, int, int] | None = None,
        batch_size: int = ...,
        ring_slots: int = ...,
        retain_history: bool = True,
        history_capacity: int = 0,
        allow_overwrite: bool = False,
    ) -> ProbeHandle: ...
    def add_point_probe(
        self,
        label: str,
        field: FieldName,
        pos: tuple[int, int, int],
        batch_size: int = ...,
        ring_slots: int = ...,
        retain_history: bool = True,
        history_capacity: int = 0,
        allow_overwrite: bool = False,
    ) -> ProbeHandle: ...
    def add_line_voltage_probe(
        self,
        label: str,
        axis: Axis,
        offset: tuple[int, int, int],
        length: int,
        batch_size: int = ...,
        ring_slots: int = ...,
        retain_history: bool = True,
        history_capacity: int = 0,
        allow_overwrite: bool = False,
    ) -> ProbeHandle: ...
    def add_domain_energy_probe(
        self,
        label: str,
        field: FieldName,
        stride: int | tuple[int, int, int] | None = None,
        batch_size: int = ...,
        ring_slots: int = ...,
        retain_history: bool = True,
        allow_overwrite: bool = False,
    ) -> ProbeHandle: ...
    def add_interior_energy_probe(
        self,
        label: str,
        field: FieldName,
        stride: int | tuple[int, int, int] | None = None,
        batch_size: int = ...,
        ring_slots: int = ...,
        retain_history: bool = True,
        allow_overwrite: bool = False,
    ) -> ProbeHandle: ...
    def add_domain_max_abs_probe(
        self,
        label: str,
        field: FieldName,
        stride: int | tuple[int, int, int] | None = None,
        batch_size: int = ...,
        ring_slots: int = ...,
        retain_history: bool = True,
        allow_overwrite: bool = False,
    ) -> ProbeHandle: ...
    def add_vector_probe(
        self,
        label: str,
        field: FieldVectorName,
        offset: tuple[int, int, int],
        size: tuple[int, int, int] = (1, 1, 1),
        reduction: ReductionName = "sum",
        stride: int | tuple[int, int, int] | None = None,
        batch_size: int = ...,
        ring_slots: int = ...,
        retain_history: bool = True,
        history_capacity: int = 0,
        allow_overwrite: bool = False,
    ) -> VectorProbeHandle: ...
    def add_domain_energy_vector_probe(
        self,
        label: str,
        field: FieldVectorName = "v",
        stride: int | tuple[int, int, int] | None = None,
        batch_size: int = 1,
        ring_slots: int = ...,
        retain_history: bool = False,
        allow_overwrite: bool = False,
    ) -> VectorProbeHandle: ...
    def add_interior_energy_vector_probe(
        self,
        label: str,
        field: FieldVectorName = "v",
        stride: int | tuple[int, int, int] | None = None,
        batch_size: int = 1,
        ring_slots: int = ...,
        retain_history: bool = False,
        allow_overwrite: bool = False,
    ) -> VectorProbeHandle: ...
    def add_microstrip_port(
        self,
        label: str,
        x_index: int,
        trace_y_range: tuple[int, int],
        sub_z_range: tuple[int, int],
        trace_z_end: int,
        loop_margin_y: int = 0,
        loop_margin_z: int = 0,
        spatial_average_x: bool = True,
        batch_size: int = ...,
    ) -> PortProbe: ...
    def sample_probes(self, handles: Sequence[ProbeHandle]) -> list[ProbeTicket]: ...
    def sample_probe(self, handle: ProbeHandle) -> ProbeTicket: ...
    def sample_vector_probe(self, handle: VectorProbeHandle) -> VectorProbeTicket: ...
    def flush_probes(self, handles: Sequence[ProbeHandle]) -> list[ProbeTicket]: ...
    def flush_all_probes(self) -> list[ProbeTicket]: ...
    def flush_vector_probe(self, handle: VectorProbeHandle) -> VectorProbeTicket: ...
    def write_data(
        self,
        data: ArrayLike,
        spec: WriteSpec | None = None,
        *,
        field: FieldTargetName | None = None,
        offset: tuple[int, int, int] = (0, 0, 0),
        size: tuple[int, int, int] | None = None,
    ) -> None: ...
    def read_data(
        self,
        spec: ReadSpec | None = None,
        *,
        field: FieldTargetName | None = None,
        offset: tuple[int, int, int] = (0, 0, 0),
        size: tuple[int, int, int] | None = None,
        stride: int | tuple[int, int] | tuple[int, int, int] | None = None,
        axis: Axis | None = None,
        index: int | None = None,
    ) -> ArrayReadback: ...
    def render(
        self,
        renderer: VolumeRenderer | SliceRenderer,
        target: RenderTarget,
    ) -> None: ...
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
