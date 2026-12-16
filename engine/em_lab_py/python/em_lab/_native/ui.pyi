"""Type stubs for the compiled `em_lab._native.ui`."""

from __future__ import annotations

from collections.abc import Callable, Generator, Sequence
from types import TracebackType
from typing import Any, Literal, TypeAlias, TypedDict

import numpy as np
from numpy.typing import NDArray

from .ec_fdtd_3d import (
    Axis,
    ContinuousScene,
    DiscreteScene,
    FarFieldResult,
    FieldData,
    MeshReport,
    Simulation,
)
from .gpu import GpuContext, GpuStream

CameraViewName: TypeAlias = Literal["iso", "x", "y", "z"]
DockName: TypeAlias = Literal["left", "right", "bottom", "center"]
TabName: TypeAlias = Literal["overview", "plots", "tables", "setup", "geometry", "layers"]
LobeScaleModeName: TypeAlias = Literal["dbi", "linear"]
QuantityName: TypeAlias = Literal[
    "voltage", "face_current", "edge_current", "epsilon_r", "sigma_k", "mu_r"
]
Geometry: TypeAlias = tuple[ContinuousScene, DiscreteScene, MeshReport]
"""A declared scene with the `(DiscreteScene, MeshReport)` that `Mesher.mesh` made of it."""


class ImageReadback:
    @property
    def is_consumed(self) -> bool: ...
    def try_take(self) -> NDArray[np.uint8] | None: ...
    def on_ready(self, callback: Callable[[], None]) -> None: ...
    def wait(self) -> NDArray[np.uint8]: ...
    def __await__(self) -> Generator[Any, None, NDArray[np.uint8]]: ...


class Camera3D:
    def __init__(
        self,
        target: tuple[float, float, float] = (0.0, 0.0, 0.0),
        yaw: float = 0.7,
        pitch: float = 0.45,
        distance: float = 50.0,
        fov_deg: float = 45.0,
    ) -> None: ...
    @staticmethod
    def fit_to_grid(grid_size: tuple[int, int, int]) -> Camera3D: ...
    @staticmethod
    def fit_slice(
        grid_size: tuple[int, int, int],
        slice_axis: Axis = "z",
        slice_index: int = 0,
        aspect: float = 1.0,
        fov_deg: float = 45.0,
    ) -> Camera3D: ...
    def fit_in_place(self, grid_size: tuple[int, int, int]) -> None: ...
    def look_at(
        self, position: tuple[float, float, float], target: tuple[float, float, float]
    ) -> None: ...
    def copy(self) -> Camera3D: ...
    target: tuple[float, float, float]
    yaw: float
    pitch: float
    distance: float
    fov_deg: float


class VolumeRenderer:
    def __init__(
        self,
        camera: Camera3D | None = None,
        quantity: QuantityName = "voltage",
        axis: Axis = "z",
        scale_db: float = 0.0,
        density: float = 0.1,
        max_steps: int | None = None,
        clip_min: tuple[float, float, float] = (0.0, 0.0, 0.0),
        clip_max: tuple[float, float, float] = (1.0, 1.0, 1.0),
        show_bounds: bool = True,
        opacity: float = 1.0,
        visible: bool = True,
        clear_color: tuple[float, float, float, float] | None = None,
    ) -> None: ...
    camera: Camera3D
    visible: bool
    opacity: float
    quantity: QuantityName
    axis: Axis
    scale_db: float
    density: float
    max_steps: int | None
    clip_min: tuple[float, float, float]
    clip_max: tuple[float, float, float]
    show_bounds: bool
    clear_color: tuple[float, float, float, float] | None


class SliceRenderer:
    def __init__(
        self,
        camera: Camera3D | None = None,
        slice_axis: Axis = "z",
        slice_index: int = 0,
        quantity: QuantityName = "voltage",
        field_axis: Axis = "z",
        scale_db: float = 0.0,
        opacity: float = 0.75,
        visible: bool = True,
        xray_transparency: bool = True,
        show_border: bool = True,
        clear_color: tuple[float, float, float, float] | None = None,
    ) -> None: ...
    camera: Camera3D
    visible: bool
    opacity: float
    slice_axis: Axis
    slice_index: int
    quantity: QuantityName
    field_axis: Axis
    scale_db: float
    xray_transparency: bool
    show_border: bool
    clear_color: tuple[float, float, float, float] | None


class LobeRenderer:
    def __init__(
        self,
        camera: Camera3D | None = None,
        opacity: float = 0.60,
        size_scale: float = 0.90,
        scale_mode: LobeScaleModeName = "dbi",
        dynamic_range_db: float = 35.0,
        show_contours: bool = True,
        contour_step_db: float = 3.0,
        visible: bool = True,
        clear_color: tuple[float, float, float, float] | None = None,
    ) -> None: ...
    def set_pattern(
        self,
        far_field: FarFieldResult | None,
        n_theta: int,
        n_phi: int,
        freq_idx: int = 0,
        title: str | None = None,
        origin: tuple[float, float, float] | None = None,
    ) -> None: ...
    @property
    def colorbar_range(self) -> tuple[float, float, float] | None: ...
    camera: Camera3D
    visible: bool
    opacity: float
    size_scale: float
    scale_mode: LobeScaleModeName
    dynamic_range_db: float
    show_contours: bool
    contour_step_db: float
    clear_color: tuple[float, float, float, float] | None


class OverlayRenderer:
    def __init__(
        self,
        camera: Camera3D | None = None,
        visible: bool = True,
        opacity: float = 1.0,
        labels: bool = True,
        probes: bool = True,
        ntff_boxes: bool = True,
        sources: bool = True,
        pec_sheets: bool = True,
        lumped_elements: bool = True,
        pml_bounds: bool = True,
        axes: bool = True,
        clear_color: tuple[float, float, float, float] | None = None,
    ) -> None: ...
    def sync_from_simulation(self, sim: Simulation) -> None: ...
    camera: Camera3D
    visible: bool
    opacity: float
    lobe_colorbar: tuple[float, float, float] | None
    labels: bool
    probes: bool
    ntff_boxes: bool
    sources: bool
    pec_sheets: bool
    lumped_elements: bool
    pml_bounds: bool
    axes: bool
    clear_color: tuple[float, float, float, float] | None


RenderableShader: TypeAlias = (
    VolumeRenderer | SliceRenderer | LobeRenderer | OverlayRenderer
)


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
    def clear(
        self,
        stream: GpuStream,
        color: tuple[float, float, float, float] = (0.02, 0.03, 0.06, 1.0),
    ) -> None: ...
    def read_to_cpu(self, stream: GpuStream) -> ImageReadback: ...


class DockState(TypedDict):
    """One dock of a `Window`: whether it is open, the tab it shows, and the tabs it offers."""

    open: bool
    active: TabName | None
    tabs: list[TabName]


class Window:
    def __init__(
        self,
        sim: Simulation,
        title: str = "Python Simulation",
        window_size: tuple[float, float] = (1280.0, 800.0),
        suggested_z_slice: int | None = None,
        geometry: Geometry | None = None,
    ) -> None: ...
    @property
    def is_open(self) -> bool: ...
    def set_geometry(
        self, scene: ContinuousScene, discrete: DiscreteScene, report: MeshReport
    ) -> None: ...
    def clear_geometry(self) -> None: ...
    @property
    def has_geometry(self) -> bool: ...
    def set_layers(
        self,
        geometry: bool | None = None,
        mesh: bool | None = None,
        gizmos: bool | None = None,
    ) -> None: ...
    @property
    def layers(self) -> dict[str, bool]: ...
    def set_inspector(
        self,
        visible: bool | None = None,
        dielectrics: bool | None = None,
        conductors: bool | None = None,
        feature_gizmos: bool | None = None,
        lowered_items: bool | None = None,
        labels: bool | None = None,
        rulers: bool | None = None,
        domain: bool | None = None,
    ) -> None: ...
    def show_docks(
        self,
        left: bool | None = None,
        right: bool | None = None,
        bottom: bool | None = None,
    ) -> None: ...
    def focus_tab(self, tab: TabName) -> None: ...
    @property
    def view(self) -> Literal["remote", "workbench", "profiler"]: ...
    def set_view(self, view: Literal["remote", "workbench", "profiler"]) -> None: ...
    def set_view_title(self, title: str) -> None: ...
    @property
    def docks(self) -> dict[DockName, DockState]: ...
    def set_title(self, title: str) -> None: ...
    def set_step(self, step: int) -> None: ...
    def sync(self, sim: Simulation) -> None: ...
    def set_simulation(
        self,
        sim: Simulation,
        title: str | None = None,
        suggested_z_slice: int | None = None,
        geometry: Geometry | None = None,
    ) -> None: ...
    def set_overlays(
        self,
        probes: bool | None = None,
        sources: bool | None = None,
        pec_sheets: bool | None = None,
        lumped_elements: bool | None = None,
        pml_bounds: bool | None = None,
        labels: bool | None = None,
        ntff_boxes: bool | None = None,
        axes: bool | None = None,
    ) -> None: ...
    def set_report(
        self,
        summary: str = "",
        info: Sequence[tuple[str, str]] | None = None,
        metrics: Sequence[tuple[str, str, str, str, bool | None]] | None = None,
        plots: Sequence[Any] | None = None,
        tables: Sequence[tuple[str, Sequence[str], Sequence[Sequence[str]]]] | None = None,
        descriptions: Sequence[tuple[str, str]] | None = None,
    ) -> None: ...
    def set_summary(self, summary: str) -> None: ...
    def add_description(self, title: str, body: str) -> None: ...
    def add_info(self, label: str, value: str) -> None: ...
    def add_metric(
        self,
        name: str,
        measured: str,
        expected: str,
        error: str = "",
        passed: bool | None = None,
    ) -> None: ...
    def add_table(
        self,
        title: str,
        columns: Sequence[str],
        rows: Sequence[Sequence[str]],
    ) -> None: ...
    def add_plot(
        self,
        title: str,
        x_label: str,
        y_label: str,
        series: Sequence[Any],
    ) -> None: ...
    def set_polar_plots(
        self,
        polar_plots: Sequence[Any],
        floor_db: float = -30.0,
    ) -> None: ...
    def set_radiation_pattern(
        self,
        far_field: FarFieldResult | None,
        n_theta: int,
        n_phi: int,
        freq_idx: int = 0,
        title: str | None = None,
        origin: tuple[float, float, float] | None = None,
    ) -> None: ...
    def clear_report(self) -> None: ...
    def set_camera_view(self, view: CameraViewName) -> None: ...
    def set_camera_3d(self, camera: Camera3D) -> None: ...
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


def render(
    source: Simulation | FieldData,
    renderer: RenderableShader,
    target: RenderTarget,
    stream: GpuStream | None = None,
) -> None: ...


def inspect(
    sim: Simulation,
    title: str = "Python Simulation",
    read_only: bool = False,
    steps_per_frame: int = 16,
    window_size: tuple[float, float] = (1280.0, 800.0),
    geometry: Geometry | None = None,
) -> None: ...


def run_visualiser(
    sim: Simulation,
    on_step: Callable[[Simulation, int], None],
    title: str = "Python Simulation",
    steps_per_frame: int = 16,
    window_size: tuple[float, float] = (1280.0, 800.0),
    geometry: Geometry | None = None,
) -> None: ...
