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
TabName: TypeAlias = Literal[
    "overview", "plots", "tables", "search", "mesh", "layers", "setup", "geometry"
]
LobeScaleModeName: TypeAlias = Literal["dbi", "linear"]
QuantityName: TypeAlias = Literal[
    "voltage", "face_current", "edge_current", "epsilon_r", "sigma_k", "mu_r"
]
Geometry: TypeAlias = tuple[ContinuousScene, DiscreteScene, MeshReport]
"""A declared scene with the `(DiscreteScene, MeshReport)` that `Mesher.mesh` made of it."""


class ImageReadback:
    """Non-blocking GPU-to-CPU handle for an offscreen RGBA8 frame (`(height, width, 4)` `uint8`).

    Directly awaitable in `asyncio` (`await target.read_to_cpu(stream)`) and deadlock-free (waiting
    or awaiting automatically flushes the originating `GpuStream` if still encoded).
    """

    @property
    def is_consumed(self) -> bool: ...
    def try_take(self) -> NDArray[np.uint8] | None:
        """The image if it has arrived, or `None`. It can be taken once."""
    def on_ready(self, callback: Callable[[], None]) -> None:
        """Calls `callback` once from a notifier thread when the image has arrived."""
    def wait(self) -> NDArray[np.uint8]:
        """Blocks until the image arrives."""
    def __await__(self) -> Generator[Any, None, NDArray[np.uint8]]: ...


class Camera3D:
    """Shared 3D orbit camera passed by reference to `VolumeRenderer`, `SliceRenderer`,
    `LobeRenderer`, and `OverlayRenderer`.

    Mutating a `Camera3D` instance (e.g. `cam.yaw += 0.02`) automatically updates every renderer
    holding a reference to it; call `cam.copy()` to create an independent camera.
    """

    def __init__(
        self,
        target: tuple[float, float, float] = (0.0, 0.0, 0.0),
        yaw: float = 0.7,
        pitch: float = 0.45,
        distance: float = 50.0,
        fov_deg: float = 45.0,
    ) -> None:
        """Looks at `target`, in cells, from `distance` cells away. Angles are in radians."""
    @staticmethod
    def fit_to_grid(grid_size: tuple[int, int, int]) -> Camera3D:
        """A camera that frames the whole grid."""
    @staticmethod
    def fit_slice(
        grid_size: tuple[int, int, int],
        slice_axis: Axis = "z",
        slice_index: int = 0,
        aspect: float = 1.0,
        fov_deg: float = 45.0,
    ) -> Camera3D:
        """A camera that looks straight at a slice and frames it."""
    def fit_in_place(self, grid_size: tuple[int, int, int]) -> None:
        """Moves this camera to frame the whole grid."""
    def look_at(
        self, position: tuple[float, float, float], target: tuple[float, float, float]
    ) -> None:
        """Moves the camera to `position`, pointed at `target`."""
    def copy(self) -> Camera3D: ...
    target: tuple[float, float, float]
    yaw: float
    pitch: float
    distance: float
    fov_deg: float


class VolumeRenderer:
    """Composable 3D ray-marched field volume renderer (`em_lab.ui.render(sim, renderer,
    target)`)."""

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
    """Composable 3D / head-on 2D axis-aligned field slice renderer (`em_lab.ui.render(sim,
    renderer, target)`).

    Copies only the single active 2D slice plane along X, Y, or Z. Use `xray_transparency=True` to
    composite over a 3D volume, or `xray_transparency=False` with `Camera3D.fit_slice(...)` for a
    flat head-on 2D slice view.
    """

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
    """Composable hardware-depth-buffered 3D radiation lobe renderer (`em_lab.ui.render(sim,
    renderer, target)`)."""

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
    ) -> None:
        """Shows a full-sphere far field of `n_theta` by `n_phi` angles, such as one from
        `Simulation.eval_ntff_sphere`. `None` clears it."""
    @property
    def colorbar_range(self) -> tuple[float, float, float] | None:
        """Range and contour step of the colours, for `OverlayRenderer.lobe_colorbar`."""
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
    """Composable headless `egui` overlay renderer (PECs, lumped RLC, sources, probes, CPML,
    labels, and optional dBi colorbar legend)."""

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
    def sync_from_simulation(self, sim: Simulation) -> None:
        """Takes the sources, probes and conductors to draw from `sim`."""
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
    """Reusable GPU 2D RGBA8 render target that composes with `em_lab.ui.render(sim, renderer,
    target)`, explicit `target.clear(stream, color)`, and stream-ordered CPU readback via
    `target.read_to_cpu(stream)`."""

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
    ) -> None:
        """Enqueues a stream-ordered clear of this render target to `color` (`(r, g, b, a)` in
        `0..1`)."""
    def read_to_cpu(self, stream: GpuStream) -> ImageReadback:
        """Enqueues a stream-ordered GPU-to-CPU RGBA8 readback onto `stream`, returning an
        awaitable `ImageReadback` (`await target.read_to_cpu(stream)` or `.wait()`)."""


class DockState(TypedDict):
    """One dock of a `Window`: whether it is open, the tab it shows, and the tabs it offers."""

    open: bool
    active: TabName | None
    tabs: list[TabName]


class Window:
    """Non-blocking native workbench window bound zero-copy to a live `Simulation`: the layered 3D
    scene with docks of tabs around it. Setup (grid, timing, probes and sources) on the right, the
    Geometry and Layers tabs on the left, and Metrics and Plots once `set_report` /
    `set_polar_plots` give them something to show.

    Unlike `em_lab.ui.inspect` / `em_lab.ui.run_visualiser`, `Window` never takes ownership of the
    simulation or blocks the Python main loop — call `win.poll()` (or `await
    pump_window_until_closed(win)`) alongside your own stepping loop, `asyncio`, or
    `FieldStreamer`.
    """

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
    ) -> None:
        """Shows the declared scene and the mesh the displayed simulation was baked from: the 3D
        scene's Geometry and Mesh layers and the Geometry tab (the inspector). Pass the scene given
        to `Mesher.mesh` and the `(DiscreteScene, MeshReport)` it returned. Raises `ValueError`
        when the mesh is not the simulation's grid."""
    def clear_geometry(self) -> None:
        """Removes the scene geometry, emptying the Geometry and Mesh layers and the Geometry
        tab."""
    @property
    def has_geometry(self) -> bool:
        """Whether a scene geometry is attached."""
    def set_layers(
        self,
        geometry: bool | None = None,
        mesh: bool | None = None,
        gizmos: bool | None = None,
    ) -> None:
        """Shows or hides the 3D scene's Geometry (declared shapes), Mesh (Yee grid lines) and
        Gizmos (inspector feature boxes, labels, rulers) layers. `None` leaves a layer as it is."""
    @property
    def layers(self) -> dict[str, bool]:
        """`{"geometry": bool, "mesh": bool, "gizmos": bool}`: which geometry layers are shown."""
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
    ) -> None:
        """Opens the left dock on the Geometry tab (the inspector), or closes the left dock, and
        picks what the inspector draws. `None` leaves a setting as it is. The tab is offered while
        a geometry is attached."""
    def show_docks(
        self,
        left: bool | None = None,
        right: bool | None = None,
        bottom: bool | None = None,
    ) -> None:
        """Opens or closes the docks around the 3D scene. `None` leaves a dock as it is."""
    def focus_tab(self, tab: TabName) -> None:
        """Opens the view and dock holding `tab` and selects it: `"overview"`, `"plots"`,
        `"tables"` (in Remote View), or `"search"`, `"mesh"`, `"layers"` (in Workbench;
        `"setup"` and `"geometry"` are accepted as aliases)."""
    @property
    def view(self) -> Literal["remote", "workbench", "profiler"]:
        """The active page tab: `"remote"`, `"workbench"`, or `"profiler"`."""
    def set_view(self, view: Literal["remote", "workbench", "profiler"]) -> None:
        """Switches the active page tab: `"remote"` (Remote View), `"workbench"`, or
        `"profiler"`."""
    def set_view_title(self, title: str) -> None:
        """Sets the label of the page-specific tab (defaults to `"Remote View"`)."""
    @property
    def docks(self) -> dict[DockName, DockState]:
        """`{"left" | "right" | "bottom" | "center": {"open": bool, "active": str | None, "tabs":
        list[str]}}`: each dock's state in the active view, the tab it shows, and the tabs it
        offers."""
    def set_title(self, title: str) -> None: ...
    def set_step(self, step: int) -> None:
        """Sets the step number that the window shows."""
    def sync(self, sim: Simulation) -> None:
        """Takes the step number and the sources and probes to draw from `sim`."""
    def set_simulation(
        self,
        sim: Simulation,
        title: str | None = None,
        suggested_z_slice: int | None = None,
        geometry: Geometry | None = None,
    ) -> None:
        """Displays `sim` instead. The previous simulation's geometry is removed; pass this one's
        as `geometry=(scene, discrete, report)` to show it."""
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
    ) -> None:
        """Shows or hides parts of the 3D scene. `None` leaves one as it is."""
    def set_report(
        self,
        summary: str = "",
        info: Sequence[tuple[str, str]] | None = None,
        metrics: Sequence[tuple[str, str, str, str, bool | None]] | None = None,
        plots: Sequence[Any] | None = None,
        tables: Sequence[tuple[str, Sequence[str], Sequence[Sequence[str]]]] | None = None,
        descriptions: Sequence[tuple[str, str]] | None = None,
    ) -> None:
        """Sets the report shown in Remote View: `summary`, `descriptions` `(title, body)`, `info`
        rows `(label, value)`, `metrics` rows `(name, measured, expected, error, passed)`
        (`passed=None` for pending), `tables` `(title, columns, rows)`, and `plots` `(title,
        x_label, y_label, series)` with series `(name, xs, ys[, dashed])`. Replaces the previous
        report."""
    def set_summary(self, summary: str) -> None:
        """Sets the summary text in Remote View without clearing other report sections."""
    def add_description(self, title: str, body: str) -> None:
        """Appends a titled description card to Remote View's Overview dock."""
    def add_info(self, label: str, value: str) -> None:
        """Appends a key/value info row to Remote View's Overview dock."""
    def add_metric(
        self,
        name: str,
        measured: str,
        expected: str,
        error: str = "",
        passed: bool | None = None,
    ) -> None:
        """Appends a pass/fail metric check to Remote View's Overview dock."""
    def add_table(
        self,
        title: str,
        columns: Sequence[str],
        rows: Sequence[Sequence[str]],
    ) -> None:
        """Appends a structured table to Remote View's Tables tab."""
    def add_plot(
        self,
        title: str,
        x_label: str,
        y_label: str,
        series: Sequence[Any],
    ) -> None:
        """Appends a cartesian plot to Remote View's Plots tab."""
    def set_polar_plots(
        self,
        polar_plots: Sequence[Any],
        floor_db: float = -30.0,
    ) -> None:
        """Sets the polar radiation-pattern plots, shown in the Plots tab after the report's plots.

        Each entry in `polar_plots` is a tuple `(title, series_list)` where each series is `(name,
        angles_deg, values_dbi[, dashed])`.
        """
    def set_radiation_pattern(
        self,
        far_field: FarFieldResult | None,
        n_theta: int,
        n_phi: int,
        freq_idx: int = 0,
        title: str | None = None,
        origin: tuple[float, float, float] | None = None,
    ) -> None:
        """Sets the 3D radiation lobe, drawn by the 3D scene's Lobe layer, from a full-sphere
        `FarFieldResult` returned by `sim.eval_ntff_sphere(...)`. `None` clears it."""
    def clear_report(self) -> None:
        """Removes the report, the polar plots and the radiation lobe, hiding Metrics and Plots."""
    def set_camera_view(self, view: CameraViewName) -> None:
        """Turns the 3D camera to the isometric view (`"iso"`) or straight down an axis (`"x"`,
        `"y"`, `"z"`), keeping its target and distance."""
    def set_camera_3d(self, camera: Camera3D) -> None: ...
    def poll(
        self,
        sim: Simulation | None = None,
        timeout_ms: float = 0.0,
        redraw: bool = True,
    ) -> bool:
        """Handles the window's input and redraws it. Call it regularly, and stop when it returns
        `False`: the window was closed. `timeout_ms` is how long it may wait for input."""
    def wait_until_closed(self) -> None:
        """Blocks until the window is closed."""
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
) -> None:
    """Renders the live GPU fields of `source` into `target` (100% GPU, no CPU readback). `source`
    is a `Simulation`, rendered on its own stream unless `stream` is given, or a `FieldData`, which
    needs `stream`. Chain `target.read_to_cpu(stream)` to copy the image back to CPU."""


def inspect(
    sim: Simulation,
    title: str = "Python Simulation",
    read_only: bool = False,
    steps_per_frame: int = 16,
    window_size: tuple[float, float] = (1280.0, 800.0),
    geometry: Geometry | None = None,
) -> None:
    """Opens the workbench on `sim` zero-copy and blocks until it is closed. Start, Step and Reset
    step it with its sources held constant, or are disabled when `read_only`. `geometry=(scene,
    discrete, report)` fills the Geometry tab and the 3D scene's geometry layers, as for
    `Window`."""


def run_visualiser(
    sim: Simulation,
    on_step: Callable[[Simulation, int], None],
    title: str = "Python Simulation",
    steps_per_frame: int = 16,
    window_size: tuple[float, float] = (1280.0, 800.0),
    geometry: Geometry | None = None,
) -> None:
    """Opens the workbench on `sim` and blocks until it is closed, calling `on_step(sim, steps)`
    whenever Start or Step advances it; an exception pauses playback and is shown in the toolbar.
    `geometry` as for `inspect`."""
