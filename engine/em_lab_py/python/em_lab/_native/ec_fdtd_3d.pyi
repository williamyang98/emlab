"""Type stubs for the compiled `em_lab._native.ec_fdtd_3d`."""

from __future__ import annotations

from collections.abc import Callable, Generator, Sequence
from typing import Any, Literal, TypeAlias, overload

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .gpu import GpuContext, GpuEvent, GpuStream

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
OverflowPolicyName: TypeAlias = Literal["drop_oldest", "drop_newest", "block"]
PmlSpec: TypeAlias = int | tuple[int, int, int] | None
ScalarSamples: TypeAlias = tuple[NDArray[np.float64], NDArray[np.float32]]
Vec3: TypeAlias = tuple[float, float, float]
Box3: TypeAlias = tuple[Vec3, Vec3]
"""A box `((x0, y0, z0), (x1, y1, z1))` in metres."""
Region: TypeAlias = Shape | Box3
"""A box in metres, or a `Shape` (its bounding box)."""
ProbeQuantity: TypeAlias = Literal["voltage", "v", "current", "i", "electric", "e", "magnetic", "h"]
SceneIdKind: TypeAlias = Literal[
    "shape", "port", "load", "source", "probe", "far_field", "line_port"
]
VectorSamples: TypeAlias = tuple[NDArray[np.float64], NDArray[np.float32]]

AIR_EPSILON_R: float
FR4_EPSILON_R: float
VACUUM_MU_R: float
COPPER_SIGMA: float
DEFAULT_COURANT_NUMBER: float
DEFAULT_PROBE_BATCH_SIZE: int
DEFAULT_PROBE_RING_SLOTS: int


class FieldData:
    """Cheap, cloneable, zero-copy handle to a baked simulation's live GPU buffers and grid
    metadata.

    Pass it with `stream=sim.stream()` to `em_lab.ui.render(...)` or `FieldStreamer` (or pass `sim`
    directly as a convenience).
    """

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
    def field_shape(self, field: FieldTargetName) -> tuple[int, int, int]:
        """Size `(x, y, z)` of one field's array. The staggered fields are a cell longer on some
        axes."""
    def grid_lines(self) -> tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.float32]]:
        """Grid line coordinates `(x, y, z)` in metres."""


class DiscreteScene:
    """Pure-CPU geometry, grid spacing, CPML, material, PEC sheet, and lumped-element
    specification.

    Holds no GPU resources and can be constructed, edited, and copied without a GPU. Its material
    properties (`epsilon_r`, `sigma_k`, `mu_r`, `loss_tangent`) are live `(nz, ny, nx)` `float32`
    NumPy arrays that can be mutated in-place directly (`setup.epsilon_r[z0:z1, :, :] = 4.4`). Call
    `setup.bake_simulation(stream=...)` to allocate GPU buffers and obtain a live `Simulation`.
    """

    def __init__(
        self,
        size: tuple[int, int, int],
        cell_spacing: tuple[float, float, float] = (1.0, 1.0, 1.0),
        pml: PmlSpec = None,
        dt: float | None = None,
        courant_number: float | None = None,
    ) -> None:
        """An air-filled grid of `size` cells `(nx, ny, nz)`. `cell_spacing` is the cell's size in
        metres. `pml` is the number of absorbing cells on every face, or per axis. `dt` follows
        from `courant_number` unless given."""
    @property
    def size(self) -> tuple[int, int, int]: ...
    @property
    def dt(self) -> float:
        """Timestep in seconds."""
    @dt.setter
    def dt(self, value: float) -> None: ...
    @property
    def courant_number(self) -> float:
        """Fraction of the largest stable timestep to use, in `(0, 1]`."""
    @courant_number.setter
    def courant_number(self, value: float) -> None: ...
    @property
    def pml_enabled(self) -> bool: ...
    @property
    def num_pec_sheets(self) -> int: ...
    @property
    def num_lumped_elements(self) -> int: ...
    def calculate_minimum_timestep(self, courant_number: float | None = None) -> float:
        """The timestep in seconds that a Courant number gives on this grid with its lumped inductors."""
    @property
    def epsilon_r(self) -> NDArray[np.float32]:
        """Relative permittivity per cell, shape `(nz, ny, nx)`. The array is live: writing into it
        edits the scene."""
    @epsilon_r.setter
    def epsilon_r(self, arr: ArrayLike) -> None: ...
    @property
    def sigma_k(self) -> NDArray[np.float32]:
        """Conductivity per cell in S/m, shape `(nz, ny, nx)`. The array is live, as for
        `epsilon_r`."""
    @sigma_k.setter
    def sigma_k(self, arr: ArrayLike) -> None: ...
    @property
    def mu_r(self) -> NDArray[np.float32]:
        """Relative permeability per cell, shape `(nz, ny, nx)`. The array is live, as for
        `epsilon_r`."""
    @mu_r.setter
    def mu_r(self, arr: ArrayLike) -> None: ...
    @property
    def loss_tangent(self) -> NDArray[np.float32]:
        """Loss tangent of the dielectric per cell at 10 GHz, shape `(nz, ny, nx)`. The array is live, as
        for `epsilon_r`. A scene in which it isn't 0 everywhere needs 37 bytes more for each cell on
        the GPU, which is up to two thirds more."""
    @loss_tangent.setter
    def loss_tangent(self, arr: ArrayLike) -> None: ...
    def fill_material_box(
        self,
        offset: tuple[int, int, int],
        size: tuple[int, int, int],
        epsilon_r: float | None = None,
        sigma_k: float | None = None,
        mu_r: float | None = None,
        loss_tangent: float | None = None,
    ) -> None:
        """Sets the given properties in the cells from `offset` to `offset + size`, `(x, y, z)`."""
    def set_grid_spacing(self, dx: ArrayLike, dy: ArrayLike, dz: ArrayLike) -> None:
        """Sets the cell widths in metres along each axis (`nx`, `ny` and `nz` values) and
        recomputes `dt`."""
    def get_grid_lines(
        self,
    ) -> tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.float32]]:
        """Grid line coordinates `(x, y, z)` in metres, one more than cells on each axis."""
    def set_pml(self, pml: PmlSpec) -> None:
        """Cells of absorbing boundary on every face, per axis, or `None` for a reflecting
        boundary."""
    def add_pec_sheet(
        self,
        normal: Axis,
        plane_index: int,
        u_range: tuple[int, int],
        v_range: tuple[int, int],
    ) -> int:
        """A perfectly conducting sheet on grid line `plane_index` across `normal`. `u_range` and
        `v_range` are grid lines along the other two axes, in x, y, z order. Returns its index."""
    def clear_pec_sheets(self) -> None:
        """Removes all sheets. Solid copper that cut cells is made of steps after it."""
    def add_lumped_resistor(
        self,
        offset: tuple[int, int, int],
        size: tuple[int, int, int] = (1, 1, 1),
        direction: Axis = "z",
        r_ohms: float = 50.0,
    ) -> int:
        """A resistor over a block of cell edges along `direction`. `r_ohms` is the total for the
        block. Returns its index."""
    def add_lumped_capacitor(
        self,
        offset: tuple[int, int, int],
        size: tuple[int, int, int] = (1, 1, 1),
        direction: Axis = "z",
        c_farads: float = 1e-12,
    ) -> int:
        """A capacitor over a block of cell edges along `direction`. Returns its index."""
    def add_lumped_inductor(
        self,
        offset: tuple[int, int, int],
        size: tuple[int, int, int] = (1, 1, 1),
        direction: Axis = "z",
        l_henries: float = 1e-9,
    ) -> int:
        """An inductor over a block of cell edges along `direction`. Returns its index."""
    def add_lumped_rlc(
        self,
        offset: tuple[int, int, int],
        size: tuple[int, int, int] = (1, 1, 1),
        direction: Axis = "z",
        r_ohms: float | None = None,
        c_farads: float | None = None,
        l_henries: float | None = None,
    ) -> int:
        """The given R, C and L in parallel over a block of cell edges along `direction`. Returns
        its index."""
    def add_lumped_pec(
        self,
        offset: tuple[int, int, int],
        size: tuple[int, int, int] = (1, 1, 1),
        direction: Axis = "z",
    ) -> int:
        """Shorts a block of cell edges along `direction`. Returns its index."""
    def clear_lumped_elements(self) -> None: ...
    @property
    def grid_spacing(
        self,
    ) -> tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.float32]]:
        """Cell widths `(dx, dy, dz)` in metres."""
    @property
    def num_sources(self) -> int:
        """Sources declared by a meshed `ContinuousScene`, baked with the scene."""
    @property
    def num_probes(self) -> int:
        """Probes declared by a meshed `ContinuousScene`, baked with the scene."""
    @property
    def num_ports(self) -> int:
        """Lumped ports declared by a meshed `ContinuousScene`, baked with the scene."""
    @property
    def num_far_fields(self) -> int:
        """Far-field boxes declared by a meshed `ContinuousScene`, baked with the scene."""
    @property
    def num_line_ports(self) -> int:
        """Transmission-line ports declared by a meshed `ContinuousScene`, baked with the scene."""
    def set_far_field_decay(self, decay: float) -> None:
        """Give every declared far-field box a leaky DFT that decays by `decay` per timestep, in
        `(0, 1]`."""
    def copy(self) -> DiscreteScene: ...
    def bake_simulation(
        self,
        stream: GpuStream | None = None,
        context: GpuContext | None = None,
    ) -> Simulation:
        """Allocates GPU buffers, bakes equivalent-circuit coefficients onto `stream`, and returns
        a live `Simulation` bound to `stream`.

        If neither `stream` nor `context` is provided, creates a fresh `GpuContext` and stream.
        """


class SceneId:
    """Stable id of one `ContinuousScene` declaration."""

    @property
    def kind(self) -> SceneIdKind:
        """`'shape'`, `'port'`, `'load'`, `'source'`, `'probe'`, `'far_field'` or `'line_port'`."""
    @property
    def index(self) -> int:
        """Declaration order within its kind."""
    def __eq__(self, other: object) -> bool: ...
    def __hash__(self) -> int: ...


class Material:
    """A named dielectric (`epsilon_r`, `sigma_k` in S/m, `mu_r`, `loss_tangent`) or PEC."""

    @staticmethod
    def air() -> Material: ...
    @staticmethod
    def pec() -> Material:
        """A perfect electric conductor."""
    @staticmethod
    def fr4() -> Material:
        """FR-4, lossless: `epsilon_r` 4.4."""
    @staticmethod
    def copper() -> Material:
        """Copper, with its conductivity of 5.8e7 S/m. `pec` is cheaper and usually just as
        good."""
    @staticmethod
    def rogers_ro4350b() -> Material:
        """Rogers RO4350B, lossless: `epsilon_r` 3.48."""
    @staticmethod
    def dielectric(
        name: str,
        epsilon_r: float,
        sigma_k: float = 0.0,
        mu_r: float = 1.0,
        color: tuple[float, float, float, float] = (0.5, 0.5, 0.5, 0.45),
        loss_tangent: float = 0.0,
    ) -> Material:
        """A material of your own. `color` is its RGBA in the viewer. `epsilon_r` and `loss_tangent` are
        those at 10 GHz. Unlike `sigma_k`, a loss tangent stays about the same from 1 to 40 GHz and
        doesn't conduct at low frequencies, as in FR-4."""
    @property
    def name(self) -> str: ...
    @property
    def is_pec(self) -> bool: ...
    @property
    def epsilon_r(self) -> float | None:
        """`None` for PEC."""
    @property
    def sigma_k(self) -> float | None:
        """`None` for PEC."""
    @property
    def mu_r(self) -> float | None:
        """`None` for PEC."""
    @property
    def loss_tangent(self) -> float | None:
        """`None` for PEC."""
    @property
    def refractive_index(self) -> float:
        """`sqrt(epsilon_r * mu_r)`."""


class Shape:
    """A solid or a zero-thickness sheet in metres."""

    @staticmethod
    def cuboid(min: Vec3, max: Vec3) -> Shape:
        """A box between two corners."""
    @staticmethod
    def sheet_xy(z: float, x_range: tuple[float, float], y_range: tuple[float, float]) -> Shape:
        """A zero-thickness rectangle at height `z`."""
    @staticmethod
    def sheet_xz(y: float, x_range: tuple[float, float], z_range: tuple[float, float]) -> Shape:
        """A zero-thickness rectangle at `y`."""
    @staticmethod
    def sheet_yz(x: float, y_range: tuple[float, float], z_range: tuple[float, float]) -> Shape:
        """A zero-thickness rectangle at `x`."""
    @staticmethod
    def cylinder(axis: Axis, center: Vec3, radius: float, height: float) -> Shape:
        """A cylinder along `axis`, centred on `center`."""
    @staticmethod
    def sphere(center: Vec3, radius: float) -> Shape: ...
    @staticmethod
    def frustum(
        axis: Axis, center: Vec3, r_bottom: float, r_top: float, height: float
    ) -> Shape:
        """A cone cut off at both ends along `axis`, centred on `center`."""
    def transformed(
        self, translation: Vec3, rotation: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    ) -> Shape:
        """Rotate by the unit quaternion `(w, x, y, z)`, then translate."""
    @property
    def is_sheet(self) -> bool:
        """Whether the shape has zero thickness."""
    @property
    def aabb(self) -> Box3:
        """Bounding box `((x0, y0, z0), (x1, y1, z1))` in metres."""
    @property
    def measure(self) -> float:
        """Volume (m³), or area (m²) for a sheet."""


class ContinuousScene:
    """Shapes and materials in metres in painter's order, plus ports, loads, sources, probes,
    far-field boxes and line ports. Mesh it with `Mesher(f_max_hz).mesh(scene)`."""

    def __init__(self) -> None: ...
    def add(self, material: Material, shape: Shape) -> SceneId:
        """Paints `shape` with `material` over everything declared before it."""
    def remove(self, shape: Shape) -> SceneId:
        """Carves `shape` back to air."""
    def remove_from(self, material: Material, shape: Shape) -> SceneId:
        """Carves `shape` back to air only where the current material is `material`."""
    def add_port(
        self, region: Region, direction: Axis, impedance_ohms: float, driven: bool = True
    ) -> SceneId:
        """A lumped port of `impedance_ohms` across `region` along `direction`: a matched resistor
        with voltage and current probes, plus a source when `driven`. Look it up after baking with
        `Simulation.port(id)`."""
    def add_resistor(self, region: Region, direction: Axis, ohms: float) -> SceneId:
        """A resistor of `ohms` across `region` along `direction`. A box spreads it over a block of
        parallel edges, a zero-thickness box over a sheet of them, a zero-width box over a line;
        the value is the total."""
    def add_capacitor(self, region: Region, direction: Axis, farads: float) -> SceneId:
        """A capacitor of `farads` across `region` along `direction`."""
    def add_inductor(self, region: Region, direction: Axis, henries: float) -> SceneId:
        """An inductor of `henries` across `region` along `direction`."""
    def add_short(self, region: Region, direction: Axis) -> SceneId:
        """A short circuit (PEC edges) across `region` along `direction`."""
    def add_source(self, region: Region, direction: Axis) -> SceneId:
        """An ideal source across `region` along `direction`. After baking, drive it with
        `sim.update_source(sim.source(id), value)`."""
    def add_probe(
        self,
        region: Region,
        quantity: ProbeQuantity,
        axis: Axis,
        reduction: ReductionName = "mean",
    ) -> SceneId:
        """A probe over `region` recording `quantity` along `axis`:

        - `'voltage'`: the line integral of E across the region along `axis` (volts).
        - `'current'`: the current through the region along `axis` (amps).
        - `'electric'` / `'magnetic'`: the field component (V/m, A/m), reduced over the region with
          `reduction` (`'mean'`, `'sum'`, `'max_abs'`, ...).
        """
    def add_line_port(
        self,
        axis: Axis,
        at: float,
        signal: SceneId,
        reference: SceneId,
        margin_across: float = 0.0,
        margin_above: float = 0.0,
    ) -> SceneId:
        """A transmission-line measurement plane across `axis = at` between the `signal` and
        `reference` conductor shapes. The voltage loop spans the gap below the signal; the current
        loop wraps the signal with `margin_across` beside it and `margin_above` over it."""
    def add_far_field(self, region: Region | int, freqs_hz: Sequence[float]) -> SceneId:
        """A box in metres, or an `int` to inset the box that many cells inside the PML. The mesher
        sets how often it is sampled from its highest frequency, so drive nothing above that.
        Call `sample_probe` after every step, and it skips the ones in between."""
    def label(self, id: SceneId, label: str) -> None:
        """Names a declaration for reports and debugging."""
    def label_of(self, id: SceneId) -> str | None:
        """The label given to a declaration, if any."""
    def describe(self, id: SceneId) -> str:
        """`"shape #3 'trace'"`-style description of a declaration."""
    def bounds(self) -> Box3:
        """Bounding box of every shape, `((x0, y0, z0), (x1, y1, z1))` in metres."""
    def bounds_of(self, id: SceneId) -> Box3 | None:
        """Bounding box of one declaration, or `None` if the scene has no such id."""
    def validate(self) -> None:
        """Raises `ValueError` if a shape, material or feature is invalid."""
    @property
    def num_shapes(self) -> int:
        """Number of `add` and `remove` operations."""
    def shape_ids(self) -> list[SceneId]:
        """Ids of every shape operation, in painter's order."""
    def feature_ids(self) -> list[SceneId]:
        """Ids of every feature (port, load, source, probe, far field, line port)."""
    def __contains__(self, id: SceneId) -> bool: ...
    def copy(self) -> ContinuousScene: ...


class Mesher:
    """Graded grid generator. Builder methods return a new `Mesher`, so they chain."""

    def __init__(self, f_max_hz: float) -> None:
        """A mesher for signals up to `f_max_hz`: 15 cells per wavelength, neighbouring cells
        within a ratio of 1.3, and no padding, PML or thirds rule."""
    @staticmethod
    def rf_band(f_min_hz: float, f_max_hz: float) -> Mesher:
        """`Mesher(f_max_hz)` for antennas and open boards: adds 8 PML cells a quarter wavelength
        (at `f_min_hz`) away, and the thirds rule."""
    def max_frequency(self, hz: float) -> Mesher:
        """The highest frequency to resolve, which sets the shortest wavelength."""
    def min_frequency(self, hz: float) -> Mesher:
        """The lowest frequency of interest, which sets the quarter-wave clearance to the PML."""
    def cells_per_wavelength(self, n: float) -> Mesher:
        """Cells per shortest wavelength in each material: at least 10, better 15."""
    def resolution(self, metres: float) -> Mesher:
        """Cells `metres` wide in the scene's densest material."""
    def max_ratio(self, ratio: float) -> Mesher:
        """Largest ratio between the widths of neighbouring cells, at least 1 and best below 2."""
    def max_cell(self, metres: float) -> Mesher:
        """No cell wider than this."""
    def min_cell(self, metres: float) -> Mesher:
        """No cell narrower than this, which keeps the timestep from shrinking."""
    def padding(self, metres: float) -> Mesher:
        """The same air padding (metres) on every face."""
    def padding_axis(self, axis: Axis, neg: float, pos: float) -> Mesher:
        """Air padding below (`neg`) and above (`pos`) the scene along `axis`."""
    def quarter_wave_padding(self, on: bool) -> Mesher:
        """Whether faces with PML get at least a quarter wavelength (at the lowest frequency) of
        padding."""
    def quarter_wave_padding_axis(self, axis: Axis, neg: bool, pos: bool) -> Mesher:
        """Quarter-wave padding below (`neg`) and above (`pos`) the scene along `axis`."""
    def pml_through_axis(self, axis: Axis, neg: bool, pos: bool) -> Mesher:
        """Marks the faces of `axis` a structure runs into the PML through on purpose: they get no
        quarter-wave clearance, and the scene must reach them."""
    def pml(self, cells: int) -> Mesher:
        """The same number of PML cells on every face."""
    def pml_axis(self, axis: Axis, cells: int) -> Mesher:
        """PML cells on both faces of `axis`."""
    def thirds_rule(self, on: bool) -> Mesher:
        """Whether cells straddle metal edges a third inside and two thirds outside, which makes an
        edge's fields converge faster."""
    def thirds_edge(self, metres: float) -> Mesher:
        """Width of the cells that straddle metal edges, instead of one derived from the metal's
        width."""
    def refine(self, region: SceneId | Box3, max_step: float) -> Mesher:
        """Cells no wider than `max_step` (metres) in `region` (a shape id or a box), on every
        axis."""
    def max_step(self, region: SceneId | Box3, axis: Axis, max_step: float) -> Mesher:
        """Cells no wider than `max_step` (metres) across `region` along `axis`."""
    def min_cells(self, region: SceneId | Box3, axis: Axis, n: int) -> Mesher:
        """At least `n` cells across `region` along `axis`."""
    def subcell_samples(self, n: int) -> Mesher:
        """Samples per cell and axis to average materials over. Above 1, it smooths curved and
        slanted faces."""
    def cut_copper(self, on: bool) -> Mesher:
        """Whether round and slanted copper cuts through cells, which is the default. Without it, each
        cell is either copper or not, so such copper is made of steps. Only `Material.pec()` cuts cells."""
    def courant_number(self, c: float) -> Mesher:
        """Courant number of the scenes this mesher makes, in `(0, 1]`."""
    def pml_settings(
        self,
        epsilon_r_eff: float | None = None,
        polynomial_order: float | None = None,
        kappa_max: float | None = None,
        alpha_factor: float | None = None,
        alpha_order: float | None = None,
        sigma_factor: float | None = None,
    ) -> Mesher:
        """CPML grading settings. `epsilon_r_eff` is the background permittivity at the PML (for a
        substrate that runs into it); the thickness comes from `pml`/`pml_axis`."""
    @property
    def f_max_hz(self) -> float: ...
    def resolved(self, scene: ContinuousScene) -> Mesher:
        """This mesher with `resolution` turned into the `cells_per_wavelength` that gives it in
        `scene`'s densest material."""
    def cells_per_wavelength_for(self, scene: ContinuousScene) -> float:
        """The cells per wavelength this mesher uses for `scene` (from `resolution`, if set)."""
    def guideline_warnings(self) -> list[str]:
        """Guideline violations in these settings (for example too few cells per wavelength)."""
    def grid(self, scene: ContinuousScene) -> MeshGrid:
        """Generates only the grid for `scene`."""
    def mesh(self, scene: ContinuousScene) -> tuple[DiscreteScene, MeshReport]:
        """Meshes `scene`: generates the grid, rasterises the shapes and snaps every feature.
        Returns `(DiscreteScene, MeshReport)`."""
    def mesh_onto(
        self, scene: ContinuousScene, grid: MeshGrid
    ) -> tuple[DiscreteScene, MeshReport]:
        """Meshes `scene` onto a given `grid` (for example another scene's, so two runs share cells
        and timestep). Only the sampling settings and `courant_number` apply."""


class MeshGrid:
    """A rectilinear grid in metres: cell widths and line coordinates per axis, PML cells per
    face."""

    @staticmethod
    def uniform(
        origin: Vec3, cell: Vec3, size: tuple[int, int, int], pml: tuple[int, int, int] = (0, 0, 0)
    ) -> MeshGrid:
        """A grid of equal cells, for `Mesher.mesh_onto`. `pml` counts within `size`."""
    @property
    def size(self) -> tuple[int, int, int]:
        """Cells per axis `(nx, ny, nz)`, PML included."""
    @property
    def lines(self) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        """Grid line coordinates `(x, y, z)` in metres (`n + 1` per axis)."""
    @property
    def spacing(self) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        """Cell widths `(dx, dy, dz)` in metres (`n` per axis)."""
    @property
    def pml(self) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
        """PML cells `((-x, -y, -z), (+x, +y, +z))`."""
    @property
    def bounds(self) -> Box3:
        """The whole domain `((x0, y0, z0), (x1, y1, z1))` in metres, PML included."""
    @property
    def min_spacing(self) -> Vec3:
        """The narrowest cell on each axis, in metres."""
    def nearest_line(self, axis: Axis, coord: float) -> tuple[int, float]:
        """The grid line nearest `coord`: `(index, signed error line - coord)`."""
    def cell_at(self, point: Vec3) -> tuple[int, int, int]:
        """The cell `(i, j, k)` containing `point` (metres)."""
    def cell_center(self, axis: Axis, index: int) -> float:
        """Centre coordinate of cell `index` on `axis`, in metres."""
    def max_ratio(self, axis: Axis) -> float:
        """The largest ratio between neighbouring cells on `axis`."""


class MeshReport:
    """What meshing produced: the grid, per-cell materials, warnings, and a trace of what each
    declaration became."""

    @property
    def grid(self) -> MeshGrid: ...
    @property
    def warnings(self) -> list[str]:
        """Guideline violations, large snaps and shapes that lost all their cells."""
    @property
    def violations(self) -> list[str]:
        """Where the grid breaks a PIT-007 rule the mesher enabled (also among the warnings)."""
    @property
    def is_clean(self) -> bool:
        """`True` when there are no warnings."""
    @property
    def cell_materials(self) -> NDArray[np.uint16]:
        """Dominant material index per cell, shape `(nz, ny, nx)` (`0` is air)."""
    @property
    def dominant_fraction(self) -> NDArray[np.float32]:
        """Fraction of each cell's samples taken by its dominant material, shape `(nz, ny, nx)`."""
    def trace(self, id: SceneId) -> str | None:
        """Readable summary of what declaration `id` became on the grid, or `None`."""
    def cells_of(self, id: SceneId) -> tuple[tuple[int, int, int], tuple[int, int, int]] | None:
        """The node box `((i0, j0, k0), (i1, j1, k1))` declaration `id` snapped to (inclusive)."""
    def snapped(self, id: SceneId) -> Box3 | None:
        """The box `id` snapped to in metres (features only), or `None`."""
    def traces(self) -> list[str]:
        """Readable summaries of every declaration."""


class ScaledProbe:
    """A probe declared on a `ContinuousScene`, baked: its GPU `handle` and the `scale` that turns
    raw samples into physical units (for example the cell count of a voltage line)."""

    @property
    def handle(self) -> ProbeHandle: ...
    @property
    def scale(self) -> float:
        """Multiply raw samples by this to get physical units."""
    @property
    def label(self) -> str: ...
    def history(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """`(times, values)` in physical units."""


class LumpedPort:
    """A lumped port declared on a `ContinuousScene`, baked: its source (if driven), its voltage
    and current probes, and its impedance."""

    @property
    def label(self) -> str: ...
    @property
    def source(self) -> SourceHandle | None:
        """The port's source, or `None` for a passive port."""
    @property
    def voltage(self) -> ScaledProbe:
        """Probe of the voltage across the port."""
    @property
    def current(self) -> ScaledProbe:
        """Probe of the current through the port."""
    @property
    def impedance_ohms(self) -> float: ...
    def source_value(self, v_open: float) -> float:
        """The source value that drives an open-circuit voltage `v_open` through the port's
        impedance (pass it to `Simulation.update_source`)."""
    def vi_history(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """`(v, i)` histories trimmed to the same length, as float64 arrays."""


class SourceHandle:
    """Typed handle to a current source attached to a `Simulation`."""

    @property
    def index(self) -> int: ...


class ProbeHandle:
    """Typed, cheaply cloneable handle to a scalar GPU probe (`f32`) with its own circular-buffer
    history and drop diagnostics."""

    @property
    def id(self) -> int: ...
    @property
    def label(self) -> str: ...
    @property
    def batch_size(self) -> int:
        """Samples collected on the GPU before they are copied to the CPU together."""
    @property
    def ring_slots(self) -> int:
        """Batches that can be on their way to the CPU at once."""
    @property
    def retain_history(self) -> bool: ...
    @property
    def allow_overwrite(self) -> bool:
        """Whether the oldest unread batch is dropped when every slot is in use, instead of waiting
        for it."""
    @property
    def in_flight_batches(self) -> int:
        """Batches on their way to the CPU."""
    @property
    def dropped_samples(self) -> int:
        """Samples lost because `allow_overwrite` is on."""
    def history(self) -> ScalarSamples:
        """Non-blockingly drains completed batches and returns `(times_f64, values_f32)`."""
    def drain_history(self) -> ScalarSamples:
        """Non-blockingly drains completed batches, clears CPU history, and returns `(times_f64,
        values_f32)`."""
    def wait_history(self) -> ScalarSamples:
        """Waits for every full batch of samples and returns the history. Call
        `Simulation.flush_probes` first to include samples that do not fill a batch yet."""
    def clear_history(self) -> None:
        """Forgets the samples so far and resets `dropped_samples`."""


class VectorProbeHandle:
    """Composite handle to a 3-axis vector GPU probe (`Vector3<f32>`) backed by three
    `ProbeHandle`s."""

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
    def history(self) -> VectorSamples:
        """Non-blockingly drains completed batches and returns `(times_f64, values_nx3_f32)`."""
    def wait_history(self) -> VectorSamples:
        """Waits for every full batch of samples and returns the history. Call
        `Simulation.flush_probes` first to include samples that do not fill a batch yet."""
    def clear_history(self) -> None: ...


class PortProbe:
    """Handle to the two GPU probes forming one spatially co-located `(V, I)` planar port plane."""

    @property
    def label(self) -> str: ...
    @property
    def x_index(self) -> int: ...
    @property
    def spatial_average_x(self) -> bool:
        """Whether the current is averaged from both sides of the voltage's plane."""
    @property
    def v_probe(self) -> ProbeHandle: ...
    @property
    def i_probe(self) -> ProbeHandle: ...
    def handles(self) -> list[ProbeHandle]: ...
    def extract_vi(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Extracts `(V(t), I(t))` as `float64` NumPy arrays from the probes' current CPU
        histories."""
    def wait_vi(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Waits for all in-flight batches on both port probes and returns `(V(t), I(t))` in
        `float64`."""


class ProbeTicket:
    """Ticket returned by `sim.sample_probes(...)` / `sim.sample_probe(...)` /
    `sim.flush_probes(...)`.

    - When the probe's GPU batch buffer did not fill, `ticket.is_empty` is `True` and awaiting or
      calling `.wait()` resolves immediately to `None` with zero overhead.
    - When a batch readback was enqueued, awaiting (`await ticket`) or calling `.wait()` resolves
      to `(times_f64, values_f32)` (auto-flushing the stream if still encoded to prevent
      deadlocks).
    """

    @property
    def is_empty(self) -> bool:
        """Whether the batch had not filled, so there is nothing to wait for."""
    @property
    def is_consumed(self) -> bool: ...
    def try_take(self) -> ScalarSamples | None:
        """The batch if it has arrived, or `None`. It can be taken once."""
    def on_ready(self, callback: Callable[[], None]) -> None:
        """Calls `callback` once from a notifier thread when the batch has arrived."""
    def wait(self) -> ScalarSamples | None:
        """Blocks until the batch arrives and returns `(times, values)`, or `None` if
        `is_empty`."""
    def __await__(self) -> Generator[Any, None, ScalarSamples | None]: ...


class VectorProbeTicket:
    """Ticket returned by `sim.sample_probe(vector_handle)` / `sim.flush_probe(vector_handle)`.

    Resolves immediately to `None` when `is_empty` is `True`, or to `(times_f64, values_nx3_f32)`.
    """

    @property
    def is_empty(self) -> bool: ...
    @property
    def is_consumed(self) -> bool: ...
    def try_take(self) -> VectorSamples | None:
        """The batch if it has arrived, or `None`. It can be taken once."""
    def on_ready(self, callback: Callable[[], None]) -> None: ...
    def wait(self) -> VectorSamples | None:
        """Blocks until the batch arrives and returns `(times, values)`, or `None` if
        `is_empty`."""
    def __await__(self) -> Generator[Any, None, VectorSamples | None]: ...


class ProbeSpec:
    """Declarative descriptor for a scalar GPU probe registered via `sim.add_probe(spec)`.

    Construct directly (`ProbeSpec(label, field, ...)`) for custom setups, or use one of the static
    recipe helpers (`ProbeSpec.point`, `ProbeSpec.box`, `ProbeSpec.line_voltage`,
    `ProbeSpec.edge_current`, `ProbeSpec.domain_energy`, `ProbeSpec.interior_energy`,
    `ProbeSpec.domain_max_abs`) and chain `.with_*` modifiers.
    """

    def __init__(
        self,
        label: str,
        field: FieldName,
        offset: tuple[int, int, int] = (0, 0, 0),
        size: tuple[int, int, int] = (1, 1, 1),
        reduction: ReductionName = "sum",
        stride: int | tuple[int, int, int] | None = None,
        batch_size: int = ...,
        ring_slots: int = ...,
        retain_history: bool = True,
        history_capacity: int = 0,
        allow_overwrite: bool = False,
    ) -> None:
        """Reduces `field` over a box of cells to one number per sample.

        - `stride` skips elements along each axis.
        - `batch_size` samples are copied to the CPU together: 1 for a value every step, more for
          speed.
        - `ring_slots` batches can be on their way at once. When all are, sampling waits, or drops
          the oldest batch with `allow_overwrite`.
        """
    @staticmethod
    def point(label: str, field: FieldName, pos: tuple[int, int, int]) -> ProbeSpec:
        """One element of a field."""
    @staticmethod
    def box(
        label: str,
        field: FieldName,
        offset: tuple[int, int, int],
        size: tuple[int, int, int],
        reduction: ReductionName = "sum",
    ) -> ProbeSpec:
        """A field reduced over a box of cells."""
    @staticmethod
    def line_voltage(
        label: str,
        axis: Axis,
        offset: tuple[int, int, int],
        length: int,
    ) -> ProbeSpec:
        """The voltage along `length` cell edges from `offset` on."""
    @staticmethod
    def edge_current(
        label: str,
        axis: Axis,
        offset: tuple[int, int, int],
        size: tuple[int, int, int],
    ) -> ProbeSpec:
        """The current along `axis` through a box of cells, from the magnetic field around it."""
    @staticmethod
    def domain_energy(label: str, field: FieldName) -> ProbeSpec:
        """The sum of squares of a field over the whole grid: a measure of energy."""
    @staticmethod
    def interior_energy(label: str, field: FieldName) -> ProbeSpec:
        """The sum of squares of a field over the grid without its PML."""
    @staticmethod
    def domain_max_abs(label: str, field: FieldName) -> ProbeSpec:
        """The largest magnitude of a field over the whole grid."""
    def with_offset(self, offset: tuple[int, int, int]) -> ProbeSpec: ...
    def with_size(self, size: tuple[int, int, int]) -> ProbeSpec: ...
    def with_box(
        self, offset: tuple[int, int, int], size: tuple[int, int, int]
    ) -> ProbeSpec: ...
    def with_full_domain(self) -> ProbeSpec: ...
    def with_interior(self) -> ProbeSpec: ...
    def with_reduction(self, reduction: ReductionName) -> ProbeSpec: ...
    def with_stride(self, stride: int | tuple[int, int, int] | None) -> ProbeSpec: ...
    def with_batch_size(self, batch_size: int) -> ProbeSpec: ...
    def with_ring_slots(self, ring_slots: int) -> ProbeSpec: ...
    def with_retain_history(self, retain_history: bool) -> ProbeSpec: ...
    def with_history_capacity(self, capacity: int) -> ProbeSpec: ...
    def with_allow_overwrite(self, allow_overwrite: bool) -> ProbeSpec: ...
    @property
    def label(self) -> str: ...
    @property
    def offset(self) -> tuple[int, int, int]: ...
    @property
    def size(self) -> tuple[int, int, int]: ...
    @property
    def stride(self) -> tuple[int, int, int]: ...
    @property
    def batch_size(self) -> int: ...
    @property
    def ring_slots(self) -> int: ...
    @property
    def retain_history(self) -> bool: ...
    @property
    def history_capacity(self) -> int: ...
    @property
    def allow_overwrite(self) -> bool: ...


class VectorProbeSpec:
    """Declarative descriptor for a 3-axis vector GPU probe registered via
    `sim.add_probe(spec)`."""

    def __init__(
        self,
        label: str,
        field: FieldVectorName = "v",
        offset: tuple[int, int, int] = (0, 0, 0),
        size: tuple[int, int, int] = (1, 1, 1),
        reduction: ReductionName = "sum",
        stride: int | tuple[int, int, int] | None = None,
        batch_size: int = ...,
        ring_slots: int = ...,
        retain_history: bool = True,
        history_capacity: int = 0,
        allow_overwrite: bool = False,
    ) -> None: ...
    @staticmethod
    def point(label: str, field: FieldVectorName, pos: tuple[int, int, int]) -> VectorProbeSpec:
        """All three components at one cell."""
    @staticmethod
    def box(
        label: str,
        field: FieldVectorName,
        offset: tuple[int, int, int],
        size: tuple[int, int, int],
        reduction: ReductionName = "sum",
    ) -> VectorProbeSpec: ...
    @staticmethod
    def domain_energy(label: str, field: FieldVectorName = "v") -> VectorProbeSpec:
        """The sum of squares of each component over the whole grid."""
    @staticmethod
    def interior_energy(label: str, field: FieldVectorName = "v") -> VectorProbeSpec:
        """The sum of squares of each component over the grid without its PML."""
    def with_offset(self, offset: tuple[int, int, int]) -> VectorProbeSpec: ...
    def with_size(self, size: tuple[int, int, int]) -> VectorProbeSpec: ...
    def with_box(
        self, offset: tuple[int, int, int], size: tuple[int, int, int]
    ) -> VectorProbeSpec: ...
    def with_full_domain(self) -> VectorProbeSpec: ...
    def with_interior(self) -> VectorProbeSpec: ...
    def with_reduction(self, reduction: ReductionName) -> VectorProbeSpec: ...
    def with_stride(self, stride: int | tuple[int, int, int] | None) -> VectorProbeSpec: ...
    def with_batch_size(self, batch_size: int) -> VectorProbeSpec: ...
    def with_ring_slots(self, ring_slots: int) -> VectorProbeSpec: ...
    def with_retain_history(self, retain_history: bool) -> VectorProbeSpec: ...
    def with_history_capacity(self, capacity: int) -> VectorProbeSpec: ...
    def with_allow_overwrite(self, allow_overwrite: bool) -> VectorProbeSpec: ...
    @property
    def label(self) -> str: ...
    @property
    def x(self) -> ProbeSpec: ...
    @property
    def y(self) -> ProbeSpec: ...
    @property
    def z(self) -> ProbeSpec: ...


class NtffProbeSpec:
    """Declarative descriptor for a 6-face Huygens-box GPU running-DFT probe registered via
    `sim.add_probe(spec)`."""

    def __init__(
        self,
        label: str,
        offset: tuple[int, int, int],
        size: tuple[int, int, int],
        freqs_hz: Sequence[float] | NDArray[np.float64],
        faces: tuple[bool, bool, bool, bool, bool, bool] | None = None,
        sample_stride: int = 1,
    ) -> None:
        """A box of cells around everything that radiates. `faces` picks the recorded faces, `(-x,
        +x, -y, +y, -z, +z)`. `sample_stride` is the number of steps between samples:
        `sample_probe` skips the ones in between."""
    @staticmethod
    def box(
        label: str,
        offset: tuple[int, int, int],
        size: tuple[int, int, int],
        freqs_hz: Sequence[float] | NDArray[np.float64],
    ) -> NtffProbeSpec: ...
    @staticmethod
    def inset_from_pml(
        label: str,
        margin: int,
        freqs_hz: Sequence[float] | NDArray[np.float64],
    ) -> NtffProbeSpec:
        """A box `margin` cells inside the PML on every side."""
    def with_faces(
        self,
        neg_x: bool = True,
        pos_x: bool = True,
        neg_y: bool = True,
        pos_y: bool = True,
        neg_z: bool = True,
        pos_z: bool = True,
    ) -> NtffProbeSpec:
        """Picks the recorded faces. Leave out one that a ground plane or the board runs
        through."""
    def with_sample_stride(self, sample_stride: int) -> NtffProbeSpec:
        """Sets the number of steps between samples. Call `sample_probe` after every step, and it
        skips the ones in between."""
    @property
    def label(self) -> str: ...
    @property
    def offset(self) -> tuple[int, int, int]: ...
    @property
    def size(self) -> tuple[int, int, int]: ...
    @property
    def freqs_hz(self) -> NDArray[np.float64]: ...
    @property
    def faces(self) -> list[bool]: ...
    @property
    def sample_stride(self) -> int: ...


class NtffProbeHandle:
    """Handle to a registered GPU NTFF Huygens-box DFT accumulator probe."""

    @property
    def id(self) -> int: ...
    @property
    def label(self) -> str: ...
    @property
    def center_cells(self) -> tuple[float, float, float]:
        """Centre of the box in cells."""
    @property
    def offset(self) -> tuple[int, int, int]: ...
    @property
    def size(self) -> tuple[int, int, int]: ...
    @property
    def freqs_hz(self) -> NDArray[np.float64]: ...


class FacePhasors:
    """Decoded SI tangential field phasors on one face of a Huygens box."""

    @property
    def face(self) -> str: ...
    @property
    def normal(self) -> tuple[float, float, float]: ...
    @property
    def u_len(self) -> int: ...
    @property
    def v_len(self) -> int: ...
    @property
    def num_freqs(self) -> int: ...
    @property
    def centers_m(self) -> NDArray[np.float64]:
        """Centre of each cell in metres."""
    @property
    def areas_m2(self) -> NDArray[np.float64]:
        """Area of each cell in square metres."""
    @property
    def e1(self) -> NDArray[np.complex128]: ...
    @property
    def e2(self) -> NDArray[np.complex128]: ...
    @property
    def h1(self) -> NDArray[np.complex128]: ...
    @property
    def h2(self) -> NDArray[np.complex128]: ...


class FarFieldResult:
    """Far-field radiation pattern evaluated from an `NtffSurfaceData` snapshot."""

    @property
    def freqs_hz(self) -> NDArray[np.float64]: ...
    @property
    def theta_rad(self) -> NDArray[np.float64]: ...
    @property
    def phi_rad(self) -> NDArray[np.float64]: ...
    @property
    def e_theta(self) -> NDArray[np.complex128]:
        """Electric field along theta times distance, shape `(frequencies, angles)`."""
    @property
    def e_phi(self) -> NDArray[np.complex128]:
        """Electric field along phi times distance, shape `(frequencies, angles)`."""
    @property
    def u_intensity(self) -> NDArray[np.float64]:
        """Radiation intensity, shape `(frequencies, angles)`."""
    @property
    def directivity(self) -> NDArray[np.float64]:
        """Directivity as a ratio, shape `(frequencies, angles)`."""
    @property
    def directivity_dbi(self) -> NDArray[np.float64]:
        """Directivity in dBi, no lower than -60, shape `(frequencies, angles)`."""
    @property
    def radiated_power(self) -> NDArray[np.float64]:
        """Total radiated power at each frequency."""
    def realized_gain_dbi(
        self, p_inc: Sequence[float] | NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """Gain in dBi relative to the incident power `p_inc` at each frequency, such as `0.5 *
        abs(a1)**2 * dt**2`."""


class NtffSurfaceData:
    """Decoded 6-face Huygens-surface DFT phasor snapshot returned by `NtffTicket`."""

    @property
    def label(self) -> str: ...
    @property
    def freqs_hz(self) -> NDArray[np.float64]: ...
    @property
    def dt(self) -> float: ...
    @property
    def sample_stride(self) -> int: ...
    @property
    def num_samples(self) -> int: ...
    @property
    def box_center_m(self) -> tuple[float, float, float]: ...
    @property
    def faces(self) -> list[FacePhasors]: ...
    def face(self, name: str) -> FacePhasors | None:
        """One face by name, such as `'+z'`, or `None` if it was not recorded."""
    def radiated_power(self) -> NDArray[np.float64]:
        """Total power through the box at each frequency."""
    def far_field(
        self,
        theta_rad: Sequence[float] | NDArray[np.float64],
        phi_rad: Sequence[float] | NDArray[np.float64],
    ) -> FarFieldResult:
        """The far field at pairs of angles, computed on the CPU."""
    def phi_cut(self, phi_rad: float, n_theta: int = 181) -> FarFieldResult:
        """The far field from +z to -z at one azimuth."""
    def theta_cut(self, theta_rad: float, n_phi: int = 181) -> FarFieldResult:
        """The far field all the way round at one angle from +z."""


class NtffTicket:
    """Async ticket for an NTFF Huygens-box GPU DFT readback (`await` / `.wait()` /
    `.try_take()`)."""

    @property
    def is_empty(self) -> bool: ...
    @property
    def is_consumed(self) -> bool: ...
    def try_take(self) -> NtffSurfaceData | None: ...
    def on_ready(self, callback: Callable[[], None]) -> None: ...
    def wait(self) -> NtffSurfaceData | None:
        """Blocks until the fields arrive. `None` if `is_empty`."""
    def __await__(self) -> Generator[Any, None, NtffSurfaceData | None]: ...


class FarFieldTicket:
    """Async ticket for a full-GPU NTFF far-field reduction (`await` / `.wait()` /
    `.try_take()`)."""

    @property
    def is_consumed(self) -> bool: ...
    def try_take(self) -> FarFieldResult | None: ...
    def on_ready(self, callback: Callable[[], None]) -> None: ...
    def wait(self) -> FarFieldResult:
        """Blocks until the far field is computed."""
    def __await__(self) -> Generator[Any, None, FarFieldResult]: ...


class WriteSpec:
    """Specification for stream-ordered host-to-GPU writes via `sim.write_data(data, spec)`.

    Supports dynamic fields (`"Vx".."Iz"`) and equivalent-circuit parameters (`"Rx".."Lz"`).
    Mutating `R` or `C` automatically re-bakes `alpha`/`beta` on that axis in stream order;
    mutating `L` automatically updates `phi` in stream order.
    """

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
    """Specification for stream-ordered GPU-to-CPU field readbacks via `sim.read_data(spec)`."""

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
    def full(field: FieldTargetName) -> ReadSpec:
        """A whole field, shape `(nz, ny, nx)`."""
    @staticmethod
    def slice(
        field: FieldTargetName,
        axis: Axis = "z",
        index: int = 0,
        stride: int | tuple[int, int] | None = None,
    ) -> ReadSpec:
        """A 2D slice at `index` along `axis`, with the remaining axes in z, y, x order."""
    @staticmethod
    def subvolume(
        field: FieldTargetName,
        offset: tuple[int, int, int] = (0, 0, 0),
        size: tuple[int, int, int] | None = None,
        stride: int | tuple[int, int, int] | None = None,
    ) -> ReadSpec:
        """A box of a field, optionally every `stride`-th element."""


class ArrayReadback:
    """Non-blocking GPU-to-CPU handle for a single field/slice/subvolume `float32` NumPy readback.

    Directly awaitable in `asyncio` (`await sim.read_data(...)`) and deadlock-free (waiting or
    awaiting automatically flushes the originating `GpuStream` if still encoded).
    """

    @property
    def is_consumed(self) -> bool: ...
    def try_take(self) -> NDArray[np.float32] | None:
        """The array if it has arrived, or `None`. It can be taken once."""
    def on_ready(self, callback: Callable[[], None]) -> None:
        """Calls `callback` once from a notifier thread when the array has arrived."""
    def wait(self) -> NDArray[np.float32]:
        """Blocks until the array arrives. Releases the GIL."""
    def __await__(self) -> Generator[Any, None, NDArray[np.float32]]: ...


class StreamFrame:
    """One completed multi-channel frame yielded by `FieldStreamer`."""

    @property
    def step(self) -> int: ...
    @property
    def dropped_before(self) -> int:
        """Frames dropped between this one and the one before it."""
    @property
    def fields(self) -> dict[str, NDArray[np.float32]]:
        """The array of each channel by name. `frame[name]` is short for `frame.fields[name]`."""
    def __getitem__(self, key: str) -> NDArray[np.float32]: ...
    def keys(self) -> list[str]: ...


class StreamFrameReadback:
    """Non-blocking GPU-to-CPU handle for a single standalone `StreamFrame` readback."""

    @property
    def is_consumed(self) -> bool: ...
    def try_take(self) -> StreamFrame | None: ...
    def on_ready(self, callback: Callable[[], None]) -> None: ...
    def wait(self) -> StreamFrame: ...
    def __await__(self) -> Generator[Any, None, StreamFrame]: ...


class FieldStreamer:
    """Bounded zero-stall GPU-to-CPU async field/slice streamer bound to `(FieldData,
    GpuStream)`."""

    def __init__(
        self,
        target: Simulation | FieldData,
        max_in_flight: int = 8,
        overflow: OverflowPolicyName = "drop_oldest",
        stream: GpuStream | None = None,
    ) -> None:
        """`max_in_flight` frames are buffered, on the GPU or waiting to be read. When the buffer
        is full, `overflow` drops the oldest frame, drops the new one, or blocks until there is
        room."""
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
    ) -> int:
        """Streams a 2D slice at `index` along `axis` as channel `name`. Returns the channel's
        index."""
    def add_subvolume(
        self,
        name: str,
        field: FieldTargetName,
        offset: tuple[int, int, int] = (0, 0, 0),
        size: tuple[int, int, int] | None = None,
        stride: int | tuple[int, int, int] | None = None,
    ) -> int:
        """Streams a box of a field as channel `name`. Returns the channel's index."""
    def add_field(self, name: str, field: FieldTargetName) -> int:
        """Streams a whole field as channel `name`. Returns the channel's index."""
    def clear_channels(self) -> None: ...
    def capture(self) -> bool:
        """Captures all registered channels into the bounded ring queue on the shared
        `GpuStream`."""
    def capture_ticket(self) -> StreamFrameReadback | None:
        """Captures all registered channels as a standalone awaitable `StreamFrameReadback` ticket
        (bypassing the internal ring queue)."""
    def poll(self) -> int:
        """Collects the frames that have arrived, and returns how many are ready."""
    def try_next(self) -> StreamFrame | None:
        """The oldest frame if it has arrived, or `None`."""
    def take_all_ready(self) -> list[StreamFrame]:
        """Every frame that has arrived, oldest first."""
    def on_next_ready(self, callback: Callable[[], None]) -> bool:
        """Calls `callback` when the next frame arrives. Returns `False`, without calling it, if
        none is on its way."""
    def wait_next(self) -> StreamFrame | None:
        """Blocks until the oldest frame arrives. `None` if none is on its way."""
    def drain(self) -> list[StreamFrame]:
        """Blocks until every captured frame has arrived, and returns them, oldest first."""
    def finish(self) -> None:
        """Says that no more frames will be captured, which ends `stream_frames_async`."""
    def reset_stream(self) -> None: ...


class Simulation:
    """Stream-ordered 3D EC-FDTD runtime simulation created by
    `DiscreteScene.bake_simulation(...)`.

    Owns the FDTD compute kernels, dynamic current sources, and batched circular-buffer probes,
    while sharing cheaply cloneable `FieldData` and `GpuStream` handles with streamers
    (`FieldStreamer`) and, in `em_lab.ui`, renderers and the native `Window`.
    """

    @property
    def size(self) -> tuple[int, int, int]: ...
    @property
    def dt(self) -> float:
        """Timestep in seconds."""
    @property
    def current_step(self) -> int: ...
    @property
    def current_time(self) -> float:
        """`current_step * dt`, in seconds."""
    @property
    def num_sources(self) -> int: ...
    @property
    def num_probes(self) -> int: ...
    @property
    def pml_enabled(self) -> bool: ...
    def context(self) -> GpuContext: ...
    def stream(self) -> GpuStream:
        """Cheap, cloneable handle to the underlying persistent `GpuStream`."""
    def field_data(self) -> FieldData:
        """Cheap, cloneable zero-copy handle to all baked GPU buffers and grid metadata."""
    def probes(self) -> list[ProbeHandle]: ...
    def add_source(
        self,
        offset: tuple[int, int, int],
        size: tuple[int, int, int] = (1, 1, 1),
        direction: Axis = "z",
        value: float = 0.0,
        label: str = "source",
    ) -> SourceHandle:
        """A current source over a block of cell edges along `direction`, injecting `value` until
        `update_source` changes it."""
    def source(self, id: SceneId) -> SourceHandle:
        """The source a meshed `ContinuousScene` declared as `id`."""
    def probe(self, id: SceneId) -> ScaledProbe:
        """The probe a meshed `ContinuousScene` declared as `id`, with its scale."""
    def port(self, id: SceneId) -> LumpedPort:
        """The lumped port a meshed `ContinuousScene` declared as `id`."""
    def line_port(self, id: SceneId) -> PortProbe:
        """The transmission-line port a meshed `ContinuousScene` declared as `id`."""
    def far_field(self, id: SceneId) -> NtffProbeHandle:
        """The far-field box a meshed `ContinuousScene` declared as `id`."""
    def update_source(self, handle: SourceHandle, value: float) -> None:
        """Sets the value a source injects from the next step on."""
    def update_sources(self, updates: Sequence[tuple[SourceHandle, float]]) -> None:
        """Sets several sources at once, which is cheaper than one at a time."""
    def step(self) -> None:
        """Enqueues one complete Yee FDTD step (`voltage -> sources -> current`) onto the
        stream."""
    def step_voltage(self) -> None:
        """The first part of `step`: updates the electric field."""
    def apply_sources(self) -> None:
        """The second part of `step`: injects the sources."""
    def step_current(self) -> None:
        """The last part of `step`: updates the magnetic field and counts the step."""
    def reset_fields(self) -> None:
        """Zeroes all GPU fields, CPML auxiliary buffers, lumped inductor branch currents, and
        probe histories/cursors, and resets `current_step` to 0."""
    @overload
    def add_probe(self, spec: ProbeSpec) -> ProbeHandle:
        """Registers a probe. Sample it after each step with `sample_probes`."""
    @overload
    def add_probe(self, spec: VectorProbeSpec) -> VectorProbeHandle: ...
    @overload
    def add_probe(self, spec: NtffProbeSpec) -> NtffProbeHandle: ...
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
    ) -> PortProbe:
        """Voltage and current probes on the plane `x_index` of a microstrip along x, in cells. The
        voltage runs across the substrate's `sub_z_range`; the current loop goes around the trace,
        `loop_margin_y` and `loop_margin_z` cells clear of it."""
    def sample_probes(
        self, handles: Sequence[ProbeHandle | VectorProbeHandle | NtffProbeHandle]
    ) -> list[Any]:
        """Enqueues GPU sampling for any mix of scalar, vector, and NTFF probe handles onto the
        stream and returns one matching ticket per handle in input order.

        All scalar `ProbeHandle` entries are automatically grouped into a single batched GPU pass
        per touched field component.
        """
    @overload
    def sample_probe(self, handle: ProbeHandle) -> ProbeTicket:
        """Single-probe sampling for scalar, vector, or NTFF handles returning the matching
        ticket."""
    @overload
    def sample_probe(self, handle: VectorProbeHandle) -> VectorProbeTicket: ...
    @overload
    def sample_probe(self, handle: NtffProbeHandle) -> NtffTicket: ...
    @overload
    def flush_probe(self, handle: ProbeHandle) -> ProbeTicket:
        """Forces a flush / snapshot readback for a single scalar, vector, or NTFF probe handle."""
    @overload
    def flush_probe(self, handle: VectorProbeHandle) -> VectorProbeTicket: ...
    @overload
    def flush_probe(self, handle: NtffProbeHandle) -> NtffTicket: ...
    def flush_probes(
        self, handles: Sequence[ProbeHandle | VectorProbeHandle | NtffProbeHandle]
    ) -> list[Any]:
        """Forces flushes / snapshot readbacks for any mix of scalar, vector, and NTFF probe
        handles."""
    def flush_all_probes(self) -> list[ProbeTicket]:
        """Forces partial batch readbacks for all registered probes with buffered samples."""
    def eval_ntff_far_field(
        self,
        handle: NtffProbeHandle,
        theta_rad: Sequence[float] | NDArray[np.float64],
        phi_rad: Sequence[float] | NDArray[np.float64],
        freq_indices: Sequence[int] | None = None,
    ) -> FarFieldTicket:
        """Evaluates the NTFF Huygens far-field integral directly on the GPU from the VRAM DFT
        accumulator, returning an async `FarFieldTicket`."""
    def eval_ntff_phi_cut(
        self,
        handle: NtffProbeHandle,
        phi_rad: float,
        n_theta: int = 181,
        freq_indices: Sequence[int] | None = None,
    ) -> FarFieldTicket:
        """GPU-accelerated elevation cut at fixed azimuth `phi_rad` spanning `theta in [0, pi]`."""
    def eval_ntff_theta_cut(
        self,
        handle: NtffProbeHandle,
        theta_rad: float,
        n_phi: int = 181,
        freq_indices: Sequence[int] | None = None,
    ) -> FarFieldTicket:
        """GPU-accelerated azimuth cut at fixed elevation `theta_rad` spanning `phi in [0,
        2*pi]`."""
    def eval_ntff_full_phi_cut(
        self,
        handle: NtffProbeHandle,
        phi_rad: float,
        n_half: int = 181,
        freq_indices: Sequence[int] | None = None,
    ) -> FarFieldTicket:
        """GPU-accelerated full 360° elevation plane cut at `phi_rad` (and opposite half `phi_rad +
        pi`)."""
    def eval_ntff_sphere(
        self,
        handle: NtffProbeHandle,
        n_theta: int = 49,
        n_phi: int = 97,
        freq_indices: Sequence[int] | None = None,
    ) -> FarFieldTicket:
        """GPU-accelerated full-sphere `(n_theta × n_phi)` far-field grid spanning `theta in [0,
        pi]` and `phi in [0, 2*pi]` in row-major `[it * n_phi + ip]` order."""
    def write_data(
        self,
        data: ArrayLike,
        spec: WriteSpec | None = None,
        *,
        field: FieldTargetName | None = None,
        offset: tuple[int, int, int] = (0, 0, 0),
        size: tuple[int, int, int] | None = None,
    ) -> None:
        """Stream-ordered host-to-GPU write into a field (`Vx..Iz`) or equivalent-circuit parameter
        (`Rx..Lz`), automatically updating `alpha`/`beta` or `phi` in stream order."""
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
    ) -> ArrayReadback:
        """Stream-ordered GPU-to-CPU readback of a full field, 3D ROI, or 2D slice, returning an
        awaitable `ArrayReadback` ticket."""
    def flush(self) -> None:
        """Submits the recorded commands to the GPU, without waiting for them."""
    def record_event(self) -> GpuEvent:
        """An event that completes when the GPU finishes the commands recorded so far."""
    def sync(self) -> None:
        """Submits the recorded commands and blocks until the GPU has finished them. Releases the
        GIL."""
