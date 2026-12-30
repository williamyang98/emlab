"""Type stubs for the compiled `em_lab._native.electrostatic_2d`.

Lengths are in metres. In a cylindrical scene the axes `x` and `y` are `r` and `z`. Arrays over a
grid are indexed `[y, x]`, and every access to one returns a new copy. Invalid arguments raise
`ValueError`, as does naming a net the scene does not have.
"""

from __future__ import annotations

from typing import Literal, TypeAlias, Union

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .planar_mom import HatchEffect
from .rf_math import LineModes

Point: TypeAlias = tuple[float, float]
Box: TypeAlias = Union["Shape2d", tuple[Point, Point]]
"""A shape's bounding box, or the corners `((x0, y0), (x1, y1))`."""
Axis: TypeAlias = Literal["x", "y", "r", "z"]
CoordSystem: TypeAlias = Literal["cartesian", "cylindrical"]
OuterBoundary: TypeAlias = Union[Literal["neumann", "ghost_zero"], float]
"""No flux through the edge, 0 V one cell outside it, or a fixed voltage on it."""
OuterBoundaries: TypeAlias = Union[
    OuterBoundary, tuple[OuterBoundary, OuterBoundary, OuterBoundary, OuterBoundary]
]
"""One condition for all four edges, or `(neg_x, pos_x, neg_y, pos_y)`."""


class ShapeId:
    """Names a shape of one `ContinuousScene2d`, to label it or refine the mesh around it."""

    @property
    def index(self) -> int:
        """Position in painter's order."""
    def __eq__(self, other: object, /) -> bool: ...
    def __hash__(self) -> int: ...


class Material2d:
    """A named lossless dielectric."""

    @staticmethod
    def air() -> Material2d: ...
    @staticmethod
    def fr4() -> Material2d: ...
    @staticmethod
    def rogers_ro4350b() -> Material2d: ...
    @staticmethod
    def soldermask() -> Material2d: ...
    @staticmethod
    def dielectric(
        name: str,
        epsilon_r: float,
        color: tuple[float, float, float, float] = (0.5, 0.5, 0.5, 0.45),
    ) -> Material2d:
        """`color` is the viewer's RGBA tint."""
    @property
    def name(self) -> str: ...
    @property
    def epsilon_r(self) -> float: ...
    def __eq__(self, other: object, /) -> bool: ...


class Shape2d:
    """An area, or a zero-thickness line for an ideal conductor."""

    @staticmethod
    def rect(min: Point, max: Point) -> Shape2d:
        """The rectangle from corner `min` to corner `max`."""
    @staticmethod
    def circle(center: Point, radius: float) -> Shape2d: ...
    @staticmethod
    def polygon(vertices: ArrayLike) -> Shape2d:
        """The closed polygon through three or more `(x, y)` vertices."""
    @staticmethod
    def trapezoid(
        x_center: float, y_bottom: float, y_top: float, w_bottom: float, w_top: float
    ) -> Shape2d:
        """A trapezoid with horizontal edges, such as an etched trace, centred on `x_center`."""
    @staticmethod
    def segment(a: Point, b: Point) -> Shape2d:
        """The zero-thickness line from `a` to `b`. Only a conductor can be one."""
    @property
    def is_segment(self) -> bool: ...
    @property
    def aabb(self) -> tuple[Point, Point]:
        """Bounding box `((x0, y0), (x1, y1))`."""
    def __eq__(self, other: object, /) -> bool: ...


class ContinuousScene2d:
    """Dielectrics and conductors in painter's order: later shapes win. The background is air.
    Conductors belong to a named net, and everything on one net is at one potential.

    Mesh it with `Mesher2d().mesh(scene)`."""

    def __new__(cls, coord_system: CoordSystem = "cartesian") -> ContinuousScene2d:
        """`'cartesian'` is an `(x, y)` section extruded along z; `'cylindrical'` is an `(r, z)`
        section revolved about `r = 0`."""
    @property
    def coord_system(self) -> CoordSystem: ...
    @property
    def nets(self) -> list[str]:
        """Net names, in the order of capacitance matrices."""
    def add_net(self, net: str) -> None:
        """Declares `net` unless the scene has it. `add_conductor` does this too, so it only
        matters for the order of `nets`."""
    def add_dielectric(self, material: Material2d, shape: Shape2d) -> ShapeId:
        """Paints `shape` with `material` over the dielectrics before it."""
    def add_conductor(self, net: str, shape: Shape2d) -> ShapeId:
        """Adds `shape` to the conductors of `net`."""
    def remove(self, shape: Shape2d) -> ShapeId:
        """Carves `shape` back to air, out of dielectrics and conductors alike."""
    def remove_dielectric(self, material: Material2d, shape: Shape2d) -> ShapeId:
        """Carves `shape` back to air only where the dielectric is `material`."""
    def remove_conductor(self, net: str, shape: Shape2d) -> ShapeId:
        """Cuts `shape` out of the conductors of `net`, such as an antipad out of a ground plane."""
    def label(self, id: ShapeId, label: str) -> None:
        """Names a shape for error messages."""
    def label_of(self, id: ShapeId) -> str | None: ...
    def shape_ids(self) -> list[ShapeId]:
        """The ids of every shape, in painter's order."""
    def shape(self, id: ShapeId) -> Shape2d | None:
        """The geometry of one declaration, or `None` if the scene has no such id."""
    def net_at(self, point: Point) -> str | None:
        """The net at a point, or `None` where there is no conductor."""
    def epsilon_r_at(self, point: Point) -> float:
        """The permittivity at a point. A conductor does not change it."""
    def bounds(self) -> tuple[Point, Point]:
        """Bounding box of every shape, cutouts included, `((x0, y0), (x1, y1))`. The mesh covers
        it."""
    def validate(self) -> None:
        """Raises `ValueError` if a shape is invalid."""
    def copy(self) -> ContinuousScene2d: ...


class Grid2d:
    """A rectilinear grid of `nx` by `ny` cells, with potentials on its `(nx + 1)` by `(ny + 1)`
    nodes."""

    def __new__(cls, dx: ArrayLike, dy: ArrayLike, origin: Point = (0.0, 0.0)) -> Grid2d:
        """A grid from the width of every column and the height of every row."""
    @property
    def nx(self) -> int: ...
    @property
    def ny(self) -> int: ...
    @property
    def dx(self) -> NDArray[np.float64]:
        """Width of each column of cells."""
    @property
    def dy(self) -> NDArray[np.float64]:
        """Height of each row of cells."""
    @property
    def x_lines(self) -> NDArray[np.float64]:
        """The `nx + 1` node positions along x."""
    @property
    def y_lines(self) -> NDArray[np.float64]:
        """The `ny + 1` node positions along y."""
    def __eq__(self, other: object, /) -> bool: ...


class Mesher2d:
    """Grid generator for a `ContinuousScene2d`: graded cells that line up with the edge of every
    shape. Builder methods return a new mesher, so they chain:
    `Mesher2d().max_cell(0.2e-3).padding(2e-3).refine(trace, 20e-6)`."""

    def __new__(cls) -> Mesher2d:
        """Cells of at most 1 mm, growing by at most 1.3 from one to the next, with no padding."""
    def max_cell(self, metres: float) -> Mesher2d: ...
    def min_cell(self, metres: float) -> Mesher2d: ...
    def max_ratio(self, ratio: float) -> Mesher2d:
        """Largest ratio between the widths of neighbouring cells."""
    def snap_tolerance(self, metres: float) -> Mesher2d:
        """Shape edges closer than this share a grid line."""
    def segment_tolerance(self, metres: float) -> Mesher2d:
        """Nodes this close to a `Shape2d.segment` are on it."""
    def padding(self, metres: float) -> Mesher2d:
        """Air around the scene on all four sides."""
    def padding_axis(self, axis: Axis, neg: float, pos: float) -> Mesher2d:
        """Air before and after the scene along `axis`."""
    def outer_boundary(self, boundary: OuterBoundaries) -> Mesher2d:
        """The condition on the edge of the grid: `'neumann'` (no flux, the default),
        `'ghost_zero'` (0 V one cell outside) or a fixed voltage. A tuple sets
        `(neg_x, pos_x, neg_y, pos_y)`."""
    def refine(self, region: ShapeId | Box, max_step: float) -> Mesher2d:
        """Cells of at most `max_step` along both axes across `region`."""
    def max_step(self, region: ShapeId | Box, axis: Axis, max_step: float) -> Mesher2d:
        """Cells of at most `max_step` along `axis` across `region`."""
    def min_cells(self, region: ShapeId | Box, axis: Axis, n: int) -> Mesher2d:
        """At least `n` cells along `axis` across `region`."""
    def corner_cell(self, metres: float) -> Mesher2d:
        """Cells of at most `metres` next to the sharp outer corners of conductors, where the field
        peaks."""
    def subcell_samples(self, n: int) -> Mesher2d:
        """Samples per cell and axis when averaging the permittivity of a cell."""
    def mesh(self, scene: ContinuousScene2d) -> tuple[DiscreteScene2d, MeshReport2d]:
        """Generates a grid for `scene` and rasterises the scene onto it."""
    def mesh_onto(
        self, scene: ContinuousScene2d, grid: Grid2d
    ) -> tuple[DiscreteScene2d, MeshReport2d]:
        """Rasterises `scene` onto `grid`, ignoring the settings that shape a grid."""
    def __eq__(self, other: object, /) -> bool: ...


class DiscreteScene2d:
    """A scene on its grid, ready to solve: the permittivity of every cell and the net of every
    node."""

    @property
    def grid(self) -> Grid2d: ...
    @property
    def coord_system(self) -> CoordSystem: ...
    @property
    def nets(self) -> list[str]: ...
    @property
    def eps_r(self) -> NDArray[np.float64]:
        """Relative permittivity of every cell, shape `(ny, nx)`."""
    @property
    def node_net(self) -> NDArray[np.int32]:
        """Index in `nets` of the conductor on every node, or -1, shape `(ny + 1, nx + 1)`."""
    def net_mask(self, net: str) -> NDArray[np.bool_]:
        """Whether each node is on `net`, shape `(ny + 1, nx + 1)`."""
    def with_vacuum_dielectric(self) -> DiscreteScene2d:
        """The same conductors in vacuum."""


class MeshReport2d:
    """What the mesher made: cell counts and sizes, and anything suspicious."""

    @property
    def nx(self) -> int: ...
    @property
    def ny(self) -> int: ...
    @property
    def num_cells(self) -> int: ...
    @property
    def num_nodes(self) -> int: ...
    @property
    def min_dx(self) -> float: ...
    @property
    def max_dx(self) -> float: ...
    @property
    def min_dy(self) -> float: ...
    @property
    def max_dy(self) -> float: ...
    @property
    def max_aspect_ratio(self) -> float: ...
    @property
    def net_node_counts(self) -> dict[str, int]:
        """Nodes on each net."""
    @property
    def warnings(self) -> list[str]: ...


class Solution2d:
    """A solved potential."""

    @property
    def grid(self) -> Grid2d: ...
    @property
    def voltage(self) -> NDArray[np.float64]:
        """Potential (V) at every node, shape `(ny + 1, nx + 1)`."""
    @property
    def ex(self) -> NDArray[np.float64]:
        """Electric field (V/m) along x between neighbouring nodes, or between a node and the metal
        surface before the next one, shape `(ny + 1, nx)`."""
    @property
    def ey(self) -> NDArray[np.float64]:
        """Electric field (V/m) along y between neighbouring nodes, or between a node and the metal
        surface before the next one, shape `(ny, nx + 1)`."""
    @property
    def node_charge(self) -> NDArray[np.float64]:
        """Free charge around every node, shape `(ny + 1, nx + 1)`, in C/m (C when
        cylindrical)."""
    def conductor_charge(self, mask: NDArray[np.bool_]) -> float:
        """Total charge on the nodes where `mask` is true, such as
        `DiscreteScene2d.net_mask(net)`."""
    def field_energy(self) -> float:
        """Energy stored in the field, in J/m (J when cylindrical)."""
    def max_residual(self) -> float:
        """Largest residual of the solved equations, a check on the solver."""


class CapacitanceMatrix:
    """Maxwell capacitance matrix: `matrix[i, j]` is the charge on net `i` per volt on net `j` with
    the others at 0 V, in F/m (F when cylindrical)."""

    @property
    def nets(self) -> list[str]:
        """The net of each row and column."""
    @property
    def reference(self) -> str | None:
        """The net held at 0 V and left out of the matrix, if any."""
    @property
    def coord_system(self) -> CoordSystem: ...
    @property
    def matrix(self) -> NDArray[np.float64]: ...
    def max_asymmetry(self) -> float:
        """Largest `|C[i, j] - C[j, i]|`, zero up to rounding."""


class SceneSolver:
    """Solves one `DiscreteScene2d` for any number of net voltages, factorising its matrix once."""

    def __new__(cls, scene: DiscreteScene2d) -> SceneSolver: ...
    @property
    def scene(self) -> DiscreteScene2d: ...
    def solve_nets(self, voltages: dict[str, float]) -> Solution2d:
        """The potential with each net at the given voltage, and any net left out at 0 V."""
    def capacitance_matrix(self, reference: str | None = None) -> CapacitanceMatrix:
        """The Maxwell capacitance matrix of every net but `reference`, which is held at 0 V."""


class FactorizedSolver:
    """Solves a problem given as arrays instead of a scene. `forcing` holds the voltage of every
    conductor node and NaN everywhere else; solving again with other voltages on the same nodes
    reuses the factorisation."""

    def __new__(
        cls,
        grid: Grid2d,
        eps_r: ArrayLike,
        forcing: ArrayLike,
        *,
        coord_system: CoordSystem = "cartesian",
        outer_boundary: OuterBoundaries = ...,
    ) -> FactorizedSolver:
        """`eps_r` is a number or an array of shape `(ny, nx)`; `forcing` has shape
        `(ny + 1, nx + 1)`. `outer_boundary` is as for `Mesher2d`, by default `'neumann'`."""
    def solve(self, forcing: ArrayLike | None = None) -> Solution2d:
        """Solves for `forcing`, or for the voltages the solver was made with."""


class TemParameters:
    """Quasi-TEM parameters of a line with one or two signal nets, from its capacitance with and
    without dielectric. The odd mode of two nets is what a balanced source sees, and the even mode
    what a common one sees, also for an uneven pair. Getters that do not apply are `None`: those of
    the even mode need a conductor on the reference net.

    Field names match the analytical results in `em_lab.rf_math`."""

    @property
    def capacitance(self) -> CapacitanceMatrix: ...
    @property
    def capacitance_vacuum(self) -> CapacitanceMatrix:
        """The capacitance with every dielectric replaced by vacuum."""
    @property
    def inductance(self) -> NDArray[np.float64]:
        """Inductance matrix in H/m, in the order of `capacitance.nets`."""
    @property
    def modes(self) -> LineModes:
        """Each mode with its delay, inductance and capacitance per length."""
    @property
    def z0_ohms(self) -> float | None: ...
    @property
    def eps_eff(self) -> float | None: ...
    @property
    def z0_even_ohms(self) -> float | None: ...
    @property
    def z0_odd_ohms(self) -> float | None: ...
    @property
    def z_diff_ohms(self) -> float | None:
        """`2 * z0_odd_ohms`."""
    @property
    def z_common_ohms(self) -> float | None:
        """`z0_even_ohms / 2`."""
    @property
    def eps_eff_even(self) -> float | None: ...
    @property
    def eps_eff_odd(self) -> float | None: ...
    @property
    def coupling_k(self) -> float | None:
        """`(z0_even - z0_odd) / (z0_even + z0_odd)`."""


class TemResults2d:
    """A solved cross-section of a line or via: its geometry, mesh, quasi-TEM parameters and
    fields."""

    @property
    def scene(self) -> ContinuousScene2d: ...
    @property
    def discrete(self) -> DiscreteScene2d: ...
    @property
    def mesh(self) -> MeshReport2d: ...
    @property
    def tem(self) -> TemParameters: ...
    @property
    def solutions(self) -> dict[str, Solution2d]:
        """`'signal'` (1 V), or for a pair `'differential'` (+0.5 V, -0.5 V) and `'common'`
        (1 V)."""
    @property
    def loss_tangent(self) -> float:
        """That of the line as a whole, at 10 GHz, for its only mode or the odd one: each dielectric
        counts by its share of the energy in the field."""
    @property
    def squares_per_m(self) -> float | None:
        """How many ohms a metre of the copper has for each ohm of a square of its surface, for a
        current in a thin skin. Copper without thickness has none. `None` if some copper is neither a
        rectangle nor a trace with slanted sides, or if there is a hatched plane and some copper has
        no thickness."""
    @property
    def hatch(self) -> HatchEffect | None:
        """What the openings of hatched planes change, which `tem` and `squares_per_m` have in them. Its
        `pictures` show the charge and the current from above. `None` if all planes are solid."""


def solve_tem(scene: DiscreteScene2d, reference: str) -> TemParameters:
    """Quasi-TEM parameters of the nets of a cartesian `scene` above the net `reference`."""
