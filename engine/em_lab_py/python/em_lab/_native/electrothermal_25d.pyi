"""Type stubs for the compiled `em_lab._native.electrothermal_25d`. Lengths are in metres, and arrays over a grid are
indexed `[y, x]`."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Literal, TypeAlias

import numpy as np
from numpy.typing import ArrayLike, NDArray

Point: TypeAlias = tuple[float, float]
Node: TypeAlias = tuple[int, int]
"""A node of a grid by its place in the arrays, `(row, column)`."""
Pads: TypeAlias = tuple[int, PlanarShape] | Sequence[tuple[int, PlanarShape]]
"""A shape on a layer, or several, such as all pads of one pin."""
Method: TypeAlias = Literal["direct", "multigrid"]
"""How the equations of a mesh are solved, with the same results. `"direct"` is exact, and then quick for other currents, but takes
more and more time and memory as the board grows. `"multigrid"` corrects a guess until it is within about 1e-8, with little memory and
on several threads."""


class Material25d:
    """How well something conducts current and heat."""

    def __new__(
        cls,
        name: str,
        *,
        conductivity_s_m: float,
        heat_w_mk: tuple[float, float],
        resistance_per_k: float = 0.0,
    ) -> Material25d: ...
    @staticmethod
    def copper() -> Material25d: ...
    @staticmethod
    def solder() -> Material25d:
        """Without lead, as SAC305."""
    @staticmethod
    def brass() -> Material25d:
        """Of which the pins of many connectors are made."""
    @staticmethod
    def fr4() -> Material25d:
        """Conducts heat better along the board, where the glass fibres help."""
    @staticmethod
    def air() -> Material25d:
        """Standing still, as in a gap that is too thin for it to move."""
    @staticmethod
    def insulator(name: str, through_w_mk: float, along_w_mk: float) -> Material25d: ...
    @property
    def name(self) -> str: ...
    @property
    def conductivity_s_m(self) -> float:
        """At 20 °C. 0 for an insulator."""
    @property
    def resistance_per_k(self) -> float:
        """How much more it resists for each degree above 20 °C, as a part of its resistance there."""
    @property
    def heat_w_mk(self) -> tuple[float, float]:
        """How well it conducts heat through the layers, and along them."""
    def resistance_at(self, celsius: float) -> float:
        """How many times its resistance at 20 °C it has at this temperature."""
    def __eq__(self, other: object, /) -> bool: ...


class PlanarShape:
    """A flat shape in metres."""

    @staticmethod
    def rect(
        min: Point, max: Point, *, corner_radius_m: float = 0.0, rotation_rad: float = 0.0
    ) -> PlanarShape:
        """From one corner to the other, and then turned around its middle."""
    @staticmethod
    def circle(center: Point, radius_m: float) -> PlanarShape: ...
    @staticmethod
    def trace(a: Point, b: Point, width_m: float) -> PlanarShape:
        """A straight trace with round ends, which reach half of its width beyond `a` and `b`."""
    @staticmethod
    def polygon(outer: ArrayLike, holes: Sequence[ArrayLike] = ()) -> PlanarShape:
        """Through three or more `(x, y)` vertices."""
    @property
    def aabb(self) -> tuple[Point, Point]:
        """The corners of the rectangle around it."""
    def contains(self, point: Point) -> bool: ...
    def moved_by(self, by: Point) -> PlanarShape: ...
    def __eq__(self, other: object, /) -> bool: ...


class Contact:
    """Where something touches the copper of a net. All of it has one voltage, as solder and the lead of a part carry
    the current across it."""

    def __new__(cls, net: str, pads: Pads) -> Contact: ...
    @property
    def net(self) -> str: ...
    @property
    def pads(self) -> list[tuple[int, PlanarShape]]: ...
    def __eq__(self, other: object, /) -> bool: ...


class Barrel:
    """A tube that joins sheets, such as a via. A solid one has a wall of half its diameter."""

    def __new__(
        cls,
        center: Point,
        diameter_m: float,
        wall_m: float,
        layers: tuple[int, int],
        net: str | None,
        *,
        material: Material25d = ...,
        ends: tuple[Point, Point] = ...,
        fill: Sequence[tuple[Material25d, float]] = (),
    ) -> Barrel:
        """Of copper unless there is a `material`. For a slot, `ends` are the middles of its two round ends, and count instead of
        `center`."""
    def replace(
        self,
        *,
        center: Point = ...,
        ends: tuple[Point, Point] = ...,
        diameter_m: float = ...,
        wall_m: float = ...,
        layers: tuple[int, int] = ...,
        net: str | None = ...,
        material: Material25d = ...,
        fill: Sequence[tuple[Material25d, float]] = ...,
    ) -> Barrel:
        """A copy with the given fields changed."""
    @property
    def center(self) -> Point: ...
    @property
    def ends(self) -> tuple[Point, Point]: ...
    @property
    def diameter_m(self) -> float:
        """Of the outside."""
    @property
    def wall_m(self) -> float: ...
    @property
    def layers(self) -> tuple[int, int]:
        """The first and the last sheet that it reaches. It joins the copper of its net on all from one to the other."""
    @property
    def net(self) -> str | None:
        """Without one it conducts only heat."""
    @property
    def material(self) -> Material25d: ...
    @property
    def fill(self) -> list[tuple[Material25d, float]]:
        """What goes along its inside, such as solder or the lead of a part, each with its section (m²)."""
    @property
    def section_m2(self) -> float:
        """Of its wall, square to its axis."""
    @property
    def inner_section_m2(self) -> float:
        """Of the room within its wall, which is how much can be filled."""
    def __eq__(self, other: object, /) -> bool: ...


class SheetOp:
    """One of the shapes on a sheet."""

    @property
    def net(self) -> str | None: ...
    @property
    def shape(self) -> PlanarShape: ...
    @property
    def is_removed(self) -> bool:
        """Whether it takes away what is there."""
    def __eq__(self, other: object, /) -> bool: ...


class Layer:
    """A sheet or a dielectric of a scene."""

    @property
    def name(self) -> str: ...
    @property
    def thickness_m(self) -> float: ...
    @property
    def fill(self) -> Material25d:
        """Of the whole layer, or of what is between the shapes of a sheet."""
    @property
    def conductor(self) -> Material25d | None:
        """What the shapes on it are made of. `None` for a dielectric."""
    @property
    def ops(self) -> list[SheetOp]:
        """Each goes over those before it."""
    def __eq__(self, other: object, /) -> bool: ...


class Port:
    """What `ContinuousScene25d.add_port` added."""

    @property
    def name(self) -> str: ...
    @property
    def plus(self) -> list[Contact]: ...
    @property
    def minus(self) -> list[Contact]: ...
    def __eq__(self, other: object, /) -> bool: ...


class SeriesResistor:
    """What `ContinuousScene25d.add_resistor` added."""

    @property
    def name(self) -> str: ...
    @property
    def ends(self) -> tuple[Contact, Contact]: ...
    @property
    def resistance_ohm(self) -> float: ...
    def __eq__(self, other: object, /) -> bool: ...


class HeatSource:
    """What `ContinuousScene25d.add_heat_source` added."""

    @property
    def name(self) -> str: ...
    @property
    def pads(self) -> list[tuple[int, PlanarShape]]: ...
    def __eq__(self, other: object, /) -> bool: ...


class ContinuousScene25d:
    """Layers from the top, shapes of copper on them, and what joins or touches these, all in metres. How it is driven and
    cooled is the `OperatingPoint`.

    Nets go by their name. Everything else goes by the number that its `add_...` returns, which is its place in the list of
    the same kind."""

    def __new__(cls) -> ContinuousScene25d: ...
    def add_net(self, net: str) -> None:
        """Declares `net` unless the scene has it. `add_shape` does this too."""
    def add_sheet(
        self,
        name: str,
        thickness_m: float,
        *,
        conductor: Material25d | None = None,
        fill: Material25d | None = None,
    ) -> int:
        """A layer with shapes of `conductor` (copper) on it, below those that are there already. `fill` (air) is between the
        shapes."""
    def add_dielectric(self, name: str, thickness_m: float, material: Material25d | None = None) -> int:
        """A layer that only heat goes through, of FR-4 unless there is a `material`, below those that are there
        already."""
    def add_shape(self, layer: int, net: str | None, shape: PlanarShape) -> None:
        """Goes over what is there, also over that of another net. Without a net it conducts only heat. Copper of two nets
        never conducts to each other, however close it is."""
    def remove_shape(self, layer: int, shape: PlanarShape) -> None: ...
    def add_barrel(self, barrel: Barrel) -> int: ...
    def add_port(
        self,
        name: str,
        plus: Contact | Sequence[Contact],
        minus: Contact | Sequence[Contact] | None = None,
    ) -> int:
        """Something outside of the scene that current flows through, such as a supply or a load: out of it into the copper at
        the plus side, and back into it at the minus side. Each side has one contact for each pin, and one voltage. Without a
        minus side, the current returns at 0 V outside of the scene, where it loses nothing."""
    def add_resistor(self, name: str, a: Contact, b: Contact, resistance_ohm: float) -> int:
        """Between two contacts, such as an inductor, a fuse or a shunt."""
    def add_heat_source(self, name: str, pads: Pads) -> int:
        """Where a part gives off its heat."""
    @property
    def outline(self) -> PlanarShape | None:
        """Where there is something at all, such as the outline of a board. `None` is the rectangle around all shapes."""
    @outline.setter
    def outline(self, outline: PlanarShape | None) -> None: ...
    @property
    def nets(self) -> list[str]: ...
    @property
    def layers(self) -> list[Layer]: ...
    @property
    def barrels(self) -> list[Barrel]: ...
    @property
    def ports(self) -> list[Port]: ...
    @property
    def resistors(self) -> list[SeriesResistor]: ...
    @property
    def heat_sources(self) -> list[HeatSource]: ...
    def distance_m(self, upper: int, lower: int) -> float:
        """From the middle of one layer to that of another below it."""
    def validate(self) -> None:
        """Raises `ValueError` if something makes no sense."""
    def copy(self) -> ContinuousScene25d: ...
    def __eq__(self, other: object, /) -> bool: ...


class Grid:
    """Nodes in a uniform grid. Each stands for the square of one cell around it."""

    @property
    def origin(self) -> Point:
        """Where the node `[0, 0]` is."""
    @property
    def cell_m(self) -> float: ...
    @property
    def nx(self) -> int: ...
    @property
    def ny(self) -> int: ...
    @property
    def x(self) -> NDArray[np.float64]:
        """Of each column."""
    @property
    def y(self) -> NDArray[np.float64]:
        """Of each row."""
    def position(self, node: Node) -> Point: ...
    def nearest(self, point: Point) -> Node: ...
    def __eq__(self, other: object, /) -> bool: ...


class Resistors:
    """The resistors from each node of a sheet to the next one along an axis."""

    @property
    def resistance_ohm(self) -> NDArray[np.float32]:
        """At its temperature. NaN where there is none."""
    @property
    def current_a(self) -> NDArray[np.float32]:
        """Towards the next node. 0 where there is none."""
    @property
    def covered(self) -> NDArray[np.float32]:
        """How much of the side between the two cells is copper, from 0 to 1."""


class Resistor:
    """One of the resistors of a sheet."""

    @property
    def nodes(self) -> tuple[Node, Node]: ...
    @property
    def resistance_ohm(self) -> float: ...
    @property
    def current_a(self) -> float:
        """From the first node to the second."""
    @property
    def covered(self) -> float:
        """How much of the side between the two cells is copper, from 0 to 1."""
    @property
    def width_m(self) -> float:
        """Of the copper across the current, over all cells beside each other."""
    @property
    def drop_v(self) -> float: ...
    @property
    def power_w(self) -> float: ...


class JoinedBy:
    """What the nodes of a pad or a barrel are joined by."""

    @property
    def kind(self) -> Literal["port", "resistor", "barrel"]: ...
    @property
    def index(self) -> int:
        """In the list of the scene."""
    @property
    def side(self) -> Literal["plus", "minus"] | None:
        """Of a port."""
    def __eq__(self, other: object, /) -> bool: ...


class SheetMap:
    """One net on one sheet. Its arrays are NaN where the net has no copper that is connected to a port."""

    @property
    def layer(self) -> int: ...
    @property
    def net(self) -> str: ...
    @property
    def grid(self) -> Grid: ...
    @property
    def voltage_v(self) -> NDArray[np.float32]:
        """Against 0 V, which is the minus side of the first supply that it is connected to, or of the first port without
        one."""
    @property
    def current_density_a_m2(self) -> NDArray[np.float32]:
        """Also NaN on pads with a port and in barrels, where it isn't known. At a sharp inner corner it has no limit, so the
        peak there grows as the cells get smaller."""
    @property
    def copper_share(self) -> NDArray[np.float32]:
        """How much of each cell is copper, from 0 to 1."""
    @property
    def is_joined(self) -> NDArray[np.bool_]:
        """Whether a cell is one node with others, as they are in a pad or a barrel."""
    @property
    def resistors(self) -> tuple[Resistors, Resistors]:
        """To the next cell in x, and in y."""
    @property
    def network_size(self) -> tuple[int, int]:
        """How many nodes there are, and how many resistors between them."""
    def resistor(self, node: Node, axis: Literal["x", "y"]) -> Resistor | None:
        """From a node to the next. `None` if there is no copper between them, or if they are one node."""
    def joined_by(self, node: Node) -> JoinedBy | None: ...
    def narrow_w(self, cells: float, least_w: float = 0.0) -> float:
        """The power that is lost where the copper is narrower than this many cells. Resistors that lose less than `least_w`
        are left out, which saves time."""


class HeatSheet:
    """The network that heat flows in, on one sheet with the dielectric next to it."""

    @property
    def layer(self) -> int: ...
    @property
    def grid(self) -> Grid: ...
    @property
    def is_there(self) -> NDArray[np.bool_]:
        """Where there is a node."""
    @property
    def resistance_k_w(self) -> tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.float32]]:
        """From each node to the next in x, to the next in y, and to the one below it. That is on the next sheet, or within the
        dielectric if that is thick. NaN where there is none."""
    def joined_by(self, node: Node) -> int | None:
        """The barrel that a node is in."""
    def heat_w(
        self, celsius: ArrayLike, below: ArrayLike | None = None
    ) -> tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.float32]]:
        """What flows through each of `resistance_k_w`, away from the node. `celsius` is the `TemperatureMap.celsius` of this
        sheet, and `below` is its `TemperatureMap.below`. Without `below`, the last of the three is all NaN."""


class BridgedGap:
    """A gap within a net that current can cross in the mesh, as the cells are too large to show it."""

    @property
    def layer(self) -> int: ...
    @property
    def net(self) -> str: ...
    @property
    def position_m(self) -> Point: ...
    @property
    def length_m(self) -> float:
        """About how far along it the cells are joined. Next to where copper really meets at a sharp angle, there is always
        one that is a cell or two long."""
    def __eq__(self, other: object, /) -> bool: ...


class Mesher25d:
    """How large the cells are. Immutable."""

    def __new__(cls, *, current_cell_m: float = 0.1e-3, heat_cell_m: float | None = 0.2e-3) -> Mesher25d: ...
    def replace(self, *, current_cell_m: float = ..., heat_cell_m: float | None = ...) -> Mesher25d:
        """A copy with the given fields changed."""
    @property
    def current_cell_m(self) -> float:
        """Straight copper is exact at any width and angle. Within a net, a gap that is narrower than 1.42 cells may be
        bridged, see `bridged_gaps`."""
    @property
    def heat_cell_m(self) -> float | None:
        """They can be larger, but a trace that is narrower than one seems less warm than it is. `None` leaves the
        temperature out."""
    def mesh(self, scene: ContinuousScene25d) -> DiscreteScene25d: ...
    def bridged_gaps(self, scene: ContinuousScene25d) -> list[BridgedGap]:
        """The longest first. It takes longer than `mesh`, which doesn't need it."""
    def __eq__(self, other: object, /) -> bool: ...


class DiscreteScene25d:
    """A scene as two networks of resistors, one for the current and one for the heat."""

    @property
    def scene(self) -> ContinuousScene25d:
        """A copy of what it was made from."""
    @property
    def current_network_size(self) -> tuple[int, int] | None:
        """How many nodes there are, and how many resistors between them. `None` if no net has a port or a resistor."""
    @property
    def heat_network_size(self) -> tuple[int, int] | None:
        """`None` without `Mesher25d.heat_cell_m`."""
    def sheets_at_rest(self) -> list[SheetMap]:
        """The network for the current before anything is solved, with all at 0 V and 20 °C."""
    def heat_sheets(self) -> list[HeatSheet]:
        """The network for the heat, for each sheet from the top."""


class Drive:
    """What is known about a port. The other quantity is a result."""

    @staticmethod
    def voltage(volts: float) -> Drive:
        """From its minus side to its plus side, such as the output of a regulator."""
    @staticmethod
    def current(amps: float) -> Drive:
        """Into the copper at the plus side, and out of it at the minus side. What a load takes is negative."""
    @property
    def volts(self) -> float | None: ...
    @property
    def amps(self) -> float | None: ...
    def __eq__(self, other: object, /) -> bool: ...


class Cooling:
    """How heat gets from the two faces to the air, by convection and radiation.

    A face is the whole outline if the scene has a dielectric, and otherwise only the copper."""

    def __new__(
        cls, ambient_c: float = 25.0, to_air_w_m2k: float | tuple[float, float] = 10.0
    ) -> Cooling:
        """`to_air_w_m2k` is for each square metre and degree, for both faces or `(top, bottom)`. In still air it is about 5 to
        15, and it is what the temperature depends on most."""
    @property
    def ambient_c(self) -> float: ...
    @property
    def to_air_w_m2k(self) -> tuple[float, float]: ...
    def __eq__(self, other: object, /) -> bool: ...


class OperatingPoint:
    """The currents and voltages on a scene, the heat of its parts, and how it is cooled. Immutable."""

    def __new__(
        cls,
        *,
        drives: Mapping[int, Drive] = ...,
        heat_w: Mapping[int, float] = ...,
        cooling: Cooling | None = None,
    ) -> OperatingPoint: ...
    def replace(
        self,
        *,
        drives: Mapping[int, Drive] = ...,
        heat_w: Mapping[int, float] = ...,
        cooling: Cooling | None = ...,
    ) -> OperatingPoint:
        """A copy with the given fields changed."""
    @property
    def drives(self) -> dict[int, Drive]:
        """By port. No current flows through one that isn't here."""
    @property
    def heat_w(self) -> dict[int, float]:
        """What parts give off by themselves, by heat source."""
    @property
    def cooling(self) -> Cooling | None:
        """`None` leaves out the temperature. Everything is then at 20 °C."""
    def __eq__(self, other: object, /) -> bool: ...


class SideState:
    """One side of a port."""

    @property
    def voltage_v(self) -> float:
        """Against 0 V, as in `SheetMap.voltage_v`."""
    @property
    def contacts_a(self) -> list[float]:
        """Through each contact into the copper."""
    def __eq__(self, other: object, /) -> bool: ...


class PortState:
    """What a port does."""

    @property
    def voltage_v(self) -> float:
        """From its minus side to its plus side."""
    @property
    def current_a(self) -> float:
        """Into the copper at its plus side, and out of it at its minus side."""
    @property
    def power_w(self) -> float:
        """Into the scene. What a load takes is negative."""
    @property
    def plus(self) -> SideState: ...
    @property
    def minus(self) -> SideState: ...
    def __eq__(self, other: object, /) -> bool: ...


class Stretch:
    """The part of a barrel between two sheets, which is one resistor."""

    @property
    def layers(self) -> tuple[int, int]: ...
    @property
    def resistance_ohm(self) -> float: ...
    @property
    def current_a(self) -> float:
        """Downwards."""
    def __eq__(self, other: object, /) -> bool: ...


class BarrelState:
    """What a barrel carries."""

    @property
    def current_a(self) -> float:
        """Where it carries the most, in either direction."""
    @property
    def power_w(self) -> float: ...
    @property
    def celsius(self) -> float | None:
        """Where it is hottest. `None` without cooling."""
    @property
    def stretches(self) -> list[Stretch]:
        """From the top. Those between sheets that a contact joins into one node are left out."""
    def __eq__(self, other: object, /) -> bool: ...


class Hottest:
    """The hottest place."""

    @property
    def celsius(self) -> float: ...
    @property
    def position_m(self) -> Point: ...
    @property
    def layer(self) -> int: ...
    def __eq__(self, other: object, /) -> bool: ...


class TemperatureMap:
    """How warm one sheet is, with the dielectric next to it."""

    @property
    def layer(self) -> int: ...
    @property
    def grid(self) -> Grid: ...
    @property
    def celsius(self) -> NDArray[np.float32]:
        """NaN where there is nothing."""
    @property
    def below(self) -> NDArray[np.float32] | None:
        """One level of nodes further down, for `HeatSheet.heat_w`: on the next sheet, or within a thick dielectric. `None`
        if nothing is below."""


class Temperatures:
    """How warm a scene gets."""

    @property
    def hottest(self) -> Hottest: ...
    @property
    def to_air_w(self) -> tuple[float, float]:
        """From the top and the bottom. Together, all that the copper and the parts lose."""
    @property
    def layers(self) -> list[TemperatureMap]:
        """One for each sheet from the top."""
    @property
    def rounds(self) -> int:
        """How many times the current was solved with warmer copper."""
    @property
    def is_settled(self) -> bool:
        """`False` if warmer copper loses more power, which makes it warmer still, and this never settles or only far beyond
        what anything survives. The results are then of when this was given up."""


class SolvedBy:
    """How one of the two networks was solved."""

    @property
    def method(self) -> Method: ...
    @property
    def unknowns(self) -> int:
        """How many voltages or temperatures were to be found."""
    @property
    def multigrid_from(self) -> int | None:
        """The size that decided it. `None` if the method was chosen."""
    @property
    def reason(self) -> str:
        """Such as `41,210 unknowns, fewer than 100,000`."""
    def __eq__(self, other: object, /) -> bool: ...


class Differences:
    """The largest differences between two solutions of one mesh, in any place."""

    @property
    def voltage_v(self) -> float: ...
    @property
    def current_a(self) -> float:
        """In a port, a barrel, or between two cells of a sheet."""
    @property
    def celsius(self) -> float | None:
        """`None` without temperatures."""
    def __eq__(self, other: object, /) -> bool: ...


class Solution25d:
    """What a solve gives."""

    @property
    def ports(self) -> list[PortState]: ...
    @property
    def barrels(self) -> list[BarrelState | None]:
        """`None` for one whose net wasn't solved."""
    @property
    def resistor_current_a(self) -> NDArray[np.float64]:
        """From the first end to the second."""
    @property
    def sheets(self) -> list[SheetMap]:
        """From the top, with one for each net on a layer."""
    @property
    def sheets_w(self) -> float:
        """Lost in the copper of the sheets."""
    @property
    def temperatures(self) -> Temperatures | None:
        """`None` without `OperatingPoint.cooling`."""
    @property
    def current_solved_by(self) -> SolvedBy | None:
        """`None` if no current was solved."""
    @property
    def heat_solved_by(self) -> SolvedBy | None:
        """`None` without `temperatures`."""
    def differences(self, other: Solution25d) -> Differences:
        """How far this is from another solution of the same scene and mesh, such as one by another `Method`. Raises `ValueError` if
        they have other cells, ports or sheets."""
    def resistance_ohm(self, port: int) -> float:
        """Between the two sides of a port, if it is the only one."""
    def narrow_share(self, cells: float) -> float:
        """The part of the power in the sheets that is lost where the copper is narrower than this many cells, from 0 to 1.
        There the current has little room to bend in, so with a large part, smaller cells give a better result."""


class SceneSolver25d:
    """A mesh with what it takes to solve its matrices, so that another operating point takes less time than the first.

    Any mesh can be solved with each `Method`. With `None`, each of its two networks goes by its own size: `"multigrid"` from
    `multigrid_from` unknowns on, and `"direct"` below."""

    def __new__(
        cls, mesh: DiscreteScene25d, method: Method | None = None, *, multigrid_from: int = 100_000
    ) -> SceneSolver25d: ...
    @property
    def method(self) -> Method | None:
        """What was chosen. The solution has what was used."""
    @property
    def multigrid_from(self) -> int: ...
    @property
    def mesh(self) -> DiscreteScene25d: ...
    def solve(self, point: OperatingPoint) -> Solution25d:
        """Releases the GIL. Threads that share a solver take turns, so give each its own."""
