"""Type stubs for the compiled `em_lab._native.board_power`. Lengths are in metres, and a `layer` is a row of the stackup."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal, TypeAlias

from .electrothermal_25d import (
    BridgedGap,
    ContinuousScene25d,
    Drive,
    HeatSheet,
    Hottest,
    Mesher25d,
    Method,
    OperatingPoint,
    SheetMap,
    Solution25d,
    SolvedBy,
    Stretch,
    TemperatureMap,
)
from .pcb_import import PcbBoard


class Place:
    """A place where current enters or leaves the copper."""

    @staticmethod
    def pin(name: str) -> Place:
        """All pads of a pin, such as `U4.29`, as `PcbBoard.net_pins` has them. Just the `str` means the same. Where a pin goes
        through the board, that is the pad on the side of its part, and the current gets to the other layers through the
        hole."""
    @staticmethod
    def part(name: str) -> Place:
        """All pads of a part, such as `U4`, for its heat. They are of several nets, so no current can go in there."""
    @staticmethod
    def spot(position_m: tuple[float, float], layer: int, diameter_m: float = 0.3e-3) -> Place:
        """A round spot on the copper of a layer, such as the tip of a probe."""
    @property
    def kind(self) -> Literal["pin", "part", "spot"]: ...
    @property
    def label(self) -> str: ...
    def __eq__(self, other: object, /) -> bool: ...


PlaceLike: TypeAlias = Place | str
"""A place, or the name of a pin."""
Places: TypeAlias = PlaceLike | Sequence[PlaceLike]
"""The pins of one side of a port."""


class Port:
    """Something that current flows through outside of the board: out of it into the board at its plus side, and back into it at
    its minus side.

    Each side has the pins that are joined inside of the part, such as all ground pins of a chip. They have one voltage, and share
    the current by how well each is connected. They have to be on one net. Without a minus side, what is lost on the way back is
    left out."""

    def __new__(
        cls, drive: Drive, plus: Places, minus: Places | None = None, *, heats_board: bool = False
    ) -> Port: ...
    @staticmethod
    def supply(volts: float, plus: Places, minus: Places | None = None) -> Port:
        """Holds `volts` between its sides, such as the output of a regulator and its ground."""
    @staticmethod
    def load(amps: float, plus: Places, minus: Places | None = None, *, heats_board: bool = False) -> Port:
        """Takes `amps` out of the board at its plus side, and gives them back at the other."""
    @property
    def drive(self) -> Drive: ...
    @property
    def plus(self) -> list[Place]: ...
    @property
    def minus(self) -> list[Place]: ...
    @property
    def heats_board(self) -> bool:
        """Whether it turns what it draws into heat on this board, as a chip does. What is plugged into a connector doesn't."""
    @property
    def label(self) -> str: ...
    def __eq__(self, other: object, /) -> bool: ...


class SeriesPart:
    """A part that the current goes through, such as an inductor, a ferrite, a fuse or a shunt. It also leads the current of a
    supply on to another net."""

    def __new__(cls, a: PlaceLike, b: PlaceLike, resistance_ohm: float) -> SeriesPart: ...
    @property
    def ends(self) -> tuple[Place, Place]: ...
    @property
    def resistance_ohm(self) -> float: ...
    def __eq__(self, other: object, /) -> bool: ...


class HeatSource:
    """A part that gives off heat of its own, such as a regulator."""

    def __new__(cls, place: PlaceLike, power_w: float) -> HeatSource: ...
    @property
    def place(self) -> Place: ...
    @property
    def power_w(self) -> float: ...
    def __eq__(self, other: object, /) -> bool: ...


class HeatConfig:
    """How the board gets rid of its heat. Immutable."""

    def __new__(
        cls,
        *,
        ambient_c: float = 25.0,
        to_air_w_m2k: float | tuple[float, float] = 10.0,
        copper_w_mk: float = 385.0,
        dielectric_w_mk: tuple[float, float] = (0.30, 0.49),
        cell_m: float = 0.2e-3,
        sources: Sequence[HeatSource] = (),
    ) -> HeatConfig: ...
    def replace(
        self,
        *,
        ambient_c: float = ...,
        to_air_w_m2k: float | tuple[float, float] = ...,
        copper_w_mk: float = ...,
        dielectric_w_mk: tuple[float, float] = ...,
        cell_m: float = ...,
        sources: Sequence[HeatSource] = ...,
    ) -> HeatConfig:
        """A copy with the given fields changed."""
    @property
    def ambient_c(self) -> float: ...
    @property
    def to_air_w_m2k(self) -> tuple[float, float]:
        """How much heat goes from the top and the bottom of the board to the air, for each square metre and degree. In still air
        it is about 5 to 15, and it is what the temperature depends on most."""
    @property
    def copper_w_mk(self) -> float: ...
    @property
    def dielectric_w_mk(self) -> tuple[float, float]:
        """Through the dielectrics, and along them, where the glass fibres help."""
    @property
    def cell_m(self) -> float:
        """The cells for the temperature. They can be larger than those for the current, but a trace that is narrower than one
        seems less warm than it is."""
    @property
    def sources(self) -> list[HeatSource]: ...
    def __eq__(self, other: object, /) -> bool: ...


class Limits:
    """What the board may reach before it is a `Problem`. Immutable."""

    def __new__(
        cls,
        *,
        temperature_c: float = 105.0,
        via_current_a: float | None = None,
        via_rise_k: float = 10.0,
        drop_v: float | None = None,
    ) -> Limits: ...
    def replace(
        self,
        *,
        temperature_c: float = ...,
        via_current_a: float | None = ...,
        via_rise_k: float = ...,
        drop_v: float | None = ...,
    ) -> Limits:
        """A copy with the given fields changed."""
    @property
    def temperature_c(self) -> float: ...
    @property
    def via_current_a(self) -> float | None:
        """For each via. `None` is the current that would warm its copper by `via_rise_k` according to IPC-2221, which doesn't
        know the planes around the via that cool it."""
    @property
    def via_rise_k(self) -> float: ...
    @property
    def drop_v(self) -> float | None:
        """On the way to each load and back, and between the sides of a port that are on the same net."""
    def __eq__(self, other: object, /) -> bool: ...


class PowerConfig:
    """What is put on a board, how it is cooled, and what it may reach. Immutable, and an impossible one raises `ValueError`
    when it is made."""

    def __new__(
        cls,
        ports: Sequence[Port],
        *,
        parts: Sequence[SeriesPart] = (),
        cell_m: float = 0.1e-3,
        plating_m: float = 20e-6,
        has_soldered_pins: bool = True,
        heat: HeatConfig | None = ...,
        limits: Limits = ...,
        method: Method | None = None,
        multigrid_from: int = 100_000,
    ) -> PowerConfig: ...
    @staticmethod
    def inject(
        amps: float,
        start: PlaceLike,
        end: PlaceLike,
        *,
        cell_m: float = 0.1e-3,
        plating_m: float = 20e-6,
        has_soldered_pins: bool = True,
        heat: HeatConfig | None = ...,
        limits: Limits = ...,
        method: Method | None = None,
        multigrid_from: int = 100_000,
    ) -> PowerConfig:
        """`amps` that go into the board at one place and out at another, for the resistance between them."""
    def replace(
        self,
        *,
        ports: Sequence[Port] = ...,
        parts: Sequence[SeriesPart] = ...,
        cell_m: float = ...,
        plating_m: float = ...,
        has_soldered_pins: bool = ...,
        heat: HeatConfig | None = ...,
        limits: Limits = ...,
        method: Method | None = ...,
        multigrid_from: int = ...,
    ) -> PowerConfig:
        """A copy with the given fields changed."""
    @property
    def ports(self) -> list[Port]:
        """The supplies and the loads, in any order."""
    @property
    def parts(self) -> list[SeriesPart]: ...
    @property
    def cell_m(self) -> float:
        """The cells for the current. A gap in the copper of a net that is narrower than 1.42 of them may be bridged."""
    @property
    def plating_m(self) -> float:
        """Thickness of the copper in the vias and the holes of pins, around the finished hole."""
    @property
    def has_soldered_pins(self) -> bool:
        """Whether the holes of pins are filled with solder and a lead, which then carry most of the current."""
    @property
    def heat(self) -> HeatConfig | None:
        """`None` leaves out the temperature. All copper is then at 20 °C."""
    @property
    def limits(self) -> Limits: ...
    @property
    def method(self) -> Method | None:
        """How the equations are solved, with the same results. `None` goes by how many there are, as `SceneSolver25d` does."""
    @property
    def multigrid_from(self) -> int:
        """Without a `method`, this many unknowns or more are solved by multigrid."""
    def __eq__(self, other: object, /) -> bool: ...


class BoardScene:
    """A board and what is put on it, as the solver takes them. Both can be changed before they are solved.

    A layer of the scene is a row of the stackup. Its ports and resistors are in the order of `PowerConfig.ports` and
    `PowerConfig.parts`. Add others behind them."""

    @property
    def scene(self) -> ContinuousScene25d:
        """Not a copy, so `scene.scene.add_barrel(...)` changes it."""
    @scene.setter
    def scene(self, scene: ContinuousScene25d) -> None: ...
    @property
    def point(self) -> OperatingPoint: ...
    @point.setter
    def point(self, point: OperatingPoint) -> None: ...
    @property
    def drills(self) -> list[int]:
        """The hole of the board that each barrel is. Those that were added later have none."""
    @property
    def fed_by(self) -> list[int | None]:
        """For each port, the one that feeds it. `None` if it is a supply, or only measures."""


class PinResult:
    """A pin of a port."""

    @property
    def label(self) -> str: ...
    @property
    def current_a(self) -> float:
        """Into the board."""
    def __eq__(self, other: object, /) -> bool: ...


class SideResult:
    """One side of a port."""

    @property
    def net(self) -> str: ...
    @property
    def voltage_v(self) -> float:
        """Against 0 V, which is at the minus side of the first supply on the same copper."""
    @property
    def pins(self) -> list[PinResult]: ...
    def __eq__(self, other: object, /) -> bool: ...


class Feed:
    """What is lost between a supply and a load."""

    @property
    def supply(self) -> int:
        """In `PowerResults.ports`."""
    @property
    def supply_v(self) -> float:
        """What the supply has between its sides."""
    @property
    def lost_out_v(self) -> float:
        """On the way from the supply, with the parts on it."""
    @property
    def lost_back_v(self) -> float:
        """On the way back to the supply. 0 without a return."""
    @property
    def lost_v(self) -> float:
        """There and back."""
    def __eq__(self, other: object, /) -> bool: ...


class PortResult:
    """One of `PowerConfig.ports`."""

    @property
    def label(self) -> str: ...
    @property
    def voltage_v(self) -> float:
        """From its minus side to its plus side."""
    @property
    def current_a(self) -> float:
        """Into the board at its plus side, and out of it at its minus side. Negative for a load."""
    @property
    def plus(self) -> SideResult: ...
    @property
    def minus(self) -> SideResult | None:
        """`None` if it returns outside of the board."""
    @property
    def feed(self) -> Feed | None:
        """`None` for a supply, and for a port that only measures."""
    @property
    def heat_w(self) -> float:
        """What it heats the board with by itself."""
    @property
    def busiest_pin(self) -> PinResult | None:
        """The one that carries the most."""
    def __eq__(self, other: object, /) -> bool: ...


class ViaResult:
    """A plated hole of a net that was solved, or a barrel that was added to the scene."""

    @property
    def drill(self) -> int | None:
        """Which hole of the board it is. `None` if it was added to the scene."""
    @property
    def barrel(self) -> int:
        """What it is in the scene."""
    @property
    def net(self) -> str: ...
    @property
    def position_m(self) -> tuple[float, float]: ...
    @property
    def drill_diameter_m(self) -> float:
        """Of the finished hole, within the plating."""
    @property
    def wall_share(self) -> float:
        """The part of the current that its copper carries. The rest is in the solder and the lead of a pin. 1 for a via."""
    @property
    def current_a(self) -> float:
        """Between the two layers where it carries the most. 0 without `stretches`."""
    @property
    def limit_a(self) -> float:
        """Of the whole hole. The copper alone may carry `wall_share` of it."""
    @property
    def power_w(self) -> float: ...
    @property
    def stretches(self) -> list[Stretch]:
        """From the top. Those between layers that contacts join into one node are left out."""
    @property
    def temperature_c(self) -> float | None:
        """`None` without `PowerConfig.heat`."""
    def __eq__(self, other: object, /) -> bool: ...


class PartResult:
    """One of `PowerConfig.parts`."""

    @property
    def current_a(self) -> float:
        """From its first end to its second."""
    @property
    def drop_v(self) -> float: ...
    @property
    def power_w(self) -> float: ...
    def __eq__(self, other: object, /) -> bool: ...


class HeatResults:
    """How warm the board gets."""

    @property
    def hottest(self) -> Hottest: ...
    @property
    def to_air_w(self) -> tuple[float, float]:
        """From the top and the bottom of the board. Together, all that the board and its parts lose."""
    @property
    def layers(self) -> list[TemperatureMap]:
        """One for each copper layer from the top."""
    @property
    def rounds(self) -> int:
        """How many times the current was solved with warmer copper."""


class Problem:
    """A limit that is broken. `str` of it is its `message`."""

    @property
    def kind(self) -> Literal["runaway", "too_hot", "via_current", "drop", "load_drop"]:
        """A `runaway` is a board that heats up without end: warmer copper loses more power, which makes it warmer still. The other
        results are then of when this was given up."""
    @property
    def message(self) -> str: ...
    @property
    def value(self) -> float | None:
        """In °C, A or V. `None` for a runaway."""
    @property
    def limit(self) -> float | None: ...
    def __eq__(self, other: object, /) -> bool: ...


class PowerBalance:
    """Where the power comes from and where it goes. What doesn't add up is the error of the solver."""

    @property
    def given_w(self) -> float:
        """Into the board, from the supplies."""
    @property
    def taken_w(self) -> float:
        """Out of it again, to the loads."""
    @property
    def lost_w(self) -> float:
        """In the copper, the vias and the series parts."""
    @property
    def heat_w(self) -> float:
        """What heats the board: all that is lost, and what the loads and other parts give off."""
    @property
    def to_air_w(self) -> float | None:
        """From both sides of the board."""
    @property
    def power_error(self) -> float:
        """What is missing of the power, as a part of what was given."""
    @property
    def heat_error(self) -> float | None:
        """What is missing of the heat, as a part of all of it."""
    def __eq__(self, other: object, /) -> bool: ...


class CopperUse:
    """What one net does on one layer."""

    @property
    def net(self) -> str: ...
    @property
    def layer(self) -> int: ...
    @property
    def power_w(self) -> float:
        """What is lost in it."""
    @property
    def voltage_v(self) -> tuple[float, float]:
        """The lowest and the highest."""
    @property
    def density_a_m2(self) -> float:
        """Nearly all of the copper stays below this."""
    def __eq__(self, other: object, /) -> bool: ...


class PowerResults:
    """What happens to a board."""

    @property
    def ports(self) -> list[PortResult]:
        """In the order of `PowerConfig.ports`."""
    @property
    def loads(self) -> list[PortResult]:
        """Those that a supply feeds. Their `feed` is never `None`."""
    @property
    def vias(self) -> list[ViaResult]:
        """Those that carry the largest part of their limit first."""
    @property
    def parts(self) -> list[PartResult]: ...
    @property
    def copper_w(self) -> float:
        """Lost in the copper of the layers."""
    @property
    def vias_w(self) -> float: ...
    @property
    def total_w(self) -> float:
        """Lost in the board and in its series parts."""
    @property
    def layers(self) -> list[SheetMap]:
        """Voltage and current density, with one map for each net on a layer."""
    @property
    def heat(self) -> HeatResults | None:
        """`None` without `PowerConfig.heat`."""
    @property
    def problems(self) -> list[Problem]: ...
    @property
    def headroom(self) -> float | None:
        """How many times larger all currents could be before the first limit of a via or of the temperature is reached. An estimate,
        as all copper is taken to be as warm as the hottest. The temperature only counts if neither a load nor another part heats
        the board by itself."""
    @property
    def current_solved_by(self) -> SolvedBy | None:
        """`None` if no current was solved."""
    @property
    def heat_solved_by(self) -> SolvedBy | None:
        """`None` without `heat`."""
    @property
    def network_size(self) -> tuple[int, int]:
        """How many nodes there are, and how many resistors between them on the layers."""
    def resistance_ohm(self, port: int = 0) -> float:
        """Between the two sides of a port, if it is the only one."""
    def narrow_share(self, cells: float) -> float:
        """The part of the power in the copper that is lost where it is narrower than this many cells, from 0 to 1. With a large part,
        a smaller `PowerConfig.cell_m` gives a better result."""
    def balance(self) -> PowerBalance: ...
    def copper_use(self) -> list[CopperUse]:
        """For each of `layers`. It looks at every cell."""


class PowerMesh:
    """The resistors that a board would be solved as."""

    @property
    def layers(self) -> list[SheetMap]:
        """As those of `PowerResults`, without any current."""
    @property
    def heat(self) -> list[HeatSheet] | None:
        """One for each copper layer from the top. `None` without `PowerConfig.heat`."""
    @property
    def gaps(self) -> list[BridgedGap]:
        """Where the cells are too large to show a gap within a net. The longest first, without those of a cell or two."""
    @property
    def network_size(self) -> tuple[int, int]:
        """How many nodes there are, and how many resistors between them on the layers."""
    @property
    def heat_network_size(self) -> tuple[int, int] | None: ...
    @property
    def current_unknowns(self) -> int | None:
        """How many voltages a solver would have to find, which is what `PowerConfig.multigrid_from` is compared with."""
    @property
    def heat_unknowns(self) -> int | None:
        """The same for the temperatures."""


def build(board: PcbBoard, config: PowerConfig) -> BoardScene:
    """The scene that `mesh` and `solve` use."""


def mesher(config: PowerConfig) -> Mesher25d:
    """The mesher that `mesh` and `solve` use."""


def mesh(
    board: PcbBoard,
    config: PowerConfig,
    *,
    scene: BoardScene | None = None,
    mesher: Mesher25d | None = None,
) -> PowerMesh:
    """The cells of all nets that the config puts something on, without solving them. `scene` and `mesher` are as in `solve`.
    Releases the GIL."""


def solve(
    board: PcbBoard,
    config: PowerConfig,
    *,
    scene: BoardScene | None = None,
    mesher: Mesher25d | None = None,
) -> PowerResults:
    """The current in all copper that the ports connect to, and the temperature of the whole board. `scene` is meshed instead of
    `build(board, config)`, with `mesher` instead of `mesher(config)`. Releases the GIL."""


def measure(config: PowerConfig, scene: BoardScene, solution: Solution25d) -> PowerResults:
    """What a solution of `scene` means for the board: limits, problems and headroom. Solves nothing."""
