"""Type stubs for the compiled `em_lab._native.via_3d`. Lengths are in metres."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal, TypeAlias

import numpy as np
from numpy.typing import NDArray

from .ec_fdtd_3d import (
    ContinuousScene,
    DiscreteScene,
    Mesher,
    MeshReport,
    ProbeHandle,
    ProbeTicket,
    Simulation,
    SourceHandle,
)
from .gpu import GpuContext, GpuStream
from .pcb_stackup import PcbStackup
from .rf_math import (
    CoupledMicrostripAnalytics,
    DiffCoaxAnalytics,
    MicrostripAnalytics,
    TdrProfile,
    TdrSection,
)
from .via_25d import CoaxAnalytics

ViaPreset: TypeAlias = Literal[
    "2_layer_through_hole",
    "2_layer_through_hole_differential",
    "4_layer_through_hole",
    "4_layer_through_hole_differential",
    "4_layer_top_to_inner_layer",
    "4_layer_top_to_inner_layer_differential",
    "6_layer_through_via_with_stub",
    "6_layer_backdrilled",
    "6_layer_stripline_to_stripline",
    "4_layer_return_ring_without_pour",
]


ViaTunable: TypeAlias = (
    Literal[
        "return_via_distance_m",
        "antipad_diameter_m",
        "exit_antipad_diameter_m",
        "via_pitch_m",
        "pad_diameter_m",
        "drill_diameter_m",
        "return_via_diameter_m",
        "trace_width_m",
        "exit_trace_width_m",
        "trace_gap_m",
        "exit_trace_gap_m",
    ]
    | tuple[Literal["antipad_diameter_m", "pad_diameter_m", "thickness_m"], int]
)

class GroundVia:
    """A ground via: a return via round the signal via, or one of a stitching fence."""

    def __new__(
        cls,
        *,
        diameter_m: float = ...,
        shape: Literal["round", "square"] = ...,
        span: tuple[int, int] | None = ...,
    ) -> GroundVia:
        """`diameter_m` is a round via's drill, or for a square one that of the round via it stands in
        for (its side is `0.847 * diameter_m`). `shape` is `"round"` or `"square"`: a
        square via lines up with the grid and meshes with fewer cells. `span` is `None` for a
        through hole, or the `(top, bottom)` layers it joins, by their index in `stackup.layers`.
        The default is a round through hole 0.3 mm in diameter."""
    def replace(
        self,
        *,
        diameter_m: float = ...,
        shape: Literal["round", "square"] = ...,
        span: tuple[int, int] | None = ...,
    ) -> GroundVia:
        """A copy with the given fields changed."""
    @property
    def diameter_m(self) -> float: ...
    @property
    def shape(self) -> Literal["round", "square"]: ...
    @property
    def span(self) -> tuple[int, int] | None: ...
    def __eq__(self, other: object, /) -> bool: ...


class ReturnViaRing:
    """Return vias on a ring round each signal barrel, tying the planes (and the pour) together
    beside the via."""

    def __new__(
        cls,
        *,
        distance_m: float = ...,
        via: GroundVia = ...,
        count: int = ...,
        angles_deg: list[float] | None = ...,
        mirror: bool = ...,
    ) -> ReturnViaRing:
        """`distance_m` is from the centre of a signal barrel to the centres of its return vias.

        - `count` places that many vias automatically, spread over the arcs clear of the traces
          and their pads. `angles_deg` places them yourself instead, anticlockwise from the
          direction the entry trace leaves in (`+x`), for a single via; for a pair, round the `+`
          barrel with `+y` away from the other one. Give one or the other.
        - `mirror` keeps a single via's ring symmetric across the traces.

        The default is six through-hole vias 1.15 mm out, placed automatically.
        """
    def replace(
        self,
        *,
        distance_m: float = ...,
        via: GroundVia = ...,
        count: int = ...,
        angles_deg: list[float] | None = ...,
        mirror: bool = ...,
    ) -> ReturnViaRing:
        """A copy with the given fields changed. `angles_deg=None` goes back to automatic
        placement."""
    @property
    def distance_m(self) -> float: ...
    @property
    def via(self) -> GroundVia: ...
    @property
    def count(self) -> int:
        """Vias per barrel."""
    @property
    def angles_deg(self) -> list[float] | None:
        """The angles given, or `None` when they are placed automatically: see
        `ViaConfig.return_via_angles_deg` for where they landed."""
    @property
    def mirror(self) -> bool: ...
    def __eq__(self, other: object, /) -> bool: ...


class StitchingFence:
    """Ground vias along both sides of each trace channel in the pour, tying it to the planes."""

    def __new__(
        cls,
        *,
        pitch_m: float = ...,
        per_wavelength: float = ...,
        freq_hz: float = ...,
        edge_offset_m: float = ...,
        via: GroundVia = ...,
        snapped: bool = ...,
    ) -> StitchingFence:
        """Each row starts at its port and steps towards the via, stopping at the via's
        clearances.

        - The centre-to-centre pitch is `pitch_m`, or (the default) at most
          `λ / per_wavelength` at `freq_hz` in the most permittive dielectric the fence passes:
          20 for an RF fence, 8 to 10 for edge and EMI fencing. Give `pitch_m` or the other two.
        - `edge_offset_m` is from the pour's edge to the vias' edges.
        - `snapped` puts the vias on grid lines the board already needs, so the fence adds no
          cells, at the cost of uneven spacing.

        The default is square through-hole vias 0.3 mm across at λ/20 for 10 GHz.
        """
    def replace(
        self,
        *,
        pitch_m: float = ...,
        per_wavelength: float = ...,
        freq_hz: float = ...,
        edge_offset_m: float = ...,
        via: GroundVia = ...,
        snapped: bool = ...,
    ) -> StitchingFence:
        """A copy with the given fields changed."""
    @property
    def pitch_m(self) -> float | None:
        """The fixed pitch, or `None` when it follows the wavelength."""
    @property
    def per_wavelength(self) -> float | None: ...
    @property
    def freq_hz(self) -> float | None: ...
    @property
    def edge_offset_m(self) -> float: ...
    @property
    def via(self) -> GroundVia: ...
    @property
    def snapped(self) -> bool: ...
    def __eq__(self, other: object, /) -> bool: ...


class CoplanarPour:
    """Ground copper flooding the signal layers round the traces and pads (grounded
    coplanar)."""

    def __new__(
        cls,
        *,
        trace_gap_m: float = ...,
        exit_trace_gap_m: float | None = ...,
        fence: StitchingFence | None = ...,
    ) -> CoplanarPour:
        """`trace_gap_m` is the clearance from a trace's edge (a pair's outer edges) to the pour,
        on the layers the stackup pours (`StackupLayer.poured_signal`, or
        `ViaConfig.with_poured_feeds()`). `exit_trace_gap_m` is that of the exit trace, and `None`
        the same as the entry's. Round the via, the pour leaves the layer's antipad open. `fence`
        stitches the pour to the other ground; without one, only return vias that reach
        the poured layers tie it down."""
    def replace(
        self,
        *,
        trace_gap_m: float = ...,
        exit_trace_gap_m: float | None = ...,
        fence: StitchingFence | None = ...,
    ) -> CoplanarPour:
        """A copy with the given fields changed."""
    @property
    def trace_gap_m(self) -> float: ...
    @property
    def exit_trace_gap_m(self) -> float:
        """Clearance of the exit trace, its own or that of the entry."""
    @property
    def fence(self) -> StitchingFence | None: ...
    def __eq__(self, other: object, /) -> bool: ...


class ViaLayer:
    """What one copper layer of a via has of its own. `None` is as on all other layers."""

    def __new__(
        cls,
        *,
        antipad_diameter_m: float | None = None,
        antipad_shape: Literal["round", "slot"] | None = None,
        pad: bool | None = None,
        pad_diameter_m: float | None = None,
    ) -> ViaLayer:
        """`antipad_diameter_m` is the opening round each barrel, in a plane or a pour, and
        `antipad_shape` its shape, see `ViaConfig.antipad_shape`. `pad` is whether the barrel has a
        pad there. It always has one where a trace joins it, and where it ends on a signal layer.
        `pad_diameter_m` is the size of that pad."""
    @property
    def antipad_diameter_m(self) -> float | None: ...
    @property
    def antipad_shape(self) -> Literal["round", "slot"] | None: ...
    @property
    def pad(self) -> bool | None: ...
    @property
    def pad_diameter_m(self) -> float | None: ...
    def __eq__(self, other: object, /) -> bool: ...


class Backdrill:
    """Drilling out the barrel past a feed layer from one face of the board, to shorten its
    stub."""

    def __new__(cls, *, diameter_m: float, residual_stub_m: float = 0.15e-3) -> Backdrill:
        """`residual_stub_m` of barrel is left past the feed layer, so the drill never cuts into
        it. `diameter_m` is that of the backdrill, which has to be wider than the via's drill: fabs
        commonly drill 0.2 mm over."""
    @property
    def residual_stub_m(self) -> float: ...
    @property
    def diameter_m(self) -> float: ...
    def __eq__(self, other: object, /) -> bool: ...


class FeedSolution:
    """A feed line from the 2D field solver."""

    @property
    def width_m(self) -> float:
        """Trace width: solved for `trace_z0_ohms`, or as set."""
    @property
    def z_ohms(self) -> float:
        """`Z0`, or `Z_diff` for a pair."""
    @property
    def eps_eff(self) -> float:
        """Effective permittivity (of the odd mode for a pair)."""


class ViaStub:
    """A via stub: barrel past a feed layer that rings at its quarter wavelength."""

    @property
    def side(self) -> Literal["top", "bottom"]:
        """The face of the board the stub runs towards."""
    @property
    def length_m(self) -> float: ...
    @property
    def epsilon_r_eff(self) -> float:
        """Thickness-weighted permittivity of the dielectrics the stub runs through."""
    @property
    def quarter_wave_hz(self) -> float:
        """First quarter-wave resonance, where the stub notches S21. The pads pull the real
        notch somewhat lower."""


class ViaConfig:
    """A via or differential via pair from a trace on one signal layer to a trace on another,
    through at least two planes, with its drill span, backdrilling, ground pour and return vias.
    Immutable, and always valid: an impossible geometry raises `ValueError` when it is made."""

    def __new__(
        cls,
        *,
        stackup: PcbStackup = ...,
        via_pitch_m: float | None = ...,
        trace_gap_m: float | None = ...,
        exit_trace_gap_m: float | None = ...,
        drill_diameter_m: float = ...,
        pad_diameter_m: float = ...,
        antipad_diameter_m: float = ...,
        antipad_shape: Literal["round", "slot"] = ...,
        copper_roughness_m: float | None = ...,
        entry_layer: int = ...,
        exit_layer: int = ...,
        drill: tuple[int, int] | None = ...,
        backdrill_top: Backdrill | None = ...,
        backdrill_bottom: Backdrill | None = ...,
        unused_pads: bool = ...,
        layers: dict[int, ViaLayer] = ...,
        pour: CoplanarPour = ...,
        return_vias: ReturnViaRing = ...,
        port_ohms: float = ...,
        trace_width_m: float = ...,
        trace_z0_ohms: float = ...,
        exit_trace_width_m: float | None = ...,
        exit_trace_z0_ohms: float | None = ...,
        entry_length_m: float = ...,
        exit_length_m: float = ...,
        port_margin_m: float = ...,
        board_width_m: float = ...,
        air_padding_m: float = ...,
        resolution_m: float = ...,
        min_z_step_m: float = ...,
        f_max_hz: float = ...,
        duration_s: float = ...,
    ) -> ViaConfig:
        """Fields left out are those of `coax_4layer()`.

        - `via_pitch_m`, the distance between the barrels, and `trace_gap_m`, the edge-to-edge gap
          between the traces, make a differential pair: give both or neither. `port_ohms` and
          `trace_z0_ohms` are then differential, and still 50 unless given. `exit_trace_gap_m` sets
          the gap of the exit traces on its own; `None` makes it follow the entry's again.
        - `trace_width_m` sets the width of the traces, or `trace_z0_ohms`, not both, the impedance
          to solve it for with the 2D field solver (see `feed_solution`). `exit_trace_width_m` or
          `exit_trace_z0_ohms` sets the exit trace on its own; `None` makes it follow the entry's
          setting again, where the same impedance can need another width on another layer.
        - The stackup's copper thickness is that of everything on the layer: traces, pads, pour or
          plane.
        - `entry_layer` and `exit_layer` are the layers of the traces. A layer's number is its
          index in `stackup.layers`, which the page shows too. `drill` is `None` for a through
          hole, or the `(top, bottom)` layers the barrel joins; barrel past a feed layer is a stub
          (see `stubs`), which `backdrill_top` and `backdrill_bottom` drill out from that face.
        - `antipad_diameter_m` is the opening round each barrel in all planes and pours,
          `pad_diameter_m` the size of all pads, and `unused_pads` whether the barrel has pads on
          layers without a trace. `layers` has what single layers have of their own (see `with_layer`).
        - `antipad_shape="slot"` makes one slot round both barrels of a pair, as wide as the antipads,
          instead of a circle round each. A single via ignores it.
        - `copper_roughness_m` gives the copper its loss: that of the traces, and in 3D all of it. It is Rz, as in
          data sheets of foils: 0 is smooth copper, 2 to 4 µm low-profile foil, and `None` no loss.
        - `pour` sets the clearance and fence of the ground copper on the layers the stackup
          pours (see `with_poured_feeds`), and `return_vias` is the ring of ground
          vias round each barrel, which has to connect at least two ground layers.
        - `resolution_m` is the cell size around the via. The default of 0.05 mm puts 8 cells
          across the default barrel; 0.1 mm is much faster and still within about 10%.
        - `duration_s` has to be long enough for the reflections to die down: see
          `Via3dResults.tail_pct_of_peak`.
        """
    def replace(
        self,
        *,
        stackup: PcbStackup = ...,
        via_pitch_m: float | None = ...,
        trace_gap_m: float | None = ...,
        exit_trace_gap_m: float | None = ...,
        drill_diameter_m: float = ...,
        pad_diameter_m: float = ...,
        antipad_diameter_m: float = ...,
        antipad_shape: Literal["round", "slot"] = ...,
        copper_roughness_m: float | None = ...,
        entry_layer: int = ...,
        exit_layer: int = ...,
        drill: tuple[int, int] | None = ...,
        backdrill_top: Backdrill | None = ...,
        backdrill_bottom: Backdrill | None = ...,
        unused_pads: bool = ...,
        layers: dict[int, ViaLayer] = ...,
        pour: CoplanarPour = ...,
        return_vias: ReturnViaRing = ...,
        port_ohms: float = ...,
        trace_width_m: float = ...,
        trace_z0_ohms: float = ...,
        exit_trace_width_m: float | None = ...,
        exit_trace_z0_ohms: float | None = ...,
        entry_length_m: float = ...,
        exit_length_m: float = ...,
        port_margin_m: float = ...,
        board_width_m: float = ...,
        air_padding_m: float = ...,
        resolution_m: float = ...,
        min_z_step_m: float = ...,
        f_max_hz: float = ...,
        duration_s: float = ...,
    ) -> ViaConfig:
        """A copy with the given fields changed."""
    def with_layer(
        self,
        layer: int,
        *,
        antipad_diameter_m: float | None = ...,
        antipad_shape: Literal["round", "slot"] | None = ...,
        pad: bool | None = ...,
        pad_diameter_m: float | None = ...,
    ) -> ViaConfig:
        """A copy where `layer`, by its index in `stackup.layers`, has its own
        `antipad_diameter_m`, `antipad_shape`, `pad` or `pad_diameter_m`, as in `ViaLayer`. With
        `None` it is as all the others again. What isn't given stays."""
    @staticmethod
    def coax_4layer() -> ViaConfig:
        """A single through via between top and bottom microstrips, in an even ring of eight
        return vias buried between the inner planes: the validation case, whose core matches the
        2D solve."""
    @staticmethod
    def through_hole_4layer() -> ViaConfig:
        """What a cheap fab can build on the same board, through-hole drills only: six return
        vias placed clear of the traces, ground pour on both signal layers and an RF stitching
        fence."""
    @staticmethod
    def diff_coax_4layer() -> ViaConfig:
        """A pair between 100 ohm traces, with four buried return vias round each barrel's outer
        side."""
    @staticmethod
    def stub_6layer() -> ViaConfig:
        """A 2 mm, 6-layer board with a through via from the top microstrip to a stripline,
        leaving 1.6 mm of stub below it that notches S21 near 22 GHz."""
    @staticmethod
    def backdrilled_6layer() -> ViaConfig:
        """`stub_6layer` backdrilled from the bottom, leaving 0.15 mm of stub."""
    @staticmethod
    def blind_6layer() -> ViaConfig:
        """`stub_6layer` with a blind via that ends at the stripline: no stub."""
    @staticmethod
    def from_preset(name: ViaPreset) -> ViaConfig:
        """The preset called `name`, as in `presets()`."""
    @staticmethod
    def presets() -> dict[ViaPreset, ViaConfig]:
        """The vias most boards need by name, the same as in the app, in the order it lists
        them. All are drilled through, as a cheap fab builds them: single vias at 50 ohm and
        pairs at 100 ohm. Unless the name says otherwise, the feed layers are poured and fenced,
        and the return vias are a mirrored pair per single via, or one beside each barrel of a
        pair. Their FR-4 has a loss tangent of 0.02. The other examples of this class don't have any loss."""
    @property
    def stackup(self) -> PcbStackup: ...
    @property
    def via_pitch_m(self) -> float | None:
        """Distance between the barrels of a pair, or `None` for a single via."""
    @property
    def trace_gap_m(self) -> float | None:
        """Edge-to-edge gap between the entry traces of a pair, or `None` for a single via."""
    @property
    def exit_trace_gap_m(self) -> float | None:
        """The gap between the exit traces of a pair, their own or that of the entry."""
    @property
    def drill_diameter_m(self) -> float: ...
    @property
    def pad_diameter_m(self) -> float:
        """Diameter of the pads on all layers without one of their own."""
    @property
    def antipad_diameter_m(self) -> float:
        """Diameter of the antipads on all layers without one of their own."""
    @property
    def layers(self) -> dict[int, ViaLayer]:
        """What single copper layers have of their own, by their index in `stackup.layers`."""
    def antipad_diameter_at(self, layer: int) -> float:
        """Diameter of the antipad on `layer`: its own, or that of all others."""
    def pad_diameter_at(self, layer: int) -> float:
        """Diameter that a pad on `layer` has: its own, or that of all others."""
    def has_pad(self, layer: int) -> bool:
        """Whether the barrel has a pad on `layer`."""
    @property
    def entry_layer(self) -> int:
        """Layer of the entry trace (port 1): its index in `stackup.layers`, the number that the page shows."""
    @property
    def exit_layer(self) -> int:
        """Layer of the exit trace (port 2): its index in `stackup.layers`, the number that the page shows."""
    @property
    def drill(self) -> tuple[int, int] | None:
        """The signal via's drill span: `None` through the board, or the `(top, bottom)`
        layers it joins, by their index in `stackup.layers`."""
    @property
    def backdrill_top(self) -> Backdrill | None: ...
    @property
    def backdrill_bottom(self) -> Backdrill | None: ...
    @property
    def antipad_shape(self) -> Literal["round", "slot"]:
        """`"round"` for a circle round each barrel, or `"slot"` for one slot round both barrels of a pair, on
        all layers without a shape of their own. A slot is as wide as the circle would be, and a single via never has
        one."""
    @property
    def copper_roughness_m(self) -> float | None:
        """Roughness of the copper of the traces and the ground beside them: Rz, as in data sheets of foils. 0 is
        smooth copper, which still has a loss from its skin effect, and `None` is copper without any loss.
        In 3D, the barrel, the pads and the planes have it too."""
    def slot_layers(self) -> list[int]:
        """The layers where the antipad is a slot."""
    @property
    def unused_pads(self) -> bool:
        """Whether the barrel keeps pads on the layers that it passes without a trace, inside the
        antipads of planes and pour. `layers` has the choices for single layers."""
    @property
    def pour(self) -> CoplanarPour:
        """The pour's clearances and fence, used on the layers the stackup pours."""
    def with_poured_feeds(self) -> ViaConfig:
        """A copy with ground poured round the traces on the entry and exit layers."""
    def with_poured_signal_layers(self) -> ViaConfig:
        """A copy with ground poured round the traces on every signal layer."""
    @property
    def return_vias(self) -> ReturnViaRing: ...
    @property
    def via_kind(self) -> Literal["through", "blind", "buried"]:
        """How the drill sits in the board."""
    @property
    def port_ohms(self) -> float:
        """Reference impedance of the ports: differential for a pair."""
    @property
    def trace_width_m(self) -> float:
        """Width of the entry trace as simulated: set, or solved for `trace_z0_ohms` with the 2D
        field solver (see `feed_solution`). The first call for a design can take a few seconds.
        Releases the GIL."""
    @property
    def trace_z0_ohms(self) -> float | None:
        """The impedance the entry trace's width is solved for (differential for a pair), or `None`
        if the width is fixed."""
    @property
    def exit_trace_width_m(self) -> float:
        """Width of the exit trace as simulated, like `trace_width_m`."""
    @property
    def exit_trace_z0_ohms(self) -> float | None:
        """The impedance the exit trace's width is solved for, or `None` if the width is fixed."""
    @property
    def entry_length_m(self) -> float:
        """Length of the top trace, from port 1 to the via."""
    @property
    def exit_length_m(self) -> float:
        """Length of the bottom trace, from the via to port 2."""
    @property
    def port_margin_m(self) -> float:
        """Board past each port."""
    @property
    def board_width_m(self) -> float: ...
    @property
    def air_padding_m(self) -> float: ...
    @property
    def resolution_m(self) -> float:
        """Cell size around the via, the traces and the ports."""
    @property
    def min_z_step_m(self) -> float:
        """Smallest cell height."""
    @property
    def f_max_hz(self) -> float:
        """Highest frequency of the pulse."""
    @property
    def duration_s(self) -> float:
        """Simulated time."""
    @property
    def is_differential(self) -> bool: ...
    @property
    def core_cutoff_hz(self) -> float:
        """Where the first mode between the inner planes starts to carry energy away from the
        via."""
    def barrel_centres(self) -> list[tuple[float, float]]:
        """Centre of each signal barrel."""
    def return_via_positions(self) -> list[tuple[float, float]]:
        """Centre of each return via. Solves the feed widths first (see `feed_solution`), as
        automatic placement keeps clear of the traces."""
    def return_via_angles_deg(self) -> list[float]:
        """Where the return vias sit round the `+` barrel, anticlockwise from `+x` (degrees): the
        angles given, or where automatic placement put them. Solves the feed widths first."""
    def fence_positions(self) -> list[tuple[float, float]]:
        """Centre of each stitching fence via, in the order of its rows. Solves the feed widths
        first, as the rows run beside the traces."""
    def fence_pitch_m(self) -> float | None:
        """The fence's centre-to-centre pitch, or `None` without a fence."""
    def stubs(self) -> list[ViaStub]:
        """The stubs the barrel leaves past the feed layers."""
    def feed_solution(self, end: Literal["entry", "exit"] = "entry") -> FeedSolution:
        """The feed trace at `end` from the 2D field solver: its own cross-section, with the pour
        as coplanar ground where that layer is poured. Kept once solved, so only the first call
        for a design takes time. Releases the GIL."""
    def feed_analytics(self) -> MicrostripAnalytics | CoupledMicrostripAnalytics:
        """The textbook formula for the top trace or pair at the width simulated (see
        `feed_solution`). It ignores the pour, so it can differ from `feed_solution` by a few
        ohms."""
    def core_analytics(self) -> CoaxAnalytics | DiffCoaxAnalytics | None:
        """The via between the inner planes as a long line, from a 2D boundary-element solution, or
        `None` for a single via that crosses fewer than two planes."""
    def param_bounds(self, param: str, *, layer: int | None = None) -> tuple[float, float]:
        """Valid `(lo, hi)` bounds (metres) for a geometric parameter on this config. With `layer`,
        `"antipad_diameter_m"` and `"pad_diameter_m"` are those of one copper layer. `"thickness_m"` is that
        of one dielectric and always needs its `layer`. `"trace_gap_m"` and `"exit_trace_gap_m"` are those of a pair."""
    def with_size(self, param: str, value_m: float, *, layer: int | None = None) -> ViaConfig:
        """A copy with one size changed and all others as they are, by its name in `param_bounds`. A trace keeps its
        width when its gap changes. The gap at the entry is that of both traces until the exit has its own."""
    def tdr_path(self) -> list[TdrSection]:
        """The path from port 1 to port 2, with the feeds' velocities from the 2D solve (see
        `feed_solution`), for `em_lab.rf_math.tdr_profile`. Every via has five sections: the entry
        trace, the transition over its pad or dogbone, the core down the barrel to the exit layer,
        and the transition and trace there."""
    def build(self) -> ContinuousScene:
        """The board, with lumped ports `port1` and `port2` (or `port1_p`, `port1_n`, ... for a
        pair). The traces run along x, and the bottom trace is at `z = 0`. Solves the feed widths
        for `trace_z0_ohms` first."""
    def mesher(self) -> Mesher:
        """The mesher that `mesh` and `simulate` use, for the shapes of `build()`."""
    def mesh(self) -> tuple[ContinuousScene, DiscreteScene, MeshReport]: ...
    def __eq__(self, other: object, /) -> bool: ...


class Via3dSimulation:
    """A `ViaConfig` on the GPU. Call `run`, or `step` it yourself, also through `simulation`, and
    read `results`.

    For `asyncio`, use `await asyncio.to_thread(sim.run)`, or `step_nonblocking` in a loop. While a
    method of this class or of `simulation` runs, using either from another thread raises
    `RuntimeError`.
    """

    def __new__(
        cls,
        stream: GpuStream,
        config: ViaConfig,
        *,
        scene: ContinuousScene | None = None,
        mesher: Mesher | None = None,
    ) -> Via3dSimulation:
        """Meshes the design and bakes it onto `stream`. `scene` and `mesher` are as in
        `simulate`. Releases the GIL."""
    @property
    def config(self) -> ViaConfig: ...
    @property
    def scene(self) -> ContinuousScene: ...
    @property
    def discrete(self) -> DiscreteScene:
        """The meshed scene. Changing it does not change the simulation."""
    @property
    def mesh(self) -> MeshReport: ...
    @property
    def simulation(self) -> Simulation:
        """The simulation that `step` and `run` advance."""
    @property
    def total_steps(self) -> int:
        """Steps for the pulse to pass and its reflections to die down."""
    @property
    def sources(self) -> list[SourceHandle]:
        """The driven sources."""
    @property
    def probes(self) -> list[ProbeHandle]:
        """The probes that `results` needs a sample of after every step."""
    def source_updates(self, step: int) -> list[tuple[SourceHandle, float]]:
        """The value of each source during `step`, for `Simulation.update_sources`."""
    def step(self, steps: int) -> None:
        """Queues `steps` steps with their source updates and probe samples. Releases the GIL, and
        blocks while the GPU is too far behind."""
    def step_nonblocking(self, max_steps: int) -> int:
        """Queues as many of `max_steps` as fit without blocking, and returns how many."""
    def flush_probes(self) -> list[ProbeTicket]:
        """Starts reading back the samples that do not fill a batch yet, and returns a ticket per
        probe. Full batches from before may still be on their way: call `ProbeHandle.wait_history`
        on each of `probes`, or poll `results().complete` at the end of the run."""
    def reset(self) -> None:
        """Clears the fields and probe histories, ready for step 0."""
    def results(self) -> Via3dResults:
        """The results so far, from the samples that have been read back. Does not wait."""
    def run(self) -> Via3dResults:
        """Runs the remaining steps, waits for every sample and returns the results. Releases the
        GIL."""


class Via3dResults:
    """What the ports and the probes in the via's core measured. Voltages, currents and impedances
    are differential for a pair. Fields that need the whole run are `None` until it is
    `complete`."""

    @property
    def complete(self) -> bool:
        """Whether the run is over and every sample has been read back."""
    @property
    def steps_completed(self) -> int: ...
    @property
    def total_steps(self) -> int: ...
    @property
    def dt_s(self) -> float: ...
    @property
    def time_s(self) -> NDArray[np.float64]:
        """Time of each port sample: 0 when the centre of the pulse enters port 1."""
    @property
    def v1(self) -> NDArray[np.float64]: ...
    @property
    def i1(self) -> NDArray[np.float64]: ...
    @property
    def v2(self) -> NDArray[np.float64]: ...
    @property
    def i2(self) -> NDArray[np.float64]: ...
    @property
    def incident(self) -> NDArray[np.float64]:
        """The wave sent into port 1."""
    @property
    def reflected(self) -> NDArray[np.float64]:
        """The wave that came back from it."""
    @property
    def tdr(self) -> TdrProfile | None:
        """Impedance along the path from port 1 to port 2, with a region per section."""
    @property
    def freqs_hz(self) -> NDArray[np.float64] | None:
        """Frequencies of `s11` and `s21`."""
    @property
    def s11(self) -> NDArray[np.complex128] | None: ...
    @property
    def s21(self) -> NDArray[np.complex128] | None: ...
    @property
    def z_ref_ohms(self) -> float | None:
        """Reference impedance of the S-parameters: the config's `port_ohms`."""
    @property
    def core_z0_ohms(self) -> float | None:
        """Impedance of the via's core, from voltages and currents on two planes inside it: the
        median of `core_z0_curve`. Also `None` if the core has no probes or is too short to
        measure."""
    @property
    def core_z0_curve(self) -> tuple[NDArray[np.float64], NDArray[np.float64]] | None:
        """`(freqs_hz, z0_ohms)` in the band where the two planes resolve it."""
    @property
    def tail_pct_of_peak(self) -> float | None:
        """Largest port voltage in the last tenth of the run, in percent of the peak. If it is more
        than a few percent, raise `duration_s`."""


def simulate(
    context: GpuContext,
    config: ViaConfig,
    *,
    scene: ContinuousScene | None = None,
    mesher: Mesher | None = None,
) -> Via3dResults:
    """Meshes, bakes and runs a via. Releases the GIL.

    Pass `scene` to simulate your own version of `config.build()`, with shapes added or carved away.
    The results still take the pulse, the reference impedance and the sections of the TDR path from
    `config`, so it has to match where the ports, traces and planes are. `mesher` replaces `config.mesher()`, for
    example to refine around an added shape."""

def optimise(
    context: GpuContext,
    config: ViaConfig,
    *,
    target_ohms: float | None = None,
    tune: Sequence[ViaTunable] | None = None,
    max_runs: int = 10,
) -> tuple[ViaConfig, Via3dResults]:
    """Tunes the trace widths and the via's body together for a TDR trace that is flat at
    `target_ohms`, and returns `(best_config, best_results)`. Releases the GIL, and stops on Ctrl-C.

    The target is `config.port_ohms` unless given, and becomes the `port_ohms` of the design
    returned. The body is the distance of the return vias, the antipads and a pair's pitch. Everything
    else, such as the drill, the stackup and the mesh, stays as it is.

    `tune` names what to change instead, and all else stays. It can also have `"pad_diameter_m"`,
    `"drill_diameter_m"`, `"return_via_diameter_m"`, `("antipad_diameter_m", layer)` and
    `("pad_diameter_m", layer)` for those of one copper layer, and `("thickness_m", layer)` for the height
    of one dielectric. Traces that are tuned or that have a `trace_z0_ohms` are fitted to that height. Each
    size of the body takes a run of its own. A pair's traces can be tuned by their gap in place of their width, each on its own: `"trace_gap_m"` is that of the
    entry, and `"exit_trace_gap_m"` that of the exit.

    It simulates `config`, then a first guess from the solver of `em_lab.via_25d`, and learns from
    each run what to try next. That is at most `max_runs` runs after the first, at least one, and
    fewer if it converges. If none of them beats `config`, that is the design returned.

    The mesh shifts the impedance, so simulate the design returned with a finer `resolution_m` before
    trusting it."""
