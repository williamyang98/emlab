"""Type stubs for the compiled `em_lab._native.line_design`. Lengths are in metres."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal, TypeAlias

from .pcb_stackup import PcbStackup
from .rf_math import (
    CoupledMicrostripAnalytics,
    CoupledStriplineAnalytics,
    MicrostripAnalytics,
    StriplineAnalytics,
)

Excitation: TypeAlias = Literal["modal", "odd", "even"]

LinePreset: TypeAlias = Literal[
    "microstrip_single",
    "microstrip_differential",
    "microstrip_coplanar_single",
    "microstrip_coplanar_differential",
    "stripline_single",
    "stripline_differential",
    "stripline_coplanar_single",
    "stripline_coplanar_differential",
    "microstrip_broadside_pair",
    "microstrip_broadside_mirrored_pair",
    "microstrip_broadside_coplanar_pair",
    "microstrip_broadside_mirrored_coplanar_pair",
    "stripline_broadside_pair",
    "stripline_broadside_mirrored_pair",
    "stripline_broadside_coplanar_pair",
    "stripline_broadside_mirrored_coplanar_pair",
    "flex_differential",
]


class GuardStitchingVias:
    """Ground vias along the guards, `inset_from_edge_m` in from the edge that faces the signal."""

    def __new__(
        cls, pitch_m: float, via_radius_m: float, inset_from_edge_m: float
    ) -> GuardStitchingVias: ...
    @property
    def pitch_m(self) -> float: ...
    @property
    def via_radius_m(self) -> float: ...
    @property
    def inset_from_edge_m(self) -> float: ...
    def __eq__(self, other: object, /) -> bool: ...


class CoplanarGuard:
    """Ground copper on the signal layer, on both sides of the trace or pair."""

    def __new__(
        cls,
        gap_m: float,
        guard_width_m: float | None = None,
        stitching: GuardStitchingVias | None = None,
    ) -> CoplanarGuard:
        """`gap_m` away from the signal, and `guard_width_m` wide or (`None`) to the board's
        edge, both at the bottom of the copper. The sides slope like the trace's. Only the 3D
        solver has the `stitching` vias: in 2D, guards are at ground all along the line. Without
        vias, guards float in 3D, and the impedance is some percent higher. On a hatched plane, a
        strip of ground links the vias of each guard, in both solvers."""
    @property
    def gap_m(self) -> float: ...
    @property
    def guard_width_m(self) -> float | None: ...
    @property
    def stitching(self) -> GuardStitchingVias | None: ...
    def __eq__(self, other: object, /) -> bool: ...


class PlaneHatch:
    """The pattern of a hatched plane: bars with square openings between them, as on flexible boards."""

    def __new__(
        cls, bar_m: float, gap_m: float, angle_deg: float = 45.0, shift_m: float = 0.0
    ) -> PlaneHatch:
        """Bars of `bar_m` with `gap_m` between their edges, at 45 or 0 degrees to the line. `shift_m`
        moves the trace sideways from where bars cross. A pair has to stay centred, so that its two
        traces are alike."""
    @property
    def bar_m(self) -> float: ...
    @property
    def gap_m(self) -> float: ...
    @property
    def angle_deg(self) -> float: ...
    @property
    def shift_m(self) -> float: ...
    @property
    def copper_share(self) -> float:
        """The part of the plane that is copper. It doesn't set the impedance: a finer hatch with the
        same share is closer to solid copper."""
    def __eq__(self, other: object, /) -> bool: ...


class Settings2d:
    """Cells and margins of the 2D solver. Immutable."""

    def __new__(
        cls,
        *,
        resolution_m: float = ...,
        max_cell_m: float = ...,
        max_ratio: float = ...,
        air_below_m: float = ...,
        air_above_m: float = ...,
        side_margin_m: float = ...,
    ) -> Settings2d:
        """Fields left out fit a trace about 0.8 mm above its plane."""
    def replace(
        self,
        *,
        resolution_m: float = ...,
        max_cell_m: float = ...,
        max_ratio: float = ...,
        air_below_m: float = ...,
        air_above_m: float = ...,
        side_margin_m: float = ...,
    ) -> Settings2d:
        """A copy with the given fields changed."""
    @property
    def resolution_m(self) -> float:
        """Cell size around the traces. Scale it, and `side_margin_m` and `air_above_m`, with
        the geometry."""
    @property
    def max_cell_m(self) -> float:
        """Largest cell, far from the traces."""
    @property
    def max_ratio(self) -> float:
        """How much larger a cell can be than the one beside it."""
    @property
    def air_below_m(self) -> float: ...
    @property
    def air_above_m(self) -> float: ...
    @property
    def side_margin_m(self) -> float:
        """Board and air beside the outermost conductor."""
    def __eq__(self, other: object, /) -> bool: ...


class Settings3d:
    """Cells, pulse and margins of a 3D run. Immutable."""

    def __new__(
        cls,
        *,
        resolution_m: float = ...,
        excitation: Excitation = ...,
        pml_cells: Sequence[int] = ...,
        max_reflections: float = ...,
        f_max_hz: float | None = ...,
        air_below_m: float | None = ...,
        air_above_m: float | None = ...,
        side_margin_m: float | None = ...,
        launch_x_m: float | None = ...,
        port1_from_launch_m: float | None = ...,
        port_separation_m: float | None = ...,
        board_past_port2_m: float | None = ...,
        loop_margin_across_m: float | None = ...,
        loop_margin_above_m: float | None = ...,
    ) -> Settings3d:
        """- `resolution_m` should put a few cells across the trace and the dielectric below it.
        - `excitation` is what drives a pair: one trace (`'modal'`, the default, which measures both
          modes), both traces against each other (`'odd'`) or both alike (`'even'`).
        - `max_reflections` is how many round trips along the line a pair is simulated for after the
          pulse.
        - The others follow from the board and the cells while they are `None`, also when those
          change. The bandwidth `f_max_hz` and `port1_from_launch_m` come from the board, so finer
          cells measure the same thing. `transmission_line_3d.run_settings()` gives their values.
        """
    def replace(
        self,
        *,
        resolution_m: float = ...,
        excitation: Excitation = ...,
        pml_cells: Sequence[int] = ...,
        max_reflections: float = ...,
        f_max_hz: float | None = ...,
        air_below_m: float | None = ...,
        air_above_m: float | None = ...,
        side_margin_m: float | None = ...,
        launch_x_m: float | None = ...,
        port1_from_launch_m: float | None = ...,
        port_separation_m: float | None = ...,
        board_past_port2_m: float | None = ...,
        loop_margin_across_m: float | None = ...,
        loop_margin_above_m: float | None = ...,
    ) -> Settings3d:
        """A copy with the given fields changed."""
    @property
    def resolution_m(self) -> float:
        """Cell size around the traces and through the dielectrics."""
    @property
    def excitation(self) -> Excitation:
        """What drives a pair. A single trace doesn't use it."""
    @property
    def pml_cells(self) -> tuple[int, int, int]:
        """Cells of absorbing boundary at each end of the x, y and z axes."""
    @property
    def max_reflections(self) -> float:
        """Round trips along the line that a pair is simulated for after the pulse."""
    @property
    def f_max_hz(self) -> float | None:
        """Highest frequency of the pulse."""
    @property
    def air_below_m(self) -> float | None: ...
    @property
    def air_above_m(self) -> float | None: ...
    @property
    def side_margin_m(self) -> float | None:
        """Board beside the outermost conductor."""
    @property
    def launch_x_m(self) -> float | None:
        """Distance from the board's edge to the source."""
    @property
    def port1_from_launch_m(self) -> float | None: ...
    @property
    def port_separation_m(self) -> float | None: ...
    @property
    def board_past_port2_m(self) -> float | None: ...
    @property
    def loop_margin_across_m(self) -> float | None:
        """Clearance of the current loops beside each trace."""
    @property
    def loop_margin_above_m(self) -> float | None: ...
    def __eq__(self, other: object, /) -> bool: ...


class LineConfig:
    """A straight trace or differential pair on a `PcbStackup`, for the 2D and the 3D solver. Immutable,
    and always valid: an impossible geometry raises `ValueError` when it is made."""

    def __new__(
        cls,
        *,
        label: str = ...,
        stackup: PcbStackup = ...,
        signal_layer_index: int = ...,
        width_m: float = ...,
        gap_m: float | None = ...,
        etch_angle_deg: float = ...,
        top_width_m: float = ...,
        coplanar_guard: CoplanarGuard | None = ...,
        broadside_offset_m: float | None = ...,
        hatch_below: PlaneHatch | None = ...,
        hatch_above: PlaneHatch | None = ...,
        copper_roughness_m: float | None = ...,
        settings_2d: Settings2d = ...,
        settings_3d: Settings3d = ...,
    ) -> LineConfig:
        """Fields left out are those of a bare 50 ohm microstrip: a 1.48 mm trace on 0.8 mm of FR-4
        over ground. `from_preset()` has other lines to start from.

        - `signal_layer_index` picks the layer of `stackup` with the trace. Left out, it moves to
          the first signal layer if the current layer is not one in a new `stackup`.
        - `width_m` is the width at the bottom of each trace, and `gap_m` the space between the two
          traces of a differential pair (`None` for a single trace).
        - `etch_angle_deg` (90 for a rectangular trace) or `top_width_m`, not both, sets the sides
          of the trace.
        - `broadside_offset_m` puts the same copper on both of the two signal layers that `stackup`
          must have, with no plane between them, and moves the lower one that far sideways. One
          trace per layer makes a pair, `+` above `-`. A pair on each layer (with `gap_m`) is
          mirrored, so that opposite polarities face each other. Planes are then optional, and
          unless you give `settings_2d`, a side without one gets enough air.
          `to_broadside()` adds the second layer for you.
        - `hatch_below` and `hatch_above` make the plane right below or above the traces a grid of
          bars. Two hatched planes need the same pitch and angle. Both solvers do that.
        - `copper_roughness_m` gives the copper the loss of real copper. It is Rz, as in data sheets
          of foils: 0 is smooth copper, 2 to 4 µm low-profile foil, and `None` no loss.
          The dielectrics lose as much as the `loss_tangent` of their layers says.
        - `settings_2d` and `settings_3d` are how each solver is to solve the line. The 3D solver
          only takes broadside traces that are right above each other, with one trace per layer and
          the same layers above and below them.
        """
    def replace(
        self,
        *,
        label: str = ...,
        stackup: PcbStackup = ...,
        signal_layer_index: int = ...,
        width_m: float = ...,
        gap_m: float | None = ...,
        etch_angle_deg: float = ...,
        top_width_m: float = ...,
        coplanar_guard: CoplanarGuard | None = ...,
        broadside_offset_m: float | None = ...,
        hatch_below: PlaneHatch | None = ...,
        hatch_above: PlaneHatch | None = ...,
        copper_roughness_m: float | None = ...,
        settings_2d: Settings2d = ...,
        settings_3d: Settings3d = ...,
    ) -> LineConfig:
        """A copy with the given fields changed."""
    def to_broadside(self, offset_m: float = 0.0) -> LineConfig:
        """A copy with broadside traces, and a second signal layer for them if `stackup` has only
        one. Between planes, that goes above the lower plane. Otherwise it replaces the plane
        below."""
    def without_broadside(self) -> LineConfig:
        """A copy with only the upper layer's traces of broadside ones. The lower signal layer
        becomes ground."""
    @staticmethod
    def from_preset(name: LinePreset) -> LineConfig:
        """The preset called `name`, as in `presets()`."""
    @staticmethod
    def presets() -> dict[LinePreset, LineConfig]:
        """The common structures on a typical FR-4 board by name, the same as in the app. Each is
        close to 50 ohm, or 100 ohm for a pair. Only broadside mirrored pairs are close to 50 ohm
        too, because each of their nets has two traces. All have etched sides, dielectrics with the
        loss of FR-4 and smooth copper, and the microstrips lie under solder mask. The last one
        is a pair on a flexible board of polyimide. The 3D solver takes all but the broadside mirrored
        ones."""
    @staticmethod
    def microstrip_50ohm_fr4() -> LineConfig:
        """A trace of copper as thick as a cell of 0.2 mm, on 0.8 mm of FR-4."""
    @staticmethod
    def diff_microstrip_100ohm_fr4() -> LineConfig:
        """A pair of copper without thickness, on 0.9 mm of FR-4."""
    @staticmethod
    def stripline_50ohm_fr4() -> LineConfig:
        """A trace in the middle of 1.6 mm of FR-4."""
    @staticmethod
    def diff_stripline_100ohm_fr4() -> LineConfig:
        """A pair in the middle of 1.6 mm of FR-4."""
    @staticmethod
    def gcpw_50ohm_fr4() -> LineConfig:
        """A grounded coplanar waveguide with stitching vias."""
    @staticmethod
    def four_layer_microstrip_50ohm() -> LineConfig:
        """A trace on the top layer of a 4-layer board."""
    @property
    def label(self) -> str: ...
    @property
    def stackup(self) -> PcbStackup: ...
    @property
    def signal_layer_index(self) -> int: ...
    @property
    def width_m(self) -> float:
        """Width at the bottom of each trace."""
    @property
    def gap_m(self) -> float | None:
        """Edge-to-edge gap of a differential pair, or `None` for a single trace."""
    @property
    def etch_angle_deg(self) -> float:
        """Angle of the trace's sides to the board: 90 for a rectangular trace."""
    @property
    def top_width_m(self) -> float:
        """Width at the top of each trace."""
    @property
    def coplanar_guard(self) -> CoplanarGuard | None: ...
    @property
    def broadside_offset_m(self) -> float | None:
        """How far the lower of two broadside layers is moved sideways, or `None` without broadside
        traces."""
    @property
    def hatch_below(self) -> PlaneHatch | None:
        """The pattern of the plane right below the traces, or `None` if it is solid."""
    @property
    def hatch_above(self) -> PlaneHatch | None:
        """The pattern of the plane right above the traces, like `hatch_below`."""
    @property
    def copper_roughness_m(self) -> float | None:
        """Roughness of the copper of the traces and the ground: Rz, as in data sheets of foils. 0 is
        smooth copper, which still has a loss from its skin effect, and `None` is copper without any
        loss. In 3D, the loss takes another simulation, see `transmission_line_3d.simulate`."""
    @property
    def settings_2d(self) -> Settings2d: ...
    @property
    def settings_3d(self) -> Settings3d: ...
    @property
    def has_ground(self) -> bool:
        """Whether any conductor is ground. Only broadside traces can do without, and then have no
        even or common mode."""
    @property
    def is_coupled(self) -> bool:
        """Whether this is a differential pair, on one layer or broadside."""
    @property
    def is_stripline(self) -> bool:
        """Whether the signal runs between two planes."""
    def analytics(
        self,
    ) -> (
        MicrostripAnalytics
        | CoupledMicrostripAnalytics
        | StriplineAnalytics
        | CoupledStriplineAnalytics
        | None
    ):
        """The textbook formula for this line, or `None` if none covers it: coplanar guards,
        hatched planes, broadside traces, a covered microstrip, or a pair that is not centred between its planes. It takes the trace as
        rectangular and `width_m` wide, whatever its etch."""
    def __eq__(self, other: object, /) -> bool: ...
