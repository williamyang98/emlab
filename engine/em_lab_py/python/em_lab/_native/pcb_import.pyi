from __future__ import annotations

from collections.abc import Mapping, Sequence
from os import PathLike
from typing import Any, Literal
import numpy as np
from numpy.typing import NDArray

from .ec_fdtd_3d import ContinuousScene, SceneId
from .gpu import GpuContext
from .pcb_stackup import PcbStackup
from .rf_math import TdrProfile
from .via_25d import Via25dConfig

class Elements:
    """The pieces that a board is made of, found without knowing which trace is asked for.

    `print` it for one line for each, in millimetres, and last what is nearly one and why not."""

    def to_json(self) -> str:
        """All of them in metres, with their outlines."""

class Patterns:
    """What belongs together on a board by its shape, found without knowing which trace is asked for. It has the pairs
    so far.

    `print` it for one line for each pair and each stretch of it, in millimetres, and last what is nearly one and why
    not."""

    @property
    def pairs(self) -> list[tuple[str, str]]:
        """The nets of each pair, the positive one first if their names say which it is."""
    def pair_of(self, net: str) -> tuple[str, str] | None:
        """The pair that `net` is one of, as in `pairs`."""
    def to_json(self) -> str:
        """All of them in metres, with the trace segments of `PcbBoard.elements()` that they were made from."""

class Route:
    """The way of a signal from port 1 to port 2, with all that it meets in order.

    `print` it for one line for each thing and each port, in millimetres and degrees."""

    @property
    def length_m(self) -> float:
        """From port 1 to port 2, with the height of the vias."""
    @property
    def partner_longer_m(self) -> float | None:
        """How much longer the second trace of a pair is than the first. `None` for a single trace."""
    @property
    def stops(
        self,
    ) -> list[tuple[Literal["via", "bend", "width", "pad", "branch", "opening"], tuple[float, float]]]:
        """What the signal meets, in its order: its kind, and from where to where from port 1 (metres)."""
    def to_json(self) -> str:
        """All of it in metres and radians."""

class Structures:
    """What a trace is solved as from port 1 to port 2, with the elements of the board that each part was made from.

    `print` it for each as a tree, in millimetres, and then what no structure has."""

    @property
    def all(self) -> list[tuple[Literal["line", "transition", "pad", "branch", "gap"], tuple[float, float]]]:
        """Each in the order of the signal: its kind, and from where to where from port 1 (metres)."""
    @property
    def rest(self) -> list[tuple[Literal["trace", "area", "via", "plane", "opening"], str]]:
        """What no structure has, and why: openings that the trace goes over, and copper of its nets."""
    def to_json(self) -> str:
        """All of it in metres, with the numbers of the elements in `PcbBoard.elements()`."""

class PcbBoard:
    @staticmethod
    def from_json(json: str) -> PcbBoard: ...
    @staticmethod
    def from_kicad_pcb(
        path: str | PathLike[str],
        stackup: PcbStackup | None = None,
        *,
        keep_readable: bool = False,
    ) -> PcbBoard:
        """
        Loads a KiCad board file (`.kicad_pcb`), with its stackup and nets.

        Zones have the copper that they were saved with, so fill them in KiCad first. `import_problems` says if some
        have none. With `keep_readable`, holes without a valid diameter are listed there too, and don't raise
        `ValueError`.
        """
    @staticmethod
    def from_gerber_dir(
        dir: str | PathLike[str],
        stackup: PcbStackup | None = None,
        *,
        keep_readable: bool = False,
    ) -> PcbBoard: ...
    @staticmethod
    def from_gerber_bundle(
        files: Mapping[str, str],
        stackup: PcbStackup | None = None,
        *,
        keep_readable: bool = False,
    ) -> PcbBoard: ...
    def to_json(self) -> str: ...
    @staticmethod
    def demo_4layer_single_ended() -> PcbBoard: ...
    @staticmethod
    def demo_4layer_differential() -> PcbBoard: ...
    def net_pins(self, net: str) -> list[str]: ...
    def reference_nets(self) -> list[str]: ...
    def plane_nets(self) -> list[str]: ...
    def elements(self) -> Elements:
        """What each piece of copper is: trace segments, pads, vias, planes and the openings in them."""
    def patterns(self) -> Patterns:
        """What belongs together by its shape: the traces that run as a pair, found by how close they run and by their
        names."""
    @property
    def name(self) -> str: ...
    @property
    def layer_names(self) -> list[str]: ...
    @property
    def net_names(self) -> list[str]: ...
    @property
    def import_problems(self) -> list[str]: ...
    @property
    def drill_count(self) -> int: ...

class TraceConfig:
    """Which stretch of a trace is tested, over which ground, and against what. The profile and the 3D simulation both
    read it."""
    def __init__(self, **fields: Any) -> None: ...
    def replace(self, **changes: Any) -> TraceConfig: ...
    @property
    def ends(self) -> tuple[str, str] | None: ...
    @property
    def range_m(self) -> tuple[float, float] | None:
        """The stretch to profile, as distances along the first trace, to which vias add nothing. `None`
        takes all of it."""
    @property
    def reference_nets(self) -> list[str] | None:
        """The nets that count as ground. `None` takes those of `PcbBoard.reference_nets()`. Other
        nets with a plane float: they carry no net charge or return current."""
    @property
    def branches(self) -> bool:
        """Counts branches as open stubs, and the pads on the way as capacitance. Without it, the profile is
        that of the traces alone."""
    @property
    def target_z0_ohms(self) -> float | None: ...
    @property
    def f_max_hz(self) -> float: ...
    @property
    def tolerance(self) -> float:
        """How much of the impedance may change by ignoring what hardly matters, all at one place together: 0.01 for
        1 %. With 0, the default, everything is solved. `TracePlan.simplify` says what is ignored."""

class CrossSectionConfig:
    """How the cuts across a trace are placed, and solved in 2D."""
    def __init__(self, **fields: Any) -> None: ...
    def replace(self, **changes: Any) -> CrossSectionConfig: ...
    @property
    def half_width_m(self) -> float: ...
    @property
    def resolution_m(self) -> float: ...
    @property
    def max_cell_m(self) -> float: ...
    @property
    def air_margin_m(self) -> float: ...
    @property
    def sample_step_m(self) -> float: ...

class SliceResult:
    @property
    def distance_m(self) -> float: ...
    @property
    def pos(self) -> tuple[float, float]: ...
    @property
    def cut_dir(self) -> tuple[float, float]: ...
    @property
    def layer(self) -> int: ...
    @property
    def z0_ohms(self) -> float | None: ...
    @property
    def z_diff_ohms(self) -> float | None: ...
    @property
    def z_common_ohms(self) -> float | None: ...
    @property
    def primary_z_ohms(self) -> float: ...
    @property
    def eps_eff(self) -> float: ...
    @property
    def vp_m_s(self) -> float: ...
    @property
    def trace_width_m(self) -> float: ...
    @property
    def half_width_m(self) -> float:
        """How far the cut reaches to each side. Less than that of the config with ground close to the trace."""
    @property
    def pair_gap_m(self) -> float | None: ...
    @property
    def borrowed_ground(self) -> str | None:
        """The net that stands in for ground where a single trace has none above or below, and another signal is closer
        than any ground. The impedance reads too low there."""
    @property
    def length_m(self) -> float: ...

class PathCoverage:
    @property
    def ends(self) -> tuple[str | None, str | None]: ...
    @property
    def other_pins(self) -> list[str]: ...
    @property
    def unconnected_pins(self) -> list[str]: ...
    @property
    def branch_length_m(self) -> float: ...
    @property
    def across_copper_m(self) -> float: ...

class ViaJumpResult:
    @property
    def distance_m(self) -> float: ...
    @property
    def length_m(self) -> float: ...
    @property
    def center(self) -> tuple[float, float]: ...
    @property
    def entry_layer(self) -> int: ...
    @property
    def exit_layer(self) -> int: ...
    @property
    def drill_diameter_m(self) -> float: ...
    @property
    def pad_diameter_m(self) -> float: ...
    @property
    def antipad_diameter_m(self) -> float: ...
    @property
    def return_via_count(self) -> int: ...
    @property
    def core_z_ohms(self) -> float:
        """Impedance of its barrel alone."""
    @property
    def z0_ohms(self) -> float:
        """Impedance of the whole via, from the inductance and capacitance of all its parts. A pulse sees less
        of it, the shorter the via is."""
    @property
    def via_pitch_m(self) -> float | None: ...
    @property
    def pair_coupling_f(self) -> tuple[float, float]:
        """Capacitance between the two sides of a pair on the entry and on the exit layer: from each pad to
        the other pad and trace. 0 if single-ended."""

class PlaneGapResult:
    """A gap in the plane that a trace goes over. The return current has to go round it."""

    @property
    def layer(self) -> int:
        """Stackup row of the plane."""
    @property
    def range_m(self) -> tuple[float, float]:
        """From where to where along the path."""
    @property
    def at(self) -> tuple[float, float]:
        """Middle of the trace over it, on the board."""
    @property
    def z0_ohms(self) -> float:
        """Impedance of a line as long as the gap with the same inductance and capacitance. A pulse sees less of it,
        the shorter the gap is."""
    @property
    def inductance_h(self) -> float:
        """What the detour adds, compared with a plane without the gap."""
    @property
    def ground_vias(self) -> int:
        """Ground vias near it that take part of the current past it on the next plane."""
    @property
    def cells(self) -> list[tuple[float, float]]:
        """Its area as squares: their middles on the board."""
    @property
    def cell_m(self) -> float:
        """Size of the squares."""

class StubResult:
    """A branch or a pad that loads the trace."""

    @property
    def net(self) -> str: ...
    @property
    def at(self) -> tuple[float, float]:
        """Where it is on the trace."""
    @property
    def layer(self) -> int: ...
    @property
    def distance_m(self) -> float:
        """Distance from port 1."""
    @property
    def length_m(self) -> float:
        """Length of its traces. 0 for a pad on the way."""
    @property
    def capacitance_f(self) -> float:
        """Its capacitance at low frequency, beyond that of the trace below a pad."""

class TraceProfileResults:
    @property
    def net_names(self) -> list[str]: ...
    @property
    def is_differential(self) -> bool: ...
    @property
    def target_z0_ohms(self) -> float: ...
    @property
    def total_length_m(self) -> float: ...
    @property
    def samples(self) -> list[SliceResult]: ...
    @property
    def coverage(self) -> list[PathCoverage]: ...
    @property
    def via_jumps(self) -> list[ViaJumpResult]: ...
    @property
    def stubs(self) -> list[StubResult]:
        """The branches and pads that load the trace, along the path."""
    @property
    def plane_gaps(self) -> list[PlaneGapResult]:
        """Gaps in the planes under a single trace. Their detours are in the TDR and the S-parameters, but not
        in the samples."""
    @property
    def mean_ohms(self) -> float:
        """The mean impedance of the trace by length, without its vias."""
    def share_within(self, tolerance: float, ohms: float | None = None) -> float:
        """The share of the trace's length, without its vias, whose impedance is within `tolerance` of `ohms`, or of
        `target_z0_ohms` without it. The share and `tolerance` are fractions. With `mean_ohms`, it says how even the
        impedance is, whatever the target."""
    @property
    def freqs_hz(self) -> NDArray[np.float64]: ...
    @property
    def s11(self) -> NDArray[np.complex128]: ...
    @property
    def s21(self) -> NDArray[np.complex128]: ...
    @property
    def tdr(self) -> TdrProfile: ...
    @property
    def tdr_time_ps(self) -> NDArray[np.float64]: ...
    @property
    def tdr_z_ohms(self) -> NDArray[np.float64]: ...
    @property
    def tdr_distance_mm(self) -> NDArray[np.float64]: ...
    @property
    def tdr_distance_z_ohms(self) -> NDArray[np.float64]: ...
    @property
    def caveats(self) -> list[str]: ...

def slice_single(
    board: PcbBoard,
    x_m: float,
    y_m: float,
    cut_dx: float,
    cut_dy: float,
    layer: int,
    net: str,
    cuts: CrossSectionConfig | None = None,
    *,
    reference_nets: list[str] | None = None,
) -> SliceResult: ...

def slice_differential(
    board: PcbBoard,
    x_m: float,
    y_m: float,
    cut_dx: float,
    cut_dy: float,
    layer: int,
    net_p: str,
    net_n: str,
    cuts: CrossSectionConfig | None = None,
    *,
    reference_nets: list[str] | None = None,
) -> SliceResult: ...

class CutCopper:
    """A piece of copper in a cut across a trace."""

    @property
    def layer(self) -> int:
        """Stackup row."""
    @property
    def net(self) -> str | None: ...
    @property
    def role(self) -> Literal["trace", "pad", "pour", "copper"]:
        """What it is on the board."""
    @property
    def part(self) -> Literal["signal", "partner", "ground", "floating", "other"]:
        """What it is to the trace. `partner` is the negative trace of a pair. `floating` is a plane that doesn't
        count as ground. `other` is at 0 V like ground: traces of other nets, and other legs of the same one."""
    @property
    def across_m(self) -> tuple[float, float]:
        """Where it starts and ends along the cut, from its middle."""

class CrossSectionPlan:
    """A cut across the trace, and the stretch of it that the cut stands for."""

    @property
    def distance_m(self) -> float:
        """Distance of the cut from port 1."""
    @property
    def range_m(self) -> tuple[float, float]:
        """Where the stretch starts and ends, in distance from port 1."""
    @property
    def pos(self) -> tuple[float, float]:
        """Middle of the trace, or between the two of a pair."""
    @property
    def cut_dir(self) -> tuple[float, float]:
        """Direction of the cut as a unit vector, straight across the trace."""
    @property
    def layer(self) -> int:
        """Stackup row of the trace."""
    @property
    def trace_width_m(self) -> float: ...
    @property
    def half_width_m(self) -> float:
        """How far the cut reaches to each side. Less than that of the config with ground close to the trace."""
    @property
    def pair_gap_m(self) -> float | None: ...
    @property
    def copper(self) -> list[CutCopper]:
        """All the copper in the cut."""
    @property
    def ground_above(self) -> int | None:
        """Stackup row of the closest ground straight above the trace."""
    @property
    def ground_below(self) -> int | None: ...
    def solve(self) -> SolvedCrossSection:
        """Solves this cut alone, for `TracePlan.cascade`."""

class ViaLayerPlan:
    """A copper layer at a via."""

    @property
    def layer(self) -> int:
        """Stackup row."""
    @property
    def is_drilled(self) -> bool:
        """The hole goes through it."""
    @property
    def has_pad(self) -> bool: ...
    @property
    def pad_diameter_m(self) -> float | None:
        """Diameter of the pad, if there is one."""
    @property
    def is_plane(self) -> bool:
        """The model takes it for a ground plane."""
    @property
    def ground_radius_m(self) -> float | None:
        """How far the ground stays from the via's centre: the radius of its antipad, or of the clearance beside
        the traces. `None` without ground around it."""
    @property
    def is_slot(self) -> bool:
        """The two vias of a pair share one opening in the ground, which is as wide between them as beside them."""

class ViaJumpPlan:
    """A via of the trace, or the two of a pair, as the 2.5D via solver gets it."""

    @property
    def distance_m(self) -> float:
        """Distance from port 1."""
    @property
    def range_m(self) -> tuple[float, float]: ...
    @property
    def length_m(self) -> float:
        """Height between the two trace layers."""
    @property
    def center(self) -> tuple[float, float]:
        """Its centre, or the middle of a pair."""
    @property
    def barrels(self) -> list[tuple[float, float]]: ...
    @property
    def via_pitch_m(self) -> float | None: ...
    @property
    def entry_layer(self) -> int: ...
    @property
    def exit_layer(self) -> int: ...
    @property
    def drill_diameter_m(self) -> float: ...
    @property
    def pad_diameter_m(self) -> float: ...
    @property
    def layers(self) -> list[ViaLayerPlan]:
        """Each copper layer of the board, from the top down."""
    @property
    def return_vias(self) -> list[tuple[float, float]]:
        """The ground vias that the model takes into account, closest first. Without any, it has
        `no_return_vias`."""
    @property
    def zone_radius_m(self) -> float:
        """The model stands for the traces up to this far from each barrel. No cuts are made there."""
    @property
    def model(self) -> Via25dConfig:
        """What the via solver gets, for `em_lab.via_25d.solve`. It goes from the top down, whichever way the signal
        goes."""
    def solve(self, model: Via25dConfig | None = None) -> SolvedViaJump:
        """Solves this via alone, for `TracePlan.cascade`. Another `model` shows what it would do to the trace."""

class LumpedPlan:
    """Something that loads the trace, but is no stretch of it."""

    @property
    def kind(self) -> Literal["pad", "branch", "plane_gap"]:
        """A gap in a plane changes the cross-sections over it."""
    @property
    def net(self) -> str: ...
    @property
    def at(self) -> tuple[float, float]:
        """Where it is on the trace."""
    @property
    def layer(self) -> int:
        """Stackup row: of the pad, of the start of the branch, or of the plane with the gap."""
    @property
    def trace_layer(self) -> int: ...
    @property
    def range_m(self) -> tuple[float, float]:
        """Distance from port 1. Only a gap has a length along the trace."""
    @property
    def branch_length_m(self) -> float:
        """Length of the traces of a branch."""
    def solve(self) -> SolvedLumped:
        """Solves this pad, branch or gap alone, for `TracePlan.cascade`. If the cuts are solved before it, the result
        is that of `TracePlan.solve`. Else it can differ in the last digits."""

class SolvedCrossSection:
    """The impedance of a cut."""

    @property
    def piece(self) -> CrossSectionPlan: ...
    @property
    def z0_ohms(self) -> float:
        """Of a pair, the differential one."""
    @property
    def z_common_ohms(self) -> float | None: ...
    @property
    def eps_eff(self) -> float: ...
    def replace(self, *, z0_ohms: float | None = None, eps_eff: float | None = None) -> SolvedCrossSection:
        """A copy with other values, to see what they do to the trace."""

class SolvedViaJump:
    """The model of a via with its values."""

    @property
    def piece(self) -> ViaJumpPlan: ...
    @property
    def model(self) -> Via25dConfig:
        """What was solved: that of `piece`, or another one in its place."""
    @property
    def core_z_ohms(self) -> float:
        """Impedance of its barrel alone."""
    @property
    def z0_ohms(self) -> float:
        """Impedance of the whole via, see `ViaJumpResult.z0_ohms`."""
    @property
    def pair_coupling_f(self) -> tuple[float, float]: ...
    @property
    def caveats(self) -> list[str]: ...

class SolvedLumped:
    """What a pad, branch or gap adds to the trace."""

    @property
    def piece(self) -> LumpedPlan: ...
    @property
    def capacitance_f(self) -> float | None:
        """Of a pad or a branch, at low frequency."""
    @property
    def inductance_h(self) -> float | None:
        """Of a gap."""

class Ignored:
    """Something that a `TracePlan` leaves out, as it hardly changes the impedance."""

    @property
    def name(self) -> str: ...
    @property
    def reason(self) -> str:
        """Such as "1.02 mm away, 0.2 %"."""
    @property
    def range_m(self) -> tuple[float, float]:
        """Distance from port 1, both the same for what is at one place."""
    @property
    def share(self) -> float:
        """About how much the impedance changes without it, relative to it. It says nothing about crosstalk, or for a
        pair about the common mode."""

class TracePlan:
    """What is solved to get the impedance of a trace or a pair, from port 1 to port 2. It is measured on the board
    without solving a field, so it is quick to make and to check."""

    @property
    def net_names(self) -> list[str]: ...
    @property
    def is_differential(self) -> bool: ...
    @property
    def port_ohms(self) -> float: ...
    @property
    def total_length_m(self) -> float: ...
    @property
    def coverage(self) -> list[PathCoverage]: ...
    @property
    def segments(self) -> list[CrossSectionPlan | ViaJumpPlan]:
        """The way of the signal, in its order. Each starts where the one before ends."""
    @property
    def cross_sections(self) -> list[CrossSectionPlan]:
        """The cuts among the segments."""
    @property
    def via_jumps(self) -> list[ViaJumpPlan]:
        """The vias among the segments."""
    @property
    def lumped(self) -> list[LumpedPlan]:
        """What loads the trace beside its way."""
    @property
    def caveats(self) -> list[str]: ...
    @property
    def ignored(self) -> list[Ignored] | None:
        """What is ignored, along the trace. `None` before `simplify`."""
    def simplify(self) -> TracePlan:
        """The plan without what changes the impedance by less than `TraceConfig.tolerance`. Each cut is solved twice
        for it. `solve` does it by itself."""
    def solve(self) -> TraceProfileResults:
        """Solves all of it and joins the results, like `analyze_trace`."""
    def cascade(
        self, solved: Sequence[SolvedCrossSection | SolvedViaJump | SolvedLumped]
    ) -> TraceProfileResults:
        """Joins pieces of this plan that were solved one by one, in any order. Every segment has to be there. The
        lumped elements that are missing are left out of the trace."""

def plan_trace(
    board: PcbBoard,
    net: str,
    trace: TraceConfig | None = None,
    cuts: CrossSectionConfig | None = None,
) -> TracePlan:
    """Splits a trace into the places to solve, without solving them."""

def plan_differential_pair(
    board: PcbBoard,
    net_p: str,
    net_n: str,
    trace: TraceConfig | None = None,
    cuts: CrossSectionConfig | None = None,
) -> TracePlan: ...

def analyze_trace(
    board: PcbBoard,
    net: str,
    trace: TraceConfig | None = None,
    cuts: CrossSectionConfig | None = None,
) -> TraceProfileResults: ...

def analyze_differential_pair(
    board: PcbBoard,
    net_p: str,
    net_n: str,
    trace: TraceConfig | None = None,
    cuts: CrossSectionConfig | None = None,
) -> TraceProfileResults: ...

class BoardFdtdPort:
    def __init__(
        self,
        label: str,
        xy_m: tuple[float, float],
        signal_layer: str,
        reference_layer: str,
        width_m: float,
        impedance_ohms: float = 50.0,
        driven: bool = True,
        direction: tuple[float, float] | None = None,
    ) -> None: ...
    @property
    def label(self) -> str: ...
    @property
    def xy_m(self) -> tuple[float, float]: ...
    @property
    def signal_layer(self) -> str: ...
    @property
    def reference_layer(self) -> str: ...
    @property
    def width_m(self) -> float: ...
    @property
    def impedance_ohms(self) -> float: ...
    @property
    def driven(self) -> bool: ...
    @property
    def direction(self) -> tuple[float, float] | None:
        """Along the trace, for a port that is a flat sheet across it. Without it the port is a block."""

class BoardCrop3d:
    def __init__(
        self,
        x_range_m: tuple[float, float],
        y_range_m: tuple[float, float],
        *,
        copper_as_sheets: bool = True,
        include_dielectrics: bool = True,
        include_solder_mask: bool = False,
        ports: list[BoardFdtdPort] | None = None,
    ) -> None: ...
    @staticmethod
    def full_board(board: PcbBoard) -> BoardCrop3d: ...
    @staticmethod
    def around_net(
        board: PcbBoard,
        net: str,
        margin_m: float = 1.5e-3,
    ) -> BoardCrop3d: ...
    @property
    def x_range_m(self) -> tuple[float, float]: ...
    @property
    def y_range_m(self) -> tuple[float, float]: ...
    @property
    def copper_as_sheets(self) -> bool: ...
    @copper_as_sheets.setter
    def copper_as_sheets(self, value: bool) -> None: ...
    @property
    def include_dielectrics(self) -> bool: ...
    @include_dielectrics.setter
    def include_dielectrics(self, value: bool) -> None: ...
    @property
    def include_solder_mask(self) -> bool: ...
    @include_solder_mask.setter
    def include_solder_mask(self, value: bool) -> None: ...
    def add_port(self, port: BoardFdtdPort) -> None: ...

class BoardFdtdScene:
    @property
    def scene(self) -> ContinuousScene: ...
    @property
    def origin_xy_m(self) -> tuple[float, float]: ...
    @property
    def size_m(self) -> tuple[float, float, float]: ...
    @property
    def copper_op_count(self) -> int: ...
    @property
    def via_count(self) -> int: ...
    @property
    def port_ids(self) -> list[SceneId]: ...

def build_fdtd_scene(board: PcbBoard, crop: BoardCrop3d) -> BoardFdtdScene: ...

class TraceSetup:
    """A trace or a pair to test, from port 1 to port 2. The 2.5D profile and the 3D simulation both read
    it, so that their results can be compared."""

    @staticmethod
    def single_ended(
        board: PcbBoard,
        net: str,
        trace: TraceConfig | None = None,
    ) -> TraceSetup: ...
    @staticmethod
    def differential(
        board: PcbBoard,
        net_p: str,
        net_n: str,
        trace: TraceConfig | None = None,
    ) -> TraceSetup: ...
    def between_ports(self) -> TraceSetup:
        """The same traces between the first and the last place where a port of the 3D simulation fits:
        on bare trace, with ground above or below it."""
    def route(self) -> Route:
        """What the signal meets on its way."""
    def structures(self) -> Structures:
        """What the traces are solved as, and what each part of them was made from."""
    def port_places(self) -> list[tuple[tuple[float, float], bool, str]]:
        """All places along the whole trace for a port of the 3D simulation: from where to where along the first
        trace without its vias (metres), whether one fits there, and why or why not."""
    def move_port(self, port: Literal[1, 2], to_m: float) -> TraceSetup:
        """The same traces with a port at `to_m` along the whole first trace, without its vias. The other port stays.
        Raises `ValueError` where none fits, with the reason and the closest place."""
    @property
    def nets(self) -> list[str]: ...
    @property
    def port_ohms(self) -> float:
        """Impedance of the ports, of a pair the differential one."""
    @property
    def config(self) -> TraceConfig: ...
    def plan(self, cuts: CrossSectionConfig | None = None) -> TracePlan:
        """What the 2.5D profile solves, without solving it."""
    def profile(self, cuts: CrossSectionConfig | None = None) -> TraceProfileResults:
        """The 2.5D profile."""
    def simulate(
        self,
        context: GpuContext,
        *,
        resolution_m: float | None = None,
        margin_m: float | None = None,
    ) -> Trace3dResults:
        """Simulates the traces in 3D, which can take minutes. `TraceConfig.branches` says whether they
        have their branches and pads, as for the profile."""

class Trace3dResults:
    @property
    def tdr(self) -> TdrProfile: ...
    def compare(self, profile: TraceProfileResults) -> TdrDifference:
        """Compares the TDR curve of the profile of the same setup with this one, except for the rise
        time at each end. Raises `ValueError` if the trace is too short for that."""

class TdrDifference:
    """How far the 2.5D profile of a trace is from its 3D simulation."""

    @property
    def time_s(self) -> NDArray[np.float64]: ...
    @property
    def profile_ohms(self) -> NDArray[np.float64]: ...
    @property
    def simulated_ohms(self) -> NDArray[np.float64]: ...
    @property
    def worst(self) -> float:
        """The largest error of the profile, as a fraction of the simulated impedance."""
