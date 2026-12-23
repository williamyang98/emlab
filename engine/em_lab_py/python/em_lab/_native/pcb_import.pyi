from __future__ import annotations

from collections.abc import Mapping
from os import PathLike
from typing import Any
import numpy as np
from numpy.typing import NDArray

from .ec_fdtd_3d import ContinuousScene, SceneId
from .gpu import GpuContext
from .pcb_stackup import PcbStackup
from .rf_math import TdrProfile

class PcbBoard:
    @staticmethod
    def from_json(json: str) -> PcbBoard: ...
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

class CrossSectionConfig:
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
    @property
    def target_z0_ohms(self) -> float | None: ...
    @property
    def f_max_hz(self) -> float: ...
    @property
    def ends(self) -> tuple[str, str] | None: ...
    @property
    def reference_nets(self) -> list[str] | None:
        """The nets that count as ground. `None` takes those of `PcbBoard.reference_nets()`. Other
        nets with a plane float: they carry no net charge or return current."""
    @property
    def range_m(self) -> tuple[float, float] | None:
        """The stretch to profile, as distances along the first trace, to which vias add nothing. `None`
        takes all of it."""
    @property
    def branches(self) -> bool:
        """Counts branches as open stubs, and the pads on the way as capacitance. Without it, the profile is
        that of the traces alone."""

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
    def pair_gap_m(self) -> float | None: ...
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
    def antipad_radius_m(self) -> float: ...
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
    config: CrossSectionConfig | None = None,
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
    config: CrossSectionConfig | None = None,
) -> SliceResult: ...

def analyze_trace(
    board: PcbBoard,
    net: str,
    config: CrossSectionConfig | None = None,
) -> TraceProfileResults: ...

def analyze_differential_pair(
    board: PcbBoard,
    net_p: str,
    net_n: str,
    config: CrossSectionConfig | None = None,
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
        config: CrossSectionConfig | None = None,
    ) -> TraceSetup: ...
    @staticmethod
    def differential(
        board: PcbBoard,
        net_p: str,
        net_n: str,
        config: CrossSectionConfig | None = None,
    ) -> TraceSetup: ...
    def between_ports(self) -> TraceSetup:
        """The same traces between the first and the last place where a port of the 3D simulation fits:
        on bare trace, with ground above or below it."""
    @property
    def nets(self) -> list[str]: ...
    @property
    def port_ohms(self) -> float:
        """Impedance of the ports, of a pair the differential one."""
    @property
    def config(self) -> CrossSectionConfig: ...
    def profile(self) -> TraceProfileResults:
        """The 2.5D profile."""
    def simulate(
        self,
        context: GpuContext,
        *,
        resolution_m: float | None = None,
        margin_m: float | None = None,
    ) -> Trace3dResults:
        """Simulates the traces in 3D, which can take minutes. `CrossSectionConfig.branches` says whether they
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
