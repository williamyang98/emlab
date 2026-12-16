"""Type stubs for the compiled `em_lab._native.via_3d`. Lengths are in metres."""

from __future__ import annotations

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
from .via_2d import CoaxAnalytics


class StitchingCage:
    """Ground vias around the signal via, between the two inner planes: `count` on a ring, or for a
    pair `count` on an arc around the outer side of each barrel."""

    def __new__(
        cls,
        count: int,
        cage_radius_m: float,
        rod_radius_m: float,
        angle_offset_rad: float = 0.0,
    ) -> StitchingCage:
        """`cage_radius_m` is from the centre of a signal barrel to the centres of its ground vias.
        `angle_offset_rad` turns a single via's ring."""
    def replace(
        self,
        *,
        count: int = ...,
        cage_radius_m: float = ...,
        rod_radius_m: float = ...,
        angle_offset_rad: float = ...,
    ) -> StitchingCage:
        """A copy with the given fields changed."""
    @property
    def count(self) -> int: ...
    @property
    def cage_radius_m(self) -> float: ...
    @property
    def rod_radius_m(self) -> float: ...
    @property
    def angle_offset_rad(self) -> float: ...
    def __eq__(self, other: object, /) -> bool: ...


class ViaConfig:
    """A via or differential via pair from a microstrip on the top signal layer to one on the
    bottom signal layer, through at least two planes. Immutable, and always valid: an impossible
    geometry raises `ValueError` when it is made."""

    def __new__(
        cls,
        *,
        stackup: PcbStackup = ...,
        via_pitch_m: float | None = ...,
        trace_gap_m: float | None = ...,
        barrel_radius_m: float = ...,
        pad_diameter_m: float = ...,
        pad_thickness_m: float = ...,
        antipad_radius_m: float = ...,
        stitching: StitchingCage | None = ...,
        port_ohms: float = ...,
        trace_width_m: float = ...,
        trace_z0_ohms: float = ...,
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
          `trace_z0_ohms` are then differential, and still 50 unless given.
        - `trace_width_m` sets the width of the traces, or `trace_z0_ohms`, not both, the impedance
          to choose it for.
        - `resolution_m` is the cell size around the via. The default of 0.05 mm puts 8 cells
          across the default barrel; 0.1 mm is much faster and still within about 10%.
        - `duration_s` has to be long enough for the reflections to die down: see
          `ViaResults.tail_pct_of_peak`.
        """
    def replace(
        self,
        *,
        stackup: PcbStackup = ...,
        via_pitch_m: float | None = ...,
        trace_gap_m: float | None = ...,
        barrel_radius_m: float = ...,
        pad_diameter_m: float = ...,
        pad_thickness_m: float = ...,
        antipad_radius_m: float = ...,
        stitching: StitchingCage | None = ...,
        port_ohms: float = ...,
        trace_width_m: float = ...,
        trace_z0_ohms: float = ...,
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
    @staticmethod
    def coax_4layer() -> ViaConfig:
        """A single via in a ring of eight ground vias."""
    @staticmethod
    def unstitched_4layer() -> ViaConfig:
        """A single via without ground vias."""
    @staticmethod
    def diff_coax_4layer() -> ViaConfig:
        """A pair between 100 ohm traces, with two arcs of four ground vias."""
    @staticmethod
    def presets() -> list[ViaConfig]:
        """Every preset above."""
    @property
    def stackup(self) -> PcbStackup: ...
    @property
    def via_pitch_m(self) -> float | None:
        """Distance between the barrels of a pair, or `None` for a single via."""
    @property
    def trace_gap_m(self) -> float | None:
        """Edge-to-edge gap between the traces of a pair, or `None` for a single via."""
    @property
    def barrel_radius_m(self) -> float: ...
    @property
    def pad_diameter_m(self) -> float: ...
    @property
    def pad_thickness_m(self) -> float: ...
    @property
    def antipad_radius_m(self) -> float: ...
    @property
    def stitching(self) -> StitchingCage | None: ...
    @property
    def port_ohms(self) -> float:
        """Reference impedance of the ports: differential for a pair."""
    @property
    def trace_width_m(self) -> float:
        """Width of the traces, also when it comes from `trace_z0_ohms`."""
    @property
    def trace_z0_ohms(self) -> float | None:
        """The analytical impedance the traces' width is chosen for (differential for a pair), or
        `None` if the width is fixed."""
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
    def stitching_rod_positions(self) -> list[tuple[float, float]]:
        """Centre of each ground via."""
    def feed_analytics(self) -> MicrostripAnalytics | CoupledMicrostripAnalytics:
        """The textbook formula for the top trace or pair."""
    def core_analytics(self) -> CoaxAnalytics | DiffCoaxAnalytics | None:
        """The via between the inner planes as a long line, from a 2D boundary-element solution, or
        `None` for a single via without ground vias."""
    def tdr_path(self) -> list[TdrSection]:
        """The path from port 1 to port 2, with analytical velocities, for
        `em_lab.rf_math.tdr_profile`."""
    def build(self) -> ContinuousScene:
        """The board, with lumped ports `port1` and `port2` (or `port1_p`, `port1_n`, ... for a
        pair). The traces run along x, and the bottom trace is at `z = 0`."""
    def mesher(self) -> Mesher:
        """The mesher that `mesh` and `simulate` use."""
    def mesh(self) -> tuple[ContinuousScene, DiscreteScene, MeshReport]: ...
    def __eq__(self, other: object, /) -> bool: ...


class ViaSimulation:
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
    ) -> ViaSimulation:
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
    def results(self) -> ViaResults:
        """The results so far, from the samples that have been read back. Does not wait."""
    def run(self) -> ViaResults:
        """Runs the remaining steps, waits for every sample and returns the results. Releases the
        GIL."""


class ViaResults:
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
) -> ViaResults:
    """Meshes, bakes and runs a via. Releases the GIL.

    Pass `scene` to simulate your own version of `config.build()`, with shapes added or carved away.
    The results still take the pulse, the reference impedance and the sections of the TDR path from
    `config`, so it has to match where the ports, traces and planes are. `mesher` replaces `config.mesher()`, for
    example to refine around an added shape."""
