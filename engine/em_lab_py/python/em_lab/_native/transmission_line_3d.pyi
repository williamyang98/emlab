"""Type stubs for the compiled `em_lab._native.transmission_line_3d`. Lengths are in metres."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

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
    CoupledStriplineAnalytics,
    LineModes,
    MicrostripAnalytics,
    StriplineAnalytics,
    TwoPortNetworkResult,
)

Excitation = Literal["modal", "odd", "even"]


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
        edge."""
    @property
    def gap_m(self) -> float: ...
    @property
    def guard_width_m(self) -> float | None: ...
    @property
    def stitching(self) -> GuardStitchingVias | None: ...
    def __eq__(self, other: object, /) -> bool: ...


class TransmissionLineConfig:
    """A straight trace or differential pair on one layer of a `PcbStackup`, with a source near one
    end and two measurement planes. Immutable, and always valid: an impossible geometry raises
    `ValueError` when it is made."""

    def __new__(
        cls,
        *,
        label: str = ...,
        stackup: PcbStackup = ...,
        signal_layer_index: int = ...,
        width_m: float = ...,
        gap_m: float | None = ...,
        excitation: Excitation = ...,
        coplanar_guard: CoplanarGuard | None = ...,
        f_max_hz: float = ...,
        resolution_m: float = ...,
        pml_cells: Sequence[int] = ...,
        air_below_m: float = ...,
        air_above_m: float = ...,
        side_margin_m: float = ...,
        launch_x_m: float = ...,
        port1_from_launch_m: float = ...,
        port_separation_m: float = ...,
        board_past_port2_m: float = ...,
        loop_margin_across_m: float = ...,
        loop_margin_above_m: float = ...,
        max_reflections: float = ...,
    ) -> TransmissionLineConfig:
        """Fields left out are those of `microstrip_50ohm_fr4()`, except for the bandwidth
        `f_max_hz`, the margins and the port positions: they follow from `resolution_m` and the
        stackup.

        - `resolution_m` should put a few cells across the trace and the dielectric below it.
        - `signal_layer_index` picks the layer of `stackup` with the trace. Left out, it moves to
          the first signal layer if the current layer is not one in a new `stackup`.
        - `gap_m` is the space between the two traces of a differential pair (`None` for a single
          trace), and `excitation` what drives the pair: one trace (`'modal'`, the default, which
          measures both modes), both traces against each other (`'odd'`) or both alike (`'even'`).
        - `max_reflections` is how many round trips along the line a pair is simulated for after
          the pulse.
        """
    def replace(
        self,
        *,
        label: str = ...,
        stackup: PcbStackup = ...,
        signal_layer_index: int = ...,
        width_m: float = ...,
        gap_m: float | None = ...,
        excitation: Excitation = ...,
        coplanar_guard: CoplanarGuard | None = ...,
        f_max_hz: float = ...,
        resolution_m: float = ...,
        pml_cells: Sequence[int] = ...,
        air_below_m: float = ...,
        air_above_m: float = ...,
        side_margin_m: float = ...,
        launch_x_m: float = ...,
        port1_from_launch_m: float = ...,
        port_separation_m: float = ...,
        board_past_port2_m: float = ...,
        loop_margin_across_m: float = ...,
        loop_margin_above_m: float = ...,
        max_reflections: float = ...,
    ) -> TransmissionLineConfig:
        """A copy with the given fields changed, and no others. To mesh a line differently, use
        `with_resolution`."""
    def with_resolution(self, resolution_m: float) -> TransmissionLineConfig:
        """A copy meshed with `resolution_m` cells, with the margins that go with them. The bandwidth
        and the distance from the launch to the first port come from the board, so finer cells
        measure the same thing."""
    @staticmethod
    def microstrip_50ohm_fr4() -> TransmissionLineConfig: ...
    @staticmethod
    def diff_microstrip_100ohm_fr4() -> TransmissionLineConfig: ...
    @staticmethod
    def stripline_50ohm_fr4() -> TransmissionLineConfig: ...
    @staticmethod
    def diff_stripline_100ohm_fr4() -> TransmissionLineConfig: ...
    @staticmethod
    def gcpw_50ohm_fr4() -> TransmissionLineConfig:
        """A grounded coplanar waveguide with stitching vias."""
    @staticmethod
    def four_layer_microstrip_50ohm() -> TransmissionLineConfig:
        """A trace on the top layer of a 4-layer board."""
    @staticmethod
    def presets() -> list[TransmissionLineConfig]:
        """Every preset above."""
    @property
    def label(self) -> str: ...
    @property
    def stackup(self) -> PcbStackup: ...
    @property
    def signal_layer_index(self) -> int: ...
    @property
    def width_m(self) -> float: ...
    @property
    def gap_m(self) -> float | None:
        """Edge-to-edge gap of a differential pair, or `None` for a single trace."""
    @property
    def excitation(self) -> Excitation | None:
        """What drives a pair, or `None` for a single trace."""
    @property
    def coplanar_guard(self) -> CoplanarGuard | None: ...
    @property
    def f_max_hz(self) -> float:
        """Highest frequency of the pulse."""
    @property
    def resolution_m(self) -> float:
        """Cell size around the traces and through the dielectrics."""
    @property
    def pml_cells(self) -> tuple[int, int, int]:
        """Cells of absorbing boundary at each end of the x, y and z axes."""
    @property
    def air_below_m(self) -> float: ...
    @property
    def air_above_m(self) -> float: ...
    @property
    def side_margin_m(self) -> float:
        """Board beside the outermost conductor."""
    @property
    def launch_x_m(self) -> float:
        """Distance from the board's edge to the source."""
    @property
    def port1_from_launch_m(self) -> float: ...
    @property
    def port_separation_m(self) -> float: ...
    @property
    def board_past_port2_m(self) -> float: ...
    @property
    def loop_margin_across_m(self) -> float:
        """Clearance of the current loops beside each trace."""
    @property
    def loop_margin_above_m(self) -> float: ...
    @property
    def max_reflections(self) -> float:
        """Round trips along the line that a pair is simulated for after the pulse."""
    @property
    def is_coupled(self) -> bool:
        """Whether this is a differential pair."""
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
        """The textbook formula for this line, or `None` if none covers it: coplanar guards, a
        covered microstrip, or a pair that is not centred between its planes."""
    def build(self) -> ContinuousScene:
        """The board, with line ports `port1` and `port2` (`port1_a`, `port1_b`, ... for a pair)
        and the sources that launch the pulse. The line runs along x, and the top of the plane
        below the signal is at `z = 0`."""
    def mesher(self) -> Mesher:
        """The mesher that `mesh` and `simulate` use."""
    def mesh(self) -> tuple[ContinuousScene, DiscreteScene, MeshReport]: ...
    def __eq__(self, other: object, /) -> bool: ...


class TransmissionLineSimulation:
    """A `TransmissionLineConfig` on the GPU. Call `run`, or `step` it yourself, also through
    `simulation`, and read `results`.

    For `asyncio`, use `await asyncio.to_thread(sim.run)`, or `step_nonblocking` in a loop. While a
    method of this class or of `simulation` runs, using either from another thread raises
    `RuntimeError`.
    """

    def __new__(
        cls,
        stream: GpuStream,
        config: TransmissionLineConfig,
        *,
        scene: ContinuousScene | None = None,
        mesher: Mesher | None = None,
    ) -> TransmissionLineSimulation:
        """Meshes the design and bakes it onto `stream`. `scene` and `mesher` are as in
        `simulate`. Releases the GIL."""
    @property
    def config(self) -> TransmissionLineConfig: ...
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
    def results(self) -> TransmissionLineResults:
        """The results so far, from the samples that have been read back. Does not wait."""
    def run(self) -> TransmissionLineResults:
        """Runs the remaining steps, waits for every sample and returns the results. Releases the
        GIL."""


class TransmissionLineResults:
    """Line parameters measured between two planes. The impedances and permittivities are medians
    over the pulse's band. Those that do not apply to the line or its excitation, and those that no
    sample has arrived for yet, are `None`.

    Field names match `em_lab.electrostatic_2d.TemParameters`."""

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
        """Time of each sample of `waveforms`."""
    @property
    def waveforms(self) -> dict[str, NDArray[np.float64]]:
        """Voltages (and, for a single trace, currents) at the ports: `v1`, `i1`, `v2`, `i2`, or
        `v1_a`, `v1_b`, `v2_a`, `v2_b`."""
    @property
    def network(self) -> TwoPortNetworkResult | None:
        """Line and S-parameters of a single trace against frequency."""
    @property
    def even_network(self) -> TwoPortNetworkResult | None:
        """Those of a pair's even mode: both traces driven alike."""
    @property
    def odd_network(self) -> TwoPortNetworkResult | None:
        """Those of a pair's odd mode: the traces driven against each other."""
    @property
    def modes(self) -> LineModes:
        """Each measured mode with its delay, inductance and capacitance per length."""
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


def simulate(
    context: GpuContext,
    config: TransmissionLineConfig,
    *,
    scene: ContinuousScene | None = None,
    mesher: Mesher | None = None,
) -> TransmissionLineResults:
    """Meshes, bakes and runs a line. Releases the GIL.

    Pass `scene` to simulate your own version of `config.build()`, with shapes added or carved away.
    The results still take the pulse and the distance between the ports from `config`. `mesher` replaces `config.mesher()`, for
    example to refine around an added shape."""
