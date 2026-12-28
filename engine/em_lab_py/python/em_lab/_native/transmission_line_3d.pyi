"""Type stubs for the compiled `em_lab._native.transmission_line_3d`. Lengths are in metres."""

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
from .line_design import LineConfig, Settings3d
from .rf_math import LineModes, TwoPortNetworkResult
from .transmission_line_2d import LineLoss


def run_settings(config: LineConfig) -> Settings3d:
    """The `settings_3d` of a line, with what a run uses for each value that they leave out."""


def build(config: LineConfig) -> ContinuousScene:
    """The board, with line ports `port1` and `port2` (`port1_a`, `port1_b`, ... for a pair)
    and the sources that launch the pulse. The line runs along x, and the top of the plane
    below the signal is at `z = 0`. Of broadside traces, `a` is the upper one. Without a plane, the
    top of the lower one is at 0, and without ground there is no `port1_b`."""


def mesher(config: LineConfig) -> Mesher:
    """The mesher that `mesh` and `simulate` use."""


def mesh(config: LineConfig) -> tuple[ContinuousScene, DiscreteScene, MeshReport]:
    """`build` and `mesher` in one."""


class TransmissionLineSimulation:
    """A `LineConfig` on the GPU. Call `run`, or `step` it yourself, also through
    `simulation`, and read `results`.

    For `asyncio`, use `await asyncio.to_thread(sim.run)`, or `step_nonblocking` in a loop. While a
    method of this class or of `simulation` runs, using either from another thread raises
    `RuntimeError`.
    """

    def __new__(
        cls,
        stream: GpuStream,
        config: LineConfig,
        *,
        scene: ContinuousScene | None = None,
        mesher: Mesher | None = None,
    ) -> TransmissionLineSimulation:
        """Meshes the design and bakes it onto `stream`. `scene` and `mesher` are as in
        `simulate`. Releases the GIL."""
    @property
    def config(self) -> LineConfig: ...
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
    over `band_hz`. Those that do not apply to the line or its excitation, and those that no
    sample has arrived for yet, are `None`.

    The dielectrics have the loss of their layers, and the copper that of its
    `copper_roughness_m`. The impedances and permittivities are those without loss. The waveforms and networks are those with it.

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
    def band_hz(self) -> tuple[float, float]:
        """The frequencies that the impedances and permittivities are of: the part of the pulse's band
        that measures them well. Hatched planes have a lower one than solid planes, and the impedance
        rises with frequency. To compare such lines, give both the same `f_max_hz`, and read them
        with `modes_between`."""
    @property
    def modes(self) -> LineModes:
        """Each measured mode with its delay, inductance and capacitance per length."""
    def modes_between(self, from_hz: float, to_hz: float) -> LineModes:
        """`modes` over other frequencies, such as the `band_hz` of the line to compare with:
        `solid.modes_between(*hatched.band_hz)`. What is outside of `band_hz` doesn't count. Raises
        `ValueError` if all of it is outside."""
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
    @property
    def loss_tangent(self) -> float | None:
        """Loss tangent of the dielectrics and the air as a whole at 10 GHz, for the only mode or the
        differential one: the median over the pulse's band. `transmission_line_2d.solve` gives the
        same as `loss_tangent`. It needs the steps to be taken by this module, see `simulate`."""
    @property
    def squares_per_m(self) -> float | None:
        """How many squares of copper follow each other in a metre, for the same mode: the resistance
        of a metre is that many times the one of a square of the surface. The median over the pulse's
        band, and 0 for perfect copper. `transmission_line_2d.solve` gives the same as
        `squares_per_m`, but it ignores copper without thickness."""
    @property
    def loss(self) -> LineLoss | None:
        """What the dielectrics and the copper take of that mode, at the frequencies of the pulse's
        band."""


def simulate(
    context: GpuContext,
    config: LineConfig,
    *,
    scene: ContinuousScene | None = None,
    mesher: Mesher | None = None,
) -> TransmissionLineResults:
    """Meshes, bakes and runs a line. Releases the GIL.

    If the dielectrics have a loss tangent or the copper a `copper_roughness_m`, a second simulation
    without loss takes the same steps, and the loss is what differs. With both, there is a third one
    that tells them apart. Each takes as long and as much GPU memory as the first. They
    follow `run`, `step` and `step_nonblocking` of `TransmissionLineSimulation`, but not steps
    that you take with its `simulation`.

    Pass `scene` to simulate your own version of `build(config)`, with shapes added or carved away.
    The results still take the pulse and the distance between the ports from `config`. `mesher`
    replaces `mesher(config)`, for example to refine around an added shape."""
