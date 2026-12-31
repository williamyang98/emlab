from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal, TypeAlias
import numpy as np
from numpy.typing import NDArray

from .electrostatic_2d import TemResults2d
from .rf_math import TdrProfile
from .via_3d import ViaConfig, ViaPreset, ViaTunable

class CoaxAnalytics:
    @property
    def z0_ohms(self) -> float: ...
    @property
    def eps_eff(self) -> float: ...

class Via25dConfig:
    def __init__(self, via: ViaConfig | None = None, **fields: Any) -> None: ...
    def replace(self, **changes: Any) -> Via25dConfig: ...
    @staticmethod
    def from_preset(name: ViaPreset) -> Via25dConfig: ...
    @staticmethod
    def presets() -> dict[ViaPreset, Via25dConfig]: ...
    @property
    def via(self) -> ViaConfig: ...
    @property
    def resolution_2d_m(self) -> float: ...
    @property
    def max_cell_2d_m(self) -> float: ...
    @property
    def max_ratio_2d(self) -> float: ...
    @property
    def no_return_vias(self) -> bool:
        """The return vias of `via` are only there to have a field around the barrel, as there are none. The return
        current of a single via then crosses between two planes as a wave that runs outwards."""

class ViaPart:
    """One part of the circuit that a via is solved as: what it is, its value, and where that comes from.

    A value is `None` where a part doesn't have it. Those of a pair are between its two sides. All are those without
    loss, so the parts of a via with loss don't give its S-parameters."""

    @property
    def kind(self) -> Literal["trace", "pad", "bend", "barrel", "stub", "coupling"]:
        """A `"trace"` and a `"barrel"` are lines. A `"pad"` is the capacitance that the pads and planes on a copper
        layer add, and a `"bend"` the inductance of the turn between trace and barrel. A `"stub"` hangs off the path of
        the signal. A `"coupling"` is only in vias of imported boards."""

    @property
    def source(self) -> Literal["entry_trace", "exit_trace", "side", "core", "formula"]:
        """Which field the value comes from: across a trace, the barrel from the side, or the barrels from above."""

    @property
    def layer(self) -> int:
        """Row of the stackup."""

    @property
    def length_m(self) -> float:
        """0 for what the model puts in one point."""

    @property
    def heights_m(self) -> tuple[float, float] | None:
        """The heights in the side view that it stands for, from the bottom of the lowest copper. The first is
        `-inf` and the second `inf` where nothing ends them."""

    @property
    def z0_ohms(self) -> float | None: ...
    @property
    def vp_m_s(self) -> float | None:
        """Speed of the signal in a line."""

    @property
    def has_leak(self) -> bool:
        """Whether some of the signal leaves this piece of barrel between two planes. `z0_ohms` doesn't have that."""

    @property
    def capacitance_f(self) -> float | None:
        """That of a stub is at low frequency."""

    @property
    def charge_f(self) -> float | None:
        """All the capacitance at the heights of a pad. `capacitance_f` is this less `plain_barrel_f`."""

    @property
    def plain_barrel_f(self) -> float | None:
        """What a barrel without pads and planes has there. The lines of the barrel have it already."""

    @property
    def inductance_h(self) -> float | None: ...
    @property
    def parts(self) -> list[ViaPart]:
        """What a stub is made of, from the trace to its open end. Empty for all else."""

_TdrPlace: TypeAlias = Literal["entry_trace", "via_start", "via_middle", "via_end", "exit_trace"]

class PartEffect:
    """A part of the circuit that a size moves, and what the TDR would do if only this part changed."""

    @property
    def index(self) -> int:
        """Its place in `Via25dResults.circuit`."""

    @property
    def before(self) -> ViaPart: ...
    @property
    def after(self) -> ViaPart: ...
    @property
    def ohms(self) -> float:
        """Largest change of the TDR, positive where the impedance rises."""

    @property
    def peak_time_s(self) -> float: ...
    @property
    def place(self) -> _TdrPlace: ...

class SizeEffect:
    """What changes when one size of a via does and all others stay, as with `ViaConfig.with_size`."""

    @property
    def size(self) -> str:
        """Its name in `ViaConfig.with_size` and in `tune` of the optimiser."""

    @property
    def layer(self) -> int | None:
        """For the antipad or pad of one copper layer and the height of one dielectric."""

    @property
    def before_m(self) -> float: ...
    @property
    def after_m(self) -> float:
        """Larger than before, unless there is only room for a smaller one."""

    @property
    def ohms(self) -> float:
        """Largest change of the TDR, positive where the impedance rises. A long stub rings, so the curve then goes
        both up and down: see `tdr_ohms`."""

    @property
    def peak_time_s(self) -> float:
        """Round-trip time of that change."""

    @property
    def place(self) -> _TdrPlace:
        """Where in the TDR that is. A part of the via shows later than it is, as the edge of the test pulse is about as
        long as the via."""

    @property
    def tdr_ohms(self) -> NDArray[np.float64]:
        """Change of the TDR at each of `ViaEffects.time_s`. For small changes, those of several sizes add up."""

    @property
    def worst_s11_db(self) -> tuple[float, float]:
        """Worst `|S11|` before and after, up to half of `f_max_hz` or of the cutoff between the planes."""

    @property
    def parts(self) -> list[PartEffect]:
        """The parts of the circuit that it moves. The one that changes the TDR most is first."""

class ViaEffects:
    """What the sizes of one via do to its circuit and its TDR."""

    @property
    def results(self) -> Via25dResults:
        """The via as it is."""

    @property
    def time_s(self) -> NDArray[np.float64]:
        """Round-trip times between the ports, clear of the spikes where the signal enters and leaves the board."""

    @property
    def z_ohms(self) -> NDArray[np.float64]:
        """TDR of the via as it is at `time_s`."""

    @property
    def sizes(self) -> list[SizeEffect]: ...
    @property
    def not_measured(self) -> list[str]:
        """Sizes that have no room to change, and why."""

    @property
    def part_ohms(self) -> list[float]:
        """The largest change of the TDR if only the value of one part of `results.circuit` grows by `step`."""

    @property
    def part_places(self) -> list[_TdrPlace]:
        """Where each of `part_ohms` is in the TDR."""

class Via25dResults:
    @property
    def time_s(self) -> NDArray[np.float64]: ...
    @property
    def v1(self) -> NDArray[np.float64]: ...
    @property
    def v2(self) -> NDArray[np.float64]: ...
    @property
    def incident(self) -> NDArray[np.float64]: ...
    @property
    def reflected(self) -> NDArray[np.float64]: ...
    @property
    def tdr(self) -> TdrProfile: ...
    @property
    def freqs_hz(self) -> NDArray[np.float64]: ...
    @property
    def s11(self) -> NDArray[np.complex128]: ...
    @property
    def s21(self) -> NDArray[np.complex128]: ...
    @property
    def z_ref_ohms(self) -> float: ...
    @property
    def core_z0_ohms(self) -> float: ...
    @property
    def total_side_capacitance_f(self) -> float: ...
    @property
    def top_core_tem(self) -> TemResults2d: ...
    @property
    def circuit(self) -> list[ViaPart]:
        """The parts that the signal passes, from port 1 to port 2."""

    @property
    def caveats(self) -> list[str]: ...

def solve(config: Via25dConfig | ViaConfig) -> Via25dResults: ...
def measure_effects(
    config: Via25dConfig | ViaConfig,
    *,
    sizes: Sequence[ViaTunable] | None = None,
    step: float = 0.1,
) -> ViaEffects:
    """What each size does to the circuit and the TDR of this via. Releases the GIL.

    It solves the via once as it is, and once for each of `sizes` with only that one larger by the fraction `step`.
    A size without room for that gets smaller instead. `sizes` are named as in `tune` of `em_lab.via_3d.optimise`, and
    are all that the via has unless given. That takes about a second."""

def optimise(
    config: Via25dConfig | ViaConfig,
    *,
    target_ohms: float | None = None,
    tune: Sequence[ViaTunable] | None = None,
    max_runs: int = 10,
) -> tuple[Via25dConfig, Via25dResults]:
    """Tunes the via's body for a TDR trace that is flat at `target_ohms`, and returns
    `(best_config, best_results)`. Releases the GIL.

    The target is the via's `port_ohms` unless given. It takes at most `max_runs` solves after the
    first. `em_lab.via_3d.optimise` does the same with full 3D simulations, and says what `tune` can be."""
