"""Type stubs for the compiled `em_lab._native.antenna_3d`. Lengths are in metres."""

from __future__ import annotations

from typing import Literal, TypeAlias, TypeVar

import numpy as np
from numpy.typing import NDArray

from ..antenna_3d import AntennaDesign
from .ec_fdtd_3d import (
    ContinuousScene,
    DiscreteScene,
    FarFieldResult,
    Mesher,
    MeshReport,
    NtffProbeHandle,
    ProbeHandle,
    ProbeTicket,
    Simulation,
    SourceHandle,
)
from .gpu import GpuContext, GpuStream

PORT_LABEL: str
SOURCE_LABEL: str
FAR_FIELD_LABEL: str

InvertedFShape: TypeAlias = StraightArm | MeanderedArm | Literal["ti_swru120"]


class PatchConfig:
    """A rectangular patch over a ground plane, fed by a microstrip along x that reaches into it
    between two notches. Immutable, and always valid: an impossible geometry raises `ValueError`
    when it is made."""

    def __new__(
        cls,
        *,
        target_hz: float = ...,
        resolution_m: float = ...,
        epsilon_r: float = ...,
        loss_tangent: float = ...,
        copper_roughness_m: float | None = ...,
        substrate_height_m: float = ...,
        patch_length_m: float = ...,
        patch_width_m: float = ...,
        feed_width_m: float = ...,
        inset_length_m: float = ...,
        inset_gap_m: float = ...,
        feed_length_m: float = ...,
        gnd_margin_x_neg_m: float = ...,
        gnd_margin_x_pos_m: float = ...,
        gnd_margin_y_m: float = ...,
        air_side_m: float = ...,
        air_below_m: float = ...,
        air_above_m: float = ...,
        pml_cells: int = ...,
        ntff_pml_margin: int = ...,
        z_ref_ohms: float = ...,
        f_max_hz: float = ...,
        run_duration_s: float = ...,
    ) -> PatchConfig:
        """Fields left out are those of `rogers_10ghz()`. Scale the sizes, `f_max_hz` and
        `run_duration_s` with the wavelength for another frequency."""
    def replace(
        self,
        *,
        target_hz: float = ...,
        resolution_m: float = ...,
        epsilon_r: float = ...,
        loss_tangent: float = ...,
        copper_roughness_m: float | None = ...,
        substrate_height_m: float = ...,
        patch_length_m: float = ...,
        patch_width_m: float = ...,
        feed_width_m: float = ...,
        inset_length_m: float = ...,
        inset_gap_m: float = ...,
        feed_length_m: float = ...,
        gnd_margin_x_neg_m: float = ...,
        gnd_margin_x_pos_m: float = ...,
        gnd_margin_y_m: float = ...,
        air_side_m: float = ...,
        air_below_m: float = ...,
        air_above_m: float = ...,
        pml_cells: int = ...,
        ntff_pml_margin: int = ...,
        z_ref_ohms: float = ...,
        f_max_hz: float = ...,
        run_duration_s: float = ...,
    ) -> PatchConfig:
        """A copy with the given fields changed."""
    @staticmethod
    def rogers_10ghz() -> PatchConfig:
        """For 10.7 GHz, on 0.9 mm of RT/duroid 5880."""
    @staticmethod
    def presets() -> list[PatchConfig]:
        """Every preset above."""
    @property
    def target_hz(self) -> float:
        """What the antenna is meant for. A run does not depend on it."""
    @property
    def resolution_m(self) -> float:
        """Cell width in the substrate. The air around has larger cells."""
    @property
    def epsilon_r(self) -> float:
        """Permittivity of the substrate."""
    @property
    def loss_tangent(self) -> float: ...
    @property
    def copper_roughness_m(self) -> float | None:
        """Rz of the copper, as in data sheets of foils. 0 is smooth copper, which still has a
        loss from its skin effect. `None` is copper without any loss."""
    @property
    def substrate_height_m(self) -> float: ...
    @property
    def patch_length_m(self) -> float:
        """Along the feed. It sets the resonance."""
    @property
    def patch_width_m(self) -> float: ...
    @property
    def feed_width_m(self) -> float: ...
    @property
    def inset_length_m(self) -> float:
        """How far the feed reaches into the patch. It sets the impedance."""
    @property
    def inset_gap_m(self) -> float:
        """Between the feed and the patch, on both sides."""
    @property
    def feed_length_m(self) -> float:
        """From the port to the edge of the patch."""
    @property
    def gnd_margin_x_neg_m(self) -> float:
        """Ground and substrate behind the port."""
    @property
    def gnd_margin_x_pos_m(self) -> float:
        """Ground and substrate past the far edge of the patch."""
    @property
    def gnd_margin_y_m(self) -> float:
        """Ground and substrate on both sides of the patch."""
    @property
    def air_side_m(self) -> float:
        """Air between the board and the PML, on all four sides. At least a quarter of a
        wavelength is used."""
    @property
    def air_below_m(self) -> float: ...
    @property
    def air_above_m(self) -> float: ...
    @property
    def pml_cells(self) -> int: ...
    @property
    def ntff_pml_margin(self) -> int:
        """Cells between the PML and the far-field box."""
    @property
    def z_ref_ohms(self) -> float:
        """Resistance of the source, and what S11 refers to."""
    @property
    def f_max_hz(self) -> float:
        """Highest frequency of the pulse. The mesh is made for it too."""
    @property
    def run_duration_s(self) -> float:
        """Simulated time that a run covers. If it is too short, the antenna still rings at the
        end."""
    @property
    def estimated_resonance_hz(self) -> float:
        """Where it should resonate, by the formulas of Balanis."""
    @property
    def estimated_efficiency(self) -> float:
        """The part of its power that the patch should radiate, by the formulas of Jackson.
        Without the losses of its feed."""
    @property
    def feed_z0_ohms(self) -> float:
        """The impedance of the feed, by formula."""
    def build(self) -> ContinuousScene:
        """The board in metres, with its ground at `z = 0` and the patch above. The port `"port1"`
        is where S11 is measured, and `"huygens_box"` is the far-field box."""
    def mesher(self) -> Mesher:
        """The mesher that `mesh` and `simulate` use."""
    def mesh(self) -> tuple[ContinuousScene, DiscreteScene, MeshReport]: ...
    def run_settings(self) -> AntennaRunSettings:
        """What a run has to know about the antenna, besides its scene."""
    def __eq__(self, other: object, /) -> bool: ...


class InvertedFConfig:
    """An inverted-F at the end of a board that has ground on both sides. It needs that ground: a
    board of another size changes the match and the resonance. Immutable, and always valid: an
    impossible geometry raises `ValueError` when it is made."""

    def __new__(
        cls,
        *,
        shape: InvertedFShape = ...,
        target_hz: float = ...,
        epsilon_r: float = ...,
        loss_tangent: float = ...,
        copper_roughness_m: float | None = ...,
        board_thickness_m: float = ...,
        board_width_m: float = ...,
        ground_length_m: float = ...,
        side_gap_m: float = ...,
        end_gap_m: float = ...,
        resolution_m: float = ...,
        edge_cell_m: float = ...,
        pml_cells: int = ...,
        ntff_pml_margin: int = ...,
        z_ref_ohms: float = ...,
        f_max_hz: float = ...,
        run_duration_s: float = ...,
    ) -> InvertedFConfig:
        """Fields left out are those of `bluetooth()`. Scale the sizes with the wavelength for
        another frequency, or let `tune` find the length of the arm."""
    def replace(
        self,
        *,
        shape: InvertedFShape = ...,
        target_hz: float = ...,
        epsilon_r: float = ...,
        loss_tangent: float = ...,
        copper_roughness_m: float | None = ...,
        board_thickness_m: float = ...,
        board_width_m: float = ...,
        ground_length_m: float = ...,
        side_gap_m: float = ...,
        end_gap_m: float = ...,
        resolution_m: float = ...,
        edge_cell_m: float = ...,
        pml_cells: int = ...,
        ntff_pml_margin: int = ...,
        z_ref_ohms: float = ...,
        f_max_hz: float = ...,
        run_duration_s: float = ...,
    ) -> InvertedFConfig:
        """A copy with the given fields changed."""
    @staticmethod
    def bluetooth() -> InvertedFConfig:
        """A straight arm for 2.44 GHz."""
    @staticmethod
    def meandered_bluetooth() -> InvertedFConfig:
        """A folded arm for 2.44 GHz."""
    @staticmethod
    def ti_cc2430db() -> InvertedFConfig:
        """The shape `"ti_swru120"` on the board that Texas Instruments measured it on."""
    @staticmethod
    def ti_cc2511_dongle() -> InvertedFConfig:
        """The folded antenna of TI's application note AN043, on a USB stick."""
    @staticmethod
    def presets() -> list[InvertedFConfig]:
        """Every preset above."""
    def with_target_hz(self, target_hz: float) -> InvertedFConfig:
        """A copy for another frequency, with `f_max_hz` and `run_duration_s` scaled along. The
        antenna stays as it is: `tune` changes its length."""
    @property
    def shape(self) -> InvertedFShape:
        """A `StraightArm`, a `MeanderedArm`, or `"ti_swru120"`: the one that Texas Instruments
        published for 2.4 GHz, with fixed sizes."""
    @property
    def target_hz(self) -> float:
        """What the antenna is meant for. S11 is given around it, and the far field is recorded
        near it."""
    @property
    def epsilon_r(self) -> float:
        """Permittivity of the board."""
    @property
    def loss_tangent(self) -> float: ...
    @property
    def copper_roughness_m(self) -> float | None:
        """Rz of the copper, as in data sheets of foils. 0 is smooth copper, which still has a
        loss from its skin effect. `None` is copper without any loss."""
    @property
    def board_thickness_m(self) -> float: ...
    @property
    def board_width_m(self) -> float:
        """Along the arm."""
    @property
    def ground_length_m(self) -> float:
        """The rest of the board up to the antenna. The ground fills all of it."""
    @property
    def side_gap_m(self) -> float:
        """Between the side of the board and the leg to the ground."""
    @property
    def end_gap_m(self) -> float:
        """Between the arm and the end of the board."""
    @property
    def resolution_m(self) -> float:
        """Largest cells on the board."""
    @property
    def edge_cell_m(self) -> float:
        """Width of the cells that hold an edge of the copper. Narrow copper and gaps get smaller
        ones. The smallest cells set the time step."""
    @property
    def pml_cells(self) -> int: ...
    @property
    def ntff_pml_margin(self) -> int:
        """Cells between the PML and the far-field box."""
    @property
    def z_ref_ohms(self) -> float:
        """Resistance of the source, and what S11 refers to."""
    @property
    def f_max_hz(self) -> float:
        """Highest frequency of the pulse. The mesh is made for it too."""
    @property
    def run_duration_s(self) -> float:
        """Simulated time that a run covers. If it is too short, the antenna still rings at the
        end."""
    @property
    def board_length_m(self) -> float:
        """From the far end of the ground to the end with the antenna."""
    def build(self) -> ContinuousScene:
        """The board in metres. The port `"port1"` is where S11 is measured, and `"huygens_box"`
        is the far-field box."""
    def mesher(self) -> Mesher:
        """The mesher that `mesh` and `simulate` use."""
    def mesh(self) -> tuple[ContinuousScene, DiscreteScene, MeshReport]: ...
    def run_settings(self) -> AntennaRunSettings:
        """What a run has to know about the antenna, besides its scene."""
    def __eq__(self, other: object, /) -> bool: ...


class StraightArm:
    """The arm of an inverted-F that is straight, with two straight legs. The `InvertedFConfig`
    that holds it checks its sizes."""

    def __new__(
        cls,
        *,
        arm_length_m: float = ...,
        arm_width_m: float = ...,
        height_m: float = ...,
        ground_leg_width_m: float = ...,
        leg_gap_m: float = ...,
        feed_width_m: float = ...,
        feed_clearance_m: float = ...,
    ) -> StraightArm:
        """Sizes left out are those of `InvertedFConfig.bluetooth()`."""
    def replace(
        self,
        *,
        arm_length_m: float = ...,
        arm_width_m: float = ...,
        height_m: float = ...,
        ground_leg_width_m: float = ...,
        leg_gap_m: float = ...,
        feed_width_m: float = ...,
        feed_clearance_m: float = ...,
    ) -> StraightArm:
        """A copy with the given fields changed."""
    @property
    def arm_length_m(self) -> float:
        """From the outer side of the leg to the ground to the open end. A longer arm resonates
        lower."""
    @property
    def arm_width_m(self) -> float: ...
    @property
    def height_m(self) -> float:
        """From the edge of the ground to the far side of the arm. Higher is a wider band."""
    @property
    def ground_leg_width_m(self) -> float: ...
    @property
    def leg_gap_m(self) -> float:
        """Between the two legs. It sets the impedance."""
    @property
    def feed_width_m(self) -> float: ...
    @property
    def feed_clearance_m(self) -> float:
        """Between the feed and the ground on top, on both sides."""
    def __eq__(self, other: object, /) -> bool: ...


class MeanderedArm:
    """The arm of an inverted-F that is folded towards the ground and back, so that it takes less
    of the board. The `InvertedFConfig` that holds it checks its sizes."""

    def __new__(
        cls,
        *,
        arm_width_m: float = ...,
        height_m: float = ...,
        ground_leg_width_m: float = ...,
        leg_gap_m: float = ...,
        feed_width_m: float = ...,
        feed_clearance_m: float = ...,
        first_run_m: float = ...,
        folds: int = ...,
        fold_depth_m: float = ...,
        fold_gap_m: float = ...,
        top_run_m: float = ...,
        tip_length_m: float = ...,
    ) -> MeanderedArm:
        """Sizes left out are those of `InvertedFConfig.meandered_bluetooth()`."""
    def replace(
        self,
        *,
        arm_width_m: float = ...,
        height_m: float = ...,
        ground_leg_width_m: float = ...,
        leg_gap_m: float = ...,
        feed_width_m: float = ...,
        feed_clearance_m: float = ...,
        first_run_m: float = ...,
        folds: int = ...,
        fold_depth_m: float = ...,
        fold_gap_m: float = ...,
        top_run_m: float = ...,
        tip_length_m: float = ...,
    ) -> MeanderedArm:
        """A copy with the given fields changed."""
    @property
    def arm_width_m(self) -> float:
        """Width of the trace, in all parts of the arm."""
    @property
    def height_m(self) -> float:
        """From the edge of the ground to the far side of the arm. Higher is a wider band."""
    @property
    def ground_leg_width_m(self) -> float: ...
    @property
    def leg_gap_m(self) -> float:
        """Between the two legs. It sets the impedance."""
    @property
    def feed_width_m(self) -> float: ...
    @property
    def feed_clearance_m(self) -> float:
        """Between the feed and the ground on top, on both sides."""
    @property
    def first_run_m(self) -> float:
        """From the outer side of the leg to the ground to the far side of the trace that goes
        down into the first fold."""
    @property
    def folds(self) -> int: ...
    @property
    def fold_depth_m(self) -> float:
        """How far a fold goes down from the underside of the arm. With deeper folds the arm
        resonates lower."""
    @property
    def fold_gap_m(self) -> float:
        """Between the trace that goes down and the one that comes up again."""
    @property
    def top_run_m(self) -> float:
        """Length of each run at the far side after a fold, with the traces at its ends."""
    @property
    def tip_length_m(self) -> float:
        """The open end, which goes down from the last run, from the underside of the arm."""
    def __eq__(self, other: object, /) -> bool: ...


class SlotConfig:
    """A narrow slot along x in the middle of a ground plane, which radiates to both sides.
    Immutable, and always valid: an impossible geometry raises `ValueError` when it is made."""

    def __new__(
        cls,
        *,
        target_hz: float = ...,
        slot_length_m: float = ...,
        slot_width_m: float = ...,
        feed: SlotMicrostrip | None = ...,
        ground_past_ends_m: float = ...,
        ground_beside_m: float = ...,
        copper_roughness_m: float | None = ...,
        resolution_m: float = ...,
        pml_cells: int = ...,
        ntff_pml_margin: int = ...,
        z_ref_ohms: float = ...,
        f_max_hz: float = ...,
        run_duration_s: float = ...,
    ) -> SlotConfig:
        """Fields left out are those of `bluetooth()`. Scale the sizes with the wavelength for
        another frequency, or let `tune` find the length of the slot."""
    def replace(
        self,
        *,
        target_hz: float = ...,
        slot_length_m: float = ...,
        slot_width_m: float = ...,
        feed: SlotMicrostrip | None = ...,
        ground_past_ends_m: float = ...,
        ground_beside_m: float = ...,
        copper_roughness_m: float | None = ...,
        resolution_m: float = ...,
        pml_cells: int = ...,
        ntff_pml_margin: int = ...,
        z_ref_ohms: float = ...,
        f_max_hz: float = ...,
        run_duration_s: float = ...,
    ) -> SlotConfig:
        """A copy with the given fields changed."""
    @staticmethod
    def bluetooth() -> SlotConfig:
        """For 2.44 GHz, in the ground of a board of FR4."""
    @staticmethod
    def bare_plate_10ghz() -> SlotConfig:
        """Half a wavelength at 10 GHz in a bare plate, which has a formula."""
    @staticmethod
    def presets() -> list[SlotConfig]:
        """Every preset above."""
    def with_target_hz(self, target_hz: float) -> SlotConfig:
        """A copy for another frequency, with `f_max_hz` and `run_duration_s` scaled along. The
        antenna stays as it is: `tune` changes its length."""
    @property
    def target_hz(self) -> float:
        """What the antenna is meant for. S11 is given around it, and the far field is recorded
        near it."""
    @property
    def slot_length_m(self) -> float:
        """It sets the resonance: a longer slot resonates lower."""
    @property
    def slot_width_m(self) -> float: ...
    @property
    def feed(self) -> SlotMicrostrip | None:
        """The board with its trace, or `None` for a port across the middle of a slot in a bare
        plate."""
    @property
    def ground_past_ends_m(self) -> float:
        """Ground past each end of the slot."""
    @property
    def ground_beside_m(self) -> float:
        """Ground on both sides of the slot."""
    @property
    def copper_roughness_m(self) -> float | None:
        """Rz of the copper, as in data sheets of foils. 0 is smooth copper, which still has a
        loss from its skin effect. `None` is copper without any loss."""
    @property
    def resolution_m(self) -> float:
        """Largest cells in the board, or around a bare plate."""
    @property
    def pml_cells(self) -> int: ...
    @property
    def ntff_pml_margin(self) -> int:
        """Cells between the PML and the far-field box."""
    @property
    def z_ref_ohms(self) -> float:
        """Resistance of the source, and what S11 refers to."""
    @property
    def f_max_hz(self) -> float:
        """Highest frequency of the pulse. The mesh is made for it too."""
    @property
    def run_duration_s(self) -> float:
        """Simulated time that a run covers. If it is too short, the antenna still rings at the
        end."""
    @property
    def half_wave_hz(self) -> float:
        """Where the slot would resonate in an endless, thin plate in air. A board lowers it."""
    def build(self) -> ContinuousScene:
        """The board in metres, with its ground at `z = 0`. The port `"port1"` is where S11 is
        measured, and `"huygens_box"` is the far-field box."""
    def mesher(self) -> Mesher:
        """The mesher that `mesh` and `simulate` use."""
    def mesh(self) -> tuple[ContinuousScene, DiscreteScene, MeshReport]: ...
    def run_settings(self) -> AntennaRunSettings:
        """What a run has to know about the antenna, besides its scene."""
    def __eq__(self, other: object, /) -> bool: ...


class SlotMicrostrip:
    """A board with a slot in its ground below, and a trace on top that crosses the slot and ends
    open behind it. The `SlotConfig` that holds it checks its sizes."""

    def __new__(
        cls,
        *,
        epsilon_r: float = ...,
        loss_tangent: float = ...,
        board_thickness_m: float = ...,
        feed_width_m: float = ...,
        feed_offset_m: float = ...,
        stub_length_m: float = ...,
    ) -> SlotMicrostrip:
        """Fields left out are those of `SlotConfig.bluetooth()`."""
    def replace(
        self,
        *,
        epsilon_r: float = ...,
        loss_tangent: float = ...,
        board_thickness_m: float = ...,
        feed_width_m: float = ...,
        feed_offset_m: float = ...,
        stub_length_m: float = ...,
    ) -> SlotMicrostrip:
        """A copy with the given fields changed."""
    @property
    def epsilon_r(self) -> float:
        """Permittivity of the board."""
    @property
    def loss_tangent(self) -> float: ...
    @property
    def board_thickness_m(self) -> float: ...
    @property
    def feed_width_m(self) -> float: ...
    @property
    def feed_offset_m(self) -> float:
        """From the middle of the slot to the feed. The impedance is highest in the middle, and
        falls towards the ends."""
    @property
    def stub_length_m(self) -> float:
        """From the middle of the slot's width to the open end of the trace. It is about a quarter
        of a wavelength, and cancels the reactance."""
    def __eq__(self, other: object, /) -> bool: ...


class AntennaRunSettings:
    """What a run has to know about an antenna, besides its scene. S11 is relative to the resistance of the
    scene's source. Immutable, and checked when it is made."""

    def __new__(
        cls,
        *,
        f_max_hz: float,
        run_duration_s: float,
        band_hz: tuple[float, float],
        expected_resonance_hz: float,
        resonance_range_hz: tuple[float, float] | None = None,
    ) -> AntennaRunSettings:
        """The resonance is looked for in all of `band_hz` unless `resonance_range_hz` is given."""
    @property
    def f_max_hz(self) -> float:
        """Highest frequency of the pulse. The mesh should be made for it too."""
    @property
    def run_duration_s(self) -> float:
        """Simulated time that a run covers. If it is too short, the antenna still rings at the end."""
    @property
    def band_hz(self) -> tuple[float, float]:
        """The frequencies S11 is given for."""
    @property
    def expected_resonance_hz(self) -> float:
        """About where it should resonate. It sets how close together the frequencies are, and the far field
        is that of the nearest one if no resonance is found."""
    @property
    def resonance_range_hz(self) -> tuple[float, float]:
        """Where the resonance is looked for, which can leave out other modes of the antenna."""
    def __eq__(self, other: object, /) -> bool: ...


class AntennaSimulation:
    """An antenna on the GPU, driven by a short pulse. Call `run`, or `step` it yourself, also through
    `simulation`, and read `results`.

    For `asyncio`, use `await asyncio.to_thread(sim.run)`, or `step_nonblocking` in a loop. While a
    method of this class or of `simulation` runs, using either from another thread raises
    `RuntimeError`.
    """

    def __new__(
        cls,
        stream: GpuStream,
        config: AntennaDesign,
        *,
        scene: ContinuousScene | None = None,
        mesher: Mesher | None = None,
    ) -> AntennaSimulation:
        """Meshes the antenna and bakes it onto `stream`. `config`, `scene` and `mesher` are as in
        `simulate`. Releases the GIL."""
    @property
    def config(self) -> AntennaDesign: ...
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
        """Steps in `run_duration_s`."""
    @property
    def sources(self) -> list[SourceHandle]:
        """The driven sources."""
    @property
    def probes(self) -> list[ProbeHandle]:
        """The probes that `results` needs a sample of after every step."""
    @property
    def far_field_box(self) -> NtffProbeHandle:
        """The far-field box, for other cuts with `Simulation.eval_ntff_far_field` and its variants."""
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
        """Clears the fields, the probe histories and the far field, ready for step 0."""
    def results(self) -> AntennaResults:
        """The results so far, from the samples that have been read back. Does not wait. Its far field is
        that of the last `evaluate` or `run`."""
    def evaluate(self) -> AntennaResults:
        """The results so far from every sample, with the far field of the fields so far. Waits for the GPU,
        and releases the GIL. The run can go on after it."""
    def run(self) -> AntennaResults:
        """Runs the remaining steps, and returns the results with the far field. Releases the GIL."""


class AntennaResults:
    """What a run has measured so far: the match at the port, and the far field."""

    @property
    def complete(self) -> bool:
        """Whether the run is over and every sample has been read back."""
    @property
    def dt_s(self) -> float:
        """Time between the samples of the port."""
    @property
    def port_voltage_v(self) -> NDArray[np.float64]:
        """Voltage at the port, a sample for each step."""
    @property
    def port_current_a(self) -> NDArray[np.float64]:
        """Current into the antenna at the port, half a step after each voltage."""
    @property
    def freqs_hz(self) -> NDArray[np.float64]:
        """The frequencies of `s11` and `z_in_ohms`. Empty at the start of a run."""
    @property
    def s11(self) -> NDArray[np.complex128]:
        """Reflection at the port, relative to `z_ref_ohms`."""
    @property
    def s11_db(self) -> NDArray[np.float64]:
        """The size of `s11` in dB, and -45 where it is lower."""
    @property
    def z_in_ohms(self) -> NDArray[np.complex128]:
        """Impedance at the port."""
    @property
    def z_ref_ohms(self) -> float:
        """Resistance of the source."""
    @property
    def resonance(self) -> Resonance | None:
        """Where S11 is lowest, or `None` at the start of a run."""
    @property
    def s11_drift(self) -> float | None:
        """How much S11 still changed in the last part of the run, where 1 is all of the wave. `None` until the
        run is complete."""
    @property
    def was_long_enough(self) -> bool | None:
        """Whether the antenna had died down at the end of the run. If not, give it a longer `run_duration_s`.
        `None` until the run is complete."""
    @property
    def far_field(self) -> AntennaFarField | None:
        """`None` until `AntennaSimulation.evaluate` or the end of a `run`."""
    def match_at(self, freq_hz: float) -> tuple[float, complex] | None:
        """S11 in dB and the impedance at `freq_hz`, or `None` outside of `freqs_hz`."""
    def worst_s11_db(self, lowest_hz: float, highest_hz: float) -> float | None:
        """The highest S11 in dB between two frequencies, or `None` if they aren't both within `freqs_hz`."""


class Resonance:
    """Where an antenna takes in the most power."""

    @property
    def freq_hz(self) -> float: ...
    @property
    def s11_db(self) -> float: ...
    @property
    def band_hz(self) -> tuple[float, float] | None:
        """The ends of the band around it in which S11 is below -10 dB. `None` if it isn't that low, or if
        the band goes on past the ends of `AntennaResults.freqs_hz`."""
    @property
    def bandwidth_hz(self) -> float | None:
        """The width of `band_hz`."""


class AntennaFarField:
    """The far field of an antenna at the recorded frequency nearest to its resonance, and the power it
    takes."""

    @property
    def freq_hz(self) -> float: ...
    @property
    def xz_plane(self) -> FarFieldResult:
        """Directions once round from straight up (+z), over +x and back over -x."""
    @property
    def yz_plane(self) -> FarFieldResult:
        """The same over +y and back over -y."""
    @property
    def sphere(self) -> FarFieldResult:
        """All directions, in rows of `sphere_shape[1]` azimuths."""
    @property
    def sphere_shape(self) -> tuple[int, int]:
        """Number of angles from +z, and of azimuths."""
    @property
    def power(self) -> AntennaPower: ...
    @property
    def efficiency(self) -> float:
        """The part of the accepted power that is radiated: 1 without losses in the board."""
    @property
    def directivity_dbi(self) -> float:
        """The highest directivity in any direction."""
    @property
    def gain_dbi(self) -> float:
        """`directivity_dbi` with what is lost as heat."""
    @property
    def realized_gain_dbi(self) -> float:
        """`gain_dbi` with what comes back to the source."""
    @property
    def front_to_back_db(self) -> float:
        """How much more goes straight up (+z) than straight down."""
    @property
    def beamwidths_deg(self) -> tuple[float | None, float | None]:
        """Width of the beam between its half-power points in the XZ and the YZ plane, or `None` if there is
        no beam around +z."""


class AntennaPower:
    """Where the power of the source goes at one frequency. Only the ratios mean something, as the source
    is a pulse."""

    @property
    def available(self) -> float:
        """What the source would give to a matched load."""
    @property
    def accepted(self) -> float:
        """What goes into the antenna and doesn't come back."""
    @property
    def radiated(self) -> float:
        """What leaves the board. The rest of `accepted` becomes heat."""


def simulate(
    context: GpuContext,
    config: AntennaDesign,
    *,
    scene: ContinuousScene | None = None,
    mesher: Mesher | None = None,
) -> AntennaResults:
    """Meshes, bakes and runs an antenna. Releases the GIL.

    `config` is a `PatchConfig`, an `InvertedFConfig`, a `SlotConfig`, or an antenna of your own: any object
    with the methods of `AntennaDesign`.

    Pass `scene` to simulate your own version of `config.build()`, with shapes added or carved away, such
    as a case around the antenna. `mesher` replaces `config.mesher()`, for example to refine around an
    added shape."""

_Antenna = TypeVar("_Antenna", PatchConfig, InvertedFConfig, SlotConfig)

def tune(context: GpuContext, config: _Antenna) -> tuple[_Antenna, AntennaResults]:
    """Changes the length of the patch, the arm or the slot until the antenna resonates at its `target_hz`,
    and returns `(config, results)` of the run that came closest. Releases the GIL, and stops on Ctrl-C.

    It takes a few runs, and 8 at most. Nothing else changes, so the match can get worse. Lengths from half to
    twice that of `config` are tried, as far as the board has room. If none of them reaches `target_hz`, the
    closest is returned: compare it with `results.resonance.freq_hz`. An antenna without a length to change, such as
    the shape `"ti_swru120"`, raises `ValueError`."""
