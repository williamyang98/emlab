"""Type stubs for the compiled `em_lab._native.phased_array_3d`. Lengths are in metres."""

from __future__ import annotations

from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .ec_fdtd_3d import (
    ContinuousScene,
    DiscreteScene,
    FarFieldResult,
    Mesher,
    MeshReport,
    NtffProbeHandle,
    Simulation,
    SourceHandle,
)
from .gpu import GpuContext, GpuStream

Taper = Literal["uniform", "binomial"]

DEFAULT_RAMP_CYCLES: float
DEFAULT_TOTAL_CYCLES: float


class PhasedArrayConfig:
    """A grid of probe-fed patches over a ground plane, radiating towards +z, with the phases that
    steer its beam. Immutable, and always valid: an impossible geometry raises `ValueError` when it
    is made."""

    def __new__(
        cls,
        *,
        label: str = ...,
        freq_hz: float = ...,
        resolution_m: float = ...,
        epsilon_r: float = ...,
        substrate_height_m: float = ...,
        patch_length_m: float = ...,
        patch_width_m: float = ...,
        feed_inset_m: float = ...,
        nx_elements: int = ...,
        ny_elements: int = ...,
        spacing_wavelengths: float = ...,
        taper: Taper = ...,
        steer_theta_deg: float = ...,
        steer_phi_deg: float = ...,
        gnd_margin_m: float = ...,
        air_side_m: float = ...,
        air_below_m: float = ...,
        air_above_m: float = ...,
        pml_cells: int = ...,
        ntff_pml_margin: int = ...,
        ntff_decay_cycles: float | None = ...,
    ) -> PhasedArrayConfig:
        """Fields left out are those of `broadside_4x4()`, an array for 10 GHz. Scale the patches,
        the margins and `resolution_m` with the wavelength for another `freq_hz`.

        There can be up to 6 by 6 elements, and the beam can be steered up to 60 degrees from
        +z."""
    def replace(
        self,
        *,
        label: str = ...,
        freq_hz: float = ...,
        resolution_m: float = ...,
        epsilon_r: float = ...,
        substrate_height_m: float = ...,
        patch_length_m: float = ...,
        patch_width_m: float = ...,
        feed_inset_m: float = ...,
        nx_elements: int = ...,
        ny_elements: int = ...,
        spacing_wavelengths: float = ...,
        taper: Taper = ...,
        steer_theta_deg: float = ...,
        steer_phi_deg: float = ...,
        gnd_margin_m: float = ...,
        air_side_m: float = ...,
        air_below_m: float = ...,
        air_above_m: float = ...,
        pml_cells: int = ...,
        ntff_pml_margin: int = ...,
        ntff_decay_cycles: float | None = ...,
    ) -> PhasedArrayConfig:
        """A copy with the given fields changed."""
    @staticmethod
    def broadside_4x4() -> PhasedArrayConfig: ...
    @staticmethod
    def steered_30_45_4x4() -> PhasedArrayConfig: ...
    @staticmethod
    def linear_broadside_4x1() -> PhasedArrayConfig: ...
    @staticmethod
    def linear_steered_30_4x1() -> PhasedArrayConfig: ...
    @staticmethod
    def linear_binomial_4x1() -> PhasedArrayConfig: ...
    @staticmethod
    def linear_grating_lobe_3x1() -> PhasedArrayConfig:
        """Elements one wavelength apart, which have a second main lobe."""
    @staticmethod
    def presets() -> list[PhasedArrayConfig]:
        """Every preset above."""
    @property
    def label(self) -> str: ...
    @property
    def freq_hz(self) -> float: ...
    @property
    def resolution_m(self) -> float:
        """Cell width in the substrate."""
    @property
    def epsilon_r(self) -> float:
        """Permittivity of the substrate."""
    @property
    def substrate_height_m(self) -> float: ...
    @property
    def patch_length_m(self) -> float:
        """Size of each patch along x, the direction of its currents."""
    @property
    def patch_width_m(self) -> float:
        """Size of each patch along y."""
    @property
    def feed_inset_m(self) -> float:
        """Distance from each patch's -x edge to its feed."""
    @property
    def nx_elements(self) -> int: ...
    @property
    def ny_elements(self) -> int: ...
    @property
    def spacing_wavelengths(self) -> float:
        """Distance between elements in free-space wavelengths."""
    @property
    def spacing_m(self) -> float:
        """Distance between elements as built: at least a patch and two cells."""
    @property
    def taper(self) -> Taper:
        """How the feeds' amplitudes fall off towards the edges."""
    @property
    def steer_theta_deg(self) -> float:
        """Angle of the beam from +z."""
    @property
    def steer_phi_deg(self) -> float:
        """Direction the beam leans in, from +x towards +y."""
    @property
    def gnd_margin_m(self) -> float:
        """Ground and substrate beyond the outer patches."""
    @property
    def air_side_m(self) -> float: ...
    @property
    def air_below_m(self) -> float: ...
    @property
    def air_above_m(self) -> float: ...
    @property
    def pml_cells(self) -> int: ...
    @property
    def ntff_pml_margin(self) -> int:
        """Cells between the PML and the box whose surface fields give the far field."""
    @property
    def ntff_decay_cycles(self) -> float | None:
        """Cycles after which the far field has mostly forgotten the fields before them, or `None`
        if it weighs the whole run alike."""
    def analytical_pattern_dbi(
        self, theta_rad: ArrayLike, phi_rad: ArrayLike, peak_dbi: float = 0.0
    ) -> NDArray[np.float64]:
        """The analytical pattern (array factor times element factor) in dBi for pairs of angles,
        with its peak over them at `peak_dbi`."""
    def build(self) -> ContinuousScene:
        """The board, with a source `patch_{x}_{y}` per element and the far-field box
        `planar_array_ntff`. The ground plane is at `z = 0`."""
    def mesher(self) -> Mesher:
        """The mesher that `mesh` and `simulate` use."""
    def mesh(self) -> tuple[ContinuousScene, DiscreteScene, MeshReport]: ...
    def __eq__(self, other: object, /) -> bool: ...


class PhasedArraySimulation:
    """A `PhasedArrayConfig` on the GPU, driven by a continuous sine at `freq_hz`. Call `run`, or
    `step` it yourself, `steer` the beam, and `evaluate` the pattern.

    While a method of this class or of `simulation` runs, using either from another thread raises
    `RuntimeError`.
    """

    def __new__(
        cls,
        stream: GpuStream,
        config: PhasedArrayConfig,
        *,
        scene: ContinuousScene | None = None,
        mesher: Mesher | None = None,
    ) -> PhasedArraySimulation:
        """Meshes the array and bakes it onto `stream`. `scene` and `mesher` are as in
        `simulate`. Releases the GIL."""
    @property
    def config(self) -> PhasedArrayConfig:
        """The config, with the current steering and taper."""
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
    def sources(self) -> list[SourceHandle]:
        """The source of each element, with x varying fastest."""
    @property
    def far_field(self) -> NtffProbeHandle:
        """The far-field box, for other cuts with `Simulation.eval_ntff_far_field` and its
        variants."""
    def steer(
        self,
        theta_deg: float | None = None,
        phi_deg: float | None = None,
        taper: Taper | None = None,
    ) -> None:
        """Changes the beam's direction or the taper from the next step on. Arguments left out stay
        as they are.

        The far field still holds the fields of the old beam: `reset` the run, or set
        `ntff_decay_cycles` and run a few times that many cycles."""
    def steps_in(self, cycles: float) -> int:
        """Steps in `cycles` periods of the sine, rounded up."""
    def step(self, steps: int, ramp_cycles: float = ...) -> None:
        """Queues `steps` steps, with the sine ramping up over the run's first `ramp_cycles`.
        Releases the GIL."""
    def reset(self) -> None:
        """Clears the fields and the far field, ready for step 0."""
    def evaluate(self) -> PhasedArrayResults:
        """The pattern from the fields so far. Waits for the GPU, and releases the GIL."""
    def run(self, total_cycles: float = ..., ramp_cycles: float = ...) -> PhasedArrayResults:
        """Runs until `total_cycles` after the start, and returns the pattern. Releases the
        GIL."""


class PhasedArrayResults:
    """Directivity of an array: two cuts through its beam next to the analytical pattern, and the
    whole sphere."""

    @property
    def elevation_deg(self) -> NDArray[np.float64]:
        """Cut from the horizon behind the steering direction (-90) over +z (0) to the one it leans
        towards (90)."""
    @property
    def elevation_dbi(self) -> NDArray[np.float64]: ...
    @property
    def elevation_ref_dbi(self) -> NDArray[np.float64]:
        """The analytical pattern, with its peak at the measured one."""
    @property
    def azimuth_deg(self) -> NDArray[np.float64]:
        """Round +z at the beam's angle from it (25 degrees if the beam is steered by less than
        8)."""
    @property
    def azimuth_dbi(self) -> NDArray[np.float64]: ...
    @property
    def azimuth_ref_dbi(self) -> NDArray[np.float64]: ...
    @property
    def theta_peak_deg(self) -> float:
        """Peak of the elevation cut."""
    @property
    def phi_peak_deg(self) -> float:
        """Peak of the azimuth cut. It means little for a beam along +z."""
    @property
    def d_max_dbi(self) -> float:
        """Largest directivity towards +z."""
    @property
    def front_to_back_db(self) -> float: ...
    @property
    def elevation_corr(self) -> float:
        """Correlation of the elevation cut with the analytical one."""
    @property
    def elevation_rms_error_db(self) -> float:
        """RMS difference between the two, up to 75 degrees from +z. Levels more than 20 dB below the
        peak count as equal, as a real ground plane never has the perfect nulls of the formula."""
    @property
    def elevation_cut(self) -> FarFieldResult:
        """The raw evaluation behind `elevation_dbi`."""
    @property
    def azimuth_cut(self) -> FarFieldResult: ...
    @property
    def sphere(self) -> FarFieldResult:
        """The whole sphere, in rows of `sphere_shape[1]` azimuths."""
    @property
    def sphere_shape(self) -> tuple[int, int]:
        """Number of angles from +z, and of azimuths."""


def simulate(
    context: GpuContext,
    config: PhasedArrayConfig,
    *,
    scene: ContinuousScene | None = None,
    mesher: Mesher | None = None,
) -> PhasedArrayResults:
    """Meshes, bakes and runs an array for the default number of cycles. Releases the GIL.

    Pass `scene` to simulate your own version of `config.build()`, with shapes added or carved away.
    The phase of each feed and the theoretical pattern still come from `config`. `mesher` replaces `config.mesher()`, for
    example to refine around an added shape."""
