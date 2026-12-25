"""Type stubs for the compiled `em_lab._native.rf_math`.

Lengths are in metres, frequencies in hertz, angles in radians and impedances in ohms. Array
arguments take anything `numpy.asarray` does. Invalid arguments raise `ValueError`.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal, overload

import numpy as np
from numpy.typing import ArrayLike, NDArray

EPSILON_0_SI: float
MU_0_SI: float
C0_SI: float
ETA_0_SI: float


class LineMode:
    """One wave on a lossless line. Its impedance and effective permittivity fix everything else."""

    def __new__(cls, z0_ohms: float, eps_eff: float) -> LineMode: ...
    @property
    def z0_ohms(self) -> float: ...
    @property
    def eps_eff(self) -> float: ...
    @property
    def phase_velocity_m_s(self) -> float: ...
    @property
    def delay_s_per_m(self) -> float: ...
    @property
    def inductance_h_per_m(self) -> float: ...
    @property
    def capacitance_f_per_m(self) -> float: ...


class LineModes:
    """The modes of a trace or a symmetric pair. Those that do not apply, or were not measured, are
    `None`."""

    @property
    def single(self) -> LineMode | None:
        """The only mode of a single trace."""
    @property
    def even(self) -> LineMode | None:
        """Each trace of a pair against ground, with both driven alike."""
    @property
    def odd(self) -> LineMode | None:
        """Each trace of a pair against ground, with the two driven against each other."""
    @property
    def differential(self) -> LineMode | None:
        """The odd mode seen between the two traces: twice its impedance."""
    @property
    def common(self) -> LineMode | None:
        """The even mode seen from both traces in parallel: half its impedance."""
    @property
    def coupling_k(self) -> float | None:
        """`(even.z0_ohms - odd.z0_ohms) / (even.z0_ohms + odd.z0_ohms)`."""


class MicrostripAnalytics:
    """Analytical quasi-static microstrip parameters."""

    @property
    def z0_ohms(self) -> float: ...
    @property
    def eps_eff(self) -> float: ...
    @property
    def phase_velocity_m_s(self) -> float: ...
    @property
    def effective_width_m(self) -> float: ...
    @property
    def width_over_height(self) -> float: ...


class CoupledMicrostripAnalytics:
    """Analytical quasi-static parameters of an edge-coupled microstrip pair."""

    @property
    def z0_single_ohms(self) -> float:
        """Impedance of one trace on its own."""
    @property
    def eps_eff_single(self) -> float: ...
    @property
    def z0_even_ohms(self) -> float: ...
    @property
    def z0_odd_ohms(self) -> float: ...
    @property
    def z_diff_ohms(self) -> float:
        """`2 * z0_odd_ohms`."""
    @property
    def z_common_ohms(self) -> float:
        """`z0_even_ohms / 2`."""
    @property
    def z0_geom_mean_ohms(self) -> float: ...
    @property
    def coupling_k(self) -> float:
        """`(z0_even - z0_odd) / (z0_even + z0_odd)`."""
    @property
    def coupling_db(self) -> float: ...
    @property
    def eps_eff_even(self) -> float: ...
    @property
    def eps_eff_odd(self) -> float: ...
    @property
    def vp_even_m_s(self) -> float: ...
    @property
    def vp_odd_m_s(self) -> float: ...
    @property
    def modal_velocity_skew(self) -> float:
        """`(vp_odd - vp_even) / vp_even`."""
    @property
    def width_over_height(self) -> float: ...
    @property
    def gap_over_height(self) -> float: ...


class StriplineAnalytics:
    """Analytical quasi-TEM stripline parameters."""

    @property
    def z0_ohms(self) -> float: ...
    @property
    def eps_eff(self) -> float: ...
    @property
    def phase_velocity_m_s(self) -> float: ...
    @property
    def total_plate_spacing_m(self) -> float: ...


class CoupledStriplineAnalytics:
    """Analytical parameters of a symmetric edge-coupled stripline pair."""

    @property
    def z0_even_ohms(self) -> float: ...
    @property
    def z0_odd_ohms(self) -> float: ...
    @property
    def z_diff_ohms(self) -> float: ...
    @property
    def z_common_ohms(self) -> float: ...
    @property
    def coupling_k(self) -> float: ...
    @property
    def coupling_db(self) -> float: ...
    @property
    def eps_eff(self) -> float: ...
    @property
    def phase_velocity_m_s(self) -> float: ...


class DiffCoaxAnalytics:
    """Modal impedances of a differential via pair.

    The common-mode fields are `None` without return vias.
    """

    @property
    def z_diff_ohms(self) -> float: ...
    @property
    def z_common_ohms(self) -> float | None: ...
    @property
    def z0_odd_ohms(self) -> float: ...
    @property
    def z0_even_ohms(self) -> float | None: ...
    @property
    def coupling_k(self) -> float | None: ...


class TwoPortNetworkResult:
    """Frequency-domain line parameters and S-parameters between two ports.

    Every access to an array returns a new copy.
    """

    @property
    def freqs_hz(self) -> NDArray[np.float64]: ...
    @property
    def z0_port1(self) -> NDArray[np.complex128]: ...
    @property
    def z0_port2(self) -> NDArray[np.complex128]: ...
    @property
    def eps_eff(self) -> NDArray[np.float64]: ...
    @property
    def s11(self) -> NDArray[np.complex128]: ...
    @property
    def s21(self) -> NDArray[np.complex128]: ...
    @property
    def v1_f(self) -> NDArray[np.complex128]: ...
    @property
    def i1_f(self) -> NDArray[np.complex128]: ...
    @property
    def v2_f(self) -> NDArray[np.complex128]: ...
    @property
    def i2_f(self) -> NDArray[np.complex128]: ...
    @property
    def z_ref_ohms(self) -> float: ...


def microstrip_hammerstad_jensen(
    width_m: float, height_m: float, epsilon_r: float, thickness_m: float = 0.0
) -> MicrostripAnalytics:
    """Microstrip impedance and effective permittivity, with the finite-thickness correction.

    E. Hammerstad and O. Jensen, "Accurate Models for Microstrip Computer-Aided Design", IEEE
    MTT-S Digest, 1980."""


def microstrip_wheeler(
    width_m: float, height_m: float, epsilon_r: float, thickness_m: float = 0.0
) -> MicrostripAnalytics:
    """Microstrip impedance and effective permittivity.

    H. A. Wheeler, "Transmission-Line Properties of a Strip on a Dielectric Sheet on a Plane",
    IEEE Trans. MTT-25, 1977."""


def microstrip_width_for_z0(
    z0_ohms: float, height_m: float, epsilon_r: float, thickness_m: float = 0.0
) -> float:
    """The trace width whose Hammerstad-Jensen impedance is `z0_ohms`."""


def coupled_microstrip_kirschning_jansen(
    width_m: float, gap_m: float, height_m: float, epsilon_r: float, thickness_m: float = 0.0
) -> CoupledMicrostripAnalytics:
    """Static parameters of an edge-coupled microstrip pair, `gap_m` between the trace edges.

    M. Kirschning and R. H. Jansen, IEEE Trans. MTT-32, January 1984, pp. 83-90."""


def coupled_microstrip_width_for_zdiff(
    z_diff_ohms: float, gap_m: float, height_m: float, epsilon_r: float, thickness_m: float = 0.0
) -> float:
    """The trace width whose Kirschning-Jansen differential impedance is `z_diff_ohms`."""


def stripline_cohn(
    width_m: float,
    height_below_m: float,
    er_below: float,
    height_above_m: float,
    er_above: float,
    thickness_m: float = 0.0,
) -> StriplineAnalytics:
    """A centred or offset stripline between two planes, with a dielectric on each side.

    S. B. Cohn, "Characteristic Impedance of the Shielded-Strip Transmission Line", IRE Trans.
    MTT-2, 1954, and H. A. Wheeler, "Transmission-Line Properties of a Strip Line Between Parallel
    Planes", IEEE Trans. MTT-26, 1978, for thick copper; offset and mixed dielectrics after
    B. C. Wadell, 1991, Ch. 3.5."""


def coupled_stripline_cohn(
    width_m: float, gap_m: float, plate_spacing_m: float, epsilon_r: float, thickness_m: float = 0.0
) -> CoupledStriplineAnalytics:
    """A symmetric edge-coupled stripline pair, `plate_spacing_m` from plane to plane.

    S. B. Cohn, "Shielded Coupled-Strip Transmission Line", IRE Trans. MTT-3, 1955."""


def parallel_plate_impedance(
    width_m: float, height_m: float, epsilon_r: float = 1.0, mu_r: float = 1.0
) -> float:
    """`(height / width) * ETA_0_SI * sqrt(mu_r / epsilon_r)`, ignoring fringing."""


def coax_cage_impedance(
    barrel_radius_m: float, cage_radius_m: float, rod_radius_m: float, rods: int, epsilon_r: float
) -> float:
    """Closed-form impedance of a via inside a ring of `rods` return vias.

    Reads a few percent high when the return vias are fat or close; `coax_cage_impedance_2d`
    solves that exactly."""


def coax_cage_impedance_2d(
    barrel_radius_m: float,
    cage_radius_m: float,
    rod_radius_m: float,
    rods: int,
    epsilon_r: float,
    points: int = 48,
) -> float:
    """The via of `coax_cage_impedance` solved numerically, with `points` line charges per barrel."""


def diff_coax_cage_impedance_2d(
    barrel_radius_m: float,
    via_pitch_m: float,
    rod_positions: Sequence[tuple[float, float]],
    rod_radius_m: float,
    epsilon_r: float,
    points: int = 48,
) -> DiffCoaxAnalytics:
    """Modal impedances of two vias `via_pitch_m` apart along y, solved numerically.

    `rod_positions` are the return vias' `(x, y)` from the pair's midpoint; it may be empty."""


def recommended_gaussian_pulse(
    dt: float,
    f_max_hz: float,
    num_steps: int,
    amplitude: float = 1.0,
    attenuation_db_at_fmax: float = 20.0,
    delay_sigmas: float = 5.0,
) -> NDArray[np.float32]:
    """A Gaussian pulse whose spectrum has dropped by `attenuation_db_at_fmax` at `f_max_hz`."""


def gaussian_pulse_steps(
    dt: float, f_max_hz: float, attenuation_db_at_fmax: float = 20.0, delay_sigmas: float = 5.0
) -> int:
    """Steps `recommended_gaussian_pulse` needs to rise and fall back to zero."""


def bipolar_gaussian_pulse(
    dt: float, f_max_hz: float, num_steps: int | None = None
) -> NDArray[np.float32]:
    """A differentiated Gaussian with no DC, peaking at 1. Just long enough by default."""


def compute_port_spectrum(
    v_t: ArrayLike, i_t: ArrayLike, dt: float, record_stride: int = 1, min_nfft: int = 0
) -> tuple[NDArray[np.float64], NDArray[np.complex128], NDArray[np.complex128]]:
    """`(freqs_hz, V(f), I(f))` of a port's traces, recorded every `record_stride` steps of `dt`.

    The solver records the current half a step after the voltage; `I(f)` is shifted back to match.
    The traces are zero-padded to a power of two of at least `min_nfft` samples. Bins are
    `1 / (nfft * dt * record_stride)` apart, so for a given resolution a finer mesh needs more."""


def extract_two_port_network(
    v1_t: ArrayLike,
    i1_t: ArrayLike,
    v2_t: ArrayLike,
    i2_t: ArrayLike,
    dt: float,
    port_separation_m: float,
    z_ref_ohms: float | None = None,
    record_stride: int = 1,
    min_nfft: int = 0,
) -> TwoPortNetworkResult:
    """Impedance, effective permittivity, S11 and S21 from two ports on one line.

    Both currents are positive from port 1 towards port 2, and the line must continue past port 2
    without reflections. Without `z_ref_ohms`, the reference is the median impedance at port 1
    over the pulse's band. See `compute_port_spectrum` for `record_stride` and `min_nfft`."""


def extract_thru_deembedded_sparams(
    dut: TwoPortNetworkResult, thru: TwoPortNetworkResult
) -> tuple[NDArray[np.complex128], NDArray[np.complex128]]:
    """`(S11, S21)` of `dut`, taking the incident wave from `thru`: the same run on a uniform line."""


def cascaded_line_sparams(
    freqs_hz: ArrayLike,
    z_port: float,
    z_section: float,
    eps_eff_section: float,
    length_m: float,
    feed_length_m: float = 0.0,
    eps_eff_feed: float | None = None,
) -> tuple[NDArray[np.complex128], NDArray[np.complex128]]:
    """`(S11, S21)` of a lossless line section between `z_port` feeds.

    `feed_length_m` is the total feed length between the reference planes; its permittivity
    defaults to the section's."""


def tdr_step_impedance(
    incident: ArrayLike, reflected: ArrayLike, z_ref_ohms: float = 50.0
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """`(rho, Z)` over time that a step would see, from the waves any pulse left at a port.

    The waves of a port's traces are `(V + z_ref * I) / 2` and `(V - z_ref * I) / 2`. `rho` is
    clamped to +/-0.999, so shorts and opens stay finite."""


class TdrSection:
    """A uniform stretch of the path that a TDR trace looks down."""

    def __new__(cls, name: str, length_m: float, velocity_m_s: float) -> TdrSection:
        """`velocity_m_s` is the phase velocity along the section, such as
        `MicrostripAnalytics.phase_velocity_m_s` or `C0_SI / sqrt(eps_eff)`."""
    @property
    def name(self) -> str: ...
    @property
    def length_m(self) -> float: ...
    @property
    def velocity_m_s(self) -> float:
        """Phase velocity along the section."""
    @property
    def round_trip_s(self) -> float:
        """Time to the end of the section and back."""
    def __eq__(self, other: object, /) -> bool: ...


class TdrRegion:
    """What a TDR trace reads over one section of its path, between two round-trip times and two
    distances from the port."""

    @property
    def name(self) -> str: ...
    @property
    def start_s(self) -> float: ...
    @property
    def end_s(self) -> float: ...
    @property
    def start_m(self) -> float: ...
    @property
    def end_m(self) -> float: ...
    @property
    def samples(self) -> int: ...
    @property
    def min_ohms(self) -> float: ...
    @property
    def mean_ohms(self) -> float: ...
    @property
    def max_ohms(self) -> float: ...
    @property
    def std_ohms(self) -> float: ...
    def __eq__(self, other: object, /) -> bool: ...


class TdrProfile:
    """Impedance against round-trip time, as a reflectometer shows it.

    Every access to an array returns a new copy.
    """

    @property
    def time_s(self) -> NDArray[np.float64]:
        """Round-trip time of each sample: 0 when the centre of the pulse leaves the port."""
    @property
    def distance_m(self) -> NDArray[np.float64] | None:
        """Distance from the port of each sample, or `None` without a path. It is 0 before time 0,
        and carries on past the end of the path at the last section's velocity."""
    @property
    def rho(self) -> NDArray[np.float64]:
        """Reflection coefficient of the step."""
    @property
    def z_ohms(self) -> NDArray[np.float64]: ...
    @property
    def regions(self) -> list[TdrRegion]:
        """One per section of the path that the trace reaches."""
    @property
    def overall(self) -> TdrRegion | None:
        """The whole path, or `None` without one."""
    def median_ohms(self, start_s: float, end_s: float) -> float | None:
        """Median impedance between two round-trip times, or `None` without a sample there."""


def tdr_profile(
    incident: ArrayLike,
    reflected: ArrayLike,
    dt: float,
    z_ref_ohms: float = 50.0,
    t0_s: float = 0.0,
    path: Sequence[TdrSection] = ...,
) -> TdrProfile:
    """`tdr_step_impedance` with a time axis and, given the `path` from the port on, a distance
    axis and the impedance of each section.

    `t0_s` is when the centre of the incident pulse is at the port. The trace is smeared by the
    pulse's rise time, so a short section does not reach its impedance."""


def array_taper_weights(
    n: int, taper: Literal["uniform", "binomial"] = "uniform"
) -> NDArray[np.float64]:
    """Unnormalised element amplitudes along one array axis (Balanis 4e, Ch. 6.8.2)."""


def planar_array_progressive_phases(
    k0: float, dx_m: float, dy_m: float, theta_0_rad: float, phi_0_rad: float
) -> tuple[float, float]:
    """Phase steps `(beta_x, beta_y)` steering a planar array to `(theta_0, phi_0)` (Balanis 6-88)."""


@overload
def planar_array_factor_power(
    dx_m: float,
    dy_m: float,
    k0: float,
    beta_x: float,
    beta_y: float,
    weights_x: ArrayLike,
    weights_y: ArrayLike,
    theta_rad: float,
    phi_rad: float,
) -> float:
    """`|AF|^2` of a rectangular array (Balanis 6-85). The angles broadcast together."""


@overload
def planar_array_factor_power(
    dx_m: float,
    dy_m: float,
    k0: float,
    beta_x: float,
    beta_y: float,
    weights_x: ArrayLike,
    weights_y: ArrayLike,
    theta_rad: ArrayLike,
    phi_rad: ArrayLike,
) -> NDArray[np.float64]: ...


@overload
def rectangular_patch_element_factor_power(
    length_m: float,
    width_m: float,
    k0: float,
    theta_rad: float,
    phi_rad: float,
) -> float:
    """Radiated power pattern of a patch resonant along x (Balanis 14-43). The angles broadcast together."""


@overload
def rectangular_patch_element_factor_power(
    length_m: float,
    width_m: float,
    k0: float,
    theta_rad: ArrayLike,
    phi_rad: ArrayLike,
) -> NDArray[np.float64]: ...
