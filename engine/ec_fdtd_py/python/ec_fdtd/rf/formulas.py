"""Analytical RF transmission-line formulas for validating EC-FDTD simulations.

References
----------
- E. Hammerstad and O. Jensen, "Accurate Models for Microstrip Computer-Aided Design,"
  IEEE MTT-S International Microwave Symposium Digest, pp. 407–409, May 1980.
- H. A. Wheeler, "Transmission-Line Properties of a Strip on a Dielectric Sheet on a Plane,"
  IEEE Trans. Microwave Theory Tech., vol. MTT-25, no. 8, pp. 631–647, Aug. 1977.
- D. M. Pozar, *Microwave Engineering*, 4th ed., Wiley, 2012 (Ch. 3 & Ch. 4).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

# Solver constants in kernel_bake_rlc.wgsl use epsilon_0 = 8.85e-12, mu_0 = 1.26e-6
# (eta_0_solver = 377.3193 ohm vs SI 376.7303 ohm, a 0.16% difference).
# Use exact SI constants by default for standard analytical formulas.
EPSILON_0_SI: float = 8.8541878128e-12
MU_0_SI: float = 4.0 * math.pi * 1.0e-7
C0_SI: float = 1.0 / math.sqrt(EPSILON_0_SI * MU_0_SI)
ETA_0_SI: float = math.sqrt(MU_0_SI / EPSILON_0_SI)


@dataclass(frozen=True)
class MicrostripAnalytics:
    """Analytical quasi-static microstrip transmission-line parameters."""

    z0_ohms: float
    eps_eff: float
    phase_velocity_m_s: float
    effective_width_m: float
    width_over_height: float


def _hammerstad_z0_air(u: float) -> float:
    """Free-space microstrip impedance Z01(u) where u = W_eff / h (Hammerstad & Jensen 1980)."""
    f_u = 6.0 + (2.0 * math.pi - 6.0) * math.exp(-((30.666 / u) ** 0.7528))
    return (ETA_0_SI / (2.0 * math.pi)) * math.log(f_u / u + math.sqrt(1.0 + (2.0 / u) ** 2))


def _hammerstad_eps_eff(u: float, epsilon_r: float) -> float:
    """Effective relative permittivity (Hammerstad & Jensen 1980, Eq. 1–3)."""
    u4 = u**4
    u2 = u**2
    a = (
        1.0
        + (1.0 / 49.0) * math.log((u4 + (u / 52.0) ** 2) / (u4 + 0.432))
        + (1.0 / 18.7) * math.log(1.0 + (u / 18.1) ** 3)
    )
    b = 0.564 * ((epsilon_r - 0.9) / (epsilon_r + 3.0)) ** 0.053
    return 0.5 * (epsilon_r + 1.0) + 0.5 * (epsilon_r - 1.0) * ((1.0 + 10.0 / u) ** (-a * b))


def microstrip_hammerstad_jensen(
    width_m: float,
    height_m: float,
    epsilon_r: float,
    thickness_m: float = 0.0,
) -> MicrostripAnalytics:
    """Compute microstrip Z0 and effective permittivity via Hammerstad & Jensen (1980).

    Includes Hammerstad & Jensen's finite strip-thickness correction (Eq. 6–9) when
    ``thickness_m > 0``. Accurate to better than ~0.2% across 0.01 <= W/h <= 100.
    """
    if width_m <= 0.0 or height_m <= 0.0:
        raise ValueError("width_m and height_m must be positive")
    if epsilon_r < 1.0:
        raise ValueError("epsilon_r must be >= 1.0")
    if thickness_m < 0.0:
        raise ValueError("thickness_m must be >= 0.0")

    u = width_m / height_m
    if thickness_m > 0.0:
        t_h = thickness_m / height_m
        # Hammerstad & Jensen (1980) Eq. (6)-(7): finite-thickness width broadening
        delta_u1 = (
            (t_h / math.pi)
            * math.log(
                1.0
                + (4.0 * math.e) / (t_h * (1.0 / math.tanh(math.sqrt(6.517 * u))) ** 2)
            )
        )
        delta_ur = 0.5 * delta_u1 * (1.0 + 1.0 / math.cosh(math.sqrt(epsilon_r - 1.0)))
        u_1 = u + delta_u1
        u_r = u + delta_ur
    else:
        u_1 = u
        u_r = u

    eps_eff = _hammerstad_eps_eff(u_r, epsilon_r)
    if thickness_m > 0.0:
        # Thickness adjustment to effective permittivity (Hammerstad & Jensen Eq. 9)
        eps_eff = eps_eff * (_hammerstad_z0_air(u_1) / _hammerstad_z0_air(u_r)) ** 2
    z0_ohms = _hammerstad_z0_air(u_r) / math.sqrt(eps_eff)
    v_phase = C0_SI / math.sqrt(eps_eff)

    return MicrostripAnalytics(
        z0_ohms=z0_ohms,
        eps_eff=eps_eff,
        phase_velocity_m_s=v_phase,
        effective_width_m=u_r * height_m,
        width_over_height=u,
    )


def microstrip_wheeler(
    width_m: float,
    height_m: float,
    epsilon_r: float,
    thickness_m: float = 0.0,
) -> MicrostripAnalytics:
    """Compute microstrip Z0 and effective permittivity via Wheeler's (1977) closed-form model."""
    if width_m <= 0.0 or height_m <= 0.0:
        raise ValueError("width_m and height_m must be positive")
    if epsilon_r < 1.0:
        raise ValueError("epsilon_r must be >= 1.0")
    if thickness_m < 0.0:
        raise ValueError("thickness_m must be >= 0.0")

    w_eff = width_m
    if thickness_m > 0.0:
        # Wheeler's thickness width correction
        t = thickness_m
        w_eff = width_m + (t / math.pi) * (1.0 + math.log(4.0 * math.pi * width_m / t))
        if width_m / height_m > 0.5 / math.pi:
            w_eff = width_m + (t / math.pi) * (1.0 + math.log(2.0 * height_m / t))

    u = w_eff / height_m
    # Wheeler (1977) unified single-formula Z0
    term_a = (4.0 / u) * (
        (14.0 + 8.0 / epsilon_r) / 11.0 * (4.0 / u)
        + math.sqrt(
            ((14.0 + 8.0 / epsilon_r) / 11.0 * (4.0 / u)) ** 2
            + ((1.0 + 1.0 / epsilon_r) / 2.0) * (math.pi**2)
        )
    )
    z0_ohms = (ETA_0_SI / (2.0 * math.pi * math.sqrt(2.0 * (epsilon_r + 1.0)))) * math.log(
        1.0 + term_a
    )
    # Corresponding air-line impedance at epsilon_r = 1 gives eps_eff = (Z0_air / Z0)^2
    term_air = (4.0 / u) * (
        2.0 * (4.0 / u) + math.sqrt((2.0 * (4.0 / u)) ** 2 + math.pi**2)
    )
    z0_air = (ETA_0_SI / (4.0 * math.pi)) * math.log(1.0 + term_air)
    eps_eff = (z0_air / z0_ohms) ** 2
    v_phase = C0_SI / math.sqrt(eps_eff)

    return MicrostripAnalytics(
        z0_ohms=z0_ohms,
        eps_eff=eps_eff,
        phase_velocity_m_s=v_phase,
        effective_width_m=w_eff,
        width_over_height=width_m / height_m,
    )


def parallel_plate_impedance(
    width_m: float,
    height_m: float,
    epsilon_r: float = 1.0,
    mu_r: float = 1.0,
) -> float:
    """Exact TEM characteristic impedance Z0 = (h / W) * sqrt(mu / eps) of a parallel-plate line."""
    if width_m <= 0.0 or height_m <= 0.0:
        raise ValueError("width_m and height_m must be positive")
    return (height_m / width_m) * ETA_0_SI * math.sqrt(mu_r / epsilon_r)


def cascaded_line_sparams(
    freqs_hz: NDArray[np.float64],
    z_port: float,
    z_section: float,
    eps_eff_section: float,
    length_m: float,
    feed_length_m: float = 0.0,
    eps_eff_feed: float | None = None,
) -> tuple[NDArray[np.complex128], NDArray[np.complex128]]:
    """Analytical lossless 2-port S11(f) and S21(f) of a line section embedded in Z_port feeds.

    Parameters
    ----------
    freqs_hz:
        1D frequency array in Hz.
    z_port:
        Reference / feed line characteristic impedance in ohms.
    z_section:
        Characteristic impedance of the central mismatched section in ohms.
    eps_eff_section:
        Effective relative permittivity of the central section.
    length_m:
        Physical length of the central section in meters.
    feed_length_m:
        Total physical length of the Z_port feed sections between the two reference planes
        (added as pure phase delay ``exp(-j * beta_feed * feed_length_m)`` on S21 and S11).
    eps_eff_feed:
        Effective permittivity of the feed lines (defaults to ``eps_eff_section``).
    """
    beta_sec = 2.0 * math.pi * freqs_hz * math.sqrt(eps_eff_section) / C0_SI
    theta = beta_sec * length_m
    cos_t = np.cos(theta)
    sin_t = np.sin(theta)

    ratio = z_section / z_port
    inv_ratio = z_port / z_section
    denom = 2.0 * cos_t + 1j * (ratio + inv_ratio) * sin_t

    s11 = (1j * (ratio - inv_ratio) * sin_t) / denom
    s21 = 2.0 / denom

    if feed_length_m > 0.0:
        eps_f = eps_eff_section if eps_eff_feed is None else eps_eff_feed
        beta_feed = 2.0 * math.pi * freqs_hz * math.sqrt(eps_f) / C0_SI
        phase_total = np.exp(-1j * beta_feed * feed_length_m)
        s11 = s11 * phase_total
        s21 = s21 * phase_total

    return s11.astype(np.complex128), s21.astype(np.complex128)
