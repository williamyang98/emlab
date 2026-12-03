"""Unit tests for analytical RF microstrip and S-parameter reference formulas."""

from __future__ import annotations

import math

import numpy as np
import pytest

from ec_fdtd.rf import (
    C0_SI,
    ETA_0_SI,
    cascaded_line_sparams,
    microstrip_hammerstad_jensen,
    microstrip_wheeler,
    parallel_plate_impedance,
)


def test_hammerstad_jensen_and_wheeler_agree_on_standard_microstrips() -> None:
    # Classic zero-thickness 50 ohm FR-4 (eps_r = 4.4) microstrip has W/h ~= 1.92
    hj_50 = microstrip_hammerstad_jensen(width_m=1.92e-3, height_m=1.0e-3, epsilon_r=4.4)
    wh_50 = microstrip_wheeler(width_m=1.92e-3, height_m=1.0e-3, epsilon_r=4.4)
    assert hj_50.z0_ohms == pytest.approx(50.0, abs=0.5)
    assert wh_50.z0_ohms == pytest.approx(hj_50.z0_ohms, rel=0.02)
    assert hj_50.eps_eff == pytest.approx(wh_50.eps_eff, rel=0.02)
    assert 1.0 < hj_50.eps_eff < 4.4

    # Air microstrip must have eps_eff == 1.0 and v_phase == c0
    hj_air = microstrip_hammerstad_jensen(width_m=2.0e-3, height_m=1.0e-3, epsilon_r=1.0)
    assert hj_air.eps_eff == pytest.approx(1.0, abs=1e-9)
    assert hj_air.phase_velocity_m_s == pytest.approx(C0_SI, rel=1e-9)

    # Wider traces decrease impedance monotonically; nonzero copper thickness lowers Z0 slightly
    z_narrow = microstrip_hammerstad_jensen(0.5e-3, 1.0e-3, 4.4).z0_ohms
    z_mid = microstrip_hammerstad_jensen(1.86e-3, 1.0e-3, 4.4).z0_ohms
    z_wide = microstrip_hammerstad_jensen(4.0e-3, 1.0e-3, 4.4).z0_ohms
    assert z_narrow > z_mid > z_wide

    z_thick = microstrip_hammerstad_jensen(1.86e-3, 1.0e-3, 4.4, thickness_m=0.1e-3).z0_ohms
    assert z_thick < z_mid


def test_parallel_plate_impedance_exact() -> None:
    z_air = parallel_plate_impedance(width_m=2.0e-3, height_m=1.0e-3, epsilon_r=1.0)
    assert z_air == pytest.approx(0.5 * ETA_0_SI, rel=1e-9)
    z_fr4 = parallel_plate_impedance(width_m=2.0e-3, height_m=1.0e-3, epsilon_r=4.0)
    assert z_fr4 == pytest.approx(0.25 * ETA_0_SI, rel=1e-9)


def test_cascaded_line_sparams_passivity_and_resonances() -> None:
    z_port = 50.0
    z_sec = 25.0
    eps_eff = 4.0
    length = 5.0e-3  # v_p = c0 / 2 -> quarter-wave at f_q = c0 / (8 * 5mm) = 7.5 GHz
    f_quarter = C0_SI / (4.0 * math.sqrt(eps_eff) * length)
    f_half = 2.0 * f_quarter

    freqs = np.array([0.0, f_quarter, f_half, 1.5 * f_quarter], dtype=np.float64)
    s11, s21 = cascaded_line_sparams(freqs, z_port, z_sec, eps_eff, length)

    # Lossless energy conservation: |S11|^2 + |S21|^2 == 1 at every frequency
    np.testing.assert_allclose(np.abs(s11) ** 2 + np.abs(s21) ** 2, 1.0, atol=1e-12)
    # DC and half-wave resonance: zero reflection, full transmission
    assert abs(s11[0]) == pytest.approx(0.0, abs=1e-12)
    assert abs(s11[2]) == pytest.approx(0.0, abs=1e-12)
    assert abs(s21[2]) == pytest.approx(1.0, abs=1e-12)
    # Quarter-wave peak reflection magnitude: |S11| = |Z_sec/Z_port - Z_port/Z_sec| / (Z_sec/Z_port + Z_port/Z_sec)
    expected_peak = abs(z_sec / z_port - z_port / z_sec) / (z_sec / z_port + z_port / z_sec)
    assert abs(s11[1]) == pytest.approx(expected_peak, rel=1e-12)
