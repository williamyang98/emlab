"""Pure-NumPy unit tests for `em_lab.rf_math` analytical formulas and 2-port network utilities."""

from __future__ import annotations

import math

import numpy as np
import pytest

from em_lab.rf_math import (
    C0_SI,
    ETA_0_SI,
    cascaded_line_sparams,
    extract_two_port_network,
    microstrip_hammerstad_jensen,
    microstrip_wheeler,
    parallel_plate_impedance,
    recommended_gaussian_pulse,
)


def test_hammerstad_jensen_and_wheeler_agree_on_standard_microstrips() -> None:
    hj_50 = microstrip_hammerstad_jensen(width_m=1.92e-3, height_m=1.0e-3, epsilon_r=4.4)
    wh_50 = microstrip_wheeler(width_m=1.92e-3, height_m=1.0e-3, epsilon_r=4.4)
    assert hj_50.z0_ohms == pytest.approx(50.0, abs=0.5)
    assert wh_50.z0_ohms == pytest.approx(hj_50.z0_ohms, rel=0.02)
    assert hj_50.eps_eff == pytest.approx(wh_50.eps_eff, rel=0.02)
    assert 1.0 < hj_50.eps_eff < 4.4

    hj_air = microstrip_hammerstad_jensen(width_m=2.0e-3, height_m=1.0e-3, epsilon_r=1.0)
    assert hj_air.eps_eff == pytest.approx(1.0, abs=1e-9)
    assert hj_air.phase_velocity_m_s == pytest.approx(C0_SI, rel=1e-9)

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
    length = 5.0e-3
    f_quarter = C0_SI / (4.0 * math.sqrt(eps_eff) * length)
    f_half = 2.0 * f_quarter

    freqs = np.array([0.0, f_quarter, f_half, 1.5 * f_quarter], dtype=np.float64)
    s11, s21 = cascaded_line_sparams(freqs, z_port, z_sec, eps_eff, length)

    np.testing.assert_allclose(np.abs(s11) ** 2 + np.abs(s21) ** 2, 1.0, atol=1e-12)
    assert abs(s11[0]) == pytest.approx(0.0, abs=1e-12)
    assert abs(s11[2]) == pytest.approx(0.0, abs=1e-12)
    assert abs(s21[2]) == pytest.approx(1.0, abs=1e-12)
    expected_peak = abs(z_sec / z_port - z_port / z_sec) / (z_sec / z_port + z_port / z_sec)
    assert abs(s11[1]) == pytest.approx(expected_peak, rel=1e-12)


def test_extract_two_port_network_recovers_synthetic_ideal_line() -> None:
    dt = 0.35e-12
    z0_true = 50.0
    eps_eff_true = 3.24
    v_p = C0_SI / math.sqrt(eps_eff_true)
    sep_m = 4.0e-3
    delay_s = sep_m / v_p
    delay_steps = int(round(delay_s / dt))
    sep_exact = delay_steps * dt * v_p

    n = 1024
    pulse = recommended_gaussian_pulse(dt=dt, f_max_hz=15e9, num_steps=n).astype(np.float64)
    # Forward-only traveling wave with exact Yee dt/2 half-step stagger on I(t)
    v1_t = pulse
    v2_t = np.zeros_like(pulse)
    v2_t[delay_steps:] = pulse[:-delay_steps]
    i1_t = np.empty_like(v1_t)
    i2_t = np.empty_like(v2_t)
    # Half-step forward interpolation matches Yee I^{n+1/2}
    i1_t[:-1] = 0.5 * (v1_t[:-1] + v1_t[1:]) / z0_true
    i1_t[-1] = v1_t[-1] / z0_true
    i2_t[:-1] = 0.5 * (v2_t[:-1] + v2_t[1:]) / z0_true
    i2_t[-1] = v2_t[-1] / z0_true

    net = extract_two_port_network(
        v1_t=v1_t,
        i1_t=i1_t,
        v2_t=v2_t,
        i2_t=i2_t,
        dt=dt,
        port_separation_m=sep_exact,
        z_ref_ohms=z0_true,
    )
    band = (net.freqs_hz >= 2e9) & (net.freqs_hz <= 10e9)
    assert float(np.median(net.z0_port1[band].real)) == pytest.approx(z0_true, rel=0.01)
    assert float(np.median(net.eps_eff[band])) == pytest.approx(eps_eff_true, rel=0.01)
    assert float(np.median(np.abs(net.s11[band]))) < 0.02
    assert float(np.median(np.abs(net.s21[band]))) == pytest.approx(1.0, abs=0.01)

    # Also verify zero-DC bipolar excitation recovers the exact same phase branch / eps_eff
    bipolar = np.gradient(pulse)
    bipolar -= float(np.mean(bipolar))
    v1_b = bipolar
    v2_b = np.zeros_like(bipolar)
    v2_b[delay_steps:] = bipolar[:-delay_steps]
    i1_b = np.empty_like(v1_b)
    i2_b = np.empty_like(v2_b)
    i1_b[:-1] = 0.5 * (v1_b[:-1] + v1_b[1:]) / z0_true
    i1_b[-1] = v1_b[-1] / z0_true
    i2_b[:-1] = 0.5 * (v2_b[:-1] + v2_b[1:]) / z0_true
    i2_b[-1] = v2_b[-1] / z0_true
    net_b = extract_two_port_network(
        v1_t=v1_b,
        i1_t=i1_b,
        v2_t=v2_b,
        i2_t=i2_b,
        dt=dt,
        port_separation_m=sep_exact,
        z_ref_ohms=z0_true,
    )
    assert float(np.median(net_b.eps_eff[band])) == pytest.approx(eps_eff_true, rel=0.01)
