"""`em_lab.rf_math`: formulas against known values, S-parameters of synthetic lines, and arguments."""

from __future__ import annotations

import math

import numpy as np
import pytest

from em_lab import rf_math
from em_lab.rf_math import (
    C0_SI,
    ETA_0_SI,
    LineMode,
    cascaded_line_sparams,
    extract_two_port_network,
    microstrip_hammerstad_jensen,
    microstrip_wheeler,
    parallel_plate_impedance,
    recommended_gaussian_pulse,
)


def test_a_line_mode_derives_everything_per_length() -> None:
    mode = LineMode(50.0, 4.0)
    assert mode.delay_s_per_m == pytest.approx(2.0 / C0_SI)
    assert mode.phase_velocity_m_s == pytest.approx(C0_SI / 2.0)
    assert mode.inductance_h_per_m == pytest.approx(50.0 * 2.0 / C0_SI)
    assert mode.capacitance_f_per_m == pytest.approx(2.0 / C0_SI / 50.0)
    assert repr(mode) == "LineMode(z0_ohms=50.0, eps_eff=4.0)"
    for z0_ohms, eps_eff in [(0.0, 4.0), (50.0, -1.0), (math.nan, 4.0)]:
        with pytest.raises(ValueError, match="must be positive"):
            LineMode(z0_ohms, eps_eff)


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


def test_widths_invert_the_impedance_formulas() -> None:
    w = rf_math.microstrip_width_for_z0(50.0, height_m=0.2e-3, epsilon_r=4.4, thickness_m=35e-6)
    assert microstrip_hammerstad_jensen(w, 0.2e-3, 4.4, 35e-6).z0_ohms == pytest.approx(50.0, abs=1e-6)
    w = rf_math.coupled_microstrip_width_for_zdiff(100.0, gap_m=0.2e-3, height_m=0.2e-3, epsilon_r=4.4)
    pair = rf_math.coupled_microstrip_kirschning_jansen(w, 0.2e-3, 0.2e-3, 4.4)
    assert pair.z_diff_ohms == pytest.approx(100.0, abs=1e-6)
    assert pair.z_diff_ohms == pytest.approx(2.0 * pair.z0_odd_ohms)
    assert pair.z0_odd_ohms < pair.z0_single_ohms < pair.z0_even_ohms
    with pytest.raises(ValueError):
        rf_math.microstrip_width_for_z0(1e6, height_m=0.2e-3, epsilon_r=4.4)


def test_striplines_and_vias_reach_their_textbook_limits() -> None:
    line = rf_math.stripline_cohn(0.2e-3, 0.2e-3, 4.0, 0.2e-3, 4.0)
    assert line.eps_eff == pytest.approx(4.0)
    far = rf_math.coupled_stripline_cohn(0.2e-3, 5e-3, 0.4e-3, 4.0)
    assert far.z0_odd_ohms == pytest.approx(line.z0_ohms, rel=1e-3)  # a wide gap decouples the pair
    assert far.coupling_k == pytest.approx(0.0, abs=1e-3)

    closed = rf_math.coax_cage_impedance(0.1e-3, 0.8e-3, 0.1e-3, rods=8, epsilon_r=4.0)
    solved = rf_math.coax_cage_impedance_2d(0.1e-3, 0.8e-3, 0.1e-3, rods=8, epsilon_r=4.0)
    assert solved == pytest.approx(closed, rel=0.05)
    bare = rf_math.diff_coax_cage_impedance_2d(0.1e-3, 0.8e-3, [], 0.1e-3, epsilon_r=1.0)
    twin_lead = ETA_0_SI / math.pi * math.acosh(0.8 / 0.2)
    assert bare.z_diff_ohms == pytest.approx(twin_lead, rel=1e-3)
    assert bare.z_common_ohms is None
    assert "z_common_ohms=None" in repr(bare)


def test_tdr_reads_a_resistive_step_and_stays_finite_for_an_open() -> None:
    pulse = recommended_gaussian_pulse(1e-12, 20e9, 400).astype(np.float64)
    echo = np.zeros_like(pulse)
    echo[150:] = 0.2 * pulse[:-150]
    rho, z = rf_math.tdr_step_impedance(pulse, echo, z_ref_ohms=50.0)
    assert rho[0] == pytest.approx(0.0, abs=1e-9) and z[0] == pytest.approx(50.0)
    assert rho[-1] == pytest.approx(0.2, rel=1e-6) and z[-1] == pytest.approx(75.0, rel=1e-6)
    _, z_open = rf_math.tdr_step_impedance(pulse, pulse)
    assert np.isfinite(z_open).all() and z_open[-1] > 1e4


def test_tdr_profile_places_a_step_along_its_path() -> None:
    dt = 1e-12
    pulse = recommended_gaussian_pulse(dt, 40e9, 800).astype(np.float64)
    t0 = float(pulse.argmax()) * dt
    echo = np.zeros_like(pulse)
    echo[200:] = 0.2 * pulse[:-200]  # 50 to 75 ohm, 200 ps away and back
    path = [
        rf_math.TdrSection("feed", length_m=20e-3, velocity_m_s=2e8),
        rf_math.TdrSection("load", length_m=10e-3, velocity_m_s=1e8),
    ]
    tdr = rf_math.tdr_profile(pulse, echo, dt, t0_s=t0, path=path)
    feed, load = tdr.regions
    assert (feed.name, load.name) == ("feed", "load") and path[0].round_trip_s == feed.end_s
    assert (load.start_m, load.end_m) == pytest.approx((20e-3, 30e-3))
    assert feed.min_ohms == pytest.approx(50.0, abs=1e-3)
    assert load.max_ohms == pytest.approx(75.0, rel=1e-4)
    assert tdr.median_ohms(250e-12, 400e-12) == pytest.approx(75.0, rel=1e-4)
    assert tdr.median_ohms(1.0, 2.0) is None
    assert tdr.distance_m is not None
    edge = np.interp(0.1, tdr.rho, tdr.distance_m)  # half way up the step
    assert edge == pytest.approx(20e-3, abs=0.2e-3)
    assert tdr.overall is not None and tdr.overall.end_m == load.end_m

    bare = rf_math.tdr_profile(pulse, echo, dt)
    assert (bare.distance_m, bare.regions, bare.overall, bare.time_s[0]) == (None, [], None, 0.0)
    np.testing.assert_array_equal(bare.z_ohms, rf_math.tdr_step_impedance(pulse, echo)[1])


def test_pulses_span_their_window_and_bipolar_has_no_dc() -> None:
    dt, f_max = 0.2e-12, 20e9
    steps = rf_math.gaussian_pulse_steps(dt, f_max)
    pulse = recommended_gaussian_pulse(dt, f_max, steps)
    assert pulse.dtype == np.float32 and len(pulse) == steps
    assert pulse.max() == pytest.approx(1.0, abs=1e-3) and abs(pulse[[0, -1]]).max() < 1e-4
    bipolar = rf_math.bipolar_gaussian_pulse(dt, f_max)
    assert len(bipolar) == steps
    assert float(bipolar.mean()) == pytest.approx(0.0, abs=1e-6)
    assert len(rf_math.bipolar_gaussian_pulse(dt, f_max, num_steps=77)) == 77


def test_planar_array_steers_and_broadcasts_its_angles() -> None:
    k0 = 2.0 * math.pi
    weights = rf_math.array_taper_weights(4, "binomial")
    np.testing.assert_array_equal(weights, [1.0, 3.0, 3.0, 1.0])
    bx, by = rf_math.planar_array_progressive_phases(k0, 0.5, 0.5, math.radians(30), 0.0)
    theta = np.radians(np.arange(0, 91))
    phi = np.array([[0.0], [math.pi]])
    power = rf_math.planar_array_factor_power(0.5, 0.5, k0, bx, by, weights, [1.0, 1.0], theta, phi)
    assert power.shape == (2, 91)
    assert np.unravel_index(power.argmax(), power.shape) == (0, 30)
    single = rf_math.planar_array_factor_power(
        0.5, 0.5, k0, bx, by, weights, [1.0, 1.0], math.radians(30), 0.0
    )
    assert isinstance(single, float) and single == pytest.approx((8.0 * 2.0) ** 2)
    patch = rf_math.rectangular_patch_element_factor_power(0.3, 0.4, k0, theta, 0.0)
    assert patch.argmax() == 0 and patch[-1] == pytest.approx(0.0, abs=1e-12)
    with pytest.raises(ValueError, match="binomial"):
        rf_math.array_taper_weights(4, "chebyshev")  # type: ignore[arg-type]


def test_array_arguments_take_any_real_sequence() -> None:
    dt = 1e-12
    v = np.arange(64, dtype=np.float64)
    expected = rf_math.compute_port_spectrum(v, v, dt)
    for same in (v.tolist(), v.astype(np.float32), np.repeat(v, 2)[::2]):
        for got, want in zip(rf_math.compute_port_spectrum(same, v, dt), expected, strict=True):
            np.testing.assert_array_equal(got, want)
    f, _, _ = rf_math.compute_port_spectrum(v, v, dt, record_stride=2, min_nfft=1000)
    assert f[1] == pytest.approx(1.0 / (1024 * 2 * dt))


def test_invalid_arguments_raise_value_error() -> None:
    v = np.ones(16)
    for call in (
        lambda: microstrip_hammerstad_jensen(-1.0, 1.0, 4.4),
        lambda: recommended_gaussian_pulse(0.0, 1e9, 10),
        lambda: rf_math.compute_port_spectrum(v, v[:-1], 1e-12),
        lambda: rf_math.compute_port_spectrum([], [], 1e-12),
        lambda: rf_math.compute_port_spectrum(v, v, 1e-12, record_stride=0),
        lambda: extract_two_port_network(v, v, v[:-1], v[:-1], 1e-12, 1e-3),
        lambda: extract_two_port_network(v, v, v, v, 1e-12, 1e-3, z_ref_ohms=0.0),
        lambda: rf_math.tdr_step_impedance(v, v[:-1]),
        lambda: rf_math.tdr_profile(v, v, 0.0),
        lambda: rf_math.TdrSection("feed", 0.0, 2e8),
    ):
        with pytest.raises(ValueError):
            call()
    a = extract_two_port_network(v, v, v, v, 1e-12, 1e-3)
    b = extract_two_port_network(v, v, v, v, 1e-12, 1e-3, min_nfft=64)
    with pytest.raises(ValueError, match="same frequencies"):
        rf_math.extract_thru_deembedded_sparams(a, b)
