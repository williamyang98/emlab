"""End-to-end 3D FDTD validation of 2-port S-parameters on a stepped-impedance microstrip.

Builds a 50-ohm microstrip feed line transitioning into a wide low-impedance (~28 ohm) central
section of length L and back to a 50-ohm exit line. Validates:
1. Direct power-wave (V, I) S-parameters agree closely with thru-deembedded incident-subtraction
   S-parameters.
2. Both |S11(f)| and |S21(f)| match the analytical lossless 2-port ABCD formula across the
   quasi-static to quarter-wave passband.
3. Quarter-wave reflection peak, half-wave reflection dip, and lossless power conservation
   (|S11|^2 + |S21|^2 ~= 1) are reproduced.
"""

from __future__ import annotations

import numpy as np

from ec_fdtd.rf import (
    SteppedMicrostripSpec,
    build_stepped_microstrip_testbench,
    cascaded_line_sparams,
    extract_thru_deembedded_sparams,
)


def test_stepped_impedance_microstrip_sparams_match_analytical_abcd() -> None:
    step_spec = SteppedMicrostripSpec(
        feed_width_cells=7,
        section_width_cells=18,
        section_length_cells=32,
        substrate_height_cells=4,
        cell_size_m=0.2e-3,
        epsilon_r=4.4,
    )
    thru_spec = SteppedMicrostripSpec(
        feed_width_cells=7,
        section_width_cells=7,
        section_length_cells=32,
        substrate_height_cells=4,
        cell_size_m=0.2e-3,
        epsilon_r=4.4,
    )

    f_max = 15.0e9
    num_steps = 2000
    nfft = 4096

    # 1. Run uniform feed thru line to obtain reference impedance and incident wave V1_inc(f)
    tb_thru = build_stepped_microstrip_testbench(thru_spec)
    net_thru, _ = tb_thru.run_gaussian(
        num_steps=num_steps,
        f_max_hz=f_max,
        batch_size=64,
        nfft=nfft,
    )

    # 2. Run stepped-impedance DUT referenced to the feed line impedance
    tb_dut = build_stepped_microstrip_testbench(step_spec)
    net_dut, _ = tb_dut.run_gaussian(
        num_steps=num_steps,
        f_max_hz=f_max,
        batch_size=64,
        z_ref_ohms=net_thru.z_ref_ohms,
        nfft=nfft,
    )

    s11_thru, s21_thru = extract_thru_deembedded_sparams(net_dut, net_thru)

    # 3. Analytical 2-port ABCD reference using Hammerstad-Jensen feed & section parameters
    feed_hj = step_spec.feed_analytics()
    sec_hj = step_spec.section_analytics()
    s11_theory, s21_theory = cascaded_line_sparams(
        net_dut.freqs_hz,
        z_port=feed_hj.z0_ohms,
        z_section=sec_hj.z0_ohms,
        eps_eff_section=sec_hj.eps_eff,
        length_m=step_spec.section_length_m,
        feed_length_m=step_spec.feed_length_between_ports_m,
        eps_eff_feed=feed_hj.eps_eff,
    )

    # Validate across 1.0 GHz .. 7.0 GHz (covers DC rise through the quarter-wave reflection peak)
    band = (net_dut.freqs_hz >= 1.0e9) & (net_dut.freqs_hz <= 7.0e9)
    assert int(np.count_nonzero(band)) >= 5

    s11_pw_mag = np.abs(net_dut.s11[band])
    s21_pw_mag = np.abs(net_dut.s21[band])
    s11_thru_mag = np.abs(s11_thru[band])
    s21_thru_mag = np.abs(s21_thru[band])
    s11_th_mag = np.abs(s11_theory[band])
    s21_th_mag = np.abs(s21_theory[band])

    # Direct (V, I) power waves and thru-deembedded incident subtraction must agree closely
    assert float(np.max(np.abs(s11_pw_mag - s11_thru_mag))) < 0.03
    assert float(np.max(np.abs(s21_pw_mag - s21_thru_mag))) < 0.04

    # Agreement against analytical 2-port ABCD S-parameter magnitude
    assert float(np.max(np.abs(s11_pw_mag - s11_th_mag))) < 0.06
    assert float(np.max(np.abs(s21_pw_mag - s21_th_mag))) < 0.06

    # Quarter-wave reflection peak near 5-7 GHz and half-wave transmission recovery near 10-12.5 GHz
    qtr_band = (net_dut.freqs_hz >= 4.5e9) & (net_dut.freqs_hz <= 7.0e9)
    half_band = (net_dut.freqs_hz >= 9.5e9) & (net_dut.freqs_hz <= 12.5e9)
    assert float(np.max(np.abs(net_dut.s11[qtr_band]))) > 0.48
    assert float(np.min(np.abs(net_dut.s11[half_band]))) < 0.15

    # Lossless energy conservation: |S11|^2 + |S21|^2 ~= 1 across the passband
    power_sum = s11_pw_mag**2 + s21_pw_mag**2
    assert float(np.min(power_sum)) > 0.92
    assert float(np.max(power_sum)) < 1.09
