"""End-to-end 3D FDTD validation of microstrip characteristic impedance, eps_eff, and matched S-parameters.

Constructs microstrip transmission lines spanning low (~33 ohm), standard (~50 ohm), and high
(~75-82 ohm) impedances across multiple physical cell sizes and substrates (FR-4, Rogers-like,
and air), excites each with a broadband Gaussian pulse, extracts port V(t) and Ampere-loop I(t)
from GPU probes, and validates the extracted Z0(f), eps_eff(f), S11(f), and S21(f) against
Hammerstad & Jensen (1980) analytical formulas.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from ec_fdtd.rf import C0_SI, MicrostripSpec, build_microstrip_testbench

MICROSTRIP_CASES: list[tuple[str, MicrostripSpec]] = [
    (
        "fr4_low_z_33ohm",
        MicrostripSpec(
            trace_width_cells=14,
            substrate_height_cells=4,
            cell_size_m=0.2e-3,
            epsilon_r=4.4,
        ),
    ),
    (
        "fr4_standard_50ohm",
        MicrostripSpec(
            trace_width_cells=7,
            substrate_height_cells=4,
            cell_size_m=0.2e-3,
            epsilon_r=4.4,
        ),
    ),
    (
        "fr4_high_z_80ohm",
        MicrostripSpec(
            trace_width_cells=4,
            substrate_height_cells=6,
            cell_size_m=0.15e-3,
            epsilon_r=4.4,
        ),
    ),
    (
        "rogers_50ohm_fine_scale",
        MicrostripSpec(
            trace_width_cells=10,
            substrate_height_cells=5,
            cell_size_m=0.1e-3,
            epsilon_r=3.48,
        ),
    ),
    (
        "air_microstrip_coarse_scale",
        MicrostripSpec(
            trace_width_cells=8,
            substrate_height_cells=4,
            cell_size_m=0.5e-3,
            epsilon_r=1.0,
        ),
    ),
]


def _quasi_static_fmax(spec: MicrostripSpec) -> float:
    """Upper pulse frequency well below Yee grid dispersion (lambda_g >= 20 cells)."""
    return C0_SI / (20.0 * math.sqrt(spec.epsilon_r) * spec.cell_size_m)


@pytest.mark.parametrize(("case_name", "spec"), MICROSTRIP_CASES, ids=[c[0] for c in MICROSTRIP_CASES])
def test_microstrip_impedance_and_matched_sparams(case_name: str, spec: MicrostripSpec) -> None:
    expected = spec.hammerstad_jensen()
    testbench = build_microstrip_testbench(spec)

    f_max = _quasi_static_fmax(spec)
    network, _ = testbench.run_gaussian(
        num_steps=900,
        f_max_hz=f_max,
        batch_size=64,
        z_ref_ohms=expected.z0_ohms,
        nfft=4096,
    )

    # Evaluate in the quasi-static low-dispersion passband (h / lambda_g << 1)
    passband = (network.freqs_hz >= 0.04 * f_max) & (network.freqs_hz <= 0.18 * f_max)
    assert int(np.count_nonzero(passband)) >= 4

    z_re = np.real(network.z0_port1[passband])
    z_im = np.imag(network.z0_port1[passband])
    z_sim = float(np.median(z_re))
    imag_ratio = float(np.median(np.abs(z_im) / np.maximum(np.abs(z_re), 1e-6)))
    eps_eff_sim = float(np.median(network.eps_eff[passband]))
    s11_mag = float(np.median(np.abs(network.s11[passband])))
    s21_mag = float(np.median(np.abs(network.s21[passband])))
    total_power = float(np.median(np.abs(network.s11[passband]) ** 2 + np.abs(network.s21[passband]) ** 2))

    rel_z_err = abs(z_sim - expected.z0_ohms) / expected.z0_ohms
    rel_eps_err = abs(eps_eff_sim - expected.eps_eff) / expected.eps_eff

    assert rel_z_err < 0.08, (
        f"{case_name}: simulated Z0={z_sim:.2f} ohm vs Hammerstad-Jensen {expected.z0_ohms:.2f} ohm "
        f"(rel err {100.0 * rel_z_err:.1f}%)"
    )
    assert imag_ratio < 0.08, f"{case_name}: excessive reactive Z0 ratio Im/Re={imag_ratio:.3f}"
    assert rel_eps_err < 0.10, (
        f"{case_name}: simulated eps_eff={eps_eff_sim:.3f} vs Hammerstad-Jensen {expected.eps_eff:.3f}"
    )
    # Matched CPML termination: return loss better than 20 dB (|S11| < 0.10) and near-unity S21
    assert s11_mag < 0.10, f"{case_name}: high matched-line |S11|={s11_mag:.3f}"
    assert 0.94 <= s21_mag <= 1.05, f"{case_name}: unexpected matched-line |S21|={s21_mag:.3f}"
    assert 0.90 <= total_power <= 1.10, f"{case_name}: power balance out of range ({total_power:.3f})"


def test_impedance_decreases_monotonically_with_trace_width_and_shows_dispersion() -> None:
    widths = [3, 7, 14]
    measured_z0: list[float] = []
    fr4_50_eps_low = 0.0
    fr4_50_eps_high = 0.0

    for w in widths:
        spec = MicrostripSpec(trace_width_cells=w, substrate_height_cells=4, cell_size_m=0.2e-3, epsilon_r=4.4)
        f_max = _quasi_static_fmax(spec)
        tb = build_microstrip_testbench(spec)
        net, _ = tb.run_gaussian(num_steps=900, f_max_hz=f_max, batch_size=64, nfft=4096)

        low_band = (net.freqs_hz >= 0.05 * f_max) & (net.freqs_hz <= 0.20 * f_max)
        high_band = (net.freqs_hz >= 0.45 * f_max) & (net.freqs_hz <= 0.65 * f_max)
        measured_z0.append(float(np.median(np.real(net.z0_port1[low_band]))))

        if w == 7:
            fr4_50_eps_low = float(np.median(net.eps_eff[low_band]))
            fr4_50_eps_high = float(np.median(net.eps_eff[high_band]))

    # Narrow -> medium -> wide trace must decrease characteristic impedance substantially
    assert measured_z0[0] > measured_z0[1] > measured_z0[2]
    assert measured_z0[0] - measured_z0[2] > 30.0

    # Physical microstrip dispersion on FR-4: higher frequency waves concentrate more inside the
    # dielectric substrate, so eps_eff(high_f) > eps_eff(low_f) and remains bounded by eps_r.
    assert fr4_50_eps_high > fr4_50_eps_low
    assert fr4_50_eps_high < 4.4
