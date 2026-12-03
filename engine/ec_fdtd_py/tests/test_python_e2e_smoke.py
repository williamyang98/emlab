"""Concise Python-authored end-to-end RF smoke tests.

Full parametric microstrip Z0, stepped-impedance S-parameter, zero-thickness PEC sheet,
and lumped-element validation suites live in Rust (`engine/ec_fdtd_scenarios/tests/`).
These smoke tests verify that a user authoring a complete RF workflow from scratch in Python
(`Simulation(...)`, `edit_materials`, `add_pec_sheet`, `add_lumped_resistor`,
`add_microstrip_port`, `run_until_decayed`, and `ec_fdtd.rf`) obtains accurate RF results.
"""

from __future__ import annotations

import math

import numpy as np

import ec_fdtd
from ec_fdtd.rf import (
    C0_SI,
    compute_port_spectrum,
    extract_two_port_network,
    microstrip_hammerstad_jensen,
    recommended_gaussian_pulse,
)


def _bipolar_gaussian(dt: float, f_max_hz: float, num_steps: int) -> np.ndarray:
    """Zero-DC-mean differentiated Gaussian pulse for clean CPML decay."""
    gauss = recommended_gaussian_pulse(dt=dt, f_max_hz=f_max_hz, num_steps=num_steps).astype(
        np.float64
    )
    pulse = np.gradient(gauss)
    pulse -= float(np.mean(pulse))
    pulse /= float(np.max(np.abs(pulse)))
    return pulse.astype(np.float32)


def test_python_authored_2d_pec_microstrip_z0_and_decay_stop() -> None:
    dx = 0.2e-3
    w_cells, h_cells = 8, 4
    pml_x, pml_y, pml_z = 10, 10, 8
    src_x = pml_x + 4
    p1_x = src_x + 16
    p2_x = p1_x + 20
    nx = p2_x + 12 + pml_x
    ny = 2 * pml_y + 20 + w_cells
    gnd_z = pml_z + 2
    sub_z1 = gnd_z + h_cells
    nz = sub_z1 + 12 + pml_z
    tr_y0 = (ny - w_cells) // 2
    tr_y1 = tr_y0 + w_cells

    sim = ec_fdtd.Simulation(
        size=(nx, ny, nz),
        cell_spacing=(dx, dx, dx),
        pml=(pml_x, pml_y, pml_z),
    )
    with sim.edit_materials(bake=False) as m:
        m.epsilon_r[gnd_z:sub_z1, :, :] = ec_fdtd.FR4_EPSILON_R

    sim.add_pec_sheet("z", gnd_z, (0, nx), (0, ny))
    sim.add_pec_sheet("z", sub_z1, (0, nx), (tr_y0, tr_y1))
    sim.add_current_source((src_x, tr_y0, gnd_z), (1, w_cells + 1, h_cells), direction="z")
    p1 = sim.add_microstrip_port("p1", p1_x, (tr_y0, tr_y1), (gnd_z, sub_z1), sub_z1)
    p2 = sim.add_microstrip_port("p2", p2_x, (tr_y0, tr_y1), (gnd_z, sub_z1), sub_z1)
    sim.bake_materials()

    f_max_hz = C0_SI / (10.0 * math.sqrt(ec_fdtd.FR4_EPSILON_R) * dx)
    pulse = _bipolar_gaussian(sim.dt, f_max_hz=f_max_hz, num_steps=260)
    decay = sim.run_until_decayed(
        waveforms=pulse,
        decay_db=-50.0,
        check_every=64,
        max_steps=2800,
        batch_size=64,
        record_stride=1,
    )
    assert decay.converged
    assert decay.final_decay_db <= -50.0

    raw = sim.read_probes()
    v1_t, i1_t = p1.extract_vi(raw)
    v2_t, i2_t = p2.extract_vi(raw)
    net = extract_two_port_network(
        v1_t=v1_t,
        i1_t=i1_t,
        v2_t=v2_t,
        i2_t=i2_t,
        dt=sim.dt,
        port_separation_m=(p2_x - p1_x) * dx,
    )
    hj = microstrip_hammerstad_jensen(w_cells * dx, h_cells * dx, ec_fdtd.FR4_EPSILON_R, thickness_m=0.0)
    band = (net.freqs_hz >= 4e9) & (net.freqs_hz <= 14e9)
    z0_sim = float(np.median(net.z0_port1[band].real))
    eps_sim = float(np.median(net.eps_eff[band]))
    assert abs(z0_sim - hj.z0_ohms) / hj.z0_ohms < 0.06
    assert abs(eps_sim - hj.eps_eff) / hj.eps_eff < 0.08


def test_python_authored_lumped_50ohm_vs_pec_short_reflection() -> None:
    dx = 0.2e-3
    w_cells, h_cells = 8, 4
    pml_x, pml_y, pml_z = 10, 10, 8
    src_x = pml_x + 4
    p1_x = src_x + 14
    load_x = p1_x + 14
    nx = load_x + 10 + pml_x
    ny = 2 * pml_y + 20 + w_cells
    gnd_z = pml_z + 2
    sub_z1 = gnd_z + h_cells
    nz = sub_z1 + 12 + pml_z
    tr_y0 = (ny - w_cells) // 2
    tr_y1 = tr_y0 + w_cells

    def run_case(load_kind: str) -> tuple[np.ndarray, float]:
        sim = ec_fdtd.Simulation(
            size=(nx, ny, nz),
            cell_spacing=(dx, dx, dx),
            pml=(pml_x, pml_y, pml_z),
        )
        with sim.edit_materials(bake=False) as m:
            m.epsilon_r[gnd_z:sub_z1, :, :] = ec_fdtd.FR4_EPSILON_R
        sim.add_pec_sheet("z", gnd_z, (0, nx), (0, ny))
        trace_end_x = nx if load_kind == "ref" else load_x + 1
        sim.add_pec_sheet("z", sub_z1, (src_x, trace_end_x), (tr_y0, tr_y1))
        sim.add_lumped_resistor((src_x, tr_y0, gnd_z), (1, w_cells + 1, h_cells), direction="z", r_ohms=50.0)
        if load_kind == "matched":
            sim.add_lumped_resistor((load_x, tr_y0, gnd_z), (1, w_cells + 1, h_cells), direction="z", r_ohms=50.0)
        elif load_kind == "short":
            sim.add_lumped_pec((load_x, tr_y0, gnd_z), (1, w_cells + 1, h_cells), direction="z")
        sim.add_current_source((src_x, tr_y0, gnd_z), (1, w_cells + 1, h_cells), direction="z")
        p1 = sim.add_microstrip_port("p1", p1_x, (tr_y0, tr_y1), (gnd_z, sub_z1), sub_z1)
        sim.bake_materials()

        f_max_hz = C0_SI / (10.0 * math.sqrt(ec_fdtd.FR4_EPSILON_R) * dx)
        pulse = _bipolar_gaussian(sim.dt, f_max_hz=f_max_hz, num_steps=260)
        sim.run_until_decayed(waveforms=pulse, decay_db=-50.0, check_every=64, max_steps=2600, batch_size=64)
        v1_t, _ = p1.extract_vi(sim.read_probes())
        return v1_t, sim.dt

    v_ref, dt = run_case("ref")
    v_50, _ = run_case("matched")
    v_short, _ = run_case("short")

    nfft = 4096
    freqs, v_inc, _ = compute_port_spectrum(v_ref, np.zeros_like(v_ref), dt, nfft=nfft)
    _, v_50_f, _ = compute_port_spectrum(v_50, np.zeros_like(v_50), dt, nfft=nfft)
    _, v_short_f, _ = compute_port_spectrum(v_short, np.zeros_like(v_short), dt, nfft=nfft)
    band = (freqs >= 4e9) & (freqs <= 14e9)

    gamma_50 = float(np.median(np.abs((v_50_f[band] - v_inc[band]) / v_inc[band])))
    gamma_short = float(np.median(np.abs((v_short_f[band] - v_inc[band]) / v_inc[band])))
    assert gamma_50 < 0.15, f"Matched 50 Ω load reflected too much: |Γ|={gamma_50:.3f}"
    assert gamma_short > 0.90, f"PEC short reflection too low: |Γ|={gamma_short:.3f}"
