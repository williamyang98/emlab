"""End-to-end RF validation of 2D zero-thickness PEC sheets, lumped loads, and decay auto-stop."""

from __future__ import annotations

import math

import numpy as np
import pytest

import ec_fdtd
from ec_fdtd.rf.formulas import C0_SI, microstrip_hammerstad_jensen
from ec_fdtd.rf.network import (
    compute_port_spectrum,
    extract_two_port_network,
    recommended_gaussian_pulse,
)
from ec_fdtd.rf.probes import add_microstrip_port_probes, extract_port_vi


def _bipolar_gaussian_pulse(dt: float, f_max_hz: float, num_steps: int) -> np.ndarray:
    """Zero-DC-mean differentiated Gaussian pulse avoiding CFS-CPML ultra-low-frequency crawl."""
    gauss = recommended_gaussian_pulse(dt, f_max_hz, num_steps=num_steps)
    diff = np.gradient(gauss.astype(np.float64))
    diff -= diff.mean()
    diff /= np.max(np.abs(diff))
    return diff.astype(np.float32)


def _build_zero_thickness_pec_microstrip(
    trace_width_cells: int,
    substrate_height_cells: int,
    cell_size_m: float = 0.2e-3,
    epsilon_r: float = ec_fdtd.FR4_EPSILON_R,
    source_ohms: float | None = None,
    termination_ohms: float | None = None,
    short_termination: bool = False,
) -> tuple[ec_fdtd.Simulation, int, int, int, int, tuple[int, int]]:
    """Build a microstrip using true zero-thickness 2D PEC sheets (t = 0).

    Returns `(sim, port1_x, port2_x, sub_z0, sub_z1, trace_y_range)`.
    """
    pml_x, pml_y, pml_z = 10, 10, 8
    bottom_air, top_air, side_margin = 2, 12, 10
    source_margin_x = 4
    port1_from_source = 16
    port_sep = 20
    port2_to_pml = 12

    nx = pml_x + source_margin_x + port1_from_source + port_sep + port2_to_pml + pml_x
    ny = 2 * pml_y + 2 * side_margin + trace_width_cells
    nz = pml_z + bottom_air + substrate_height_cells + top_air + pml_z

    gnd_z = pml_z + bottom_air
    trace_z = gnd_z + substrate_height_cells
    y0 = (ny - trace_width_cells) // 2
    y1 = y0 + trace_width_cells

    source_x = pml_x + source_margin_x
    port1_x = source_x + port1_from_source
    port2_x = port1_x + port_sep

    sim = ec_fdtd.Simulation.empty(
        size=(nx, ny, nz),
        cell_spacing=(cell_size_m, cell_size_m, cell_size_m),
        pml=(pml_x, pml_y, pml_z),
        bake=False,
    )

    with sim.edit_materials(bake=False) as m:
        m.epsilon_r[gnd_z:trace_z, :, :] = epsilon_r

    # Zero-thickness PEC ground plane at z = gnd_z and signal trace at z = trace_z.
    sim.add_pec_sheet("z", gnd_z, (0, nx), (0, ny))

    trace_x_start = source_x if source_ohms is not None else 0
    if termination_ohms is not None or short_termination:
        load_x = port2_x + 4
        sim.add_pec_sheet("z", trace_z, (trace_x_start, load_x), (y0, y1))
        if short_termination:
            sim.add_lumped_pec(
                offset=(load_x, y0, gnd_z),
                size=(1, trace_width_cells + 1, substrate_height_cells),
                direction="z",
            )
        elif termination_ohms is not None:
            sim.add_lumped_resistor(
                offset=(load_x, y0, gnd_z),
                size=(1, trace_width_cells + 1, substrate_height_cells),
                direction="z",
                r_ohms=termination_ohms,
            )
    else:
        sim.add_pec_sheet("z", trace_z, (trace_x_start, nx), (y0, y1))

    # Optional matched lumped source resistance in parallel with the vertical launch current source.
    if source_ohms is not None:
        sim.add_lumped_resistor(
            offset=(source_x, y0, gnd_z),
            size=(1, trace_width_cells + 1, substrate_height_cells),
            direction="z",
            r_ohms=source_ohms,
        )

    sim.add_current_source(
        offset=(source_x, y0, gnd_z),
        size=(1, trace_width_cells + 1, substrate_height_cells),
        direction="z",
        value=1.0,
        label="launch",
    )
    sim.bake_materials()
    return sim, port1_x, port2_x, gnd_z, trace_z, (y0, y1)


@pytest.mark.parametrize(
    ("name", "w_cells", "h_cells", "cell_m", "eps_r", "z0_tol"),
    [
        ("pec_sheet_50ohm_fr4", 8, 4, 0.2e-3, ec_fdtd.FR4_EPSILON_R, 0.06),
        ("pec_sheet_high_z_85ohm_fr4", 4, 6, 0.15e-3, ec_fdtd.FR4_EPSILON_R, 0.06),
    ],
)
def test_zero_thickness_pec_microstrip_impedance_with_decay_stop(
    name: str,
    w_cells: int,
    h_cells: int,
    cell_m: float,
    eps_r: float,
    z0_tol: float,
) -> None:
    """Zero-thickness 2D PEC microstrips match thin-strip (t = 0) Hammerstad-Jensen closely."""
    sim, port1_x, port2_x, sub_z0, sub_z1, (y0, y1) = _build_zero_thickness_pec_microstrip(
        trace_width_cells=w_cells,
        substrate_height_cells=h_cells,
        cell_size_m=cell_m,
        epsilon_r=eps_r,
    )
    p1 = add_microstrip_port_probes(
        sim,
        label="p1",
        x_index=port1_x,
        trace_y_start=y0,
        trace_y_end=y1,
        sub_z_start=sub_z0,
        sub_z_end=sub_z1,
        trace_z_end=sub_z1,
    )
    p2 = add_microstrip_port_probes(
        sim,
        label="p2",
        x_index=port2_x,
        trace_y_start=y0,
        trace_y_end=y1,
        sub_z_start=sub_z0,
        sub_z_end=sub_z1,
        trace_z_end=sub_z1,
    )

    dt = sim.dt
    f_max_hz = C0_SI / (10.0 * cell_m * math.sqrt(eps_r))
    pulse = _bipolar_gaussian_pulse(dt, f_max_hz, num_steps=260)
    stop = sim.run_until_decayed(
        waveforms=pulse,
        decay_db=-50.0,
        check_every=128,
        max_steps=2560,
        batch_size=64,
        record_stride=1,
    )
    assert stop.converged, f"[{name}] failed to converge: {stop}"
    assert stop.steps_run < 2560, f"[{name}] expected early stop before max_steps"

    raw = sim.read_probes()
    v1, i1 = extract_port_vi(raw, p1)
    v2, i2 = extract_port_vi(raw, p2)

    # Zero-thickness analytical reference (thickness_m = 0.0!).
    hj = microstrip_hammerstad_jensen(
        width_m=w_cells * cell_m,
        height_m=h_cells * cell_m,
        epsilon_r=eps_r,
        thickness_m=0.0,
    )
    net = extract_two_port_network(
        v1_t=v1,
        i1_t=i1,
        v2_t=v2,
        i2_t=i2,
        dt=dt,
        port_separation_m=(port2_x - port1_x) * cell_m,
        z_ref_ohms=hj.z0_ohms,
    )

    band = (net.freqs_hz >= 0.04 * f_max_hz) & (net.freqs_hz <= 0.18 * f_max_hz)
    z0_meas = float(np.median(net.z0_port1[band].real))
    rel_err = abs(z0_meas - hj.z0_ohms) / hj.z0_ohms
    assert rel_err < z0_tol, (
        f"[{name}] Zero-thickness Z0 mismatch: measured={z0_meas:.2f} ohm, "
        f"HJ(t=0)={hj.z0_ohms:.2f} ohm (err={rel_err * 100:.2f}%)"
    )


def test_lumped_resistor_and_short_termination_reflection_coefficients() -> None:
    """Verify matched 50-ohm, mismatched 150-ohm, and PEC-short lumped terminations on a 50-ohm line."""
    w_cells, h_cells, cell_m = 8, 4, 0.2e-3
    eps_r = ec_fdtd.FR4_EPSILON_R

    # 1. Reference infinite matched line with a 50-ohm lumped source port to extract exact Z0(f).
    ref_sim, port1_x, _, sub_z0, sub_z1, (y0, y1) = _build_zero_thickness_pec_microstrip(
        w_cells, h_cells, cell_m, eps_r, source_ohms=50.0
    )
    p1_ref = add_microstrip_port_probes(
        ref_sim, "p1", port1_x, y0, y1, sub_z0, sub_z1, sub_z1
    )
    dt = ref_sim.dt
    f_max_hz = C0_SI / (10.0 * cell_m * math.sqrt(eps_r))
    pulse = _bipolar_gaussian_pulse(dt, f_max_hz, num_steps=260)
    ref_stop = ref_sim.run_until_decayed(
        waveforms=pulse, decay_db=-50.0, check_every=128, max_steps=2048, record_stride=1
    )
    assert ref_stop.converged
    v_ref, i_ref = extract_port_vi(ref_sim.read_probes(), p1_ref)

    def measure_reflection_mag(
        termination_ohms: float | None, short_termination: bool
    ) -> float:
        sim, p1x, _, z0, z1, (ty0, ty1) = _build_zero_thickness_pec_microstrip(
            w_cells,
            h_cells,
            cell_m,
            eps_r,
            source_ohms=50.0,
            termination_ohms=termination_ohms,
            short_termination=short_termination,
        )
        p1 = add_microstrip_port_probes(sim, "p1", p1x, ty0, ty1, z0, z1, z1)
        stop = sim.run_until_decayed(
            waveforms=pulse, decay_db=-40.0, check_every=128, max_steps=2560, record_stride=1
        )
        assert stop.converged, f"Failed to converge for R={termination_ohms}, short={short_termination}: {stop}"

        v_dut, i_dut = extract_port_vi(sim.read_probes(), p1)
        n_fft = 1 << int(np.ceil(np.log2(max(len(v_ref), len(v_dut)) * 2)))
        freqs, v_ref_f, i_ref_f = compute_port_spectrum(v_ref, i_ref, dt, nfft=n_fft)
        _, v_dut_f, i_dut_f = compute_port_spectrum(v_dut, i_dut, dt, nfft=n_fft)

        z0_line = v_ref_f / np.where(np.abs(i_ref_f) > 1e-30, i_ref_f, 1e-30)

        # Forward/backward wave decomposition using the exact discrete line impedance Z0_line.
        a = (v_dut_f + z0_line * i_dut_f) / (2.0 * np.sqrt(np.maximum(z0_line.real, 1.0)))
        b = (v_dut_f - z0_line * i_dut_f) / (2.0 * np.sqrt(np.maximum(z0_line.real, 1.0)))
        gamma = b / np.where(np.abs(a) > 1e-30, a, 1e-30)

        band = (freqs >= 0.04 * f_max_hz) & (freqs <= 0.14 * f_max_hz)
        return float(np.median(np.abs(gamma[band])))

    # Matched 50-ohm lumped load -> low reflection (|Gamma| < 0.15, > 16 dB return loss)
    gamma_matched = measure_reflection_mag(termination_ohms=50.0, short_termination=False)
    assert gamma_matched < 0.15, f"Matched 50-ohm load reflected too much: |Gamma|={gamma_matched:.3f}"

    # Mismatched 150-ohm lumped load on ~50-ohm line -> |Gamma| ~ (150 - 50)/(150 + 50) = 0.50
    gamma_150 = measure_reflection_mag(termination_ohms=150.0, short_termination=False)
    assert abs(gamma_150 - 0.50) < 0.08, (
        f"150-ohm load |Gamma| mismatch: measured={gamma_150:.3f}, expected~0.50"
    )

    # PEC short termination -> near-total reflection (|Gamma| > 0.92)
    gamma_short = measure_reflection_mag(termination_ohms=None, short_termination=True)
    assert gamma_short > 0.92, f"PEC short termination should reflect strongly: |Gamma|={gamma_short:.3f}"
