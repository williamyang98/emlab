"""Concise Python-authored end-to-end RF smoke tests.

Verifies that a user authoring a complete RF workflow from scratch in Python obtains accurate RF
results: the board, launch, loads and line ports are declared in metres on a `ContinuousScene`,
meshed on a graded grid with `Mesher`, baked, looked up by id, and run with batched
`sample_probes`, a `batch_size=1` energy stop loop, and `em_lab.rf_math`.
"""

from __future__ import annotations

import asyncio
import math

import numpy as np
import pytest

from em_lab import ec_fdtd_3d, gpu
from em_lab.rf_math import (
    C0_SI,
    compute_port_spectrum,
    extract_two_port_network,
    microstrip_hammerstad_jensen,
    recommended_gaussian_pulse,
)


def _pulse_steps(dt: float, f_max_hz: float) -> int:
    """Steps the 20 dB, 5-sigma Gaussian takes to rise and fall: sized in time, so a finer mesh
    (a smaller `dt`) never cuts it short."""
    sigma_t = math.sqrt(2.0 * math.log(10.0)) / (2.0 * math.pi * f_max_hz)
    return math.ceil(10.0 * sigma_t / dt) + 1


def _bipolar_gaussian(dt: float, f_max_hz: float) -> np.ndarray:
    """Zero-DC-mean differentiated Gaussian pulse for clean CPML decay."""
    num_steps = _pulse_steps(dt, f_max_hz)
    gauss = recommended_gaussian_pulse(dt=dt, f_max_hz=f_max_hz, num_steps=num_steps).astype(
        np.float64
    )
    pulse = np.gradient(gauss)
    pulse -= float(np.mean(pulse))
    pulse /= float(np.max(np.abs(pulse)))
    return pulse.astype(np.float32)


async def _run_until_decayed(
    sim: ec_fdtd_3d.Simulation,
    source: ec_fdtd_3d.SourceHandle,
    waveforms: np.ndarray,
    probe_handles: list[ec_fdtd_3d.ProbeHandle],
    *,
    decay_db: float = -50.0,
    check_every_s: float = 15e-12,
    max_time_s: float = 2e-9,
) -> tuple[bool, float]:
    """Composable async-stream energy-decay stop loop using a 3-axis domain energy vector probe.

    The check interval and the limit are simulated time, so they mean the same on any mesh.
    """
    check_every = max(1, math.ceil(check_every_s / sim.dt))
    max_steps = math.ceil(max_time_s / sim.dt)
    e_probe = sim.add_probe(
        ec_fdtd_3d.VectorProbeSpec.domain_energy("e_v", "v")
        .with_batch_size(1)
        .with_retain_history(False)
    )
    threshold_ratio = 10.0 ** (decay_db / 10.0)
    peak_energy = 0.0
    final_db = 0.0
    converged = False
    n_wf = len(waveforms)

    for step in range(max_steps):
        val = float(waveforms[step]) if step < n_wf else 0.0
        sim.update_source(source, val)
        sim.step()
        sim.sample_probes(probe_handles)

        if step >= n_wf and (step - n_wf) % check_every == check_every - 1:
            res = await sim.sample_probe(e_probe)
            assert res is not None
            _, vec = res
            e_now = float(np.sum(vec[0]))
            if e_now > peak_energy:
                peak_energy = e_now
            if peak_energy > 0.0:
                ratio = max(e_now / peak_energy, 1e-30)
                final_db = 10.0 * math.log10(ratio)
                if ratio <= threshold_ratio:
                    converged = True
                    break
        elif step < n_wf and step % check_every == check_every - 1:
            res = await sim.sample_probe(e_probe)
            if res is not None:
                e_now = float(np.sum(res[1][0]))
                if e_now > peak_energy:
                    peak_energy = e_now

    sim.flush_probes(probe_handles)
    sim.flush()
    return converged, final_db


R = 0.2e-3  # mesh resolution in the substrate
TRACE_W = 1.6e-3
SUB_H = 0.8e-3
SIDE = 2.0e-3  # board margin beside the trace
LAUNCH_X = 0.8e-3


def _mesher(f_max_hz: float) -> ec_fdtd_3d.Mesher:
    """`R` cells in the substrate, PML on every face, air only above and below the board (the
    board runs into the `x` and `y` PML), and straddling cells at the trace's edges (PIT-007)."""
    return (
        ec_fdtd_3d.Mesher(f_max_hz)
        .resolution(R)
        .pml_axis("x", 10)
        .pml_axis("y", 10)
        .pml_axis("z", 8)
        .padding_axis("z", 2 * R, 12 * R)
        .pml_settings(epsilon_r_eff=0.5 * (ec_fdtd_3d.FR4_EPSILON_R + 1.0))
        .thirds_rule(True)
        .pml_through_axis("x", True, True)
        .pml_through_axis("y", True, True)
    )


def _board(
    length: float, trace_x: tuple[float, float]
) -> tuple[ec_fdtd_3d.ContinuousScene, ec_fdtd_3d.SceneId, ec_fdtd_3d.SceneId]:
    """A PEC ground and trace sheet on FR-4: returns `(scene, ground, trace)`."""
    width = TRACE_W + 2 * SIDE
    scene = ec_fdtd_3d.ContinuousScene()
    ground = scene.add(ec_fdtd_3d.Material.pec(), ec_fdtd_3d.Shape.sheet_xy(0.0, (0, length), (0, width)))
    scene.add(ec_fdtd_3d.Material.fr4(), ec_fdtd_3d.Shape.cuboid((0, 0, 0), (length, width, SUB_H)))
    trace = scene.add(
        ec_fdtd_3d.Material.pec(), ec_fdtd_3d.Shape.sheet_xy(SUB_H, trace_x, (SIDE, SIDE + TRACE_W))
    )
    return scene, ground, trace


def _across_substrate(x: float) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """The trace's cross-section at `x`, from the ground to the trace."""
    return ((x, SIDE, 0.0), (x, SIDE + TRACE_W, SUB_H))


def _f_max_hz() -> float:
    return C0_SI / (10.0 * math.sqrt(ec_fdtd_3d.FR4_EPSILON_R) * R)


def test_python_authored_2d_pec_microstrip_z0_and_decay_stop() -> None:
    p1_x = LAUNCH_X + 16 * R
    p2_x = p1_x + 20 * R
    length = p2_x + 12 * R
    scene, ground, trace = _board(length, (0.0, length))
    src_id = scene.add_source(_across_substrate(LAUNCH_X), "z")
    ports = [
        scene.add_line_port("x", x, trace, ground, margin_across=R, margin_above=R)
        for x in (p1_x, p2_x)
    ]

    discrete, report = _mesher(_f_max_hz()).mesh(scene)
    sim = discrete.bake_simulation()
    src = sim.source(src_id)
    p1, p2 = (sim.line_port(p) for p in ports)
    planes = [report.snapped(p) for p in ports]
    assert planes[0] is not None and planes[1] is not None
    separation = planes[1][0][0] - planes[0][0][0]
    assert separation == pytest.approx(p2_x - p1_x, abs=1e-9)

    pulse = _bipolar_gaussian(sim.dt, f_max_hz=_f_max_hz())
    converged, final_db = asyncio.run(
        _run_until_decayed(sim, src, pulse, p1.handles() + p2.handles(), decay_db=-50.0)
    )
    assert converged
    assert final_db <= -50.0

    v1_t, i1_t = p1.wait_vi()
    v2_t, i2_t = p2.wait_vi()
    net = extract_two_port_network(
        v1_t=v1_t,
        i1_t=i1_t,
        v2_t=v2_t,
        i2_t=i2_t,
        dt=sim.dt,
        port_separation_m=separation,
    )
    hj = microstrip_hammerstad_jensen(TRACE_W, SUB_H, ec_fdtd_3d.FR4_EPSILON_R, thickness_m=0.0)
    band = (net.freqs_hz >= 4e9) & (net.freqs_hz <= 14e9)
    z0_sim = float(np.median(net.z0_port1[band].real))
    eps_sim = float(np.median(net.eps_eff[band]))
    assert abs(z0_sim - hj.z0_ohms) / hj.z0_ohms < 0.06
    assert abs(eps_sim - hj.eps_eff) / hj.eps_eff < 0.08


def test_python_authored_lumped_50ohm_vs_pec_short_reflection() -> None:
    p1_x = LAUNCH_X + 14 * R
    load_x = p1_x + 14 * R
    length = load_x + 10 * R
    ctx = gpu.GpuContext()

    def run_case(load_kind: str) -> tuple[np.ndarray, float]:
        trace_end = length if load_kind == "ref" else load_x
        scene, ground, trace = _board(length, (LAUNCH_X, trace_end))
        # A matched 50 Ω launch: the source drives through a resistor on the same edges.
        scene.add_resistor(_across_substrate(LAUNCH_X), "z", 50.0)
        src_id = scene.add_source(_across_substrate(LAUNCH_X), "z")
        if load_kind == "matched":
            scene.add_resistor(_across_substrate(load_x), "z", 50.0)
        elif load_kind == "short":
            scene.add_short(_across_substrate(load_x), "z")
        port = scene.add_line_port("x", p1_x, trace, ground, margin_across=R, margin_above=R)

        discrete, _ = _mesher(_f_max_hz()).mesh(scene)
        sim = discrete.bake_simulation(context=ctx)
        p1 = sim.line_port(port)
        pulse = _bipolar_gaussian(sim.dt, f_max_hz=_f_max_hz())
        converged, _ = asyncio.run(
            _run_until_decayed(sim, sim.source(src_id), pulse, p1.handles(), decay_db=-50.0)
        )
        assert converged, f"{load_kind} line failed to decay"

        v1_t, _ = p1.wait_vi()
        return v1_t, sim.dt

    v_ref, dt = run_case("ref")
    v_50, _ = run_case("matched")
    v_short, _ = run_case("short")

    # The runs stop on decay, so their lengths differ: pad all three to one FFT length.
    nfft = 1 << math.ceil(math.log2(2 * max(len(v_ref), len(v_50), len(v_short))))
    freqs, v_inc, _ = compute_port_spectrum(v_ref, np.zeros_like(v_ref), dt, nfft=nfft)
    _, v_50_f, _ = compute_port_spectrum(v_50, np.zeros_like(v_50), dt, nfft=nfft)
    _, v_short_f, _ = compute_port_spectrum(v_short, np.zeros_like(v_short), dt, nfft=nfft)
    band = (freqs >= 4e9) & (freqs <= 14e9)

    gamma_50 = float(np.median(np.abs((v_50_f[band] - v_inc[band]) / v_inc[band])))
    gamma_short = float(np.median(np.abs((v_short_f[band] - v_inc[band]) / v_inc[band])))
    assert gamma_50 < 0.15, f"Matched 50 Ω load reflected too much: |Γ|={gamma_50:.3f}"
    assert gamma_short > 0.90, f"PEC short reflection too low: |Γ|={gamma_short:.3f}"
