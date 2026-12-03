"""Python multi-test RF demo using a single script-owned zero-copy `ec_fdtd.Window`.

Demonstrates:
- Authoring a 5-test RF validation suite directly in Python/NumPy (`ec_fdtd` + `ec_fdtd.rf`)
- Running all 5 tests sequentially inside ONE zero-copy GPU `ec_fdtd.Window` (swapping
  simulations live via `win.set_simulation(...)`)
- Streaming non-blocking GPU probe readbacks (`sim.begin_read_probes()`), PASS/FAIL metrics,
  Suite Overview cards, and `egui_plot` curves (FDTD vs analytical) into the native window
- Optional `--async` mode demonstrating `asyncio` concurrency without blocking the Python loop

Usage:
    python engine/ec_fdtd_py/examples/demo_window_suite.py
    python engine/ec_fdtd_py/examples/demo_window_suite.py --async
    python engine/ec_fdtd_py/examples/demo_window_suite.py --no-wait
    python engine/ec_fdtd_py/examples/demo_window_suite.py --headless
"""

from __future__ import annotations

import argparse
import asyncio
import math
import time
from dataclasses import dataclass
from typing import Any, Callable
import sys

import numpy as np
from numpy.typing import NDArray

import ec_fdtd
from ec_fdtd.rf import (
    C0_SI,
    EPSILON_0_SI,
    MicrostripSpec,
    SteppedMicrostripSpec,
    build_microstrip_testbench,
    build_stepped_microstrip_testbench,
    cascaded_line_sparams,
    extract_two_port_network,
    microstrip_hammerstad_jensen,
    recommended_gaussian_pulse,
)

ReportDict = dict[str, Any]


@dataclass
class DemoCase:
    name: str
    target_steps: int
    suggested_z: int
    sim: ec_fdtd.Simulation
    pulse: NDArray[np.float32]
    evaluate: Callable[[NDArray[np.float32], float], tuple[bool, ReportDict]]


def _bipolar_gaussian(dt: float, f_max_hz: float, num_steps: int) -> NDArray[np.float32]:
    gauss = recommended_gaussian_pulse(dt=dt, f_max_hz=f_max_hz, num_steps=num_steps).astype(
        np.float64
    )
    pulse = np.gradient(gauss)
    pulse -= float(np.mean(pulse))
    pulse /= float(np.max(np.abs(pulse)))
    return pulse.astype(np.float32)


def _make_volumetric_microstrip_case(
    name: str,
    spec: MicrostripSpec,
    ctx: ec_fdtd.WgpuContext,
) -> DemoCase:
    tb = build_microstrip_testbench(spec, context=ctx)
    hj = spec.hammerstad_jensen()
    f_max = C0_SI / (20.0 * math.sqrt(spec.epsilon_r) * spec.cell_size_m)
    target_steps = 900
    pulse = recommended_gaussian_pulse(tb.sim.dt, f_max_hz=f_max, num_steps=target_steps)
    sub_z0, sub_z1 = spec.substrate_z_range

    def evaluate(raw: NDArray[np.float32], dt: float) -> tuple[bool, ReportDict]:
        n = raw.shape[0]
        v1, i1 = tb.port1.extract_vi(raw)
        v2, i2 = tb.port2.extract_vi(raw)
        t_ps = np.arange(n, dtype=np.float64) * dt * 1e12
        info = [
            ("Grid", f"{tb.sim.size[0]}x{tb.sim.size[1]}x{tb.sim.size[2]}"),
            ("Geometry", f"W={spec.width_m*1e3:.2f} mm, h={spec.height_m*1e3:.2f} mm (W/h={hj.width_over_height:.2f})"),
            ("HJ Expected", f"Z0={hj.z0_ohms:.2f} Ω, eps_eff={hj.eps_eff:.3f}"),
        ]
        plots: list[Any] = [
            ("Port Voltages V1, V2", "Time (ps)", "Voltage (V)", [("V1(t)", t_ps, v1), ("V2(t)", t_ps, v2)])
        ]
        if n < 200:
            return False, {
                "summary": f"Propagating pulse ({n}/{target_steps} steps)...",
                "info": info,
                "metrics": [("Z0 vs HJ", "—", f"{hj.z0_ohms:.2f} Ω", "pending", "pending")],
                "plots": plots,
            }

        net = extract_two_port_network(v1, i1, v2, i2, dt, spec.port_separation_m, z_ref_ohms=hj.z0_ohms, nfft=4096)
        band = (net.freqs_hz >= 0.04 * f_max) & (net.freqs_hz <= 0.18 * f_max)
        plot_band = (net.freqs_hz >= 0.04 * f_max) & (net.freqs_hz <= 0.35 * f_max)
        f_ghz = net.freqs_hz[plot_band] * 1e-9

        z_sim = float(np.median(net.z0_port1[band].real))
        eps_sim = float(np.median(net.eps_eff[band]))
        s11_med = float(np.median(np.abs(net.s11[band])))
        s21_med = float(np.median(np.abs(net.s21[band])))
        z_err = abs(z_sim - hj.z0_ohms) / hj.z0_ohms
        eps_err = abs(eps_sim - hj.eps_eff) / hj.eps_eff

        z_ok = z_err < 0.08
        eps_ok = eps_err < 0.10
        s11_ok = s11_med < 0.10
        s21_ok = 0.94 <= s21_med <= 1.05
        all_ok = z_ok and eps_ok and s11_ok and s21_ok

        plots.append(
            (
                "Z0(f) vs Hammerstad-Jensen",
                "Frequency (GHz)",
                "Z0 (Ω)",
                [
                    ("FDTD Re(Z0)", f_ghz, net.z0_port1[plot_band].real, False),
                    ("HJ Expected", f_ghz, np.full_like(f_ghz, hj.z0_ohms), True),
                ],
            )
        )
        plots.append(
            (
                "Matched |S11|, |S21|",
                "Frequency (GHz)",
                "Magnitude",
                [
                    ("|S11|", f_ghz, np.abs(net.s11[plot_band]), False),
                    ("|S21|", f_ghz, np.abs(net.s21[plot_band]), False),
                ],
            )
        )
        metrics = [
            ("Z0 vs HJ", f"{z_sim:.2f} Ω", f"{hj.z0_ohms:.2f} Ω (±8%)", f"{z_err*100:.2f}%", z_ok),
            ("eps_eff vs HJ", f"{eps_sim:.3f}", f"{hj.eps_eff:.3f} (±10%)", f"{eps_err*100:.2f}%", eps_ok),
            ("Matched |S11|", f"{s11_med:.3f}", "< 0.100", f"{20*math.log10(max(s11_med, 1e-12)):.1f} dB", s11_ok),
            ("Matched |S21|", f"{s21_med:.3f}", "0.94..1.05", f"{20*math.log10(max(s21_med, 1e-12)):+.2f} dB", s21_ok),
        ]
        return all_ok, {
            "summary": f"Z0={z_sim:.2f} Ω vs {hj.z0_ohms:.2f} Ω ({z_err*100:.2f}% err), eps={eps_sim:.2f} ({n} steps)",
            "info": info,
            "metrics": metrics,
            "plots": plots,
        }

    return DemoCase(
        name=name,
        target_steps=target_steps,
        suggested_z=(sub_z0 + sub_z1) // 2,
        sim=tb.sim,
        pulse=pulse,
        evaluate=evaluate,
    )


def _make_pec_sheet_case(ctx: ec_fdtd.WgpuContext) -> DemoCase:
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

    sim = ec_fdtd.Simulation((nx, ny, nz), (dx, dx, dx), pml=(pml_x, pml_y, pml_z), context=ctx)
    with sim.edit_materials(bake=False) as m:
        m.epsilon_r[gnd_z:sub_z1, :, :] = ec_fdtd.FR4_EPSILON_R
    sim.add_pec_sheet("z", gnd_z, (0, nx), (0, ny))
    sim.add_pec_sheet("z", sub_z1, (0, nx), (tr_y0, tr_y1))
    sim.add_current_source((src_x, tr_y0, gnd_z), (1, w_cells + 1, h_cells), direction="z")
    p1 = sim.add_microstrip_port("p1", p1_x, (tr_y0, tr_y1), (gnd_z, sub_z1), sub_z1)
    p2 = sim.add_microstrip_port("p2", p2_x, (tr_y0, tr_y1), (gnd_z, sub_z1), sub_z1)
    sim.bake_materials()

    hj = microstrip_hammerstad_jensen(w_cells * dx, h_cells * dx, ec_fdtd.FR4_EPSILON_R, thickness_m=0.0)
    f_max = C0_SI / (10.0 * math.sqrt(ec_fdtd.FR4_EPSILON_R) * dx)
    target_steps = 1100
    pulse = np.zeros(target_steps, dtype=np.float32)
    bipolar = _bipolar_gaussian(sim.dt, f_max, 260)
    pulse[: bipolar.size] = bipolar

    def evaluate(raw: NDArray[np.float32], dt: float) -> tuple[bool, ReportDict]:
        n = raw.shape[0]
        v1, i1 = p1.extract_vi(raw)
        v2, i2 = p2.extract_vi(raw)
        t_ps = np.arange(n, dtype=np.float64) * dt * 1e12
        info = [
            ("Metal", "Zero-thickness 2D PEC sheets (t=0)"),
            ("HJ (t=0)", f"Z0={hj.z0_ohms:.2f} Ω, eps_eff={hj.eps_eff:.3f}"),
        ]
        plots: list[Any] = [
            ("Port Voltages", "Time (ps)", "Voltage (V)", [("V1(t)", t_ps, v1), ("V2(t)", t_ps, v2)])
        ]
        if n < 240:
            return False, {
                "summary": f"Propagating bipolar pulse ({n}/{target_steps})...",
                "info": info,
                "metrics": [("Z0 vs HJ (t=0)", "—", f"{hj.z0_ohms:.2f} Ω", "pending", "pending")],
                "plots": plots,
            }
        net = extract_two_port_network(v1, i1, v2, i2, dt, (p2_x - p1_x) * dx, z_ref_ohms=hj.z0_ohms, nfft=4096)
        band = (net.freqs_hz >= 4e9) & (net.freqs_hz <= 14e9)
        plot_band = (net.freqs_hz >= 2e9) & (net.freqs_hz <= 20e9)
        f_ghz = net.freqs_hz[plot_band] * 1e-9

        z_sim = float(np.median(net.z0_port1[band].real))
        eps_sim = float(np.median(net.eps_eff[band]))
        z_err = abs(z_sim - hj.z0_ohms) / hj.z0_ohms
        eps_err = abs(eps_sim - hj.eps_eff) / hj.eps_eff
        z_ok = z_err < 0.06
        eps_ok = eps_err < 0.08
        plots.append(
            (
                "2D PEC Z0(f) vs HJ (t=0)",
                "Frequency (GHz)",
                "Z0 (Ω)",
                [
                    ("FDTD Z0(f)", f_ghz, net.z0_port1[plot_band].real, False),
                    ("HJ t=0", f_ghz, np.full_like(f_ghz, hj.z0_ohms), True),
                ],
            )
        )
        return (z_ok and eps_ok), {
            "summary": f"2D PEC Z0={z_sim:.2f} Ω vs {hj.z0_ohms:.2f} Ω ({z_err*100:.2f}% err), eps={eps_sim:.2f}",
            "info": info,
            "metrics": [
                ("Z0 vs HJ (t=0)", f"{z_sim:.2f} Ω", f"{hj.z0_ohms:.2f} Ω (±6%)", f"{z_err*100:.2f}%", z_ok),
                ("eps_eff vs HJ", f"{eps_sim:.3f}", f"{hj.eps_eff:.3f} (±8%)", f"{eps_err*100:.2f}%", eps_ok),
            ],
            "plots": plots,
        }

    return DemoCase(
        name="2D PEC Sheet: 50 Ω FR-4",
        target_steps=target_steps,
        suggested_z=(gnd_z + sub_z1) // 2,
        sim=sim,
        pulse=pulse,
        evaluate=evaluate,
    )


def _make_stepped_sparams_case(ctx: ec_fdtd.WgpuContext) -> DemoCase:
    spec = SteppedMicrostripSpec(
        feed_width_cells=7,
        section_width_cells=18,
        section_length_cells=32,
        substrate_height_cells=4,
    )
    tb = build_stepped_microstrip_testbench(spec, context=ctx)
    feed_hj = spec.feed_analytics()
    sec_hj = spec.section_analytics()
    f_max = C0_SI / (20.0 * math.sqrt(spec.epsilon_r) * spec.cell_size_m)
    target_steps = 1800
    pulse = recommended_gaussian_pulse(tb.sim.dt, f_max_hz=f_max, num_steps=target_steps)
    sub_z0, sub_z1 = spec.substrate_z_range

    def evaluate(raw: NDArray[np.float32], dt: float) -> tuple[bool, ReportDict]:
        n = raw.shape[0]
        v1, i1 = tb.port1.extract_vi(raw)
        v2, i2 = tb.port2.extract_vi(raw)
        t_ps = np.arange(n, dtype=np.float64) * dt * 1e12
        info = [
            ("Feed", f"W={spec.feed_width_cells} cells, Z0={feed_hj.z0_ohms:.1f} Ω"),
            ("Section", f"W={spec.section_width_cells} cells, L={spec.section_length_m*1e3:.1f} mm, Z0={sec_hj.z0_ohms:.1f} Ω"),
        ]
        plots: list[Any] = [
            ("Port Waveforms", "Time (ps)", "Voltage (V)", [("V1(t)", t_ps, v1), ("V2(t)", t_ps, v2)])
        ]
        if n < 300:
            return False, {
                "summary": f"Stepped-impedance ringdown ({n}/{target_steps})...",
                "info": info,
                "metrics": [("Max |S11| err vs ABCD", "—", "< 0.070", "pending", "pending")],
                "plots": plots,
            }
        net = extract_two_port_network(v1, i1, v2, i2, dt, spec.port_separation_m, z_ref_ohms=feed_hj.z0_ohms, nfft=4096)
        s11_th, s21_th = cascaded_line_sparams(
            net.freqs_hz,
            feed_hj.z0_ohms,
            sec_hj.z0_ohms,
            sec_hj.eps_eff,
            spec.section_length_m,
            spec.feed_length_between_ports_m,
            feed_hj.eps_eff,
        )
        pband = (net.freqs_hz >= 0.5e9) & (net.freqs_hz <= 14e9)
        eband = (net.freqs_hz >= 1.0e9) & (net.freqs_hz <= 7.0e9)
        f_ghz = net.freqs_hz[pband] * 1e-9

        err_s11 = float(np.max(np.abs(np.abs(net.s11[eband]) - np.abs(s11_th[eband]))))
        err_s21 = float(np.max(np.abs(np.abs(net.s21[eband]) - np.abs(s21_th[eband]))))
        ok11 = err_s11 < 0.07
        ok21 = err_s21 < 0.07

        plots.append(
            (
                "|S11|, |S21| vs Analytical ABCD",
                "Frequency (GHz)",
                "Magnitude",
                [
                    ("|S11| FDTD", f_ghz, np.abs(net.s11[pband]), False),
                    ("|S11| ABCD", f_ghz, np.abs(s11_th[pband]), True),
                    ("|S21| FDTD", f_ghz, np.abs(net.s21[pband]), False),
                    ("|S21| ABCD", f_ghz, np.abs(s21_th[pband]), True),
                ],
            )
        )
        return (ok11 and ok21), {
            "summary": f"Max |S11| err={err_s11:.3f}, max |S21| err={err_s21:.3f} (1-7 GHz)",
            "info": info,
            "metrics": [
                ("Max |S11| err (1-7 GHz)", f"{err_s11:.4f}", "< 0.070", f"{err_s11*100:.1f}% FS", ok11),
                ("Max |S21| err (1-7 GHz)", f"{err_s21:.4f}", "< 0.070", f"{err_s21*100:.1f}% FS", ok21),
            ],
            "plots": plots,
        }

    return DemoCase(
        name="Stepped-Impedance S11/S21",
        target_steps=target_steps,
        suggested_z=(sub_z0 + sub_z1) // 2,
        sim=tb.sim,
        pulse=pulse,
        evaluate=evaluate,
    )


def _make_lumped_rc_case(ctx: ec_fdtd.WgpuContext) -> DemoCase:
    dx = 1.0e-3
    r_ohms = 50.0
    c_farads = 1.0e-12
    sim = ec_fdtd.Simulation((6, 6, 6), (dx, dx, dx), pml=None, context=ctx)
    with sim.edit_materials(bake=False) as m:
        m.mu_r[:, :, :] = 1e12
    sim.add_lumped_rlc((3, 3, 3), (1, 1, 1), direction="z", r_ohms=r_ohms, c_farads=c_farads)
    sim.add_current_source((3, 3, 3), (1, 1, 1), direction="z", value=1.0)
    sim.add_point_probe("v_rc", "vz", (3, 3, 3))
    sim.bake_materials()

    c_total = c_farads + EPSILON_0_SI * dx
    tau = r_ohms * c_total
    target_steps = 400
    pulse = np.ones(target_steps, dtype=np.float32)

    def evaluate(raw: NDArray[np.float32], dt: float) -> tuple[bool, ReportDict]:
        n = raw.shape[0]
        v_sim = raw[:, 0].astype(np.float64)
        t = (np.arange(n, dtype=np.float64) + 1.0) * dt
        v_ana = r_ohms * (1.0 - np.exp(-t / tau))
        v_end = float(v_sim[-1]) if n > 0 else 0.0
        rel_err = abs(v_end - r_ohms) / r_ohms
        ok = n >= 300 and rel_err < 1e-2
        return ok, {
            "summary": f"V_final={v_end:.3f} V vs {r_ohms:.1f} V (tau={tau*1e12:.1f} ps)",
            "info": [
                ("Circuit", f"R={r_ohms:.0f} Ω || C={c_farads*1e12:.2f} pF"),
                ("tau = R*C_tot", f"{tau*1e12:.2f} ps"),
            ],
            "metrics": [
                ("Steady-state Ohm's law", f"{v_end:.3f} V", f"{r_ohms:.2f} V", f"{rel_err*100:.3f}%", ok),
            ],
            "plots": [
                (
                    "Lumped RC Step Response",
                    "Time (ps)",
                    "Voltage (V)",
                    [
                        ("FDTD V(t)", t * 1e12, v_sim, False),
                        ("Analytical R*I*(1-e^-t/tau)", t * 1e12, v_ana, True),
                    ],
                )
            ],
        }

    return DemoCase(
        name="Lumped RC Step (Ohm's Law)",
        target_steps=target_steps,
        suggested_z=3,
        sim=sim,
        pulse=pulse,
        evaluate=evaluate,
    )


def build_cases(ctx: ec_fdtd.WgpuContext) -> list[DemoCase]:
    return [
        _make_volumetric_microstrip_case("Microstrip Z0: 50 Ω FR-4", MicrostripSpec(7, 4, 0.2e-3), ctx),
        _make_volumetric_microstrip_case("Microstrip Z0: 80 Ω FR-4", MicrostripSpec(4, 6, 0.15e-3), ctx),
        _make_pec_sheet_case(ctx),
        _make_stepped_sparams_case(ctx),
        _make_lumped_rc_case(ctx),
    ]


def run_suite_sync(headless: bool, no_wait: bool) -> int:
    ctx = ec_fdtd.WgpuContext()
    cases = build_cases(ctx)
    suite_state: list[dict[str, Any]] = [
        {"name": c.name, "status": "not_run", "summary": f"0 / {c.target_steps} steps"}
        for c in cases
    ]

    win: ec_fdtd.Window | None = None
    if not headless:
        win = ec_fdtd.Window(
            cases[0].sim,
            title="EC-FDTD Python Multi-Test Suite",
            viewer="volume",
            window_size=(1440.0, 900.0),
            suggested_z_slice=cases[0].suggested_z,
        )
        win.set_suite_items(suite_state)

    def execute_all() -> bool:
        t_start = time.perf_counter()
        for idx, case in enumerate(cases):
            case.sim.reset_fields()
            suite_state[idx]["status"] = "running"
            suite_state[idx]["summary"] = f"Running 0 / {case.target_steps}..."
            if win is not None:
                win.set_simulation(case.sim, title=case.name, suggested_z_slice=case.suggested_z)
                win.set_suite_items(suite_state)

            batch = 48
            pending: ec_fdtd.PendingProbeReadback | None = None
            for start in range(0, case.target_steps, batch):
                end = min(start + batch, case.target_steps)
                case.sim.run_with_waveforms(case.pulse[start:end], batch_size=batch, record_stride=1)

                # Non-blocking live probe readback: poll previous readback & kick off a new one.
                if pending is not None:
                    raw_live = pending.try_take()
                    if raw_live is not None:
                        pending = None
                        _, rep = case.evaluate(raw_live, case.sim.dt)
                        suite_state[idx]["summary"] = rep["summary"]
                        if win is not None:
                            win.set_report(**rep)
                            win.set_suite_items(suite_state)
                if pending is None and end < case.target_steps:
                    pending = case.sim.begin_read_probes()

                if win is not None and not win.poll(sim=case.sim, timeout_ms=0.0):
                    return False

            raw_final = case.sim.read_probes()
            passed, report = case.evaluate(raw_final, case.sim.dt)
            suite_state[idx] = {
                "name": case.name,
                "status": "passed" if passed else "failed",
                "summary": report["summary"],
                "report": report,
                "sim": case.sim,
                "suggested_z_slice": case.suggested_z,
                "step": case.sim.current_step,
            }
            tag = "PASS" if passed else "FAIL"
            print(f"  [{tag}] {case.name}: {report['summary']}", flush=True)
            if win is not None:
                win.set_report(**report)
                win.set_suite_items(suite_state)
                if not win.poll(sim=case.sim, timeout_ms=0.0):
                    return False

        elapsed = time.perf_counter() - t_start
        n_pass = sum(1 for item in suite_state if item["status"] == "passed")
        print(f"\nSuite finished in {elapsed:.2f}s: {n_pass}/{len(cases)} PASSED", flush=True)
        return True

    try:
        completed = execute_all()
        if win is not None and completed and not no_wait:
            print("Window remains interactive — click tests in Suite Overview, click 'Run All', or close.", flush=True)
            while win.poll(timeout_ms=16.0, redraw=False):
                action = win.take_action()
                if action == "run_all":
                    if not execute_all():
                        break
    finally:
        if win is not None:
            win.close()

    return 0 if all(item["status"] == "passed" for item in suite_state) else 1


async def run_suite_async(headless: bool, no_wait: bool) -> int:
    """Asyncio version showing concurrent Python coroutines running alongside GPU FDTD + Window."""
    ctx = ec_fdtd.WgpuContext()
    cases = build_cases(ctx)
    suite_state: list[dict[str, Any]] = [
        {"name": c.name, "status": "not_run", "summary": f"0 / {c.target_steps} steps"}
        for c in cases
    ]

    win: ec_fdtd.Window | None = None
    if not headless:
        win = ec_fdtd.Window(
            cases[0].sim,
            title="EC-FDTD Python Asyncio Suite",
            viewer="volume",
            window_size=(1440.0, 900.0),
            suggested_z_slice=cases[0].suggested_z,
        )
        win.set_suite_items(suite_state)

    # Concurrent asyncio heartbeat proving the event loop stays responsive during GPU work.
    ticks = 0
    stop_heartbeat = asyncio.Event()

    async def heartbeat() -> None:
        nonlocal ticks
        while not stop_heartbeat.is_set():
            ticks += 1
            await asyncio.sleep(0.02)

    hb_task = asyncio.create_task(heartbeat())
    try:
        for idx, case in enumerate(cases):
            case.sim.reset_fields()
            suite_state[idx]["status"] = "running"
            if win is not None:
                win.set_simulation(case.sim, title=case.name, suggested_z_slice=case.suggested_z)
                win.set_suite_items(suite_state)

            batch = 48
            for start in range(0, case.target_steps, batch):
                end = min(start + batch, case.target_steps)
                case.sim.run_with_waveforms(case.pulse[start:end], batch_size=batch, record_stride=1)
                if win is not None and not win.poll(sim=case.sim, timeout_ms=0.0):
                    return 0
                await asyncio.sleep(0.0)

            raw_final = await ec_fdtd.read_probes_async(case.sim)
            passed, report = case.evaluate(raw_final, case.sim.dt)
            suite_state[idx] = {
                "name": case.name,
                "status": "passed" if passed else "failed",
                "summary": report["summary"],
                "report": report,
                "sim": case.sim,
                "suggested_z_slice": case.suggested_z,
                "step": case.sim.current_step,
            }
            tag = "PASS" if passed else "FAIL"
            print(f"  [{tag}] {case.name}: {report['summary']}", flush=True)
            if win is not None:
                win.set_report(**report)
                win.set_suite_items(suite_state)
                win.poll(sim=case.sim, timeout_ms=0.0)

        print(f"\nAsyncio suite finished ({ticks} concurrent event-loop heartbeat ticks recorded).", flush=True)
        if win is not None and not no_wait:
            await ec_fdtd.pump_window_until_closed(win)
    finally:
        stop_heartbeat.set()
        await hb_task
        if win is not None:
            win.close()

    return 0 if all(item["status"] == "passed" for item in suite_state) else 1


def main() -> int:
    sys.stdout.reconfigure(encoding='utf-8')
    parser = argparse.ArgumentParser(description="EC-FDTD Python multi-test visualiser demo")
    parser.add_argument("--async", dest="use_async", action="store_true", help="Run inside asyncio")
    parser.add_argument("--headless", action="store_true", help="Skip opening native window")
    parser.add_argument("--no-wait", action="store_true", help="Close window once suite finishes")
    args = parser.parse_args()

    if args.use_async:
        return asyncio.run(run_suite_async(headless=args.headless, no_wait=args.no_wait))
    return run_suite_sync(headless=args.headless, no_wait=args.no_wait)


if __name__ == "__main__":
    raise SystemExit(main())
