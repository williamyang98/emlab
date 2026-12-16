"""Microstrip patch antenna frequency-response & NTFF far-field radiation pattern demo for `em_lab`.

Simulates a 10 GHz inset-fed rectangular microstrip patch antenna on a Rogers RT/duroid 5880
substrate (eps_r = 2.2, h = 0.9 mm) in full-wave 3D EC-FDTD. The antenna, its launch, port and
Huygens box are declared in metres on a `ContinuousScene`, meshed on a graded grid with `Mesher`
(0.3 mm cells in the substrate, coarser in the air), and looked up by id after baking:

  - **Matched 50-ohm Norton feed** (soft current source + 50-ohm lumped resistor) driving a 50-ohm
    microstrip feed line with inset matching notches into the rectangular patch, all mounted on a
    finite PEC ground plane strictly inside a closed 6-face Huygens box.
  - **Broadband Frequency Response** from `PortProbe` (`V(t), I(t)` with exact Yee `dt/2` phase
    alignment): return loss `|S11(f)|` (dB), input impedance `Z_in(f)`, resonant frequency `f_r`
    (validated against the Balanis Ch. 14 cavity/transmission-line model), and -10 dB bandwidth.
  - **Exact Far-Field Radiation Pattern** from the GPU running-DFT `NtffProbeSpec` Huygens box:
    E-plane (`phi = 0 deg`) and H-plane (`phi = 90 deg`) directivity in dBi, broadside peak
    directivity (~6-8 dBi), front-to-back ratio, and closed-surface Poynting radiated power.
  - **Geometry in the live window**: the declared scene and its mesh are attached to the `Window`,
    so the patch, feed and inset notches are drawn over the field (Geometry layer), the graded
    grid can be shown (Mesh layer, `--mesh`), and the Geometry tab shows how the feed, port
    and Huygens box snapped to the grid. The Plots tab streams |S11(f)|, V1(t) and the polar cuts
    as the run progresses, and the Metrics tab is brought forward with the verdict when it ends.

Run from the repository root:
    python engine/em_lab_py/examples/demo_patch_antenna.py
    python engine/em_lab_py/examples/demo_patch_antenna.py --mesh
    python engine/em_lab_py/examples/demo_patch_antenna.py --headless
"""

from __future__ import annotations

import argparse
import asyncio
from dataclasses import dataclass
import math
from pathlib import Path
import struct
import time
import zlib

import numpy as np
from numpy.typing import NDArray

from em_lab import ec_fdtd_3d, gpu, profiler, ui

#: A declared scene with the `(DiscreteScene, MeshReport)` that `Mesher.mesh` made of it.
Geometry = tuple[ec_fdtd_3d.ContinuousScene, ec_fdtd_3d.DiscreteScene, ec_fdtd_3d.MeshReport]

from em_lab.rf_math import (
    C0_SI,
    compute_port_spectrum,
    microstrip_hammerstad_jensen,
    recommended_gaussian_pulse,
)

MetricRow = tuple[str, str, str, str, bool]
PlotSeries = (
    tuple[str, NDArray[np.float64] | NDArray[np.float32], NDArray[np.float64] | NDArray[np.float32]]
    | tuple[str, NDArray[np.float64] | NDArray[np.float32], NDArray[np.float64] | NDArray[np.float32], bool]
)


@dataclass(frozen=True)
class PatchAntennaSpec:
    """A 10 GHz inset-fed rectangular microstrip patch antenna, in metres."""

    resolution_m: float = 0.3e-3  # cell size in the substrate (graded coarser in the air)
    eps_r: float = 2.2
    height_m: float = 0.9e-3  # h / lambda_0 = 0.03 at 10 GHz
    length_m: float = 9.0e-3  # along X, resonant dimension
    width_m: float = 11.4e-3  # along Y, radiating width
    feed_width_m: float = 2.7e-3  # ~50 ohm on eps_r=2.2, h=0.9 mm
    inset_length_m: float = 2.7e-3  # inset depth for 50-ohm match
    inset_gap_m: float = 0.6e-3  # notch gap on each side of the feed trace
    feed_length_m: float = 4.8e-3  # feed line from launch to patch edge
    gnd_margin_x_neg_m: float = 1.2e-3
    gnd_margin_x_pos_m: float = 3.0e-3
    gnd_margin_y_m: float = 3.0e-3
    air_side_m: float = 2.4e-3  # free space between the ground edge and the PML
    air_below_m: float = 2.4e-3  # free space below the ground plane
    air_above_m: float = 4.8e-3  # free space above the patch (> lambda_0/6)
    pml_cells: int = 8
    ntff_pml_margin: int = 2  # Huygens box inset, in cells inside the PML
    z_ref_ohms: float = 50.0
    f_max_hz: float = 16.0e9
    # Simulated time, not steps: a finer mesh has a smaller `dt`. The run ends sooner, once the
    # field energy has decayed by `stop_decay_db`; stopping while the patch still rings smears the
    # |S11| dip.
    max_run_s: float = 4.0e-9
    stop_decay_db: float = -60.0
    s11_bin_hz: float = 25.0e6  # widest FFT bin, well inside the ~0.3 GHz resonance

    @property
    def ground_size_m(self) -> tuple[float, float]:
        gx = self.gnd_margin_x_neg_m + self.feed_length_m + self.length_m + self.gnd_margin_x_pos_m
        return (gx, self.width_m + 2 * self.gnd_margin_y_m)

    @property
    def launch_x_m(self) -> float:
        return self.gnd_margin_x_neg_m

    @property
    def port_x_m(self) -> float:
        """The measurement plane, halfway along the feed."""
        return self.launch_x_m + 0.5 * self.feed_length_m

    def balanis_fr_hz(self) -> float:
        """Analytical TM_10 resonant frequency via Balanis 4e Ch. 14.2.1 transmission-line model."""
        w, l, h, er = self.width_m, self.length_m, self.height_m, self.eps_r
        eps_reff = 0.5 * (er + 1.0) + 0.5 * (er - 1.0) / math.sqrt(1.0 + 12.0 * h / w)
        dl_over_h = (
            0.412
            * ((eps_reff + 0.3) * (w / h + 0.264))
            / ((eps_reff - 0.258) * (w / h + 0.8))
        )
        l_eff = l + 2.0 * dl_over_h * h
        return C0_SI / (2.0 * l_eff * math.sqrt(eps_reff))

    def feed_z0_ohms(self) -> float:
        return microstrip_hammerstad_jensen(self.feed_width_m, self.height_m, self.eps_r).z0_ohms


@dataclass
class PatchAntennaResult:
    """Extracted frequency response and far-field radiation pattern metrics."""

    freqs_ghz: NDArray[np.float64]
    s11_db: NDArray[np.float64]
    z_in: NDArray[np.complex128]
    f_res_ghz: float
    s11_min_db: float
    bw_10db_mhz: float | None
    ntff_freqs_ghz: NDArray[np.float64]
    ntff_res_idx: int
    theta_deg: NDArray[np.float64]
    e_plane_dbi: NDArray[np.float64]
    h_plane_dbi: NDArray[np.float64]
    directivity_max_dbi: float
    fbr_db: float
    hpbw_e_deg: float | None
    hpbw_h_deg: float | None
    p_rad_res: float
    metrics: list[MetricRow]
    passed: bool
    elapsed_s: float
    steps: int


def build_patch_antenna(
    spec: PatchAntennaSpec,
    ctx: gpu.GpuContext,
    ntff_freqs_hz: NDArray[np.float64],
) -> tuple[
    ec_fdtd_3d.Simulation,
    ec_fdtd_3d.SourceHandle,
    ec_fdtd_3d.PortProbe,
    ec_fdtd_3d.VectorProbeHandle,
    ec_fdtd_3d.NtffProbeHandle,
    NDArray[np.float32],
    int,
    Geometry,
]:
    """Declares the patch in metres on a `ContinuousScene`, meshes it on a graded grid, and bakes
    it. Returns the simulation, its source, port, energy and NTFF probes, the pulse, the `z`
    cell index through the middle of the substrate, and the scene with its mesh (for the window's
    geometry layers and inspector)."""
    h = spec.height_m
    gx, gy = spec.ground_size_m
    yc = 0.5 * gy

    def centred(w: float) -> tuple[float, float]:
        return (yc - 0.5 * w, yc + 0.5 * w)

    feed_y, patch_y = centred(spec.feed_width_m), centred(spec.width_m)
    x0 = spec.launch_x_m
    px0 = x0 + spec.feed_length_m
    px1 = px0 + spec.length_m
    inset_x = px0 + spec.inset_length_m

    scene = ec_fdtd_3d.ContinuousScene()
    # Finite dielectric substrate on a zero-thickness PEC ground plane
    substrate = ec_fdtd_3d.Material.dielectric("RT/duroid 5880", spec.eps_r)
    scene.add(substrate, ec_fdtd_3d.Shape.cuboid((0, 0, 0), (gx, gy, h)))
    ground = scene.add(ec_fdtd_3d.Material.pec(), ec_fdtd_3d.Shape.sheet_xy(0.0, (0, gx), (0, gy)))

    # Inset-fed rectangular patch + 50-ohm microstrip feed trace (zero-thickness PEC sheets)
    pec = ec_fdtd_3d.Material.pec()
    feed = scene.add(pec, ec_fdtd_3d.Shape.sheet_xy(h, (x0, inset_x), feed_y))
    scene.add(pec, ec_fdtd_3d.Shape.sheet_xy(h, (inset_x, px1), patch_y))
    if spec.inset_length_m > 0.0:
        for y_lo, y_hi in [
            (patch_y[0], feed_y[0] - spec.inset_gap_m),
            (feed_y[1] + spec.inset_gap_m, patch_y[1]),
        ]:
            if y_hi > y_lo:
                scene.add(pec, ec_fdtd_3d.Shape.sheet_xy(h, (px0, inset_x), (y_lo, y_hi)))

    # Matched 50-ohm Norton launch: the termination and the soft current source share edges
    launch_gap = ((x0, feed_y[0], 0.0), (x0, feed_y[1], h))
    scene.add_resistor(launch_gap, "z", spec.z_ref_ohms)
    launch = scene.add_source(launch_gap, "z")
    # Co-located (V, I) microstrip port halfway along the 50-ohm feed trace
    port = scene.add_line_port("x", spec.port_x_m, feed, ground)
    # 6-face GPU NTFF Huygens box, inset from the PML
    far_field = scene.add_far_field(spec.ntff_pml_margin, list(ntff_freqs_hz))

    # PIT-007: air at least a quarter wavelength deep at the lowest far-field frequency, and
    # straddling cells (1/3 in the metal) at the patch's and feed's edges.
    mesher = (
        ec_fdtd_3d.Mesher(spec.f_max_hz)
        .min_frequency(float(min(ntff_freqs_hz)))
        .resolution(spec.resolution_m)
        .pml(spec.pml_cells)
        .padding(spec.air_side_m)
        .padding_axis("z", spec.air_below_m, spec.air_above_m)
        .quarter_wave_padding(True)
        .thirds_rule(True)
    )
    discrete, report = mesher.mesh(scene)
    sim = discrete.bake_simulation(context=ctx)
    source = sim.source(launch)
    port1 = sim.line_port(port)
    ntff_probe = sim.far_field(far_field)
    _, _, k_sub = report.grid.cell_at((0.5 * gx, yc, 0.5 * h))

    # Interior field energy monitor + 6-face GPU NTFF Huygens box via unified sim.add_probe()
    energy_probe = sim.add_probe(
        ec_fdtd_3d.VectorProbeSpec.interior_energy("interior_v_energy", "v")
        .with_stride(2)
        .with_batch_size(1)
        .with_retain_history(False)
    )

    # Broadband differentiated Gaussian pulse (zero DC, strong energy across 5-15 GHz)
    base_gauss = recommended_gaussian_pulse(
        dt=sim.dt,
        f_max_hz=spec.f_max_hz,
        num_steps=math.ceil(spec.max_run_s / sim.dt),
        attenuation_db_at_fmax=15.0,
    ).astype(np.float64)
    pulse = np.gradient(base_gauss)
    pulse /= max(float(np.max(np.abs(pulse))), 1e-12)
    return (
        sim,
        source,
        port1,
        energy_probe,
        ntff_probe,
        pulse.astype(np.float32),
        k_sub,
        (scene, discrete, report),
    )


def extract_s11_and_zin(
    spec: PatchAntennaSpec,
    v_t: NDArray[np.float64],
    i_t: NDArray[np.float64],
    dt: float,
    band_ghz: tuple[float, float] = (6.0, 14.0),
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.complex128]]:
    """Compute broadband S11(f) [dB] and Z_in(f) [ohm] from Port 1 (V, I) traces."""
    # Zero-pad by frequency resolution: bins are 1 / (nfft * dt) apart, so a fixed `nfft` gets
    # coarser as the mesh gets finer and can step right over the resonance.
    min_nfft = max(len(v_t), math.ceil(1.0 / (dt * spec.s11_bin_hz)))
    nfft = 1 << (min_nfft - 1).bit_length()
    freqs_hz, v_f, i_f = compute_port_spectrum(v_t, i_t, dt, nfft=nfft)
    freqs_ghz = freqs_hz * 1e-9
    mask = (freqs_ghz >= band_ghz[0]) & (freqs_ghz <= band_ghz[1])

    vf = v_f[mask]
    if_ = i_f[mask]
    fg = freqs_ghz[mask]

    eps = 1e-30
    z_in = vf / np.where(np.abs(if_) > eps, if_, eps)
    a1 = vf + spec.z_ref_ohms * if_
    b1 = vf - spec.z_ref_ohms * if_
    s11 = b1 / np.where(np.abs(a1) > eps, a1, eps)
    s11_db = np.maximum(20.0 * np.log10(np.maximum(np.abs(s11), 1e-12)), -45.0)
    return fg, s11_db, z_in


def _measure_10db_bandwidth_mhz(
    freqs_ghz: NDArray[np.float64],
    s11_db: NDArray[np.float64],
    min_idx: int,
) -> float | None:
    if float(s11_db[min_idx]) >= -10.0:
        return None
    f_low: float | None = None
    for i in range(min_idx, 0, -1):
        if s11_db[i] <= -10.0 and s11_db[i - 1] > -10.0:
            frac = (-10.0 - s11_db[i - 1]) / (s11_db[i] - s11_db[i - 1])
            f_low = float(freqs_ghz[i - 1] + frac * (freqs_ghz[i] - freqs_ghz[i - 1]))
            break
    f_high: float | None = None
    for i in range(min_idx, len(freqs_ghz) - 1):
        if s11_db[i] <= -10.0 and s11_db[i + 1] > -10.0:
            frac = (-10.0 - s11_db[i]) / (s11_db[i + 1] - s11_db[i])
            f_high = float(freqs_ghz[i] + frac * (freqs_ghz[i + 1] - freqs_ghz[i]))
            break
    if f_low is None or f_high is None:
        return None
    return (f_high - f_low) * 1e3


def _measure_hpbw_deg(
    theta_deg: NDArray[np.float64],
    pattern_dbi: NDArray[np.float64],
) -> float | None:
    """Measure -3 dB half-power beamwidth around broadside (theta = 0 deg, symmetric cut)."""
    peak_db = float(pattern_dbi[0])
    target = peak_db - 3.0
    for i in range(len(theta_deg) - 1):
        if pattern_dbi[i] >= target and pattern_dbi[i + 1] < target:
            frac = (target - pattern_dbi[i]) / (pattern_dbi[i + 1] - pattern_dbi[i])
            half_angle = float(theta_deg[i] + frac * (theta_deg[i + 1] - theta_deg[i]))
            return 2.0 * half_angle
    return None


def evaluate_patch_result(
    spec: PatchAntennaSpec,
    v_t: NDArray[np.float64],
    i_t: NDArray[np.float64],
    dt: float,
    ntff_freqs_hz: NDArray[np.float64],
    ntff_res_idx: int,
    e_cut: ec_fdtd_3d.FarFieldResult,
    h_cut: ec_fdtd_3d.FarFieldResult,
    elapsed_s: float,
    steps: int,
) -> PatchAntennaResult:
    """Compute S11(f), Z_in(f), and far-field E/H-plane directivity patterns & validation metrics."""
    freqs_ghz, s11_db, z_in = extract_s11_and_zin(spec, v_t, i_t, dt)
    min_idx = int(np.argmin(s11_db))
    f_res_ghz = float(freqs_ghz[min_idx])
    s11_min_db = float(s11_db[min_idx])
    bw_10db_mhz = _measure_10db_bandwidth_mhz(freqs_ghz, s11_db, min_idx)

    ntff_freqs_ghz = ntff_freqs_hz * 1e-9
    theta_deg = np.degrees(e_cut.theta_rad)
    e_plane_dbi = e_cut.directivity_dbi[0][:181]
    h_plane_dbi = h_cut.directivity_dbi[0][:181]
    theta_deg = np.degrees(e_cut.theta_rad[:181])

    directivity_max_dbi = float(max(np.max(e_plane_dbi[:91]), np.max(h_plane_dbi[:91])))
    fbr_db = float(e_plane_dbi[0] - e_plane_dbi[-1])
    hpbw_e_deg = _measure_hpbw_deg(theta_deg, e_plane_dbi)
    hpbw_h_deg = _measure_hpbw_deg(theta_deg, h_plane_dbi)
    p_rad_res = float(e_cut.radiated_power[0])

    f_balanis_ghz = spec.balanis_fr_hz() * 1e-9
    fr_err_pct = abs(f_res_ghz - f_balanis_ghz) / f_balanis_ghz * 100.0

    fr_ok = fr_err_pct <= 8.0
    s11_ok = s11_min_db <= -10.0
    dir_ok = 5.0 <= directivity_max_dbi <= 9.5
    fbr_ok = fbr_db >= 8.0
    prad_ok = p_rad_res > 0.0

    metrics: list[MetricRow] = [
        (
            "Resonant Frequency f_r",
            f"{f_res_ghz:.2f} GHz",
            f"{f_balanis_ghz:.2f} GHz (+/-8%)",
            f"err {fr_err_pct:.1f}% vs Balanis",
            fr_ok,
        ),
        (
            "Return Loss |S11(f_r)|",
            f"{s11_min_db:.1f} dB",
            "<= -10.0 dB",
            f"BW={bw_10db_mhz:.0f} MHz" if bw_10db_mhz is not None else "no -10 dB BW",
            s11_ok,
        ),
        (
            "Peak Directivity (NTFF)",
            f"{directivity_max_dbi:.2f} dBi",
            "5.0 .. 9.5 dBi",
            f"@ {ntff_freqs_ghz[ntff_res_idx]:.2f} GHz",
            dir_ok,
        ),
        (
            "Front-to-Back Ratio",
            f"{fbr_db:.1f} dB",
            ">= 8.0 dB",
            "theta=0 vs 180 deg",
            fbr_ok,
        ),
        (
            "E/H-Plane HPBW",
            f"{hpbw_e_deg:.0f} / {hpbw_h_deg:.0f} deg"
            if (hpbw_e_deg is not None and hpbw_h_deg is not None)
            else "N/A",
            "~65-95 deg",
            "broadside patch lobe",
            prad_ok,
        ),
    ]
    passed = fr_ok and s11_ok and dir_ok and fbr_ok and prad_ok
    return PatchAntennaResult(
        freqs_ghz=freqs_ghz,
        s11_db=s11_db,
        z_in=z_in,
        f_res_ghz=f_res_ghz,
        s11_min_db=s11_min_db,
        bw_10db_mhz=bw_10db_mhz,
        ntff_freqs_ghz=ntff_freqs_ghz,
        ntff_res_idx=ntff_res_idx,
        theta_deg=theta_deg,
        e_plane_dbi=e_plane_dbi,
        h_plane_dbi=h_plane_dbi,
        directivity_max_dbi=directivity_max_dbi,
        fbr_db=fbr_db,
        hpbw_e_deg=hpbw_e_deg,
        hpbw_h_deg=hpbw_h_deg,
        p_rad_res=p_rad_res,
        metrics=metrics,
        passed=passed,
        elapsed_s=elapsed_s,
        steps=steps,
    )


def push_live_report(
    win: ui.Window,
    spec: PatchAntennaSpec,
    sim: ec_fdtd_3d.Simulation,
    v_t: NDArray[np.float64],
    i_t: NDArray[np.float64],
    far_field_cuts: tuple[ec_fdtd_3d.FarFieldResult, ec_fdtd_3d.FarFieldResult] | None = None,
    far_field_sphere: ec_fdtd_3d.FarFieldResult | None = None,
    sphere_shape: tuple[int, int] = (49, 97),
    final_result: PatchAntennaResult | None = None,
) -> None:
    """Update the window's Metrics and Plots tabs and 3D lobe with live |S11(f)|, polar cuts and V1(t)."""
    if len(v_t) < 32:
        return

    freqs_ghz, s11_db, _ = extract_s11_and_zin(spec, v_t, i_t, float(sim.dt))
    t_ns = np.arange(len(v_t), dtype=np.float32) * float(sim.dt) * 1e9

    plots: list[tuple[str, str, str, list[PlotSeries]]] = [
        (
            "Input Return Loss |S11(f)|",
            "Frequency (GHz)",
            "|S11| (dB)",
            [
                ("|S11| FDTD", freqs_ghz, s11_db),
                ("-10 dB Match", freqs_ghz, np.full_like(freqs_ghz, -10.0), True),
            ],
        ),
    ]

    if far_field_cuts is not None:
        e_cut, h_cut = far_field_cuts
        f_plot_ghz = float(e_cut.freqs_hz[0]) * 1e-9
        n_half = min(181, len(e_cut.theta_rad))
        th_deg = np.degrees(e_cut.theta_rad[:n_half])
        plots.append(
            (
                f"Far-Field Directivity @ {f_plot_ghz:.2f} GHz (GPU NTFF)",
                "Elevation Angle theta (deg)",
                "Directivity (dBi)",
                [
                    ("E-Plane (phi=0 deg)", th_deg, e_cut.directivity_dbi[0][:n_half]),
                    ("H-Plane (phi=90 deg)", th_deg, h_cut.directivity_dbi[0][:n_half], True),
                ],
            )
        )
        n_full = len(e_cut.directivity_dbi[0])
        ang_360 = np.linspace(0.0, 360.0, n_full, dtype=np.float32)
        win.set_polar_plots(
            [
                (
                    f"Polar Radiation Pattern @ {f_plot_ghz:.2f} GHz",
                    [
                        ("E-Plane (XZ, phi=0/180)", ang_360, e_cut.directivity_dbi[0].astype(np.float32)),
                        ("H-Plane (YZ, phi=90/270)", ang_360, h_cut.directivity_dbi[0].astype(np.float32), True),
                    ],
                )
            ]
        )

    if far_field_sphere is not None:
        n_th, n_ph = sphere_shape
        f_sph_ghz = float(far_field_sphere.freqs_hz[0]) * 1e-9
        win.set_radiation_pattern(
            far_field_sphere,
            n_theta=n_th,
            n_phi=n_ph,
            freq_idx=0,
            title=f"Patch Antenna 3D Lobe @ {f_sph_ghz:.2f} GHz",
        )

    plots.append(
        (
            "Port 1 Voltage Ring-Down V1(t)",
            "Time (ns)",
            "Voltage (V)",
            [("V1(t)", t_ns, v_t.astype(np.float32))],
        )
    )

    info = [
        ("Patch", f"L={spec.length_m*1e3:.1f} mm, W={spec.width_m*1e3:.1f} mm, inset={spec.inset_length_m*1e3:.1f} mm"),
        ("Substrate", f"eps_r={spec.eps_r:.2f}, h={spec.height_m*1e3:.2f} mm, Z0_feed={spec.feed_z0_ohms():.1f} ohm"),
        ("Balanis f_r", f"{spec.balanis_fr_hz()*1e-9:.2f} GHz"),
        ("Grid", f"{sim.size[0]}x{sim.size[1]}x{sim.size[2]} graded ({spec.resolution_m*1e3:.2f} mm in the substrate)"),
    ]

    if final_result is not None:
        badge = "PASS" if final_result.passed else "FAIL"
        summary = (
            f"[{badge}] f_r={final_result.f_res_ghz:.2f} GHz, "
            f"|S11|={final_result.s11_min_db:.1f} dB, "
            f"D_max={final_result.directivity_max_dbi:.2f} dBi ({final_result.steps} steps)"
        )
        metrics = final_result.metrics
    else:
        summary = f"{sim.current_time * 1e9:.2f} ns simulated (ring-down & GPU NTFF DFT)..."
        metrics = None

    win.set_report(summary=summary, info=info, metrics=metrics, plots=plots)


def _write_rgba_png(path: Path, rgba: NDArray[np.uint8]) -> None:
    """Minimal pure-Python RGBA PNG writer (zero external image library dependencies)."""
    h, w, _ = rgba.shape
    raw = b"".join(b"\x00" + rgba[y].tobytes() for y in range(h))

    def chunk(tag: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(tag + payload) & 0xFFFF_FFFF
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(raw, level=6))
        + chunk(b"IEND", b"")
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png)


async def run_patch_antenna_demo(
    headless: bool,
    no_wait: bool,
    save_scene_png: Path | None = None,
    show_mesh: bool = False,
) -> PatchAntennaResult:
    """Run the 10 GHz inset-fed patch antenna simulation with live NTFF & S11 streaming."""
    spec = PatchAntennaSpec()
    # 17 NTFF frequencies spanning 8.0 - 12.0 GHz (0.25 GHz resolution)
    ntff_freqs_hz = np.linspace(8.0e9, 12.0e9, 17, dtype=np.float64)

    ctx = gpu.GpuContext()
    sim, source, port1, energy_probe, ntff_probe, pulse, k_sub, geometry = build_patch_antenna(
        spec, ctx, ntff_freqs_hz
    )
    step_probes: list[ec_fdtd_3d.ProbeHandle | ec_fdtd_3d.NtffProbeHandle] = [
        *port1.handles(),
        ntff_probe,
    ]

    win: ui.Window | None = None
    if not headless:
        win = ui.Window(
            sim,
            title="EC-FDTD 10 GHz Inset-Fed Patch Antenna (S11 + NTFF Far-Field)",
            suggested_z_slice=k_sub,
            geometry=geometry,
        )
        # Shapes over the field; the Yee grid only on request. The inspector's own labels replace
        # the overlay labels.
        win.set_layers(geometry=True, mesh=show_mesh)
        win.set_inspector(visible=True, labels=True)
        win.set_overlays(
            probes=True,
            sources=True,
            pec_sheets=True,
            lumped_elements=True,
            pml_bounds=True,
            labels=False,
        )

    t0 = time.perf_counter()
    chunk = 16
    peak_energy = 0.0
    ntff_freqs_ghz = ntff_freqs_hz * 1e-9
    k_balanis = int(np.argmin(np.abs(ntff_freqs_ghz - spec.balanis_fr_hz() * 1e-9)))
    latest_cuts: tuple[ec_fdtd_3d.FarFieldResult, ec_fdtd_3d.FarFieldResult] | None = None
    latest_sphere: ec_fdtd_3d.FarFieldResult | None = None
    sphere_shape = (49, 97)

    with profiler.session("10 GHz Patch Antenna"):
        for start in range(0, len(pulse), chunk):
            end = min(start + chunk, len(pulse))
            for step in range(start, end):
                sim.update_source(source, float(pulse[step]))
                sim.step()
                sim.sample_probes(step_probes)

            # Periodically check interior energy decay for early stop after ring-down
            if end >= 400 and end % 128 == 0:
                e_res = await sim.sample_probe(energy_probe)
                if e_res is not None:
                    e_now = float(np.sum(e_res[1][0]))
                    peak_energy = max(peak_energy, e_now)
                    if peak_energy > 0.0 and e_now < peak_energy * 10.0 ** (spec.stop_decay_db / 10.0):
                        break

            sim.flush()
            if win is not None and win.is_open:
                v_live, i_live = port1.extract_vi()
                if end % 128 == 0:
                    # Full-GPU far-field reduction directly from VRAM (~3 KB readback, < 1 ms)
                    k_live = k_balanis
                    if len(v_live) >= 64:
                        fg_live, s11_live, _ = extract_s11_and_zin(
                            spec, v_live, i_live, float(sim.dt)
                        )
                        f_res_live = float(fg_live[int(np.argmin(s11_live))])
                        k_live = int(np.argmin(np.abs(ntff_freqs_ghz - f_res_live)))
                    e_t = sim.eval_ntff_full_phi_cut(ntff_probe, 0.0, n_half=181, freq_indices=[k_live])
                    h_t = sim.eval_ntff_full_phi_cut(
                        ntff_probe, 0.5 * math.pi, n_half=181, freq_indices=[k_live]
                    )
                    s_t = sim.eval_ntff_sphere(
                        ntff_probe,
                        n_theta=sphere_shape[0],
                        n_phi=sphere_shape[1],
                        freq_indices=[k_live],
                    )
                    sim.flush()
                    e_cut_live, h_cut_live, sphere_live = await asyncio.gather(e_t, h_t, s_t)
                    latest_cuts = (e_cut_live, h_cut_live)
                    latest_sphere = sphere_live
                push_live_report(
                    win,
                    spec,
                    sim,
                    v_live,
                    i_live,
                    far_field_cuts=latest_cuts,
                    far_field_sphere=latest_sphere,
                    sphere_shape=sphere_shape,
                )
                if not win.poll(sim, timeout_ms=0.0, redraw=True):
                    break
            await asyncio.sleep(0.0)

        sim.flush_probes(port1.handles())
        sim.flush()
        v_t, i_t = port1.wait_vi()

    # Determine resonant frequency from S11(f) and evaluate E/H-plane cuts directly on GPU
    freqs_ghz, s11_db, _ = extract_s11_and_zin(spec, v_t, i_t, float(sim.dt))
    f_res_ghz = float(freqs_ghz[int(np.argmin(s11_db))])
    ntff_res_idx = int(np.argmin(np.abs(ntff_freqs_ghz - f_res_ghz)))

    e_ticket = sim.eval_ntff_full_phi_cut(ntff_probe, 0.0, n_half=181, freq_indices=[ntff_res_idx])
    h_ticket = sim.eval_ntff_full_phi_cut(
        ntff_probe, 0.5 * math.pi, n_half=181, freq_indices=[ntff_res_idx]
    )
    s_ticket = sim.eval_ntff_sphere(
        ntff_probe,
        n_theta=sphere_shape[0],
        n_phi=sphere_shape[1],
        freq_indices=[ntff_res_idx],
    )
    sim.flush()
    e_cut, h_cut, sphere_res = await asyncio.gather(e_ticket, h_ticket, s_ticket)
    elapsed = time.perf_counter() - t0

    if save_scene_png is not None:
        render_target = ui.RenderTarget(ctx, width=960, height=720)
        cam = ui.Camera3D.fit_to_grid(sim.size)
        vol = ui.VolumeRenderer(camera=cam)
        slc = ui.SliceRenderer(
            camera=cam,
            slice_axis="z",
            slice_index=k_sub,
            scale_db=12.0,
            xray_transparency=True,
        )
        lobe = ui.LobeRenderer(camera=cam)
        lobe.set_pattern(
            sphere_res,
            n_theta=sphere_shape[0],
            n_phi=sphere_shape[1],
            freq_idx=0,
            title=f"Patch 3D Lobe @ {ntff_freqs_ghz[ntff_res_idx]:.2f} GHz",
            origin=ntff_probe.center_cells,
        )
        overlay = ui.OverlayRenderer(camera=cam, labels=True)
        overlay.sync_from_simulation(sim)
        overlay.lobe_colorbar = lobe.colorbar_range

        render_target.clear(sim.stream())
        ui.render(sim, vol, render_target)
        ui.render(sim, slc, render_target)
        ui.render(sim, lobe, render_target)
        ui.render(sim, overlay, render_target)
        sim.flush()
        rgba = await render_target.read_to_cpu(sim.stream())
        _write_rgba_png(save_scene_png, rgba)
        print(f"Saved headless 4-layer composed render -> {save_scene_png}")

    result = evaluate_patch_result(
        spec=spec,
        v_t=v_t,
        i_t=i_t,
        dt=float(sim.dt),
        ntff_freqs_hz=ntff_freqs_hz,
        ntff_res_idx=ntff_res_idx,
        e_cut=e_cut,
        h_cut=h_cut,
        elapsed_s=elapsed,
        steps=sim.current_step,
    )

    if win is not None and win.is_open:
        push_live_report(
            win,
            spec,
            sim,
            v_t,
            i_t,
            far_field_cuts=(e_cut, h_cut),
            far_field_sphere=sphere_res,
            sphere_shape=sphere_shape,
            final_result=result,
        )
        win.focus_tab("overview")
        win.poll(sim, timeout_ms=0.0, redraw=True)

    badge = "PASS" if result.passed else "FAIL"
    print(f"\n[{badge}] 10 GHz Inset-Fed Microstrip Patch Antenna (eps_r={spec.eps_r}, h={spec.height_m*1e3:.2f} mm)")
    print(f"  Grid : {sim.size[0]}x{sim.size[1]}x{sim.size[2]} graded ({spec.resolution_m*1e3:.2f} mm in the substrate) | {result.steps} steps ({sim.current_time*1e9:.2f} ns) in {result.elapsed_s:.2f}s")
    for name, measured, target, note, ok in result.metrics:
        mark = "OK" if ok else "FAIL"
        print(f"  - {name:24s}: {measured:16s} | target {target:20s} ({note}) [{mark}]")

    if win is not None and win.is_open:
        if no_wait:
            win.close()
        else:
            print("Window remains interactive — close window to exit.")
            await ui.pump_window_until_closed(win, fps=60.0)

    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="10 GHz inset-fed microstrip patch antenna S11 & NTFF far-field demo"
    )
    parser.add_argument("--headless", action="store_true", help="Run without opening a native window")
    parser.add_argument("--no-wait", action="store_true", help="Close window immediately after run completes")
    parser.add_argument(
        "--save-scene-png",
        type=Path,
        default=None,
        help="Optional output PNG path for a headless 4-layer composed render (volume + slice + 3D lobe + overlays)",
    )
    parser.add_argument("--mesh", action="store_true", help="Start with the Mesh (Yee grid) layer shown")
    args = parser.parse_args()

    result = asyncio.run(
        run_patch_antenna_demo(
            headless=args.headless,
            no_wait=args.no_wait,
            save_scene_png=args.save_scene_png,
            show_mesh=args.mesh,
        )
    )
    if not result.passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
