"""Phased-array antenna validation demo for `em_lab` with async probe streaming and optional `Window`.

Validates five canonical Uniform Linear Phased Array (ULA) configurations from antenna theory
(C. A. Balanis, *Antenna Theory: Analysis and Design*, 4th ed., Ch. 6; R. J. Mailloux,
*Phased Array Antenna Handbook*, 2nd ed.) in full-wave 3D EC-FDTD:

  1. `broadside` : 4-element ULA, d = lambda/2, beta = 0 deg
                   (main beam at 0 deg, first nulls at +/-30 deg, HPBW ~ 26.3 deg, SLL ~ -11.3 dB)
  2. `steered30` : 4-element steered ULA, d = lambda/2, beta = -90 deg (theta_0 = +30 deg)
                   (electronic beam steering to +30 deg, nulls at 0 deg and +/-90 deg, scan broadening)
  3. `endfire`   : 4-element ordinary end-fire ULA, d = lambda/4, beta = -90 deg (theta_0 = +90 deg)
                   (unidirectional beam at +90 deg, deep broadside & back-lobe nulls)
  4. `binomial`  : 4-element binomial broadside array, d = lambda/2, weights [1, 3, 3, 1]
                   (Stone 1929 / Balanis 6.8.2: zero sidelobes, wider HPBW ~ 34.9 deg)
  5. `grating`   : 3-element sparse array, d = lambda, theta_0 = +20 deg (beta = -123.1 deg)
                   (demonstrates grating lobe at arcsin(sin(20 deg) - 1) = -41.1 deg)

Each element is a z-directed short dipole centered in the XY H-plane (omnidirectional in azimuth),
so the H-plane E_z radiation pattern directly measures the Array Factor without element-pattern
distortion. A 37-probe semicircular arc (theta in [-90 deg, +90 deg], 5 deg spacing) streams
time-domain voltages via non-blocking GPU probe readbacks (`sample_probes` / `history`)
and compares steady-state DFT patterns against both the closed-form far-field Balanis Array Factor
and the exact finite-distance 3D Hertzian-dipole superposition.

Run from the repository root:
    python engine/em_lab_py/examples/demo_phased_array.py
    python engine/em_lab_py/examples/demo_phased_array.py --config steered30
    python engine/em_lab_py/examples/demo_phased_array.py --config grating --mesh
    python engine/em_lab_py/examples/demo_phased_array.py --config all --headless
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
SceneMesh = tuple[ec_fdtd_3d.ContinuousScene, ec_fdtd_3d.DiscreteScene, ec_fdtd_3d.MeshReport]
from em_lab.rf_math import C0_SI

MetricRow = tuple[str, str, str, str, bool]
PlotSeries = (
    tuple[str, NDArray[np.float64] | NDArray[np.float32], NDArray[np.float64] | NDArray[np.float32]]
    | tuple[str, NDArray[np.float64] | NDArray[np.float32], NDArray[np.float64] | NDArray[np.float32], bool]
)

# Physical & grid constants (10 GHz X-band, lambda_0 = 30 mm, 20 cells/wavelength)
FREQ_HZ: float = 10.0e9
LAMBDA_M: float = C0_SI / FREQ_HZ
CELLS_PER_LAMBDA: int = 20
DX_M: float = LAMBDA_M / CELLS_PER_LAMBDA

# The scene is declared in metres around the array centre (x = y = z = 0). Every position is a
# whole number of cells, so the mesher's lambda/20 grid stays uniform.
PML_XY: int = 10
PML_Z: int = 8
ARC_RADIUS_CELLS: int = 72  # 3.6 * lambda_0
AIR_BEHIND_CELLS: int = 22  # free space behind the array (-X)
AIR_PAST_ARC_CELLS: int = 16  # free space past the probe arc (+X)
Y_MARGIN: int = 14  # free space beside the arc (+/-Y)
HALF_HEIGHT_CELLS: int = 6  # free space above and below the H-plane (+/-Z)
DIPOLE_LEN_CELLS: int = 2
NTFF_MARGIN_CELLS: int = 8  # Huygens box clearance around the elements

NUM_PROBES: int = 37  # -90 deg to +90 deg in 5 deg increments
RAMP_CYCLES: float = 2.0
TOTAL_CYCLES: float = 12.0
STEADY_CYCLES: float = 4.0
SPHERE_N_THETA: int = 49
SPHERE_N_PHI: int = 97
LIVE_NTFF_STEP_INTERVAL: int = 64


def _write_rgba_png(path: Path, rgba: NDArray[np.uint8]) -> None:
    """Minimal dependency-free RGBA8 PNG writer for headless scene captures."""
    h, w, c = rgba.shape
    assert c == 4
    raw = b"".join(b"\x00" + rgba[y].tobytes() for y in range(h))

    def chunk(tag: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(tag + payload) & 0xFFFF_FFFF
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0)
    data = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b"")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


@dataclass(frozen=True)
class PhasedArrayConfig:
    """Literature phased-array configuration and expected validation targets."""

    key: str
    title: str
    reference: str
    num_elements: int
    spacing_wavelengths: float
    weights: tuple[float, ...]
    steer_deg: float
    expected_main_deg: float
    expected_hpbw_deg: float | None = None
    expected_grating_deg: float | None = None
    expected_sll_db_max: float | None = None
    expected_fbr_db_min: float | None = None

    @property
    def spacing_cells(self) -> int:
        return int(round(self.spacing_wavelengths * CELLS_PER_LAMBDA))

    @property
    def progressive_phase_rad(self) -> float:
        """Progressive phase shift beta = -k * d * sin(theta_0) (Balanis Ch. 6.3.3)."""
        return -2.0 * math.pi * self.spacing_wavelengths * math.sin(math.radians(self.steer_deg))


CONFIGS: dict[str, PhasedArrayConfig] = {
    "broadside": PhasedArrayConfig(
        key="broadside",
        title="4-Element Broadside ULA (d = lambda/2, beta = 0 deg)",
        reference="Balanis 4e Ch. 6.3.1 (Uniform Broadside Array)",
        num_elements=4,
        spacing_wavelengths=0.5,
        weights=(1.0, 1.0, 1.0, 1.0),
        steer_deg=0.0,
        expected_main_deg=0.0,
        expected_hpbw_deg=26.3,
    ),
    "steered30": PhasedArrayConfig(
        key="steered30",
        title="4-Element Steered ULA (d = lambda/2, theta_0 = +30 deg)",
        reference="Balanis 4e Ch. 6.3.3 (Phased Scanning Array)",
        num_elements=4,
        spacing_wavelengths=0.5,
        weights=(1.0, 1.0, 1.0, 1.0),
        steer_deg=30.0,
        expected_main_deg=30.0,
        expected_hpbw_deg=30.6,
    ),
    "endfire": PhasedArrayConfig(
        key="endfire",
        title="4-Element Ordinary End-Fire ULA (d = lambda/4, theta_0 = +90 deg)",
        reference="Balanis 4e Ch. 6.3.2 (Unidirectional End-Fire Array)",
        num_elements=4,
        spacing_wavelengths=0.25,
        weights=(1.0, 1.0, 1.0, 1.0),
        steer_deg=90.0,
        expected_main_deg=90.0,
        expected_fbr_db_min=15.0,
    ),
    "binomial": PhasedArrayConfig(
        key="binomial",
        title="4-Element Binomial Broadside Array (d = lambda/2, w = [1,3,3,1])",
        reference="Balanis 4e Ch. 6.8.2 (Binomial Zero-Sidelobe Array)",
        num_elements=4,
        spacing_wavelengths=0.5,
        weights=(1.0, 3.0, 3.0, 1.0),
        steer_deg=0.0,
        expected_main_deg=0.0,
        expected_hpbw_deg=34.9,
        expected_sll_db_max=-16.0,
    ),
    "grating": PhasedArrayConfig(
        key="grating",
        title="3-Element Sparse Array with Grating Lobe (d = lambda, theta_0 = +20 deg)",
        reference="Balanis 4e Ch. 6.3.3 / Mailloux Ch. 1.3 (Grating Lobe Condition)",
        num_elements=3,
        spacing_wavelengths=1.0,
        weights=(1.0, 1.0, 1.0),
        steer_deg=20.0,
        expected_main_deg=20.0,
        expected_grating_deg=math.degrees(math.asin(math.sin(math.radians(20.0)) - 1.0)),
    ),
}


@dataclass
class ArrayGeometry:
    """Grid cells of the array elements and the H-plane probe arc, and the arc's true angles and
    radii."""

    element_xy: list[tuple[int, int]]
    probe_xy: list[tuple[int, int]]
    probe_angles_deg: NDArray[np.float64]
    probe_radii_m: NDArray[np.float64]


@dataclass
class ValidationResult:
    """Summary of quantitative FDTD vs analytical validation for one configuration."""

    config: PhasedArrayConfig
    angles_deg: NDArray[np.float64]
    sim_db: NDArray[np.float64]
    farfield_db: NDArray[np.float64]
    exact_db: NDArray[np.float64]
    main_deg: float
    hpbw_deg: float | None
    grating_deg: float | None
    sll_db: float | None
    fbr_db: float | None
    corr_exact: float
    corr_farfield: float
    passed: bool
    metrics: list[MetricRow]
    elapsed_s: float
    steps: int


def analytical_array_factor_db(
    cfg: PhasedArrayConfig,
    angles_deg: NDArray[np.float64],
    floor_db: float = -40.0,
) -> NDArray[np.float64]:
    """Normalized far-field Balanis Array Factor |AF(theta)| in dB."""
    theta = np.radians(angles_deg)
    k0 = 2.0 * math.pi / LAMBDA_M
    d_m = cfg.spacing_cells * DX_M
    beta = cfg.progressive_phase_rad
    n_idx = np.arange(cfg.num_elements, dtype=np.float64)
    centered = n_idx - 0.5 * (cfg.num_elements - 1)
    weights = np.asarray(cfg.weights, dtype=np.float64)

    # AF(theta) = sum_m w_m * exp(j * (k0 * y_m * sin(theta) + m * beta))
    phase = np.outer(centered * k0 * d_m, np.sin(theta)) + np.outer(centered * beta, np.ones_like(theta))
    af = np.abs(weights @ np.exp(1j * phase))
    peak = float(np.max(af))
    norm = af / max(peak, 1e-12)
    return np.asarray(np.maximum(20.0 * np.log10(np.maximum(norm, 1e-12)), floor_db), dtype=np.float64)


def exact_finite_distance_pattern_db(
    cfg: PhasedArrayConfig,
    geom: ArrayGeometry,
    floor_db: float = -40.0,
) -> NDArray[np.float64]:
    """Exact 3D Hertzian-dipole H-plane superposition at the discrete probe coordinates."""
    k0 = 2.0 * math.pi / LAMBDA_M
    beta = cfg.progressive_phase_rad
    weights = np.asarray(cfg.weights, dtype=np.float64)
    n_idx = np.arange(cfg.num_elements, dtype=np.float64)
    centered = n_idx - 0.5 * (cfg.num_elements - 1)

    ex = np.array([xy[0] for xy in geom.element_xy], dtype=np.float64) * DX_M
    ey = np.array([xy[1] for xy in geom.element_xy], dtype=np.float64) * DX_M
    px = np.array([xy[0] for xy in geom.probe_xy], dtype=np.float64) * DX_M
    py = np.array([xy[1] for xy in geom.probe_xy], dtype=np.float64) * DX_M

    # Pairwise distance matrix (num_elements, num_probes)
    dx_mat = px[None, :] - ex[:, None]
    dy_mat = py[None, :] - ey[:, None]
    r = np.hypot(dx_mat, dy_mat)

    # Exact H-plane electric field of a z-directed Hertzian dipole:
    # E_z(r) ~ (1/r + 1/(j*k*r^2) - 1/(k^2*r^3)) * exp(-j*k*r)
    kr = k0 * r
    green = (1.0 / r + 1.0 / (1j * k0 * r**2) - 1.0 / (k0**2 * r**3)) * np.exp(-1j * kr)
    exc = weights * np.exp(1j * centered * beta)
    field = np.abs(exc @ green)
    # Compensate tiny discrete-grid radius quantization so comparison matches probe normalization
    field_comp = field * geom.probe_radii_m
    peak = float(np.max(field_comp))
    norm = field_comp / max(peak, 1e-12)
    return np.maximum(20.0 * np.log10(np.maximum(norm, 1e-12)), floor_db)


def build_phased_array_setup(
    cfg: PhasedArrayConfig,
    ctx: gpu.GpuContext,
) -> tuple[
    ec_fdtd_3d.Simulation,
    list[ec_fdtd_3d.SourceHandle],
    list[ec_fdtd_3d.ProbeHandle],
    ec_fdtd_3d.NtffProbeHandle,
    NDArray[np.float32],
    ArrayGeometry,
    int,
    SceneMesh,
]:
    """Declare the free-space phased array in metres, mesh it, bake it, and build the per-element
    waveforms. Returns the simulation, sources, arc probes, NTFF probe, waveforms, geometry, the
    `z` cell index of the H-plane, and the scene with its mesh (for the window's geometry layers
    and inspector)."""
    dx = DX_M
    scene = ec_fdtd_3d.ContinuousScene()
    # The free-space volume itself: it sets the domain the PML wraps.
    y_half = (ARC_RADIUS_CELLS + Y_MARGIN) * dx
    scene.add(
        ec_fdtd_3d.Material.air(),
        ec_fdtd_3d.Shape.cuboid(
            (-AIR_BEHIND_CELLS * dx, -y_half, -HALF_HEIGHT_CELLS * dx),
            ((ARC_RADIUS_CELLS + AIR_PAST_ARC_CELLS) * dx, y_half, HALF_HEIGHT_CELLS * dx),
        ),
    )

    # z-directed short dipoles along Y, centred on the H-plane
    d_cells = cfg.spacing_cells
    total_span = (cfg.num_elements - 1) * d_cells
    half_dipole = 0.5 * DIPOLE_LEN_CELLS * dx
    element_y = [(m * d_cells - total_span // 2) * dx for m in range(cfg.num_elements)]
    source_ids = [
        scene.add_source(((0.0, ym, -half_dipole), (0.0, ym, half_dipole)), "z")
        for ym in element_y
    ]
    for m, sid in enumerate(source_ids):
        scene.label(sid, f"elem_{m}")

    # Semicircular H-plane probe arc in +X half-space from -90 deg to +90 deg: Vz across the cell
    # above the H-plane, at the cell nearest each nominal angle.
    nominal_angles = np.linspace(-90.0, 90.0, NUM_PROBES, dtype=np.float64)
    probe_ids: list[ec_fdtd_3d.SceneId] = []
    probe_points: list[tuple[float, float]] = []
    for ang_deg in nominal_angles:
        rad = math.radians(float(ang_deg))
        px = round(ARC_RADIUS_CELLS * math.cos(rad)) * dx
        py = round(ARC_RADIUS_CELLS * math.sin(rad)) * dx
        probe_points.append((px, py))
        pid = scene.add_probe(((px, py, 0.0), (px, py, dx)), "voltage", "z")
        scene.label(pid, f"arc_{int(round(ang_deg)):+03d}deg")
        probe_ids.append(pid)

    # Closed NTFF Huygens surface tightly enclosing all array elements
    margin = NTFF_MARGIN_CELLS * dx
    far_field = scene.add_far_field(
        (
            (-margin, element_y[0] - margin, -(HALF_HEIGHT_CELLS - 2) * dx),
            (margin, element_y[-1] + margin, (HALF_HEIGHT_CELLS - 2) * dx),
        ),
        [FREQ_HZ],
    )
    scene.label(far_field, "phased_array_ntff")

    mesher = (
        ec_fdtd_3d.Mesher(FREQ_HZ)
        .cells_per_wavelength(CELLS_PER_LAMBDA)
        .pml_axis("x", PML_XY)
        .pml_axis("y", PML_XY)
        .pml_axis("z", PML_Z)
    )
    discrete, report = mesher.mesh(scene)
    sim = discrete.bake_simulation(context=ctx)
    sources = [sim.source(sid) for sid in source_ids]
    probes = [sim.probe(pid).handle for pid in probe_ids]
    ntff_probe = sim.far_field(far_field)
    grid = report.grid
    z_mid = grid.nearest_line("z", 0.0)[0]

    def cell_xy(x: float, y: float) -> tuple[int, int]:
        return (grid.nearest_line("x", x)[0], grid.nearest_line("y", y)[0])

    # Generate smoothly ramped CW sinusoidal waveforms of shape (num_elements, num_steps)
    dt = float(sim.dt)
    steps_per_cycle = (1.0 / FREQ_HZ) / dt
    num_steps = int(math.ceil(TOTAL_CYCLES * steps_per_cycle))
    t = np.arange(num_steps, dtype=np.float64) * dt
    t_ramp = RAMP_CYCLES / FREQ_HZ
    ramp = 0.5 * (1.0 - np.cos(math.pi * np.minimum(t / t_ramp, 1.0)))

    omega = 2.0 * math.pi * FREQ_HZ
    beta = cfg.progressive_phase_rad
    w_norm = np.asarray(cfg.weights, dtype=np.float64)
    w_norm = w_norm / float(np.max(w_norm))

    waveforms = np.zeros((cfg.num_elements, num_steps), dtype=np.float32)
    for m in range(cfg.num_elements):
        phase_m = (m - 0.5 * (cfg.num_elements - 1)) * beta
        waveforms[m, :] = (w_norm[m] * ramp * np.sin(omega * t + phase_m)).astype(np.float32)

    geom = ArrayGeometry(
        element_xy=[cell_xy(0.0, ym) for ym in element_y],
        probe_xy=[cell_xy(px, py) for px, py in probe_points],
        probe_angles_deg=np.asarray(
            [math.degrees(math.atan2(py, px)) for px, py in probe_points], dtype=np.float64
        ),
        probe_radii_m=np.asarray([math.hypot(px, py) for px, py in probe_points], dtype=np.float64),
    )
    return sim, sources, probes, ntff_probe, waveforms, geom, z_mid, (scene, discrete, report)


def extract_probe_pattern_db(
    samples: NDArray[np.float32],
    dt: float,
    geom: ArrayGeometry,
    floor_db: float = -40.0,
) -> NDArray[np.float64] | None:
    """Extract steady-state single-frequency DFT radiation pattern |E_z(theta)| in dB."""
    n_samples = samples.shape[0]
    steps_per_cycle = (1.0 / FREQ_HZ) / dt
    win_len = int(round(STEADY_CYCLES * steps_per_cycle))
    if n_samples < max(16, int(round(1.5 * steps_per_cycle))):
        return None

    use_len = min(n_samples, win_len)
    seg = samples[n_samples - use_len :, :].astype(np.float64)
    t = np.arange(use_len, dtype=np.float64) * dt
    # Hann-windowed single-frequency DFT at f_0 suppresses spectral leakage for arbitrary window lengths
    window = np.hanning(use_len)
    carrier = np.exp(-1j * 2.0 * math.pi * FREQ_HZ * t) * window
    phasors = carrier @ seg
    mag = np.abs(phasors) * geom.probe_radii_m
    peak = float(np.max(mag))
    if peak <= 1e-12:
        return None
    norm = mag / peak
    return np.maximum(20.0 * np.log10(np.maximum(norm, 1e-12)), floor_db)


def _measure_hpbw(angles_deg: NDArray[np.float64], pattern_db: NDArray[np.float64], peak_idx: int) -> float | None:
    """Linearly interpolate the -3 dB half-power beamwidth around `peak_idx`."""
    target = -3.0
    left_deg: float | None = None
    for i in range(peak_idx, 0, -1):
        if pattern_db[i] >= target and pattern_db[i - 1] < target:
            frac = (target - pattern_db[i - 1]) / (pattern_db[i] - pattern_db[i - 1])
            left_deg = float(angles_deg[i - 1] + frac * (angles_deg[i] - angles_deg[i - 1]))
            break

    right_deg: float | None = None
    for i in range(peak_idx, len(angles_deg) - 1):
        if pattern_db[i] >= target and pattern_db[i + 1] < target:
            frac = (target - pattern_db[i]) / (pattern_db[i + 1] - pattern_db[i])
            right_deg = float(angles_deg[i] + frac * (angles_deg[i + 1] - angles_deg[i]))
            break

    if left_deg is None or right_deg is None:
        return None
    return right_deg - left_deg


def _quadratic_peak_angle(angles_deg: NDArray[np.float64], pattern_db: NDArray[np.float64], idx: int) -> float:
    """Parabolic interpolation around an interior peak for sub-grid angle accuracy."""
    if idx <= 0 or idx >= len(angles_deg) - 1:
        return float(angles_deg[idx])
    y0, y1, y2 = float(pattern_db[idx - 1]), float(pattern_db[idx]), float(pattern_db[idx + 1])
    denom = y0 - 2.0 * y1 + y2
    if abs(denom) < 1e-12:
        return float(angles_deg[idx])
    delta = 0.5 * (y0 - y2) / denom
    delta = max(-0.5, min(0.5, delta))
    step = 0.5 * (float(angles_deg[idx + 1]) - float(angles_deg[idx - 1]))
    return float(angles_deg[idx]) + delta * step


def evaluate_validation(
    cfg: PhasedArrayConfig,
    geom: ArrayGeometry,
    sim_db: NDArray[np.float64],
    elapsed_s: float,
    steps: int,
) -> ValidationResult:
    """Compute quantitative metrics comparing FDTD radiation pattern against analytical theory."""
    angles = geom.probe_angles_deg
    ff_db = analytical_array_factor_db(cfg, angles)
    ex_db = exact_finite_distance_pattern_db(cfg, geom)

    # Linear normalized patterns for correlation
    sim_lin = 10.0 ** (sim_db / 20.0)
    ff_lin = 10.0 ** (ff_db / 20.0)
    ex_lin = 10.0 ** (ex_db / 20.0)
    corr_exact = float(np.corrcoef(sim_lin, ex_lin)[0, 1])
    corr_farfield = float(np.corrcoef(sim_lin, ff_lin)[0, 1])

    # Main beam peak (for grating-lobe config, restrict main peak search to theta >= 0)
    if cfg.expected_grating_deg is not None:
        pos_mask = angles >= 0.0
        pos_indices = np.flatnonzero(pos_mask)
        peak_idx = int(pos_indices[int(np.argmax(sim_db[pos_indices]))])
    else:
        peak_idx = int(np.argmax(sim_db))
    main_deg = _quadratic_peak_angle(angles, sim_db, peak_idx)

    metrics: list[MetricRow] = []
    all_ok = True

    if cfg.expected_fbr_db_min is not None:
        # Unidirectional end-fire (+90 deg) has a broad (~80 deg) flat-top main lobe at the arc boundary:
        # validate gain at +90 deg, broadside null at 0 deg, and front-to-back ratio (+90 vs -90 deg).
        endfire_gain_db = float(sim_db[-1])
        endfire_ok = endfire_gain_db >= -0.5
        idx_0 = int(np.argmin(np.abs(angles - 0.0)))
        broadside_null_db = float(sim_db[idx_0])
        null_ok = broadside_null_db <= -15.0
        metrics.append(
            (
                "End-Fire Gain (+90 deg)",
                f"{endfire_gain_db:+.2f} dB",
                ">= -0.50 dB of peak",
                f"peak @ {main_deg:+.1f} deg",
                endfire_ok,
            )
        )
        metrics.append(
            (
                "Broadside Null (0 deg)",
                f"{broadside_null_db:.1f} dB",
                "<= -15.0 dB",
                "exact analytical null",
                null_ok,
            )
        )
        all_ok = all_ok and endfire_ok and null_ok
    else:
        main_err = abs(main_deg - cfg.expected_main_deg)
        main_ok = main_err <= 3.5
        metrics.append(
            (
                "Main Beam Angle",
                f"{main_deg:+.1f} deg",
                f"{cfg.expected_main_deg:+.1f} deg (+/-3.5 deg)",
                f"err {main_err:.1f} deg",
                main_ok,
            )
        )
        all_ok = all_ok and main_ok

    metrics.append(
        (
            "Pattern Corr (Exact 3D)",
            f"{corr_exact:.4f}",
            ">= 0.9800",
            f"far-field r={corr_farfield:.4f}",
            corr_exact >= 0.98,
        )
    )
    all_ok = all_ok and (corr_exact >= 0.98)

    hpbw_deg: float | None = None
    if cfg.expected_hpbw_deg is not None:
        hpbw_deg = _measure_hpbw(angles, sim_db, peak_idx)
        hpbw_ok = hpbw_deg is not None and abs(hpbw_deg - cfg.expected_hpbw_deg) <= 5.0
        metrics.append(
            (
                "Half-Power Beamwidth",
                f"{hpbw_deg:.1f} deg" if hpbw_deg is not None else "N/A",
                f"{cfg.expected_hpbw_deg:.1f} deg (+/-5.0 deg)",
                "Balanis -3 dB width",
                hpbw_ok,
            )
        )
        all_ok = all_ok and hpbw_ok

    sll_db: float | None = None
    if cfg.expected_sll_db_max is not None:
        # Check outer region (|theta| >= 45 deg) for sidelobe suppression in binomial array
        outer_mask = np.abs(angles - cfg.expected_main_deg) >= 45.0
        sll_db = float(np.max(sim_db[outer_mask]))
        sll_ok = sll_db <= cfg.expected_sll_db_max
        metrics.append(
            (
                "Outer Level (|theta|>=45 deg)",
                f"{sll_db:.1f} dB",
                f"<= {cfg.expected_sll_db_max:.1f} dB",
                "Zero-sidelobe taper",
                sll_ok,
            )
        )
        all_ok = all_ok and sll_ok

    fbr_db: float | None = None
    if cfg.expected_fbr_db_min is not None:
        # Front (+90 deg) to Back (-90 deg) ratio for unidirectional end-fire
        fbr_db = float(sim_db[-1] - sim_db[0])
        fbr_ok = fbr_db >= cfg.expected_fbr_db_min
        metrics.append(
            (
                "Front-to-Back Ratio",
                f"{fbr_db:.1f} dB",
                f">= {cfg.expected_fbr_db_min:.1f} dB",
                "d=lambda/4 unidirectional",
                fbr_ok,
            )
        )
        all_ok = all_ok and fbr_ok

    grating_deg: float | None = None
    if cfg.expected_grating_deg is not None:
        neg_mask = angles < -10.0
        neg_indices = np.flatnonzero(neg_mask)
        g_idx = int(neg_indices[int(np.argmax(sim_db[neg_indices]))])
        grating_deg = _quadratic_peak_angle(angles, sim_db, g_idx)
        g_err = abs(grating_deg - cfg.expected_grating_deg)
        g_level = float(sim_db[g_idx])
        g_ok = g_err <= 4.0 and g_level >= -3.0
        metrics.append(
            (
                "Grating Lobe Angle",
                f"{grating_deg:+.1f} deg ({g_level:.1f} dB)",
                f"{cfg.expected_grating_deg:+.1f} deg (+/-4.0 deg)",
                f"err {g_err:.1f} deg",
                g_ok,
            )
        )
        all_ok = all_ok and g_ok

    return ValidationResult(
        config=cfg,
        angles_deg=angles,
        sim_db=sim_db,
        farfield_db=ff_db,
        exact_db=ex_db,
        main_deg=main_deg,
        hpbw_deg=hpbw_deg,
        grating_deg=grating_deg,
        sll_db=sll_db,
        fbr_db=fbr_db,
        corr_exact=corr_exact,
        corr_farfield=corr_farfield,
        passed=all_ok,
        metrics=metrics,
        elapsed_s=elapsed_s,
        steps=steps,
    )


def push_live_report(
    win: ui.Window,
    cfg: PhasedArrayConfig,
    sim: ec_fdtd_3d.Simulation,
    geom: ArrayGeometry,
    samples: NDArray[np.float32],
    final_result: ValidationResult | None = None,
) -> None:
    """Update the window's Metrics and Plots tabs with the live radiation pattern & probe waveforms."""
    if samples.shape[0] < 2:
        return

    angles = geom.probe_angles_deg
    ff_db = analytical_array_factor_db(cfg, angles)
    ex_db = exact_finite_distance_pattern_db(cfg, geom)
    sim_db = extract_probe_pattern_db(samples, float(sim.dt), geom)

    pattern_series: list[PlotSeries] = [
        ("Balanis Far-Field AF", angles, ff_db, True),
        ("Exact 3D Finite-R Ref", angles, ex_db, True),
    ]
    if sim_db is not None:
        pattern_series.insert(0, ("FDTD Simulated", angles, sim_db))

    t_ns = np.arange(samples.shape[0], dtype=np.float32) * float(sim.dt) * 1e9
    idx_neg30 = int(np.argmin(np.abs(angles - (-30.0))))
    idx_0 = int(np.argmin(np.abs(angles - 0.0)))
    idx_target = int(np.argmin(np.abs(angles - cfg.expected_main_deg)))
    wave_series: list[PlotSeries] = [
        (f"Target ({angles[idx_target]:+.0f} deg)", t_ns, samples[:, idx_target]),
        ("Broadside (0 deg)", t_ns, samples[:, idx_0]),
        ("-30 deg", t_ns, samples[:, idx_neg30]),
    ]

    info = [
        ("Reference", cfg.reference),
        ("Frequency", f"{FREQ_HZ * 1e-9:.1f} GHz (lambda = {LAMBDA_M * 1e3:.1f} mm)"),
        ("Array", f"N={cfg.num_elements}, d={cfg.spacing_wavelengths:.2f}*lambda, beta={math.degrees(cfg.progressive_phase_rad):+.1f} deg"),
        ("Probe Arc", f"{NUM_PROBES} probes @ R = {ARC_RADIUS_CELLS / CELLS_PER_LAMBDA:.1f}*lambda"),
    ]

    if final_result is not None:
        status_str = "PASS" if final_result.passed else "FAIL"
        summary = f"[{status_str}] {cfg.title} ({samples.shape[0]} steps, r={final_result.corr_exact:.4f})"
        metrics = final_result.metrics
    else:
        summary = f"Streaming {samples.shape[0]} samples across {samples.shape[1]} H-plane probes..."
        metrics = None

    win.set_report(
        summary=summary,
        info=info,
        metrics=metrics,
        plots=[
            ("Normalized H-Plane Radiation Pattern", "Azimuth Angle (deg)", "Gain (dB)", pattern_series),
            ("Streamed Probe Waveforms Vz(t)", "Time (ns)", "Voltage (V)", wave_series),
        ],
    )


def push_live_ntff(
    win: ui.Window,
    cfg: PhasedArrayConfig,
    sphere_res: ec_fdtd_3d.FarFieldResult,
    origin: tuple[float, float, float],
) -> None:
    """Push 3D radiation lobe and 360-degree H-plane polar directivity plot into `Window`."""
    win.set_radiation_pattern(
        sphere_res,
        n_theta=SPHERE_N_THETA,
        n_phi=SPHERE_N_PHI,
        freq_idx=0,
        title=f"{cfg.title} — 3D Lobe @ {FREQ_HZ * 1e-9:.1f} GHz",
        origin=origin,
    )
    eq_row = (SPHERE_N_THETA - 1) // 2
    row_start = eq_row * SPHERE_N_PHI
    h_plane_dbi = sphere_res.directivity_dbi[0, row_start : row_start + SPHERE_N_PHI]
    phi_deg = np.linspace(0.0, 360.0, SPHERE_N_PHI, dtype=np.float64)
    win.set_polar_plots(
        [
            (
                f"H-Plane (XY) Polar Directivity @ {FREQ_HZ * 1e-9:.1f} GHz (dBi)",
                [("H-plane (theta=90 deg, NTFF)", phi_deg, h_plane_dbi, False)],
            )
        ],
        floor_db=-30.0,
    )


async def run_single_config(
    cfg: PhasedArrayConfig,
    ctx: gpu.GpuContext,
    win: ui.Window | None,
    headless: bool,
    save_scene_png: Path | None = None,
    show_mesh: bool = False,
) -> tuple[ValidationResult, ui.Window | None]:
    """Run one phased-array configuration with non-blocking async probe streaming & live 3D lobe."""
    sim, sources, probes, ntff_probe, waveforms, geom, z_mid, scene_mesh = build_phased_array_setup(
        cfg, ctx
    )
    step_probes: list[ec_fdtd_3d.ProbeHandle | ec_fdtd_3d.NtffProbeHandle] = [*probes, ntff_probe]
    total_steps = waveforms.shape[1]

    if win is None and not headless:
        win = ui.Window(
            sim,
            title=f"EC-FDTD Phased Array — {cfg.title}",
            suggested_z_slice=z_mid,
            geometry=scene_mesh,
        )
        # The elements, arc probes and Huygens box in the inspector; the Yee grid on request.
        win.set_layers(mesh=show_mesh)
        win.set_inspector(visible=True)
        win.set_overlays(
            probes=True,
            sources=True,
            pec_sheets=False,
            lumped_elements=False,
            pml_bounds=True,
            labels=False,
        )
    elif win is not None and win.is_open:
        # Swapping the simulation drops the previous configuration's geometry; attach this one's.
        win.set_simulation(
            sim,
            title=f"EC-FDTD Phased Array — {cfg.title}",
            suggested_z_slice=z_mid,
            geometry=scene_mesh,
        )
        win.set_radiation_pattern(None, n_theta=SPHERE_N_THETA, n_phi=SPHERE_N_PHI)

    t0 = time.perf_counter()
    chunk = 8
    last_ntff_step = 0
    pending_ntff: ec_fdtd_3d.FarFieldTicket | None = None

    with profiler.session(cfg.title):
        for start in range(0, total_steps, chunk):
            end = min(start + chunk, total_steps)
            for step in range(start, end):
                sim.update_sources([(sources[m], float(waveforms[m, step])) for m in range(len(sources))])
                sim.step()
                sim.sample_probes(step_probes)

            if win is not None and win.is_open:
                if pending_ntff is not None:
                    ready = pending_ntff.try_take()
                    if ready is not None:
                        push_live_ntff(win, cfg, ready, ntff_probe.center_cells)
                        pending_ntff = None
                if (
                    pending_ntff is None
                    and sim.current_step >= LIVE_NTFF_STEP_INTERVAL
                    and sim.current_step >= last_ntff_step + LIVE_NTFF_STEP_INTERVAL
                ):
                    pending_ntff = sim.eval_ntff_sphere(
                        ntff_probe, n_theta=SPHERE_N_THETA, n_phi=SPHERE_N_PHI, freq_indices=[0]
                    )
                    last_ntff_step = sim.current_step

            sim.flush()
            if win is not None and win.is_open:
                # Non-blocking snapshot from probes' accumulated circular-buffer histories
                histories = [p.history()[1] for p in probes]
                min_len = min(len(h) for h in histories)
                if min_len >= 2:
                    live_samples = np.column_stack([h[:min_len] for h in histories])
                    push_live_report(win, cfg, sim, geom, live_samples)
                if not win.poll(sim, timeout_ms=0.0, redraw=True):
                    break
            await asyncio.sleep(0.0)

        sim.flush_probes(probes)
        sphere_ticket = sim.eval_ntff_sphere(
            ntff_probe, n_theta=SPHERE_N_THETA, n_phi=SPHERE_N_PHI, freq_indices=[0]
        )
        sim.flush()
        final_samples = np.column_stack([p.wait_history()[1] for p in probes])
        final_sphere = await sphere_ticket
    elapsed = time.perf_counter() - t0

    if save_scene_png is not None:
        render_target = ui.RenderTarget(ctx, width=960, height=720)
        cam = ui.Camera3D.fit_to_grid(sim.size)
        vol = ui.VolumeRenderer(camera=cam, quantity="voltage", axis="z", scale_db=14.0)
        slc = ui.SliceRenderer(
            camera=cam,
            slice_axis="z",
            slice_index=z_mid,
            scale_db=14.0,
            opacity=0.65,
            xray_transparency=True,
        )
        lobe = ui.LobeRenderer(camera=cam, opacity=0.65)
        lobe.set_pattern(
            final_sphere,
            n_theta=SPHERE_N_THETA,
            n_phi=SPHERE_N_PHI,
            freq_idx=0,
            title=f"{cfg.title} — 3D Lobe @ {FREQ_HZ * 1e-9:.1f} GHz",
            origin=ntff_probe.center_cells,
        )
        overlay = ui.OverlayRenderer(camera=cam, labels=False)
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
        print(f"Saved headless 4-layer phased-array render -> {save_scene_png}")

    sim_db = extract_probe_pattern_db(final_samples, float(sim.dt), geom)
    if sim_db is None:
        raise RuntimeError(f"Insufficient probe samples ({final_samples.shape}) to extract pattern for {cfg.key}")

    result = evaluate_validation(cfg, geom, sim_db, elapsed_s=elapsed, steps=sim.current_step)
    if win is not None and win.is_open:
        push_live_ntff(win, cfg, final_sphere, ntff_probe.center_cells)
        push_live_report(win, cfg, sim, geom, final_samples, final_result=result)
        win.focus_tab("overview")
        win.poll(sim, timeout_ms=0.0, redraw=True)
    return result, win


def print_result(res: ValidationResult) -> None:
    """Print a concise console summary of one phased-array validation run."""
    badge = "PASS" if res.passed else "FAIL"
    print(f"\n[{badge}] {res.config.title}")
    print(f"  Ref   : {res.config.reference}")
    print(f"  Run   : {res.steps} steps in {res.elapsed_s:.2f}s | r_exact={res.corr_exact:.4f}, r_farfield={res.corr_farfield:.4f}")
    for name, measured, target, note, status in res.metrics:
        mark = "OK" if status else "FAIL"
        print(f"  - {name:28s}: {measured:22s} | target {target:24s} ({note}) [{mark}]")


async def run_phased_array_demo(
    config_name: str,
    headless: bool,
    no_wait: bool,
    save_scene_png: Path | None = None,
    show_mesh: bool = False,
) -> list[ValidationResult]:
    """Run one or all phased-array configurations and optionally keep the visualiser open."""
    ctx = gpu.GpuContext()
    selected = list(CONFIGS.values()) if config_name == "all" else [CONFIGS[config_name]]
    win: ui.Window | None = None
    results: list[ValidationResult] = []

    for idx, cfg in enumerate(selected):
        out_png = save_scene_png if (save_scene_png is not None and idx == len(selected) - 1) else None
        res, win = await run_single_config(
            cfg=cfg,
            ctx=ctx,
            win=win,
            headless=headless,
            save_scene_png=out_png,
            show_mesh=show_mesh,
        )
        results.append(res)
        print_result(res)
        if not headless and win is not None and not win.is_open:
            break

    n_pass = sum(1 for r in results if r.passed)
    print(f"\nSummary: {n_pass}/{len(results)} phased-array configurations passed validation.")

    if win is not None and win.is_open:
        if no_wait:
            win.close()
        else:
            print("Window remains interactive (inspect 2D/3D beam & probe arc) — close window to exit.")
            await ui.pump_window_until_closed(win, fps=60.0)

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Phased-array antenna validation demo for em_lab")
    parser.add_argument(
        "--config",
        choices=[*CONFIGS.keys(), "all"],
        default="all",
        help="Phased-array configuration to run (default: all)",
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

    results = asyncio.run(
        run_phased_array_demo(
            config_name=args.config,
            headless=args.headless,
            no_wait=args.no_wait,
            save_scene_png=args.save_scene_png,
            show_mesh=args.mesh,
        )
    )
    if not all(r.passed for r in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
