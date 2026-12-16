"""Frequency-domain RF impedance, effective permittivity, and 2-port S-parameter extraction."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .formulas import C0_SI


@dataclass(frozen=True)
class TwoPortNetworkResult:
    """Extracted frequency-domain transmission-line parameters and 2-port S-parameters."""

    freqs_hz: NDArray[np.float64]
    z0_port1: NDArray[np.complex128]
    z0_port2: NDArray[np.complex128]
    eps_eff: NDArray[np.float64]
    s11: NDArray[np.complex128]
    s21: NDArray[np.complex128]
    v1_f: NDArray[np.complex128]
    i1_f: NDArray[np.complex128]
    v2_f: NDArray[np.complex128]
    i2_f: NDArray[np.complex128]
    z_ref_ohms: float


def recommended_gaussian_pulse(
    dt: float,
    f_max_hz: float,
    num_steps: int,
    amplitude: float = 1.0,
    attenuation_db_at_fmax: float = 20.0,
    delay_sigmas: float = 5.0,
) -> NDArray[np.float32]:
    """Generate a smooth DC-coupled Gaussian pulse whose spectrum drops by ``attenuation_db`` at ``f_max_hz``.

    Starts at ``< 1e-5 * amplitude`` at ``t = 0`` (when ``delay_sigmas >= 5``) to avoid startup
    transients on the FDTD grid.
    """
    if dt <= 0.0 or f_max_hz <= 0.0:
        raise ValueError("dt and f_max_hz must be positive")
    # |FFT(exp(-0.5 * (t/sigma)^2))| = exp(-0.5 * (2*pi*f*sigma)^2)
    # 20 * log10(exp(-0.5 * (2*pi*f_max*sigma)^2)) = -attenuation_db
    ln_factor = (attenuation_db_at_fmax / 20.0) * math.log(10.0)
    sigma_t = math.sqrt(2.0 * ln_factor) / (2.0 * math.pi * f_max_hz)
    t0 = delay_sigmas * sigma_t

    t = np.arange(num_steps, dtype=np.float64) * dt
    pulse = amplitude * np.exp(-0.5 * ((t - t0) / sigma_t) ** 2)
    return np.asarray(pulse, dtype=np.float32)


def compute_port_spectrum(
    v_t: NDArray[np.float64],
    i_t: NDArray[np.float64],
    dt: float,
    record_stride: int = 1,
    nfft: int | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.complex128], NDArray[np.complex128]]:
    """Compute single-sided FFT spectra ``(freqs_hz, V(f), I_aligned(f))`` with Yee half-step alignment.

    In ``ec_fdtd_3d``, at the end of step ``n``, ``V`` is evaluated at ``t = n * dt`` while ``I``
    is evaluated at ``t = (n + 1/2) * dt``. Multiplying ``I(f)`` by ``exp(-j * pi * f * dt)``
    aligns ``I`` to the exact same time instant as ``V`` with zero amplitude distortion.
    """
    if len(v_t) != len(i_t) or len(v_t) == 0:
        raise ValueError("v_t and i_t must be non-empty arrays of identical length")
    if record_stride < 1:
        raise ValueError("record_stride must be >= 1")

    sample_dt = dt * record_stride
    fft_len = len(v_t) if nfft is None else max(nfft, len(v_t))
    freqs = np.fft.rfftfreq(fft_len, d=sample_dt)
    v_f = np.fft.rfft(v_t, n=fft_len)
    i_f_raw = np.fft.rfft(i_t, n=fft_len)

    # Shift I(t + dt/2) back by dt/2 to t: F{x(t - dt/2)} = X(f) * exp(-j * 2*pi*f * dt/2)
    phase_align = np.exp(-1j * math.pi * freqs * dt)
    i_f = i_f_raw * phase_align
    return freqs, v_f, i_f


def extract_two_port_network(
    v1_t: NDArray[np.float64],
    i1_t: NDArray[np.float64],
    v2_t: NDArray[np.float64],
    i2_t: NDArray[np.float64],
    dt: float,
    port_separation_m: float,
    z_ref_ohms: float | None = None,
    record_stride: int = 1,
    nfft: int | None = None,
) -> TwoPortNetworkResult:
    """Compute ``Z0(f)``, ``eps_eff(f)``, ``S11(f)``, and ``S21(f)`` from two port ``(V, I)`` traces.

    Conventions
    -----------
    - Both ``i1_t`` and ``i2_t`` are positive in the ``+x`` direction (flowing INTO Port 1 and
      OUT OF Port 2).
    - Power waves at Port 1 and Port 2 for real reference impedance ``Z_ref``:
      ``a1 = (V1 + Z_ref * I1) / (2 * sqrt(Z_ref))``, ``b1 = (V1 - Z_ref * I1) / (2 * sqrt(Z_ref))``
      ``b2 = (V2 + Z_ref * I2) / (2 * sqrt(Z_ref))`` (outgoing wave leaving Port 2 in ``+x``).
    - When Port 2 terminates in a matched CPML absorber (``a2 ≈ 0``):
      ``S11 = b1 / a1`` and ``S21 = b2 / a1``.
    - If ``z_ref_ohms`` is ``None``, it defaults to the median ``Re(V1/I1)`` across the energetic
      passband (useful for evaluating return loss / transmission of a uniform matched line).
    """
    freqs, v1_f, i1_f = compute_port_spectrum(v1_t, i1_t, dt, record_stride=record_stride, nfft=nfft)
    _, v2_f, i2_f = compute_port_spectrum(v2_t, i2_t, dt, record_stride=record_stride, nfft=nfft)

    eps_guard = 1e-30
    z0_1 = v1_f / np.where(np.abs(i1_f) > eps_guard, i1_f, eps_guard)
    z0_2 = v2_f / np.where(np.abs(i2_f) > eps_guard, i2_f, eps_guard)

    if z_ref_ohms is None:
        v_mag = np.abs(v1_f)
        strong = (freqs > 0.0) & (v_mag >= 0.25 * float(np.max(v_mag)))
        if np.any(strong):
            z_ref = float(np.median(np.real(z0_1[strong])))
        else:
            z_ref = 50.0
    else:
        z_ref = float(z_ref_ohms)
    if z_ref <= 0.0:
        raise ValueError(f"z_ref_ohms must be positive (got {z_ref})")

    sqrt_z = math.sqrt(z_ref)
    a1 = (v1_f + z_ref * i1_f) / (2.0 * sqrt_z)
    b1 = (v1_f - z_ref * i1_f) / (2.0 * sqrt_z)
    b2 = (v2_f + z_ref * i2_f) / (2.0 * sqrt_z)

    safe_a1 = np.where(np.abs(a1) > eps_guard, a1, eps_guard)
    s11 = b1 / safe_a1
    s21 = b2 / safe_a1

    # Effective permittivity from unwrapped transmission phase of V2 / V1.
    # Unwrap outward from the peak spectral bin and anchor the 2*pi branch via a
    # linear phase intercept over the energetic band so zero-DC (bipolar / bandpass)
    # pulses are immune to k=0 numerical phase noise.
    ratio_v = v2_f / np.where(np.abs(v1_f) > eps_guard, v1_f, eps_guard)
    raw_angle = np.angle(ratio_v)
    v_mag_all = np.abs(v1_f)
    if freqs.size > 1 and float(np.max(v_mag_all[1:])) > eps_guard:
        k_peak = 1 + int(np.argmax(v_mag_all[1:]))
        unwrapped_phase = np.empty_like(raw_angle)
        unwrapped_phase[k_peak:] = np.unwrap(raw_angle[k_peak:])
        if k_peak > 0:
            back = np.unwrap(raw_angle[k_peak::-1])[::-1]
            unwrapped_phase[: k_peak + 1] = back + (unwrapped_phase[k_peak] - back[-1])
        strong_phase = (freqs > 0.0) & (v_mag_all >= 0.25 * float(v_mag_all[k_peak]))
        if int(np.count_nonzero(strong_phase)) >= 2:
            f_s = freqs[strong_phase]
            p_s = unwrapped_phase[strong_phase]
            f_mean = float(np.mean(f_s))
            p_mean = float(np.mean(p_s))
            df = f_s - f_mean
            denom = float(np.dot(df, df))
            if denom > 0.0:
                slope = float(np.dot(df, p_s - p_mean)) / denom
                intercept = p_mean - slope * f_mean
                branch_shift = round(intercept / (2.0 * math.pi)) * (2.0 * math.pi)
                unwrapped_phase = unwrapped_phase - branch_shift
        else:
            unwrapped_phase = unwrapped_phase - round(float(unwrapped_phase[0]) / (2.0 * math.pi)) * (2.0 * math.pi)
    else:
        unwrapped_phase = np.unwrap(raw_angle)
        unwrapped_phase = unwrapped_phase - unwrapped_phase[0]
    beta = -unwrapped_phase / max(port_separation_m, 1e-18)
    safe_freq = np.where(freqs > 0.0, freqs, 1.0)
    eps_eff = np.where(
        freqs > 0.0,
        (C0_SI * beta / (2.0 * math.pi * safe_freq)) ** 2,
        0.0,
    )

    return TwoPortNetworkResult(
        freqs_hz=freqs,
        z0_port1=z0_1,
        z0_port2=z0_2,
        eps_eff=eps_eff,
        s11=s11,
        s21=s21,
        v1_f=v1_f,
        i1_f=i1_f,
        v2_f=v2_f,
        i2_f=i2_f,
        z_ref_ohms=z_ref,
    )


def extract_thru_deembedded_sparams(
    dut: TwoPortNetworkResult,
    thru: TwoPortNetworkResult,
) -> tuple[NDArray[np.complex128], NDArray[np.complex128]]:
    """Compute incident-subtraction 2-port ``(S11, S21)`` using a uniform feed thru-line reference.

    Both ``dut`` and ``thru`` must share the same excitation waveform, feed cross-section, and
    Port 1 launch-to-probe distance so ``V1_inc(f) = thru.v1_f`` cancels launch-mode transients.
    """
    if dut.freqs_hz.shape != thru.freqs_hz.shape:
        raise ValueError("dut and thru spectra must share the same frequency grid")
    eps_guard = 1e-30
    safe_v1_inc = np.where(np.abs(thru.v1_f) > eps_guard, thru.v1_f, eps_guard)
    s11 = (dut.v1_f - thru.v1_f) / safe_v1_inc
    s21 = dut.v2_f / safe_v1_inc
    return s11.astype(np.complex128), s21.astype(np.complex128)
