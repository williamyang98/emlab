"""Analytical RF formulas, pulses, port spectra and S-parameter extraction. Needs no GPU."""

from .formulas import (
    C0_SI,
    EPSILON_0_SI,
    ETA_0_SI,
    MU_0_SI,
    MicrostripAnalytics,
    cascaded_line_sparams,
    microstrip_hammerstad_jensen,
    microstrip_wheeler,
    parallel_plate_impedance,
)
from .network import (
    TwoPortNetworkResult,
    compute_port_spectrum,
    extract_thru_deembedded_sparams,
    extract_two_port_network,
    recommended_gaussian_pulse,
)
from .waveforms import gaussian_pulse, modulated_gaussian, sine_wave

__all__ = [
    "C0_SI",
    "EPSILON_0_SI",
    "ETA_0_SI",
    "MU_0_SI",
    "MicrostripAnalytics",
    "TwoPortNetworkResult",
    "cascaded_line_sparams",
    "compute_port_spectrum",
    "extract_thru_deembedded_sparams",
    "extract_two_port_network",
    "gaussian_pulse",
    "microstrip_hammerstad_jensen",
    "microstrip_wheeler",
    "modulated_gaussian",
    "parallel_plate_impedance",
    "recommended_gaussian_pulse",
    "sine_wave",
]
