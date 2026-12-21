"""Canonical 2D-vector PCB board IR, JSON manifest I/O, and fast CPU 2D/2.5D trace profiling."""

from ._native.pcb_import import (
    CrossSectionConfig,
    PcbBoard,
    SliceResult,
    TraceProfileResults,
    ViaJumpResult,
    analyze_differential_pair,
    analyze_trace,
    slice_differential,
    slice_single,
)

__all__ = [
    "CrossSectionConfig",
    "PcbBoard",
    "SliceResult",
    "TraceProfileResults",
    "ViaJumpResult",
    "analyze_differential_pair",
    "analyze_trace",
    "slice_differential",
    "slice_single",
]
