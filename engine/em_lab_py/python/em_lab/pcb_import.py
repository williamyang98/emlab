"""Canonical 2D-vector PCB board IR, JSON manifest I/O, and fast CPU 2D/2.5D trace profiling."""

from ._native.pcb_import import (
    BoardCrop3d,
    BoardFdtdPort,
    BoardFdtdScene,
    CrossSectionConfig,
    PathCoverage,
    PcbBoard,
    SliceResult,
    TraceProfileResults,
    ViaJumpResult,
    analyze_differential_pair,
    analyze_trace,
    build_fdtd_scene,
    slice_differential,
    slice_single,
)

__all__ = [
    "BoardCrop3d",
    "BoardFdtdPort",
    "BoardFdtdScene",
    "CrossSectionConfig",
    "PathCoverage",
    "PcbBoard",
    "SliceResult",
    "TraceProfileResults",
    "ViaJumpResult",
    "analyze_differential_pair",
    "analyze_trace",
    "build_fdtd_scene",
    "slice_differential",
    "slice_single",
]
