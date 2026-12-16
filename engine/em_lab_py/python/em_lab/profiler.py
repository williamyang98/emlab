"""Recording runs with the process-wide CPU/GPU profiler.

    with profiler.record("my run") as recording:
        with profiler.scope("my python code"):
            ...
        sim.sync()
    print(recording.profile)
    recording.profile.write_chrome_trace("trace.json")  # open in https://ui.perfetto.dev
"""

from ._native.profiler import (
    GpuUsage,
    Profile,
    ProfileScope,
    ProfileSession,
    Recording,
    ScopeStats,
    record,
    scope,
    session,
)

__all__ = [
    "GpuUsage",
    "Profile",
    "ProfileScope",
    "ProfileSession",
    "Recording",
    "ScopeStats",
    "record",
    "scope",
    "session",
]
