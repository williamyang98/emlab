"""Recording runs with the process-wide CPU/GPU profiler, and listing the memory in use.

```python
with profiler.record("my run") as recording:
    with profiler.scope("my python code"):
        ...
    sim.sync()
print(recording.profile)
recording.profile.write_chrome_trace("trace.json")  # open in https://ui.perfetto.dev

before = profiler.memory()
del sim
for change in profiler.memory().changes_since(before):
    print(change)
```
"""

from ._native.profiler import (
    GpuUsage,
    Memory,
    MemoryChange,
    MemoryUsage,
    Profile,
    ProfileScope,
    ProfileSession,
    Recording,
    ScopeStats,
    capture_memory_lines,
    memory,
    record,
    reset_memory_peaks,
    scope,
    session,
)

__all__ = [
    "GpuUsage",
    "Memory",
    "MemoryChange",
    "MemoryUsage",
    "Profile",
    "ProfileScope",
    "ProfileSession",
    "Recording",
    "ScopeStats",
    "capture_memory_lines",
    "memory",
    "record",
    "reset_memory_peaks",
    "scope",
    "session",
]
