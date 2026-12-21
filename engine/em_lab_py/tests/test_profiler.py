"""`em_lab.profiler`: recordings, Python scopes and the Chrome trace."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from em_lab import ec_fdtd_3d, gpu, profiler


def _run(steps: int, ctx: gpu.GpuContext | None = None) -> None:
    sim = ec_fdtd_3d.DiscreteScene(size=(24, 24, 24)).bake_simulation(context=ctx)
    for _ in range(steps):
        sim.step()
    sim.sync()


def test_record_times_python_scopes_and_gpu_passes(tmp_path: Path) -> None:
    ctx = gpu.GpuContext()
    with profiler.record("my run") as recording:
        assert recording.active
        with pytest.raises(RuntimeError, match="still open"):
            recording.profile
        for _ in range(3):
            with profiler.scope("python loop"):
                _run(steps=4, ctx=ctx)
    assert not recording.active
    profile = recording.profile
    assert recording.stop() is profile

    assert profile.name == "my run"
    assert profile.dropped == 0
    loop = next(s for s in profile.cpu if s.name == "python loop")
    assert loop.count == 3
    assert 0.0 < loop.p50_ns <= loop.max_ns <= loop.total_ns <= profile.duration_ns
    assert "python loop" in str(profile)

    path = tmp_path / "trace.json"
    profile.write_chrome_trace(path)
    trace = path.read_text(encoding="utf-8")
    json.loads(trace)
    assert "python loop" in trace and "my run" in trace

    if not profile.gpu:
        pytest.skip("the adapter has no timestamp queries")
    assert sum(s.total_ns for s in profile.gpu) > 0.0
    (usage,) = profile.gpu_usage
    assert 0.0 < usage.busy_fraction <= 1.0
    idle = usage.sync_stall_ns + usage.queued_ns + usage.starved_ns
    assert usage.busy_ns + idle == pytest.approx(usage.measured_ns, rel=1e-6)


def test_recordings_of_separate_contexts_do_not_mix() -> None:
    """Each context has its own device, whose passes need that device's own timestamp queries."""
    contexts = [gpu.GpuContext(), gpu.GpuContext()]
    with profiler.record() as recording:
        for ctx in contexts:
            _run(steps=4, ctx=ctx)
    if recording.profile.gpu:
        assert len({u.device for u in recording.profile.gpu_usage}) == 2


def test_only_one_recording_at_a_time_and_nothing_is_kept_outside_one() -> None:
    with profiler.record("first"):
        with pytest.raises(RuntimeError, match="another profiler recording"):
            profiler.record("second")
    with profiler.scope("outside"):
        pass
    abandoned = profiler.record("abandoned")
    del abandoned
    with pytest.raises(ValueError, match="inside"):
        with profiler.record("failing") as recording:
            raise ValueError("inside")
    assert not recording.active
    assert all(s.name != "outside" for s in recording.profile.cpu)


def test_memory_lists_a_simulation_until_it_is_dropped() -> None:
    ctx = gpu.GpuContext()
    before = profiler.memory()
    profiler.reset_memory_peaks()
    sim = ec_fdtd_3d.DiscreteScene(size=(32, 32, 32)).bake_simulation(context=ctx)
    sim.sync()
    built = profiler.memory()
    if before.gpu_bytes is None or built.gpu_bytes is None:
        pytest.skip("this driver doesn't list its allocations")

    fields = [c for c in built.changes_since(before) if c.usage.scope.endswith("Grid::new")]
    gpu_fields = [c for c in fields if c.usage.kind == "gpu"]
    # At least the six field components, as 32-bit floats.
    assert sum(c.change for c in gpu_fields) >= 6 * 32**3 * 4
    assert all(c.usage.location and "grid.rs:" in c.usage.location for c in gpu_fields)
    assert any(c.usage.kind == "cpu" for c in fields)
    assert built.cpu_peak_bytes >= built.cpu_bytes > 0
    assert "Grid::new" in str(built)

    del sim
    ctx.poll()
    after = profiler.memory()
    assert after.gpu_bytes is not None and after.gpu_bytes < built.gpu_bytes
    left = [
        c
        for c in after.changes_since(before)
        if c.usage.kind == "gpu" and c.usage.scope.endswith("Grid::new") and c.change > 0
    ]
    assert not left


def test_captured_memory_is_listed_by_line() -> None:
    ctx = gpu.GpuContext()
    profiler.capture_memory_lines()
    try:
        sim = ec_fdtd_3d.DiscreteScene(size=(64, 64, 64)).bake_simulation(context=ctx)
        sim.sync()
    finally:
        profiler.capture_memory_lines(False)
    lines = [r for r in profiler.memory().by_line().rows if r.kind == "cpu" and r.stack]
    fields = [r for r in lines if r.scope.endswith("Grid::new")]
    # Each of its arrays is one large block, so is counted exactly.
    assert sum(r.bytes for r in fields) >= 64**3 * 4
    assert all("Grid" in (r.stack or "") for r in fields)
    assert len({r.label for r in lines}) > 1
