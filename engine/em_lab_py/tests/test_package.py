"""The `em_lab` package: what its modules export, the optional UI, and use across threads."""

from __future__ import annotations

import importlib.metadata
import subprocess
import sys
import threading
import types

import numpy as np
import pytest

import em_lab
from em_lab import (
    _native,
    antenna_3d,
    board_power,
    ec_fdtd_3d,
    electrostatic_2d,
    electrothermal_25d,
    gpu,
    line_design,
    pcb_stackup,
    phased_array_3d,
    planar_mom,
    profiler,
    rf_math,
    transmission_line_2d,
    transmission_line_3d,
    via_25d,
    via_3d,
)

MODULES = [
    antenna_3d,
    board_power,
    ec_fdtd_3d,
    electrostatic_2d,
    electrothermal_25d,
    gpu,
    line_design,
    pcb_stackup,
    phased_array_3d,
    planar_mom,
    profiler,
    rf_math,
    transmission_line_2d,
    transmission_line_3d,
    via_25d,
    via_3d,
]


@pytest.mark.parametrize("module", MODULES, ids=lambda m: m.__name__)
def test_modules_reexport_everything_the_extension_defines(module: types.ModuleType) -> None:
    name = module.__name__.removeprefix("em_lab.")
    native = getattr(_native, name)
    defined = {n for n in vars(native) if not n.startswith("_")}
    assert defined and defined <= set(module.__all__)
    for cls in (v for v in vars(native).values() if isinstance(v, type)):
        assert cls.__module__ == module.__name__
        assert getattr(module, cls.__name__) is cls


def test_version_is_that_of_the_installed_package() -> None:
    assert em_lab.__version__ == importlib.metadata.version("em-lab")


def test_ui_is_not_imported_with_the_package_and_matches_the_build() -> None:
    code = "import sys, em_lab; assert 'em_lab.ui' not in sys.modules; import em_lab.ui"
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    if _native.HAS_UI:
        assert result.returncode == 0, result.stderr
    else:
        assert "ImportError: em_lab was built without its `ui` feature" in result.stderr
    assert "ui" not in em_lab.__all__


def test_simulation_and_readback_can_be_used_from_another_thread() -> None:
    sim = ec_fdtd_3d.DiscreteScene(size=(12, 12, 12)).bake_simulation()
    sim.add_source((6, 6, 6), direction="z", value=1.0)
    out: list[np.ndarray] = []

    def work() -> None:
        for _ in range(5):
            sim.step()
        out.append(sim.read_data(field="Vz").wait())

    thread = threading.Thread(target=work)
    thread.start()
    thread.join(timeout=60)
    assert not thread.is_alive()
    assert sim.current_step == 5
    np.testing.assert_array_equal(out[0], sim.read_data(field="Vz").wait())
    assert np.abs(out[0]).max() > 0.0


def test_freeing_the_last_gpu_handle_during_a_callback_does_not_deadlock() -> None:
    """Freeing a context joins its poller thread with the GIL held, so the poller must never need
    the GIL. Run in a subprocess: a regression hangs the interpreter."""
    code = """
import threading, time
from em_lab import gpu

def run():
    started = threading.Event()
    def callback():
        started.set()
        time.sleep(0.3)  # releases the GIL, then needs it back
    stream = gpu.GpuContext().stream()
    stream.record_event().on_ready(callback)
    stream.flush()
    assert started.wait(30)

run()
print("freed")
"""
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
    assert result.stdout.strip() == "freed", result.stderr
