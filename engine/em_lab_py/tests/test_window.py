"""`Window`: the live workbench's docks and tabs, report, camera views and geometry from Python.

Opens a real native window, so it is skipped where none can be created (no display, or no GPU
adapter that can present to one) and when `EM_LAB_SKIP_WINDOW_TESTS` is set.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import numpy as np
import pytest

from em_lab._native import HAS_UI

if not HAS_UI:
    pytest.skip("em_lab was built without its ui feature", allow_module_level=True)

from em_lab import ec_fdtd_3d, profiler, ui

if TYPE_CHECKING:
    from em_lab._native.ui import DockName, DockState

L = 6e-3  # board length
B = 3.2e-3  # board width
H = 0.8e-3  # substrate height
R = 0.4e-3  # resolution


def _board() -> tuple[ec_fdtd_3d.Simulation, tuple[ec_fdtd_3d.ContinuousScene, ec_fdtd_3d.DiscreteScene, ec_fdtd_3d.MeshReport]]:
    """A small grounded FR-4 board with one source and one probe, and its scene and mesh."""
    scene = ec_fdtd_3d.ContinuousScene()
    scene.add(ec_fdtd_3d.Material.pec(), ec_fdtd_3d.Shape.sheet_xy(0.0, (0, L), (0, B)))
    scene.add(ec_fdtd_3d.Material.fr4(), ec_fdtd_3d.Shape.cuboid((0, 0, 0), (L, B, H)))
    scene.add_source(((1.2e-3, B / 2, 0.0), (1.2e-3, B / 2, H)), "z")
    scene.add_probe(((4.8e-3, B / 2, 0.0), (4.8e-3, B / 2, H)), "voltage", "z")
    discrete, report = ec_fdtd_3d.Mesher(10e9).resolution(R).pml(4).mesh(scene)
    return discrete.bake_simulation(), (scene, discrete, report)


def _open_window(
    sim: ec_fdtd_3d.Simulation,
    geometry: tuple[ec_fdtd_3d.ContinuousScene, ec_fdtd_3d.DiscreteScene, ec_fdtd_3d.MeshReport],
) -> ui.Window:
    if os.environ.get("EM_LAB_SKIP_WINDOW_TESTS"):
        pytest.skip("EM_LAB_SKIP_WINDOW_TESTS is set")
    try:
        return ui.Window(sim, title="em_lab window test", window_size=(640.0, 400.0), geometry=geometry)
    except RuntimeError as err:
        pytest.skip(f"no native window available: {err}")


def _dock(win: ui.Window, name: DockName) -> DockState:
    """One dock, read afresh (a direct `win.docks[...]` would let mypy narrow it across calls)."""
    return win.docks[name]


def _view(win: ui.Window) -> str:
    """Active view, read afresh so mypy does not narrow `win.view` across mutating calls."""
    return win.view

def test_window_docks_tabs_report_and_camera() -> None:
    sim, geometry = _board()
    with _open_window(sim, geometry) as win:
        # Starts on Remote View with Overview on Right and Plots in Center.
        assert win.poll(sim)
        assert _view(win) == "remote"
        docks = win.docks
        assert set(docks) == {"left", "right", "bottom", "center"}
        assert docks["right"] == {"open": True, "active": "overview", "tabs": ["overview"]}
        assert docks["center"] == {"open": True, "active": "plots", "tabs": ["plots"]}
        assert docks["left"]["tabs"] == []
        assert docks["bottom"]["tabs"] == []

        # Pushing a report with tables adds the Tables tab to Remote View's center.
        t = np.linspace(0.0, 1.0, 32)
        win.set_report(
            summary="window test",
            descriptions=[("Notes", "Grounded FR-4 microstrip.")],
            info=[("Board", "6 x 3.2 mm")],
            metrics=[("Peak", "1.0", "> 0", "0%", True), ("Pending", "-", "> 0", "pending", None)],
            tables=[("Probes", ["Name", "Value"], [["p0", "1.0 V"]])],
            plots=[("Sine", "t", "V", [("sin", t, np.sin(t)), ("cos", t, np.cos(t), True)])],
        )
        assert win.poll(sim)
        assert _dock(win, "right")["tabs"] == ["overview"]
        assert _dock(win, "center")["tabs"] == ["plots", "tables"]

        win.focus_tab("tables")
        assert _dock(win, "center")["active"] == "tables"

        # Focusing a Workbench tab switches to the Workbench view.
        win.focus_tab("geometry")
        assert _view(win) == "workbench"
        assert _dock(win, "left") == {"open": True, "active": "geometry", "tabs": ["layers", "geometry"]}
        assert _dock(win, "right") == {"open": True, "active": "setup", "tabs": ["setup"]}
        assert _dock(win, "bottom")["tabs"] == []

        # Focusing Plots switches back to Remote View.
        win.focus_tab("plots")
        assert _view(win) == "remote"
        assert _dock(win, "center")["active"] == "plots"
        assert win.poll(sim)

        # Profiler tab is always available.
        win.set_view("profiler")
        assert _view(win) == "profiler"
        assert win.poll(sim)

        with pytest.raises(ValueError, match="Invalid tab"):
            win.focus_tab("slice")  # type: ignore[arg-type]

        win.clear_report()
        win.set_view("remote")
        assert _dock(win, "center")["tabs"] == ["plots"]

        # The inspector toggle switches to Workbench and opens/closes the left dock on Geometry.
        win.focus_tab("layers")
        assert _view(win) == "workbench"
        win.set_inspector(visible=False)
        assert not _dock(win, "left")["open"]
        win.set_inspector(visible=True)
        assert _dock(win, "left")["open"] and _dock(win, "left")["active"] == "geometry"

        for view in ("x", "y", "z", "iso"):
            win.set_camera_view(view)
            assert win.poll(sim)
        with pytest.raises(ValueError, match="Invalid camera view"):
            win.set_camera_view("top")  # type: ignore[arg-type]

        # Stepping while the window is open keeps it in step.
        with profiler.session("window_test") as session:
            assert session.name == "window_test"
            assert session.active
            for _ in range(8):
                sim.step()
            sim.flush()
            win.sync(sim)
            assert win.poll(sim)
        assert not session.active
        assert win.poll(sim)
    assert not win.is_open
