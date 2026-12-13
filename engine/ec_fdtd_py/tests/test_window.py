"""`Window`: the live workbench's docks and tabs, report, camera views and geometry from Python.

Opens a real native window, so it is skipped where none can be created (no display, or no GPU
adapter that can present to one) and when `EC_FDTD_SKIP_WINDOW_TESTS` is set.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import numpy as np
import pytest

import ec_fdtd

if TYPE_CHECKING:
    from ec_fdtd._ec_fdtd import DockName, DockState

L = 6e-3  # board length
B = 3.2e-3  # board width
H = 0.8e-3  # substrate height
R = 0.4e-3  # resolution


def _board() -> tuple[ec_fdtd.Simulation, tuple[ec_fdtd.ContinuousScene, ec_fdtd.DiscreteScene, ec_fdtd.MeshReport]]:
    """A small grounded FR-4 board with one source and one probe, and its scene and mesh."""
    scene = ec_fdtd.ContinuousScene()
    scene.add(ec_fdtd.Material.pec(), ec_fdtd.Shape.sheet_xy(0.0, (0, L), (0, B)))
    scene.add(ec_fdtd.Material.fr4(), ec_fdtd.Shape.cuboid((0, 0, 0), (L, B, H)))
    scene.add_source(((1.2e-3, B / 2, 0.0), (1.2e-3, B / 2, H)), "z")
    scene.add_probe(((4.8e-3, B / 2, 0.0), (4.8e-3, B / 2, H)), "voltage", "z")
    discrete, report = ec_fdtd.Mesher(10e9).resolution(R).pml(4).mesh(scene)
    return discrete.bake_simulation(), (scene, discrete, report)


def _open_window(
    sim: ec_fdtd.Simulation,
    geometry: tuple[ec_fdtd.ContinuousScene, ec_fdtd.DiscreteScene, ec_fdtd.MeshReport],
) -> ec_fdtd.Window:
    if os.environ.get("EC_FDTD_SKIP_WINDOW_TESTS"):
        pytest.skip("EC_FDTD_SKIP_WINDOW_TESTS is set")
    try:
        return ec_fdtd.Window(sim, title="ec_fdtd window test", window_size=(640.0, 400.0), geometry=geometry)
    except RuntimeError as err:
        pytest.skip(f"no native window available: {err}")


def _dock(win: ec_fdtd.Window, name: DockName) -> DockState:
    """One dock, read afresh (a direct `win.docks[...]` would let mypy narrow it across calls)."""
    return win.docks[name]


def _view(win: ec_fdtd.Window) -> str:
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
        assert _dock(win, "left") == {"open": True, "active": "geometry", "tabs": ["geometry", "layers"]}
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
        with ec_fdtd.profile_session("window_test") as session:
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
