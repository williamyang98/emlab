"""`ContinuousScene`, `Mesher`, `MeshGrid`/`MeshReport` and baked-feature lookups by `SceneId`."""

from __future__ import annotations

import math
from typing import Literal

import numpy as np
import pytest

from em_lab import ec_fdtd_3d

H = 0.8e-3  # substrate height
W = 1.6e-3  # trace width
L = 10e-3  # board length
B = 5.2e-3  # board width (trace edges on 0.2 mm lines)
R = 0.2e-3  # resolution
AXES: tuple[Literal["x", "y", "z"], ...] = ("x", "y", "z")


def _microstrip() -> tuple[ec_fdtd_3d.ContinuousScene, dict[str, ec_fdtd_3d.SceneId]]:
    scene = ec_fdtd_3d.ContinuousScene()
    y0, y1 = (B - W) / 2, (B + W) / 2
    ids = {
        "ground": scene.add(ec_fdtd_3d.Material.pec(), ec_fdtd_3d.Shape.sheet_xy(0.0, (0, L), (0, B))),
        "substrate": scene.add(ec_fdtd_3d.Material.fr4(), ec_fdtd_3d.Shape.cuboid((0, 0, 0), (L, B, H))),
        "trace": scene.add(ec_fdtd_3d.Material.pec(), ec_fdtd_3d.Shape.sheet_xy(H, (0, L), (y0, y1))),
    }
    launch = ((1e-3, y0, 0.0), (1e-3, y1, H))
    ids["load"] = scene.add_resistor(launch, "z", 50.0)
    ids["source"] = scene.add_source(launch, "z")
    ids["line_port"] = scene.add_line_port("x", 5e-3, ids["trace"], ids["ground"], R, R)
    ids["probe"] = scene.add_probe(((8e-3, B / 2, 0.0), (8e-3, B / 2, H)), "voltage", "z")
    ids["port"] = scene.add_port(((9e-3, y0, 0.0), (9e-3, y1, H)), "z", 50.0, driven=False)
    ids["far_field"] = scene.add_far_field(2, [5e9, 10e9])
    scene.label(ids["trace"], "trace")
    return scene, ids


def _flat(box: tuple[tuple[float, ...], ...]) -> list[float]:
    return [c for corner in box for c in corner]


def _mesher() -> ec_fdtd_3d.Mesher:
    return (
        ec_fdtd_3d.Mesher(10e9)
        .resolution(R)
        .pml(6)
        .padding_axis("z", 0.4e-3, 2.4e-3)
        .pml_settings(epsilon_r_eff=0.5 * (ec_fdtd_3d.FR4_EPSILON_R + 1.0))
        .thirds_rule(True)
        .pml_through_axis("x", True, True)
        .pml_through_axis("y", True, True)
    )


def test_scene_ids_kinds_and_labels() -> None:
    scene, ids = _microstrip()
    assert scene.num_shapes == 3
    assert [i.kind for i in scene.shape_ids()] == ["shape"] * 3
    assert {i.kind for i in scene.feature_ids()} == {
        "load", "source", "line_port", "probe", "port", "far_field"
    }
    assert ids["ground"] == scene.shape_ids()[0] and hash(ids["ground"]) == hash(scene.shape_ids()[0])
    assert ids["trace"].index == 2 and ids["source"].index == 0
    assert scene.label_of(ids["trace"]) == "trace"
    assert "trace" in scene.describe(ids["trace"])
    assert ids["probe"] in scene
    assert _flat(scene.bounds()) == pytest.approx([0, 0, 0, L, B, H])
    sub = scene.bounds_of(ids["substrate"])
    assert sub is not None and _flat(sub) == pytest.approx([0, 0, 0, L, B, H])
    scene.validate()


def test_scene_rejects_bad_declarations() -> None:
    scene, ids = _microstrip()
    with pytest.raises(TypeError, match="shape id"):
        scene.add_line_port("x", 5e-3, ids["source"], ids["ground"])
    with pytest.raises(ValueError, match="quantity"):
        scene.add_probe(((0, 0, 0), (0, 0, H)), "flux", "z")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="axis"):
        scene.add_source(((0, 0, 0), (0, 0, H)), "w")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="Shape or a box"):
        scene.add_source("nowhere", "z")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        ec_fdtd_3d.Material.dielectric("bad", -1.0)
    with pytest.raises(ValueError):
        ec_fdtd_3d.Shape.sphere((0, 0, 0), -1.0)


def test_materials_and_shapes() -> None:
    fr4 = ec_fdtd_3d.Material.fr4()
    assert fr4.epsilon_r == pytest.approx(ec_fdtd_3d.FR4_EPSILON_R)
    assert fr4.refractive_index == pytest.approx(np.sqrt(ec_fdtd_3d.FR4_EPSILON_R))
    pec = ec_fdtd_3d.Material.pec()
    assert pec.is_pec and pec.epsilon_r is None
    sheet = ec_fdtd_3d.Shape.sheet_xz(1e-3, (0, 2e-3), (0, 3e-3))
    assert sheet.is_sheet and sheet.measure == pytest.approx(6e-6)
    box = ec_fdtd_3d.Shape.cuboid((0, 0, 0), (1e-3, 1e-3, 1e-3)).transformed((1e-3, 0, 0))
    assert _flat(box.aabb) == pytest.approx([1e-3, 0, 0, 2e-3, 1e-3, 1e-3])


def test_mesher_builders_return_new_meshers() -> None:
    base = ec_fdtd_3d.Mesher(10e9)
    fine = base.resolution(R)
    scene, _ = _microstrip()
    assert base.cells_per_wavelength_for(scene) == pytest.approx(15.0)
    want = 299_792_458.0 / (10e9 * np.sqrt(ec_fdtd_3d.FR4_EPSILON_R) * R)
    assert fine.cells_per_wavelength_for(scene) == pytest.approx(want, rel=1e-6)


def test_graded_grid_anchors_every_edge_at_the_resolution() -> None:
    # Without the thirds rule every edge, the trace's included, is a grid line.
    scene, ids = _microstrip()
    grid = _mesher().thirds_rule(False).grid(scene)
    assert min(grid.min_spacing) >= R * (1 - 1e-9)
    for axis in AXES:
        assert grid.max_ratio(axis) <= 1.3 + 1e-9
    # The substrate and trace edges are grid lines.
    edges: list[tuple[Literal["x", "y", "z"], float]] = [
        ("z", 0.0), ("z", H), ("y", (B - W) / 2), ("y", (B + W) / 2)
    ]
    for axis, coord in edges:
        i, err = grid.nearest_line(axis, coord)
        assert abs(err) < 1e-12
        assert grid.lines[AXES.index(axis)][i] == pytest.approx(coord, abs=1e-12)
    k0, k1 = grid.nearest_line("z", 0.0)[0], grid.nearest_line("z", H)[0]
    assert k1 - k0 == 4
    (x0, _, _), (x1, _, _) = grid.bounds
    assert x0 < 0.0 and x1 > L  # PML outside the board
    assert grid.pml == ((6, 6, 6), (6, 6, 6))
    assert len(grid.lines[0]) == grid.size[0] + 1
    assert grid.spacing[2].sum() == pytest.approx(grid.lines[2][-1] - grid.lines[2][0])


def test_thirds_rule_straddles_the_trace_edges() -> None:
    """PIT-007: a straddling cell at each trace edge, 1/3 in the metal; the checker agrees."""
    scene, _ = _microstrip()
    _, report = _mesher().mesh(scene)
    assert report.violations == []
    grid = report.grid
    y = grid.lines[1]
    for edge, metal_side in [((B - W) / 2, 1.0), ((B + W) / 2, -1.0)]:
        i, err = grid.nearest_line("y", edge)
        assert abs(err) > 1e-9  # no grid line on the edge
        j = int(np.searchsorted(y, edge)) - 1
        inside = (y[j + 1] - edge) if metal_side > 0 else (edge - y[j])
        assert inside / (y[j + 1] - y[j]) == pytest.approx(1 / 3, abs=1e-6)
    # Declaring a through face the scene does not reach is a violation.
    _, short = _mesher().pml_through_axis("z", True, False).mesh(scene)
    assert len(short.violations) == 1 and "pml_through" in short.violations[0]


def test_mesh_report_and_discrete_scene() -> None:
    scene, ids = _microstrip()
    discrete, report = _mesher().mesh(scene)
    assert report.violations == [] and not any("thirds rule" in w for w in report.warnings)
    grid = report.grid
    assert discrete.size == grid.size
    assert (discrete.num_sources, discrete.num_probes, discrete.num_ports) == (1, 1, 1)
    assert (discrete.num_far_fields, discrete.num_line_ports) == (1, 1)
    assert discrete.num_pec_sheets > 0 and discrete.num_lumped_elements > 0
    # FR-4 fills the substrate cells, air above.
    i, j, k = grid.cell_at((L / 2, B / 2, H / 2))
    assert discrete.epsilon_r[k, j, i] == pytest.approx(ec_fdtd_3d.FR4_EPSILON_R)
    assert discrete.epsilon_r[k + 4, j, i] == pytest.approx(ec_fdtd_3d.AIR_EPSILON_R)
    assert report.cell_materials.shape == discrete.epsilon_r.shape
    # Features snap to grid lines and keep their declared metres.
    snapped = report.snapped(ids["probe"])
    assert snapped is not None
    assert snapped[0][2] == pytest.approx(0.0) and snapped[1][2] == pytest.approx(H)
    lo, hi = report.cells_of(ids["probe"])  # type: ignore[misc]
    assert hi[2] - lo[2] == 4
    trace = report.trace(ids["trace"])
    assert trace is not None and "trace" in trace
    assert len(report.traces()) == scene.num_shapes + len(scene.feature_ids())


def test_mesh_onto_a_uniform_grid() -> None:
    scene, _ = _microstrip()
    grid = ec_fdtd_3d.MeshGrid.uniform((-1e-3, -1e-3, -1e-3), (R, R, R), (60, 35, 20), (4, 4, 4))
    discrete, report = _mesher().mesh_onto(scene, grid)
    assert discrete.size == (60, 35, 20)
    assert list(report.grid.min_spacing) == pytest.approx([R, R, R])


def test_baked_features_are_looked_up_by_id() -> None:
    scene, ids = _microstrip()
    discrete, _ = _mesher().mesh(scene)
    sim = discrete.bake_simulation()

    source = sim.source(ids["source"])
    probe = sim.probe(ids["probe"])
    port = sim.port(ids["port"])
    line = sim.line_port(ids["line_port"])
    far = sim.far_field(ids["far_field"])
    assert isinstance(source, ec_fdtd_3d.SourceHandle)
    assert probe.scale == pytest.approx(4.0)  # 4 voltage edges across the substrate
    assert port.source is None and port.impedance_ohms == pytest.approx(50.0)
    assert len(line.handles()) == 2
    assert far.freqs_hz == pytest.approx([5e9, 10e9])

    with pytest.raises(TypeError, match="probe id"):
        sim.probe(ids["source"])
    other = ec_fdtd_3d.ContinuousScene()
    for _ in range(3):
        other.add_source(((0, 0, 0), (0, 0, 1e-3)), "z")
    with pytest.raises(KeyError):
        sim.source(other.feature_ids()[2])

    handles = [probe.handle, port.voltage.handle, port.current.handle, *line.handles()]
    # 100 ps of simulated time with a 15 ps drive, whatever the mesh's time step: the wave needs
    # about 42 ps to travel the 7 mm from the source to the probe.
    steps = math.ceil(100e-12 / sim.dt)
    for step in range(steps):
        sim.update_source(source, 1.0 if step * sim.dt < 15e-12 else 0.0)
        sim.step()
        sim.sample_probes(handles)
    sim.flush_probes(handles)
    sim.sync()
    t, v = probe.history()
    assert len(t) == steps and t.dtype == np.float64
    assert np.max(np.abs(v)) > 0.0
    v_port, i_port = port.vi_history()
    assert len(v_port) == len(i_port) == steps
