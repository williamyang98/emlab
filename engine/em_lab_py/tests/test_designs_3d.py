"""The 3D designs: `em_lab.transmission_line_3d`, `em_lab.via_3d`, `em_lab.antenna_3d` and `em_lab.phased_array_3d`.

The GPU runs use coarse meshes: they check the bindings, not the solver's accuracy.
"""

from __future__ import annotations

import asyncio
import re
from pathlib import Path

import numpy as np
import pytest

import em_lab
from em_lab import (
    antenna_3d,
    electrostatic_2d,
    gpu,
    phased_array_3d,
    rf_math,
    transmission_line_2d,
    transmission_line_3d,
    via_25d,
    via_3d,
)
from em_lab.antenna_3d import (
    AntennaRunSettings,
    AntennaSimulation,
    InvertedFConfig,
    MeanderedArm,
    PatchConfig,
    SlotConfig,
    SlotMicrostrip,
    StraightArm,
)
from em_lab.ec_fdtd_3d import ContinuousScene, Material, Mesher, Shape
from em_lab.line_design import CoplanarGuard, GuardStitchingVias, LineConfig, PlaneHatch, Settings3d
from em_lab.pcb_stackup import DIELECTRIC_LOSS_TANGENT, PcbStackup
from em_lab.phased_array_3d import PhasedArrayConfig, PhasedArraySimulation
from em_lab.planar_mom import PlanarHatch, PlanarLayer, PlanarLine, Strip
from em_lab.rf_math import (
    CoupledMicrostripAnalytics,
    DiffCoaxAnalytics,
    LineMode,
    MicrostripAnalytics,
    TdrProfile,
    StriplineAnalytics,
)
from em_lab.transmission_line_3d import TransmissionLineSimulation
from em_lab.via_25d import CoaxAnalytics
from em_lab.via_3d import (
    Backdrill,
    CoplanarPour,
    GroundVia,
    ReturnViaRing,
    StitchingFence,
    ViaConfig,
    Via3dResults,
    Via3dSimulation,
    ViaLayer,
)

MM = 1e-3


@pytest.fixture(scope="module")
def context() -> gpu.GpuContext:
    return gpu.GpuContext()


# em_lab.transmission_line_3d -----------------------------------------------------------------


def coarse_line() -> LineConfig:
    line = LineConfig.microstrip_50ohm_fr4()
    return line.replace(width_m=1.6 * MM, settings_3d=Settings3d(resolution_m=0.4 * MM))


def test_line_margins_follow_the_cells_and_the_board_unless_given() -> None:
    line = coarse_line()
    assert line.settings_3d.side_margin_m is None and line.settings_3d.f_max_hz is None
    run = transmission_line_3d.run_settings(line)
    assert run.side_margin_m == pytest.approx(10 * 0.4 * MM)
    assert run.port_separation_m == pytest.approx(20 * 0.4 * MM)
    # Finer cells measure the same thing: the same band, and as far from the launch
    fine = line.replace(settings_3d=line.settings_3d.replace(resolution_m=0.2 * MM))
    halved = transmission_line_3d.run_settings(fine)
    assert halved.side_margin_m == pytest.approx(2 * MM)
    assert halved.f_max_hz == pytest.approx(run.f_max_hz)
    assert halved.port1_from_launch_m == pytest.approx(run.port1_from_launch_m)

    wide = line.replace(settings_3d=line.settings_3d.replace(side_margin_m=9 * MM))
    given = transmission_line_3d.run_settings(wide)
    assert (given.side_margin_m, given.air_above_m) == (9 * MM, run.air_above_m)
    # Every value is given now, so running them is the same
    assert transmission_line_3d.run_settings(line.replace(settings_3d=run)) == run


def test_line_topology_fields() -> None:
    line = coarse_line()
    assert (line.gap_m, line.is_coupled) == (None, False)
    pair = line.replace(gap_m=0.8 * MM)
    assert (pair.width_m, pair.gap_m, pair.settings_3d.excitation) == (line.width_m, 0.8 * MM, "modal")
    assert pair.replace(gap_m=None) == line

    guard = CoplanarGuard(0.5 * MM, stitching=GuardStitchingVias(1.5 * MM, 0.2 * MM, 0.5 * MM))
    guarded = line.replace(coplanar_guard=guard)
    assert guarded.coplanar_guard == guard and guarded.analytics() is None
    assert isinstance(line.analytics(), MicrostripAnalytics)
    assert isinstance(pair.analytics(), CoupledMicrostripAnalytics)

    three_layer = PcbStackup.stripline_3layer(0.8 * MM, 4.4, 0.8 * MM, 4.4, 0.0)
    buried = LineConfig(stackup=three_layer)
    assert buried.is_stripline and buried.stackup.layers[buried.signal_layer_index].kind == "signal"
    assert isinstance(buried.analytics(), StriplineAnalytics)


def test_invalid_lines_are_refused() -> None:
    line = coarse_line()
    with pytest.raises(ValueError, match="resolution_m"):
        Settings3d(resolution_m=0.0)
    with pytest.raises(ValueError, match="'modal', 'odd' or 'even'"):
        Settings3d(excitation="common")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="unexpected keyword argument 'width'"):
        LineConfig(width=1.0)  # type: ignore[call-arg]
    # What only the 2D solver can do
    with pytest.raises(ValueError, match="right above each other"):
        transmission_line_3d.build(line.to_broadside(0.1 * MM))


def test_hatched_planes_are_solved_in_2d_and_cut_in_3d(context: gpu.GpuContext) -> None:
    hatch = PlaneHatch(0.8 * MM, 1.6 * MM, angle_deg=0.0)
    assert (hatch.angle_deg, hatch.shift_m) == (0.0, 0.0)
    assert hatch.copper_share == pytest.approx(1 - (2 / 3) ** 2)
    assert "PlaneHatch(bar_m=0.0008" in repr(hatch)
    with pytest.raises(ValueError, match="0 or 45"):
        PlaneHatch(MM, MM, angle_deg=30.0)

    solid = coarse_line()
    line = solid.replace(hatch_below=hatch)
    assert line.hatch_below == hatch and line.hatch_above is None and line.analytics() is None
    assert line.replace(hatch_below=None) == solid
    with pytest.raises(ValueError, match="above"):
        solid.replace(hatch_above=hatch)
    in_2d = [transmission_line_2d.solve(line).tem.z0_ohms for line in (solid, line)]
    assert in_2d[0] is not None and in_2d[1] is not None

    scene = transmission_line_3d.build(line)
    labels = [scene.label_of(id) for id in scene.shape_ids()]
    assert any(label and label.startswith("hatch_opening") for label in labels)
    # The ports are a whole number of pitches apart
    apart_m = transmission_line_3d.run_settings(line).port_separation_m
    assert apart_m is not None
    assert apart_m / (2.4 * MM) == pytest.approx(round(apart_m / (2.4 * MM)))
    ohms = [transmission_line_3d.simulate(context, line).z0_ohms for line in (solid, line)]
    assert ohms[0] is not None and ohms[1] is not None
    # The coarse cells of 3D matter less for what the hatch changes
    assert ohms[1] / ohms[0] == pytest.approx(in_2d[1] / in_2d[0], rel=0.05)


def test_a_hatched_plane_loses_more_in_its_copper() -> None:
    solid = LineConfig(width_m=0.34 * MM, copper_roughness_m=0.0)
    hatch = PlaneHatch(0.2 * MM, 0.6 * MM)
    lost = []
    for line in (solid, solid.replace(hatch_below=hatch)):
        loss = transmission_line_2d.loss(line, transmission_line_2d.solve(line), [10e9])
        lost.append(loss.copper_db_per_m[0])
    # The current crowds into the bars. The higher impedance needs less of it, but not by as much
    assert 1.01 < lost[1] / lost[0] < 1.4

    flat = solid.replace(hatch_below=hatch, stackup=solid.stackup.with_copper_thickness(0.0))
    with pytest.raises(ValueError, match="no thickness"):
        transmission_line_2d.loss(flat, transmission_line_2d.solve(flat), [10e9])


def test_a_hatched_plane_can_be_seen_from_above() -> None:
    solid = LineConfig(width_m=0.34 * MM)
    line = solid.replace(hatch_below=PlaneHatch(0.2 * MM, 0.6 * MM))
    assert transmission_line_2d.solve(solid).hatch is None
    effect = transmission_line_2d.solve(line).hatch
    assert effect is not None and effect.pictures.line == transmission_line_2d.planar(line)
    pictures = effect.pictures
    assert pictures.even is None and pictures.signal is effect.pictures.signal
    hatched, over_solid = pictures.signal.hatched, pictures.signal.solid

    plane, trace = hatched.sheets
    assert (plane.place, trace.place) == ("plane_below", "traces")
    assert plane.charge_c_per_m2.shape == plane.voltage_v.shape == plane.copper.shape
    assert trace.stream_a.shape == trace.current_a_per_m.shape == plane.flux_t.shape == plane.copper.shape
    assert over_solid.sheets[0].copper.shape == (1, plane.copper.shape[1])
    assert hatched.charge_rounds > over_solid.charge_rounds and hatched.current_rounds > 5
    # The trace has 1 V, and its charge is the capacitance
    assert trace.voltage_v[trace.copper == 1] == pytest.approx(1.0, abs=5e-3)
    cell_m = hatched.width_m / trace.copper.shape[1]
    charge = trace.charge_c_per_m2.mean(axis=0).sum() * cell_m
    assert charge == pytest.approx(hatched.capacitance_f_per_m, rel=1e-4)
    assert trace.stream_a[:, -1] - trace.stream_a[:, 0] == pytest.approx(1.0, abs=1e-3)
    # The pictures have flat copper. With its thickness, the openings change less
    flat = hatched.inductance_h_per_m / over_solid.inductance_h_per_m
    assert 0.95 * flat < effect.signal.inductance < flat

    pair = LineConfig.from_preset("microstrip_differential").replace(hatch_below=line.hatch_below)
    of_pair = transmission_line_2d.solve(pair).hatch
    assert of_pair is not None and of_pair.pictures.even is not None
    traces = of_pair.pictures.even.hatched.sheets[1]
    assert traces.voltage_v[traces.copper == 1].min() > 0.99


@pytest.mark.parametrize(
    "solid", [LineConfig.from_preset("microstrip_single"), LineConfig.from_preset("flex_differential")]
)
def test_the_steps_for_hatched_planes_give_the_same_as_solve(solid: LineConfig) -> None:
    line = solid.replace(hatch_below=PlaneHatch(0.2 * MM, 0.6 * MM))
    solved = transmission_line_2d.solve(line)
    planar = transmission_line_2d.planar(line)
    assert planar is not None and planar.is_hatched
    assert transmission_line_2d.planar(solid) is None

    effect = planar.hatch_effect()
    assert effect.signal.impedance > 1.1 and (effect.even is None) == (solid.gap_m is None)
    _, discrete, _ = transmission_line_2d.mesh(line)
    tem = electrostatic_2d.solve_tem(discrete, "gnd")
    assert transmission_line_2d.with_hatches(tem, effect).modes == solved.tem.modes
    by_hand = transmission_line_2d.with_hatches(transmission_line_2d.solve(solid), effect)
    assert by_hand.tem.modes == solved.tem.modes
    assert by_hand.squares_per_m == solved.squares_per_m and by_hand.hatch is effect
    assert transmission_line_2d.solve(line, planar=planar).tem.modes == solved.tem.modes
    assert transmission_line_2d.solve(line, planar=planar.replace(cell_m=0.03 * MM)).tem.modes != solved.tem.modes


def test_copper_that_a_config_does_not_have_can_be_added_over_a_hatch() -> None:
    line = LineConfig(
        stackup=PcbStackup.microstrip_2layer(0.2 * MM, 4.4, 18e-6),
        width_m=0.34 * MM,
        hatch_below=PlaneHatch(0.2 * MM, 0.6 * MM),
    )
    guarded = line.replace(coplanar_guard=CoplanarGuard(gap_m=0.1 * MM, guard_width_m=0.5 * MM))
    scene = transmission_line_2d.build(guarded)
    planar = transmission_line_2d.planar(line)
    assert planar is not None
    trace = planar.strips[0]
    beside = [trace.right_m + 0.1 * MM, trace.right_m + 0.6 * MM]
    guards = [Strip(-beside[1], -beside[0]), Strip(beside[0], beside[1])]
    added = planar.replace(strips=[guards[0], trace, guards[1]])

    expected = transmission_line_2d.solve(guarded).tem.z0_ohms
    # Without `planar`, the guards would count for the cross-section only
    only_scene, both = (
        transmission_line_2d.solve(line, scene=scene, planar=planar).tem.z0_ohms for planar in (planar, added)
    )
    assert expected is not None and only_scene is not None and both is not None
    assert both == pytest.approx(expected, rel=0.02)
    assert only_scene > 1.05 * expected


def test_a_planar_line_needs_no_config() -> None:
    hatch = PlanarHatch(0.2 * MM, 0.6 * MM, thickness_m=18e-6)
    layers = [PlanarLayer.hatched_plane(hatch), PlanarLayer.dielectric(0.2 * MM, 4.4), PlanarLayer.strips()]
    line = PlanarLine(layers, [Strip(-0.17 * MM, 0.17 * MM, is_signal=True)], strip_thickness_m=18e-6)
    assert [layer.kind for layer in line.layers] == ["hatched_plane", "dielectric", "strips"]
    assert line.layers[0].hatch == hatch and line.layers[1].epsilon_r == 4.4
    assert line.replace(cell_m=None) == line and line.with_solid_planes() != line

    effect = line.hatch_effect()
    assert effect.even is None and effect.copper_loss is not None
    assert effect.signal.impedance == pytest.approx((effect.signal.inductance / effect.signal.capacitance) ** 0.5)
    capacitance, inductance = line.matrices()
    over_solid = line.with_solid_planes().hatch_effect().signal
    assert capacitance.shape == inductance.shape == (1, 1)
    assert (over_solid.capacitance, over_solid.inductance) == (1.0, 1.0)

    with pytest.raises(ValueError, match="strips"):
        line.replace(layers=layers[:2])
    with pytest.raises(ValueError, match="0 or 45"):
        PlanarHatch(MM, MM, angle_deg=30.0)
    pair = transmission_line_2d.solve(LineConfig.from_preset("microstrip_differential"))
    with pytest.raises(ValueError, match="same line"):
        transmission_line_2d.with_hatches(pair, effect)


def test_a_line_has_the_same_loss_in_2d_and_3d(context: gpu.GpuContext) -> None:
    preset = LineConfig.from_preset("stripline_single")
    line = preset.replace(settings_3d=preset.settings_3d.replace(resolution_m=0.05e-3))
    results = transmission_line_3d.simulate(context, line)
    in_2d = transmission_line_2d.solve(line)
    assert results.loss_tangent == pytest.approx(in_2d.loss_tangent, rel=0.05)
    assert results.loss is not None
    expected = transmission_line_2d.loss(line, in_2d, results.loss.freqs_hz)
    ratio = results.loss.dielectric_db_per_m / expected.dielectric_db_per_m
    assert np.median(ratio) == pytest.approx(1.0, abs=0.05)
    assert results.squares_per_m == pytest.approx(in_2d.squares_per_m, rel=0.1)
    ratio = results.loss.copper_db_per_m / expected.copper_db_per_m
    assert np.median(ratio) == pytest.approx(1.0, abs=0.1)


def test_the_presets_build_in_3d() -> None:
    mirrored = [
        line
        for line in LineConfig.presets().values()
        if line.broadside_offset_m is not None and line.gap_m is not None
    ]
    presets = [line for line in LineConfig.presets().values() if line not in mirrored]
    assert (len(presets), len(mirrored)) == (13, 4)
    for line in mirrored:
        with pytest.raises(ValueError, match="mirrored"):
            transmission_line_3d.build(line)
    for line in presets:
        assert line.etch_angle_deg == 70.0
        guard = line.coplanar_guard
        assert guard is None or guard.stitching is not None
        transmission_line_3d.build(line)


LINES_3D = [
    LineConfig.microstrip_50ohm_fr4(),
    LineConfig.diff_microstrip_100ohm_fr4(),
    LineConfig.stripline_50ohm_fr4(),
    LineConfig.diff_stripline_100ohm_fr4(),
    LineConfig.gcpw_50ohm_fr4(),
    LineConfig.four_layer_microstrip_50ohm(),
]


@pytest.mark.parametrize("config", LINES_3D, ids=lambda c: f"{c.width_m}")
def test_lines_mesh_on_the_cpu(config: LineConfig) -> None:
    scene, discrete, report = transmission_line_3d.mesh(config)
    labels = {scene.label_of(id) for id in scene.feature_ids()}
    assert ({"port1_a", "port2_b"} if config.is_coupled else {"port1", "port2"}) <= labels
    assert discrete.num_line_ports == (4 if config.is_coupled else 2)
    assert report.grid.size == discrete.size


def test_line_run_measures_its_impedance(context: gpu.GpuContext) -> None:
    line = coarse_line()
    reference = line.analytics()
    assert isinstance(reference, MicrostripAnalytics)
    results = transmission_line_3d.simulate(context, line)
    assert results.complete and results.steps_completed == results.total_steps
    assert results.z0_ohms == pytest.approx(reference.z0_ohms, rel=0.12)
    assert results.eps_eff == pytest.approx(reference.eps_eff, rel=0.1)
    assert results.z_diff_ohms is None and results.odd_network is None
    assert results.z0_ohms is not None and results.eps_eff is not None
    assert results.modes.single == LineMode(results.z0_ohms, results.eps_eff)
    low, high = results.band_hz
    assert 0 < low < high and results.modes_between(low, high) == results.modes
    # It changes with frequency
    halves = [results.modes_between(*ends).single for ends in ((low, 0.5 * (low + high)), (0.5 * (low + high), high))]
    assert halves[0] is not None and halves[1] is not None and halves[0] != halves[1]
    with pytest.raises(ValueError, match="f_max_hz"):
        results.modes_between(2 * high, 3 * high)
    assert results.network is not None
    f, s21 = results.network.freqs_hz, results.network.s21
    f_max_hz = transmission_line_3d.run_settings(line).f_max_hz
    assert f_max_hz is not None
    band = (f > 0.1 * f_max_hz) & (f < 0.6 * f_max_hz)
    assert np.abs(s21[band]).min() > 0.9
    assert set(results.waveforms) == {"v1", "i1", "v2", "i2"}
    assert len(results.time_s) == len(results.waveforms["v1"]) == results.total_steps


def test_a_pair_driven_in_one_mode_measures_only_that_mode(context: gpu.GpuContext) -> None:
    line = coarse_line()
    odd = line.settings_3d.replace(excitation="odd", max_reflections=1.0)
    pair = line.replace(gap_m=0.8 * MM, settings_3d=odd)
    results = transmission_line_3d.simulate(context, pair)
    reference = pair.analytics()
    assert isinstance(reference, CoupledMicrostripAnalytics)
    assert results.z_diff_ohms == pytest.approx(reference.z_diff_ohms, rel=0.15)
    assert results.z_common_ohms is None and results.even_network is None
    assert results.modes.even is None and results.modes.coupling_k is None
    assert results.modes.differential is not None
    assert results.modes.differential.z0_ohms == results.z_diff_ohms
    assert results.modes_between(*results.band_hz) == results.modes


def test_broadside_lines_without_ground_have_one_mode(context: gpu.GpuContext) -> None:
    pair = coarse_line().to_broadside()
    assert not pair.has_ground
    scene = transmission_line_3d.build(pair)
    labels = {scene.label_of(id) for id in scene.feature_ids()}
    assert "port1_a" in labels and "port1_b" not in labels
    results = transmission_line_3d.simulate(context, pair)
    reference = transmission_line_2d.solve(pair).tem
    assert results.z_diff_ohms == pytest.approx(reference.z_diff_ohms, rel=0.15)
    assert results.z_common_ohms is None and results.modes.even is None
    with pytest.raises(ValueError, match="no common mode"):
        even = pair.settings_3d.replace(excitation="even")
        transmission_line_3d.build(pair.replace(settings_3d=even))


def test_stepping_the_shared_simulation_by_hand_equals_run(context: gpu.GpuContext) -> None:
    line = coarse_line()
    auto = TransmissionLineSimulation(context.stream(), line)
    reference = auto.run()

    run = TransmissionLineSimulation(context.stream(), line)
    assert run.results().steps_completed == 0 and not run.results().complete
    sim, probes = run.simulation, run.probes
    assert run.simulation is sim and len(probes) == 4
    for step in range(100):
        sim.update_sources(run.source_updates(step))
        sim.step()
        sim.sample_probes(probes)
    assert sim.current_step == 100
    run.step(50)
    run.flush_probes()
    for probe in probes:
        probe.wait_history()
    partial = run.results()
    assert (partial.steps_completed, partial.complete) == (150, False)
    np.testing.assert_array_equal(partial.waveforms["v1"], reference.waveforms["v1"][:150])

    results = run.run()
    assert results.complete and results.z0_ohms == reference.z0_ohms
    np.testing.assert_array_equal(results.waveforms["i2"], reference.waveforms["i2"])

    run.reset()
    assert sim.current_step == 0 and len(run.results().time_s) == 0
    np.testing.assert_array_equal(run.run().waveforms["v2"], reference.waveforms["v2"])


def test_a_line_can_be_simulated_with_a_changed_scene(context: gpu.GpuContext) -> None:
    line = coarse_line()
    as_drawn = transmission_line_3d.simulate(context, line)
    scene = transmission_line_3d.build(line)
    by_hand = transmission_line_3d.simulate(context, line, scene=scene, mesher=transmission_line_3d.mesher(line))
    assert by_hand.z0_ohms == as_drawn.z0_ohms

    trace = next(id for id in scene.shape_ids() if scene.label_of(id) == "trace")
    (x0, _, z0), (x1, edge, z1) = scene.bounds_of(trace)  # type: ignore[misc]
    scene.add(Material.pec(), Shape.cuboid((x0, edge, z0), (x1, edge + 0.8 * MM, z1)))
    run = TransmissionLineSimulation(context.stream(), line, scene=scene)
    assert run.scene.num_shapes == scene.num_shapes
    widened = run.run()
    assert as_drawn.z0_ohms is not None and widened.z0_ohms is not None
    assert widened.z0_ohms < 0.9 * as_drawn.z0_ohms

    finer = transmission_line_3d.mesher(line).max_cell(0.3 * MM)
    cells = TransmissionLineSimulation(context.stream(), line, mesher=finer).mesh.grid.size
    assert np.prod(cells) > np.prod(run.mesh.grid.size)

    with pytest.raises(RuntimeError, match="no source is labelled 'launch_a_bottom'"):
        transmission_line_3d.simulate(context, line.replace(gap_m=MM), scene=scene)
    with pytest.raises(ValueError):
        transmission_line_3d.simulate(context, line, scene=ContinuousScene())


def test_runs_share_the_event_loop(context: gpu.GpuContext) -> None:
    async def main() -> tuple[float | None, float | None]:
        in_thread = TransmissionLineSimulation(context.stream(), coarse_line())
        stepped = TransmissionLineSimulation(context.stream(), coarse_line())

        async def step() -> None:
            sim = stepped.simulation
            while (left := stepped.total_steps - sim.current_step) > 0:
                queued = stepped.step_nonblocking(min(left, 64))
                await asyncio.sleep(0 if queued else 0.001)
            for ticket in stepped.flush_probes():
                await ticket
            while not stepped.results().complete:
                await asyncio.sleep(0.001)

        a, _ = await asyncio.wait_for(asyncio.gather(asyncio.to_thread(in_thread.run), step()), 120)
        return a.z0_ohms, stepped.results().z0_ohms

    a, b = asyncio.run(main())
    assert a is not None and a == b


# em_lab.via_3d -------------------------------------------------------------------------------


def coarse_via() -> ViaConfig:
    return ViaConfig(
        resolution_m=0.2 * MM,
        min_z_step_m=0.1 * MM,
        entry_length_m=3 * MM,
        exit_length_m=3 * MM,
        duration_s=0.4e-9,
    )


def test_via_topology_and_trace_fields() -> None:
    via = ViaConfig()
    assert via == ViaConfig.coax_4layer() and not via.is_differential
    assert (via.via_pitch_m, via.trace_gap_m, via.trace_z0_ohms) == (None, None, 50.0)
    # Solved in 2D; on a bare microstrip that agrees with the textbook formula.
    assert via.trace_width_m == pytest.approx(
        rf_math.microstrip_width_for_z0(50.0, 0.4 * MM, 4.4), rel=0.02
    )
    fixed = via.replace(trace_width_m=0.5 * MM)
    assert (fixed.trace_width_m, fixed.trace_z0_ohms) == (0.5 * MM, None)
    # The exit trace follows the entry's setting until it gets its own.
    assert (fixed.exit_trace_width_m, fixed.exit_trace_z0_ohms) == (0.5 * MM, None)
    assert "exit_trace" not in repr(fixed)
    apart = fixed.replace(exit_trace_width_m=0.3 * MM)
    assert (apart.trace_width_m, apart.exit_trace_width_m) == (0.5 * MM, 0.3 * MM)
    assert apart.replace(trace_width_m=0.4 * MM).exit_trace_width_m == 0.3 * MM
    assert fixed.replace(exit_trace_z0_ohms=60.0).exit_trace_z0_ohms == 60.0
    assert "exit_trace_width_m=0.0003" in repr(apart)
    assert apart.replace(exit_trace_width_m=None) == fixed

    pair = ViaConfig.diff_coax_4layer()
    assert (pair.via_pitch_m, pair.trace_gap_m, pair.port_ohms) == (MM, 0.25 * MM, 100.0)
    assert pair.replace(via_pitch_m=1.2 * MM).trace_gap_m == pair.trace_gap_m
    assert not pair.replace(via_pitch_m=None).is_differential
    assert len(pair.barrel_centres()) == 2 and len(pair.return_via_positions()) == 8

    with pytest.raises(TypeError, match="both via_pitch_m and trace_gap_m"):
        via.replace(via_pitch_m=MM)
    with pytest.raises(TypeError, match="not both"):
        via.replace(trace_width_m=0.5 * MM, trace_z0_ohms=50.0)
    with pytest.raises(TypeError, match="not both"):
        via.replace(exit_trace_width_m=0.5 * MM, exit_trace_z0_ohms=50.0)
    ring = via.return_vias
    with pytest.raises(ValueError, match="antipad"):
        via.replace(return_vias=ring.replace(distance_m=0.8 * MM))
    for old, new in [("barrel", "drill"), ("antipad", "antipad")]:
        with pytest.raises(TypeError, match=f"{new}_diameter_m now, twice"):
            via.replace(**{f"{old}_radius_m": 0.2 * MM})  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="distance_m now"):
        ring.replace(radius_m=MM)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        via.replace(return_vias=None)  # type: ignore[arg-type]


def test_via_analytics_and_path() -> None:
    via = ViaConfig.coax_4layer()
    no_core, pair = ViaConfig.stub_6layer(), ViaConfig.diff_coax_4layer()
    feed, core = via.feed_analytics(), via.core_analytics()
    assert isinstance(feed, MicrostripAnalytics) and feed.z0_ohms == pytest.approx(50.0, rel=0.02)
    assert isinstance(core, CoaxAnalytics) and (core.eps_eff, no_core.core_analytics()) == (4.4, None)
    pair_feed, pair_core = pair.feed_analytics(), pair.core_analytics()
    assert isinstance(pair_feed, CoupledMicrostripAnalytics)
    assert pair_feed.z_diff_ohms == pytest.approx(100.0, rel=0.02)
    assert isinstance(pair_core, DiffCoaxAnalytics) and 60.0 < pair_core.z_diff_ohms < 90.0

    path = via.tdr_path()
    names = ["Entry trace", "Entry transition", "Via core", "Exit transition", "Exit trace"]
    for config in (via, no_core, pair):
        assert [s.name for s in config.tdr_path()] == names
    # The path takes its velocities from the 2D solve, within a little of the formula.
    assert path[0].velocity_m_s == pytest.approx(feed.phase_velocity_m_s, rel=0.02)
    assert path[1].length_m == pytest.approx(via.pad_diameter_m / 2)
    assert path[2].length_m == pytest.approx(4.0 * MM)


def test_every_via_preset_is_matched() -> None:
    presets = ViaConfig.presets()
    assert len(presets) == 10
    # The names for type checkers are those that exist
    stub = Path(em_lab.__file__).parent / "_native" / "via_3d.pyi"
    literal = stub.read_text(encoding="utf-8").split("ViaPreset: TypeAlias = Literal[")[1]
    assert re.findall(r'"(\w+)"', literal.split("]")[0]) == list(presets)

    for name, preset in presets.items():
        assert ViaConfig.from_preset(name) == preset
        assert ViaConfig.from_preset(name.upper()) == preset  # type: ignore[arg-type]
        # Drilled through, as a cheap fab builds them; what the name says is what the via has
        assert preset.drill is None, name
        assert preset.is_differential == ("differential" in name), name
        assert (preset.backdrill_bottom is not None) == ("backdrilled" in name), name
        assert preset.return_via_positions(), name
    with pytest.raises(ValueError, match="2_layer_through_hole"):
        ViaConfig.from_preset("2-layer, through-hole")  # type: ignore[arg-type]


def test_via_layers_drill_and_stubs() -> None:
    two = ViaConfig.from_preset("2_layer_through_hole")
    assert [layer.kind for layer in two.stackup.layers][::2] == ["poured_signal", "poured_signal"]
    stub = ViaConfig.stub_6layer()
    assert (stub.entry_layer, stub.exit_layer, stub.drill, stub.via_kind) == (0, 4, None, "through")
    [long] = stub.stubs()
    assert long.side == "bottom" and long.length_m == pytest.approx(1.6 * MM)
    assert 18e9 < long.quarter_wave_hz < 26e9

    drilled = ViaConfig.backdrilled_6layer()
    common = Backdrill(diameter_m=drilled.drill_diameter_m + 0.2 * MM)
    assert drilled.backdrill_bottom == common and drilled.backdrill_top is None
    [short] = drilled.stubs()
    assert short.length_m == pytest.approx(common.residual_stub_m)
    with pytest.raises(ValueError, match="wider than the via's drill"):
        drilled.replace(backdrill_bottom=Backdrill(diameter_m=drilled.drill_diameter_m))
    with pytest.raises(TypeError, match="needs diameter_m"):
        Backdrill()  # type: ignore[call-arg]

    blind = stub.replace(drill=(0, 4))
    assert blind == ViaConfig.blind_6layer() and blind.via_kind == "blind" and blind.stubs() == []
    with pytest.raises(ValueError, match="reach both the entry and exit"):
        stub.replace(drill=(2, 4))
    with pytest.raises(ValueError, match="those are L0, L2, L4"):
        stub.replace(drill=(0, 5))


def test_a_pair_can_have_slots() -> None:
    pair = via_3d.ViaConfig.from_preset("4_layer_through_hole_differential")
    slotted = pair.replace(antipad_shape="slot")
    assert (pair.antipad_shape, slotted.antipad_shape) == ("round", "slot")
    assert "antipad_shape='slot'" in repr(slotted) and slotted != pair
    # Without the copper between the vias they have less capacitance
    round_ohms, slot_ohms = (via_25d.solve(via).tdr.z_ohms.min() for via in (pair, slotted))
    assert slot_ohms > round_ohms + 0.3
    with pytest.raises(ValueError, match="round"):
        pair.replace(antipad_shape="oval")  # type: ignore[arg-type]

    # On one layer only, or on all but one
    one = pair.with_layer(2, antipad_shape="slot")
    assert one.slot_layers() == [2] and one.antipad_shape == "round" and one.layers[2].antipad_shape == "slot"
    assert "ViaLayer(antipad_diameter_m=None, antipad_shape='slot'" in repr(one)
    assert slotted.with_layer(2, antipad_shape="round").slot_layers() == [
        layer for layer in slotted.slot_layers() if layer != 2
    ]
    assert one.with_layer(2, antipad_shape=None) == pair
    assert round_ohms < via_25d.solve(one).tdr.z_ohms.min() < slot_ohms
    with pytest.raises(ValueError, match="round"):
        pair.with_layer(2, antipad_shape="oval")  # type: ignore[arg-type]


def test_via_layers_have_antipads_and_pads_of_their_own() -> None:
    via = ViaConfig.stub_6layer()
    assert via.layers == {} and not via.has_pad(8) and via.has_pad(4)
    own = via.with_layer(8, antipad_diameter_m=1.3 * MM, pad=True)
    assert own.layers == {8: ViaLayer(antipad_diameter_m=1.3 * MM, pad=True)}
    assert own.antipad_diameter_at(8) == 1.3 * MM and own.has_pad(8)
    assert own.antipad_diameter_at(6) == via.antipad_diameter_m and not own.has_pad(6)
    assert via.replace(layers=own.layers) == own
    # What isn't given stays, and None is as all the others again
    pad_only = own.with_layer(8, antipad_diameter_m=None)
    assert pad_only.layers == {8: ViaLayer(pad=True)}
    assert pad_only.with_layer(8, pad=None) == via
    assert f"layers={own.layers}" in repr(own)

    # The search has the same limits for one layer, unless it is poured: its opening starts outside the pad
    assert via.param_bounds("antipad_diameter_m", layer=8) == via.param_bounds("exit_antipad_diameter_m")
    assert via.with_poured_feeds().param_bounds("antipad_diameter_m", layer=0)[0] > via.pad_diameter_m
    with pytest.raises(ValueError, match="layer 3 has no antipad"):
        via.param_bounds("antipad_diameter_m", layer=3)
    with pytest.raises(ValueError, match="same on all layers"):
        via.param_bounds("drill_diameter_m", layer=8)

    # A pad has its size on each layer too, once there is one
    small = own.with_layer(8, pad_diameter_m=0.5 * MM)
    assert small.pad_diameter_at(8) == 0.5 * MM and small.pad_diameter_at(4) == via.pad_diameter_m
    assert small.layers[8] == ViaLayer(antipad_diameter_m=1.3 * MM, pad=True, pad_diameter_m=0.5 * MM)
    assert small.with_layer(8, pad_diameter_m=None) == own
    assert via.with_size("pad_diameter_m", 0.5 * MM, layer=4).pad_diameter_at(4) == 0.5 * MM
    with pytest.raises(ValueError, match="layer 8 has no pad"):
        via.param_bounds("pad_diameter_m", layer=8)
    with pytest.raises(ValueError, match="pad on L4 must be at least"):
        via.with_layer(4, pad_diameter_m=0.1 * MM)

    # The pour's opening is the antipad of its layer
    poured = via.with_poured_feeds()
    assert poured.antipad_diameter_at(0) == pytest.approx(via.pad_diameter_m + 0.5 * MM)
    with pytest.raises(ValueError, match="pad on L0 touches the pour"):
        poured.with_layer(0, antipad_diameter_m=via.pad_diameter_m)
    with pytest.raises(ValueError, match="copper layers are L0, L2, L4"):
        via.with_layer(3, pad=True)
    with pytest.raises(TypeError, match="unexpected keyword argument 'gap_m'"):
        via.with_layer(8, gap_m=MM)  # type: ignore[call-arg]
    with pytest.raises(TypeError, match="with_layer"):
        via.replace(exit_antipad_diameter_m=MM)  # type: ignore[call-arg]
    with pytest.raises(TypeError, match="unused_pads"):
        via.replace(plane_pads=True)  # type: ignore[call-arg]


def test_the_copper_of_a_via_has_loss_in_25d() -> None:
    smooth = ViaConfig.from_preset("4_layer_through_hole")
    assert smooth.copper_roughness_m == 0.0 and ViaConfig().copper_roughness_m is None
    perfect, rough = (smooth.replace(copper_roughness_m=rz) for rz in (None, 3e-6))
    assert "copper_roughness_m=3e-6" in repr(rough) and "copper_roughness_m" not in repr(perfect)

    def s21_db(via: ViaConfig) -> float:
        results = via_25d.solve(via)
        return float(20 * np.log10(np.interp(10e9, results.freqs_hz, np.abs(results.s21))))

    lost = [s21_db(perfect) - s21_db(via) for via in (smooth, rough)]
    assert 0.07 < lost[0] < 0.14 and 1.3 < lost[1] / lost[0] < 2.2
    with pytest.raises(ValueError, match="roughness"):
        smooth.replace(copper_roughness_m=3e-3)


def test_via_takes_the_loss_of_its_stackup() -> None:
    via = coarse_via()
    lossy_stackup = via.stackup
    for index, layer in enumerate(via.stackup.layers):
        if not layer.is_copper:
            lossy_stackup = lossy_stackup.replace_layer(index, loss_tangent=DIELECTRIC_LOSS_TANGENT["FR-4"])
    lossy = via.replace(stackup=lossy_stackup)

    cells = [config.mesh()[1].loss_tangent for config in (via, lossy)]
    assert np.all(cells[0] == 0.0)
    assert cells[1].max() == pytest.approx(0.02)
    # The board, and not the air above and below it
    assert 0.1 < np.mean(cells[1] > 0.0199) < 0.9

    def s21_db(config: ViaConfig) -> float:
        results = via_25d.solve(config)
        return float(20.0 * np.log10(np.interp(10e9, results.freqs_hz, np.abs(results.s21))))

    assert 0.2 < s21_db(via) - s21_db(lossy) < 0.7

    with pytest.raises(ValueError, match="loss tangent"):
        via.replace(stackup=via.stackup.replace_layer(1, loss_tangent=0.6))


def test_via_return_ring_pour_and_fence() -> None:
    via = ViaConfig.through_hole_4layer()
    ring = via.return_vias
    assert ring == ReturnViaRing() and (ring.count, ring.angles_deg, ring.mirror) == (6, None, True)
    assert ring.via == GroundVia(diameter_m=0.3 * MM) and ring.via.span is None
    placed = via.return_via_angles_deg()
    assert len(placed) == 6 and len(via.return_via_positions()) == 6
    # Automatic placement keeps the through holes off the entry trace (along +x) and the exit one.
    assert all(min(abs(a), abs(a - 180.0), abs(a - 360.0)) > 20.0 for a in placed)

    pour = via.pour
    assert pour is not None and pour.fence == StitchingFence()
    assert (pour.fence.per_wavelength, pour.fence.freq_hz, pour.fence.pitch_m) == (20.0, 10e9, None)
    assert pour.fence.via.shape == "square" and not pour.fence.snapped
    pitch = via.fence_pitch_m()
    assert pitch is not None and pitch <= 3e8 / (10e9 * 4.4**0.5) / 20 * 1.0001
    assert len(via.fence_positions()) >= 8

    fixed = pour.fence.replace(pitch_m=1.0 * MM)
    assert (fixed.pitch_m, fixed.per_wavelength) == (1.0 * MM, None)
    assert via.replace(pour=pour.replace(fence=fixed)).fence_pitch_m() == pytest.approx(1.0 * MM)
    emi = fixed.replace(per_wavelength=10.0)
    assert (emi.pitch_m, emi.per_wavelength, emi.freq_hz) == (None, 10.0, 10e9)

    manual = ring.replace(angles_deg=[90.0, 270.0])
    assert (manual.count, manual.angles_deg) == (2, [90.0, 270.0])
    assert via.replace(return_vias=manual).return_via_angles_deg() == [90.0, 270.0]
    with pytest.raises(ValueError, match="return via at 0"):
        via.replace(return_vias=ring.replace(angles_deg=[0.0, 90.0], mirror=False))
    with pytest.raises(TypeError, match="count or angles_deg"):
        ReturnViaRing(count=4, angles_deg=[0.0])
    with pytest.raises(ValueError, match="'round' or 'square'"):
        GroundVia(shape="hexagon")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="not both"):
        StitchingFence(pitch_m=MM, freq_hz=5e9)
    with pytest.raises(ValueError, match="no room"):
        via.replace(pour=pour.replace(fence=StitchingFence(pitch_m=0.2 * MM)))
    assert "ReturnViaRing(distance_m=0.00115" in repr(via)


def test_via_feeds_are_solved_in_2d() -> None:
    bare = coarse_via()
    poured = bare.replace(pour=CoplanarPour(trace_gap_m=0.25 * MM)).with_poured_feeds()
    solved = poured.feed_solution("entry")
    # The coplanar ground lowers the impedance, so the 50 ohm trace comes out narrower.
    assert solved.z_ohms == pytest.approx(50.0, abs=0.5)
    assert solved.width_m < 0.95 * bare.feed_solution().width_m
    assert poured.trace_width_m == solved.width_m
    assert poured.feed_solution("exit").width_m == pytest.approx(solved.width_m, rel=1e-6)
    fixed = bare.replace(trace_width_m=0.5 * MM).feed_solution()
    assert fixed.width_m == 0.5 * MM and fixed.z_ohms > 55.0
    with pytest.raises(ValueError, match="'entry' or 'exit'"):
        bare.feed_solution("middle")  # type: ignore[arg-type]


def test_via_run_returns_tdr_core_impedance_and_sparams(context: gpu.GpuContext) -> None:
    via = coarse_via()
    run = Via3dSimulation(context.stream(), via)
    run.step(64)
    assert (run.results().tdr, run.results().s11, run.results().complete) == (None, None, False)
    results = run.run()
    assert results.complete and results.tdr is not None and results.tdr.distance_m is not None
    assert len(results.tdr.regions) == 5 and results.tdr.overall is not None
    assert results.tdr.overall.end_m == pytest.approx(10 * MM)
    assert results.tdr.regions[0].mean_ohms == pytest.approx(50.0, rel=0.15)
    assert results.freqs_hz is not None and results.s11 is not None and results.s21 is not None
    low = results.freqs_hz < 3e9
    power = np.abs(results.s11[low]) ** 2 + np.abs(results.s21[low]) ** 2
    assert low.sum() >= 3 and (power > 0.8).all() and (power < 1.05).all()
    assert results.z_ref_ohms == 50.0

    # The same trace from the recorded waves with the general helper
    tdr = rf_math.tdr_profile(
        results.incident,
        results.reflected,
        results.dt_s,
        via.port_ohms,
        t0_s=-results.time_s[0],
        path=via.tdr_path(),
    )
    np.testing.assert_allclose(tdr.z_ohms, results.tdr.z_ohms, rtol=1e-12)
    assert tdr.regions[2].mean_ohms == pytest.approx(results.tdr.regions[2].mean_ohms, rel=1e-9)


def test_both_via_solvers_follow_the_layers(context: gpu.GpuContext) -> None:
    def core_ohms(tdr: TdrProfile | None) -> float:
        assert tdr is not None
        return tdr.regions[2].mean_ohms

    # A smaller antipad and a pad on one plane, and then on both, add capacitance to the core
    alike = coarse_via()
    one = alike.with_layer(2, antipad_diameter_m=MM, pad=True)
    both = one.with_layer(4, antipad_diameter_m=MM, pad=True)
    vias = (alike, one, both)
    in_25d = [core_ohms(via_25d.solve(via).tdr) for via in vias]
    in_3d = [core_ohms(via_3d.simulate(context, via).tdr) for via in vias]
    for ohms in (in_25d, in_3d):
        assert ohms[0] - 1.0 > ohms[1] and ohms[1] - 0.3 > ohms[2], (in_25d, in_3d)
        assert ohms[0] - 3.0 > ohms[2], (in_25d, in_3d)


def test_via_optimiser_returns_the_best_design_and_its_results(context: gpu.GpuContext) -> None:
    def error_ohms(results: Via3dResults) -> float:
        assert results.tdr is not None
        return max(abs(region.mean_ohms - 50.0) for region in results.tdr.regions)

    via = coarse_via()
    best, results = via_3d.optimise(context, via, target_ohms=50.0, max_runs=3)
    assert results.complete and best != via
    assert (best.port_ohms, best.resolution_m, best.stackup) == (50.0, via.resolution_m, via.stackup)
    assert error_ohms(results) < error_ohms(via_3d.simulate(context, via))

    # The results are those of the design returned
    again = via_3d.simulate(context, best)
    assert again.tdr is not None and results.tdr is not None
    np.testing.assert_allclose(again.tdr.z_ohms, results.tdr.z_ohms, rtol=1e-6)

    with pytest.raises(ValueError, match="target impedance must be finite and positive"):
        via_3d.optimise(context, via, target_ohms=-1.0)

    # Only the antipad of one plane
    tuned, _ = via_3d.optimise(context, via, tune=[("antipad_diameter_m", 2)], max_runs=2)
    assert set(tuned.layers) <= {2} and tuned.antipad_diameter_m == via.antipad_diameter_m
    assert tuned.return_vias == via.return_vias and tuned.trace_width_m == via.trace_width_m


def test_a_via_can_be_simulated_with_a_changed_scene(context: gpu.GpuContext) -> None:
    via = coarse_via()
    as_drawn = via_3d.simulate(context, via)
    scene = via.build()
    by_hand = via_3d.simulate(context, via, scene=scene)
    assert as_drawn.tdr is not None and by_hand.tdr is not None
    np.testing.assert_array_equal(by_hand.tdr.z_ohms, as_drawn.tdr.z_ohms)

    trace = next(id for id in scene.shape_ids() if scene.label_of(id) == "trace_top")
    (x0, y0, z), (x1, y1, _) = scene.bounds_of(trace)  # type: ignore[misc]
    patch = Shape.sheet_xy(z, (x1 - 1.5 * MM, x1 - 0.5 * MM), (y0 - 0.6 * MM, y1 + 0.6 * MM))
    scene.add(Material.pec(), patch)
    patched = via_3d.simulate(context, via, scene=scene).tdr
    assert patched is not None
    assert patched.regions[0].min_ohms < 0.9 * as_drawn.tdr.regions[0].min_ohms


# em_lab.antenna_3d ---------------------------------------------------------------------------


def coarse_patch() -> PatchConfig:
    return PatchConfig(resolution_m=0.45 * MM)


def coarse_inverted_f() -> InvertedFConfig:
    return InvertedFConfig(resolution_m=1.5 * MM, edge_cell_m=0.4 * MM)


@pytest.mark.parametrize("kind", [PatchConfig, InvertedFConfig, SlotConfig])
def test_antenna_presets_mesh_and_can_be_written_down(
    kind: type[PatchConfig] | type[InvertedFConfig] | type[SlotConfig],
) -> None:
    presets = kind.presets()
    assert kind() == presets[0] and len(presets) == {PatchConfig: 1, InvertedFConfig: 4, SlotConfig: 2}[kind]
    for antenna in presets:
        assert eval(repr(antenna), vars(antenna_3d)) == antenna
        scene, discrete, report = antenna.mesh()
        assert report.grid.size == discrete.size
        labels = {scene.label_of(id) for id in scene.feature_ids()}
        assert {antenna_3d.PORT_LABEL, antenna_3d.FAR_FIELD_LABEL} <= labels
        settings = antenna.run_settings()
        assert eval(repr(settings), vars(antenna_3d)) == settings
        assert settings.f_max_hz == antenna.f_max_hz and settings.run_duration_s == antenna.run_duration_s


def test_antenna_configs_are_checked() -> None:
    patch = PatchConfig.rogers_10ghz()
    assert patch.estimated_resonance_hz == pytest.approx(10.6e9, rel=0.01)
    assert 0.9 < patch.estimated_efficiency < 1.0 and patch.feed_z0_ohms == pytest.approx(50.0, abs=2.0)
    assert patch.replace(copper_roughness_m=None).copper_roughness_m is None
    with pytest.raises(ValueError, match="length of the patch"):
        patch.replace(patch_length_m=-1.0)
    with pytest.raises(TypeError, match="unexpected keyword argument 'patch_size'"):
        patch.replace(patch_size=1.0)  # type: ignore[call-arg]

    straight = InvertedFConfig.bluetooth()
    assert straight.shape == StraightArm() and straight.board_length_m > straight.ground_length_m
    folded = straight.replace(shape=MeanderedArm(folds=1))
    assert isinstance(folded.shape, MeanderedArm) and folded.shape.folds == 1
    assert InvertedFConfig.ti_cc2430db().shape == "ti_swru120"
    with pytest.raises(ValueError, match="a shape is a StraightArm, a MeanderedArm or 'ti_swru120', not 'f'"):
        straight.replace(shape="f")  # type: ignore[arg-type]
    # An arm is checked with the board it is on
    with pytest.raises(ValueError):
        straight.replace(shape=StraightArm(arm_length_m=2.0 * straight.board_width_m))

    slot = SlotConfig.bluetooth()
    assert slot.feed == SlotMicrostrip() and slot.replace(feed=None).feed is None
    assert SlotConfig.bare_plate_10ghz().half_wave_hz == pytest.approx(10.0e9, rel=0.01)
    faster = slot.with_target_hz(2.0 * slot.target_hz)
    assert faster.f_max_hz == 2.0 * slot.f_max_hz and faster.run_duration_s == 0.5 * slot.run_duration_s
    assert faster.slot_length_m == slot.slot_length_m


def test_an_antenna_has_a_match_and_a_far_field(context: gpu.GpuContext) -> None:
    results = antenna_3d.simulate(context, coarse_inverted_f())
    assert results.complete and results.was_long_enough
    resonance, far = results.resonance, results.far_field
    assert resonance is not None and far is not None
    assert resonance.freq_hz == pytest.approx(2.44e9, rel=0.03)

    at = int(np.argmin(results.s11_db))
    assert results.freqs_hz[at] == resonance.freq_hz and results.s11_db[at] == resonance.s11_db < -10.0
    z = results.z_in_ohms
    np.testing.assert_allclose(results.s11, (z - results.z_ref_ohms) / (z + results.z_ref_ohms), atol=1e-9)
    match = results.match_at(resonance.freq_hz)
    assert match is not None and match[1] == pytest.approx(complex(z[at]))
    assert results.match_at(1e9) is None
    assert resonance.band_hz is not None and resonance.bandwidth_hz is not None
    assert resonance.bandwidth_hz == resonance.band_hz[1] - resonance.band_hz[0] > 0.0
    worst = results.worst_s11_db(*resonance.band_hz)
    assert worst is not None and worst == pytest.approx(-10.0, abs=0.1)

    power = far.power
    assert power.radiated < power.accepted < power.available
    assert far.efficiency == pytest.approx(power.radiated / power.accepted)
    assert 0.85 < far.efficiency < 1.0  # the board has loss
    assert far.gain_dbi == pytest.approx(far.directivity_dbi + 10.0 * np.log10(far.efficiency))
    assert far.realized_gain_dbi == pytest.approx(far.gain_dbi + 10.0 * np.log10(power.accepted / power.available))
    assert far.sphere.directivity_dbi.size == np.prod(far.sphere_shape)
    assert far.sphere.directivity_dbi.max() == pytest.approx(far.directivity_dbi)
    assert far.xz_plane.directivity_dbi.shape == far.yz_plane.directivity_dbi.shape == (1, 361)


def test_an_antenna_can_be_looked_at_during_its_run(context: gpu.GpuContext) -> None:
    patch = coarse_patch()
    whole = antenna_3d.simulate(context, patch)
    run = AntennaSimulation(context.stream(), patch)
    assert run.config == patch and run.results().resonance is None
    run.step(run.total_steps // 2)
    so_far = run.evaluate()
    assert not so_far.complete and so_far.s11_drift is None and so_far.was_long_enough is None
    assert len(so_far.port_voltage_v) == run.simulation.current_step == run.total_steps // 2
    assert so_far.far_field is not None and so_far.far_field.directivity_dbi > 5.0
    cut = run.simulation.eval_ntff_phi_cut(run.far_field_box, 0.0, n_theta=91).wait()
    assert cut.directivity_dbi.shape[-1] == 91

    # Looking at it changes nothing
    results = run.run()
    np.testing.assert_array_equal(results.port_voltage_v, whole.port_voltage_v)
    np.testing.assert_array_equal(results.s11, whole.s11)
    assert results.far_field is not None and whole.far_field is not None
    assert results.far_field.gain_dbi == pytest.approx(whole.far_field.gain_dbi, abs=1e-6)
    assert all(width is not None and 40.0 < width < 110.0 for width in results.far_field.beamwidths_deg)
    run.reset()
    assert run.simulation.current_step == 0 and run.results().far_field is None


def test_an_antenna_can_be_simulated_with_a_changed_scene(context: gpu.GpuContext) -> None:
    antenna = coarse_inverted_f()

    def resonance_hz(scene: ContinuousScene) -> float:
        resonance = antenna_3d.simulate(context, antenna, scene=scene).resonance
        assert resonance is not None
        return resonance.freq_hz

    scene = antenna.build()
    alone = resonance_hz(scene)
    (x0, y0, _), (x1, y1, z1) = scene.bounds()
    scene.add(Material.dielectric("case", 3.0), Shape.cuboid((x0, y0, z1 + 1 * MM), (x1, y1, z1 + 2 * MM)))
    assert 0.94 * alone < resonance_hz(scene) < 0.99 * alone


def test_tuning_moves_the_resonance_to_the_target(context: gpu.GpuContext) -> None:
    base = coarse_inverted_f().replace(target_hz=2.3e9)
    tuned, results = antenna_3d.tune(context, base)
    assert results.resonance is not None and results.resonance.freq_hz == pytest.approx(2.3e9, rel=0.004)
    assert isinstance(tuned.shape, StraightArm) and isinstance(base.shape, StraightArm)
    assert tuned.shape.arm_length_m > base.shape.arm_length_m
    assert tuned.replace(shape=base.shape) == base
    with pytest.raises(ValueError, match="none to change"):
        antenna_3d.tune(context, InvertedFConfig.ti_cc2430db())


class Dipole:
    """A strip in air with a port in its middle, along x. `em_lab` doesn't know it."""

    def __init__(self, length_m: float, far_field_label: str = antenna_3d.FAR_FIELD_LABEL) -> None:
        self.length_m = length_m
        self.half_wave_hz = rf_math.C0_SI / (2.0 * length_m)
        self.far_field_label = far_field_label

    def build(self) -> ContinuousScene:
        end, half = self.length_m / 2, 0.5 * MM
        scene = ContinuousScene()
        for side in ((-end, -half), (half, end)):
            scene.add(Material.pec(), Shape.sheet_xy(0.0, side, (-half, half)))
        port = scene.add_port(((-half, -half, 0.0), (half, half, 0.0)), "x", impedance_ohms=73.0)
        scene.label(port, antenna_3d.PORT_LABEL)
        box = scene.add_far_field(2, (np.linspace(0.8, 1.1, 16) * self.half_wave_hz).tolist())
        scene.label(box, self.far_field_label)
        return scene

    def mesher(self) -> Mesher:
        return Mesher.rf_band(0.8 * self.half_wave_hz, 1.6 * self.half_wave_hz).resolution(1.0 * MM)

    def run_settings(self) -> AntennaRunSettings:
        return AntennaRunSettings(
            f_max_hz=1.6 * self.half_wave_hz,
            run_duration_s=12.0 / self.half_wave_hz,
            band_hz=(0.6 * self.half_wave_hz, 1.4 * self.half_wave_hz),
            expected_resonance_hz=0.95 * self.half_wave_hz,
        )


def test_an_antenna_drawn_in_python_is_measured_like_the_others(context: gpu.GpuContext) -> None:
    """Textbooks give a thin dipole 73 ohm and 2.15 dBi."""
    dipole = Dipole(40 * MM)
    run = AntennaSimulation(context.stream(), dipole)
    assert run.config is dipole
    results = run.run()
    resonance, far = results.resonance, results.far_field
    assert resonance is not None and far is not None and results.z_ref_ohms == 73.0
    assert 0.88 < resonance.freq_hz / dipole.half_wave_hz < 0.98
    match = results.match_at(resonance.freq_hz)
    assert match is not None and match[1].real == pytest.approx(73.0, abs=8.0)
    assert far.directivity_dbi == pytest.approx(2.15, abs=0.15)
    assert far.efficiency == pytest.approx(1.0, abs=0.01)


def test_antennas_that_cant_be_measured_are_refused(context: gpu.GpuContext) -> None:
    settings = Dipole(40 * MM).run_settings()
    assert settings.resonance_range_hz == settings.band_hz
    with pytest.raises(ValueError, match="band must end above its start"):
        AntennaRunSettings(
            f_max_hz=settings.f_max_hz,
            run_duration_s=settings.run_duration_s,
            band_hz=(3e9, 2e9),
            expected_resonance_hz=2.5e9,
        )
    with pytest.raises(TypeError, match=r"an antenna needs the method build\(\), which int doesn't have"):
        antenna_3d.simulate(context, 3)  # type: ignore[arg-type]
    with pytest.raises(RuntimeError, match=antenna_3d.FAR_FIELD_LABEL):
        antenna_3d.simulate(context, Dipole(40 * MM, far_field_label="box"))


# em_lab.phased_array_3d ----------------------------------------------------------------------


def coarse_array() -> PhasedArrayConfig:
    return PhasedArrayConfig(nx_elements=3, ny_elements=1, resolution_m=1.5 * MM)


def test_array_config_is_checked() -> None:
    array = coarse_array()
    assert array.taper == "uniform" and array.spacing_m == pytest.approx(15 * MM, rel=1e-3)
    assert array.replace(taper="binomial").taper == "binomial"
    assert len(PhasedArrayConfig.presets()) == 6
    with pytest.raises(ValueError, match="steer_theta_deg"):
        array.replace(steer_theta_deg=80.0)
    with pytest.raises(ValueError, match="'uniform' or 'binomial'"):
        array.replace(taper="hann")  # type: ignore[arg-type]
    theta = np.radians([0.0, 30.0, 60.0])
    pattern = array.replace(steer_theta_deg=30.0).analytical_pattern_dbi(theta, np.zeros(3), 7.0)
    assert pattern.argmax() == 1 and pattern[1] == pytest.approx(7.0)
    with pytest.raises(ValueError, match="same length"):
        array.analytical_pattern_dbi(theta, np.zeros(2))


def test_the_beam_follows_steer(context: gpu.GpuContext) -> None:
    run = PhasedArraySimulation(context.stream(), coarse_array())
    with pytest.raises(RuntimeError, match="run some steps first"):
        run.evaluate()
    broadside = run.run()
    assert abs(broadside.theta_peak_deg) < 8.0
    assert broadside.d_max_dbi > 5.0 and broadside.elevation_corr > 0.9
    assert 0.0 < broadside.elevation_rms_error_db < 3.0
    np.testing.assert_allclose(broadside.elevation_deg, np.arange(-90.0, 91.0), atol=1e-9)
    assert broadside.sphere.directivity_dbi.size == np.prod(broadside.sphere_shape)
    assert run.simulation.current_step == run.steps_in(phased_array_3d.DEFAULT_TOTAL_CYCLES)

    with pytest.raises(ValueError, match="steer_theta_deg"):
        run.steer(theta_deg=75.0)
    run.steer(theta_deg=25.0)
    assert (run.config.steer_theta_deg, run.config.taper) == (25.0, "uniform")
    run.reset()
    run.step(run.steps_in(12.0))
    steered = run.evaluate()
    assert steered.theta_peak_deg == pytest.approx(25.0, abs=10.0)
    cut = run.simulation.eval_ntff_phi_cut(run.far_field, 0.0, n_theta=91).wait()
    assert cut.directivity_dbi.shape[-1] == 91


def test_an_array_can_be_simulated_with_a_changed_scene(context: gpu.GpuContext) -> None:
    array = coarse_array()

    def directivity(scene: ContinuousScene | None) -> np.ndarray:
        run = PhasedArraySimulation(context.stream(), array, scene=scene)
        run.step(run.steps_in(4.0))
        return run.evaluate().sphere.directivity_dbi

    scene = array.build()
    as_drawn = directivity(None)
    np.testing.assert_array_equal(directivity(scene), as_drawn)
    # A metal plate above the array turns the beam away from broadside
    (x0, y0, _), (x1, y1, z1) = scene.bounds()
    scene.add(Material.pec(), Shape.sheet_xy(z1 + 5 * MM, (x0, x1), (y0, y1)))
    covered = directivity(scene)
    assert np.abs(covered - as_drawn).max() > 1.0


def test_meshing_a_via_needs_no_gpu_stream() -> None:
    pair = ViaConfig.diff_coax_4layer().replace(resolution_m=0.2 * MM)
    scene, discrete, report = pair.mesh()
    assert discrete.num_ports == 4 and report.grid.size == discrete.size
    assert "port1_p" in {scene.label_of(id) for id in scene.feature_ids()}
