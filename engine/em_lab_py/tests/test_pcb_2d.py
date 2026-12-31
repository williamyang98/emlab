"""The 2D / 2.5D PCB designs: `em_lab.pcb_stackup`, `em_lab.line_design`, `em_lab.transmission_line_2d` and
`em_lab.via_25d`.
"""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import re

import numpy as np
import pytest

import em_lab
from em_lab import pcb_import, profiler, transmission_line_2d, via_25d
from em_lab.electrostatic_2d import Shape2d
from em_lab.line_design import CoplanarGuard, LineConfig, Settings2d
from em_lab.pcb_stackup import COPPER_OZ_M, DIELECTRIC_EPSILON_R, PcbStackup, StackupLayer
from em_lab.rf_math import (
    C0_SI,
    CoupledMicrostripAnalytics,
    MicrostripAnalytics,
    StriplineAnalytics,
    microstrip_hammerstad_jensen,
)
from em_lab.via_25d import Via25dConfig
from em_lab.via_3d import ViaConfig

MM = 1e-3


# em_lab.pcb_stackup --------------------------------------------------------------------------


def test_stackup_layers_and_queries() -> None:
    stackup = PcbStackup.standard_4layer(0.2 * MM, 4.2, 1.0 * MM, 4.4, COPPER_OZ_M)
    kinds = [layer.kind for layer in stackup.layers]
    assert kinds[:4] == ["signal", "dielectric", "plane", "dielectric"]
    assert kinds[::-1] == kinds and len(stackup) == 7
    assert stackup.signal_layer_indices() == [0, 6]
    assert stackup.plane_layer_indices() == [2, 4]
    assert (stackup.nearest_plane_below(0), stackup.nearest_plane_above(0)) == (2, None)
    assert (stackup.nearest_plane_below(99), stackup.nearest_plane_above(99)) == (None, 4)
    assert stackup.total_thickness_m == pytest.approx(1.4 * MM + 4 * COPPER_OZ_M)
    assert stackup.z_spans_from_bottom()[-1] == (0.0, COPPER_OZ_M)
    assert stackup.max_epsilon_r == 4.4

    span = stackup.dielectric_between(0, 4)
    assert span is not None
    assert (span.layer_count, span.is_homogeneous, span.max_er) == (2, False, 4.4)
    assert span.effective_er == pytest.approx(1.2 / (0.2 / 4.2 + 1.0 / 4.4), rel=1e-6)
    assert stackup.dielectric_between(4, 0) is None


def test_stackup_is_immutable_and_checked() -> None:
    bare = PcbStackup.microstrip_2layer(0.8 * MM, 4.4, COPPER_OZ_M)
    thin = bare.replace_layer(1, thickness_m=0.4 * MM, epsilon_r=DIELECTRIC_EPSILON_R["RO4350B"])
    assert (bare.layers[1].thickness_m, thin.layers[1].thickness_m) == (0.8 * MM, 0.4 * MM)
    assert thin.layers[1].epsilon_r == 3.48
    assert bare == PcbStackup(bare.layers) and bare != thin
    assert bare.with_copper_thickness(0.0).layers[0].thickness_m == 0.0

    mask = StackupLayer.dielectric("Mask", 25e-6, 3.5, solder_mask=True)
    lossy = mask.replace(loss_tangent=0.025)
    assert (mask.loss_tangent, lossy.loss_tangent) == (None, 0.025)
    assert lossy == StackupLayer.dielectric("Mask", 25e-6, 3.5, solder_mask=True, loss_tangent=0.025)
    assert "loss_tangent=0.025" in repr(lossy)
    covered = PcbStackup([mask, *bare.layers])
    assert covered.layers[0].kind == "solder_mask" and covered.layers[0].material == "Mask"
    coverlay = covered.coverlay_above(1)
    assert coverlay is not None and coverlay.total_thickness_m == 25e-6

    with pytest.raises(ValueError, match="only allowed on top or bottom"):
        PcbStackup([bare.layers[0], mask, bare.layers[2]])
    with pytest.raises(ValueError, match="cannot be directly adjacent"):
        PcbStackup([bare.layers[0], bare.layers[2]])
    with pytest.raises(ValueError, match="thickness must be positive"):
        bare.replace_layer(1, thickness_m=-1.0)
    with pytest.raises(ValueError, match="copper layer 'Signal' has no epsilon_r"):
        bare.replace_layer(0, epsilon_r=4.0)
    with pytest.raises(IndexError, match="layer 3 of 3"):
        bare.replace_layer(3, thickness_m=MM)
    with pytest.raises(TypeError, match="unexpected keyword argument 'height'"):
        bare.layers[1].replace(height=MM)  # type: ignore[call-arg]


# em_lab.line_design and em_lab.transmission_line_2d --------------------------------------------


def test_microstrip_and_stripline_match_their_formulas() -> None:
    microstrip = LineConfig()
    reference = microstrip.analytics()
    assert isinstance(reference, MicrostripAnalytics)
    tem = transmission_line_2d.solve(microstrip).tem
    assert tem.z0_ohms == pytest.approx(reference.z0_ohms, rel=0.06)
    assert tem.eps_eff == pytest.approx(reference.eps_eff, rel=0.06)

    stripline = LineConfig.from_preset("stripline_single")
    stripline = stripline.replace(etch_angle_deg=90.0)
    line = stripline.analytics()
    assert isinstance(line, StriplineAnalytics)
    tem = transmission_line_2d.solve(stripline).tem
    assert tem.z0_ohms == pytest.approx(line.z0_ohms, rel=0.06)
    assert tem.eps_eff == pytest.approx(4.4, abs=0.02)


def test_differential_pair_results_hold_both_modes_and_the_geometry() -> None:
    config = LineConfig(width_m=1.1 * MM, gap_m=0.8 * MM)
    reference = config.analytics()
    assert isinstance(reference, CoupledMicrostripAnalytics)
    result = transmission_line_2d.solve(config)
    tem = result.tem
    assert tem.z0_ohms is None
    assert tem.z_diff_ohms == pytest.approx(reference.z_diff_ohms, rel=0.06)
    assert tem.z_common_ohms == pytest.approx(reference.z_common_ohms, rel=0.06)
    assert tem.z0_odd_ohms is not None and tem.z0_even_ohms is not None
    assert tem.z0_odd_ohms < tem.z0_even_ohms
    assert tem.capacitance.nets == ["sig_p", "sig_n"] and tem.capacitance.reference == "gnd"
    c = tem.capacitance.matrix
    assert c[0, 0] > 0.0 > c[0, 1] and c[0, 0] == pytest.approx(c[1, 1], rel=1e-6)

    assert result.scene.nets == ["gnd", "sig_p", "sig_n"]
    assert result.discrete.nets == result.scene.nets
    assert result.mesh.warnings == []
    assert list(result.solutions) == ["differential", "common"]
    differential = result.solutions["differential"].voltage
    np.testing.assert_allclose(differential[result.discrete.net_mask("sig_n")], -0.5)
    np.testing.assert_allclose(differential, -differential[:, ::-1], atol=1e-6)


def test_line_config_replaces_fields_without_changing_the_original() -> None:
    line = LineConfig(width_m=1.2 * MM)
    assert line.gap_m is None and not line.is_coupled
    assert (line.etch_angle_deg, line.top_width_m) == (90.0, 1.2 * MM)
    pair = line.replace(gap_m=0.3 * MM, width_m=0.9 * MM, label="pair")
    assert pair.is_coupled and pair.label == "pair"
    assert (pair.width_m, pair.gap_m) == (0.9 * MM, 0.3 * MM)
    assert line == LineConfig(width_m=1.2 * MM)
    assert pair.replace(gap_m=None).gap_m is None

    etched = line.replace(etch_angle_deg=45.0)
    assert etched.top_width_m == pytest.approx(1.2 * MM - 2 * COPPER_OZ_M)
    etched = etched.replace(top_width_m=1.1 * MM)
    assert etched.etch_angle_deg == pytest.approx(math.degrees(math.atan2(35, 50)))

    # A coplanar guard has no formula, and neither does a covered microstrip
    guarded = line.replace(coplanar_guard=CoplanarGuard(0.25 * MM))
    assert guarded.coplanar_guard == CoplanarGuard(0.25 * MM, None)
    assert guarded.analytics() is None and guarded.replace(coplanar_guard=None) == line
    covered = PcbStackup.microstrip_2layer(0.8 * MM, 4.4, COPPER_OZ_M, coverlay=(25e-6, 3.5))
    assert line.replace(stackup=covered).analytics() is None

    # The trace moves to a signal layer of the new stackup, unless its layer still is one
    assert line.replace(stackup=covered).signal_layer_index == 1
    board = PcbStackup.standard_6layer(COPPER_OZ_M)
    assert line.replace(stackup=board).signal_layer_index == 0
    inner = line.replace(stackup=board, signal_layer_index=4)
    assert isinstance(inner.analytics(), StriplineAnalytics)
    assert inner.replace(width_m=0.2 * MM).signal_layer_index == 4


def test_broadside_lines() -> None:
    line = LineConfig(width_m=0.6 * MM)
    broadside = line.to_broadside()
    assert (line.broadside_offset_m, broadside.broadside_offset_m) == (None, 0.0)
    assert broadside.is_coupled and broadside.gap_m is None and broadside.analytics() is None
    # No ground, so the two nets only return each other's current
    tem = transmission_line_2d.solve(broadside).tem
    assert tem.z0_even_ohms is None and tem.z_common_ohms is None
    assert tem.z_diff_ohms is not None
    apart = transmission_line_2d.solve(broadside.replace(broadside_offset_m=MM)).tem
    assert apart.z_diff_ohms is not None and apart.z_diff_ohms > tem.z_diff_ohms

    # Built by hand, a side without a plane gets as much air as there is beside the traces
    by_hand = line.replace(stackup=broadside.stackup, broadside_offset_m=0.0)
    assert by_hand == broadside
    mirrored = broadside.replace(gap_m=0.3 * MM)
    tem = transmission_line_2d.solve(mirrored).tem
    assert tem.capacitance.nets == ["sig_p", "sig_n"]
    with pytest.raises(ValueError, match=r"need two signal layers \(got 1\)"):
        line.replace(broadside_offset_m=0.0)


def test_broadside_scenes() -> None:
    line = LineConfig(
        stackup=PcbStackup.stripline_3layer(0.2 * MM, 4.0, 0.15 * MM, 3.0, 35e-6),
        width_m=0.1 * MM,
        gap_m=0.08 * MM,
        coplanar_guard=CoplanarGuard(0.12 * MM, 0.2 * MM),
    )
    broadside = line.to_broadside(0.06 * MM)
    assert broadside.stackup.broadside_layers() == (2, 4)
    assert broadside.signal_layer_index == 2 and broadside.has_ground
    scene = transmission_line_2d.build(broadside)
    # Polarities face their opposite across the core, and the lower layer is moved to the right
    upper, lower = 0.4 * MM, 0.17 * MM
    for x, net, opposite in [
        (-0.36, "gnd", "gnd"),
        (-0.09, "sig_p", "sig_n"),
        (0.09, "sig_n", "sig_p"),
        (0.36, "gnd", "gnd"),
    ]:
        assert scene.net_at(((x - 0.03) * MM, upper)) == net
        assert scene.net_at(((x + 0.03) * MM, lower)) == opposite
    assert [scene.epsilon_r_at((MM, y * MM)) for y in (0.1, 0.3, 0.5)] == [3.0, 4.0, 3.0]
    tem = transmission_line_2d.solve(broadside).tem
    assert tem.z_common_ohms is not None and tem.z_diff_ohms is not None

    single = broadside.without_broadside()
    assert single.broadside_offset_m is None and single.gap_m == line.gap_m
    assert transmission_line_2d.solve(single).tem.z_diff_ohms == pytest.approx(
        transmission_line_2d.solve(line).tem.z_diff_ohms, rel=2e-3
    )
    assert not LineConfig().to_broadside().has_ground
    with pytest.raises(ValueError, match="no ground between them"):
        PcbStackup.standard_4layer(0.2 * MM, 4.2, 0.8 * MM, 4.4, COPPER_OZ_M).broadside_layers()


def test_every_preset_is_matched() -> None:
    presets = LineConfig.presets()
    assert len(presets) == 17
    # The names for type checkers are those that exist
    stub = Path(em_lab.__file__).parent / "_native" / "line_design.pyi"
    literal = stub.read_text(encoding="utf-8").split("LinePreset: TypeAlias = Literal[")[1]
    assert re.findall(r'"(\w+)"', literal.split("]")[0]) == list(presets)

    for name, preset in presets.items():
        assert LineConfig.from_preset(name) == preset
        assert preset.label.lower().replace(" ", "_") == name
        result = transmission_line_2d.solve(preset)
        assert result.mesh.warnings == []
        # Each net of a mirrored pair has two traces
        target = 100.0 if preset.is_coupled and "mirrored" not in name else 50.0
        z0 = result.tem.z_diff_ohms if preset.is_coupled else result.tem.z0_ohms
        assert z0 == pytest.approx(target, rel=0.01), name
    with pytest.raises(ValueError, match="Invalid preset 'microstrip': expected one of 'microstrip_s"):
        LineConfig.from_preset("microstrip")  # type: ignore[arg-type]


def test_a_line_loses_in_its_dielectrics_and_its_copper() -> None:
    config = LineConfig.from_preset("stripline_differential")
    assert config.copper_roughness_m == 0.0 and LineConfig().copper_roughness_m is None
    results = transmission_line_2d.solve(config)
    # All of the field is in the FR-4
    assert results.loss_tangent == pytest.approx(0.02, rel=1e-4)
    assert results.squares_per_m is not None and results.squares_per_m > 0.0

    freqs_hz = np.array([1e9, 10e9])
    smooth = transmission_line_2d.loss(config, results, freqs_hz)
    np.testing.assert_array_equal(smooth.freqs_hz, freqs_hz)
    exact = 20.0 / math.log(10.0) * math.pi * 10e9 * math.sqrt(4.4) * 0.02 / C0_SI
    assert smooth.dielectric_db_per_m[1] == pytest.approx(exact, rel=2e-3)
    # The skin effect alone goes with the square root of the frequency
    assert smooth.copper_db_per_m[1] / smooth.copper_db_per_m[0] == pytest.approx(math.sqrt(10.0), rel=0.05)
    np.testing.assert_allclose(smooth.total_db_per_m, smooth.dielectric_db_per_m + smooth.copper_db_per_m)

    # Another roughness needs no new solve
    rough = config.replace(copper_roughness_m=3e-6)
    assert "copper_roughness_m=3e-6" in repr(rough) and rough != config
    assert transmission_line_2d.loss(rough, results, freqs_hz).copper_db_per_m[1] > 1.3 * smooth.copper_db_per_m[1]
    perfect = transmission_line_2d.loss(config.replace(copper_roughness_m=None), results, [10e9])
    assert perfect.copper_db_per_m[0] == 0.0
    with pytest.raises(ValueError, match="roughness"):
        config.replace(copper_roughness_m=3e-3)
    with pytest.raises(ValueError, match="freqs_hz"):
        transmission_line_2d.loss(config, results, [-1.0])

    # Round copper has a loss that isn't worked out
    scene = transmission_line_2d.build(config)
    scene.add_conductor("gnd", Shape2d.circle((0.0, 0.1 * MM), 0.03 * MM))
    results = transmission_line_2d.solve(config, scene=scene)
    assert results.squares_per_m is None
    with pytest.raises(ValueError, match="isn't known"):
        transmission_line_2d.loss(config, results, freqs_hz)


def test_line_config_rejects_bad_arguments() -> None:
    line = LineConfig()
    with pytest.raises(ValueError, match="trace width must be > 0"):
        line.replace(width_m=0.0)
    with pytest.raises(ValueError, match="is not a Signal layer"):
        line.replace(signal_layer_index=1)
    with pytest.raises(TypeError, match="etch_angle_deg or top_width_m, not both"):
        line.replace(etch_angle_deg=60.0, top_width_m=MM)
    with pytest.raises(TypeError, match=r"replace\(\) got an unexpected keyword argument 'width'"):
        line.replace(width=MM)  # type: ignore[call-arg]
    with pytest.raises(TypeError, match="argument 'width_m': "):
        LineConfig(width_m="wide")  # type: ignore[arg-type]
    with pytest.raises(AttributeError):
        line.width_m = MM  # type: ignore[misc]


def test_configs_can_be_swept_in_threads_and_profiled() -> None:
    base = LineConfig(settings_2d=Settings2d(resolution_m=0.1 * MM))
    widths = [0.8 * MM, 1.5 * MM, 3.0 * MM]
    configs = [base.replace(width_m=width) for width in widths]
    with profiler.record() as recording, ThreadPoolExecutor() as pool:
        results = list(pool.map(transmission_line_2d.solve, configs))
    z0 = np.array([result.tem.z0_ohms for result in results], dtype=float)
    expected = [microstrip_hammerstad_jensen(w, 0.8 * MM, 4.4, 35e-6).z0_ohms for w in widths]
    np.testing.assert_allclose(z0, expected, rtol=0.08)
    assert "transmission_line_2d::solve" in {scope.name for scope in recording.profile.cpu}


def test_build_and_mesher_are_the_steps_of_mesh() -> None:
    config = LineConfig.from_preset("microstrip_coplanar_single")
    scene, discrete, report = transmission_line_2d.mesh(config)
    by_hand, _ = transmission_line_2d.mesher(config).mesh(transmission_line_2d.build(config))
    assert (report.nx, report.ny) == (discrete.grid.nx, discrete.grid.ny)
    assert by_hand.grid == discrete.grid and by_hand.nets == scene.nets
    np.testing.assert_array_equal(by_hand.node_net, discrete.node_net)


def test_a_line_can_be_solved_with_a_changed_cross_section() -> None:
    line = LineConfig()
    as_drawn = transmission_line_2d.solve(line)
    scene = transmission_line_2d.build(line)
    by_hand = transmission_line_2d.solve(line, scene=scene, mesher=transmission_line_2d.mesher(line))
    assert by_hand.tem.z0_ohms == as_drawn.tem.z0_ohms

    trace = next(id for id in scene.shape_ids() if scene.label_of(id) == "trace")
    (_, bottom), (edge, top) = scene.shape(trace).aabb  # type: ignore[union-attr]
    guard = Shape2d.rect((edge + 0.2 * MM, bottom), (edge + 1.2 * MM, top))
    guard_id = scene.add_conductor("gnd", guard)
    guarded = transmission_line_2d.solve(line, scene=scene)
    assert as_drawn.tem.z0_ohms is not None and guarded.tem.z0_ohms is not None
    assert guarded.tem.z0_ohms < 0.95 * as_drawn.tem.z0_ohms
    assert len(guarded.scene.shape_ids()) == len(as_drawn.scene.shape_ids()) + 1

    refined = transmission_line_2d.mesher(line).refine(guard_id, 0.01 * MM)
    finer = transmission_line_2d.solve(line, scene=scene, mesher=refined)
    assert finer.mesh.num_cells > guarded.mesh.num_cells

    pair = line.replace(gap_m=0.2 * MM)
    with pytest.raises(ValueError, match="no net 'sig_p'"):
        transmission_line_2d.solve(pair, scene=scene)


# em_lab.via_25d ------------------------------------------------------------------------------


def test_via_25d_solves_all_presets_passively_and_detects_stub_notch() -> None:
    presets = dict(Via25dConfig.presets())
    assert "4_layer_through_hole" in presets
    assert "6_layer_through_via_with_stub" in presets
    assert "6_layer_backdrilled" in presets
    assert Via25dConfig.from_preset("6_Layer_Backdrilled") == presets["6_layer_backdrilled"]  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Invalid preset 'coax'.*'4_layer_through_hole'"):
        Via25dConfig.from_preset("coax")  # type: ignore[arg-type]

    res = via_25d.solve(presets["4_layer_through_hole"])
    energy = np.abs(res.s11) ** 2 + np.abs(res.s21) ** 2
    assert np.all(energy >= 0.0) and np.all(energy <= 1.0 + 1e-9)
    assert res.total_side_capacitance_f > 0.0
    assert res.core_z0_ohms > 20.0

    stub = via_25d.solve(presets["6_layer_through_via_with_stub"])
    bd = via_25d.solve(presets["6_layer_backdrilled"])
    band = (stub.freqs_hz >= 5e9) & (stub.freqs_hz <= 35e9)
    stub_min_db = float(20.0 * np.log10(np.min(np.abs(stub.s21[band]))))
    bd_min_db = float(20.0 * np.log10(np.min(np.abs(bd.s21[band]))))
    assert stub_min_db < -10.0
    assert bd_min_db > stub_min_db + 8.0


def test_via_25d_accepts_via_3d_config_and_optimises() -> None:
    cfg = Via25dConfig.from_preset("4_layer_through_hole")
    direct = via_25d.solve(cfg.via)
    wrapped = via_25d.solve(cfg)
    assert direct.core_z0_ohms == pytest.approx(wrapped.core_z0_ohms, rel=1e-9)
    best_cfg, best_res = via_25d.optimise(cfg, target_ohms=50.0, max_runs=5)
    assert best_cfg.via.port_ohms == pytest.approx(50.0)
    assert len(best_res.freqs_hz) > 10


def test_via_25d_circuit_gives_the_s_parameters() -> None:
    preset = ViaConfig.from_preset("4_layer_top_to_inner_layer_differential")
    # The values of the parts are those without loss
    stackup = preset.stackup
    for index, layer in enumerate(stackup.layers):
        if not layer.is_copper:
            stackup = stackup.replace_layer(index, loss_tangent=None)
    results = via_25d.solve(preset.replace(stackup=stackup, copper_roughness_m=None))
    omega = 2 * np.pi * results.freqs_hz
    one, zero = np.ones_like(omega, dtype=complex), np.zeros_like(omega, dtype=complex)

    def abcd(parts: list[via_25d.ViaPart]) -> np.ndarray:
        whole = np.array([[one, zero], [zero, one]])
        for part in parts:
            if part.z0_ohms is not None and part.vp_m_s is not None:
                theta = omega * part.length_m / part.vp_m_s
                cos, sin = np.cos(theta), 1j * np.sin(theta)
                matrix = np.array([[cos, part.z0_ohms * sin], [sin / part.z0_ohms, cos]])
            elif part.inductance_h is not None:
                matrix = np.array([[one, 1j * omega * part.inductance_h], [zero, one]])
            elif part.kind == "stub":
                stub = abcd(part.parts)
                matrix = np.array([[one, zero], [stub[1, 0] / stub[0, 0], one]])
            else:
                assert part.kind == "pad" and part.capacitance_f is not None
                matrix = np.array([[one, zero], [1j * omega * part.capacitance_f, one]])
            whole = np.einsum("ijf,jkf->ikf", whole, matrix)
        return whole

    (a, b), (c, d) = abcd(results.circuit)
    z = results.z_ref_ohms
    np.testing.assert_allclose(2 / (a + b / z + c * z + d), results.s21, atol=1e-9)

    kinds = [part.kind for part in results.circuit]
    assert kinds == ["trace", "pad", "bend", "barrel", "pad", "barrel", "bend", "pad", "stub", "trace"]
    pad, core = results.circuit[1], results.circuit[5]
    assert pad.source == "side" and pad.heights_m is not None and pad.heights_m[1] == np.inf
    assert pad.charge_f is not None and pad.plain_barrel_f is not None
    assert pad.capacitance_f == pytest.approx(pad.charge_f - pad.plain_barrel_f)
    assert core.source == "core" and core.z0_ohms == pytest.approx(results.core_z0_ohms) and not core.has_leak
    assert repr(results.circuit[2]).startswith("ViaPart(kind='bend', layer=0, inductance_h=")
    single = via_25d.solve(ViaConfig.from_preset("4_layer_through_hole"))
    assert [part.layer for part in single.circuit if part.has_leak] == [3]


def test_via_25d_effects_are_those_of_changing_one_size() -> None:
    pair = ViaConfig.from_preset("4_layer_through_hole_differential")
    effects = via_25d.measure_effects(
        pair, sizes=["pad_diameter_m", "trace_gap_m", ("antipad_diameter_m", 2), ("thickness_m", 3)], step=0.08
    )
    named = [(effect.size, effect.layer) for effect in effects.sizes]
    assert named == [("pad_diameter_m", None), ("trace_gap_m", None), ("antipad_diameter_m", 2), ("thickness_m", 3)]
    assert effects.not_measured == [] and effects.results.circuit == via_25d.solve(pair).circuit
    assert len(effects.part_ohms) == len(effects.part_places) == len(effects.results.circuit)
    assert effects.part_places[0] == "entry_trace" and effects.part_places[-1] == "exit_trace"
    assert effects.part_ohms[0] > 0.0 > effects.part_ohms[1], "a higher line, and a larger pad"

    start = int(np.searchsorted(effects.results.tdr.time_s, effects.time_s[0]))
    for effect in effects.sizes:
        assert effect.after_m == pytest.approx(1.08 * effect.before_m)
        changed = via_25d.solve(pair.with_size(effect.size, effect.after_m, layer=effect.layer))
        z_ohms = changed.tdr.z_ohms[start : start + len(effects.time_s)]
        np.testing.assert_allclose(effects.z_ohms + effect.tdr_ohms, z_ohms, atol=1e-6)
        assert effect.ohms == pytest.approx(effect.tdr_ohms[np.abs(effect.tdr_ohms).argmax()])
        assert [part.after for part in effect.parts] == [changed.circuit[part.index] for part in effect.parts]

    pad, gap = effects.sizes[:2]
    assert pad.ohms < 0 and pad.parts[0].before.kind == "pad" and pad.worst_s11_db[1] > pad.worst_s11_db[0]
    # An automatic width would undo the gap
    assert gap.ohms > 1 and gap.place in ("entry_trace", "exit_trace")
    wider = pair.with_size("trace_gap_m", gap.after_m)
    assert wider.exit_trace_gap_m == wider.trace_gap_m == gap.after_m and wider.trace_z0_ohms is None
    assert repr(pad).startswith("SizeEffect(size='pad_diameter_m', before_m=0.0006")

    with pytest.raises(ValueError, match="has no Via"):
        via_25d.measure_effects(ViaConfig(), sizes=["via_pitch_m"])
    with pytest.raises(ValueError, match="has no Via"):
        ViaConfig().with_size("via_pitch_m", 1e-3)
    with pytest.raises(ValueError, match="step"):
        via_25d.measure_effects(ViaConfig(), step=0.0)


def test_via_25d_effects_are_enough_to_tune_a_via() -> None:
    via = ViaConfig.from_preset("4_layer_through_hole_differential")
    errors = []
    for _ in range(4):
        effects = via_25d.measure_effects(
            via, sizes=["antipad_diameter_m", "pad_diameter_m", "via_pitch_m"], step=0.05
        )
        off = via.port_ohms - effects.z_ohms
        errors.append(float(np.sqrt(np.mean(off**2))))
        per_size = np.array([e.tdr_ohms / (e.after_m / e.before_m - 1) for e in effects.sizes]) / np.sqrt(len(off))
        damped = per_size @ per_size.T + 5.0**2 * np.eye(len(effects.sizes))
        for effect, change in zip(effects.sizes, np.linalg.solve(damped, per_size @ off / np.sqrt(len(off)))):
            low, high = via.param_bounds(effect.size)
            via = via.with_size(effect.size, float(np.clip(effect.before_m * (1 + change), low, high)))
    assert errors[-1] < 0.4 * errors[0], errors


def test_via_25d_optimiser_tunes_the_pad_of_one_layer() -> None:
    via = ViaConfig.from_preset("4_layer_top_to_inner_layer_differential")
    best, _ = via_25d.optimise(via, tune=[("pad_diameter_m", via.exit_layer)], max_runs=4)
    assert best.via.pad_diameter_at(via.exit_layer) != via.pad_diameter_m
    assert best.via.pad_diameter_at(via.entry_layer) == best.via.pad_diameter_m == via.pad_diameter_m


def test_via_25d_optimiser_tunes_only_what_it_is_told_to() -> None:
    via = ViaConfig.from_preset("6_layer_backdrilled")
    best, results = via_25d.optimise(via, tune=[("antipad_diameter_m", 2)], max_runs=4)
    tuned = best.via
    assert tuned.antipad_diameter_at(2) > via.antipad_diameter_at(2)
    # Back to what it was on that layer, and nothing else is different
    fixed = via.replace(trace_width_m=via.trace_width_m, exit_trace_width_m=via.exit_trace_width_m)
    assert tuned.with_layer(2, antipad_diameter_m=None) == fixed
    before = via_25d.solve(via).tdr.overall
    assert before is not None and results.tdr.overall is not None
    assert results.tdr.overall.min_ohms > before.min_ohms + 0.5

    # The antipad of one layer isn't overwritten by that of all of them, whichever comes first
    both, _ = via_25d.optimise(via, tune=[("antipad_diameter_m", 2), "antipad_diameter_m"], max_runs=3)
    assert 2 in both.via.layers and both.via.antipad_diameter_m != via.antipad_diameter_m
    traces, _ = via_25d.optimise(via, target_ohms=60.0, tune=["trace_width_m", "exit_trace_width_m"], max_runs=2)
    assert traces.via.trace_width_m < via.trace_width_m and traces.via.layers == via.layers

    for tune, message in [
        ([], "at least one parameter"),
        (["foo"], "unknown parameter 'foo'"),
        (["thickness_m"], r"give it a layer of \[1, 3, 5, 7, 9\]"),
        ([("thickness_m", 2)], r"give it a layer of \[1, 3, 5, 7, 9\]"),
        (["trace_gap_m"], "Trace gap S0 cannot be tuned here"),
        ([("antipad_diameter_m", 3)], "layer 3 has no antipad"),
        ([("pad_diameter_m", 2)], "layer 2 has no pad"),
        ([("drill_diameter_m", 2)], "same on all layers"),
    ]:
        with pytest.raises(ValueError, match=message):
            via_25d.optimise(via, tune=tune)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        via_25d.optimise(via, tune="pad_diameter_m")  # type: ignore[arg-type]


def test_via_25d_optimiser_tunes_drills_and_heights() -> None:
    via = ViaConfig.from_preset("4_layer_top_to_inner_layer_differential")
    before = via_25d.solve(via).tdr.overall
    assert before is not None and before.min_ohms is not None
    sizes = {
        "drill_diameter_m": "drill_diameter_m",
        "return_via_diameter_m": "return_vias",
        ("thickness_m", 5): "stackup",
    }
    for size, field in sizes.items():
        best, results = via_25d.optimise(via, tune=[size], max_runs=4)  # type: ignore[list-item]
        after = results.tdr.overall
        assert after is not None and after.min_ohms is not None
        assert after.min_ohms > before.min_ohms + 0.3, size
        for other in sizes.values():
            assert (getattr(best.via, other) != getattr(via, other)) == (other == field), (size, other)
    # The width that gives the exit trace its impedance is another one at another height
    assert best.via.trace_z0_ohms == via.trace_z0_ohms
    assert best.via.exit_trace_width_m != via.exit_trace_width_m
    lo, hi = via.param_bounds("thickness_m", layer=5)
    assert lo < via.stackup.layers[5].thickness_m < hi


def test_the_exit_traces_have_gaps_of_their_own() -> None:
    pair = ViaConfig.from_preset("4_layer_top_to_inner_layer_differential").with_poured_feeds()
    assert pair.trace_gap_m is not None and pair.exit_trace_gap_m == pair.trace_gap_m
    pour = pair.pour.replace(exit_trace_gap_m=0.4e-3)
    own = pair.replace(exit_trace_gap_m=0.5e-3, pour=pour)
    assert (own.trace_gap_m, own.exit_trace_gap_m) == (pair.trace_gap_m, 0.5e-3)
    assert (own.pour.trace_gap_m, own.pour.exit_trace_gap_m) == (pair.pour.trace_gap_m, 0.4e-3)
    assert "exit_trace_gap_m=0.0005" in repr(own) and "exit_trace_gap_m=0.0004" in repr(own.pour)
    # Only the exit's line is another one: it is solved for the same impedance
    assert own.trace_width_m == pair.trace_width_m
    assert abs(own.exit_trace_width_m - pair.exit_trace_width_m) > 5e-6
    assert own.replace(exit_trace_gap_m=None, pour=pair.pour) == pair
    # The optimiser changes one, the other or both, and a trace's width stays when its gap is tuned
    gaps = {"trace_gap_m": 0, "exit_trace_gap_m": 1}
    for tune in (["trace_gap_m"], ["exit_trace_gap_m"], ["trace_gap_m", "exit_trace_gap_m"]):
        best = via_25d.optimise(own, target_ohms=105.0, tune=tune, max_runs=2)[0].via  # type: ignore[arg-type]
        assert (best.trace_width_m, best.exit_trace_width_m) == (own.trace_width_m, own.exit_trace_width_m)
        for name, end in gaps.items():
            old, new = ([via.trace_gap_m, via.exit_trace_gap_m][end] for via in (own, best))
            assert (old != new) == (name in tune), (tune, name)
    with pytest.raises(ValueError, match="W4 and S4 set the same trace"):
        via_25d.optimise(own, tune=["exit_trace_width_m", "exit_trace_gap_m"])
    assert own.param_bounds("exit_trace_gap_m") == own.param_bounds("trace_gap_m")
    with pytest.raises(TypeError, match="no exit_trace_gap_m"):
        ViaConfig(exit_trace_gap_m=0.2e-3)
    with pytest.raises(ValueError, match="exit_trace_gap_m must be"):
        pair.replace(exit_trace_gap_m=-1.0)


# em_lab.pcb_import ---------------------------------------------------------------------------


def test_kicad_board_is_the_same_as_its_gerber_files() -> None:
    fixture = Path(__file__).parents[3] / "data/boards/via_2_layer_differential"
    path = fixture / "via_2_layer_differential.kicad_pcb"
    board = pcb_import.PcbBoard.from_kicad_pcb(path)
    gerber = pcb_import.PcbBoard.from_gerber_dir(fixture / "output")
    assert board.import_problems == []
    assert (board.net_names, board.drill_count) == (gerber.net_names, gerber.drill_count)
    with pytest.raises(ValueError, match="can't be opened"):
        pcb_import.PcbBoard.from_kicad_pcb(fixture / "none.kicad_pcb")


def test_elements_of_a_board() -> None:
    found = pcb_import.PcbBoard.demo_4layer_single_ended().elements()
    openings = [line for line in str(found).splitlines() if line.startswith("opening In1.Cu")]
    assert openings == [
        "opening In1.Cu at=4,0 size=2x4 area=8 planes=GND islands=0 drills=none",
        "opening In1.Cu at=12,2 size=1.1x1.1 area=0.9488 planes=GND islands=0 drills=0",
    ]
    assert [via["joins"] for via in json.loads(found.to_json())["vias"]] == [[0, 6], [2, 4], [2, 4]]


def test_pairs_of_a_board() -> None:
    fixture = Path(__file__).parents[3] / "data/boards/olimex_esp32_poe_m2/gerbers"
    board = pcb_import.PcbBoard.from_gerber_dir(fixture)
    found = board.patterns()
    assert found.pairs == [("/D+", "/D-"), ("/RD+", "/RD-"), ("/TD+", "/TD-")]
    assert found.pair_of("/TD-") == ("/TD+", "/TD-")
    assert found.pair_of("/GPIO0") is None
    # The two of a bus that are beside each other for longest
    assert "L3 at=5.735,62.7358: /GPIO19\\EMAC_TXD0(RMII) is also beside /GPIO22" in str(found)
    # Down to the elements
    traces = json.loads(board.elements().to_json())["traces"]
    usb = json.loads(found.to_json())["pairs"][0]
    parts = [part for stretch in usb["stretches"] for part in stretch["parts"]]
    assert all([traces[i]["net"] for i in part["traces"]] == usb["nets"] for part in parts)


def test_route_and_its_ports() -> None:
    board = pcb_import.PcbBoard.demo_4layer_single_ended()
    setup = pcb_import.TraceSetup.single_ended(board, "SIG1")
    route = setup.route()
    assert [kind for kind, _ in route.stops] == ["opening", "bend", "bend", "opening", "via", "opening"]
    assert route.stops[1][1] == pytest.approx((6 * MM, 6 * MM))
    assert route.partner_longer_m is None
    assert "6 at=6,0 F.Cu: bend angle=45.00" in str(route)
    assert len(json.loads(route.to_json())["bends"]) == 2

    places = setup.port_places()
    assert [reason for (_, fits, reason) in places if not fits][0] == "the ground above or below ends too close to it"
    (start, end), fits, _ = places[0]
    assert fits and (start, end) == pytest.approx((0, 2.65 * MM))
    moved = setup.move_port(1, 2 * MM)
    assert moved.config.range_m == pytest.approx((2 * MM, 20.828 * MM), rel=1e-4)
    assert moved.route().length_m == pytest.approx(route.length_m - 2 * MM)
    with pytest.raises(ValueError, match="on a pad or a teardrop. The closest place where one fits is 11.90 mm"):
        setup.move_port(2, 12.6 * MM)
    with pytest.raises(ValueError, match="not 3"):
        setup.move_port(3, 1 * MM)  # type: ignore[arg-type]


def test_structures_name_what_they_were_made_from() -> None:
    board = pcb_import.PcbBoard.demo_4layer_single_ended()
    setup = pcb_import.TraceSetup.single_ended(board, "SIG1")
    found = setup.structures()
    assert [kind for kind, _ in found.all] == ["line", "gap", "transition", "line"]
    assert found.all[2][1] == pytest.approx((12.828 * MM, 14.533 * MM), rel=1e-4)
    assert found.rest == []
    assert "antipad radius=0.55: opening In1.Cu at=12,2" in str(found)
    # Down to the elements
    vias = json.loads(board.elements().to_json())["vias"]
    parts = json.loads(found.to_json())["all"][2]["parts"]
    nets = [vias[part["element"]["Via"]]["hole"]["net"] for part in parts if "Via" in part["element"]]
    assert nets == ["SIG1", "GND", "GND"]

    moved = setup.move_port(1, 2 * MM).structures()
    assert ("trace", "not between the ports") in moved.rest


def test_a_plan_can_ignore_what_hardly_matters() -> None:
    board = pcb_import.PcbBoard.demo_4layer_single_ended()
    cuts = pcb_import.CrossSectionConfig(sample_step_m=2 * MM)
    plan = pcb_import.plan_trace(board, "SIG1", pcb_import.TraceConfig(tolerance=0.01), cuts)
    assert plan.ignored is None
    simple = plan.simplify()
    assert simple.ignored
    first = simple.ignored[0]
    assert (first.name, first.reason) == ("GND on In2.Cu", "behind the plane on In1.Cu, below 0.01 %")
    assert first.range_m == pytest.approx((0.0, 3 * MM), abs=0.1 * MM) and 0 <= first.share < 1e-4
    copper = [sum(len(cut.copper) for cut in one.cross_sections) for one in (plan, simple)]
    assert copper[1] < copper[0]

    everything = pcb_import.analyze_trace(board, "SIG1", None, cuts)
    assert simple.solve().mean_ohms == pytest.approx(everything.mean_ohms, rel=0.01)
    assert simple.solve().mean_ohms == pytest.approx(plan.solve().mean_ohms, rel=1e-9)
    with pytest.raises(ValueError, match="0 to 20 %"):
        pcb_import.plan_trace(board, "SIG1", pcb_import.TraceConfig(tolerance=0.5))


def test_trace_between_chosen_pins() -> None:
    fixture = Path(__file__).parents[3] / "data/boards/olimex_esp32_poe_m2/gerbers"
    board = pcb_import.PcbBoard.from_gerber_dir(fixture)
    assert sorted(board.net_pins("/RD+")) == ["LAN_CON1.3", "R11.2", "TVS1.1", "TVS3.1", "U4.31"]

    config = pcb_import.TraceConfig(ends=("U4", "LAN_CON1"))
    assert config.ends == ("U4", "LAN_CON1")
    result = pcb_import.analyze_trace(board, "/RD+", config, pcb_import.CrossSectionConfig(sample_step_m=5 * MM))
    (coverage,) = result.coverage
    assert coverage.ends == ("U4.31", "LAN_CON1.3")
    assert coverage.unconnected_pins == [] and 1 * MM < coverage.branch_length_m < 2 * MM
    assert result.total_length_m == pytest.approx(12 * MM, rel=0.05)
    # Relative to the target, unless it is given another impedance
    mean = result.mean_ohms
    ohms = [cut.z0_ohms for cut in result.samples]
    assert min(ohms) <= mean <= max(ohms)
    # What hangs off the trace pulls the curve down, but not the cuts
    assert min(result.tdr_z_ohms) < mean
    assert result.share_within(0.1) == result.share_within(0.1, result.target_z0_ohms)
    assert result.share_within(1.0, mean) == 1.0 and result.share_within(0.0, mean) == 0.0
    with pytest.raises(ValueError, match="no pin"):
        pcb_import.analyze_trace(board, "/RD+", config.replace(ends=("U4", "U1")))


def test_a_trace_is_planned_before_it_is_solved() -> None:
    board = pcb_import.PcbBoard.demo_4layer_single_ended()
    plan = pcb_import.plan_trace(board, "SIG1")
    kinds = [type(segment) for segment in plan.segments]
    assert kinds.count(pcb_import.CrossSectionPlan) == len(plan.cross_sections) == 40
    (via,) = [segment for segment in plan.segments if isinstance(segment, pcb_import.ViaJumpPlan)]
    assert via.center == pytest.approx((12 * MM, 2 * MM)) and (via.entry_layer, via.exit_layer) == (0, 6)
    assert len(via.return_vias) == 2 and [layer.layer for layer in via.layers if layer.is_plane] == [2, 4]
    assert [(item.kind, item.layer) for item in plan.lumped] == [("plane_gap", 2)]

    first = plan.cross_sections[0]
    assert first.cut_dir == pytest.approx((0, 1)) and first.ground_below == 2 and first.ground_above is None
    (trace,) = [copper for copper in first.copper if copper.part == "signal"]
    assert trace.net == "SIG1" and trace.across_m == pytest.approx((-0.17 * MM, 0.17 * MM), abs=1e-6)

    # Each piece can be solved on its own, or all at once
    cut = pcb_import.slice_single(board, *first.pos, *first.cut_dir, first.layer, "SIG1")
    result = plan.solve()
    assert cut.z0_ohms == pytest.approx(result.samples[0].z0_ohms)
    assert via_25d.solve(via.model).core_z0_ohms == pytest.approx(result.via_jumps[0].core_z_ohms)
    assert result.tdr_z_ohms == pytest.approx(pcb_import.analyze_trace(board, "SIG1").tdr_z_ohms)


def test_a_pair_on_a_board_gets_the_slots_of_its_planes() -> None:
    drawn = json.loads(pcb_import.PcbBoard.demo_4layer_differential().to_json())
    corners = [[9.5e-3, -0.4e-3], [10.5e-3, -0.4e-3], [10.5e-3, 0.4e-3], [9.5e-3, 0.4e-3]]
    slot = {"shape": {"type": "polygon", "outer": corners, "holes": []}, "polarity": "clear", "role": "pour"}
    # One more layer each time
    for slots in ([], [2], [2, 4]):
        for layer in drawn["layers"]:
            if layer["stackup_row"] in slots[-1:]:
                layer["features"].append(slot)
        board = pcb_import.PcbBoard.from_json(json.dumps(drawn))
        via = pcb_import.TraceSetup.differential(board, "USB_DP", "USB_DN").plan().via_jumps[0]
        assert via.model.via.slot_layers() == slots
        assert [layer.layer for layer in via.layers if layer.is_slot] == slots


def test_pieces_are_solved_changed_and_cascaded() -> None:
    board = pcb_import.PcbBoard.demo_4layer_single_ended()
    plan = pcb_import.plan_trace(board, "SIG1", cuts=pcb_import.CrossSectionConfig(sample_step_m=2 * MM))
    segments = [segment.solve() for segment in plan.segments]
    (gap,) = [lumped.solve() for lumped in plan.lumped]
    whole = plan.solve()
    # In any order
    joined = plan.cascade([gap, *reversed(segments)])
    assert np.array_equal(joined.tdr_z_ohms, whole.tdr_z_ohms) and joined.caveats == whole.caveats
    assert gap.inductance_h == whole.plane_gaps[0].inductance_h and gap.capacitance_f is None

    def highest(solved: Sequence[pcb_import.SolvedCrossSection | pcb_import.SolvedViaJump | pcb_import.SolvedLumped]) -> float:
        return float(np.max(plan.cascade(solved).tdr_z_ohms))

    assert highest(segments) < highest([*segments, gap]) - 3.0
    even = [s.replace(z0_ohms=50.0) if isinstance(s, pcb_import.SolvedCrossSection) else s for s in segments]
    assert highest(even) == pytest.approx(50.0, abs=1.5)

    (via,) = [s for s in segments if isinstance(s, pcb_import.SolvedViaJump)]
    thinner = via.model.via.replace(drill_diameter_m=0.5 * via.model.via.drill_diameter_m)
    changed = via.piece.solve(via.model.replace(via=thinner))
    assert changed.z0_ohms > via.z0_ohms + 2.0
    with_changed = plan.cascade([changed if s is via else s for s in segments])
    assert with_changed.via_jumps[0].z0_ohms == changed.z0_ohms

    with pytest.raises(ValueError, match="is missing"):
        plan.cascade(segments[1:])
    with pytest.raises(ValueError, match="twice"):
        plan.cascade([*segments, segments[0]])
    with pytest.raises(ValueError, match="another plan"):
        pcb_import.plan_trace(board, "SIG1").cascade(segments)


def test_supply_plane_as_ground_or_floating() -> None:
    fixture = Path(__file__).parents[3] / "data/boards/olimex_esp32_poe_m2/gerbers"
    board = pcb_import.PcbBoard.from_gerber_dir(fixture)
    assert board.reference_nets() == ["+3.3V", "GND"]
    assert "Spare2" in board.plane_nets()

    cuts = pcb_import.CrossSectionConfig(sample_step_m=1 * MM)
    config = pcb_import.TraceConfig()
    assert config.reference_nets is None
    grounded = pcb_import.analyze_trace(board, "/RD+", config, cuts)
    floating = pcb_import.analyze_trace(board, "/RD+", config.replace(reference_nets=["GND"]), cuts)
    ratios = [
        f.primary_z_ohms / g.primary_z_ohms
        for f, g in zip(floating.samples, grounded.samples, strict=True)
    ]
    assert min(ratios) > 0.999 and max(ratios) > 1.01


def test_a_plane_gap_adds_inductance() -> None:
    board = pcb_import.PcbBoard.demo_4layer_single_ended()
    config = pcb_import.TraceConfig(range_m=(0.3 * MM, 10 * MM))
    (gap,) = pcb_import.TraceSetup.single_ended(board, "SIG1", config).profile().plane_gaps
    assert gap.layer == 2 and gap.ground_vias == 0
    # Counted from the start of the range
    assert gap.range_m == pytest.approx((2.7 * MM, 4.7 * MM), abs=0.05 * MM)
    assert gap.inductance_h == pytest.approx(1.27e-9, rel=0.03)
    # The cuts over it have 115 ohms
    assert gap.z0_ohms == pytest.approx(138, abs=2)
    assert len(gap.cells) * gap.cell_m**2 == pytest.approx(8 * MM**2, rel=0.1)


def test_stubs_of_a_trace_can_be_left_out() -> None:
    board = pcb_import.PcbBoard.from_gerber_dir(Path(__file__).parents[3] / "data/boards/olimex_esp32_poe_m2/gerbers")
    profiles = []
    for branches in (True, False):
        config = pcb_import.TraceConfig(range_m=(12 * MM, 14 * MM), branches=branches)
        assert config.branches is branches
        profiles.append(pcb_import.TraceSetup.single_ended(board, "/TD+", config).profile())
    pad = max(profiles[0].stubs, key=lambda stub: stub.capacitance_f)
    assert pad.net == "/TD+" and pad.length_m == 0.0 and 50e-15 < pad.capacitance_f < 200e-15
    assert profiles[1].stubs == []


def test_a_trace_without_a_plane_names_what_stands_in_for_ground() -> None:
    board = pcb_import.PcbBoard.from_gerber_dir(Path(__file__).parents[3] / "data/boards/olimex_esp32_poe_m2/gerbers")
    config = pcb_import.TraceConfig(range_m=(4 * MM, 10 * MM))
    cuts = pcb_import.CrossSectionConfig(sample_step_m=1 * MM)
    profile = pcb_import.TraceSetup.single_ended(board, "/TD+", config).profile(cuts)
    assert [profile.samples[0].borrowed_ground, profile.samples[-1].borrowed_ground] == ["/TD-", None]
    assert "no ground above or below" in profile.caveats[0]


def test_trace_setup_is_simulated_as_it_is_profiled() -> None:
    board = pcb_import.PcbBoard.demo_4layer_single_ended()
    config = pcb_import.TraceConfig(range_m=(7 * MM, 16 * MM), target_z0_ohms=60.0)
    setup = pcb_import.TraceSetup.single_ended(board, "SIG1", config)
    assert setup.port_ohms == 60.0 and setup.config.range_m == (7 * MM, 16 * MM)
    profile = setup.profile()
    assert any(caveat.startswith("Only 7") for caveat in profile.caveats)
    simulated = setup.simulate(em_lab.gpu.GpuContext(), resolution_m=0.1 * MM)
    difference = simulated.compare(profile)
    assert len(difference.time_s) == len(difference.profile_ohms) > 10
    assert difference.worst < 0.1
