//! Pure-CPU meshing tests and GPU end-to-end tests for the `via_3d` pipeline:
//! `ViaConfig -> ContinuousScene -> Mesher -> (DiscreteScene, MeshReport) -> Simulation -> ViaResults`.

use cgmath::Vector3;
use ec_fdtd_3d::{MaterialKind, MeshReport};
use gpu_common::{
    primitives::{Axis3D, HasAxis3D},
    tests::get_test_context,
};
use via_3d::{
    AntipadShape, Backdrill, BoardSide, CoplanarPour, FeedEnd, FeedLine, GroundViaSpec, POUR_PAD_GAP_M, ReturnViaRing, RingAngles, StitchingFence, TraceWidth, FenceMeshing, FencePitch, ViaConfig, ViaKind, ViaPreset,
    ViaOptimiseSpec, ViaOptimiseStatus, ViaShape, ViaSolver, ViaSpan, ViaTopology, optimise_via_fdtd, simulate_via,
};

/// An even ring of `count` buried L2–L4 return vias, as the 4-layer presets use.
fn even_ring(count: u32, distance_m: f64, diameter_m: f64) -> ReturnViaRing {
    ReturnViaRing {
        distance_m,
        via: GroundViaSpec {
            diameter_m,
            shape: ViaShape::Round,
            span: ViaSpan::Layers { top: 2, bottom: 4 },
        },
        angles: RingAngles::Explicit((0..count).map(|k| 360.0 * f64::from(k) / f64::from(count)).collect()),
        mirror: true,
    }
}

fn sheet_has_pec_at(report: &MeshReport, z_m: f64, x_m: f64, y_m: f64) -> bool {
    let (z_line, _) = report.grid.nearest_line(Axis3D::Z, z_m);
    let Some(plane) = report
        .sheet_planes
        .iter()
        .find(|s| s.normal == Axis3D::Z && s.plane_index == z_line)
    else {
        return false;
    };
    let cell = report
        .grid
        .cell_at(Vector3::new(x_m, y_m, z_m))
        .expect("point inside grid");
    plane.get(cell.x, cell.y).is_some()
}

#[test]
fn config_validation_rejects_invalid_geometries() {
    // --- Single-ended invalid cases ---
    let mut bad_antipad = ViaConfig::coax_4layer_default();
    bad_antipad.antipad_diameter_m = bad_antipad.drill_diameter_m;
    assert!(bad_antipad.validate().is_err());

    let mut bad_pad = ViaConfig::coax_4layer_default();
    bad_pad.pad_diameter_m = 0.75 * bad_pad.drill_diameter_m;
    assert!(bad_pad.validate().is_err());

    // Return via touching the barrel
    let mut rod_hits_barrel = ViaConfig::coax_4layer_default();
    rod_hits_barrel.return_vias = even_ring(8, 0.3e-3, 0.3e-3);
    assert!(rod_hits_barrel.validate().is_err());

    // Return via reaching into the antipad
    let mut rod_hits_antipad = ViaConfig::coax_4layer_default();
    rod_hits_antipad.antipad_diameter_m = 1.8e-3;
    rod_hits_antipad.return_vias = even_ring(8, 1.0e-3, 0.3e-3);
    let err = rod_hits_antipad.validate().unwrap_err();
    assert!(err.contains("antipad"), "{err}");

    // Neighbouring return vias overlapping
    let mut rods_overlap = ViaConfig::coax_4layer_default();
    rods_overlap.return_vias = even_ring(16, 1.15e-3, 0.6e-3);
    let err = rods_overlap.validate().unwrap_err();
    assert!(err.contains("overlap"), "{err}");

    // No return vias in an auto ring
    let mut zero_rods = ViaConfig::coax_4layer_default();
    zero_rods.return_vias.angles = RingAngles::Auto { count: 0 };
    assert!(zero_rods.validate().is_err());

    // Cage overflowing board width
    let mut overflow_board = ViaConfig::coax_4layer_default();
    overflow_board.board_width_m = 2.0e-3;
    assert!(overflow_board.validate().is_err());

    // Cage overlapping port 1
    let mut overlap_port = ViaConfig::coax_4layer_default();
    overlap_port.entry_length_m = 1.0e-3;
    assert!(overlap_port.validate().is_err());

    // Trace wider than board
    let mut wide_trace = ViaConfig::coax_4layer_default();
    wide_trace.trace_width = TraceWidth::FixedM(wide_trace.board_width_m + 1e-3);
    assert!(wide_trace.validate().is_err());

    let mut bad_er = ViaConfig::coax_4layer_default();
    if let pcb_stackup::StackupLayerKind::Dielectric { epsilon_r, .. } =
        &mut bad_er.stackup.layers[3].kind
    {
        *epsilon_r = 0.5;
    }
    assert!(bad_er.validate().is_err());

    // Return vias must join two ground layers. With L4 gone the buried L2–L4 ring meets only one,
    // and so does the through-hole ring it turns into, until ground is poured round the traces.
    let mut one_plane = ViaConfig::coax_4layer_default();
    let mut active = None;
    one_plane.stackup.remove_layer(4, &mut active);
    one_plane.follow_layers(pcb_stackup::LayerEdit::Removed { at: 4 });
    assert_eq!(one_plane.exit_layer, 5);
    let err = one_plane.validate().unwrap_err();
    assert!(err.contains("two ground layers"), "{err}");
    assert_eq!(one_plane.return_vias.via.span, ViaSpan::Through);
    one_plane.return_vias.angles = RingAngles::Auto { count: 2 };
    one_plane.with_poured_feeds().validate().unwrap();

    // Feed layers must be signal layers, the exit below the entry, the drill over both.
    let mut on_plane = ViaConfig::coax_4layer_default();
    on_plane.exit_layer = 2;
    assert!(on_plane.validate().is_err());
    let mut upside_down = ViaConfig::stub_6layer_default();
    (upside_down.entry_layer, upside_down.exit_layer) = (4, 0);
    assert!(upside_down.validate().is_err());
    let mut short_drill = ViaConfig::stub_6layer_default();
    short_drill.drill = ViaSpan::Layers { top: 0, bottom: 2 };
    assert!(short_drill.validate().is_err());

    // A backdrill needs a stub to remove, and must leave the feed layer alone.
    let mut no_stub = ViaConfig::coax_4layer_default();
    no_stub.backdrill_bottom = Some(Backdrill::for_drill(no_stub.drill_diameter_m));
    assert!(no_stub.validate().is_err());
    let mut too_deep = ViaConfig::backdrilled_6layer_default();
    too_deep.backdrill_bottom.as_mut().unwrap().residual_stub_m = -1e-4;
    assert!(too_deep.validate().is_err());
    let mut too_narrow = ViaConfig::backdrilled_6layer_default();
    too_narrow.backdrill_bottom.as_mut().unwrap().diameter_m = too_narrow.drill_diameter_m;
    let err = too_narrow.validate().unwrap_err();
    assert!(err.contains("wider than the via's drill"), "{err}");

    // --- Differential invalid cases ---
    // Barrels overlapping (via_pitch <= drill_diameter)
    let mut diff_barrel_overlap = ViaConfig::diff_coax_4layer_default();
    diff_barrel_overlap.topology = ViaTopology::Differential {
        via_pitch_m: diff_barrel_overlap.drill_diameter_m,
        trace_gap_m: 0.25e-3,
    };
    assert!(diff_barrel_overlap.validate().is_err());

    // Pads overlapping (via_pitch <= pad_diameter)
    let mut diff_pad_overlap = ViaConfig::diff_coax_4layer_default();
    diff_pad_overlap.topology = ViaTopology::Differential {
        via_pitch_m: diff_pad_overlap.pad_diameter_m,
        trace_gap_m: 0.25e-3,
    };
    assert!(diff_pad_overlap.validate().is_err());

    // Return vias colliding (too many, too fat for the outer arcs)
    let mut diff_rod_collide = ViaConfig::diff_coax_4layer_default();
    let ring = &mut diff_rod_collide.return_vias;
    ring.via.diameter_m = 0.5e-3;
    ring.angles = RingAngles::Explicit((0..12).map(|k| -20.0 + 20.0 * f64::from(k)).collect());
    assert!(diff_rod_collide.validate().is_err());

    // Rod encroaching on antipad clearance in differential mode
    let mut diff_rod_antipad = ViaConfig::diff_coax_4layer_default();
    diff_rod_antipad.antipad_diameter_m = 1.9e-3;
    assert!(diff_rod_antipad.validate().is_err());

    // Differential pair overflowing board_width_m
    let mut diff_overflow_board = ViaConfig::diff_coax_4layer_default();
    diff_overflow_board.board_width_m = 2.5e-3;
    assert!(diff_overflow_board.validate().is_err());

    // Non-positive trace_gap_m
    let mut diff_bad_gap = ViaConfig::diff_coax_4layer_default();
    diff_bad_gap.topology = ViaTopology::Differential {
        via_pitch_m: 1.0e-3,
        trace_gap_m: 0.0,
    };
    assert!(diff_bad_gap.validate().is_err());
}

#[test]
fn discrete_scene_verifies_antipad_cutout_barrel_and_rods_single_ended() {
    let cfg = ViaConfig::coax_4layer(0.1e-3);
    let (scene, discrete, report) = cfg.mesh().unwrap();
    let [l4, l3, l2, l1] = cfg.layers_z();
    let (vx, yc) = cfg.via_centre();

    // 1. L2 and L3 ground sheets: cleared inside antipad annulus, PEC outside antipad
    let annulus_x = vx + 0.5 * (cfg.barrel_radius_m() + cfg.antipad_radius_m());
    let outside_x = vx + cfg.antipad_radius_m() + 0.5e-3;
    for z in [l3, l2] {
        assert!(
            !sheet_has_pec_at(&report, z, annulus_x, yc),
            "antipad at z={z} should carve out ground plane PEC"
        );
        assert!(
            sheet_has_pec_at(&report, z, outside_x, yc),
            "ground plane at z={z} should remain PEC outside antipad"
        );
    }

    // 2. Central barrel owns PEC inside the core
    let barrel_id = scene.find_shape("barrel").unwrap();
    let core_z = 0.5 * (l3 + l2);
    let barrel_cell = report.grid.cell_at(Vector3::new(vx, yc, core_z)).unwrap();
    assert_eq!(report.owner(barrel_cell), Some(barrel_id));

    // 3. Stitching rods own PEC in the core, and do NOT protrude into outer prepreg
    let prepreg_z = 0.5 * (l2 + l1);
    let rods = cfg.return_via_positions();
    assert_eq!(rods.len(), 8);
    for (k, (rx, ry)) in rods.into_iter().enumerate() {
        let rod_id = scene.find_shape(&format!("return_via_{k}")).unwrap();
        let core_cell = report.grid.cell_at(Vector3::new(rx, ry, core_z)).unwrap();
        assert_eq!(report.owner(core_cell), Some(rod_id));
        let prep_cell = report.grid.cell_at(Vector3::new(rx, ry, prepreg_z)).unwrap();
        assert_ne!(
            report.owner(prep_cell),
            Some(rod_id),
            "return via {k} must not protrude into top prepreg"
        );
        assert!(
            (discrete.epsilon_r[[prep_cell.z, prep_cell.y, prep_cell.x]] - cfg.prepreg_er()).abs()
                < 0.2
        );
    }
    let _ = l4;
}

#[test]
fn cpu_mesh_places_ports_pads_and_coax_probes_across_resolutions() {
    for r in ViaConfig::SWEEP_M {
        let cfg = ViaConfig::coax_4layer(r);
        let (scene, discrete, report) = cfg.mesh().unwrap_or_else(|e| panic!("{r}: {e}"));

        // 2 lumped ports + 10 core probes (2 planes * (4 voltage + 1 current))
        assert_eq!(discrete.ports.len(), 2);
        assert_eq!(discrete.probes.len(), 10);
        assert!(discrete.dt > 0.0 && discrete.dt.is_finite());

        // Only expected warning is PML clearance since the board runs through the X/Y PML.
        let unexpected: Vec<_> = report
            .warnings
            .iter()
            .filter(|w| !w.contains("PML clearance"))
            .collect();
        assert!(unexpected.is_empty(), "{}: {unexpected:?}", cfg.label());

        // Top and bottom zero-thickness pads own PEC sheet faces on their copper planes.
        let (vx, yc) = cfg.via_centre();
        let [l4, _, _, l1] = cfg.layers_z();
        for (label, z) in [("pad_top", l1), ("pad_bottom", l4)] {
            let pad = scene.find_shape(label).unwrap();
            let cell = report
                .grid
                .cell_at(Vector3::new(vx + 0.25e-3, yc, z + 1e-6))
                .unwrap();
            let owns_sheet = report.sheet_planes.iter().any(|plane| {
                plane.normal == gpu_common::primitives::Axis3D::Z
                    && (report.grid.lines.z[plane.plane_index] - z).abs() < 1e-6
                    && plane.owner(cell.x, cell.y) == Some(pad)
            });
            assert!(owns_sheet, "{}: {label} missing sheet face at z={z}", cfg.label());
        }
    }
}

#[test]
fn four_layer_presets_keep_their_layers_and_path() {
    let cfg = ViaConfig::coax_4layer_default();
    assert_eq!(cfg.via_kind(), ViaKind::Through);
    assert!(cfg.stubs().is_empty());
    let [l4, l3, l2, l1] = cfg.layers_z();
    assert_eq!(cfg.barrel_z_range(), Some((l4, l1)));
    assert!((l2 - l3 - 3.2e-3).abs() < 1e-12 && (l1 - l2 - 0.4e-3).abs() < 1e-12);
    let path = cfg.tdr_path().unwrap();
    let lengths: Vec<f64> = path[1..4].iter().map(|s| s.length_m).collect();
    // Pad edge to barrel, the whole barrel, and out again.
    let pad = 0.5 * cfg.pad_diameter_m;
    for (length, expected) in lengths.iter().zip([pad, 4.0e-3, pad]) {
        assert!((length - expected).abs() < 1e-12, "{lengths:?}");
    }
    assert!(matches!(
        cfg.feed(FeedEnd::Entry).unwrap().line,
        FeedLine::Microstrip { .. }
    ));
    let z0 = cfg.feed_impedance_ohms().unwrap();
    assert!((z0 - 50.0).abs() < 0.1, "{z0}");
}

/// The sections follow the copper, not the planes, so no kind of via lacks one.
#[test]
fn every_preset_has_all_five_path_sections() {
    let (mut dogbones, mut straight) = (0, 0);
    for preset in ViaPreset::ALL {
        let cfg = ViaConfig::from_preset(preset);
        let path = cfg.tdr_path().unwrap();
        let names: Vec<_> = path.iter().map(|s| s.name.as_str()).collect();
        assert_eq!(
            names,
            ["Entry trace", "Entry transition", "Via core", "Exit transition", "Exit trace"]
        );
        assert!(path.iter().all(|s| s.length_m > 0.0 && s.velocity_m_s > 0.0), "{path:?}");
        let pad = 0.5 * cfg.pad_diameter_m;
        let ends = [
            (FeedEnd::Entry, &path[0], &path[1], cfg.entry_length_m),
            (FeedEnd::Exit, &path[4], &path[3], cfg.exit_length_m),
        ];
        for (end, trace, transition, length) in ends {
            let dx = cfg.dogbone_dx_at(end).unwrap();
            // Straight as far as the dogbone, then along its diagonal to the barrel.
            let total = length - dx + dx * 2f64.sqrt();
            assert!((trace.length_m + transition.length_m - total).abs() < 1e-12, "{path:?}");
            if dx * 2f64.sqrt() > pad {
                assert!((trace.length_m - (length - dx)).abs() < 1e-12, "{path:?}");
                dogbones += 1;
            } else {
                assert!((transition.length_m - pad).abs() < 1e-12, "{path:?}");
                straight += 1;
            }
        }
    }
    assert!(dogbones > 0 && straight > 0, "{dogbones} dogbones, {straight} straight");
}

#[test]
fn through_via_to_an_inner_layer_leaves_a_stub() {
    let cfg = ViaConfig::stub_6layer_default();
    cfg.validate().unwrap();
    assert_eq!(cfg.via_kind(), ViaKind::Through);

    // The exit is a 50 Ω stripline between L2 and L4.
    let exit = cfg.feed(FeedEnd::Exit).unwrap();
    assert!(matches!(exit.line, FeedLine::Stripline { .. }), "{exit:?}");
    let z_exit = cfg.exit_feed_impedance_ohms().unwrap();
    assert!((z_exit - 50.0).abs() < 0.1, "{z_exit}");
    assert!(cfg.trace_width_at(FeedEnd::Exit).unwrap() < cfg.resolved_trace_width_m().unwrap());

    // 1.6 mm of barrel hangs below L3, notching S21 near 22 GHz.
    let stubs = cfg.stubs();
    assert_eq!(stubs.len(), 1);
    assert_eq!(stubs[0].side, BoardSide::Bottom);
    assert!((stubs[0].length_m - 1.6e-3).abs() < 1e-9, "{stubs:?}");
    let f_ghz = stubs[0].quarter_wave_hz * 1e-9;
    assert!((21.0..23.0).contains(&f_ghz), "{f_ghz}");

    // One plane (L2) between L1 and L3: the core is the barrel through it, without the stub.
    assert!(cfg.core_planes().is_none());
    assert!((cfg.tdr_path().unwrap()[2].length_m - 0.4e-3).abs() < 1e-12);

    // The barrel reaches the bottom face, with a capture pad there and antipads in every plane.
    let scene = cfg.build().unwrap();
    for label in ["pad_top", "pad_bottom", "pad_L10", "antipad_ground_L6", "antipad_ground_L8"] {
        assert!(scene.find_shape(label).is_ok(), "missing {label}");
    }
    assert!(scene.find_shape("backdrill_bottom").is_err());
    let (lo, _) = cfg.barrel_z_range().unwrap();
    assert!(lo.abs() < 1e-12);

    let (_scene, discrete, report) = cfg.mesh().unwrap();
    assert_eq!(discrete.ports.len(), 2);
    assert_eq!(discrete.probes.len(), 0);
    let unexpected: Vec<_> = report
        .warnings
        .iter()
        .filter(|w| !w.contains("PML clearance"))
        .collect();
    assert!(unexpected.is_empty(), "{unexpected:?}");
}

#[test]
fn backdrilling_and_blind_drills_shorten_the_stub() {
    let drilled = ViaConfig::backdrilled_6layer_default();
    let stubs = drilled.stubs();
    assert_eq!(stubs.len(), 1);
    assert!((stubs[0].length_m - 0.15e-3).abs() < 1e-9, "{stubs:?}");
    let scene = drilled.build().unwrap();
    assert!(scene.find_shape("backdrill_bottom").is_ok());
    assert!(scene.find_shape("pad_L10").is_err(), "the bottom pad is drilled away");
    drilled.mesh().unwrap();

    let blind = ViaConfig::blind_6layer_default();
    assert_eq!(blind.via_kind(), ViaKind::Blind);
    assert!(blind.stubs().is_empty());
    let scene = blind.build().unwrap();
    assert!(scene.find_shape("pad_L10").is_err());
    assert!(scene.find_shape("antipad_ground_L6").is_err(), "the lower plane is below the drill");
    assert!(scene.find_shape("antipad_ground_L2").is_ok());
}

#[test]
fn unused_pads_sit_only_on_crossed_layers() {
    let mut cfg = ViaConfig::stub_6layer_default();
    cfg.exit_layer = 10;
    cfg.validate().unwrap();
    assert!(cfg.stubs().is_empty());
    assert!(cfg.build().unwrap().find_shape("nfp_L4").is_err());
    cfg.unused_pads = true;
    let scene = cfg.build().unwrap();
    assert!(scene.find_shape("nfp_L4").is_ok() && scene.find_shape("nfp_L2").is_ok());
    assert!(scene.find_shape("nfp_L0").is_err() && scene.find_shape("nfp_L10").is_err());
}

/// A slot takes away the copper between the vias of a pair, keeps return vias out, and leaves the grid as it is.
#[test]
fn a_pair_can_have_slots() {
    let mut round = ViaConfig::from_preset(ViaPreset::FourLayerDifferential);
    round.antipad_diameter_m = 0.8e-3;
    round.edit_layer(4, |own| own.antipad_diameter_m = Some(0.9e-3));
    let poured = round.clone().with_poured_signal_layers();
    for round in [&round, &poured] {
        let slotted = ViaConfig { antipad_shape: AntipadShape::Slot, ..round.clone() };
        let (scene, _, report) = slotted.mesh().unwrap();
        assert_eq!(report.grid.lines, round.mesh().unwrap().2.grid.lines);
        let (x, y) = round.via_centre();
        for i in slotted.antipad_layers() {
            let r = slotted.antipad_radius_at(i);
            let label = if i == 2 || i == 4 { "antipad_ground" } else { "pour_clear" };
            let slot = scene.bounds_of(scene.find_shape(&format!("{label}_L{i}_slot")).unwrap()).unwrap();
            let is_near = |a: f64, b: f64| (a - b).abs() < 1e-9;
            assert!(is_near(slot.min.x, x - r) && is_near(slot.max.x, x + r), "L{i}: {slot:?}");
            assert!(is_near(slot.min.y, y - 0.5e-3) && is_near(slot.max.y, y + 0.5e-3), "L{i}: {slot:?}");
        }
    }

    // Beside the middle of the slot: clear of both circles, but not of the slot. The trace there comes after both.
    let slotted = ViaConfig { antipad_shape: AntipadShape::Slot, ..round.clone() };
    let (x, y) = round.via_centre();
    let spec = round.return_vias.via;
    let beside = (x + 0.5 * 0.9e-3 + 0.9 * spec.reach_m(), y);
    assert!(!round.ground_via_conflict(&spec, beside).unwrap().contains("antipad"));
    assert!(slotted.ground_via_conflict(&spec, beside).unwrap().contains("slot"));

    // One layer can have the other shape, whichever the others have
    for (via, layer, slots) in [(&round, 2, vec![2]), (&slotted, 4, vec![2])] {
        let mut mixed = via.clone();
        let other = if via.antipad_shape == AntipadShape::Slot { AntipadShape::Round } else { AntipadShape::Slot };
        mixed.edit_layer(layer, |own| own.antipad_shape = Some(other));
        assert_eq!(mixed.slot_layers().into_iter().filter(|i| [2, 4].contains(i)).collect::<Vec<_>>(), slots);
        let scene = mixed.build().unwrap();
        let cut = [2, 4].map(|i| scene.find_shape(&format!("antipad_ground_L{i}_slot")).is_ok());
        assert_eq!(cut, [true, false]);
        assert_eq!(mixed.with_differential(false).slot_layers(), Vec::<usize>::new());
    }
    // Clear of a slot on L2 alone, which is narrower than the opening of L4
    let mut one_slot = round.clone();
    one_slot.edit_layer(2, |own| own.antipad_shape = Some(AntipadShape::Slot));
    assert!(one_slot.ground_via_conflict(&spec, beside).is_none_or(|why| !why.contains("slot")));

    let single = ViaConfig::from_preset(ViaPreset::FourLayer);
    let ignored = ViaConfig { antipad_shape: AntipadShape::Slot, ..single };
    assert!(!ignored.has_slots() && ignored.build().unwrap().find_shape("antipad_ground_L2_slot").is_err());
}

/// One antipad and one pad change only their own layer.
#[test]
fn a_layer_can_have_its_own_antipad_and_pad() {
    let mut cfg = ViaConfig::stub_6layer_default().with_poured_signal_layers();
    let sizes = |cfg: &ViaConfig| {
        let scene = cfg.build().unwrap();
        let labels = [2, 4, 6, 8, 10].into_iter().flat_map(|i| {
            [format!("antipad_ground_L{i}"), format!("pour_clear_L{i}_pad"), format!("nfp_L{i}")]
        });
        let labels = labels.chain(["pad_top".to_owned(), "pad_bottom".to_owned()]);
        let bounds = labels.filter_map(|label| Some((scene.bounds_of(scene.find_shape(&label).ok()?)?, label)));
        bounds.map(|(b, label)| (label, 1e3 * (b.max.y - b.min.y))).collect::<Vec<_>>()
    };
    let changed = |cfg: &ViaConfig, before: &[(String, f64)]| {
        let is_new = |(label, d): &(String, f64)| !before.iter().any(|(l, b)| l == label && (d - b).abs() < 1e-9);
        sizes(cfg).into_iter().filter(is_new).collect::<Vec<_>>()
    };
    let before = sizes(&cfg);
    // A plane, a poured layer, and a pad on another plane
    cfg.edit_layer(8, |own| own.antipad_diameter_m = Some(1.35e-3));
    let [(label, d)] = &changed(&cfg, &before)[..] else { panic!("{:?}", changed(&cfg, &before)) };
    assert!(label == "antipad_ground_L8" && (d - 1.35).abs() < 1e-9, "{label} {d}");
    let before = sizes(&cfg);
    cfg.edit_layer(10, |own| own.antipad_diameter_m = Some(1.45e-3));
    let [(label, d)] = &changed(&cfg, &before)[..] else { panic!("{:?}", changed(&cfg, &before)) };
    assert!(label == "pour_clear_L10_pad" && (d - 1.45).abs() < 1e-9, "{label} {d}");
    let before = sizes(&cfg);
    cfg.edit_layer(6, |own| own.pad = Some(true));
    let [(label, d)] = &changed(&cfg, &before)[..] else { panic!("{:?}", changed(&cfg, &before)) };
    assert!(label == "nfp_L6" && (d - 1e3 * cfg.pad_diameter_m).abs() < 1e-9, "{label} {d}");
    cfg.validate().unwrap();
    // The size of an unused pad, and of one with a trace
    for (layer, name, mm) in [(6, "nfp_L6", 0.5), (cfg.exit_layer, "pad_bottom", 0.55)] {
        let before = sizes(&cfg);
        cfg.edit_layer(layer, |own| own.pad_diameter_m = Some(mm * 1e-3));
        let [(label, d)] = &changed(&cfg, &before)[..] else { panic!("{:?}", changed(&cfg, &before)) };
        assert!(label == name && (d - mm).abs() < 1e-9, "{label} {d}");
    }
    cfg.validate().unwrap();

    // A layer can also be the only one without a pad
    cfg.unused_pads = true;
    cfg.edit_layer(6, |own| own.pad = Some(false));
    assert!([2, 8].iter().all(|&i| cfg.has_pad(i)) && !cfg.has_pad(6));
    // The antipads of the others still follow the shared one
    cfg.antipad_diameter_m = 1.5e-3;
    assert_eq!([2, 6, 8, 10].map(|i| 1e3 * cfg.antipad_diameter_at(i)), [1.5, 1.5, 1.35, 1.45]);
    cfg.edit_layer(0, |own| own.antipad_diameter_m = Some(0.6e-3));
    assert!(cfg.validate().unwrap_err().contains("pad on L0 touches the pour"));
}

#[test]
fn unused_pads_sit_inside_the_antipads() {
    let mut cfg = ViaConfig::coax_4layer(0.05e-3);
    let planes = cfg.stackup.plane_layer_indices();
    let pads = |cfg: &ViaConfig| {
        let scene = cfg.build().unwrap();
        planes.iter().filter(|layer| scene.find_shape(&format!("nfp_L{layer}")).is_ok()).count()
    };
    assert_eq!(pads(&cfg), 0);
    cfg.unused_pads = true;
    assert_eq!(pads(&cfg), planes.len());
    // One as large as its antipad would touch the plane
    cfg.antipad_diameter_m = cfg.pad_diameter_m;
    assert!(!cfg.has_pad(planes[0]));
}

/// The grid is the same for each drill, so the drill can't seem to change the impedance of the traces.
#[test]
fn the_drill_does_not_move_the_grid() {
    let presets = [ViaPreset::FourLayer, ViaPreset::FourLayerToInnerDifferential, ViaPreset::SixLayerBackdrilled];
    for (preset, cells_mm) in presets.into_iter().flat_map(|p| [(p, 0.05), (p, 0.2)]) {
        let mut cfg = ViaConfig { resolution_m: cells_mm * 1e-3, ..ViaConfig::from_preset(preset) };
        let mut grid_with = |drill_mm: f64| {
            cfg.drill_diameter_m = drill_mm * 1e-3;
            cfg.mesh().unwrap().2.grid
        };
        let grid = grid_with(0.3);
        for drill_mm in [0.2, 0.33, 0.36] {
            assert_eq!(grid_with(drill_mm).lines, grid.lines, "{preset:?}, cells {cells_mm}, drill {drill_mm}");
        }
        let yc = 0.5 * cfg.board_width_m;
        let edge = yc + 0.5 * cfg.trace_width_at(FeedEnd::Entry).unwrap();
        if !cfg.is_differential() {
            assert!(grid.lines.y.iter().any(|y| (y - edge).abs() < 1e-9), "{preset:?}, cells {cells_mm}");
        }
    }
}

fn clean_mesh_warnings(report: &MeshReport) -> Vec<&String> {
    report
        .warnings
        .iter()
        .filter(|w| !w.contains("PML clearance"))
        .collect()
}

#[test]
fn pour_floods_the_feed_layers_and_clears_traces_and_pads() {
    let pour = CoplanarPour::default();
    let cfg = ViaConfig {
        pour,
        ..ViaConfig::coax_4layer(0.05e-3)
    }
    .with_poured_feeds();
    cfg.validate().unwrap();
    let (scene, _discrete, report) = cfg.mesh().unwrap();
    let warnings = clean_mesh_warnings(&report);
    assert!(warnings.is_empty(), "{warnings:?}");
    for label in ["pour_L0", "pour_L6", "pour_clear_L0_entry", "pour_clear_L6_exit"] {
        assert!(scene.find_shape(label).is_ok(), "missing {label}");
    }

    let [l4, _, _, l1] = cfg.layers_z();
    let (vx, yc) = cfg.via_centre();
    let w = cfg.resolved_trace_width_m().unwrap();
    let (g, pad_r) = (pour.trace_gap_m, 0.5 * cfg.pad_diameter_m);
    let x_entry = 0.5 * (cfg.port1_x_m() + vx);
    let x_exit = 0.5 * (vx + cfg.port2_x_m());
    // Along the entry trace on L1: trace, gap, pour.
    assert!(sheet_has_pec_at(&report, l1, x_entry, yc));
    assert!(!sheet_has_pec_at(&report, l1, x_entry, yc + 0.5 * w + 0.5 * g));
    assert!(sheet_has_pec_at(&report, l1, x_entry, yc + 0.5 * w + g + 0.3e-3));
    // Past the via on L1 there is no trace, so the pour runs up to the pad clearance.
    assert!(!sheet_has_pec_at(&report, l1, vx + pad_r + 0.5 * POUR_PAD_GAP_M, yc));
    assert!(sheet_has_pec_at(&report, l1, vx + pad_r + POUR_PAD_GAP_M + 0.3e-3, yc));
    assert!(sheet_has_pec_at(&report, l1, x_exit, yc));
    // And the other way round on L4.
    assert!(sheet_has_pec_at(&report, l4, x_entry, yc));
    assert!(!sheet_has_pec_at(&report, l4, x_exit, yc - 0.5 * w - 0.5 * g));
    assert!(sheet_has_pec_at(&report, l4, x_exit, yc));
}

#[test]
fn pour_follows_the_differential_dogbones_and_every_signal_layer() {
    // A wide pitch, so the traces fan out to the pads along dogbones.
    let diff = ViaConfig {
        topology: ViaTopology::Differential {
            via_pitch_m: 1.6e-3,
            trace_gap_m: 0.25e-3,
        },
        ..ViaConfig::diff_coax_4layer(0.05e-3)
    }
    .with_poured_feeds();
    assert!(diff.dogbone_dx_m().unwrap() > 0.0);
    let scene = diff.build().unwrap();
    for label in [
        "pour_clear_L0_entry_dogbone_p",
        "pour_clear_L0_entry_elbow_n",
        "pour_clear_L6_exit_dogbone_n",
        "pour_clear_L0_pad_p",
    ] {
        assert!(scene.find_shape(label).is_ok(), "missing {label}");
    }
    let (_scene, _d, report) = diff.mesh().unwrap();
    let warnings = clean_mesh_warnings(&report);
    assert!(warnings.is_empty(), "{warnings:?}");

    // Every signal layer: L6 is drilled through so it gets a pad clearance; the stub ends there.
    let stub = ViaConfig::stub_6layer_default().with_poured_signal_layers();
    let scene = stub.build().unwrap();
    for label in ["pour_L0", "pour_L4", "pour_L10", "pour_clear_L10_pad", "pour_clear_L4_exit"] {
        assert!(scene.find_shape(label).is_ok(), "missing {label}");
    }
    assert!(scene.find_shape("pour_clear_L10_exit").is_err());
    let blind = ViaConfig {
        drill: ViaSpan::Layers { top: 0, bottom: 4 },
        ..stub.clone()
    };
    assert!(blind.build().unwrap().find_shape("pour_clear_L10_pad").is_err());
    let (_scene, _d, report) = stub.mesh().unwrap();
    let warnings = clean_mesh_warnings(&report);
    assert!(warnings.is_empty(), "{warnings:?}");
}

#[test]
fn pour_rejects_gaps_that_leave_no_room() {
    let mut cfg = ViaConfig::coax_4layer_default().with_poured_feeds();
    cfg.pour = CoplanarPour {
        trace_gap_m: 0.0,
        ..CoplanarPour::default()
    };
    assert!(cfg.validate().is_err());
    cfg.pour = CoplanarPour {
        trace_gap_m: 4.0e-3,
        ..CoplanarPour::default()
    };
    assert!(cfg.validate().is_err());
}

/// A through-hole ring on the 4-layer board, placed automatically.
fn through_ring_4layer(count: usize, shape: ViaShape) -> ViaConfig {
    ViaConfig {
        return_vias: ReturnViaRing {
            via: GroundViaSpec {
                shape,
                ..ReturnViaRing::default().via
            },
            angles: RingAngles::Auto { count },
            ..ReturnViaRing::default()
        },
        ..ViaConfig::coax_4layer(0.05e-3)
    }
}

#[test]
fn through_hole_ring_keeps_clear_of_the_traces_and_stays_mirrored() {
    let cfg = through_ring_4layer(6, ViaShape::Round);
    cfg.validate().unwrap();
    let ring = cfg.return_vias.clone();
    let (vx, yc) = cfg.via_centre();
    let positions = cfg.return_via_positions();
    assert_eq!(positions.len(), 6);
    let half_w = 0.5 * cfg.resolved_trace_width_m().unwrap();
    for &(x, y) in &positions {
        assert!(((x - vx).hypot(y - yc) - ring.distance_m).abs() < 1e-12);
        // Off the trace by the via radius and the minimum copper clearance.
        let clear = (y - yc).abs() - half_w - ring.via.reach_m();
        assert!(clear > via_3d::MIN_COPPER_CLEARANCE_M, "via at ({x}, {y}) is {clear} m off the trace");
        assert!(
            positions.iter().any(|&(px, py)| (px - x).abs() < 1e-12 && (py - (2.0 * yc - y)).abs() < 1e-12),
            "via at ({x}, {y}) has no mirror image"
        );
    }

    let (scene, discrete, report) = cfg.mesh().unwrap();
    let warnings = clean_mesh_warnings(&report);
    assert!(warnings.is_empty(), "{warnings:?}");
    // No via on the X axis: the core probes take an L-shaped path to each return via instead.
    assert!(!cfg.has_axis_return_vias());
    let paths = cfg.core_voltage_paths();
    assert_eq!(paths.len(), 6);
    let legs: usize = paths.iter().map(Vec::len).sum();
    assert_eq!(discrete.probes.len(), 2 * (legs + 1), "two planes of legs and a current loop");
    assert!(cfg.coax_z0_2d().unwrap().unwrap() > 0.0);
    assert!(cfg.coax_z0_closed_form().is_none(), "the ring is not even");
    // Each via runs the full board, through both surface layers.
    let [l4, _, _, l1] = cfg.layers_z();
    for (k, &(x, y)) in positions.iter().enumerate() {
        let id = scene.find_shape(&format!("return_via_{k}")).unwrap();
        for z in [l4 + 1e-6, 0.5 * (l1 + l4), l1 - 1e-6] {
            let cell = report.grid.cell_at(Vector3::new(x, y, z)).unwrap();
            assert_eq!(report.owner(cell), Some(id), "via {k} at z {z}");
        }
    }
}

#[test]
fn even_buried_ring_keeps_its_closed_form_and_core_probes() {
    let cfg = ViaConfig::coax_4layer_default();
    cfg.validate().unwrap();
    assert!(cfg.has_axis_return_vias());
    let two_d = cfg.coax_z0_2d().unwrap().unwrap();
    let closed = cfg.coax_z0_closed_form().unwrap().unwrap();
    assert!((two_d / closed - 1.0).abs() < 0.03, "{two_d} vs {closed}");
    let (_scene, discrete, _report) = cfg.mesh().unwrap();
    assert_eq!(discrete.probes.len(), 10, "8 voltage paths and 2 current loops");
}

#[test]
fn ring_rejects_vias_on_the_trace_and_says_why() {
    let mut cfg = through_ring_4layer(6, ViaShape::Round);
    cfg.return_vias.angles = RingAngles::Explicit(vec![90.0, 180.0, 270.0]);
    let err = cfg.validate().unwrap_err();
    assert!(err.contains("180°") && err.contains("entry trace"), "{err}");

    // A ring inside the antipad has nowhere to put a via.
    let ring = &mut cfg.return_vias;
    ring.angles = RingAngles::Auto { count: 4 };
    ring.distance_m = 0.6e-3;
    let err = cfg.validate().unwrap_err();
    assert!(err.contains("no room"), "{err}");

    // Through-hole vias also keep the pour's gap from the trace.
    let poured = through_ring_4layer(6, ViaShape::Round).with_poured_feeds();
    poured.validate().unwrap();
    let (_, yc) = poured.via_centre();
    let half_w = 0.5 * poured.resolved_trace_width_m().unwrap();
    let reach = poured.return_vias.via.reach_m();
    for (_, y) in poured.return_via_positions() {
        assert!((y - yc).abs() - half_w - reach > CoplanarPour::default().trace_gap_m);
    }
}

#[test]
fn square_return_vias_mesh_cleanly() {
    let cfg = through_ring_4layer(4, ViaShape::Square);
    cfg.validate().unwrap();
    let (scene, _discrete, report) = cfg.mesh().unwrap();
    let warnings = clean_mesh_warnings(&report);
    assert!(warnings.is_empty(), "{warnings:?}");
    let ring = &cfg.return_vias;
    let s = ring.via.half_width_m();
    assert!((s - 0.5 * ring.via.radius_m() / via_3d::SQUARE_VIA_EQUIVALENT_RADIUS).abs() < 1e-15);
    // A grid-aligned square box, as tall as the board.
    let (x, y) = cfg.return_via_positions()[0];
    let id = scene.find_shape("return_via_0").unwrap();
    let b = scene.bounds_of(id).unwrap();
    let [l4, _, _, l1] = cfg.layers_z();
    assert!((b.min.x - (x - s)).abs() < 1e-12 && (b.max.y - (y + s)).abs() < 1e-12);
    assert!(b.min.z <= l4 && b.max.z >= l1);
}

#[test]
fn differential_ring_mirrors_across_the_pair() {
    let mut cfg = ViaConfig::diff_coax_4layer(0.05e-3);
    let ring = &mut cfg.return_vias;
    ring.via.span = ViaSpan::Through;
    ring.angles = RingAngles::Auto { count: 3 };
    cfg.validate().unwrap();
    let (_, yc) = cfg.via_centre();
    let positions = cfg.return_via_positions();
    assert_eq!(positions.len(), 6);
    let (plus, minus) = positions.split_at(3);
    for (p, m) in plus.iter().zip(minus) {
        assert!(p.1 > yc && m.1 < yc);
        assert!((p.0 - m.0).abs() < 1e-12 && (p.1 - yc + (m.1 - yc)).abs() < 1e-12);
    }
    let (_scene, _discrete, report) = cfg.mesh().unwrap();
    let warnings = clean_mesh_warnings(&report);
    assert!(warnings.is_empty(), "{warnings:?}");
    assert!(cfg.diff_coax_2d().unwrap().unwrap().z_diff_ohms > 0.0);
}

/// The 4-layer board with a pour and a stitching fence set up by `fence`.
fn fenced_4layer(fence: StitchingFence) -> ViaConfig {
    ViaConfig {
        pour: CoplanarPour {
            fence: Some(fence),
            ..CoplanarPour::default()
        },
        ..ViaConfig::coax_4layer(0.05e-3)
    }
    .with_poured_feeds()
}

fn with_fence(cfg: &mut ViaConfig) -> &mut StitchingFence {
    cfg.pour.fence.as_mut().unwrap()
}

#[test]
fn fence_rows_are_evenly_spaced_from_the_ports_inwards() {
    let cfg = fenced_4layer(StitchingFence::default());
    cfg.validate().unwrap();
    // The rows sit beside the traces, so lay them out with the solved trace width build uses.
    cfg.solve_auto_widths_2d().unwrap();
    let layout = cfg.fence_layout().unwrap().unwrap();
    // λ/20 at 10 GHz in the FR-4 (εr 4.4) the through-hole fence passes.
    assert!((layout.epsilon_r - 4.4).abs() < 1e-6);
    let lambda = 299_792_458.0 / (10e9 * 4.4f64.sqrt());
    assert!((layout.pitch_m / (lambda / 20.0) - 1.0).abs() < 1e-6);

    let fence = StitchingFence::default();
    let reach = fence.via.reach_m();
    let (vx, _) = cfg.via_centre();
    assert_eq!(layout.rows.len(), 4, "both sides of both channels");
    for row in &layout.rows {
        assert!(row.len() >= 4, "{row:?}");
        // The first via as near its port as it may go, the rest a whole number of pitches on.
        let (x0, y0) = row[0];
        let near_port = if x0 < vx { x0 - cfg.port1_x_m() } else { cfg.port2_x_m() - x0 };
        assert!((near_port - reach).abs() < 1e-6, "first via {near_port} m from its port");
        for &(x, y) in row {
            assert_eq!(y, y0);
            let steps = (x - x0).abs() / layout.pitch_m;
            assert!((steps - steps.round()).abs() < 1e-9, "via at {x} is off the pitch");
            assert!((x - vx).abs() > cfg.antipad_radius_m() + reach);
        }
    }

    // Exact meshing puts every via where the layout says, with its edges on grid lines.
    let (scene, _, report) = cfg.mesh().unwrap();
    let warnings = clean_mesh_warnings(&report);
    assert!(warnings.is_empty(), "{warnings:?}");
    let s = fence.via.half_width_m();
    for (k, (x, y)) in layout.vias().enumerate() {
        let b = scene.bounds_of(scene.find_shape(&format!("fence_via_{k}")).unwrap()).unwrap();
        assert!((b.min.x - (x - s)).abs() < 1e-12 && (b.max.y - (y + s)).abs() < 1e-12);
        for (axis, v) in [(Axis3D::X, b.min.x), (Axis3D::X, b.max.x), (Axis3D::Y, b.min.y)] {
            assert!(report.grid.nearest_line(axis, v).1.abs() < 1e-9);
        }
    }
}

#[test]
fn fence_pitch_follows_its_rule_and_rejects_settings_that_cannot_work() {
    let pitch = |p: FencePitch| {
        let mut cfg = fenced_4layer(StitchingFence::default());
        with_fence(&mut cfg).pitch = p;
        cfg.validate().map(|()| cfg.fence_layout().unwrap().unwrap().pitch_m)
    };
    let rf = pitch(StitchingFence::default().pitch).unwrap();
    let emi = pitch(FencePitch::PerWavelength {
        per_wavelength: FencePitch::EMI_PER_WAVELENGTH,
        freq_hz: 10e9,
    })
    .unwrap();
    assert!((emi / rf - 2.0).abs() < 1e-12, "λ/10 is twice λ/20");
    assert_eq!(pitch(FencePitch::Fixed(0.8e-3)).unwrap(), 0.8e-3);

    let err = pitch(FencePitch::PerWavelength { per_wavelength: 20.0, freq_hz: 0.0 }).unwrap_err();
    assert!(err.contains("frequency"), "{err}");
    let err = pitch(FencePitch::PerWavelength { per_wavelength: 0.0, freq_hz: 10e9 }).unwrap_err();
    assert!(err.contains("per wavelength"), "{err}");
    // λ/20 at 40 GHz is about 0.18 mm, narrower than a 0.3 mm via.
    let err = pitch(FencePitch::PerWavelength { per_wavelength: 20.0, freq_hz: 40e9 }).unwrap_err();
    assert!(err.contains("no room"), "{err}");
    assert!(pitch(FencePitch::Fixed(0.2e-3)).is_err());

    // Build reports the same errors, without a GPU or a UI.
    let mut cfg = fenced_4layer(StitchingFence::default());
    with_fence(&mut cfg).edge_offset_m = -1e-4;
    assert!(cfg.validate().is_err() && cfg.build().is_err());
    let mut cfg = fenced_4layer(StitchingFence::default());
    with_fence(&mut cfg).via.span = ViaSpan::Layers { top: 0, bottom: 0 };
    assert!(cfg.build().unwrap_err().contains("copper layer"));

    // Through-hole return vias and the fence keep apart.
    let mut both = fenced_4layer(StitchingFence::default());
    both.return_vias = ReturnViaRing::default();
    both.validate().unwrap();
    let ring = both.return_via_positions();
    let ring_reach = ReturnViaRing::default().via.reach_m();
    let reach = StitchingFence::default().via.reach_m();
    for (x, y) in both.fence_positions() {
        assert!(ring.iter().all(|&(rx, ry)| (rx - x).hypot(ry - y) > reach + ring_reach));
    }
}

#[test]
fn snapped_fence_adds_no_grid_lines() {
    let fenced = fenced_4layer(StitchingFence {
        meshing: FenceMeshing::Snapped,
        ..StitchingFence::default()
    });
    fenced.validate().unwrap();
    let mut bare = fenced.clone();
    bare.pour.fence = None;
    let (_, _, bare_report) = bare.mesh().unwrap();
    let (scene, _, report) = fenced.mesh().unwrap();
    for axis in Axis3D::ALL {
        assert_eq!(
            report.grid.lines.get_axis(axis),
            bare_report.grid.lines.get_axis(axis),
            "the fence changed the {axis:?} grid"
        );
    }
    let warnings = clean_mesh_warnings(&report);
    assert!(warnings.is_empty(), "{warnings:?}");
    let vias: Vec<_> = (0..)
        .map_while(|k| scene.find_shape(&format!("fence_via_{k}")).ok())
        .collect();
    assert!(vias.len() >= 8, "only {} fence vias", vias.len());
    let [l4, _, _, l1] = fenced.layers_z();
    for &id in &vias {
        let b = scene.bounds_of(id).unwrap();
        for (axis, v) in [(Axis3D::X, b.min.x), (Axis3D::X, b.max.x), (Axis3D::Y, b.min.y), (Axis3D::Y, b.max.y)] {
            assert!(report.grid.nearest_line(axis, v).1.abs() < 1e-12);
        }
        assert!(b.min.z <= l4 && b.max.z >= l1);
        let c = Vector3::new(0.5 * (b.min.x + b.max.x), 0.5 * (b.min.y + b.max.y), 0.5 * (l1 + l4));
        assert_eq!(report.owner(report.grid.cell_at(c).unwrap()), Some(id));
    }
}

#[test]
fn core_voltage_paths_reach_each_return_via() {
    // Even ring with vias on the axes: the four straight paths.
    let even = ViaConfig::coax_4layer_default();
    let paths = even.core_voltage_paths();
    assert_eq!(paths.len(), 4);
    assert!(paths.iter().all(|p| p.len() == 1));

    // A through-hole ring off the axes: every path's legs join end to end, from the barrel to
    // a return via, and each leg's sign follows its direction.
    let cfg = ViaConfig {
        return_vias: ReturnViaRing::default(),
        ..ViaConfig::coax_4layer_default()
    };
    let vias = cfg.return_via_positions_rel();
    for path in cfg.core_voltage_paths() {
        assert_eq!(path[0].from, (0.0, 0.0));
        for w in path.windows(2) {
            assert_eq!(w[0].to, w[1].from);
        }
        let end = path.last().unwrap().to;
        assert!(vias.iter().any(|&v| (v.0 - end.0).hypot(v.1 - end.1) < 1e-12));
        for leg in &path {
            let d = match leg.axis {
                Axis3D::X => leg.to.0 - leg.from.0,
                _ => leg.to.1 - leg.from.1,
            };
            assert_eq!(leg.sign, d.signum());
        }
    }

    // A via just off an axis gets no leg too short for the mesh, and is still reached.
    let coarse = ViaConfig { resolution_m: 0.1e-3, ..ViaConfig::from_preset(ViaPreset::FourLayer) };
    let ring = &coarse.return_vias;
    let vias = coarse.return_via_positions_rel();
    let paths = coarse.core_voltage_paths();
    assert_eq!(paths.len(), vias.len());
    for path in paths {
        for leg in &path {
            assert!((leg.to.0 - leg.from.0).hypot(leg.to.1 - leg.from.1) >= coarse.resolution_m);
        }
        let end = path.last().unwrap().to;
        assert!(vias.iter().any(|&v| (v.0 - end.0).hypot(v.1 - end.1) < ring.via.radius_m()));
    }
    coarse.mesh().unwrap();
}

#[test]
fn feed_widths_come_from_the_2d_solver() {
    // A bare microstrip: the 2D solve agrees with Hammerstad–Jensen, and the bottom feed (solved
    // on the board turned over) matches the top one.
    let bare = ViaConfig::coax_4layer(0.1e-3);
    bare.solve_auto_widths_2d().unwrap();
    let top = bare.solved_feed(FeedEnd::Entry).unwrap().unwrap();
    let bottom = bare.solved_feed(FeedEnd::Exit).unwrap().unwrap();
    assert!((top.z_ohms - 50.0).abs() <= via_3d::FEED_WIDTH_TOLERANCE_OHMS * 2.0);
    assert!((top.width_m / bottom.width_m - 1.0).abs() < 1e-6);
    let formula = bare.formula_trace_width_at(FeedEnd::Entry).unwrap();
    assert!((top.width_m / formula - 1.0).abs() < 0.03, "{} vs {formula}", top.width_m);
    assert_eq!(bare.trace_width_at(FeedEnd::Entry).unwrap(), top.width_m);

    // Coplanar ground pulls the impedance down, so the solved trace is narrower than the
    // formula's, which knows nothing of the pour; build uses the solved width.
    let poured = bare.clone().with_poured_feeds();
    let scene = poured.build().unwrap();
    let solved = poured.solved_feed(FeedEnd::Entry).unwrap().unwrap();
    assert!(solved.width_m < 0.95 * formula, "{} vs {formula}", solved.width_m);
    assert!((solved.z_ohms - 50.0).abs() <= via_3d::FEED_WIDTH_TOLERANCE_OHMS * 2.0);
    let trace = scene.bounds_of(scene.find_shape("trace_top").unwrap()).unwrap();
    assert!(((trace.max.y - trace.min.y) - solved.width_m).abs() < 1e-9);

    // A set width gets its impedance solved instead.
    let fixed = ViaConfig { trace_width: TraceWidth::FixedM(0.5e-3), ..bare.clone() };
    let z = fixed.solve_feed_2d(FeedEnd::Entry).unwrap();
    assert_eq!(z.width_m, 0.5e-3);
    assert!(z.z_ohms > 55.0, "a narrower trace is higher impedance: {}", z.z_ohms);

    // A target no width can reach says so.
    let impossible = ViaConfig { trace_width: TraceWidth::AutoTargetOhms(3.0), ..bare };
    assert!(impossible.solve_feed_2d(FeedEnd::Entry).is_err());
    assert!(impossible.build().is_err());
}

#[test]
fn offset_stripline_and_pair_feeds_solve_in_2d() {
    let stub = ViaConfig::stub_6layer(0.1e-3);
    let exit = stub.solve_feed_2d(FeedEnd::Exit).unwrap();
    assert!((exit.z_ohms - 50.0).abs() <= via_3d::FEED_WIDTH_TOLERANCE_OHMS * 2.0);
    assert!(exit.eps_eff > 4.0, "a stripline's field is all in the dielectric");

    let pair = ViaConfig::diff_coax_4layer(0.1e-3);
    let entry = pair.solve_feed_2d(FeedEnd::Entry).unwrap();
    assert!((entry.z_ohms - 100.0).abs() <= via_3d::FEED_WIDTH_TOLERANCE_OHMS * 2.0);
}

#[pollster::test]
async fn gpu_through_hole_ring_core_impedance_matches_the_2d_solve() {
    let ctx = get_test_context().await;
    let cfg = ViaConfig {
        return_vias: ReturnViaRing::default(),
        ..ViaConfig::coax_4layer(0.1e-3)
    };
    assert!(!cfg.has_axis_return_vias());
    let res = simulate_via(&ctx, &cfg).await.unwrap();
    let via_z = res.via_impedance.as_ref().expect("core Z0 from the L-shaped paths");
    let z0 = via_z.median_z0_ohms.expect("median Z0");
    let theory = via_z.theory_2d_ohms.expect("2D theory Z0");
    assert!(
        (z0 / theory - 1.0).abs() < cfg.coax_z0_tolerance(),
        "via Z0 {z0:.2} vs 2D {theory:.2}"
    );
}

#[test]
fn every_preset_is_valid_and_drilled_only_through() {
    let presets = ViaConfig::presets();
    let mut names: Vec<_> = presets.iter().map(|(n, _)| *n).collect();
    names.dedup();
    assert_eq!(names.len(), presets.len());
    for (name, cfg) in &presets {
        cfg.validate().unwrap_or_else(|e| panic!("{name}: {e}"));
        assert!(
            cfg.return_via_problems().iter().all(Option::is_none),
            "{name}: {:?}",
            cfg.return_via_problems()
        );
    }

    // Everything a cheap fab can build: through-hole drills, return vias and fence alike.
    for (name, cfg) in &presets {
        assert_eq!(cfg.drill, ViaSpan::Through, "{name}");
        assert_eq!(cfg.return_vias.via.span, ViaSpan::Through, "{name}");
        assert!(!cfg.return_via_positions().is_empty(), "{name}");
        if let Some(fence) = cfg.fence() {
            assert_eq!(fence.via.span, ViaSpan::Through, "{name}");
        }
    }
    let by_name = |name: &str| presets.iter().find(|(n, _)| *n == name).unwrap().1.clone();

    // Two layers: each poured layer is the other's ground. One return via either side of a
    // single via, one beside each barrel of a pair.
    let two = by_name("2-layer, through-hole");
    assert_eq!(two.copper_indices().len(), 2);
    assert_eq!(two.pour_layer_indices(), two.copper_indices());
    assert_eq!(two.feed(FeedEnd::Entry).unwrap().ref_plane_idx, 2);
    assert_eq!(two.return_via_positions().len(), 2);
    assert!(two.fence_layout().unwrap().unwrap().vias().count() >= 8, "fence along every channel");
    let pair = by_name("2-layer, through-hole, differential");
    assert!(pair.is_differential());
    assert_eq!(pair.return_via_positions().len(), 2);

    // The stub is on the 6-layer board, once as drilled and once backdrilled.
    let stub = by_name("6-layer, through via with stub");
    let drilled = by_name("6-layer, backdrilled");
    assert!(stub.stubs()[0].length_m > 1.0e-3);
    assert!(drilled.stubs()[0].length_m < 0.2e-3);
    // Stripline to stripline: in and out on inner layers, no pour needed between the planes.
    let inner = by_name("6-layer, stripline to stripline");
    assert!(matches!(inner.feed(FeedEnd::Entry).unwrap().line, FeedLine::Stripline { .. }));
    assert!(matches!(inner.feed(FeedEnd::Exit).unwrap().line, FeedLine::Stripline { .. }));
    // Return vias without a pour.
    let ring = by_name("4-layer, return ring without pour");
    assert!(ring.pour_layer_indices().is_empty() && ring.return_via_positions().len() == 6);

    // Picking a preset keeps the cell size.
    let fine = ViaConfig::preset_at_resolution(1, 0.025e-3).unwrap();
    assert_eq!(fine.resolution_m, 0.025e-3);
    assert_eq!(ViaConfig { resolution_m: pair.resolution_m, ..fine }, pair);
}

#[test]
fn preset_pads_cover_their_traces_as_simulated() {
    for (name, cfg) in ViaConfig::presets() {
        cfg.solve_auto_widths_2d().unwrap();
        cfg.validate().unwrap_or_else(|e| panic!("{name}: {e}"));
        for end in [FeedEnd::Entry, FeedEnd::Exit] {
            let w = cfg.trace_width_at(end).unwrap();
            assert!(cfg.pad_diameter_m >= w, "{name}: {w} m trace, {} m pad", cfg.pad_diameter_m);
        }
        // No preset's pair runs straight onto its pads, so each trace turns in at 45°.
        if cfg.is_differential() {
            let scene = cfg.build().unwrap();
            for label in ["dogbone_top_p", "dogbone_top_n", "dogbone_bottom_p", "dogbone_bottom_n"] {
                assert!(scene.find_shape(label).is_ok(), "{name}: missing {label}");
            }
        }
    }
}

/// Each trace takes its own width, or the exit follows the entry's setting.
#[test]
fn entry_and_exit_widths_are_set_apart() {
    let cfg = ViaConfig {
        trace_width: TraceWidth::FixedM(0.4e-3),
        exit_trace_width: Some(TraceWidth::FixedM(0.2e-3)),
        ..ViaConfig::from_preset(ViaPreset::FourLayerToInner)
    };
    let (scene, _, report) = cfg.mesh().unwrap();
    assert!(clean_mesh_warnings(&report).is_empty());
    for (label, w) in [("trace_top", 0.4e-3), ("trace_bottom", 0.2e-3)] {
        let b = scene.bounds_of(scene.find_shape(label).unwrap()).unwrap();
        assert!((b.max.y - b.min.y - w).abs() < 1e-12, "{label}: {b:?}");
    }
    let z = |c: &ViaConfig| (c.feed_impedance_ohms().unwrap(), c.exit_feed_impedance_ohms().unwrap());
    let wider = ViaConfig { exit_trace_width: Some(TraceWidth::FixedM(0.3e-3)), ..cfg.clone() };
    assert_eq!(z(&wider).0, z(&cfg).0);
    assert!(z(&wider).1 < z(&cfg).1);
    let linked = ViaConfig { exit_trace_width: None, ..cfg };
    assert_eq!(linked.trace_width_at(FeedEnd::Exit).unwrap(), 0.4e-3);
    assert!(!linked.feeds_match(), "the same width on another layer is another line");
    assert!(ViaConfig::from_preset(ViaPreset::FourLayer).feeds_match());
}

/// Whether equal traces count as equal must not depend on which of them the 2D solver has done yet.
#[test]
fn equal_traces_share_their_solve_and_match_before_it() {
    for (name, cfg) in ViaConfig::presets() {
        // A target that no other test solves
        let mut cfg = cfg;
        cfg.set_target_ohms(if cfg.is_differential() { 97.0 } else { 48.0 });
        let is_match = cfg.feeds_match();
        cfg.solve_feed_2d(FeedEnd::Entry).unwrap();
        assert_eq!(cfg.feeds_match(), is_match, "{name}: with only the entry solved");
        let is_top_to_bottom = cfg.feed_idx(FeedEnd::Exit) == cfg.stackup.layers.iter().rposition(|l| l.is_copper());
        if is_match && is_top_to_bottom {
            assert!(cfg.solved_feed(FeedEnd::Exit).is_some(), "{name}: the exit needs a solve of its own");
        }
    }
}

/// `None` for copper.
fn relative_permittivity(m: &ec_fdtd_3d::Material) -> Option<f32> {
    match m.kind {
        MaterialKind::Pec => None,
        MaterialKind::Dielectric { epsilon_r, .. } => Some(epsilon_r),
    }
}

/// Every copper part of a layer spans the layer's own thickness, and dielectric heights stay as set.
#[test]
fn copper_takes_its_layers_thickness() {
    let mut cfg = ViaConfig::from_preset(ViaPreset::FourLayerToInnerDifferential);
    // A different thickness on every layer, and solder mask on top.
    let copper = cfg.copper_indices();
    for (&idx, t_um) in copper.iter().zip([70.0, 30.0, 40.0, 50.0]) {
        cfg.stackup.set_layer_thickness_m(idx, t_um * 1e-6);
    }
    let heights = |cfg: &ViaConfig| -> Vec<f64> {
        let spans = cfg.layer_z_spans().unwrap();
        (0..spans.len()).map(|i| spans[i].1 - spans[i].0).collect()
    };
    let set: Vec<f64> = cfg.stackup.layers.iter().map(|l| l.thickness_m).collect();
    assert!(heights(&cfg).iter().zip(&set).all(|(a, b)| (a - b).abs() < 1e-12));

    let (scene, _, report) = cfg.mesh().unwrap();
    let warnings = clean_mesh_warnings(&report);
    assert!(warnings.is_empty(), "{warnings:?}");
    let spans = cfg.layer_z_spans().unwrap();
    let parts = [
        (0, vec!["trace_top_p", "elbow_top_p", "dogbone_top_n", "pad_top_p", "pour_L0", "pour_clear_L0_entry"]),
        (1, vec!["ground_L2", "antipad_ground_L2_p"]),
        (2, vec!["trace_bottom_p", "dogbone_bottom_p", "pad_bottom_n", "pour_L4", "pour_clear_L4_pad_p"]),
        (3, vec!["ground_L6"]),
    ];
    for (n, labels) in parts {
        let (z0, z1) = spans[copper[n]];
        for label in labels {
            let b = scene.bounds_of(scene.find_shape(label).unwrap()).unwrap();
            assert!((b.min.z - z0).abs() < 1e-12 && (b.max.z - z1).abs() < 1e-12, "{label}: {b:?}");
        }
        for z in [z0, z1] {
            assert!(report.grid.nearest_line(Axis3D::Z, z).1.abs() < 1e-9, "T{n} is off the grid");
        }
    }

    // The holes in inner copper are filled with the board's dielectric, and the gaps in bare
    // surface copper with air.
    let (vx, yc) = cfg.via_centre();
    let er = |x: f64, y: f64, idx: usize| {
        let z = 0.5 * (spans[idx].0 + spans[idx].1);
        let (material, _) = scene.eval_volume(Vector3::new(x, y, z));
        relative_permittivity(scene.material(material).unwrap())
    };
    let antipad = vx + 0.5 * (0.5 * cfg.pad_diameter_m + cfg.antipad_radius_m());
    let barrel_y = cfg.barrel_centres()[0].1;
    assert_eq!(er(antipad, barrel_y, copper[1]), Some(4.4));
    let between = (cfg.port1_x_m() + 1e-3, yc);
    assert_eq!(er(between.0, between.1, copper[0]), Some(1.0));
    assert_eq!(er(cfg.port2_x_m() - 1e-3, yc, copper[2]), Some(4.4));
    assert_eq!(er(cfg.port2_x_m() - 1e-3, yc, copper[1]), None, "the plane is copper");

    // Solder mask fills in round surface copper.
    let mut active = None;
    assert!(cfg.stackup.insert_top_soldermask(25e-6, 3.5, &mut active));
    cfg.follow_layers(pcb_stackup::LayerEdit::Inserted { at: 0, count: 1 });
    let scene = cfg.build().unwrap();
    let z = cfg.layer_z_spans().unwrap()[cfg.copper_indices()[0]].0 + 5e-6;
    let (material, _) = scene.eval_volume(Vector3::new(between.0, between.1, z));
    assert_eq!(relative_permittivity(scene.material(material).unwrap()), Some(3.5));
}

/// Copper keeps its thickness on every mesh, and only thin foil is rounded up, without squeezing
/// the dielectrics.
#[test]
fn copper_keeps_its_thickness_on_a_coarse_mesh() {
    let preset = ViaConfig::from_preset(ViaPreset::FourLayer);
    for (t, meshed) in [(35e-6, 35e-6), (9e-6, 25e-6)] {
        let mut cfg = ViaConfig { resolution_m: 0.1e-3, ..preset.clone() };
        cfg.stackup.set_all_copper_thickness_m(t);
        let (_, _, report) = cfg.mesh().unwrap();
        assert!(clean_mesh_warnings(&report).is_empty());
        for (idx, (z0, z1)) in cfg.layer_z_spans().unwrap().into_iter().enumerate() {
            let layer = &cfg.stackup.layers[idx];
            let expected = if layer.is_dielectric() { layer.thickness_m } else { meshed };
            assert!((z1 - z0 - expected).abs() < 1e-12, "{}", layer.name);
            for z in [z0, z1] {
                assert!(report.grid.nearest_line(Axis3D::Z, z).1.abs() < 1e-9, "{}", layer.name);
            }
        }
        let height = cfg.feed(FeedEnd::Exit).unwrap().height_m();
        assert!((height - 0.2e-3).abs() < 1e-12, "the port spans the prepreg: {height}");
    }
}

#[test]
fn a_pair_runs_straight_in_only_when_its_pads_cover_the_traces() {
    let pair = |via_pitch_m: f64, width_m: f64| ViaConfig {
        topology: ViaTopology::Differential { via_pitch_m, trace_gap_m: 0.4e-3 },
        trace_width: TraceWidth::FixedM(width_m),
        pad_diameter_m: 0.6e-3,
        ..ViaConfig::diff_coax_4layer(0.05e-3)
    };
    // Trace and via centres in line, and 0.05 mm apart with the trace still on the pad.
    assert_eq!(pair(0.8e-3, 0.4e-3).dogbone_dx_m().unwrap(), 0.0);
    assert_eq!(pair(0.9e-3, 0.4e-3).dogbone_dx_m().unwrap(), 0.0);
    // 0.15 mm apart the trace's edge is 0.05 mm off the pad, whichever side the via is on.
    assert!((pair(1.1e-3, 0.4e-3).dogbone_dx_m().unwrap() - 0.15e-3).abs() < 1e-12);
    assert!((pair(0.7e-3, 0.6e-3).dogbone_dx_m().unwrap() - 0.15e-3).abs() < 1e-12);
}

#[test]
fn via_crossing_one_plane_meshes_cleanly_without_core_probes() {
    let cfg = ViaConfig::stub_6layer_default();
    let (_scene, discrete, report) = cfg.mesh().unwrap();
    assert_eq!(discrete.ports.len(), 2);
    assert_eq!(discrete.probes.len(), 0);
    let unexpected: Vec<_> = report
        .warnings
        .iter()
        .filter(|w| !w.contains("PML clearance"))
        .collect();
    assert!(unexpected.is_empty(), "{unexpected:?}");
}

#[pollster::test]
async fn gpu_simulate_via_e2e_returns_tdr_z0_and_sparams() {
    let ctx = get_test_context().await;
    // 0.1 mm resolution (4 cells across barrel) is fast while still hitting 8% accuracy.
    let cfg = ViaConfig::coax_4layer(0.1e-3);
    let res = simulate_via(&ctx, &cfg).await.unwrap();

    assert!(res.complete);
    assert_eq!(res.steps_completed, res.total_steps);
    assert!(!res.port_voltages.v1.is_empty());
    assert!(!res.port_voltages.v2.is_empty());

    let tdr = res.tdr.as_ref().expect("TDR computed");
    let ms_z0 = res.microstrip_z0_ohms.unwrap();
    let ms_tol = cfg.microstrip_tolerance() * ms_z0;
    let top_tdr = tdr.entry_trace_ohms.expect("entry trace TDR");
    let bot_tdr = tdr.exit_trace_ohms.expect("exit trace TDR");
    assert!(
        (top_tdr - ms_z0).abs() < ms_tol,
        "top TDR {top_tdr:.2} vs {ms_z0:.2} (±{ms_tol:.2})"
    );
    assert!(
        (bot_tdr - ms_z0).abs() < ms_tol,
        "bottom TDR {bot_tdr:.2} vs {ms_z0:.2} (±{ms_tol:.2})"
    );
    assert!(!tdr.by_distance_mm.is_empty());
    // The range covers the traces and the via.
    let (lo, hi) = (tdr.z_min_ohms.unwrap(), tdr.z_max_ohms.unwrap());
    let core = tdr.via_core_ohms.unwrap();
    for z in [top_tdr, core, bot_tdr] {
        assert!((lo..=hi).contains(&z), "{z} outside {lo} to {hi}");
    }

    let via_z = res.via_impedance.as_ref().expect("two-plane via Z0");
    let z0 = via_z.median_z0_ohms.expect("median Z0");
    let theory = via_z.theory_2d_ohms.expect("2D theory Z0");
    assert!(
        (z0 / theory - 1.0).abs() < cfg.coax_z0_tolerance(),
        "via Z0 {z0:.2} vs 2D {theory:.2}"
    );

    let sp = res.sparams.as_ref().expect("S-parameters");
    assert!(!sp.freqs_ghz.is_empty());
    assert_eq!(sp.s11.len(), sp.freqs_ghz.len());
    assert_eq!(sp.s21.len(), sp.freqs_ghz.len());

    assert!(res.tail_pct_of_peak.unwrap() < 2.0);
}

#[test]
fn differential_via_meshes_cleanly_with_dogbone_and_return_rings() {
    let mut cfg = ViaConfig::diff_coax_4layer(0.05e-3);
    // Widen pitch to 1.6 mm so the 45° dogbone fanout extends clearly outside the pads.
    cfg.topology = ViaTopology::Differential {
        via_pitch_m: 1.6e-3,
        trace_gap_m: 0.25e-3,
    };
    let dogbone_dx = cfg.dogbone_dx_m().unwrap();
    assert!(dogbone_dx > 0.3e-3, "wide-pitch diff via has 45° dogbone fanout");
    let rods = cfg.return_via_positions();
    assert_eq!(rods.len(), 8, "4 vias per arc = 8 total");

    let (scene, discrete, report) = cfg.mesh().unwrap();
    // 4 lumped ports (port1_p/n, port2_p/n at port_ohms / 2 per leg) + 6 core probes
    assert_eq!(discrete.ports.len(), 4);
    for port in &discrete.ports {
        assert!((f64::from(port.impedance_ohms) - 0.5 * cfg.port_ohms).abs() < 1e-4);
    }
    assert_eq!(discrete.probes.len(), 6);
    assert!(discrete.dt > 0.0 && discrete.dt.is_finite());

    let unexpected: Vec<_> = report
        .warnings
        .iter()
        .filter(|w| !w.contains("PML clearance"))
        .collect();
    assert!(unexpected.is_empty(), "{unexpected:?}");

    // Verify both barrels own PEC, midpoint between them is core dielectric (not shorted)
    let [l4, l3, l2, l1] = cfg.layers_z();
    let (vx, yc) = cfg.via_centre();
    let core_z = 0.5 * (l3 + l2);
    let barrels = cfg.barrel_centres();
    let bp = scene.find_shape("barrel_p").unwrap();
    let bn = scene.find_shape("barrel_n").unwrap();
    let bp_cell = report
        .grid
        .cell_at(Vector3::new(barrels[0].0, barrels[0].1, core_z))
        .unwrap();
    let bn_cell = report
        .grid
        .cell_at(Vector3::new(barrels[1].0, barrels[1].1, core_z))
        .unwrap();
    assert_eq!(report.owner(bp_cell), Some(bp));
    assert_eq!(report.owner(bn_cell), Some(bn));
    let mid_cell = report.grid.cell_at(Vector3::new(vx, yc, core_z)).unwrap();
    assert!(
        !report.cell_composition(mid_cell).into_iter().any(|(mat_id, frac)| {
            frac > 0.5
                && scene
                    .material(mat_id)
                    .is_some_and(|m| matches!(m.kind, MaterialKind::Pec))
        })
    );
    assert!((discrete.epsilon_r[[mid_cell.z, mid_cell.y, mid_cell.x]] - cfg.core_er()).abs() < 0.2);

    // Verify antipads clear L2/L3 around both barrels, while ground outside remains PEC
    for &(bx, by) in &barrels {
        let ann_x = bx + 0.5 * (cfg.barrel_radius_m() + cfg.antipad_radius_m());
        for z in [l3, l2] {
            assert!(!sheet_has_pec_at(&report, z, ann_x, by));
        }
    }
    assert!(sheet_has_pec_at(
        &report,
        l2,
        vx + cfg.antipad_radius_m() + 0.5e-3,
        yc
    ));

    // Verify all 8 return vias own PEC in the core and not in prepreg
    let prepreg_z = 0.5 * (l2 + l1);
    for (k, (rx, ry)) in rods.into_iter().enumerate() {
        let rod_id = scene.find_shape(&format!("return_via_{k}")).unwrap();
        let c = report.grid.cell_at(Vector3::new(rx, ry, core_z)).unwrap();
        assert_eq!(report.owner(c), Some(rod_id));
        let p = report.grid.cell_at(Vector3::new(rx, ry, prepreg_z)).unwrap();
        assert_ne!(report.owner(p), Some(rod_id));
    }

    // Verify 45° zero-thickness dogbone copper owns sheet faces outside the pad along the diagonal on L1
    let trace_ys = cfg.trace_centres_y_at(FeedEnd::Entry).unwrap();
    let dog_x_in = vx - 0.75 * dogbone_dx;
    let dog_y_p = trace_ys[0] + 0.25 * (barrels[0].1 - trace_ys[0]);
    let dog_top_p = scene.find_shape("dogbone_top_p").unwrap();
    let dog_cell = report
        .grid
        .cell_at(Vector3::new(dog_x_in, dog_y_p, l1 + 1e-6))
        .unwrap();
    let owns_dog_sheet = report.sheet_planes.iter().any(|plane| {
        plane.normal == gpu_common::primitives::Axis3D::Z
            && (report.grid.lines.z[plane.plane_index] - l1).abs() < 1e-6
            && plane.owner(dog_cell.x, dog_cell.y) == Some(dog_top_p)
    });
    assert!(owns_dog_sheet, "dogbone_top_p missing sheet face on L1");
    let _ = l4;
}

/// Wherever the planes of the two traces are: below both, or above one of them.
#[pollster::test]
async fn gpu_a_pulse_arrives_with_the_sign_it_was_sent_with() {
    let ctx = get_test_context().await;
    for preset in [
        ViaPreset::FourLayer,
        ViaPreset::FourLayerDifferential,
        ViaPreset::FourLayerToInner,
        ViaPreset::SixLayerStriplineToStripline,
    ] {
        let cfg = ViaConfig { resolution_m: 0.2e-3, ..ViaConfig::from_preset(preset) };
        let res = simulate_via(&ctx, &cfg).await.unwrap();
        let largest = |values: &[f64]| values.iter().copied().max_by(|a, b| a.abs().total_cmp(&b.abs())).unwrap();
        let ports = &res.port_voltages;
        assert!(largest(&ports.v1) > 0.0 && largest(&ports.v2) > 0.0, "{preset:?}");
    }
}

#[pollster::test]
async fn gpu_simulate_diff_via_e2e_matches_2d_zdiff() {
    let ctx = get_test_context().await;
    let cfg = ViaConfig::diff_coax_4layer(0.1e-3);
    let res = simulate_via(&ctx, &cfg).await.unwrap();

    assert!(res.complete);
    assert_eq!(res.steps_completed, res.total_steps);

    let tdr = res.tdr.as_ref().expect("differential TDR computed");
    let feed_zdiff = res.microstrip_z0_ohms.unwrap();
    let ms_tol = cfg.microstrip_tolerance() * feed_zdiff;
    let top_tdr = tdr.entry_trace_ohms.expect("entry pair TDR");
    let bot_tdr = tdr.exit_trace_ohms.expect("exit pair TDR");
    // The signal enters a pair through a spike above its traces, which the range leaves out.
    let (lo, hi) = (tdr.z_min_ohms.unwrap(), tdr.z_max_ohms.unwrap());
    let path = tdr.profile.overall.as_ref().unwrap();
    assert!(path.min_ohms <= lo && hi < path.max_ohms - 2.0, "{lo} to {hi} in {path:?}");
    assert!((lo..=hi).contains(&top_tdr) && (lo..=hi).contains(&bot_tdr), "{lo} to {hi}");
    assert!(
        (top_tdr - feed_zdiff).abs() < ms_tol,
        "top diff TDR {top_tdr:.2} vs {feed_zdiff:.2} (±{ms_tol:.2})"
    );
    assert!(
        (bot_tdr - feed_zdiff).abs() < ms_tol,
        "bottom diff TDR {bot_tdr:.2} vs {feed_zdiff:.2} (±{ms_tol:.2})"
    );

    let via_z = res.via_impedance.as_ref().expect("two-plane diff via Zdiff");
    let zdiff = via_z.median_z0_ohms.expect("median Zdiff");
    let theory = via_z.theory_2d_ohms.expect("2D theory Zdiff");
    assert!(
        (zdiff / theory - 1.0).abs() < cfg.coax_z0_tolerance(),
        "diff via Zdiff {zdiff:.2} vs 2D {theory:.2}"
    );

    let sp = res.sparams.as_ref().expect("Sdd parameters");
    assert!(!sp.freqs_ghz.is_empty());
    assert!(res.tail_pct_of_peak.unwrap() < 2.0);
}

#[pollster::test]
async fn gpu_optimiser_matches_the_single_ended_preset_on_fdtd() {
    let ctx = get_test_context().await;
    // Coarser cells round the width of a trace too much to match it
    let cfg = ViaConfig::coax_4layer(ViaConfig::SWEEP_M[1]);
    let spec = ViaOptimiseSpec {
        confirm_resolution_m: None,
        ..ViaOptimiseSpec::default_for(ViaSolver::Fdtd3d, &cfg)
    };
    let opt = optimise_via_fdtd(&ctx, &cfg, spec).await.unwrap();

    assert_eq!(*opt.status(), ViaOptimiseStatus::Converged);
    assert!(opt.points().len() <= 8, "{} runs", opt.points().len());
    assert_eq!(opt.original(), &cfg);
    let (first, best) = (&opt.points()[0].metrics, &opt.best().unwrap().metrics);
    assert!((best.entry_ohms - 50.0).abs() < 0.5, "{best:?}");
    assert!((best.exit_ohms - 50.0).abs() < 0.5, "{best:?}");
    // The original is close already: 2.3 ohm RMS, and the best 1.2 ohm. S11 improves from -23 to -30 dB.
    assert!(best.score_ohms < 1.5, "{best:?}");
    assert!(best.score_ohms < 0.6 * first.score_ohms, "{first:?} -> {best:?}");
    assert!(
        best.worst_s11_db.unwrap() < first.worst_s11_db.unwrap() - 4.0,
        "{first:?} -> {best:?}"
    );
    assert_eq!(opt.caveats(), Vec::<String>::new());
}
