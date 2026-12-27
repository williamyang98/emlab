//! The 3D preview's geometry: tagged parts read from the simulated board, stretched layers and
//! label anchors. No GPU.

use cgmath::InnerSpace as _;
use ec_fdtd_3d::Shape;
use via_design::{
    PreviewPart as _, PreviewSize as _,
    Annotation, BoardSide, Part, ReturnViaRing, RingAngles, Step, ViaConfig, ViaPreview, ZStretch,
};

fn preview(cfg: &ViaConfig) -> ViaPreview {
    cfg.preview(Some(ZStretch::default())).unwrap()
}

fn count(p: &ViaPreview, pred: impl Fn(&Part) -> bool) -> usize {
    p.parts(pred).count()
}

/// The drawn `z` range of a shape.
fn z_range(shape: &Shape) -> (f64, f64) {
    let a = shape.aabb();
    (a.min.z, a.max.z)
}

#[test]
fn every_preset_previews_with_every_part_tagged() {
    for (name, cfg) in ViaConfig::presets() {
        let p = preview(&cfg);
        let others: Vec<_> = p.parts(|part| matches!(part, Part::Other(_))).collect();
        assert!(others.is_empty(), "{name}: untagged steps {others:?}");
        let planes = cfg.stackup.layers.iter().filter(|l| l.is_plane()).count();
        assert_eq!(count(&p, |part| matches!(part, Part::Plane { .. })), planes, "{name}");
        assert_eq!(
            count(&p, |part| matches!(part, Part::ReturnVia { .. })),
            cfg.return_via_positions().len(),
            "{name}"
        );
        assert_eq!(
            count(&p, |part| matches!(part, Part::FenceVia { .. })),
            cfg.fence_positions().len(),
            "{name}"
        );
        assert!(p.parts(|part| matches!(part, Part::ReturnVia { problem: Some(_), .. })).next().is_none());
        assert_eq!(count(&p, |part| *part == Part::Barrel), cfg.barrel_centres().len(), "{name}");
        // Copper and dielectric layers are each labelled once.
        let layers = p
            .labels
            .iter()
            .filter(|l| matches!(l.annotation, Annotation::CopperLayer { .. } | Annotation::Dielectric { .. }))
            .count();
        assert_eq!(layers, cfg.stackup.layers.len(), "{name}");
        assert!(p.labels.iter().any(|l| l.annotation == Annotation::Port { number: 2 }));
    }
}

#[test]
fn stretching_keeps_the_layer_order_and_makes_thin_layers_visible() {
    let cfg = ViaConfig::stub_6layer_default();
    let spans = cfg.layer_z_spans().unwrap();
    let stretch = ZStretch::default();
    let p = cfg.preview(Some(stretch)).unwrap();
    let mut drawn: Vec<(f64, f64)> = spans.iter().map(|&(a, b)| (p.z_map.map(a), p.z_map.map(b))).collect();
    // Bottom up, every boundary in the same order as the real ones.
    let mut real = spans.clone();
    real.sort_by(|a, b| a.0.total_cmp(&b.0));
    drawn.sort_by(|a, b| a.0.total_cmp(&b.0));
    for (r, d) in real.windows(2).zip(drawn.windows(2)) {
        assert!((r[1].0 >= r[0].0) == (d[1].0 >= d[0].0));
    }
    let total: f64 = drawn.iter().map(|(a, b)| b - a).sum();
    assert!(total >= stretch.height_per_width * cfg.board_width_m - 1e-12);
    // The 0.2 mm prepregs next to a 1.2 mm core get a fair share of the drawn height.
    for &(a, b) in drawn.iter().filter(|(a, b)| b > a) {
        assert!((b - a) / total > 0.5 * stretch.min_layer_share, "{} of {total}", b - a);
    }
    // The dielectrics are drawn where the stretched layers are.
    for s in p.parts(|part| matches!(part, Part::Dielectric { .. })) {
        let Part::Dielectric { layer, .. } = s.part else { unreachable!() };
        let (z0, z1) = z_range(&s.shape);
        assert!((z0 - p.z_map.map(spans[layer].0)).abs() < 1e-12);
        assert!((z1 - p.z_map.map(spans[layer].1)).abs() < 1e-12);
    }

    // At true scale nothing moves.
    let true_scale = cfg.preview(None).unwrap();
    for &(a, b) in &spans {
        assert_eq!((true_scale.z_map.map(a), true_scale.z_map.map(b)), (a, b));
    }
}

#[test]
fn the_barrel_is_split_where_it_runs_past_the_feeds() {
    let through = preview(&ViaConfig::coax_4layer_default());
    assert_eq!(count(&through, |part| matches!(part, Part::Stub { .. })), 0);

    let cfg = ViaConfig::stub_6layer_default();
    let p = preview(&cfg);
    let stubs: Vec<_> = p.parts(|part| matches!(part, Part::Stub { .. })).collect();
    assert_eq!(stubs.len(), 1);
    assert_eq!(stubs[0].part, Part::Stub { side: BoardSide::Bottom });
    // The stub meets the barrel at the exit layer, drawn.
    let barrel = p.parts(|part| *part == Part::Barrel).next().unwrap();
    let exit_z = p.z_map.map(cfg.feed(via_design::FeedEnd::Exit).unwrap().z_m);
    assert!((z_range(&barrel.shape).0 - exit_z).abs() < 1e-12);
    assert!((z_range(&stubs[0].shape).1 - exit_z).abs() < 1e-12);
    let core = p.labels.iter().find(|l| matches!(l.annotation, Annotation::Dielectric { layer: 7, .. })).unwrap();
    assert_eq!(core.annotation, Annotation::Dielectric { layer: 7, height_m: 1.2e-3, epsilon_r: 4.4 });
    let label = p.labels.iter().find(|l| matches!(l.annotation, Annotation::Stub { .. })).unwrap();
    let Annotation::Stub { length_m, .. } = label.annotation else { unreachable!() };
    assert!((length_m - 1.6e-3).abs() < 1e-9, "labels give real lengths");

    let drilled = preview(&ViaConfig::backdrilled_6layer_default());
    assert_eq!(count(&drilled, |part| matches!(part, Part::Backdrill { side: BoardSide::Bottom })), 1);
    assert!(drilled.labels.iter().any(|l| l.annotation == Annotation::Backdrill { side: BoardSide::Bottom }));
    let short = drilled.parts(|part| matches!(part, Part::Stub { .. })).next().unwrap();
    let (z0, z1) = z_range(&short.shape);
    assert!(z1 - z0 < z_range(&stubs[0].shape).1 - z_range(&stubs[0].shape).0);

    let blind = preview(&ViaConfig::blind_6layer_default());
    assert_eq!(count(&blind, |part| matches!(part, Part::Stub { .. })), 0);
}

#[test]
fn cuts_reach_only_what_they_carve() {
    let p = preview(&ViaConfig::through_hole_4layer_default());
    let index = |pred: &dyn Fn(&Part) -> bool| p.solids.iter().position(|s| pred(&s.part)).unwrap();
    let plane = index(&|part| matches!(part, Part::Plane { .. }));
    let dielectric = index(&|part| matches!(part, Part::Dielectric { .. }));
    let trace = index(&|part| matches!(part, Part::Trace { .. }));
    let kind = |j: usize| p.solids[j].part.clone();
    // A plane loses its antipads; the pour's clearances don't reach it on another layer, but the
    // pass over steps is by order and copper only.
    assert!(p.cuts_of(plane).any(|j| matches!(kind(j), Part::Antipad { .. })));
    assert!(p.cuts_of(dielectric).all(|j| matches!(p.solids[j].step, Step::Cut { copper_only: false })));
    // Traces come after every clearance, so nothing cuts them.
    assert_eq!(p.cuts_of(trace).count(), 0);
    for s in &p.solids {
        let cut = matches!(s.step, Step::Cut { .. });
        let is_cut_part = matches!(
            s.part,
            Part::Antipad { .. } | Part::PourClearance { .. } | Part::Backdrill { .. }
        );
        assert_eq!(cut, is_cut_part, "{:?}", s.part);
    }
    assert!(p.bounds.max.z > p.bounds.min.z);
}

#[test]
fn a_return_via_on_the_trace_still_draws_flagged() {
    let cfg = ViaConfig {
        return_vias: ReturnViaRing {
            angles: RingAngles::Explicit(vec![0.0, 90.0]),
            mirror: false,
            ..ReturnViaRing::default()
        },
        ..ViaConfig::coax_4layer_default()
    };
    assert!(cfg.validate().is_err());
    let p = preview(&cfg);
    let flagged: Vec<_> = p.parts(|part| matches!(part, Part::ReturnVia { problem: Some(_), .. })).collect();
    assert_eq!(flagged.len(), 1);
    assert!(matches!(flagged[0].part, Part::ReturnVia { index: 0, .. }));
    let ring = p.labels.iter().find(|l| matches!(l.annotation, Annotation::ReturnVias { .. })).unwrap();
    assert_eq!(ring.annotation, Annotation::ReturnVias { count: 2, problems: 1 });
}

#[test]
fn placed_return_vias_stay_where_they_are() {
    let mut cfg = ViaConfig::coax_4layer_default();
    let on_the_trace = (1.0e-3, 0.0);
    cfg.return_vias.angles = RingAngles::Placed(vec![on_the_trace]);
    cfg.validate().unwrap();
    assert_eq!(cfg.return_via_positions_rel(), [on_the_trace]);

    // One return via makes two parallel wires, which have an exact formula
    let (a, b, d) = (cfg.barrel_radius_m(), cfg.return_vias.via.radius_m(), on_the_trace.0);
    let exact = 59.96 / f64::from(cfg.core_er()).sqrt() * ((d * d - a * a - b * b) / (2.0 * a * b)).acosh();
    let solved = cfg.coax_z0_2d().unwrap().unwrap();
    assert!((solved / exact - 1.0).abs() < 0.01, "{solved:.2} {exact:.2}");

    let inside_the_barrel = (0.5 * a, 0.0);
    cfg.return_vias.angles = RingAngles::Placed(vec![on_the_trace, inside_the_barrel]);
    assert!(cfg.validate().unwrap_err().contains("meets the signal via"));
}

#[test]
fn dimensions_measure_the_design_in_real_lengths() {
    use via_design::{Axis, Dimension, Measure};
    let find = |p: &ViaPreview, d: Dimension| p.dimensions.iter().find(|x| x.dimension == d).cloned();
    let cfg = ViaConfig::through_hole_4layer_default();
    let p = preview(&cfg);
    for (d, measure, value) in [
        (Dimension::BarrelDiameter, Measure::Diameter, cfg.drill_diameter_m),
        (Dimension::PadDiameter, Measure::Diameter, cfg.pad_diameter_m),
        (Dimension::AntipadDiameter, Measure::Diameter, cfg.antipad_diameter_m),
        (Dimension::RingDiameter, Measure::Diameter, 2.0 * cfg.return_vias.distance_m),
        (Dimension::TraceWidth { end: via_design::FeedEnd::Entry, layer: 0 }, Measure::Along(Axis::Y), cfg.trace_width_at(via_design::FeedEnd::Entry).unwrap()),
        (Dimension::TraceWidth { end: via_design::FeedEnd::Exit, layer: 6 }, Measure::Along(Axis::Y), cfg.trace_width_at(via_design::FeedEnd::Exit).unwrap()),
        (Dimension::FencePitch, Measure::Along(Axis::X), cfg.fence_layout().unwrap().unwrap().pitch_m),
    ] {
        let dim = find(&p, d).unwrap_or_else(|| panic!("{d:?}"));
        assert_eq!(dim.measure, measure, "{d:?}");
        assert!((dim.value_m - value).abs() < 1e-12, "{d:?}");
        // Across the board nothing is stretched, so the line is as long as its value.
        assert!(((dim.to - dim.from).magnitude() - value).abs() < 1e-9, "{d:?}");
        assert_eq!(dim.from.z, dim.to.z, "{d:?} lies flat");
    }
    // The stackup top down: T0 H1 ... one per dielectric and copper layer, all up z.
    let stack: Vec<_> = p.dimensions.iter().filter(|d| d.dimension.stack_role().is_some()).collect();
    let symbols: Vec<_> = stack.iter().map(|d| d.dimension.symbol()).collect();
    assert_eq!(symbols, ["T0", "H1", "T2", "H3", "T4", "H5", "T6"]);
    assert!(stack.iter().all(|d| d.measure == Measure::Along(Axis::Z)));
    let h3 = stack.iter().find(|d| d.dimension.symbol() == "H3").unwrap();
    assert!((h3.value_m - 3.2e-3).abs() < 1e-12);
    // Sheets have no thickness, and solid copper its own, however it is drawn.
    let t0 = stack[0];
    assert_eq!((t0.from, t0.value_m), (t0.to, 0.0));
    let solid = preview(&ViaConfig::from_preset(via_design::ViaPreset::FourLayer));
    let t1 = find(&solid, Dimension::CopperThickness { layer: 2 }).unwrap();
    assert_eq!(t1.value_m, 35e-6);
    assert!(t1.to.z > t1.from.z);
    assert_eq!(find(&p, Dimension::ViaPitch), None, "a single via has no pitch");

    let pair = preview(&ViaConfig::diff_coax_4layer_default());
    assert!(find(&pair, Dimension::ViaPitch).is_some_and(|d| (d.value_m - 1.0e-3).abs() < 1e-12));
    for layer in [0, 6] {
        let gap = find(&pair, Dimension::TraceGap { layer }).unwrap();
        assert_eq!(gap.measure, Measure::Along(Axis::Y));
        assert!((gap.value_m - 0.25e-3).abs() < 1e-12);
    }

    let stub = preview(&ViaConfig::stub_6layer_default());
    let ls = find(&stub, Dimension::StubLength { side: BoardSide::Bottom }).unwrap();
    assert!((ls.value_m - 1.6e-3).abs() < 1e-9);
    assert_eq!(ls.measure, Measure::Along(Axis::Z));
    let drilled = preview(&ViaConfig::backdrilled_6layer_default());
    assert!(find(&drilled, Dimension::BackdrillDepth { side: BoardSide::Bottom }).is_some());
}

#[test]
fn everything_drawn_belongs_to_a_feature() {
    use via_design::{Dimension, Features};
    let cfg = ViaConfig::through_hole_4layer_default();
    let p = preview(&cfg);
    let of = |pred: &dyn Fn(&Part) -> bool| -> Features {
        p.solids.iter().filter(|s| pred(&s.part)).fold(Features::NONE, |m, s| m | s.part.features())
    };
    assert_eq!(of(&|p| matches!(p, Part::FenceVia { .. })), Features::FENCE);
    assert_eq!(of(&|p| matches!(p, Part::ReturnVia { .. } | Part::Barrel | Part::Pad { .. })), Features::VIAS);
    assert_eq!(of(&|p| matches!(p, Part::Plane { .. } | Part::Pour { .. })), Features::GROUND);
    assert_eq!(of(&|p| matches!(p, Part::Trace { .. })), Features::SIGNAL);

    let dim = |d: Dimension| p.dimensions.iter().find(|x| x.dimension == d).unwrap().features;
    assert_eq!(dim(Dimension::BarrelDiameter), Features::SIGNAL_VIA);
    assert_eq!(dim(Dimension::RingDiameter), Features::RETURN_VIAS);
    assert_eq!(dim(Dimension::TraceWidth { end: via_design::FeedEnd::Exit, layer: 6 }), Features::SIGNAL);
    assert_eq!(dim(Dimension::FencePitch), Features::FENCE);
    // Copper by its role: L1 signal, L2 a plane.
    assert_eq!(dim(Dimension::CopperThickness { layer: 0 }), Features::SIGNAL);
    assert_eq!(dim(Dimension::CopperThickness { layer: 2 }), Features::GROUND);
    assert!(p.labels.iter().all(|l| !l.features.is_empty()));
    assert!(p.dimensions.iter().all(|d| d.features.bit().is_some()), "each in one feature");
}
