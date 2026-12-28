//! What the 3D drawing of a line has, without drawing it.

use design_preview::{Axis, Features, Look, Measure, Part as _, Size as _, Step};
use ec_fdtd_3d::Shape;
use line_design::{HatchAngle, LineConfig, PlaneHatch, TraceEtch};
use rf_math::LineParam;
use transmission_line_3d::{Line3d, LineNote, LinePart, LinePreview, LineSize};

fn preset(label: &str) -> LineConfig {
    LineConfig::presets().into_iter().find(|preset| preset.label == label).unwrap()
}

fn draw(line: &LineConfig) -> LinePreview {
    Line3d(line.clone()).preview().unwrap_or_else(|why| panic!("{}: {why}", line.label))
}

fn count(preview: &LinePreview, pred: impl Fn(&LinePart) -> bool) -> usize {
    preview.parts(pred).count()
}

fn value_m(preview: &LinePreview, size: LineSize) -> Option<f64> {
    preview.dimensions.iter().find(|dim| dim.dimension == size).map(|dim| dim.value_m)
}

/// Also those that only 2D can solve.
#[test]
fn every_preset_is_drawn_with_all_its_parts_and_sizes() {
    for line in LineConfig::presets() {
        let (name, preview) = (&line.label, draw(&line));
        let rows = line.signal_layers().unwrap().len();
        let per_row = 1 + usize::from(line.has_pair_per_layer());
        assert_eq!(count(&preview, |part| matches!(part, LinePart::Trace { .. })), rows * per_row, "{name}");
        let guards = if line.coplanar_guard.is_some() { 2 * rows } else { 0 };
        assert_eq!(count(&preview, |part| matches!(part, LinePart::Guard { .. })), guards, "{name}");
        let has_vias = line.coplanar_guard.is_some_and(|guard| guard.stitching.is_some());
        assert_eq!(count(&preview, |part| *part == LinePart::GuardVia) > 0, has_vias, "{name}");
        let planes = line.stackup.layers.iter().filter(|layer| layer.is_plane()).count();
        assert_eq!(count(&preview, |part| matches!(part, LinePart::Plane { .. })), planes, "{name}");

        // Every layer has its height. The letters and the values are those of the fields
        for (i, layer) in line.stackup.layers.iter().enumerate() {
            let size = LineSize::of(&line, LineParam::LayerThickness(i));
            assert!((value_m(&preview, size).unwrap() - layer.thickness_m).abs() < 1e-12, "{name} L{i}");
        }
        let mut params = vec![LineParam::TraceWidth, LineParam::PairGap, LineParam::GuardGap];
        params.extend((0..line.stackup.layers.len()).flat_map(|i| {
            let is_dielectric = line.stackup.layers[i].is_dielectric();
            [Some(LineParam::LayerThickness(i)), is_dielectric.then_some(LineParam::LayerEpsilonR(i))]
        }.into_iter().flatten()));
        for param in params {
            let size = LineSize::of(&line, param);
            assert_eq!(size.symbol(), line.param_symbol(param), "{name}");
            if matches!(param, LineParam::TraceWidth | LineParam::PairGap | LineParam::GuardGap) {
                let (drawn, own) = (value_m(&preview, size), line.param_value(param));
                assert_eq!(drawn.is_some(), own.is_some(), "{name} {param:?}");
                assert!(drawn.zip(own).is_none_or(|(a, b)| (a - b).abs() < 1e-9), "{name} {param:?}");
            }
        }

        let signs = |positive: bool| {
            let is_sign = |note: &LineNote| *note == LineNote::Polarity { is_positive: positive };
            preview.labels.iter().filter(|label| is_sign(&label.annotation)).count()
        };
        let each = if line.is_coupled() { rows * per_row / 2 } else { 0 };
        assert_eq!([signs(true), signs(false)], [each, each], "{name}");
    }
}

/// Copper is solid, except for a plane that is over the traces.
#[test]
fn only_a_plane_above_the_traces_is_seen_through() {
    for line in LineConfig::presets() {
        let preview = draw(&line);
        let mut above = 0;
        for solid in &preview.solids {
            match solid.part.look() {
                Look::Plane { hides } => {
                    assert_eq!(hides, solid.part.layer().unwrap() < line.signal_layer_index, "{}", line.label);
                    above += usize::from(hides);
                }
                Look::Pour { hides } => assert!(!hides, "{}", line.label),
                _ => {}
            }
        }
        assert_eq!(above, usize::from(line.plane_above_index().is_some()), "{}", line.label);
    }
}

#[test]
fn sloped_sides_are_drawn_and_only_they_show_the_width_at_the_top() {
    let mut line = preset("Microstrip Single");
    line.trace_etch = TraceEtch::AngleDeg(90.0);
    let top = |line: &LineConfig| {
        let preview = draw(line);
        let dim = preview.dimensions.iter().find(|dim| dim.dimension == LineSize::TopWidth).unwrap().clone();
        (dim.value_m, dim.features)
    };
    assert_eq!(top(&line).1, Features::NONE);
    line.trace_etch = TraceEtch::AngleDeg(60.0);
    assert_eq!(top(&line).1, Features::SIGNAL);
    assert!((top(&line).0 - line.trace_top_width_m()).abs() < 1e-9);
    let preview = draw(&line);
    let (_, trace) = preview.parts(|part| matches!(part, LinePart::Trace { .. })).map(|s| (s.part, &s.shape)).next().unwrap();
    assert!(matches!(trace, Shape::Extruded2d { .. }), "{trace:?}");
}

/// A hatch is a single cut however fine it is, and stays clear of the vias.
#[test]
fn a_hatch_is_one_cut_below_the_vias() {
    let mut line = preset("Stripline Coplanar Differential");
    let layer = line.plane_below_index().unwrap();
    for angle in HatchAngle::ALL {
        for gap_m in [0.05e-3, 0.5e-3] {
            let hatch = PlaneHatch { bar_m: 0.1e-3, gap_m, angle, shift_m: 0.0 };
            line.hatch_below = Some(hatch);
            let preview = draw(&line);
            let grids: Vec<_> = (preview.solids.iter().enumerate())
                .filter_map(|(i, solid)| match solid.step {
                    Step::CutGrid(grid) => Some((i, grid)),
                    _ => None,
                })
                .collect();
            let [(at, grid)] = grids[..] else { panic!("{} cuts", grids.len()) };
            assert!((grid.pitch_m - hatch.pitch_m()).abs() < 1e-12 && (grid.hole_m - gap_m).abs() < 1e-12);
            assert_eq!(preview.solids[at].part, LinePart::Openings { layer });
            let first_via = preview.solids.iter().position(|solid| solid.part == LinePart::GuardVia).unwrap();
            assert!(at < first_via);
            // On ground that goes over the openings
            let strips = preview.solids[at..first_via].iter().filter(|solid| matches!(solid.part, LinePart::Plane { .. }));
            assert_eq!(strips.map(|strip| strip.shape.aabb().size().x).collect::<Vec<_>>(), [preview.bounds.size().x; 2]);

            // It is marked where it is
            for (size, value) in [(LineSize::HatchBar { layer }, 0.1e-3), (LineSize::HatchGap { layer }, gap_m)] {
                let dim = preview.dimensions.iter().find(|dim| dim.dimension == size).unwrap();
                assert_eq!((dim.measure, dim.features), (Measure::Straight, Features::NONE));
                let long = (dim.to.x - dim.from.x).hypot(dim.to.y - dim.from.y);
                assert!((long - value).abs() < 1e-9 && (dim.value_m - value).abs() < 1e-12, "{size:?}");
                let [x, y] = [0.5 * (dim.from.x + dim.to.x), 0.5 * (dim.from.y + dim.to.y)];
                assert_eq!(grid.is_hole(x, y), size == LineSize::HatchGap { layer }, "{size:?} {angle:?}");
            }
        }
    }
}

/// The offset moves the lower traces, and can't be simulated in 3D.
#[test]
fn a_broadside_offset_moves_the_lower_traces() {
    let mut line = preset("Microstrip Broadside Pair");
    let offset_m = 0.3e-3;
    line.broadside.as_mut().unwrap().offset_m = offset_m;
    assert!(Line3d(line.clone()).build().is_err());
    let preview = draw(&line);
    let middles: Vec<f64> = (preview.parts(|part| matches!(part, LinePart::Trace { .. })))
        .map(|solid| solid.shape.aabb())
        .map(|aabb| 0.5 * (aabb.min.y + aabb.max.y))
        .collect();
    assert_eq!(middles.len(), 2);
    assert!((middles[1] - middles[0] - offset_m).abs() < 1e-9, "{middles:?}");
    let dim = preview.dimensions.iter().find(|dim| dim.dimension == LineSize::BroadsideOffset).unwrap();
    assert_eq!(dim.measure, Measure::Along(Axis::Y));
    assert!((dim.value_m - offset_m).abs() < 1e-12);
}
