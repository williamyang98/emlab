//! The panel of the coplanar guards: ground beside the traces on their layer, and the vias that tie it to the planes.

use design_preview::Size as _;
use egui::{Align2, Rect, Ui, vec2};
use line_design::{CoplanarGuard, GuardStitchingVias, LineConfig};
use pcb_stackup::LengthUnit;
use rf_math::LineParam;
use transmission_line_3d::LineSize;
use visualiser_ui::ui::{
    self,
    cells::{self, Cells},
    sketch::Sketch,
};

use super::tables::{Fields, range_m, search_button};

/// The guards of `line`, if it has some.
pub(super) fn guard_ui(ui: &mut Ui, line: &mut LineConfig, fields: &mut Fields) {
    let Some(mut guard) = line.coplanar_guard else { return };
    ui::panel(ui, "Coplanar Guard", |ui| {
        let cells = &mut Cells::new(ui, "guard");
        // High enough for its letters. What is beside the fields needs a column too
        let picture = cells.picture(ui, 4, 2);
        let unit = fields.unit;

        let help = "From the edge of a trace to that of the guard beside it";
        cells.setting(ui, ("Gap", "CS"), help, |ui| {
            let range = range_m(LineParam::GuardGap);
            cells::length(ui, unit, None, &mut guard.gap_m, range, "Gap, guard").on_hover_text(help);
        });
        cells.beside(ui, |ui| search_button(ui, line, LineParam::GuardGap, fields));
        width_cells(ui, cells, &mut guard, line.trace_bottom_width_m(), unit);

        let label = ("Pitch", "VP");
        let help = "From the centre of one via to the next along the line";
        if let Some(vias) = &mut guard.stitching {
            let range = 2.2 * vias.via_radius_m..=20.0e-3;
            cells.length(ui, label, help, unit, &mut vias.pitch_m, range);
        } else {
            cells.setting(ui, label, help, |ui| cells::no_number(ui, "no vias"));
        }
        let mut has_vias = guard.stitching.is_some();
        let help = "Ground vias along the guards. Without them, the guards float in 3D and the impedance is some \
                    percent higher. In 2D, guards are always at ground. On a hatched plane, a strip of ground links the \
                    vias, in 2D too.";
        if tick(ui, cells, &mut has_vias, "Vias", help) {
            guard.stitching = has_vias.then(|| GuardStitchingVias::fitting(guard.guard_width_m));
        }
        cells.finish(ui);

        line.coplanar_guard = Some(guard);
        let size = cells.marked().and_then(|symbol| {
            let sizes = [LineSize::GuardGap, LineSize::GuardWidth, LineSize::ViaPitch];
            sizes.into_iter().find(|size| size.symbol() == symbol)
        });
        if let Some(size) = size {
            let spotlight = &mut fields.spotlight;
            let of = if cells.is_editing() { &mut spotlight.editing } else { &mut spotlight.pointed };
            of.get_or_insert(size);
        }
        sketch(ui, picture, line, &guard, cells.marked());
    });
}

/// A checkbox beside the size that it brings or takes away. Returns whether it was clicked.
fn tick(ui: &mut Ui, cells: &mut Cells, is_on: &mut bool, label: &str, help: &str) -> bool {
    cells.beside(ui, |ui| ui::checkbox(ui, is_on, label).on_hover_text(help).changed())
}

/// The width of the guards, or that they go to the edge of the model.
fn width_cells(ui: &mut Ui, cells: &mut Cells, guard: &mut CoplanarGuard, default_width_m: f64, unit: LengthUnit) {
    let before = guard.guard_width_m;
    let label = ("Width", "CW");
    let help = "Of each guard at the bottom of the copper. Its sides slope like those of the traces.";
    if let Some(width_m) = &mut guard.guard_width_m {
        cells.length(ui, label, help, unit, width_m, 0.05e-3..=20.0e-3);
    } else {
        cells.setting(ui, label, help, |ui| cells::no_number(ui, "to the edge"));
    }
    let mut is_flood = guard.guard_width_m.is_none();
    if tick(ui, cells, &mut is_flood, "Flood", "Fill the layer with ground up to the edge of the model") {
        guard.guard_width_m = (!is_flood).then_some(default_width_m);
    }
    // The vias stay inside
    if guard.guard_width_m != before
        && let Some(vias) = &mut guard.stitching
    {
        *vias = GuardStitchingVias { pitch_m: vias.pitch_m, ..GuardStitchingVias::fitting(guard.guard_width_m) };
    }
}

/// The traces and guards from above.
fn sketch(ui: &Ui, rect: Rect, line: &LineConfig, guard: &CoplanarGuard, marked: Option<&str>) {
    const VIA: f32 = 4.0;
    const PITCH: f32 = 44.0;
    let s = Sketch::new(ui, rect, &line.stackup, Some(line.signal_layer_index), marked);
    let (middle, edge) = (0.5 * rect.height(), s.half_width());
    let traces: &[f32] = if line.has_pair_per_layer() { &[-7.0, 7.0] } else { &[0.0] };
    let [half_trace, gap, width] = [4.0, 13.0, 20.0];
    s.fill([-edge, edge], [0.0, rect.height()], s.dielectric);
    for y in traces {
        s.fill([-edge, edge], [middle + y - half_trace, middle + y + half_trace], s.signal);
    }
    let outer = traces[traces.len() - 1] + half_trace;
    let inner = outer + gap;
    let end = guard.guard_width_m.map_or(middle, |_| (inner + width).min(middle));
    let count = (edge / PITCH) as i32;
    let row = inner + 0.5 * (end - inner);
    for side in [-1.0, 1.0] {
        let [from, to] = [inner, end].map(|y| middle + side * y);
        s.fill([-edge, edge], [from.min(to), from.max(to)], s.ground);
        if guard.stitching.is_some() {
            for k in -count..=count {
                s.ground_via(s.at(k as f32 * PITCH, middle + side * row), VIA, false);
            }
        }
    }

    // Between two vias, where all are clear of them
    let beside = |symbol: &str, x: f32, from: f32, to: f32| {
        let (from, to) = (s.at(x, middle + from), s.at(x, middle + to));
        s.arrows(symbol, from, to);
        s.text(symbol, from.lerp(to, 0.5) + vec2(6.0, 0.0), Align2::LEFT_CENTER);
    };
    beside("CS", -1.5 * PITCH, -inner, -outer);
    if guard.guard_width_m.is_some() {
        beside("CW", 0.5 * PITCH, -end, -inner);
    }
    if guard.stitching.is_some() {
        s.dimension("VP", s.at(0.0, middle + row), s.at(PITCH, middle + row));
    }
}
