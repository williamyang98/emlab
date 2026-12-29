//! Annotated TDR plot shared by the Measurements and Optimiser tabs: impedance traces over the
//! shaded physical sections of the via, next to a per-section impedance table.

use egui_plot::{
    Axis, HLine, HoverPosition, Legend, Line, LineStyle, Plot, PlotPoint, PlotPoints, PlotTransform, Span,
};
use rf_math::TdrRegion;
use visualiser_ui::report::{InfoRow, PlotAxis, PlotExport, PlotMarker, PlotSection, PlotSeries};
use visualiser_ui::ui::{self, Palette, ViewportPalette, theme};

use crate::TdrResult;

/// The TDR of a design in the results column of a calculator, as a panel in its stack. The plot takes `room`, the height
/// of the column that is left, but in a high column it leaves some for the next panel. Returns whether "Full plots" was
/// clicked. `context` says what the lines are of, for a copy of their data.
pub fn tdr_panel(
    ui: &mut egui::Ui,
    id: &str,
    lines: &[TdrLine<'_>],
    target_ohms: f64,
    room: f32,
    context: impl FnOnce() -> Vec<InfoRow>,
) -> bool {
    let top = ui.cursor().top();
    let is_clicked = ui::title_bar(ui, "TDR", |ui| ui.button("Full plots").clicked());
    ui::panel_body(ui, |ui| {
        legend_ui(ui, lines, target_ohms);
        ui.add_space(4.0);
        let padding = 12.0;
        let room = room - (ui.cursor().top() - top) - padding;
        let height = room.min((0.6 * room).max(200.0)).clamp(130.0, 320.0);
        small_tdr_plot_ui(ui, id, lines, target_ohms, height, context);
    });
    is_clicked
}

/// A sample and the name of everything in [`small_tdr_plot_ui`]. It is above the plot, where it covers no line.
fn legend_ui(ui: &mut egui::Ui, lines: &[TdrLine<'_>], target_ohms: f64) {
    const SAMPLE: egui::Vec2 = egui::vec2(16.0, 10.0);
    let pal = Palette::of_ui(ui);
    let shade = via_shade(ui);
    let entry = |ui: &mut egui::Ui, name: &str, draw: &dyn Fn(&egui::Painter, egui::Rect)| {
        // One piece, so that a sample stays with its name where the legend wraps
        let font = egui::TextStyle::Body.resolve(ui.style());
        let text = ui.painter().layout_no_wrap(name.to_owned(), font, ui.visuals().text_color());
        let size = egui::vec2(SAMPLE.x + 5.0 + text.size().x, text.size().y);
        let (rect, response) = ui.allocate_exact_size(size, egui::Sense::hover());
        response.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Label, true, name));
        draw(ui.painter(), egui::Align2::LEFT_CENTER.align_size_within_rect(SAMPLE, rect));
        ui.painter().galley(rect.right_top() - egui::vec2(text.size().x, 0.0), text, ui.visuals().text_color());
    };
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing.x = 14.0;
        for line in lines {
            entry(ui, &line.name, &|painter, rect| {
                painter.hline(rect.x_range(), rect.center().y, egui::Stroke::new(line.width, line.color));
            });
        }
        entry(ui, &format!("Target {target_ohms} Ω"), &|painter, rect| {
            let ends = [rect.left_center(), rect.right_center()];
            painter.extend(egui::Shape::dashed_line(&ends, egui::Stroke::new(1.2, pal.text_muted), 4.0, 2.0));
        });
        entry(ui, "Via", &|painter, rect| {
            painter.rect(rect, 2.0, shade, egui::Stroke::new(1.0, pal.border), egui::StrokeKind::Inside);
        });
    });
}

/// What is behind the lines where the via is.
fn via_shade(ui: &egui::Ui) -> egui::Color32 {
    Palette::of_ui(ui).accent.linear_multiply(if ui.visuals().dark_mode { 0.2 } else { 0.12 })
}

/// The TDR of each line over round-trip time, with the lowest and highest impedance of each marked. The via is shaded
/// where the first line has it (`regions[1..=3]`).
fn small_tdr_plot_ui(
    ui: &mut egui::Ui,
    id: &str,
    lines: &[TdrLine<'_>],
    target_ohms: f64,
    height: f32,
    context: impl FnOnce() -> Vec<InfoRow>,
) {
    let Some(first) = lines.first().filter(|line| !line.tdr.by_time_ps.is_empty()) else { return };
    let pal = Palette::of_ui(ui);
    let shade = via_shade(ui);

    // Around the data and the target, with room for the values above and below the lines
    let mut y_lo = target_ohms * 0.9;
    let mut y_hi = target_ohms * 1.1;
    for &[_, z] in lines.iter().flat_map(|line| &line.tdr.by_time_ps) {
        if z.is_finite() {
            y_lo = y_lo.min(z);
            y_hi = y_hi.max(z);
        }
    }
    let pad = ((y_hi - y_lo) * 0.15).max(2.0);
    y_lo = (y_lo - pad).max(0.0);
    y_hi += pad;

    let regions = &first.tdr.profile.regions;
    let via_band = (regions.len() >= 4).then(|| (regions[1].start_s * 1e12, regions[3].end_s * 1e12));

    let plot = Plot::new((id, "small_tdr"))
        .grid_color(pal.plot_axis)
        .height(height)
        .allow_scroll(false)
        .allow_boxed_zoom(false)
        .x_axis_label(x_label(false))
        .y_axis_label("Z (Ω)")
        .label_formatter(hover_label("ps"))
        .include_y(y_lo)
        .include_y(y_hi)
        .show(ui, |plot_ui| {
            if let Some((t0, t1)) = via_band
                && t1 > t0
            {
                plot_ui.span(Span::new("", t0..=t1).axis(Axis::X).fill(shade).border_width(0.0));
            }
            plot_ui.hline(
                HLine::new("", target_ohms)
                    .width(1.2)
                    .style(LineStyle::dashed_dense())
                    .color(pal.text_muted)
                    .allow_hover(false),
            );
            for line in lines {
                plot_ui.line(
                    Line::new(line.legend_name(), PlotPoints::from(line.tdr.by_time_ps.clone()))
                        .width(line.width)
                        .color(line.color),
                );
            }
        });
    mark_extremes(ui, &plot.transform, lines, false);
    ui::copy_data_button(ui, &plot.transform, || PlotExport {
        context: context(),
        ..export(lines, Some(target_ohms), false)
    });
}

/// The data of the plots, with the sections of the lines in the legend.
fn export(lines: &[TdrLine<'_>], target_ohms: Option<f64>, by_distance: bool) -> PlotExport {
    let curve = |line: &TdrLine<'_>| PlotSeries::solid(line.name.as_str(), trace_of(line.tdr, by_distance).to_vec());
    let sections = lines.iter().filter(|line| line.in_legend).flat_map(|line| {
        line.tdr.profile.regions.iter().map(move |region| {
            let (from, to) = x_range(region, by_distance);
            PlotSection {
                curve: line.name.clone(),
                name: region.name.clone(),
                from,
                to,
                min: region.min_ohms,
                mean: region.mean_ohms,
                max: region.max_ohms,
                std: region.std_ohms,
            }
        })
    });
    let target = target_ohms.map(|at| PlotMarker { name: "Target".to_owned(), axis: PlotAxis::Y, at });
    PlotExport {
        title: "TDR".to_owned(),
        x_label: x_label(by_distance).to_owned(),
        y_label: "Z (Ω)".to_owned(),
        curves: lines.iter().map(curve).collect(),
        lines: target.into_iter().collect(),
        sections: sections.collect(),
        ..PlotExport::default()
    }
}

fn trace_of(tdr: &TdrResult, by_distance: bool) -> &[[f64; 2]] {
    if by_distance { &tdr.by_distance_mm } else { &tdr.by_time_ps }
}

fn x_label(by_distance: bool) -> &'static str {
    if by_distance { "Distance along path (mm)" } else { "Round-trip time (ps)" }
}

/// The name of the line under the pointer, and its impedance there.
fn hover_label(x_unit: &'static str) -> impl Fn(&HoverPosition<'_>) -> Option<String> {
    move |hover| match hover {
        HoverPosition::NearDataPoint { plot_name, position, .. } => {
            Some(format!("{plot_name}
{:.1} Ω at {:.1} {x_unit}", position.y, position.x))
        }
        HoverPosition::Elsewhere { .. } => None,
    }
}

/// The points with the lowest and the highest impedance between the ports, traces included. This leaves out the spikes
/// at the ports themselves, as [`TdrProfile::overall`](rf_math::TdrProfile::overall) does.
fn extremes(tdr: &TdrResult, by_distance: bool) -> Option<[[f64; 2]; 2]> {
    let (start, end) = x_range(tdr.profile.overall.as_ref()?, by_distance);
    let trace = trace_of(tdr, by_distance);
    let inside = || trace.iter().copied().filter(|p| (start..=end).contains(&p[0]) && p[1].is_finite());
    let by_ohms = |a: &[f64; 2], b: &[f64; 2]| a[1].total_cmp(&b[1]);
    Some([inside().min_by(by_ohms)?, inside().max_by(by_ohms)?])
}

/// A dot at the lowest and highest impedance of each line in the legend, with the value beside it. The values stay clear
/// of each other, and of the lines where there is room.
fn mark_extremes(ui: &egui::Ui, transform: &PlotTransform, lines: &[TdrLine<'_>], by_distance: bool) {
    const GAP: f32 = 6.0;
    let vp = ViewportPalette::of_ui(ui);
    let frame = *transform.frame();
    let painter = ui.painter_at(frame);
    let marks: Vec<_> = lines
        .iter()
        .filter(|line| line.in_legend)
        .filter_map(|line| Some((line, extremes(line.tdr, by_distance)?)))
        .flat_map(|(line, [low, high])| [(line, low, 1.0), (line, high, -1.0)])
        .map(|(line, [x, z], down)| (line, transform.position_from_point(&PlotPoint::new(x, z)), z, down))
        .filter(|(_, dot, ..)| frame.contains(*dot))
        .collect();
    // The dots first, as the values mustn't cover them
    let mut taken: Vec<_> =
        marks.iter().map(|(_, dot, ..)| egui::Rect::from_center_size(*dot, egui::Vec2::splat(8.0))).collect();
    for (line, dot, ..) in &marks {
        painter.circle(*dot, 3.5, line.color, egui::Stroke::new(1.5, Palette::of_ui(ui).panel));
    }
    let on_lines: Vec<_> = lines
        .iter()
        .flat_map(|line| trace_of(line.tdr, by_distance))
        .map(|&[x, z]| transform.position_from_point(&PlotPoint::new(x, z)))
        .collect();
    for (_, dot, ohms, down) in marks {
        let text = painter.layout_no_wrap(format!("{ohms:.1}"), egui::FontId::proportional(11.0), vp.text);
        let plate = text.size() + egui::vec2(6.0, 2.0);
        let (beside, above) = (0.5 * plate.x + GAP, 0.5 * plate.y + GAP);
        // On the outside of the line if possible, else beside the dot
        let places = [(0.0, 1.0), (1.0, 1.0), (-1.0, 1.0), (1.0, 0.0), (-1.0, 0.0), (0.0, -1.0)];
        let rects = places.map(|(right, out)| {
            egui::Rect::from_center_size(dot + egui::vec2(right * beside, down * out * above), plate)
        });
        let is_free = |r: &egui::Rect| frame.contains_rect(*r) && !taken.iter().any(|t| t.intersects(*r));
        let covered = |r: &egui::Rect| on_lines.iter().filter(|p| r.contains(**p)).count();
        let rect = rects.into_iter().filter(is_free).min_by_key(covered).unwrap_or(rects[0]);
        painter.rect_filled(rect, 3.0, vp.plate);
        painter.galley(rect.min + egui::vec2(3.0, 1.0), text, vp.text);
        taken.push(rect);
    }
}

/// Axis choice and table hover, shared so both tabs open the same way.
#[derive(Default)]
pub struct TdrViewState {
    /// Plot against distance along the path instead of round-trip time.
    pub by_distance: bool,
    /// The section under the pointer in the table.
    hovered_region: Option<usize>,
    /// The section under the pointer in the plot.
    plot_hovered_region: Option<usize>,
}

/// One impedance trace.
pub struct TdrLine<'a> {
    pub name: String,
    /// Not for those that are only there for context.
    pub in_legend: bool,
    pub tdr: &'a TdrResult,
    pub color: egui::Color32,
    pub width: f32,
}

impl TdrLine<'_> {
    /// Without a name, a line has no entry.
    fn legend_name(&self) -> &str {
        if self.in_legend { &self.name } else { "" }
    }
}

/// The run the shaded one is compared with in the table.
pub struct TdrCompare<'a> {
    pub reference_name: String,
    pub reference: &'a TdrResult,
    pub shaded_name: String,
    /// Whether the shaded run is meant to be better, so that the colours say whether it is.
    pub is_progress: bool,
}

pub struct TdrView<'a> {
    pub id: &'static str,
    /// Drawn in order, so the most important come last.
    pub lines: Vec<TdrLine<'a>>,
    /// Run whose sections are shaded and listed. Section edges move with the geometry, so they
    /// only fit one run at a time.
    pub shaded: &'a TdrResult,
    /// Lists both runs' section impedances instead of one run's full statistics.
    pub compare: Option<TdrCompare<'a>>,
    pub target_ohms: Option<f64>,
    /// What the lines are of, for a copy of their data.
    pub context: Box<dyn Fn() -> Vec<InfoRow> + 'a>,
}

/// Draws `view` with an axis switch, or a hint when there is nothing measured yet. It fills its area to
/// the edges: the plot, and the sections in a panel at the right.
pub fn tdr_view_ui<'a>(ui: &mut egui::Ui, state: &mut TdrViewState, view: Option<TdrView<'a>>) {
    let Some(view) = view else {
        ui.centered_and_justified(|ui| {
            ui.weak("No results yet");
        });
        return;
    };

    let by_distance = state.by_distance;
    let tdr = view.shaded;
    let ideal_series = if by_distance { &tdr.ideal_profile_distance_mm } else { &tdr.ideal_profile };

    let dark = ui.visuals().dark_mode;
    let pal = Palette::of_ui(ui);
    let vp = ViewportPalette::of_ui(ui);
    let prev_table_hover = state.hovered_region;
    let prev_plot_hover = state.plot_hovered_region;
    let mut plot_hovered_region: Option<usize> = None;
    let mut table_hovered_region: Option<usize> = None;

    // The sections need the plot's hover state, and the plot what the sections leave: so the table shows
    // what was hovered in the last frame.
    let active_region = prev_plot_hover.or(prev_table_hover);
    ui::Split::right(view.id).default_size(434.0).min_size(300.0).leave(300.0).show(ui, |ui| {
        ui::title_bar(ui, "Section Impedance (Ω)", |_| ());
        ui::panel_stack(ui, "via_3d:tdr_regions_table", |ui| {
            ui::panel_body(ui, |ui| {
                if let Some(compare) = &view.compare {
                    table_hovered_region = compare_table_ui(
                        ui,
                        compare,
                        tdr,
                        view.target_ohms,
                        active_region,
                    );
                } else {
                    tdr_stats_header_row(ui, by_distance);
                    ui.separator();
                    for (idx, reg) in tdr.profile.regions.iter().enumerate() {
                        let is_active = active_region == Some(idx);
                        let hovered = tdr_stats_row(
                            ui,
                            reg,
                            by_distance,
                            Some(tdr_region_color(idx, dark)),
                            is_active,
                            idx % 2 == 1,
                            pal,
                        );
                        if hovered {
                            table_hovered_region = Some(idx);
                        }
                    }
                    if let Some(overall) = &tdr.profile.overall {
                        ui.add_space(4.0);
                        ui.separator();
                        ui.add_space(2.0);
                        tdr_stats_row(
                            ui,
                            overall,
                            by_distance,
                            None,
                            false,
                            false,
                            pal,
                        );
                    }
                }
                ui.add_space(6.0);
                ui.weak("Hover a section or row to highlight its TDR window.");
            });
        });
    });

    // The plot, with the sections shaded
    ui::main_area(ui, |ui| {
        ui::padded(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label("X-axis:");
                ui.selectable_value(&mut state.by_distance, false, x_label(false));
                ui.selectable_value(&mut state.by_distance, true, x_label(true));
            });
            ui.add_space(4.0);
            let height = ui.available_height().max(160.0);
            let points = view.lines.iter().flat_map(|line| trace_of(line.tdr, by_distance));
            let ohms = points.map(|p| p[1]).filter(|z| z.is_finite());
            let (lowest, highest) = ohms.fold((f64::MAX, f64::MIN), |(lo, hi), z| (lo.min(z), hi.max(z)));
            // The names of the sections are above the lines
            let names = (highest - lowest) * f64::from(72.0 / (height - 72.0).max(72.0));
            let plot_resp = Plot::new((view.id, "Reflectometer (TDR)", by_distance))
                .grid_color(ui::Palette::of_ui(ui).plot_axis)
                .legend(Legend::default())
                .x_axis_label(x_label(by_distance))
                .y_axis_label("Z (Ω)")
                .label_formatter(hover_label(if by_distance { "mm" } else { "ps" }))
                .include_y(highest + names.max(0.0))
                .height(height)
                .show(ui, |plot_ui| {
                    for line in &view.lines {
                        plot_ui.line(
                            Line::new(line.legend_name(), PlotPoints::from(trace_of(line.tdr, by_distance).to_vec()))
                                .width(line.width)
                                .color(line.color),
                        );
                    }
                    if view.compare.is_none() && !ideal_series.is_empty() {
                        plot_ui.line(
                            Line::new("Ideal sections", PlotPoints::from(ideal_series.clone()))
                                .width(1.6)
                                .style(LineStyle::dashed_dense())
                                // Not one of the first two, which are the solvers
                                .color(theme::series(3, dark)),
                        );
                    }
                    if let Some(target) = view.target_ohms {
                        plot_ui.hline(
                            HLine::new(format!("Target ({target:.1} Ω)"), target)
                                .width(1.2)
                                .style(LineStyle::dashed_dense())
                                .color(pal.text_muted),
                        );
                    }
                    plot_ui.pointer_coordinate()
                });

            if let Some(ptr) = plot_resp.inner {
                for (idx, reg) in tdr.profile.regions.iter().enumerate() {
                    let (x0, x1) = x_range(reg, by_distance);
                    if ptr.x >= x0 && ptr.x <= x1 {
                        plot_hovered_region = Some(idx);
                        break;
                    }
                }
            }

            let active_region = plot_hovered_region.or(prev_table_hover);
            let transform = plot_resp.transform;
            let frame = *transform.frame();
            let painter = ui.painter_at(frame);
            let label_font = egui::FontId::proportional(10.5);

            for (idx, reg) in tdr.profile.regions.iter().enumerate() {
                let (x0, x1) = x_range(reg, by_distance);
                let sx0 = transform.position_from_point(&PlotPoint::new(x0, 0.0)).x;
                let sx1 = transform.position_from_point(&PlotPoint::new(x1, 0.0)).x;
                let left = sx0.min(sx1).max(frame.left());
                let right = sx0.max(sx1).min(frame.right());
                if right <= left {
                    continue;
                }

                let base_col = tdr_region_color(idx, dark);
                let is_active = active_region == Some(idx);
                let fill_alpha = match (is_active, dark) {
                    (true, true) => 68,
                    (true, false) => 56,
                    (false, true) => 26,
                    (false, false) => 22,
                };
                let band = egui::Rect::from_min_max(
                    egui::pos2(left, frame.top()),
                    egui::pos2(right, frame.bottom()),
                );
                painter.rect_filled(band, 0.0, ui::with_alpha(base_col, fill_alpha));

                // Subtle boundary hairlines
                let border_alpha = if is_active { 150 } else { 65 };
                let border_stroke =
                    egui::Stroke::new(1.0, ui::with_alpha(base_col, border_alpha));
                if sx0 >= frame.left() && sx0 <= frame.right() {
                    painter.line_segment(
                        [
                            egui::pos2(sx0, frame.top()),
                            egui::pos2(sx0, frame.bottom()),
                        ],
                        border_stroke,
                    );
                }
                if sx1 >= frame.left() && sx1 <= frame.right() {
                    painter.line_segment(
                        [
                            egui::pos2(sx1, frame.top()),
                            egui::pos2(sx1, frame.bottom()),
                        ],
                        border_stroke,
                    );
                }

                // Highlight top accent bar when active
                if is_active {
                    let bar = egui::Rect::from_min_max(
                        egui::pos2(left, frame.top()),
                        egui::pos2(right, frame.top() + 3.0),
                    );
                    painter.rect_filled(bar, 0.0, ui::with_alpha(base_col, 220));
                }

                // Section label near the top of the shaded band. The via's sections are often
                // narrower than their names, which then step down to stay clear of each other.
                let width_px = right - left;
                let row = if width_px >= 98.0 { 0 } else { idx };
                let text_col = if is_active { vp.text } else { vp.text_muted };
                painter.text(
                    egui::pos2(0.5 * (left + right), frame.top() + 8.0 + 13.0 * row as f32),
                    egui::Align2::CENTER_TOP,
                    &reg.name,
                    label_font.clone(),
                    text_col,
                );
            }

            mark_extremes(ui, &transform, &view.lines, by_distance);
            ui::copy_data_button(ui, &transform, || {
                let mut export = export(&view.lines, view.target_ohms, by_distance);
                export.context = (view.context)();
                if view.compare.is_none() && !ideal_series.is_empty() {
                    export.curves.push(PlotSeries::dashed("Ideal sections", ideal_series.clone()));
                    let help = "The calculated impedance of each section, as if a TDR had perfect resolution";
                    export.context.push(InfoRow::new("Ideal sections", help));
                }
                export
            });

            // Floating stats callout when hovering a region on the plot
            if let Some(idx) = plot_hovered_region
                && let Some(reg) = tdr.profile.regions.get(idx)
            {
                paint_tdr_region_callout(
                    &painter,
                    frame,
                    reg,
                    tdr_region_color(idx, dark),
                    by_distance,
                    vp,
                );
            }
        });
    });

    if table_hovered_region != prev_table_hover || plot_hovered_region != prev_plot_hover {
        state.hovered_region = table_hovered_region;
        state.plot_hovered_region = plot_hovered_region;
        ui.ctx().request_repaint();
    }
}

/// Theme-aware colour for each of the 5 physical TDR sections:
/// 0: Entry trace, 1: Entry transition, 2: Via core, 3: Exit transition, 4: Exit trace.
fn tdr_region_color(idx: usize, dark: bool) -> egui::Color32 {
    if dark {
        match idx {
            0 => egui::Color32::from_rgb(96, 165, 250), // sky blue (entry trace)
            1 => egui::Color32::from_rgb(251, 191, 36), // amber (entry transition)
            2 => egui::Color32::from_rgb(52, 211, 153), // emerald (via core)
            3 => egui::Color32::from_rgb(244, 114, 182), // rose/pink (exit transition)
            _ => egui::Color32::from_rgb(167, 139, 250), // violet (exit trace)
        }
    } else {
        match idx {
            0 => egui::Color32::from_rgb(37, 99, 235),  // blue
            1 => egui::Color32::from_rgb(217, 119, 6),  // amber
            2 => egui::Color32::from_rgb(5, 150, 105),  // emerald
            3 => egui::Color32::from_rgb(219, 39, 119), // pink
            _ => egui::Color32::from_rgb(124, 58, 237), // violet
        }
    }
}

/// Ends of a section on the plot's x-axis: millimetres along the path, or picoseconds.
fn x_range(reg: &TdrRegion, by_distance: bool) -> (f64, f64) {
    if by_distance {
        (reg.start_m * 1e3, reg.end_m * 1e3)
    } else {
        (reg.start_s * 1e12, reg.end_s * 1e12)
    }
}

fn paint_tdr_region_callout(
    painter: &egui::Painter,
    frame: egui::Rect,
    reg: &TdrRegion,
    color: egui::Color32,
    by_distance: bool,
    vp: &ViewportPalette,
) {
    if frame.width() < 210.0 || frame.height() < 90.0 {
        return;
    }
    let plate_w = 212.0;
    let plate_h = 62.0;
    let plate_rect = egui::Rect::from_min_size(
        egui::pos2(
            frame.right() - plate_w - 8.0,
            frame.bottom() - plate_h - 8.0,
        ),
        egui::vec2(plate_w, plate_h),
    );
    painter.rect_filled(plate_rect, 6.0, vp.plate);
    painter.rect_stroke(
        plate_rect,
        6.0,
        egui::Stroke::new(1.0, vp.plate_border),
        egui::StrokeKind::Inside,
    );

    let title_font = egui::FontId::proportional(11.0);
    let body_font = egui::FontId::monospace(10.0);

    // Colour dot + region name
    let dot_center = egui::pos2(plate_rect.left() + 12.0, plate_rect.top() + 13.0);
    painter.circle_filled(dot_center, 4.0, color);
    painter.text(
        egui::pos2(plate_rect.left() + 21.0, plate_rect.top() + 7.0),
        egui::Align2::LEFT_TOP,
        &reg.name,
        title_font,
        vp.text,
    );

    // Span label (right-aligned on title row)
    let (x0, x1) = x_range(reg, by_distance);
    let span = if by_distance {
        format!("{x0:.2}–{x1:.2} mm")
    } else {
        format!("{x0:.0}–{x1:.0} ps")
    };
    painter.text(
        egui::pos2(plate_rect.right() - 8.0, plate_rect.top() + 8.0),
        egui::Align2::RIGHT_TOP,
        span,
        body_font.clone(),
        vp.text_muted,
    );

    // Min / Mean / Max / Std readout
    let line1 = format!("Min {:>5.1} Ω   Max {:>5.1} Ω", reg.min_ohms, reg.max_ohms);
    let line2 = format!(
        "Mean {:>4.1} Ω   Std {:>5.2} Ω",
        reg.mean_ohms, reg.std_ohms
    );
    painter.text(
        egui::pos2(plate_rect.left() + 10.0, plate_rect.top() + 26.0),
        egui::Align2::LEFT_TOP,
        line1,
        body_font.clone(),
        vp.text,
    );
    painter.text(
        egui::pos2(plate_rect.left() + 10.0, plate_rect.top() + 42.0),
        egui::Align2::LEFT_TOP,
        line2,
        body_font,
        vp.text,
    );
}

const TDR_COL_NAME: f32 = 118.0;
const TDR_COL_SPAN: f32 = 58.0;
const TDR_COL_NUM: f32 = 44.0;
const TDR_ROW_HEIGHT: f32 = 16.0;

fn tdr_stats_header_row(ui: &mut egui::Ui, by_distance: bool) {
    let span_header = if by_distance { "Len (mm)" } else { "Δt (ps)" };
    egui::Frame::new()
        .inner_margin(egui::Margin::symmetric(4, 3))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 4.0;
                ui.allocate_ui_with_layout(
                    egui::vec2(TDR_COL_NAME, TDR_ROW_HEIGHT),
                    egui::Layout::left_to_right(egui::Align::Center),
                    |ui| {
                        ui.set_width(TDR_COL_NAME);
                        ui.strong("Section");
                    },
                );
                for (width, col) in [
                    (TDR_COL_SPAN, span_header),
                    (TDR_COL_NUM, "Min"),
                    (TDR_COL_NUM, "Mean"),
                    (TDR_COL_NUM, "Max"),
                    (TDR_COL_NUM, "Std"),
                ] {
                    ui.allocate_ui_with_layout(
                        egui::vec2(width, TDR_ROW_HEIGHT),
                        egui::Layout::right_to_left(egui::Align::Center),
                        |ui| {
                            ui.set_width(width);
                            ui.strong(col);
                        },
                    );
                }
            });
        });
}

fn tdr_stats_row(
    ui: &mut egui::Ui,
    reg: &TdrRegion,
    by_distance: bool,
    swatch: Option<egui::Color32>,
    highlighted: bool,
    striped: bool,
    pal: &Palette,
) -> bool {
    let fill = if highlighted {
        pal.selection
    } else if striped {
        pal.stripe
    } else {
        egui::Color32::TRANSPARENT
    };
    let (x0, x1) = x_range(reg, by_distance);
    let span_val = if by_distance {
        format!("{:.2}", x1 - x0)
    } else {
        format!("{:.1}", x1 - x0)
    };
    let resp = egui::Frame::new()
        .fill(fill)
        .corner_radius(3.0)
        .inner_margin(egui::Margin::symmetric(4, 3))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 4.0;
                ui.allocate_ui_with_layout(
                    egui::vec2(TDR_COL_NAME, TDR_ROW_HEIGHT),
                    egui::Layout::left_to_right(egui::Align::Center),
                    |ui| {
                        ui.set_width(TDR_COL_NAME);
                        if let Some(col) = swatch {
                            let (r, _) =
                                ui.allocate_exact_size(egui::vec2(9.0, 9.0), egui::Sense::hover());
                            ui.painter().rect_filled(r, 2.0, col);
                        }
                        let text = if swatch.is_none() {
                            egui::RichText::new(&reg.name).strong()
                        } else {
                            egui::RichText::new(&reg.name)
                        };
                        ui.add(egui::Label::new(text).truncate());
                    },
                );
                let cells = [
                    (TDR_COL_SPAN, span_val),
                    (TDR_COL_NUM, format!("{:.1}", reg.min_ohms)),
                    (TDR_COL_NUM, format!("{:.1}", reg.mean_ohms)),
                    (TDR_COL_NUM, format!("{:.1}", reg.max_ohms)),
                    (TDR_COL_NUM, format!("{:.2}", reg.std_ohms)),
                ];
                for (width, val) in cells {
                    ui.allocate_ui_with_layout(
                        egui::vec2(width, TDR_ROW_HEIGHT),
                        egui::Layout::right_to_left(egui::Align::Center),
                        |ui| {
                            ui.set_width(width);
                            ui.label(egui::RichText::new(val).monospace().size(11.0));
                        },
                    );
                }
            });
        })
        .response;
    resp.hovered() || ui.rect_contains_pointer(resp.rect)
}

const COMPARE_COL: f32 = 112.0;

/// Largest distance of a section from `target`, as printed.
fn worst_error(reg: &TdrRegion, target: f64) -> f64 {
    let error = (reg.min_ohms - target)
        .abs()
        .max((reg.max_ohms - target).abs());
    (10.0 * error).round() / 10.0
}

/// Mean and largest error of each section, reference → shaded run. Returns the hovered section.
fn compare_table_ui(
    ui: &mut egui::Ui,
    compare: &TdrCompare<'_>,
    shaded: &TdrResult,
    target_ohms: Option<f64>,
    active: Option<usize>,
) -> Option<usize> {
    let pal = Palette::of_ui(ui);
    let dark = ui.visuals().dark_mode;
    let (pass, warn) = (ui::Tone::Pass.in_ui(ui), ui::Tone::Warn.in_ui(ui));
    let row = |ui: &mut egui::Ui,
               fill,
               name: &mut dyn FnMut(&mut egui::Ui),
               cells: [egui::RichText; 2]| {
        egui::Frame::new()
            .fill(fill)
            .corner_radius(3.0)
            .inner_margin(egui::Margin::symmetric(4, 3))
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 4.0;
                    ui.allocate_ui_with_layout(
                        egui::vec2(TDR_COL_NAME, TDR_ROW_HEIGHT),
                        egui::Layout::left_to_right(egui::Align::Center),
                        |ui| {
                            ui.set_width(TDR_COL_NAME);
                            name(ui);
                        },
                    );
                    for cell in cells {
                        ui.allocate_ui_with_layout(
                            egui::vec2(COMPARE_COL, TDR_ROW_HEIGHT),
                            egui::Layout::right_to_left(egui::Align::Center),
                            |ui| {
                                ui.set_width(COMPARE_COL);
                                ui.label(cell);
                            },
                        );
                    }
                });
            })
            .response
            .rect
    };

    ui.weak(format!(
        "{} → {}",
        compare.reference_name, compare.shaded_name
    ));
    row(
        ui,
        egui::Color32::TRANSPARENT,
        &mut |ui| {
            ui.strong("Section");
        },
        ["Mean", "Largest error"].map(|t| egui::RichText::new(t).strong()),
    );
    ui.separator();

    let mut hovered = None;
    let sections = (compare.reference.profile.regions.iter()).zip(&shaded.profile.regions);
    for (idx, (from, to)) in sections.enumerate() {
        let number = |text: String| egui::RichText::new(text).monospace().size(11.0);
        let mean = number(format!("{:.1} → {:.1}", from.mean_ohms, to.mean_ohms));
        let error = match target_ohms {
            Some(target) => {
                let (a, b) = (worst_error(from, target), worst_error(to, target));
                let text = number(format!("{a:.1} → {b:.1}"));
                match b.total_cmp(&a) {
                    _ if !compare.is_progress => text,
                    std::cmp::Ordering::Less => text.color(pass),
                    std::cmp::Ordering::Equal => text,
                    std::cmp::Ordering::Greater => text.color(warn),
                }
            }
            None => number("—".to_owned()),
        };
        let fill = if active == Some(idx) {
            pal.selection
        } else if idx % 2 == 1 {
            pal.stripe
        } else {
            egui::Color32::TRANSPARENT
        };
        let rect = row(
            ui,
            fill,
            &mut |ui| {
                let (r, _) = ui.allocate_exact_size(egui::vec2(9.0, 9.0), egui::Sense::hover());
                ui.painter()
                    .rect_filled(r, 2.0, tdr_region_color(idx, dark));
                ui.add(egui::Label::new(&to.name).truncate());
            },
            [mean, error],
        );
        if ui.rect_contains_pointer(rect) {
            hovered = Some(idx);
        }
    }
    hovered
}

#[cfg(test)]
mod tests {
    use rf_math::TdrProfile;

    use super::*;

    #[test]
    fn the_extremes_leave_out_the_spikes_at_the_ports() {
        let path = TdrRegion {
            name: "Overall".to_owned(),
            start_s: 0.0,
            end_s: 40e-12,
            start_m: 0.0,
            end_m: 4e-3,
            samples: 5,
            min_ohms: 45.0,
            mean_ohms: 50.0,
            max_ohms: 57.0,
            std_ohms: 1.0,
        };
        let mut tdr = TdrResult {
            by_time_ps: vec![[-10.0, 90.0], [0.0, 50.0], [10.0, 45.0], [20.0, 57.0], [40.0, 50.0], [50.0, 20.0]],
            by_distance_mm: vec![[0.0, 50.0], [1.0, 45.0], [2.0, 57.0], [4.0, 50.0], [5.0, 20.0]],
            ..TdrResult::default()
        };
        assert_eq!(extremes(&tdr, false), None, "without a path");
        tdr.profile = TdrProfile { overall: Some(path), ..TdrProfile::default() };
        assert_eq!(extremes(&tdr, false), Some([[10.0, 45.0], [20.0, 57.0]]));
        assert_eq!(extremes(&tdr, true), Some([[1.0, 45.0], [2.0, 57.0]]));
    }
}
