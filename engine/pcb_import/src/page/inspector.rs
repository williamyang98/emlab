//! The Board Inspector tab: netlist, stackup, and details of what is selected.

use electrostatic_2d_ui::sub_tab_bar;
use pcb_stackup::{StackupLayerKind, ui::compact_stackup_list_ui};
use visualiser_ui::ui::{self, Tone, icons};

use super::{BOARD_MIN_WIDTH, InspectorLeftTab, PcbImportPage, canvas::HoveredItem};
use crate::{
    CopperShape, ImportProblem, MissingPart, geometry::hypot2, triangulate::polygon_signed_area,
};

impl PcbImportPage {
    pub(super) fn standalone_inspector_ui(&mut self, ui: &mut egui::Ui) {
        ui::Split::left("pcb_inspector:source")
            .min_size(260.0)
            .leave(BOARD_MIN_WIDTH + 220.0)
            .show(ui, |ui| {
                ui::panel_stack(ui, "pcb_inspector:source_scroll", |ui| {
                    self.loader_ui(ui);
                    self.inspector_sidebar_ui(ui);
                });
            });
        ui::Split::right("pcb_inspector:entity")
            .default_size(270.0)
            .min_size(220.0)
            .leave(BOARD_MIN_WIDTH)
            .show(ui, |ui| {
                ui::panel_stack(ui, "pcb_inspector:entity_scroll", |ui| self.entity_ui(ui));
            });
        ui::main_area(ui, |ui| {
            // Its height is fixed, so that the board stays in place when the pointer moves over it
            egui::Panel::bottom("pcb_inspector:status")
                .exact_size(32.0)
                .show(ui, |ui| self.hover_audit_strip_ui(ui));
            ui::main_area(ui, |ui| self.board_canvas_ui(ui, false));
        });
    }

    fn entity_ui(&mut self, ui: &mut egui::Ui) {
        let (is_hover, item) = match (&self.hovered_item, &self.selected_item) {
            (Some(h), _) => (true, Some(h.clone())),
            (None, Some(s)) => (false, Some(s.clone())),
            (None, None) => (false, None),
        };
        let title = match (&item, is_hover) {
            (Some(_), true) => "Hovered Entity",
            (Some(_), false) => "Selected Entity",
            (None, _) => "Entity",
        };
        ui::title_bar(ui, title, |ui| {
            if self.selected_item.is_some()
                && ui.add(ui::icon_button(icons::ICON_CLOSE)).on_hover_text("Clear").clicked()
            {
                self.selected_item = None;
                self.highlighted_net = None;
                self.preview3d.invalidate();
            }
        });
        ui::panel_body(ui, |ui| {
            let Some(item) = item else {
                ui.weak("Hover any trace, pad, pour, or via in 2D or 3D to inspect its geometry. Click to pin & highlight its net.");
                ui.add_space(8.0);
                ui.strong("Board Summary");
                egui::Grid::new("pcb_board_summary_grid")
                    .num_columns(2)
                    .spacing([8.0, 3.0])
                    .show(ui, |ui| {
                        ui.weak("Name");
                        ui.label(&self.board.name);
                        ui.end_row();
                        if let Some((bmin, bmax)) = self.board.bounds_m() {
                            ui.weak("Size");
                            ui.label(format!(
                                "{:.2} × {:.2} mm",
                                (bmax[0] - bmin[0]) * 1e3,
                                (bmax[1] - bmin[1]) * 1e3
                            ));
                            ui.end_row();
                        }
                        ui.weak("Thickness");
                        ui.label(format!(
                            "{:.3} mm",
                            self.board.stackup.total_thickness_m() * 1e3
                        ));
                        ui.end_row();
                        ui.weak("Copper layers");
                        ui.label(self.board.layers.len().to_string());
                        ui.end_row();
                        ui.weak("Drills / Vias");
                        ui.label(self.board.drills.len().to_string());
                        ui.end_row();
                        ui.weak("Nets");
                        ui.label(self.net_stats.len().to_string());
                        ui.end_row();
                    });
                return;
            };

            let z_spans = self.board.stackup.z_spans_from_bottom();
            let mut highlight_request: Option<String> = None;

            match item {
                HoveredItem::Drill(d_idx) => {
                    if let Some(d) = self.board.drills.get(d_idx) {
                        let lo = d.start_layer.min(d.end_layer);
                        let hi = d.start_layer.max(d.end_layer);
                        let barrel_len_m = (z_spans[lo].1 - z_spans[hi].0).abs();
                        let start_name = self
                            .board
                            .layer_by_row(lo)
                            .map_or_else(|| format!("row {lo}"), |l| l.name.clone());
                        let end_name = self
                            .board
                            .layer_by_row(hi)
                            .map_or_else(|| format!("row {hi}"), |l| l.name.clone());
                        let pad_d = d.pad_diameter_m.or_else(|| {
                            self.board
                                .measure_pad_diameter_m(d.center, lo, d.net.as_deref())
                        });

                        egui::Grid::new("pcb_entity_drill_grid")
                            .num_columns(2)
                            .spacing([8.0, 4.0])
                            .show(ui, |ui| {
                                ui.weak("Type");
                                ui.strong(if d.plated { "PTH Via" } else { "NPTH Hole" });
                                ui.end_row();

                                ui.weak("Net");
                                ui.label(d.net.as_deref().unwrap_or("—"));
                                ui.end_row();

                                ui.weak("Drill Ø");
                                ui.label(format!("{:.3} mm", d.drill_diameter_m * 1e3));
                                ui.end_row();

                                if let Some(pd) = pad_d {
                                    ui.weak("Pad Ø");
                                    ui.label(format!("{:.3} mm", pd * 1e3));
                                    ui.end_row();
                                }

                                ui.weak("Barrel len");
                                ui.label(format!("{:.3} mm", barrel_len_m * 1e3));
                                ui.end_row();

                                ui.weak("Span");
                                ui.label(format!("{start_name} ↔ {end_name}"));
                                ui.end_row();

                                ui.weak("Centre");
                                ui.label(format!(
                                    "({:.3}, {:.3}) mm",
                                    d.center[0] * 1e3,
                                    d.center[1] * 1e3
                                ));
                                ui.end_row();
                            });

                        if let Some(net) = &d.net {
                            ui.add_space(6.0);
                            if ui.small_button(format!("Highlight {net}")).clicked() {
                                highlight_request = Some(net.clone());
                            }
                        }
                    }
                }
                HoveredItem::Feature {
                    layer_idx,
                    feat_idx,
                } => {
                    if let Some(layer) = self.board.layers.get(layer_idx)
                        && let Some(f) = layer.features.get(feat_idx)
                    {
                        let cu_row = layer.stackup_row;
                        let cu_t_um = self.board.stackup.layers[cu_row].thickness_m * 1e6;

                        egui::Grid::new("pcb_entity_feat_grid")
                            .num_columns(2)
                            .spacing([8.0, 4.0])
                            .show(ui, |ui| {
                                ui.weak("Type");
                                ui.strong(format!("{:?}", f.role));
                                ui.end_row();

                                ui.weak("Layer");
                                ui.label(format!("{} (row {cu_row})", layer.name));
                                ui.end_row();

                                ui.weak("Net");
                                ui.label(f.net.as_deref().unwrap_or("—"));
                                ui.end_row();

                                if let Some(r) = &f.refdes {
                                    ui.weak("Component");
                                    let pin_str = f
                                        .pin
                                        .as_deref()
                                        .map_or_else(|| r.clone(), |p| format!("{r}:{p}"));
                                    ui.label(pin_str);
                                    ui.end_row();
                                }

                                ui.weak("Cu thickness");
                                ui.label(format!("{cu_t_um:.1} µm ({:.2} oz)", cu_t_um / 35.0));
                                ui.end_row();

                                match &f.shape {
                                    CopperShape::Segment { a, b, width_m } => {
                                        let len = hypot2(b[0] - a[0], b[1] - a[1]);
                                        ui.weak("Trace width");
                                        ui.label(format!("{:.3} mm", width_m * 1e3));
                                        ui.end_row();
                                        ui.weak("Seg length");
                                        ui.label(format!("{:.3} mm", len * 1e3));
                                        ui.end_row();
                                    }
                                    CopperShape::Arc {
                                        radius_m,
                                        sweep_rad,
                                        width_m,
                                        ..
                                    } => {
                                        ui.weak("Trace width");
                                        ui.label(format!("{:.3} mm", width_m * 1e3));
                                        ui.end_row();
                                        ui.weak("Arc R / len");
                                        ui.label(format!(
                                            "{:.3} / {:.3} mm",
                                            radius_m * 1e3,
                                            (radius_m * sweep_rad.abs()) * 1e3
                                        ));
                                        ui.end_row();
                                    }
                                    CopperShape::Circle { center, radius_m } => {
                                        ui.weak("Diameter");
                                        ui.label(format!("Ø{:.3} mm", 2.0 * radius_m * 1e3));
                                        ui.end_row();
                                        ui.weak("Centre");
                                        ui.label(format!(
                                            "({:.3}, {:.3}) mm",
                                            center[0] * 1e3,
                                            center[1] * 1e3
                                        ));
                                        ui.end_row();
                                    }
                                    CopperShape::RoundedRect {
                                        center,
                                        width_m,
                                        height_m,
                                        corner_radius_m,
                                        ..
                                    } => {
                                        ui.weak("Size");
                                        ui.label(format!(
                                            "{:.3} × {:.3} mm",
                                            width_m * 1e3,
                                            height_m * 1e3
                                        ));
                                        ui.end_row();
                                        ui.weak("Corner R");
                                        ui.label(format!("{:.3} mm", corner_radius_m * 1e3));
                                        ui.end_row();
                                        ui.weak("Centre");
                                        ui.label(format!(
                                            "({:.3}, {:.3}) mm",
                                            center[0] * 1e3,
                                            center[1] * 1e3
                                        ));
                                        ui.end_row();
                                    }
                                    CopperShape::Polygon { outer, .. } => {
                                        let area_mm2 = polygon_signed_area(outer).abs() * 1e6;
                                        let (a, b) = f.shape.aabb();
                                        ui.weak("Area");
                                        ui.label(format!("{area_mm2:.2} mm²"));
                                        ui.end_row();
                                        ui.weak("Bounds");
                                        ui.label(format!(
                                            "{:.2} × {:.2} mm",
                                            (b[0] - a[0]) * 1e3,
                                            (b[1] - a[1]) * 1e3
                                        ));
                                        ui.end_row();
                                        ui.weak("Vertices");
                                        ui.label(outer.len().to_string());
                                        ui.end_row();
                                    }
                                }
                            });

                        // Adjacent dielectrics from stackup (above & below this copper row)
                        let adj_above = cu_row.checked_sub(1).and_then(|r| {
                            self.board.stackup.layers.get(r).and_then(|l| match &l.kind {
                                StackupLayerKind::Dielectric {
                                    material,
                                    epsilon_r,
                                    ..
                                } => Some((material.as_str(), l.thickness_m, *epsilon_r)),
                                _ => None,
                            })
                        });
                        let adj_below =
                            self.board.stackup.layers.get(cu_row + 1).and_then(|l| match &l.kind {
                                StackupLayerKind::Dielectric {
                                    material,
                                    epsilon_r,
                                    ..
                                } => Some((material.as_str(), l.thickness_m, *epsilon_r)),
                                _ => None,
                            });
                        if adj_above.is_some() || adj_below.is_some() {
                            ui.add_space(6.0);
                            ui.strong("Adjacent Dielectrics");
                            if let Some((mat, h, er)) = adj_above {
                                ui.label(format!("Above: {mat} · {:.3} mm · εr={er:.2}", h * 1e3));
                            }
                            if let Some((mat, h, er)) = adj_below {
                                ui.label(format!("Below: {mat} · {:.3} mm · εr={er:.2}", h * 1e3));
                            }
                        }

                        if let Some(net) = &f.net {
                            ui.add_space(6.0);
                            if ui.small_button(format!("Highlight {net}")).clicked() {
                                highlight_request = Some(net.clone());
                            }
                        }
                    }
                }
            }

            if let Some(net) = highlight_request {
                self.highlighted_net = Some(net);
                self.preview3d.invalidate();
            }
        });
    }

    fn inspector_sidebar_ui(&mut self, ui: &mut egui::Ui) {
        sub_tab_bar(
            ui,
            &mut self.left_tab,
            &[
                (InspectorLeftTab::Layers, "Layers"),
                (InspectorLeftTab::Netlist, &format!("Netlist ({})", self.net_stats.len())),
                (InspectorLeftTab::Stackup, "Stackup"),
            ],
        );
        ui::panel_body(ui, |ui| match self.left_tab {
            InspectorLeftTab::Layers => self.layers_panel_ui(ui),
            InspectorLeftTab::Netlist => self.netlist_panel_ui(ui),
            InspectorLeftTab::Stackup => self.stackup_panel_ui(ui),
        });
    }

    fn netlist_panel_ui(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.add(
                egui::TextEdit::singleline(&mut self.net_filter)
                    .desired_width(ui.available_width() - 64.0)
                    .hint_text("Filter nets…"),
            );
            if ui
                .add_enabled(self.highlighted_net.is_some(), egui::Button::new("Clear"))
                .clicked()
            {
                self.highlighted_net = None;
                self.preview3d.invalidate();
            }
        });
        ui.add_space(4.0);

        let filter = self.net_filter.trim().to_ascii_lowercase();
        let mut clicked: Option<String> = None;
        for (net, st) in &self.net_stats {
            if !filter.is_empty() && !net.to_ascii_lowercase().contains(&filter) {
                continue;
            }
            let selected = self.highlighted_net.as_deref() == Some(net.as_str());
            let label = format!(
                "{net}   ({}t · {}p · {}z · {}v)",
                st.traces, st.pads, st.pours, st.vias
            );
            if ui.selectable_label(selected, label).clicked() {
                clicked = Some(net.clone());
            }
        }
        if let Some(net) = clicked {
            if self.highlighted_net.as_deref() == Some(net.as_str()) {
                self.highlighted_net = None;
            } else {
                self.highlighted_net = Some(net);
            }
            self.preview3d.invalidate();
        }
    }

    fn stackup_panel_ui(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.strong("Total thickness:");
            ui.label(format!("{:.3} mm", self.board.stackup.total_thickness_m() * 1e3));
        });
        ui.add_space(4.0);
        let stack_resp = compact_stackup_list_ui(
            ui,
            &mut self.board.stackup,
            &mut self.selected_stackup_layer,
            None,
        );
        if stack_resp.changed {
            self.preview3d.invalidate();
        }
        let is_guess = |p: &ImportProblem| p.missing == MissingPart::Stackup;
        if self.board.import_problems.iter().any(is_guess) {
            ui.add_space(4.0);
            ui::tone_label(ui, Tone::Warn, "This stackup is a guess.");
            if ui
                .button("Values Are Right")
                .on_hover_text("Removes the warnings about the stackup, once you have set its values")
                .clicked()
            {
                self.board.import_problems.retain(|p| !is_guess(p));
            }
        }
        ui.add_space(12.0);
        ui.strong("Layer Properties");
        let mut is_edited = false;
        egui::Grid::new("pcb_stackup_audit_grid")
            .num_columns(3)
            .spacing([8.0, 4.0])
            .show(ui, |ui| {
                ui.weak("Layer");
                ui.weak("Thickness");
                ui.weak("Material / Role");
                ui.end_row();
                for (i, layer) in self.board.stackup.layers.iter_mut().enumerate() {
                    ui.label(format!("L{i} {}", layer.name));
                    let mut thickness_mm = layer.thickness_m * 1e3;
                    let field = egui::DragValue::new(&mut thickness_mm)
                        .range(0.001..=10.0)
                        .clamp_existing_to_range(false)
                        .speed(0.005)
                        .fixed_decimals(3)
                        .suffix(" mm");
                    if ui.add(field).changed() {
                        layer.thickness_m = thickness_mm * 1e-3;
                        is_edited = true;
                    }
                    match &mut layer.kind {
                        StackupLayerKind::Copper { content, .. } => {
                            ui.label(content.label());
                        }
                        StackupLayerKind::Dielectric {
                            material,
                            epsilon_r,
                            ..
                        } => {
                            ui.horizontal(|ui| {
                                let field = egui::DragValue::new(epsilon_r)
                                    .range(1.0..=100.0)
                                    .clamp_existing_to_range(false)
                                    .speed(0.01)
                                    .fixed_decimals(2)
                                    .prefix("εr ");
                                is_edited |= ui.add(field).changed();
                                ui.label(material.as_str());
                            });
                        }
                    }
                    ui.end_row();
                }
            });
        if is_edited {
            // What was meshed is for the old values. A trace profile says itself that it is outdated.
            self.preview3d.invalidate();
            self.fdtd_summary = None;
        }
    }

    fn hover_audit_strip_ui(&self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            if let Some(p) = self.cursor_board_m {
                ui.monospace(format!("X: {:8.3} mm   Y: {:8.3} mm", p[0] * 1e3, p[1] * 1e3));
                if let Some((bmin, _)) = self.board.bounds_m() {
                    ui.weak(format!(
                        "(rel {:.2}, {:.2} mm)",
                        (p[0] - bmin[0]) * 1e3,
                        (p[1] - bmin[1]) * 1e3
                    ));
                }
            } else {
                ui.weak("Hover over board to inspect features, click to highlight net");
            }
            if self.hovered_item.is_some() || self.highlighted_net.is_some() {
                ui.separator();
            }
            match &self.hovered_item {
                Some(HoveredItem::Drill(d_idx)) => {
                    if let Some(d) = self.board.drills.get(*d_idx) {
                        let kind = if d.plated { "PTH Via" } else { "NPTH Drill" };
                        let net = d.net.as_deref().unwrap_or("—");
                        ui.strong(format!(
                            "{kind} | Net: {net} | Ø{:.3} mm | Span: row {}↔{}",
                            d.drill_diameter_m * 1e3,
                            d.start_layer,
                            d.end_layer
                        ));
                    }
                }
                Some(HoveredItem::Feature {
                    layer_idx,
                    feat_idx,
                }) => {
                    if let Some(layer) = self.board.layers.get(*layer_idx)
                        && let Some(f) = layer.features.get(*feat_idx)
                    {
                        let net = f.net.as_deref().unwrap_or("—");
                        let pad_id = match (&f.refdes, &f.pin) {
                            (Some(r), Some(p)) => format!(" | Pin: {r}:{p}"),
                            (Some(r), None) => format!(" | Ref: {r}"),
                            _ => String::new(),
                        };
                        let dim = describe_shape_dims(&f.shape);
                        ui.strong(format!(
                            "{:?} on {} | Net: {net}{pad_id} | {dim}",
                            f.role, layer.name
                        ));
                    }
                }
                None => {
                    if let Some(net) = &self.highlighted_net {
                        ui.weak(format!("Highlighted net: {net} (click empty space or Clear to reset)"));
                    }
                }
            }
        });
    }
}

fn describe_shape_dims(shape: &CopperShape) -> String {
    match shape {
        CopperShape::Segment { a, b, width_m } => {
            let len = hypot2(b[0] - a[0], b[1] - a[1]);
            format!("W={:.3} mm, L={:.3} mm", width_m * 1e3, len * 1e3)
        }
        CopperShape::Arc {
            radius_m,
            sweep_rad,
            width_m,
            ..
        } => format!(
            "Arc W={:.3} mm, R={:.3} mm, {:.1}°",
            width_m * 1e3,
            radius_m * 1e3,
            sweep_rad.to_degrees()
        ),
        CopperShape::Circle { radius_m, .. } => format!("Ø{:.3} mm", 2.0 * radius_m * 1e3),
        CopperShape::RoundedRect {
            width_m,
            height_m,
            corner_radius_m,
            ..
        } => format!(
            "{:.3} × {:.3} mm (r={:.3})",
            width_m * 1e3,
            height_m * 1e3,
            corner_radius_m * 1e3
        ),
        CopperShape::Polygon { outer, .. } => format!("Polygon ({} verts)", outer.len()),
    }
}
