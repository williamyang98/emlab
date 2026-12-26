//! What the calculators of `via_25d` and `via_3d` have in common around the design being edited: the
//! Stackup column, the parameter panels, and the trace widths solved in the background.
//!
//! Each page keeps its results column, its solver settings and what it runs.

use std::{cell::RefCell, time::Duration};

use pcb_stackup::{LengthUnit, ui::compact_stackup_list_ui};
use visualiser_ui::ui::{self, PresetPicker, theme};

use super::panels::{self, PanelResponse};
use crate::{
    FeedEnd, FeedSizing, ViaConfig, ViaSearchParam, feed_key,
    preview3d::{Editing, Via3dPreview},
};

/// How long the feed cross-section must stay unchanged before its 2D solve starts (seconds).
const FEED_SOLVE_DEBOUNCE_S: f64 = 0.4;

/// What was done to the design in [`ViaDesigner::stackup_column`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StackupResponse {
    /// The design changed in any way.
    pub changed: bool,
    /// It is another kind of via, whose `port_ohms` is the new target.
    pub retargeted: bool,
}

/// Editor state of a via calculator. The page owns the [`ViaConfig`] and passes it in.
pub struct ViaDesigner {
    pub unit: LengthUnit,
    /// The 3D preview of the design, where the return vias are dragged.
    pub preview3d: Via3dPreview,
    /// The parameter being edited, which the preview puts the spotlight on.
    pub editing: Option<Editing>,
    /// Each preset's picture in the picker, by its index, kept so it's drawn once.
    pub preset_tiles: Vec<Via3dPreview>,
    preset_picker: PresetPicker,
    selected_layer: Option<usize>,
    /// The feed width solve running in the background, if any.
    feed_sizing: Option<FeedSizing>,
    /// The feed cross-section wanted next and when it was first wanted (UI seconds): a solve
    /// starts once it has held still for [`FEED_SOLVE_DEBOUNCE_S`].
    feed_wanted: Option<(String, f64)>,
}

impl Default for ViaDesigner {
    fn default() -> Self {
        Self {
            unit: LengthUnit::Mm,
            preview3d: Via3dPreview::new(),
            editing: None,
            preset_tiles: Vec::new(),
            preset_picker: PresetPicker::default(),
            selected_layer: Some(0),
            feed_sizing: None,
            feed_wanted: None,
        }
    }
}

impl ViaDesigner {
    /// Keeps the 2D feed solve for `config` going in the background: drops a solve the design has
    /// moved on from, starts one once the design holds still, and polls it. Returns whether a solve
    /// finished, which changes an automatic width.
    pub fn drive_feed_sizing(&mut self, ctx: &egui::Context, config: &ViaConfig) -> bool {
        let wanted = FeedEnd::ALL
            .into_iter()
            .find(|&end| config.has_auto_width(end) && config.solved_feed(end).is_none())
            .filter(|_| config.validate().is_ok())
            .and_then(|end| Some((end, feed_key(config, end)?)));
        if self
            .feed_sizing
            .as_ref()
            .is_some_and(|s| wanted.as_ref().is_none_or(|(_, k)| k != s.key()))
        {
            self.feed_sizing = None;
        }
        let now = ctx.input(|i| i.time);
        match (&wanted, &self.feed_sizing) {
            (None, _) => self.feed_wanted = None,
            (Some((end, key)), None) => {
                let since = match &self.feed_wanted {
                    Some((k, t)) if k == key || k.is_empty() => *t,
                    _ => {
                        self.feed_wanted = Some((key.clone(), now));
                        now
                    }
                };
                if now - since >= FEED_SOLVE_DEBOUNCE_S {
                    let repaint = ctx.clone();
                    self.feed_sizing = FeedSizing::start(config, *end, move || repaint.request_repaint()).ok();
                } else {
                    ctx.request_repaint_after(Duration::from_secs_f64(
                        FEED_SOLVE_DEBOUNCE_S - (now - since),
                    ));
                }
            }
            (Some(_), Some(_)) => {}
        }
        let Some(sizing) = &mut self.feed_sizing else {
            return false;
        };
        if sizing.poll().is_none() {
            return false;
        }
        self.feed_sizing = None;
        // The other feed, if it still needs solving, starts at once: the design has already held
        // still.
        self.feed_wanted = Some((String::new(), f64::NEG_INFINITY));
        ctx.request_repaint();
        true
    }

    /// The left column of the page: the preset, layers and 3D preview of `config`. Show it before
    /// [`Self::parameter_panels`].
    pub fn stackup_column(
        &mut self,
        ui: &mut egui::Ui,
        id: &'static str,
        config: &mut ViaConfig,
    ) -> StackupResponse {
        // In a narrow window, the tables need the width more. The least has room for the buttons over the preview
        let width = (0.3 * ui.available_width()).clamp(428.0, 480.0);
        let split = ui::Split::designer_left(id).default_size(width).show(ui, |ui| {
            let height = ui.available_height();
            ui::panel_stack(ui, "scroll", |ui| self.stackup_panel(ui, id, config, height))
        });
        split.inner
    }

    fn stackup_panel(
        &mut self,
        ui: &mut egui::Ui,
        id: &str,
        config: &mut ViaConfig,
        height: f32,
    ) -> StackupResponse {
        let top = ui.cursor().top();
        let mut out = StackupResponse::default();
        ui::title_bar(ui, "Stackup", |ui| {
            ui::numbers_button(ui, &mut self.preview3d.settings.numeric);
        });
        ui::panel_body(ui, |ui| {
            let picked = self.pick_preset(ui, id, config);
            ui.add_space(4.0);
            out.retargeted = panels::topology_picker(ui, config) || picked;
            ui.add_space(4.0);

            let layers = &mut self.selected_layer;
            let list = compact_stackup_list_ui(ui, &mut config.stackup, layers, None);
            let edited = list.changed;
            if let Some(edit) = list.edit {
                config.follow_layers(edit);
            } else if edited {
                config.fit_layers_to_stackup();
            }
            ui.add_space(6.0);

            // As of the last frame: the fields come after the preview.
            self.preview3d.set_editing(self.editing);
            // The rest of the column, less the padding below it
            let rest = height - (ui.cursor().top() - top) - f32::from(theme::PANEL_PADDING);
            let size = egui::vec2(ui.available_width().max(180.0), rest.max(280.0));
            let (_, dragged) = self.preview3d.edit(ui, config, size, self.unit);
            out.changed = out.retargeted || edited || dragged;
        });
        out
    }

    /// Shows which preset `config` still matches, if any, and replaces it with the one picked. The
    /// cell size stays.
    fn pick_preset(&mut self, ui: &mut egui::Ui, id: &str, config: &mut ViaConfig) -> bool {
        let presets = ViaConfig::presets();
        let resolution_m = config.resolution_m;
        let current = presets
            .iter()
            .position(|(_, p)| ViaConfig { resolution_m, ..p.clone() } == *config);
        let label = current.map_or("Custom design", |i| presets[i].0);
        let unit = self.unit;
        let tiles = RefCell::new(&mut self.preset_tiles);
        let picked = self.preset_picker.show(
            ui,
            id,
            label,
            || presets.iter().enumerate().collect::<Vec<_>>(),
            |(_, (name, _))| name,
            |ui, rect, (i, (_, config))| {
                let mut tiles = tiles.borrow_mut();
                if tiles.len() <= *i {
                    tiles.resize_with(i + 1, Via3dPreview::thumbnail);
                }
                tiles[*i].set_config(config);
                tiles[*i].paint(ui, rect, unit);
            },
        );
        if let Some((i, _)) = picked
            && Some(i) != current
            && let Some(next) = ViaConfig::preset_at_resolution(i, resolution_m)
        {
            *config = next;
            self.selected_layer = Some(0);
            return true;
        }
        false
    }

    /// The tables of the layers and the panels under them, for the page's [`panel_stack`](ui::panel_stack). `searched`
    /// is the parameter being searched.
    pub fn parameter_panels(
        &mut self,
        ui: &mut egui::Ui,
        config: &mut ViaConfig,
        searched: Option<ViaSearchParam>,
        can_search: bool,
    ) -> PanelResponse {
        let was_editing = self.editing.take();
        let editing = &mut self.editing;
        let selected = &mut self.selected_layer;
        let layers = panels::tables_ui(ui, config, &mut self.unit, selected, searched, can_search, editing);
        let via = panels::via_panels_ui(ui, config, self.unit, searched, can_search, editing);
        if self.editing != was_editing {
            // The preview, drawn before this, moves its spotlight in the next frame.
            ui.ctx().request_repaint();
        }
        PanelResponse {
            search_param: layers.search_param.or(via.search_param),
            changed: layers.changed || via.changed,
        }
    }
}

#[cfg(test)]
mod tests {
    use egui_kittest::{Harness, kittest::Queryable as _};

    use super::*;
    use crate::ViaPreset;

    #[test]
    fn stackup_column_reports_a_new_kind_of_via_and_keeps_the_preview_settings() {
        struct State {
            designer: ViaDesigner,
            config: ViaConfig,
            edits: Vec<StackupResponse>,
        }
        let mut h = Harness::builder()
            .with_size([1280.0, 800.0])
            .with_accessibility_check(false)
            .with_context_setup(theme::install)
            .build_ui_state(
                |ui, s: &mut State| {
                    let edit = s.designer.stackup_column(ui, "test:stackup", &mut s.config);
                    if edit != StackupResponse::default() {
                        s.edits.push(edit);
                    }
                },
                State {
                    designer: ViaDesigner::default(),
                    config: ViaConfig::from_preset(ViaPreset::FourLayer),
                    edits: Vec::new(),
                },
            );
        // Also set in the preview's own menu, so the column must not overwrite it.
        h.state_mut().designer.preview3d.settings.numeric = true;
        h.run();
        assert!(h.state().designer.preview3d.settings.numeric);
        assert_eq!(h.state().edits, [], "drawing changes nothing");

        h.get_by_value("single-ended").click();
        h.run();
        h.get_by_label("differential").click();
        h.run();
        let s = h.state();
        assert!(s.config.is_differential());
        assert_eq!(s.edits, [StackupResponse { changed: true, retargeted: true }]);
    }
}
