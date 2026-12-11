//! Workbench docks: three resizable panels around the viewport, each holding a strip of tabs.
//!
//! The shell gathers [`TabSpec`]s from the driver and its own built-in tabs every frame, and
//! [`DockLayout`] remembers which docks are open and which tab each one shows.

use super::chrome::{tab, tab_bar};
use super::theme::icons;

/// A panel around the viewport.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Dock {
    /// Explorer side: the test suite, the geometry inspector.
    Left,
    /// Inspector side: configuration, setup info, the focused test.
    Right,
    /// Plots and metrics.
    Bottom,
}

impl Dock {
    pub const ALL: [Dock; 3] = [Dock::Left, Dock::Right, Dock::Bottom];

    pub fn name(self) -> &'static str {
        match self {
            Dock::Left => "Left panel",
            Dock::Right => "Right panel",
            Dock::Bottom => "Bottom panel",
        }
    }
}

/// Stable identifier of a tab, unique across the shell and the driver.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TabId(pub &'static str);

impl TabId {
    /// The 3D scene's layer stack, layer controls and camera.
    pub const LAYERS: TabId = TabId("workbench:layers");
    /// The geometry inspector, for sources with a declared scene.
    pub const GEOMETRY: TabId = TabId("workbench:geometry");
    /// The source's grid, timing, boundaries and overlay elements.
    pub const SETUP: TabId = TabId("workbench:setup");
    /// The source's report: summary, info rows and metric checks.
    pub const METRICS: TabId = TabId("workbench:metrics");
    /// The source's cartesian and polar plots.
    pub const PLOTS: TabId = TabId("workbench:plots");

    /// Every tab the shell adds itself, whichever source it shows.
    pub const BUILT_IN: [TabId; 5] = [
        TabId::SETUP,
        TabId::METRICS,
        TabId::PLOTS,
        TabId::GEOMETRY,
        TabId::LAYERS,
    ];

    /// The dock a shell tab always lives in, or `None` for a page's own tab.
    pub fn built_in_dock(self) -> Option<Dock> {
        match self {
            TabId::GEOMETRY | TabId::LAYERS => Some(Dock::Left),
            TabId::SETUP | TabId::METRICS => Some(Dock::Right),
            TabId::PLOTS => Some(Dock::Bottom),
            _ => None,
        }
    }

    /// The id without its owner prefix: `"setup"` for `"workbench:setup"`.
    pub fn short_name(self) -> &'static str {
        self.0.rsplit(':').next().unwrap_or(self.0)
    }
}

/// One tab offered to the shell this frame.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TabSpec {
    pub id: TabId,
    pub title: String,
    pub dock: Dock,
}

impl TabSpec {
    pub fn new(id: TabId, title: impl Into<String>, dock: Dock) -> Self {
        Self {
            id,
            title: title.into(),
            dock,
        }
    }
}

/// Titles of the tabs in `dock`, joined, or `None` when it has none.
pub fn dock_label(tabs: &[TabSpec], dock: Dock) -> Option<String> {
    let titles: Vec<&str> = tabs
        .iter()
        .filter(|t| t.dock == dock)
        .map(|t| t.title.as_str())
        .collect();
    (!titles.is_empty()).then(|| titles.join(" · "))
}

#[derive(Clone, Copy, Debug)]
struct DockState {
    open: bool,
    /// The tab last chosen; falls back to the dock's first tab when it is gone.
    selected: Option<TabId>,
}

/// Which docks are open and which tab each shows.
#[derive(Clone, Debug)]
pub struct DockLayout {
    docks: [DockState; 3],
}

impl Default for DockLayout {
    fn default() -> Self {
        let state = DockState {
            open: true,
            selected: None,
        };
        Self { docks: [state; 3] }
    }
}

impl DockLayout {
    fn state(&self, dock: Dock) -> &DockState {
        &self.docks[dock as usize]
    }

    fn state_mut(&mut self, dock: Dock) -> &mut DockState {
        &mut self.docks[dock as usize]
    }

    pub fn is_open(&self, dock: Dock) -> bool {
        self.state(dock).open
    }

    pub fn set_open(&mut self, dock: Dock, open: bool) {
        self.state_mut(dock).open = open;
    }

    /// Opens `dock` on tab `id`.
    pub fn focus(&mut self, dock: Dock, id: TabId) {
        let state = self.state_mut(dock);
        state.open = true;
        state.selected = Some(id);
    }

    /// The tab `dock` shows among `tabs`: the selected one if still offered, else the first.
    pub fn active(&self, dock: Dock, tabs: &[TabSpec]) -> Option<TabId> {
        let mut docked = tabs.iter().filter(|t| t.dock == dock).map(|t| t.id);
        let first = docked.clone().next()?;
        let selected = self.state(dock).selected;
        Some(
            selected
                .filter(|s| docked.any(|id| id == *s))
                .unwrap_or(first),
        )
    }

    /// Draws `dock` as a resizable panel holding its `tabs`: a tab bar with a hide button, then
    /// `body` for the active tab. Draws nothing when the dock is closed or empty.
    ///
    /// Only a clicked tab becomes the dock's selection: falling back to the first tab while the
    /// selected one is not offered changes nothing, so a tab that appears later (Geometry once the
    /// scene arrives) or comes back (Metrics after a new report) is shown again.
    pub fn show(
        &mut self,
        ui: &mut egui::Ui,
        dock: Dock,
        tabs: &[TabSpec],
        body: impl FnOnce(&mut egui::Ui, TabId),
    ) {
        if !self.is_open(dock) {
            return;
        }
        let Some(active) = self.active(dock, tabs) else {
            return;
        };
        let panel = match dock {
            Dock::Left => egui::Panel::left("workbench:dock_left")
                .default_size(340.0)
                .min_size(260.0),
            Dock::Right => egui::Panel::right("workbench:dock_right")
                .default_size(400.0)
                .min_size(300.0),
            Dock::Bottom => egui::Panel::bottom("workbench:dock_bottom")
                .default_size(240.0)
                .min_size(140.0),
        };
        let mut clicked = None;
        let mut hide = false;
        panel.resizable(true).show(ui, |ui| {
            tab_bar(ui, |ui| {
                for spec in tabs.iter().filter(|t| t.dock == dock) {
                    if tab(ui, active == spec.id, &spec.title).clicked() {
                        clicked = Some(spec.id);
                    }
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    hide = ui
                        .add(egui::Button::new(icons::ICON_CLOSE).frame(false))
                        .on_hover_text("Hide panel (reopen it from the Panels menu)")
                        .clicked();
                });
            });
            body(ui, clicked.unwrap_or(active));
        });
        if let Some(id) = clicked {
            self.state_mut(dock).selected = Some(id);
        }
        if hide {
            self.set_open(dock, false);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const A: TabId = TabId("a");
    const B: TabId = TabId("b");
    const C: TabId = TabId("c");

    fn tabs() -> Vec<TabSpec> {
        vec![
            TabSpec::new(A, "A", Dock::Left),
            TabSpec::new(B, "B", Dock::Left),
            TabSpec::new(C, "C", Dock::Bottom),
        ]
    }

    #[test]
    fn active_falls_back_to_the_first_offered_tab() {
        let mut layout = DockLayout::default();
        let tabs = tabs();
        assert_eq!(layout.active(Dock::Left, &tabs), Some(A));
        assert_eq!(layout.active(Dock::Right, &tabs), None);

        layout.focus(Dock::Left, B);
        assert_eq!(layout.active(Dock::Left, &tabs), Some(B));
        // B is no longer offered: back to the first tab, but the choice is kept for later.
        assert_eq!(layout.active(Dock::Left, &tabs[..1]), Some(A));
        assert_eq!(layout.active(Dock::Left, &tabs), Some(B));
    }

    #[test]
    fn drawing_a_fallback_tab_does_not_select_it() {
        let ctx = egui::Context::default();
        let mut layout = DockLayout::default();
        let all = tabs();
        let mut draw = |offered: &[TabSpec]| {
            let mut drawn = None;
            let mut output = ctx.run_ui(egui::RawInput::default(), |ui| {
                layout.show(ui, Dock::Left, offered, |_, id| drawn = Some(id));
            });
            output.textures_delta.clear();
            drawn
        };
        // Only B is offered at first (A arrives later, like Geometry once the scene loads)...
        assert_eq!(draw(&all[1..]), Some(B));
        // ...and once A is offered the dock shows it, as if B had never been drawn.
        assert_eq!(draw(&all), Some(A));
    }

    #[test]
    fn focus_reopens_a_closed_dock() {
        let mut layout = DockLayout::default();
        layout.set_open(Dock::Bottom, false);
        assert!(!layout.is_open(Dock::Bottom));
        layout.focus(Dock::Bottom, C);
        assert!(layout.is_open(Dock::Bottom));
    }

    #[test]
    fn labels_join_the_titles_of_a_dock() {
        let tabs = tabs();
        assert_eq!(dock_label(&tabs, Dock::Left).as_deref(), Some("A · B"));
        assert_eq!(dock_label(&tabs, Dock::Right), None);
    }

    #[test]
    fn built_in_tabs_have_fixed_docks_and_short_names() {
        assert_eq!(TabId::SETUP.short_name(), "setup");
        assert_eq!(TabId("plain").short_name(), "plain");
        for id in TabId::BUILT_IN {
            assert!(id.built_in_dock().is_some(), "{id:?}");
        }
        assert_eq!(TabId::PLOTS.built_in_dock(), Some(Dock::Bottom));
        assert_eq!(A.built_in_dock(), None);
    }
}
