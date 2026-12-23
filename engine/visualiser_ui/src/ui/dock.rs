//! Workbench views and docks.
//!
//! The menu bar switches between full-window views: the page's own view (such as the tests page's
//! Scenarios, Phased Array, or Remote View), the [`ViewId::WORKBENCH`] with its 3D scene, and the
//! profiler. Each view has three resizable panels, each holding a strip of tabs; a page's view
//! also fills its centre with a strip of [`Dock::Center`] tabs, where the workbench draws its 3D
//! scene.
//!
//! The shell gathers [`TabSpec`]s from the driver and its own built-in tabs every frame, and a
//! [`DockLayout`] per view remembers which docks are open and which tab each one shows.

use super::chrome::{tab, tab_row_sides};
use super::panels::{Split, padded};
use super::theme::{AREA_PADDING, icons};

/// A panel around the viewport.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Dock {
    /// Explorer side: the test suite, the geometry inspector.
    Left,
    /// Inspector side: configuration, setup info, the focused test.
    Right,
    /// Plots and metrics.
    Bottom,
    /// The middle of a page's own view, between the panels. Always shown; the workspace keeps
    /// its middle for the 3D scene.
    Center,
}

impl Dock {
    /// The panels, which can be hidden: every dock but [`Dock::Center`].
    pub const ALL: [Dock; 3] = [Dock::Left, Dock::Right, Dock::Bottom];

    pub fn name(self) -> &'static str {
        match self {
            Dock::Left => "Left panel",
            Dock::Right => "Right panel",
            Dock::Bottom => "Bottom panel",
            Dock::Center => "Main area",
        }
    }
}

/// Stable identifier of a full-window view in the menu bar.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ViewId(pub &'static str);

impl ViewId {
    /// The 3D scene with the shell's tabs (Geometry, Layers, Setup) and any compact live controls
    /// a page pins beside it.
    pub const WORKBENCH: ViewId = ViewId("workbench:workbench");
}

/// A full-window view a page adds to the menu bar, before the workspace.
///
/// The bar shows it as one tab, or as its centre tabs if it has no side docks (see [`is_all_center`]).
#[derive(Clone, Debug)]
pub struct ViewSpec {
    pub id: ViewId,
    /// Shown after `icon`, such as "Scenarios".
    pub title: String,
    pub icon: super::theme::MaterialIcon,
    pub hover: String,
}

impl ViewSpec {
    pub fn new(id: ViewId, icon: super::theme::MaterialIcon, title: impl Into<String>) -> Self {
        Self {
            id,
            title: title.into(),
            icon,
            hover: String::new(),
        }
    }

    pub fn hover(mut self, hover: impl Into<String>) -> Self {
        self.hover = hover.into();
        self
    }
}

/// Stable identifier of a tab, unique across the shell and the driver.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TabId(pub &'static str);

impl TabId {
    /// The 3D scene's layer stack, layer controls and camera.
    pub const LAYERS: TabId = TabId("workbench:layers");
    /// Unified Search & Filter panel (Ports & Probes, Nets, Layers, Roles, Shapes).
    pub const SEARCH: TabId = TabId("workbench:search");
    /// Mesh diagnostics, cutaway, colour-by, grading rulers, mesh lines, and equivalent circuit.
    pub const MESH: TabId = TabId("workbench:mesh");
    /// Backwards-compatible alias for [`Self::SEARCH`].
    pub const SETUP: TabId = Self::SEARCH;
    /// Backwards-compatible alias for [`Self::MESH`].
    pub const GEOMETRY: TabId = Self::MESH;

    /// Every tab the shell adds itself in [`ViewId::WORKBENCH`], whichever source it shows.
    pub const BUILT_IN: [TabId; 3] = [TabId::SEARCH, TabId::MESH, TabId::LAYERS];

    /// The dock a shell tab always lives in, or `None` for a page's own tab.
    pub fn built_in_dock(self) -> Option<Dock> {
        match self {
            TabId::LAYERS => Some(Dock::Left),
            TabId::SEARCH | TabId::MESH => Some(Dock::Right),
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
    /// The view it is in: [`ViewId::WORKBENCH`] unless the page moves it to its own.
    pub view: ViewId,
    /// Whether the tab is drawn without padding, because it is divided into
    /// [`panel`](super::panel())s.
    pub has_panels: bool,
}

impl TabSpec {
    pub fn new(id: TabId, title: impl Into<String>, dock: Dock) -> Self {
        Self {
            id,
            title: title.into(),
            dock,
            view: ViewId::WORKBENCH,
            has_panels: false,
        }
    }

    /// Lets the tab fill its dock to the edges with [`panel`](super::panel())s.
    pub fn with_panels(mut self) -> Self {
        self.has_panels = true;
        self
    }

    /// Puts the tab in a page's own `view` instead of the workspace.
    pub fn in_view(mut self, view: ViewId) -> Self {
        self.view = view;
        self
    }
}

/// Whether the view with these `tabs` is all main area. The view bar then has its tabs in place of the
/// view's own, so that they need no strip below it.
pub fn is_all_center(tabs: &[TabSpec]) -> bool {
    !tabs.is_empty() && tabs.iter().all(|t| t.dock == Dock::Center)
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
    docks: [DockState; 4],
}

impl Default for DockLayout {
    fn default() -> Self {
        let state = DockState {
            open: true,
            selected: None,
        };
        Self { docks: [state; 4] }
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
        // The centre has no panel to hide.
        self.state_mut(dock).open = open || dock == Dock::Center;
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
    /// `body` for the active tab. Draws nothing when the dock is closed or empty. [`Dock::Center`]
    /// draws its tab bar and body straight into `ui`, with no panel and no hide button, and without the tab
    /// bar when the view bar has its tabs (see [`is_all_center`]). `ui` should have
    /// no padding: a body without panels gets its own.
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
        // Draws the strip and the active tab, and returns the clicked tab and whether to hide the dock
        let contents = |ui: &mut egui::Ui| {
            let (mut clicked, mut hide) = (None, false);
            let spacing = std::mem::replace(&mut ui.spacing_mut().item_spacing.y, 0.0);
            if !is_all_center(tabs) {
                tab_row_sides(
                    ui,
                    |ui| {
                        ui.add_space(f32::from(AREA_PADDING));
                        for spec in tabs.iter().filter(|t| t.dock == dock) {
                            if tab(ui, active == spec.id, &spec.title).clicked() {
                                clicked = Some(spec.id);
                            }
                        }
                    },
                    |ui| {
                        if dock != Dock::Center {
                            ui.add_space(f32::from(AREA_PADDING));
                            hide = ui
                                .add(egui::Button::new(icons::ICON_CLOSE).frame(false))
                                .on_hover_text("Hide panel (reopen it from the Panels menu)")
                                .clicked();
                        }
                    },
                );
            }
            ui.spacing_mut().item_spacing.y = spacing;
            let shown = clicked.unwrap_or(active);
            if tabs.iter().any(|t| t.id == shown && t.has_panels) {
                body(ui, shown);
            } else {
                padded(ui, |ui| body(ui, shown));
            }
            (clicked, hide)
        };
        let split = match dock {
            Dock::Left => Some(Split::left("workbench:dock_left").default_size(340.0).min_size(260.0)),
            Dock::Right => {
                Some(Split::right("workbench:dock_right").default_size(400.0).min_size(300.0))
            }
            Dock::Bottom => {
                Some(Split::bottom("workbench:dock_bottom").default_size(240.0).min_size(140.0))
            }
            Dock::Center => None,
        };
        let (clicked, hide) = match split {
            Some(split) => split.show(ui, contents).inner,
            None => contents(ui),
        };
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
    fn the_centre_cannot_be_hidden() {
        let mut layout = DockLayout::default();
        layout.set_open(Dock::Center, false);
        assert!(layout.is_open(Dock::Center));
        assert!(!Dock::ALL.contains(&Dock::Center));
    }

    #[test]
    fn tabs_are_in_the_workbench_unless_moved() {
        const V: ViewId = ViewId("v");
        assert_eq!(TabSpec::new(A, "A", Dock::Left).view, ViewId::WORKBENCH);
        assert_eq!(TabSpec::new(A, "A", Dock::Center).in_view(V).view, V);
    }

    #[test]
    fn labels_join_the_titles_of_a_dock() {
        let tabs = tabs();
        assert_eq!(dock_label(&tabs, Dock::Left).as_deref(), Some("A · B"));
        assert_eq!(dock_label(&tabs, Dock::Right), None);
    }

    #[test]
    fn only_a_view_without_side_docks_is_all_center() {
        let center = [TabSpec::new(A, "A", Dock::Center), TabSpec::new(B, "B", Dock::Center)];
        assert!(is_all_center(&center));
        assert!(!is_all_center(&[]));
        assert!(!is_all_center(&[center[0].clone(), TabSpec::new(C, "C", Dock::Left)]));
    }

    #[test]
    fn built_in_tabs_have_fixed_docks_and_short_names() {
        assert_eq!(TabId::SEARCH.short_name(), "search");
        assert_eq!(TabId::MESH.short_name(), "mesh");
        assert_eq!(TabId("plain").short_name(), "plain");
        for id in TabId::BUILT_IN {
            assert!(id.built_in_dock().is_some(), "{id:?}");
        }
        assert_eq!(TabId::LAYERS.built_in_dock(), Some(Dock::Left));
        assert_eq!(TabId::SEARCH.built_in_dock(), Some(Dock::Right));
        assert_eq!(TabId::MESH.built_in_dock(), Some(Dock::Right));
        assert_eq!(A.built_in_dock(), None);
    }
}
