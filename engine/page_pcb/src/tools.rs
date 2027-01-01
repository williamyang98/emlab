//! The tools that work on the imported board, and the tabs of each. All of them show the same board, so its zoom and its
//! visible layers stay when another one is opened.
//!
//! @design(pcb_visualisation#the-board-viewer-of-pcb-import)

use electrostatic_2d_ui::sub_tab_bar;
use visualiser_ui::ui::{ViewBar, ViewTab};

use super::PcbImportPage;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Tool {
    Importer,
    Trace,
    Power,
    Sim3d,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ToolTab {
    /// The board with what the tool needs, and what comes of it.
    Viewer,
    /// All numbers and plots, without the board.
    Results,
    CrossSection,
    Mesh,
    /// The part of the board to simulate.
    Setup,
    Workbench,
}

impl Tool {
    pub(super) const ALL: [Self; 4] = [Self::Importer, Self::Trace, Self::Power, Self::Sim3d];

    fn title(self) -> &'static str {
        match self {
            Self::Importer => "Importer",
            Self::Trace => "Trace Impedance",
            Self::Power => "DC Power",
            Self::Sim3d => "3D Sim",
        }
    }

    fn help(self) -> &'static str {
        match self {
            Self::Importer => "The files of the board, its stackup and its nets",
            Self::Trace => "The impedance along a trace or a pair, from cross-sections (2D and 2.5D)",
            Self::Power => "What supplies and loads do to the board: voltage drop, current, heat",
            Self::Sim3d => "A part of the board as a scene for the 3D solver",
        }
    }

    /// Those before the profiler's. The importer has only one view, and no row of tabs.
    pub(super) fn tabs(self) -> &'static [ToolTab] {
        match self {
            Self::Importer => &[],
            Self::Trace => &[ToolTab::Viewer, ToolTab::Results, ToolTab::CrossSection],
            Self::Power => &[ToolTab::Viewer, ToolTab::Results, ToolTab::Mesh],
            Self::Sim3d => &[ToolTab::Setup, ToolTab::Workbench],
        }
    }
}

impl ToolTab {
    fn title(self) -> &'static str {
        match self {
            Self::Viewer => "Viewer",
            Self::Results => "Results",
            Self::CrossSection => "Cross-Section",
            Self::Mesh => "Mesh",
            Self::Setup => "Setup",
            Self::Workbench => "Workbench",
        }
    }
}

/// What is open, and what each tool shows when it is opened again.
pub(super) struct Navigation {
    tool: Tool,
    /// The last tab of each tool.
    tabs: [ToolTab; Tool::ALL.len()],
    /// Whether the profiler was open there instead.
    on_profiler: [bool; Tool::ALL.len()],
    /// The profiler session of the last run of each tool.
    sessions: [Option<u64>; Tool::ALL.len()],
    /// The tool whose run the profiler was last opened for.
    profiled: Option<Tool>,
}

impl Default for Navigation {
    fn default() -> Self {
        Self {
            tool: Tool::Importer,
            tabs: Tool::ALL.map(|tool| tool.tabs().first().copied().unwrap_or(ToolTab::Viewer)),
            on_profiler: [false; Tool::ALL.len()],
            sessions: [None; Tool::ALL.len()],
            profiled: None,
        }
    }
}

impl Navigation {
    pub(super) fn tool(&self) -> Tool {
        self.tool
    }

    pub(super) fn tab(&self) -> ToolTab {
        self.tabs[self.tool as usize]
    }

    pub(super) fn is_at(&self, tool: Tool, tab: ToolTab) -> bool {
        self.tool == tool && self.tab() == tab
    }

    /// For the profiler's tab of a tool.
    pub(super) fn has_run(&mut self, tool: Tool, session: u64) {
        self.sessions[tool as usize] = Some(session);
    }

    pub(super) fn last_run(&self, tool: Tool) -> Option<u64> {
        self.sessions[tool as usize]
    }
}

impl PcbImportPage {
    /// The row of the tools, and below it that of the open tool.
    pub(super) fn tools_ui(&mut self, ui: &mut egui::Ui) {
        let tool = self.nav.tool;
        let tools = Tool::ALL.map(|tool| ViewTab::new(tool, tool.title()).hover(tool.help()));
        let picked = ViewBar::new("pcb_import:view_bar", &tools)
            .pcb_palette(true)
            .profiler_below(!tool.tabs().is_empty())
            .show(ui, tool, &self.profiler, |_, _| ());
        if let Some(tool) = picked {
            self.open_tool(tool);
        }

        let tabs = self.nav.tool.tabs();
        if tabs.is_empty() {
            return;
        }
        // `None` is the profiler
        let shown = (!self.profiler.showing()).then(|| self.nav.tab());
        let titles = tabs.iter().map(|&tab| (Some(tab), tab.title())).chain([(None, "Profiler")]);
        let titles: Vec<_> = titles.collect();
        let mut opened = shown;
        let frame = egui::Frame::side_top_panel(ui.style()).inner_margin(0);
        egui::Panel::top("pcb_import:tool_tabs")
            .frame(frame)
            .show_separator_line(false)
            .show(ui, |ui| sub_tab_bar(ui, &mut opened, &titles));
        match opened {
            _ if opened == shown => {}
            Some(tab) => self.open_tab(self.nav.tool, tab),
            None => self.profiler.show(true),
        }
    }

    /// With the tab that was open there.
    fn open_tool(&mut self, tool: Tool) {
        let has_tabs = |tool: Tool| !tool.tabs().is_empty();
        let before = std::mem::replace(&mut self.nav.tool, tool);
        if before == tool && has_tabs(tool) {
            return;
        }
        self.nav.on_profiler[before as usize] = has_tabs(before) && self.profiler.showing();
        self.profiler.show(self.nav.on_profiler[tool as usize]);
        if before != tool && matches!(tool, Tool::Trace | Tool::Power) {
            // Its own trace or nets stand out there
            self.clear_highlight();
        }
    }

    pub(super) fn open_tab(&mut self, tool: Tool, tab: ToolTab) {
        self.open_tool(tool);
        self.nav.tabs[tool as usize] = tab;
        self.profiler.show(false);
    }

    /// The profiler, if it is open. It opens at the last run of the tool.
    pub(super) fn profiler_ui(&mut self, ui: &mut egui::Ui) -> bool {
        if !self.profiler.showing() {
            self.nav.profiled = None;
            return false;
        }
        let tool = self.nav.tool;
        if self.nav.profiled.replace(tool) != Some(tool)
            && let Some(session) = self.nav.last_run(tool)
        {
            self.profiler.show_session(session);
        }
        egui::CentralPanel::default().show(ui, |ui| self.profiler.ui(ui));
        true
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;

    #[test]
    fn gpu_each_tool_opens_where_it_was_left() {
        let mut page = PcbImportPage::new(&visualiser_ui::kittest::shared_render_state());
        let at = |page: &PcbImportPage| (page.nav.tool(), page.nav.tab(), page.profiler.showing());
        page.open_tab(Tool::Trace, ToolTab::CrossSection);
        page.open_tool(Tool::Power);
        assert_eq!(at(&page), (Tool::Power, ToolTab::Viewer, false));
        page.profiler.show(true);
        page.open_tool(Tool::Trace);
        assert_eq!(at(&page), (Tool::Trace, ToolTab::CrossSection, false));
        page.open_tool(Tool::Power);
        assert!(page.profiler.showing());
        // It has no tab for the profiler, so a click on its own is the way back
        page.open_tool(Tool::Importer);
        assert!(!page.profiler.showing());
        page.profiler.show(true);
        page.open_tool(Tool::Importer);
        assert!(!page.profiler.showing());
    }
}
