//! One profiler panel shared by every page of a host, shown in place of the workspace.

use std::sync::{Arc, Mutex, MutexGuard};

use egui::Ui;

use super::ProfilerPanel;

#[derive(Default)]
struct State {
    /// Created the first time the profiler is shown; profiling is on from then on (until the
    /// panel's Record toggle turns it off).
    panel: Option<ProfilerPanel>,
    showing: bool,
}

/// The host's profiler: which of the workspace and the profiler is showing, and the panel.
///
/// The profiler is process-wide, so a host with several pages gives each page's
/// [`crate::app::VisualiserUi`] a clone of one handle: every page then shows the same panel,
/// and the Workbench / Profiler choice carries over between pages.
#[derive(Clone, Default)]
pub struct SharedProfiler(Arc<Mutex<State>>);

impl SharedProfiler {
    fn state(&self) -> MutexGuard<'_, State> {
        self.0.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Whether the profiler is showing instead of the workspace.
    pub fn showing(&self) -> bool {
        self.state().showing
    }

    /// Shows the profiler (starting it the first time) or the workspace.
    pub fn show(&self, profiler: bool) {
        let mut state = self.state();
        state.showing = profiler;
        if profiler && state.panel.is_none() {
            state.panel = Some(ProfilerPanel::new());
        }
    }

    pub fn toggle(&self) {
        let showing = self.showing();
        self.show(!showing);
    }

    /// Takes what the profiler recorded since the last call, arming the panel on the first frame
    /// so session-gated runs are captured even before the Profiler tab is opened. Call once per
    /// frame whichever view is showing.
    pub fn collect(&self) {
        let mut state = self.state();
        state.panel.get_or_insert_with(ProfilerPanel::new).collect();
    }

    /// Switches to what was recorded of a session, if it is still kept.
    pub fn show_session(&self, session: u64) {
        if let Some(panel) = &mut self.state().panel {
            panel.show_session(session);
        }
    }

    /// The part of the time from its first to its last work that the GPU was busy in a session, from 0 to 1. `None`
    /// if the GPU can't tell, the session is no longer kept, or nothing has come back from the GPU yet, which takes a
    /// few frames.
    pub fn gpu_busy(&self, session: u64) -> Option<f64> {
        let state = self.state();
        let capture = state.panel.as_ref()?.captures().get(session)?;
        let end_ns = capture.end_ns.map_or(f64::INFINITY, |end| end as f64);
        let use_of_all = capture.history.utilisation((capture.start_ns as f64, end_ns), false);
        // The one that did the most, as a program can have several
        let used = use_of_all.devices.iter().filter(|device| device.busy_ns > 0.0);
        used.max_by(|a, b| a.busy_ns.total_cmp(&b.busy_ns)).map(|device| device.busy_fraction())
    }

    /// Draws the panel, starting it if needed.
    pub fn ui(&self, ui: &mut Ui) {
        let mut state = self.state();
        state.panel.get_or_insert_with(ProfilerPanel::new).ui(ui);
    }
}
