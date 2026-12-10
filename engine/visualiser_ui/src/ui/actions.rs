//! Requests that widgets and drivers make of the workbench shell.
//!
//! Driver UI never mutates shell state (dock visibility, the selected tab, the camera,
//! playback) directly: it pushes an [`Action`], and the shell applies every queued action once
//! per frame, just before it draws the viewport.

use super::dock::{Dock, TabId};
use crate::camera::CameraView;

/// A change to shell-owned state, requested during a frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Action {
    SetRunning(bool),
    Step(usize),
    Reset,
    /// Turns the 3D camera to a standard view.
    SnapCamera(CameraView),
    /// Opens or closes a dock.
    ShowDock(Dock, bool),
    /// Opens the dock holding this tab and selects it. Ignored if no dock offers the tab.
    FocusTab(TabId),
}

/// The actions queued during one frame, in the order they were pushed.
#[derive(Clone, Debug, Default)]
pub struct Actions(Vec<Action>);

impl Actions {
    pub fn push(&mut self, action: Action) {
        self.0.push(action);
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub fn as_slice(&self) -> &[Action] {
        &self.0
    }
}

impl IntoIterator for Actions {
    type Item = Action;
    type IntoIter = std::vec::IntoIter<Action>;

    fn into_iter(self) -> Self::IntoIter {
        self.0.into_iter()
    }
}
