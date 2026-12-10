//! Requests that widgets and drivers make of the workbench shell.
//!
//! Driver UI never mutates shell state (panel visibility, the active viewer, playback) directly:
//! it pushes an [`Action`], and the shell applies every queued action once per frame, just
//! before it draws the viewport.

use crate::app::ViewerKind;

/// A panel owned by the workbench shell.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Panel {
    /// The driver's side panel (configuration, validation, setup info).
    Side,
    /// The driver's bottom panel (plots and metrics).
    Bottom,
    /// The geometry inspector beside the 3D scene.
    Inspector,
}

/// A change to shell-owned state, requested during a frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Action {
    SetRunning(bool),
    Step(usize),
    Reset,
    SetView(ViewerKind),
    ShowPanel(Panel, bool),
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
