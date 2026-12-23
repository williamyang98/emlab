//! [`Background`]: work that would hold up a user interface, on a thread of its own.
//!
//! @design(trace_impedance)

use std::sync::mpsc::{Receiver, TryRecvError, channel};

/// Work on a thread of its own. The browser has none, so there it is done at once. Dropping it ignores its result.
pub(crate) struct Background<T>(Receiver<T>);

impl<T: Send + 'static> Background<T> {
    /// `on_done` is called when [`Self::poll`] has the result.
    pub fn start(work: impl FnOnce() -> T + Send + 'static, on_done: impl FnOnce() + Send + 'static) -> Self {
        let (sender, receiver) = channel();
        let run = move || {
            // Nobody waits for it any more if it was dropped
            let _ = sender.send(work());
            on_done();
        };
        #[cfg(not(target_arch = "wasm32"))]
        std::thread::spawn(run);
        #[cfg(target_arch = "wasm32")]
        run();
        Self(receiver)
    }

    /// The result once it is there, and never again after that.
    pub fn poll(&mut self) -> Option<T> {
        match self.0.try_recv() {
            Ok(result) => Some(result),
            Err(TryRecvError::Empty) => None,
            Err(TryRecvError::Disconnected) => panic!("the background work panicked, or its result was taken before"),
        }
    }
}
