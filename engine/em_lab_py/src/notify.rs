//! Runs Python completion callbacks off the GPU poller thread.
//!
//! `gpu_common` calls `on_ready` callbacks on its poller thread, and freeing the last handle to a
//! `GpuContext` joins that thread. Python frees objects with the GIL held, so a poller waiting for
//! the GIL to run a callback would deadlock against the join. The poller therefore only queues the
//! callback here, and one long-lived thread takes the GIL and calls it.
// @pitfall(PIT-010): never take the GIL on the GPU poller thread.

use std::{
    sync::{
        OnceLock,
        mpsc::{Sender, channel},
    },
    thread,
};

use pyo3::prelude::*;

static QUEUE: OnceLock<Sender<Py<PyAny>>> = OnceLock::new();

fn queue() -> &'static Sender<Py<PyAny>> {
    QUEUE.get_or_init(|| {
        let (sender, receiver) = channel::<Py<PyAny>>();
        thread::Builder::new()
            .name("em_lab_notifier".to_owned())
            .spawn(move || {
                for callback in receiver {
                    // `None` once the interpreter is shutting down: nothing is left to notify.
                    Python::try_attach(|py| {
                        if let Err(err) = callback.call0(py) {
                            err.write_unraisable(py, Some(callback.bind(py)));
                        }
                        drop(callback);
                    });
                }
            })
            .expect("Failed to spawn em_lab_notifier thread");
        sender
    })
}

/// A completion callback for `on_ready` that calls `callback` from the notifier thread. Never
/// blocks, so it is safe to run on the GPU poller thread.
pub(crate) fn on_notifier_thread(callback: Py<PyAny>) -> impl FnOnce() + Send + 'static {
    let queue = queue();
    move || {
        // The receiver lives as long as the process, so this cannot fail.
        let _ = queue.send(callback);
    }
}
