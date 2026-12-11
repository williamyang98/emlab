//! The CPU clock every profiler record is measured on.

/// Nanoseconds on a monotonic CPU clock shared by every thread in the process.
///
/// Native: time since the first call, from `std::time::Instant`. `wasm32`: `performance.now()`,
/// i.e. time since the page or worker started. Only differences between values mean anything.
#[cfg(not(target_arch = "wasm32"))]
pub fn now_ns() -> u64 {
    use std::{sync::OnceLock, time::Instant};

    static EPOCH: OnceLock<Instant> = OnceLock::new();
    let epoch = *EPOCH.get_or_init(Instant::now);
    u64::try_from(epoch.elapsed().as_nanos()).unwrap_or(u64::MAX)
}

/// Nanoseconds on a monotonic CPU clock shared by every thread in the process.
///
/// Native: time since the first call, from `std::time::Instant`. `wasm32`: `performance.now()`,
/// i.e. time since the page or worker started. Only differences between values mean anything.
#[cfg(target_arch = "wasm32")]
pub fn now_ns() -> u64 {
    (performance_now_ms() * 1.0e6) as u64
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen::prelude::wasm_bindgen]
extern "C" {
    // `performance` exists in both window and worker scopes.
    #[wasm_bindgen(js_namespace = performance, js_name = now)]
    fn performance_now_ms() -> f64;
}
