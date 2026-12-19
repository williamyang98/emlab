//! What counting costs per allocation and free, against the system allocator alone:
//!
//! ```text
//! cargo run --release -p mem_track --example overhead
//! ```
//!
//! "Captured" is with [`mem_track::capture`] on, which is otherwise off.

use std::{
    alloc::{GlobalAlloc, Layout, System},
    hint::black_box,
    time::Instant,
};

use mem_track::{
    TrackingAllocator,
    capture::{SAMPLE_BYTES, set_capturing},
};

static TRACKING: TrackingAllocator = TrackingAllocator::new();

const PAIRS: usize = 5_000_000;

/// Nanoseconds for each allocation and free of 16 to 527 bytes.
fn churn(allocator: &(impl GlobalAlloc + Sync)) -> f64 {
    scope::scope!("churn");
    let start = Instant::now();
    for i in 0..PAIRS {
        let layout = Layout::from_size_align(16 + i % 512, 8).expect("a valid layout");
        unsafe { allocator.dealloc(black_box(allocator.alloc(layout)), layout) };
    }
    start.elapsed().as_nanos() as f64 / PAIRS as f64
}

fn on_threads(threads: usize, allocator: &(impl GlobalAlloc + Sync)) -> f64 {
    std::thread::scope(|s| {
        let runs: Vec<_> = (0..threads).map(|_| s.spawn(|| churn(allocator))).collect();
        let total: f64 = runs.into_iter().map(|r| r.join().expect("no panic")).sum();
        total / threads as f64
    })
}

fn enter_scope() -> f64 {
    let start = Instant::now();
    for _ in 0..PAIRS {
        scope::scope!("entered");
        black_box(scope::current());
    }
    start.elapsed().as_nanos() as f64 / PAIRS as f64
}

/// Nanoseconds for each allocation and free that is always captured.
fn capture_large() -> f64 {
    const BLOCKS: usize = 20_000;
    set_capturing(true);
    let layout = Layout::from_size_align(SAMPLE_BYTES, 8).expect("a valid layout");
    let start = Instant::now();
    for _ in 0..BLOCKS {
        unsafe { TRACKING.dealloc(black_box(TRACKING.alloc(layout)), layout) };
    }
    let ns = start.elapsed().as_nanos() as f64 / BLOCKS as f64;
    set_capturing(false);
    ns
}

fn main() {
    for threads in [1, 8] {
        for _ in 0..3 {
            let system = on_threads(threads, &System);
            let tracking = on_threads(threads, &TRACKING);
            set_capturing(true);
            let captured = on_threads(threads, &TRACKING);
            set_capturing(false);
            println!(
                "{threads} threads: {system:6.1} ns plain, {tracking:6.1} ns counted, {captured:6.1} ns captured"
            );
        }
    }
    println!("walking one stack: {:.2} µs", capture_large() / 1e3);
    println!("entering and leaving a scope: {:.1} ns", enter_scope());
}
