//! What counting costs per allocation and free, against the system allocator alone:
//!
//! ```text
//! cargo run --release -p mem_track --example overhead
//! ```

use std::{
    alloc::{GlobalAlloc, Layout, System},
    hint::black_box,
    time::Instant,
};

use mem_track::TrackingAllocator;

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

fn main() {
    for threads in [1, 8] {
        for _ in 0..3 {
            let system = on_threads(threads, &System);
            let tracking = on_threads(threads, &TRACKING);
            println!("{threads} threads: {system:6.1} ns plain, {tracking:6.1} ns counted");
        }
    }
    println!("entering and leaving a scope: {:.1} ns", enter_scope());
}
