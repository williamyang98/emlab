//! Alone in its binary, because peaks are process-wide.

use std::hint::black_box;

use mem_track::{TrackingAllocator, peak_bytes, reset_peaks, snapshot};
use scope::{current, scope};

#[global_allocator]
static ALLOCATOR: TrackingAllocator = TrackingAllocator::new();

#[test]
fn peaks_outlive_the_memory_until_reset() {
    const SIZE: u64 = 32 << 20;
    scope!("spike");
    let scope = current();
    let scope_peak = || {
        snapshot()
            .into_iter()
            .find(|u| u.scope == scope)
            .expect("the scope has allocated")
            .peak_bytes
    };
    drop(black_box(vec![1u8; SIZE as usize]));
    assert!(scope_peak() >= SIZE);
    assert!(peak_bytes() >= SIZE);

    reset_peaks();
    assert!(scope_peak() < SIZE / 2);
    assert!(peak_bytes() < SIZE / 2);
}
