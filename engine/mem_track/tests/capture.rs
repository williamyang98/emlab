//! One test, as it turns capturing on for the whole process.

use std::hint::black_box;

use mem_track::{
    TrackingAllocator,
    capture::{Frame, SAMPLE_BYTES, StackUsage, captured, resolve, set_capturing},
};
use scope::{ScopeId, scope};

#[global_allocator]
static ALLOCATOR: TrackingAllocator = TrackingAllocator::new();

/// What is captured in `scope`.
fn held(scope: ScopeId) -> Vec<StackUsage> {
    captured()
        .into_iter()
        .filter(|s| s.scope == scope)
        .collect()
}

/// The innermost frame of this program.
fn program_frame(usage: &StackUsage) -> Frame {
    let frames = usage.stack.iter().flat_map(|&ip| resolve(ip).to_vec());
    let found = frames.into_iter().find(Frame::is_program);
    found.expect("a test is built with debug info")
}

#[test]
fn captured_memory_names_the_line_that_holds_it() {
    let before = {
        scope!("before");
        (scope::current(), black_box(vec![1u8; 1 << 20]))
    };
    set_capturing(true);

    let (large, line, data) = {
        scope!("large");
        (scope::current(), line!(), black_box(vec![1u8; 1 << 20]))
    };
    let usage = held(large);
    assert_eq!(usage.len(), 1);
    assert_eq!(
        (usage[0].live_bytes, usage[0].live_allocations),
        (1 << 20, 1)
    );
    assert!(!usage[0].stack.is_empty());
    let frame = program_frame(&usage[0]);
    // Without debug info (default `--release`), binaries have no line tables or local symbols
    // (on Windows MSVC, only OS frames like `BaseThreadInitThunk` resolve). Debug and `profiling`
    // builds must resolve the exact source file, line and function name.
    if let Some((file, found_line)) = frame.location {
        assert!(
            file.replace('\\', "/")
                .ends_with("mem_track/tests/capture.rs"),
            "{file}"
        );
        assert_eq!(found_line, line);
        assert!(
            frame.function.contains("captured_memory_names"),
            "{}",
            frame.function
        );
    } else if cfg!(debug_assertions) {
        panic!("debug build must resolve file and line info for {frame:?}");
    }
    assert!(
        held(before.0).is_empty(),
        "nothing was captured before it was on"
    );

    // Small blocks are sampled, so their total is an estimate.
    let (small, blocks) = {
        scope!("small");
        let mut blocks = Vec::with_capacity(40_000);
        blocks.extend((0..40_000).map(|_| black_box(Box::new([0u8; 1000]))));
        (scope::current(), blocks)
    };
    let estimate: u64 = held(small).iter().map(|s| s.live_bytes).sum();
    let error = estimate as f64 / 40e6 - 1.0;
    // 610 are expected to be sampled, so five standard deviations are 20%.
    assert!(error.abs() < 0.2, "estimated {estimate} bytes");

    // A block that grows moves to the line that grew it.
    let (grown, mut vec) = {
        scope!("grown");
        (scope::current(), Vec::<u8>::with_capacity(16))
    };
    vec.reserve_exact(3 * SAMPLE_BYTES);
    let total = |scope| held(scope).iter().map(|s| s.live_bytes).sum::<u64>();
    assert_eq!(total(grown), 3 * SAMPLE_BYTES as u64);

    // Frees count after capturing has stopped, and on other threads.
    set_capturing(false);
    std::thread::spawn(move || drop((data, blocks, vec)))
        .join()
        .unwrap();
    assert!([large, small, grown].iter().all(|&s| held(s).is_empty()));
    drop(before);
}
