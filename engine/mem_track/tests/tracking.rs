use std::{
    alloc::{GlobalAlloc, Layout, alloc_zeroed, dealloc},
    hint::black_box,
};

use mem_track::{ScopeUsage, TrackingAllocator, snapshot};
use scope::{Scope, ScopeId, current, path, scope};

#[global_allocator]
static ALLOCATOR: TrackingAllocator = TrackingAllocator::new();

// Tests run at once in this process, so each looks only at scopes of its own. Close the scope first: looking opens
// another one, and what the list of scopes needs for that would count for it.
fn usage(scope: ScopeId) -> ScopeUsage {
    snapshot()
        .into_iter()
        .find(|u| u.scope == scope)
        .expect("the scope has allocated")
}

#[test]
fn memory_counts_for_the_innermost_scope() {
    scope!("outer");
    let outer = current();
    let a = black_box(vec![1u8; 1000]);
    let (inner, b) = {
        scope!("inner");
        (current(), black_box(vec![1u8; 300]))
    };
    assert_eq!(path(inner), "outer > inner");
    assert_eq!(usage(inner).live_bytes, 300);
    assert_eq!(usage(inner).live_allocations, 1);
    assert!(usage(outer).live_bytes >= 1000);

    drop(b);
    let after = usage(inner);
    assert_eq!((after.live_bytes, after.live_allocations), (0, 0));
    assert_eq!((after.total_bytes, after.total_allocations), (300, 1));
    drop(a);
}

#[test]
fn a_free_on_another_thread_credits_the_scope_that_allocated() {
    let (scope, data) = {
        scope!("sender");
        (current(), black_box(vec![1u8; 5000]))
    };
    assert_eq!(usage(scope).live_bytes, 5000);
    std::thread::spawn(move || {
        scope!("receiver");
        drop(data);
    })
    .join()
    .unwrap();
    assert_eq!(usage(scope).live_bytes, 0);
}

#[test]
fn a_reallocation_keeps_its_scope_and_contents() {
    let (scope, mut data) = {
        scope!("grows");
        (current(), Vec::<u32>::with_capacity(4))
    };
    {
        scope!("pushes");
        data.extend(0..100_000);
        data.shrink_to_fit();
    }
    assert!(data.iter().copied().eq(0..100_000));
    let grown = usage(scope);
    assert_eq!(grown.live_bytes, 400_000);
    assert_eq!((grown.live_allocations, grown.total_allocations), (1, 1));
    drop(data);
    assert_eq!(usage(scope).live_bytes, 0);
}

#[test]
fn blocks_are_aligned_and_zeroed() {
    let open = Scope::enter("aligned");
    let scope = current();
    for align in (0..=16).map(|shift| 1usize << shift) {
        let layout = Layout::from_size_align(100, align).unwrap();
        unsafe {
            let block = alloc_zeroed(layout);
            assert!(!block.is_null());
            assert_eq!(block as usize % align, 0);
            assert!(
                std::slice::from_raw_parts(block, 100)
                    .iter()
                    .all(|&b| b == 0)
            );
            block.write_bytes(0xff, 100);
            dealloc(block, layout);
        }
    }
    drop(open);
    assert_eq!(usage(scope).live_bytes, 0);
}

#[test]
fn a_size_with_no_room_for_the_header_fails_cleanly() {
    let layout = Layout::from_size_align(isize::MAX as usize - 1, 1).unwrap();
    assert!(unsafe { ALLOCATOR.alloc(layout) }.is_null());
}

#[test]
fn threads_allocating_at_once_balance() {
    const THREADS: usize = 24;
    let scopes: Vec<_> = (0..THREADS)
        .map(|_| {
            std::thread::spawn(|| {
                scope!("busy");
                let kept: Vec<Box<[u8; 64]>> = (0..10_000).map(|_| Box::new([0; 64])).collect();
                drop(black_box(kept));
                current()
            })
        })
        .collect::<Vec<_>>()
        .into_iter()
        .map(|t| t.join().unwrap())
        .collect();
    assert!(scopes.iter().all(|&s| s == scopes[0]));
    let busy = usage(scopes[0]);
    assert_eq!((busy.live_bytes, busy.live_allocations), (0, 0));
    assert_eq!(busy.total_allocations, THREADS as u64 * 10_001);
}
