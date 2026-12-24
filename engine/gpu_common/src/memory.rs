//! Which GPU memory is in use, and which scope and source line allocated it.
//!
//! Create buffers and textures with [`TrackedDevice`] instead of `wgpu::Device`'s own methods. It
//! tags their labels with the current [`scope`] and the caller's location, and [`report`] reads the
//! tags back from wgpu's list of live allocations. That list is the truth about what is still
//! allocated, whoever holds it: nothing here tracks lifetimes.
//!
//! Dropping a buffer frees it once the GPU has finished with it and the device has been polled.
//! Pipelines, swapchain images and the driver's own memory are not in the list.
//!
//! wgpu has the list on Vulkan and DirectX 12. In the browser, call `install_browser_hook` before
//! creating a device, and a hook on the WebGPU API keeps it. Elsewhere [`report`] is `None` and
//! [`totals`] may be zero.
//!
//! [`MemorySnapshot`] puts this together with the CPU memory that [`mem_track`] counts.
//!
//! The browser's list differs in two ways. wgpu does not destroy what is dropped there: it stays
//! allocated, and listed, until JavaScript's garbage collector runs, so rebuilding something large
//! can hold several copies for a few seconds. And sizes are those asked for, estimated for textures.

mod snapshot;

use std::{
    collections::HashMap,
    panic::Location,
    sync::{Mutex, MutexGuard},
};

use scope::ScopeId;
use wgpu::util::DeviceExt as _;

pub use snapshot::{
    MemoryChange, MemoryKind, MemoryRow, MemorySample, MemorySnapshot, WorkerHeap,
    byte_change_label, byte_label,
};

/// Where an allocation was made.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct AllocationSite {
    /// The scope open on the thread that made it.
    pub scope: ScopeId,
    pub location: &'static Location<'static>,
}

/// Every site seen so far, numbered by position. Labels carry the number.
#[derive(Default)]
struct Sites {
    list: Vec<AllocationSite>,
    ids: HashMap<AllocationSite, usize>,
}

static SITES: Mutex<Option<Sites>> = Mutex::new(None);

fn sites() -> MutexGuard<'static, Option<Sites>> {
    SITES.lock().unwrap_or_else(|e| e.into_inner())
}

/// Between a label and the number of its site, which a `]` follows.
const TAG: &str = " [site ";

/// `label` with the tag of the current scope and the caller's location.
#[track_caller]
fn tagged(label: Option<&str>) -> String {
    let site = AllocationSite {
        scope: scope::current(),
        location: Location::caller(),
    };
    let mut sites = sites();
    let Sites { list, ids } = sites.get_or_insert_default();
    let id = *ids.entry(site).or_insert_with(|| {
        list.push(site);
        list.len() - 1
    });
    format!("{}{TAG}{id}]", label.unwrap_or("unlabelled"))
}

/// Splits what [`tagged`] made into the label and its site.
fn untagged(name: &str) -> (&str, Option<AllocationSite>) {
    let split = || {
        let (label, id) = name.strip_suffix(']')?.rsplit_once(TAG)?;
        let site = *sites().as_ref()?.list.get(id.parse::<usize>().ok()?)?;
        Some((label, Some(site)))
    };
    split().unwrap_or((name, None))
}

/// Creates buffers and textures that [`report`] can attribute to the current scope and the caller.
///
/// A function that wraps these for others should be `#[track_caller]` too, or every allocation
/// shows as made by the wrapper.
pub trait TrackedDevice {
    #[track_caller]
    fn tracked_buffer(&self, desc: &wgpu::BufferDescriptor<'_>) -> wgpu::Buffer;

    #[track_caller]
    fn tracked_buffer_init(&self, desc: &wgpu::util::BufferInitDescriptor<'_>) -> wgpu::Buffer;

    #[track_caller]
    fn tracked_texture(&self, desc: &wgpu::TextureDescriptor<'_>) -> wgpu::Texture;
}

impl TrackedDevice for wgpu::Device {
    fn tracked_buffer(&self, desc: &wgpu::BufferDescriptor<'_>) -> wgpu::Buffer {
        self.create_buffer(&wgpu::BufferDescriptor {
            label: Some(&tagged(desc.label)),
            ..desc.clone()
        })
    }

    fn tracked_buffer_init(&self, desc: &wgpu::util::BufferInitDescriptor<'_>) -> wgpu::Buffer {
        self.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(&tagged(desc.label)),
            ..desc.clone()
        })
    }

    fn tracked_texture(&self, desc: &wgpu::TextureDescriptor<'_>) -> wgpu::Texture {
        self.create_texture(&wgpu::TextureDescriptor {
            label: Some(&tagged(desc.label)),
            ..desc.clone()
        })
    }
}

/// One live buffer or texture.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GpuAllocation {
    /// The label it was created with.
    pub label: String,
    /// `None` if it was not made through [`TrackedDevice`], such as those of `egui` and of wgpu.
    pub site: Option<AllocationSite>,
    /// Its size in GPU memory: what was asked for, rounded up, and any padding to align it. In the
    /// browser, just what was asked for.
    pub bytes: u64,
}

/// The live allocations of one site, or the untracked ones with one label.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SiteUsage {
    pub site: Option<AllocationSite>,
    /// The label of the largest allocation.
    pub label: String,
    pub bytes: u64,
    pub allocations: usize,
}

/// A device's GPU memory at one moment.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GpuMemoryReport {
    /// Every live buffer and texture, largest first.
    pub allocations: Vec<GpuAllocation>,
    /// Sum of [`Self::allocations`].
    pub allocated_bytes: u64,
    /// What wgpu holds from the driver: the allocations and the room it keeps for later ones. `None`
    /// in the browser, which doesn't say.
    pub reserved_bytes: Option<u64>,
}

impl GpuMemoryReport {
    /// The allocations grouped by site, largest group first.
    pub fn by_site(&self) -> Vec<SiteUsage> {
        let mut groups: Vec<SiteUsage> = Vec::new();
        let mut index = HashMap::new();
        for a in &self.allocations {
            let untracked_label = a.site.is_none().then_some(a.label.as_str());
            let i = *index.entry((a.site, untracked_label)).or_insert_with(|| {
                groups.push(SiteUsage {
                    site: a.site,
                    label: a.label.clone(),
                    bytes: 0,
                    allocations: 0,
                });
                groups.len() - 1
            });
            groups[i].bytes += a.bytes;
            groups[i].allocations += 1;
        }
        groups.sort_by_key(|g| std::cmp::Reverse(g.bytes));
        groups
    }
}

/// Every live allocation as its label and size, and what is reserved for them if that is known.
type LiveAllocations = (Vec<(String, u64)>, Option<u64>);

#[cfg(not(target_arch = "wasm32"))]
fn live_allocations(device: &wgpu::Device) -> Option<LiveAllocations> {
    let report = device.generate_allocator_report()?;
    let allocations = report.allocations.into_iter().map(|a| (a.name, a.size));
    Some((allocations.collect(), Some(report.total_reserved_bytes)))
}

#[cfg(target_arch = "wasm32")]
fn live_allocations(device: &wgpu::Device) -> Option<LiveAllocations> {
    let live = browser::live(device.as_webgpu()?)?;
    let allocations = live.iter().filter_map(|entry| {
        let entry = js_sys::Array::from(&entry);
        Some((entry.get(0).as_string()?, entry.get(1).as_f64()? as u64))
    });
    Some((allocations.collect(), None))
}

/// Lists `device`'s live allocations, or `None` where that is not possible. Takes around 0.1 ms
/// for a thousand allocations, so call it a few times a second rather than every frame; see
/// [`totals`].
pub fn report(device: &wgpu::Device) -> Option<GpuMemoryReport> {
    let (live, reserved_bytes) = live_allocations(device)?;
    let mut allocations: Vec<_> = live
        .iter()
        .map(|(name, bytes)| {
            let (label, site) = untagged(name);
            GpuAllocation {
                label: label.to_owned(),
                site,
                bytes: *bytes,
            }
        })
        .collect();
    allocations.sort_by_key(|a| std::cmp::Reverse(a.bytes));
    Some(GpuMemoryReport {
        allocated_bytes: allocations.iter().map(|a| a.bytes).sum(),
        allocations,
        reserved_bytes,
    })
}

/// Bytes in a device's live buffers and textures.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GpuMemoryTotals {
    pub buffer_bytes: u64,
    pub texture_bytes: u64,
}

/// Reads `device`'s totals from running counts. Cheap enough for every frame. Slightly less than
/// [`GpuMemoryReport::allocated_bytes`], which includes the padding between allocations.
#[cfg(not(target_arch = "wasm32"))]
pub fn totals(device: &wgpu::Device) -> GpuMemoryTotals {
    let counters = device.get_internal_counters().hal;
    let bytes = |counter: isize| counter.max(0) as u64;
    GpuMemoryTotals {
        buffer_bytes: bytes(counters.buffer_memory.read()),
        texture_bytes: bytes(counters.texture_memory.read()),
    }
}

/// Reads `device`'s totals from running counts. Cheap enough for every frame.
#[cfg(target_arch = "wasm32")]
pub fn totals(device: &wgpu::Device) -> GpuMemoryTotals {
    let Some(device) = device.as_webgpu() else {
        return GpuMemoryTotals::default();
    };
    let totals = browser::totals(device);
    let bytes = |i| totals.get(i).as_f64().unwrap_or(0.0) as u64;
    GpuMemoryTotals {
        buffer_bytes: bytes(0),
        texture_bytes: bytes(1),
    }
}

/// Makes the browser list the buffers and textures created from now on, including those of other
/// libraries on the page. Call it once, before creating a device.
#[cfg(target_arch = "wasm32")]
pub fn install_browser_hook() {
    browser::install();
}

#[cfg(target_arch = "wasm32")]
mod browser {
    use wasm_bindgen::prelude::*;

    #[wasm_bindgen(module = "/src/memory_web.js")]
    extern "C" {
        pub fn install();
        pub fn live(device: &JsValue) -> Option<js_sys::Array>;
        pub fn totals(device: &JsValue) -> js_sys::Array;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_tag_gives_back_the_label_and_the_site() {
        let _scope = scope::Scope::enter_untimed("tagging");
        let line = line!() + 1;
        let name = tagged(Some("ntff [x]"));
        let (label, site) = untagged(&name);
        let site = site.expect("the label was tagged");
        assert_eq!(label, "ntff [x]");
        assert_eq!(site.scope, scope::current());
        assert_eq!(
            (site.location.file(), site.location.line()),
            (file!(), line)
        );
    }

    #[test]
    fn other_labels_are_left_alone() {
        for name in [
            "egui_texture",
            "",
            "a [site ]",
            "a [site 999999]",
            "a [site 0] b",
        ] {
            assert_eq!(untagged(name), (name, None));
        }
    }
}
