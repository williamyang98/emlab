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
//! The list exists on Vulkan and DirectX 12. Elsewhere, including in the browser, [`report`] is
//! `None` and [`totals`] may be zero.

use std::{
    collections::HashMap,
    panic::Location,
    sync::{Mutex, MutexGuard},
};

use scope::ScopeId;
use wgpu::util::DeviceExt as _;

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
    /// Its size in GPU memory: what was asked for, rounded up, and any padding to align it.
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
    /// What wgpu holds from the driver: the allocations and the room it keeps for later ones.
    pub reserved_bytes: u64,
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

/// Lists `device`'s live allocations, or `None` where wgpu can't. Takes around 0.1 ms for a
/// thousand allocations, so call it a few times a second rather than every frame; see [`totals`].
pub fn report(device: &wgpu::Device) -> Option<GpuMemoryReport> {
    let report = device.generate_allocator_report()?;
    let mut allocations: Vec<_> = report
        .allocations
        .iter()
        .map(|a| {
            let (label, site) = untagged(&a.name);
            GpuAllocation {
                label: label.to_owned(),
                site,
                bytes: a.size,
            }
        })
        .collect();
    allocations.sort_by_key(|a| std::cmp::Reverse(a.bytes));
    Some(GpuMemoryReport {
        allocations,
        allocated_bytes: report.total_allocated_bytes,
        reserved_bytes: report.total_reserved_bytes,
    })
}

/// Bytes in a device's live buffers and textures.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GpuMemoryTotals {
    pub buffer_bytes: u64,
    pub texture_bytes: u64,
}

/// Reads `device`'s totals from wgpu's counters. Cheap enough for every frame. Slightly less than
/// [`GpuMemoryReport::allocated_bytes`], which includes the padding between allocations.
pub fn totals(device: &wgpu::Device) -> GpuMemoryTotals {
    let counters = device.get_internal_counters().hal;
    let bytes = |counter: isize| counter.max(0) as u64;
    GpuMemoryTotals {
        buffer_bytes: bytes(counters.buffer_memory.read()),
        texture_bytes: bytes(counters.texture_memory.read()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_tag_gives_back_the_label_and_the_site() {
        scope::scope!("tagging");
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
