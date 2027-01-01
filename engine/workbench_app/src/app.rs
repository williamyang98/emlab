//! Platform-agnostic `eframe::App` host managing registered `page_*` crates.

use std::sync::Arc;

use eframe::egui_wgpu::{WgpuConfiguration, WgpuSetup, WgpuSetupCreateNew};
use page_line::LinePage;
use page_tests::TestsPage;
use page_via::ViaPage;
use page_pcb::PcbImportPage;
use phased_array_3d::PhasedArray3dPage;
use visualiser_ui::{
    profiler_panel::{self, SharedProfiler},
    ui::{MaterialIcon, StyleGallery, Toast, icons},
};

use crate::header::{AppHeader, SiteLinks};

/// Registered top-level pages hosted by [`WorkbenchApp`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PageId {
    Tests,
    PcbImport,
    PhasedArray3d,
    Via,
    TransmissionLine,
}

impl PageId {
    pub const ALL: &'static [PageId] = &[
        PageId::Tests,
        PageId::PcbImport,
        PageId::PhasedArray3d,
        PageId::Via,
        PageId::TransmissionLine,
    ];

    pub fn from_slug(slug: &str) -> Option<Self> {
        Self::ALL.iter().copied().find(|page| page.slug() == slug)
    }

    /// The page that the part of an address after `#` names, such as `#/via`. A query may follow the name, as in
    /// `#/via?a=b`, but no page reads one yet.
    pub fn from_hash(hash: &str) -> Option<Self> {
        let path = hash.strip_prefix("#/")?;
        Self::from_slug(path.split('?').next()?)
    }

    /// The link to this page from within the workbench's website.
    pub fn href(self) -> String {
        format!("#/{}", self.slug())
    }

    pub fn slug(self) -> &'static str {
        match self {
            Self::Tests => "tests",
            Self::PcbImport => "pcb-import",
            Self::PhasedArray3d => "phased-array-3d",
            Self::Via => "via",
            Self::TransmissionLine => "transmission-line",
        }
    }

    pub fn title(self) -> &'static str {
        match self {
            Self::Tests => "Tests",
            Self::PcbImport => "PCB Import",
            Self::PhasedArray3d => "Phased Array 3D",
            Self::Via => "Via",
            Self::TransmissionLine => "Transmission Line",
        }
    }

    /// What the page is for, on its tab and for the assistant.
    pub fn about(self) -> &'static str {
        match self {
            Self::Tests => "Checks the solvers against known answers. Not the place to start with a design of your own",
            Self::PcbImport => "Opens a board from KiCad or Gerber files, and calculates the impedance of its traces and how a current heats it",
            Self::PhasedArray3d => "Simulates an array of antennas and where it radiates to",
            Self::Via => "Calculates and tunes the impedance of a via, or a pair of vias, through a stackup",
            Self::TransmissionLine => "Calculates and tunes the impedance of a trace, or a pair of traces, on a stackup",
        }
    }

    pub fn icon(self) -> MaterialIcon {
        match self {
            Self::Tests => icons::ICON_SCIENCE,
            Self::PcbImport => icons::ICON_LAYERS,
            Self::PhasedArray3d => icons::ICON_SETTINGS_INPUT_ANTENNA,
            Self::Via => icons::ICON_ADJUST,
            Self::TransmissionLine => icons::ICON_LINEAR_SCALE,
        }
    }
}

/// Builds the `egui_wgpu` configuration required by the EC-FDTD compute & 3D volume shaders
/// (compute-capable primary GPU backend on desktop, WebGPU on `wasm32`, no WebGL2 fallback).
pub fn wgpu_configuration() -> WgpuConfiguration {
    let mut create_new = WgpuSetupCreateNew::without_display_handle();
    #[cfg(target_arch = "wasm32")]
    {
        create_new.instance_descriptor.backends = wgpu::Backends::BROWSER_WEBGPU;
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let backends = wgpu::Backends::from_env().unwrap_or(wgpu::Backends::PRIMARY);
        create_new.instance_descriptor = gpu_common::instance_descriptor(backends);
    }
    create_new.power_preference =
        wgpu::PowerPreference::from_env().unwrap_or(wgpu::PowerPreference::HighPerformance);
    create_new.device_descriptor = Arc::new(|adapter| {
        let supported = adapter.limits();
        let mut required_limits = wgpu::Limits::default().using_resolution(supported.clone());
        // Unlock the adapter's real buffer / storage-binding limits so large FDTD grids
        // (e.g. coax_via 25 µm, ~141 MB packed field buffers) fit without hitting the 128 MiB default.
        required_limits.max_buffer_size = supported.max_buffer_size;
        required_limits.max_storage_buffer_binding_size =
            supported.max_storage_buffer_binding_size;
        wgpu::DeviceDescriptor {
            label: Some("ec_fdtd_workbench_app_device"),
            required_limits,
            // GPU pass timing for the profiler, where the adapter has it.
            required_features: adapter.features() & gpu_common::profiler::OPTIONAL_FEATURES,
            ..Default::default()
        }
    });

    WgpuConfiguration {
        wgpu_setup: WgpuSetup::CreateNew(create_new),
        ..Default::default()
    }
}

/// Opens and closes the style gallery: every palette colour and widget in both themes.
pub const GALLERY_SHORTCUT: egui::KeyboardShortcut = visualiser_ui::app::GALLERY_SHORTCUT;

/// Switches between the workspace and the profiler: CPU and GPU time on one timeline, a
/// flamegraph, and why the GPU sat idle.
pub const PROFILER_SHORTCUT: egui::KeyboardShortcut = profiler_panel::SHORTCUT;

/// Common interface for `page_*` crates hosted by [`WorkbenchApp`].
trait HostedPage {
    fn set_profiler(&mut self, profiler: SharedProfiler);
    fn ui(&mut self, ui: &mut egui::Ui, render_state: Option<&eframe::egui_wgpu::RenderState>);
}

impl HostedPage for TestsPage {
    fn set_profiler(&mut self, profiler: SharedProfiler) {
        self.set_profiler(profiler);
    }

    fn ui(&mut self, ui: &mut egui::Ui, render_state: Option<&eframe::egui_wgpu::RenderState>) {
        self.ui(ui, render_state);
    }
}

impl HostedPage for PcbImportPage {
    fn set_profiler(&mut self, profiler: SharedProfiler) {
        self.set_profiler(profiler);
    }

    fn ui(&mut self, ui: &mut egui::Ui, render_state: Option<&eframe::egui_wgpu::RenderState>) {
        self.ui(ui, render_state);
    }
}

impl HostedPage for PhasedArray3dPage {
    fn set_profiler(&mut self, profiler: SharedProfiler) {
        self.set_profiler(profiler);
    }

    fn ui(&mut self, ui: &mut egui::Ui, render_state: Option<&eframe::egui_wgpu::RenderState>) {
        self.ui(ui, render_state);
    }
}

impl HostedPage for ViaPage {
    fn set_profiler(&mut self, profiler: SharedProfiler) {
        self.set_profiler(profiler);
    }

    fn ui(&mut self, ui: &mut egui::Ui, render_state: Option<&eframe::egui_wgpu::RenderState>) {
        self.ui(ui, render_state);
    }
}

impl HostedPage for LinePage {
    fn set_profiler(&mut self, profiler: SharedProfiler) {
        self.set_profiler(profiler);
    }

    fn ui(&mut self, ui: &mut egui::Ui, render_state: Option<&eframe::egui_wgpu::RenderState>) {
        self.ui(ui, render_state);
    }
}

/// Standalone multi-page `eframe::App` with a slot for each [`PageId`].
pub struct WorkbenchApp {
    active_page: PageId,
    /// Only on the web, where the address decides which page shows.
    site: Option<SiteLinks>,
    tests_page: Option<Result<TestsPage, String>>,
    pcb_import_page: Option<Result<PcbImportPage, String>>,
    phased_array_3d_page: Option<Result<PhasedArray3dPage, String>>,
    via_page: Option<Result<ViaPage, String>>,
    transmission_line_page: Option<Result<LinePage, String>>,
    /// The profiler every page offers as a tab beside its workspace. Profiling starts the first time it is shown.
    profiler: SharedProfiler,
    /// The AI agents that can see the app. Only the real app has them, and not one in a test.
    #[cfg(not(target_arch = "wasm32"))]
    agents: Option<app_assistant::window::Agents>,
}

impl WorkbenchApp {
    /// `site` is the website that the app is a part of, if any. A click on a page then goes to its address, and the
    /// host has to call [`Self::show_page`] when the address changes.
    pub fn new(initial_page: PageId, site: Option<SiteLinks>) -> Self {
        Self {
            active_page: initial_page,
            site,
            tests_page: None,
            pcb_import_page: None,
            phased_array_3d_page: None,
            via_page: None,
            transmission_line_page: None,
            profiler: SharedProfiler::default(),
            #[cfg(not(target_arch = "wasm32"))]
            agents: None,
        }
    }

    /// Lets AI agents connect, as `agents` says.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn with_agents(mut self, agents: app_assistant::window::Agents) -> Self {
        self.agents = Some(agents);
        self
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn agents(&mut self) -> Option<&mut app_assistant::window::Agents> {
        self.agents.as_mut()
    }

    /// The bar at the top. Returns the page to switch to.
    fn header_ui(&mut self, ui: &mut egui::Ui) -> Option<PageId> {
        let header = AppHeader::new(self.active_page, self.site.as_ref());
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(agents) = &mut self.agents {
            agents.window_ui(ui.ctx());
            return header.show_with(ui, |ui| drop(agents.button(ui)));
        }
        header.show(ui)
    }

    pub fn show_page(&mut self, page: PageId) {
        self.active_page = page;
    }

    /// Switches to or from the profiler on [`PROFILER_SHORTCUT`], and takes what it recorded this
    /// frame whichever view is showing.
    fn profiler_frame(&mut self, ctx: &egui::Context) {
        if ctx.input_mut(|i| i.consume_shortcut(&PROFILER_SHORTCUT)) {
            self.profiler.toggle();
        }
        self.profiler.collect();
    }

    /// Renders a lazily-initialized page slot, constructing it on first visit and showing an
    /// error panel if WebGPU/driver initialization failed.
    fn render_page_slot<P: HostedPage>(
        slot: &mut Option<Result<P, String>>,
        profiler: &SharedProfiler,
        render_state: Option<&eframe::egui_wgpu::RenderState>,
        ui: &mut egui::Ui,
        error_heading: &str,
        init: impl FnOnce(&eframe::egui_wgpu::RenderState) -> Result<P, String>,
    ) {
        let entry = slot.get_or_insert_with(|| match render_state {
            Some(rs) => init(rs).map(|mut page| {
                page.set_profiler(profiler.clone());
                page
            }),
            None => Err("eframe was not initialized with a WebGPU/wgpu render state".to_owned()),
        });
        match entry {
            Ok(page) => page.ui(ui, render_state),
            Err(err) => {
                let msg = err.clone();
                egui::CentralPanel::default().show(ui, |ui| {
                    ui.heading(error_heading);
                    ui.label(msg);
                });
            }
        }
    }
}

impl eframe::App for WorkbenchApp {
    #[cfg(not(target_arch = "wasm32"))]
    fn on_exit(&mut self) {
        if let Some(agents) = &self.agents {
            agents.stop();
        }
    }

    fn ui(&mut self, ui: &mut egui::Ui, frame: &mut eframe::Frame) {
        let _page = scope::Scope::enter_untimed(self.active_page.slug());
        StyleGallery::window_ui(ui.ctx());
        Toast::window_ui(ui.ctx());
        self.profiler_frame(ui.ctx());
        // The tests go on while another page shows
        if let Some(Ok(page)) = &mut self.tests_page {
            page.poll(ui.ctx());
        }

        if let Some(page) = self.header_ui(ui) {
            self.active_page = page;
        }

        let render_state = frame.wgpu_render_state();
        match self.active_page {
            PageId::Tests => {
                let ctx = ui.ctx().clone();
                Self::render_page_slot(
                    &mut self.tests_page,
                    &self.profiler,
                    render_state,
                    ui,
                    "Failed to initialize the Tests",
                    |rs| Ok(TestsPage::new(rs, &ctx)),
                );
            }
            PageId::PcbImport => Self::render_page_slot(
                &mut self.pcb_import_page,
                &self.profiler,
                render_state,
                ui,
                "Failed to initialize PCB Import",
                |rs| Ok(PcbImportPage::new(rs)),
            ),
            PageId::PhasedArray3d => Self::render_page_slot(
                &mut self.phased_array_3d_page,
                &self.profiler,
                render_state,
                ui,
                "Failed to initialize 3D Phased Array",
                PhasedArray3dPage::new,
            ),
            PageId::Via => Self::render_page_slot(
                &mut self.via_page,
                &self.profiler,
                render_state,
                ui,
                "Failed to initialize the Via Designer",
                |rs| Ok(ViaPage::new(rs)),
            ),
            PageId::TransmissionLine => Self::render_page_slot(
                &mut self.transmission_line_page,
                &self.profiler,
                render_state,
                ui,
                "Failed to initialize the Transmission Line Designer",
                |rs| Ok(LinePage::new(rs)),
            ),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_link_to_a_page_opens_it() {
        for &page in PageId::ALL {
            assert_eq!(PageId::from_hash(&page.href()), Some(page));
        }
        assert_eq!(PageId::from_hash("#/via?layers=4"), Some(PageId::Via));
        for hash in ["", "#", "#/", "#via", "#/no-such-page"] {
            assert_eq!(PageId::from_hash(hash), None, "{hash}");
        }
    }

    /// The website's home page has a card for every page, and can't take the list from here.
    #[test]
    fn the_home_page_links_to_every_page() {
        let home = include_str!("../../../web_app/src/views/HomeView.vue");
        let linked: Vec<_> = home
            .split("\"app/#/")
            .skip(1)
            .map(|rest| rest.split('"').next().unwrap_or_default())
            .collect();
        let slugs: Vec<_> = PageId::ALL.iter().map(|page| page.slug()).collect();
        assert_eq!(linked, slugs);
    }
}
