//! Platform-agnostic `eframe::App` host managing registered `page_*` crates.

use std::sync::{Arc, Mutex};

use eframe::egui_wgpu::{WgpuConfiguration, WgpuSetup, WgpuSetupCreateNew};
use page_tests::TestsPage;
use page_via::ViaPage;
use pcb_import::PcbImportPage;
use phased_array_3d::PhasedArray3dPage;
use transmission_line_2d::TransmissionLine2dPage;
use transmission_line_3d::TransmissionLine3dPage;
use via_25d::Via25dPage;
use via_3d::Via3dPage;
use visualiser_ui::{
    profiler_panel::{self, SharedProfiler},
    ui::{self, MaterialIcon, StyleGallery, Toast, icon_text, icons},
};

/// Registered top-level pages hosted by [`WorkbenchApp`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PageId {
    Tests,
    PcbImport,
    PhasedArray3d,
    Via,
    Via25d,
    Via3d,
    TransmissionLine2d,
    TransmissionLine3d,
}

impl PageId {
    pub const ALL: &'static [PageId] = &[
        PageId::Tests,
        PageId::PcbImport,
        PageId::PhasedArray3d,
        PageId::Via,
        PageId::Via25d,
        PageId::Via3d,
        PageId::TransmissionLine2d,
        PageId::TransmissionLine3d,
    ];

    pub fn from_slug(slug: &str) -> Option<Self> {
        match slug {
            // The tests in 3D and 2D were pages of their own before: keep old links working.
            "tests" | "tests-3d" | "tests-2d" => Some(Self::Tests),
            "pcb-import" => Some(Self::PcbImport),
            // "phased-array-2d" was its name before: keep old links working.
            "phased-array-3d" | "phased-array-2d" => Some(Self::PhasedArray3d),
            "via" => Some(Self::Via),
            "via-25d" | "single-ended-via-side-2d" | "via-top-2d" => Some(Self::Via25d),
            "via-3d" => Some(Self::Via3d),
            "transmission-line-2d" => Some(Self::TransmissionLine2d),
            "transmission-line-3d" => Some(Self::TransmissionLine3d),
            _ => None,
        }
    }

    pub fn slug(self) -> &'static str {
        match self {
            Self::Tests => "tests",
            Self::PcbImport => "pcb-import",
            Self::PhasedArray3d => "phased-array-3d",
            Self::Via => "via",
            Self::Via25d => "via-25d",
            Self::Via3d => "via-3d",
            Self::TransmissionLine2d => "transmission-line-2d",
            Self::TransmissionLine3d => "transmission-line-3d",
        }
    }

    pub fn title(self) -> &'static str {
        match self {
            Self::Tests => "Tests",
            Self::PcbImport => "PCB Import",
            Self::PhasedArray3d => "Phased Array 3D",
            Self::Via => "Via",
            Self::Via25d => "Via 2.5D",
            Self::Via3d => "Via 3D",
            Self::TransmissionLine2d => "Transmission Line 2D",
            Self::TransmissionLine3d => "Transmission Line 3D",
        }
    }

    pub fn icon(self) -> MaterialIcon {
        match self {
            Self::Tests => icons::ICON_SCIENCE,
            Self::PcbImport => icons::ICON_LAYERS,
            Self::PhasedArray3d => icons::ICON_SETTINGS_INPUT_ANTENNA,
            Self::Via => icons::ICON_LAYERS,
            Self::Via25d => icons::ICON_LAYERS,
            Self::Via3d => icons::ICON_LAYERS,
            Self::TransmissionLine2d => icons::ICON_LINEAR_SCALE,
            Self::TransmissionLine3d => icons::ICON_LINEAR_SCALE,
        }
    }
}

/// Shared handle allowing external hosts (such as the browser Vue hash router via
/// `postMessage`) to switch the active [`PageId`] without reloading the app.
#[derive(Clone, Default)]
pub struct RouteHandle {
    pending: Arc<Mutex<Option<PageId>>>,
}

impl RouteHandle {
    pub fn set_page(&self, page: PageId) {
        if let Ok(mut guard) = self.pending.lock() {
            *guard = Some(page);
        }
    }

    fn take_pending(&self) -> Option<PageId> {
        self.pending.lock().ok().and_then(|mut guard| guard.take())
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

impl HostedPage for Via25dPage {
    fn set_profiler(&mut self, profiler: SharedProfiler) {
        self.set_profiler(profiler);
    }

    fn ui(&mut self, ui: &mut egui::Ui, render_state: Option<&eframe::egui_wgpu::RenderState>) {
        self.ui(ui, render_state);
    }
}

impl HostedPage for Via3dPage {
    fn set_profiler(&mut self, profiler: SharedProfiler) {
        self.set_profiler(profiler);
    }

    fn ui(&mut self, ui: &mut egui::Ui, render_state: Option<&eframe::egui_wgpu::RenderState>) {
        self.ui(ui, render_state);
    }
}

impl HostedPage for TransmissionLine2dPage {
    fn set_profiler(&mut self, profiler: SharedProfiler) {
        self.set_profiler(profiler);
    }

    fn ui(&mut self, ui: &mut egui::Ui, _render_state: Option<&eframe::egui_wgpu::RenderState>) {
        self.ui(ui);
    }
}

impl HostedPage for TransmissionLine3dPage {
    fn set_profiler(&mut self, profiler: SharedProfiler) {
        self.set_profiler(profiler);
    }

    fn ui(&mut self, ui: &mut egui::Ui, render_state: Option<&eframe::egui_wgpu::RenderState>) {
        self.ui(ui, render_state);
    }
}

/// Standalone multi-page `eframe::App` hosting `page_tests`, `phased_array_3d`, `via_3d`, `transmission_line_3d`, and future pages.
pub struct WorkbenchApp {
    active_page: PageId,
    route_handle: RouteHandle,
    show_native_tabs: bool,
    tests_page: Option<Result<TestsPage, String>>,
    pcb_import_page: Option<Result<PcbImportPage, String>>,
    phased_array_3d_page: Option<Result<PhasedArray3dPage, String>>,
    via_page: Option<Result<ViaPage, String>>,
    via_25d_page: Option<Result<Via25dPage, String>>,
    via_3d_page: Option<Result<Via3dPage, String>>,
    transmission_line_2d_page: Option<Result<TransmissionLine2dPage, String>>,
    transmission_line_3d_page: Option<Result<TransmissionLine3dPage, String>>,
    /// The profiler every page offers as a tab beside its workspace (also on the web, where the
    /// native tab bar is hidden). Profiling starts the first time it is shown.
    profiler: SharedProfiler,
}

impl WorkbenchApp {
    pub fn new(initial_page: PageId, route_handle: RouteHandle, show_native_tabs: bool) -> Self {
        Self {
            active_page: initial_page,
            route_handle,
            show_native_tabs,
            tests_page: None,
            pcb_import_page: None,
            phased_array_3d_page: None,
            via_page: None,
            via_25d_page: None,
            via_3d_page: None,
            transmission_line_2d_page: None,
            transmission_line_3d_page: None,
            profiler: SharedProfiler::default(),
        }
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
    fn ui(&mut self, ui: &mut egui::Ui, frame: &mut eframe::Frame) {
        if let Some(next_page) = self.route_handle.take_pending() {
            self.active_page = next_page;
        }
        let _page = scope::Scope::enter_untimed(self.active_page.slug());
        StyleGallery::window_ui(ui.ctx());
        Toast::window_ui(ui.ctx());
        self.profiler_frame(ui.ctx());
        // The tests go on while another page shows
        if let Some(Ok(page)) = &mut self.tests_page {
            page.poll(ui.ctx());
        }

        if self.show_native_tabs {
            // No vertical margin, so the selected tab's underline sits on the panel's edge.
            let frame =
                egui::Frame::side_top_panel(ui.style()).inner_margin(egui::Margin::symmetric(8, 0));
            egui::Panel::top("workbench_native_tabs")
                .frame(frame)
                .show(ui, |ui| {
                    egui::Sides::new().shrink_left().show(
                        ui,
                        |ui| {
                            ui.spacing_mut().item_spacing.x = 2.0;
                            let shortcut = ui.ctx().format_shortcut(&GALLERY_SHORTCUT);
                            ui.strong("Impedance Lab")
                                .on_hover_text(format!("Style gallery: {shortcut}"));
                            ui.add_space(12.0);
                            for &page in PageId::ALL {
                                let selected = self.active_page == page;
                                if ui::tab(ui, selected, icon_text(page.icon(), page.title()))
                                    .clicked()
                                {
                                    self.active_page = page;
                                }
                            }
                        },
                        |ui| {
                            // On the web the Vue header owns the theme choice and posts it in.
                            visualiser_ui::ui::theme_picker(ui);
                        },
                    );
                });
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
            PageId::Via25d => {
                Self::render_page_slot(
                    &mut self.via_25d_page,
                    &self.profiler,
                    render_state,
                    ui,
                    "Failed to initialize 2.5D Via Designer",
                    |rs| Ok(Via25dPage::new(rs)),
                );
                if let Some(Ok(page)) = self.via_25d_page.as_mut()
                    && let Some(via_cfg) = page.take_open_in_3d()
                {
                    if let Some(rs) = render_state {
                        let entry = self.via_3d_page.get_or_insert_with(|| {
                            Via3dPage::new(rs).map(|mut p| {
                                p.set_profiler(self.profiler.clone());
                                p
                            })
                        });
                        if let Ok(via_3d) = entry {
                            via_3d.load_config(via_cfg);
                        }
                    }
                    self.active_page = PageId::Via3d;
                }
            }
            PageId::Via3d => Self::render_page_slot(
                &mut self.via_3d_page,
                &self.profiler,
                render_state,
                ui,
                "Failed to initialize 3D Via Designer",
                Via3dPage::new,
            ),
            PageId::TransmissionLine2d => Self::render_page_slot(
                &mut self.transmission_line_2d_page,
                &self.profiler,
                render_state,
                ui,
                "Failed to initialize 2D Transmission Line Designer",
                |_rs| Ok(TransmissionLine2dPage::new()),
            ),
            PageId::TransmissionLine3d => Self::render_page_slot(
                &mut self.transmission_line_3d_page,
                &self.profiler,
                render_state,
                ui,
                "Failed to initialize 3D Transmission Line Designer",
                TransmissionLine3dPage::new,
            ),
        }
    }
}
