//! Platform-agnostic `eframe::App` host managing registered `page_*` crates.

use std::sync::{Arc, Mutex};

use ec_fdtd_scenarios::ScenarioId;
use eframe::egui_wgpu::{WgpuConfiguration, WgpuSetup, WgpuSetupCreateNew};
use page_phased_array_2d::PhasedArray2dPage;
use page_tests::TestsPage;
use visualiser_ui::ui::{self, MaterialIcon, icon_text, icons};

/// Registered top-level pages hosted by [`WorkbenchApp`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PageId {
    Tests,
    PhasedArray2d,
}

impl PageId {
    pub const ALL: &'static [PageId] = &[PageId::Tests, PageId::PhasedArray2d];

    pub fn from_slug(slug: &str) -> Option<Self> {
        match slug {
            "tests" => Some(Self::Tests),
            "phased-array-2d" => Some(Self::PhasedArray2d),
            _ => None,
        }
    }

    pub fn slug(self) -> &'static str {
        match self {
            Self::Tests => "tests",
            Self::PhasedArray2d => "phased-array-2d",
        }
    }

    pub fn title(self) -> &'static str {
        match self {
            Self::Tests => "Tests",
            Self::PhasedArray2d => "Phased Array 2D",
        }
    }

    pub fn icon(self) -> MaterialIcon {
        match self {
            Self::Tests => icons::ICON_SCIENCE,
            Self::PhasedArray2d => icons::ICON_SETTINGS_INPUT_ANTENNA,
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
        create_new.instance_descriptor.backends =
            wgpu::Backends::from_env().unwrap_or(wgpu::Backends::PRIMARY);
    }
    create_new.power_preference =
        wgpu::PowerPreference::from_env().unwrap_or(wgpu::PowerPreference::HighPerformance);
    create_new.device_descriptor = Arc::new(|adapter| wgpu::DeviceDescriptor {
        label: Some("ec_fdtd_workbench_app_device"),
        required_limits: wgpu::Limits::default().using_resolution(adapter.limits()),
        ..Default::default()
    });

    WgpuConfiguration {
        wgpu_setup: WgpuSetup::CreateNew(create_new),
        ..Default::default()
    }
}

/// Standalone multi-page `eframe::App` hosting `page_tests`, `page_phased_array_2d`, and future `page_*` crates.
pub struct WorkbenchApp {
    active_page: PageId,
    route_handle: RouteHandle,
    show_native_tabs: bool,
    tests_page: Option<Result<TestsPage, String>>,
    phased_array_2d_page: Option<Result<PhasedArray2dPage, String>>,
}

impl WorkbenchApp {
    pub fn new(initial_page: PageId, route_handle: RouteHandle, show_native_tabs: bool) -> Self {
        Self {
            active_page: initial_page,
            route_handle,
            show_native_tabs,
            tests_page: None,
            phased_array_2d_page: None,
        }
    }

    fn ensure_tests_page(&mut self, render_state: Option<&eframe::egui_wgpu::RenderState>) {
        if self.tests_page.is_some() {
            return;
        }
        let result = match render_state {
            Some(rs) => TestsPage::new(rs, ScenarioId::Microstrip50OhmFr4),
            None => Err("eframe was not initialized with a WebGPU/wgpu render state".to_owned()),
        };
        self.tests_page = Some(result);
    }

    fn ensure_phased_array_2d_page(
        &mut self,
        render_state: Option<&eframe::egui_wgpu::RenderState>,
    ) {
        if self.phased_array_2d_page.is_some() {
            return;
        }
        let result = match render_state {
            Some(rs) => PhasedArray2dPage::new(rs),
            None => Err("eframe was not initialized with a WebGPU/wgpu render state".to_owned()),
        };
        self.phased_array_2d_page = Some(result);
    }
}

impl eframe::App for WorkbenchApp {
    fn ui(&mut self, ui: &mut egui::Ui, frame: &mut eframe::Frame) {
        if let Some(next_page) = self.route_handle.take_pending() {
            self.active_page = next_page;
        }

        if self.show_native_tabs {
            // No vertical margin, so the selected tab's underline sits on the panel's edge.
            let frame =
                egui::Frame::side_top_panel(ui.style()).inner_margin(egui::Margin::symmetric(8, 0));
            egui::Panel::top("workbench_native_tabs")
                .frame(frame)
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 2.0;
                        ui.strong("Impedance Lab");
                        ui.add_space(12.0);
                        for &page in PageId::ALL {
                            let selected = self.active_page == page;
                            if ui::tab(ui, selected, icon_text(page.icon(), page.title())).clicked()
                            {
                                self.active_page = page;
                            }
                        }
                        // On the web the Vue header owns the theme choice and posts it in.
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            visualiser_ui::ui::theme_picker(ui);
                        });
                    });
                });
        }

        let render_state = frame.wgpu_render_state();
        match self.active_page {
            PageId::Tests => {
                self.ensure_tests_page(render_state);
                match self.tests_page.as_mut() {
                    Some(Ok(page)) => page.ui(ui, render_state),
                    Some(Err(err)) => {
                        let msg = err.clone();
                        egui::CentralPanel::default().show(ui, |ui| {
                            ui.heading("Failed to initialize Tests Workbench");
                            ui.label(msg);
                        });
                    }
                    None => {}
                }
            }
            PageId::PhasedArray2d => {
                self.ensure_phased_array_2d_page(render_state);
                match self.phased_array_2d_page.as_mut() {
                    Some(Ok(page)) => page.ui(ui, render_state),
                    Some(Err(err)) => {
                        let msg = err.clone();
                        egui::CentralPanel::default().show(ui, |ui| {
                            ui.heading("Failed to initialize 2D Phased Array");
                            ui.label(msg);
                        });
                    }
                    None => {}
                }
            }
        }
    }
}
