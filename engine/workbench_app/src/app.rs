//! Platform-agnostic `eframe::App` host managing registered `page_*` crates.

use std::sync::{Arc, Mutex};

use ec_fdtd_scenarios::ScenarioId;
use eframe::egui_wgpu::{WgpuConfiguration, WgpuSetup, WgpuSetupCreateNew};
use page_demo::DemoPage;
use page_tests::TestsPage;

/// Registered top-level pages hosted by [`WorkbenchApp`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PageId {
    Tests,
    Demo,
}

impl PageId {
    pub const ALL: &'static [PageId] = &[PageId::Tests, PageId::Demo];

    pub fn from_slug(slug: &str) -> Option<Self> {
        match slug {
            "tests" => Some(Self::Tests),
            "demo" => Some(Self::Demo),
            _ => None,
        }
    }

    pub fn slug(self) -> &'static str {
        match self {
            Self::Tests => "tests",
            Self::Demo => "demo",
        }
    }

    pub fn title(self) -> &'static str {
        match self {
            Self::Tests => "Tests Workbench",
            Self::Demo => "Demo",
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

/// Standalone multi-page `eframe::App` hosting `page_tests`, `page_demo`, and future `page_*` crates.
pub struct WorkbenchApp {
    active_page: PageId,
    route_handle: RouteHandle,
    show_native_tabs: bool,
    tests_page: Option<Result<TestsPage, String>>,
    demo_page: DemoPage,
}

impl WorkbenchApp {
    pub fn new(initial_page: PageId, route_handle: RouteHandle, show_native_tabs: bool) -> Self {
        Self {
            active_page: initial_page,
            route_handle,
            show_native_tabs,
            tests_page: None,
            demo_page: DemoPage::new(),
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
}

impl eframe::App for WorkbenchApp {
    fn ui(&mut self, ui: &mut egui::Ui, frame: &mut eframe::Frame) {
        if let Some(next_page) = self.route_handle.take_pending() {
            self.active_page = next_page;
        }

        if self.show_native_tabs {
            egui::Panel::top("workbench_native_tabs").show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.strong("Impedance Lab");
                    ui.separator();
                    for &page in PageId::ALL {
                        let selected = self.active_page == page;
                        if ui.selectable_label(selected, page.title()).clicked() {
                            self.active_page = page;
                        }
                    }
                });
            });
        }

        match self.active_page {
            PageId::Tests => {
                let render_state = frame.wgpu_render_state();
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
            PageId::Demo => {
                self.demo_page.ui(ui);
            }
        }
    }
}
