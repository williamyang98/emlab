//! The 3D run of the design, and the results of the runs before it. The page of the 3D Workbench.

use std::sync::Arc;

use ec_fdtd_3d::{PulsedRun as _, grid::FieldData};
use gpu_common::{GpuContext, PollMode};
use pcb_stackup::LengthUnit;
use via_3d::{ViaProbeSet, page::{bake, run_summary_ui}};
use via_design::{ViaConfig, ViaResults};
use visualiser_ui::{
    driver::{RunProgress, SimSource, SourceEvents, SourceStatus, WorkbenchPage},
    geometry_inspector::SceneGeometry,
    overlays::SceneOverlay,
    pulsed_driver::PulsedDriver,
    ui::{self, Actions, Dock, TabId, TabSpec},
};

const RUN_TAB: TabId = TabId("via:run");
/// How many designs keep their results.
const MAX_KEPT: usize = 32;

/// A run that has started and has not finished.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Going {
    /// From 0 to 1.
    pub fraction: f32,
    pub is_paused: bool,
}

pub struct FdtdDriver {
    live: PulsedDriver<ViaProbeSet>,
    /// What Start and Step run. The live run can still be of another design.
    design: ViaConfig,
    unit: LengthUnit,
    /// Results by their design, the newest last.
    finished: Vec<(ViaConfig, ViaResults)>,
}

impl FdtdDriver {
    /// Holds `design` at step 0.
    pub fn new(device: wgpu::Device, queue: wgpu::Queue, design: ViaConfig) -> Result<Self, String> {
        let ctx = GpuContext::from_device_queue(device, queue, PollMode::default_for_target());
        let baked = bake(&ctx, &design)?;
        Ok(Self { live: PulsedDriver::new(ctx, baked), design, unit: LengthUnit::Mm, finished: Vec::new() })
    }

    pub fn gpu_context(&self) -> &GpuContext {
        self.live.gpu_context()
    }

    /// The design that the next start runs. Nothing is made of it yet.
    pub fn set_design(&mut self, design: &ViaConfig, unit: LengthUnit) {
        self.unit = unit;
        if self.design != *design {
            self.design = design.clone();
        }
    }

    /// The design whose fields the workbench shows.
    pub fn live_design(&self) -> &ViaConfig {
        &self.live.run().config
    }

    /// The live run with what it has measured so far, while it is going.
    pub fn live_results(&self) -> Option<(&ViaConfig, &ViaResults)> {
        self.going().map(|_| (self.live_design(), self.live.results()))
    }

    pub fn going(&self) -> Option<Going> {
        let step = self.live.status().current_step;
        // The last samples can still be on their way after the last step
        let is_going = self.live.is_running() || (step > 0 && !self.live.results().complete);
        is_going.then(|| Going {
            fraction: (step as f32 / self.live.run().total_steps().max(1) as f32).min(1.0),
            is_paused: !self.live.is_running() && !self.live.is_finished(),
        })
    }

    /// The results of exactly `design`, also of an earlier run.
    pub fn results_of(&self, design: &ViaConfig) -> Option<&ViaResults> {
        self.finished.iter().find(|(config, _)| config == design).map(|(_, results)| results)
    }

    /// The last run that finished, and its design.
    pub fn latest(&self) -> Option<(&ViaConfig, &ViaResults)> {
        self.finished.last().map(|(config, results)| (config, results))
    }

    /// Shows the geometry and mesh of the design, unless there are fields to look at.
    pub fn show_design(&mut self) {
        if !self.live.is_running() && self.live.status().current_step == 0 {
            self.load_design();
        }
    }

    pub fn profile_runs_mut(&mut self) -> &mut bool {
        &mut self.live.profile_runs
    }

    pub fn error(&self) -> Option<&str> {
        self.live.last_error.as_deref()
    }

    /// Puts the design at step 0, unless the live run is of it. Returns whether there is one to run.
    fn load_design(&mut self) -> bool {
        if self.design == *self.live_design() {
            return true;
        }
        let baked = self.design.validate().and_then(|()| bake(self.live.gpu_context(), &self.design));
        self.live.replace(baked, false)
    }

    fn keep_results(&mut self) {
        let config = self.live_design();
        if self.finished.last().is_some_and(|(last, _)| last == config) {
            return;
        }
        let kept = (config.clone(), self.live.results().clone());
        self.finished.retain(|(config, _)| *config != kept.0);
        self.finished.push(kept);
        if self.finished.len() > MAX_KEPT {
            self.finished.remove(0);
        }
    }
}

impl SimSource for FdtdDriver {
    fn field_data(&self) -> FieldData {
        self.live.field_data()
    }

    fn status(&self) -> SourceStatus {
        self.live.status()
    }

    fn cannot_start(&self) -> Option<String> {
        self.design.validate().err()
    }

    fn run_progress(&self) -> RunProgress {
        self.live.run_progress()
    }

    fn suggested_z_slice(&self) -> usize {
        self.live.suggested_z_slice()
    }

    fn scene_overlay(&self) -> Option<&SceneOverlay> {
        self.live.scene_overlay()
    }

    fn scene_geometry(&mut self) -> Option<Arc<SceneGeometry>> {
        self.live.scene_geometry()
    }

    /// Starts the design if it was changed, and otherwise carries on.
    fn set_running(&mut self, running: bool) {
        if !running || self.load_design() {
            self.live.set_running(running);
        }
    }

    fn step(&mut self, steps: usize) {
        if self.live.is_running() || self.load_design() {
            self.live.step(steps);
        }
    }

    fn reset(&mut self) {
        self.live.reset();
    }

    fn poll(&mut self) -> SourceEvents {
        let readback = self.live.poll_readback();
        if readback.drained && self.live.results().complete {
            self.keep_results();
        }
        self.live.take_events(readback.updated || !readback.drained)
    }
}

impl WorkbenchPage for FdtdDriver {
    fn has_pcb_layers(&self) -> bool {
        true
    }

    fn tabs(&self) -> Vec<TabSpec> {
        vec![TabSpec::new(RUN_TAB, "Via Run", Dock::Right).with_panels()]
    }

    fn tab_ui(&mut self, id: TabId, ui: &mut egui::Ui, _actions: &mut Actions) {
        if id != RUN_TAB {
            return;
        }
        // The selected tab is the title of this panel
        ui::panel_stack(ui, "via:run_scroll", |ui| {
            ui::panel_body(ui, |ui| {
                let changes = self.design.changes_since(self.live_design(), self.unit);
                if !changes.is_empty() {
                    let text = format!("Fields of the design before: {}. Start runs the new one.", changes.join(", "));
                    ui.colored_label(ui::Tone::Warn.in_ui(ui), text);
                    ui.separator();
                }
                run_summary_ui(ui, self.live.run(), (self.live_design(), self.live.results()));
            });
        });
    }
}
