//! Built-in headless 3D render benchmark cases covering `CsgGeomLayer` (analytical CSG) and
//! `YeeGridLayer` (non-uniform rectilinear Yee-grid DDA) across representative RF scenes.

use std::f32::consts::TAU;
use std::time::Instant;

use bench_common::memory::{PhaseChurn, is_overhead_scope, phase_churn};
use ec_fdtd_3d::RenderTarget;
use gpu_common::{
    GpuContext,
    memory::{MemoryKind, MemorySnapshot},
    profiler::{self, ProfileBatch, Recorder},
};
use phased_array_3d::PhasedArrayConfig;
use transmission_line_3d::TransmissionLineConfig;
use via_3d::ViaConfig;
use visualiser_ui::{
    layers::{CsgGeomLayer, YeeGridLayer},
    scene_pack::{grid_bounds_f32, pack_csg_ops},
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RenderCaseId {
    CsgMicrostrip,
    CsgCoaxVia,
    CsgVia4LayerFence,
    CsgPhasedArray4x4,
    YeeCoaxVia,
    YeeVia4LayerFence,
}

impl RenderCaseId {
    pub const ALL: &'static [Self] = &[
        Self::CsgMicrostrip,
        Self::CsgCoaxVia,
        Self::CsgVia4LayerFence,
        Self::CsgPhasedArray4x4,
        Self::YeeCoaxVia,
        Self::YeeVia4LayerFence,
    ];

    pub const fn slug(self) -> &'static str {
        match self {
            Self::CsgMicrostrip => "csg/microstrip",
            Self::CsgCoaxVia => "csg/coax_via",
            Self::CsgVia4LayerFence => "csg/via_4layer_fence",
            Self::CsgPhasedArray4x4 => "csg/phased_array_4x4",
            Self::YeeCoaxVia => "yee/coax_via",
            Self::YeeVia4LayerFence => "yee/via_4layer_fence",
        }
    }

    pub const fn namespace(self) -> &'static str {
        match self {
            Self::CsgMicrostrip
            | Self::CsgCoaxVia
            | Self::CsgVia4LayerFence
            | Self::CsgPhasedArray4x4 => "csg",
            Self::YeeCoaxVia | Self::YeeVia4LayerFence => "yee",
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::CsgMicrostrip => "CSG: 50 Ω Microstrip",
            Self::CsgCoaxVia => "CSG: 4-Layer Coax Via",
            Self::CsgVia4LayerFence => "CSG: 4-Layer Through-Hole Via + 32 Fence Vias",
            Self::CsgPhasedArray4x4 => "CSG: 4×4 Planar Phased Array",
            Self::YeeCoaxVia => "Yee DDA: 4-Layer Coax Via",
            Self::YeeVia4LayerFence => "Yee DDA: 4-Layer Through-Hole Via + Fence",
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct RenderOptions {
    pub width: u32,
    pub height: u32,
    pub warmup: usize,
    pub frames: usize,
    pub profile: bool,
}

pub struct RenderCaseRun {
    pub id: RenderCaseId,
    pub width: u32,
    pub height: u32,
    pub frames: usize,
    pub op_count: usize,
    pub cell_count: usize,
    pub setup_s: f64,
    pub total_wall_s: f64,
    pub gpu_pass_mean_ms: Option<f64>,
    pub gpu_pass_p95_ms: Option<f64>,
    pub gpu_bytes: Option<u64>,
    pub cpu_peak_bytes: u64,
    pub run_churn: PhaseChurn,
    pub profile: Option<ProfileBatch>,
    pub error: Option<String>,
}

impl RenderCaseRun {
    pub fn wall_ms_per_frame(&self) -> f64 {
        (self.total_wall_s * 1e3) / self.frames.max(1) as f64
    }

    pub fn fps(&self) -> f64 {
        self.frames as f64 / self.total_wall_s.max(1e-12)
    }
}

fn build_scene_and_mesh(
    id: RenderCaseId,
) -> Result<
    (
        ec_fdtd_3d::ContinuousScene,
        ec_fdtd_3d::DiscreteScene,
        ec_fdtd_3d::MeshReport,
    ),
    String,
> {
    match id {
        RenderCaseId::CsgMicrostrip => TransmissionLineConfig::microstrip_50ohm_fr4().mesh(),
        RenderCaseId::CsgCoaxVia | RenderCaseId::YeeCoaxVia => {
            ViaConfig::coax_4layer(100e-6).mesh()
        }
        RenderCaseId::CsgVia4LayerFence | RenderCaseId::YeeVia4LayerFence => {
            ViaConfig::through_hole_4layer(100e-6).mesh()
        }
        RenderCaseId::CsgPhasedArray4x4 => PhasedArrayConfig::broadside_4x4().mesh(),
    }
}

pub fn run_case(ctx: &GpuContext, id: RenderCaseId, opts: RenderOptions) -> RenderCaseRun {
    ctx.poll_once();
    mem_track::reset_peaks();
    let before_live = mem_track::live_bytes();

    let setup_start = Instant::now();
    let built = build_scene_and_mesh(id);
    let (scene, discrete, report) = match built {
        Ok(x) => x,
        Err(e) => {
            return RenderCaseRun {
                id,
                width: opts.width,
                height: opts.height,
                frames: opts.frames,
                op_count: 0,
                cell_count: 0,
                setup_s: setup_start.elapsed().as_secs_f64(),
                total_wall_s: 0.0,
                gpu_pass_mean_ms: None,
                gpu_pass_p95_ms: None,
                gpu_bytes: None,
                cpu_peak_bytes: 0,
                run_churn: PhaseChurn::default(),
                profile: None,
                error: Some(e),
            };
        }
    };

    let op_count = pack_csg_ops(&scene).len();
    let cell_count = discrete.size.x * discrete.size.y * discrete.size.z;
    let (bmin, bmax) = grid_bounds_f32(&report);
    let bg = [0.04, 0.05, 0.08, 1.0];

    let target = match RenderTarget::rgba8(ctx, opts.width, opts.height) {
        Ok(t) => t,
        Err(e) => {
            return RenderCaseRun {
                id,
                width: opts.width,
                height: opts.height,
                frames: opts.frames,
                op_count,
                cell_count,
                setup_s: setup_start.elapsed().as_secs_f64(),
                total_wall_s: 0.0,
                gpu_pass_mean_ms: None,
                gpu_pass_p95_ms: None,
                gpu_bytes: None,
                cpu_peak_bytes: 0,
                run_churn: PhaseChurn::default(),
                profile: None,
                error: Some(format!("RenderTarget failed: {e}")),
            };
        }
    };

    enum LayerState {
        Csg(CsgGeomLayer),
        Yee(YeeGridLayer),
    }

    let mut layer = match id {
        RenderCaseId::CsgMicrostrip
        | RenderCaseId::CsgCoaxVia
        | RenderCaseId::CsgVia4LayerFence
        | RenderCaseId::CsgPhasedArray4x4 => {
            let mut csg = CsgGeomLayer::default();
            csg.clear_color = Some(bg);
            csg.background = bg;
            csg.set_scene(&scene, bmin, bmax, true);
            LayerState::Csg(csg)
        }
        RenderCaseId::YeeCoaxVia | RenderCaseId::YeeVia4LayerFence => {
            let mut yee = YeeGridLayer::default();
            yee.clear_color = Some(bg);
            yee.background = bg;
            yee.show_gridlines = true;
            yee.set_mesh(&scene, &discrete, &report, true);
            LayerState::Yee(yee)
        }
    };
    let setup_s = setup_start.elapsed().as_secs_f64();

    let stream = ctx.stream(Some(id.slug()));
    let render_one = |layer: &mut LayerState, frame_idx: usize, total: usize| -> Result<(), String> {
        let angle = TAU * (frame_idx as f32 / total.max(1) as f32);
        match layer {
            LayerState::Csg(csg) => {
                csg.camera.yaw = angle;
                csg.render_to_target(&stream, &target)
                    .map_err(|e| format!("CSG render failed: {e}"))
            }
            LayerState::Yee(yee) => {
                yee.camera.yaw = angle;
                yee.render_to_target(&stream, &target)
                    .map_err(|e| format!("Yee render failed: {e}"))
            }
        }
    };

    // Warm-up frames (compiles pipelines, warms GPU clocks)
    for f in 0..opts.warmup {
        if let Err(e) = render_one(&mut layer, f, opts.warmup) {
            return RenderCaseRun {
                id,
                width: opts.width,
                height: opts.height,
                frames: opts.frames,
                op_count,
                cell_count,
                setup_s,
                total_wall_s: 0.0,
                gpu_pass_mean_ms: None,
                gpu_pass_p95_ms: None,
                gpu_bytes: None,
                cpu_peak_bytes: 0,
                run_churn: PhaseChurn::default(),
                profile: None,
                error: Some(e),
            };
        }
        stream.flush();
    }
    let _ = stream.sync();

    mem_track::reset_peaks();
    let before_run_cpu = mem_track::snapshot();
    let recorder = opts.profile.then(Recorder::start);
    let session = opts.profile.then(|| profiler::session(id.slug()));

    let start = Instant::now();
    for f in 0..opts.frames {
        scope::scope!("render_frame");
        if let Err(e) = render_one(&mut layer, f, opts.frames) {
            drop(session);
            let _ = recorder.map(Recorder::finish);
            return RenderCaseRun {
                id,
                width: opts.width,
                height: opts.height,
                frames: opts.frames,
                op_count,
                cell_count,
                setup_s,
                total_wall_s: start.elapsed().as_secs_f64(),
                gpu_pass_mean_ms: None,
                gpu_pass_p95_ms: None,
                gpu_bytes: None,
                cpu_peak_bytes: 0,
                run_churn: PhaseChurn::default(),
                profile: None,
                error: Some(e),
            };
        }
        stream.flush();
    }
    let _ = stream.sync();
    let total_wall_s = start.elapsed().as_secs_f64();

    drop(session);
    let end = MemorySnapshot::take();
    let after_run_cpu = mem_track::snapshot();
    let batch = recorder.map(Recorder::finish);
    let run_churn = phase_churn(&before_run_cpu, &after_run_cpu);

    let (gpu_pass_mean_ms, gpu_pass_p95_ms) = batch
        .as_ref()
        .map(|b| {
            let summary = b.summary();
            let mean: f64 = summary.gpu.iter().map(|s| s.mean_ns * 1e-6).sum();
            let p95: f64 = summary.gpu.iter().map(|s| s.p95_ns * 1e-6).sum();
            if summary.gpu.is_empty() {
                (None, None)
            } else {
                (Some(mean), Some(p95))
            }
        })
        .unwrap_or((None, None));

    let cpu_peak_bytes = end
        .rows
        .iter()
        .filter(|r| r.kind == MemoryKind::Cpu && !is_overhead_scope(&r.scope))
        .map(|r| r.peak_bytes.unwrap_or(r.bytes))
        .sum::<u64>()
        .max(end.cpu_peak_bytes.saturating_sub(before_live));

    RenderCaseRun {
        id,
        width: opts.width,
        height: opts.height,
        frames: opts.frames,
        op_count,
        cell_count,
        setup_s,
        total_wall_s,
        gpu_pass_mean_ms,
        gpu_pass_p95_ms,
        gpu_bytes: end.gpu_bytes,
        cpu_peak_bytes,
        run_churn,
        profile: batch,
        error: None,
    }
}
