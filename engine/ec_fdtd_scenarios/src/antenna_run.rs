//! What the scenarios of the antennas in [`antenna_3d`] share: their run, and the plots of what the port measures.

use antenna_3d::AntennaRun;
use ec_fdtd_3d::{FarFieldResult, FarFieldTicket, NtffProbeHandle, ProbeHandle, PulsedRun, Simulation, SourceHandle};

use crate::{
    family::LiveRun,
    report::{PlotData, PlotSeries},
};

impl LiveRun for AntennaRun {
    fn pulse_duration_s(&self, _dt: f64) -> Option<f64> {
        Some(AntennaRun::pulse_duration_s(self))
    }

    fn suggested_z_slice(&self) -> usize {
        self.substrate_z_mid
    }

    fn recommended_steps(&self) -> usize {
        self.total_steps()
    }

    fn sources(&self) -> &[SourceHandle] {
        PulsedRun::sources(self)
    }

    fn probes(&self) -> Vec<&ProbeHandle> {
        PulsedRun::probes(self)
    }

    fn ntff_probes(&self) -> Vec<&NtffProbeHandle> {
        self.far_field_boxes()
    }

    fn enqueue_ntff_eval(&self, sim: &mut Simulation) -> Vec<FarFieldTicket> {
        self.eval_far_field(sim).unwrap_or_default()
    }

    fn on_ntff_eval_ready(&self, results: Vec<FarFieldResult>) {
        self.set_far_field(results);
    }

    fn on_reset(&self) {
        self.set_far_field(Vec::new());
    }

    fn source_sample(&self, step: usize, source_idx: usize) -> f32 {
        PulsedRun::source_sample(self, step, source_idx)
    }
}

pub(crate) fn zip(x: &[f64], y: &[f64]) -> Vec<[f64; 2]> {
    x.iter().zip(y).map(|(&x, &y)| [x, y]).collect()
}

/// |S11|, with what it is compared to.
pub(crate) fn s11_plot(freqs_ghz: &[f64], s11_db: &[f64], compared: Vec<PlotSeries>) -> PlotData {
    let mut series = vec![PlotSeries::solid("|S11| FDTD", zip(freqs_ghz, s11_db))];
    series.extend(compared);
    series.push(PlotSeries::dashed("-10 dB Match", freqs_ghz.iter().map(|&f| [f, -10.0]).collect()));
    PlotData {
        title: "Input Return Loss |S11(f)|".to_owned(),
        x_label: "Frequency (GHz)".to_owned(),
        y_label: "|S11| (dB)".to_owned(),
        series,
    }
}

/// How the voltage at the port dies down.
pub(crate) fn ring_down_plot(v_port: &[f64], dt: f64) -> PlotData {
    let points = v_port.iter().enumerate().map(|(n, &v)| [(n as f64) * dt * 1e9, v]).collect();
    PlotData {
        title: "Port 1 Voltage Ring-Down V1(t)".to_owned(),
        x_label: "Time (ns)".to_owned(),
        y_label: "Voltage (V)".to_owned(),
        series: vec![PlotSeries::solid("V1(t)", points)],
    }
}
