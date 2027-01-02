//! What the scenarios of the antennas in [`antenna_3d`] share: their run, and the plots of S11 and the far field.

use antenna_3d::{AntennaRun, SPHERE_N_PHI, SPHERE_N_THETA};
use ec_fdtd_3d::{FarFieldResult, FarFieldTicket, NtffProbeHandle, ProbeHandle, PulsedRun, Simulation, SourceHandle};

use crate::{
    family::LiveRun,
    report::{PlotData, PlotSeries, PolarPlotData, PolarPlotSeries, RadiationPattern3D},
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

/// The XZ and the YZ plane, called `names`.
pub(crate) fn polar_plots(run: &AntennaRun, names: [&str; 2]) -> Vec<PolarPlotData> {
    let Some(far_field) = run.far_field() else {
        return Vec::new();
    };
    let to_polar = |cut: &FarFieldResult| -> Vec<[f64; 2]> {
        let step = 360.0 / ((cut.directivity_dbi.len() - 1) as f64);
        cut.directivity_dbi.iter().enumerate().map(|(i, &d)| [(i as f64) * step, d]).collect()
    };
    vec![PolarPlotData {
        title: format!("Polar Radiation Pattern @ {:.2} GHz", far_field.freq_hz() * 1e-9),
        unit_label: "dBi".to_owned(),
        floor_db: -30.0,
        ceil_db: None,
        series: vec![
            PolarPlotSeries::solid(names[0], to_polar(&far_field.xz_plane)),
            PolarPlotSeries::dashed(names[1], to_polar(&far_field.yz_plane)),
        ],
    }]
}

pub(crate) fn radiation_pattern_3d(run: &AntennaRun, antenna: &str) -> Option<RadiationPattern3D> {
    let sphere = run.far_field()?.sphere;
    Some(RadiationPattern3D {
        title: format!("{antenna} 3D Lobe @ {:.2} GHz", sphere.freqs_hz[0] * 1e-9),
        freq_hz: sphere.freqs_hz[0],
        n_theta: SPHERE_N_THETA,
        n_phi: SPHERE_N_PHI,
        theta_rad: sphere.theta_rad.iter().copied().step_by(SPHERE_N_PHI).collect(),
        phi_rad: sphere.phi_rad[..SPHERE_N_PHI].to_vec(),
        directivity_dbi: sphere.directivity_dbi,
        radiated_power_w: sphere.radiated_power[0],
        origin: Some(run.far_field_box().center_cells()),
    })
}
