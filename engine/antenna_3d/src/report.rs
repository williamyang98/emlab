//! The far field as plots, for the app and the scenarios.

use ec_fdtd_3d::FarFieldResult;
use sim_report::{PolarPlotData, PolarPlotSeries, RadiationPattern3D};

use crate::{AntennaConfig, AntennaFarField, SPHERE_N_PHI, SPHERE_N_THETA};

impl AntennaConfig {
    /// What the XZ and the YZ plane are for this antenna.
    pub fn plane_names(&self) -> [&'static str; 2] {
        match self {
            Self::Patch(_) => ["E-Plane (XZ, φ=0°/180°)", "H-Plane (YZ, φ=90°/270°)"],
            Self::InvertedF(_) => ["Along the arm (XZ, φ=0°/180°)", "Along the board (YZ, φ=90°/270°)"],
            Self::Slot(_) => ["Along the slot, H-Plane (XZ, φ=0°/180°)", "Across the slot, E-Plane (YZ, φ=90°/270°)"],
        }
    }
}

impl AntennaFarField {
    /// The XZ and the YZ plane, called `names`.
    pub fn polar_plot(&self, names: [&str; 2]) -> PolarPlotData {
        let to_polar = |cut: &FarFieldResult| -> Vec<[f64; 2]> {
            let step = 360.0 / ((cut.directivity_dbi.len() - 1) as f64);
            cut.directivity_dbi.iter().enumerate().map(|(i, &d)| [(i as f64) * step, d]).collect()
        };
        PolarPlotData {
            title: format!("Polar Radiation Pattern @ {:.2} GHz", self.freq_hz() * 1e-9),
            unit_label: "dBi".to_owned(),
            floor_db: -30.0,
            ceil_db: None,
            series: vec![
                PolarPlotSeries::solid(names[0], to_polar(&self.xz_plane)),
                PolarPlotSeries::dashed(names[1], to_polar(&self.yz_plane)),
            ],
        }
    }

    /// The lobe of the `antenna`, drawn around `origin` in cells of the grid.
    pub fn pattern_3d(&self, antenna: &str, origin: [f32; 3]) -> RadiationPattern3D {
        let sphere = &self.sphere;
        RadiationPattern3D {
            title: format!("{antenna} 3D Lobe @ {:.2} GHz", self.freq_hz() * 1e-9),
            freq_hz: self.freq_hz(),
            n_theta: SPHERE_N_THETA,
            n_phi: SPHERE_N_PHI,
            theta_rad: sphere.theta_rad.iter().copied().step_by(SPHERE_N_PHI).collect(),
            phi_rad: sphere.phi_rad[..SPHERE_N_PHI].to_vec(),
            directivity_dbi: sphere.directivity_dbi.clone(),
            radiated_power_w: self.radiated_power(),
            origin: Some(origin),
        }
    }
}
