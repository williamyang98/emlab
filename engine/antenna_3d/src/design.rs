//! [`AntennaDesign`]: an antenna that is drawn for this crate to run and measure.

use ec_fdtd_3d::{ContinuousScene, DiscreteScene, MeshReport, Mesher};

use crate::AntennaRunSettings;

/// The label of the port that S11 is measured at. It is a lumped port with its own source, or a plane on a line.
pub const PORT_LABEL: &str = "port1";
/// The label of the lumped port with the source, if the port is a plane on a line.
pub const SOURCE_LABEL: &str = "source";
/// The label of the box that records the far field.
pub const FAR_FIELD_LABEL: &str = "huygens_box";

/// How an antenna is drawn, and what a run has to know about it. Running and measuring is the same for all of them, so
/// one that isn't in this crate only needs this too.
///
/// For a scene without a design, give it to [`AntennaSimulation::from_meshed`](crate::AntennaSimulation::from_meshed)
/// with its [`AntennaRunSettings`].
pub trait AntennaDesign {
    /// What can't be built, and why. [`Self::build`] refuses it too.
    fn validate(&self) -> Result<(), String>;

    /// The antenna in metres. A run finds what it needs by these labels:
    /// - The port that S11 is measured at: [`PORT_LABEL`]
    /// - The source, if the port is a plane on a line: [`SOURCE_LABEL`]
    /// - The far-field box: [`FAR_FIELD_LABEL`]. Its frequencies should lie around the resonance
    ///
    /// The source needs a resistance, as S11 is relative to it.
    fn build(&self) -> Result<ContinuousScene, String>;

    fn mesher(&self) -> Mesher;

    fn run_settings(&self) -> AntennaRunSettings;

    /// What the XZ and the YZ plane are for this antenna.
    fn plane_names(&self) -> [&'static str; 2] {
        ["XZ plane (φ=0°/180°)", "YZ plane (φ=90°/270°)"]
    }

    /// [`Self::build`], meshed by [`Self::mesher`].
    fn mesh(&self) -> Result<(ContinuousScene, DiscreteScene, MeshReport), String> {
        gpu_common::profile_scope!("AntennaDesign::mesh");
        let scene = self.build()?;
        let (discrete, report) = self.mesher().mesh(&scene)?;
        Ok((scene, discrete, report))
    }
}
