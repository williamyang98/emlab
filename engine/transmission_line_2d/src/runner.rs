//! Solving a [`TransmissionLine2dConfig`], or a changed version of its scene.

use electrostatic_2d::{Meshed2d, Solve2d, TemResults2d};

use crate::TransmissionLine2dConfig;

impl TransmissionLine2dConfig {
    /// Meshes the cross-section. Then `run` or `start` the solve.
    pub fn prepare(&self) -> Result<Solve2d<TemResults2d>, String> {
        self.prepare_meshed(self.mesh()?)
    }

    /// [`Self::prepare`] for a cross-section that is already meshed, such as the one this config
    /// builds with more shapes added to it. It must have the nets of [`Self::build`].
    pub fn prepare_meshed(&self, meshed: Meshed2d) -> Result<Solve2d<TemResults2d>, String> {
        let signals: &[&str] = if self.is_coupled() { &["sig_p", "sig_n"] } else { &["sig"] };
        Solve2d::tem(meshed, "gnd", signals)
    }
}

/// Meshes and solves a line on this thread.
pub fn run_sync(config: &TransmissionLine2dConfig) -> Result<TemResults2d, String> {
    config.prepare()?.run()
}
