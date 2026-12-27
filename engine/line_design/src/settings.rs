//! How each solver is to solve a line. They don't change the line itself.

/// Cells and margins of the 2D solver.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings2d {
    /// Cell size around traces and gaps (metres).
    pub resolution_m: f64,
    /// Largest cell, far from the traces (metres).
    pub max_cell_m: f64,
    /// How much larger a cell can be than the one beside it (`>= 1.0`).
    pub max_ratio: f64,
    /// Open air below the board (metres).
    pub air_below_m: f64,
    /// Open air above the board (metres).
    pub air_above_m: f64,
    /// Board and air beside the outermost conductor (metres).
    pub side_margin_m: f64,
}

impl Default for Settings2d {
    /// For a trace about 0.8 mm above its plane.
    fn default() -> Self {
        Self {
            resolution_m: 0.035e-3,
            max_cell_m: 0.4e-3,
            max_ratio: 1.25,
            air_below_m: 0.4e-3,
            air_above_m: 3.2e-3,
            side_margin_m: 3.2e-3,
        }
    }
}

impl Settings2d {
    pub fn validate(&self) -> Result<(), String> {
        if !self.resolution_m.is_finite() || self.resolution_m <= 0.0 {
            return Err("resolution_m must be > 0".to_owned());
        }
        if !self.max_cell_m.is_finite() || self.max_cell_m < self.resolution_m {
            return Err("max_cell_m must be >= resolution_m".to_owned());
        }
        if !self.max_ratio.is_finite() || self.max_ratio < 1.0 {
            return Err("max_ratio must be >= 1.0".to_owned());
        }
        for (name, v) in [
            ("air_below_m", self.air_below_m),
            ("air_above_m", self.air_above_m),
            ("side_margin_m", self.side_margin_m),
        ] {
            if !v.is_finite() || v < 0.0 {
                return Err(format!("{name} must be >= 0 (got {v})"));
            }
        }
        Ok(())
    }
}

/// Excitation mode for a symmetric edge-coupled pair.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CoupledExcitationMode {
    /// Drives Trace A only (`+I(t)` on A, `0` on B). Modal decomposition `(V_A ± V_B, I_A ± I_B)`
    /// extracts both even and odd modes (`Z0e`, `Z0o`, `Z_diff`, `Z_comm`, `k`) in a single run.
    #[default]
    SingleEndedModal,
    /// Drives Trace A (`+I`) and Trace B (`-I`) out of phase (pure odd / differential mode).
    OddDifferential,
    /// Drives Trace A (`+I`) and Trace B (`+I`) in phase (pure even / common mode).
    EvenCommon,
}

impl CoupledExcitationMode {
    pub fn label(self) -> &'static str {
        match self {
            Self::SingleEndedModal => "Single-Ended Modal Decomposition (Even + Odd)",
            Self::OddDifferential => "Pure Odd / Differential (+I / -I)",
            Self::EvenCommon => "Pure Even / Common (+I / +I)",
        }
    }
}

/// Cells, pulse and margins of a 3D run. What is `None` goes with the board and the cells, as `transmission_line_3d`
/// works it out, also when those change.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings3d {
    /// Cell size at the traces and through the dielectrics (metres).
    pub resolution_m: f64,
    /// What drives a pair. A single trace doesn't use it.
    pub excitation: CoupledExcitationMode,
    /// Thickness of the absorbing layers on the `[x, y, z]` faces (cells).
    pub pml_cells: [usize; 3],
    /// Round trips along the line that a pair is simulated for after the pulse.
    pub max_reflections: f64,
    /// Highest frequency of the pulse (Hz).
    pub f_max_hz: Option<f64>,
    pub air_below_m: Option<f64>,
    pub air_above_m: Option<f64>,
    /// Board beside the outermost conductor (metres).
    pub side_margin_m: Option<f64>,
    /// From the edge of the board to the source (metres).
    pub launch_x_m: Option<f64>,
    pub port1_from_launch_m: Option<f64>,
    pub port_separation_m: Option<f64>,
    pub board_past_port2_m: Option<f64>,
    /// Clearance of the current loops beside each trace (metres). Less is used in narrow gaps.
    pub loop_margin_across_m: Option<f64>,
    /// The same above each trace. Less is used close to a plane.
    pub loop_margin_above_m: Option<f64>,
}

impl Default for Settings3d {
    /// For a trace about 0.8 mm above its plane.
    fn default() -> Self {
        Self::with_cells(0.2e-3)
    }
}

impl Settings3d {
    /// With everything else as it goes with the board and these cells.
    pub fn with_cells(resolution_m: f64) -> Self {
        Self {
            resolution_m,
            excitation: CoupledExcitationMode::default(),
            pml_cells: [10, 10, 8],
            max_reflections: 2.0,
            f_max_hz: None,
            air_below_m: None,
            air_above_m: None,
            side_margin_m: None,
            launch_x_m: None,
            port1_from_launch_m: None,
            port_separation_m: None,
            board_past_port2_m: None,
            loop_margin_across_m: None,
            loop_margin_above_m: None,
        }
    }

    /// Lets every value that can go with the board and the cells do so.
    pub fn follow_board(&mut self) {
        *self = Self {
            excitation: self.excitation,
            pml_cells: self.pml_cells,
            max_reflections: self.max_reflections,
            ..Self::with_cells(self.resolution_m)
        };
    }

    pub fn validate(&self) -> Result<(), String> {
        for (name, value) in [
            ("resolution_m", Some(self.resolution_m)),
            ("f_max_hz", self.f_max_hz),
            ("port_separation_m", self.port_separation_m),
            ("side_margin_m", self.side_margin_m),
            ("launch_x_m", self.launch_x_m),
            ("port1_from_launch_m", self.port1_from_launch_m),
            ("board_past_port2_m", self.board_past_port2_m),
        ] {
            if let Some(v) = value
                && (!v.is_finite() || v <= 0.0)
            {
                return Err(format!("{name} must be finite and positive (got {v})"));
            }
        }
        Ok(())
    }
}
