//! The slope of the sides of etched copper.

/// Etched trapezoidal copper cross-section specification for 2D signal traces.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum TraceEtch {
    /// Sidewall etch angle in degrees measured from the horizontal substrate plane
    /// (`90.0` = vertical / rectangular; typical FR-4 acid etch is `65°–75°`).
    ///
    /// Physically invariant when sweeping trace width `W` or copper thickness `T`:
    /// `W_top = W_bot - 2 * T / tan(angle_deg)`.
    AngleDeg(f64),
    /// Explicit upper (top) trace width `W0` in metres (`W0 == W` = rectangular).
    TopWidthM(f64),
}

impl Default for TraceEtch {
    fn default() -> Self {
        Self::AngleDeg(90.0)
    }
}

impl TraceEtch {
    /// Resolves the upper (top) copper width in metres for a trace of bottom width `w_bottom_m`
    /// and copper thickness `thickness_m`.
    pub fn top_width_m(self, w_bottom_m: f64, thickness_m: f64) -> f64 {
        if thickness_m <= 1e-12 {
            return w_bottom_m;
        }
        match self {
            Self::AngleDeg(deg) => {
                if (deg - 90.0).abs() <= 1e-4 {
                    w_bottom_m
                } else {
                    let undercut = thickness_m / deg.to_radians().tan();
                    (w_bottom_m - 2.0 * undercut).max(0.0)
                }
            }
            Self::TopWidthM(w_top) => w_top,
        }
    }

    /// Returns the sidewall angle in degrees measured from the horizontal substrate (`90°` =
    /// rectangular).
    pub fn angle_deg(self, w_bottom_m: f64, thickness_m: f64) -> f64 {
        match self {
            Self::AngleDeg(deg) => deg,
            Self::TopWidthM(w_top) => {
                let dx = 0.5 * (w_bottom_m - w_top);
                if thickness_m <= 1e-12 || dx.abs() <= 1e-12 {
                    90.0
                } else {
                    thickness_m.atan2(dx).to_degrees()
                }
            }
        }
    }

    /// Returns the IPC etch factor `EF = T / dx = 2*T / (W_bot - W_top)`, or `None` when
    /// vertical/rectangular (`EF = ∞`).
    pub fn etch_factor(self, w_bottom_m: f64, thickness_m: f64) -> Option<f64> {
        if thickness_m <= 1e-12 {
            return None;
        }
        let dx = 0.5 * (w_bottom_m - self.top_width_m(w_bottom_m, thickness_m));
        if dx <= 1e-12 {
            None
        } else {
            Some(thickness_m / dx)
        }
    }

    /// Returns `true` when the trace cross-section is effectively rectangular.
    pub fn is_rectangular(self, w_bottom_m: f64, thickness_m: f64) -> bool {
        thickness_m <= 1e-12
            || (self.top_width_m(w_bottom_m, thickness_m) - w_bottom_m).abs() <= 1e-9
    }

    /// Converts to [`TraceEtch::AngleDeg`] while preserving the current trapezoid geometry.
    pub fn to_angle_mode(self, w_bottom_m: f64, thickness_m: f64) -> Self {
        Self::AngleDeg(self.angle_deg(w_bottom_m, thickness_m).clamp(30.0, 90.0))
    }

    /// Converts to [`TraceEtch::TopWidthM`] while preserving the current trapezoid geometry.
    pub fn to_top_width_mode(self, w_bottom_m: f64, thickness_m: f64) -> Self {
        Self::TopWidthM(
            self.top_width_m(w_bottom_m, thickness_m)
                .clamp(1e-6, w_bottom_m.max(1e-6)),
        )
    }
}
