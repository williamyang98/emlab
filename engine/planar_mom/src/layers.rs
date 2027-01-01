//! How sheets of copper see each other through the layers between them, for a pattern that repeats every `2π / k`.
//!
//! A pattern of potential on one sheet draws a pattern of charge onto that sheet and the next ones: [`Admittance`].
//! It is that of the material per `ε0`. Solid planes are at 0 and have no unknowns.
//!
//! @design(solver/planar_mom#from-charge-to-voltage)

/// A flat layer: its thickness (metres) and relative permittivity.
pub(crate) type Slab = (f64, f64);

/// The charge on both sides of some layers per potential there: on the same side, across, and on the far side.
#[derive(Clone, Copy)]
struct TwoSides {
    near: f64,
    across: f64,
    far: f64,
}

impl TwoSides {
    fn new(k: f64, (thickness, er): Slab) -> Self {
        let (own, across) = if k == 0.0 {
            (er / thickness, er / thickness)
        } else {
            let decay = (-k * thickness).exp();
            let rest = 1.0 - decay * decay;
            (er * k * (1.0 + decay * decay) / rest, er * k * 2.0 * decay / rest)
        };
        Self { near: own, across, far: own }
    }

    /// Several layers, from the near side to the far one. There is no charge between them.
    fn through(k: f64, slabs: &[Slab]) -> Option<Self> {
        slabs.iter().map(|&slab| Self::new(k, slab)).reduce(|a, b| {
            let between = a.far + b.near;
            Self {
                near: a.near - a.across * a.across / between,
                across: a.across * b.across / between,
                far: b.far - b.across * b.across / between,
            }
        })
    }
}

/// What a sheet sees through `slabs`, from the sheet outwards, and the open air behind them.
fn open(k: f64, slabs: &[Slab]) -> f64 {
    slabs.iter().rev().fold(k, |behind, &slab| {
        let sides = TwoSides::new(k, slab);
        sides.near - sides.across * sides.across / (behind + sides.far)
    })
}

/// The layers beside the sheets that have unknowns, from the lowest sheet up.
#[derive(Clone, Debug)]
pub(crate) struct Between {
    /// Below the lowest sheet and above the highest, from the sheet outwards. With whether a solid plane is behind.
    pub outside: [(Vec<Slab>, bool); 2],
    /// Between each sheet and the next, from the lower to the upper.
    pub inside: Vec<Vec<Slab>>,
}

/// At most the traces and a hatched plane on either side.
pub(crate) const MAX_SHEETS: usize = 3;
/// The upper left is used, up to the number of sheets.
pub(crate) type Matrix = [[f64; MAX_SHEETS]; MAX_SHEETS];

impl Between {
    pub fn sheets(&self) -> usize {
        self.inside.len() + 1
    }

    pub fn has_solid_plane(&self) -> bool {
        self.outside.iter().any(|(_, is_solid)| *is_solid)
    }

    /// The same without any material.
    pub fn in_vacuum(&self) -> Self {
        let empty = |slabs: &Vec<Slab>| slabs.iter().map(|&(thickness, _)| (thickness, 1.0)).collect::<Vec<_>>();
        Self {
            outside: self.outside.each_ref().map(|(slabs, is_solid)| (empty(slabs), *is_solid)),
            inside: self.inside.iter().map(empty).collect(),
        }
    }

    /// The charge on each sheet per potential of each.
    pub fn admittance(&self, k: f64) -> Matrix {
        let mut matrix = Matrix::default();
        let last = self.sheets() - 1;
        for ((slabs, is_solid), sheet) in self.outside.iter().zip([0, last]) {
            let through = if *is_solid { TwoSides::through(k, slabs).map(|sides| sides.near) } else { None };
            matrix[sheet][sheet] += through.unwrap_or_else(|| open(k, slabs));
        }
        for (i, slabs) in self.inside.iter().enumerate() {
            let Some(sides) = TwoSides::through(k, slabs) else { continue };
            matrix[i][i] += sides.near;
            matrix[i + 1][i + 1] += sides.far;
            matrix[i][i + 1] -= sides.across;
            matrix[i + 1][i] -= sides.across;
        }
        matrix
    }

    /// What a sheet sees on one side: the charge there per potential of its own, and less per potential of what is next.
    pub fn on_side(&self, k: f64, sheet: usize, is_above: bool) -> (f64, f64) {
        let is_last = if is_above { sheet + 1 == self.sheets() } else { sheet == 0 };
        let (slabs, is_open) = if is_last {
            let (slabs, is_solid) = &self.outside[usize::from(is_above)];
            (slabs, !is_solid)
        } else {
            (&self.inside[if is_above { sheet } else { sheet - 1 }], false)
        };
        match TwoSides::through(k, slabs).filter(|_| !is_open) {
            Some(sides) => (if is_above || is_last { sides.near } else { sides.far }, sides.across),
            None => (open(k, slabs), 0.0),
        }
    }

    /// Relative permittivity right below or above a sheet.
    pub fn permittivity_beside(&self, sheet: usize, is_above: bool) -> f64 {
        let slab = match is_above {
            false if sheet == 0 => self.outside[0].0.first(),
            false => self.inside[sheet - 1].last(),
            true if sheet + 1 == self.sheets() => self.outside[1].0.first(),
            true => self.inside[sheet].first(),
        };
        slab.map_or(1.0, |slab| slab.1)
    }

    /// The mean of both sides.
    pub fn permittivity_at(&self, sheet: usize) -> f64 {
        0.5 * (self.permittivity_beside(sheet, false) + self.permittivity_beside(sheet, true))
    }
}

/// The inverse of the upper left `n` by `n` of a symmetric `matrix` that is positive definite.
pub(crate) fn inverse(mut matrix: Matrix, n: usize) -> Matrix {
    let mut inverse = Matrix::default();
    for (i, row) in inverse.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    for i in 0..n {
        let pivot = 1.0 / matrix[i][i];
        for j in 0..n {
            matrix[i][j] *= pivot;
            inverse[i][j] *= pivot;
        }
        for row in (0..n).filter(|&row| row != i) {
            let factor = matrix[row][i];
            for j in 0..n {
                matrix[row][j] -= factor * matrix[i][j];
                inverse[row][j] -= factor * inverse[i][j];
            }
        }
    }
    inverse
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layers_of_one_material_are_one_layer() {
        for k in [0.0, 3e2, 4e4, 1e8] {
            let split = TwoSides::through(k, &[(0.1e-3, 3.0), (0.3e-3, 3.0)]).unwrap();
            let whole = TwoSides::new(k, (0.4e-3, 3.0));
            for (a, b) in [(split.near, whole.near), (split.across, whole.across), (split.far, whole.far)] {
                assert!((a - b).abs() <= 1e-9 * whole.near, "k {k}: {a} and {b}");
            }
            assert!((open(k, &[(0.1e-3, 1.0), (0.2e-3, 1.0)]) - k).abs() <= 1e-9 * k, "air is air");
        }
    }

    #[test]
    fn both_sides_of_a_sheet_are_its_admittance() {
        let between = Between {
            outside: [(vec![(0.1e-3, 3.5)], false), (vec![(0.2e-3, 4.4)], true)],
            inside: vec![vec![(0.2e-3, 4.4)], vec![(0.1e-3, 3.0), (0.1e-3, 4.0)]],
        };
        let matrix = between.admittance(5e3);
        for sheet in 0..3 {
            let [below, above] = [false, true].map(|is_above| between.on_side(5e3, sheet, is_above));
            assert!((below.0 + above.0 - matrix[sheet][sheet]).abs() < 1e-9 * matrix[sheet][sheet]);
            assert!(sheet == 2 || (above.1 + matrix[sheet][sheet + 1]).abs() < 1e-9 * above.1);
        }
    }

    #[test]
    fn the_inverse_undoes_the_admittance() {
        let between = Between {
            outside: [(vec![(0.1e-3, 3.5)], false), (vec![(0.2e-3, 4.4)], true)],
            inside: vec![vec![(0.2e-3, 4.4)], vec![(0.1e-3, 3.0), (0.1e-3, 4.0)]],
        };
        let matrix = between.admittance(5e3);
        let inverse = inverse(matrix, 3);
        for (i, row) in matrix.iter().enumerate() {
            for j in 0..3 {
                let product: f64 = row.iter().zip(&inverse).map(|(a, column)| a * column[j]).sum();
                assert!((product - f64::from(u8::from(i == j))).abs() < 1e-12);
            }
        }
        assert_eq!(between.permittivity_at(1), 3.7);
        assert_eq!(between.permittivity_at(2), 4.2);
    }
}
