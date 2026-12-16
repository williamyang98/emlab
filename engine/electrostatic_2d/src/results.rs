use faer::Mat;
use faer::linalg::solvers::DenseSolveCore;
use rf_math::{LineMode, LineModes};
use serde::{Deserialize, Serialize};

use crate::{
    C_0, CoordSystem2d, DiscreteScene2d, ElectrostaticError, FactorizedSolver, Solution2d,
    scene::NetId,
};

/// Pre-factorised solver bound to a [`DiscreteScene2d`].
///
/// Factorises the sparse matrix $A$ once so single excitations and full multi-conductor
/// Maxwell capacitance matrices can be extracted without re-factorisation.
pub struct SceneSolver {
    scene: DiscreteScene2d,
    factorized: FactorizedSolver,
}

impl SceneSolver {
    /// Builds and factorises the sparse LU system for `scene`.
    pub fn new(scene: DiscreteScene2d) -> Result<Self, ElectrostaticError> {
        let problem = scene.to_problem(&[])?;
        let factorized = FactorizedSolver::new(problem)?;
        Ok(Self { scene, factorized })
    }

    #[inline]
    pub fn scene(&self) -> &DiscreteScene2d {
        &self.scene
    }

    /// Solves for the voltage and electric field with the specified net excitations.
    /// Any net not listed in `net_voltages` is grounded at `0.0` V.
    pub fn solve_nets(&self, net_voltages: &[(NetId, f64)]) -> Result<Solution2d, ElectrostaticError> {
        let mut voltages = vec![0.0; self.scene.num_nets()];
        for &(net, v) in net_voltages {
            if net.index() >= voltages.len() {
                return Err(ElectrostaticError::InvalidScene(format!(
                    "unknown net #{}",
                    net.0
                )));
            }
            if !v.is_finite() {
                return Err(ElectrostaticError::InvalidForcingPotential { i: 0, j: 0, value: v });
            }
            voltages[net.index()] = v;
        }

        let grid = self.scene.grid();
        let mut forcing = vec![None; grid.num_nodes()];
        for (net_idx, nodes) in self.scene.net_nodes.iter().enumerate() {
            let v = voltages[net_idx];
            for &(i, j) in nodes {
                forcing[grid.node_index(i, j)] = Some(v);
            }
        }
        self.factorized.solve_with_forcing(&forcing)
    }

    /// Computes the $K \times K$ Maxwell capacitance matrix for all non-reference nets.
    ///
    /// - When `reference` is `Some(gnd)`, `gnd` is held at `0 V` and excluded from the matrix
    ///   (giving the standard $K \times K$ capacitance matrix referenced to ground).
    /// - When `reference` is `None`, every declared net is included.
    ///
    /// Units are $\mathrm{F/m}$ for [`CoordSystem2d::Cartesian`] and $\mathrm{F}$ for
    /// [`CoordSystem2d::Cylindrical`].
    pub fn capacitance_matrix(
        &self,
        reference: Option<NetId>,
    ) -> Result<CapacitanceMatrix, ElectrostaticError> {
        if let Some(r) = reference
            && r.index() >= self.scene.num_nets()
        {
            return Err(ElectrostaticError::InvalidScene(format!(
                "unknown reference net #{}",
                r.0
            )));
        }

        let nets: Vec<(NetId, String)> = (0..self.scene.num_nets())
            .map(|i| (NetId(i as u32), self.scene.net_names()[i].clone()))
            .filter(|(id, _)| Some(*id) != reference)
            .collect();

        let k = nets.len();
        let mut data = vec![0.0; k * k];

        for (col, &(excited_net, _)) in nets.iter().enumerate() {
            let sol = self.solve_nets(&[(excited_net, 1.0)])?;
            for (row, &(sense_net, _)) in nets.iter().enumerate() {
                let q = sol.conductor_charge(self.scene.net_nodes(sense_net).iter().copied());
                data[row * k + col] = q;
            }
        }

        Ok(CapacitanceMatrix {
            nets,
            reference,
            coord_system: self.scene.coord_system(),
            data,
        })
    }
}

/// Maxwell capacitance matrix $C_{ij}$ ($\mathrm{F/m}$ for Cartesian, $\mathrm{F}$ for Cylindrical).
///
/// Diagonal entries $C_{ii} > 0$ are total self-capacitances (with all other conductors grounded);
/// off-diagonal entries $C_{ij} \le 0$ ($i \neq j$) are negative mutual capacitances.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CapacitanceMatrix {
    pub nets: Vec<(NetId, String)>,
    pub reference: Option<NetId>,
    pub coord_system: CoordSystem2d,
    /// Row-major `n x n` matrix entries.
    pub data: Vec<f64>,
}

impl CapacitanceMatrix {
    #[inline]
    pub fn len(&self) -> usize {
        self.nets.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.nets.is_empty()
    }

    #[inline]
    pub fn get(&self, row: usize, col: usize) -> f64 {
        let n = self.len();
        self.data[row * n + col]
    }

    /// Maximum asymmetry $\max_{i,j} |C_{ij} - C_{ji}|$ (zero up to solver precision).
    pub fn max_asymmetry(&self) -> f64 {
        let n = self.len();
        let mut max_diff = 0.0_f64;
        for i in 0..n {
            for j in (i + 1)..n {
                max_diff = max_diff.max((self.get(i, j) - self.get(j, i)).abs());
            }
        }
        max_diff
    }
}

/// Quasi-TEM transmission-line parameters extracted from a Cartesian [`DiscreteScene2d`]
/// via dielectric ($C$) and vacuum ($C_0$) electrostatic solves.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TemParameters {
    /// Dielectric Maxwell capacitance matrix $C$ ($\mathrm{F/m}$).
    pub capacitance: CapacitanceMatrix,
    /// Free-space ($\varepsilon_r = 1$) Maxwell capacitance matrix $C_0$ ($\mathrm{F/m}$).
    pub capacitance_vacuum: CapacitanceMatrix,
    /// Inductance matrix $L = \mu_0 \varepsilon_0 C_0^{-1} = C_0^{-1} / c_0^2$ ($\mathrm{H/m}$),
    /// row-major `n x n`.
    pub inductance: Vec<f64>,
}

impl TemParameters {
    #[inline]
    pub fn len(&self) -> usize {
        self.capacitance.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.capacitance.is_empty()
    }

    #[inline]
    pub fn inductance(&self, row: usize, col: usize) -> f64 {
        let n = self.len();
        self.inductance[row * n + col]
    }

    /// The modes of one signal net, or of two that are mirror images of each other. Empty for any
    /// other number of nets.
    pub fn modes(&self) -> LineModes {
        let mode = |l: f64, c: f64, c_vacuum: f64| LineMode {
            z0_ohms: (l / c).sqrt(),
            eps_eff: c / c_vacuum,
        };
        match self.len() {
            1 => LineModes::single(mode(
                self.inductance(0, 0),
                self.capacitance.get(0, 0),
                self.capacitance_vacuum.get(0, 0),
            )),
            2 => {
                // `sign` is the voltage on the second net while the first is at 1 V
                let pair_mode = |sign: f64| {
                    let per_net = |m: &dyn Fn(usize, usize) -> f64| {
                        0.5 * (m(0, 0) + m(1, 1)) + sign * 0.5 * (m(0, 1) + m(1, 0))
                    };
                    mode(
                        per_net(&|r, c| self.inductance(r, c)),
                        per_net(&|r, c| self.capacitance.get(r, c)),
                        per_net(&|r, c| self.capacitance_vacuum.get(r, c)),
                    )
                };
                LineModes::pair(pair_mode(1.0), pair_mode(-1.0))
            }
            _ => LineModes::default(),
        }
    }
}

/// Extracts quasi-TEM capacitance, inductance, $\varepsilon_{\text{eff}}$, and impedance matrices
/// for a Cartesian [`DiscreteScene2d`] with ground reference `reference`.
pub fn solve_tem(
    discrete: &DiscreteScene2d,
    reference: NetId,
) -> Result<TemParameters, ElectrostaticError> {
    if discrete.coord_system() != CoordSystem2d::Cartesian {
        return Err(ElectrostaticError::InvalidScene(
            "solve_tem requires a Cartesian 2D scene".to_owned(),
        ));
    }

    let solver_diel = SceneSolver::new(discrete.clone())?;
    let capacitance = solver_diel.capacitance_matrix(Some(reference))?;

    let solver_vac = SceneSolver::new(discrete.with_vacuum_dielectric())?;
    let capacitance_vacuum = solver_vac.capacitance_matrix(Some(reference))?;

    let n = capacitance_vacuum.len();
    let mut c0_mat = Mat::<f64>::zeros(n, n);
    for r in 0..n {
        for c in 0..n {
            c0_mat[(r, c)] = capacitance_vacuum.get(r, c);
        }
    }

    // L = (1 / c_0^2) * C_0^{-1}
    let inv_c0 = c0_mat.full_piv_lu().inverse();
    let inv_c0_sq = 1.0 / (C_0 * C_0);
    let mut inductance = vec![0.0; n * n];
    for r in 0..n {
        for c in 0..n {
            inductance[r * n + c] = inv_c0[(r, c)] * inv_c0_sq;
        }
    }

    Ok(TemParameters {
        capacitance,
        capacitance_vacuum,
        inductance,
    })
}
