use faer::Mat;
use faer::linalg::solvers::{DenseSolveCore, Solve};
use rf_math::{LineMode, LineModes};
use serde::{Deserialize, Serialize};

use crate::{
    C_0, CoordSystem2d, DiscreteScene2d, ElectrostaticError, FactorizedSolver, OuterBoundary, Solution2d,
    copper_loss::squares_per_m, scene::NetId, solution::node_charge_from,
};

/// The potential of every node with 1 V on one net and 0 V on the others, for each of some nets.
///
/// The field of any other voltages is a sum of them.
pub(crate) struct UnitFields {
    nets: Vec<NetId>,
    volts: Vec<Vec<f64>>,
}

impl UnitFields {
    /// The potential of every node with `net_voltages`, and 0 V on all others. Without the field of walls that have a
    /// voltage.
    fn sum(&self, net_voltages: &[(NetId, f64)], num_nodes: usize) -> Vec<f64> {
        let mut sum = vec![0.0; num_nodes];
        for (net, unit) in self.nets.iter().zip(&self.volts) {
            let volts: f64 = net_voltages.iter().filter(|(other, _)| other == net).map(|(_, volts)| volts).sum();
            sum.iter_mut().zip(unit).for_each(|(sum, unit)| *sum += volts * unit);
        }
        sum
    }
}

/// Pre-factorised solver bound to a [`DiscreteScene2d`].
///
/// Factorises the sparse matrix $A$ once so single excitations and full multi-conductor
/// Maxwell capacitance matrices can be extracted without re-factorisation.
pub struct SceneSolver {
    scene: DiscreteScene2d,
    factorized: FactorizedSolver,
}

impl SceneSolver {
    /// Builds and factorises the sparse system for `scene`.
    pub fn new(scene: DiscreteScene2d) -> Result<Self, ElectrostaticError> {
        scope::scope!("SceneSolver::new");
        let problem = scene.to_problem(&[])?;
        let factorized = FactorizedSolver::new(problem)?;
        Ok(Self { scene, factorized })
    }

    /// Builds and factorises `scene`, reusing the symbolic Cholesky factorisation from `template`
    /// (which must share the same grid, conductor mask, and outer boundary conditions).
    pub(crate) fn new_with_symbolic_from(
        scene: DiscreteScene2d,
        template: &Self,
    ) -> Result<Self, ElectrostaticError> {
        scope::scope!("SceneSolver::new_with_symbolic");
        let problem = scene.to_problem(&[])?;
        let factorized = FactorizedSolver::new_with_symbolic(problem, &template.factorized)?;
        Ok(Self { scene, factorized })
    }

    #[inline]
    pub fn scene(&self) -> &DiscreteScene2d {
        &self.scene
    }

    /// Solves for the voltage and electric field with the specified net excitations.
    /// Any net not listed in `net_voltages` is grounded at `0.0` V.
    pub fn solve_nets(&self, net_voltages: &[(NetId, f64)]) -> Result<Solution2d, ElectrostaticError> {
        let voltages = self.voltage_of_each(net_voltages)?;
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

    /// What each node loses of its charge in `field`, which [`Self::solve_nets`] gave: with loss, the charge is that of
    /// the field less `j` times this. In row-major node order, and empty if nothing has loss.
    ///
    /// It says where on a conductor the loss is. For a conductor as a whole, [`Solution2d::loss_tangent`] is enough.
    pub fn lost_charge(&self, field: &Solution2d) -> Vec<f64> {
        if !self.scene.has_loss() {
            return Vec::new();
        }
        self.factorized.charge_change(field, &self.scene.eps_loss)
    }

    /// Like [`Self::solve_nets`], as a sum of `units` where it is one. That takes no solve.
    pub(crate) fn solve_nets_from(
        &self,
        units: &UnitFields,
        net_voltages: &[(NetId, f64)],
    ) -> Result<Solution2d, ElectrostaticError> {
        let voltages = self.voltage_of_each(net_voltages)?;
        let problem = self.scene.to_problem(net_voltages)?;
        let bounds = problem.outer_boundaries();
        // A wall with a voltage adds a field of its own
        let has_live_wall = [bounds.neg_x, bounds.pos_x, bounds.neg_y, bounds.pos_y]
            .into_iter()
            .any(|edge| matches!(edge, OuterBoundary::Dirichlet(volts) if volts != 0.0));
        let is_known = |net: usize| voltages[net] == 0.0 || units.nets.iter().any(|unit| unit.index() == net);
        if has_live_wall || !(0..voltages.len()).all(is_known) {
            return self.solve_nets(net_voltages);
        }
        Ok(Solution2d::new(problem, units.sum(net_voltages, self.scene.grid().num_nodes())))
    }

    /// The voltage of every net, 0 for those that aren't listed.
    fn voltage_of_each(&self, net_voltages: &[(NetId, f64)]) -> Result<Vec<f64>, ElectrostaticError> {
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
        Ok(voltages)
    }

    /// Like [`Self::solve_nets`], but each net of `floating` takes the voltage at which it has no net
    /// charge. `reference` is one of the nets at `0.0` V.
    pub fn solve_nets_with_floating(
        &self,
        reference: NetId,
        net_voltages: &[(NetId, f64)],
        floating: &[NetId],
    ) -> Result<Solution2d, ElectrostaticError> {
        if floating.is_empty() {
            return self.solve_nets(net_voltages);
        }
        let capacitance = self.capacitance_matrix(Some(reference))?;
        let (kept, floats, response) = capacitance.floating_response(floating);
        let mut voltages = net_voltages.to_vec();
        for (row, &f) in floats.iter().enumerate() {
            let driven = kept.iter().enumerate().map(|(col, &k)| {
                let of_net = net_voltages.iter().find(|(net, _)| *net == capacitance.nets[k].0);
                response[(row, col)] * of_net.map_or(0.0, |(_, v)| *v)
            });
            voltages.push((capacitance.nets[f].0, driven.sum()));
        }
        self.solve_nets(&voltages)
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
        Ok(self.capacitance_and_fields(reference)?.0)
    }

    /// [`Self::capacitance_matrix`], and the fields that it is from.
    fn capacitance_and_fields(
        &self,
        reference: Option<NetId>,
    ) -> Result<(CapacitanceMatrix, UnitFields), ElectrostaticError> {
        scope::scope!("SceneSolver::capacitance_matrix");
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
        let mut units = UnitFields { nets: nets.iter().map(|net| net.0).collect(), volts: Vec::new() };
        if k > 0 {
            let problem = self.factorized.problem();
            let grid = problem.grid();
            let (nx, ny) = (grid.nx(), grid.ny());
            let m = grid.num_nodes();
            let node_to_free = self.factorized.node_to_free();
            let free_to_node = self.factorized.free_to_node();
            let num_free = free_to_node.len();

            // Assemble all K reduced free-DOF right-hand side columns into one (F × K) matrix
            // without cloning `Problem2d`: for column `col`, only `excited_net` has V = 1.0
            // (all other nets 0.0), so each free neighbour of `excited_net` gets +w.
            let mut rhs = Mat::<f64>::zeros(num_free, k);
            for (col, &(excited_net, _)) in nets.iter().enumerate() {
                for &(i, j) in self.scene.net_nodes(excited_net) {
                    if i < nx
                        && let Some(f_idx) = node_to_free[grid.node_index(i + 1, j)]
                    {
                        rhs[(f_idx, col)] += problem.flux_weight_x(i, j);
                    }
                    if i > 0
                        && let Some(f_idx) = node_to_free[grid.node_index(i - 1, j)]
                    {
                        rhs[(f_idx, col)] += problem.flux_weight_x(i - 1, j);
                    }
                    if j < ny
                        && let Some(f_idx) = node_to_free[grid.node_index(i, j + 1)]
                    {
                        rhs[(f_idx, col)] += problem.flux_weight_y(i, j);
                    }
                    if j > 0
                        && let Some(f_idx) = node_to_free[grid.node_index(i, j - 1)]
                    {
                        rhs[(f_idx, col)] += problem.flux_weight_y(i, j - 1);
                    }
                }
            }

            let sol_mat = self.factorized.solve_multi_rhs(&rhs);
            for (col, &(excited_net, _)) in nets.iter().enumerate() {
                let mut col_v = vec![0.0; m];
                for &(i, j) in self.scene.net_nodes(excited_net) {
                    col_v[grid.node_index(i, j)] = 1.0;
                }
                for (f_idx, &node_idx) in free_to_node.iter().enumerate() {
                    col_v[node_idx] = sol_mat[(f_idx, col)];
                }
                for (row, &(sense_net, _)) in nets.iter().enumerate() {
                    let q: f64 = self
                        .scene
                        .net_nodes(sense_net)
                        .iter()
                        .map(|&(i, j)| node_charge_from(problem, &col_v, i, j))
                        .sum();
                    data[row * k + col] = q;
                }
                units.volts.push(col_v);
            }
        }

        let coord_system = self.scene.coord_system();
        Ok((CapacitanceMatrix { nets, reference, coord_system, data }, units))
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

    /// The rows of the nets that are kept and of those that float, and the voltages of the latter for
    /// 1 V on each of the former: $-C_{ff}^{-1} C_{fk}$, so that they have no net charge.
    fn floating_response(&self, floating: &[NetId]) -> (Vec<usize>, Vec<usize>, Mat<f64>) {
        let (floats, kept): (Vec<usize>, Vec<usize>) =
            (0..self.len()).partition(|&i| floating.contains(&self.nets[i].0));
        let among = Mat::from_fn(floats.len(), floats.len(), |r, c| self.get(floats[r], floats[c]));
        let from_kept = Mat::from_fn(floats.len(), kept.len(), |r, c| -self.get(floats[r], kept[c]));
        let response = among.full_piv_lu().solve(&from_kept);
        (kept, floats, response)
    }

    /// The matrix of the other nets while those of `floating` have no net charge.
    fn with_floating(&self, floating: &[NetId]) -> Self {
        let (kept, floats, response) = self.floating_response(floating);
        let entry = |r: usize, col: usize| {
            let through = floats.iter().enumerate().map(|(k, &f)| self.get(r, f) * response[(k, col)]);
            self.get(r, kept[col]) + through.sum::<f64>()
        };
        let data = kept.iter().flat_map(|&r| (0..kept.len()).map(move |col| (r, col)));
        Self {
            nets: kept.iter().map(|&i| self.nets[i].clone()).collect(),
            data: data.map(|(r, col)| entry(r, col)).collect(),
            ..*self
        }
    }

    /// Capacitance of all nets together to the reference.
    fn to_ground(&self) -> f64 {
        self.data.iter().sum()
    }

    /// Capacitance between two nets that carry opposite charges.
    fn between_pair(&self) -> f64 {
        let mutual = 0.5 * (self.get(0, 1) + self.get(1, 0));
        if !is_grounded(self) {
            return -mutual;
        }
        (self.get(0, 0) * self.get(1, 1) - mutual * mutual) / self.to_ground()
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
    ///
    /// Without ground (see [`Self::is_grounded`]) only currents that go out on one net and back on
    /// the other have an inductance. This is then the pseudo-inverse, which gives it for those.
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

    /// The parameters of the other nets while those of `floating` are copper that is connected to
    /// nothing: without a net charge or current.
    pub fn with_floating(&self, floating: &[NetId]) -> Self {
        if floating.is_empty() {
            return self.clone();
        }
        let kept: Vec<usize> =
            (0..self.len()).filter(|&i| !floating.contains(&self.capacitance.nets[i].0)).collect();
        let inductance = kept.iter().flat_map(|&r| kept.iter().map(move |&c| self.inductance(r, c)));
        Self {
            capacitance: self.capacitance.with_floating(floating),
            capacitance_vacuum: self.capacitance_vacuum.with_floating(floating),
            inductance: inductance.collect(),
        }
    }

    /// The same line after its modes changed: `[capacitance, inductance]` of the single or odd mode and those of the even
    /// one are this many times as large. Two nets have to be mirror images.
    ///
    /// The capacitance without a dielectric then stands for the inductance, as everything here takes one from the other.
    pub fn with_modes_scaled(&self, odd: [f64; 2], even: [f64; 2]) -> Self {
        let scaled = |data: &[f64], [odd, even]: [f64; 2]| match *data {
            [own] => vec![own * odd],
            [first, across, back, second] => {
                let (own, across) = (0.5 * (first + second), 0.5 * (across + back));
                let (odd, even) = (0.5 * odd * (own - across), 0.5 * even * (own + across));
                vec![even + odd, even - odd, even - odd, even + odd]
            }
            _ => data.to_vec(),
        };
        let of = |matrix: &CapacitanceMatrix, by| CapacitanceMatrix { data: scaled(&matrix.data, by), ..matrix.clone() };
        Self {
            capacitance: of(&self.capacitance, [odd[0], even[0]]),
            capacitance_vacuum: of(&self.capacitance_vacuum, [1.0 / odd[1], 1.0 / even[1]]),
            inductance: scaled(&self.inductance, [odd[1], even[1]]),
        }
    }

    /// Whether any field ends on ground. If not, the nets only return each other's current.
    pub fn is_grounded(&self) -> bool {
        is_grounded(&self.capacitance_vacuum)
    }

    /// The modes of one signal net, or of two. Empty for any other number of nets.
    ///
    /// The odd mode of two nets carries a current out on one and back on the other, and the even
    /// mode has the same voltage on both. For mirror images these are the exact modes. For an uneven
    /// pair they are what a balanced and a common source see, if the little that each converts into
    /// the other along the line is left out.
    ///
    /// Two nets without ground have no even mode.
    pub fn modes(&self) -> LineModes {
        let (c, c_vacuum) = (&self.capacitance, &self.capacitance_vacuum);
        // `weight` turns the capacitance between the terminals into that of one net
        let mode = |of: fn(&CapacitanceMatrix) -> f64, weight: f64| {
            let (c, c_vacuum) = (weight * of(c), weight * of(c_vacuum));
            LineMode { z0_ohms: 1.0 / (C_0 * (c * c_vacuum).sqrt()), eps_eff: c / c_vacuum }
        };
        match self.len() {
            1 => LineModes::single(mode(|c| c.get(0, 0), 1.0)),
            2 => LineModes {
                single: None,
                even: self.is_grounded().then(|| mode(CapacitanceMatrix::to_ground, 0.5)),
                odd: Some(mode(CapacitanceMatrix::between_pair, 2.0)),
            },
            _ => LineModes::default(),
        }
    }
}

/// Voltages 1 V apart that drive the single mode, or the odd one of a pair: as much charge on one net as is missing on
/// the other. For an uneven pair, those aren't the same on both sides of ground. `None` for more nets.
fn signal_voltages(capacitance: &CapacitanceMatrix) -> Option<Vec<(NetId, f64)>> {
    match &capacitance.nets[..] {
        [(net, _)] => Some(vec![(*net, 1.0)]),
        [(p, _), (n, _)] => {
            // The charge on both nets for 1 V on one of them
            let [of_p, of_n] = [0, 1].map(|net| capacitance.get(0, net) + capacitance.get(1, net));
            let p_volts = if is_grounded(capacitance) { of_n / (of_p + of_n) } else { 0.5 };
            Some(vec![(*p, p_volts), (*n, p_volts - 1.0)])
        }
        _ => None,
    }
}

/// See [`TemParameters::is_grounded`]. The charges on the nets cancel without ground, up to rounding.
fn is_grounded(capacitance: &CapacitanceMatrix) -> bool {
    let largest = capacitance.data.iter().fold(0.0_f64, |max, c| max.max(c.abs()));
    capacitance.to_ground() > 1e-9 * largest
}

/// Extracts quasi-TEM capacitance, inductance, $\varepsilon_{\text{eff}}$, and impedance matrices
/// for a Cartesian [`DiscreteScene2d`] with ground reference `reference`.
///
/// Two nets can do without any conductor on `reference`: they return each other's current.
pub fn solve_tem(
    discrete: &DiscreteScene2d,
    reference: NetId,
) -> Result<TemParameters, ElectrostaticError> {
    Ok(solve_tem_with_fields(discrete, reference)?.tem)
}

/// What [`solve_tem`] solved, so that [`crate::SolveJob::SolveTem`] can use its fields without solving again.
pub(crate) struct SolvedTem {
    pub tem: TemParameters,
    pub solver: SceneSolver,
    pub units: UnitFields,
    /// `None` if they are the same as `units`.
    vacuum_units: Option<UnitFields>,
}

impl SolvedTem {
    /// See [`crate::TemResults2d::squares_per_m`].
    pub fn squares_per_m(&self) -> Option<f64> {
        let scene = self.solver.scene();
        let units = self.vacuum_units.as_ref().unwrap_or(&self.units);
        let volts = signal_voltages(&self.tem.capacitance_vacuum)?;
        squares_per_m(scene, &units.sum(&volts, scene.grid().num_nodes()))
    }

    /// See [`crate::TemResults2d::loss_tangent`].
    pub fn loss_tangent(&self) -> Result<f64, ElectrostaticError> {
        let scene = self.solver.scene();
        match signal_voltages(&self.tem.capacitance) {
            Some(volts) if scene.has_loss() => {
                Ok(self.solver.solve_nets_from(&self.units, &volts)?.loss_tangent(scene))
            }
            _ => Ok(0.0),
        }
    }
}

/// [`solve_tem`] with the fields that it is from.
pub(crate) fn solve_tem_with_fields(
    discrete: &DiscreteScene2d,
    reference: NetId,
) -> Result<SolvedTem, ElectrostaticError> {
    scope::scope!("solve_tem");
    if discrete.coord_system() != CoordSystem2d::Cartesian {
        return Err(ElectrostaticError::InvalidScene(
            "solve_tem requires a Cartesian 2D scene".to_owned(),
        ));
    }

    let solver_diel = SceneSolver::new(discrete.clone())?;
    let (capacitance, units) = solver_diel.capacitance_and_fields(Some(reference))?;

    let (capacitance_vacuum, vacuum_units) = if let Some(eps_r) = discrete.uniform_eps_r() {
        // The field is the same without the material, and the charge that much smaller
        let data = capacitance.data.iter().map(|c| c / eps_r).collect();
        (CapacitanceMatrix { data, ..capacitance.clone() }, None)
    } else {
        // Dielectric and vacuum share the exact same sparsity pattern, so reuse the symbolic LLT.
        let vacuum = discrete.with_vacuum_dielectric();
        let solver = SceneSolver::new_with_symbolic_from(vacuum, &solver_diel)?;
        let (capacitance, units) = solver.capacitance_and_fields(Some(reference))?;
        (capacitance, Some(units))
    };

    let n = capacitance_vacuum.len();
    let inv_c0_sq = 1.0 / (C_0 * C_0);
    if !is_grounded(&capacitance_vacuum) {
        if n != 2 {
            return Err(ElectrostaticError::InvalidScene(format!(
                "without a conductor on '{}', a line needs two signal nets (got {n})",
                discrete.net_names()[reference.index()]
            )));
        }
        let l = 0.25 * inv_c0_sq / capacitance_vacuum.between_pair();
        let tem = TemParameters { capacitance, capacitance_vacuum, inductance: vec![l, -l, -l, l] };
        return Ok(SolvedTem { tem, solver: solver_diel, units, vacuum_units });
    }
    let mut c0_mat = Mat::<f64>::zeros(n, n);
    for r in 0..n {
        for c in 0..n {
            c0_mat[(r, c)] = capacitance_vacuum.get(r, c);
        }
    }

    // L = (1 / c_0^2) * C_0^{-1}
    let inv_c0 = c0_mat.full_piv_lu().inverse();
    let mut inductance = vec![0.0; n * n];
    for r in 0..n {
        for c in 0..n {
            inductance[r * n + c] = inv_c0[(r, c)] * inv_c0_sq;
        }
    }

    let tem = TemParameters { capacitance, capacitance_vacuum, inductance };
    Ok(SolvedTem { tem, solver: solver_diel, units, vacuum_units })
}
