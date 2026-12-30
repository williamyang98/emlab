//! Solvers and their results.

use std::collections::HashMap;

use electrostatic_2d::{
    CapacitanceMatrix, CoordSystem2d, FactorizedSolver, NetId, Problem2d, SceneSolver,
    Solution2d, TemParameters, TemResults2d,
};
use gpu_common::profile_scope;
use numpy::{AllowTypeChange, PyArray2, PyArrayLike2};
use pyo3::{
    prelude::*,
    types::{PyAny, PyDict},
};
use transmission_line_2d::LineNumbers;

use super::{
    PyContinuousScene2d, PyDiscreteScene2d, PyMeshReport2d, array2, coord_system_name, find_net,
    mesh::{Boundaries, PyGrid2d},
    parse_coord_system, to_py,
};
use crate::{
    fields::{class_repr, float_repr},
    planar_mom::PyHatchEffect,
    rf_math::PyLineModes,
    value_err,
};

/// A solved potential. Arrays are indexed `[y, x]`; every access returns a new copy.
#[pyclass(name = "Solution2d", module = "em_lab.electrostatic_2d", frozen)]
pub struct PySolution2d {
    inner: Solution2d,
}

impl From<Solution2d> for PySolution2d {
    fn from(inner: Solution2d) -> Self {
        Self { inner }
    }
}

impl PySolution2d {
    fn map<'py>(
        &self,
        py: Python<'py>,
        rows: usize,
        columns: usize,
        f: impl Fn(usize, usize) -> f64,
    ) -> Bound<'py, PyArray2<f64>> {
        let data = (0..rows)
            .flat_map(|j| (0..columns).map(move |i| (i, j)))
            .map(|(i, j)| f(i, j))
            .collect();
        array2(py, rows, columns, data)
    }
}

#[pymethods]
impl PySolution2d {
    #[getter]
    fn grid(&self) -> PyGrid2d {
        PyGrid2d { inner: self.inner.grid().clone() }
    }

    /// Potential (V) at every node, shape `(ny + 1, nx + 1)`.
    #[getter]
    fn voltage<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        let grid = self.inner.grid();
        array2(py, grid.my(), grid.mx(), self.inner.voltages().to_vec())
    }

    /// Electric field (V/m) along x between neighbouring nodes, shape `(ny + 1, nx)`.
    #[getter]
    fn ex<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        let grid = self.inner.grid();
        self.map(py, grid.my(), grid.nx(), |i, j| self.inner.ex(i, j))
    }

    /// Electric field (V/m) along y between neighbouring nodes, shape `(ny, nx + 1)`.
    #[getter]
    fn ey<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        let grid = self.inner.grid();
        self.map(py, grid.ny(), grid.mx(), |i, j| self.inner.ey(i, j))
    }

    /// Free charge around every node, shape `(ny + 1, nx + 1)`, in C/m (C when cylindrical).
    #[getter]
    fn node_charge<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        let grid = self.inner.grid();
        self.map(py, grid.my(), grid.mx(), |i, j| self.inner.node_charge(i, j))
    }

    /// Total charge on the nodes where `mask` is true, such as `DiscreteScene2d.net_mask(net)`.
    fn conductor_charge(&self, mask: PyArrayLike2<'_, bool>) -> PyResult<f64> {
        let (mask, grid) = (mask.as_array(), self.inner.grid());
        if mask.dim() != (grid.my(), grid.mx()) {
            return Err(value_err(format!(
                "mask has shape {:?}, but the grid has {:?} nodes",
                mask.dim(),
                (grid.my(), grid.mx())
            )));
        }
        let nodes = mask.indexed_iter().filter(|&(_, &on)| on);
        Ok(self.inner.conductor_charge(nodes.map(|((j, i), _)| (i, j))))
    }

    /// Energy stored in the field, in J/m (J when cylindrical).
    fn field_energy(&self) -> f64 {
        self.inner.field_energy()
    }

    /// Largest residual of the solved equations, a check on the solver.
    fn max_residual(&self) -> f64 {
        self.inner.max_residual()
    }

    fn __repr__(&self) -> String {
        let grid = self.inner.grid();
        format!("Solution2d({} x {} cells)", grid.nx(), grid.ny())
    }
}

/// Maxwell capacitance matrix: `matrix[i, j]` is the charge on net `i` per volt on net `j` with
/// the others at 0 V, in F/m (F when cylindrical).
#[pyclass(name = "CapacitanceMatrix", module = "em_lab.electrostatic_2d", frozen)]
pub struct PyCapacitanceMatrix {
    inner: CapacitanceMatrix,
    reference: Option<String>,
}

#[pymethods]
impl PyCapacitanceMatrix {
    /// The net of each row and column.
    #[getter]
    fn nets(&self) -> Vec<String> {
        self.inner.nets.iter().map(|(_, name)| name.clone()).collect()
    }

    /// The net held at 0 V and left out of the matrix, if any.
    #[getter]
    fn reference(&self) -> Option<&str> {
        self.reference.as_deref()
    }

    #[getter]
    fn coord_system(&self) -> &'static str {
        coord_system_name(self.inner.coord_system)
    }

    #[getter]
    fn matrix<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        let n = self.inner.len();
        array2(py, n, n, self.inner.data.clone())
    }

    /// Largest `|C[i, j] - C[j, i]|`, zero up to rounding.
    fn max_asymmetry(&self) -> f64 {
        self.inner.max_asymmetry()
    }

    fn __repr__(&self) -> String {
        format!("CapacitanceMatrix(nets {:?}, reference {:?})", self.nets(), self.reference)
    }
}

/// Solves one `DiscreteScene2d` for any number of net voltages, factorising its matrix once.
#[pyclass(name = "SceneSolver", module = "em_lab.electrostatic_2d", frozen)]
pub struct PySceneSolver {
    inner: SceneSolver,
}

#[pymethods]
impl PySceneSolver {
    #[new]
    fn new(py: Python<'_>, scene: &PyDiscreteScene2d) -> PyResult<Self> {
        py.detach(|| {
            profile_scope!("electrostatic_2d::factorise");
            SceneSolver::new(scene.inner.clone())
        })
        .map(|inner| Self { inner })
        .map_err(to_py)
    }

    #[getter]
    fn scene(&self) -> PyDiscreteScene2d {
        self.inner.scene().clone().into()
    }

    /// The potential with each net at the given voltage, and any net left out at 0 V.
    fn solve_nets(
        &self,
        py: Python<'_>,
        voltages: HashMap<String, f64>,
    ) -> PyResult<PySolution2d> {
        let names = self.inner.scene().net_names();
        let voltages = voltages
            .iter()
            .map(|(name, &volts)| Ok((find_net(names, name)?, volts)))
            .collect::<PyResult<Vec<(NetId, f64)>>>()?;
        if voltages.iter().any(|(_, volts)| !volts.is_finite()) {
            return Err(value_err("net voltages must be finite"));
        }
        py.detach(|| {
            profile_scope!("electrostatic_2d::solve");
            self.inner.solve_nets(&voltages)
        })
        .map(Into::into)
        .map_err(to_py)
    }

    /// The Maxwell capacitance matrix of every net but `reference`, which is held at 0 V.
    #[pyo3(signature = (reference = None))]
    fn capacitance_matrix(
        &self,
        py: Python<'_>,
        reference: Option<String>,
    ) -> PyResult<PyCapacitanceMatrix> {
        let net = reference
            .as_deref()
            .map(|name| find_net(self.inner.scene().net_names(), name))
            .transpose()?;
        let inner = py
            .detach(|| {
                profile_scope!("electrostatic_2d::capacitance_matrix");
                self.inner.capacitance_matrix(net)
            })
            .map_err(to_py)?;
        Ok(PyCapacitanceMatrix { inner, reference })
    }

    fn __repr__(&self) -> String {
        let scene = self.inner.scene();
        format!(
            "SceneSolver({} x {} cells, nets {:?})",
            scene.grid().nx(),
            scene.grid().ny(),
            scene.net_names()
        )
    }
}

fn check_shape(name: &str, shape: (usize, usize), expected: (usize, usize)) -> PyResult<()> {
    if shape == expected {
        return Ok(());
    }
    Err(value_err(format!("{name} has shape {shape:?}, expected {expected:?}")))
}

/// Solves a problem given as arrays instead of a scene. `forcing` holds the voltage of every
/// conductor node and NaN everywhere else; solving again with other voltages on the same nodes
/// reuses the factorisation.
#[pyclass(name = "FactorizedSolver", module = "em_lab.electrostatic_2d", frozen)]
pub struct PyFactorizedSolver {
    inner: FactorizedSolver,
}

type Reals2<'py> = PyArrayLike2<'py, f64, AllowTypeChange>;

#[pymethods]
impl PyFactorizedSolver {
    /// `eps_r` is a number or an array of shape `(ny, nx)`; `forcing` has shape
    /// `(ny + 1, nx + 1)`.
    #[new]
    #[pyo3(signature = (
        grid,
        eps_r,
        forcing,
        *,
        coord_system = "cartesian",
        outer_boundary = Boundaries::NEUMANN
    ))]
    fn new(
        py: Python<'_>,
        grid: &PyGrid2d,
        eps_r: &Bound<'_, PyAny>,
        forcing: Reals2<'_>,
        coord_system: &str,
        outer_boundary: Boundaries,
    ) -> PyResult<Self> {
        let grid = &grid.inner;
        let mut problem =
            Problem2d::with_coord_system(grid.clone(), parse_coord_system(coord_system)?);
        problem.set_outer_boundaries(outer_boundary.0);

        let cells = (grid.ny(), grid.nx());
        let eps_r: Reals2<'_> = match eps_r.extract::<f64>() {
            Ok(uniform) => py.import("numpy")?.call_method1("full", (cells, uniform))?,
            Err(_) => eps_r.clone(),
        }
        .extract()?;
        check_shape("eps_r", eps_r.as_array().dim(), cells)?;
        for ((j, i), &value) in eps_r.as_array().indexed_iter() {
            problem.set_cell_eps_r(i, j, value);
        }
        check_shape("forcing", forcing.as_array().dim(), (grid.my(), grid.mx()))?;
        for ((j, i), &volts) in forcing.as_array().indexed_iter() {
            if !volts.is_nan() {
                problem.set_forcing(i, j, volts);
            }
        }
        py.detach(|| {
            profile_scope!("electrostatic_2d::factorise");
            FactorizedSolver::new(problem)
        })
        .map(|inner| Self { inner })
        .map_err(to_py)
    }

    /// Solves for `forcing`, or for the voltages the solver was made with.
    #[pyo3(signature = (forcing = None))]
    fn solve(&self, py: Python<'_>, forcing: Option<Reals2<'_>>) -> PyResult<PySolution2d> {
        let Some(forcing) = forcing else {
            return Ok(py
                .detach(|| {
                    profile_scope!("electrostatic_2d::solve");
                    self.inner.solve()
                })
                .into());
        };
        let grid = self.inner.problem().grid();
        check_shape("forcing", forcing.as_array().dim(), (grid.my(), grid.mx()))?;
        let forcing: Vec<_> =
            forcing.as_array().iter().map(|&v| (!v.is_nan()).then_some(v)).collect();
        py.detach(|| {
            profile_scope!("electrostatic_2d::solve");
            self.inner.solve_with_forcing(&forcing)
        })
        .map(Into::into)
        .map_err(to_py)
    }

    fn __repr__(&self) -> String {
        let grid = self.inner.problem().grid();
        format!("FactorizedSolver({} x {} cells)", grid.nx(), grid.ny())
    }
}

/// Quasi-TEM parameters of a line with one or two signal nets, from its capacitance with and
/// without dielectric. The odd mode of two nets is what a balanced source sees, and the even mode
/// what a common one sees, also for an uneven pair. Without ground there is no even mode. Getters that
/// do not apply to the number of nets are `None`.
///
/// Field names match the analytical results in `em_lab.rf_math`.
#[pyclass(name = "TemParameters", module = "em_lab.electrostatic_2d", frozen)]
pub struct PyTemParameters {
    pub(crate) inner: TemParameters,
    reference: String,
}

impl PyTemParameters {
    /// The same line with other parameters.
    pub(crate) fn with(&self, inner: TemParameters) -> Self {
        Self { inner, reference: self.reference.clone() }
    }

    fn capacitance_of(&self, inner: &CapacitanceMatrix) -> PyCapacitanceMatrix {
        PyCapacitanceMatrix {
            inner: inner.clone(),
            reference: Some(self.reference.clone()),
        }
    }
}

#[pymethods]
impl PyTemParameters {
    #[getter]
    fn capacitance(&self) -> PyCapacitanceMatrix {
        self.capacitance_of(&self.inner.capacitance)
    }

    /// The capacitance with every dielectric replaced by vacuum.
    #[getter]
    fn capacitance_vacuum(&self) -> PyCapacitanceMatrix {
        self.capacitance_of(&self.inner.capacitance_vacuum)
    }

    /// Inductance matrix in H/m, in the order of `capacitance.nets`.
    #[getter]
    fn inductance<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        let n = self.inner.len();
        array2(py, n, n, self.inner.inductance.clone())
    }

    /// Each mode with its delay, inductance and capacitance per length.
    #[getter]
    fn modes(&self) -> PyLineModes {
        PyLineModes { inner: self.inner.modes() }
    }

    #[getter]
    fn z0_ohms(&self) -> Option<f64> {
        self.inner.modes().single.map(|m| m.z0_ohms)
    }

    #[getter]
    fn eps_eff(&self) -> Option<f64> {
        self.inner.modes().single.map(|m| m.eps_eff)
    }

    #[getter]
    fn z0_even_ohms(&self) -> Option<f64> {
        self.inner.modes().even.map(|m| m.z0_ohms)
    }

    #[getter]
    fn z0_odd_ohms(&self) -> Option<f64> {
        self.inner.modes().odd.map(|m| m.z0_ohms)
    }

    #[getter]
    fn z_diff_ohms(&self) -> Option<f64> {
        self.inner.modes().differential().map(|m| m.z0_ohms)
    }

    #[getter]
    fn z_common_ohms(&self) -> Option<f64> {
        self.inner.modes().common().map(|m| m.z0_ohms)
    }

    #[getter]
    fn eps_eff_even(&self) -> Option<f64> {
        self.inner.modes().even.map(|m| m.eps_eff)
    }

    #[getter]
    fn eps_eff_odd(&self) -> Option<f64> {
        self.inner.modes().odd.map(|m| m.eps_eff)
    }

    /// `(z0_even - z0_odd) / (z0_even + z0_odd)`.
    #[getter]
    fn coupling_k(&self) -> Option<f64> {
        self.inner.modes().coupling_k()
    }

    fn __repr__(&self) -> String {
        let fields = if self.inner.len() == 2 {
            vec![
                ("z_diff_ohms", float_repr(self.z_diff_ohms())),
                ("z_common_ohms", float_repr(self.z_common_ohms())),
                ("coupling_k", float_repr(self.coupling_k())),
            ]
        } else {
            vec![
                ("z0_ohms", float_repr(self.z0_ohms())),
                ("eps_eff", float_repr(self.eps_eff())),
            ]
        };
        class_repr("TemParameters", &fields)
    }
}

/// Quasi-TEM parameters of the nets of a cartesian `scene` above the net `reference`.
#[pyfunction]
fn solve_tem(
    py: Python<'_>,
    scene: &PyDiscreteScene2d,
    reference: String,
) -> PyResult<PyTemParameters> {
    let net = find_net(scene.inner.net_names(), &reference)?;
    if scene.inner.coord_system() != CoordSystem2d::Cartesian {
        return Err(value_err("solve_tem needs a cartesian scene"));
    }
    if scene.inner.num_nets() < 2 {
        return Err(value_err("solve_tem needs a net besides the reference"));
    }
    let inner = py
        .detach(|| {
            profile_scope!("electrostatic_2d::solve_tem");
            electrostatic_2d::solve_tem(&scene.inner, net)
        })
        .map_err(to_py)?;
    Ok(PyTemParameters { inner, reference })
}

/// A solved cross-section of a line or via: its geometry, mesh, quasi-TEM parameters and fields.
#[pyclass(name = "TemResults2d", module = "em_lab.electrostatic_2d", frozen, get_all)]
pub struct PyTemResults2d {
    scene: Py<PyContinuousScene2d>,
    discrete: Py<PyDiscreteScene2d>,
    mesh: Py<PyMeshReport2d>,
    tem: Py<PyTemParameters>,
    /// `'signal'` (1 V), or for a pair `'differential'` (+0.5 V, -0.5 V) and `'common'` (1 V).
    solutions: Py<PyDict>,
    /// The loss tangent of the single or odd mode as a whole, at 10 GHz.
    loss_tangent: f64,
    /// Ohms that a metre of the copper has for each ohm of a square of its surface. `None` for copper of a shape whose
    /// loss isn't known.
    squares_per_m: Option<f64>,
    /// What the openings of hatched planes change, for a line that has some.
    pub(crate) hatch: Option<Py<PyHatchEffect>>,
}

impl PyTemResults2d {
    pub(crate) fn tem<'a>(&'a self, _: Python<'a>) -> &'a PyTemParameters {
        self.tem.get()
    }

    /// The same cross-section and fields with the parameters that `hatch` leads to.
    pub(crate) fn with(
        &self,
        py: Python<'_>,
        tem: PyTemParameters,
        squares_per_m: Option<f64>,
        hatch: Py<PyHatchEffect>,
    ) -> PyResult<Self> {
        Ok(Self {
            scene: self.scene.clone_ref(py),
            discrete: self.discrete.clone_ref(py),
            mesh: self.mesh.clone_ref(py),
            tem: Py::new(py, tem)?,
            solutions: self.solutions.clone_ref(py),
            loss_tangent: self.loss_tangent,
            squares_per_m,
            hatch: Some(hatch),
        })
    }

    pub(crate) fn numbers(&self) -> LineNumbers {
        LineNumbers {
            modes: self.tem.get().inner.modes(),
            loss_tangent: self.loss_tangent,
            squares_per_m: self.squares_per_m,
        }
    }

    /// `solutions` in the order the designs solve them: the signal, or differential then common.
    pub(crate) fn new(
        py: Python<'_>,
        TemResults2d { scene, discrete, mesh, tem, solutions, loss_tangent, squares_per_m, .. }: TemResults2d,
    ) -> PyResult<Self> {
        let names: &[&str] = match solutions.len() {
            1 => &["signal"],
            _ => &["differential", "common"],
        };
        let fields = PyDict::new(py);
        for (name, (_, solution)) in names.iter().zip(solutions) {
            fields.set_item(name, Py::new(py, PySolution2d::from(solution))?)?;
        }
        let reference = tem
            .capacitance
            .reference
            .and_then(|net| scene.net_name(net))
            .unwrap_or_default()
            .to_owned();
        Ok(Self {
            scene: Py::new(py, PyContinuousScene2d { inner: scene })?,
            discrete: Py::new(py, PyDiscreteScene2d::from(discrete))?,
            mesh: Py::new(py, PyMeshReport2d::from(mesh))?,
            tem: Py::new(py, PyTemParameters { inner: tem, reference })?,
            solutions: fields.unbind(),
            loss_tangent,
            squares_per_m,
            hatch: None,
        })
    }
}

#[pymethods]
impl PyTemResults2d {
    fn __repr__(&self) -> String {
        format!("TemResults2d({})", self.tem.get().__repr__())
    }
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PySolution2d>()?;
    m.add_class::<PyCapacitanceMatrix>()?;
    m.add_class::<PySceneSolver>()?;
    m.add_class::<PyFactorizedSolver>()?;
    m.add_class::<PyTemParameters>()?;
    m.add_class::<PyTemResults2d>()?;
    m.add_function(wrap_pyfunction!(solve_tem, m)?)
}
