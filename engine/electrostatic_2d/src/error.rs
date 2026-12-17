use thiserror::Error;

/// Errors returned while declaring, meshing, or solving a 2D electrostatic problem.
#[derive(Debug, Error)]
pub enum ElectrostaticError {
    #[error("grid must have at least 1 cell along each axis (got {nx}x{ny})")]
    EmptyGrid { nx: usize, ny: usize },

    #[error("grid origin must be finite (got [{x}, {y}])")]
    InvalidOrigin { x: f64, y: f64 },

    #[error("cylindrical axisymmetric grid requires r_min >= 0 (got {r_min})")]
    NegativeCylindricalRadius { r_min: f64 },

    #[error("cell spacing along {axis} at index {index} must be finite and positive (got {value})")]
    InvalidSpacing {
        axis: &'static str,
        index: usize,
        value: f64,
    },

    #[error("relative permittivity at cell ({i}, {j}) must be finite and positive (got {value})")]
    InvalidPermittivity { i: usize, j: usize, value: f64 },

    #[error("open fraction of an edge at node ({i}, {j}) must be in (0, 1] (got {value})")]
    InvalidOpenFraction { i: usize, j: usize, value: f64 },

    #[error("forcing potential at node ({i}, {j}) must be finite (got {value})")]
    InvalidForcingPotential { i: usize, j: usize, value: f64 },

    #[error("forcing potential slice length {actual} does not match grid node count {expected}")]
    ForcingLengthMismatch { expected: usize, actual: usize },

    #[error(
        "forcing mask changed from the factorised problem at node ({i}, {j}): re-factorise to change conductor geometry"
    )]
    ForcingMaskMismatch { i: usize, j: usize },

    #[error("problem has no Dirichlet forcing nodes and Neumann outer boundaries (matrix is singular)")]
    NoForcingNodes,

    #[error("invalid scene: {0}")]
    InvalidScene(String),

    #[error("meshing error: {0}")]
    Meshing(String),

    #[error("failed to assemble sparse matrix: {0}")]
    SparseAssembly(String),

    #[error("sparse Cholesky factorisation failed: {0}")]
    Factorisation(String),
}
