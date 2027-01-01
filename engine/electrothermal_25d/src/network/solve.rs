//! The potentials from what flows in.
//!
//! @design(solver/electrothermal_25d#the-matrix)

use faer::{
    Mat,
    sparse::{SparseColMat, Triplet},
};
use multigrid::{Matrix, Multigrid};
use sparse_cholesky::Cholesky;

use super::mesh::{Mesh, MeshLink, Sets};
use crate::{Method, MethodChoice, SolvedBy};

const NONE: u32 = u32::MAX;
/// How far off the potentials may be that multigrid finds.
const TOLERANCE: f64 = 1e-8;

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct SolveError(pub String);

/// The order to eliminate the unknowns in, if the matrix is factorised. It only changes how long that takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Order {
    /// By how many links they have left, which is best if the sheets are only joined in places.
    MinimumDegree,
    /// As [`Mesh::order_by_place`], for sheets that are joined all over.
    ByPlace,
}

/// What a [`Method`] has worked out of the matrix.
enum Prepared {
    Direct(Cholesky),
    Multigrid {
        multigrid: Box<Multigrid>,
        /// The last potentials for each list of sources. The next ones are often similar, so they start from these.
        last: Vec<Vec<f64>>,
    },
}

/// Which potentials of a mesh are to be found.
///
/// Each piece that is connected is solved for itself. One that leaks is against its surroundings, and in the others the
/// potential is 0 at one unknown, which also takes what is left over of the sources. Pieces that nothing drives are left
/// out: their potential is NaN.
struct Pieces {
    /// The unknown of the matrix for each of the mesh. [`NONE`] if it is 0 or left out.
    free: Vec<u32>,
    frees: usize,
    /// The first unknown of the piece that each is in.
    piece: Vec<u32>,
    /// By the first unknown of a piece.
    state: Vec<Piece>,
}

/// A mesh with what it takes to solve it for some sources.
pub(crate) struct Solver {
    pieces: Pieces,
    leaks: Vec<f64>,
    /// `None` if nothing is left to solve.
    prepared: Option<(SolvedBy, Prepared)>,
}

#[derive(Clone, Copy, PartialEq)]
enum Piece {
    Unused,
    /// With this unknown at 0.
    Floating(u32),
    Leaking,
}

impl Pieces {
    /// `leaks` and `driven` are as in [`Solver::new`].
    fn new(mesh: &Mesh, leaks: &[f64], driven: &[u32]) -> Self {
        let count = mesh.unknowns();
        let mut sets = Sets::new(count);
        mesh.links.iter().for_each(|link| sets.join(link.unknowns[0], link.unknowns[1]));
        let piece: Vec<u32> = (0..count as u32).map(|unknown| sets.first(unknown)).collect();
        let mut state = vec![Piece::Unused; count];
        for &unknown in driven {
            state[piece[unknown as usize] as usize] = Piece::Floating(unknown);
        }
        for unknown in (0..count).filter(|&unknown| leaks[unknown] > 0.0) {
            state[piece[unknown] as usize] = Piece::Leaking;
        }

        let mut free = vec![NONE; count];
        let mut frees = 0;
        for unknown in 0..count {
            let is_left_out = match state[piece[unknown] as usize] {
                Piece::Unused => true,
                Piece::Floating(zero) => zero as usize == unknown,
                Piece::Leaking => false,
            };
            if !is_left_out {
                free[unknown] = frees;
                frees += 1;
            }
        }
        Self { free, frees: frees as usize, piece, state }
    }
}

/// How many unknowns a [`Solver`] of this has.
pub(crate) fn count_unknowns(mesh: &Mesh, leaks: &[f64], driven: &[u32]) -> usize {
    Pieces::new(mesh, leaks, driven).frees
}

impl Solver {
    /// `conductances` has one for each of [`Mesh::links`], and `leaks` one from each unknown to the surroundings, at 0.
    /// `driven` has the unknowns that may have a source, which don't matter in pieces that leak.
    pub fn new(
        mesh: &Mesh,
        conductances: &[f64],
        leaks: Vec<f64>,
        driven: &[u32],
        order: Order,
        choice: MethodChoice,
    ) -> Result<Self, SolveError> {
        scope::scope!("Solver::new");
        let mut solver = Self { pieces: Pieces::new(mesh, &leaks, driven), leaks, prepared: None };
        if solver.pieces.frees == 0 {
            return Ok(solver);
        }
        let solved_by = choice.of_network(solver.pieces.frees);
        let prepared = match solved_by.method {
            Method::Direct => {
                let matrix = solver.lower_triangle(mesh, conductances)?;
                let order: Option<Vec<usize>> = (order == Order::ByPlace).then(|| {
                    let free = mesh.order_by_place().into_iter().map(|unknown| solver.pieces.free[unknown as usize]);
                    free.filter(|&free| free != NONE).map(|free| free as usize).collect()
                });
                Prepared::Direct(Cholesky::new(&matrix, order.as_deref()).map_err(SolveError)?)
            }
            Method::Multigrid => {
                let multigrid = Multigrid::new(solver.rows(mesh, conductances)).map_err(|error| SolveError(error.0))?;
                Prepared::Multigrid { multigrid: Box::new(multigrid), last: Vec::new() }
            }
        };
        solver.prepared = Some((solved_by, prepared));
        Ok(solver)
    }

    /// `None` if there was nothing to solve.
    pub fn solved_by(&self) -> Option<SolvedBy> {
        self.prepared.as_ref().map(|(solved_by, _)| *solved_by)
    }

    /// For other conductances of the same mesh, which takes less time than the first.
    pub fn update(&mut self, mesh: &Mesh, conductances: &[f64]) -> Result<(), SolveError> {
        scope::scope!("Solver::update");
        let Some((solved_by, mut prepared)) = self.prepared.take() else { return Ok(()) };
        match &mut prepared {
            Prepared::Direct(cholesky) => {
                cholesky.set_matrix(&self.lower_triangle(mesh, conductances)?).map_err(SolveError)?;
            }
            Prepared::Multigrid { multigrid, .. } => multigrid.set_matrix(self.rows(mesh, conductances)),
        }
        self.prepared = Some((solved_by, prepared));
        Ok(())
    }

    /// The links between two unknowns are between them, and those to one that is 0 are to zero.
    fn rows(&self, mesh: &Mesh, conductances: &[f64]) -> Matrix {
        let mut to_zero = vec![0.0; self.pieces.frees];
        for (&free, leak) in self.pieces.free.iter().zip(&self.leaks).filter(|(free, _)| **free != NONE) {
            to_zero[free as usize] += leak;
        }
        let ends = |(link, &conductance): (&MeshLink, &f64)| (link.unknowns.map(|unknown| self.pieces.free[unknown as usize]), conductance);
        let links = mesh.links.iter().zip(conductances).map(ends);
        for (ends, conductance) in links.clone() {
            if let [NONE, free] | [free, NONE] = ends
                && free != NONE
            {
                to_zero[free as usize] += conductance;
            }
        }
        Matrix::new(links.filter(|(ends, _)| !ends.contains(&NONE)), to_zero)
    }

    fn lower_triangle(&self, mesh: &Mesh, conductances: &[f64]) -> Result<SparseColMat<usize, f64>, SolveError> {
        let mut diagonal = vec![0.0; self.pieces.frees];
        let mut entries = Vec::with_capacity(self.pieces.frees + mesh.links.len());
        for (link, &conductance) in mesh.links.iter().zip(conductances) {
            let [a, b] = link.unknowns.map(|unknown| self.pieces.free[unknown as usize]);
            for free in [a, b].into_iter().filter(|&free| free != NONE) {
                diagonal[free as usize] += conductance;
            }
            if a != NONE && b != NONE {
                entries.push(Triplet::new(a.max(b) as usize, a.min(b) as usize, -conductance));
            }
        }
        for (&free, leak) in self.pieces.free.iter().zip(&self.leaks).filter(|(free, _)| **free != NONE) {
            diagonal[free as usize] += leak;
        }
        entries.extend(diagonal.into_iter().enumerate().map(|(k, value)| Triplet::new(k, k, value)));
        SparseColMat::try_new_from_triplets(self.pieces.frees, self.pieces.frees, &entries)
            .map_err(|error| SolveError(format!("{error:?}")))
    }

    /// The same for all unknowns that are connected.
    pub fn piece_of(&self, unknown: u32) -> u32 {
        self.pieces.piece[unknown as usize]
    }

    /// The potential of each unknown, for each of some lists of what flows into every unknown from outside.
    pub fn solve(&mut self, sources: &[Vec<f64>]) -> Result<Vec<Vec<f64>>, SolveError> {
        scope::scope!("Solver::solve");
        let is_used = |unknown: usize| self.pieces.state[self.pieces.piece[unknown] as usize] != Piece::Unused;
        let zero: Vec<f64> = (0..self.pieces.free.len()).map(|k| if is_used(k) { 0.0 } else { f64::NAN }).collect();
        let mut potentials = vec![zero; sources.len()];
        let Some((_, prepared)) = &mut self.prepared else { return Ok(potentials) };
        let free = || self.pieces.free.iter().enumerate().filter(|(_, free)| **free != NONE).map(|(k, &free)| (k, free as usize));
        match prepared {
            Prepared::Direct(cholesky) => {
                let mut right = Mat::<f64>::zeros(self.pieces.frees, sources.len());
                for (column, sources) in sources.iter().enumerate() {
                    free().for_each(|(unknown, free)| right[(free, column)] = sources[unknown]);
                }
                let solution = cholesky.solve(&right);
                for (column, potentials) in potentials.iter_mut().enumerate() {
                    free().for_each(|(unknown, free)| potentials[unknown] = solution[(free, column)]);
                }
            }
            Prepared::Multigrid { multigrid, last } => {
                last.resize(sources.len(), Vec::new());
                for ((sources, potentials), last) in sources.iter().zip(&mut potentials).zip(last) {
                    let mut right = vec![0.0; self.pieces.frees];
                    free().for_each(|(unknown, free)| right[free] = sources[unknown]);
                    let guess = (!last.is_empty()).then_some(last.as_slice());
                    *last = multigrid.solve(&right, guess, TOLERANCE).map_err(|error| SolveError(error.0))?.0;
                    free().for_each(|(unknown, free)| potentials[unknown] = last[free]);
                }
            }
        }
        Ok(potentials)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::network::{Between, Contact, Footprint, Grid, Network, Post, Sheet};

    const SIZE: [usize; 2] = [70, 60];
    const NODES: usize = SIZE[0] * SIZE[1];

    /// Two sheets with a post through both. Nothing crosses the middle of the first, but the heat of `between` does.
    fn mesh(between: f64) -> Mesh {
        let grid = Grid { origin: [0.0; 2], cell_m: 1.0, nx: SIZE[0], ny: SIZE[1] };
        let whole = Sheet { to_next_x: vec![100.0; NODES], to_next_y: vec![100.0; NODES] };
        let mut cut = whole.clone();
        (0..SIZE[1]).for_each(|j| cut.to_next_x[grid.index(40, j)] = 0.0);
        let contact = |sheet| Contact { sheet, footprint: Footprint::Disc { center: [10.0, 30.0], radius_m: 2.5 } };
        Mesh::new(&Network {
            grid,
            sheets: vec![cut, whole],
            posts: vec![Post { contacts: vec![contact(0), contact(1)] }],
            links: Vec::new(),
            joins: Vec::new(),
            watched: 0,
            between: vec![Between { sheets: [0, 1], conductance: vec![between; NODES] }],
            exposed: Vec::new(),
        })
    }

    /// Solves in both ways, twice each with warmer copper the second time, and compares.
    fn check(mesh: &Mesh, leaks: &[f64], driven: &[u32], order: Order) -> Vec<f64> {
        let mut sources = vec![0.0; mesh.unknowns()];
        driven.iter().zip([1.0, -1.0]).for_each(|(&unknown, source)| sources[unknown as usize] = source);
        let solve = |method: Method| {
            let cold: Vec<f64> = mesh.links.iter().map(|link| link.conductance).collect();
            let warm: Vec<f64> = cold.iter().enumerate().map(|(k, conductance)| conductance / (1.0 + 1e-4 * (k % 3000) as f64)).collect();
            let mut solver = Solver::new(mesh, &cold, leaks.to_vec(), driven, order, method.into()).unwrap();
            assert_eq!(solver.solved_by().unwrap().method, method);
            let sources = [sources.clone()];
            let first = solver.solve(&sources).unwrap().remove(0);
            solver.update(mesh, &warm).unwrap();
            [first, solver.solve(&sources).unwrap().remove(0)]
        };
        let (exact, steps) = (solve(Method::Direct), solve(Method::Multigrid));
        for (exact, steps) in exact.iter().zip(&steps) {
            let most = exact.iter().filter(|value| value.is_finite()).fold(0.0f64, |most, value| most.max(value.abs()));
            assert!(most > 0.0);
            for (a, b) in exact.iter().zip(steps) {
                assert!((a - b).abs() < 1e-6 * most || (a.is_nan() && b.is_nan()), "{a} and {b}");
            }
        }
        let [first, _] = exact;
        first
    }

    #[test]
    fn both_ways_give_the_same_current() {
        let mesh = mesh(0.0);
        let [from, to] = [5, NODES - 1].map(|node| mesh.at_node(1, node).unwrap());
        let potentials = check(&mesh, &vec![0.0; mesh.unknowns()], &[from, to], Order::MinimumDegree);
        // The part of the first sheet without the post has nothing that drives it
        let at = |i: usize| potentials[mesh.at_node(0, i).unwrap() as usize];
        assert!(at(20).is_finite() && at(50).is_nan());
    }

    #[test]
    fn both_ways_give_the_same_heat() {
        let mesh = mesh(0.1);
        let source = mesh.at_node(0, 50).unwrap();
        check(&mesh, &vec![1e-3; mesh.unknowns()], &[source], Order::ByPlace);
    }
}
