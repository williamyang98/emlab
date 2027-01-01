//! The potentials from what flows in.

use faer::{
    Mat,
    sparse::{SparseColMat, Triplet},
};
use sparse_cholesky::Cholesky;

use super::mesh::{Mesh, Sets};

const NONE: u32 = u32::MAX;

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct SolveError(pub String);

/// A factorised mesh, so that other sources are fast.
///
/// Each piece that is connected is solved for itself. One that leaks is against its surroundings, and in the others the
/// potential is 0 at one unknown, which also takes what is left over of the sources. Pieces that nothing drives are left
/// out: their potential is NaN.
pub(crate) struct Solver {
    /// The unknown of the matrix for each of the mesh. [`NONE`] if it is 0 or left out.
    free: Vec<u32>,
    frees: usize,
    /// The first unknown of the piece that each is in.
    piece: Vec<u32>,
    /// By the first unknown of a piece.
    state: Vec<Piece>,
    leaks: Vec<f64>,
    cholesky: Option<Cholesky>,
}

#[derive(Clone, Copy, PartialEq)]
enum Piece {
    Unused,
    /// With this unknown at 0.
    Floating(u32),
    Leaking,
}

impl Solver {
    /// `conductances` has one for each of [`Mesh::links`], and `leaks` one from each unknown to the surroundings, at 0.
    /// `driven` has the unknowns that may have a source, which don't matter in pieces that leak. `order` is the one to
    /// eliminate the unknowns in, which only changes how long it takes.
    pub fn new(
        mesh: &Mesh,
        conductances: &[f64],
        leaks: Vec<f64>,
        driven: &[u32],
        order: Option<&[u32]>,
    ) -> Result<Self, SolveError> {
        scope::scope!("Solver::new");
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
        let mut solver = Self { free, frees: frees as usize, piece, state, leaks, cholesky: None };
        if solver.frees > 0 {
            let matrix = solver.matrix(mesh, conductances)?;
            let order: Option<Vec<usize>> = order.map(|order| {
                let free = order.iter().map(|&unknown| solver.free[unknown as usize]);
                free.filter(|&free| free != NONE).map(|free| free as usize).collect()
            });
            solver.cholesky = Some(Cholesky::new(&matrix, order.as_deref()).map_err(SolveError)?);
        }
        Ok(solver)
    }

    /// For other conductances of the same mesh, which takes less time than the first.
    pub fn update(&mut self, mesh: &Mesh, conductances: &[f64]) -> Result<(), SolveError> {
        scope::scope!("Solver::update");
        if let Some(cholesky) = &self.cholesky {
            let matrix = self.matrix(mesh, conductances)?;
            self.cholesky = Some(cholesky.of_same_pattern(&matrix).map_err(SolveError)?);
        }
        Ok(())
    }

    /// The lower triangle.
    fn matrix(&self, mesh: &Mesh, conductances: &[f64]) -> Result<SparseColMat<usize, f64>, SolveError> {
        let mut diagonal = vec![0.0; self.frees];
        let mut entries = Vec::with_capacity(self.frees + mesh.links.len());
        for (link, &conductance) in mesh.links.iter().zip(conductances) {
            let [a, b] = link.unknowns.map(|unknown| self.free[unknown as usize]);
            for free in [a, b].into_iter().filter(|&free| free != NONE) {
                diagonal[free as usize] += conductance;
            }
            if a != NONE && b != NONE {
                entries.push(Triplet::new(a.max(b) as usize, a.min(b) as usize, -conductance));
            }
        }
        for (&free, leak) in self.free.iter().zip(&self.leaks).filter(|(free, _)| **free != NONE) {
            diagonal[free as usize] += leak;
        }
        entries.extend(diagonal.into_iter().enumerate().map(|(k, value)| Triplet::new(k, k, value)));
        SparseColMat::try_new_from_triplets(self.frees, self.frees, &entries)
            .map_err(|error| SolveError(format!("{error:?}")))
    }

    /// The same for all unknowns that are connected.
    pub fn piece_of(&self, unknown: u32) -> u32 {
        self.piece[unknown as usize]
    }

    /// The potential of each unknown, for each of some lists of what flows into every unknown from outside.
    pub fn solve(&self, sources: &[Vec<f64>]) -> Vec<Vec<f64>> {
        scope::scope!("Solver::solve");
        let is_used = |unknown: usize| self.state[self.piece[unknown] as usize] != Piece::Unused;
        let zero: Vec<f64> = (0..self.free.len()).map(|k| if is_used(k) { 0.0 } else { f64::NAN }).collect();
        let mut potentials = vec![zero; sources.len()];
        let Some(cholesky) = &self.cholesky else { return potentials };
        let free = || self.free.iter().enumerate().filter(|(_, free)| **free != NONE).map(|(k, &free)| (k, free as usize));
        let mut right = Mat::<f64>::zeros(self.frees, sources.len());
        for (column, sources) in sources.iter().enumerate() {
            free().for_each(|(unknown, free)| right[(free, column)] = sources[unknown]);
        }
        let solution = cholesky.solve(&right);
        for (column, potentials) in potentials.iter_mut().enumerate() {
            free().for_each(|(unknown, free)| potentials[unknown] = solution[(free, column)]);
        }
        potentials
    }
}
