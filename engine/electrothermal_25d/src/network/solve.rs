//! The potentials from what is held and what flows in.

use faer::{
    Mat,
    sparse::{SparseColMat, Triplet},
};
use sparse_cholesky::Cholesky;

use super::mesh::{Mesh, Sets};

const NONE: u32 = u32::MAX;
/// What flows into a piece that nothing holds may differ from what flows out by this part of it.
const BALANCE: f64 = 1e-9;

#[derive(Clone, Debug, PartialEq)]
pub(crate) enum SolveError {
    /// What flows into a piece has nowhere to go. It has the unknown of one of its sources.
    Unbalanced { unknown: u32, excess: f64 },
    Factorisation(String),
}

/// A mesh with some of its unknowns held at a potential, factorised, so that other potentials and sources are fast.
///
/// Pieces that nothing drives are left out: their potential is NaN. One that has sources but isn't held anywhere has
/// 0 at one of its unknowns.
pub(crate) struct Solver {
    held: Vec<u32>,
    /// The unknown of the matrix for each of the mesh. [`NONE`] if it is held or left out.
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
    Held,
}

impl Solver {
    /// `conductances` has one for each of [`Mesh::links`], and `leaks` one from each unknown to the surroundings, at 0.
    /// `held` has the unknowns with a given potential, and `driven` those that may have a source.
    pub fn new(mesh: &Mesh, conductances: &[f64], leaks: Vec<f64>, held: &[u32], driven: &[u32]) -> Result<Self, SolveError> {
        scope::scope!("Solver::new");
        let count = mesh.unknowns();
        let mut sets = Sets::new(count);
        mesh.links.iter().for_each(|link| sets.join(link.unknowns[0], link.unknowns[1]));
        let piece: Vec<u32> = (0..count as u32).map(|unknown| sets.first(unknown)).collect();
        let mut state = vec![Piece::Unused; count];
        for &unknown in driven {
            state[piece[unknown as usize] as usize] = Piece::Floating(unknown);
        }
        let leaking = (0..count).filter(|&unknown| leaks[unknown] > 0.0);
        for unknown in held.iter().map(|&unknown| unknown as usize).chain(leaking) {
            state[piece[unknown] as usize] = Piece::Held;
        }

        let mut free = vec![0; count];
        held.iter().for_each(|&unknown| free[unknown as usize] = NONE);
        let mut frees = 0;
        for unknown in 0..count {
            let is_left_out = match state[piece[unknown] as usize] {
                Piece::Unused => true,
                Piece::Floating(zero) => zero as usize == unknown,
                Piece::Held => false,
            };
            if is_left_out || free[unknown] == NONE {
                free[unknown] = NONE;
            } else {
                free[unknown] = frees;
                frees += 1;
            }
        }
        let mut solver = Self { held: held.to_vec(), free, frees: frees as usize, piece, state, leaks, cholesky: None };
        if solver.frees > 0 {
            let matrix = solver.matrix(mesh, conductances)?;
            solver.cholesky = Some(Cholesky::new(&matrix, None).map_err(SolveError::Factorisation)?);
        }
        Ok(solver)
    }

    /// For other conductances of the same mesh, which takes less time than the first.
    pub fn update(&mut self, mesh: &Mesh, conductances: &[f64]) -> Result<(), SolveError> {
        scope::scope!("Solver::update");
        if let Some(cholesky) = &self.cholesky {
            let matrix = self.matrix(mesh, conductances)?;
            self.cholesky = Some(cholesky.of_same_pattern(&matrix).map_err(SolveError::Factorisation)?);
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
            .map_err(|error| SolveError::Factorisation(format!("{error:?}")))
    }

    /// The potential of each unknown. `held` has those of the held unknowns in their order, and `sources` what flows into
    /// each unknown from outside. `conductances` are those that this was last factorised with.
    pub fn solve(
        &self,
        mesh: &Mesh,
        conductances: &[f64],
        held: &[f64],
        sources: &[f64],
    ) -> Result<Vec<f64>, SolveError> {
        scope::scope!("Solver::solve");
        // Into each piece, and how much that is without the signs
        let mut flows = vec![[0.0f64; 2]; self.piece.len()];
        for (&piece, source) in self.piece.iter().zip(sources) {
            let flow = &mut flows[piece as usize];
            *flow = [flow[0] + source, flow[1] + source.abs()];
        }
        for (state, [excess, total]) in self.state.iter().zip(flows) {
            if let Piece::Floating(unknown) = *state
                && excess.abs() > BALANCE * total
            {
                return Err(SolveError::Unbalanced { unknown, excess });
            }
        }

        let is_used = |unknown: usize| self.state[self.piece[unknown] as usize] != Piece::Unused;
        let mut potentials: Vec<f64> = (0..self.free.len()).map(|k| if is_used(k) { 0.0 } else { f64::NAN }).collect();
        for (&unknown, &potential) in self.held.iter().zip(held) {
            potentials[unknown as usize] = potential;
        }
        let Some(cholesky) = &self.cholesky else { return Ok(potentials) };
        let mut right = Mat::<f64>::zeros(self.frees, 1);
        for (&free, source) in self.free.iter().zip(sources).filter(|(free, _)| **free != NONE) {
            right[(free as usize, 0)] = *source;
        }
        for (link, conductance) in mesh.links.iter().zip(conductances) {
            let [a, b] = link.unknowns.map(|unknown| unknown as usize);
            for (own, other) in [(a, b), (b, a)] {
                // Those that aren't free have their potential already
                if self.free[own] != NONE && self.free[other] == NONE {
                    right[(self.free[own] as usize, 0)] += conductance * potentials[other];
                }
            }
        }
        let solution = cholesky.solve(&right);
        for (potential, &free) in potentials.iter_mut().zip(&self.free).filter(|(_, free)| **free != NONE) {
            *potential = solution[(free as usize, 0)];
        }
        Ok(potentials)
    }
}
