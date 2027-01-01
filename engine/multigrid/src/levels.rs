use faer::{
    Mat,
    sparse::{SparseColMat, Triplet},
};
use sparse_cholesky::Cholesky;

use crate::{
    rows::{Matrix, Rows, change, collect, fill, sum},
    threads::on_threads,
};

const NONE: u32 = u32::MAX;
/// With fewer unknowns, the matrix is factorised.
const FEW: usize = 1000;
/// A network that hardly has fewer unknowns than the last isn't worth it, and is factorised too.
const WORTH_IT: f64 = 0.7;
/// A link is strong if it is more than this part of the mean of its two diagonals. It halves with each level, as
/// links get more alike.
const STRONG: f64 = 0.08;
/// How far to go to the mean of the neighbours. Up to 2 is stable, as all entries of a row are in that mean.
const TOWARDS_MEAN: f64 = 1.8;
/// Many times what any network should need.
const MAX_STEPS: usize = 500;

/// Why there is no result.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NotSolved(pub String);

/// One of the networks, without the last.
struct Level {
    matrix: Rows<f32>,
    /// What to multiply the error of each row with.
    weights: Vec<f32>,
    /// The potentials here from those of the next network, and the other way around.
    from_next: Rows<f32>,
    to_next: Rows<f32>,
}

/// A network with the smaller ones that it is solved with.
pub struct Multigrid {
    matrix: Matrix,
    levels: Vec<Level>,
    last: Cholesky,
}

impl Multigrid {
    /// Every part of the network has to have a way to where the potential is 0.
    pub fn new(matrix: Matrix) -> Result<Self, NotSolved> {
        scope::scope!("Multigrid::new");
        on_threads(|| Self::coarsened(matrix))
    }

    fn coarsened(matrix: Matrix) -> Result<Self, NotSolved> {
        let (mut levels, mut strong) = (Vec::new(), STRONG);
        let mut next: Option<Rows<f64>> = None;
        loop {
            let matrix = next.as_ref().unwrap_or(&matrix.0);
            if matrix.count() <= FEW {
                break;
            }
            let (level, smaller) = coarsen(matrix, strong);
            let is_last = smaller.count() as f64 > WORTH_IT * matrix.count() as f64;
            if is_last {
                break;
            }
            levels.push(level);
            next = Some(smaller);
            strong *= 0.5;
        }
        let last = factorise(next.as_ref().unwrap_or(&matrix.0))?;
        Ok(Self { matrix, levels, last })
    }

    /// Takes other conductances of the same links. The smaller networks stay as they are, so the two should be similar, or
    /// it takes more steps.
    pub fn set_matrix(&mut self, matrix: Matrix) {
        assert_eq!(matrix.0.places.columns, self.matrix.0.places.columns, "the links are the same");
        self.matrix.0.values = matrix.0.values;
    }

    /// Of all networks, compared with the first.
    pub fn complexity(&self) -> f64 {
        self.levels.iter().map(|level| level.matrix.values.len()).sum::<usize>() as f64 / self.matrix.0.values.len() as f64
    }

    /// The potentials for what flows into each unknown. They start from `guess`, in which only the ratios matter, and it
    /// is never worse than starting from 0. Their error is about `tolerance` of them, measured by the power that it has. Also
    /// returns how many steps it took.
    pub fn solve(&self, sources: &[f64], guess: Option<&[f64]>, tolerance: f64) -> Result<(Vec<f64>, usize), NotSolved> {
        scope::scope!("Multigrid::solve");
        on_threads(|| self.solve_here(sources, guess, tolerance))
    }

    /// On the threads of the pool that it is called in.
    fn solve_here(&self, sources: &[f64], guess: Option<&[f64]>, tolerance: f64) -> Result<(Vec<f64>, usize), NotSolved> {
        let (a, count) = (&self.matrix.0, sources.len());
        let mut x = vec![0.0; count];
        let mut left = sources.to_vec();
        let mut flows = vec![0.0; count];
        if let Some(guess) = guess {
            fill(&mut flows, |k| a.times(k, guess));
            // The multiple that is closest
            let [along, power] = sum(count, |k| [guess[k] * sources[k], guess[k] * flows[k]]);
            if power > 0.0 && (along / power).is_finite() {
                let scale = along / power;
                fill(&mut x, |k| scale * guess[k]);
                fill(&mut left, |k| sources[k] - scale * flows[k]);
            }
        }

        let mut room = self.room();
        self.correct(&left, &mut room);
        let mut way: Vec<f64> = collect(count, |k| f64::from(room[0].x[k]));
        let [mut error] = sum(count, |k| [left[k] * way[k]]);
        for step in 0..MAX_STEPS {
            let [power] = sum(count, |k| [x[k] * (sources[k] - left[k])]);
            if error <= tolerance * tolerance * power.max(0.0) || error <= f64::MIN_POSITIVE {
                return Ok((x, step));
            }
            fill(&mut flows, |k| a.times(k, &way));
            let [bend] = sum(count, |k| [way[k] * flows[k]]);
            let far = error / bend;
            if !far.is_finite() {
                break;
            }
            change(&mut x, |k, x| *x += far * way[k]);
            change(&mut left, |k, left| *left -= far * flows[k]);
            self.correct(&left, &mut room);
            let z = &room[0].x;
            // Single precision makes the correction differ a bit from one step to the next, which the second sum takes out
            let [next, old] = sum(count, |k| [left[k] * f64::from(z[k]), flows[k] * f64::from(z[k])]);
            let keep = -far * old / error;
            change(&mut way, |k, way| *way = f64::from(z[k]) + keep * *way);
            error = next;
        }
        Err(NotSolved(format!("no result after {MAX_STEPS} steps")))
    }

    fn room(&self) -> Vec<Room> {
        let sizes = self.levels.iter().map(|level| level.weights.len()).chain([self.last_count()]);
        sizes.map(|count| Room { b: vec![0.0; count], x: vec![0.0; count], other: vec![0.0; count] }).collect()
    }

    fn last_count(&self) -> usize {
        self.levels.last().map_or(self.matrix.unknowns(), |level| level.to_next.count())
    }

    /// About the potentials that would make up for what is `left`.
    fn correct(&self, left: &[f64], room: &mut [Room]) {
        fill(&mut room[0].b, |k| left[k] as f32);
        self.cycle(0, room);
    }

    /// From `b` of a level to `x`.
    fn cycle(&self, at: usize, room: &mut [Room]) {
        let [here, rest @ ..] = room else { return };
        let Some(Level { matrix, weights, from_next, to_next }) = self.levels.get(at) else {
            let solved = self.last.solve(&Mat::from_fn(here.b.len(), 1, |k, _| f64::from(here.b[k])));
            here.x.iter_mut().enumerate().for_each(|(k, x)| *x = solved[(k, 0)] as f32);
            return;
        };
        // A round of averaging, which only needs the weights as it starts from 0
        let Room { b, x, other } = here;
        fill(x, |k| weights[k] * b[k]);
        fill(other, |k| b[k] - matrix.times(k, x));
        fill(&mut rest[0].b, |k| to_next.times(k, other));
        self.cycle(at + 1, rest);
        change(x, |k, x| *x += from_next.times(k, &rest[0].x));
        // Another one. Conjugate gradients needs as many after as before
        fill(other, |k| x[k] + weights[k] * (b[k] - matrix.times(k, x)));
        std::mem::swap(x, other);
    }
}

/// What a level works with in one solve.
struct Room {
    b: Vec<f32>,
    x: Vec<f32>,
    other: Vec<f32>,
}

/// The level of a matrix, and the matrix of the next.
fn coarsen(matrix: &Rows<f64>, strong: f64) -> (Level, Rows<f64>) {
    let count = matrix.count();
    let diagonal: Vec<f64> = collect(count, |row| matrix.row(row).filter(|(column, _)| *column == row).map(|(_, value)| value).sum());
    let is_strong = |row: usize, column: usize, value: f64| {
        row != column && value * value > strong * strong * diagonal[row] * diagonal[column]
    };
    let (group, groups) = group(matrix, is_strong);
    // Each group has one potential, which a round of averaging over the strong links then makes smoother
    let from_next = Rows::build(count, groups, |row, add| {
        let all: f64 = matrix.row(row).map(|(_, value)| value).sum();
        let linked = || matrix.row(row).filter(|&(column, value)| is_strong(row, column, value));
        let sums = linked().fold([0.0; 2], |[sum, size], (_, value)| [sum + value, size + value.abs()]);
        // Weak links are as if both their ends had the same potential
        let own = all - sums[0];
        let own = if own > 1e-3 * diagonal[row] { own } else { diagonal[row] };
        let towards = 4.0 / 3.0 / (1.0 + sums[1] / own);
        add(group[row] as usize, 1.0 - towards);
        linked().for_each(|(column, value)| add(group[column] as usize, -towards * value / own));
    });
    let to_next = from_next.transposed(groups);
    let smaller = to_next.product(&matrix.product(&from_next, groups), groups);
    let weight = |row: usize| (TOWARDS_MEAN / matrix.row(row).map(|(_, value)| value.abs()).sum::<f64>()) as f32;
    let level = Level {
        matrix: matrix.in_single(),
        weights: collect(count, weight),
        from_next: from_next.in_single(),
        to_next: to_next.in_single(),
    };
    (level, smaller)
}

/// Puts each row in a group with those around it. Returns the one of each, and how many there are.
fn group(matrix: &Rows<f64>, is_strong: impl Fn(usize, usize, f64) -> bool) -> (Vec<u32>, usize) {
    let strong = |row: usize| matrix.row(row).filter({
        let is_strong = &is_strong;
        move |&(column, value)| is_strong(row, column, value)
    });
    let mut group = vec![NONE; matrix.count()];
    let mut groups = 0;
    // First those that have nobody next to them in a group
    for row in 0..group.len() {
        if group[row] == NONE && strong(row).all(|(column, _)| group[column] == NONE) {
            group[row] = groups;
            strong(row).for_each(|(column, _)| group[column] = groups);
            groups += 1;
        }
    }
    // The others go to the closest one
    let first = group.clone();
    for row in (0..group.len()).filter(|&row| first[row] == NONE) {
        let beside = strong(row).filter(|(column, _)| first[*column] != NONE);
        if let Some((column, _)) = beside.max_by(|a, b| a.1.abs().total_cmp(&b.1.abs())) {
            group[row] = first[column];
        } else {
            group[row] = groups;
            groups += 1;
        }
    }
    (group, groups as usize)
}

fn factorise(matrix: &Rows<f64>) -> Result<Cholesky, NotSolved> {
    let count = matrix.count();
    let lower = (0..count).flat_map(|row| matrix.row(row).filter(move |(column, _)| *column <= row).map(move |(column, value)| (row, column, value)));
    let lower: Vec<_> = lower.map(|(row, column, value)| Triplet::new(row, column, value)).collect();
    let matrix = SparseColMat::try_new_from_triplets(count, count, &lower).map_err(|error| NotSolved(format!("{error:?}")))?;
    Cholesky::new(&matrix, None).map_err(NotSolved)
}
