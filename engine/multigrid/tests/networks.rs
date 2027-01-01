//! Networks whose potentials are known, and some that are hard to solve in steps.

use multigrid::{Matrix, Multigrid};

const TOLERANCE: f64 = 1e-9;

/// Nodes in `layers` sheets of `nx` by `ny`, with a conductance from each to the next in x, y and the layer below.
struct Board {
    size: [usize; 3],
    links: Vec<([u32; 2], f64)>,
}

impl Board {
    fn new(size: [usize; 3], conductance: impl Fn([usize; 3], usize) -> f64) -> Self {
        let mut board = Self { size, links: Vec::new() };
        for k in 0..board.count() {
            let at = [k % size[0], k / size[0] % size[1], k / size[0] / size[1]];
            for axis in (0..3).filter(|&axis| at[axis] + 1 < size[axis]) {
                let mut next = at;
                next[axis] += 1;
                let conductance = conductance(at, axis);
                if conductance > 0.0 {
                    board.links.push(([k as u32, board.node(next)], conductance));
                }
            }
        }
        board
    }

    fn count(&self) -> usize {
        self.size.iter().product()
    }

    fn node(&self, at: [usize; 3]) -> u32 {
        ((at[2] * self.size[1] + at[1]) * self.size[0] + at[0]) as u32
    }

    fn matrix(&self, to_zero: impl Fn(usize) -> f64) -> Matrix {
        Matrix::new(self.links.iter().copied(), (0..self.count()).map(to_zero).collect())
    }

    /// What flows into each node for these potentials.
    fn sources(&self, to_zero: impl Fn(usize) -> f64, potentials: &[f64]) -> Vec<f64> {
        let mut sources: Vec<f64> = potentials.iter().enumerate().map(|(k, potential)| to_zero(k) * potential).collect();
        for &([a, b], conductance) in &self.links {
            let flow = conductance * (potentials[a as usize] - potentials[b as usize]);
            sources[a as usize] += flow;
            sources[b as usize] -= flow;
        }
        sources
    }

    /// Solves for known potentials, and returns how many steps it took and the largest error.
    fn check(&self, to_zero: impl Fn(usize) -> f64 + Copy, potential: impl Fn(usize) -> f64) -> (usize, f64) {
        let exact: Vec<f64> = (0..self.count()).map(potential).collect();
        let multigrid = Multigrid::new(self.matrix(to_zero)).unwrap();
        let (found, steps) = multigrid.solve(&self.sources(to_zero, &exact), None, TOLERANCE).unwrap();
        let worst = found.iter().zip(&exact).fold(0.0f64, |worst, (a, b)| worst.max((a - b).abs()));
        println!("{} unknowns: {steps} steps, {worst:.1e} off, complexity {:.2}", self.count(), multigrid.complexity());
        (steps, worst)
    }
}

/// From a node to one that is far away, and up and down on the way.
fn wavy(k: usize) -> f64 {
    (k as f64 * 1e-4).sin() + 0.1 * (k as f64 * 1.7).cos()
}

/// It only has a way to zero in one corner, which is the hardest for steps that each only reach the next node.
#[test]
fn a_large_sheet_takes_few_steps() {
    let steps = [60, 500].map(|side| {
        let sheet = Board::new([side, side, 1], |_, _| 2e3);
        let (steps, worst) = sheet.check(|k| if k == 0 { 2e3 } else { 0.0 }, wavy);
        assert!(worst < 1e-5, "{worst}");
        steps
    });
    assert!(steps[1] < 40 && steps[1] < 2 * steps[0], "{steps:?}");
}

/// Copper conducts heat a thousand times better along a layer than the dielectric does, and the air takes little.
#[test]
fn a_board_of_copper_and_dielectric() {
    let along = [1.3e-2, 6e-5, 1.3e-2, 2e-4, 2e-4, 1.3e-2];
    let board = Board::new([150, 130, 6], |at, axis| if axis == 2 { 3e-5 } else { along[at[2]] });
    let layer = 150 * 130;
    let (steps, worst) = board.check(|k| if k < layer || k >= 5 * layer { 4e-7 } else { 0.0 }, wavy);
    assert!(steps < 40 && worst < 1e-4, "{steps} steps, {worst}");
}

/// A plane full of holes, with a thin bridge as the only way between its halves.
#[test]
fn a_plane_with_holes_and_a_narrow_bridge() {
    let is_open = |[x, y, _]: [usize; 3]| (x / 3 % 7 == 0 && y / 3 % 5 == 0) || (x == 150 && y != 80);
    let plane = Board::new([300, 200, 1], |at, axis| {
        let mut next = at;
        next[axis] += 1;
        if is_open(at) || is_open(next) { 0.0 } else { 2e3 }
    });
    // Nodes in holes have no link at all
    let to_zero = |k: usize| if k == 2000 || is_open([k % 300, k / 300, 0]) { 1.0 } else { 0.0 };
    let (steps, worst) = plane.check(to_zero, wavy);
    assert!(steps < 60 && worst < 1e-3, "{steps} steps, {worst}");
}

#[test]
fn a_good_guess_saves_steps_and_a_bad_one_does_no_harm() {
    let sheet = Board::new([200, 200, 1], |_, _| 1.0);
    let to_zero = |k: usize| if k == 0 { 1.0 } else { 0.0 };
    let mut multigrid = Multigrid::new(sheet.matrix(to_zero)).unwrap();
    let mut sources = vec![0.0; sheet.count()];
    sources[sheet.count() / 2] = 1.0;
    let (cold, steps) = multigrid.solve(&sources, None, TOLERANCE).unwrap();

    let twice: Vec<f64> = sources.iter().map(|source| 2.0 * source).collect();
    let (_, steps_of_twice) = multigrid.solve(&twice, Some(&cold), TOLERANCE).unwrap();
    assert!(steps_of_twice <= 1, "{steps_of_twice}");
    let bad: Vec<f64> = (0..sheet.count()).map(wavy).collect();
    assert!(multigrid.solve(&sources, Some(&bad), TOLERANCE).unwrap().1 <= steps + 3);

    // As when copper gets warmer
    let warmer = Board::new(sheet.size, |[x, _, _], _| 1.0 / (1.0 + 0.3 * x as f64 / 200.0));
    multigrid.set_matrix(warmer.matrix(to_zero));
    let (found, with_guess) = multigrid.solve(&sources, Some(&cold), TOLERANCE).unwrap();
    let (exact, _) = Multigrid::new(warmer.matrix(to_zero)).unwrap().solve(&sources, None, 1e-12).unwrap();
    assert!(found.iter().zip(&exact).all(|(a, b)| (a - b).abs() < 1e-6 * exact[sheet.count() / 2]));
    assert!(with_guess < steps, "{with_guess} of {steps}");
}

#[test]
fn nothing_flows_without_a_source() {
    let sheet = Board::new([50, 50, 1], |_, _| 1.0);
    let multigrid = Multigrid::new(sheet.matrix(|_| 1.0)).unwrap();
    let (found, steps) = multigrid.solve(&vec![0.0; 2500], None, TOLERANCE).unwrap();
    assert!(steps == 0 && found.iter().all(|&potential| potential == 0.0));
}

/// Several links between the same two, and a network that is too small to need others.
#[test]
fn two_links_side_by_side_add_up() {
    let matrix = Matrix::new([([0, 1], 1.0), ([1, 0], 2.0)].into_iter(), vec![1.0, 0.0]);
    let (found, _) = Multigrid::new(matrix).unwrap().solve(&[0.0, 1.0], None, TOLERANCE).unwrap();
    assert!((found[0] - 1.0).abs() < 1e-9 && (found[1] - 4.0 / 3.0).abs() < 1e-9, "{found:?}");
}

/// So that a board gives the same on every computer.
#[test]
fn it_is_the_same_on_any_number_of_threads() {
    let sheet = Board::new([300, 200, 1], |at, _| 1.0 + (at[0] % 9) as f64);
    let run = |threads: usize| {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
        let sources: Vec<f64> = (0..sheet.count()).map(wavy).collect();
        pool.install(|| Multigrid::new(sheet.matrix(|k| if k == 0 { 1.0 } else { 0.0 })).unwrap().solve(&sources, None, 1e-6).unwrap())
    };
    assert!(run(1) == run(5));
}
