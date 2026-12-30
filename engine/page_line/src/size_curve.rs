//! What 2D gives over a range of one size. Draws nothing.

use electrostatic_2d::RunningSolve2d;
use line_design::LineConfig;
use rf_math::LineParam;
use transmission_line_2d::{Line2d, LineNumbers, LineResults2d};

/// Solves in a curve. One more than a power of two, so that each can be halfway between those before.
const POINTS: usize = 33;
/// So that the design itself doesn't wait behind all of them.
const MAX_RUNNING: usize = 4;

/// The curve of one design and size. A change of the range only solves what is missing.
#[derive(Default)]
pub struct SizeCurve {
    of: Option<(LineConfig, LineParam)>,
    /// By size, in order. `Err` where the line can't be made.
    points: Vec<(f64, Result<LineNumbers, String>)>,
    running: Vec<(f64, RunningSolve2d<LineResults2d>)>,
}

/// The sizes of a curve in the order that they are solved in, so that its shape shows early. Lengths are closer
/// together where they are small, as more changes there.
fn sizes(param: LineParam, (from, to): (f64, f64)) -> impl Iterator<Item = f64> {
    let last = POINTS - 1;
    let halves = std::iter::successors(Some(last), |step| Some(step / 2)).take_while(|&step| step > 0);
    let order = [0, last].into_iter().chain(halves.skip(1).flat_map(move |step| (step..last).step_by(2 * step)));
    order.map(move |i| {
        let share = i as f64 / last as f64;
        if param.is_length() { from * (to / from).powf(share) } else { from + share * (to - from) }
    })
}

fn is_near(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-6 * a.abs().max(b.abs())
}

impl SizeCurve {
    /// To be called in every frame that shows the curve. `on_progress` is called when there is more of it.
    pub fn follow(
        &mut self,
        design: &LineConfig,
        param: LineParam,
        range: (f64, f64),
        on_progress: impl Fn() + Clone + Send + 'static,
    ) {
        let at = |line: &LineConfig, size: f64| {
            let mut line = line.clone();
            line.set_param(param, size);
            line
        };
        let is_same =
            |(line, of): &(LineConfig, LineParam)| *of == param && at(line, 1e-3).is_same_in_2d(&at(design, 1e-3));
        if !self.of.as_ref().is_some_and(is_same) {
            *self = Self { of: Some((design.clone(), param)), ..Self::default() };
        }

        let mut solved = Vec::new();
        self.running.retain_mut(|(size, solve)| {
            let Some(results) = solve.poll() else { return true };
            solved.push((*size, results.map(|results| LineNumbers::from(&results))));
            false
        });
        for (size, numbers) in solved {
            self.insert(size, numbers);
        }
        for size in sizes(param, range) {
            if self.running.len() >= MAX_RUNNING {
                break;
            }
            let is_running = self.running.iter().any(|&(other, _)| is_near(size, other));
            if is_running || self.points.iter().any(|&(other, _)| is_near(size, other)) {
                continue;
            }
            match Line2d(at(design, size)).prepare() {
                Ok(solve) => self.running.push((size, solve.start(on_progress.clone()))),
                Err(why) => self.insert(size, Err(why)),
            }
        }
    }

    fn insert(&mut self, size: f64, numbers: Result<LineNumbers, String>) {
        let place = self.points.partition_point(|&(other, _)| other < size);
        self.points.insert(place, (size, numbers));
    }

    pub fn is_running(&self) -> bool {
        !self.running.is_empty()
    }

    /// The size and what `read` gives there, for what is solved in `range`.
    pub fn points(&self, range: (f64, f64), read: impl Fn(&LineNumbers) -> Option<f64>) -> Vec<[f64; 2]> {
        let slack = 1e-6 * range.1.abs();
        let inside = |size: f64| size >= range.0 - slack && size <= range.1 + slack;
        let points = self.points.iter().filter(|&&(size, _)| inside(size));
        points.filter_map(|(size, numbers)| Some([*size, read(numbers.as_ref().ok()?)?])).collect()
    }

    /// Why there is no curve, if the line can't be made with any of the sizes.
    pub fn error(&self) -> Option<&str> {
        let mut errors = self.points.iter().map(|(_, numbers)| numbers.as_ref().err());
        let first = errors.next()??;
        errors.all(|error| error.is_some()).then_some(first.as_str())
    }
}

/// The sizes at which `points` pass through `value`.
pub fn crossings(points: &[[f64; 2]], value: f64) -> Vec<f64> {
    let between = |pair: &[[f64; 2]]| {
        let [[x0, y0], [x1, y1]] = [pair[0], pair[1]];
        let passes = (y0 <= value && value < y1) || (y1 < value && value <= y0);
        passes.then(|| x0 + (value - y0) / (y1 - y0) * (x1 - x0))
    };
    let mut found: Vec<f64> = points.windows(2).filter_map(between).collect();
    // The end of the last piece belongs to no other
    if let Some(&[x, y]) = points.last()
        && y == value
    {
        found.push(x);
    }
    found
}

#[cfg(test)]
mod tests {
    use rf_math::LineTarget;

    use super::*;

    #[test]
    fn the_sizes_go_from_coarse_to_fine_without_repeating() {
        let order: Vec<f64> = sizes(LineParam::LayerEpsilonR(1), (0.0, 32.0)).collect();
        assert_eq!(order[..5], [0.0, 32.0, 16.0, 8.0, 24.0]);
        let mut sorted = order.clone();
        sorted.sort_by(f64::total_cmp);
        assert_eq!(sorted, (0..POINTS).map(|i| i as f64).collect::<Vec<_>>());
    }

    #[test]
    fn a_curve_can_pass_through_the_target_more_than_once() {
        let points = [[0.0, 1.0], [1.0, 3.0], [2.0, 1.0], [3.0, 2.0]];
        assert_eq!(crossings(&points, 2.0), [0.5, 1.5, 3.0]);
        assert_eq!(crossings(&points, 3.0), [1.0]);
        assert!(crossings(&points, 4.0).is_empty() && crossings(&[], 1.0).is_empty());
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn a_curve_agrees_with_a_solve_and_keeps_its_points_with_another_range() {
        let line = LineConfig::default();
        let mut curve = SizeCurve::default();
        let finish = |curve: &mut SizeCurve, line: &LineConfig, range| loop {
            curve.follow(line, LineParam::TraceWidth, range, || ());
            if !curve.is_running() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        };
        let range = (0.5e-3, 3e-3);
        let z0 = |numbers: &LineNumbers| LineTarget::Z0.read(&numbers.modes);
        finish(&mut curve, &line, range);
        let points = curve.points(range, z0);
        assert_eq!(points.len(), POINTS);
        assert!(points.windows(2).all(|pair| pair[1][0] > pair[0][0] && pair[1][1] < pair[0][1]), "{points:?}");
        let [width_m] = crossings(&points, 50.0)[..] else { panic!("{points:?}") };
        let mut found = line.clone();
        found.set_param(LineParam::TraceWidth, width_m);
        let solved = Line2d(found.clone()).solve().unwrap().modes().single.unwrap().z0_ohms;
        assert!((solved - 50.0).abs() < 0.2, "{solved}");

        // The size of the design isn't part of the curve
        curve.follow(&found, LineParam::TraceWidth, range, || ());
        assert!(!curve.is_running());
        finish(&mut curve, &line, (0.5e-3, 2e-3));
        assert!(curve.points(range, z0).len() > POINTS);
        // Nor is how rough the copper is
        found.copper_roughness_m = Some(2e-6);
        curve.follow(&found, LineParam::TraceWidth, range, || ());
        assert!(curve.points(range, z0).len() > POINTS && !curve.is_running());
        let mut other = line.clone();
        other.set_param(LineParam::LayerEpsilonR(1), 3.0);
        curve.follow(&other, LineParam::TraceWidth, range, || ());
        assert!(curve.points(range, z0).is_empty(), "of another line");
    }
}
