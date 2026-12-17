use crate::ElectrostaticError;

#[derive(Clone, Copy, Debug)]
pub(crate) struct IntervalSpec {
    pub length: f64,
    pub max_step: f64,
    pub min_cells: usize,
}

/// Generates 1D cell widths across sorted `anchors` (`anchors.len() == specs.len() + 1`),
/// honouring each interval's `max_step` and `min_cells` while keeping adjacent cell ratios
/// smoothly bounded by `max_ratio`. The cells next to anchor `k` are no wider than `line_steps[k]`.
pub(crate) fn generate_graded_1d(
    specs: &[IntervalSpec],
    line_steps: &[f64],
    max_ratio: f64,
    axis_label: &'static str,
) -> Result<(Vec<f64>, Vec<usize>), ElectrostaticError> {
    let n_int = specs.len();
    if n_int == 0 {
        return Err(ElectrostaticError::Meshing(format!(
            "{axis_label}: no intervals to grade"
        )));
    }

    // Target interior step for each interval (bounded by interval length / min_cells).
    let mut interval_step: Vec<f64> = specs
        .iter()
        .map(|s| {
            let by_min = s.length / (s.min_cells.max(1) as f64);
            s.max_step.min(by_min)
        })
        .collect();

    // Anchor target step at each boundary between intervals: min of adjacent interval targets.
    let mut anchor_step = vec![f64::INFINITY; n_int + 1];
    anchor_step[0] = interval_step[0];
    anchor_step[n_int] = interval_step[n_int - 1];
    for k in 1..n_int {
        anchor_step[k] = interval_step[k - 1].min(interval_step[k]);
    }
    for (step, &limit) in anchor_step.iter_mut().zip(line_steps) {
        *step = step.min(limit);
    }

    // Propagate anchor step constraints forward and backward so narrow intervals pull down
    // the boundary step of wider neighbours smoothly.
    if max_ratio > 1.0 {
        for k in 0..n_int {
            let max_across = max_step_after_distance(anchor_step[k], specs[k].length, max_ratio);
            if max_across < anchor_step[k + 1] {
                anchor_step[k + 1] = max_across;
            }
        }
        for k in (0..n_int).rev() {
            let max_across =
                max_step_after_distance(anchor_step[k + 1], specs[k].length, max_ratio);
            if max_across < anchor_step[k] {
                anchor_step[k] = max_across;
            }
        }
    } else {
        let global_min = interval_step
            .iter()
            .chain(line_steps)
            .copied()
            .fold(f64::INFINITY, f64::min);
        interval_step.fill(global_min);
        anchor_step.fill(global_min);
    }

    let mut all_widths = Vec::new();
    let mut counts = Vec::with_capacity(n_int);
    for (k, spec) in specs.iter().enumerate() {
        let cells = grade_interval(
            spec.length,
            anchor_step[k],
            anchor_step[k + 1],
            interval_step[k],
            spec.min_cells.max(1),
            max_ratio,
        );
        counts.push(cells.len());
        all_widths.extend(cells);
    }

    Ok((all_widths, counts))
}

/// Largest cell size reachable after spanning `length` starting from `start_step` with geometric
/// growth factor `r > 1`.
fn max_step_after_distance(start_step: f64, length: f64, r: f64) -> f64 {
    if length <= start_step {
        return start_step * r;
    }
    // Sum_{m=0}^{M-1} start * r^m = start * (r^M - 1)/(r - 1) ~ length
    // => start * r^M ~ start + length * (r - 1)
    start_step + length * (r - 1.0)
}

/// Grades a single interval of `length` from `h_left` to `h_right`, capped by `h_max`, with at
/// least `min_cells` cells and adjacent ratio `<= max_ratio`.
fn grade_interval(
    length: f64,
    h_left: f64,
    h_right: f64,
    h_max: f64,
    min_cells: usize,
    max_ratio: f64,
) -> Vec<f64> {
    let h_cap = h_max.min(length / min_cells as f64);
    let hl = h_left.min(h_cap);
    let hr = h_right.min(h_cap);

    if max_ratio <= 1.0 + 1e-9 || (hl >= h_cap * (1.0 - 1e-6) && hr >= h_cap * (1.0 - 1e-6)) {
        let n = ((length / h_cap).ceil() as usize).max(min_cells);
        return vec![length / n as f64; n];
    }

    // Two-sided geometric growth: always advance whichever end currently has the smaller cell.
    let mut left: Vec<f64> = Vec::new();
    let mut right: Vec<f64> = Vec::new();
    let mut sum = 0.0;
    let mut next_l = hl;
    let mut next_r = hr;

    while sum < length || (left.len() + right.len()) < min_cells {
        if next_l <= next_r {
            let step = next_l.min(h_cap);
            left.push(step);
            sum += step;
            next_l = (step * max_ratio).min(h_cap);
        } else {
            let step = next_r.min(h_cap);
            right.push(step);
            sum += step;
            next_r = (step * max_ratio).min(h_cap);
        }
        // Guard against pathological tiny inputs
        if left.len() + right.len() > 100_000 {
            break;
        }
    }

    right.reverse();
    left.extend(right);

    // Rescale uniformly so the sum equals `length` exactly (uniform scaling preserves every
    // adjacent cell ratio).
    let total: f64 = left.iter().sum();
    if total > 0.0 {
        let scale = length / total;
        for w in &mut left {
            *w *= scale;
        }
    }
    left
}
