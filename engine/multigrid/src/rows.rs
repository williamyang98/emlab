//! Sparse matrices row by row, and loops over rows on several threads.

use std::{
    ops::{Add, Mul},
    sync::Arc,
};

use rayon::prelude::*;

/// Rows for one thread at a time. It doesn't depend on how many threads there are, so that sums don't either.
const CHUNK: usize = 8192;

/// Changes each value, by its place. Few are done at once, as waking up threads would take longer.
pub(crate) fn change<T: Send>(values: &mut [T], with: impl Fn(usize, &mut T) + Sync) {
    let chunk = |(chunk, values): (usize, &mut [T])| {
        values.iter_mut().enumerate().for_each(|(k, value)| with(chunk * CHUNK + k, value));
    };
    if values.len() <= CHUNK { chunk((0, values)) } else { values.par_chunks_mut(CHUNK).enumerate().for_each(chunk) }
}

/// Sets each value from its place.
pub(crate) fn fill<T: Send>(out: &mut [T], value: impl Fn(usize) -> T + Sync) {
    change(out, |k, out| *out = value(k));
}

pub(crate) fn collect<T: Send + Clone + Default>(count: usize, value: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let mut out = vec![T::default(); count];
    fill(&mut out, value);
    out
}

/// Adds up a value for each place.
pub(crate) fn sum<const N: usize>(count: usize, value: impl Fn(usize) -> [f64; N] + Sync) -> [f64; N] {
    let add = |a: [f64; N], b: [f64; N]| std::array::from_fn(|k| a[k] + b[k]);
    let chunk = |chunk: usize| (chunk * CHUNK..((chunk + 1) * CHUNK).min(count)).map(&value).fold([0.0; N], add);
    let sums: Vec<[f64; N]> = (0..count.div_ceil(CHUNK)).into_par_iter().map(chunk).collect();
    sums.into_iter().fold([0.0; N], add)
}

/// Where a matrix has entries.
#[derive(Debug)]
pub(crate) struct Places {
    /// Of each row, and where the last one ends.
    pub starts: Vec<u32>,
    pub columns: Vec<u32>,
}

#[derive(Clone, Debug)]
pub(crate) struct Rows<T> {
    pub places: Arc<Places>,
    pub values: Vec<T>,
}

impl<T: Copy + Default + Add<Output = T> + Mul<Output = T>> Rows<T> {
    pub fn count(&self) -> usize {
        self.places.starts.len() - 1
    }

    pub fn row(&self, row: usize) -> impl Iterator<Item = (usize, T)> + Clone + '_ {
        let range = self.places.starts[row] as usize..self.places.starts[row + 1] as usize;
        self.places.columns[range.clone()].iter().map(|&column| column as usize).zip(self.values[range].iter().copied())
    }

    /// A row times a vector.
    pub fn times(&self, row: usize, x: &[T]) -> T {
        self.row(row).fold(T::default(), |sum, (column, value)| sum + value * x[column])
    }
}

impl Rows<f64> {
    /// `add` gets each row with what to call for its entries. Those of the same column are added up, and the columns are in
    /// the order in which they come first.
    pub fn build(rows: usize, columns: usize, add: impl Fn(usize, &mut dyn FnMut(usize, f64)) + Sync) -> Self {
        let chunk = |place_of: &mut Vec<u32>, chunk: usize| {
            place_of.resize(columns, 0);
            let (mut ends, mut at, mut values) = (Vec::with_capacity(CHUNK), Vec::<u32>::new(), Vec::<f64>::new());
            for row in chunk * CHUNK..((chunk + 1) * CHUNK).min(rows) {
                let start = at.len();
                add(row, &mut |column, value| {
                    // Left over from another row unless it points to this column in this row
                    let place = place_of[column] as usize;
                    if place >= start && at.get(place) == Some(&(column as u32)) {
                        values[place] += value;
                    } else {
                        place_of[column] = at.len() as u32;
                        at.push(column as u32);
                        values.push(value);
                    }
                });
                ends.push(at.len() as u32);
            }
            (ends, at, values)
        };
        let chunks: Vec<_> = (0..rows.div_ceil(CHUNK)).into_par_iter().map_init(Vec::new, chunk).collect();
        let entries = chunks.iter().map(|(_, at, _)| at.len()).sum();
        let (mut starts, mut at, mut values) = (Vec::with_capacity(rows + 1), Vec::with_capacity(entries), Vec::with_capacity(entries));
        starts.push(0);
        for (ends, some_at, some_values) in chunks {
            let before = at.len() as u32;
            starts.extend(ends.into_iter().map(|end| before + end));
            at.extend(some_at);
            values.extend(some_values);
        }
        Self { places: Arc::new(Places { starts, columns: at }), values }
    }

    pub fn transposed(&self, columns: usize) -> Self {
        let mut starts = vec![0u32; columns + 1];
        self.places.columns.iter().for_each(|&column| starts[column as usize + 1] += 1);
        (0..columns).for_each(|column| starts[column + 1] += starts[column]);
        let mut next = starts.clone();
        let (mut at, mut values) = (vec![0; self.values.len()], vec![0.0; self.values.len()]);
        for row in 0..self.count() {
            for (column, value) in self.row(row) {
                let place = next[column] as usize;
                next[column] += 1;
                (at[place], values[place]) = (row as u32, value);
            }
        }
        Self { places: Arc::new(Places { starts, columns: at }), values }
    }

    pub fn product(&self, other: &Self, columns: usize) -> Self {
        Self::build(self.count(), columns, |row, add| {
            for (k, a) in self.row(row) {
                other.row(k).for_each(|(column, b)| add(column, a * b));
            }
        })
    }

    pub fn in_single(&self) -> Rows<f32> {
        Rows { places: self.places.clone(), values: collect(self.values.len(), |k| self.values[k] as f32) }
    }
}

/// The conductance matrix of a network, with what flows out of each unknown for its potential.
#[derive(Clone, Debug)]
pub struct Matrix(pub(crate) Rows<f64>);

impl Matrix {
    /// From conductances between two unknowns, and from each to where the potential is 0. Two unknowns can have several
    /// links, but none links to itself.
    pub fn new(links: impl Iterator<Item = ([u32; 2], f64)> + Clone, to_zero: Vec<f64>) -> Self {
        scope::scope!("Matrix::new");
        // The first entry of each row is the diagonal
        let mut starts = vec![1u32; to_zero.len() + 1];
        starts[0] = 0;
        links.clone().flat_map(|(ends, _)| ends).for_each(|end| starts[end as usize + 1] += 1);
        (0..to_zero.len()).for_each(|row| starts[row + 1] += starts[row]);
        let entries = starts[to_zero.len()] as usize;
        let (mut columns, mut values) = (vec![0u32; entries], vec![0.0; entries]);
        let mut next: Vec<u32> = starts[..to_zero.len()].iter().map(|start| start + 1).collect();
        for (row, conductance) in to_zero.into_iter().enumerate() {
            let start = starts[row] as usize;
            (columns[start], values[start]) = (row as u32, conductance);
        }
        for ([a, b], conductance) in links {
            for (row, column) in [(a as usize, b), (b as usize, a)] {
                values[starts[row] as usize] += conductance;
                let place = next[row] as usize;
                next[row] += 1;
                (columns[place], values[place]) = (column, -conductance);
            }
        }
        Self(Rows { places: Arc::new(Places { starts, columns }), values })
    }

    pub fn unknowns(&self) -> usize {
        self.0.count()
    }
}
