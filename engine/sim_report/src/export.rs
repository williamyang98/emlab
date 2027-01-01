//! What a plot shows, to use it outside the app: with its helper lines, its sections and what it is of.
//!
//! JSON has everything, for a script. The others are made from the same data: a table for a spreadsheet, and text for a
//! chat, which has the numbers that sum the plot up before any points.
//!
//! @design(assistant#using-it)

use std::ops::RangeInclusive;

use serde::{Serialize, Serializer};

use crate::{InfoRow, PlotData, PlotSeries, PolarPlotData};

/// Of the JSON. Increase it when a script that reads the last one would no longer work.
const JSON_VERSION: u32 = 1;
/// The most points of a curve in [`PlotExport::to_details_text`], and how many it is meant to have in all.
const POINTS_IN_TEXT: (usize, usize) = (200, 1000);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum PlotAxis {
    X,
    Y,
}

/// A straight line across the plot, such as the target.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct PlotMarker {
    pub name: String,
    /// The axis that `at` is on: a line at a value of y goes from left to right.
    pub axis: PlotAxis,
    pub at: f64,
}

/// A shaded area across the plot, such as the tolerance of the target.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct PlotBand {
    pub name: String,
    pub axis: PlotAxis,
    pub from: f64,
    pub to: f64,
}

/// A named part of a curve, such as the barrel of a via in a TDR, with its y values.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct PlotSection {
    pub curve: String,
    pub name: String,
    pub from: f64,
    pub to: f64,
    pub min: f64,
    pub mean: f64,
    pub max: f64,
    pub std: f64,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct PlotExport {
    pub title: String,
    pub x_label: String,
    pub y_label: String,
    /// What was solved, how, and whether that is still the design. The label of a row can also be the name of a curve, to
    /// say more about it.
    pub context: Vec<InfoRow>,
    /// The lowest and highest x, and the same for y, that are in view.
    pub shown: Option<[[f64; 2]; 2]>,
    pub curves: Vec<PlotSeries>,
    pub lines: Vec<PlotMarker>,
    pub bands: Vec<PlotBand>,
    pub sections: Vec<PlotSection>,
}

impl From<PlotData> for PlotExport {
    fn from(plot: PlotData) -> Self {
        let PlotData { title, x_label, y_label, series } = plot;
        Self { title, x_label, y_label, curves: series, ..Self::default() }
    }
}

impl From<PolarPlotData> for PlotExport {
    fn from(plot: PolarPlotData) -> Self {
        let curve = |one: crate::PolarPlotSeries| PlotSeries {
            name: one.name,
            points: one.points_deg_dbi,
            dashed: one.dashed,
        };
        Self {
            title: plot.title,
            x_label: "Angle (°)".to_owned(),
            y_label: plot.unit_label,
            curves: plot.series.into_iter().map(curve).collect(),
            ..Self::default()
        }
    }
}

impl PlotExport {
    /// Everything, with all digits. A value that isn't a number is `null`.
    pub fn to_json(&self) -> String {
        #[derive(Serialize)]
        struct Axis<'a> {
            label: &'a str,
            #[serde(skip_serializing_if = "Option::is_none")]
            shown: Option<[f64; 2]>,
        }
        #[derive(Serialize)]
        struct Curve<'a> {
            name: &'a str,
            x: Vec<f64>,
            y: Vec<f64>,
        }
        #[derive(Serialize)]
        struct Json<'a> {
            format: &'a str,
            version: u32,
            title: &'a str,
            #[serde(serialize_with = "as_map")]
            context: &'a [InfoRow],
            x: Axis<'a>,
            y: Axis<'a>,
            curves: Vec<Curve<'a>>,
            lines: &'a [PlotMarker],
            bands: &'a [PlotBand],
            sections: &'a [PlotSection],
        }
        fn as_map<S: Serializer>(rows: &[InfoRow], serializer: S) -> Result<S::Ok, S::Error> {
            serializer.collect_map(rows.iter().map(|row| (&row.label, &row.value)))
        }

        let axis = |label, i: usize| Axis { label, shown: self.shown.map(|shown| shown[i]) };
        fn curve(PlotSeries { name, points, .. }: &PlotSeries) -> Curve<'_> {
            let [x, y] = [0, 1].map(|i| points.iter().map(|point| point[i]).collect());
            Curve { name, x, y }
        }
        let json = Json {
            format: "impedance-lab-plot",
            version: JSON_VERSION,
            title: &self.title,
            context: &self.context,
            x: axis(&self.x_label, 0),
            y: axis(&self.y_label, 1),
            curves: self.curves.iter().map(curve).collect(),
            lines: &self.lines,
            bands: &self.bands,
            sections: &self.sections,
        };
        serde_json::to_string(&json).expect("only text and numbers")
    }

    /// The points as a table to paste into a spreadsheet, with tabs between the columns. Each curve has a column, and
    /// those with the same x values share the one for x.
    pub fn to_table_text(&self) -> String {
        let mut groups: Vec<Vec<&PlotSeries>> = Vec::new();
        for curve in self.curves.iter().filter(|curve| !curve.points.is_empty()) {
            let xs = |curve: &PlotSeries| curve.points.iter().map(|point| point[0]).collect::<Vec<_>>();
            match groups.iter_mut().find(|group| xs(group[0]) == xs(curve)) {
                Some(group) => group.push(curve),
                None => groups.push(vec![curve]),
            }
        }

        let titles = groups.iter().flat_map(|group| {
            std::iter::once(self.x_label.clone()).chain(group.iter().map(|curve| self.y_title(curve)))
        });
        let mut text = row(titles);
        let rows = groups.iter().map(|group| group[0].points.len()).max().unwrap_or(0);
        for i in 0..rows {
            text += &row(groups.iter().flat_map(|group| {
                let cell = move |curve: &PlotSeries, axis: usize| {
                    curve.points.get(i).map_or_else(String::new, |point| number(point[axis], 10))
                };
                std::iter::once(cell(group[0], 0)).chain(group.iter().map(move |curve| cell(curve, 1)))
            }));
        }
        text
    }

    /// What the plot shows, without its points: short enough for a small language model.
    pub fn to_summary_text(&self) -> String {
        let mut text = format!("{}\n", self.title);
        for InfoRow { label, value } in &self.context {
            text += &format!("{label}: {value}\n");
        }
        for (axis, label, i) in [("x", &self.x_label, 0), ("y", &self.y_label, 1)] {
            let shown = self.shown.map(|shown| shown[i].map(short));
            let shown = shown.map(|[from, to]| format!(", in view from {from} to {to}"));
            text += &format!("{axis}: {label}{}\n", shown.unwrap_or_default());
        }

        let mut table = |title: &str, columns: &[&str], rows: Vec<Vec<String>>| {
            if !rows.is_empty() {
                text += &format!("\n{title}\n{}", row(columns.iter().map(|&column| column.to_owned())));
                text.extend(rows.into_iter().map(row));
            }
        };
        let curves = self.curves.iter().map(|curve| {
            let points = numbers(&curve.points);
            let mut cells = vec![curve.name.clone(), curve.points.len().to_string()];
            let by = |axis: usize| move |a: &&[f64; 2], b: &&[f64; 2]| a[axis].total_cmp(&b[axis]);
            let ends = [points.iter().min_by(by(0)), points.iter().max_by(by(0))];
            cells.extend(ends.map(|point| point.map_or_else(String::new, |point| short(point[0]))));
            for point in [points.iter().min_by(by(1)), points.iter().max_by(by(1))] {
                let [x, y] = point.map_or_else(Default::default, |point| point.map(short));
                cells.extend([y, x]);
            }
            cells
        });
        let columns = ["Curve", "Points", "x from", "to", "Lowest y", "at x", "Highest y", "at x"];
        table("Curves", &columns, curves.collect());
        let name = |axis: PlotAxis| if axis == PlotAxis::X { "x" } else { "y" };
        let lines = self.lines.iter().map(|line| vec![line.name.clone(), name(line.axis).to_owned(), short(line.at)]);
        table("Lines", &["Line", "Axis", "At"], lines.collect());
        let bands = self.bands.iter().map(|band| {
            vec![band.name.clone(), name(band.axis).to_owned(), short(band.from), short(band.to)]
        });
        table("Shaded", &["Name", "Axis", "From", "To"], bands.collect());
        let sections = self.sections.iter().map(|section| {
            let values = [section.from, section.to, section.min, section.mean, section.max, section.std].map(short);
            [section.curve.clone(), section.name.clone()].into_iter().chain(values).collect()
        });
        let columns = ["Curve", "Section", "x from", "to", "Lowest y", "Mean y", "Highest y", "Std"];
        table("Sections", &columns, sections.collect());
        text
    }

    /// The points of the curve called `name` within `x`, as a small table. Of more than `most` it only has some, with the
    /// highest and lowest of each stretch, so that no spike is lost. `None` without such a curve.
    pub fn points_text(&self, name: &str, x: RangeInclusive<f64>, most: usize) -> Option<String> {
        let curve = self.curves.iter().find(|curve| curve.name == name)?;
        Some(self.points_of(curve, x, most))
    }

    fn points_of(&self, curve: &PlotSeries, x: RangeInclusive<f64>, most: usize) -> String {
        let mut points = numbers(&curve.points);
        points.retain(|point| x.contains(&point[0]));
        let kept = thinned(&points, most);
        let count = if kept.len() < points.len() {
            format!("{} of {} points, with the highest and lowest of each stretch", kept.len(), points.len())
        } else {
            format!("{} points", points.len())
        };
        let mut text = format!("{}: {count}\n", curve.name);
        text += &row([self.x_label.clone(), self.y_label.clone()]);
        text.extend(kept.into_iter().map(|point| row(point.map(short))));
        text
    }

    /// The summary, and some points of every curve.
    pub fn to_details_text(&self) -> String {
        let (most, in_all) = POINTS_IN_TEXT;
        let most = (in_all / self.curves.len().max(1)).clamp(20, most);
        let mut text = self.to_summary_text();
        for curve in self.curves.iter().filter(|curve| !curve.points.is_empty()) {
            text.push('\n');
            text += &self.points_of(curve, f64::NEG_INFINITY..=f64::INFINITY, most);
        }
        text
    }

    fn y_title(&self, curve: &PlotSeries) -> String {
        match (curve.name.as_str(), self.y_label.as_str()) {
            ("", label) => label.to_owned(),
            (name, "") => name.to_owned(),
            (name, label) => format!("{name}: {label}"),
        }
    }
}

/// A line of a table, whose cells can't break it.
fn row(cells: impl IntoIterator<Item = String>) -> String {
    let cells = cells.into_iter().map(|cell| cell.replace(['\t', '\n', '\r'], " "));
    cells.collect::<Vec<_>>().join("\t") + "\n"
}

/// The points without the holes of the curve.
fn numbers(points: &[[f64; 2]]) -> Vec<[f64; 2]> {
    points.iter().copied().filter(|point| point.iter().all(|value| value.is_finite())).collect()
}

/// At most `most` of `points`, and never less than four of more than that: the two ends, and the lowest and highest of
/// each stretch between them.
fn thinned(points: &[[f64; 2]], most: usize) -> Vec<[f64; 2]> {
    let [first, inner @ .., last] = points else { return points.to_vec() };
    if points.len() <= most {
        return points.to_vec();
    }
    let stretches = (most.saturating_sub(2) / 2).max(1);
    let mut kept = vec![*first];
    for stretch in inner.chunks(inner.len().div_ceil(stretches)) {
        let by_y = |a: &usize, b: &usize| stretch[*a][1].total_cmp(&stretch[*b][1]);
        let indices = 0..stretch.len();
        let [low, high] = [indices.clone().min_by(by_y), indices.max_by(by_y)].map(Option::unwrap_or_default);
        kept.push(stretch[low.min(high)]);
        if low != high {
            kept.push(stretch[low.max(high)]);
        }
    }
    kept.push(*last);
    kept
}

/// For somebody who reads it.
fn short(value: f64) -> String {
    number(value, 6)
}

/// To some digits, which also hides what is only from rounding, such as in 0.30000000000000004. Empty if it is none.
fn number(value: f64, digits: usize) -> String {
    if !value.is_finite() {
        return String::new();
    }
    let rounded = format!("{value:.*e}", digits.saturating_sub(1));
    rounded.parse::<f64>().unwrap_or(value).to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::PolarPlotSeries;

    fn plot(curves: Vec<PlotSeries>) -> PlotExport {
        let [title, x_label, y_label] = ["Impedance", "f (GHz)", "Z0 (Ω)"].map(str::to_owned);
        PlotExport { title, x_label, y_label, curves, ..PlotExport::default() }
    }

    fn tdr() -> PlotExport {
        PlotExport {
            context: vec![InfoRow::new("3D", "cells of 0.2 mm")],
            shown: Some([[0.0, 4.0], [40.0, 60.0]]),
            lines: vec![PlotMarker { name: "Target".to_owned(), axis: PlotAxis::Y, at: 50.0 }],
            bands: vec![PlotBand { name: "Via".to_owned(), axis: PlotAxis::X, from: 1.0, to: 2.5 }],
            sections: vec![PlotSection {
                curve: "3D".to_owned(),
                name: "Barrel".to_owned(),
                from: 1.0,
                to: 2.5,
                min: 45.25,
                mean: 48.0,
                max: 51.0,
                std: 1.5,
            }],
            ..plot(vec![PlotSeries::solid("3D", vec![[1.0, 45.25], [2.0, 51.0], [3.0, f64::NAN]])])
        }
    }

    #[test]
    fn curves_with_the_same_x_values_share_their_column() {
        let text = plot(vec![
            PlotSeries::solid("3D", vec![[1.0, 50.5], [2.0, 51.0], [3.0, 52.0]]),
            PlotSeries::dashed("2D", vec![[1.0, 50.0], [3.0, 50.0]]),
            PlotSeries::solid("Old", vec![[1.0, 60.0], [2.0, 61.0], [3.0, 62.0]]),
            PlotSeries::solid("Not there yet", Vec::new()),
        ])
        .to_table_text();
        let expected = "f (GHz)\t3D: Z0 (Ω)\tOld: Z0 (Ω)\tf (GHz)\t2D: Z0 (Ω)\n\
                        1\t50.5\t60\t1\t50\n\
                        2\t51\t61\t3\t50\n\
                        3\t52\t62\t\t\n";
        assert_eq!(text, expected);
    }

    #[test]
    fn a_table_has_no_rounding_errors_holes_or_broken_columns() {
        let text = plot(vec![PlotSeries::solid("a\tb", vec![[0.1 + 0.2, f64::NAN], [1.5e-12, -0.25]])]).to_table_text();
        assert_eq!(text, "f (GHz)\ta b: Z0 (Ω)\n0.3\t\n0.0000000000015\t-0.25\n");
        assert_eq!(plot(Vec::new()).to_table_text(), "\n");
    }

    #[test]
    fn a_polar_plot_is_a_table_over_its_angle() {
        let plot = PolarPlotData {
            title: "Elevation".to_owned(),
            unit_label: "dBi".to_owned(),
            floor_db: -30.0,
            ceil_db: None,
            series: vec![PolarPlotSeries::solid("", vec![[-90.0, 1.0], [0.0, 7.5]])],
        };
        assert_eq!(PlotExport::from(plot).to_table_text(), "Angle (°)\tdBi\n-90\t1\n0\t7.5\n");
    }

    /// The docs of `em_lab` read it with these names.
    #[test]
    fn json_has_everything() {
        let expected = include_str!("../tests/plot.json");
        assert_eq!(tdr().to_json(), expected.trim_end());
    }

    #[test]
    fn a_summary_says_what_is_in_the_plot() {
        let expected = "Impedance\n\
                        3D: cells of 0.2 mm\n\
                        x: f (GHz), in view from 0 to 4\n\
                        y: Z0 (Ω), in view from 40 to 60\n\
                        \n\
                        Curves\n\
                        Curve\tPoints\tx from\tto\tLowest y\tat x\tHighest y\tat x\n\
                        3D\t3\t1\t2\t45.25\t1\t51\t2\n\
                        \n\
                        Lines\n\
                        Line\tAxis\tAt\n\
                        Target\ty\t50\n\
                        \n\
                        Shaded\n\
                        Name\tAxis\tFrom\tTo\n\
                        Via\tx\t1\t2.5\n\
                        \n\
                        Sections\n\
                        Curve\tSection\tx from\tto\tLowest y\tMean y\tHighest y\tStd\n\
                        3D\tBarrel\t1\t2.5\t45.25\t48\t51\t1.5\n";
        assert_eq!(tdr().to_summary_text(), expected);
        let points = "\n3D: 2 points\nf (GHz)\tZ0 (Ω)\n1\t45.25\n2\t51\n";
        assert_eq!(tdr().to_details_text(), format!("{expected}{points}"));
    }

    #[test]
    fn few_points_still_have_every_spike() {
        let mut points: Vec<_> = (0..1000).map(|i| [f64::from(i), 50.0]).collect();
        (points[333][1], points[700][1]) = (90.0, 10.0);
        let plot = plot(vec![PlotSeries::solid("3D", points)]);
        let all = f64::NEG_INFINITY..=f64::INFINITY;
        let text = plot.points_text("3D", all.clone(), 20).unwrap();
        let rows: Vec<&str> = text.lines().skip(2).collect();
        assert!(rows.len() <= 20, "{text}");
        for row in ["0\t50", "333\t90", "700\t10", "999\t50"] {
            assert!(rows.contains(&row), "{row} in {text}");
        }
        assert!(text.starts_with(&format!("3D: {} of 1000 points", rows.len())), "{text}");
        let text = plot.points_text("3D", 332.5..=334.0, 20).unwrap();
        assert_eq!(text, "3D: 2 points\nf (GHz)\tZ0 (Ω)\n333\t90\n334\t50\n");
        assert_eq!(plot.points_text("2D", all, 20), None);
    }
}
