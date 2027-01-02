//! What is plotted of the results, and a plot with the target in it.

use antenna_3d::{AntennaConfig, AntennaResults};
use egui::Color32;
use egui_plot::{HLine, HoverPosition, Legend, Line, LineStyle, Plot, PlotPoints, VLine};
use phased_array_3d::{PATTERN_FLOOR_DB, PhasedArrayConfig, PhasedArrayResults, analytical_cuts};
use visualiser_ui::{
    report::{InfoRow, PlotAxis, PlotData, PlotExport, PlotMarker, PlotSeries, PolarPlotData, PolarPlotSeries},
    smith_chart::{SmithChart, SmithPoint},
    ui::{self, Palette},
};

/// An antenna counts as matched below this (dB).
const MATCHED_DB: f64 = -10.0;
/// Where the pattern of the formula peaks until there is a simulated one to put it on.
const DEFAULT_PEAK_DBI: f64 = 12.0;

/// A plot with lines across it.
pub struct MarkedPlot {
    pub data: PlotData,
    pub lines: Vec<PlotMarker>,
}

fn over_frequency(title: &str, y_label: &str, series: Vec<PlotSeries>) -> PlotData {
    PlotData {
        title: title.to_owned(),
        x_label: "Frequency (GHz)".to_owned(),
        y_label: y_label.to_owned(),
        series,
    }
}

fn target_line(config: &AntennaConfig) -> PlotMarker {
    PlotMarker { name: "Target".to_owned(), axis: PlotAxis::X, at: config.target_hz() * 1e-9 }
}

pub fn s11(config: &AntennaConfig, results: &AntennaResults) -> MarkedPlot {
    let points = results.freqs_hz.iter().zip(results.s11_db()).map(|(f, db)| [f * 1e-9, db]).collect();
    let matched = PlotMarker { name: "Matched below".to_owned(), axis: PlotAxis::Y, at: MATCHED_DB };
    let series = vec![PlotSeries::solid("S11", points)];
    MarkedPlot { data: over_frequency("S11", "S11 (dB)", series), lines: vec![matched, target_line(config)] }
}

pub fn impedance(config: &AntennaConfig, results: &AntennaResults) -> MarkedPlot {
    let part = |of: fn(&AntennaResults, usize) -> f64| {
        (0..results.freqs_hz.len()).map(|i| [results.freqs_hz[i] * 1e-9, of(results, i)]).collect()
    };
    let series = vec![
        PlotSeries::solid("Resistance R", part(|r, i| r.z_in_ohms[i].re)),
        PlotSeries::solid("Reactance X", part(|r, i| r.z_in_ohms[i].im)),
    ];
    let port = PlotMarker { name: "Port".to_owned(), axis: PlotAxis::Y, at: config.z_ref_ohms() };
    MarkedPlot { data: over_frequency("Impedance", "Impedance (Ω)", series), lines: vec![port, target_line(config)] }
}

pub fn port_voltage(results: &AntennaResults) -> MarkedPlot {
    let dt_ns = results.mesh.dt_s * 1e9;
    let points = results.port_voltage_v.iter().enumerate().map(|(step, v)| [step as f64 * dt_ns, *v]).collect();
    let data = PlotData {
        title: "Port voltage".to_owned(),
        x_label: "Time (ns)".to_owned(),
        y_label: "Voltage (V)".to_owned(),
        series: vec![PlotSeries::solid("Voltage", points)],
    };
    MarkedPlot { data, lines: Vec::new() }
}

pub fn smith(config: &AntennaConfig, results: &AntennaResults) -> SmithChart {
    let values = results.freqs_hz.iter().zip(&results.s11).zip(&results.z_in_ohms);
    let points = values.map(|((&freq_hz, s11), z)| SmithPoint { freq_hz, s11: [s11.re, s11.im], z_ohms: [z.re, z.im] });
    SmithChart {
        title: "Smith chart".to_owned(),
        z_ref_ohms: config.z_ref_ohms(),
        points: points.collect(),
        marked_hz: Some(config.target_hz()),
    }
}

/// The elevation and the azimuth of the beam, each with the formula for patches over an endless ground. Before there
/// are results, only that.
pub fn array_patterns(config: &PhasedArrayConfig, results: Option<&PhasedArrayResults>) -> [PolarPlotData; 2] {
    const SAMPLES: usize = 181;
    let points = |angles: &[f64], dbi: &[f64]| angles.iter().zip(dbi).map(|(&a, &d)| [a, d]).collect::<Vec<_>>();
    let peak_dbi = results.map_or(DEFAULT_PEAK_DBI, |r| r.d_max_dbi);
    let (elevation, azimuth) = match results {
        Some(r) => (points(&r.elevation_deg, &r.elevation_ref_dbi), points(&r.azimuth_deg, &r.azimuth_ref_dbi)),
        None => analytical_cuts(config, SAMPLES, peak_dbi),
    };
    let plot = |title: String, simulated: Option<Vec<[f64; 2]>>, formula: Vec<[f64; 2]>| PolarPlotData {
        title,
        unit_label: "dBi".to_owned(),
        floor_db: PATTERN_FLOOR_DB,
        ceil_db: Some((peak_dbi + 3.0).ceil()),
        series: (simulated.into_iter().map(|points| PolarPlotSeries::solid("3D", points)))
            .chain([PolarPlotSeries::dashed("Formula", formula)])
            .collect(),
    };
    [
        plot(
            format!("Elevation (φ = {:.0}°)", config.steer_phi_deg),
            results.map(PhasedArrayResults::full_elevation_cut),
            elevation,
        ),
        plot(
            format!("Azimuth (θ = {:.0}°)", config.azimuth_cut_theta_deg()),
            results.map(|r| points(&r.azimuth_deg, &r.azimuth_dbi)),
            azimuth,
        ),
    ]
}

/// Draws `plot` as high as `height`, in the colours of `color_of`. `context` says what it is of, for a copy of its data.
pub fn marked_plot_ui(
    ui: &mut egui::Ui,
    id: &str,
    plot: &MarkedPlot,
    height: f32,
    color_of: impl Fn(usize) -> Color32,
    context: &[InfoRow],
) {
    let MarkedPlot { data, lines } = plot;
    let pal = Palette::of_ui(ui);
    let (x_label, y_label) = (data.x_label.clone(), data.y_label.clone());
    let mut shown = Plot::new((id, data.title.as_str()))
        .grid_color(pal.plot_axis)
        .height(height)
        .allow_scroll(false)
        .x_axis_label(&data.x_label)
        .y_axis_label(&data.y_label)
        .label_formatter(move |hover| match hover {
            HoverPosition::NearDataPoint { plot_name, position, .. } => {
                Some(format!("{plot_name}\n{x_label}: {:.3}\n{y_label}: {:.2}", position.x, position.y))
            }
            HoverPosition::Elsewhere { .. } => None,
        });
    if data.series.len() > 1 {
        shown = shown.legend(Legend::default());
    }
    let shown = shown.show(ui, |plot_ui| {
        for line in lines {
            let (style, color) = (LineStyle::dashed_dense(), pal.text_muted);
            match line.axis {
                PlotAxis::X => plot_ui.vline(VLine::new("", line.at).width(1.2).style(style).color(color).allow_hover(false)),
                PlotAxis::Y => plot_ui.hline(HLine::new("", line.at).width(1.2).style(style).color(color).allow_hover(false)),
            }
        }
        for (i, series) in data.series.iter().enumerate() {
            let points = PlotPoints::from(series.points.clone());
            plot_ui.line(Line::new(&series.name, points).width(2.0).color(color_of(i)));
        }
    });
    ui::copy_data_button(ui, &shown, &data.title, || PlotExport {
        context: context.to_vec(),
        lines: lines.clone(),
        ..data.clone().into()
    });
}
