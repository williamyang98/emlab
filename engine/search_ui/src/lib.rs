//! The `Parameter Search` tab, shared by every designer page.
//!
//! A design says what can be searched with [`SearchDesign`], and its page adds names, units and
//! starting values with [`SearchPage`]. [`SearchPanel`] then holds the form, the search and its
//! saved runs. The page still runs the solver, because only it knows how:
//!
//! 1. [`SearchPanel::start`] gives the first config to run.
//! 2. [`SearchPanel::record`] takes its results and gives the next config, until there is none.

mod line;
mod panel;

pub use line::{line_param_label, line_params, line_target_label};
pub use panel::{FreqChoice, SearchAction, SearchLabels, SearchPanel, SearchView};

use rf_math::SearchDesign;

/// How a design's parameters and targets are presented.
pub trait SearchPage: SearchDesign {
    const LABELS: SearchLabels;

    /// Parameters that this config has, in the order to list them.
    fn params(&self) -> Vec<Self::Param>;

    /// Targets that this config has, in the order to list them.
    fn targets(&self) -> Vec<Self::Target>;

    /// Parameter selected when the page opens.
    fn first_param(&self) -> Self::Param;

    fn param_label(&self, param: Self::Param) -> String;

    fn target_label(&self, target: Self::Target) -> &'static str;

    fn target_unit(_target: Self::Target) -> &'static str {
        "Ω"
    }

    fn default_target(&self, target: Self::Target) -> f64;

    fn default_tolerance(target: Self::Target) -> f64;

    /// Initial frequencies to read curves at, or `None` if the solver has no frequencies.
    fn freq_choice(&self) -> Option<FreqChoice> {
        None
    }

    /// Size of the mesh behind some results, such as `120×80`.
    fn grid_label(results: &Self::Results) -> String;
}
