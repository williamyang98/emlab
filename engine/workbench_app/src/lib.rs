//! Multi-page host application (`workbench_app`) consolidating `page_*` crates
//! for both native desktop (`eframe::run_native`) and browser WebGPU/WASM (`eframe::WebRunner`).

pub mod app;
pub mod header;
#[cfg(target_arch = "wasm32")]
pub mod web;

/// Everything that a Web Worker can be asked to do. The page and its workers both call this first.
///
/// @design(web_workers#in-the-code)
pub fn register_jobs() {
    board_power::register_jobs();
    job_pool::register::<electrostatic_2d::SolveJob>();
    job_pool::register::<planar_mom::PlanarLine>();
    job_pool::register::<planar_mom::HatchPart>();
    pcb_import::register_jobs();
    test_catalog::register_jobs();
    via_3d::register_jobs();
}

#[cfg(test)]
mod tests {
    /// Without it, the job only fails in the browser. Add new kinds of jobs to `register_jobs`.
    #[test]
    fn web_workers_know_every_job() {
        super::register_jobs();
        let expected = [
            "2D solve",
            "Hatched planes",
            "Part of hatched planes",
            "find what a current does to a board",
            "heat a trace of a test",
            "measure what the sizes of a via do",
            "plan a trace",
            "prepare the via optimiser",
            "solve a cut",
            "solve a cut of a via",
            "solve a pad, branch or gap",
            "solve a test on one thread",
            "solve a via's trace",
            "solve the coupling at a via",
            "split the copper of a board into cells",
        ];
        assert_eq!(job_pool::registered(), expected);
    }
}
