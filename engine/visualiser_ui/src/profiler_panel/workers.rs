//! What the threads or Web Workers of the [`job_pool`] are doing.

use egui::Ui;
use gpu_common::memory::byte_label;
use job_pool::{JobStats, PoolStatus, WorkerState};

use super::{memory::table, time_label};
use crate::ui::Palette;

pub(super) fn workers_ui(ui: &mut Ui, status: &PoolStatus) {
    let palette = Palette::of_ui(ui);
    let n_running = status.workers.iter().filter(|worker| matches!(worker.state, WorkerState::Running(_))).count();
    ui.horizontal_wrapped(|ui| {
        ui.label(format!(
            "{} of at most {} workers, {n_running} running, {} jobs waiting",
            status.workers.len(),
            status.max_workers,
            status.waiting,
        ));
        if status.crashed > 0 {
            ui.colored_label(palette.fail, format!("Crashed jobs: {}", status.crashed));
        }
        if status.replaced > 0 {
            ui.colored_label(palette.warn, format!("Replaced workers: {}", status.replaced))
                .on_hover_text("Ended because their job crashed, or was stopped and still ran");
        }
    });
    if let Some(trouble) = &status.trouble {
        ui.colored_label(palette.warn, trouble);
    }
    ui.add_space(6.0);
    table_of_workers(ui, status);
    if !status.jobs.is_empty() {
        ui.add_space(6.0);
        table_of_jobs(ui, &status.jobs);
    }
}

/// What was done since the start of the app. When each job ran is in the timeline.
fn table_of_jobs(ui: &mut Ui, jobs: &[JobStats]) {
    table(ui, "jobs", &["Job", "Done", "Mean wait", "Mean time", "Longest"], |ui| {
        for job in jobs {
            let mean = |all_s: f64| time_label(1e9 * all_s / job.done.max(1) as f64);
            ui.label(job.name);
            ui.label(job.done.to_string());
            ui.label(mean(job.waited_s));
            ui.label(mean(job.ran_s));
            ui.label(time_label(1e9 * job.longest_s));
            ui.end_row();
        }
    });
}

fn table_of_workers(ui: &mut Ui, status: &PoolStatus) {
    if status.workers.is_empty() {
        ui.weak(if status.max_workers == 0 {
            "Jobs run on the app's own thread, until the page is loaded again."
        } else {
            "No worker is running. They start when there is something to do."
        });
        return;
    }
    let has_memory = status.workers.iter().any(|worker| worker.memory.is_some());
    let mut headers = vec!["Worker", "State", "Since", "Jobs done"];
    if has_memory {
        headers.extend(["Heap", "Peak of last job"]);
    }
    table(ui, "workers", &headers, |ui| {
        for worker in &status.workers {
            ui.label(worker.id.to_string());
            match worker.state {
                WorkerState::Starting => ui.weak("starting"),
                WorkerState::Idle => ui.weak("idle"),
                WorkerState::Running(job) => ui.label(job),
            };
            ui.label(time_label(1e9 * worker.since_s));
            ui.label(worker.jobs_done.to_string());
            if let Some(memory) = &worker.memory {
                ui.label(byte_label(memory.heap_bytes));
                ui.label(byte_label(memory.peak_bytes));
            }
            ui.end_row();
        }
    });
}

#[cfg(test)]
mod tests {
    use egui_kittest::{Harness, kittest::Queryable as _};
    use job_pool::{WorkerMemory, WorkerStatus};

    use super::*;

    #[test]
    fn it_shows_each_worker_and_what_went_wrong() {
        let worker = |id, state, memory| WorkerStatus { id, state, since_s: 1.5, jobs_done: 7, memory };
        let memory = WorkerMemory { heap_bytes: 94_000_000, peak_bytes: 60_000_000, scopes: Vec::new() };
        let status = PoolStatus {
            workers: vec![
                worker(1, WorkerState::Running("solve a cut"), Some(memory)),
                worker(3, WorkerState::Starting, None),
            ],
            max_workers: 4,
            waiting: 12,
            crashed: 1,
            replaced: 1,
            trouble: Some("a worker didn't start: 404".to_owned()),
            jobs: vec![JobStats { name: "plan a trace", done: 4, waited_s: 0.02, ran_s: 0.48, longest_s: 0.3 }],
        };
        let harness = Harness::new_ui(move |ui| workers_ui(ui, &status));
        for text in [
            "2 of at most 4 workers, 1 running, 12 jobs waiting",
            "Crashed jobs: 1",
            "a worker didn't start: 404",
            "solve a cut",
            "starting",
            "plan a trace",
            &time_label(5e6),
            &time_label(120e6),
            &byte_label(94_000_000),
        ] {
            harness.get_by_label(text);
        }
    }
}
