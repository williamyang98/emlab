//! Opening a board: demos, folders, picked and dropped files, and what is missing from it.

use visualiser_ui::ui::{self, Toast, Tone, icons};

use super::{PcbImportPage, count};
use pcb_import::{BadFiles, ImportProblem, PcbBoard, PickedFile, load_board_files};

#[cfg(not(target_arch = "wasm32"))]
use pcb_import::load_board_dir;

/// The toast that says why a board couldn't be opened.
const LOAD_TOAST: &str = "pcb_import:load";

#[cfg(not(target_arch = "wasm32"))]
const FOLDER_HELP: &str = "Open a folder with a KiCad board (.kicad_pcb), or with the Gerber and drill files of one";
const FILES_HELP: &str = "Open a KiCad board (.kicad_pcb, from KiCad 6 on), or all Gerber (.gbr, .gtl, .gbl, .gko), job \
                          (.gbrjob) and drill files (.drl, .xln) of a board together";

impl PcbImportPage {
    /// Opens the board that was loaded, or says why there is none and keeps the one that is open.
    fn finish_load(&mut self, ctx: &egui::Context, loaded: Result<PcbBoard, String>, source_label: &str) {
        match loaded {
            Ok(board) => {
                match board.import_problems.len() {
                    0 => Toast::close(ctx, egui::Id::unique(LOAD_TOAST)),
                    n => {
                        const MAX_LINES: usize = 3;
                        let problems = board.import_problems.iter().take(MAX_LINES);
                        let mut lines: Vec<String> = problems.map(|p| p.to_string()).collect();
                        if n > MAX_LINES {
                            lines.push(format!("and {} more", n - MAX_LINES));
                        }
                        let title = format!("Board opened with {}", count(n, "problem"));
                        Toast::new(Tone::Warn, title, lines.join("\n"))
                            .show(ctx, egui::Id::unique(LOAD_TOAST));
                    }
                }
                self.set_board(board, source_label);
            }
            Err(e) => {
                let text = format!("{e}\n'{}' is still open.", self.board.name);
                Toast::new(Tone::Fail, "Board not opened", text).show(ctx, egui::Id::unique(LOAD_TOAST));
                self.status_msg = Some((e, Tone::Fail));
            }
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn load_folder(&mut self, ctx: &egui::Context, dir: &std::path::Path) {
        self.folder_path = dir.display().to_string();
        let loaded = load_board_dir(dir, None, BadFiles::LeaveOut).map_err(|e| e.to_string());
        self.finish_load(ctx, loaded, &dir.display().to_string());
    }

    pub(super) fn handle_dropped_files(&mut self, ctx: &egui::Context) {
        let dropped = ctx.input(|i| i.raw.dropped_files.clone());
        if dropped.is_empty() {
            return;
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            if let [folder] = dropped.as_slice()
                && folder.path().is_dir()
            {
                self.load_folder(ctx, folder.path());
                return;
            }
            let files: Vec<PickedFile> = dropped
                .iter()
                .map(|f| (file_name(f.path()), f.bytes().map_err(|e| e.to_string())))
                .collect();
            let label = count(dropped.len(), "dropped file");
            self.finish_load(ctx, load_files(&files), &label);
        }

        #[cfg(target_arch = "wasm32")]
        {
            let slot = self.pending_async_load.clone();
            let ctx_clone = ctx.clone();
            wasm_bindgen_futures::spawn_local(async move {
                let mut files: Vec<PickedFile> = Vec::with_capacity(dropped.len());
                for f in dropped {
                    let bytes = f.bytes_async().await.map_err(|e| e.to_string());
                    files.push((file_name(f.path()), bytes));
                }
                if let Ok(mut g) = slot.lock() {
                    *g = Some(load_files(&files));
                }
                ctx_clone.request_repaint();
            });
        }
    }

    pub(super) fn poll_async_load(&mut self, ctx: &egui::Context) {
        let taken = self
            .pending_async_load
            .lock()
            .ok()
            .and_then(|mut g| g.take());
        if let Some(loaded) = taken {
            self.finish_load(ctx, loaded, "selected files");
        }
    }

    pub(super) fn loader_ui(&mut self, ui: &mut egui::Ui) {
        ui::title_bar(ui, "Board Source", |ui| ui.weak("or drag & drop"));
        ui::panel_body(ui, |ui| {
            #[cfg(not(target_arch = "wasm32"))]
            {
                ui.horizontal(|ui| {
                    if ui.button("Open Folder…").on_hover_text(FOLDER_HELP).clicked()
                        && let Some(dir) = rfd::FileDialog::new().pick_folder()
                    {
                        self.load_folder(ui.ctx(), &dir);
                    }
                    if ui.button("Open Files…").on_hover_text(FILES_HELP).clicked()
                        && let Some(files) = rfd::FileDialog::new()
                            .add_filter(
                                "KiCad / Gerber / Drill / Manifest",
                                &["kicad_pcb", "gbr", "gbrjob", "drl", "xln", "gtl", "gbl", "gko", "json"],
                            )
                            .pick_files()
                    {
                        self.load_native_file_list(ui.ctx(), &files);
                    }
                });
                ui.horizontal(|ui| {
                    let resp = ui.add(
                        egui::TextEdit::singleline(&mut self.folder_path)
                            .desired_width(ui.available_width() - 60.0)
                            .hint_text("Path to a KiCad board or a folder…"),
                    );
                    let resp = resp
                        .accessible_name("Path of the board")
                        .on_hover_text("A .kicad_pcb file, or a folder with one or with Gerber files");
                    let enter = resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
                    if ui.button("Load").on_hover_text("Open the board at this path").clicked() || enter {
                        let p = std::path::PathBuf::from(self.folder_path.trim());
                        if p.is_file() {
                            self.load_native_file_list(ui.ctx(), &[p]);
                        } else {
                            self.load_folder(ui.ctx(), &p);
                        }
                    }
                });
            }

            #[cfg(target_arch = "wasm32")]
            {
                if ui.button("Open Files…").on_hover_text(FILES_HELP).clicked() {
                    let slot = self.pending_async_load.clone();
                    let ctx = ui.ctx().clone();
                    wasm_bindgen_futures::spawn_local(async move {
                        if let Some(handles) = rfd::AsyncFileDialog::new().pick_files().await {
                            let mut files = Vec::with_capacity(handles.len());
                            for h in handles {
                                files.push((h.file_name(), Ok(h.read().await)));
                            }
                            let res = load_files(&files);
                            if let Ok(mut g) = slot.lock() {
                                *g = Some(res);
                            }
                            ctx.request_repaint();
                        }
                    });
                }
            }

            ui.add_space(4.0);
            ui.horizontal_wrapped(|ui| {
                ui.weak("Samples:");
                if ui.small_button("4L Single").clicked() {
                    self.set_board(PcbBoard::demo_4layer_single_ended(), "built-in demo");
                }
                if ui.small_button("4L Diff").clicked() {
                    self.set_board(PcbBoard::demo_4layer_differential(), "built-in demo");
                }
                #[cfg(not(target_arch = "wasm32"))]
                {
                    let fixture = std::path::PathBuf::from(
                        "data/boards/via_2_layer_differential",
                    );
                    if fixture.is_dir() && ui.small_button("KiCad 2L Diff").clicked() {
                        self.load_folder(ui.ctx(), &fixture);
                    }
                }
            });

            if let Some((msg, tone)) = &self.status_msg {
                ui.add_space(4.0);
                ui::tone_label(ui, *tone, msg);
            }
        });

        self.problems_ui(ui, "Import Problems", |_| true);
        let (files, warnings) = (&self.board.source_files, &self.board.import_warnings);
        if !files.is_empty() || !warnings.is_empty() {
            let title = format!("Import Audit ({} files, {} warnings)", files.len(), warnings.len());
            ui::folded_panel(ui, "pcb_import:audit", &title, |ui| {
                for sf in files {
                    ui.horizontal(|ui| {
                        ui.strong(&sf.filename);
                        ui.weak(format!("— {} ({})", sf.role, sf.item_count));
                    });
                }
                for w in warnings {
                    ui.colored_label(Tone::Warn.in_ui(ui), w);
                }
            });
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn load_native_file_list(&mut self, ctx: &egui::Context, paths: &[std::path::PathBuf]) {
        let files: Vec<PickedFile> = paths
            .iter()
            .map(|path| (file_name(path), std::fs::read(path).map_err(|e| e.to_string())))
            .collect();
        let label = match paths {
            [path] => path.display().to_string(),
            _ => format!("{} files", paths.len()),
        };
        self.finish_load(ctx, load_files(&files), &label);
    }

    /// A panel with what is missing from the board, for the problems that `is_shown` picks.
    fn problems_ui(&self, ui: &mut egui::Ui, title: &str, is_shown: impl Fn(&ImportProblem) -> bool) {
        let problems: Vec<_> = self.board.import_problems.iter().filter(|p| is_shown(p)).collect();
        if problems.is_empty() {
            return;
        }
        ui::panel(ui, title, |ui| {
            for problem in problems {
                let text = ui::icon_text(icons::ICON_WARNING, problem.to_string());
                ui::tone_label(ui, Tone::Warn, text);
                ui.weak(problem.effect());
            }
        });
    }

    /// Warns where results are shown that they may be wrong.
    pub(super) fn incomplete_board_ui(&self, ui: &mut egui::Ui) {
        self.problems_ui(ui, "Incomplete Board", ImportProblem::affects_results);
    }
}

fn file_name(path: &std::path::Path) -> String {
    path.file_name().map_or_else(|| "file".into(), |name| name.to_string_lossy().into_owned())
}

/// The board in the files that someone picked, or the message to show. It is kept if only some of the
/// files can be read.
fn load_files(files: &[PickedFile]) -> Result<PcbBoard, String> {
    load_board_files(files, None, BadFiles::LeaveOut).map_err(|e| e.to_string())
}
