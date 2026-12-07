//! Minimal Hello World + counter page demonstrating a lightweight `page_*` crate
//! that depends only on `egui`.

/// Simple interactive counter page for testing multi-page workbench routing.
#[derive(Debug, Default)]
pub struct DemoPage {
    count: i64,
}

impl DemoPage {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn count(&self) -> i64 {
        self.count
    }

    pub fn ui(&mut self, ui: &mut egui::Ui) {
        egui::CentralPanel::default().show(ui, |ui| {
            ui.centered_and_justified(|ui| {
                ui.vertical_centered(|ui| {
                    ui.add_space(48.0);
                    ui.heading("Hello, Impedance Lab!");
                    ui.add_space(8.0);
                    ui.label(
                        "This is a standalone `page_demo` crate (egui-only) hosted inside `workbench_app`.",
                    );
                    ui.add_space(24.0);
                    ui.label(
                        egui::RichText::new(format!("Count: {}", self.count))
                            .size(32.0)
                            .strong(),
                    );
                    ui.add_space(16.0);
                    ui.horizontal(|ui| {
                        let available = ui.available_width();
                        ui.add_space((available - 210.0).max(0.0) * 0.5);
                        if ui.button("  -1  ").clicked() {
                            self.count -= 1;
                        }
                        if ui.button("  Reset  ").clicked() {
                            self.count = 0;
                        }
                        if ui.button("  +1  ").clicked() {
                            self.count += 1;
                        }
                    });
                });
            });
        });
    }
}

#[cfg(test)]
mod tests {
    use super::DemoPage;

    #[test]
    fn demo_page_starts_at_zero() {
        let page = DemoPage::new();
        assert_eq!(page.count(), 0);
    }
}
