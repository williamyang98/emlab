//! The ring around what the model points at.

use egui::{
    Context, FullOutput, LayerId, Order, Rect, Stroke, StrokeKind, Ui, accesskit::NodeId, pos2,
};

const SHOWN_S: f64 = 8.0;

#[derive(Default)]
pub(crate) struct Ring {
    around: Option<(NodeId, f64)>,
    /// Where it was in the last frame, as it can scroll.
    rect: Option<Rect>,
}

impl Ring {
    pub fn show(&mut self, around: NodeId, now_s: f64) {
        self.around = Some((around, now_s + SHOWN_S));
        self.rect = None;
    }
}

impl egui::Plugin for Ring {
    fn debug_name(&self) -> &'static str {
        "assistant_ring"
    }

    fn on_end_pass(&mut self, ui: &mut Ui) {
        let Some((_, until)) = self.around else {
            return;
        };
        let now = ui.input(|i| i.time);
        if now > until {
            self.around = None;
            return;
        }
        if let Some(rect) = self.rect {
            // It pulses for the first two seconds, to be found
            let age = now - (until - SHOWN_S);
            let more = if age < 2.0 {
                6.0 * (age * std::f64::consts::TAU).sin().abs() as f32
            } else {
                0.0
            };
            let painter = ui.ctx().layer_painter(LayerId::new(
                Order::Tooltip,
                egui::Id::unique("assistant_ring"),
            ));
            let color = ui.visuals().warn_fg_color;
            painter.rect_stroke(
                rect.expand(4.0 + more),
                6.0,
                Stroke::new(3.0, color),
                StrokeKind::Outside,
            );
        }
        ui.ctx().request_repaint();
    }

    fn output_hook(&mut self, _: &Context, output: &mut FullOutput) {
        let Some((around, _)) = self.around else {
            return;
        };
        let update = output.platform_output.accesskit_update.as_ref();
        let node = update.and_then(|update| update.nodes.iter().find(|(id, _)| *id == around));
        self.rect = node.and_then(|(_, node)| node.bounds()).map(|b| {
            Rect::from_min_max(
                pos2(b.x0 as f32, b.y0 as f32),
                pos2(b.x1 as f32, b.y1 as f32),
            )
        });
    }
}
