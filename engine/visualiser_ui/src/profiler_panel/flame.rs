//! Time per call path, as icicle graphs: one for CPU threads, one for GPU streams.

use std::collections::BTreeMap;

use egui::{Align2, FontId, Rect, Sense, Stroke, Ui, pos2, vec2};
use gpu_common::profiler::ProfileBatch;

use super::{ScopeColors, history::nest, text_on, time_label};
use crate::ui::Palette;

const ROW_H: f32 = 18.0;

/// Total time spent in one call path, and the paths below it.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct FlameNode {
    pub name: String,
    pub total_ns: f64,
    pub count: usize,
    /// Largest first.
    pub children: Vec<FlameNode>,
}

impl FlameNode {
    fn named(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            ..Default::default()
        }
    }

    fn child(&mut self, name: &str) -> &mut FlameNode {
        let i = match self.children.iter().position(|c| c.name == name) {
            Some(i) => i,
            None => {
                self.children.push(FlameNode::named(name));
                self.children.len() - 1
            }
        };
        &mut self.children[i]
    }

    fn add(&mut self, path: &[&str], duration_ns: f64) {
        let mut node = self;
        for name in path {
            node = node.child(name);
        }
        node.total_ns += duration_ns;
        node.count += 1;
    }

    /// Gives grouping nodes (threads, streams) the time of their children, and sorts children.
    fn finish(&mut self) {
        for child in &mut self.children {
            child.finish();
        }
        if self.count == 0 {
            self.total_ns = self.children.iter().map(|c| c.total_ns).sum();
        }
        self.children
            .sort_by(|a, b| b.total_ns.total_cmp(&a.total_ns).then(a.name.cmp(&b.name)));
    }

    /// The node at `path` below this one, if it exists.
    pub fn find(&self, path: &[String]) -> Option<&FlameNode> {
        let mut node = self;
        for name in path {
            node = node.children.iter().find(|c| &c.name == name)?;
        }
        Some(node)
    }
}

/// CPU time per call path, under one node per thread.
pub fn cpu_tree(batch: &ProfileBatch, lane_name: impl Fn(u32) -> String) -> FlameNode {
    let mut root = FlameNode::named("CPU");
    let mut lanes: BTreeMap<u32, String> = BTreeMap::new();
    for nested in nest(&batch.cpu_scopes) {
        let s = nested.scope;
        let lane = lanes.entry(s.lane).or_insert_with(|| lane_name(s.lane)).clone();
        let mut path: Vec<&str> = Vec::with_capacity(nested.parents.len() + 2);
        path.push(&lane);
        path.extend(nested.parents.iter().copied());
        path.push(s.name);
        root.add(&path, s.end_ns.saturating_sub(s.start_ns) as f64);
    }
    root.finish();
    root
}

/// GPU time per pass label, under one node per stream.
pub fn gpu_tree(batch: &ProfileBatch) -> FlameNode {
    let mut root = FlameNode::named("GPU");
    for s in &batch.gpu_scopes {
        root.add(&[&s.stream, &s.label], s.gpu_end_ns - s.gpu_begin_ns);
    }
    root.finish();
    root
}

/// Draws `root` (or the node `focus` names below it) across the full width, children below
/// their parents. Clicking a node focuses it; the path bar above goes back up.
pub fn flame_ui(ui: &mut Ui, root: &FlameNode, focus: &mut Vec<String>, colors: &ScopeColors) {
    if root.find(focus).is_none() {
        focus.clear();
    }
    ui.horizontal(|ui| {
        if ui.small_button(&root.name).clicked() {
            focus.clear();
        }
        let mut cut = None;
        for (i, name) in focus.iter().enumerate() {
            ui.label("›");
            if ui.small_button(name).clicked() {
                cut = Some(i + 1);
            }
        }
        if let Some(n) = cut {
            focus.truncate(n);
        }
    });
    let Some(top) = root.find(focus) else {
        return;
    };
    if top.total_ns <= 0.0 {
        ui.weak("Nothing recorded in this range.");
        return;
    }

    let depth = max_depth(top);
    let palette = Palette::of_ui(ui);
    let dark = ui.visuals().dark_mode;
    let (rect, response) = ui.allocate_exact_size(
        vec2(ui.available_width(), depth as f32 * ROW_H),
        Sense::click(),
    );
    crate::ui::describe_view(ui, &response, &format!("{} flame graph", root.name), || {
        // The way down along what takes the most time
        let path = std::iter::successors(Some(top), |node| node.children.first());
        let path = path.map(|node| format!("{} {}", node.name, time_label(node.total_ns)));
        format!("Most of the time is in {}", path.collect::<Vec<_>>().join(", in there "))
    });
    let painter = ui.painter_at(rect);
    let pointer = response.hover_pos();
    let mut hovered: Option<(Vec<String>, &FlameNode)> = None;

    // Every node to draw: (node, path, x range, row).
    let mut stack: Vec<(&FlameNode, Vec<String>, f32, f32, usize)> =
        vec![(top, focus.clone(), rect.left(), rect.right(), 0)];
    while let Some((node, path, x0, x1, row)) = stack.pop() {
        let y = rect.top() + row as f32 * ROW_H;
        let cell = Rect::from_x_y_ranges(x0..=x1, y..=y + ROW_H - 1.0);
        if cell.width() < 0.5 {
            continue;
        }
        let color = if row == 0 && node.count == 0 {
            palette.surface_active
        } else {
            colors.get(&node.name, dark)
        };
        painter.rect_filled(cell.shrink2(vec2(0.5, 0.0)), 2.0, color);
        if cell.width() > 30.0 {
            painter.with_clip_rect(cell.shrink2(vec2(3.0, 0.0))).text(
                pos2(cell.left() + 3.0, cell.center().y),
                Align2::LEFT_CENTER,
                format!("{}  {}", node.name, time_label(node.total_ns)),
                FontId::proportional(11.0),
                if row == 0 && node.count == 0 { palette.text } else { text_on(color, dark) },
            );
        }
        if pointer.is_some_and(|p| cell.contains(p)) {
            hovered = Some((path.clone(), node));
        }
        let scale = (x1 - x0) / node.total_ns.max(1.0) as f32;
        let mut x = x0;
        for child in &node.children {
            let w = child.total_ns as f32 * scale;
            let mut child_path = path.clone();
            child_path.push(child.name.clone());
            stack.push((child, child_path, x, (x + w).min(x1), row + 1));
            x += w;
        }
    }
    painter.rect_stroke(rect, 0.0, Stroke::new(1.0, palette.border), egui::StrokeKind::Inside);

    if let Some((path, node)) = hovered {
        let share = 100.0 * node.total_ns / top.total_ns;
        let clicked = response.clicked();
        response.on_hover_ui_at_pointer(|ui| {
            ui.strong(&node.name);
            ui.label(format!("{} total, {share:.1}% of {}", time_label(node.total_ns), top.name));
            if node.count > 0 {
                ui.label(format!(
                    "{} calls, {} each",
                    node.count,
                    time_label(node.total_ns / node.count as f64)
                ));
            }
            ui.weak("Click to focus");
        });
        if clicked && path != *focus {
            *focus = path;
        }
    }
}

fn max_depth(node: &FlameNode) -> usize {
    1 + node.children.iter().map(max_depth).max().unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use gpu_common::profiler::{CpuScopeRecord, GpuScopeRecord};

    #[test]
    fn cpu_tree_sums_paths_and_groups_threads() {
        let cpu = |name, start, end| CpuScopeRecord {
            lane: 0,
            name,
            depth: 0,
            start_ns: start,
            end_ns: end,
        };
        let batch = ProfileBatch {
            cpu_scopes: vec![
                cpu("step", 0, 100),
                cpu("flush", 10, 40),
                cpu("step", 200, 260),
                cpu("flush", 210, 220),
            ],
            ..Default::default()
        };
        let tree = cpu_tree(&batch, |_| "main".to_owned());
        let main = &tree.children[0];
        assert_eq!(main.name, "main");
        assert_eq!(main.total_ns, 160.0);
        let step = &main.children[0];
        assert_eq!((step.count, step.total_ns), (2, 160.0));
        assert_eq!(step.children[0].name, "flush");
        assert_eq!(step.children[0].total_ns, 40.0);
        assert_eq!(tree.find(&["main".into(), "step".into()]), Some(step));
    }

    #[test]
    fn passes_group_by_stream_largest_first() {
        let pass = |label: &str, d: f64| GpuScopeRecord {
            device: 0,
            stream: Arc::from("sim"),
            submission: 0,
            label: Arc::from(label),
            gpu_begin_ns: 0.0,
            gpu_end_ns: d,
            cpu_begin_ns: None,
            cpu_end_ns: None,
        };
        let batch = ProfileBatch {
            gpu_scopes: vec![pass("a", 1.0), pass("b", 5.0), pass("a", 1.0)],
            ..Default::default()
        };
        let tree = gpu_tree(&batch);
        assert_eq!(tree.total_ns, 7.0);
        let names: Vec<_> = tree.children[0].children.iter().map(|c| &c.name).collect();
        assert_eq!(names, ["b", "a"]);
    }
}
