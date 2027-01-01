//! The text that a model gets of a page, from the tree that egui makes for screen readers.
//!
//! The tree alone isn't enough. What is laid out from the right is also in it from the right, so rows are put together
//! by position, or a model would take the result of 2D for that of 3D. Controls stand under the title of their panel, as
//! two panels can have a "Fine cell". Names are in quotes, as models took marks such as `(open)` for part of one. Help is
//! only there if it is asked for, as it can be more than half of the text, and local models have little room.

use std::collections::{HashMap, HashSet};

use egui::{
    Rect,
    accesskit::{Node, NodeId, Role, Toggled, TreeUpdate},
    pos2,
};

use crate::values::is_value;

/// The name of the card that a guide or a proposal shows. What is in it is left out, as the model wrote it.
pub(crate) const CARD: &str = "Card of the assistant";

/// What the names of the window about the agents and of its button begin with. They are left out too, so that an agent
/// can't suggest to change what it may do.
pub(crate) const AGENTS: &str = "AI agents";

/// Something on the page that has a name, a value or a text.
#[derive(Clone, Debug)]
pub struct Item {
    pub id: NodeId,
    pub role: Role,
    /// Without icons. Empty if nothing names it.
    pub name: String,
    pub value: String,
    /// The value of a number, with all of its digits, and its lowest and highest.
    pub number: Option<f64>,
    pub range: Option<(f64, f64)>,
    /// An entry of a list that is open.
    pub is_in_list: bool,
    /// What there is to choose from in a closed list. Empty unless it was read (see `lists.rs`).
    pub choices: Vec<String>,
    pub help: String,
    pub rect: Rect,
    pub is_disabled: bool,
    /// For what is on or off, such as a tab or a checkbox.
    pub is_on: Option<bool>,
    /// Which panel it is in, in the order of the tree.
    pub panel: usize,
}

/// Everything on a page.
#[derive(Clone, Debug, Default)]
pub struct Outline {
    pub items: Vec<Item>,
}

impl Outline {
    pub fn new(update: &TreeUpdate) -> Self {
        let nodes: HashMap<NodeId, &Node> =
            update.nodes.iter().map(|(id, node)| (*id, node)).collect();
        // What only names a control is left out, as the control has the same name
        let names: HashSet<NodeId> = nodes
            .values()
            .flat_map(|node| node.labelled_by())
            .copied()
            .collect();
        let mut outline = Self::default();
        let mut panels = 0;
        let mut todo: Vec<(NodeId, usize, bool)> = update
            .tree
            .iter()
            .map(|tree| (tree.root, 0, false))
            .collect();
        while let Some((id, mut panel, mut is_in_list)) = todo.pop() {
            let Some(node) = nodes.get(&id) else { continue };
            if node.label().is_some_and(|label| label == CARD || label.starts_with(AGENTS)) {
                continue;
            }
            if matches!(
                node.role(),
                Role::Pane | Role::Dialog | Role::Window | Role::ListBox
            ) {
                panels += 1;
                panel = panels;
            }
            is_in_list |= node.role() == Role::ListBox;
            if !names.contains(&id) {
                let item = item(id, node, &nodes, panel);
                outline
                    .items
                    .extend(item.map(|item| Item { is_in_list, ..item }));
            }
            // With a label beside them, egui names the field with the value of a slider like the slider. One is enough
            if let [.., slider, field] = outline.items.as_mut_slice()
                && (slider.role, field.role) == (Role::Slider, Role::SpinButton)
                && slider.name == field.name
            {
                if field.help.is_empty() {
                    field.help = std::mem::take(&mut slider.help);
                }
                outline.items.remove(outline.items.len() - 2);
            }
            // The last one is taken first
            todo.extend(
                node.children()
                    .iter()
                    .rev()
                    .map(|&child| (child, panel, is_in_list)),
            );
        }
        outline
    }

    pub fn tabs(&self) -> impl Iterator<Item = &Item> {
        self.items.iter().filter(|item| item.role == Role::Tab)
    }

    /// The rows of each panel, from the top, and each row from the left.
    fn panels(&self) -> Vec<Vec<Vec<&Item>>> {
        let mut panels: Vec<(usize, Vec<&Item>)> = Vec::new();
        for item in &self.items {
            match panels.iter_mut().find(|(panel, _)| *panel == item.panel) {
                Some((_, items)) => items.push(item),
                None => panels.push((item.panel, vec![item])),
            }
        }
        panels.into_iter().map(|(_, items)| rows(items)).collect()
    }

    /// The whole page.
    pub fn text(&self) -> String {
        let panels = self.panels().into_iter().map(|rows| {
            let rows = rows.iter().map(|row| {
                row.iter()
                    .map(|item| item.text())
                    .collect::<Vec<_>>()
                    .join(" | ")
            });
            rows.collect::<Vec<_>>().join("\n")
        });
        panels.collect::<Vec<_>>().join("\n\n")
    }

    /// The rows with something `about` this. If nothing has all of the words, those with the most of them. Models also
    /// search as with `grep`: `Z0|Loss` has the rows about either.
    pub fn rows_about(&self, about: &str) -> Vec<Vec<&Item>> {
        let about = about.to_lowercase();
        let searches = about.split('|').map(|search| {
            let words: Vec<&str> = search.split_whitespace().collect();
            let count = move |item: &Item| {
                let all = format!("{} {} {}", item.name, item.value, item.help).to_lowercase();
                words.iter().filter(|word| all.contains(**word)).count()
            };
            let most = self.items.iter().map(&count).max().unwrap_or_default();
            move |item: &Item| most > 0 && count(item) == most
        });
        let searches: Vec<_> = searches.collect();
        let rows = self.panels().into_iter().flatten().filter(|row| {
            row.iter()
                .any(|item| searches.iter().any(|is_found| is_found(item)))
        });
        rows.collect()
    }

    /// [`Self::rows_about`] with the help of what is in them, and what there is to choose from. `None` if there are none.
    pub fn text_about(&self, about: &str) -> Option<String> {
        let mut told = HashSet::new();
        let rows = self.rows_about(about).into_iter().map(|row| {
            let text = row
                .iter()
                .map(|item| item.text())
                .collect::<Vec<_>>()
                .join(" | ");
            let helps = row
                .iter()
                .filter(|item| !item.help.is_empty() && item.help != item.any_name());
            let helps = helps.map(|item| {
                // The same column of the next row has the same help
                if !told.insert(&item.help) {
                    return String::new();
                }
                format!(
                    "\n    {}: {}",
                    item.any_name(),
                    item.help.replace('\n', " ")
                )
            });
            let lists = row.iter().filter(|item| !item.choices.is_empty());
            let lists = lists.map(|item| {
                let (name, choices) = (item.any_name(), item.choices_text());
                format!("\n    {name} can be: {choices}")
            });
            text + &helps.collect::<String>() + &lists.collect::<String>()
        });
        let rows: Vec<String> = rows.collect();
        (!rows.is_empty()).then(|| rows.join("\n"))
    }

    /// What `name` means: the ones with exactly that name, or else those with it in their name or help.
    pub fn find(&self, name: &str) -> Vec<&Item> {
        // Models copy more than the name: `tab "Via"`, `(Run 3D)` or `Z0 target: 50 Ω`
        let name = name.split('"').nth(1).unwrap_or(name);
        let name = plain(name.trim_matches(|c: char| "{}()[]<>`'* ".contains(c))).to_lowercase();
        let before_value = name
            .split_once(": ")
            .map_or(name.as_str(), |(name, _)| name)
            .to_owned();
        let by = |is_it: &dyn Fn(&Item) -> bool| {
            self.items
                .iter()
                .filter(|item| is_it(item))
                .collect::<Vec<_>>()
        };
        let exact = by(&|item| {
            [&item.name, &item.value]
                .iter()
                .any(|text| [&name, &before_value].contains(&&text.to_lowercase()))
        });
        if !exact.is_empty() {
            return exact;
        }
        let part = by(&|item| {
            [&item.name, &item.value]
                .iter()
                .any(|text| text.to_lowercase().contains(&name))
        });
        if part.is_empty() {
            by(&|item| item.help.to_lowercase().contains(&name))
        } else {
            part
        }
    }

    /// What is set differently than `before`, in words. Not what the page only shows, such as results.
    pub fn changes_since(&self, before: &Self) -> Vec<String> {
        self.changes_of(before, |_| true)
    }

    /// [`Self::changes_since`], only of controls with such a role.
    pub fn changes_of(&self, before: &Self, is_it: impl Fn(Role) -> bool) -> Vec<String> {
        // Several can have the same name, in panels that come and go
        type Key<'a> = (Role, &'a str, usize);
        fn settings(page: &Outline) -> Vec<(Key<'_>, &Item)> {
            let mut count: HashMap<(Role, &str), usize> = HashMap::new();
            let is_set = |item: &&Item| match item.role {
                Role::SpinButton | Role::Slider | Role::ComboBox | Role::TextInput => true,
                _ => item.is_on.is_some(),
            };
            let settings = page.items.iter().filter(is_set).map(|item| {
                let nth = count.entry((item.role, &item.name)).or_default();
                *nth += 1;
                ((item.role, item.name.as_str(), *nth), item)
            });
            settings.collect()
        }
        let old: HashMap<Key<'_>, &Item> = settings(before).into_iter().collect();
        let on_off = |item: &Item| match item.is_on {
            Some(true) => "on",
            Some(false) => "off",
            None => "",
        };
        let mut changes = Vec::new();
        for (key, item) in settings(self) {
            if !is_it(item.role) {
                continue;
            }
            let old = old.get(&key);
            let name = &item.name;
            if item.role == Role::Tab {
                // Its title can have changed, such as with the number of runs in it
                let is_same = |old: &Item| old.id == item.id && old.role == Role::Tab;
                let old = old
                    .copied()
                    .or_else(|| before.items.iter().find(|old| is_same(old)));
                let was_open = old.is_some_and(|old| old.is_on == Some(true));
                if item.is_on == Some(true) && !was_open {
                    changes.push(format!("opened the tab \"{name}\""));
                }
                continue;
            }
            let Some(old) = old else { continue };
            if old.value != item.value {
                changes.push(format!("\"{name}\": {} → {}", old.value, item.value));
            }
            if old.is_on != item.is_on {
                changes.push(format!("\"{name}\": {} → {}", on_off(old), on_off(item)));
            }
        }
        changes
    }

    /// The control that `name` means: the one with exactly that name, or else the only one with it in its name. Nothing
    /// that is only a text.
    pub fn control(&self, name: &str) -> Option<&Item> {
        let mut found = self.find(name);
        found.retain(|item| !matches!(item.role, Role::Label | Role::Image));
        let wanted = plain(name.trim()).to_lowercase();
        let exact = found.iter().find(|item| item.name.to_lowercase() == wanted);
        let has_it = |item: &&&Item| item.name.to_lowercase().contains(&wanted);
        match (exact, found.as_slice()) {
            (Some(item), _) => Some(item),
            // Marks, such as in `button "Find W"`, are only known to `find`
            (None, [one]) if !one.name.is_empty() && (has_it(&one) || name.contains(&one.name)) => {
                Some(one)
            }
            (None, [first, others @ ..])
                if name.contains(&first.name) && !first.name.is_empty() =>
            {
                others
                    .iter()
                    .all(|other| other.name == first.name)
                    .then_some(first)
            }
            _ => None,
        }
    }

    /// The names that share the most words with `name`, the closest first.
    pub fn similar(&self, name: &str) -> Vec<&str> {
        let words = |text: &str| -> HashSet<String> {
            let words = text
                .split(|c: char| !c.is_alphanumeric())
                .filter(|word| word.len() > 1);
            words.map(str::to_lowercase).collect()
        };
        let wanted = words(name);
        let shared = |item: &Item| {
            words(&format!("{} {}", item.any_name(), item.help))
                .intersection(&wanted)
                .count()
        };
        let mut names: Vec<(usize, &str)> = self
            .items
            .iter()
            .map(|item| (shared(item), item.any_name()))
            .collect();
        names.retain(|(shared, _)| *shared > 0);
        names.sort_by_key(|(shared, _)| std::cmp::Reverse(*shared));
        let mut seen = HashSet::new();
        names
            .into_iter()
            .map(|(_, name)| name)
            .filter(|name| seen.insert(*name))
            .take(5)
            .collect()
    }

    /// The row that something is in.
    pub fn row_of(&self, id: NodeId) -> String {
        let row = self
            .panels()
            .into_iter()
            .flatten()
            .find(|row| row.iter().any(|item| item.id == id));
        row.map_or_else(String::new, |row| {
            row.iter()
                .map(|item| item.text())
                .collect::<Vec<_>>()
                .join(" | ")
        })
    }
}

impl Item {
    /// Its name, or else what else tells it apart.
    pub fn any_name(&self) -> &str {
        [&self.name, &self.value, &self.help]
            .into_iter()
            .find(|text| !text.is_empty())
            .map_or("without a name", String::as_str)
    }

    /// What there is to choose from, in quotes.
    pub fn choices_text(&self) -> String {
        const MOST: usize = 40;
        let names = self.choices.iter().take(MOST);
        let mut text = names
            .map(|name| format!("\"{name}\""))
            .collect::<Vec<_>>()
            .join(", ");
        if self.choices.len() > MOST {
            text += &format!(" and {} more", self.choices.len() - MOST);
        }
        text
    }

    /// Why a list can't be set to `value`, if what is in it is known.
    pub fn check_choice(&self, value: &str) -> Result<(), String> {
        let is_it = |choice: &String| choice.eq_ignore_ascii_case(value.trim());
        // An entry can have a longer name than the list shows for it
        if self.choices.is_empty() || self.choices.iter().any(is_it) || is_value(value, &self.value)
        {
            return Ok(());
        }
        let (name, choices) = (&self.name, self.choices_text());
        Err(format!(
            "\"{name}\" has no \"{value}\" now. It has: {choices}"
        ))
    }

    fn text(&self) -> String {
        let Self { name, value, .. } = self;
        let text = match self.role {
            Role::Label => value.clone(),
            Role::CheckBox => format!(
                "checkbox \"{}\" {}",
                self.any_name(),
                if self.is_on == Some(true) {
                    "on"
                } else {
                    "off"
                }
            ),
            Role::Tab => format!(
                "tab \"{name}\"{}",
                if self.is_on == Some(true) {
                    " (open)"
                } else {
                    ""
                }
            ),
            Role::Image => format!("picture \"{name}\""),
            Role::Button => {
                format!(
                    "button \"{}\"{}",
                    self.any_name(),
                    if self.is_on == Some(true) {
                        " (on)"
                    } else {
                        ""
                    }
                )
            }
            // Its value isn't known if it only says what goes on
            Role::ProgressIndicator if !name.is_empty() => name.clone(),
            Role::ComboBox if !name.is_empty() => format!("list \"{name}\" = {value}"),
            _ if name.is_empty() => format!("field = {value}"),
            _ => format!("field \"{name}\" = {value}"),
        };
        if self.is_disabled {
            text + " (disabled)"
        } else {
            text
        }
    }
}

/// On which tabs the controls were that the model has seen, so that it can be told where to go back to.
#[derive(Debug, Default)]
pub(crate) struct Places(HashMap<String, Vec<String>>);

impl Places {
    pub fn note(&mut self, page: &Outline) {
        let tabs: Vec<String> = page
            .tabs()
            .filter(|tab| tab.is_on == Some(true))
            .map(|tab| tab.name.clone())
            .collect();
        let is_control = |item: &&Item| !matches!(item.role, Role::Label | Role::Image | Role::Tab);
        for item in page.items.iter().filter(is_control) {
            self.0.insert(item.name.to_lowercase(), tabs.clone());
        }
    }

    /// The first tab that has to be opened to get from `page` to `control`, or the last one that can be opened here.
    pub fn tab_of(&self, control: &str, page: &Outline) -> Option<&str> {
        let tabs = self.0.get(&control.trim().to_lowercase())?;
        let is_closed = |tab: &&String| {
            let mut tabs = page.tabs();
            tabs.any(|here| here.name == **tab && here.is_on != Some(true))
        };
        tabs.iter().find(is_closed).map(String::as_str)
    }
}

/// The name that a control has itself, or that the labels beside it give it.
fn name_of(node: &Node, nodes: &HashMap<NodeId, &Node>) -> String {
    let labels = node
        .labelled_by()
        .iter()
        .filter_map(|id| nodes.get(id)?.value());
    node.label()
        .map_or_else(|| labels.collect::<Vec<_>>().join(" "), str::to_owned)
}

fn item(id: NodeId, node: &Node, nodes: &HashMap<NodeId, &Node>, panel: usize) -> Option<Item> {
    let is_layout = matches!(
        node.role(),
        Role::GenericContainer
            | Role::TextRun
            | Role::Splitter
            | Role::ScrollBar
            | Role::Pane
            | Role::Window
            | Role::Menu
            // Such as the coloured mark of a layer
            | Role::Unknown
    );
    let bounds = node.bounds()?;
    // Without a label, the slider itself names the field with its value
    let slider = node
        .labelled_by()
        .iter()
        .filter_map(|id| nodes.get(id).copied())
        .find(|by| by.role() == Role::Slider);
    let name = name_of(slider.unwrap_or(node), nodes);
    let help = node
        .description()
        .or(slider.and_then(|by| by.description()));
    // As `f32`, without the digits that turning 0.8 into `f64` adds
    let number = node.numeric_value().map(|value| (value as f32).to_string());
    let item = Item {
        id,
        role: node.role(),
        name: plain(&name),
        number: node.numeric_value(),
        range: node.min_numeric_value().zip(node.max_numeric_value()),
        is_in_list: false,
        choices: Vec::new(),
        value: node.value().map(plain).or(number).unwrap_or_default(),
        help: help.map(plain).unwrap_or_default(),
        rect: Rect::from_min_max(
            pos2(bounds.x0 as f32, bounds.y0 as f32),
            pos2(bounds.x1 as f32, bounds.y1 as f32),
        ),
        is_disabled: node.is_disabled(),
        is_on: node.toggled().map(|toggled| toggled == Toggled::True),
        panel,
    };
    // A control without any name is still there, and the model has to know that it is
    let has_text = [&item.name, &item.value, &item.help]
        .iter()
        .any(|text| !text.is_empty());
    let is_control = matches!(
        node.role(),
        Role::Button | Role::CheckBox | Role::ComboBox | Role::TextInput
    );
    (!is_layout && (is_control || has_text)).then_some(item)
}

/// Without the letters of the icon font, which mean nothing to a model.
pub(crate) fn plain(text: &str) -> String {
    let is_icon = |c: char| ('\u{e000}'..='\u{f8ff}').contains(&c);
    text.chars()
        .filter(|&c| !is_icon(c))
        .collect::<String>()
        .trim()
        .to_owned()
}

/// Those beside each other, from the top and from the left.
fn rows(mut items: Vec<&Item>) -> Vec<Vec<&Item>> {
    items.sort_by(|a, b| a.rect.center().y.total_cmp(&b.rect.center().y));
    let mut rows: Vec<Vec<&Item>> = Vec::new();
    for item in items {
        match rows.last_mut() {
            Some(row) if (row[0].rect.center().y - item.rect.center().y).abs() < 9.0 => {
                row.push(item)
            }
            _ => rows.push(vec![item]),
        }
    }
    for row in &mut rows {
        row.sort_by(|a, b| a.rect.left().total_cmp(&b.rect.left()));
    }
    rows
}

#[cfg(test)]
mod tests {
    use egui::Ui;
    use egui_inspection::{InspectionPlugin, Request, Response};
    use egui_kittest::Harness;

    use super::*;

    #[test]
    fn only_settings_are_changes() {
        let page = |width: f64, has_loss: bool, tab: &'static str, result: &'static str| {
            outline(move |ui| {
                for name in ["Calculator", "Plots"] {
                    let button = ui.button(name);
                    button.widget_info(|| {
                        egui::WidgetInfo::selected(Role::Tab, true, name == tab, name)
                    });
                }
                let (mut width, mut has_loss) = (width, has_loss);
                // Two with the same name, of which one changes
                for value in [&mut 1.0, &mut width] {
                    ui.add(egui::DragValue::new(value)).accessible_name("Width");
                }
                ui.checkbox(&mut has_loss, "Loss");
                ui.label(result);
            })
        };
        let before = page(2.0, true, "Calculator", "50 Ω");
        let same = page(2.0, true, "Calculator", "60 Ω");
        assert!(same.changes_since(&before).is_empty(), "a result isn't set");
        let after = page(3.0, false, "Plots", "60 Ω");
        assert_eq!(
            after.changes_since(&before),
            [
                "opened the tab \"Plots\"",
                "\"Width\": 2 → 3",
                "\"Loss\": on → off"
            ]
        );
    }

    /// The outline of what `add` lays out. Needs no GPU.
    fn outline(add: impl FnMut(&mut Ui) + 'static) -> Outline {
        let mut add = add;
        let mut window = Harness::builder()
            .with_accessibility_check(false)
            .build_ui(move |ui| add(ui));
        window.ctx.add_plugin(InspectionPlugin::new(None));
        let (send, answer) = std::sync::mpsc::channel();
        let send = std::sync::Mutex::new(send);
        window.ctx.with_plugin(|plugin: &mut InspectionPlugin| {
            plugin.submit(Request::GetTree, move |tree| {
                send.lock().unwrap().send(tree).unwrap()
            });
        });
        window.run_steps(2);
        match answer.try_recv() {
            Ok(Response::Tree {
                accesskit: Some(tree),
                ..
            }) => Outline::new(&tree),
            other => panic!("no tree: {other:?}"),
        }
    }

    #[test]
    fn it_is_known_where_a_control_was() {
        let page = |open: &'static str| {
            outline(move |ui| {
                for name in ["Via", "Calculator", "Plots"] {
                    let is_open = name == open || name == "Via";
                    let button = ui.button(name);
                    button
                        .widget_info(|| egui::WidgetInfo::selected(Role::Tab, true, is_open, name));
                }
                if open == "Calculator" {
                    ui.add(egui::DragValue::new(&mut 0.3))
                        .accessible_name("Drill");
                }
            })
        };
        let mut places = Places::default();
        places.note(&page("Calculator"));
        places.note(&page("Plots"));
        assert_eq!(places.tab_of("drill", &page("Plots")), Some("Calculator"));
        assert_eq!(places.tab_of("Antipad", &page("Plots")), None);
    }

    #[test]
    fn a_row_reads_from_the_left_even_if_it_was_laid_out_from_the_right() {
        let page = outline(|ui| {
            egui::Sides::new().show(
                ui,
                |ui| ui.label("Z0 (Ω)"),
                |ui| {
                    ui.label("—");
                    ui.label("50.16");
                },
            );
        });
        assert_eq!(page.text(), "Z0 (Ω) | 50.16 | —");
    }

    #[test]
    fn a_control_without_a_name_is_not_left_out() {
        let page = outline(|ui| {
            ui.horizontal(|ui| {
                ui.checkbox(&mut false, "");
                ui.label("Electric Field Vectors");
            });
        });
        assert_eq!(
            page.text(),
            "checkbox \"without a name\" off | Electric Field Vectors"
        );
    }

    #[test]
    fn a_label_that_names_a_control_is_left_out() {
        let page = outline(|ui| {
            ui.horizontal(|ui| {
                let label = ui.label("Fine cell");
                ui.add(egui::DragValue::new(&mut 0.5).suffix(" mm"))
                    .labelled_by(label.id);
            });
            let _ = ui.button("Run 3D");
        });
        assert_eq!(
            page.text(),
            "field \"Fine cell\" = 0.5 mm\nbutton \"Run 3D\""
        );
        assert_eq!(
            plain("\u{e037}  Run 3D"),
            "Run 3D",
            "without the letter of the icon font"
        );
    }

    #[test]
    fn a_slider_and_the_field_with_its_value_are_one() {
        let page = outline(|ui| {
            let label = ui.label("Gain");
            ui.add(egui::Slider::new(&mut 0.8_f32, 0.0..=1.0))
                .labelled_by(label.id)
                .on_hover_text("How bright it is");
            ui.add(egui::Slider::new(&mut 0.8_f32, 0.0..=1.0).show_value(false));
        });
        assert_eq!(page.text(), "field \"Gain\" = 0.80\nfield = 0.8");
        assert_eq!(page.find("Gain")[0].help, "How bright it is");
    }

    #[test]
    fn a_control_is_found_as_models_write_it() {
        let page = outline(|ui| {
            let _ = ui.button("Run 3D");
            let _ = ui.button("Run all");
            let label = ui.label("Z0 target");
            ui.add(egui::DragValue::new(&mut 50.0).suffix(" Ω"))
                .labelled_by(label.id);
        });
        for name in [
            "Run 3D",
            "run 3d",
            "(Run 3D)",
            "{Run 3D}",
            "button \"Run 3D\"",
            "`Run 3D`",
        ] {
            assert_eq!(page.find(name).len(), 1, "{name}");
            assert_eq!(page.find(name)[0].name, "Run 3D", "{name}");
        }
        assert_eq!(page.find("[Z0 target: 50.0 Ω]")[0].name, "Z0 target");
        assert!(page.find("Export").is_empty());
        assert_eq!(page.similar("Run the 3D solver")[0], "Run 3D");
    }

    #[test]
    fn about_finds_rows_by_any_of_its_words_and_prefers_those_with_more() {
        let page = outline(|ui| {
            ui.label("Worst |S11|").on_hover_text("Reflection");
            ui.label("Worst |S21|");
            ui.label("Drill");
        });
        assert_eq!(page.text_about("worst s21").unwrap(), "Worst |S21|");
        assert_eq!(
            page.text_about("worst value").unwrap().lines().count(),
            3,
            "two rows and a help text"
        );
        assert_eq!(page.text_about("excel"), None);
        assert_eq!(
            page.text_about("drill|excel| s21").unwrap(),
            "Worst |S21|\nDrill"
        );
    }
}
