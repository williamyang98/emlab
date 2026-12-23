//! Material Design 3 looks for egui's own widgets, so that pages keep calling `ui.button`,
//! `DragValue` and `ComboBox` and still get them.
//!
//! egui asks a [`StyleProvider`] for the look of each button, text field and checkbox, and tells it
//! the widget's classes. [`MaterialStyle`] uses them to tell what you press from what you fill in:
//!
//! | Widget | Look |
//! | --- | --- |
//! | `Button` | Tonal fill |
//! | [`filled_button`] | Accent fill: the one main action of a panel |
//! | [`tone_button`] | Fill tinted by a [`Tone`] |
//! | [`icon_button`] | Just the icon, with a fill on hover |
//! | `DragValue`, `ComboBox`, `TextEdit` | Outlined field, with an accent outline in focus |
//! | [`checkbox`] | Outlined box that fills with the accent |
//!
//! This needs egui's `experimental` feature, which only makes the types here public.

use egui::{
    Button, Checkbox, Color32, ComboBox, Context, CornerRadius, DragValue, Frame, IntoAtoms, Margin,
    Response, Stroke, Ui,
    class::{ClassName, HasClasses as _},
    style::WidgetVisuals,
    theme::{DefaultStyle, StyleProvider},
    vec2,
    widget_style::{ButtonStyle, CheckboxStyle, StyleArgs, TextEditStyle, WidgetState},
};

use super::theme::{CONTROL_HEIGHT, MaterialIcon, Palette, Tone, WIDGET_RADIUS};

const CLASS_FILLED: ClassName = ClassName::from_static("workbench::filled");
const CLASS_CHECKED: ClassName = ClassName::from_static("workbench::checked");

/// The [`StyleProvider`] of the widgets that the [module](self) lists. Colours and spacing that a
/// page sets on its `Ui` still apply.
#[derive(Clone, Copy, Debug)]
pub struct MaterialStyle;

impl MaterialStyle {
    pub fn register(ctx: &Context) {
        ctx.replace_widget_theme::<ButtonStyle>(Self);
        ctx.replace_widget_theme::<TextEditStyle>(Self);
        ctx.replace_widget_theme::<CheckboxStyle>(Self);
    }
}

/// `container` under Material's state layer: a little of the colour of its content, more when pressed.
fn state_layer(container: Color32, content: Color32, state: WidgetState) -> Color32 {
    let amount = match state {
        WidgetState::Noninteractive | WidgetState::Inactive => 0.0,
        WidgetState::Hovered => 0.08,
        WidgetState::Active => 0.16,
    };
    container.lerp_to_gamma(content, amount)
}

/// The outline of a field or an empty checkbox. A stroke set on the `Ui` wins, as
/// [`with_dirty_outline`](super::with_dirty_outline) does.
fn outline(visuals: &WidgetVisuals, pal: &Palette, state: WidgetState) -> Stroke {
    if !visuals.bg_stroke.is_empty() {
        return visuals.bg_stroke;
    }
    match state {
        WidgetState::Active => Stroke::new(2.0, pal.accent),
        WidgetState::Hovered => Stroke::new(1.0, pal.text),
        WidgetState::Noninteractive | WidgetState::Inactive => Stroke::new(1.0, pal.outline),
    }
}

fn outlined_field(frame: Frame, stroke: Stroke) -> Frame {
    Frame {
        fill: Color32::TRANSPARENT,
        corner_radius: CornerRadius::same(WIDGET_RADIUS),
        ..frame
    }
    .apply_stroke_and_expansion_without_layout_shift(stroke, 0.0)
}

impl StyleProvider<ButtonStyle> for MaterialStyle {
    fn style(&mut self, args: &StyleArgs<'_>) -> ButtonStyle {
        let mut button: ButtonStyle = DefaultStyle.style(args);
        let layout = &mut button.atom_layout;
        let visuals = &args.style.visuals;
        let pal = Palette::of(visuals.dark_mode);
        let has = |class: &ClassName| args.classes.has_class(class);

        if has(&DragValue::CLASS) || has(&ComboBox::CLASS) {
            let state = if has(&ComboBox::CLASS_OPEN) { WidgetState::Active } else { args.state };
            let stroke = outline(visuals.widgets.state(args.state), pal, state);
            layout.frame = outlined_field(layout.frame, stroke);
            // A value doesn't brighten on hover
            layout.text_style.color = visuals.text_color();
            return button;
        }
        if has(&Button::CLASS_NO_FRAME) {
            return button;
        }

        let is_hidden = has(&Button::CLASS_HIDE_FRAME_WHEN_INACTIVE);
        if is_hidden && has(&Button::CLASS_SMALL) {
            layout.min_size = vec2(CONTROL_HEIGHT, CONTROL_HEIGHT);
            layout.frame.inner_margin = Margin::symmetric(3, 0);
        }
        layout.frame.corner_radius = CornerRadius::same(WIDGET_RADIUS);

        let colors = if has(&CLASS_FILLED) {
            Some((pal.accent, pal.on_accent))
        } else if let Some(tone) = Tone::ALL.into_iter().find(|tone| has(&tone.class())) {
            let color = tone.color(visuals.dark_mode);
            Some((tone.container(visuals.dark_mode), color))
        } else if has(&Button::CLASS_SELECTED) {
            Some((visuals.selection.bg_fill, visuals.selection.stroke.color))
        } else {
            None
        };
        if let Some((container, content)) = colors {
            layout.frame.fill = state_layer(container, content, args.state);
            layout.text_style.color = content;
        }
        button
    }
}

impl StyleProvider<TextEditStyle> for MaterialStyle {
    fn style(&mut self, args: &StyleArgs<'_>) -> TextEditStyle {
        let mut field: TextEditStyle = DefaultStyle.style(args);
        if !args.classes.has_class(&egui::TextEdit::CLASS_READ_ONLY) {
            let visuals = &args.style.visuals;
            let pal = Palette::of(visuals.dark_mode);
            let stroke = outline(visuals.widgets.state(args.state), pal, args.state);
            field.atom_layout.frame = outlined_field(field.atom_layout.frame, stroke);
        }
        field
    }
}

impl StyleProvider<CheckboxStyle> for MaterialStyle {
    fn style(&mut self, args: &StyleArgs<'_>) -> CheckboxStyle {
        let mut checkbox: CheckboxStyle = DefaultStyle.style(args);
        let visuals = &args.style.visuals;
        let pal = Palette::of(visuals.dark_mode);
        let widget = visuals.widgets.state(args.state);
        let frame = &mut checkbox.checkbox_frame;
        frame.corner_radius = CornerRadius::same(3);
        if args.classes.has_class(&CLASS_CHECKED) {
            frame.fill = state_layer(pal.accent, pal.on_accent, args.state);
            frame.stroke = widget.bg_stroke;
            checkbox.check_stroke = Stroke::new(2.0, pal.on_accent);
        } else {
            // egui doesn't say whether it is checked, so the tick of a plain `ui.checkbox` has to
            // show on the empty box.
            frame.fill = Color32::TRANSPARENT;
            frame.stroke = outline(widget, pal, args.state);
            frame.stroke.width = frame.stroke.width.max(1.5);
            checkbox.check_stroke = Stroke::new(2.0, pal.accent);
        }
        checkbox
    }
}

/// The main action of a panel or page, such as `Calculate`, filled with the accent. Use one per panel,
/// so that it stands out.
pub fn filled_button<'a>(content: impl IntoAtoms<'a>) -> Button<'a> {
    Button::new(content).with_class(CLASS_FILLED)
}

/// A button with just an icon, filled only on hover. Say what it does with `on_hover_text`.
pub fn icon_button(icon: MaterialIcon) -> Button<'static> {
    Button::new(icon).small().frame_when_inactive(false)
}

/// Like `ui.checkbox`, but the box fills with the accent when it is checked.
pub fn checkbox<'a>(ui: &mut Ui, checked: &'a mut bool, content: impl IntoAtoms<'a>) -> Response {
    let is_checked = *checked;
    ui.add(Checkbox::new(checked, content).with_class_if(CLASS_CHECKED, is_checked))
}

/// A button tinted by `tone` (e.g. a green "Run all", an amber "Pause").
pub fn tone_button(ui: &mut Ui, tone: Tone, text: impl Into<String>) -> Response {
    ui.add(Button::new(text.into()).with_class(tone.class()))
}

#[cfg(test)]
mod tests {
    use egui::{Theme, class::Classes};

    use super::*;

    fn button_style(theme: Theme, classes: &[ClassName], state: WidgetState) -> ButtonStyle {
        let ctx = Context::default();
        super::super::theme::install(&ctx);
        ctx.set_theme(theme);
        let mut style = None;
        let mut out = ctx.run_ui(egui::RawInput::default(), |ui| {
            let mut set = Classes::default();
            for class in classes {
                set.add_class(class);
            }
            style = Some(ui.ctx().get_widget_style::<ButtonStyle>(&StyleArgs {
                classes: &set,
                state,
                stack: ui.stack(),
                style: ui.style(),
                ctx: ui.ctx(),
            }));
        });
        out.textures_delta.clear();
        style.unwrap()
    }

    #[test]
    fn fields_are_outlined_and_buttons_are_filled() {
        for (theme, pal) in [(Theme::Dark, &Palette::DARK), (Theme::Light, &Palette::LIGHT)] {
            let button = button_style(theme, &[], WidgetState::Inactive).atom_layout.frame;
            assert_eq!((button.fill, button.stroke), (pal.surface, Stroke::NONE));

            for class in [DragValue::CLASS, ComboBox::CLASS] {
                let field = button_style(theme, &[class], WidgetState::Inactive).atom_layout.frame;
                assert_eq!(field.fill, Color32::TRANSPARENT);
                assert_eq!(field.stroke.color, pal.outline);
                // The outline doesn't make it larger than a button
                assert_eq!(field.total_margin(), button.total_margin());
            }
        }
    }

    #[test]
    fn hovering_changes_every_kind_of_button() {
        let kinds: [&[ClassName]; 5] = [
            &[],
            &[CLASS_FILLED],
            &[Tone::Pass.class()],
            &[Button::CLASS_SELECTED],
            &[Button::CLASS_HIDE_FRAME_WHEN_INACTIVE, Button::CLASS_SMALL],
        ];
        for theme in [Theme::Dark, Theme::Light] {
            for classes in kinds {
                let fill = |state| button_style(theme, classes, state).atom_layout.frame.fill;
                assert_ne!(fill(WidgetState::Inactive), fill(WidgetState::Hovered), "{classes:?}");
                assert_ne!(fill(WidgetState::Hovered), fill(WidgetState::Active), "{classes:?}");
            }
        }
    }
}
