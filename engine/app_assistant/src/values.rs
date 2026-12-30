//! The values of controls, as a model writes them and as the page shows them.

use serde::Deserialize;
use serde_json::Value;

use crate::outline::Item;

/// Models also write a number or `true` where a text is asked for.
pub(crate) fn any_text<'de, D: serde::Deserializer<'de>>(
    value: D,
) -> Result<Option<String>, D::Error> {
    Ok(match Value::deserialize(value)? {
        Value::Null => None,
        Value::String(text) => Some(text).filter(|text| !text.trim().is_empty()),
        Value::Bool(is_on) => Some(if is_on { "on" } else { "off" }.to_owned()),
        other => Some(other.to_string()),
    })
}

/// What a control is set to.
pub(crate) fn set_to(item: &Item) -> String {
    match item.is_on {
        Some(true) => "on".to_owned(),
        Some(false) => "off".to_owned(),
        None => item.value.clone(),
    }
}

/// Whether a control that shows `shown` has the value that a model asks for.
pub(crate) fn is_value(wanted: &str, shown: &str) -> bool {
    let (wanted, shown) = (wanted.trim(), shown.trim());
    if wanted.eq_ignore_ascii_case(shown) {
        return true;
    }
    let (Some(("", wanted, wanted_unit)), Some((_, shown, shown_unit))) =
        (split_number(wanted), split_number(shown))
    else {
        return false;
    };
    let same_unit = wanted_unit.is_empty()
        || shown_unit.is_empty()
        || wanted_unit.eq_ignore_ascii_case(shown_unit);
    // A field with 0.33 can be of 0.328
    let digits = shown.split_once('.').map_or(0, |(_, digits)| digits.len());
    let half_a_digit = 0.5001 * 0.1_f64.powi(digits as i32);
    let (Ok(wanted), Ok(shown)) = (wanted.parse::<f64>(), shown.parse::<f64>()) else {
        return false;
    };
    same_unit && (wanted - shown).abs() <= half_a_digit
}

/// What is before the first number in `text`, the number, and what is after it.
pub(crate) fn split_number(text: &str) -> Option<(&str, &str, &str)> {
    let start = text.find(|c: char| c.is_ascii_digit())?;
    let start = if text[..start].ends_with('-') {
        start - 1
    } else {
        start
    };
    let is_part = |c: char| c.is_ascii_digit() || c == '.';
    let end = text[start + 1..]
        .find(|c| !is_part(c))
        .map_or(text.len(), |i| start + 1 + i);
    Some((text[..start].trim(), &text[start..end], text[end..].trim()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn values_are_compared_as_the_field_shows_them() {
        for (wanted, shown) in [
            ("90", "90.0 Ω"),
            ("90 Ω", "90.0 Ω"),
            ("0.328", "0.33 mm"),
            ("4.4", "εr 4.40"),
            ("-3", "-3.0 dB"),
            ("Differential", "differential"),
            ("on", "on"),
        ] {
            assert!(is_value(wanted, shown), "{wanted} is {shown}");
        }
        for (wanted, shown) in [
            ("90", "95.0 Ω"),
            ("90", "9 Ω"),
            ("8 mil", "8.0 mm"),
            ("3", "-3.0 dB"),
            ("differential", "single-ended"),
            ("L2", "2"),
        ] {
            assert!(!is_value(wanted, shown), "{wanted} isn't {shown}");
        }
    }
}
