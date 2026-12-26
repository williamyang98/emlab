//! Immutable config classes: built from keyword arguments, copied with changes by `replace`, and
//! printed field by field.

use pyo3::{
    exceptions::PyTypeError,
    prelude::*,
    types::{PyAny, PyDict},
};

use crate::value_err;

/// Passes each keyword argument of `function` to `set`, which returns `false` for a name it does
/// not know. A `TypeError` from `set` is reported with the argument's name.
pub(crate) fn set_fields(
    function: &str,
    fields: Option<&Bound<'_, PyDict>>,
    mut set: impl FnMut(&str, &Bound<'_, PyAny>) -> PyResult<bool>,
) -> PyResult<()> {
    for (name, value) in fields.into_iter().flatten() {
        let py = value.py();
        let name: String = name.extract()?;
        match set(&name, &value) {
            Ok(true) => {}
            Ok(false) => {
                return Err(PyTypeError::new_err(format!(
                    "{function}() got an unexpected keyword argument '{name}'"
                )));
            }
            Err(err) if err.is_instance_of::<PyTypeError>(py) => {
                return Err(PyTypeError::new_err(format!(
                    "argument '{name}': {}",
                    err.value(py)
                )));
            }
            Err(err) => return Err(err),
        }
    }
    Ok(())
}

/// What a `set` of [`set_fields`] returns for a name that it does not know. `renamed` has the names from
/// before sizes were diameters: the old name, the new one, and how its value differs.
pub(crate) fn unknown_field(name: &str, renamed: &[(&str, &str, &str)]) -> PyResult<bool> {
    match renamed.iter().find(|(old, _, _)| *old == name) {
        Some((_, new, value)) => Err(PyTypeError::new_err(format!("it is {new} now, {value}"))),
        None => Ok(false),
    }
}

/// `from_name` of `name` in lower case, or a `ValueError` that lists `names`.
pub(crate) fn preset_named<P>(
    name: &str,
    from_name: impl Fn(&str) -> Option<P>,
    names: &[String],
) -> PyResult<P> {
    from_name(&name.to_ascii_lowercase()).ok_or_else(|| {
        let names = names.join("', '");
        value_err(format!("Invalid preset '{name}': expected one of '{names}'"))
    })
}

/// Whether `fields` has a value, even `None`, for `name`.
pub(crate) fn given(fields: Option<&Bound<'_, PyDict>>, name: &str) -> PyResult<bool> {
    fields.map_or(Ok(false), |f| f.contains(name))
}

pub(crate) fn float_repr(value: impl Into<Option<f64>>) -> String {
    value.into().map_or_else(|| "None".to_owned(), |v| format!("{v:?}"))
}

/// `class(name=value, ...)`.
pub(crate) fn class_repr(class: &str, fields: &[(&str, String)]) -> String {
    let fields: Vec<_> = fields.iter().map(|(name, value)| format!("{name}={value}")).collect();
    format!("{class}({})", fields.join(", "))
}

/// An `f32` as the shortest decimal that reads back as it, so that Python sees the 4.4 it was
/// given and not 4.400000095367432.
pub(crate) fn short_f64(value: f32) -> f64 {
    value.to_string().parse().unwrap_or(f64::from(value))
}
