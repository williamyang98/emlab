use cgmath::Vector3;
use ec_fdtd_3d::{
    cpml::{PmlConfig, PmlFaceThickness},
    field_component::FieldComponent,
    probes::ProbeReduction,
};
use gpu_common::primitives::Axis3D;
use ndarray::{Array1, Array2, Array3};
use numpy::{PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3};
use pyo3::{
    exceptions::PyValueError,
    prelude::*,
};
use visualiser_ui::app::ViewerKind;

pub fn parse_axis(s: &str) -> PyResult<Axis3D> {
    match s.trim().to_ascii_lowercase().as_str() {
        "x" => Ok(Axis3D::X),
        "y" => Ok(Axis3D::Y),
        "z" => Ok(Axis3D::Z),
        other => Err(PyValueError::new_err(format!(
            "Invalid axis '{other}'; expected one of 'x', 'y', 'z'"
        ))),
    }
}

pub fn parse_field_component(s: &str) -> PyResult<FieldComponent> {
    match s.trim().to_ascii_lowercase().as_str() {
        "vx" | "voltage_x" => Ok(FieldComponent::Voltage(Axis3D::X)),
        "vy" | "voltage_y" => Ok(FieldComponent::Voltage(Axis3D::Y)),
        "vz" | "voltage_z" => Ok(FieldComponent::Voltage(Axis3D::Z)),
        "ix" | "current_x" => Ok(FieldComponent::Current(Axis3D::X)),
        "iy" | "current_y" => Ok(FieldComponent::Current(Axis3D::Y)),
        "iz" | "current_z" => Ok(FieldComponent::Current(Axis3D::Z)),
        "edge_ix" | "edge_current_x" | "jx" => Ok(FieldComponent::EdgeCurrent(Axis3D::X)),
        "edge_iy" | "edge_current_y" | "jy" => Ok(FieldComponent::EdgeCurrent(Axis3D::Y)),
        "edge_iz" | "edge_current_z" | "jz" => Ok(FieldComponent::EdgeCurrent(Axis3D::Z)),
        other => Err(PyValueError::new_err(format!(
            "Invalid field '{other}'; expected one of 'vx', 'vy', 'vz', 'ix', 'iy', 'iz', 'edge_ix', 'edge_iy', 'edge_iz'"
        ))),
    }
}

pub fn parse_reduction(s: &str) -> PyResult<ProbeReduction> {
    match s.trim().to_ascii_lowercase().as_str() {
        "sum" => Ok(ProbeReduction::Sum),
        "mean" | "avg" | "average" => Ok(ProbeReduction::Mean),
        "max_abs" | "maxabs" | "peak" => Ok(ProbeReduction::MaxAbs),
        "sum_squares" | "sumsquares" | "energy" => Ok(ProbeReduction::SumSquares),
        other => Err(PyValueError::new_err(format!(
            "Invalid reduction '{other}'; expected one of 'sum', 'mean', 'max_abs', 'sum_squares'"
        ))),
    }
}

pub fn parse_viewer_kind(s: &str) -> PyResult<ViewerKind> {
    match s.trim().to_ascii_lowercase().as_str() {
        "volume" | "volume3d" | "3d" => Ok(ViewerKind::Volume3D),
        "slice" | "slice2d" | "2d" => Ok(ViewerKind::Slice2D),
        other => Err(PyValueError::new_err(format!(
            "Invalid viewer '{other}'; expected 'volume' ('3d') or 'slice' ('2d')"
        ))),
    }
}

/// Parses a flexible Python CPML thickness specification:
/// - `None` or `0`: CPML disabled
/// - `int` `n`: uniform `n` cells on all 6 faces
/// - `(px, py, pz)`: symmetric per-axis thicknesses
/// - `(x_neg, x_pos, y_neg, y_pos, z_neg, z_pos)`: per-face thicknesses
pub fn parse_pml_config(obj: Option<&Bound<'_, PyAny>>) -> PyResult<PmlConfig> {
    let Some(obj) = obj else {
        return Ok(PmlConfig::disabled());
    };
    if obj.is_none() {
        return Ok(PmlConfig::disabled());
    }
    if let Ok(n) = obj.extract::<usize>() {
        return Ok(if n == 0 {
            PmlConfig::disabled()
        } else {
            PmlConfig::uniform(n)
        });
    }
    if let Ok((px, py, pz)) = obj.extract::<(usize, usize, usize)>() {
        let mut cfg = PmlConfig::uniform(0);
        cfg.thickness = Vector3::new(
            PmlFaceThickness::uniform(px),
            PmlFaceThickness::uniform(py),
            PmlFaceThickness::uniform(pz),
        );
        return Ok(cfg);
    }
    if let Ok((xn, xp, yn, yp, zn, zp)) =
        obj.extract::<(usize, usize, usize, usize, usize, usize)>()
    {
        let mut cfg = PmlConfig::uniform(0);
        cfg.thickness = Vector3::new(
            PmlFaceThickness { neg: xn, pos: xp },
            PmlFaceThickness { neg: yn, pos: yp },
            PmlFaceThickness { neg: zn, pos: zp },
        );
        return Ok(cfg);
    }
    Err(PyValueError::new_err(
        "Invalid pml specification; expected None, int, (px, py, pz), or (x_neg, x_pos, y_neg, y_pos, z_neg, z_pos)",
    ))
}

pub fn parse_vec3_usize(v: (usize, usize, usize), name: &str) -> PyResult<Vector3<usize>> {
    if v.0 == 0 || v.1 == 0 || v.2 == 0 {
        return Err(PyValueError::new_err(format!(
            "{name} must be > 0 on every axis (got {v:?})"
        )));
    }
    Ok(Vector3::new(v.0, v.1, v.2))
}

pub fn parse_vec3_u32(v: (u32, u32, u32)) -> Vector3<u32> {
    Vector3::new(v.0, v.1, v.2)
}

pub fn parse_vec3_f32(v: (f32, f32, f32), name: &str) -> PyResult<Vector3<f32>> {
    if !v.0.is_finite() || !v.1.is_finite() || !v.2.is_finite() || v.0 <= 0.0 || v.1 <= 0.0 || v.2 <= 0.0 {
        return Err(PyValueError::new_err(format!(
            "{name} must be finite and positive on every axis (got {v:?})"
        )));
    }
    Ok(Vector3::new(v.0, v.1, v.2))
}

pub fn extract_array1_f32(obj: &Bound<'_, PyAny>) -> PyResult<Array1<f32>> {
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, f32>>() {
        return Ok(arr.as_array().to_owned());
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, f64>>() {
        return Ok(arr.as_array().mapv(|x| x as f32));
    }
    if let Ok(vec) = obj.extract::<Vec<f32>>() {
        return Ok(Array1::from_vec(vec));
    }
    Err(PyValueError::new_err(
        "Expected a 1D float32/float64 NumPy array or sequence of floats",
    ))
}

pub fn extract_array2_f32(obj: &Bound<'_, PyAny>, num_sources: usize) -> PyResult<Array2<f32>> {
    if let Ok(arr) = obj.extract::<PyReadonlyArray2<'_, f32>>() {
        return Ok(arr.as_array().to_owned());
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray2<'_, f64>>() {
        return Ok(arr.as_array().mapv(|x| x as f32));
    }
    // Convenience: allow a 1D waveform array when the simulation has exactly 1 source.
    if num_sources == 1 {
        if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, f32>>() {
            let n = arr.as_array().len();
            let owned = arr.as_array().to_owned();
            return owned
                .into_shape_with_order((1, n))
                .map_err(|e| PyValueError::new_err(format!("Failed to reshape 1D waveform: {e}")));
        }
        if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, f64>>() {
            let n = arr.as_array().len();
            let owned = arr.as_array().mapv(|x| x as f32);
            return owned
                .into_shape_with_order((1, n))
                .map_err(|e| PyValueError::new_err(format!("Failed to reshape 1D waveform: {e}")));
        }
    }
    Err(PyValueError::new_err(
        "Expected a 2D float32/float64 NumPy array of shape (num_sources, num_steps) (or 1D when num_sources == 1)",
    ))
}

pub fn extract_matrix_f32(obj: &Bound<'_, PyAny>) -> PyResult<Array2<f32>> {
    if let Ok(arr) = obj.extract::<PyReadonlyArray2<'_, f32>>() {
        return Ok(arr.as_array().to_owned());
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray2<'_, f64>>() {
        return Ok(arr.as_array().mapv(|x| x as f32));
    }
    Err(PyValueError::new_err(
        "Expected a 2D float32/float64 NumPy array of shape (num_samples, num_probes)",
    ))
}

pub fn extract_array3_f32(obj: &Bound<'_, PyAny>, expected_shape: [usize; 3]) -> PyResult<Array3<f32>> {
    let arr = if let Ok(a) = obj.extract::<PyReadonlyArray3<'_, f32>>() {
        a.as_array().to_owned()
    } else if let Ok(a) = obj.extract::<PyReadonlyArray3<'_, f64>>() {
        a.as_array().mapv(|x| x as f32)
    } else {
        return Err(PyValueError::new_err(
            "Expected a 3D float32/float64 NumPy array of shape (nz, ny, nx)",
        ));
    };
    if arr.shape() != expected_shape {
        return Err(PyValueError::new_err(format!(
            "Array shape {:?} does not match expected shape {:?}",
            arr.shape(),
            expected_shape
        )));
    }
    Ok(arr)
}
