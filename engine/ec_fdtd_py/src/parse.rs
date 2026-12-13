use cgmath::Vector3;
use ec_fdtd_3d::{
    FieldComponent, FieldTarget, FieldVector, OverflowPolicy, ProbeReduction,
    cpml::PmlConfig,
};
use gpu_common::primitives::Axis3D;
use ndarray::{Array1, Array3};
use numpy::{PyReadonlyArray1, PyReadonlyArray3};
use pyo3::{
    exceptions::PyValueError,
    prelude::*,
    types::PyAny,
};
use remote_workbench::{
    page_remote::{OVERVIEW_TAB, PLOTS_TAB, TABLES_TAB},
    visualiser_ui::{camera::CameraView, ui::TabId},
};

pub(crate) fn parse_axis(s: &str) -> PyResult<Axis3D> {
    match s.to_ascii_lowercase().as_str() {
        "x" => Ok(Axis3D::X),
        "y" => Ok(Axis3D::Y),
        "z" => Ok(Axis3D::Z),
        _ => Err(PyValueError::new_err(format!(
            "Invalid axis '{s}': expected 'x', 'y', or 'z'"
        ))),
    }
}

pub(crate) fn parse_field_component(s: &str) -> PyResult<FieldComponent> {
    match s.to_ascii_lowercase().as_str() {
        "vx" => Ok(FieldComponent::Voltage(Axis3D::X)),
        "vy" => Ok(FieldComponent::Voltage(Axis3D::Y)),
        "vz" => Ok(FieldComponent::Voltage(Axis3D::Z)),
        "ix" => Ok(FieldComponent::Current(Axis3D::X)),
        "iy" => Ok(FieldComponent::Current(Axis3D::Y)),
        "iz" => Ok(FieldComponent::Current(Axis3D::Z)),
        "edge_ix" | "i_edge_x" | "edge_current_x" => Ok(FieldComponent::EdgeCurrent(Axis3D::X)),
        "edge_iy" | "i_edge_y" | "edge_current_y" => Ok(FieldComponent::EdgeCurrent(Axis3D::Y)),
        "edge_iz" | "i_edge_z" | "edge_current_z" => Ok(FieldComponent::EdgeCurrent(Axis3D::Z)),
        _ => Err(PyValueError::new_err(format!(
            "Invalid field component '{s}': expected 'vx', 'vy', 'vz', 'ix', 'iy', 'iz', 'edge_ix', 'edge_iy', or 'edge_iz'"
        ))),
    }
}

pub(crate) fn parse_field_vector(s: &str) -> PyResult<FieldVector> {
    match s.to_ascii_lowercase().as_str() {
        "v" | "voltage" => Ok(FieldVector::Voltage),
        "i" | "current" => Ok(FieldVector::Current),
        "edge" | "edge_current" | "i_edge" => Ok(FieldVector::EdgeCurrent),
        _ => Err(PyValueError::new_err(format!(
            "Invalid field vector '{s}': expected 'v'/'voltage', 'i'/'current', or 'edge_current'"
        ))),
    }
}

pub(crate) fn parse_field_target(s: &str) -> PyResult<FieldTarget> {
    match s.to_ascii_lowercase().as_str() {
        "vx" => Ok(FieldTarget::Voltage(Axis3D::X)),
        "vy" => Ok(FieldTarget::Voltage(Axis3D::Y)),
        "vz" => Ok(FieldTarget::Voltage(Axis3D::Z)),
        "ix" => Ok(FieldTarget::Current(Axis3D::X)),
        "iy" => Ok(FieldTarget::Current(Axis3D::Y)),
        "iz" => Ok(FieldTarget::Current(Axis3D::Z)),
        "rx" => Ok(FieldTarget::Resistance(Axis3D::X)),
        "ry" => Ok(FieldTarget::Resistance(Axis3D::Y)),
        "rz" => Ok(FieldTarget::Resistance(Axis3D::Z)),
        "cx" => Ok(FieldTarget::Capacitance(Axis3D::X)),
        "cy" => Ok(FieldTarget::Capacitance(Axis3D::Y)),
        "cz" => Ok(FieldTarget::Capacitance(Axis3D::Z)),
        "lx" => Ok(FieldTarget::Inductance(Axis3D::X)),
        "ly" => Ok(FieldTarget::Inductance(Axis3D::Y)),
        "lz" => Ok(FieldTarget::Inductance(Axis3D::Z)),
        "alpha_x" | "alphax" => Ok(FieldTarget::Alpha(Axis3D::X)),
        "alpha_y" | "alphay" => Ok(FieldTarget::Alpha(Axis3D::Y)),
        "alpha_z" | "alphaz" => Ok(FieldTarget::Alpha(Axis3D::Z)),
        "beta_x" | "betax" => Ok(FieldTarget::Beta(Axis3D::X)),
        "beta_y" | "betay" => Ok(FieldTarget::Beta(Axis3D::Y)),
        "beta_z" | "betaz" => Ok(FieldTarget::Beta(Axis3D::Z)),
        "phi_x" | "phix" => Ok(FieldTarget::Phi(Axis3D::X)),
        "phi_y" | "phiy" => Ok(FieldTarget::Phi(Axis3D::Y)),
        "phi_z" | "phiz" => Ok(FieldTarget::Phi(Axis3D::Z)),
        "epsilon_r" | "eps_r" => Ok(FieldTarget::EpsilonR),
        "sigma_k" | "sigma" => Ok(FieldTarget::SigmaK),
        "mu_r" => Ok(FieldTarget::MuR),
        _ => Err(PyValueError::new_err(format!(
            "Invalid field target '{s}': expected Vx..Iz, Rx..Lz, alpha_x..phi_z, epsilon_r, sigma_k, or mu_r"
        ))),
    }
}

pub(crate) fn parse_reduction(s: &str) -> PyResult<ProbeReduction> {
    match s.to_ascii_lowercase().as_str() {
        "sum" => Ok(ProbeReduction::Sum),
        "mean" | "avg" => Ok(ProbeReduction::Mean),
        "max_abs" | "maxabs" => Ok(ProbeReduction::MaxAbs),
        "sum_squares" | "sumsquares" | "energy" => Ok(ProbeReduction::SumSquares),
        _ => Err(PyValueError::new_err(format!(
            "Invalid probe reduction '{s}': expected 'sum', 'mean', 'max_abs', or 'sum_squares'"
        ))),
    }
}

pub(crate) fn parse_overflow_policy(s: &str) -> PyResult<OverflowPolicy> {
    match s.to_ascii_lowercase().as_str() {
        "drop_oldest" | "drop-oldest" => Ok(OverflowPolicy::DropOldest),
        "drop_newest" | "drop-newest" => Ok(OverflowPolicy::DropNewest),
        "block" => Ok(OverflowPolicy::Block),
        _ => Err(PyValueError::new_err(format!(
            "Invalid overflow policy '{s}': expected 'drop_oldest', 'drop_newest', or 'block'"
        ))),
    }
}

pub(crate) fn parse_camera_view(s: &str) -> PyResult<CameraView> {
    match s.to_ascii_lowercase().as_str() {
        "iso" | "isometric" => Ok(CameraView::Iso),
        "x" => Ok(CameraView::Axis(Axis3D::X)),
        "y" => Ok(CameraView::Axis(Axis3D::Y)),
        "z" => Ok(CameraView::Axis(Axis3D::Z)),
        _ => Err(PyValueError::new_err(format!(
            "Invalid camera view '{s}': expected 'iso', 'x', 'y', or 'z'"
        ))),
    }
}

/// A tab by its short name: `"overview"` (or `"metrics"`), `"plots"`, `"tables"` (in Remote
/// View), or `"setup"`, `"geometry"`, `"layers"` (in Workbench).
pub(crate) fn parse_tab(s: &str) -> PyResult<TabId> {
    match s.to_ascii_lowercase().as_str() {
        "overview" | "metrics" => Ok(OVERVIEW_TAB),
        "plots" => Ok(PLOTS_TAB),
        "tables" => Ok(TABLES_TAB),
        "setup" => Ok(TabId::SETUP),
        "geometry" => Ok(TabId::GEOMETRY),
        "layers" => Ok(TabId::LAYERS),
        _ => Err(PyValueError::new_err(format!(
            "Invalid tab '{s}': expected 'overview', 'metrics', 'plots', 'tables', 'setup', 'geometry', or 'layers'"
        ))),
    }
}

pub(crate) fn parse_pml_config(pml: Option<&Bound<'_, PyAny>>) -> PyResult<PmlConfig> {
    let Some(obj) = pml else {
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
        cfg.thickness.x = ec_fdtd_3d::cpml::PmlFaceThickness::uniform(px);
        cfg.thickness.y = ec_fdtd_3d::cpml::PmlFaceThickness::uniform(py);
        cfg.thickness.z = ec_fdtd_3d::cpml::PmlFaceThickness::uniform(pz);
        return Ok(cfg);
    }
    Err(PyValueError::new_err(
        "pml must be None, an int (uniform thickness), or a 3-tuple (px, py, pz)",
    ))
}

pub(crate) fn parse_stride_2d(stride: Option<&Bound<'_, PyAny>>) -> PyResult<[usize; 2]> {
    let Some(obj) = stride else {
        return Ok([1, 1]);
    };
    if obj.is_none() {
        return Ok([1, 1]);
    }
    if let Ok(s) = obj.extract::<usize>() {
        if s == 0 {
            return Err(PyValueError::new_err("stride must be >= 1"));
        }
        return Ok([s, s]);
    }
    if let Ok((s0, s1)) = obj.extract::<(usize, usize)>() {
        if s0 == 0 || s1 == 0 {
            return Err(PyValueError::new_err("stride entries must be >= 1"));
        }
        return Ok([s0, s1]);
    }
    Err(PyValueError::new_err(
        "stride must be None, a positive int, or a 2-tuple (s0, s1)",
    ))
}

pub(crate) fn parse_stride_3d(stride: Option<&Bound<'_, PyAny>>) -> PyResult<[usize; 3]> {
    let Some(obj) = stride else {
        return Ok([1, 1, 1]);
    };
    if obj.is_none() {
        return Ok([1, 1, 1]);
    }
    if let Ok(s) = obj.extract::<usize>() {
        if s == 0 {
            return Err(PyValueError::new_err("stride must be >= 1"));
        }
        return Ok([s, s, s]);
    }
    if let Ok((sx, sy, sz)) = obj.extract::<(usize, usize, usize)>() {
        if sx == 0 || sy == 0 || sz == 0 {
            return Err(PyValueError::new_err("stride entries must be >= 1"));
        }
        return Ok([sx, sy, sz]);
    }
    Err(PyValueError::new_err(
        "stride must be None, a positive int, or a 3-tuple (sx, sy, sz)",
    ))
}

pub(crate) fn extract_array1_f32(obj: &Bound<'_, PyAny>) -> PyResult<Array1<f32>> {
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<f32>>() {
        return Ok(arr.as_array().to_owned());
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<f64>>() {
        return Ok(arr.as_array().mapv(|v| v as f32));
    }
    let vec: Vec<f32> = obj.extract()?;
    Ok(Array1::from_vec(vec))
}

pub(crate) fn extract_array3_f32(
    obj: &Bound<'_, PyAny>,
    expected_shape: [usize; 3],
) -> PyResult<Array3<f32>> {
    let arr = if let Ok(a) = obj.extract::<PyReadonlyArray3<f32>>() {
        a.as_array().to_owned()
    } else if let Ok(a) = obj.extract::<PyReadonlyArray3<f64>>() {
        a.as_array().mapv(|v| v as f32)
    } else {
        return Err(PyValueError::new_err(
            "Expected a 3D float32 or float64 NumPy array of shape (nz, ny, nx)",
        ));
    };
    let actual = arr.raw_dim();
    if [actual[0], actual[1], actual[2]] != expected_shape {
        return Err(PyValueError::new_err(format!(
            "Array shape ({}, {}, {}) does not match expected shape ({}, {}, {})",
            actual[0], actual[1], actual[2], expected_shape[0], expected_shape[1], expected_shape[2]
        )));
    }
    Ok(arr)
}

pub(crate) fn parse_vec3_u32(v: (u32, u32, u32)) -> Vector3<u32> {
    Vector3::new(v.0, v.1, v.2)
}
