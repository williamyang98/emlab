//! Boards that are only in the repository, so not in the browser or a downloaded app.

use std::path::{Path, PathBuf};

use pcb_import::{BadFiles, PcbBoard, PcbImportError, load_gerber_dir};

pub(crate) fn data_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data")
}

pub(crate) fn is_available() -> bool {
    cfg!(not(target_arch = "wasm32")) && data_dir().is_dir()
}

pub(crate) fn olimex() -> Result<PcbBoard, PcbImportError> {
    load_gerber_dir(&data_dir().join("boards/olimex_esp32_poe_m2/gerbers"), None, BadFiles::Reject)
}

/// The folder of a case of Antmicro's board.
pub(crate) fn antmicro_dir(case: &str) -> PathBuf {
    data_dir().join("measured/antmicro_si_board").join(case)
}

pub(crate) fn antmicro(case: &str) -> Result<PcbBoard, PcbImportError> {
    load_gerber_dir(&antmicro_dir(case).join("gerbers"), None, BadFiles::Reject)
}
