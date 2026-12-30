//! Loading a board from files of any type, picked one by one or from a folder on disk.

use std::{borrow::Cow, path::Path};

use pcb_stackup::PcbStackup;

use crate::{
    board::{PcbBoard, SourceFileInfo},
    error::PcbImportError,
    gbrjob::load_sources,
    kicad::load_kicad_pcb,
};

/// What to do with a file that belongs to the board, but can't be read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BadFiles {
    /// Fail with the reason.
    Reject,
    /// Import the rest, and list the file in [`PcbBoard::import_problems`]. A board needs at least one
    /// copper layer that can be read. No part of a bad file is used: a position in it may depend on the
    /// one before, so that the copper after an unreadable line could be in the wrong place.
    LeaveOut,
}

/// One file, with its text or why the file couldn't be opened.
pub(crate) struct Source<'a> {
    pub name: &'a str,
    pub text: Result<Cow<'a, str>, String>,
}

impl Source<'_> {
    pub fn text(&self) -> Result<&str, PcbImportError> {
        match &self.text {
            Ok(text) => Ok(text),
            Err(e) => Err(PcbImportError::Unreadable(format!("can't be opened: {e}"))),
        }
    }
}

/// A file that someone picked: its name, and its contents or why it couldn't be opened.
pub type PickedFile = (String, Result<Vec<u8>, String>);

/// Loads a board from picked files: a JSON manifest on its own, a KiCad board, or a bundle as in
/// [`crate::load_gerber_bundle`].
pub fn load_board_files(
    files: &[PickedFile],
    stackup_override: Option<PcbStackup>,
    bad_files: BadFiles,
) -> Result<PcbBoard, PcbImportError> {
    // Lossy, as comments may be in an older encoding. Anywhere else, the parsers reject the
    // replacement character
    let sources: Vec<Source> = files
        .iter()
        .map(|(name, bytes)| Source {
            name,
            text: bytes.as_ref().map(|b| String::from_utf8_lossy(b)).map_err(Clone::clone),
        })
        .collect();
    if let [source] = sources.as_slice()
        && source.name.to_ascii_lowercase().ends_with(".json")
    {
        return source.text().and_then(PcbBoard::from_json).map_err(|e| e.in_file(source.name));
    }
    let is_board = |s: &&Source| s.name.to_ascii_lowercase().ends_with(".kicad_pcb");
    match sources.iter().filter(is_board).collect::<Vec<_>>()[..] {
        [] => load_sources(&sources, stackup_override, bad_files),
        [source] => {
            let text = source.text().map_err(|e| e.in_file(source.name))?;
            let mut board = load_kicad_pcb(source.name, text, stackup_override, bad_files)?;
            // It has all that the others could add
            for other in sources.iter().filter(|s| !is_board(s)) {
                board.source_files.push(SourceFileInfo {
                    filename: other.name.to_owned(),
                    role: "Skipped, as there is a KiCad board".into(),
                    item_count: 0,
                });
            }
            Ok(board)
        }
        [first, second, ..] => Err(PcbImportError::Unreadable(format!(
            "there are several KiCad boards, such as {} and {}: open one of them",
            first.name, second.name
        ))),
    }
}

/// Loads the KiCad board in a folder, or else its Gerber files as in [`load_gerber_dir`].
pub fn load_board_dir(
    dir: &Path,
    stackup_override: Option<PcbStackup>,
    bad_files: BadFiles,
) -> Result<PcbBoard, PcbImportError> {
    let paths = std::fs::read_dir(dir).into_iter().flatten().flatten().map(|entry| entry.path());
    let boards: Vec<PickedFile> = paths
        .filter(|path| path.is_file() && path.extension().is_some_and(|e| e.eq_ignore_ascii_case("kicad_pcb")))
        .filter_map(|path| Some((path.file_name()?.to_str()?.to_owned(), std::fs::read(&path).map_err(|e| e.to_string()))))
        // A copy that KiCad saves while the board is being edited
        .filter(|(name, _)| !name.starts_with("_autosave-"))
        .collect();
    if boards.is_empty() {
        return load_gerber_dir(dir, stackup_override, bad_files);
    }
    load_board_files(&boards, stackup_override, bad_files)
}

/// Loads all Gerber, Excellon, and `.gbrjob` files from a directory on disk into a [`PcbBoard`].
pub fn load_gerber_dir(
    dir: &Path,
    stackup_override: Option<PcbStackup>,
    bad_files: BadFiles,
) -> Result<PcbBoard, PcbImportError> {
    let entries = std::fs::read_dir(dir)
        .map_err(|e| PcbImportError::Unreadable(format!("can't open the folder {}: {e}", dir.display())))?;
    let mut files: Vec<PickedFile> = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        let lower = name.to_ascii_lowercase();
        let is_supported = lower.ends_with(".gbr")
            || lower.ends_with(".gbrjob")
            || lower.ends_with(".drl")
            || lower.ends_with(".xln")
            || lower.ends_with(".gtl")
            || lower.ends_with(".gbl")
            || lower.ends_with(".gko")
            || lower.ends_with(".gm1")
            || (lower.contains(".g")
                && lower
                    .rsplit_once('.')
                    .is_some_and(|(_, ext)| ext.starts_with('g') && ext.len() <= 3));
        if !is_supported {
            continue;
        }
        files.push((name.to_owned(), std::fs::read(&path).map_err(|e| e.to_string())));
    }
    if files.is_empty() {
        return Err(PcbImportError::Unreadable(format!(
            "no Gerber, drill or job files in {}",
            dir.display()
        )));
    }
    load_board_files(&files, stackup_override, bad_files)
}
