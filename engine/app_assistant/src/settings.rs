//! What the user set for agents, kept in a file for the next start of the app.

use std::{fs, io, path::Path};

use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct Settings {
    /// Whether agents can connect.
    pub is_on: bool,
    /// `None` for any that is free.
    pub port: Option<u16>,
    pub allows_screenshots: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Self { is_on: true, port: None, allows_screenshots: true }
    }
}

impl Settings {
    /// The defaults if there is no file. One that can't be read turns agents off, as the user may have done that in it.
    pub fn read(file: &Path) -> Self {
        let text = match fs::read_to_string(file) {
            Ok(text) => text,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Self::default(),
            Err(e) => {
                log::warn!("can't read {}: {e}", file.display());
                return Self { is_on: false, ..Self::default() };
            }
        };
        serde_json::from_str(&text).unwrap_or_else(|e| {
            log::warn!("can't read {}: {e}", file.display());
            Self { is_on: false, ..Self::default() }
        })
    }

    pub fn write(&self, file: &Path) -> io::Result<()> {
        if let Some(folder) = file.parent() {
            fs::create_dir_all(folder)?;
        }
        fs::write(file, serde_json::to_string_pretty(self)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn they_are_kept_and_off_stays_off() {
        let folder = std::env::temp_dir().join(format!("impedance-lab-settings-{}", std::process::id()));
        let file = folder.join("settings.json");
        fs::remove_dir_all(&folder).ok();
        assert_eq!(Settings::read(&file), Settings::default());
        let off = Settings { is_on: false, port: Some(4000), ..Settings::default() };
        off.write(&file).unwrap();
        assert_eq!(Settings::read(&file), off);
        // Of an older version, without all of them
        fs::write(&file, r#"{"port": 4001}"#).unwrap();
        assert_eq!(Settings::read(&file), Settings { port: Some(4001), ..Settings::default() });
        fs::write(&file, "{").unwrap();
        assert!(!Settings::read(&file).is_on, "it may have said so");
        fs::remove_dir_all(&folder).unwrap();
    }
}
