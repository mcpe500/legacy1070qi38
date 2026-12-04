//! Saved server profile. One TOML file, in the standard per-OS config directory.

use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::error::Error;

const APP_NAME: &str = "qwen38-client";
const FILE_NAME: &str = "server.toml";

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Profile {
    pub base_url: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub api_key: Option<String>,
}

impl Profile {
    pub fn new(base_url: impl Into<String>, api_key: Option<String>) -> Self {
        let api_key = api_key.filter(|k| !k.trim().is_empty());
        Profile {
            base_url: base_url.into().trim_end_matches('/').to_string(),
            api_key,
        }
    }
}

/// Standard config directory for the running OS.
pub fn config_dir() -> Result<PathBuf, Error> {
    let dirs = directories::ProjectDirs::from("", "", APP_NAME).ok_or_else(|| Error::Io {
        action: "menentukan folder konfigurasi".to_string(),
        path: APP_NAME.to_string(),
        cause: "OS does not have a standard configuration directory".to_string(),
    })?;
    Ok(dirs.config_dir().to_path_buf())
}

pub fn config_file() -> Result<PathBuf, Error> {
    Ok(config_dir()?.join(FILE_NAME))
}

/// Read the profile file. Missing file is `Ok(None)`, not an error.
pub fn load_from(path: &Path) -> Result<Option<Profile>, Error> {
    let text = match fs::read_to_string(path) {
        Ok(t) => t,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => {
            return Err(Error::Io {
                action: "read profile".into(),
                path: display(path),
                cause: e.to_string(),
            })
        }
    };
    let profile: Profile = toml::from_str(&text).map_err(|e| Error::Io {
        action: "read profile (invalid format)".to_string(),
        path: display(path),
        cause: e.to_string(),
    })?;
    Ok(Some(profile))
}

/// Write the profile atomically, with mode 0600 on unix, and return the path used.
pub fn save_to(path: &Path, profile: &Profile) -> Result<PathBuf, Error> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| Error::Io {
            action: "membuat folder".to_string(),
            path: display(parent),
            cause: e.to_string(),
        })?;
    }
    let text = toml::to_string_pretty(profile).map_err(|e| Error::Io {
        action: "serialize profile".to_string(),
        path: display(path),
        cause: e.to_string(),
    })?;
    let tmp = path.with_extension("toml.tmp");
    write_private(&tmp, text.as_bytes())?;
    fs::rename(&tmp, path).map_err(|e| Error::Io {
        action: "save profile".to_string(),
        path: display(path),
        cause: e.to_string(),
    })?;
    Ok(path.to_path_buf())
}

pub fn load() -> Result<Option<Profile>, Error> {
    load_from(&config_file()?)
}

pub fn save(profile: &Profile) -> Result<PathBuf, Error> {
    save_to(&config_file()?, profile)
}

fn write_private(path: &Path, bytes: &[u8]) -> Result<(), Error> {
    let mut f = fs::File::create(path).map_err(|e| Error::Io {
        action: "open profile".to_string(),
        path: display(path),
        cause: e.to_string(),
    })?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        f.set_permissions(fs::Permissions::from_mode(0o600))
            .map_err(|e| Error::Io {
                action: "restrict profile permissions".to_string(),
                path: display(path),
                cause: e.to_string(),
            })?;
    }
    f.write_all(bytes).map_err(|e| Error::Io {
        action: "menulis".to_string(),
        path: display(path),
        cause: e.to_string(),
    })
}

fn display(path: &Path) -> String {
    path.display().to_string()
}
