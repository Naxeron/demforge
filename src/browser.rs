//! Fast, dependency-free TF2 demo browser, directory scanner, and sequence EDL model.
//!
//! Reads only the 1072-byte `HL2DEMO` header per `.dem` file (~0.02 ms/file) so
//! folders with hundreds of demos open instantaneously with map name, duration,
//! POV/STV type, date, size, and local `.bsp` availability.

use crate::demo::peek_header_file;
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DemoSort {
    Newest,
    Name,
    Map,
    Duration,
    Size,
    Highlights,
}

impl DemoSort {
    pub fn label(self) -> &'static str {
        match self {
            DemoSort::Newest => "Newest",
            DemoSort::Name => "Name",
            DemoSort::Map => "Map",
            DemoSort::Duration => "Length",
            DemoSort::Size => "Size",
            DemoSort::Highlights => "Highlights",
        }
    }

    pub const ALL: [DemoSort; 6] = [
        DemoSort::Newest,
        DemoSort::Name,
        DemoSort::Map,
        DemoSort::Duration,
        DemoSort::Size,
        DemoSort::Highlights,
    ];
}

#[derive(Debug, Clone)]
pub struct DirEntryItem {
    pub path: PathBuf,
    pub name: String,
}

#[derive(Debug, Clone)]
pub struct DemoEntry {
    pub path: PathBuf,
    pub file_name: String,
    pub map_name: String,
    pub client_name: String,
    pub is_stv: bool,
    pub duration_secs: f32,
    pub ticks: i32,
    pub size_bytes: u64,
    pub modified_epoch: u64,
    pub has_map_bsp: bool,
    pub scanned_highlights: Option<usize>,
    pub scanned_kills: Option<u32>,
}

impl DemoEntry {
    pub fn size_mb(&self) -> f32 {
        self.size_bytes as f32 / 1_000_000.0
    }
}

#[derive(Debug, Clone)]
pub struct FolderScan {
    pub dir: PathBuf,
    pub subdirs: Vec<DirEntryItem>,
    pub demos: Vec<DemoEntry>,
}

/// User-authored clip on the NLE Sequence track (created via Mark In/Out or "+ Add to Sequence").
#[derive(Debug, Clone)]
pub struct SequenceClip {
    pub id: u64,
    pub demo_path: PathBuf,
    pub demo_name: String,
    pub map_name: String,
    pub label: String,
    pub start_tick: i32,
    pub end_tick: i32,
    pub speed: f32,
    pub color_tag: u8,
}

impl SequenceClip {
    pub fn duration_secs(&self, tick_interval: f32) -> f64 {
        let ticks = (self.end_tick - self.start_tick).max(1) as f64;
        (ticks * tick_interval as f64) / (self.speed.max(0.05) as f64)
    }
}

/// Resolve a map `.bsp` across `tf/maps/`, `tf/download/maps/`, and `tf/maps/workshop/`.
pub fn locate_map_bsp(tf_dir: &Path, map_name: &str) -> Option<PathBuf> {
    let fname = format!("{map_name}.bsp");
    for sub in ["maps", "download/maps", "maps/workshop", "workshop/maps"] {
        let p = tf_dir.join(sub).join(&fname);
        if p.is_file() {
            return Some(p);
        }
    }
    None
}

/// Locate the local Team Fortress 2 `tf/` directory from an optional demo path hint or Steam defaults.
pub fn auto_detect_tf_dir(hint: Option<&Path>) -> Option<PathBuf> {
    if let Some(p) = hint {
        for anc in p.ancestors() {
            if anc.join("maps").is_dir() && anc.join("tf2_textures_dir.vpk").exists() {
                return Some(anc.to_path_buf());
            }
            if anc.join("tf").join("maps").is_dir() {
                return Some(anc.join("tf"));
            }
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        let candidates = [
            PathBuf::from(&home).join(".local/share/Steam/steamapps/common/Team Fortress 2/tf"),
            PathBuf::from(&home).join(
                ".var/app/com.valvesoftware.Steam/.local/share/Steam/steamapps/common/Team Fortress 2/tf",
            ),
            PathBuf::from(&home).join(".steam/steam/steamapps/common/Team Fortress 2/tf"),
            PathBuf::from(&home).join(".steam/root/steamapps/common/Team Fortress 2/tf"),
        ];
        for c in candidates {
            if c.join("maps").is_dir() {
                return Some(c);
            }
        }
    }
    None
}

/// Choose the most useful starting directory for the Media Pool when launched with no arguments.
pub fn default_demo_dir(tf_dir: Option<&Path>) -> PathBuf {
    if let Some(tf) = tf_dir {
        let demos = tf.join("demos");
        if demos.is_dir() && dir_has_dem(&demos) {
            return demos;
        }
        if dir_has_dem(tf) {
            return tf.to_path_buf();
        }
        if demos.is_dir() {
            return demos;
        }
        return tf.to_path_buf();
    }
    if let Ok(home) = std::env::var("HOME") {
        return PathBuf::from(home);
    }
    PathBuf::from(".")
}

fn dir_has_dem(dir: &Path) -> bool {
    std::fs::read_dir(dir)
        .ok()
        .map(|rd| {
            rd.filter_map(|e| e.ok())
                .any(|e| e.path().extension().and_then(|s| s.to_str()) == Some("dem"))
        })
        .unwrap_or(false)
}

/// Scan a directory for subdirectories and `.dem` files (peeking only 1072 bytes per demo).
pub fn scan_demo_dir(dir: &Path, tf_dir: Option<&Path>) -> FolderScan {
    let mut subdirs = Vec::new();
    let mut demos = Vec::new();

    if let Ok(rd) = std::fs::read_dir(dir) {
        for entry in rd.filter_map(|e| e.ok()) {
            let p = entry.path();
            let Some(name_os) = p.file_name() else {
                continue;
            };
            let name = name_os.to_string_lossy().into_owned();
            if name.starts_with('.') {
                continue;
            }
            if p.is_dir() {
                subdirs.push(DirEntryItem { path: p, name });
                continue;
            }
            if p.extension().and_then(|s| s.to_str()) != Some("dem") {
                continue;
            }

            let meta = entry.metadata().ok();
            let size_bytes = meta.as_ref().map(|m| m.len()).unwrap_or(0);
            let modified_epoch = meta
                .as_ref()
                .and_then(|m| m.modified().ok())
                .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                .map(|d| d.as_secs())
                .unwrap_or(0);

            let (map_name, client_name, is_stv, duration_secs, ticks) =
                match peek_header_file(&p) {
                    Ok(h) => {
                        let stv = h.client_name.is_empty()
                            || h.client_name.eq_ignore_ascii_case("SourceTV Demo")
                            || h.client_name.to_ascii_lowercase().contains("sourcetv");
                        let dur = if h.playback_time.is_finite() && h.playback_time > 0.0 {
                            h.playback_time
                        } else if h.playback_ticks > 0 {
                            h.playback_ticks as f32 * 0.015
                        } else {
                            0.0
                        };
                        (h.map_name, h.client_name, stv, dur, h.playback_ticks.max(0))
                    }
                    Err(_) => (String::from("invalid"), String::new(), false, 0.0, 0),
                };

            let has_map_bsp = tf_dir
                .and_then(|tf| locate_map_bsp(tf, &map_name))
                .is_some();

            demos.push(DemoEntry {
                path: p,
                file_name: name,
                map_name,
                client_name,
                is_stv,
                duration_secs,
                ticks,
                size_bytes,
                modified_epoch,
                has_map_bsp,
                scanned_highlights: None,
                scanned_kills: None,
            });
        }
    }

    subdirs.sort_by(|a, b| a.name.to_ascii_lowercase().cmp(&b.name.to_ascii_lowercase()));
    sort_demos(&mut demos, DemoSort::Newest);

    FolderScan {
        dir: dir.to_path_buf(),
        subdirs,
        demos,
    }
}

pub fn sort_demos(demos: &mut [DemoEntry], sort: DemoSort) {
    match sort {
        DemoSort::Newest => demos.sort_by(|a, b| {
            b.modified_epoch
                .cmp(&a.modified_epoch)
                .then_with(|| a.file_name.cmp(&b.file_name))
        }),
        DemoSort::Name => demos.sort_by(|a, b| {
            a.file_name
                .to_ascii_lowercase()
                .cmp(&b.file_name.to_ascii_lowercase())
        }),
        DemoSort::Map => demos.sort_by(|a, b| {
            a.map_name
                .to_ascii_lowercase()
                .cmp(&b.map_name.to_ascii_lowercase())
                .then_with(|| b.modified_epoch.cmp(&a.modified_epoch))
        }),
        DemoSort::Duration => demos.sort_by(|a, b| {
            b.duration_secs
                .total_cmp(&a.duration_secs)
                .then_with(|| a.file_name.cmp(&b.file_name))
        }),
        DemoSort::Size => demos.sort_by(|a, b| {
            b.size_bytes
                .cmp(&a.size_bytes)
                .then_with(|| a.file_name.cmp(&b.file_name))
        }),
        DemoSort::Highlights => demos.sort_by(|a, b| {
            b.scanned_highlights
                .unwrap_or(0)
                .cmp(&a.scanned_highlights.unwrap_or(0))
                .then_with(|| b.modified_epoch.cmp(&a.modified_epoch))
        }),
    }
}

/// Format a UTC Unix timestamp cleanly as `YYYY-MM-DD HH:MM` with zero external dependencies.
pub fn format_unix_date(epoch_secs: u64) -> String {
    if epoch_secs == 0 {
        return String::from("----");
    }
    let days = (epoch_secs / 86_400) as i64;
    let sod = epoch_secs % 86_400;
    let hh = sod / 3600;
    let mm = (sod % 3600) / 60;

    // Howard Hinnant's civil_from_days algorithm (exact proleptic Gregorian calendar)
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if m <= 2 { y + 1 } else { y };

    format!("{year:04}-{m:02}-{d:02} {hh:02}:{mm:02}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unix_date_known_epochs() {
        assert_eq!(format_unix_date(0), "----");
        assert_eq!(format_unix_date(1_700_000_000), "2023-11-14 22:13");
        assert_eq!(format_unix_date(1_735_689_600), "2025-01-01 00:00");
    }
}
