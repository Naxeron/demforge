//! VGUI2 virtual filesystem (`VguiFs`) matching Source Engine's `GAME` search path stack:
//! - Optional custom HUD overlays (either auto-mounted `tf/custom/*` in exact alphabetical priority
//!   order, or a single selected custom HUD folder/VPK)
//! - Loose `tf/` and `tf/download/` directories
//! - Stock TF2 & HL2 VPK archives (`tf2_misc`, `tf2_textures`, `hl2_misc`, `hl2_textures`)
//!
//! Handles both virtual search-stack relative `#base`/`#include` resolution (so overlay folders
//! like `!00_tf2fps_lean_technohud` override `technohud`'s `#base "hudlayout_base.res"`) AND
//! cross-root upward `../../../cfg/<hud>/...` includes used by real-world custom TF2 HUDs.

use crate::vpk::{shared_tf2_vpks, VpkArchive, VpkBundle, ZipPak};
use std::collections::HashMap;
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;

/// Which HUD configuration VGUI2 should mount.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum HudProfile {
    /// Authentic stock Valve TF2 HUD directly from `tf2_misc` / `tf2_textures` VPKs + loose `tf/`.
    #[default]
    Vanilla,
    /// Full Valve `tf/custom/*` stack (alphabetical priority order, matching live TF2!).
    AutoCustom,
    /// A specific custom HUD directory name inside `tf/custom/` (or an explicit filesystem path).
    Custom(String),
}

impl HudProfile {
    pub fn label(&self) -> String {
        match self {
            HudProfile::Vanilla => "Vanilla TF2".to_owned(),
            HudProfile::AutoCustom => "Auto (tf/custom)".to_owned(),
            HudProfile::Custom(name) => name.clone(),
        }
    }

    pub fn from_cli(s: &str) -> Self {
        let t = s.trim();
        if t.eq_ignore_ascii_case("vanilla") || t.eq_ignore_ascii_case("stock") {
            HudProfile::Vanilla
        } else if t.eq_ignore_ascii_case("auto") || t.eq_ignore_ascii_case("custom") {
            HudProfile::AutoCustom
        } else {
            HudProfile::Custom(t.to_owned())
        }
    }
}

/// Discovered custom HUD entry under `tf/custom/`.
#[derive(Debug, Clone)]
pub struct DiscoveredHud {
    pub name: String,
    pub path: PathBuf,
    pub ui_version: Option<u32>,
    pub is_overlay: bool,
}

enum CustomLayer {
    Dir {
        /// Lowercased virtual path -> actual case-preserved path on disk (Linux case-insensitivity!).
        index: HashMap<String, PathBuf>,
    },
    Vpk(VpkArchive),
}

impl CustomLayer {
    fn open_dir(root: PathBuf) -> Self {
        let mut index = HashMap::with_capacity(256);
        index_dir_ci(&root, "", &mut index);
        Self::Dir { index }
    }

    fn read_file(&self, norm_path: &str) -> Option<(Vec<u8>, Option<PathBuf>)> {
        match self {
            CustomLayer::Dir { index, .. } => {
                let p = index.get(norm_path)?;
                let bytes = std::fs::read(p).ok()?;
                Some((bytes, Some(p.clone())))
            }
            CustomLayer::Vpk(vpk) => vpk.read_file(norm_path).map(|b| (b, None)),
        }
    }

    fn has_file(&self, norm_path: &str) -> bool {
        match self {
            CustomLayer::Dir { index, .. } => index.contains_key(norm_path),
            CustomLayer::Vpk(vpk) => vpk.contains_key(norm_path),
        }
    }
}

fn index_dir_ci(dir: &Path, prefix: &str, out: &mut HashMap<String, PathBuf>) {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in rd.filter_map(|e| e.ok()) {
        let p = entry.path();
        let Ok(ft) = entry.file_type() else {
            continue;
        };
        let Some(name) = p.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        let key = if prefix.is_empty() {
            name.to_ascii_lowercase()
        } else {
            format!("{prefix}/{}", name.to_ascii_lowercase())
        };
        if ft.is_dir() {
            index_dir_ci(&p, &key, out);
        } else if ft.is_file() {
            out.entry(key).or_insert(p);
        }
    }
}

/// Case-insensitive path lookup on disk starting from `base` (critical on Linux ext4 where
/// `.res` files write `resource/UI/HudPlayerHealth.res` while files are lowercase `resource/ui/...`!).
fn resolve_disk_ci(base: &Path, rel: &str) -> Option<PathBuf> {
    let exact = base.join(rel);
    if exact.is_file() {
        return Some(exact);
    }
    let mut cur = base.to_path_buf();
    for seg in rel.split(['/', '\\']) {
        if seg.is_empty() || seg == "." {
            continue;
        }
        if seg == ".." {
            cur.pop();
            continue;
        }
        let direct = cur.join(seg);
        if direct.exists() {
            cur = direct;
            continue;
        }
        let seg_l = seg.to_ascii_lowercase();
        let mut found = None;
        if let Ok(rd) = std::fs::read_dir(&cur) {
            for ent in rd.filter_map(|e| e.ok()) {
                if let Some(n) = ent.file_name().to_str() {
                    if n.to_ascii_lowercase() == seg_l {
                        found = Some(ent.path());
                        break;
                    }
                }
            }
        }
        cur = found?;
    }
    cur.is_file().then_some(cur)
}

/// Result of reading a file through `VguiFs`: bytes, normalized virtual path, and optional disk origin.
#[derive(Debug, Clone)]
pub struct LoadedFile {
    pub bytes: Vec<u8>,
    pub virtual_path: String,
    pub disk_path: Option<PathBuf>,
}

/// Complete VGUI2 search-path filesystem.
pub struct VguiFs {
    tf_dir: PathBuf,
    tf_dir_canon: PathBuf,
    profile: HudProfile,
    custom_layers: Vec<CustomLayer>,
    custom_roots: Vec<PathBuf>,
    loose_resource_index: HashMap<String, PathBuf>,
    bsp_pak: Option<Arc<ZipPak>>,
    base_vpks: Arc<VpkBundle>,
}

impl VguiFs {
    /// Compute a collision-resistant fingerprint covering all localization inputs for `LocalizeTable`
    /// (`tf_dir`, custom HUD layers, loose `resource/*_english.txt`, and `tf2_misc_dir.vpk`).
    pub fn localize_cache_fingerprint(&self) -> Option<u64> {
        let mut h = crate::cache::Hasher64::new();
        h.write_path(&self.tf_dir);
        h.write_str(&self.profile.label());
        for root in &self.custom_roots {
            h.write_path(root);
        }
        for path in [
            "resource/tf_english.txt",
            "resource/chat_english.txt",
            "resource/valve_english.txt",
        ] {
            for layer in &self.custom_layers {
                match layer {
                    CustomLayer::Dir { index } => {
                        if let Some(p) = index.get(path) {
                            h.write_file_meta_opt(p);
                        } else {
                            h.write_u64(0);
                        }
                    }
                    CustomLayer::Vpk(_) => {
                        // Custom HUD VPK overlays are rare; skip cache so they always read live
                        return None;
                    }
                }
            }
            if let Some(p) = self.loose_resource_index.get(path) {
                h.write_file_meta_opt(p);
            } else {
                h.write_u64(0);
            }
        }
        h.write_file_meta_opt(&self.tf_dir.join("tf2_misc_dir.vpk"));
        if let Some(parent) = self.tf_dir.parent() {
            h.write_file_meta_opt(&parent.join("hl2/hl2_misc_dir.vpk"));
        }
        Some(h.finish())
    }

    /// Open a VGUI2 filesystem for `tf_dir` with the requested `HudProfile`.
    pub fn open(tf_dir: &Path, profile: HudProfile) -> Self {
        let tf_dir_buf = tf_dir.to_path_buf();
        let tf_dir_canon = std::fs::canonicalize(tf_dir).unwrap_or_else(|_| tf_dir_buf.clone());
        let base_vpks = shared_tf2_vpks(tf_dir);

        let mut custom_layers = Vec::new();
        let mut custom_roots = Vec::new();

        match &profile {
            HudProfile::Vanilla => {}
            HudProfile::AutoCustom => {
                let custom_dir = tf_dir.join("custom");
                if let Ok(rd) = std::fs::read_dir(&custom_dir) {
                    let mut entries: Vec<(String, PathBuf, bool)> = rd
                        .filter_map(|e| e.ok())
                        .filter_map(|e| {
                            let p = e.path();
                            let name = e.file_name().to_str()?.to_owned();
                            let is_dir = p.is_dir();
                            let is_vpk_dir = !is_dir
                                && name.to_ascii_lowercase().ends_with("_dir.vpk")
                                && !name.starts_with('_'); // skip preloader VPKs that aren't HUDs unless dir
                            if is_dir || is_vpk_dir {
                                Some((name.to_ascii_lowercase(), p, is_dir))
                            } else {
                                None
                            }
                        })
                        .collect();
                    // Valve's `filesystem_stdio` sorts `tf/custom/*` lexicographically (ASCII).
                    entries.sort_by(|a, b| a.0.cmp(&b.0));
                    for (_key, p, is_dir) in entries {
                        if is_dir {
                            custom_roots.push(p.clone());
                            custom_layers.push(CustomLayer::open_dir(p));
                        } else if let Ok(vpk) = VpkArchive::open(&p) {
                            custom_layers.push(CustomLayer::Vpk(vpk));
                        }
                    }
                }
            }
            HudProfile::Custom(spec) => {
                let direct = PathBuf::from(spec);
                let target = if direct.exists() {
                    direct
                } else {
                    tf_dir.join("custom").join(spec)
                };
                if target.is_dir() {
                    custom_roots.push(target.clone());
                    custom_layers.push(CustomLayer::open_dir(target));
                } else if target.is_file() {
                    if let Ok(vpk) = VpkArchive::open(&target) {
                        custom_layers.push(CustomLayer::Vpk(vpk));
                    }
                }
            }
        }

        // Pre-index loose `tf/resource` and `tf/scripts` (skip `tf/cfg`'s 300+ files — explicit
        // `#base ../../../cfg/...` includes resolve on demand via `read_disk_bounded`).
        let mut loose_resource_index = HashMap::with_capacity(128);
        for sub in ["resource", "scripts"] {
            let d = tf_dir.join(sub);
            if d.is_dir() {
                index_dir_ci(&d, sub, &mut loose_resource_index);
            }
        }

        Self {
            tf_dir: tf_dir_buf,
            tf_dir_canon,
            profile,
            custom_layers,
            custom_roots,
            loose_resource_index,
            bsp_pak: None,
            base_vpks,
        }
    }

    /// Mount (or clear) the currently loaded BSP map's embedded `LUMP_PAKFILE` so custom map
    /// VGUI2 sprites (e.g. `cp_hadal` `CORE` and `A/B/C` CP icons) resolve natively!
    pub fn set_bsp_pak(&mut self, pak: Option<Arc<ZipPak>>) {
        self.bsp_pak = pak;
    }

    pub fn profile(&self) -> &HudProfile {
        &self.profile
    }

    pub fn tf_dir(&self) -> &Path {
        &self.tf_dir
    }

    /// Discover all installed custom HUDs inside `<tf_dir>/custom/`.
    pub fn discover_custom_huds(tf_dir: &Path) -> Vec<DiscoveredHud> {
        let mut out = Vec::new();
        let custom_dir = tf_dir.join("custom");
        let Ok(rd) = std::fs::read_dir(&custom_dir) else {
            return out;
        };
        for entry in rd.filter_map(|e| e.ok()) {
            let p = entry.path();
            if !p.is_dir() {
                continue;
            }
            let Some(name) = p.file_name().and_then(|n| n.to_str()).map(str::to_owned) else {
                continue;
            };
            let has_info = p.join("info.vdf").is_file();
            let has_scheme = resolve_disk_ci(&p, "resource/clientscheme.res").is_some();
            let has_layout = resolve_disk_ci(&p, "scripts/hudlayout.res").is_some();
            let has_ui = p.join("resource/ui").is_dir() || p.join("resource/UI").is_dir();
            if !(has_info || has_scheme || has_layout || has_ui) {
                continue;
            }
            let ui_version = std::fs::read_to_string(p.join("info.vdf"))
                .ok()
                .and_then(|txt| {
                    for line in txt.lines() {
                        let l = line.to_ascii_lowercase();
                        if l.contains("ui_version") {
                            for tok in l.split(|c: char| !c.is_ascii_digit()) {
                                if let Ok(v) = tok.parse::<u32>() {
                                    return Some(v);
                                }
                            }
                        }
                    }
                    None
                });
            let is_overlay = !has_scheme && !has_layout && (has_ui || has_info);
            out.push(DiscoveredHud {
                name,
                path: p,
                ui_version,
                is_overlay,
            });
        }
        out.sort_by(|a, b| a.name.to_ascii_lowercase().cmp(&b.name.to_ascii_lowercase()));
        out
    }

    /// Normalize a virtual path (`\` -> `/`, lowercase, collapse `.` and internal `..`).
    /// Returns `(cleaned_path, leading_parent_pops)` where `leading_parent_pops > 0` means the
    /// path climbed above the virtual game root (e.g. `../../../cfg/technohud/th_font.txt`).
    pub fn normalize_virtual_path(path: &str) -> (String, usize) {
        let mut parts: Vec<String> = Vec::new();
        let mut up = 0usize;
        for seg in path.split(['/', '\\']) {
            if seg.is_empty() || seg == "." {
                continue;
            }
            if seg == ".." {
                if parts.pop().is_none() {
                    up += 1;
                }
            } else {
                parts.push(seg.to_ascii_lowercase());
            }
        }
        (parts.join("/"), up)
    }

    /// Read a file through the VGUI2 search stack:
    /// 1. Custom HUD layers (highest priority first)
    /// 2. Loose `tf/` files (`resource`, `cfg`, `scripts`, `materials`)
    /// 3. Stock TF2 / HL2 VPKs
    pub fn read_file(&self, path: &str) -> Option<LoadedFile> {
        let (norm, up) = Self::normalize_virtual_path(path);
        if norm.is_empty() {
            return None;
        }

        // If the path climbed out of the virtual root (`up > 0`), try resolving against each
        // active custom root on disk (bounded safely inside `tf_dir`!).
        if up > 0 {
            let mut rel_up = String::new();
            for _ in 0..up {
                rel_up.push_str("../");
            }
            rel_up.push_str(&norm);
            for root in &self.custom_roots {
                if let Some(found) = self.read_disk_bounded(root, &rel_up) {
                    return Some(found);
                }
            }
            // Fallback: try `norm` directly under `tf_dir` (e.g. `cfg/technohud/...`!)
            if let Some(found) = self.read_disk_bounded(&self.tf_dir, &norm) {
                return Some(found);
            }
            return None;
        }

        // 1. Custom HUD layers (alphabetical priority order)
        for layer in &self.custom_layers {
            if let Some((bytes, disk_path)) = layer.read_file(&norm) {
                return Some(LoadedFile {
                    bytes,
                    virtual_path: norm,
                    disk_path,
                });
            }
        }

        // 2. Loose `tf/` files (resource/cfg/scripts/materials) — matches live TF2 loose override!
        if let Some(p) = self.loose_resource_index.get(&norm) {
            if let Ok(bytes) = std::fs::read(p) {
                return Some(LoadedFile {
                    bytes,
                    virtual_path: norm,
                    disk_path: Some(p.clone()),
                });
            }
        }
        if let Some(p) = self.base_vpks.loose_files.get(&norm) {
            if let Ok(bytes) = std::fs::read(p) {
                return Some(LoadedFile {
                    bytes,
                    virtual_path: norm,
                    disk_path: Some(p.clone()),
                });
            }
        }

        // 2b. Loaded BSP map's embedded `LUMP_PAKFILE` (custom map CP icons, HUD textures, etc.)
        if let Some(pak) = &self.bsp_pak {
            if let Some(bytes) = pak.read_file(&norm) {
                return Some(LoadedFile {
                    bytes,
                    virtual_path: norm,
                    disk_path: None,
                });
            }
        }

        // 3. Stock TF2 & HL2 VPKs
        for vpk in &self.base_vpks.vpks {
            if let Some(bytes) = vpk.read_file(&norm) {
                return Some(LoadedFile {
                    bytes,
                    virtual_path: norm,
                    disk_path: None,
                });
            }
        }

        // 4. Unindexed loose fallback under `tf/` (e.g. `resource/*.ttf` if missed)
        if let Some(p) = resolve_disk_ci(&self.tf_dir, &norm) {
            if let Ok(bytes) = std::fs::read(&p) {
                return Some(LoadedFile {
                    bytes,
                    virtual_path: norm,
                    disk_path: Some(p),
                });
            }
        }

        None
    }

    /// Resolve a `#base` / `#include` target relative to a parent `LoadedFile`.
    /// Matches Valve `KeyValues::ParseIncludedKeys` (`KeyValues.cpp:2068-2124`):
    /// concatenates `dir(parent_vpath) + include_path`, searches the VGUI2 search stack first
    /// (so custom overlay folders override `#base` targets cleanly!), and handles upward `..`
    /// traversals safely inside `tf_dir` (e.g. `technohud`'s `../../../cfg/technohud/th_font.txt`
    /// -> `../../custom/technohud/resource/cs/th_fonts/th_grisaia.res`).
    pub fn read_included_file(&self, parent: &LoadedFile, include_rel: &str) -> Option<LoadedFile> {
        let clean_inc = include_rel.trim();
        if clean_inc.is_empty() {
            return None;
        }
        let parent_dir = match parent.virtual_path.rfind('/') {
            Some(i) => &parent.virtual_path[..i],
            None => "",
        };
        let combined = if parent_dir.is_empty() {
            clean_inc.to_owned()
        } else {
            format!("{parent_dir}/{clean_inc}")
        };

        let (norm, up) = Self::normalize_virtual_path(&combined);
        if up == 0 {
            if let Some(loaded) = self.read_file(&norm) {
                return Some(loaded);
            }
        }

        // Try resolving directly relative to the parent's real disk directory (handles
        // `tf/custom/technohud/resource/clientscheme.res` -> `../../../cfg/technohud/th_font.txt`
        // AND `tf/cfg/technohud/th_font.txt` -> `../../custom/technohud/resource/...`)!
        if let Some(ref disk_p) = parent.disk_path {
            if let Some(parent_fs_dir) = disk_p.parent() {
                if let Some(found) = self.read_disk_bounded(parent_fs_dir, clean_inc) {
                    return Some(found);
                }
            }
        }

        // Last resort: try `read_file(&combined)` (which resolves `up > 0` across custom roots & `tf_dir`).
        if up > 0 {
            if let Some(found) = self.read_file(&combined) {
                return Some(found);
            }
        }

        None
    }

    /// Read a stock file directly from `base_vpks` / loose `tf/` without custom HUD overrides
    /// (avoids re-opening `VguiFs::open(Vanilla)` when backfilling `scripts/mod_textures.txt`).
    pub fn read_file_base_vpk(&self, path: &str) -> Option<LoadedFile> {
        let (norm, up) = Self::normalize_virtual_path(path);
        if norm.is_empty() || up > 0 {
            return None;
        }
        if let Some(p) = self.loose_resource_index.get(&norm) {
            if let Ok(bytes) = std::fs::read(p) {
                return Some(LoadedFile {
                    bytes,
                    virtual_path: norm,
                    disk_path: Some(p.clone()),
                });
            }
        }
        for vpk in &self.base_vpks.vpks {
            if let Some(bytes) = vpk.read_file(&norm) {
                return Some(LoadedFile {
                    bytes,
                    virtual_path: norm,
                    disk_path: None,
                });
            }
        }
        None
    }

    pub fn has_file(&self, path: &str) -> bool {
        let (norm, up) = Self::normalize_virtual_path(path);
        if norm.is_empty() || up > 0 {
            return self.read_file(path).is_some();
        }
        if self.custom_layers.iter().any(|l| l.has_file(&norm)) {
            return true;
        }
        if self.loose_resource_index.contains_key(&norm)
            || self.base_vpks.loose_files.contains_key(&norm)
        {
            return true;
        }
        self.base_vpks.vpks.iter().any(|v| v.contains_key(&norm))
    }

    fn read_disk_bounded(&self, base_dir: &Path, rel: &str) -> Option<LoadedFile> {
        let candidate = resolve_disk_ci(base_dir, rel)?;
        let canon = std::fs::canonicalize(&candidate).ok()?;
        // Security boundary: never read outside `tf_dir` (except sibling `hl2/`).
        if !canon.starts_with(&self.tf_dir_canon) {
            return None;
        }
        let bytes = std::fs::read(&canon).ok()?;
        let vpath = canon
            .strip_prefix(&self.tf_dir_canon)
            .ok()
            .map(path_to_slash_lower)
            .unwrap_or_else(|| path_to_slash_lower(&canon));
        Some(LoadedFile {
            bytes,
            virtual_path: vpath,
            disk_path: Some(canon),
        })
    }
}

fn path_to_slash_lower(p: &Path) -> String {
    let mut parts = Vec::new();
    for c in p.components() {
        if let Component::Normal(os) = c {
            parts.push(os.to_string_lossy().to_ascii_lowercase());
        }
    }
    parts.join("/")
}

/// Decode Source Engine text file bytes (UTF-16LE BOM, UTF-16BE BOM, UTF-8 BOM, or UTF-8/Latin-1).
pub fn decode_source_text(bytes: &[u8]) -> String {
    if bytes.len() >= 2 && bytes[0] == 0xFF && bytes[1] == 0xFE {
        let mut u16s = Vec::with_capacity((bytes.len() - 2) / 2);
        for chunk in bytes[2..].chunks_exact(2) {
            u16s.push(u16::from_le_bytes([chunk[0], chunk[1]]));
        }
        return String::from_utf16_lossy(&u16s);
    }
    if bytes.len() >= 2 && bytes[0] == 0xFE && bytes[1] == 0xFF {
        let mut u16s = Vec::with_capacity((bytes.len() - 2) / 2);
        for chunk in bytes[2..].chunks_exact(2) {
            u16s.push(u16::from_be_bytes([chunk[0], chunk[1]]));
        }
        return String::from_utf16_lossy(&u16s);
    }
    let slice = if bytes.starts_with(&[0xEF, 0xBB, 0xBF]) {
        &bytes[3..]
    } else {
        bytes
    };
    String::from_utf8_lossy(slice).into_owned()
}
