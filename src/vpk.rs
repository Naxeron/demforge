//! From-scratch Valve VPK (v1/v2) reader, embedded BSP pakfile (ZIP) reader,
//! and VMT `$basetexture` resolver.

use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

const VPK_SIGNATURE: u32 = 0x55aa_1234;

#[derive(Debug, Clone)]
struct VpkEntry {
    archive_index: u16,
    entry_offset: u32,
    entry_length: u32,
    preload: Vec<u8>,
}

pub struct VpkArchive {
    dir_path: PathBuf,
    prefix: PathBuf,
    data_section_offset: u64,
    entries: HashMap<String, VpkEntry>,
}

impl VpkArchive {
    /// Open and index a `*_dir.vpk` archive.
    pub fn open(dir_path: &Path) -> std::io::Result<Self> {
        let data = std::fs::read(dir_path)?;
        if data.len() < 12 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "VPK too small",
            ));
        }
        let sig = u32::from_le_bytes(data[0..4].try_into().unwrap());
        if sig != VPK_SIGNATURE {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("bad VPK signature {sig:#x}"),
            ));
        }
        let version = u32::from_le_bytes(data[4..8].try_into().unwrap());
        let tree_size = u32::from_le_bytes(data[8..12].try_into().unwrap()) as usize;
        let header_size = match version {
            1 => 12usize,
            2 => 28usize,
            _ => {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!("unsupported VPK version {version}"),
                ))
            }
        };
        if header_size + tree_size > data.len() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                "truncated VPK tree",
            ));
        }

        let mut entries = HashMap::with_capacity(16384);
        let mut pos = header_size;
        let tree_end = header_size + tree_size;

        let read_cstr = |buf: &[u8], p: &mut usize| -> Option<String> {
            let start = *p;
            let rel = buf[start..].iter().position(|&b| b == 0)?;
            *p = start + rel + 1;
            Some(String::from_utf8_lossy(&buf[start..start + rel]).into_owned())
        };

        while pos < tree_end {
            let Some(ext) = read_cstr(&data, &mut pos) else {
                break;
            };
            if ext.is_empty() {
                break;
            }
            loop {
                let Some(dir) = read_cstr(&data, &mut pos) else {
                    break;
                };
                if dir.is_empty() {
                    break;
                }
                loop {
                    let Some(name) = read_cstr(&data, &mut pos) else {
                        break;
                    };
                    if name.is_empty() {
                        break;
                    }
                    if pos + 18 > tree_end {
                        break;
                    }
                    let _crc = u32::from_le_bytes(data[pos..pos + 4].try_into().unwrap());
                    let preload_bytes =
                        u16::from_le_bytes(data[pos + 4..pos + 6].try_into().unwrap()) as usize;
                    let archive_index =
                        u16::from_le_bytes(data[pos + 6..pos + 8].try_into().unwrap());
                    let entry_offset =
                        u32::from_le_bytes(data[pos + 8..pos + 12].try_into().unwrap());
                    let entry_length =
                        u32::from_le_bytes(data[pos + 12..pos + 16].try_into().unwrap());
                    let _term = u16::from_le_bytes(data[pos + 16..pos + 18].try_into().unwrap());
                    pos += 18;
                    if pos + preload_bytes > tree_end {
                        break;
                    }
                    let preload = if preload_bytes > 0 {
                        data[pos..pos + preload_bytes].to_vec()
                    } else {
                        Vec::new()
                    };
                    pos += preload_bytes;

                    // Index materials (VMT/VTF) and StudioMDL models (MDL/VVD/VTX)
                    if ext.eq_ignore_ascii_case("vmt")
                        || ext.eq_ignore_ascii_case("vtf")
                        || ext.eq_ignore_ascii_case("mdl")
                        || ext.eq_ignore_ascii_case("vvd")
                        || ext.eq_ignore_ascii_case("vtx")
                    {
                        let full = if dir == " " {
                            format!("{name}.{ext}").to_ascii_lowercase()
                        } else {
                            format!("{dir}/{name}.{ext}").to_ascii_lowercase()
                        };
                        entries.insert(
                            full,
                            VpkEntry {
                                archive_index,
                                entry_offset,
                                entry_length,
                                preload,
                            },
                        );
                    }
                }
            }
        }

        let dir_str = dir_path.to_string_lossy();
        let prefix_str = dir_str
            .strip_suffix("_dir.vpk")
            .unwrap_or(&dir_str)
            .to_string();

        Ok(Self {
            dir_path: dir_path.to_path_buf(),
            prefix: PathBuf::from(prefix_str),
            data_section_offset: (header_size + tree_size) as u64,
            entries,
        })
    }

    pub fn read_file(&self, normalized_path: &str) -> Option<Vec<u8>> {
        let e = self.entries.get(normalized_path)?;
        let mut out = Vec::with_capacity(e.preload.len() + e.entry_length as usize);
        out.extend_from_slice(&e.preload);
        if e.entry_length > 0 {
            let (archive_path, seek_off) = if e.archive_index == 0x7fff {
                (
                    self.dir_path.clone(),
                    self.data_section_offset + e.entry_offset as u64,
                )
            } else {
                (
                    PathBuf::from(format!(
                        "{}_{:03}.vpk",
                        self.prefix.to_string_lossy(),
                        e.archive_index
                    )),
                    e.entry_offset as u64,
                )
            };
            let mut f = File::open(archive_path).ok()?;
            f.seek(SeekFrom::Start(seek_off)).ok()?;
            let start = out.len();
            out.resize(start + e.entry_length as usize, 0);
            f.read_exact(&mut out[start..]).ok()?;
        }
        Some(out)
    }
}

#[derive(Debug, Clone, Copy)]
struct ZipEntry {
    local_header_off: usize,
    comp_size: usize,
    uncomp_size: usize,
    method: u16,
}

/// Read-only index over a BSP's embedded `LUMP_PAKFILE` (standard ZIP archive).
pub struct ZipPak {
    data: Vec<u8>,
    entries: HashMap<String, ZipEntry>,
}

impl ZipPak {
    pub fn from_bytes(data: Vec<u8>) -> Self {
        let mut entries = HashMap::new();
        if let Some(eocd) = find_eocd(&data) {
            let cd_size = u32::from_le_bytes(data[eocd + 12..eocd + 16].try_into().unwrap()) as usize;
            let cd_off = u32::from_le_bytes(data[eocd + 16..eocd + 20].try_into().unwrap()) as usize;
            let mut pos = cd_off;
            let end = (cd_off + cd_size).min(data.len());
            while pos + 46 <= end && &data[pos..pos + 4] == b"PK\x01\x02" {
                let method = u16::from_le_bytes(data[pos + 10..pos + 12].try_into().unwrap());
                let comp_size =
                    u32::from_le_bytes(data[pos + 20..pos + 24].try_into().unwrap()) as usize;
                let uncomp_size =
                    u32::from_le_bytes(data[pos + 24..pos + 28].try_into().unwrap()) as usize;
                let name_len =
                    u16::from_le_bytes(data[pos + 28..pos + 30].try_into().unwrap()) as usize;
                let extra_len =
                    u16::from_le_bytes(data[pos + 30..pos + 32].try_into().unwrap()) as usize;
                let comment_len =
                    u16::from_le_bytes(data[pos + 32..pos + 34].try_into().unwrap()) as usize;
                let local_header_off =
                    u32::from_le_bytes(data[pos + 42..pos + 46].try_into().unwrap()) as usize;
                let name_start = pos + 46;
                let name_end = (name_start + name_len).min(end);
                let name = String::from_utf8_lossy(&data[name_start..name_end])
                    .replace('\\', "/")
                    .to_ascii_lowercase();
                if name.ends_with(".vmt")
                    || name.ends_with(".vtf")
                    || name.ends_with(".mdl")
                    || name.ends_with(".vvd")
                    || name.ends_with(".vtx")
                {
                    entries.insert(
                        name,
                        ZipEntry {
                            local_header_off,
                            comp_size,
                            uncomp_size,
                            method,
                        },
                    );
                }
                pos = name_end + extra_len + comment_len;
            }
        }
        Self { data, entries }
    }

    pub fn read_file(&self, normalized_path: &str) -> Option<Vec<u8>> {
        let e = self.entries.get(normalized_path)?;
        let lh = e.local_header_off;
        if lh + 30 > self.data.len() || &self.data[lh..lh + 4] != b"PK\x03\x04" {
            return None;
        }
        let name_len = u16::from_le_bytes(self.data[lh + 26..lh + 28].try_into().ok()?) as usize;
        let extra_len = u16::from_le_bytes(self.data[lh + 28..lh + 30].try_into().ok()?) as usize;
        let start = lh + 30 + name_len + extra_len;
        let end = start + e.comp_size;
        if end > self.data.len() {
            return None;
        }
        let slice = &self.data[start..end];
        match e.method {
            0 => Some(slice.to_vec()),
            8 => miniz_oxide::inflate::decompress_to_vec_with_limit(
                slice,
                e.uncomp_size.max(16 * 1024 * 1024),
            )
            .ok(),
            // ZIP method 14: LZMA (used by Valve's `bsp_repack` on modern TF2 maps!)
            // Format: 2B LZMA SDK version + 2B props_size (5) + 5B props + raw LZMA stream
            14 => {
                if slice.len() < 9 {
                    return None;
                }
                let props_len = u16::from_le_bytes([slice[2], slice[3]]) as usize;
                if props_len != 5 || slice.len() < 4 + props_len {
                    return None;
                }
                let mut std_lzma = Vec::with_capacity(13 + (slice.len() - 9));
                std_lzma.extend_from_slice(&slice[4..9]);
                std_lzma.extend_from_slice(&(e.uncomp_size as u64).to_le_bytes());
                std_lzma.extend_from_slice(&slice[9..]);
                let mut out = Vec::with_capacity(e.uncomp_size);
                let mut cur = std::io::Cursor::new(&std_lzma);
                lzma_rs::lzma_decompress(&mut cur, &mut out).ok()?;
                Some(out)
            }
            _ => None,
        }
    }
}

fn find_eocd(data: &[u8]) -> Option<usize> {
    if data.len() < 22 {
        return None;
    }
    let min_pos = data.len().saturating_sub(65557);
    let mut pos = data.len() - 22;
    loop {
        if &data[pos..pos + 4] == b"PK\x05\x06" {
            return Some(pos);
        }
        if pos == min_pos {
            break;
        }
        pos -= 1;
    }
    None
}

/// Combined TF2 asset filesystem (embedded BSP pakfile first, then VPKs).
pub struct AssetStore {
    pub pak: Option<ZipPak>,
    pub vpks: Vec<VpkArchive>,
}

/// Parsed metadata from a Valve Material (`.vmt`) file.
#[derive(Debug, Clone, Default)]
pub struct VmtInfo {
    pub basetexture: Option<String>,
    pub basetexture2: Option<String>,
    pub bumpmap: Option<String>,
    pub detail: Option<String>,
    pub detail_scale: f32,
    pub detail_blend_factor: f32,
    pub detail_blend_mode: u8,
    pub ssbump: bool,
    pub phong: bool,
    pub phong_exponent: f32,
    pub phong_boost: f32,
    pub basemap_alpha_phong_mask: bool,
    pub envmap: bool,
    pub rimlight: bool,
    pub alphatest: bool,
    pub translucent: bool,
    pub additive: bool,
    pub decal_modulate: bool,
    pub nocull: bool,
    pub selfillum: bool,
    pub unlit: bool,
    pub is_water: bool,
    pub is_refract: bool,
    pub half_height_sky: bool,
    pub has_scroll: bool,
    pub blend_tint_by_base_alpha: bool,
    pub colortint_base: Option<[f32; 3]>,
    pub color_tint: [f32; 3],
    pub alpha: f32,
}

impl AssetStore {
    pub fn open_tf2(tf_dir: &Path, bsp_pak: Option<Vec<u8>>) -> Self {
        let mut vpks = Vec::new();
        for name in ["tf2_misc_dir.vpk", "tf2_textures_dir.vpk"] {
            let p = tf_dir.join(name);
            if let Ok(vpk) = VpkArchive::open(&p) {
                vpks.push(vpk);
            }
        }
        // Also check sibling hl2 VPKs if present
        if let Some(parent) = tf_dir.parent() {
            for name in ["hl2/hl2_misc_dir.vpk", "hl2/hl2_textures_dir.vpk"] {
                let p = parent.join(name);
                if let Ok(vpk) = VpkArchive::open(&p) {
                    vpks.push(vpk);
                }
            }
        }
        let pak = bsp_pak.map(ZipPak::from_bytes);
        Self { pak, vpks }
    }

    pub fn read_file(&self, path: &str) -> Option<Vec<u8>> {
        let norm = path
            .replace('\\', "/")
            .trim_start_matches('/')
            .to_ascii_lowercase();
        if let Some(pak) = &self.pak {
            if let Some(bytes) = pak.read_file(&norm) {
                return Some(bytes);
            }
        }
        for vpk in &self.vpks {
            if let Some(bytes) = vpk.read_file(&norm) {
                return Some(bytes);
            }
        }
        None
    }

    /// Resolve a material name into parsed VMT properties (`$basetexture`, `$basetexture2`,
    /// `$alphatest`, `$translucent`, `$nocull`, `$color`/`$color2`, skybox transform).
    pub fn resolve_vmt(&self, mat_name: &str) -> VmtInfo {
        let clean = normalize_mat_path(mat_name);
        let mut info = VmtInfo {
            detail_scale: 4.0,
            detail_blend_factor: 1.0,
            color_tint: [1.0, 1.0, 1.0],
            alpha: 1.0,
            ..Default::default()
        };
        if self.resolve_vmt_recursive(&clean, 0, &mut info) {
            return info;
        }
        // Fallback: strip BSP cubemap patch prefix `maps/<map>/..._<x>_<y>_<z>`
        if let Some(stripped) = strip_bsp_patch_prefix(&clean) {
            if self.resolve_vmt_recursive(&stripped, 0, &mut info) {
                return info;
            }
        }
        // Direct VTF fallback if no VMT exists
        let direct = format!("materials/{clean}.vtf");
        if self.has_file(&direct) {
            info.basetexture = Some(direct);
        }
        info
    }

    pub fn has_file(&self, path: &str) -> bool {
        let norm = path
            .replace('\\', "/")
            .trim_start_matches('/')
            .to_ascii_lowercase();
        if let Some(pak) = &self.pak {
            if pak.entries.contains_key(&norm) {
                return true;
            }
        }
        self.vpks.iter().any(|v| v.entries.contains_key(&norm))
    }

    /// Resolve a BSP material name into its `$basetexture` `.vtf` bytes.
    pub fn load_material_vtf(&self, mat_name: &str) -> Option<Vec<u8>> {
        let info = self.resolve_vmt(mat_name);
        if let Some(p) = &info.basetexture {
            if let Some(b) = self.read_file(p) {
                return Some(b);
            }
        }
        let clean = normalize_mat_path(mat_name);
        self.read_file(&format!("materials/{clean}.vtf"))
    }

    fn resolve_vmt_recursive(&self, mat_clean: &str, depth: usize, out: &mut VmtInfo) -> bool {
        if depth > 4 {
            return false;
        }
        let vmt_path = if mat_clean.ends_with(".vmt") {
            if mat_clean.starts_with("materials/") {
                mat_clean.to_string()
            } else {
                format!("materials/{mat_clean}")
            }
        } else {
            format!("materials/{mat_clean}.vmt")
        };
        let Some(bytes) = self.read_file(&vmt_path) else {
            return false;
        };
        let text = String::from_utf8_lossy(&bytes);

        let mut include_target: Option<String> = None;
        let mut hdr_fallback: Option<String> = None;
        let mut saw_shader = false;
        let mut water_fog_color: Option<[f32; 3]> = None;

        for raw_line in text.lines() {
            let line = strip_vmt_comment(raw_line).trim();
            if line.is_empty() || line.starts_with('{') || line.starts_with('}') {
                continue;
            }
            if !saw_shader && !line.contains(' ') && !line.contains('\t') {
                saw_shader = true;
                let sh = line.trim_matches('"').to_ascii_lowercase();
                if sh == "water" {
                    out.is_water = true;
                    out.translucent = true;
                } else if sh == "unlitgeneric" || sh == "unlittwotexture" {
                    out.unlit = true;
                } else if sh == "refract" {
                    out.is_refract = true;
                    out.translucent = true;
                } else if sh == "decalmodulate" {
                    out.decal_modulate = true;
                    out.translucent = true;
                }
                continue;
            }
            if let Some((k, v)) = parse_kv(line) {
                let kl = k.to_ascii_lowercase();
                match kl.as_str() {
                    "$basetexture" if out.basetexture.is_none() => {
                        out.basetexture = Some(normalize_vtf_path(&v));
                    }
                    "$hdrbasetexture" | "$hdrcompressedtexture" if hdr_fallback.is_none() => {
                        hdr_fallback = Some(normalize_vtf_path(&v));
                    }
                    "$basetexture2" if out.basetexture2.is_none() => {
                        out.basetexture2 = Some(normalize_vtf_path(&v));
                    }
                    "$bumpmap" if out.bumpmap.is_none() => {
                        out.bumpmap = Some(normalize_vtf_path(&v));
                    }
                    "$detail" if out.detail.is_none() => {
                        out.detail = Some(normalize_vtf_path(&v));
                    }
                    "$detailscale" => {
                        if let Ok(sc) = v.trim().parse::<f32>() {
                            if sc.is_finite() && sc > 0.05 {
                                out.detail_scale = sc.clamp(0.25, 32.0);
                            }
                        }
                    }
                    "$detailblendfactor" => {
                        if let Ok(f) = v.trim().parse::<f32>() {
                            if f.is_finite() {
                                out.detail_blend_factor = f.clamp(0.0, 2.0);
                            }
                        }
                    }
                    "$detailblendmode" => {
                        if let Ok(m) = v.trim().parse::<i32>() {
                            out.detail_blend_mode = m.clamp(0, 15) as u8;
                        }
                    }
                    "$ssbump" => {
                        if parse_vmt_bool(&v) {
                            out.ssbump = true;
                        }
                    }
                    "$phong" => {
                        if parse_vmt_bool(&v) {
                            out.phong = true;
                        }
                    }
                    "$phongexponent" => {
                        if let Ok(e) = v.trim().parse::<f32>() {
                            out.phong_exponent = e.clamp(1.0, 256.0);
                        }
                    }
                    "$phongboost" => {
                        if let Ok(b) = v.trim().parse::<f32>() {
                            out.phong_boost = b.clamp(0.0, 16.0);
                        }
                    }
                    "$basemapalphaphongmask" => {
                        if parse_vmt_bool(&v) {
                            out.basemap_alpha_phong_mask = true;
                        }
                    }
                    "$envmap" => {
                        let vt = v.trim();
                        if !vt.is_empty() && vt != "0" && !vt.eq_ignore_ascii_case("none") {
                            out.envmap = true;
                        }
                    }
                    "$rimlight" => {
                        if parse_vmt_bool(&v) {
                            out.rimlight = true;
                        }
                    }
                    "$blendtintbybasealpha" => {
                        if parse_vmt_bool(&v) {
                            out.blend_tint_by_base_alpha = true;
                        }
                    }
                    "$colortint_base" => {
                        if let Some(c) = parse_vmt_color(&v) {
                            out.colortint_base = Some(c);
                        }
                    }
                    "texturescrollrate" => {
                        if let Ok(r) = v.trim().parse::<f32>() {
                            if r.abs() > 0.01 {
                                out.has_scroll = true;
                            }
                        }
                    }
                    "$alphatest" => {
                        if parse_vmt_bool(&v) {
                            out.alphatest = true;
                        }
                    }
                    "$translucent" => {
                        if parse_vmt_bool(&v) {
                            out.translucent = true;
                        }
                    }
                    "$additive" => {
                        if parse_vmt_bool(&v) {
                            out.additive = true;
                            out.translucent = true;
                        }
                    }
                    "$nocull" => {
                        if parse_vmt_bool(&v) {
                            out.nocull = true;
                        }
                    }
                    "$selfillum" => {
                        if parse_vmt_bool(&v) {
                            out.selfillum = true;
                        }
                    }
                    "%compilewater" => {
                        if parse_vmt_bool(&v) {
                            out.is_water = true;
                            out.translucent = true;
                        }
                    }
                    "$alpha" => {
                        if let Ok(a) = v.trim().parse::<f32>() {
                            out.alpha = a.clamp(0.05, 1.0);
                            if a < 0.99 {
                                out.translucent = true;
                            }
                        }
                    }
                    "$fogcolor" | "$refracttint" if water_fog_color.is_none() => {
                        if let Some(c) = parse_vmt_color(&v) {
                            water_fog_color = Some(c);
                        }
                    }
                    "$basetexturetransform" => {
                        let vl = v.to_ascii_lowercase();
                        if vl.contains("scale 1 2") || vl.contains("scale 1.0 2.0") {
                            out.half_height_sky = true;
                        }
                    }
                    "$color" | "$color2" => {
                        if let Some(c) = parse_vmt_color(&v) {
                            out.color_tint = c;
                        }
                    }
                    "include" if include_target.is_none() => {
                        include_target = Some(v);
                    }
                    _ => {}
                }
            }
        }

        if out.is_water {
            if let Some(wc) = water_fog_color {
                out.color_tint = wc;
            } else if out.color_tint == [1.0, 1.0, 1.0] {
                out.color_tint = [0.16, 0.34, 0.42];
            }
        }

        if let Some(inc) = include_target {
            self.resolve_vmt_recursive(&normalize_mat_path(&inc), depth + 1, out);
        }
        if out.basetexture.is_none() {
            out.basetexture = hdr_fallback;
        }
        true
    }
}

fn normalize_vtf_path(v: &str) -> String {
    let s = v
        .replace('\\', "/")
        .trim_start_matches('/')
        .to_ascii_lowercase();
    let s = s.strip_prefix("materials/").unwrap_or(&s);
    let s = s.strip_suffix(".vtf").unwrap_or(s);
    format!("materials/{s}.vtf")
}

fn parse_vmt_bool(v: &str) -> bool {
    let t = v.trim();
    t == "1" || t.eq_ignore_ascii_case("true")
}

fn parse_vmt_color(v: &str) -> Option<[f32; 3]> {
    let trimmed = v.trim();
    let is_byte = trimmed.starts_with('{');
    let inner = trimmed.trim_matches(|c| matches!(c, '[' | ']' | '{' | '}' | ' ' | '\t'));
    let mut vals = inner.split_whitespace().filter_map(|s| s.parse::<f32>().ok());
    let mut r = vals.next()?;
    let mut g = vals.next()?;
    let mut b = vals.next()?;
    if is_byte || r > 1.5 || g > 1.5 || b > 1.5 {
        r /= 255.0;
        g /= 255.0;
        b /= 255.0;
    }
    Some([r.clamp(0.05, 1.5), g.clamp(0.05, 1.5), b.clamp(0.05, 1.5)])
}

/// Strip `maps/<mapname>/..._<x>_<y>_<z>` cubemap patch suffixes to fall back to the base VMT.
fn strip_bsp_patch_prefix(clean: &str) -> Option<String> {
    let rest = clean.strip_prefix("maps/")?;
    let (_, after_map) = rest.split_once('/')?;
    // Trim trailing `_<int>_<int>_<int>` cubemap coordinates if present
    let parts: Vec<&str> = after_map.rsplitn(4, '_').collect();
    if parts.len() == 4
        && parts[0].parse::<i32>().is_ok()
        && parts[1].parse::<i32>().is_ok()
        && parts[2].parse::<i32>().is_ok()
    {
        return Some(parts[3].to_string());
    }
    Some(after_map.to_string())
}

/// Strip `maps/<mapname>/..._<x>_<y>_<z>` cubemap patch prefixes if needed.
fn normalize_mat_path(raw: &str) -> String {
    let mut s = raw
        .replace('\\', "/")
        .trim_start_matches('/')
        .to_ascii_lowercase();
    if let Some(rest) = s.strip_prefix("materials/") {
        s = rest.to_string();
    }
    s
}

fn strip_vmt_comment(line: &str) -> &str {
    let mut in_quotes = false;
    let bytes = line.as_bytes();
    for i in 0..bytes.len() {
        if bytes[i] == b'"' {
            in_quotes = !in_quotes;
        } else if !in_quotes && bytes[i] == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
            return &line[..i];
        }
    }
    line
}

fn parse_kv(line: &str) -> Option<(String, String)> {
    let mut tokens = Vec::with_capacity(2);
    let mut chars = line.chars().peekable();
    while let Some(&c) = chars.peek() {
        if c.is_whitespace() {
            chars.next();
            continue;
        }
        if c == '"' {
            chars.next();
            let mut tok = String::new();
            while let Some(ch) = chars.next() {
                if ch == '"' {
                    break;
                }
                tok.push(ch);
            }
            tokens.push(tok);
        } else {
            let mut tok = String::new();
            while let Some(&ch) = chars.peek() {
                if ch.is_whitespace() || ch == '"' {
                    break;
                }
                tok.push(ch);
                chars.next();
            }
            tokens.push(tok);
        }
        if tokens.len() >= 2 {
            break;
        }
    }
    if tokens.len() >= 2 {
        Some((tokens[0].clone(), tokens[1].clone()))
    } else {
        None
    }
}
