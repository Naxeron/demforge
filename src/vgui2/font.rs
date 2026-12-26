//! From-scratch TrueType font loader & dynamic shelf-packed RGBA8 glyph atlas for VGUI2.
//! - Loads all `CustomFontFiles` from `ClientScheme.res` (both stock TF2 `.ttf`s and arbitrary
//!   custom HUD `.ttf`/`.otf` fonts such as `grisaia.ttf`, `tf2crosshairs.ttf`, `blocks.ttf`)
//! - Inspects TrueType `name` tables directly to map VGUI face names (e.g. `"TF2 Build"`,
//!   `"TF2 Secondary"`, `"grisaiaedit"`, `"Verdana"`) to exact font faces, with automatic Linux
//!   system-font fallback (`/usr/share/fonts/...`) for classic Windows UI faces
//! - Rasterizes glyphs lazily into a single `2048x2048` premultiplied RGBA8 atlas where black
//!   `outline`, `dropshadow`, and `blur` halos are baked directly with the white glyph body so
//!   tinted outlined/shadowed text renders in ONE quad per glyph with exact alpha fidelity!

use crate::fxhash::FxHashMap;
use crate::vgui2::fs::VguiFs;
use crate::vgui2::scheme::{FontFlags, ResolvedFontSpec, VguiScheme};
use ab_glyph::{Font, FontArc, GlyphId, PxScale, ScaleFont};
use std::path::Path;

pub const ATLAS_W: u32 = 2048;
pub const ATLAS_H: u32 = 2048;

#[derive(Debug, Clone, Copy)]
pub struct CachedGlyph {
    /// UV rect in `[0..1]` inside the glyph atlas.
    pub uv: [f32; 4], // u0, v0, u1, v1
    /// Offset from pen `(x, baseline_y)` to top-left of the glyph quad in pixels.
    pub offset: [f32; 2],
    /// Pixel size `(w, h)` of the glyph quad (`0, 0` for whitespace).
    pub size: [f32; 2],
    /// Horizontal advance in pixels.
    pub advance: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct GlyphKey {
    face_idx: u16,
    tall_px: u16,
    flags_bits: u16,
    blur_px: u8,
    weight_bold: bool,
    ch: char,
}

#[derive(Debug, Clone)]
pub struct DirtyAtlasRect {
    pub x: u32,
    pub y: u32,
    pub w: u32,
    pub h: u32,
    pub rgba: Vec<u8>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct StyleKey {
    primary_face_idx: u16,
    tall_px: u16,
    flags_bits: u16,
    blur_px: u8,
    want_bold_650: bool,
    want_bold_700: bool,
}

struct FontStyleSlot {
    primary_face_idx: usize,
    tall_f: f32,
    baseline_y: f32,
    primary_scale_x: f32,
    ascii_glyphs: [Option<CachedGlyph>; 96],
}

#[derive(Clone)]
struct StyleMruEntry {
    face_name: std::sync::Arc<str>,
    tall_px: u16,
    flags_bits: u16,
    blur_px: u8,
    want_bold_650: bool,
    want_bold_700: bool,
    slot_idx: usize,
}

struct LoadedFace {
    font: FontArc,
    names: Vec<String>,
    is_bold: bool,
    /// `100.0 / (ascent_100 - descent_100).max(50.0)` matching `compute_px_scale`.
    scale_for_tall_factor: f32,
    /// `scale_for_tall_factor * sf100.scale_factor().horizontal / 100.0`.
    tall_to_scale_x: f32,
    /// `scale_for_tall_factor * sf100.ascent() / 100.0`.
    tall_to_ascent: f32,
    /// Precomputed GlyphId for ASCII `32..128`.
    ascii_gids: [GlyphId; 96],
    /// Precomputed unscaled horizontal advance for ASCII `32..128`.
    ascii_adv_unscaled: [f32; 96],
    /// Lazily built unscaled ASCII kerning table (`None` = uninitialized, `Some(None)` = no kern).
    ascii_kern_unscaled: Option<Option<Box<[f32; 96 * 96]>>>,
}

pub struct VguiFontManager {
    faces: Vec<LoadedFace>,
    /// Lowercased family/declared name -> `(regular_face_idx, Option<bold_face_idx>)`.
    name_map: FxHashMap<String, (usize, Option<usize>)>,
    fallback_regular: usize,
    fallback_bold: usize,
    fallback_mono: usize,
    glyphs: FxHashMap<GlyphKey, CachedGlyph>,
    style_map: FxHashMap<StyleKey, usize>,
    style_slots: Vec<FontStyleSlot>,
    style_mru: [Option<StyleMruEntry>; 4],
    style_mru_next: usize,
    non_ascii_kern_cache: FxHashMap<(u16, u16, u16), f32>,
    atlas_rgba: Vec<u8>,
    shelf_x: u32,
    shelf_y: u32,
    shelf_h: u32,
    atlas_full_dirty: bool,
    dirty_rects: Vec<DirtyAtlasRect>,
}

impl VguiFontManager {
    pub fn load(fs: &VguiFs, scheme: &VguiScheme) -> Self {
        let mut mgr = Self {
            faces: Vec::new(),
            name_map: FxHashMap::default(),
            fallback_regular: 0,
            fallback_bold: 0,
            fallback_mono: 0,
            glyphs: FxHashMap::with_capacity_and_hasher(512, Default::default()),
            style_map: FxHashMap::with_capacity_and_hasher(64, Default::default()),
            style_slots: Vec::with_capacity(64),
            style_mru: [None, None, None, None],
            style_mru_next: 0,
            non_ascii_kern_cache: FxHashMap::default(),
            atlas_rgba: vec![0u8; (ATLAS_W * ATLAS_H * 4) as usize],
            shelf_x: 1,
            shelf_y: 1,
            shelf_h: 0,
            atlas_full_dirty: true,
            dirty_rects: Vec::new(),
        };

        // Always keep a solid 2x2 white texel block at (0, 0) in the atlas? No, keep glyph atlas
        // dedicated to glyphs (renderer binds a dedicated 1x1 white texture for solid rects).

        // 1. Load all CustomFontFiles declared in ClientScheme.res
        for entry in &scheme.custom_font_files {
            if let Some(loaded) = fs.read_file(&entry.vpath) {
                mgr.register_font_bytes(
                    loaded.bytes,
                    entry.declared_name.as_deref(),
                    Some(&entry.vpath),
                );
            }
        }

        // 2. Ensure stock TF2 core fonts are always registered even if a minimal custom
        //    clientscheme omitted their CustomFontFiles entries.
        const STOCK_FONTS: [(&str, &str); 6] = [
            ("resource/tf2.ttf", "TF2"),
            ("resource/tf2build.ttf", "TF2 Build"),
            ("resource/tf2secondary.ttf", "TF2 Secondary"),
            ("resource/tf2professor.ttf", "TF2 Professor"),
            ("resource/ocra.ttf", "ocra"),
            ("resource/tf.ttf", "TF"),
        ];
        for (vpath, name) in STOCK_FONTS {
            if !mgr.name_map.contains_key(&name.to_ascii_lowercase()) {
                if let Some(loaded) = fs.read_file(vpath) {
                    mgr.register_font_bytes(loaded.bytes, Some(name), Some(vpath));
                }
            }
        }

        // 3. Load clean Linux system sans/bold/mono fallback fonts for Windows UI faces
        //    (`Verdana`, `Tahoma`, `Arial`, `Trebuchet MS`, `Courier New`, `Times New Roman`).
        //    Prefer metric-compatible `LiberationSans` or `DejaVuSansCondensed` before extra-wide
        //    `DejaVuSans` so killfeed pills and VGUI labels match TF2's compact horizontal width.
        let sys_reg = mgr.load_first_system_font(&[
            "/usr/share/fonts/liberation-fonts/LiberationSans-Regular.ttf",
            "/usr/share/fonts/TTF/LiberationSans-Regular.ttf",
            "/usr/share/fonts/dejavu/DejaVuSansCondensed.ttf",
            "/usr/share/fonts/TTF/DejaVuSansCondensed.ttf",
            "/usr/share/fonts/noto/NotoSans-Regular.ttf",
            "/usr/share/fonts/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/TTF/DejaVuSans.ttf",
        ]);
        let sys_bold = mgr.load_first_system_font(&[
            "/usr/share/fonts/liberation-fonts/LiberationSans-Bold.ttf",
            "/usr/share/fonts/TTF/LiberationSans-Bold.ttf",
            "/usr/share/fonts/dejavu/DejaVuSansCondensed-Bold.ttf",
            "/usr/share/fonts/TTF/DejaVuSansCondensed-Bold.ttf",
            "/usr/share/fonts/noto/NotoSans-Bold.ttf",
            "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
        ]);
        let sys_mono = mgr.load_first_system_font(&[
            "/usr/share/fonts/dejavu/DejaVuSansMono.ttf",
            "/usr/share/fonts/liberation-fonts/LiberationMono-Regular.ttf",
            "/usr/share/fonts/TTF/DejaVuSansMono.ttf",
        ]);

        let tf2_sec = mgr.name_map.get("tf2 secondary").map(|&(r, _)| r);
        let tf2_build = mgr.name_map.get("tf2 build").map(|&(r, _)| r);

        mgr.fallback_regular = sys_reg.or(tf2_sec).unwrap_or(0);
        mgr.fallback_bold = sys_bold.or(tf2_build).unwrap_or(mgr.fallback_regular);
        mgr.fallback_mono = sys_mono.unwrap_or(mgr.fallback_regular);

        // Alias classic Windows UI font names used in Valve's ClientScheme.res
        for win_sans in [
            "verdana",
            "tahoma",
            "arial",
            "trebuchet ms",
            "helvetica",
            "segoe ui",
            "microsoft sans serif",
            "marlett",
            "default",
        ] {
            mgr.name_map
                .entry(win_sans.to_owned())
                .or_insert((mgr.fallback_regular, Some(mgr.fallback_bold)));
        }
        for win_mono in ["courier new", "lucida console", "consolas", "fixedsys"] {
            mgr.name_map
                .entry(win_mono.to_owned())
                .or_insert((mgr.fallback_mono, Some(mgr.fallback_mono)));
        }

        mgr
    }

    fn load_first_system_font(&mut self, candidates: &[&str]) -> Option<usize> {
        for p in candidates {
            if Path::new(p).is_file() {
                if let Ok(bytes) = std::fs::read(p) {
                    if let Some(idx) = self.register_font_bytes(bytes, None, Some(p)) {
                        return Some(idx);
                    }
                }
            }
        }
        None
    }

    fn register_font_bytes(
        &mut self,
        bytes: Vec<u8>,
        declared_name: Option<&str>,
        path_hint: Option<&str>,
    ) -> Option<usize> {
        let ttf_names = extract_ttf_names(&bytes);
        let font = FontArc::try_from_vec(bytes).ok()?;
        let mut names = Vec::new();
        if let Some(dn) = declared_name {
            if !dn.trim().is_empty() {
                names.push(dn.trim().to_ascii_lowercase());
            }
        }
        for n in &ttf_names {
            let l = n.trim().to_ascii_lowercase();
            if !l.is_empty() && !names.contains(&l) {
                names.push(l);
            }
        }
        if let Some(ph) = path_hint {
            if let Some(stem) = Path::new(ph).file_stem().and_then(|s| s.to_str()) {
                let l = stem.to_ascii_lowercase();
                if !names.contains(&l) {
                    names.push(l);
                }
            }
        }
        let is_bold = names
            .iter()
            .any(|n| n.contains("bold") || n.contains("extrabold") || n.contains("heavy"));

        let sf100 = font.as_scaled(PxScale::from(100.0));
        let h100 = (sf100.ascent() - sf100.descent()).max(50.0);
        let scale_for_tall_factor = 100.0 / h100;
        let tall_to_scale_x = scale_for_tall_factor * sf100.scale_factor().horizontal * 0.01;
        let tall_to_ascent = scale_for_tall_factor * sf100.ascent() * 0.01;
        let mut ascii_gids = [GlyphId(0); 96];
        let mut ascii_adv_unscaled = [0.0f32; 96];
        for i in 0..96usize {
            let ch = (i as u8 + 32) as char;
            let gid = font.glyph_id(ch);
            ascii_gids[i] = gid;
            ascii_adv_unscaled[i] = font.h_advance_unscaled(gid);
        }

        let idx = self.faces.len();
        self.faces.push(LoadedFace {
            font,
            names: names.clone(),
            is_bold,
            scale_for_tall_factor,
            tall_to_scale_x,
            tall_to_ascent,
            ascii_gids,
            ascii_adv_unscaled,
            ascii_kern_unscaled: None,
        });

        for n in names {
            let entry = self.name_map.entry(n).or_insert((idx, None));
            if is_bold {
                entry.1 = Some(idx);
            } else {
                entry.0 = idx;
            }
        }
        Some(idx)
    }

    pub fn face_count(&self) -> usize {
        self.faces.len()
    }

    /// Resolve a `ResolvedFontSpec` to a loaded face index + effective pixel scale (zero alloc on ASCII names).
    pub fn resolve_face_index(&self, spec: &ResolvedFontSpec) -> Option<usize> {
        if self.faces.is_empty() {
            return None;
        }
        let trimmed = spec.face_name.trim();
        let want_bold = spec.weight >= 650;
        let mut stack_buf = [0u8; 64];
        let heap_key;
        let key: &str = if trimmed.len() <= stack_buf.len() && trimmed.is_ascii() {
            for (dst, &b) in stack_buf[..trimmed.len()].iter_mut().zip(trimmed.as_bytes()) {
                *dst = b.to_ascii_lowercase();
            }
            // SAFETY: ASCII bytes lowercased remain valid UTF-8
            unsafe { std::str::from_utf8_unchecked(&stack_buf[..trimmed.len()]) }
        } else {
            heap_key = trimmed.to_ascii_lowercase();
            heap_key.as_str()
        };
        if let Some(&(reg, bold_opt)) = self.name_map.get(key) {
            return Some(if want_bold {
                bold_opt.unwrap_or(reg)
            } else {
                reg
            });
        }
        // Fuzzy fallback: match stripped spaces/underscores (e.g. `grisaiaedit` vs `grisaia edit`)
        let compact: String = key.chars().filter(|c| c.is_ascii_alphanumeric()).collect();
        for (i, face) in self.faces.iter().enumerate() {
            if face.names.iter().any(|n| {
                let nc: String = n.chars().filter(|c| c.is_ascii_alphanumeric()).collect();
                nc == compact
            }) {
                return Some(i);
            }
        }
        Some(if want_bold {
            self.fallback_bold
        } else {
            self.fallback_regular
        })
    }

    #[inline]
    fn ensure_ascii_kern(&mut self, face_idx: usize) {
        if self.faces[face_idx].ascii_kern_unscaled.is_some() {
            return;
        }
        let f = &self.faces[face_idx];
        let mut any = false;
        let mut table = vec![0.0f32; 96 * 96].into_boxed_slice();
        for a in 0..96usize {
            let ga = f.ascii_gids[a];
            if ga.0 == 0 {
                continue;
            }
            let row = a * 96;
            for b in 0..96usize {
                let gb = f.ascii_gids[b];
                if gb.0 == 0 {
                    continue;
                }
                let k = f.font.kern_unscaled(ga, gb);
                if k != 0.0 {
                    table[row + b] = k;
                    any = true;
                }
            }
        }
        self.faces[face_idx].ascii_kern_unscaled = if any {
            Some(Some(table.try_into().unwrap()))
        } else {
            Some(None)
        };
    }

    #[inline]
    fn kern_unscaled_cached(&mut self, face_idx: usize, a: char, b: char) -> f32 {
        let au = a as u32;
        let bu = b as u32;
        if au >= 32 && au < 128 && bu >= 32 && bu < 128 {
            self.ensure_ascii_kern(face_idx);
            if let Some(Some(ref tbl)) = self.faces[face_idx].ascii_kern_unscaled {
                return tbl[(au - 32) as usize * 96 + (bu - 32) as usize];
            }
            return 0.0;
        }
        let ga = self.faces[face_idx].font.glyph_id(a);
        let gb = self.faces[face_idx].font.glyph_id(b);
        if ga.0 == 0 || gb.0 == 0 {
            return 0.0;
        }
        let key = (face_idx as u16, ga.0, gb.0);
        if let Some(&v) = self.non_ascii_kern_cache.get(&key) {
            return v;
        }
        let v = self.faces[face_idx].font.kern_unscaled(ga, gb);
        if self.non_ascii_kern_cache.len() < 4096 {
            self.non_ascii_kern_cache.insert(key, v);
        }
        v
    }

    #[inline]
    fn get_or_create_style_slot(&mut self, spec: &ResolvedFontSpec) -> Option<usize> {
        let tall_px = spec.tall_px.clamp(6, 256) as u16;
        let flags_bits = pack_flags(spec.flags);
        let blur_px = spec.blur_px.clamp(0, 4) as u8;
        let want_bold_650 = spec.weight >= 650;
        let want_bold_700 = spec.weight >= 700;
        // 4-entry inline MRU cache: hits in O(1) via `Arc::ptr_eq` with ZERO lowercasing or HashMap probes!
        for entry in self.style_mru.iter().flatten() {
            if entry.tall_px == tall_px
                && entry.flags_bits == flags_bits
                && entry.blur_px == blur_px
                && entry.want_bold_650 == want_bold_650
                && entry.want_bold_700 == want_bold_700
                && (std::sync::Arc::ptr_eq(&entry.face_name, &spec.face_name)
                    || *entry.face_name == *spec.face_name)
            {
                return Some(entry.slot_idx);
            }
        }
        let primary_face_idx = self.resolve_face_index(spec)?;
        let skey = StyleKey {
            primary_face_idx: primary_face_idx as u16,
            tall_px,
            flags_bits,
            blur_px,
            want_bold_650,
            want_bold_700,
        };
        let slot_idx = if let Some(&existing) = self.style_map.get(&skey) {
            existing
        } else {
            let tall_f = tall_px as f32;
            let f = &self.faces[primary_face_idx];
            let baseline_y = tall_f * f.tall_to_ascent;
            let primary_scale_x = tall_f * f.tall_to_scale_x;
            let idx = self.style_slots.len();
            self.style_slots.push(FontStyleSlot {
                primary_face_idx,
                tall_f,
                baseline_y,
                primary_scale_x,
                ascii_glyphs: [None; 96],
            });
            self.style_map.insert(skey, idx);
            idx
        };
        self.style_mru[self.style_mru_next] = Some(StyleMruEntry {
            face_name: spec.face_name.clone(),
            tall_px,
            flags_bits,
            blur_px,
            want_bold_650,
            want_bold_700,
            slot_idx,
        });
        self.style_mru_next = (self.style_mru_next + 1) & 3;
        Some(slot_idx)
    }

    /// Resolve the actual font face for a single character `ch` (falling back to bold/regular
    /// system Unicode fonts for Cyrillic/CJK/symbols when the primary HUD face lacks the glyph).
    #[inline]
    fn resolve_glyph_face(&self, primary_idx: usize, want_bold: bool, ch: char) -> usize {
        let u = ch as u32;
        if u >= 32 && u < 128 {
            let ai = (u - 32) as usize;
            if self.faces[primary_idx].ascii_gids[ai].0 != 0 || ch == ' ' {
                return primary_idx;
            }
            if want_bold && self.faces[self.fallback_bold].ascii_gids[ai].0 != 0 {
                return self.fallback_bold;
            }
            if self.faces[self.fallback_regular].ascii_gids[ai].0 != 0 {
                return self.fallback_regular;
            }
            return primary_idx;
        }
        if self.faces[primary_idx].font.glyph_id(ch).0 != 0
            || ch == '\0'
            || ch.is_ascii_whitespace()
        {
            return primary_idx;
        }
        if want_bold && self.faces[self.fallback_bold].font.glyph_id(ch).0 != 0 {
            return self.fallback_bold;
        }
        if self.faces[self.fallback_regular].font.glyph_id(ch).0 != 0 {
            return self.fallback_regular;
        }
        primary_idx
    }

    /// Measure `(width_px, height_px)` of `text` in `spec`.
    pub fn measure_text(&mut self, spec: &ResolvedFontSpec, text: &str) -> (f32, f32) {
        let tall = spec.tall_px.max(6) as f32;
        if text.is_empty() {
            return (0.0, tall);
        }
        let Some(slot_idx) = self.get_or_create_style_slot(spec) else {
            return (text.chars().count() as f32 * tall * 0.55, tall);
        };
        let face_idx = self.style_slots[slot_idx].primary_face_idx;
        let want_bold = spec.weight >= 650;
        self.ensure_ascii_kern(face_idx);
        let mut w = 0.0f32;
        let mut prev_face: usize = usize::MAX;
        let mut prev_ch: char = '\0';

        // Fast ASCII loop when all bytes are printable ASCII (`32..128`)
        if text.is_ascii() {
            let primary_scale_x = tall * self.faces[face_idx].tall_to_scale_x;
            for &b in text.as_bytes() {
                if b < 32 || b == 127 {
                    prev_face = usize::MAX;
                    continue;
                }
                let ai = (b - 32) as usize;
                let ch = b as char;
                let f_idx = if self.faces[face_idx].ascii_gids[ai].0 != 0 || b == b' ' {
                    face_idx
                } else {
                    self.resolve_glyph_face(face_idx, want_bold, ch)
                };
                let scale_x = if f_idx == face_idx {
                    primary_scale_x
                } else {
                    tall * self.faces[f_idx].tall_to_scale_x
                };
                if prev_face == f_idx {
                    let prev_ai = (prev_ch as u32 - 32) as usize;
                    if f_idx != face_idx {
                        self.ensure_ascii_kern(f_idx);
                    }
                    if let Some(Some(ref tbl)) = self.faces[f_idx].ascii_kern_unscaled {
                        w += tbl[prev_ai * 96 + ai] * scale_x;
                    }
                }
                w += self.faces[f_idx].ascii_adv_unscaled[ai] * scale_x;
                prev_face = f_idx;
                prev_ch = ch;
            }
            return (w.ceil(), tall);
        }

        for ch in text.chars() {
            if ch == '\n' || ch == '\r' || ch < ' ' {
                prev_face = usize::MAX;
                continue;
            }
            let f_idx = self.resolve_glyph_face(face_idx, want_bold, ch);
            let scale_x = tall * self.faces[f_idx].tall_to_scale_x;
            if prev_face == f_idx {
                let k = self.kern_unscaled_cached(f_idx, prev_ch, ch);
                w += k * scale_x;
            }
            let u = ch as u32;
            let adv_unscaled = if u >= 32 && u < 128 {
                self.faces[f_idx].ascii_adv_unscaled[(u - 32) as usize]
            } else {
                let gid = self.faces[f_idx].font.glyph_id(ch);
                self.faces[f_idx].font.h_advance_unscaled(gid)
            };
            w += adv_unscaled * scale_x;
            prev_face = f_idx;
            prev_ch = ch;
        }
        (w.ceil(), tall)
    }

    /// High-speed single-pass text layout emitting glyph quads directly into a caller callback
    /// (`emit_quad(gx, gy, gw, gh, uv)`), resolving face/style once and hitting O(1) ASCII tables!
    #[inline]
    pub fn layout_text_quads<F: FnMut(f32, f32, f32, f32, [f32; 4])>(
        &mut self,
        spec: &ResolvedFontSpec,
        start_x: f32,
        start_y_top: f32,
        text: &str,
        mut emit_quad: F,
    ) {
        let Some(slot_idx) = self.get_or_create_style_slot(spec) else {
            return;
        };
        let (primary_face_idx, tall_f, baseline_y, primary_scale_x) = {
            let s = &self.style_slots[slot_idx];
            (s.primary_face_idx, s.tall_f, s.baseline_y, s.primary_scale_x)
        };
        let want_bold = spec.weight >= 650;
        self.ensure_ascii_kern(primary_face_idx);

        let mut pen_x = start_x;
        let base_y = start_y_top + baseline_y;
        let base_y_rounded = base_y.round();
        let mut prev_face: usize = usize::MAX;
        let mut prev_ch: char = '\0';

        // Fast ASCII byte loop: avoids UTF-8 decoding and redundant face resolution per character!
        if text.is_ascii() {
            let mut prev_ai: usize = 0;
            for &b in text.as_bytes() {
                if b < 32 || b == 127 {
                    prev_face = usize::MAX;
                    continue;
                }
                let ai = (b - 32) as usize;
                let f_idx = if self.faces[primary_face_idx].ascii_gids[ai].0 != 0 || b == b' ' {
                    primary_face_idx
                } else {
                    self.resolve_glyph_face(primary_face_idx, want_bold, b as char)
                };
                if prev_face == f_idx {
                    if f_idx != primary_face_idx {
                        self.ensure_ascii_kern(f_idx);
                    }
                    if let Some(Some(ref tbl)) = self.faces[f_idx].ascii_kern_unscaled {
                        let scale_x = if f_idx == primary_face_idx {
                            primary_scale_x
                        } else {
                            tall_f * self.faces[f_idx].tall_to_scale_x
                        };
                        pen_x += tbl[prev_ai * 96 + ai] * scale_x;
                    }
                }
                let glyph_opt = if let Some(g) = self.style_slots[slot_idx].ascii_glyphs[ai] {
                    Some(g)
                } else {
                    let g = self.get_or_rasterize_resolved(spec, f_idx, b as char);
                    self.style_slots[slot_idx].ascii_glyphs[ai] = g;
                    g
                };
                if let Some(g) = glyph_opt {
                    if g.size[0] > 0.0 && g.size[1] > 0.0 {
                        let gx = (pen_x + g.offset[0]).round();
                        let gy = (base_y_rounded + g.offset[1]).round();
                        emit_quad(gx, gy, g.size[0], g.size[1], g.uv);
                    }
                    pen_x += g.advance;
                }
                prev_face = f_idx;
                prev_ai = ai;
            }
            return;
        }

        for ch in text.chars() {
            if ch == '\n' || ch == '\r' || ch < ' ' {
                prev_face = usize::MAX;
                continue;
            }
            let u = ch as u32;
            let f_idx = self.resolve_glyph_face(primary_face_idx, want_bold, ch);
            if prev_face == f_idx {
                let scale_x = if f_idx == primary_face_idx {
                    primary_scale_x
                } else {
                    tall_f * self.faces[f_idx].tall_to_scale_x
                };
                if u >= 32 && u < 128 && (prev_ch as u32) >= 32 && (prev_ch as u32) < 128 {
                    if f_idx != primary_face_idx {
                        self.ensure_ascii_kern(f_idx);
                    }
                    if let Some(Some(ref tbl)) = self.faces[f_idx].ascii_kern_unscaled {
                        let k = tbl[(prev_ch as u32 - 32) as usize * 96 + (u - 32) as usize];
                        pen_x += k * scale_x;
                    }
                } else {
                    let k = self.kern_unscaled_cached(f_idx, prev_ch, ch);
                    pen_x += k * scale_x;
                }
            }
            let glyph_opt = if u >= 32 && u < 128 {
                let ai = (u - 32) as usize;
                if let Some(g) = self.style_slots[slot_idx].ascii_glyphs[ai] {
                    Some(g)
                } else {
                    let g = self.get_or_rasterize_resolved(spec, f_idx, ch);
                    self.style_slots[slot_idx].ascii_glyphs[ai] = g;
                    g
                }
            } else {
                self.get_or_rasterize_resolved(spec, f_idx, ch)
            };
            if let Some(g) = glyph_opt {
                if g.size[0] > 0.0 && g.size[1] > 0.0 {
                    let gx = (pen_x + g.offset[0]).round();
                    let gy = (base_y_rounded + g.offset[1]).round();
                    emit_quad(gx, gy, g.size[0], g.size[1], g.uv);
                }
                pen_x += g.advance;
            }
            prev_face = f_idx;
            prev_ch = ch;
        }
    }

    /// Approximate Valve VGUI2 `GetFontAscent` / `GetFontTall` metrics for `spec`.
    pub fn font_metrics(&self, spec: &ResolvedFontSpec) -> (f32, f32) {
        let tall = spec.tall_px.max(6) as f32;
        let Some(face_idx) = self.resolve_face_index(spec) else {
            return (tall * 0.8, tall);
        };
        let sf = self.faces[face_idx].font.as_scaled(PxScale::from(tall));
        let asc = sf.ascent();
        let desc = sf.descent().abs();
        let line_h = (asc + desc).max(tall * 0.85);
        let ratio = tall / line_h;
        (asc * ratio, tall)
    }

    /// Look up or lazily rasterize a glyph into the RGBA8 atlas.
    pub fn get_or_rasterize(&mut self, spec: &ResolvedFontSpec, ch: char) -> Option<CachedGlyph> {
        let face_idx = self.resolve_face_index(spec)?;
        let want_bold = spec.weight >= 650;
        let actual_face_idx = self.resolve_glyph_face(face_idx, want_bold, ch);
        self.get_or_rasterize_resolved(spec, actual_face_idx, ch)
    }

    fn get_or_rasterize_resolved(
        &mut self,
        spec: &ResolvedFontSpec,
        actual_face_idx: usize,
        ch: char,
    ) -> Option<CachedGlyph> {
        let tall_px = spec.tall_px.clamp(6, 256) as u16;
        let flags_bits = pack_flags(spec.flags);
        let weight_bold = spec.weight >= 700 && !self.faces[actual_face_idx].is_bold;
        let key = GlyphKey {
            face_idx: actual_face_idx as u16,
            tall_px,
            flags_bits,
            blur_px: spec.blur_px.clamp(0, 4) as u8,
            weight_bold,
            ch,
        };
        if let Some(&g) = self.glyphs.get(&key) {
            return Some(g);
        }

        let tall_f = tall_px as f32;
        let px_scale = self.compute_px_scale(actual_face_idx, tall_f);
        let sf = self.faces[actual_face_idx].font.as_scaled(px_scale);
        let gid = self.faces[actual_face_idx].font.glyph_id(ch);
        let advance = sf.h_advance(gid);

        // `ab_glyph`'s rasterizer can suffer a horizontal scanline winding bleed when ANY contour
        // vertex lands on an integer pixel coordinate (e.g. `tf2secondary.ttf` `'3'` at 1080p/1440p,
        // `tf2build.ttf` `'7'` top stroke at 1080p and inner bar at 1440p!). Pick the smallest tiny
        // subpixel offset (`|off| <= 0.043 px`, visually zero baseline shift!) that keeps EVERY
        // curve vertex at least `0.006 px` away from every integer scanline.
        let (pos_x, pos_y) = if let Some(raw_outline) = self.faces[actual_face_idx].font.outline(gid) {
            let factor = sf.scale_factor();
            let pick_safe_off = |is_y: bool| -> f32 {
                const CANDS: [f32; 7] = [0.0, 0.017, -0.017, 0.031, -0.031, 0.043, -0.043];
                let pt_ok = |p: ab_glyph::Point, off: f32| -> bool {
                    let v = if is_y {
                        -p.y * factor.vertical + off
                    } else {
                        p.x * factor.horizontal + off
                    };
                    let frac = v.rem_euclid(1.0);
                    frac > 0.006 && frac < 0.994
                };
                for &off in &CANDS {
                    let all_ok = raw_outline.curves.iter().all(|c| match *c {
                        ab_glyph::OutlineCurve::Line(p0, p1) => {
                            pt_ok(p0, off) && pt_ok(p1, off)
                        }
                        ab_glyph::OutlineCurve::Quad(p0, p1, p2) => {
                            pt_ok(p0, off) && pt_ok(p1, off) && pt_ok(p2, off)
                        }
                        ab_glyph::OutlineCurve::Cubic(p0, p1, p2, p3) => {
                            pt_ok(p0, off)
                                && pt_ok(p1, off)
                                && pt_ok(p2, off)
                                && pt_ok(p3, off)
                        }
                    });
                    if all_ok {
                        return off;
                    }
                }
                0.0173
            };
            (pick_safe_off(false), pick_safe_off(true))
        } else {
            (0.0, 0.0)
        };
        let glyph = gid.with_scale_and_position(px_scale, ab_glyph::point(pos_x, pos_y));
        let Some(outlined) = self.faces[actual_face_idx].font.outline_glyph(glyph) else {
            let empty = CachedGlyph {
                uv: [0.0; 4],
                offset: [0.0, 0.0],
                size: [0.0, 0.0],
                advance,
            };
            self.glyphs.insert(key, empty);
            return Some(empty);
        };

        let bb = outlined.px_bounds();
        let gw = (bb.width().ceil() as i32).max(1) as usize;
        let gh = (bb.height().ceil() as i32).max(1) as usize;

        let pad_l: usize = if spec.flags.outline { 1 } else { 0 } + spec.blur_px.clamp(0, 3) as usize;
        let pad_t: usize = pad_l;
        let pad_r: usize = pad_l
            + if spec.flags.dropshadow { 1 } else { 0 }
            + if weight_bold { 1 } else { 0 };
        let pad_b: usize = pad_l + if spec.flags.dropshadow { 1 } else { 0 };

        let bw = gw + pad_l + pad_r;
        let bh = gh + pad_t + pad_b;
        let mut cov = vec![0.0f32; bw * bh];

        outlined.draw(|x, y, v| {
            let dx = x as usize + pad_l;
            let dy = y as usize + pad_t;
            if dx < bw && dy < bh {
                // Always smoothly antialias TrueType outline fonts (matching Linux/Windows ClearType
                // & FreeType in live TF2; unhinted binary thresholding at 12-13px distorts strokes).
                let c = if !spec.flags.bitmap {
                    v.clamp(0.0, 1.0)
                } else if v >= 0.45 {
                    1.0
                } else {
                    0.0
                };
                cov[dy * bw + dx] = cov[dy * bw + dx].max(c);
            }
        });

        // Subtle 1px horizontal dilation when a bold weight is requested on a regular-only face
        if weight_bold {
            let orig = cov.clone();
            for y in 0..bh {
                for x in 1..bw {
                    let v = orig[y * bw + (x - 1)] * 0.72;
                    cov[y * bw + x] = cov[y * bw + x].max(v);
                }
            }
        }

        // Optional simple box blur for `blur > 0`
        if spec.blur_px > 0 {
            let r = spec.blur_px.clamp(1, 3) as isize;
            let mut tmp = vec![0.0f32; bw * bh];
            for y in 0..bh {
                for x in 0..bw {
                    let mut sum = 0.0f32;
                    let mut cnt = 0.0f32;
                    for dx in -r..=r {
                        let nx = x as isize + dx;
                        if nx >= 0 && (nx as usize) < bw {
                            sum += cov[y * bw + nx as usize];
                            cnt += 1.0;
                        }
                    }
                    tmp[y * bw + x] = sum / cnt.max(1.0);
                }
            }
            for y in 0..bh {
                for x in 0..bw {
                    let mut sum = 0.0f32;
                    let mut cnt = 0.0f32;
                    for dy in -r..=r {
                        let ny = y as isize + dy;
                        if ny >= 0 && (ny as usize) < bh {
                            sum += tmp[ny as usize * bw + x];
                            cnt += 1.0;
                        }
                    }
                    cov[y * bw + x] = sum / cnt.max(1.0);
                }
            }
        }

        // Bake premultiplied RGBA8 glyph (white body + black outline/dropshadow halo in ONE quad!)
        let mut rgba = vec![0u8; bw * bh * 4];
        for y in 0..bh {
            for x in 0..bw {
                let g = cov[y * bw + x];
                let mut halo = 0.0f32;
                if spec.flags.outline {
                    for dy in -1isize..=1 {
                        for dx in -1isize..=1 {
                            if dx == 0 && dy == 0 {
                                continue;
                            }
                            let nx = x as isize + dx;
                            let ny = y as isize + dy;
                            if nx >= 0 && ny >= 0 && (nx as usize) < bw && (ny as usize) < bh {
                                halo = halo.max(cov[ny as usize * bw + nx as usize]);
                            }
                        }
                    }
                }
                if spec.flags.dropshadow && x > 0 && y > 0 {
                    halo = halo.max(cov[(y - 1) * bw + (x - 1)] * 0.85);
                }
                // Premultiplied composite of white `(1,1,1,g)` over black `(0,0,0,halo)`:
                // `out_rgb = g`, `out_a = g + halo * (1 - g)`.
                let out_rgb = (g * 255.0).round().clamp(0.0, 255.0) as u8;
                let out_a = ((g + halo * (1.0 - g)) * 255.0).round().clamp(0.0, 255.0) as u8;
                let idx = (y * bw + x) * 4;
                rgba[idx] = out_rgb;
                rgba[idx + 1] = out_rgb;
                rgba[idx + 2] = out_rgb;
                rgba[idx + 3] = out_a;
            }
        }

        // Shelf-pack into `2048x2048` atlas with 1px gutter
        let bw_u = bw as u32;
        let bh_u = bh as u32;
        if self.shelf_x + bw_u + 1 >= ATLAS_W {
            self.shelf_x = 1;
            self.shelf_y += self.shelf_h + 1;
            self.shelf_h = 0;
        }
        if self.shelf_y + bh_u + 1 >= ATLAS_H {
            // Reset atlas cleanly if completely exhausted (e.g., many resolution changes)
            self.glyphs.clear();
            self.atlas_rgba.fill(0);
            self.shelf_x = 1;
            self.shelf_y = 1;
            self.shelf_h = 0;
            self.dirty_rects.clear();
            self.atlas_full_dirty = true;
        }

        let ax = self.shelf_x;
        let ay = self.shelf_y;
        self.shelf_x += bw_u + 1;
        self.shelf_h = self.shelf_h.max(bh_u);

        for row in 0..bh {
            let dst_off = (((ay + row as u32) * ATLAS_W + ax) * 4) as usize;
            let src_off = row * bw * 4;
            self.atlas_rgba[dst_off..dst_off + bw * 4]
                .copy_from_slice(&rgba[src_off..src_off + bw * 4]);
        }

        if !self.atlas_full_dirty {
            self.dirty_rects.push(DirtyAtlasRect {
                x: ax,
                y: ay,
                w: bw_u,
                h: bh_u,
                rgba,
            });
        }

        let inv_w = 1.0 / ATLAS_W as f32;
        let inv_h = 1.0 / ATLAS_H as f32;
        let cached = CachedGlyph {
            uv: [
                ax as f32 * inv_w,
                ay as f32 * inv_h,
                (ax + bw_u) as f32 * inv_w,
                (ay + bh_u) as f32 * inv_h,
            ],
            offset: [bb.min.x - pad_l as f32, bb.min.y - pad_t as f32],
            size: [bw as f32, bh as f32],
            advance,
        };
        self.glyphs.insert(key, cached);
        Some(cached)
    }

    #[inline]
    fn compute_px_scale(&self, face_idx: usize, tall_px: f32) -> PxScale {
        PxScale::from(tall_px * self.faces[face_idx].scale_for_tall_factor)
    }

    pub fn baseline_y(&self, spec: &ResolvedFontSpec) -> f32 {
        let tall = spec.tall_px.max(6) as f32;
        let Some(face_idx) = self.resolve_face_index(spec) else {
            return tall * 0.8;
        };
        tall * self.faces[face_idx].tall_to_ascent
    }

    pub fn kern(&self, spec: &ResolvedFontSpec, a: char, b: char) -> f32 {
        let Some(face_idx) = self.resolve_face_index(spec) else {
            return 0.0;
        };
        let want_bold = spec.weight >= 650;
        let fa = self.resolve_glyph_face(face_idx, want_bold, a);
        let fb = self.resolve_glyph_face(face_idx, want_bold, b);
        if fa != fb {
            return 0.0;
        }
        let scale_x = spec.tall_px.max(6) as f32 * self.faces[fa].tall_to_scale_x;
        let ga = self.faces[fa].font.glyph_id(a);
        let gb = self.faces[fa].font.glyph_id(b);
        self.faces[fa].font.kern_unscaled(ga, gb) * scale_x
    }

    /// Take pending GPU atlas upload (either full `2048x2048` image on first frame/reset, or
    /// incremental dirty subrects for newly rasterized glyphs).
    pub fn take_atlas_updates(&mut self) -> (Option<&[u8]>, Vec<DirtyAtlasRect>) {
        if self.atlas_full_dirty {
            self.atlas_full_dirty = false;
            self.dirty_rects.clear();
            (Some(&self.atlas_rgba), Vec::new())
        } else {
            let rects = std::mem::take(&mut self.dirty_rects);
            (None, rects)
        }
    }
}

#[inline]
fn pack_flags(f: FontFlags) -> u16 {
    (f.italic as u16)
        | ((f.underline as u16) << 1)
        | ((f.strikeout as u16) << 2)
        | ((f.antialias as u16) << 3)
        | ((f.dropshadow as u16) << 4)
        | ((f.outline as u16) << 5)
        | ((f.additive as u16) << 6)
}

/// Minimal, zero-dependency TrueType/OpenType `name` table parser extracting Family Name (id 1),
/// Full Font Name (id 4), PostScript Name (id 6), and Preferred Family (id 16).
fn extract_ttf_names(data: &[u8]) -> Vec<String> {
    let mut out = Vec::new();
    if data.len() < 12 {
        return out;
    }
    let num_tables = u16::from_be_bytes([data[4], data[5]]) as usize;
    if data.len() < 12 + num_tables * 16 {
        return out;
    }
    let mut name_ofs = 0usize;
    let mut name_len = 0usize;
    for i in 0..num_tables {
        let base = 12 + i * 16;
        if &data[base..base + 4] == b"name" {
            name_ofs = u32::from_be_bytes([
                data[base + 8],
                data[base + 9],
                data[base + 10],
                data[base + 11],
            ]) as usize;
            name_len = u32::from_be_bytes([
                data[base + 12],
                data[base + 13],
                data[base + 14],
                data[base + 15],
            ]) as usize;
            break;
        }
    }
    if name_ofs == 0 || name_ofs + 6 > data.len() || name_ofs + name_len > data.len() {
        return out;
    }
    let tbl = &data[name_ofs..name_ofs + name_len];
    let count = u16::from_be_bytes([tbl[2], tbl[3]]) as usize;
    let string_storage = u16::from_be_bytes([tbl[4], tbl[5]]) as usize;
    if 6 + count * 12 > tbl.len() || string_storage > tbl.len() {
        return out;
    }
    for i in 0..count {
        let rec = 6 + i * 12;
        let platform_id = u16::from_be_bytes([tbl[rec], tbl[rec + 1]]);
        let name_id = u16::from_be_bytes([tbl[rec + 6], tbl[rec + 7]]);
        if !matches!(name_id, 1 | 4 | 6 | 16) {
            continue;
        }
        let len = u16::from_be_bytes([tbl[rec + 8], tbl[rec + 9]]) as usize;
        let ofs = u16::from_be_bytes([tbl[rec + 10], tbl[rec + 11]]) as usize;
        let start = string_storage + ofs;
        if start + len > tbl.len() {
            continue;
        }
        let raw = &tbl[start..start + len];
        let s = if platform_id == 3 || platform_id == 0 {
            let mut u16s = Vec::with_capacity(len / 2);
            for ch in raw.chunks_exact(2) {
                u16s.push(u16::from_be_bytes([ch[0], ch[1]]));
            }
            String::from_utf16_lossy(&u16s)
        } else {
            String::from_utf8_lossy(raw).into_owned()
        };
        let trimmed = s.trim().to_owned();
        if !trimmed.is_empty() && !out.contains(&trimmed) {
            out.push(trimmed);
        }
    }
    out
}
