//! From-scratch TrueType font loader & dynamic shelf-packed RGBA8 glyph atlas for VGUI2.
//! - Loads all `CustomFontFiles` from `ClientScheme.res` (both stock TF2 `.ttf`s and arbitrary
//!   custom HUD `.ttf`/`.otf` fonts such as `grisaia.ttf`, `tf2crosshairs.ttf`, `blocks.ttf`)
//! - Inspects TrueType `name` tables directly to map VGUI face names (e.g. `"TF2 Build"`,
//!   `"TF2 Secondary"`, `"grisaiaedit"`, `"Verdana"`) to exact font faces, with automatic Linux
//!   system-font fallback (`/usr/share/fonts/...`) for classic Windows UI faces
//! - Rasterizes glyphs lazily into a single `2048x2048` premultiplied RGBA8 atlas where black
//!   `outline`, `dropshadow`, and `blur` halos are baked directly with the white glyph body so
//!   tinted outlined/shadowed text renders in ONE quad per glyph with exact alpha fidelity!

use crate::vgui2::fs::VguiFs;
use crate::vgui2::scheme::{FontFlags, ResolvedFontSpec, VguiScheme};
use ab_glyph::{Font, FontArc, PxScale, ScaleFont};
use std::collections::HashMap;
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

struct LoadedFace {
    font: FontArc,
    names: Vec<String>,
    is_bold: bool,
}

pub struct VguiFontManager {
    faces: Vec<LoadedFace>,
    /// Lowercased family/declared name -> `(regular_face_idx, Option<bold_face_idx>)`.
    name_map: HashMap<String, (usize, Option<usize>)>,
    fallback_regular: usize,
    fallback_bold: usize,
    fallback_mono: usize,
    glyphs: HashMap<GlyphKey, CachedGlyph>,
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
            name_map: HashMap::new(),
            fallback_regular: 0,
            fallback_bold: 0,
            fallback_mono: 0,
            glyphs: HashMap::with_capacity(512),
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
        let sys_reg = mgr.load_first_system_font(&[
            "/usr/share/fonts/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/liberation-fonts/LiberationSans-Regular.ttf",
            "/usr/share/fonts/noto/NotoSans-Regular.ttf",
            "/usr/share/fonts/TTF/DejaVuSans.ttf",
        ]);
        let sys_bold = mgr.load_first_system_font(&[
            "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/liberation-fonts/LiberationSans-Bold.ttf",
            "/usr/share/fonts/noto/NotoSans-Bold.ttf",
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

        let idx = self.faces.len();
        self.faces.push(LoadedFace {
            font,
            names: names.clone(),
            is_bold,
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

    /// Resolve a `ResolvedFontSpec` to a loaded face index + effective pixel scale.
    pub fn resolve_face_index(&self, spec: &ResolvedFontSpec) -> Option<usize> {
        if self.faces.is_empty() {
            return None;
        }
        let key = spec.face_name.trim().to_ascii_lowercase();
        let want_bold = spec.weight >= 650;
        if let Some(&(reg, bold_opt)) = self.name_map.get(&key) {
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
        // Scale so total ascent+descent matches VGUI2's `tall` pixel box accurately!
        let ratio = tall / line_h;
        (asc * ratio, tall)
    }

    /// Resolve the actual font face for a single character `ch` (falling back to bold/regular
    /// system Unicode fonts for Cyrillic/CJK/symbols when the primary HUD face lacks the glyph).
    #[inline]
    fn resolve_glyph_face(&self, primary_idx: usize, want_bold: bool, ch: char) -> usize {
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
        let Some(face_idx) = self.resolve_face_index(spec) else {
            return (text.chars().count() as f32 * tall * 0.55, tall);
        };
        let want_bold = spec.weight >= 650;
        let mut w = 0.0f32;
        let mut prev: Option<(usize, ab_glyph::GlyphId)> = None;
        for ch in text.chars() {
            if ch == '\n' || ch == '\r' || ch < ' ' {
                prev = None;
                continue;
            }
            let f_idx = self.resolve_glyph_face(face_idx, want_bold, ch);
            let px_scale = self.compute_px_scale(f_idx, tall);
            let sf = self.faces[f_idx].font.as_scaled(px_scale);
            let gid = self.faces[f_idx].font.glyph_id(ch);
            if let Some((pf, pg)) = prev {
                if pf == f_idx {
                    w += sf.kern(pg, gid);
                }
            }
            w += sf.h_advance(gid);
            prev = Some((f_idx, gid));
        }
        (w.ceil(), tall)
    }

    /// Look up or lazily rasterize a glyph into the RGBA8 atlas.
    pub fn get_or_rasterize(&mut self, spec: &ResolvedFontSpec, ch: char) -> Option<CachedGlyph> {
        let face_idx = self.resolve_face_index(spec)?;
        let tall_px = spec.tall_px.clamp(6, 256) as u16;
        let flags_bits = pack_flags(spec.flags);
        let want_bold = spec.weight >= 650;
        let actual_face_idx = self.resolve_glyph_face(face_idx, want_bold, ch);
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
        // Match GDI/FreeType VGUI2 `tall` (total ascent+descent box height):
        let f = &self.faces[face_idx].font;
        let sf1 = f.as_scaled(PxScale::from(100.0));
        let h100 = (sf1.ascent() - sf1.descent()).max(50.0);
        PxScale::from(tall_px * (100.0 / h100))
    }

    pub fn baseline_y(&self, spec: &ResolvedFontSpec) -> f32 {
        let tall = spec.tall_px.max(6) as f32;
        let Some(face_idx) = self.resolve_face_index(spec) else {
            return tall * 0.8;
        };
        let px_scale = self.compute_px_scale(face_idx, tall);
        let sf = self.faces[face_idx].font.as_scaled(px_scale);
        sf.ascent()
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
        let px_scale = self.compute_px_scale(fa, spec.tall_px.max(6) as f32);
        let sf = self.faces[fa].font.as_scaled(px_scale);
        let ga = self.faces[fa].font.glyph_id(a);
        let gb = self.faces[fa].font.glyph_id(b);
        sf.kern(ga, gb)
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
