//! Valve VGUI2 `IScheme` (`resource/clientscheme.res`):
//! - Named `Colors` table (`R G B A`, `R G B`, and alias references)
//! - `CustomFontFiles` (string and block forms) + TrueType `name` table inspection
//! - `Fonts` with exact `yres` selection, 480p proportional scaling, and VGUI2 font flags
//! - All 3 Valve border types: `Border` (line borders), `ImageBorder`, `ScalableImageBorder` (9-slice)
//! - `BaseSettings` key-value lookups

use crate::vgui2::fs::VguiFs;
use crate::vgui2::kv::{load_kv_file, parse_c_atoi, KvNode, KvValue};
use std::collections::HashMap;

/// Straight sRGB RGBA8 color matching Valve's `Color(r, g, b, a)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct VguiColor {
    pub r: u8,
    pub g: u8,
    pub b: u8,
    pub a: u8,
}

impl VguiColor {
    pub const WHITE: Self = Self { r: 255, g: 255, b: 255, a: 255 };
    pub const BLACK: Self = Self { r: 0, g: 0, b: 0, a: 255 };
    pub const TRANSPARENT: Self = Self { r: 0, g: 0, b: 0, a: 0 };

    #[inline]
    pub const fn rgba(r: u8, g: u8, b: u8, a: u8) -> Self {
        Self { r, g, b, a }
    }

    #[inline]
    pub fn with_alpha(self, a: u8) -> Self {
        Self { a, ..self }
    }

    #[inline]
    pub fn scale_alpha(self, alpha_0_255: u8) -> Self {
        let a = ((self.a as u16 * alpha_0_255 as u16 + 127) / 255) as u8;
        Self { a, ..self }
    }

    #[inline]
    pub fn to_rgba_u8(self) -> [u8; 4] {
        [self.r, self.g, self.b, self.a]
    }
}

/// VGUI2 font rendering flags (`ISurface::EFontFlags`, `Scheme.cpp:834-877`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct FontFlags {
    pub italic: bool,
    pub underline: bool,
    pub strikeout: bool,
    pub symbol: bool,
    pub antialias: bool,
    pub dropshadow: bool,
    pub outline: bool,
    pub custom: bool,
    pub bitmap: bool,
    pub additive: bool,
}

/// One resolution-tiered font descriptor inside `Scheme -> Fonts -> <FontName> -> "1"/"2"/...`.
#[derive(Debug, Clone)]
pub struct SchemeFontTier {
    pub face_name: std::sync::Arc<str>,
    pub tall: i32,
    pub weight: i32,
    pub blur: i32,
    pub scanlines: i32,
    pub scalex: f32,
    pub scaley: f32,
    pub yres_min: i32,
    pub yres_max: i32,
    pub flags: FontFlags,
}

/// Resolved concrete font parameters for a given viewport height (`screen_tall`).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ResolvedFontSpec {
    pub face_name: std::sync::Arc<str>,
    pub tall_px: i32,
    pub weight: i32,
    pub blur_px: i32,
    pub flags: FontFlags,
}

/// Custom TTF/OTF file declared under `Scheme -> CustomFontFiles`.
#[derive(Debug, Clone)]
pub struct CustomFontEntry {
    pub vpath: String,
    pub declared_name: Option<String>,
}

/// One colored pixel line on one side of a classic VGUI2 `Border`.
#[derive(Debug, Clone, Copy)]
pub struct BorderLine {
    pub color: VguiColor,
    pub start_offset: i32,
    pub end_offset: i32,
}

/// All 3 Valve VGUI2 border types (`Border.cpp`, `ImageBorder.cpp`, `ScalableImageBorder.cpp`).
#[derive(Debug, Clone)]
pub enum SchemeBorder {
    /// Classic line-based `Border` (`Left`/`Top`/`Right`/`Bottom` 1px lines + `inset`).
    Lines {
        inset: [i32; 4], // left, top, right, bottom
        background_type: i32,
        left: Vec<BorderLine>,
        top: Vec<BorderLine>,
        right: Vec<BorderLine>,
        bottom: Vec<BorderLine>,
    },
    /// `bordertype "image"` (`ImageBorder.cpp`): stretched or tiled VGUI material.
    Image {
        inset: [i32; 4],
        background_type: i32,
        image: String,
        tiled: bool,
        paint_first: bool,
    },
    /// `bordertype "scalable_image"` (`ScalableImageBorder.cpp`): 9-slice VGUI material.
    ScalableImage {
        inset: [i32; 4],
        background_type: i32,
        image: String,
        color: VguiColor,
        src_corner_width: i32,
        src_corner_height: i32,
        draw_corner_width: i32,
        draw_corner_height: i32,
        paint_first: bool,
    },
}

impl SchemeBorder {
    pub fn paint_first(&self) -> bool {
        match self {
            SchemeBorder::Lines { .. } => false,
            SchemeBorder::Image { paint_first, .. } => *paint_first,
            SchemeBorder::ScalableImage { paint_first, .. } => *paint_first,
        }
    }

    pub fn inset(&self) -> [i32; 4] {
        match self {
            SchemeBorder::Lines { inset, .. }
            | SchemeBorder::Image { inset, .. }
            | SchemeBorder::ScalableImage { inset, .. } => *inset,
        }
    }
}

/// Loaded VGUI2 `IScheme` (`ClientScheme.res` merged with fallback `SourceScheme.res`).
#[derive(Debug, Default, Clone)]
pub struct VguiScheme {
    pub colors: HashMap<String, VguiColor>,
    pub base_settings: HashMap<String, String>,
    pub fonts: HashMap<String, Vec<SchemeFontTier>>,
    pub custom_font_files: Vec<CustomFontEntry>,
    pub borders: HashMap<String, SchemeBorder>,
}

impl VguiScheme {
    /// Load `resource/clientscheme.res` (merging `resource/sourcescheme.res` as fallback).
    pub fn load(fs: &VguiFs) -> Self {
        let mut root = load_kv_file(fs, "resource/clientscheme.res")
            .unwrap_or_else(|| KvNode::new_section("Scheme"));

        // Merge stock vanilla ClientScheme.res as ultimate fallback ONLY if the custom HUD's
        // clientscheme didn't include stock colors/fonts (some lightweight custom HUDs omit
        // stock entries and rely on SourceScheme/ClientScheme fallback).
        if let Some(src_scheme) = load_kv_file(fs, "resource/sourcescheme.res") {
            root.merge_from_base(&src_scheme);
        }

        Self::from_kv(&root)
    }

    pub fn from_kv(root: &KvNode) -> Self {
        let mut scheme = Self::default();

        // 1. Colors (two-pass so color aliases referencing earlier/later named colors resolve!)
        let mut raw_colors: Vec<(String, String)> = Vec::new();
        if let Some(colors_kv) = root.find("Colors") {
            for c in colors_kv.children() {
                if let Some(s) = c.as_str() {
                    let key = c.key.to_ascii_lowercase();
                    if let Some(rgba) = parse_numeric_color(s) {
                        scheme.colors.insert(key, rgba);
                    } else {
                        raw_colors.push((key, s.trim().to_owned()));
                    }
                }
            }
        }
        // Standard built-in fallback colors
        scheme.colors.entry("blank".into()).or_insert(VguiColor::TRANSPARENT);
        scheme.colors.entry("white".into()).or_insert(VguiColor::rgba(235, 235, 235, 255));
        scheme.colors.entry("black".into()).or_insert(VguiColor::BLACK);
        for (k, alias) in raw_colors {
            if let Some(&col) = scheme.colors.get(&alias.to_ascii_lowercase()) {
                scheme.colors.insert(k, col);
            }
        }

        // 2. BaseSettings
        if let Some(bs_kv) = root.find("BaseSettings") {
            for c in bs_kv.children() {
                if let Some(s) = c.as_str() {
                    scheme
                        .base_settings
                        .insert(c.key.to_ascii_lowercase(), s.to_owned());
                }
            }
        }

        // 3. CustomFontFiles
        if let Some(cff_kv) = root.find("CustomFontFiles") {
            for c in cff_kv.children() {
                match &c.value {
                    KvValue::String(path) if !path.is_empty() => {
                        scheme.custom_font_files.push(CustomFontEntry {
                            vpath: path.replace('\\', "/"),
                            declared_name: None,
                        });
                    }
                    KvValue::Section(_) => {
                        if let Some(font_path) = c.get_str("font") {
                            if !font_path.is_empty() {
                                scheme.custom_font_files.push(CustomFontEntry {
                                    vpath: font_path.replace('\\', "/"),
                                    declared_name: c.get_str("name").map(str::to_owned),
                                });
                            }
                        }
                    }
                    _ => {}
                }
            }
        }

        // 4. Fonts
        if let Some(fonts_kv) = root.find("Fonts") {
            for font_node in fonts_kv.children() {
                let mut tiers = Vec::new();
                for tier_kv in font_node.children() {
                    if !tier_kv.is_section() {
                        continue;
                    }
                    let face_name: std::sync::Arc<str> =
                        std::sync::Arc::from(tier_kv.get_str("name").unwrap_or("Verdana"));
                    let tall = tier_kv.get_i32("tall", 14);
                    let weight = tier_kv.get_i32("weight", 400);
                    let blur = tier_kv.get_i32("blur", 0);
                    let scanlines = tier_kv.get_i32("scanlines", 0);
                    let scalex = tier_kv.get_f32("scalex", 1.0);
                    let scaley = tier_kv.get_f32("scaley", 1.0);
                    let (yres_min, yres_max) = parse_yres(tier_kv.get_str("yres").unwrap_or(""));
                    let flags = FontFlags {
                        italic: tier_kv.get_bool("italic", false),
                        underline: tier_kv.get_bool("underline", false),
                        strikeout: tier_kv.get_bool("strikeout", false),
                        symbol: tier_kv.get_bool("symbol", false),
                        antialias: tier_kv.get_bool("antialias", false),
                        dropshadow: tier_kv.get_bool("dropshadow", false),
                        outline: tier_kv.get_bool("outline", false),
                        custom: tier_kv.get_bool("custom", false),
                        bitmap: tier_kv.get_bool("bitmap", false),
                        additive: tier_kv.get_bool("additive", false),
                    };
                    tiers.push(SchemeFontTier {
                        face_name,
                        tall,
                        weight,
                        blur,
                        scanlines,
                        scalex,
                        scaley,
                        yres_min,
                        yres_max,
                        flags,
                    });
                }
                if !tiers.is_empty() {
                    scheme
                        .fonts
                        .insert(font_node.key.to_ascii_lowercase(), tiers);
                }
            }
        }

        // 5. Borders (two-pass: concrete borders first, then string aliases!)
        if let Some(borders_kv) = root.find("Borders") {
            let mut aliases: Vec<(String, String)> = Vec::new();
            for b_node in borders_kv.children() {
                match &b_node.value {
                    KvValue::String(target) => {
                        aliases.push((b_node.key.to_ascii_lowercase(), target.to_ascii_lowercase()));
                    }
                    KvValue::Section(_) => {
                        let border = parse_border(b_node, &scheme);
                        scheme
                            .borders
                            .insert(b_node.key.to_ascii_lowercase(), border);
                    }
                }
            }
            for (name, target) in aliases {
                if let Some(b) = scheme.borders.get(&target).cloned() {
                    scheme.borders.insert(name, b);
                }
            }
        }

        scheme
    }

    /// Exact Valve `CScheme::GetColor`: supports either literal `"R G B [A]"` OR scheme color name
    /// (case-insensitive), also checking `BaseSettings` indirection!
    pub fn get_color(&self, name_or_rgba: &str, default: VguiColor) -> VguiColor {
        let s = name_or_rgba.trim();
        if s.is_empty() {
            return default;
        }
        if let Some(c) = parse_numeric_color(s) {
            return c;
        }
        let key = s.to_ascii_lowercase();
        if let Some(&c) = self.colors.get(&key) {
            return c;
        }
        if let Some(bs_val) = self.base_settings.get(&key) {
            if let Some(c) = parse_numeric_color(bs_val) {
                return c;
            }
            if let Some(&c) = self.colors.get(&bs_val.to_ascii_lowercase()) {
                return c;
            }
        }
        default
    }

    pub fn get_border(&self, name: &str) -> Option<&SchemeBorder> {
        let k = name.trim().to_ascii_lowercase();
        if k.is_empty() || k == "noborder" {
            return None;
        }
        self.borders.get(&k)
    }

    /// Exact Valve `CSchemeManager::GetProportionalScaledValue_` (`Scheme.cpp:1126`):
    /// `(normalized_value as f64 * screen_tall as f64 / 480.0) as i32`.
    #[inline]
    pub fn proportional_scale(screen_tall: i32, normalized: i32) -> i32 {
        let scale = screen_tall.max(1) as f64 / 480.0;
        (normalized as f64 * scale) as i32
    }

    #[inline]
    pub fn proportional_normalize(screen_tall: i32, scaled: i32) -> i32 {
        let scale = screen_tall.max(1) as f32 / 480.0;
        (scaled as f32 / scale) as i32
    }

    /// Resolve a scheme font name (e.g. `"HudFontMediumBold"`, `"HudClassHealth"`, `"Default"`)
    /// into concrete pixel size and rendering flags for `screen_tall` (exact `Scheme.cpp:820-905`).
    pub fn resolve_font(
        &self,
        font_name: &str,
        screen_tall: i32,
        proportional: bool,
    ) -> ResolvedFontSpec {
        let trimmed = font_name.trim();
        let mut stack_buf = [0u8; 64];
        let heap_key;
        let key: &str = if trimmed.len() <= stack_buf.len() && trimmed.is_ascii() {
            for (dst, &b) in stack_buf[..trimmed.len()].iter_mut().zip(trimmed.as_bytes()) {
                *dst = b.to_ascii_lowercase();
            }
            unsafe { std::str::from_utf8_unchecked(&stack_buf[..trimmed.len()]) }
        } else {
            heap_key = trimmed.to_ascii_lowercase();
            heap_key.as_str()
        };
        if let Some(tiers) = self.fonts.get(key) {
            let mut chosen: Option<&SchemeFontTier> = None;
            for tier in tiers {
                if tier.yres_min > 0 {
                    let y_max = if tier.yres_max > 0 {
                        tier.yres_max
                    } else {
                        tier.yres_min
                    };
                    if screen_tall < tier.yres_min || screen_tall > y_max {
                        continue;
                    }
                }
                chosen = Some(tier);
                break;
            }
            // If `screen_tall` falls outside every explicit `yres` band (e.g. 1440p on a font
            // whose highest tier ends at `1199`), pick the nearest tier in `tiers` instead of
            // discarding the entire font face/weight/flags!
            let tier = chosen.or_else(|| {
                tiers.iter().min_by_key(|t| {
                    let lo = t.yres_min;
                    let hi = if t.yres_max > 0 { t.yres_max } else { t.yres_min };
                    if screen_tall < lo {
                        lo - screen_tall
                    } else if screen_tall > hi {
                        screen_tall - hi
                    } else {
                        0
                    }
                })
            });
            if let Some(tier) = tier {
                let mut tall = tier.tall;
                let mut blur = tier.blur;
                // Grow proportionally when NO `yres` filter was specified (`Scheme.cpp:881`), OR
                // when `screen_tall` exceeds the highest explicit `yres` band!
                let fell_above_yres = chosen.is_none() && tier.yres_max > 0 && screen_tall > tier.yres_max;
                if tier.yres_min == 0 && tier.yres_max == 0 && proportional {
                    tall = Self::proportional_scale(screen_tall, tall);
                    blur = Self::proportional_scale(screen_tall, blur);
                } else if fell_above_yres {
                    let ratio = screen_tall as f64 / tier.yres_max.max(1) as f64;
                    tall = (tall as f64 * ratio).round() as i32;
                    blur = (blur as f64 * ratio).round() as i32;
                }
                let tall_px = tall.clamp(6, 256);
                return ResolvedFontSpec {
                    face_name: tier.face_name.clone(),
                    tall_px,
                    weight: tier.weight,
                    blur_px: blur.clamp(0, 8),
                    flags: tier.flags,
                };
            }
        }
        // Valve `Label::ApplySchemeSettings`: unknown font names (e.g. `TFFontLarge` in
        // `targetid.res` minmode) fall back to scheme `"Default"` before a synthetic default.
        if !font_name.eq_ignore_ascii_case("Default") && self.fonts.contains_key("default") {
            return self.resolve_font("Default", screen_tall, proportional);
        }
        // Fallback: synthetic default proportional font
        ResolvedFontSpec {
            face_name: std::sync::Arc::from("TF2 Secondary"),
            tall_px: Self::proportional_scale(screen_tall, 14).clamp(10, 64),
            weight: 500,
            blur_px: 0,
            flags: FontFlags {
                antialias: true,
                ..Default::default()
            },
        }
    }
}

pub fn parse_numeric_color(s: &str) -> Option<VguiColor> {
    let s = s.trim();
    let first = s.as_bytes().first().copied()?;
    if !(first.is_ascii_digit() || first == b'.') {
        return None;
    }
    let mut it = s.split_whitespace();
    let r = it.next()?.parse::<f32>().ok()?.clamp(0.0, 255.0) as u8;
    let g = it.next()?.parse::<f32>().ok()?.clamp(0.0, 255.0) as u8;
    let b = it.next()?.parse::<f32>().ok()?.clamp(0.0, 255.0) as u8;
    let a = it
        .next()
        .and_then(|v| v.parse::<f32>().ok())
        .map(|v| v.clamp(0.0, 255.0) as u8)
        .unwrap_or(255);
    Some(VguiColor::rgba(r, g, b, a))
}

fn parse_yres(s: &str) -> (i32, i32) {
    let mut it = s.split_whitespace();
    let a = it.next().and_then(parse_c_atoi).unwrap_or(0);
    let b = it.next().and_then(parse_c_atoi).unwrap_or(0);
    (a, b)
}

fn parse_inset(s: &str) -> [i32; 4] {
    let mut it = s.split_whitespace();
    [
        it.next().and_then(parse_c_atoi).unwrap_or(0),
        it.next().and_then(parse_c_atoi).unwrap_or(0),
        it.next().and_then(parse_c_atoi).unwrap_or(0),
        it.next().and_then(parse_c_atoi).unwrap_or(0),
    ]
}

fn parse_border(kv: &KvNode, scheme: &VguiScheme) -> SchemeBorder {
    let inset = parse_inset(kv.get_str("inset").unwrap_or("0 0 0 0"));
    let background_type = kv.get_i32("backgroundtype", 0);
    let btype = kv.get_str("bordertype").unwrap_or("");

    if btype.eq_ignore_ascii_case("scalable_image") {
        let color = kv
            .get_str("color")
            .map(|c| scheme.get_color(c, VguiColor::WHITE))
            .unwrap_or(VguiColor::WHITE);
        return SchemeBorder::ScalableImage {
            inset,
            background_type,
            image: kv.get_str("image").unwrap_or("").to_owned(),
            color,
            src_corner_width: kv.get_i32("src_corner_width", 0),
            src_corner_height: kv.get_i32("src_corner_height", 0),
            draw_corner_width: kv.get_i32("draw_corner_width", 0),
            draw_corner_height: kv.get_i32("draw_corner_height", 0),
            paint_first: kv.get_bool("paintfirst", true),
        };
    }

    if btype.eq_ignore_ascii_case("image") {
        return SchemeBorder::Image {
            inset,
            background_type,
            image: kv.get_str("image").unwrap_or("").to_owned(),
            tiled: kv.get_bool("tiled", false),
            paint_first: kv.get_bool("paintfirst", true),
        };
    }

    let parse_side = |side_name: &str| -> Vec<BorderLine> {
        let Some(side_kv) = kv.find(side_name) else {
            return Vec::new();
        };
        let mut lines = Vec::new();
        for line_kv in side_kv.children() {
            if !line_kv.is_section() {
                continue;
            }
            let color = line_kv
                .get_str("color")
                .map(|c| scheme.get_color(c, VguiColor::TRANSPARENT))
                .unwrap_or(VguiColor::TRANSPARENT);
            let mut ofs_it = line_kv.get_str("offset").unwrap_or("0 0").split_whitespace();
            let start_offset = ofs_it.next().and_then(parse_c_atoi).unwrap_or(0);
            let end_offset = ofs_it.next().and_then(parse_c_atoi).unwrap_or(0);
            lines.push(BorderLine {
                color,
                start_offset,
                end_offset,
            });
        }
        lines
    };

    SchemeBorder::Lines {
        inset,
        background_type,
        left: parse_side("Left"),
        top: parse_side("Top"),
        right: parse_side("Right"),
        bottom: parse_side("Bottom"),
    }
}
