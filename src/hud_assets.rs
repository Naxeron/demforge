//! Live vanilla TF2 HUD asset loader for `egui`:
//! - Authentic TF2 TrueType fonts (`tf/resource/tf2build.ttf`, `tf2secondary.ttf`)
//! - Authentic TF2 killfeed weapon icon atlases (`materials/hud/d_images*.vtf`, `dneg_images*.vtf`)
//!   indexed by Valve's `scripts/mod_textures.txt`
//! - Authentic TF2 Sniper scope overlay (`materials/hud/scope_sniper_ul.vtf`)

use crate::vpk::AssetStore;
use crate::vtf::decode_vtf_to_rgba8;
use egui::{ColorImage, Context, FontData, FontDefinitions, FontFamily, Pos2, Rect, TextureHandle, TextureOptions, Vec2};
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

#[derive(Debug, Clone, Copy)]
struct KillIconRect {
    atlas_idx: u8, // 0 = d_images, 1 = d_images_v2, 2 = d_images_v3
    x: f32,
    y: f32,
    w: f32,
    h: f32,
}

#[derive(Default)]
pub struct Tf2HudAssets {
    pub has_tf2_font: bool,
    pub has_tf2_build_font: bool,
    pub has_tf2_secondary_font: bool,
    d_atlases: [Option<(TextureHandle, [f32; 2])>; 3],
    dneg_atlases: [Option<(TextureHandle, [f32; 2])>; 3],
    icons: HashMap<String, KillIconRect>,
    pub scope_ul: Option<TextureHandle>,
}

/// CPU-side preloaded HUD assets (TTF font bytes, parsed `mod_textures.txt`, and decoded RGBA8
/// killfeed/scope textures) that can be loaded on a background thread at `t = 0` before the
/// `egui::Context` or Vulkan renderer even exist.
pub struct PreloadedHudAssets {
    tf2_ttf: Option<Vec<u8>>,
    tf2build_ttf: Option<Vec<u8>>,
    tf2secondary_ttf: Option<Vec<u8>>,
    parsed_icons: HashMap<String, KillIconRect>,
    decoded_d: [Option<(u32, u32, Vec<u8>)>; 3],
    decoded_dneg: [Option<(u32, u32, Vec<u8>)>; 3],
    decoded_scope: Option<(u32, u32, Vec<u8>)>,
}

impl PreloadedHudAssets {
    /// Load and decode all TF2 HUD assets off the main thread (strictly off critical cores).
    pub fn load_bg(tf_dir: &Path) -> Self {
        let _hud_guard = crate::sched::restrict_worker_live();
        let t0 = std::time::Instant::now();

        let tf2_ttf = std::fs::read(tf_dir.join("resource/tf2.ttf")).ok();
        let tf2build_ttf = std::fs::read(tf_dir.join("resource/tf2build.ttf")).ok();
        let tf2secondary_ttf = std::fs::read(tf_dir.join("resource/tf2secondary.ttf")).ok();

        let assets = AssetStore::open_tf2(tf_dir, None);

        const D_PATHS: [&str; 3] = [
            "materials/hud/d_images.vtf",
            "materials/hud/d_images_v2.vtf",
            "materials/hud/d_images_v3.vtf",
        ];
        const DNEG_PATHS: [&str; 3] = [
            "materials/hud/dneg_images.vtf",
            "materials/hud/dneg_images_v2.vtf",
            "materials/hud/dneg_images_v3.vtf",
        ];

        // Use a small 3-worker pool off the 2 critical cores to decode all 7 HUD VTFs + icons
        // without contending with LZMA or DemoTimeline parsing.
        let next_task = std::sync::atomic::AtomicUsize::new(0);
        let results_d: std::sync::Mutex<[Option<(u32, u32, Vec<u8>)>; 3]> =
            std::sync::Mutex::new([None, None, None]);
        let results_dneg: std::sync::Mutex<[Option<(u32, u32, Vec<u8>)>; 3]> =
            std::sync::Mutex::new([None, None, None]);
        let result_scope: std::sync::Mutex<Option<(u32, u32, Vec<u8>)>> =
            std::sync::Mutex::new(None);
        let result_icons: std::sync::Mutex<Option<HashMap<String, KillIconRect>>> =
            std::sync::Mutex::new(None);

        let n_workers = crate::sched::worker_threads_with_reserve(2).clamp(1, 3);
        std::thread::scope(|s| {
            let assets_ref = &assets;
            let next_ref = &next_task;
            let rd_ref = &results_d;
            let rdneg_ref = &results_dneg;
            let rscope_ref = &result_scope;
            let ricons_ref = &result_icons;

            let run_worker = move || {
                let _w_guard = crate::sched::restrict_worker_live();
                loop {
                    let task = next_ref.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    match task {
                        0..=2 => {
                            let img = assets_ref
                                .read_file(D_PATHS[task])
                                .and_then(|b| decode_vtf_to_rgba8(&b));
                            rd_ref.lock().unwrap()[task] = img;
                        }
                        3..=5 => {
                            let i = task - 3;
                            let img = assets_ref
                                .read_file(DNEG_PATHS[i])
                                .and_then(|b| decode_vtf_to_rgba8(&b));
                            rdneg_ref.lock().unwrap()[i] = img;
                        }
                        6 => {
                            let img = assets_ref
                                .read_file("materials/hud/scope_sniper_ul.vtf")
                                .and_then(|b| decode_vtf_to_rgba8(&b))
                                .map(|(w, h, mut rgba)| {
                                    for px in rgba.chunks_exact_mut(4) {
                                        // Valve `HUD/scope_sniper_ul.vmt` uses `scope_sniper_ul.vtf` as a
                                        // `$refracttinttexture` multiplicative tint: pure white (255,255,255)
                                        // is the clear lens center, pure black is the crosshair & outer mask,
                                        // and warm amber/gold fringes the glass aperture edge.
                                        let r = px[0] as f32 / 255.0;
                                        let g = px[1] as f32 / 255.0;
                                        let b = px[2] as f32 / 255.0;
                                        let max_c = r.max(g).max(b);
                                        let min_c = r.min(g).min(b);
                                        let lum = 0.299 * r + 0.587 * g + 0.114 * b;
                                        let chroma = max_c - min_c;
                                        if min_c >= 0.99 {
                                            px[0] = 0;
                                            px[1] = 0;
                                            px[2] = 0;
                                            px[3] = 0;
                                        } else if max_c <= 0.02 {
                                            px[0] = 0;
                                            px[1] = 0;
                                            px[2] = 0;
                                            px[3] = 255;
                                        } else {
                                            // Approximate multiplicative tint over arbitrary scene luminance
                                            // via alpha blend: keep dark vignette/crosshairs crisp black while
                                            // preserving the iconic warm amber rim around the scope edge.
                                            let a = (1.0 - lum).max(chroma * 0.55).clamp(0.0, 1.0);
                                            let inv_a = if a > 1e-4 { 1.0 / a } else { 0.0 };
                                            let sr = ((r - (1.0 - a)) * inv_a).clamp(0.0, 1.0) * 0.48;
                                            let sg = ((g - (1.0 - a)) * inv_a).clamp(0.0, 1.0) * 0.48;
                                            let sb = ((b - (1.0 - a)) * inv_a).clamp(0.0, 1.0) * 0.48;
                                            px[0] = (sr * 255.0).round() as u8;
                                            px[1] = (sg * 255.0).round() as u8;
                                            px[2] = (sb * 255.0).round() as u8;
                                            px[3] = (a * 255.0).round() as u8;
                                        }
                                    }
                                    (w, h, rgba)
                                });
                            *rscope_ref.lock().unwrap() = img;
                        }
                        7 => {
                            let icons = assets_ref
                                .read_file("scripts/mod_textures.txt")
                                .map(|b| parse_mod_textures(&String::from_utf8_lossy(&b)))
                                .unwrap_or_default();
                            *ricons_ref.lock().unwrap() = Some(icons);
                        }
                        _ => break,
                    }
                }
            };

            let mut handles = Vec::with_capacity(n_workers.saturating_sub(1));
            for _ in 1..n_workers {
                handles.push(s.spawn(run_worker));
            }
            run_worker();
            for h in handles {
                let _ = h.join();
            }
        });

        let decoded_d = results_d.into_inner().unwrap();
        let decoded_dneg = results_dneg.into_inner().unwrap();
        let decoded_scope = result_scope.into_inner().unwrap();
        let parsed_icons = result_icons.into_inner().unwrap().unwrap_or_default();

        crate::prof::mark("hud.preload_bg", t0);
        Self {
            tf2_ttf,
            tf2build_ttf,
            tf2secondary_ttf,
            parsed_icons,
            decoded_d,
            decoded_dneg,
            decoded_scope,
        }
    }
}

impl Tf2HudAssets {
    /// Register preloaded HUD fonts & decoded textures into `egui::Context` (~0.5 ms on main thread).
    pub fn from_preloaded(ctx: &Context, mut pre: PreloadedHudAssets) -> Self {
        let mut out = Self::default();

        // 1. Register vanilla TF2 TrueType fonts into dedicated named egui font families
        //    (preserving default Proportional/Monospace for the NLE studio workspace!)
        let mut fonts = FontDefinitions::default();
        let prop_fallback: Vec<String> = fonts
            .families
            .get(&FontFamily::Proportional)
            .cloned()
            .unwrap_or_default();

        if let Some(bytes) = pre.tf2_ttf.take() {
            fonts
                .font_data
                .insert("tf2".to_owned(), Arc::new(FontData::from_owned(bytes)));
            let mut fam = vec!["tf2".to_owned()];
            fam.extend(prop_fallback.iter().cloned());
            fonts
                .families
                .insert(FontFamily::Name("tf2".into()), fam);
            out.has_tf2_font = true;
        }
        if let Some(bytes) = pre.tf2build_ttf.take() {
            fonts
                .font_data
                .insert("tf2build".to_owned(), Arc::new(FontData::from_owned(bytes)));
            let mut fam = vec!["tf2build".to_owned()];
            fam.extend(prop_fallback.iter().cloned());
            fonts
                .families
                .insert(FontFamily::Name("tf2build".into()), fam);
            out.has_tf2_build_font = true;
        }
        if let Some(bytes) = pre.tf2secondary_ttf.take() {
            fonts.font_data.insert(
                "tf2secondary".to_owned(),
                Arc::new(FontData::from_owned(bytes)),
            );
            let mut fam = vec!["tf2secondary".to_owned()];
            fam.extend(prop_fallback.iter().cloned());
            fonts
                .families
                .insert(FontFamily::Name("tf2secondary".into()), fam);
            out.has_tf2_secondary_font = true;
        }
        if out.has_tf2_font || out.has_tf2_build_font || out.has_tf2_secondary_font {
            ctx.set_fonts(fonts);
        }

        out.icons = pre.parsed_icons;
        for i in 0..3 {
            if let Some((w, h, rgba)) = pre.decoded_d[i].take() {
                let img = ColorImage::from_rgba_unmultiplied([w as usize, h as usize], &rgba);
                let handle =
                    ctx.load_texture(format!("tf2_d_images_{i}"), img, TextureOptions::LINEAR);
                out.d_atlases[i] = Some((handle, [w as f32, h as f32]));
            }
            if let Some((w, h, rgba)) = pre.decoded_dneg[i].take() {
                let img = ColorImage::from_rgba_unmultiplied([w as usize, h as usize], &rgba);
                let handle = ctx.load_texture(
                    format!("tf2_dneg_images_{i}"),
                    img,
                    TextureOptions::LINEAR,
                );
                out.dneg_atlases[i] = Some((handle, [w as f32, h as f32]));
            }
        }
        if let Some((w, h, rgba)) = pre.decoded_scope.take() {
            let img = ColorImage::from_rgba_unmultiplied([w as usize, h as usize], &rgba);
            out.scope_ul = Some(ctx.load_texture(
                "tf2_scope_sniper_ul",
                img,
                TextureOptions::LINEAR,
            ));
        }

        out
    }

    /// Load TF2 fonts, killfeed icon atlases, and sniper scope live from the local TF2 `tf/` install.
    pub fn load(ctx: &Context, tf_dir: &Path) -> Self {
        Self::from_preloaded(ctx, PreloadedHudAssets::load_bg(tf_dir))
    }

    /// Look up a TF2 killfeed weapon icon `(TextureId, uv_rect, display_size)` for `weapon` at `icon_h` px.
    /// When `pov_highlight` is true (cream POV background), uses dark `dneg_images*`; otherwise light `d_images*`.
    pub fn lookup_kill_icon(
        &self,
        weapon: &str,
        pov_highlight: bool,
        icon_h: f32,
    ) -> Option<(egui::TextureId, Rect, Vec2)> {
        let key = weapon.trim().to_ascii_lowercase();
        let entry = self
            .icons
            .get(&key)
            .or_else(|| {
                key.strip_prefix("tf_weapon_")
                    .and_then(|s| self.icons.get(s))
            })
            .or_else(|| {
                key.strip_prefix("weapon_")
                    .and_then(|s| self.icons.get(s))
            })
            .or_else(|| {
                if key == "world" || key == "worldspawn" || key == "trigger_hurt" {
                    self.icons.get("skull_tf")
                } else {
                    None
                }
            })?;

        let atlases = if pov_highlight {
            &self.dneg_atlases
        } else {
            &self.d_atlases
        };
        let (handle, [aw, ah]) = atlases.get(entry.atlas_idx as usize)?.as_ref()?;
        if *aw <= 1.0 || *ah <= 1.0 || entry.h <= 1.0 || entry.w <= 1.0 {
            return None;
        }
        let uv = Rect::from_min_max(
            Pos2::new(entry.x / *aw, entry.y / *ah),
            Pos2::new((entry.x + entry.w) / *aw, (entry.y + entry.h) / *ah),
        );
        let disp_w = (entry.w / entry.h) * icon_h;
        Some((handle.id(), uv, Vec2::new(disp_w, icon_h)))
    }
}

/// Parse Valve's `scripts/mod_textures.txt` into weapon log name -> `(atlas_idx, x, y, w, h)`.
fn parse_mod_textures(text: &str) -> HashMap<String, KillIconRect> {
    let mut map = HashMap::with_capacity(512);
    let mut in_tex_data = false;
    let mut depth: i32 = 0;
    let mut pending_name: Option<String> = None;
    let mut cur_name: Option<String> = None;
    let mut cur_atlas: Option<u8> = None;
    let mut cur_x: Option<f32> = None;
    let mut cur_y: Option<f32> = None;
    let mut cur_w: Option<f32> = None;
    let mut cur_h: Option<f32> = None;

    for raw_line in text.lines() {
        let line = match raw_line.find("//") {
            Some(i) => raw_line[..i].trim(),
            None => raw_line.trim(),
        };
        if line.is_empty() {
            continue;
        }
        if line == "{" {
            depth += 1;
            if let Some(name) = pending_name.take() {
                if depth == 2 && name.eq_ignore_ascii_case("TextureData") {
                    in_tex_data = true;
                } else if in_tex_data && depth == 3 {
                    cur_name = Some(name.to_ascii_lowercase());
                    cur_atlas = None;
                    cur_x = None;
                    cur_y = None;
                    cur_w = None;
                    cur_h = None;
                }
            }
            continue;
        }
        if line == "}" {
            if in_tex_data && depth == 3 {
                if let (Some(name), Some(atlas), Some(x), Some(y), Some(w), Some(h)) =
                    (cur_name.take(), cur_atlas, cur_x, cur_y, cur_w, cur_h)
                {
                    if w > 0.0 && h > 0.0 {
                        map.entry(name).or_insert(KillIconRect {
                            atlas_idx: atlas,
                            x,
                            y,
                            w,
                            h,
                        });
                    }
                }
            } else if in_tex_data && depth == 2 {
                in_tex_data = false;
            }
            depth = (depth - 1).max(0);
            continue;
        }

        let toks = split_vdf_tokens(line);
        if toks.len() == 1 {
            pending_name = Some(toks[0].clone());
        } else if toks.len() >= 2 && in_tex_data && depth == 3 {
            let k = toks[0].to_ascii_lowercase();
            let v = &toks[1];
            match k.as_str() {
                "dfile" => {
                    let vl = v.replace('\\', "/").to_ascii_lowercase();
                    if vl.ends_with("d_images_v3") {
                        cur_atlas = Some(2);
                    } else if vl.ends_with("d_images_v2") {
                        cur_atlas = Some(1);
                    } else if vl.ends_with("d_images") {
                        cur_atlas = Some(0);
                    }
                }
                "x" => cur_x = v.parse::<f32>().ok(),
                "y" => cur_y = v.parse::<f32>().ok(),
                "width" => cur_w = v.parse::<f32>().ok(),
                "height" => cur_h = v.parse::<f32>().ok(),
                _ => {}
            }
        }
    }
    map
}

fn split_vdf_tokens(line: &str) -> Vec<String> {
    let mut out = Vec::with_capacity(2);
    let mut chars = line.chars().peekable();
    while let Some(&c) = chars.peek() {
        if c.is_whitespace() {
            chars.next();
            continue;
        }
        if c == '"' {
            chars.next();
            let mut s = String::new();
            while let Some(ch) = chars.next() {
                if ch == '"' {
                    break;
                }
                s.push(ch);
            }
            out.push(s);
        } else {
            let mut s = String::new();
            while let Some(&ch) = chars.peek() {
                if ch.is_whitespace() || ch == '"' {
                    break;
                }
                s.push(ch);
                chars.next();
            }
            out.push(s);
        }
        if out.len() >= 2 {
            break;
        }
    }
    out
}
