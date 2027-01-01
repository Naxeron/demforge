//! VGUI2 `ISurface` 2D command builder, lazy VTF/VMT material texture cache, and GPU batch
//! structures consumed directly by `VkRenderer`'s native Vulkan 1.3 VGUI2 pass.

use crate::fxhash::FxHashMap;
use crate::vgui2::font::{DirtyAtlasRect, VguiFontManager, ATLAS_H, ATLAS_W};
use crate::vgui2::fs::{decode_source_text, VguiFs};
use crate::vgui2::scheme::{ResolvedFontSpec, SchemeBorder, VguiColor, VguiScheme};
use crate::vtf::decode_vtf_to_rgba8;

/// Dedicated texture IDs in VGUI2's Vulkan texture table:
/// - `0`: 1x1 solid white RGBA8 (solid fills, borders, rounded rects)
/// - `1`: dynamic `2048x2048` premultiplied RGBA8 font glyph atlas
/// - `2`: live 4x MSAA HDR 3D HUD class portrait (`cl_hud_playerclass_use_playermodel 1`)
/// - `3..`: lazily loaded VGUI2/HUD VTF textures
pub const VGUI_TEX_WHITE: u32 = 0;
pub const VGUI_TEX_FONT_ATLAS: u32 = 1;
pub const VGUI_TEX_CLASS_PORTRAIT: u32 = 2;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum VguiBlendMode {
    /// Standard premultiplied linear alpha blend (`ONE, ONE_MINUS_SRC_ALPHA`).
    Alpha = 0,
    /// Additive glow blend (`ONE, ONE`) for `$additive` VMTs and `additive` fonts.
    Additive = 1,
    /// Multiplicative tint (`DST_COLOR, ZERO`) for Valve's `$refracttinttexture` Sniper scope!
    Multiply = 2,
}

/// 20-byte vertex layout matching `shaders/vgui.vert` (identical compactness to `egui::Vertex`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VguiGpuVertex {
    pub pos: [f32; 2],   // window pixel coords
    pub uv: [f32; 2],    // normalized texture UVs
    pub color: [u8; 4],  // straight sRGB RGBA8
}

/// One indexed 2D draw call with scissor rect, texture ID, and blend mode.
#[derive(Debug, Clone, Copy)]
pub struct VguiDrawCall {
    pub tex_id: u32,
    pub blend: VguiBlendMode,
    pub is_premul_tex: bool,
    /// Pixel scissor rect `[min_x, min_y, max_x, max_y]`.
    pub clip: [i32; 4],
    pub first_index: u32,
    pub index_count: u32,
}

/// Pending GPU texture upload emitted by `VguiSurface` for `VkRenderer`.
pub enum VguiTextureUpload {
    /// Full upload (create or replace) of texture slot `tex_id` (`RGBA8_UNORM`).
    Full {
        tex_id: u32,
        width: u32,
        height: u32,
        rgba: Vec<u8>,
        linear_filter: bool,
    },
    /// Incremental sub-rectangle update on `VGUI_TEX_FONT_ATLAS`.
    AtlasSubRect(DirtyAtlasRect),
}

/// Complete GPU draw batch for one frame's VGUI2 HUD pass.
#[derive(Default)]
pub struct VguiFrameBatch {
    pub vertices: Vec<VguiGpuVertex>,
    pub indices: Vec<u32>,
    pub calls: Vec<VguiDrawCall>,
    pub screen_size: [f32; 2],
    pub generation: u64,
}

#[derive(Debug, Clone, Copy)]
pub struct VguiTexMeta {
    pub tex_id: u32,
    pub width: u32,
    pub height: u32,
    pub additive: bool,
    pub multiply: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct PixelRect {
    pub x: i32,
    pub y: i32,
    pub w: i32,
    pub h: i32,
}

impl PixelRect {
    #[inline]
    pub const fn new(x: i32, y: i32, w: i32, h: i32) -> Self {
        Self { x, y, w, h }
    }

    #[inline]
    pub fn intersect(self, other: Self) -> Self {
        let x0 = self.x.max(other.x);
        let y0 = self.y.max(other.y);
        let x1 = (self.x + self.w).min(other.x + other.w);
        let y1 = (self.y + self.h).min(other.y + other.h);
        Self {
            x: x0,
            y: y0,
            w: (x1 - x0).max(0),
            h: (y1 - y0).max(0),
        }
    }

    #[inline]
    pub fn is_empty(self) -> bool {
        self.w <= 0 || self.h <= 0
    }
}

    /// Stateful VGUI2 `ISurface` renderer backed by `VguiFontManager` and lazy VTF texture loading.
pub struct VguiSurface {
    pub fonts: VguiFontManager,
    tex_cache: FxHashMap<String, Option<VguiTexMeta>>,
    tex_key_scratch: String,
    next_tex_id: u32,
    pending_uploads: Vec<VguiTextureUpload>,
    /// Cached source VTFs for Sniper `UnlitTwoTexture` `HUD/sniperscope_numbers` proxy.
    scope_charge_src_loaded: bool,
    scope_charge_num: Option<(u32, u32, Vec<u8>)>,
    scope_charge_num_jar: Option<(u32, u32, Vec<u8>)>,
    scope_charge_mask: Option<(u32, u32, Vec<u8>)>,
    scope_charge_tex_id: Option<u32>,
    scope_charge_last_key: Option<(bool, u8)>,
    /// Current frame's viewport origin `(vx, vy)` and dimensions `(vw, vh)` in framebuffer pixels.
    vp_x: i32,
    vp_y: i32,
    vp_w: i32,
    vp_h: i32,
    clip_stack: Vec<[i32; 4]>,
    batch: VguiFrameBatch,
}

impl VguiSurface {
    pub fn new(fonts: VguiFontManager) -> Self {
        let mut pending_uploads = Vec::with_capacity(8);
        // Reserve tex 0: 1x1 opaque white
        pending_uploads.push(VguiTextureUpload::Full {
            tex_id: VGUI_TEX_WHITE,
            width: 1,
            height: 1,
            rgba: vec![255, 255, 255, 255],
            linear_filter: false,
        });
        Self {
            fonts,
            tex_cache: FxHashMap::with_capacity_and_hasher(128, Default::default()),
            tex_key_scratch: String::with_capacity(128),
            next_tex_id: 3,
            pending_uploads,
            scope_charge_src_loaded: false,
            scope_charge_num: None,
            scope_charge_num_jar: None,
            scope_charge_mask: None,
            scope_charge_tex_id: None,
            scope_charge_last_key: None,
            vp_x: 0,
            vp_y: 0,
            vp_w: 1920,
            vp_h: 1080,
            clip_stack: Vec::with_capacity(16),
            batch: VguiFrameBatch::default(),
        }
    }

    /// Begin a new VGUI2 frame mapped to framebuffer viewport `(vp_x, vp_y, vp_w, vp_h)` inside
    /// a swapchain of `(fb_w, fb_h)` pixels.
    pub fn begin_frame(&mut self, vp_x: i32, vp_y: i32, vp_w: i32, vp_h: i32, fb_w: u32, fb_h: u32) {
        self.vp_x = vp_x;
        self.vp_y = vp_y;
        self.vp_w = vp_w.max(1);
        self.vp_h = vp_h.max(1);
        self.batch.vertices.clear();
        self.batch.indices.clear();
        self.batch.calls.clear();
        self.batch.screen_size = [fb_w.max(1) as f32, fb_h.max(1) as f32];
        self.batch.generation = self.batch.generation.wrapping_add(1).max(1);
        self.clip_stack.clear();
        self.clip_stack.push([
            vp_x.max(0),
            vp_y.max(0),
            (vp_x + vp_w).min(fb_w as i32),
            (vp_y + vp_h).min(fb_h as i32),
        ]);
    }

    pub fn viewport_size(&self) -> (i32, i32) {
        (self.vp_w, self.vp_h)
    }

    pub fn last_batch(&self) -> &VguiFrameBatch {
        &self.batch
    }

    /// Flush font atlas dirty regions into `pending_uploads` and return `(batch, uploads)`.
    pub fn finish_frame(&mut self) -> (&VguiFrameBatch, Vec<VguiTextureUpload>) {
        let (full_opt, sub_rects) = self.fonts.take_atlas_updates();
        if let Some(full_rgba) = full_opt {
            self.pending_uploads.push(VguiTextureUpload::Full {
                tex_id: VGUI_TEX_FONT_ATLAS,
                width: ATLAS_W,
                height: ATLAS_H,
                rgba: full_rgba.to_vec(),
                linear_filter: false, // crisp pixel-aligned VGUI2 glyphs!
            });
        } else {
            for r in sub_rects {
                self.pending_uploads.push(VguiTextureUpload::AtlasSubRect(r));
            }
        }
        let uploads = std::mem::take(&mut self.pending_uploads);
        (&self.batch, uploads)
    }

    #[inline]
    pub fn current_clip(&self) -> [i32; 4] {
        self.clip_stack.last().copied().unwrap_or([0, 0, 0, 0])
    }

    /// Push a viewport-relative scissor rect intersected with the active clip rect.
    pub fn push_clip(&mut self, x: i32, y: i32, w: i32, h: i32) {
        let cur = self.current_clip();
        let nx0 = (self.vp_x + x).max(cur[0]);
        let ny0 = (self.vp_y + y).max(cur[1]);
        let nx1 = (self.vp_x + x + w).min(cur[2]).max(nx0);
        let ny1 = (self.vp_y + y + h).min(cur[3]).max(ny0);
        self.clip_stack.push([nx0, ny0, nx1, ny1]);
    }

    pub fn pop_clip(&mut self) {
        if self.clip_stack.len() > 1 {
            self.clip_stack.pop();
        }
    }

    /// Drop cached negative (`None`) texture lookups when a new BSP pakfile is mounted.
    pub fn clear_missing_tex_cache(&mut self) {
        self.tex_cache.retain(|_, v| v.is_some());
    }

    /// Drain any queued GPU texture uploads immediately (e.g. right after background preload).
    pub fn take_pending_uploads(&mut self) -> Vec<VguiTextureUpload> {
        std::mem::take(&mut self.pending_uploads)
    }

    /// Preload & decode common VGUI2 VTF/VMT textures in parallel on background threads so
    /// first-frame combat HUD / killfeed icon sheets incur zero synchronous VPK/VTF decode stalls.
    pub fn preload_vgui_textures(&mut self, fs: &VguiFs, specs: &[(&str, bool)]) {
        let mut to_load: Vec<(String, bool)> = Vec::new();
        for &(raw_name, prepend_vgui) in specs {
            let trimmed = raw_name.trim();
            if trimmed.is_empty() {
                continue;
            }
            let mut key = String::with_capacity(trimmed.len() + 2);
            key.push(if prepend_vgui { 'v' } else { 'r' });
            key.push(':');
            for ch in trimmed.chars() {
                if ch == '\\' {
                    key.push('/');
                } else {
                    key.push(ch.to_ascii_lowercase());
                }
            }
            if !self.tex_cache.contains_key(&key) && !to_load.iter().any(|(k, _)| k == &key) {
                to_load.push((key, prepend_vgui));
            }
        }
        if to_load.is_empty() {
            return;
        }
        let n = to_load.len();
        let slots: Vec<std::sync::Mutex<Option<(u32, u32, Vec<u8>, bool, bool)>>> =
            (0..n).map(|_| std::sync::Mutex::new(None)).collect();
        let next = std::sync::atomic::AtomicUsize::new(0);
        let workers = crate::sched::worker_threads_live().clamp(1, 6).min(n);
        std::thread::scope(|s| {
            let list = &to_load;
            let slots_ref = &slots;
            let next_ref = &next;
            for _ in 0..workers {
                s.spawn(move || {
                    let _g = crate::sched::restrict_worker_live();
                    loop {
                        let i = next_ref.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if i >= list.len() {
                            break;
                        }
                        let (ref cache_key, prepend_vgui) = list[i];
                        let norm_path = &cache_key[2..];
                        if let Some(res) = resolve_vgui_material_image(fs, norm_path, prepend_vgui) {
                            *slots_ref[i].lock().unwrap() = Some(res);
                        }
                    }
                });
            }
        });
        for ((cache_key, _), slot) in to_load.into_iter().zip(slots.into_iter()) {
            let resolved = slot.into_inner().unwrap();
            let meta = resolved.map(|(w, h, rgba, additive, multiply)| {
                let tex_id = self.next_tex_id;
                self.next_tex_id += 1;
                self.pending_uploads.push(VguiTextureUpload::Full {
                    tex_id,
                    width: w,
                    height: h,
                    rgba,
                    linear_filter: true,
                });
                VguiTexMeta {
                    tex_id,
                    width: w,
                    height: h,
                    additive,
                    multiply,
                }
            });
            self.tex_cache.insert(cache_key, meta);
        }
    }

    /// Resolve and lazily load a VGUI material image path (e.g. `"../hud/health_bg"`,
    /// `"hud/health_color"`, `"vgui/crosshairs/crosshair5"`, `"replay/thumbnails/bg"`).
    /// Note: in VGUI2, `ImagePanel` & `ScalableImageBorder` prepend `"vgui/"` unless the path
    /// already starts with `"vgui/"` or `"hud/"`!
    pub fn load_vgui_texture(
        &mut self,
        fs: &VguiFs,
        raw_name: &str,
        prepend_vgui: bool,
    ) -> Option<VguiTexMeta> {
        let trimmed = raw_name.trim();
        if trimmed.is_empty() {
            return None;
        }
        // Build normalized cache key in reusable scratch buffer -> 0 heap allocations on cache hit!
        self.tex_key_scratch.clear();
        self.tex_key_scratch.push(if prepend_vgui { 'v' } else { 'r' });
        self.tex_key_scratch.push(':');
        let bytes = trimmed.as_bytes();
        if bytes.iter().all(|&b| b < 128 && b != b'\\' && !b.is_ascii_uppercase()) {
            self.tex_key_scratch.push_str(trimmed);
        } else if trimmed.is_ascii() {
            // Fast ASCII byte normalization (avoids UTF-8 char decoding!)
            // SAFETY: all bytes are ASCII (`< 128`), and replacing `\\` / uppercasing ASCII preserves UTF-8.
            let buf = unsafe { self.tex_key_scratch.as_mut_vec() };
            buf.reserve(bytes.len());
            for &b in bytes {
                buf.push(if b == b'\\' { b'/' } else { b.to_ascii_lowercase() });
            }
        } else {
            for ch in trimmed.chars() {
                if ch == '\\' {
                    self.tex_key_scratch.push('/');
                } else {
                    self.tex_key_scratch.push(ch.to_ascii_lowercase());
                }
            }
        }
        if let Some(&cached) = self.tex_cache.get(self.tex_key_scratch.as_str()) {
            return cached;
        }

        let cache_key = self.tex_key_scratch.clone();
        let norm_path = &cache_key[2..];
        let resolved = resolve_vgui_material_image(fs, norm_path, prepend_vgui);
        let meta = resolved.map(|(w, h, rgba, additive, multiply)| {
            let tex_id = self.next_tex_id;
            self.next_tex_id += 1;
            self.pending_uploads.push(VguiTextureUpload::Full {
                tex_id,
                width: w,
                height: h,
                rgba,
                linear_filter: true,
            });
            VguiTexMeta {
                tex_id,
                width: w,
                height: h,
                additive,
                multiply,
            }
        });
        self.tex_cache.insert(cache_key, meta);
        meta
    }

    fn push_draw(
        &mut self,
        tex_id: u32,
        blend: VguiBlendMode,
        is_premul_tex: bool,
        verts: &[VguiGpuVertex],
        indices: &[u32],
    ) {
        let clip = self.current_clip();
        if clip[2] <= clip[0] || clip[3] <= clip[1] || verts.is_empty() || indices.is_empty() {
            return;
        }
        let base_v = self.batch.vertices.len() as u32;
        let first_i = self.batch.indices.len() as u32;
        self.batch.vertices.extend_from_slice(verts);
        self.batch
            .indices
            .extend(indices.iter().map(|&idx| base_v + idx));

        // Coalesce consecutive draw calls sharing `(tex_id, blend, is_premul_tex, clip)`!
        if let Some(last) = self.batch.calls.last_mut() {
            if last.tex_id == tex_id
                && last.blend == blend
                && last.is_premul_tex == is_premul_tex
                && last.clip == clip
                && last.first_index + last.index_count == first_i
            {
                last.index_count += indices.len() as u32;
                return;
            }
        }
        self.batch.calls.push(VguiDrawCall {
            tex_id,
            blend,
            is_premul_tex,
            clip,
            first_index: first_i,
            index_count: indices.len() as u32,
        });
    }

    /// Draw a solid colored rectangle in viewport coordinates.
    pub fn draw_filled_rect(&mut self, x: f32, y: f32, w: f32, h: f32, color: VguiColor) {
        if w <= 0.0 || h <= 0.0 || color.a == 0 {
            return;
        }
        let ox = self.vp_x as f32 + x;
        let oy = self.vp_y as f32 + y;
        let c = color.to_rgba_u8();
        let verts = [
            VguiGpuVertex { pos: [ox, oy], uv: [0.0, 0.0], color: c },
            VguiGpuVertex { pos: [ox + w, oy], uv: [1.0, 0.0], color: c },
            VguiGpuVertex { pos: [ox + w, oy + h], uv: [1.0, 1.0], color: c },
            VguiGpuVertex { pos: [ox, oy + h], uv: [0.0, 1.0], color: c },
        ];
        self.push_draw(
            VGUI_TEX_WHITE,
            VguiBlendMode::Alpha,
            false,
            &verts,
            &[0, 1, 2, 0, 2, 3],
        );
    }

    /// Draw a filled rectangle with optional rounded corners (`paintbackgroundtype 2` & `HudDeathNotice`).
    /// `corner_mask`: bit0=TL, bit1=TR, bit2=BL, bit3=BR (matches `Panel::m_roundedCorners`).
    pub fn draw_rounded_rect(
        &mut self,
        x: f32,
        y: f32,
        w: f32,
        h: f32,
        radius: f32,
        corner_mask: u8,
        color: VguiColor,
    ) {
        if w <= 0.0 || h <= 0.0 || color.a == 0 {
            return;
        }
        let r = radius.min(w * 0.5).min(h * 0.5);
        if r <= 0.5 || corner_mask == 0 {
            self.draw_filled_rect(x, y, w, h, color);
            return;
        }
        let ox = self.vp_x as f32 + x;
        let oy = self.vp_y as f32 + y;
        let c = color.to_rgba_u8();
        const SEGS: usize = 6;
        static CORNER_SC: std::sync::OnceLock<[[(f32, f32); SEGS + 1]; 4]> =
            std::sync::OnceLock::new();
        let corner_sc = CORNER_SC.get_or_init(|| {
            let ranges = [
                (std::f32::consts::PI, 1.5 * std::f32::consts::PI),
                (1.5 * std::f32::consts::PI, std::f32::consts::TAU),
                (0.0, std::f32::consts::FRAC_PI_2),
                (std::f32::consts::FRAC_PI_2, std::f32::consts::PI),
            ];
            let mut tbl = [[(0.0f32, 0.0f32); SEGS + 1]; 4];
            for (ci, &(a0, a1)) in ranges.iter().enumerate() {
                for s in 0..=SEGS {
                    let t = s as f32 / SEGS as f32;
                    let ang = a0 + (a1 - a0) * t;
                    tbl[ci][s] = ang.sin_cos();
                }
            }
            tbl
        });
        let mut ring = [[0.0f32; 2]; 4 * (SEGS + 1)];
        let mut ring_len = 0usize;

        let corners = [
            (ox + r, oy + r, (corner_mask & 1) != 0, [ox, oy]),
            (ox + w - r, oy + r, (corner_mask & 2) != 0, [ox + w, oy]),
            (ox + w - r, oy + h - r, (corner_mask & 8) != 0, [ox + w, oy + h]),
            (ox + r, oy + h - r, (corner_mask & 4) != 0, [ox, oy + h]),
        ];
        for (ci, (cx, cy, is_r, sharp)) in corners.into_iter().enumerate() {
            if is_r {
                for &(sa, ca) in &corner_sc[ci] {
                    ring[ring_len] = [cx + r * ca, cy + r * sa];
                    ring_len += 1;
                }
            } else {
                ring[ring_len] = sharp;
                ring_len += 1;
            }
        }
        if ring_len < 3 {
            return;
        }
        let clip = self.current_clip();
        if clip[2] <= clip[0] || clip[3] <= clip[1] {
            return;
        }
        let base_v = self.batch.vertices.len() as u32;
        let first_i = self.batch.indices.len() as u32;
        self.batch.vertices.push(VguiGpuVertex {
            pos: [ox + w * 0.5, oy + h * 0.5],
            uv: [0.5, 0.5],
            color: c,
        });
        for p in &ring[..ring_len] {
            self.batch.vertices.push(VguiGpuVertex {
                pos: *p,
                uv: [0.5, 0.5],
                color: c,
            });
        }
        let n = ring_len as u32;
        for i in 0..n {
            self.batch.indices.push(base_v);
            self.batch.indices.push(base_v + 1 + i);
            self.batch.indices.push(base_v + 1 + ((i + 1) % n));
        }
        let idx_count = n * 3;
        if let Some(last) = self.batch.calls.last_mut() {
            if last.tex_id == VGUI_TEX_WHITE
                && last.blend == VguiBlendMode::Alpha
                && !last.is_premul_tex
                && last.clip == clip
                && last.first_index + last.index_count == first_i
            {
                last.index_count += idx_count;
                return;
            }
        }
        self.batch.calls.push(VguiDrawCall {
            tex_id: VGUI_TEX_WHITE,
            blend: VguiBlendMode::Alpha,
            is_premul_tex: false,
            clip,
            first_index: first_i,
            index_count: idx_count,
        });
    }

    /// Draw a textured quad in viewport coordinates with explicit UVs and blend mode.
    #[allow(clippy::too_many_arguments)]
    pub fn draw_textured_rect(
        &mut self,
        x: f32,
        y: f32,
        w: f32,
        h: f32,
        uv: [f32; 4],
        tex_id: u32,
        color: VguiColor,
        blend: VguiBlendMode,
    ) {
        if w <= 0.0 || h <= 0.0 || (color.a == 0 && blend != VguiBlendMode::Multiply) {
            return;
        }
        let ox = self.vp_x as f32 + x;
        let oy = self.vp_y as f32 + y;
        let c = color.to_rgba_u8();
        let verts = [
            VguiGpuVertex { pos: [ox, oy], uv: [uv[0], uv[1]], color: c },
            VguiGpuVertex { pos: [ox + w, oy], uv: [uv[2], uv[1]], color: c },
            VguiGpuVertex { pos: [ox + w, oy + h], uv: [uv[2], uv[3]], color: c },
            VguiGpuVertex { pos: [ox, oy + h], uv: [uv[0], uv[3]], color: c },
        ];
        self.push_draw(tex_id, blend, false, &verts, &[0, 1, 2, 0, 2, 3]);
    }

    /// Draw a rotated textured quad centered at `(cx, cy)` with size `(w, h)` rotated clockwise
    /// by `angle_rad` radians (used by `HudDamageIndicator` and CTF `CTFArrowPanel` compasses!).
    #[allow(clippy::too_many_arguments)]
    pub fn draw_textured_quad_rotated(
        &mut self,
        cx: f32,
        cy: f32,
        w: f32,
        h: f32,
        angle_rad: f32,
        uv: [f32; 4],
        tex_id: u32,
        color: VguiColor,
        blend: VguiBlendMode,
    ) {
        if w <= 0.0 || h <= 0.0 || color.a == 0 {
            return;
        }
        let ocx = self.vp_x as f32 + cx;
        let ocy = self.vp_y as f32 + cy;
        let (sa, ca) = angle_rad.sin_cos();
        let hw = w * 0.5;
        let hh = h * 0.5;
        let rot = |lx: f32, ly: f32| -> [f32; 2] { [ocx + lx * ca - ly * sa, ocy + lx * sa + ly * ca] };
        let c = color.to_rgba_u8();
        let verts = [
            VguiGpuVertex { pos: rot(-hw, -hh), uv: [uv[0], uv[1]], color: c },
            VguiGpuVertex { pos: rot(hw, -hh), uv: [uv[2], uv[1]], color: c },
            VguiGpuVertex { pos: rot(hw, hh), uv: [uv[2], uv[3]], color: c },
            VguiGpuVertex { pos: rot(-hw, hh), uv: [uv[0], uv[3]], color: c },
        ];
        self.push_draw(tex_id, blend, false, &verts, &[0, 1, 2, 0, 2, 3]);
    }

    /// Exact Valve `CircularProgressBar::Paint` (`vgui_controls/CircularProgressBar.cpp`):
    /// - Normal (`reverse_progress == false`): draws full `bg_tex`, then overlays `fg_tex` in the
    ///   clockwise wedge `0.0..=progress`.
    /// - Reversed (`reverse_progress == true`, used by `ControlPointProgressBar`): draws `fg_tex`
    ///   (previous owner) in the remaining wedge `progress..=1.0`, which is equivalent to drawing
    ///   full `fg_tex` and overlaying `bg_tex` (capping team) in the clockwise wedge `0.0..=progress`!
    #[allow(clippy::too_many_arguments)]
    pub fn draw_circular_textured_pie(
        &mut self,
        x: f32,
        y: f32,
        w: f32,
        h: f32,
        progress: f32,
        bg_tex: u32,
        fg_tex: u32,
        color: VguiColor,
        reverse_progress: bool,
    ) {
        if w <= 0.0 || h <= 0.0 || color.a == 0 {
            return;
        }
        let (full_tex, wedge_tex) = if reverse_progress {
            (fg_tex, bg_tex)
        } else {
            (bg_tex, fg_tex)
        };
        self.draw_textured_rect(x, y, w, h, [0.0, 0.0, 1.0, 1.0], full_tex, color, VguiBlendMode::Alpha);
        let frac = progress.clamp(0.0, 1.0);
        if frac <= 0.001 {
            return;
        }
        if frac >= 0.999 {
            self.draw_textured_rect(x, y, w, h, [0.0, 0.0, 1.0, 1.0], wedge_tex, color, VguiBlendMode::Alpha);
            return;
        }
        // 8-segment square-edge clockwise pie matching Valve's `CircularProgressBar::DrawCircleSegment`!
        let ox = self.vp_x as f32 + x;
        let oy = self.vp_y as f32 + y;
        let cx = ox + w * 0.5;
        let cy = oy + h * 0.5;
        let c = color.to_rgba_u8();
        let segs: [(f32, [f32; 2], [f32; 2]); 8] = [
            (0.0,   [0.5, 0.0], [1.0, 0.0]),
            (0.125, [1.0, 0.0], [1.0, 0.5]),
            (0.25,  [1.0, 0.5], [1.0, 1.0]),
            (0.375, [1.0, 1.0], [0.5, 1.0]),
            (0.5,   [0.5, 1.0], [0.0, 1.0]),
            (0.625, [0.0, 1.0], [0.0, 0.5]),
            (0.75,  [0.0, 0.5], [0.0, 0.0]),
            (0.875, [0.0, 0.0], [0.5, 0.0]),
        ];
        let mut verts = Vec::with_capacity(24);
        let mut indices = Vec::with_capacity(24);
        verts.push(VguiGpuVertex { pos: [cx, cy], uv: [0.5, 0.5], color: c });
        for &(start_f, p0, p1) in &segs {
            if frac <= start_f {
                break;
            }
            let local_t = ((frac - start_f) / 0.125).clamp(0.0, 1.0);
            let pe = [
                p0[0] + (p1[0] - p0[0]) * local_t,
                p0[1] + (p1[1] - p0[1]) * local_t,
            ];
            let v0 = verts.len() as u32;
            verts.push(VguiGpuVertex {
                pos: [ox + p0[0] * w, oy + p0[1] * h],
                uv: p0,
                color: c,
            });
            verts.push(VguiGpuVertex {
                pos: [ox + pe[0] * w, oy + pe[1] * h],
                uv: pe,
                color: c,
            });
            indices.extend_from_slice(&[0, v0, v0 + 1]);
        }
        if !indices.is_empty() {
            self.push_draw(wedge_tex, VguiBlendMode::Alpha, false, &verts, &indices);
        }
    }

    /// Evaluate Valve's exact `UnlitTwoTexture` + `CProxySniperRifleCharge` (`tf_weapon_sniperrifle.cpp:1314`)
    /// combining `HUD/sniperscope_numbers` (or `_jar`) scrolled vertically by `charge_pct` with
    /// `HUD/sniperscope_numbers2` frame mask, returning an Additive texture ID ready to draw!
    pub fn resolve_sniper_scope_charge_tex(
        &mut self,
        fs: &VguiFs,
        jarate: bool,
        charge_pct: u8,
    ) -> Option<u32> {
        if !self.scope_charge_src_loaded {
            self.scope_charge_src_loaded = true;
            let load_raw = |p: &str| -> Option<(u32, u32, Vec<u8>)> {
                let loaded = fs.read_file(p)?;
                decode_vtf_to_rgba8(&loaded.bytes)
            };
            self.scope_charge_num = load_raw("materials/hud/sniperscope_numbers.vtf");
            self.scope_charge_num_jar = load_raw("materials/hud/sniperscope_numbers_jar.vtf");
            self.scope_charge_mask = load_raw("materials/hud/sniperscope_numbers2.vtf");
        }
        let num_src = if jarate {
            self.scope_charge_num_jar.as_ref().or(self.scope_charge_num.as_ref())
        } else {
            self.scope_charge_num.as_ref()
        }?;
        let mask_src = self.scope_charge_mask.as_ref()?;
        let tex_id = *self.scope_charge_tex_id.get_or_insert_with(|| {
            let id = self.next_tex_id;
            self.next_tex_id += 1;
            id
        });
        let q = charge_pct.min(100);
        if self.scope_charge_last_key == Some((jarate, q)) {
            return Some(tex_id);
        }
        self.scope_charge_last_key = Some((jarate, q));

        // Exact `CProxySniperRifleCharge::OnBind`:
        // `flChargeValue = ((1.0 - frac) * 0.8) + 0.6`, scale Y by 0.25 around 0.5, translate Y!
        let frac = q as f32 / 100.0;
        let charge_val = (1.0 - frac) * 0.8 + 0.6;
        let (mw, mh, ref mrgba) = *mask_src;
        let (nw, nh, ref nrgba) = *num_src;
        let mut out = vec![0u8; (mw * mh * 4) as usize];
        for y in 0..mh {
            let v = (y as f32 + 0.5) / mh as f32;
            let nv = ((v - 0.5) * 0.25 + 0.5 + charge_val).rem_euclid(1.0);
            for x in 0..mw {
                let u = (x as f32 + 0.5) / mw as f32;
                let ns = sample_rgba_bilinear(nw, nh, nrgba, u, nv);
                let mi = ((y * mw + x) * 4) as usize;
                let mr = mrgba[mi] as f32 * (1.0 / 255.0);
                let mg = mrgba[mi + 1] as f32 * (1.0 / 255.0);
                let mb = mrgba[mi + 2] as f32 * (1.0 / 255.0);
                let ma = mrgba[mi + 3] as f32 * (1.0 / 255.0);
                out[mi] = (ns[0] * mr * 255.0).clamp(0.0, 255.0).round() as u8;
                out[mi + 1] = (ns[1] * mg * 255.0).clamp(0.0, 255.0).round() as u8;
                out[mi + 2] = (ns[2] * mb * 255.0).clamp(0.0, 255.0).round() as u8;
                out[mi + 3] = (ns[3] * ma * 255.0).clamp(0.0, 255.0).round() as u8;
            }
        }
        self.pending_uploads.push(VguiTextureUpload::Full {
            tex_id,
            width: mw,
            height: mh,
            rgba: out,
            linear_filter: true,
        });
        Some(tex_id)
    }

    /// Draw a 9-slice scalable VGUI image (`ScalableImageBorder` & `ScalableImagePanel` & `CTFImagePanel`).
    #[allow(clippy::too_many_arguments)]
    pub fn draw_9slice(
        &mut self,
        x: f32,
        y: f32,
        w: f32,
        h: f32,
        meta: VguiTexMeta,
        src_cw: i32,
        src_ch: i32,
        draw_cw: f32,
        draw_ch: f32,
        color: VguiColor,
    ) {
        let blend = if meta.multiply {
            VguiBlendMode::Multiply
        } else if meta.additive {
            VguiBlendMode::Additive
        } else {
            VguiBlendMode::Alpha
        };
        if src_cw <= 0 || src_ch <= 0 || draw_cw <= 0.0 || draw_ch <= 0.0 || meta.width == 0 || meta.height == 0 {
            self.draw_textured_rect(x, y, w, h, [0.0, 0.0, 1.0, 1.0], meta.tex_id, color, blend);
            return;
        }
        let u_c = (src_cw as f32 / meta.width as f32).clamp(0.0, 0.5);
        let v_c = (src_ch as f32 / meta.height as f32).clamp(0.0, 0.5);
        let dw = draw_cw.min(w * 0.5);
        let dh = draw_ch.min(h * 0.5);
        let xs = [x, x + dw, x + w - dw, x + w];
        let ys = [y, y + dh, y + h - dh, y + h];
        let us = [0.0, u_c, 1.0 - u_c, 1.0];
        let vs = [0.0, v_c, 1.0 - v_c, 1.0];
        for row in 0..3 {
            let rh = ys[row + 1] - ys[row];
            if rh <= 0.0 {
                continue;
            }
            for col in 0..3 {
                let cw = xs[col + 1] - xs[col];
                if cw <= 0.0 {
                    continue;
                }
                self.draw_textured_rect(
                    xs[col],
                    ys[row],
                    cw,
                    rh,
                    [us[col], vs[row], us[col + 1], vs[row + 1]],
                    meta.tex_id,
                    color,
                    blend,
                );
            }
        }
    }

    /// Draw a VGUI2 `SchemeBorder` around `(x, y, w, h)` (`Border`, `ImageBorder`, `ScalableImageBorder`).
    pub fn draw_border(
        &mut self,
        fs: &VguiFs,
        border: &SchemeBorder,
        x: i32,
        y: i32,
        w: i32,
        h: i32,
        screen_tall: i32,
        alpha_mod: u8,
    ) {
        if w <= 0 || h <= 0 || alpha_mod == 0 {
            return;
        }
        match border {
            SchemeBorder::Lines {
                left,
                top,
                right,
                bottom,
                ..
            } => {
                for (i, line) in left.iter().enumerate() {
                    let c = line.color.scale_alpha(alpha_mod);
                    let y0 = y + line.start_offset;
                    let y1 = y + h - line.end_offset;
                    self.draw_filled_rect((x + i as i32) as f32, y0 as f32, 1.0, (y1 - y0) as f32, c);
                }
                for (i, line) in top.iter().enumerate() {
                    let c = line.color.scale_alpha(alpha_mod);
                    let x0 = x + line.start_offset;
                    let x1 = x + w - line.end_offset;
                    self.draw_filled_rect(x0 as f32, (y + i as i32) as f32, (x1 - x0) as f32, 1.0, c);
                }
                for (i, line) in right.iter().enumerate() {
                    let c = line.color.scale_alpha(alpha_mod);
                    let y0 = y + line.start_offset;
                    let y1 = y + h - line.end_offset;
                    self.draw_filled_rect(
                        (x + w - 1 - i as i32) as f32,
                        y0 as f32,
                        1.0,
                        (y1 - y0) as f32,
                        c,
                    );
                }
                for (i, line) in bottom.iter().enumerate() {
                    let c = line.color.scale_alpha(alpha_mod);
                    let x0 = x + line.start_offset;
                    let x1 = x + w - line.end_offset;
                    self.draw_filled_rect(
                        x0 as f32,
                        (y + h - 1 - i as i32) as f32,
                        (x1 - x0) as f32,
                        1.0,
                        c,
                    );
                }
            }
            SchemeBorder::Image { image, tiled, .. } => {
                if let Some(meta) = self.load_vgui_texture(fs, image, true) {
                    let col = VguiColor::WHITE.scale_alpha(alpha_mod);
                    let blend = if meta.additive {
                        VguiBlendMode::Additive
                    } else {
                        VguiBlendMode::Alpha
                    };
                    if *tiled && meta.width > 0 && meta.height > 0 {
                        let tw = meta.width as i32;
                        let th = meta.height as i32;
                        let mut cy = 0;
                        while cy < h {
                            let mut cx = 0;
                            while cx < w {
                                self.draw_textured_rect(
                                    (x + cx) as f32,
                                    (y + cy) as f32,
                                    tw as f32,
                                    th as f32,
                                    [0.0, 0.0, 1.0, 1.0],
                                    meta.tex_id,
                                    col,
                                    blend,
                                );
                                cx += tw;
                            }
                            cy += th;
                        }
                    } else {
                        self.draw_textured_rect(
                            x as f32,
                            y as f32,
                            w as f32,
                            h as f32,
                            [0.0, 0.0, 1.0, 1.0],
                            meta.tex_id,
                            col,
                            blend,
                        );
                    }
                }
            }
            SchemeBorder::ScalableImage {
                image,
                color,
                src_corner_width,
                src_corner_height,
                draw_corner_width,
                draw_corner_height,
                ..
            } => {
                if let Some(meta) = self.load_vgui_texture(fs, image, true) {
                    let dcw = VguiScheme::proportional_scale(screen_tall, *draw_corner_width) as f32;
                    let dch = VguiScheme::proportional_scale(screen_tall, *draw_corner_height) as f32;
                    self.draw_9slice(
                        x as f32,
                        y as f32,
                        w as f32,
                        h as f32,
                        meta,
                        *src_corner_width,
                        *src_corner_height,
                        dcw,
                        dch,
                        color.scale_alpha(alpha_mod),
                    );
                }
            }
        }
    }

    /// Draw a radial pie progress circle (`CTFProgressBar`, used for TF2's round timer clock).
    pub fn draw_radial_pie(
        &mut self,
        x: f32,
        y: f32,
        w: f32,
        h: f32,
        fraction: f32,
        bg_color: VguiColor,
        fg_color: VguiColor,
    ) {
        let cx = self.vp_x as f32 + x + w * 0.5;
        let cy = self.vp_y as f32 + y + h * 0.5;
        let rx = w * 0.5;
        let ry = h * 0.5;
        let segs = 24usize;
        let draw_sector = |this: &mut Self, frac: f32, col: VguiColor| {
            let f = frac.clamp(0.0, 1.0);
            if f <= 0.001 || col.a == 0 {
                return;
            }
            let steps = ((segs as f32 * f).ceil() as usize).max(1);
            let c = col.to_rgba_u8();
            let mut verts = Vec::with_capacity(steps + 2);
            verts.push(VguiGpuVertex { pos: [cx, cy], uv: [0.5, 0.5], color: c });
            for i in 0..=steps {
                let t = (i as f32 / steps as f32) * f;
                let ang = -std::f32::consts::FRAC_PI_2 + t * std::f32::consts::TAU;
                verts.push(VguiGpuVertex {
                    pos: [cx + rx * ang.cos(), cy + ry * ang.sin()],
                    uv: [0.5, 0.5],
                    color: c,
                });
            }
            let mut idx = Vec::with_capacity(steps * 3);
            for i in 0..steps as u32 {
                idx.push(0);
                idx.push(1 + i);
                idx.push(2 + i);
            }
            this.push_draw(VGUI_TEX_WHITE, VguiBlendMode::Alpha, false, &verts, &idx);
        };
        draw_sector(self, 1.0, bg_color);
        draw_sector(self, fraction, fg_color);
    }

    /// Draw single-line text at top-left `(x, y)` using `ResolvedFontSpec`.
    pub fn draw_text(
        &mut self,
        spec: &ResolvedFontSpec,
        x: f32,
        y: f32,
        text: &str,
        color: VguiColor,
    ) {
        if text.is_empty() || color.a == 0 {
            return;
        }
        let clip = self.current_clip();
        if clip[2] <= clip[0] || clip[3] <= clip[1] {
            return;
        }
        let blend = if spec.flags.additive {
            VguiBlendMode::Additive
        } else {
            VguiBlendMode::Alpha
        };
        let c = color.to_rgba_u8();
        let start_x = self.vp_x as f32 + x.round();
        let start_y_top = self.vp_y as f32 + y;
        let first_i = self.batch.indices.len() as u32;
        let batch_verts = &mut self.batch.vertices;
        let batch_indices = &mut self.batch.indices;
        self.fonts
            .layout_text_quads(spec, start_x, start_y_top, text, |gx, gy, gw, gh, uv| {
                let b = batch_verts.len() as u32;
                batch_verts.push(VguiGpuVertex { pos: [gx, gy], uv: [uv[0], uv[1]], color: c });
                batch_verts.push(VguiGpuVertex { pos: [gx + gw, gy], uv: [uv[2], uv[1]], color: c });
                batch_verts.push(VguiGpuVertex { pos: [gx + gw, gy + gh], uv: [uv[2], uv[3]], color: c });
                batch_verts.push(VguiGpuVertex { pos: [gx, gy + gh], uv: [uv[0], uv[3]], color: c });
                batch_indices.extend_from_slice(&[b, b + 1, b + 2, b, b + 2, b + 3]);
            });
        let added = self.batch.indices.len() as u32 - first_i;
        if added > 0 {
            if let Some(last) = self.batch.calls.last_mut() {
                if last.tex_id == VGUI_TEX_FONT_ATLAS
                    && last.blend == blend
                    && last.is_premul_tex
                    && last.clip == clip
                    && last.first_index + last.index_count == first_i
                {
                    last.index_count += added;
                    return;
                }
            }
            self.batch.calls.push(VguiDrawCall {
                tex_id: VGUI_TEX_FONT_ATLAS,
                blend,
                is_premul_tex: true,
                clip,
                first_index: first_i,
                index_count: added,
            });
        }
    }
}

/// Resolve a VGUI material path (e.g. `"../hud/health_bg"` or `"hud/health_color"`) through
/// `VguiFs`, parsing `.vmt` (`$basetexture`, `$additive`, `$refracttinttexture`) and decoding `.vtf`.
fn resolve_vgui_material_image(
    fs: &VguiFs,
    raw_name: &str,
    prepend_vgui: bool,
) -> Option<(u32, u32, Vec<u8>, bool, bool)> {
    let mut name = raw_name.trim().replace('\\', "/");
    // Strip optional `.vmt` / `.vtf` suffix
    if let Some(s) = name.strip_suffix(".vmt").or_else(|| name.strip_suffix(".VMT")) {
        name = s.to_owned();
    } else if let Some(s) = name.strip_suffix(".vtf").or_else(|| name.strip_suffix(".VTF")) {
        name = s.to_owned();
    }

    let mut candidates: Vec<String> = Vec::with_capacity(3);
    let lower = name.to_ascii_lowercase();
    if lower.starts_with("materials/") {
        candidates.push(lower);
    } else if prepend_vgui && !lower.starts_with("vgui/") {
        let joined = format!("materials/vgui/{lower}");
        let (norm, _) = VguiFs::normalize_virtual_path(&joined);
        candidates.push(norm);
        let direct = format!("materials/{lower}");
        let (norm2, _) = VguiFs::normalize_virtual_path(&direct);
        if !candidates.contains(&norm2) {
            candidates.push(norm2);
        }
    } else {
        let joined = format!("materials/{lower}");
        let (norm, _) = VguiFs::normalize_virtual_path(&joined);
        candidates.push(norm);
        if !lower.starts_with("vgui/") {
            let vgui_alt = format!("materials/vgui/{lower}");
            let (norm2, _) = VguiFs::normalize_virtual_path(&vgui_alt);
            if !candidates.contains(&norm2) {
                candidates.push(norm2);
            }
        }
    }

    for mat_base in candidates {
        // Try `.vmt` first so `$basetexture`, `$additive`, `$refracttinttexture`, AND Valve's
        // `$distancealpha` / `$detail` SDF HUD plates (`character_*_bg`, `ammo_*_bg`, etc.) work!
        let vmt_path = format!("{mat_base}.vmt");
        if let Some(loaded_vmt) = fs.read_file(&vmt_path) {
            let txt = decode_source_text(&loaded_vmt.bytes);
            let parsed = parse_vgui_vmt(&txt);

            if parsed.is_refract {
                if let Some(rt) = &parsed.refract_tint_tex {
                    let p = vtf_material_path(rt);
                    if let Some(loaded_vtf) = fs.read_file(&p) {
                        if let Some((w, h, mut rgba)) = decode_vtf_to_rgba8(&loaded_vtf.bytes) {
                            // Exact Valve `refract_dx9_helper.cpp:124-127` + `refract_ps2x.fxc:246`:
                            // when `$normalmap` is present without `$envmap`, its alpha channel drives
                            // translucent blending (`resultAlpha = vNormal.a`), e.g. `scope_normal_ul.vtf`
                            // has `a=128/255` across the clear scope glass and `255/255` on the outer mask.
                            if let Some(nm) = &parsed.normal_tex {
                                let np = vtf_material_path(nm);
                                if let Some(nm_vtf) = fs.read_file(&np) {
                                    if let Some((nw, nh, nm_rgba)) = decode_vtf_to_rgba8(&nm_vtf.bytes) {
                                        apply_refract_normal_alpha(w, h, &mut rgba, nw, nh, &nm_rgba);
                                    }
                                }
                            }
                            return Some((w, h, rgba, false, true));
                        }
                    }
                }
            }

            if let Some(bt) = &parsed.basetex {
                let p = vtf_material_path(bt);
                if let Some(loaded_vtf) = fs.read_file(&p) {
                    if let Some((bw, bh, base_rgba)) = decode_vtf_to_rgba8(&loaded_vtf.bytes) {
                        if parsed.distance_alpha {
                            let detail_img = parsed.detail_tex.as_deref().and_then(|dt| {
                                let dp = vtf_material_path(dt);
                                let d_vtf = fs.read_file(&dp)?;
                                decode_vtf_to_rgba8(&d_vtf.bytes)
                            });
                            let (ow, oh, out_rgba) = evaluate_valve_distance_alpha(
                                bw,
                                bh,
                                &base_rgba,
                                detail_img
                                    .as_ref()
                                    .map(|(dw, dh, dr)| (*dw, *dh, dr.as_slice())),
                                &parsed.sdf,
                            );
                            return Some((ow, oh, out_rgba, parsed.additive, false));
                        }
                        return Some((bw, bh, base_rgba, parsed.additive, false));
                    }
                }
            }
        }

        // Direct `.vtf` fallback (many VGUI materials have no VMT or same-name VTF)
        let vtf_path = format!("{mat_base}.vtf");
        if let Some(loaded_vtf) = fs.read_file(&vtf_path) {
            if let Some((w, h, rgba)) = decode_vtf_to_rgba8(&loaded_vtf.bytes) {
                return Some((w, h, rgba, false, false));
            }
        }
    }
    None
}

/// Parameters for Valve's `UnlitGeneric` `$distancealpha` SDF HUD pipeline
/// (`tf2_src/materialsystem/stdshaders/vertexlit_and_unlit_generic_ps2x.fxc:257-328`
/// & `vertexlitgeneric_dx9_helper.cpp:971-1035`).
#[derive(Debug, Clone)]
pub struct ValveSdfParams {
    pub detail_blend_mode: i32,
    pub detail_blend_factor: f32,
    pub detail_tint: [f32; 3],
    pub distance_alpha_from_detail: bool,
    pub soft_edges: bool,
    pub edge_softness_start: f32,
    pub edge_softness_end: f32,
    pub scale_edges_res: bool,
    pub outline: bool,
    pub outline_color: [f32; 3],
    pub outline_alpha: f32,
    pub outline_start0: f32,
    pub outline_start1: f32,
    pub outline_end0: f32,
    pub outline_end1: f32,
    pub scale_outline_res: bool,
    pub glow: bool,
    pub glow_color: [f32; 3],
    pub glow_alpha: f32,
    pub glow_start: f32,
    pub glow_end: f32,
    pub glow_x: f32,
    pub glow_y: f32,
}

impl Default for ValveSdfParams {
    fn default() -> Self {
        Self {
            detail_blend_mode: 0,
            detail_blend_factor: 1.0,
            detail_tint: [1.0, 1.0, 1.0],
            distance_alpha_from_detail: false,
            soft_edges: false,
            edge_softness_start: 0.5,
            edge_softness_end: 0.5,
            scale_edges_res: false,
            outline: false,
            outline_color: [1.0, 1.0, 1.0],
            outline_alpha: 1.0,
            outline_start0: 0.0,
            outline_start1: 0.0,
            outline_end0: 0.0,
            outline_end1: 0.0,
            scale_outline_res: false,
            glow: false,
            glow_color: [0.0, 0.0, 0.0],
            glow_alpha: 1.0,
            glow_start: 0.0,
            glow_end: 0.5,
            glow_x: 0.0,
            glow_y: 0.0,
        }
    }
}

struct ParsedVguiVmt {
    basetex: Option<String>,
    detail_tex: Option<String>,
    refract_tint_tex: Option<String>,
    normal_tex: Option<String>,
    additive: bool,
    is_refract: bool,
    distance_alpha: bool,
    sdf: ValveSdfParams,
}

fn parse_vgui_vmt(txt: &str) -> ParsedVguiVmt {
    let mut out = ParsedVguiVmt {
        basetex: None,
        detail_tex: None,
        refract_tint_tex: None,
        normal_tex: None,
        additive: false,
        is_refract: false,
        distance_alpha: false,
        sdf: ValveSdfParams::default(),
    };

    // Track brace nesting depth so `<dx90 { ... }`, `<=dx90 { ... }`, `Proxies { ... }`, etc.
    // sub-blocks are cleanly skipped and ONLY top-level DX9 shader params (depth == 1) apply!
    let mut depth: i32 = 0;
    let mut seen_shader = false;
    for raw_line in txt.lines() {
        let line = match raw_line.find("//") {
            Some(i) => raw_line[..i].trim(),
            None => raw_line.trim(),
        };
        if line.is_empty() {
            continue;
        }
        // Count braces outside quoted strings
        let mut opens = 0i32;
        let mut closes = 0i32;
        let mut in_q = false;
        for ch in line.chars() {
            if ch == '"' {
                in_q = !in_q;
            } else if !in_q {
                if ch == '{' {
                    opens += 1;
                } else if ch == '}' {
                    closes += 1;
                }
            }
        }
        if !seen_shader && depth == 0 && opens == 0 && closes == 0 {
            let clean = line.trim_matches('"').to_ascii_lowercase();
            if clean == "refract" || clean.starts_with("refract_") {
                out.is_refract = true;
            }
            seen_shader = true;
        }
        let line_depth = depth;
        depth = (depth + opens - closes).max(0);

        if line_depth != 1 || opens > 0 || closes > 0 {
            continue;
        }
        let Some((k, v)) = split_two_vmt_tokens(line) else {
            continue;
        };
        let kl = k.to_ascii_lowercase();
        let vt = v.trim();
        let pf = |s: &str, d: f32| s.trim().parse::<f32>().unwrap_or(d);
        let pi = |s: &str, d: i32| s.trim().parse::<i32>().unwrap_or(d);
        let pb = |s: &str| pi(s, 0) != 0;
        match kl.as_str() {
            "$basetexture" => out.basetex = Some(v),
            "$detail" => out.detail_tex = Some(v),
            "$refracttinttexture" => out.refract_tint_tex = Some(v),
            "$normalmap" => out.normal_tex = Some(v),
            "$additive" => out.additive = pb(vt),
            "$distancealpha" => out.distance_alpha = pb(vt),
            "$distancealphafromdetail" => out.sdf.distance_alpha_from_detail = pb(vt),
            "$detailblendmode" => out.sdf.detail_blend_mode = pi(vt, 0),
            "$detailblendfactor" => out.sdf.detail_blend_factor = pf(vt, 1.0),
            "$detailtint" => out.sdf.detail_tint = parse_vmt_vec3(vt, [1.0, 1.0, 1.0]),
            "$softedges" => out.sdf.soft_edges = pb(vt),
            "$edgesoftnessstart" => out.sdf.edge_softness_start = pf(vt, 0.5),
            "$edgesoftnessend" => out.sdf.edge_softness_end = pf(vt, 0.5),
            "$scaleedgesoftnessbasedonscreenres" => out.sdf.scale_edges_res = pb(vt),
            "$outline" => out.sdf.outline = pb(vt),
            "$outlinecolor" => out.sdf.outline_color = parse_vmt_vec3(vt, [1.0, 1.0, 1.0]),
            "$outlinealpha" => out.sdf.outline_alpha = pf(vt, 1.0),
            "$outlinestart0" => out.sdf.outline_start0 = pf(vt, 0.0),
            "$outlinestart1" => out.sdf.outline_start1 = pf(vt, 0.0),
            "$outlineend0" => out.sdf.outline_end0 = pf(vt, 0.0),
            "$outlineend1" => out.sdf.outline_end1 = pf(vt, 0.0),
            "$scaleoutlinesoftnessbasedonscreenres" => out.sdf.scale_outline_res = pb(vt),
            "$glow" => out.sdf.glow = pb(vt),
            "$glowcolor" => out.sdf.glow_color = parse_vmt_vec3(vt, [0.0, 0.0, 0.0]),
            "$glowalpha" => out.sdf.glow_alpha = pf(vt, 1.0),
            "$glowstart" => out.sdf.glow_start = pf(vt, 0.0),
            "$glowend" => out.sdf.glow_end = pf(vt, 0.5),
            "$glowx" => out.sdf.glow_x = pf(vt, 0.0),
            "$glowy" => out.sdf.glow_y = pf(vt, 0.0),
            _ => {}
        }
    }
    out
}

fn parse_vmt_vec3(s: &str, default: [f32; 3]) -> [f32; 3] {
    let trimmed = s.trim();
    let is_255 = trimmed.starts_with('{');
    let inner = trimmed.trim_matches(|c| matches!(c, '[' | ']' | '{' | '}' | ' ' | '\t'));
    let mut vals = inner.split_whitespace().filter_map(|p| p.parse::<f32>().ok());
    let Some(r) = vals.next() else {
        return default;
    };
    let g = vals.next().unwrap_or(r);
    let b = vals.next().unwrap_or(g);
    let scale = if is_255 || r > 1.0 || g > 1.0 || b > 1.0 {
        1.0 / 255.0
    } else {
        1.0
    };
    [
        (r * scale).clamp(0.0, 1.0),
        (g * scale).clamp(0.0, 1.0),
        (b * scale).clamp(0.0, 1.0),
    ]
}

#[inline]
fn hlsl_smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let denom = edge1 - edge0;
    if denom.abs() < 1e-6 {
        return if x >= edge1 { 1.0 } else { 0.0 };
    }
    let t = ((x - edge0) / denom).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn sample_rgba_bilinear(w: u32, h: u32, rgba: &[u8], u: f32, v: f32) -> [f32; 4] {
    let wf = w as f32;
    let hf = h as f32;
    let fx = (u.clamp(0.0, 1.0) * wf - 0.5).clamp(0.0, (wf - 1.0).max(0.0));
    let fy = (v.clamp(0.0, 1.0) * hf - 0.5).clamp(0.0, (hf - 1.0).max(0.0));
    let x0 = fx.floor() as u32;
    let y0 = fy.floor() as u32;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let tx = fx - x0 as f32;
    let ty = fy - y0 as f32;

    let read = |x: u32, y: u32| -> [f32; 4] {
        let i = ((y * w + x) * 4) as usize;
        [
            rgba[i] as f32 / 255.0,
            rgba[i + 1] as f32 / 255.0,
            rgba[i + 2] as f32 / 255.0,
            rgba[i + 3] as f32 / 255.0,
        ]
    };
    let c00 = read(x0, y0);
    let c10 = read(x1, y0);
    let c01 = read(x0, y1);
    let c11 = read(x1, y1);

    let mut out = [0.0f32; 4];
    for ch in 0..4 {
        let top = c00[ch] + (c10[ch] - c00[ch]) * tx;
        let bot = c01[ch] + (c11[ch] - c01[ch]) * tx;
        out[ch] = top + (bot - top) * ty;
    }
    out
}

/// Exact CPU evaluation of Valve's `$distancealpha` / `$distancealphafromdetail` / `$softedges` /
/// `$outline` / `$glow` pixel shader (`vertexlit_and_unlit_generic_ps2x.fxc:257-328` +
/// `vertexlitgeneric_dx9_helper.cpp:971-1035`). Cached once per VGUI material load!
pub fn evaluate_valve_distance_alpha(
    bw: u32,
    bh: u32,
    base_rgba: &[u8],
    detail: Option<(u32, u32, &[u8])>,
    p: &ValveSdfParams,
) -> (u32, u32, Vec<u8>) {
    let (out_w, out_h) = match detail {
        Some((dw, dh, _)) => (bw.max(dw), bh.max(dh)),
        None => (bw, bh),
    };
    if out_w == 0 || out_h == 0 {
        return (bw, bh, base_rgba.to_vec());
    }

    // Match Valve's `flResScale = max(0.5, max(1024/W, 768/H))` at HD (`1080p` -> ~0.711)
    let res_scale = 0.711f32;
    let mut soft_start = p.edge_softness_start;
    let mut soft_end = p.edge_softness_end;
    if p.scale_edges_res {
        let mid = 0.5 * (soft_start + soft_end);
        soft_start = (mid + res_scale * (soft_start - mid)).clamp(0.05, 0.99);
        soft_end = (mid + res_scale * (soft_end - mid)).clamp(0.05, 0.99);
    }

    let outline_start0 = p.outline_start0;
    let mut outline_start1 = p.outline_start1;
    let outline_end0 = p.outline_end0;
    let mut outline_end1 = p.outline_end1;
    if p.scale_outline_res {
        let mid_s = 0.5 * (outline_start1 + outline_start0);
        outline_start1 = (mid_s + res_scale * (outline_start1 - mid_s)).clamp(0.05, 0.99);
        let mid_e = 0.5 * (outline_end1 + outline_end0);
        outline_end1 = (mid_e + res_scale * (outline_end1 - mid_e)).clamp(0.05, 0.99);
    }

    let mut out = vec![0u8; (out_w * out_h * 4) as usize];
    for y in 0..out_h {
        let v = (y as f32 + 0.5) / out_h as f32;
        for x in 0..out_w {
            let u = (x as f32 + 0.5) / out_w as f32;
            let mut base = sample_rgba_bilinear(bw, bh, base_rgba, u, v);
            let mut dist_alpha = base[3];

            if let Some((dw, dh, drgba)) = detail {
                let mut det = sample_rgba_bilinear(dw, dh, drgba, u, v);
                det[0] *= p.detail_tint[0];
                det[1] *= p.detail_tint[1];
                det[2] *= p.detail_tint[2];
                if p.distance_alpha_from_detail {
                    dist_alpha = det[3];
                    det[3] = 1.0;
                }
                let f = p.detail_blend_factor;
                match p.detail_blend_mode {
                    8 => {
                        // TCOMBINE_MULTIPLY: base = lerp(base, base * detail, f)
                        for ch in 0..4 {
                            base[ch] = base[ch] + (base[ch] * det[ch] - base[ch]) * f;
                        }
                    }
                    9 => {
                        // TCOMBINE_MASK_BASE_BY_DETAIL_ALPHA
                        base[3] = base[3] + (base[3] * det[3] - base[3]) * f;
                    }
                    0 => {
                        // TCOMBINE_RGB_EQUALS_BASE_x_DETAILx2
                        for ch in 0..3 {
                            let m = 1.0 + (2.0 * det[ch] - 1.0) * f;
                            base[ch] = (base[ch] * m).clamp(0.0, 1.0);
                        }
                    }
                    _ => {}
                }
            }

            if p.outline {
                // `float4 oFactors = smoothstep(g_OutlineParams.xyzw, g_OutlineParams.wzyx, distAlphaMask);`
                // `oFactors.x = smoothstep(outline_start0, outline_start1, d)`
                // `oFactors.y = smoothstep(outline_end1, outline_end0, d)`
                let ox = hlsl_smoothstep(outline_start0, outline_start1, dist_alpha);
                let oy = hlsl_smoothstep(outline_end1, outline_end0, dist_alpha);
                let ofac = (ox * oy).clamp(0.0, 1.0);
                let oc = [
                    p.outline_color[0],
                    p.outline_color[1],
                    p.outline_color[2],
                    p.outline_alpha,
                ];
                for ch in 0..4 {
                    base[ch] = base[ch] + (oc[ch] - base[ch]) * ofac;
                }
            }

            // `SOFT_MASK_MIN = c7.y = soft_end`, `SOFT_MASK_MAX = c7.x = soft_start`
            let msk_used = if p.soft_edges {
                let m = hlsl_smoothstep(soft_end, soft_start, dist_alpha);
                base[3] *= m;
                m
            } else {
                let m = if dist_alpha >= 0.5 { 1.0 } else { 0.0 };
                if detail.is_some() {
                    base[3] *= m;
                } else {
                    base[3] = m;
                }
                m
            };

            if p.glow {
                let gu = u + p.glow_x;
                let gv = v + p.glow_y;
                let glow_a = if p.distance_alpha_from_detail {
                    if let Some((dw, dh, drgba)) = detail {
                        sample_rgba_bilinear(dw, dh, drgba, gu, gv)[3]
                    } else {
                        dist_alpha
                    }
                } else {
                    sample_rgba_bilinear(bw, bh, base_rgba, gu, gv)[3]
                };
                let gfac = hlsl_smoothstep(p.glow_start, p.glow_end, glow_a);
                let glowc = [
                    p.glow_color[0] * gfac,
                    p.glow_color[1] * gfac,
                    p.glow_color[2] * gfac,
                    p.glow_alpha * gfac,
                ];
                for ch in 0..4 {
                    base[ch] = glowc[ch] + (base[ch] - glowc[ch]) * msk_used;
                }
            }

            let dst = ((y * out_w + x) * 4) as usize;
            out[dst] = (base[0].clamp(0.0, 1.0) * 255.0).round() as u8;
            out[dst + 1] = (base[1].clamp(0.0, 1.0) * 255.0).round() as u8;
            out[dst + 2] = (base[2].clamp(0.0, 1.0) * 255.0).round() as u8;
            out[dst + 3] = (base[3].clamp(0.0, 1.0) * 255.0).round() as u8;
        }
    }
    (out_w, out_h, out)
}

fn apply_refract_normal_alpha(
    w: u32,
    h: u32,
    rgba: &mut [u8],
    nw: u32,
    nh: u32,
    nm_rgba: &[u8],
) {
    if w == 0 || h == 0 || nw == 0 || nh == 0 {
        return;
    }
    let inv_w = 1.0 / w as f32;
    let inv_h = 1.0 / h as f32;
    for y in 0..h {
        let v = (y as f32 + 0.5) * inv_h;
        for x in 0..w {
            let u = (x as f32 + 0.5) * inv_w;
            let a = sample_rgba_bilinear(nw, nh, nm_rgba, u, v)[3];
            let dst = ((y * w + x) * 4 + 3) as usize;
            if dst < rgba.len() {
                rgba[dst] = (a.clamp(0.0, 1.0) * 255.0).round() as u8;
            }
        }
    }
}

fn vtf_material_path(tex: &str) -> String {
    let mut s = tex.trim().replace('\\', "/").to_ascii_lowercase();
    if let Some(stripped) = s.strip_prefix("materials/") {
        s = stripped.to_owned();
    }
    if !s.ends_with(".vtf") {
        s.push_str(".vtf");
    }
    let (norm, _) = VguiFs::normalize_virtual_path(&format!("materials/{s}"));
    norm
}

fn split_two_vmt_tokens(line: &str) -> Option<(String, String)> {
    let mut toks = Vec::with_capacity(2);
    let mut chars = line.chars().peekable();
    while let Some(&c) = chars.peek() {
        if c.is_whitespace() {
            chars.next();
            continue;
        }
        if c == '"' {
            chars.next();
            let mut s = String::new();
            for ch in chars.by_ref() {
                if ch == '"' {
                    break;
                }
                s.push(ch);
            }
            toks.push(s);
        } else {
            let mut s = String::new();
            while let Some(&ch) = chars.peek() {
                if ch.is_whitespace() || ch == '"' {
                    break;
                }
                s.push(ch);
                chars.next();
            }
            toks.push(s);
        }
        if toks.len() == 2 {
            break;
        }
    }
    if toks.len() == 2 {
        Some((toks.remove(0), toks.remove(0)))
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::{apply_refract_normal_alpha, parse_vgui_vmt};

    #[test]
    fn refract_vmt_parses_normalmap_and_transfers_alpha_mask() {
        let vmt = r#"
"Refract"
{
    <dx90
    {
        "$fallbackmaterial" "HUD/scope_sniper_ul_dx80"
    }
    "$normalmap" "HUD\scope_normal_ul"
    "$refracttinttexture" "HUD\scope_sniper_ul"
    "$translucent" "1"
}
"#;
        let parsed = parse_vgui_vmt(vmt);
        assert!(parsed.is_refract);
        assert_eq!(parsed.refract_tint_tex.as_deref(), Some("HUD\\scope_sniper_ul"));
        assert_eq!(parsed.normal_tex.as_deref(), Some("HUD\\scope_normal_ul"));

        // 2x2 tint texture starts with opaque alpha=255; 1x1 normalmap has alpha=128 (scope glass)
        let mut rgba = vec![152, 136, 103, 255, 189, 154, 90, 255, 127, 127, 127, 255, 0, 0, 0, 255];
        let nm_rgba = vec![128, 128, 254, 128];
        apply_refract_normal_alpha(2, 2, &mut rgba, 1, 1, &nm_rgba);
        for px in rgba.chunks_exact(4) {
            assert_eq!(px[3], 128, "normalmap alpha must replace tint alpha");
        }
        assert_eq!(&rgba[0..3], &[152, 136, 103], "RGB channels must remain untouched");
    }
}
