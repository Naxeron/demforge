//! From-scratch Valve VBSP v20 loader with:
//! - LZMA lump decompression
//! - `LUMP_ENTITIES` parsing (`skyname`, `sky_camera`, `light_environment`, `env_fog_controller`, static brush entities)
//! - `LUMP_NODES` / `LUMP_LEAFS` / `LUMP_LEAFFACES` / `LUMP_VISIBILITY` PVS connected-component stage partitioning
//!   (cleanly isolates multi-stage maps like `pl_patagonia` and extracts the 16x 3D Skybox!)
//! - Authentic 6-face TF2 skybox loading (`rt, bk, lf, ft, up, dn`) + per-stage `SURF_SKY` occlusion mesh
//! - Worldspawn brushes + static `func_brush`/`func_illusionary`/`func_wall` + dynamic `*N` brush submodels
//! - Terrain displacements (`LUMP_DISPINFO` + `LUMP_DISP_VERTS`) with 2-texture `WorldVertexTransition` alpha blending
//! - Map overlays (`LUMP_OVERLAYS`) clipped against target BSP faces with VRAD leaf-cube illumination
//! - Dedicated opaque, double-sided (`$nocull`), overlay, and translucent/water index ranges
//! - Shelf-packed `4096x4096` baked VRAD HDR lightmap atlas
//! - `LUMP_GAME_LUMP` (`sprp`) static props decoded via StudioMDL (`.mdl`/`.vvd`/`.dx90.vtx`)
//!   with baked VRAD 6-sided leaf ambient cube lighting (`LUMP_LEAF_AMBIENT_LIGHTING_HDR`)

use crate::mdl::{load_mdl, ParsedMdl};
use crate::vpk::{AssetStore, VmtInfo};
use crate::vtf::{
    decode_vtf, decode_vtf_cubemap, decode_vtf_linear, decode_vtf_rgbs_hdr, f32_to_f16,
    DecodedCubemap, DecodedVtf, GpuTexFormat,
};
use std::collections::HashMap;
use std::io::Cursor;
use std::path::Path;

const LUMP_ENTITIES: usize = 0;
const LUMP_PLANES: usize = 1;
const LUMP_TEXDATA: usize = 2;
const LUMP_VERTEXES: usize = 3;
const LUMP_VISIBILITY: usize = 4;
const LUMP_NODES: usize = 5;
const LUMP_TEXINFO: usize = 6;
const LUMP_FACES: usize = 7;
const LUMP_LIGHTING: usize = 8;
const LUMP_LEAFS: usize = 10;
const LUMP_EDGES: usize = 12;
const LUMP_SURFEDGES: usize = 13;
const LUMP_MODELS: usize = 14;
const LUMP_WORLDLIGHTS: usize = 15;
const LUMP_LEAFFACES: usize = 16;
const LUMP_DISPINFO: usize = 26;
const LUMP_DISP_VERTS: usize = 33;
const LUMP_GAME_LUMP: usize = 35;
const LUMP_PAKFILE: usize = 40;
const LUMP_CUBEMAPS: usize = 42;
const LUMP_TEXDATA_STRING_DATA: usize = 43;
const LUMP_TEXDATA_STRING_TABLE: usize = 44;
const LUMP_OVERLAYS: usize = 45;
const LUMP_LEAF_AMBIENT_INDEX_HDR: usize = 51;
const LUMP_LEAF_AMBIENT_INDEX: usize = 52;
const LUMP_LIGHTING_HDR: usize = 53;
const LUMP_WORLDLIGHTS_HDR: usize = 54;
const LUMP_LEAF_AMBIENT_LIGHTING_HDR: usize = 55;
const LUMP_LEAF_AMBIENT_LIGHTING: usize = 56;
const LUMP_FACES_HDR: usize = 58;

// `SURF_*` flags from `bspflags.h`
const SURF_SKY2D: i32 = 0x0002;
const SURF_SKY: i32 = 0x0004;
const SURF_TRIGGER: i32 = 0x0040;
const SURF_NODRAW: i32 = 0x0080;
const SURF_HINT: i32 = 0x0100;
const SURF_SKIP: i32 = 0x0200;

const SKY_SURF_MASK: i32 = SURF_SKY | SURF_SKY2D;
const SKIP_SURF_MASK: i32 = SURF_NODRAW | SURF_HINT | SURF_SKIP | SURF_TRIGGER;

pub const MAX_WORLD_TEXTURES: usize = 4090;
pub const MAX_CUBEMAPS: usize = 128;

/// Bit flags packed into the upper 16 bits of `WorldVertex::blend_flags`.
pub const WORLD_FLAG_ALPHATEST: u32 = 1 << 16;
pub const WORLD_FLAG_IS_PROP: u32 = 1 << 17;
pub const WORLD_FLAG_NOCULL: u32 = 1 << 18;
pub const WORLD_FLAG_SELFILLUM: u32 = 1 << 19;
pub const WORLD_FLAG_UNLIT: u32 = 1 << 20;
pub const WORLD_FLAG_WATER: u32 = 1 << 21;
pub const WORLD_FLAG_TRANSLUCENT: u32 = 1 << 22;
pub const WORLD_FLAG_OVERLAY: u32 = 1 << 23;
pub const WORLD_FLAG_ADDITIVE: u32 = 1 << 24;
pub const WORLD_FLAG_SSBUMP: u32 = 1 << 25;
pub const WORLD_FLAG_PHONG: u32 = 1 << 26;
pub const WORLD_FLAG_ENVMAP: u32 = 1 << 27;
pub const WORLD_FLAG_SCROLL: u32 = 1 << 28;
pub const WORLD_FLAG_DETAIL_SOFT: u32 = 1 << 29;
pub const WORLD_FLAG_DETAIL_ADDITIVE: u32 = 1 << 30;
pub const WORLD_FLAG_BLEND_MODULATE: u32 = 1 << 31;

const DETAIL_SCALE_LUT: [f32; 16] = [
    1.0, 1.2, 1.5, 1.9, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0, 12.0, 16.0, 0.5,
];

#[inline]
fn pack_detail_hi16(detail_slot: u32, scale: f32) -> u32 {
    if detail_slot == 0 || detail_slot > 0x0FFF {
        return 0;
    }
    let mut best_idx = 0u32;
    let mut best_err = f32::MAX;
    for (i, &s) in DETAIL_SCALE_LUT.iter().enumerate() {
        let err = (s - scale).abs();
        if err < best_err {
            best_err = err;
            best_idx = i as u32;
        }
    }
    ((detail_slot & 0x0FFF) << 16) | ((best_idx & 0xF) << 28)
}

const STAGE_INVALID: i16 = -1;
const STAGE_SKY3D: i16 = -2;

/// 64-byte cache-line-aligned vertex uploaded directly to Vulkan for single-buffer
/// bindless world + displacement + static prop + overlay + translucent rendering.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct WorldVertex {
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
    pub lm_uv: [f32; 2],
    pub color: [f32; 3],  // tint / fallback reflectivity (or baked VRAD prop/overlay cube light)
    pub tex_id: u32,      // primary bindless texture slot
    pub tex_id2: u32,     // secondary blend texture slot (displacements), 0 if unused
    pub blend_flags: u32, // low 16 bits = unorm disp blend or material alpha [0..65535], high 16 bits = WORLD_FLAG_*
}

#[derive(Debug, Clone, Copy, Default)]
pub struct IndexRange {
    pub first_index: u32,
    pub index_count: u32,
}

impl IndexRange {
    #[inline]
    pub fn is_empty(self) -> bool {
        self.index_count == 0
    }
}

/// Per-PVS-stage (or 3D skybox) draw slices inside the unified `BspWorld` index buffers.
#[derive(Debug, Clone, Copy, Default)]
pub struct StageRanges {
    pub opaque: IndexRange,
    pub nocull: IndexRange,
    pub overlays: IndexRange,
    pub translucent: IndexRange,
    pub sky_geom: IndexRange,
}

/// Local-space draw slices for a dynamic BSP brush submodel (`*1`, `*2`, ...).
#[derive(Debug, Clone, Copy, Default)]
pub struct SubmodelRanges {
    pub opaque: IndexRange,
    pub nocull: IndexRange,
    pub translucent: IndexRange,
}

/// 16x 3D Skybox camera & fog settings parsed from `sky_camera` in `LUMP_ENTITIES`.
#[derive(Debug, Clone, Copy)]
pub struct SkyCameraInfo {
    pub origin: [f32; 3],
    pub scale: f32,
    pub fog_color: [f32; 3],
    pub fog_start: f32,
    pub fog_end: f32,
    pub fog_max_density: f32,
    pub fog_enable: bool,
}

impl Default for SkyCameraInfo {
    fn default() -> Self {
        Self {
            origin: [0.0; 3],
            scale: 16.0,
            fog_color: [0.32, 0.44, 0.58],
            fog_start: 500.0,
            fog_end: 10000.0,
            fog_max_density: 0.75,
            fog_enable: true,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct BspNode {
    plane_normal: [f32; 3],
    plane_dist: f32,
    children: [i32; 2],
}

/// Baked `env_cubemap` probe position and GPU bindless cubemap index.
#[derive(Debug, Clone, Copy)]
pub struct CubemapProbe {
    pub pos: [f32; 3],
    pub slot: u32,
}

/// Static baked BSP world light (`dworldlight_t` from `LUMP_WORLDLIGHTS_HDR` / `LUMP_WORLDLIGHTS`).
#[derive(Debug, Clone, Copy)]
pub struct WorldLight {
    pub origin: [f32; 3],
    pub intensity: [f32; 3],
    pub normal: [f32; 3],
    pub ltype: i32, // 0=surface, 1=point, 2=spotlight
    pub stopdot: f32,
    pub stopdot2: f32,
    pub exponent: f32,
    pub radius: f32,
    pub const_attn: f32,
    pub lin_attn: f32,
    pub quad_attn: f32,
}

/// Compact BSP tree for O(depth ~15) point-to-leaf, PVS-stage, VRAD ambient cube, worldlights, & cubemap lookups.
#[derive(Debug, Clone, Default)]
pub struct BspTree {
    nodes: Vec<BspNode>,
    leaf_stage: Vec<i16>, // >=0 = playable stage idx, -2 = 3D skybox, -1 = solid/void
    leaf_ambient: Vec<Option<AmbientCube>>,
    pub cubemap_probes: Vec<CubemapProbe>,
    pub world_lights: Vec<WorldLight>,
}

impl BspTree {
    #[inline]
    pub fn point_leaf(&self, pos: [f32; 3]) -> Option<usize> {
        if self.nodes.is_empty() {
            return None;
        }
        let mut idx: i32 = 0;
        let mut guard = 0usize;
        while idx >= 0 {
            let n = self.nodes.get(idx as usize)?;
            let d = pos[0] * n.plane_normal[0]
                + pos[1] * n.plane_normal[1]
                + pos[2] * n.plane_normal[2]
                - n.plane_dist;
            idx = if d >= 0.0 { n.children[0] } else { n.children[1] };
            guard += 1;
            if guard > 4096 {
                return None;
            }
        }
        let leaf = (-1 - idx) as usize;
        if leaf < self.leaf_stage.len() {
            Some(leaf)
        } else {
            None
        }
    }

    /// Return the playable PVS stage index containing `pos`, or `None` if in void / 3D skybox.
    #[inline]
    pub fn stage_for_pos(&self, pos: [f32; 3]) -> Option<usize> {
        let leaf = self.point_leaf(pos)?;
        let st = self.leaf_stage[leaf];
        if st >= 0 {
            Some(st as usize)
        } else {
            None
        }
    }

    /// Fast 5-step BSP leaf solid-space visibility check between `a` and `b` so indoor/wall-occluded
    /// point/spot lamps do not bleed through solid architecture onto players or static props.
    #[inline]
    pub fn has_los(&self, a: [f32; 3], b: [f32; 3]) -> bool {
        if self.nodes.is_empty() {
            return true;
        }
        for t in [0.16f32, 0.34, 0.52, 0.70, 0.88] {
            let p = [
                a[0] + (b[0] - a[0]) * t,
                a[1] + (b[1] - a[1]) * t,
                a[2] + (b[2] - a[2]) * t,
            ];
            if self.raw_stage_for_pos(p) == STAGE_INVALID {
                return false;
            }
        }
        true
    }

    /// Evaluate nearby visible `LUMP_WORLDLIGHTS_HDR` point/spot/surface lamps into upper/lower
    /// hemisphere radiance (matching Source Engine `engine/l_studio.cpp` `Engine_WorldLightDistanceFalloff`).
    pub fn eval_world_lights_hemi(&self, pos: [f32; 3], lm_scale: f32) -> ([f32; 3], [f32; 3]) {
        if self.world_lights.is_empty() {
            return ([0.0; 3], [0.0; 3]);
        }
        let mut top = [0.0f32; 3];
        let mut bot = [0.0f32; 3];
        for wl in &self.world_lights {
            let dx = wl.origin[0] - pos[0];
            let dy = wl.origin[1] - pos[1];
            let dz = wl.origin[2] - pos[2];
            let d2 = dx * dx + dy * dy + dz * dz;
            let max_r = if wl.radius > 1.0 { wl.radius } else { 1400.0 };
            if d2 > max_r * max_r || d2 < 1e-4 {
                continue;
            }
            let dist = d2.sqrt();
            let inv_d = 1.0 / dist;
            let dir = [dx * inv_d, dy * inv_d, dz * inv_d];
            let falloff = match wl.ltype {
                0 => {
                    // emit_surface
                    let dot2 = -(dir[0] * wl.normal[0] + dir[1] * wl.normal[1] + dir[2] * wl.normal[2]);
                    if dot2 <= 0.01 {
                        continue;
                    }
                    dot2 / d2.max(1.0)
                }
                1 => {
                    // emit_point
                    let denom = (wl.const_attn + wl.lin_attn * dist + wl.quad_attn * d2).max(1.0);
                    1.0 / denom
                }
                2 => {
                    // emit_spotlight
                    let dot2 = -(dir[0] * wl.normal[0] + dir[1] * wl.normal[1] + dir[2] * wl.normal[2]);
                    if dot2 <= wl.stopdot2 {
                        continue;
                    }
                    let cone = if dot2 >= wl.stopdot {
                        1.0
                    } else {
                        ((dot2 - wl.stopdot2) / (wl.stopdot - wl.stopdot2).max(1e-4))
                            .clamp(0.0, 1.0)
                            .powf(wl.exponent.max(1.0))
                    };
                    let denom = (wl.const_attn + wl.lin_attn * dist + wl.quad_attn * d2).max(1.0);
                    cone / denom
                }
                _ => continue,
            };
            let max_c = wl.intensity[0].max(wl.intensity[1]).max(wl.intensity[2]);
            let peak = max_c * falloff * lm_scale;
            if peak < 0.015 {
                continue;
            }
            if !self.has_los(pos, wl.origin) {
                continue;
            }
            let sc = falloff * lm_scale;
            // Weight upper/lower hemisphere softly so overhead streetlamps light top & sides smoothly
            let w_top = (dir[2] * 0.45 + 0.55).clamp(0.18, 0.95);
            let w_bot = (1.0 - w_top * 0.72).clamp(0.18, 0.85);
            for k in 0..3 {
                let rad = (wl.intensity[k] * sc).min(3.0);
                top[k] += rad * w_top;
                bot[k] += rad * w_bot;
            }
        }
        (
            [top[0].min(4.0), top[1].min(4.0), top[2].min(4.0)],
            [bot[0].min(3.5), bot[1].min(3.5), bot[2].min(3.5)],
        )
    }

    /// Evaluate nearby visible `LUMP_WORLDLIGHTS_HDR` direct illumination for a surface `(pos, n)`.
    pub fn eval_world_lights_normal(
        &self,
        pos: [f32; 3],
        n: [f32; 3],
        is_nocull: bool,
        lm_scale: f32,
    ) -> [f32; 3] {
        if self.world_lights.is_empty() {
            return [0.0; 3];
        }
        let mut acc = [0.0f32; 3];
        for wl in &self.world_lights {
            let dx = wl.origin[0] - pos[0];
            let dy = wl.origin[1] - pos[1];
            let dz = wl.origin[2] - pos[2];
            let d2 = dx * dx + dy * dy + dz * dz;
            let max_r = if wl.radius > 1.0 { wl.radius } else { 1400.0 };
            if d2 > max_r * max_r || d2 < 1e-4 {
                continue;
            }
            let dist = d2.sqrt();
            let inv_d = 1.0 / dist;
            let dir = [dx * inv_d, dy * inv_d, dz * inv_d];
            let ndl_raw = dir[0] * n[0] + dir[1] * n[1] + dir[2] * n[2];
            let ndl = if is_nocull {
                ndl_raw.abs().max(0.25)
            } else {
                // Soft wrap matching Source half-Lambert prop shading
                (ndl_raw * 0.6 + 0.4).clamp(0.0, 1.0)
            };
            if ndl <= 0.005 {
                continue;
            }
            let falloff = match wl.ltype {
                0 => {
                    let dot2 = -(dir[0] * wl.normal[0] + dir[1] * wl.normal[1] + dir[2] * wl.normal[2]);
                    if dot2 <= 0.01 {
                        continue;
                    }
                    dot2 / d2.max(1.0)
                }
                1 => {
                    let denom = (wl.const_attn + wl.lin_attn * dist + wl.quad_attn * d2).max(1.0);
                    1.0 / denom
                }
                2 => {
                    let dot2 = -(dir[0] * wl.normal[0] + dir[1] * wl.normal[1] + dir[2] * wl.normal[2]);
                    if dot2 <= wl.stopdot2 {
                        continue;
                    }
                    let cone = if dot2 >= wl.stopdot {
                        1.0
                    } else {
                        ((dot2 - wl.stopdot2) / (wl.stopdot - wl.stopdot2).max(1e-4))
                            .clamp(0.0, 1.0)
                            .powf(wl.exponent.max(1.0))
                    };
                    let denom = (wl.const_attn + wl.lin_attn * dist + wl.quad_attn * d2).max(1.0);
                    cone / denom
                }
                _ => continue,
            };
            let max_c = wl.intensity[0].max(wl.intensity[1]).max(wl.intensity[2]);
            if max_c * falloff * ndl * lm_scale < 0.012 {
                continue;
            }
            if !self.has_los(pos, wl.origin) {
                continue;
            }
            let sc = falloff * ndl * lm_scale;
            for k in 0..3 {
                acc[k] += (wl.intensity[k] * sc).min(3.0);
            }
        }
        [acc[0].min(4.5), acc[1].min(4.5), acc[2].min(4.5)]
    }

    /// Sample baked VRAD 6-sided ambient lighting + nearby `LUMP_WORLDLIGHTS_HDR` lamps at `pos`,
    /// returning `(amb_top, amb_bot, sun_vis)` so dynamic players, cosmetics, weapons, and POV
    /// viewmodels blend naturally between outdoor sunlight, indoor rooms, and night streetlamps!
    pub fn sample_entity_lighting(
        &self,
        pos: [f32; 3],
        env: &BspEnvironment,
    ) -> ([f32; 3], [f32; 3], f32) {
        let cube = self
            .point_leaf(pos)
            .and_then(|l| self.leaf_ambient.get(l).copied().flatten())
            .or_else(|| {
                self.point_leaf([pos[0], pos[1], pos[2] + 32.0])
                    .and_then(|l| self.leaf_ambient.get(l).copied().flatten())
            });
        let (wl_top, wl_bot) =
            self.eval_world_lights_hemi([pos[0], pos[1], pos[2] + 18.0], 2.0);
        if let Some(c) = cube {
            let up = c.eval_mapped([0.0, 0.0, 1.0]);
            let dn = c.eval_mapped([0.0, 0.0, -1.0]);
            let sx = c.eval_mapped([1.0, 0.0, 0.0]);
            let nx = c.eval_mapped([-1.0, 0.0, 0.0]);
            let sy = c.eval_mapped([0.0, 1.0, 0.0]);
            let ny = c.eval_mapped([0.0, -1.0, 0.0]);
            let side_avg = [
                (sx[0] + nx[0] + sy[0] + ny[0]) * 0.25,
                (sx[1] + nx[1] + sy[1] + ny[1]) * 0.25,
                (sx[2] + nx[2] + sy[2] + ny[2]) * 0.25,
            ];
            let amb_top = [
                (up[0] * 0.65 + side_avg[0] * 0.35 + wl_top[0]).clamp(0.025, 4.5),
                (up[1] * 0.65 + side_avg[1] * 0.35 + wl_top[1]).clamp(0.025, 4.5),
                (up[2] * 0.65 + side_avg[2] * 0.35 + wl_top[2]).clamp(0.025, 4.5),
            ];
            let amb_bot = [
                (dn[0] * 0.70 + side_avg[0] * 0.30 + wl_bot[0]).clamp(0.02, 3.8),
                (dn[1] * 0.70 + side_avg[1] * 0.30 + wl_bot[1]).clamp(0.02, 3.8),
                (dn[2] * 0.70 + side_avg[2] * 0.30 + wl_bot[2]).clamp(0.02, 3.8),
            ];
            let sun_sample = c.eval_mapped(env.sun_dir);
            let sun_luma =
                sun_sample[0] * 0.299 + sun_sample[1] * 0.587 + sun_sample[2] * 0.114;
            let sun_vis = ((sun_luma - 0.14) / 0.75).clamp(0.10, 1.0);
            (amb_top, amb_bot, sun_vis)
        } else {
            let amb_top = [
                (env.ambient_color[0].max(0.28) + wl_top[0]).min(4.5),
                (env.ambient_color[1].max(0.32) + wl_top[1]).min(4.5),
                (env.ambient_color[2].max(0.40) + wl_top[2]).min(4.5),
            ];
            let amb_bot = [
                (amb_top[0] * 0.6 + wl_bot[0]).min(3.8),
                (amb_top[1] * 0.6 + wl_bot[1]).min(3.8),
                (amb_top[2] * 0.6 + wl_bot[2]).min(3.8),
            ];
            (amb_top, amb_bot, 0.85)
        }
    }

    /// Return the nearest baked BSP `env_cubemap` slot for `pos` (0 = default map cubemap).
    #[inline]
    pub fn nearest_cubemap(&self, pos: [f32; 3]) -> u32 {
        let mut best_slot = 0u32;
        let mut best_d2 = f32::MAX;
        for p in &self.cubemap_probes {
            let d2 = dist3_sq(pos, p.pos);
            if d2 < best_d2 {
                best_d2 = d2;
                best_slot = p.slot;
            }
        }
        best_slot
    }

    /// Fill up to `max_out` nearest baked cubemap probes to `cam_pos` as `[x, y, z, f32::from_bits(slot)]`.
    pub fn nearest_cubemap_probes(&self, cam_pos: [f32; 3], max_out: usize) -> Vec<[f32; 4]> {
        if self.cubemap_probes.is_empty() || max_out == 0 {
            return Vec::new();
        }
        let mut scored: Vec<(f32, CubemapProbe)> = self
            .cubemap_probes
            .iter()
            .map(|&p| (dist3_sq(cam_pos, p.pos), p))
            .collect();
        if scored.len() > max_out {
            scored.select_nth_unstable_by(max_out, |a, b| a.0.total_cmp(&b.0));
            scored.truncate(max_out);
        }
        scored
            .into_iter()
            .map(|(_, p)| [p.pos[0], p.pos[1], p.pos[2], f32::from_bits(p.slot)])
            .collect()
    }

    #[inline]
    fn raw_stage_for_pos(&self, pos: [f32; 3]) -> i16 {
        self.point_leaf(pos)
            .map(|l| self.leaf_stage[l])
            .unwrap_or(STAGE_INVALID)
    }
}

/// Map lighting, atmospheric fog, tonemapper, shadows, FX sprite slots, and 6-face skybox bindings.
#[derive(Debug, Clone, Copy)]
pub struct BspEnvironment {
    pub sun_dir: [f32; 3],
    pub sun_color: [f32; 3],
    pub ambient_color: [f32; 3],
    pub fog_color: [f32; 3],
    pub fog_start: f32,
    pub fog_end: f32,
    pub fog_max_density: f32,
    pub sky_tex_ids: [u32; 6], // order: rt, bk, lf, ft, up, dn
    pub sky_v_scale: [f32; 6], // 2.0 for half-height skyboxes (e.g. sky_tf2_04side), else 1.0
    pub has_skybox: bool,
    pub has_hdr_skybox: bool,
    pub has_cubemaps: bool,
    pub tonemap_exposure: f32,
    pub tonemap_bloom_scale: f32,
    pub color_lut_weight: f32,
    pub shadow_color: [f32; 3],
    /// Stock TF2 FX sprite bindless slots in `BspWorld::textures`:
    /// `[0]=softglow, [1]=largesmoke, [2]=fire_cloud, [3]=medicbeam_curl, [4]=beam_generic, [5]=starflash`
    pub fx_tex_ids: [u32; 6],
}

impl Default for BspEnvironment {
    fn default() -> Self {
        Self {
            sun_dir: norm3([0.45, 0.35, 0.82]),
            sun_color: [1.0, 0.95, 0.85],
            ambient_color: [0.36, 0.42, 0.56],
            fog_color: [0.32, 0.44, 0.58],
            fog_start: 1800.0,
            fog_end: 11000.0,
            fog_max_density: 0.45,
            sky_tex_ids: [0; 6],
            sky_v_scale: [1.0; 6],
            has_skybox: false,
            has_hdr_skybox: false,
            has_cubemaps: false,
            tonemap_exposure: 0.88,
            tonemap_bloom_scale: 0.50,
            color_lut_weight: 0.0,
            shadow_color: [0.14, 0.16, 0.22],
            fx_tex_ids: [0; 6],
        }
    }
}

/// Complete GPU-ready map mesh + 3D skybox + per-PVS-stage ranges + submodels + textures + HDR lightmap + cubemaps + LUT.
pub struct BspWorld {
    pub vertices: Vec<WorldVertex>,
    pub indices: Vec<u32>,
    pub sky_vertices: Vec<[f32; 3]>,
    pub sky_indices: Vec<u32>,
    pub stages: Vec<StageRanges>,
    pub sky3d: StageRanges,
    pub sky_camera: Option<SkyCameraInfo>,
    pub submodels: Vec<SubmodelRanges>,
    pub bsp_tree: BspTree,
    pub textures: Vec<DecodedVtf>,
    pub cubemaps: Vec<DecodedCubemap>,
    pub lightmap_width: u32,
    pub lightmap_height: u32,
    /// Linear HDR lightmap atlas (`R16G16B16A16_SFLOAT`, 4 × `u16` per texel).
    pub lightmap_rgba16f: Vec<u16>,
    /// Optional 32×32×32 RGBA8 3D color-correction LUT loaded from map `color_correction` `.raw` file.
    pub color_lut_rgba: Option<Vec<u8>>,
    pub env: BspEnvironment,
    pub bounds_min: [f32; 3],
    pub bounds_max: [f32; 3],
    pub brush_faces: usize,
    pub disp_faces: usize,
    pub static_props: usize,
    pub overlay_count: usize,
    pub missing_textures: Vec<String>,
}

impl BspWorld {
    /// Minimal placeholder world for instant GUI startup before a demo/map is opened,
    /// or for entity-only preview when a demo's `.bsp` is not installed locally.
    pub fn empty() -> Self {
        let one_f16 = f32_to_f16(1.0);
        Self {
            vertices: Vec::new(),
            indices: Vec::new(),
            sky_vertices: Vec::new(),
            sky_indices: Vec::new(),
            stages: vec![StageRanges::default()],
            sky3d: StageRanges::default(),
            sky_camera: None,
            submodels: Vec::new(),
            bsp_tree: BspTree::default(),
            textures: vec![DecodedVtf::solid_rgba8(1, 1, vec![255, 255, 255, 255], true)],
            cubemaps: vec![fallback_cubemap()],
            lightmap_width: 1,
            lightmap_height: 1,
            lightmap_rgba16f: vec![one_f16, one_f16, one_f16, one_f16],
            color_lut_rgba: None,
            env: BspEnvironment::default(),
            bounds_min: [-512.0; 3],
            bounds_max: [512.0; 3],
            brush_faces: 0,
            disp_faces: 0,
            static_props: 0,
            overlay_count: 0,
            missing_textures: Vec::new(),
        }
    }
}

#[derive(Clone, Copy)]
struct Plane {
    normal: [f32; 3],
    dist: f32,
}

#[derive(Clone, Copy)]
struct LumpDir {
    ofs: usize,
    len: usize,
}

#[derive(Clone, Copy)]
struct TexInfo {
    tex_vecs: [[f32; 4]; 2],
    lm_vecs: [[f32; 4]; 2],
    flags: i32,
    texdata: i32,
}

#[derive(Clone, Copy)]
struct TexData {
    reflectivity: [f32; 3],
    name_table_id: i32,
    width: i32,
    height: i32,
}

#[derive(Clone, Copy)]
struct Face {
    planenum: u16,
    side: u8,
    firstedge: i32,
    numedges: i16,
    texinfo: i16,
    dispinfo: i16,
    lightofs: i32,
    lm_mins: [i32; 2],
    lm_size: [i32; 2],
}

#[derive(Clone, Copy)]
struct BspModel {
    mins: [f32; 3],
    maxs: [f32; 3],
    first_face: usize,
    num_faces: usize,
}

#[derive(Clone, Copy)]
struct DispInfo {
    start_pos: [f32; 3],
    disp_vert_start: i32,
    power: i32,
    map_face: u16,
}

#[derive(Clone, Copy)]
struct DispVert {
    vec: [f32; 3],
    dist: f32,
    alpha: f32,
}

#[derive(Clone, Copy)]
struct ResolvedTex {
    slot: u32,
    slot2: u32,
    tint: [f32; 3],
    alpha: f32,
    flags: u32, // WORLD_FLAG_*
    bucket: BucketKind,
    skip: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BucketKind {
    Opaque,
    NoCull,
    Translucent,
}

#[derive(Default)]
struct StageIndexBuckets {
    opaque: Vec<u32>,
    nocull: Vec<u32>,
    overlays: Vec<u32>,
    translucent: Vec<u32>,
    sky_geom: Vec<u32>,
}

impl StageIndexBuckets {
    #[inline]
    fn bucket_mut(&mut self, kind: BucketKind) -> &mut Vec<u32> {
        match kind {
            BucketKind::Opaque => &mut self.opaque,
            BucketKind::NoCull => &mut self.nocull,
            BucketKind::Translucent => &mut self.translucent,
        }
    }
}

struct BrushEntityInstance {
    model_idx: usize,
    origin: [f32; 3],
    angles: [f32; 3],
}

struct ParsedEntities {
    skyname: String,
    env: BspEnvironment,
    sky_cameras: Vec<(String, SkyCameraInfo)>,
    brush_entities: Vec<BrushEntityInstance>,
    color_lut_file: Option<(String, f32)>,
}

/// 6-sided VRAD ambient light cube decoded to linear HDR RGB (`+X, -X, +Y, -Y, +Z, -Z`).
#[derive(Debug, Clone, Copy)]
pub struct AmbientCube {
    faces: [[f32; 3]; 6],
}

impl AmbientCube {
    fn eval(&self, n: [f32; 3]) -> [f32; 3] {
        let nx2 = n[0] * n[0];
        let ny2 = n[1] * n[1];
        let nz2 = n[2] * n[2];
        let fx = if n[0] >= 0.0 { self.faces[0] } else { self.faces[1] };
        let fy = if n[1] >= 0.0 { self.faces[2] } else { self.faces[3] };
        let fz = if n[2] >= 0.0 { self.faces[4] } else { self.faces[5] };
        [
            nx2 * fx[0] + ny2 * fy[0] + nz2 * fz[0],
            nx2 * fx[1] + ny2 * fy[1] + nz2 * fz[1],
            nx2 * fx[2] + ny2 * fy[2] + nz2 * fz[2],
        ]
    }

    /// True linear HDR evaluation calibrated to Source Engine `ColorRGBExp32ToVector` scale
    /// (without over-boosting sky ambient blue on outdoor/3D-skybox cards).
    fn eval_mapped(&self, n: [f32; 3]) -> [f32; 3] {
        let raw_l = self.eval(n);
        [
            (raw_l[0] * 1.15).clamp(0.015, 8.0),
            (raw_l[1] * 1.15).clamp(0.015, 8.0),
            (raw_l[2] * 1.15).clamp(0.015, 8.0),
        ]
    }
}

/// Simple shelf-packer for baked VRAD linear HDR lightmap patches (`R16G16B16A16_SFLOAT`) with 1px clamped borders.
struct LightmapAtlas {
    width: u32,
    height: u32,
    pixels: Vec<u16>,
    scale: f32, // 1.0 for HDR lightmaps, 2.0 for SDR-only lightmaps
    cur_x: u32,
    cur_y: u32,
    row_h: u32,
}

impl LightmapAtlas {
    fn new(width: u32, height: u32, scale: f32) -> Self {
        let def_f16 = f32_to_f16(0.55);
        let one_f16 = f32_to_f16(1.0);
        let mut pixels = vec![def_f16; (width * height * 4) as usize];
        // Neutral fallback 4x4 texel block at (0..4, 0..4)
        let fb = f32_to_f16(0.75);
        for y in 0..4 {
            for x in 0..4 {
                let idx = ((y * width + x) * 4) as usize;
                pixels[idx] = fb;
                pixels[idx + 1] = fb;
                pixels[idx + 2] = fb;
                pixels[idx + 3] = one_f16;
            }
        }
        Self {
            width,
            height,
            pixels,
            scale,
            cur_x: 6,
            cur_y: 0,
            row_h: 6,
        }
    }

    fn pack_patch(
        &mut self,
        lighting: &[u8],
        lightofs: i32,
        lw: u32,
        lh: u32,
    ) -> Option<(f32, f32, f32, f32)> {
        if lightofs < 0 || lw == 0 || lh == 0 || lw > 256 || lh > 256 {
            return None;
        }
        let start = lightofs as usize;
        let needed = (lw as usize) * (lh as usize) * 4;
        if start + needed > lighting.len() {
            return None;
        }

        let pw = lw + 2;
        let ph = lh + 2;
        if self.cur_x + pw > self.width {
            self.cur_x = 0;
            self.cur_y += self.row_h;
            self.row_h = 0;
        }
        if self.cur_y + ph > self.height {
            return None;
        }
        let ox = self.cur_x;
        let oy = self.cur_y;
        self.cur_x += pw;
        self.row_h = self.row_h.max(ph);

        let sc = self.scale;
        let one_f16 = f32_to_f16(1.0);
        let sample = |lx: i32, ly: i32| -> [u16; 4] {
            let cx = lx.clamp(0, lw as i32 - 1) as usize;
            let cy = ly.clamp(0, lh as i32 - 1) as usize;
            let off = start + (cy * lw as usize + cx) * 4;
            let rgb = decode_rgbexp32(&lighting[off..off + 4]);
            [
                f32_to_f16((rgb[0] * sc).clamp(0.0, 32.0)),
                f32_to_f16((rgb[1] * sc).clamp(0.0, 32.0)),
                f32_to_f16((rgb[2] * sc).clamp(0.0, 32.0)),
                one_f16,
            ]
        };

        for py in 0..ph {
            let ly = py as i32 - 1;
            for px in 0..pw {
                let lx = px as i32 - 1;
                let dst = (((oy + py) * self.width + (ox + px)) * 4) as usize;
                self.pixels[dst..dst + 4].copy_from_slice(&sample(lx, ly));
            }
        }

        let inv_w = 1.0 / self.width as f32;
        let inv_h = 1.0 / self.height as f32;
        Some((
            (ox + 1) as f32 * inv_w,
            (oy + 1) as f32 * inv_h,
            lw as f32 * inv_w,
            lh as f32 * inv_h,
        ))
    }

    /// Trim unused trailing rows (rounded to 64px) and return `(final_height, v_uv_scale)`.
    fn trim_unused_rows(&mut self) -> (u32, f32) {
        let used = ((self.cur_y + self.row_h + 63) & !63).clamp(64, self.height);
        let v_scale = self.height as f32 / used as f32;
        self.pixels.truncate((self.width * used * 4) as usize);
        self.height = used;
        (used, v_scale)
    }
}

/// Load a TF2 `.bsp` map with PVS stage separation, 16x 3D skybox, overlays, translucent/water pass,
/// dynamic submodels, displacements, and static props.
pub fn load_bsp(bsp_path: &Path, tf_dir: &Path) -> Result<BspWorld, String> {
    let file = std::fs::read(bsp_path).map_err(|e| format!("read {}: {e}", bsp_path.display()))?;
    if file.len() < 1036 || &file[0..4] != b"VBSP" {
        return Err(format!("{} is not a VBSP file", bsp_path.display()));
    }
    let version = i32::from_le_bytes(file[4..8].try_into().unwrap());
    if !(19..=21).contains(&version) {
        return Err(format!("unsupported VBSP version {version}"));
    }

    let mut lumps = [LumpDir { ofs: 0, len: 0 }; 64];
    for i in 0..64 {
        let base = 8 + i * 16;
        lumps[i] = LumpDir {
            ofs: u32::from_le_bytes(file[base..base + 4].try_into().unwrap()) as usize,
            len: u32::from_le_bytes(file[base + 4..base + 8].try_into().unwrap()) as usize,
        };
    }

    let read_lump = |idx: usize| -> Result<Vec<u8>, String> {
        let l = lumps[idx];
        if l.len == 0 {
            return Ok(Vec::new());
        }
        if l.ofs + l.len > file.len() {
            return Err(format!("lump {idx} out of bounds"));
        }
        let raw = &file[l.ofs..l.ofs + l.len];
        if raw.len() >= 17 && &raw[0..4] == b"LZMA" {
            decompress_valve_lzma(raw)
        } else {
            Ok(raw.to_vec())
        }
    };

    // Mount embedded pakfile + TF2 VPKs
    let pak_bytes = {
        let l = lumps[LUMP_PAKFILE];
        if l.len > 0 && l.ofs + l.len <= file.len() {
            Some(file[l.ofs..l.ofs + l.len].to_vec())
        } else {
            None
        }
    };
    let assets = AssetStore::open_tf2(tf_dir, pak_bytes);

    // Parse LUMP_ENTITIES for skybox, sky_camera, sun/ambient, fog, and static brush entities
    let ents_raw = read_lump(LUMP_ENTITIES).unwrap_or_default();
    let mut parsed_ents = parse_entities(&ents_raw);

    // Parse core geometry lumps
    let planes_raw = read_lump(LUMP_PLANES)?;
    let planes: Vec<Plane> = planes_raw
        .chunks_exact(20)
        .map(|c| Plane {
            normal: [f32_le(c, 0), f32_le(c, 4), f32_le(c, 8)],
            dist: f32_le(c, 12),
        })
        .collect();

    let verts_raw = read_lump(LUMP_VERTEXES)?;
    let verts: Vec<[f32; 3]> = verts_raw
        .chunks_exact(12)
        .map(|c| [f32_le(c, 0), f32_le(c, 4), f32_le(c, 8)])
        .collect();

    let edges_raw = read_lump(LUMP_EDGES)?;
    let edges: Vec<[u16; 2]> = edges_raw
        .chunks_exact(4)
        .map(|c| [u16_le(c, 0), u16_le(c, 2)])
        .collect();

    let surfedges_raw = read_lump(LUMP_SURFEDGES)?;
    let surfedges: Vec<i32> = surfedges_raw
        .chunks_exact(4)
        .map(|c| i32_le(c, 0))
        .collect();

    let texinfo_raw = read_lump(LUMP_TEXINFO)?;
    let texinfos: Vec<TexInfo> = texinfo_raw
        .chunks_exact(72)
        .map(|c| TexInfo {
            tex_vecs: [
                [f32_le(c, 0), f32_le(c, 4), f32_le(c, 8), f32_le(c, 12)],
                [f32_le(c, 16), f32_le(c, 20), f32_le(c, 24), f32_le(c, 28)],
            ],
            lm_vecs: [
                [f32_le(c, 32), f32_le(c, 36), f32_le(c, 40), f32_le(c, 44)],
                [f32_le(c, 48), f32_le(c, 52), f32_le(c, 56), f32_le(c, 60)],
            ],
            flags: i32_le(c, 64),
            texdata: i32_le(c, 68),
        })
        .collect();

    let texdata_raw = read_lump(LUMP_TEXDATA)?;
    let texdatas: Vec<TexData> = texdata_raw
        .chunks_exact(32)
        .map(|c| TexData {
            reflectivity: [f32_le(c, 0), f32_le(c, 4), f32_le(c, 8)],
            name_table_id: i32_le(c, 12),
            width: i32_le(c, 16).max(1),
            height: i32_le(c, 20).max(1),
        })
        .collect();

    let str_data = read_lump(LUMP_TEXDATA_STRING_DATA)?;
    let str_table_raw = read_lump(LUMP_TEXDATA_STRING_TABLE)?;
    let str_table: Vec<usize> = str_table_raw
        .chunks_exact(4)
        .map(|c| i32_le(c, 0).max(0) as usize)
        .collect();

    let tex_name = |td: &TexData| -> String {
        let Some(&off) = str_table.get(td.name_table_id as usize) else {
            return String::new();
        };
        if off >= str_data.len() {
            return String::new();
        }
        let end = str_data[off..]
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(str_data.len() - off);
        String::from_utf8_lossy(&str_data[off..off + end]).into_owned()
    };

    // Prefer HDR faces + lighting when present
    let (faces_raw, lighting_raw, is_hdr_lighting) =
        if lumps[LUMP_FACES_HDR].len > 0 && lumps[LUMP_LIGHTING_HDR].len > 0 {
            (read_lump(LUMP_FACES_HDR)?, read_lump(LUMP_LIGHTING_HDR)?, true)
        } else {
            (read_lump(LUMP_FACES)?, read_lump(LUMP_LIGHTING)?, false)
        };

    let faces: Vec<Face> = faces_raw
        .chunks_exact(56)
        .map(|c| Face {
            planenum: u16_le(c, 0),
            side: c[2],
            firstedge: i32_le(c, 4),
            numedges: i16_le(c, 8),
            texinfo: i16_le(c, 10),
            dispinfo: i16_le(c, 12),
            lightofs: i32_le(c, 20),
            lm_mins: [i32_le(c, 28), i32_le(c, 32)],
            lm_size: [i32_le(c, 36), i32_le(c, 40)],
        })
        .collect();

    let models_raw = read_lump(LUMP_MODELS)?;
    let bsp_models: Vec<BspModel> = models_raw
        .chunks_exact(48)
        .map(|c| BspModel {
            mins: [f32_le(c, 0), f32_le(c, 4), f32_le(c, 8)],
            maxs: [f32_le(c, 12), f32_le(c, 16), f32_le(c, 20)],
            first_face: i32_le(c, 40).max(0) as usize,
            num_faces: i32_le(c, 44).max(0) as usize,
        })
        .collect();

    let world_face_range = bsp_models
        .first()
        .map(|m| m.first_face..(m.first_face + m.num_faces).min(faces.len()))
        .unwrap_or(0..faces.len());

    // Build BSP tree + PVS connected-component stages + 3D skybox partitioning!
    let nodes_raw = read_lump(LUMP_NODES).unwrap_or_default();
    let leaves_raw = read_lump(LUMP_LEAFS).unwrap_or_default();
    let leaffaces_raw = read_lump(LUMP_LEAFFACES).unwrap_or_default();
    let vis_raw = read_lump(LUMP_VISIBILITY).unwrap_or_default();

    let (mut bsp_tree, num_stages, face_stage, primary_sky_camera) = build_pvs_stages(
        &planes,
        &nodes_raw,
        &leaves_raw,
        &leaffaces_raw,
        &vis_raw,
        faces.len(),
        &parsed_ents.sky_cameras,
    );
    // Load static point/spot/surface world lights (`LUMP_WORLDLIGHTS_HDR` / `LUMP_WORLDLIGHTS`)
    bsp_tree.world_lights = load_world_lights(&read_lump, &lumps);

    // Parse displacements (`ddispinfo_t` = 176B, `CDispVert` = 20B including blend alpha!)
    let disp_raw = read_lump(LUMP_DISPINFO)?;
    let dispinfos: Vec<DispInfo> = disp_raw
        .chunks_exact(176)
        .map(|c| DispInfo {
            start_pos: [f32_le(c, 0), f32_le(c, 4), f32_le(c, 8)],
            disp_vert_start: i32_le(c, 12),
            power: i32_le(c, 20),
            map_face: u16_le(c, 36),
        })
        .collect();

    let disp_verts_raw = read_lump(LUMP_DISP_VERTS)?;
    let disp_verts: Vec<DispVert> = disp_verts_raw
        .chunks_exact(20)
        .map(|c| DispVert {
            vec: [f32_le(c, 0), f32_le(c, 4), f32_le(c, 8)],
            dist: f32_le(c, 12),
            alpha: (f32_le(c, 16) / 255.0).clamp(0.0, 1.0),
        })
        .collect();

    // Parse VRAD leaf ambient light cubes for authentic indoor/outdoor static prop & overlay lighting!
    let leaf_ambient = load_leaf_ambient_cubes(&read_lump, &lumps);

    // Deduplicated bindless texture pool (slot 0 = 4x4 white fallback)
    let mut textures: Vec<DecodedVtf> = vec![DecodedVtf::solid_rgba8(
        4,
        4,
        vec![255u8; 4 * 4 * 4],
        true,
    )];
    let mut vtf_cache: HashMap<String, u32> = HashMap::with_capacity(512);
    let mut vmt_cache: HashMap<String, VmtInfo> = HashMap::with_capacity(512);
    let mut missing_textures: Vec<String> = Vec::new();

    // Load 6-face TF2 skybox (`rt, bk, lf, ft, up, dn`) into bindless pool
    if !parsed_ents.skyname.is_empty() {
        load_skybox_faces(
            &assets,
            &parsed_ents.skyname,
            &mut textures,
            &mut vtf_cache,
            &mut parsed_ents.env,
        );
    }

    // Load stock TF2 FX sprites into bindless pool for authentic combat particles & beams!
    load_fx_sprites(&assets, &mut textures, &mut vtf_cache, &mut parsed_ents.env);

    // Load baked BSP `env_cubemap` HDR/SDR cubemaps from LUMP_CUBEMAPS + pakfile!
    let cubemaps_raw = read_lump(LUMP_CUBEMAPS).unwrap_or_default();
    let map_stem = bsp_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let (cubemaps, cubemap_probes, has_real_cubemaps) =
        load_bsp_cubemaps(&assets, &map_stem, &cubemaps_raw);
    parsed_ents.env.has_cubemaps = has_real_cubemaps;

    // Load optional map `color_correction` 32x32x32 `.raw` 3D LUT!
    let color_lut_rgba = parsed_ents.color_lut_file.as_ref().and_then(|(path, weight)| {
        let raw = assets.read_file(path)?;
        if raw.len() == 32 * 32 * 32 * 3 {
            let mut rgba = Vec::with_capacity(32 * 32 * 32 * 4);
            for rgb in raw.chunks_exact(3) {
                rgba.extend_from_slice(&[rgb[0], rgb[1], rgb[2], 255]);
            }
            parsed_ents.env.color_lut_weight = *weight;
            Some(rgba)
        } else {
            None
        }
    });

    let mut texdata_to_slot: HashMap<i32, ResolvedTex> = HashMap::new();

    let mut resolve_texdata = |td_idx: i32| -> ResolvedTex {
        if let Some(&cached) = texdata_to_slot.get(&td_idx) {
            return cached;
        }
        let Some(td) = texdatas.get(td_idx as usize) else {
            return ResolvedTex {
                slot: 0,
                slot2: 0,
                tint: [0.7, 0.7, 0.7],
                alpha: 1.0,
                flags: 0,
                bucket: BucketKind::Opaque,
                skip: false,
            };
        };
        let name = tex_name(td);
        let lower = name.to_ascii_lowercase();
        let skip = lower.starts_with("tools/")
            || lower.contains("toolsnodraw")
            || lower.contains("toolsskybox")
            || lower.contains("toolsclip")
            || lower.contains("toolsplayerclip")
            || lower.contains("toolsinvisible")
            || lower.contains("toolstrigger")
            || lower.contains("toolsareaportal")
            || lower.contains("toolsoccluder")
            || lower.contains("toolsblockbullets")
            || lower.contains("toolsblack")
            || lower.contains("toolsfog");
        if skip {
            let entry = ResolvedTex {
                slot: 0,
                slot2: 0,
                tint: [1.0, 1.0, 1.0],
                alpha: 1.0,
                flags: 0,
                bucket: BucketKind::Opaque,
                skip: true,
            };
            texdata_to_slot.insert(td_idx, entry);
            return entry;
        }

        let vmt = vmt_cache
            .entry(lower.clone())
            .or_insert_with(|| assets.resolve_vmt(&name))
            .clone();

        let albedo_slot = vmt
            .basetexture
            .as_deref()
            .and_then(|p| load_vtf_cached(&assets, p, &mut textures, &mut vtf_cache))
            .unwrap_or(0);
        let bump_slot = if albedo_slot != 0 && !vmt.is_water {
            vmt.bumpmap
                .as_deref()
                .and_then(|p| load_vtf_linear_cached(&assets, p, &mut textures, &mut vtf_cache))
                .unwrap_or(0)
        } else {
            0
        };
        let slot = (albedo_slot & 0xFFFF) | ((bump_slot & 0xFFFF) << 16);
        let albedo2_slot = vmt
            .basetexture2
            .as_deref()
            .and_then(|p| load_vtf_cached(&assets, p, &mut textures, &mut vtf_cache))
            .unwrap_or(0);
        // On 2-texture displacements, prefer Valve `$blendmodulatetexture` (R=range, G=midpoint)
        // for crisp painterly grass/dirt/rock borders; otherwise pack `$detail` grain!
        let blend_mod_slot = if albedo2_slot != 0 {
            vmt.blendmodulatetexture
                .as_deref()
                .and_then(|p| load_vtf_linear_cached(&assets, p, &mut textures, &mut vtf_cache))
                .unwrap_or(0)
        } else {
            0
        };
        let detail_slot =
            if blend_mod_slot == 0 && albedo_slot != 0 && !vmt.is_water && vmt.detail_blend_factor > 0.02 {
                vmt.detail
                    .as_deref()
                    .and_then(|p| load_vtf_linear_cached(&assets, p, &mut textures, &mut vtf_cache))
                    .unwrap_or(0)
            } else {
                0
            };
        let slot2 = if blend_mod_slot != 0 {
            (albedo2_slot & 0xFFFF) | ((blend_mod_slot & 0xFFFF) << 16)
        } else {
            (albedo2_slot & 0xFFFF) | pack_detail_hi16(detail_slot, vmt.detail_scale)
        };

        if albedo_slot == 0 && !vmt.is_water && !vmt.is_refract {
            missing_textures.push(name);
        }

        let refl = [
            td.reflectivity[0].clamp(0.15, 1.0).powf(1.0 / 2.2),
            td.reflectivity[1].clamp(0.15, 1.0).powf(1.0 / 2.2),
            td.reflectivity[2].clamp(0.15, 1.0).powf(1.0 / 2.2),
        ];
        let tint = if vmt.is_water {
            vmt.color_tint
        } else if vmt.is_refract && albedo_slot == 0 {
            [0.65, 0.78, 0.85]
        } else if albedo_slot == 0 {
            refl
        } else {
            vmt.color_tint
        };

        let mut flags = 0u32;
        if vmt.alphatest {
            flags |= WORLD_FLAG_ALPHATEST;
        }
        if vmt.nocull {
            flags |= WORLD_FLAG_NOCULL;
        }
        if vmt.selfillum {
            flags |= WORLD_FLAG_SELFILLUM;
        }
        if vmt.unlit {
            flags |= WORLD_FLAG_UNLIT;
        }
        if vmt.is_water {
            flags |= WORLD_FLAG_WATER | WORLD_FLAG_TRANSLUCENT;
        }
        if vmt.translucent || vmt.is_refract || vmt.decal_modulate {
            flags |= WORLD_FLAG_TRANSLUCENT;
        }
        if vmt.additive || vmt.decal_modulate {
            flags |= WORLD_FLAG_ADDITIVE | WORLD_FLAG_TRANSLUCENT;
        }
        if vmt.ssbump {
            flags |= WORLD_FLAG_SSBUMP;
        }
        if vmt.phong {
            flags |= WORLD_FLAG_PHONG;
        }
        if vmt.envmap {
            flags |= WORLD_FLAG_ENVMAP;
        }
        if vmt.has_scroll {
            flags |= WORLD_FLAG_SCROLL;
        }
        if blend_mod_slot != 0 {
            flags |= WORLD_FLAG_BLEND_MODULATE;
        } else if detail_slot != 0 {
            if vmt.detail_blend_factor < 0.70 {
                flags |= WORLD_FLAG_DETAIL_SOFT;
            }
            if vmt.detail_blend_mode == 1 {
                flags |= WORLD_FLAG_DETAIL_ADDITIVE;
            }
        }

        let alpha = if vmt.is_water {
            0.78
        } else if vmt.decal_modulate {
            0.22
        } else if vmt.is_refract && albedo_slot == 0 {
            0.30
        } else {
            vmt.alpha
        };

        let bucket = if vmt.translucent
            || vmt.is_water
            || vmt.is_refract
            || vmt.additive
            || vmt.decal_modulate
        {
            BucketKind::Translucent
        } else if vmt.nocull {
            BucketKind::NoCull
        } else {
            BucketKind::Opaque
        };

        let entry = ResolvedTex {
            slot,
            slot2,
            tint,
            alpha,
            flags,
            bucket,
            skip: false,
        };
        texdata_to_slot.insert(td_idx, entry);
        entry
    };

    // Source Engine applies `cOverbright = 2.0` to linear VRAD HDR lightmaps (and 4.0 to SDR-only lightmaps).
    let lm_scale = if is_hdr_lighting { 2.0 } else { 3.5 };
    let mut atlas = LightmapAtlas::new(4096, 4096, lm_scale);
    let mut vertices: Vec<WorldVertex> = Vec::with_capacity(faces.len() * 6);
    let mut sky_vertices: Vec<[f32; 3]> = Vec::with_capacity(2048);
    let mut stage_buckets: Vec<StageIndexBuckets> =
        (0..num_stages.max(1)).map(|_| StageIndexBuckets::default()).collect();
    let mut sky3d_buckets = StageIndexBuckets::default();

    let mut bounds_min = [f32::MAX; 3];
    let mut bounds_max = [f32::MIN; 3];
    let mut brush_faces = 0usize;
    let mut disp_faces = 0usize;

    let mut update_bounds = |p: [f32; 3], st: i16| {
        if st == STAGE_SKY3D {
            return;
        }
        for k in 0..3 {
            bounds_min[k] = bounds_min[k].min(p[k]);
            bounds_max[k] = bounds_max[k].max(p[k]);
        }
    };

    // Helper: push a brush face into an explicit target bucket (for worldspawn, static brush ents, or submodels)
    let mut emit_brush_face_into = |face: Face,
                                    rot: Option<[[f32; 3]; 3]>,
                                    offset: [f32; 3],
                                    st: i16,
                                    collect_sky: bool,
                                    out_opaque: &mut Vec<u32>,
                                    out_nocull: &mut Vec<u32>,
                                    out_translucent: &mut Vec<u32>,
                                    out_sky: Option<&mut Vec<u32>>| {
        if face.dispinfo >= 0 || face.numedges < 3 {
            return;
        }
        let Some(ti) = texinfos.get(face.texinfo as usize) else {
            return;
        };

        // Emit SURF_SKY / SURF_SKY2D into per-stage sky occlusion mesh (skipped inside sky3d itself!)
        if (ti.flags & SKY_SURF_MASK) != 0 {
            if collect_sky && st != STAGE_SKY3D {
                if let Some(sky_idx) = out_sky {
                    let base_v = sky_vertices.len() as u32;
                    let mut pv = 0u32;
                    for ei in 0..face.numedges as usize {
                        let Some(&se) = surfedges.get(face.firstedge as usize + ei) else {
                            break;
                        };
                        let v_idx = if se >= 0 {
                            edges.get(se as usize).map(|e| e[0])
                        } else {
                            edges.get((-se) as usize).map(|e| e[1])
                        };
                        let Some(&pos) = v_idx.and_then(|vi| verts.get(vi as usize)) else {
                            break;
                        };
                        sky_vertices.push(pos);
                        pv += 1;
                    }
                    if pv >= 3 {
                        for k in 1..(pv - 1) {
                            sky_idx.push(base_v);
                            sky_idx.push(base_v + k);
                            sky_idx.push(base_v + k + 1);
                        }
                    }
                }
            }
            return;
        }

        if (ti.flags & SKIP_SURF_MASK) != 0 {
            return;
        }
        let Some(td) = texdatas.get(ti.texdata as usize) else {
            return;
        };
        let rt = resolve_texdata(ti.texdata);
        if rt.skip {
            return;
        }

        let mut normal = planes
            .get(face.planenum as usize)
            .map(|p| p.normal)
            .unwrap_or([0.0, 0.0, 1.0]);
        if face.side != 0 {
            normal = [-normal[0], -normal[1], -normal[2]];
        }
        let world_normal = if let Some(m) = rot {
            norm3(mul_mat3(m, normal))
        } else {
            normal
        };

        let lw = (face.lm_size[0] + 1).max(0) as u32;
        let lh = (face.lm_size[1] + 1).max(0) as u32;
        let lm_rect = atlas.pack_patch(&lighting_raw, face.lightofs, lw, lh);
        let alpha16 = (rt.alpha.clamp(0.0, 1.0) * 65535.0).round() as u32;
        let brush_flags = rt.flags & !WORLD_FLAG_BLEND_MODULATE;
        let blend_flags = brush_flags | (alpha16 & 0xffff);
        let brush_tex_id2 = if (rt.flags & WORLD_FLAG_BLEND_MODULATE) != 0 {
            0
        } else {
            rt.slot2 & 0xFFFF_0000
        };

        let base_v = vertices.len() as u32;
        let mut poly_verts = 0u32;
        for ei in 0..face.numedges as usize {
            let Some(&se) = surfedges.get(face.firstedge as usize + ei) else {
                break;
            };
            let v_idx = if se >= 0 {
                edges.get(se as usize).map(|e| e[0])
            } else {
                edges.get((-se) as usize).map(|e| e[1])
            };
            let Some(&local_pos) = v_idx.and_then(|vi| verts.get(vi as usize)) else {
                break;
            };

            let u = dot4(local_pos, ti.tex_vecs[0]) / td.width as f32;
            let v = dot4(local_pos, ti.tex_vecs[1]) / td.height as f32;

            let lm_uv = if let Some((u0, v0, us, vs)) = lm_rect {
                let lu =
                    (dot4(local_pos, ti.lm_vecs[0]) - face.lm_mins[0] as f32 + 0.5) / lw as f32;
                let lv =
                    (dot4(local_pos, ti.lm_vecs[1]) - face.lm_mins[1] as f32 + 0.5) / lh as f32;
                [u0 + lu.clamp(0.0, 1.0) * us, v0 + lv.clamp(0.0, 1.0) * vs]
            } else {
                [2.0 / atlas.width as f32, 2.0 / atlas.height as f32]
            };

            let pos = if let Some(m) = rot {
                let rp = mul_mat3(m, local_pos);
                [rp[0] + offset[0], rp[1] + offset[1], rp[2] + offset[2]]
            } else {
                [
                    local_pos[0] + offset[0],
                    local_pos[1] + offset[1],
                    local_pos[2] + offset[2],
                ]
            };
            update_bounds(pos, st);

            vertices.push(WorldVertex {
                pos,
                normal: world_normal,
                uv: [u, v],
                lm_uv,
                color: rt.tint,
                tex_id: rt.slot,
                tex_id2: brush_tex_id2,
                blend_flags,
            });
            poly_verts += 1;
        }

        if poly_verts >= 3 {
            let dst = match rt.bucket {
                BucketKind::Opaque => out_opaque,
                BucketKind::NoCull => out_nocull,
                BucketKind::Translucent => out_translucent,
            };
            for k in 1..(poly_verts - 1) {
                dst.push(base_v);
                dst.push(base_v + k);
                dst.push(base_v + k + 1);
            }
            brush_faces += 1;
        }
    };

    // 1. Worldspawn brush faces (`models[0]`) partitioned by PVS stage + 3D skybox!
    for fi in world_face_range {
        let st = face_stage.get(fi).copied().unwrap_or(0);
        let b = if st == STAGE_SKY3D {
            &mut sky3d_buckets
        } else {
            let idx = if st >= 0 && (st as usize) < stage_buckets.len() {
                st as usize
            } else {
                0
            };
            &mut stage_buckets[idx]
        };
        emit_brush_face_into(
            faces[fi],
            None,
            [0.0; 3],
            st,
            true,
            &mut b.opaque,
            &mut b.nocull,
            &mut b.translucent,
            Some(&mut b.sky_geom),
        );
    }

    // 2. Static brush entities (`func_brush`, `func_illusionary`, `func_wall`, `func_breakable`)
    let sb_len = stage_buckets.len();
    for ent in &parsed_ents.brush_entities {
        let Some(bm) = bsp_models.get(ent.model_idx) else {
            continue;
        };
        let center = [
            0.5 * (bm.mins[0] + bm.maxs[0]) + ent.origin[0],
            0.5 * (bm.mins[1] + bm.maxs[1]) + ent.origin[1],
            0.5 * (bm.mins[2] + bm.maxs[2]) + ent.origin[2],
        ];
        let mut st = bsp_tree.raw_stage_for_pos(center);
        if st == STAGE_INVALID {
            st = bsp_tree.raw_stage_for_pos([center[0], center[1], center[2] + 32.0]);
        }
        if st == STAGE_INVALID {
            st = 0;
        }
        let rot = if ent.angles == [0.0; 3] {
            None
        } else {
            Some(angle_matrix(ent.angles))
        };
        let b = if st == STAGE_SKY3D {
            &mut sky3d_buckets
        } else {
            &mut stage_buckets[(st as usize).min(sb_len - 1)]
        };
        let end = (bm.first_face + bm.num_faces).min(faces.len());
        for fi in bm.first_face..end {
            emit_brush_face_into(
                faces[fi],
                rot,
                ent.origin,
                st,
                false,
                &mut b.opaque,
                &mut b.nocull,
                &mut b.translucent,
                None,
            );
        }
    }

    // 2b. Local-space BSP brush submodels (`*1`, `*2`, ...) for live moving doors/trains in demos!
    let mut submodel_buckets: Vec<(Vec<u32>, Vec<u32>, Vec<u32>)> =
        Vec::with_capacity(bsp_models.len());
    submodel_buckets.push((Vec::new(), Vec::new(), Vec::new()));
    for bm in bsp_models.iter().skip(1) {
        let mut op = Vec::new();
        let mut nc = Vec::new();
        let mut tr = Vec::new();
        let end = (bm.first_face + bm.num_faces).min(faces.len());
        for fi in bm.first_face..end {
            emit_brush_face_into(
                faces[fi],
                None,
                [0.0; 3],
                STAGE_SKY3D, // don't affect playable bounds
                false,
                &mut op,
                &mut nc,
                &mut tr,
                None,
            );
        }
        submodel_buckets.push((op, nc, tr));
    }
    drop(emit_brush_face_into);

    // 3. Displacement terrain surfaces with 2-texture `WorldVertexTransition` alpha blending!
    for disp in &dispinfos {
        if !(2..=4).contains(&disp.power) {
            continue;
        }
        let Some(&face) = faces.get(disp.map_face as usize) else {
            continue;
        };
        if face.numedges != 4 {
            continue;
        }
        let Some(ti) = texinfos.get(face.texinfo as usize) else {
            continue;
        };
        if (ti.flags & (SKIP_SURF_MASK | SKY_SURF_MASK)) != 0 {
            continue;
        }
        let Some(td) = texdatas.get(ti.texdata as usize) else {
            continue;
        };
        let rt = resolve_texdata(ti.texdata);
        if rt.skip {
            continue;
        }

        let mut corners = [[0.0f32; 3]; 4];
        let mut ok = true;
        for ei in 0..4 {
            let Some(&se) = surfedges.get(face.firstedge as usize + ei) else {
                ok = false;
                break;
            };
            let v_idx = if se >= 0 {
                edges.get(se as usize).map(|e| e[0])
            } else {
                edges.get((-se) as usize).map(|e| e[1])
            };
            if let Some(&p) = v_idx.and_then(|vi| verts.get(vi as usize)) {
                corners[ei] = p;
            } else {
                ok = false;
                break;
            }
        }
        if !ok {
            continue;
        }

        let mut best_c = 0usize;
        let mut best_d = f32::MAX;
        for (i, &c) in corners.iter().enumerate() {
            let d = dist3_sq(c, disp.start_pos);
            if d < best_d {
                best_d = d;
                best_c = i;
            }
        }
        let c0 = corners[best_c];
        let c1 = corners[(best_c + 1) & 3];
        let c2 = corners[(best_c + 2) & 3];
        let c3 = corners[(best_c + 3) & 3];

        let side = (1usize << disp.power) + 1;
        let v_start = disp.disp_vert_start as usize;
        if v_start + side * side > disp_verts.len() {
            continue;
        }

        let lw = (face.lm_size[0] + 1).max(0) as u32;
        let lh = (face.lm_size[1] + 1).max(0) as u32;
        let lm_rect = atlas.pack_patch(&lighting_raw, face.lightofs, lw, lh);

        let mut grid_pos = vec![[0.0f32; 3]; side * side];
        let mut grid_uv = vec![[0.0f32; 2]; side * side];
        let mut grid_lm = vec![[0.0f32; 2]; side * side];
        let mut grid_alpha = vec![0.0f32; side * side];
        let inv = 1.0 / (side - 1) as f32;

        for row in 0..side {
            let v_frac = row as f32 * inv;
            let left = lerp3(c0, c1, v_frac);
            let right = lerp3(c3, c2, v_frac);
            for col in 0..side {
                let u_frac = col as f32 * inv;
                let base_p = lerp3(left, right, u_frac);
                let dv = disp_verts[v_start + row * side + col];
                let pos = [
                    base_p[0] + dv.vec[0] * dv.dist,
                    base_p[1] + dv.vec[1] * dv.dist,
                    base_p[2] + dv.vec[2] * dv.dist,
                ];
                let idx = row * side + col;
                grid_pos[idx] = pos;
                grid_alpha[idx] = dv.alpha;
                grid_uv[idx] = [
                    dot4(base_p, ti.tex_vecs[0]) / td.width as f32,
                    dot4(base_p, ti.tex_vecs[1]) / td.height as f32,
                ];
                grid_lm[idx] = if let Some((u0, v0, us, vs)) = lm_rect {
                    [
                        u0 + ((0.5 + u_frac * (lw - 1) as f32) / lw as f32) * us,
                        v0 + ((0.5 + v_frac * (lh - 1) as f32) / lh as f32) * vs,
                    ]
                } else {
                    [2.0 / atlas.width as f32, 2.0 / atlas.height as f32]
                };
            }
        }

        let mut grid_n = vec![[0.0f32, 0.0, 1.0]; side * side];
        for row in 0..side {
            for col in 0..side {
                let p_l = grid_pos[row * side + col.saturating_sub(1)];
                let p_r = grid_pos[row * side + (col + 1).min(side - 1)];
                let p_d = grid_pos[row.saturating_sub(1) * side + col];
                let p_u = grid_pos[(row + 1).min(side - 1) * side + col];
                let tx = sub3(p_r, p_l);
                let ty = sub3(p_u, p_d);
                grid_n[row * side + col] = norm3(cross3(ty, tx));
            }
        }

        // Determine PVS stage of this displacement (face_stage -> probe center lifted along normal)
        let mut st = face_stage
            .get(disp.map_face as usize)
            .copied()
            .unwrap_or(STAGE_INVALID);
        if st == STAGE_INVALID {
            let mid = (side / 2) * side + (side / 2);
            let mp = grid_pos[mid];
            let mn = grid_n[mid];
            for step in [8.0f32, 32.0, -8.0, 96.0] {
                let s = bsp_tree.raw_stage_for_pos([
                    mp[0] + mn[0] * step,
                    mp[1] + mn[1] * step,
                    mp[2] + mn[2] * step,
                ]);
                if s != STAGE_INVALID {
                    st = s;
                    break;
                }
            }
        }
        if st == STAGE_INVALID {
            st = 0;
        }
        for &p in &grid_pos {
            update_bounds(p, st);
        }

        let base_v = vertices.len() as u32;
        for i in 0..(side * side) {
            let a16 = (grid_alpha[i] * 65535.0).round() as u32;
            vertices.push(WorldVertex {
                pos: grid_pos[i],
                normal: grid_n[i],
                uv: grid_uv[i],
                lm_uv: grid_lm[i],
                color: rt.tint,
                tex_id: rt.slot,
                tex_id2: rt.slot2,
                blend_flags: rt.flags | (a16 & 0xffff),
            });
        }

        let dst = if st == STAGE_SKY3D {
            sky3d_buckets.bucket_mut(rt.bucket)
        } else {
            stage_buckets[(st as usize).min(sb_len - 1)].bucket_mut(rt.bucket)
        };
        for row in 0..(side - 1) {
            for col in 0..(side - 1) {
                let i00 = base_v + (row * side + col) as u32;
                let i10 = base_v + (row * side + col + 1) as u32;
                let i01 = base_v + ((row + 1) * side + col) as u32;
                let i11 = base_v + ((row + 1) * side + col + 1) as u32;
                if ((row + col) & 1) == 0 {
                    dst.extend_from_slice(&[i00, i01, i10, i10, i01, i11]);
                } else {
                    dst.extend_from_slice(&[i00, i01, i11, i00, i11, i10]);
                }
            }
        }
        disp_faces += 1;
    }

    // 4. Map Overlays (`LUMP_OVERLAYS`: arrows, point signs, RED/BLU logos, road markings, grime!)
    let overlays_raw = read_lump(LUMP_OVERLAYS).unwrap_or_default();
    let overlay_count = bake_overlays(
        &overlays_raw,
        &texinfos,
        &faces,
        &planes,
        &verts,
        &edges,
        &surfedges,
        &face_stage,
        &bsp_tree,
        &leaf_ambient,
        &parsed_ents.env,
        &mut resolve_texdata,
        &mut vertices,
        &mut stage_buckets,
        &mut sky3d_buckets,
    );

    // 5. Static Props (`LUMP_GAME_LUMP` `sprp`) partitioned cleanly into stages & 3D skybox!
    drop(resolve_texdata);
    let static_props = bake_static_props(
        &file,
        lumps[LUMP_GAME_LUMP],
        &assets,
        &bsp_tree,
        &leaf_ambient,
        &parsed_ents.env,
        is_hdr_lighting,
        lm_scale,
        &mut textures,
        &mut vtf_cache,
        &mut vmt_cache,
        &mut vertices,
        &mut stage_buckets,
        &mut sky3d_buckets,
    );

    // 6. Pack all per-stage, sky3d, and submodel index lists into contiguous GPU index buffers!
    let mut indices: Vec<u32> = Vec::with_capacity(vertices.len() * 2);
    let mut sky_indices: Vec<u32> = Vec::with_capacity(sky_vertices.len() * 2);

    let push_slice = |dst: &mut Vec<u32>, src: &[u32]| -> IndexRange {
        let first_index = dst.len() as u32;
        dst.extend_from_slice(src);
        IndexRange {
            first_index,
            index_count: src.len() as u32,
        }
    };

    let mut stages = Vec::with_capacity(stage_buckets.len());
    for b in &stage_buckets {
        stages.push(StageRanges {
            opaque: push_slice(&mut indices, &b.opaque),
            nocull: push_slice(&mut indices, &b.nocull),
            overlays: push_slice(&mut indices, &b.overlays),
            translucent: push_slice(&mut indices, &b.translucent),
            sky_geom: push_slice(&mut sky_indices, &b.sky_geom),
        });
    }

    let sky3d = StageRanges {
        opaque: push_slice(&mut indices, &sky3d_buckets.opaque),
        nocull: push_slice(&mut indices, &sky3d_buckets.nocull),
        overlays: push_slice(&mut indices, &sky3d_buckets.overlays),
        translucent: push_slice(&mut indices, &sky3d_buckets.translucent),
        sky_geom: IndexRange::default(),
    };

    let mut submodels = Vec::with_capacity(submodel_buckets.len());
    for (op, nc, tr) in &submodel_buckets {
        submodels.push(SubmodelRanges {
            opaque: push_slice(&mut indices, op),
            nocull: push_slice(&mut indices, nc),
            translucent: push_slice(&mut indices, tr),
        });
    }

    // Trim unused trailing rows of the HDR lightmap atlas and rescale V coordinates cleanly!
    let (_final_lm_h, lm_v_scale) = atlas.trim_unused_rows();
    if (lm_v_scale - 1.0).abs() > 1e-6 {
        for v in &mut vertices {
            v.lm_uv[1] *= lm_v_scale;
        }
    }

    // Attach baked VRAD leaf ambient cubes & cubemap probes to `bsp_tree` for runtime entity/viewmodel lighting!
    bsp_tree.leaf_ambient = leaf_ambient;
    bsp_tree.cubemap_probes = cubemap_probes;

    Ok(BspWorld {
        vertices,
        indices,
        sky_vertices,
        sky_indices,
        stages,
        sky3d,
        sky_camera: primary_sky_camera,
        submodels,
        bsp_tree,
        textures,
        cubemaps,
        lightmap_width: atlas.width,
        lightmap_height: atlas.height,
        lightmap_rgba16f: atlas.pixels,
        color_lut_rgba,
        env: parsed_ents.env,
        bounds_min,
        bounds_max,
        brush_faces,
        disp_faces,
        static_props,
        overlay_count,
        missing_textures,
    })
}

// =============================================================================
// PVS CONNECTED-COMPONENT STAGE PARTITIONING + 3D SKYBOX DISCOVERY
// =============================================================================

fn build_pvs_stages(
    planes: &[Plane],
    nodes_raw: &[u8],
    leaves_raw: &[u8],
    leaffaces_raw: &[u8],
    vis_raw: &[u8],
    num_faces: usize,
    sky_cameras: &[(String, SkyCameraInfo)],
) -> (BspTree, usize, Vec<i16>, Option<SkyCameraInfo>) {
    let nodes: Vec<BspNode> = nodes_raw
        .chunks_exact(32)
        .map(|c| {
            let pnum = i32_le(c, 0) as usize;
            let pl = planes.get(pnum).copied().unwrap_or(Plane {
                normal: [0.0, 0.0, 1.0],
                dist: 0.0,
            });
            BspNode {
                plane_normal: pl.normal,
                plane_dist: pl.dist,
                children: [i32_le(c, 4), i32_le(c, 8)],
            }
        })
        .collect();

    let num_leaves = leaves_raw.len() / 32;
    let mut leaf_cluster = vec![-1i16; num_leaves];
    let mut leaf_first_lf = vec![0u16; num_leaves];
    let mut leaf_num_lf = vec![0u16; num_leaves];
    for i in 0..num_leaves {
        let base = i * 32;
        leaf_cluster[i] = i16_le(leaves_raw, base + 4);
        leaf_first_lf[i] = u16_le(leaves_raw, base + 20);
        leaf_num_lf[i] = u16_le(leaves_raw, base + 22);
    }

    let leaffaces: Vec<u16> = leaffaces_raw
        .chunks_exact(2)
        .map(|c| u16_le(c, 0))
        .collect();

    let num_clusters = if vis_raw.len() >= 4 {
        i32_le(vis_raw, 0).max(0) as usize
    } else {
        0
    };

    if nodes.is_empty() || num_leaves == 0 || num_clusters == 0 || vis_raw.len() < 4 + num_clusters * 8
    {
        let tree = BspTree {
            nodes,
            leaf_stage: vec![0; num_leaves],
            leaf_ambient: Vec::new(),
            cubemap_probes: Vec::new(),
            world_lights: Vec::new(),
        };
        let primary_sky = sky_cameras.first().map(|(_, s)| *s);
        return (tree, 1, vec![0; num_faces], primary_sky);
    }

    // Union-Find over PVS clusters (`LUMP_VISIBILITY`)
    let mut parent: Vec<usize> = (0..num_clusters).collect();
    fn uf_find(parent: &mut [usize], mut x: usize) -> usize {
        while parent[x] != x {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        x
    }
    fn uf_union(parent: &mut [usize], a: usize, b: usize) {
        let ra = uf_find(parent, a);
        let rb = uf_find(parent, b);
        if ra != rb {
            parent[ra] = rb;
        }
    }

    for cl in 0..num_clusters {
        let ofs = i32_le(vis_raw, 4 + cl * 8);
        if ofs < 0 || (ofs as usize) >= vis_raw.len() {
            continue;
        }
        let mut i = ofs as usize;
        let mut c = 0usize;
        while c < num_clusters && i < vis_raw.len() {
            let b = vis_raw[i];
            i += 1;
            if b == 0 {
                if i >= vis_raw.len() {
                    break;
                }
                c += (vis_raw[i] as usize) * 8;
                i += 1;
            } else {
                for bit in 0..8 {
                    if (b & (1 << bit)) != 0 && (c + bit) < num_clusters {
                        uf_union(&mut parent, cl, c + bit);
                    }
                }
                c += 8;
            }
        }
    }

    // Temporary tree just for locating `sky_camera` leaves
    let tmp_tree = BspTree {
        nodes,
        leaf_stage: vec![0; num_leaves],
        leaf_ambient: Vec::new(),
        cubemap_probes: Vec::new(),
        world_lights: Vec::new(),
    };

    // Identify all PVS components containing a `sky_camera` entity -> STAGE_SKY3D
    let mut sky_roots: HashMap<usize, bool> = HashMap::new();
    let mut primary_sky: Option<SkyCameraInfo> = None;
    for (tname, sc) in sky_cameras {
        if let Some(leaf) = tmp_tree.point_leaf(sc.origin) {
            let cl = leaf_cluster[leaf];
            if cl >= 0 && (cl as usize) < num_clusters {
                let root = uf_find(&mut parent, cl as usize);
                sky_roots.insert(root, true);
            }
        }
        // Prefer the base `sky_camera` (not `_stage2` / `_stage3`) when multiple exist
        let lower = tname.to_ascii_lowercase();
        if primary_sky.is_none() || (!lower.contains("stage2") && !lower.contains("stage3")) {
            primary_sky = Some(*sc);
        }
    }

    // Count clusters per non-sky component so stage 0 is always the largest playable area
    let mut comp_counts: HashMap<usize, usize> = HashMap::new();
    for cl in 0..num_clusters {
        let root = uf_find(&mut parent, cl);
        if !sky_roots.contains_key(&root) {
            *comp_counts.entry(root).or_insert(0) += 1;
        }
    }
    let mut sorted_comps: Vec<(usize, usize)> = comp_counts.into_iter().collect();
    sorted_comps.sort_by(|a, b| b.1.cmp(&a.1));

    // Only keep meaningful disjoint stages (>= 16 clusters); tiny sealed utility boxes merge into stage 0
    let mut root_to_stage: HashMap<usize, i16> = HashMap::new();
    let mut num_stages = 0usize;
    for (root, count) in sorted_comps {
        if num_stages == 0 || count >= 16 {
            root_to_stage.insert(root, num_stages as i16);
            num_stages += 1;
        } else {
            root_to_stage.insert(root, 0);
        }
    }
    num_stages = num_stages.max(1);

    let mut leaf_stage = vec![STAGE_INVALID; num_leaves];
    for li in 0..num_leaves {
        let cl = leaf_cluster[li];
        if cl >= 0 && (cl as usize) < num_clusters {
            let root = uf_find(&mut parent, cl as usize);
            if sky_roots.contains_key(&root) {
                leaf_stage[li] = STAGE_SKY3D;
            } else {
                leaf_stage[li] = *root_to_stage.get(&root).unwrap_or(&0);
            }
        }
    }

    // Tag every world face with the stage of the leaf referencing it
    let mut face_stage = vec![STAGE_INVALID; num_faces];
    for li in 0..num_leaves {
        let st = leaf_stage[li];
        if st == STAGE_INVALID {
            continue;
        }
        let first = leaf_first_lf[li] as usize;
        let count = leaf_num_lf[li] as usize;
        for k in 0..count {
            if let Some(&fi) = leaffaces.get(first + k) {
                if (fi as usize) < face_stage.len() && face_stage[fi as usize] == STAGE_INVALID {
                    face_stage[fi as usize] = st;
                }
            }
        }
    }

    let bsp_tree = BspTree {
        nodes: tmp_tree.nodes,
        leaf_stage,
        leaf_ambient: Vec::new(),
        cubemap_probes: Vec::new(),
        world_lights: Vec::new(),
    };

    (bsp_tree, num_stages, face_stage, primary_sky)
}

// =============================================================================
// MAP OVERLAYS (`LUMP_OVERLAYS`) — ARROWS, POINT SIGNS, LOGOS, WALL DECALS
// =============================================================================

#[allow(clippy::too_many_arguments)]
fn bake_overlays<F>(
    overlays_raw: &[u8],
    texinfos: &[TexInfo],
    faces: &[Face],
    planes: &[Plane],
    verts: &[[f32; 3]],
    edges: &[[u16; 2]],
    surfedges: &[i32],
    face_stage: &[i16],
    bsp_tree: &BspTree,
    leaf_ambient: &[Option<AmbientCube>],
    env: &BspEnvironment,
    resolve_texdata: &mut F,
    vertices: &mut Vec<WorldVertex>,
    stage_buckets: &mut [StageIndexBuckets],
    sky3d_buckets: &mut StageIndexBuckets,
) -> usize
where
    F: FnMut(i32) -> ResolvedTex,
{
    let mut count = 0usize;
    for chunk in overlays_raw.chunks_exact(352) {
        let n_texinfo = i16_le(chunk, 4);
        let fc_ro = u16_le(chunk, 6);
        let face_count = (fc_ro & 0x3FFF).min(64) as usize;
        let Some(ti) = texinfos.get(n_texinfo as usize) else {
            continue;
        };
        let rt = resolve_texdata(ti.texdata);
        if rt.skip || rt.slot == 0 {
            continue;
        }

        let fl_u = [f32_le(chunk, 264), f32_le(chunk, 268)];
        let fl_v = [f32_le(chunk, 272), f32_le(chunk, 276)];
        let mut uvp = [[0.0f32; 3]; 4];
        for k in 0..4 {
            let o = 280 + k * 12;
            uvp[k] = [f32_le(chunk, o), f32_le(chunk, o + 4), f32_le(chunk, o + 8)];
        }
        let origin = [f32_le(chunk, 328), f32_le(chunk, 332), f32_le(chunk, 336)];
        let basis_n = norm3([f32_le(chunk, 340), f32_le(chunk, 344), f32_le(chunk, 348)]);

        // Valve packs BasisU in `vecUVPoints[0..3].z` and V-flip flag in `vecUVPoints[3].z`
        let basis_u = norm3([uvp[0][2], uvp[1][2], uvp[2][2]]);
        let mut basis_v = norm3(cross3(basis_n, basis_u));
        if uvp[3][2] != 0.0 {
            basis_v = [-basis_v[0], -basis_v[1], -basis_v[2]];
        }

        let q2d: [[f32; 2]; 4] = [
            [uvp[0][0], uvp[0][1]],
            [uvp[1][0], uvp[1][1]],
            [uvp[2][0], uvp[2][1]],
            [uvp[3][0], uvp[3][1]],
        ];

        // Determine PVS stage & VRAD ambient cube lighting for this overlay
        let mut st = STAGE_INVALID;
        for fi_i in 0..face_count {
            let fi = i32_le(chunk, 8 + fi_i * 4);
            if fi >= 0 {
                if let Some(&s) = face_stage.get(fi as usize) {
                    if s != STAGE_INVALID {
                        st = s;
                        break;
                    }
                }
            }
        }
        let probe = [
            origin[0] + basis_n[0] * 4.0,
            origin[1] + basis_n[1] * 4.0,
            origin[2] + basis_n[2] * 4.0,
        ];
        let probe_leaf = bsp_tree.point_leaf(probe);
        if st == STAGE_INVALID {
            st = probe_leaf
                .and_then(|l| bsp_tree.leaf_stage.get(l).copied())
                .unwrap_or(0);
        }

        let lit_col = probe_leaf
            .and_then(|l| leaf_ambient.get(l).copied().flatten())
            .map(|c| c.eval_mapped(basis_n))
            .unwrap_or_else(|| {
                let hl = (dot3(basis_n, env.sun_dir) * 0.5 + 0.5).powi(2);
                [
                    env.ambient_color[0] * 0.65 + env.sun_color[0] * hl * 0.65,
                    env.ambient_color[1] * 0.65 + env.sun_color[1] * hl * 0.65,
                    env.ambient_color[2] * 0.65 + env.sun_color[2] * hl * 0.65,
                ]
            });
        let color = [
            lit_col[0] * rt.tint[0],
            lit_col[1] * rt.tint[1],
            lit_col[2] * rt.tint[2],
        ];
        let alpha16 = (rt.alpha.clamp(0.0, 1.0) * 65535.0).round() as u32;
        let flags = (rt.flags & (WORLD_FLAG_UNLIT | WORLD_FLAG_SELFILLUM | WORLD_FLAG_ADDITIVE))
            | WORLD_FLAG_OVERLAY
            | WORLD_FLAG_TRANSLUCENT
            | (alpha16 & 0xffff);

        let dst = if st == STAGE_SKY3D {
            &mut sky3d_buckets.overlays
        } else {
            let idx = if st >= 0 && (st as usize) < stage_buckets.len() {
                st as usize
            } else {
                0
            };
            &mut stage_buckets[idx].overlays
        };

        // Precompute overlay quad bounding UV frame for fast affine mapping inside `q2d`
        // `q2d[0]=(u0,v0), q2d[1]=(u0,v1), q2d[2]=(u1,v1), q2d[3]=(u1,v0)`
        let e_u = [q2d[3][0] - q2d[0][0], q2d[3][1] - q2d[0][1]];
        let e_v = [q2d[1][0] - q2d[0][0], q2d[1][1] - q2d[0][1]];
        let det = e_u[0] * e_v[1] - e_u[1] * e_v[0];
        let map_uv = |p2: [f32; 2]| -> [f32; 2] {
            if det.abs() < 1e-6 {
                return [fl_u[0], fl_v[0]];
            }
            let rx = p2[0] - q2d[0][0];
            let ry = p2[1] - q2d[0][1];
            let s = (rx * e_v[1] - ry * e_v[0]) / det;
            let t = (e_u[0] * ry - e_u[1] * rx) / det;
            [
                fl_u[0] + (fl_u[1] - fl_u[0]) * s,
                fl_v[0] + (fl_v[1] - fl_v[0]) * t,
            ]
        };

        // Clip each target brush face against the 4 overlay edges in overlay 2D `(basis_u, basis_v)` space!
        let mut emitted_clipped = false;
        // Winding sign of q2d so half-space clipping accepts interior regardless of CW/CCW
        let q_area = (q2d[1][0] - q2d[0][0]) * (q2d[2][1] - q2d[0][1])
            - (q2d[1][1] - q2d[0][1]) * (q2d[2][0] - q2d[0][0]);
        let clip_sign = if q_area >= 0.0 { 1.0f32 } else { -1.0f32 };

        for fi_i in 0..face_count {
            let fi = i32_le(chunk, 8 + fi_i * 4);
            let Some(&face) = faces.get(fi as usize) else {
                continue;
            };
            if face.dispinfo >= 0 || face.numedges < 3 {
                continue;
            }
            let mut fnrm = planes
                .get(face.planenum as usize)
                .map(|p| p.normal)
                .unwrap_or(basis_n);
            if face.side != 0 {
                fnrm = [-fnrm[0], -fnrm[1], -fnrm[2]];
            }
            if dot3(fnrm, basis_n) < 0.05 {
                continue;
            }

            // Build face polygon as `(world_pos, 2d_proj)` pairs
            let mut poly: Vec<([f32; 3], [f32; 2])> = Vec::with_capacity(face.numedges as usize);
            for ei in 0..face.numedges as usize {
                let Some(&se) = surfedges.get(face.firstedge as usize + ei) else {
                    break;
                };
                let v_idx = if se >= 0 {
                    edges.get(se as usize).map(|e| e[0])
                } else {
                    edges.get((-se) as usize).map(|e| e[1])
                };
                let Some(&wp) = v_idx.and_then(|vi| verts.get(vi as usize)) else {
                    break;
                };
                let rel = sub3(wp, origin);
                poly.push((wp, [dot3(rel, basis_u), dot3(rel, basis_v)]));
            }
            if poly.len() < 3 {
                continue;
            }

            // Sutherland-Hodgman clip `poly` against all 4 edges of `q2d`
            for edge_i in 0..4 {
                if poly.len() < 3 {
                    break;
                }
                let a = q2d[edge_i];
                let b = q2d[(edge_i + 1) & 3];
                let ex = b[0] - a[0];
                let ey = b[1] - a[1];
                let side_val = |p: [f32; 2]| -> f32 {
                    ((p[0] - a[0]) * ey - (p[1] - a[1]) * ex) * (-clip_sign)
                };

                let mut next = Vec::with_capacity(poly.len() + 2);
                let mut prev = *poly.last().unwrap();
                let mut prev_d = side_val(prev.1);
                for &curr in &poly {
                    let curr_d = side_val(curr.1);
                    let prev_in = prev_d >= -1e-4;
                    let curr_in = curr_d >= -1e-4;
                    if prev_in != curr_in {
                        let denom = prev_d - curr_d;
                        let t = if denom.abs() > 1e-6 {
                            (prev_d / denom).clamp(0.0, 1.0)
                        } else {
                            0.5
                        };
                        let ip3 = lerp3(prev.0, curr.0, t);
                        let ip2 = [
                            prev.1[0] + (curr.1[0] - prev.1[0]) * t,
                            prev.1[1] + (curr.1[1] - prev.1[1]) * t,
                        ];
                        next.push((ip3, ip2));
                    }
                    if curr_in {
                        next.push(curr);
                    }
                    prev = curr;
                    prev_d = curr_d;
                }
                poly = next;
            }

            if poly.len() >= 3 {
                let base_v = vertices.len() as u32;
                for &(wp, p2) in &poly {
                    vertices.push(WorldVertex {
                        pos: [
                            wp[0] + fnrm[0] * 0.35,
                            wp[1] + fnrm[1] * 0.35,
                            wp[2] + fnrm[2] * 0.35,
                        ],
                        normal: fnrm,
                        uv: map_uv(p2),
                        lm_uv: [0.0, 0.0],
                        color,
                        tex_id: rt.slot,
                        tex_id2: 0,
                        blend_flags: flags,
                    });
                }
                for k in 1..(poly.len() as u32 - 1) {
                    dst.push(base_v);
                    dst.push(base_v + k);
                    dst.push(base_v + k + 1);
                }
                emitted_clipped = true;
            }
        }

        // Fallback for displacement-only overlays: emit the overlay quad slightly above `origin`
        if !emitted_clipped {
            let base_v = vertices.len() as u32;
            let uvs = [
                [fl_u[0], fl_v[0]],
                [fl_u[0], fl_v[1]],
                [fl_u[1], fl_v[1]],
                [fl_u[1], fl_v[0]],
            ];
            for k in 0..4 {
                let wp = [
                    origin[0] + basis_u[0] * q2d[k][0] + basis_v[0] * q2d[k][1] + basis_n[0] * 0.6,
                    origin[1] + basis_u[1] * q2d[k][0] + basis_v[1] * q2d[k][1] + basis_n[1] * 0.6,
                    origin[2] + basis_u[2] * q2d[k][0] + basis_v[2] * q2d[k][1] + basis_n[2] * 0.6,
                ];
                vertices.push(WorldVertex {
                    pos: wp,
                    normal: basis_n,
                    uv: uvs[k],
                    lm_uv: [0.0, 0.0],
                    color,
                    tex_id: rt.slot,
                    tex_id2: 0,
                    blend_flags: flags,
                });
            }
            dst.extend_from_slice(&[
                base_v,
                base_v + 1,
                base_v + 2,
                base_v,
                base_v + 2,
                base_v + 3,
            ]);
        }

        count += 1;
    }
    count
}

// =============================================================================
// STATIC PROPS (`LUMP_GAME_LUMP` `sprp`) + VRAD LEAF AMBIENT CUBES
// =============================================================================

#[derive(Clone, Copy)]
struct PropMatResolved {
    slot: u32,
    detail_pack: u32,
    tint: [f32; 3],
    alpha: f32,
    flags: u32,
    bucket: BucketKind,
}

#[allow(clippy::too_many_arguments)]
fn bake_static_props(
    bsp_file: &[u8],
    gl_dir: LumpDir,
    assets: &AssetStore,
    bsp_tree: &BspTree,
    leaf_ambient: &[Option<AmbientCube>],
    env: &BspEnvironment,
    is_hdr_lighting: bool,
    lm_scale: f32,
    textures: &mut Vec<DecodedVtf>,
    vtf_cache: &mut HashMap<String, u32>,
    vmt_cache: &mut HashMap<String, VmtInfo>,
    vertices: &mut Vec<WorldVertex>,
    stage_buckets: &mut [StageIndexBuckets],
    sky3d_buckets: &mut StageIndexBuckets,
) -> usize {
    if gl_dir.len < 4 || gl_dir.ofs + gl_dir.len > bsp_file.len() {
        return 0;
    }
    let gl = &bsp_file[gl_dir.ofs..gl_dir.ofs + gl_dir.len];
    let gl_count = i32_le(gl, 0).max(0) as usize;

    let mut sprp_bytes: Option<Vec<u8>> = None;
    let mut sprp_version = 0u16;
    for i in 0..gl_count {
        let off = 4 + i * 16;
        if off + 16 > gl.len() {
            break;
        }
        let id = &gl[off..off + 4];
        if id == b"prps" || id == b"sprp" {
            let flags = u16_le(gl, off + 4);
            sprp_version = u16_le(gl, off + 6);
            let fofs = i32_le(gl, off + 8).max(0) as usize;
            let flen = i32_le(gl, off + 12).max(0) as usize;
            if fofs + flen <= bsp_file.len() && flen > 0 {
                let raw = &bsp_file[fofs..fofs + flen];
                sprp_bytes = if (flags & 1) != 0 && raw.len() >= 17 && &raw[0..4] == b"LZMA" {
                    decompress_valve_lzma(raw).ok()
                } else {
                    Some(raw.to_vec())
                };
            }
            break;
        }
    }

    let Some(raw) = sprp_bytes else {
        return 0;
    };
    if raw.len() < 12 {
        return 0;
    }

    // 1. Model dictionary (N * 128B null-terminated strings)
    let mut pos = 0usize;
    let dict_count = i32_le(&raw, pos).max(0) as usize;
    pos += 4;
    if pos + dict_count * 128 > raw.len() {
        return 0;
    }
    let mut dict_names: Vec<String> = Vec::with_capacity(dict_count);
    for i in 0..dict_count {
        let slice = &raw[pos + i * 128..pos + (i + 1) * 128];
        let end = slice.iter().position(|&b| b == 0).unwrap_or(128);
        dict_names.push(String::from_utf8_lossy(&slice[..end]).into_owned());
    }
    pos += dict_count * 128;

    // 2. Leaf index table (M * u16)
    if pos + 4 > raw.len() {
        return 0;
    }
    let leaf_count = i32_le(&raw, pos).max(0) as usize;
    pos += 4;
    if pos + leaf_count * 2 > raw.len() {
        return 0;
    }
    let mut prop_leaves: Vec<u16> = Vec::with_capacity(leaf_count);
    for i in 0..leaf_count {
        prop_leaves.push(u16_le(&raw, pos + i * 2));
    }
    pos += leaf_count * 2;

    // 3. Prop instances
    if pos + 4 > raw.len() {
        return 0;
    }
    let prop_count = i32_le(&raw, pos).max(0) as usize;
    pos += 4;
    if prop_count == 0 || pos >= raw.len() {
        return 0;
    }
    let rem = raw.len() - pos;
    let stride = rem / prop_count;
    if stride < 56 {
        return 0;
    }

    let mut mdl_cache: Vec<Option<ParsedMdl>> = vec![None; dict_count];
    let mut mdl_loaded: Vec<bool> = vec![false; dict_count];
    let mut skin_mat_cache: HashMap<(usize, i32, usize), PropMatResolved> =
        HashMap::with_capacity(1024);

    let mut baked_count = 0usize;

    for i in 0..prop_count {
        let o = pos + i * stride;
        if o + 36 > raw.len() {
            break;
        }
        let origin = [f32_le(&raw, o), f32_le(&raw, o + 4), f32_le(&raw, o + 8)];
        let angles = [
            f32_le(&raw, o + 12),
            f32_le(&raw, o + 16),
            f32_le(&raw, o + 20),
        ];
        let prop_type = u16_le(&raw, o + 24) as usize;
        let first_leaf = u16_le(&raw, o + 26) as usize;
        let p_leaf_cnt = u16_le(&raw, o + 28) as usize;
        let flags_u8 = raw.get(o + 31).copied().unwrap_or(0);
        let skin = i32_le(&raw, o + 32);
        let flags_v10 = if sprp_version >= 9 && stride >= 68 {
            i32_le(&raw, o + 64) as u32
        } else {
            flags_u8 as u32
        };
        let use_lighting_origin = ((flags_u8 as u32 | flags_v10) & 0x02) != 0 && stride >= 56;
        let lighting_origin = if use_lighting_origin {
            let lo = [f32_le(&raw, o + 44), f32_le(&raw, o + 48), f32_le(&raw, o + 52)];
            if lo[0].is_finite() && lo[1].is_finite() && lo[2].is_finite() {
                Some(lo)
            } else {
                None
            }
        } else {
            None
        };

        let uniform_scale = if sprp_version >= 11 && stride >= 76 {
            let sc = f32_le(&raw, o + 72);
            if sc.is_finite() && sc > 0.05 && sc < 20.0 {
                sc
            } else {
                1.0
            }
        } else {
            1.0
        };

        if prop_type >= dict_count {
            continue;
        }
        if !mdl_loaded[prop_type] {
            mdl_loaded[prop_type] = true;
            mdl_cache[prop_type] = load_mdl(assets, &dict_names[prop_type]);
        }
        let Some(ref parsed) = mdl_cache[prop_type] else {
            continue;
        };

        // Pick PVS stage AND baked VRAD leaf ambient cube from the prop's BSP leaves (or mapper LightingOrigin!)
        let mut cube: Option<AmbientCube> = lighting_origin.and_then(|lo| {
            let l_idx = bsp_tree.point_leaf(lo)?;
            leaf_ambient.get(l_idx).copied().flatten()
        });
        let mut prop_stage = STAGE_INVALID;
        for li in 0..p_leaf_cnt.min(16) {
            if let Some(&leaf_id) = prop_leaves.get(first_leaf + li) {
                let l_idx = leaf_id as usize;
                if prop_stage == STAGE_INVALID {
                    if let Some(&st) = bsp_tree.leaf_stage.get(l_idx) {
                        if st != STAGE_INVALID {
                            prop_stage = st;
                        }
                    }
                }
                if cube.is_none() {
                    if let Some(Some(c)) = leaf_ambient.get(l_idx) {
                        cube = Some(*c);
                    }
                }
                if prop_stage != STAGE_INVALID && cube.is_some() {
                    break;
                }
            }
        }
        if prop_stage == STAGE_INVALID {
            prop_stage = bsp_tree.raw_stage_for_pos(origin);
        }
        if prop_stage == STAGE_INVALID {
            prop_stage = 0;
        }

        let rot = angle_matrix(angles);

        // Load exact VRAD baked per-vertex static prop lighting (`sp_hdr_<i>.vhv` / `sp_<i>.vhv`)
        // from BSP pakfile when available (captures exact streetlamp cones, shadows, and skybox color!).
        let vhv_colors = load_static_prop_vhv(assets, i, parsed, is_hdr_lighting, lm_scale);

        for sub in &parsed.submeshes {
            let mat_key = (prop_type, skin, sub.material_slot);
            let pm = *skin_mat_cache.entry(mat_key).or_insert_with(|| {
                if let Some(mat_path) = parsed.resolve_material(assets, skin, sub.material_slot) {
                    let vmt = vmt_cache
                        .entry(mat_path.clone())
                        .or_insert_with(|| assets.resolve_vmt(&mat_path))
                        .clone();
                    let albedo_slot = vmt
                        .basetexture
                        .as_deref()
                        .and_then(|p| load_vtf_cached(assets, p, textures, vtf_cache))
                        .unwrap_or(0);
                    let bump_slot = if albedo_slot != 0 {
                        vmt.bumpmap
                            .as_deref()
                            .and_then(|p| load_vtf_linear_cached(assets, p, textures, vtf_cache))
                            .unwrap_or(0)
                    } else {
                        0
                    };
                    let detail_slot = if albedo_slot != 0 && vmt.detail_blend_factor > 0.02 {
                        vmt.detail
                            .as_deref()
                            .and_then(|p| load_vtf_linear_cached(assets, p, textures, vtf_cache))
                            .unwrap_or(0)
                    } else {
                        0
                    };
                    let slot = (albedo_slot & 0xFFFF) | ((bump_slot & 0xFFFF) << 16);
                    let detail_pack = pack_detail_hi16(detail_slot, vmt.detail_scale);
                    let mut flags = WORLD_FLAG_IS_PROP;
                    if vmt.alphatest {
                        flags |= WORLD_FLAG_ALPHATEST;
                    }
                    if vmt.nocull {
                        flags |= WORLD_FLAG_NOCULL;
                    }
                    if vmt.selfillum {
                        flags |= WORLD_FLAG_SELFILLUM;
                    }
                    if vmt.unlit {
                        flags |= WORLD_FLAG_UNLIT;
                    }
                    if vmt.translucent || vmt.additive {
                        flags |= WORLD_FLAG_TRANSLUCENT;
                    }
                    if vmt.additive {
                        flags |= WORLD_FLAG_ADDITIVE;
                    }
                    if vmt.phong {
                        flags |= WORLD_FLAG_PHONG;
                    }
                    if vmt.envmap {
                        flags |= WORLD_FLAG_ENVMAP;
                    }
                    if vmt.ssbump {
                        flags |= WORLD_FLAG_SSBUMP;
                    }
                    if detail_slot != 0 {
                        if vmt.detail_blend_factor < 0.70 {
                            flags |= WORLD_FLAG_DETAIL_SOFT;
                        }
                        if vmt.detail_blend_mode == 1 {
                            flags |= WORLD_FLAG_DETAIL_ADDITIVE;
                        }
                    }
                    let bucket = if vmt.translucent || vmt.additive {
                        BucketKind::Translucent
                    } else if vmt.nocull {
                        BucketKind::NoCull
                    } else {
                        BucketKind::Opaque
                    };
                    PropMatResolved {
                        slot,
                        detail_pack,
                        tint: vmt.color_tint,
                        alpha: vmt.alpha,
                        flags,
                        bucket,
                    }
                } else {
                    PropMatResolved {
                        slot: 0,
                        detail_pack: 0,
                        tint: [0.75, 0.75, 0.75],
                        alpha: 1.0,
                        flags: WORLD_FLAG_IS_PROP,
                        bucket: BucketKind::Opaque,
                    }
                }
            });

            let alpha16 = (pm.alpha.clamp(0.0, 1.0) * 65535.0).round() as u32;
            let blend_flags = pm.flags | (alpha16 & 0xffff);
            let is_nocull = (pm.flags & WORLD_FLAG_NOCULL) != 0;

            let dst = if prop_stage == STAGE_SKY3D {
                sky3d_buckets.bucket_mut(pm.bucket)
            } else {
                stage_buckets[(prop_stage as usize).min(stage_buckets.len() - 1)]
                    .bucket_mut(pm.bucket)
            };

            let base_v = vertices.len() as u32;
            let mut remap: HashMap<u32, u32> = HashMap::with_capacity(sub.indices.len() / 2);

            for &src_idx in &sub.indices {
                let dst_idx = *remap.entry(src_idx).or_insert_with(|| {
                    let mv = parsed.vertices[src_idx as usize];
                    let rp = mul_mat3(rot, mv.pos);
                    let wpos = [
                        rp[0] * uniform_scale + origin[0],
                        rp[1] * uniform_scale + origin[1],
                        rp[2] * uniform_scale + origin[2],
                    ];
                    let wn = norm3(mul_mat3(rot, mv.normal));

                    // Prefer exact VRAD per-vertex baked static prop lighting (`.vhv`),
                    // falling back to 6-sided VRAD leaf ambient cube + local worldlights!
                    let baked = if let Some(ref vc) = vhv_colors {
                        if let Some(&Some(c_vhv)) = vc.get(src_idx as usize) {
                            c_vhv
                        } else if let Some(c) = cube {
                            let base_c = c.eval_mapped(wn);
                            let wl_c = bsp_tree.eval_world_lights_normal(wpos, wn, is_nocull, lm_scale);
                            [
                                (base_c[0] + wl_c[0]).min(8.0),
                                (base_c[1] + wl_c[1]).min(8.0),
                                (base_c[2] + wl_c[2]).min(8.0),
                            ]
                        } else {
                            let wl_c = bsp_tree.eval_world_lights_normal(wpos, wn, is_nocull, lm_scale);
                            [
                                (env.ambient_color[0] * 0.55 + wl_c[0]).min(8.0),
                                (env.ambient_color[1] * 0.55 + wl_c[1]).min(8.0),
                                (env.ambient_color[2] * 0.55 + wl_c[2]).min(8.0),
                            ]
                        }
                    } else if let Some(c) = cube {
                        let base_c = if is_nocull {
                            let l_pos = c.eval_mapped(wn);
                            let l_neg = c.eval_mapped([-wn[0], -wn[1], -wn[2]]);
                            [
                                l_pos[0].max(l_neg[0] * 0.85),
                                l_pos[1].max(l_neg[1] * 0.85),
                                l_pos[2].max(l_neg[2] * 0.85),
                            ]
                        } else {
                            c.eval_mapped(wn)
                        };
                        let wl_c = bsp_tree.eval_world_lights_normal(wpos, wn, is_nocull, lm_scale);
                        [
                            (base_c[0] + wl_c[0]).min(8.0),
                            (base_c[1] + wl_c[1]).min(8.0),
                            (base_c[2] + wl_c[2]).min(8.0),
                        ]
                    } else {
                        let ndl = if is_nocull {
                            dot3(wn, env.sun_dir).abs()
                        } else {
                            dot3(wn, env.sun_dir)
                        };
                        let hl = (ndl * 0.5 + 0.5).powi(2);
                        let wl_c = bsp_tree.eval_world_lights_normal(wpos, wn, is_nocull, lm_scale);
                        [
                            (env.ambient_color[0] * 0.65 + env.sun_color[0] * hl * 0.65 + wl_c[0]).min(8.0),
                            (env.ambient_color[1] * 0.65 + env.sun_color[1] * hl * 0.65 + wl_c[1]).min(8.0),
                            (env.ambient_color[2] * 0.65 + env.sun_color[2] * hl * 0.65 + wl_c[2]).min(8.0),
                        ]
                    };

                    let color = if (pm.flags & WORLD_FLAG_UNLIT) != 0 {
                        // Source `UnlitGeneric` static props (e.g. 3D skybox forest cards) use `$color`/`$color2`
                        // in sRGB space without VRAD world lighting!
                        [
                            pm.tint[0].clamp(0.0, 2.0).powf(2.2),
                            pm.tint[1].clamp(0.0, 2.0).powf(2.2),
                            pm.tint[2].clamp(0.0, 2.0).powf(2.2),
                        ]
                    } else {
                        [
                            baked[0] * pm.tint[0],
                            baked[1] * pm.tint[1],
                            baked[2] * pm.tint[2],
                        ]
                    };

                    let id = (vertices.len() as u32) - base_v;
                    vertices.push(WorldVertex {
                        pos: wpos,
                        normal: wn,
                        uv: mv.uv,
                        lm_uv: [0.0, 0.0],
                        color,
                        tex_id: pm.slot,
                        tex_id2: pm.detail_pack,
                        blend_flags,
                    });
                    id
                });
                dst.push(base_v + dst_idx);
            }
        }
        baked_count += 1;
    }

    baked_count
}

/// Decode VRAD baked per-vertex static prop lighting (`sp_hdr_<i>.vhv` / `sp_<i>.vhv`) from BSP pakfile.
/// Follows `public/materialsystem/hardwareverts.h` and `materialsystem/stdshaders/common_vs_fxc.h`:
/// each vertex stores BGRA8 `LinearToVertexLight`, decoded as `pow((c / 255.0) * 2.0, 2.2) * lm_scale`.
fn load_static_prop_vhv(
    assets: &AssetStore,
    prop_idx: usize,
    parsed: &ParsedMdl,
    is_hdr: bool,
    lm_scale: f32,
) -> Option<Vec<Option<[f32; 3]>>> {
    if parsed.lod0_sg_vvd_indices.is_empty() {
        return None;
    }
    let pak = assets.pak.as_ref()?;
    let bytes = if is_hdr {
        pak.read_file(&format!("sp_hdr_{prop_idx}.vhv"))
            .or_else(|| pak.read_file(&format!("sp_{prop_idx}.vhv")))?
    } else {
        pak.read_file(&format!("sp_{prop_idx}.vhv"))
            .or_else(|| pak.read_file(&format!("sp_hdr_{prop_idx}.vhv")))?
    };
    // HardwareVerts::FileHeader_t = 40 bytes
    if bytes.len() < 40 {
        return None;
    }
    let version = i32_le(&bytes, 0);
    let checksum = i32_le(&bytes, 4) as u32;
    let vertex_size = i32_le(&bytes, 12) as u32;
    let num_meshes = i32_le(&bytes, 20).max(0) as usize;
    if version != 2 || vertex_size != 4 || checksum != parsed.checksum {
        return None;
    }
    if 40 + num_meshes * 28 > bytes.len() {
        return None;
    }

    // Collect LOD-0 meshes from HardwareVerts::MeshHeader_t (28 bytes each)
    let mut lod0_meshes: Vec<(usize, usize)> = Vec::new();
    for m in 0..num_meshes {
        let mo = 40 + m * 28;
        let lod = i32_le(&bytes, mo) as u32;
        let m_verts = i32_le(&bytes, mo + 4).max(0) as usize;
        let m_ofs = i32_le(&bytes, mo + 8).max(0) as usize;
        if lod == 0 && m_ofs + m_verts * 4 <= bytes.len() {
            lod0_meshes.push((m_verts, m_ofs));
        }
    }
    if lod0_meshes.len() != parsed.lod0_sg_vvd_indices.len() {
        return None;
    }
    // Verify vertex counts match every strip group before applying
    for ((m_verts, _), sg_vvd) in lod0_meshes.iter().zip(parsed.lod0_sg_vvd_indices.iter()) {
        if *m_verts != sg_vvd.len() {
            return None;
        }
    }

    let mut out = vec![None; parsed.vertices.len()];
    for ((m_verts, m_ofs), sg_vvd) in lod0_meshes.iter().zip(parsed.lod0_sg_vvd_indices.iter()) {
        for v in 0..*m_verts {
            let vvd_idx = sg_vvd[v] as usize;
            if vvd_idx >= out.len() {
                continue;
            }
            let off = m_ofs + v * 4;
            // VRAD writes BGRA8 (`vradstaticprops.cpp:1585`)
            let b = bytes[off] as f32 / 255.0;
            let g = bytes[off + 1] as f32 / 255.0;
            let r = bytes[off + 2] as f32 / 255.0;
            // Exact Valve `common_vs_fxc.h` `GammaToLinear(col * cOverbright)` * map lightmap scale
            let lr = ((r * 2.0).powf(2.2) * lm_scale).clamp(0.008, 6.5);
            let lg = ((g * 2.0).powf(2.2) * lm_scale).clamp(0.008, 6.5);
            let lb = ((b * 2.0).powf(2.2) * lm_scale).clamp(0.008, 6.5);
            out[vvd_idx] = Some([lr, lg, lb]);
        }
    }
    Some(out)
}

/// Parse static point, spotlight, and surface lamps from `LUMP_WORLDLIGHTS_HDR` (fallback `LUMP_WORLDLIGHTS`).
fn load_world_lights<F>(read_lump: &F, lumps: &[LumpDir; 64]) -> Vec<WorldLight>
where
    F: Fn(usize) -> Result<Vec<u8>, String>,
{
    let raw = if lumps[LUMP_WORLDLIGHTS_HDR].len >= 88 {
        read_lump(LUMP_WORLDLIGHTS_HDR).unwrap_or_default()
    } else if lumps[LUMP_WORLDLIGHTS].len >= 88 {
        read_lump(LUMP_WORLDLIGHTS).unwrap_or_default()
    } else {
        return Vec::new();
    };
    let mut lights = Vec::with_capacity(raw.len() / 88);
    for c in raw.chunks_exact(88) {
        let ltype = i32_le(c, 40);
        // Keep emit_surface (0), emit_point (1), emit_spotlight (2) — skip global sun/sky (3, 5)
        if ltype != 0 && ltype != 1 && ltype != 2 {
            continue;
        }
        let intensity = [f32_le(c, 12), f32_le(c, 16), f32_le(c, 20)];
        if intensity[0] <= 0.01 && intensity[1] <= 0.01 && intensity[2] <= 0.01 {
            continue;
        }
        lights.push(WorldLight {
            origin: [f32_le(c, 0), f32_le(c, 4), f32_le(c, 8)],
            intensity,
            normal: norm3([f32_le(c, 24), f32_le(c, 28), f32_le(c, 32)]),
            ltype,
            stopdot: f32_le(c, 48),
            stopdot2: f32_le(c, 52),
            exponent: f32_le(c, 56),
            radius: f32_le(c, 60).max(0.0),
            const_attn: f32_le(c, 64).max(0.0),
            lin_attn: f32_le(c, 68).max(0.0),
            quad_attn: f32_le(c, 72).max(0.0),
        });
    }
    lights
}

fn load_leaf_ambient_cubes<F>(read_lump: &F, lumps: &[LumpDir; 64]) -> Vec<Option<AmbientCube>>
where
    F: Fn(usize) -> Result<Vec<u8>, String>,
{
    let (idx_raw, lit_raw) = if lumps[LUMP_LEAF_AMBIENT_INDEX_HDR].len > 0
        && lumps[LUMP_LEAF_AMBIENT_LIGHTING_HDR].len > 0
    {
        (
            read_lump(LUMP_LEAF_AMBIENT_INDEX_HDR).unwrap_or_default(),
            read_lump(LUMP_LEAF_AMBIENT_LIGHTING_HDR).unwrap_or_default(),
        )
    } else {
        (
            read_lump(LUMP_LEAF_AMBIENT_INDEX).unwrap_or_default(),
            read_lump(LUMP_LEAF_AMBIENT_LIGHTING).unwrap_or_default(),
        )
    };
    if idx_raw.is_empty() || lit_raw.is_empty() {
        return Vec::new();
    }

    let sample_count_total = lit_raw.len() / 28;
    let mut out = Vec::with_capacity(idx_raw.len() / 4);
    for c in idx_raw.chunks_exact(4) {
        let count = u16_le(c, 0) as usize;
        let first = u16_le(c, 2) as usize;
        if count == 0 || first >= sample_count_total {
            out.push(None);
            continue;
        }
        let n = count.min(4).min(sample_count_total - first);
        let mut accum = [[0.0f32; 3]; 6];
        for s in 0..n {
            let base = (first + s) * 28;
            for face in 0..6 {
                // Exact Valve `ColorRGBExp32ToVector` (`modelloader.cpp:6120`):
                // Leaf ambient cubes encode `r * 2^exp` (255x larger than TexLightToLinear)!
                let rgb = decode_rgbexp32_cube(&lit_raw[base + face * 4..base + face * 4 + 4]);
                for k in 0..3 {
                    accum[face][k] += rgb[k];
                }
            }
        }
        let inv = 1.0 / n as f32;
        for face in 0..6 {
            for k in 0..3 {
                accum[face][k] *= inv;
            }
        }
        out.push(Some(AmbientCube { faces: accum }));
    }
    out
}

// =============================================================================
// ENTITIES & SKYBOX LOADING
// =============================================================================

fn parse_entities(raw: &[u8]) -> ParsedEntities {
    let text = String::from_utf8_lossy(raw);
    let mut skyname = String::new();
    let mut env = BspEnvironment::default();
    let mut sky_cameras = Vec::new();
    let mut brush_entities = Vec::new();
    let mut got_light_env = false;
    let mut got_fog = false;
    let mut got_shadow_ctrl = false;
    let mut color_lut_file: Option<(String, f32)> = None;
    let mut tonemap_min: Option<f32> = None;
    let mut tonemap_max: Option<f32> = None;
    let mut tonemap_bloom: Option<f32> = None;

    let mut cur: HashMap<String, String> = HashMap::new();
    let mut on_map_spawn: Vec<String> = Vec::new();
    for line in text.lines() {
        let s = line.trim();
        if s == "{" {
            cur.clear();
            on_map_spawn.clear();
        } else if s == "}" {
            let cn = cur.get("classname").map(|x| x.as_str()).unwrap_or("");
            match cn {
                "worldspawn" => {
                    if let Some(sky) = cur.get("skyname") {
                        skyname = sky.clone();
                    }
                }
                "sky_camera" => {
                    let origin = cur
                        .get("origin")
                        .and_then(|v| parse_vec3(v))
                        .unwrap_or([0.0; 3]);
                    let scale = cur
                        .get("scale")
                        .and_then(|v| v.trim().parse::<f32>().ok())
                        .filter(|&s| s >= 1.0 && s <= 256.0)
                        .unwrap_or(16.0);
                    let fog_color = cur
                        .get("fogcolor")
                        .and_then(|v| parse_rgb255(v))
                        .unwrap_or(env.fog_color);
                    let fog_start = cur
                        .get("fogstart")
                        .and_then(|v| v.trim().parse::<f32>().ok())
                        .unwrap_or(500.0);
                    let fog_end = cur
                        .get("fogend")
                        .and_then(|v| v.trim().parse::<f32>().ok())
                        .unwrap_or(10000.0)
                        .max(fog_start + 500.0);
                    let fog_max_density = cur
                        .get("fogmaxdensity")
                        .and_then(|v| v.trim().parse::<f32>().ok())
                        .unwrap_or(0.8)
                        .clamp(0.0, 0.92);
                    let fog_enable = cur.get("fogenable").map(|v| v != "0").unwrap_or(true);
                    let tname = cur.get("targetname").cloned().unwrap_or_default();
                    sky_cameras.push((
                        tname,
                        SkyCameraInfo {
                            origin,
                            scale,
                            fog_color,
                            fog_start,
                            fog_end,
                            fog_max_density,
                            fog_enable,
                        },
                    ));
                }
                "light_environment" if !got_light_env => {
                    got_light_env = true;
                    let angles = cur
                        .get("angles")
                        .and_then(|v| parse_vec3(v))
                        .unwrap_or([-45.0, 200.0, 0.0]);
                    let pitch = cur
                        .get("pitch")
                        .and_then(|v| v.trim().parse::<f32>().ok())
                        .unwrap_or(angles[0]);
                    let p = pitch.to_radians();
                    let y = angles[1].to_radians();
                    let shine = [p.cos() * y.cos(), p.cos() * y.sin(), -p.sin()];
                    env.sun_dir = norm3([-shine[0], -shine[1], (-shine[2]).max(0.18)]);

                    let light_str = cur
                        .get("_lighthdr")
                        .filter(|v| !v.starts_with("-1"))
                        .or_else(|| cur.get("_light"));
                    if let Some((rgb, bright)) = light_str.and_then(|v| parse_light_rgba(v)) {
                        let scale_hdr = cur
                            .get("_lightscalehdr")
                            .and_then(|v| v.trim().parse::<f32>().ok())
                            .unwrap_or(1.0)
                            .clamp(0.25, 2.0);
                        let gain = ((bright * scale_hdr) / 450.0).clamp(0.15, 2.0);
                        env.sun_color = [rgb[0] * gain, rgb[1] * gain, rgb[2] * gain];
                    }
                    let amb_str = cur
                        .get("_ambienthdr")
                        .filter(|v| !v.starts_with("-1"))
                        .or_else(|| cur.get("_ambient"));
                    if let Some((rgb, bright)) = amb_str.and_then(|v| parse_light_rgba(v)) {
                        let scale_hdr = cur
                            .get("_ambientscalehdr")
                            .and_then(|v| v.trim().parse::<f32>().ok())
                            .unwrap_or(1.0)
                            .clamp(0.25, 2.0);
                        let gain = ((bright * scale_hdr) / 400.0).clamp(0.08, 1.4);
                        env.ambient_color = [rgb[0] * gain, rgb[1] * gain, rgb[2] * gain];
                    }
                }
                "env_fog_controller" if !got_fog => {
                    got_fog = true;
                    let enabled = cur.get("fogenable").map(|v| v != "0").unwrap_or(true);
                    if let Some(rgb) = cur.get("fogcolor").and_then(|v| parse_rgb255(v)) {
                        env.fog_color = rgb;
                    }
                    if let Some(fs) = cur.get("fogstart").and_then(|v| v.trim().parse::<f32>().ok())
                    {
                        env.fog_start = fs.max(50.0);
                    }
                    if let Some(fe) = cur.get("fogend").and_then(|v| v.trim().parse::<f32>().ok()) {
                        env.fog_end = fe.max(env.fog_start + 500.0);
                    }
                    if let Some(fd) = cur
                        .get("fogmaxdensity")
                        .and_then(|v| v.trim().parse::<f32>().ok())
                    {
                        env.fog_max_density = if enabled { fd.clamp(0.0, 0.85) } else { 0.0 };
                    } else if !enabled {
                        env.fog_max_density = 0.0;
                    }
                }
                "shadow_control" if !got_shadow_ctrl => {
                    got_shadow_ctrl = true;
                    if let Some(rgb) = cur.get("color").and_then(|v| parse_rgb255(v)) {
                        env.shadow_color = rgb;
                    }
                }
                "color_correction" => {
                    let disabled = cur.get("startdisabled").map(|s| s == "1").unwrap_or(false);
                    if !disabled {
                        if let Some(fname) = cur.get("filename").filter(|f| !f.is_empty()) {
                            let min_f = cur
                                .get("minfalloff")
                                .and_then(|v| v.trim().parse::<f32>().ok())
                                .unwrap_or(-1.0);
                            let max_f = cur
                                .get("maxfalloff")
                                .and_then(|v| v.trim().parse::<f32>().ok())
                                .unwrap_or(-1.0);
                            let weight = cur
                                .get("maxweight")
                                .and_then(|v| v.trim().parse::<f32>().ok())
                                .unwrap_or(1.0)
                                .clamp(0.0, 1.0);
                            let is_global = min_f < 0.0 || max_f < 0.0;
                            if weight > 0.01 && (is_global || color_lut_file.is_none()) {
                                color_lut_file = Some((fname.replace('\\', "/"), weight));
                            }
                        }
                    }
                }
                "logic_auto" => {
                    for out_val in &on_map_spawn {
                        // Valve entity I/O outputs use comma or \x1b separators:
                        // `target,InputName,Param,Delay,Refire`
                        let sep = if out_val.contains('\x1b') { '\x1b' } else { ',' };
                        let parts: Vec<&str> = out_val.split(sep).collect();
                        if parts.len() >= 3 {
                            let input = parts[1].trim();
                            if let Ok(v) = parts[2].trim().parse::<f32>() {
                                if v.is_finite() {
                                    if input.eq_ignore_ascii_case("SetAutoExposureMin") {
                                        tonemap_min = Some(v.clamp(0.25, 2.5));
                                    } else if input.eq_ignore_ascii_case("SetAutoExposureMax") {
                                        tonemap_max = Some(v.clamp(0.35, 3.0));
                                    } else if input.eq_ignore_ascii_case("SetBloomScale") {
                                        tonemap_bloom = Some(v.clamp(0.0, 2.0));
                                    }
                                }
                            }
                        }
                    }
                }
                "func_brush"
                | "func_illusionary"
                | "func_wall"
                | "func_wall_toggle"
                | "func_breakable" => {
                    let disabled = cur.get("startdisabled").map(|s| s == "1").unwrap_or(false);
                    let dont_render = cur.get("rendermode").map(|s| s == "10").unwrap_or(false);
                    if !disabled && !dont_render {
                        if let Some(m) = cur.get("model").and_then(|s| s.strip_prefix('*')) {
                            if let Ok(model_idx) = m.parse::<usize>() {
                                if model_idx > 0 {
                                    let origin = cur
                                        .get("origin")
                                        .and_then(|v| parse_vec3(v))
                                        .unwrap_or([0.0; 3]);
                                    let angles = cur
                                        .get("angles")
                                        .and_then(|v| parse_vec3(v))
                                        .unwrap_or([0.0; 3]);
                                    brush_entities.push(BrushEntityInstance {
                                        model_idx,
                                        origin,
                                        angles,
                                    });
                                }
                            }
                        }
                    }
                }
                _ => {}
            }
        } else if s.starts_with('"') {
            if let Some((k, v)) = parse_ent_kv(s) {
                let kl = k.to_ascii_lowercase();
                if kl == "onmapspawn" {
                    on_map_spawn.push(v);
                } else {
                    cur.insert(kl, v);
                }
            }
        }
    }

    if let (Some(lo), Some(hi)) = (tonemap_min, tonemap_max) {
        env.tonemap_exposure = ((lo + hi) * 0.56).clamp(0.55, 1.35);
    } else if let Some(hi) = tonemap_max {
        env.tonemap_exposure = (hi * 0.88).clamp(0.55, 1.35);
    }
    if let Some(bs) = tonemap_bloom {
        env.tonemap_bloom_scale = bs;
    }

    ParsedEntities {
        skyname,
        env,
        sky_cameras,
        brush_entities,
        color_lut_file,
    }
}

fn load_skybox_faces(
    assets: &AssetStore,
    skyname: &str,
    textures: &mut Vec<DecodedVtf>,
    vtf_cache: &mut HashMap<String, u32>,
    env: &mut BspEnvironment,
) {
    let suffixes = ["rt", "bk", "lf", "ft", "up", "dn"];
    let clean = skyname.trim().to_ascii_lowercase();
    let base_candidates: Vec<String> = if let Some(no_hdr) = clean.strip_suffix("_hdr") {
        vec![clean.clone(), no_hdr.to_string()]
    } else {
        vec![clean.clone(), format!("{clean}_hdr")]
    };

    for base in base_candidates {
        let mut ids = [0u32; 6];
        let mut scales = [1.0f32; 6];
        let mut loaded = 0usize;
        let mut any_fp16 = false;
        for (i, suf) in suffixes.iter().enumerate() {
            let mat = format!("skybox/{base}{suf}");
            let vmt = assets.resolve_vmt(&mat);
            let slot_opt = vmt
                .hdr_compressed_texture
                .as_deref()
                .and_then(|p| {
                    let cache_key = format!("rgbs:{p}:{:.2},{:.2},{:.2}", vmt.color_tint[0], vmt.color_tint[1], vmt.color_tint[2]);
                    if let Some(&slot) = vtf_cache.get(&cache_key) {
                        return Some(slot);
                    }
                    if textures.len() >= MAX_WORLD_TEXTURES {
                        return None;
                    }
                    let bytes = assets.read_file(p)?;
                    let decoded = decode_vtf_rgbs_hdr(&bytes, vmt.color_tint)?;
                    let slot = textures.len() as u32;
                    textures.push(decoded);
                    vtf_cache.insert(cache_key, slot);
                    Some(slot)
                })
                .or_else(|| {
                    vmt.hdr_basetexture
                        .as_deref()
                        .and_then(|p| load_vtf_cached(assets, p, textures, vtf_cache))
                })
                .or_else(|| {
                    vmt.basetexture
                        .as_deref()
                        .and_then(|p| load_vtf_cached(assets, p, textures, vtf_cache))
                });
            if let Some(slot) = slot_opt {
                ids[i] = slot;
                let tex = &textures[slot as usize];
                if tex.format == GpuTexFormat::Rgba16Sfloat {
                    any_fp16 = true;
                }
                let is_half = i < 4 && (vmt.half_height_sky || tex.height * 2 == tex.width);
                scales[i] = if is_half { 2.0 } else { 1.0 };
                loaded += 1;
            }
        }
        if loaded >= 4 {
            let fallback = ids[0].max(ids[3]).max(ids[4]);
            for id in &mut ids {
                if *id == 0 {
                    *id = fallback;
                }
            }
            env.sky_tex_ids = ids;
            env.sky_v_scale = scales;
            env.has_skybox = true;
            env.has_hdr_skybox = any_fp16;
            return;
        }
    }
}

fn load_fx_sprites(
    assets: &AssetStore,
    textures: &mut Vec<DecodedVtf>,
    vtf_cache: &mut HashMap<String, u32>,
    env: &mut BspEnvironment,
) {
    const FX_CANDIDATES: [&[&str]; 6] = [
        // 0: soft radial glow / rocket exhaust / crit halo / sticky LED
        &["materials/effects/softglow.vtf", "materials/effects/brightglow_y.vtf"],
        // 1: billowing cartoon smoke puff
        &["materials/effects/largesmoke.vtf", "materials/effects/wispy_smoke.vtf"],
        // 2: fiery explosion / burning cloud
        &["materials/effects/fire_cloud2.vtf", "materials/effects/fireball.vtf"],
        // 3: medigun healing beam curl
        &["materials/effects/medicbeam_curl.vtf", "materials/effects/beam_generic_2.vtf"],
        // 4: rocket smoke ribbon / tracer streak
        &["materials/effects/beam_generic_2.vtf", "materials/effects/beam001.vtf"],
        // 5: muzzle flash star
        &["materials/effects/starflash01.vtf", "materials/effects/star001.vtf"],
    ];
    for (slot_idx, cands) in FX_CANDIDATES.iter().enumerate() {
        for &path in *cands {
            if let Some(id) = load_vtf_cached(assets, path, textures, vtf_cache) {
                env.fx_tex_ids[slot_idx] = id;
                break;
            }
        }
    }
}

fn fallback_cubemap() -> DecodedCubemap {
    let mut data = Vec::with_capacity(6 * 4);
    for _ in 0..6 {
        data.extend_from_slice(&[64u8, 72, 84, 255]);
    }
    DecodedCubemap {
        size: 1,
        format: GpuTexFormat::Rgba8Srgb,
        mips: vec![crate::vtf::DecodedMip {
            width: 1,
            height: 1,
            offset: 0,
            size: data.len(),
        }],
        data,
    }
}

fn load_bsp_cubemaps(
    assets: &AssetStore,
    map_stem: &str,
    cubemaps_raw: &[u8],
) -> (Vec<DecodedCubemap>, Vec<CubemapProbe>, bool) {
    // Discover internal `materials/maps/<dir>/` prefix from pakfile (handles renamed BSPs too!)
    let mut map_dirs: Vec<String> = Vec::new();
    if !map_stem.is_empty() {
        map_dirs.push(format!("materials/maps/{map_stem}/"));
    }
    if let Some(pak) = &assets.pak {
        for name in pak.entry_names() {
            if let Some(rest) = name.strip_prefix("materials/maps/") {
                if let Some((dir, file)) = rest.split_once('/') {
                    if file.ends_with(".vtf")
                        && (file.starts_with('c') || file.starts_with("cubemapdefault"))
                    {
                        let pref = format!("materials/maps/{dir}/");
                        if !map_dirs.contains(&pref) {
                            map_dirs.push(pref);
                        }
                    }
                }
            }
        }
    }

    let load_cube_name = |fname_no_ext: &str| -> Option<DecodedCubemap> {
        for pref in &map_dirs {
            for ext in [".hdr.vtf", ".vtf"] {
                let p = format!("{pref}{fname_no_ext}{ext}");
                if let Some(bytes) = assets.read_file(&p) {
                    if let Some(cm) = decode_vtf_cubemap(&bytes) {
                        return Some(cm);
                    }
                }
            }
        }
        None
    };

    let mut cubemaps: Vec<DecodedCubemap> = Vec::new();
    let mut probes: Vec<CubemapProbe> = Vec::new();
    let mut default_loaded = false;

    if let Some(def_cm) = load_cube_name("cubemapdefault") {
        cubemaps.push(def_cm);
        default_loaded = true;
    } else {
        cubemaps.push(fallback_cubemap());
    }

    // Parse `dcubemapsample_t` (origin: [i32; 3], size: i32 = 16 bytes)
    let raw_probes: Vec<[i32; 3]> = cubemaps_raw
        .chunks_exact(16)
        .map(|c| [i32_le(c, 0), i32_le(c, 4), i32_le(c, 8)])
        .collect();

    if !raw_probes.is_empty() {
        let max_slots = MAX_CUBEMAPS - 1;
        let step = if raw_probes.len() > max_slots {
            (raw_probes.len() as f32 / max_slots as f32).max(1.0)
        } else {
            1.0
        };
        let mut cursor = 0.0f32;
        while (cursor as usize) < raw_probes.len() && cubemaps.len() < MAX_CUBEMAPS {
            let o = raw_probes[cursor as usize];
            let fname = format!("c{}_{}_{}", o[0], o[1], o[2]);
            if let Some(cm) = load_cube_name(&fname) {
                let slot = cubemaps.len() as u32;
                if !default_loaded {
                    cubemaps[0] = cm.clone();
                    default_loaded = true;
                }
                cubemaps.push(cm);
                probes.push(CubemapProbe {
                    pos: [o[0] as f32, o[1] as f32, o[2] as f32],
                    slot,
                });
            }
            cursor += step;
        }
    }

    let has_any = default_loaded || !probes.is_empty();
    (cubemaps, probes, has_any)
}

fn load_vtf_cached(
    assets: &AssetStore,
    vtf_path: &str,
    textures: &mut Vec<DecodedVtf>,
    vtf_cache: &mut HashMap<String, u32>,
) -> Option<u32> {
    if let Some(&slot) = vtf_cache.get(vtf_path) {
        return Some(slot);
    }
    if textures.len() >= MAX_WORLD_TEXTURES {
        return None;
    }
    let bytes = assets.read_file(vtf_path)?;
    let decoded = decode_vtf(&bytes)?;
    let slot = textures.len() as u32;
    textures.push(decoded);
    vtf_cache.insert(vtf_path.to_string(), slot);
    Some(slot)
}

fn load_vtf_linear_cached(
    assets: &AssetStore,
    vtf_path: &str,
    textures: &mut Vec<DecodedVtf>,
    vtf_cache: &mut HashMap<String, u32>,
) -> Option<u32> {
    let key = format!("L:{vtf_path}");
    if let Some(&slot) = vtf_cache.get(&key) {
        return Some(slot);
    }
    if textures.len() >= MAX_WORLD_TEXTURES {
        return None;
    }
    let bytes = assets.read_file(vtf_path)?;
    let decoded = decode_vtf_linear(&bytes)?;
    let slot = textures.len() as u32;
    textures.push(decoded);
    vtf_cache.insert(key, slot);
    Some(slot)
}

/// Exact Valve `AngleMatrix(QAngle(pitch, yaw, roll))` from `mathlib_base.cpp`.
pub fn angle_matrix(angles_deg: [f32; 3]) -> [[f32; 3]; 3] {
    let (sp, cp) = angles_deg[0].to_radians().sin_cos();
    let (sy, cy) = angles_deg[1].to_radians().sin_cos();
    let (sr, cr) = angles_deg[2].to_radians().sin_cos();

    let crcy = cr * cy;
    let crsy = cr * sy;
    let srcy = sr * cy;
    let srsy = sr * sy;

    [
        [cp * cy, sp * srcy - crsy, sp * crcy + srsy],
        [cp * sy, sp * srsy + crcy, sp * crsy - srcy],
        [-sp, sr * cp, cr * cp],
    ]
}

#[inline]
fn mul_mat3(m: [[f32; 3]; 3], v: [f32; 3]) -> [f32; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

#[inline]
fn decode_rgbexp32(b: &[u8]) -> [f32; 3] {
    let scale = 2.0f32.powi(b[3] as i8 as i32) / 255.0;
    [b[0] as f32 * scale, b[1] as f32 * scale, b[2] as f32 * scale]
}

/// Exact Valve `ColorRGBExp32ToVector` (`mathlib/color_conversion.cpp:454`) used for `LUMP_LEAF_AMBIENT_LIGHTING*`.
#[inline]
fn decode_rgbexp32_cube(b: &[u8]) -> [f32; 3] {
    let scale = 2.0f32.powi(b[3] as i8 as i32);
    [b[0] as f32 * scale, b[1] as f32 * scale, b[2] as f32 * scale]
}

fn parse_ent_kv(line: &str) -> Option<(String, String)> {
    let mut parts = line.split('"');
    let _pre = parts.next()?;
    let k = parts.next()?;
    let _mid = parts.next()?;
    let v = parts.next()?;
    Some((k.to_string(), v.to_string()))
}

fn parse_vec3(s: &str) -> Option<[f32; 3]> {
    let mut it = s.split_whitespace().filter_map(|p| p.parse::<f32>().ok());
    Some([it.next()?, it.next()?, it.next()?])
}

fn parse_rgb255(s: &str) -> Option<[f32; 3]> {
    let v = parse_vec3(s)?;
    Some([
        (v[0] / 255.0).clamp(0.0, 1.0).powf(2.2),
        (v[1] / 255.0).clamp(0.0, 1.0).powf(2.2),
        (v[2] / 255.0).clamp(0.0, 1.0).powf(2.2),
    ])
}

fn parse_light_rgba(s: &str) -> Option<([f32; 3], f32)> {
    let mut it = s.split_whitespace().filter_map(|p| p.parse::<f32>().ok());
    let r = (it.next()? / 255.0).clamp(0.0, 1.0).powf(2.2);
    let g = (it.next()? / 255.0).clamp(0.0, 1.0).powf(2.2);
    let b = (it.next()? / 255.0).clamp(0.0, 1.0).powf(2.2);
    let bright = it.next().unwrap_or(400.0);
    Some(([r, g, b], bright))
}

/// Decompress Valve's `LZMA` BSP lump (`b"LZMA"`, `u32 actualSize`, `u32 lzmaSize`, `u8 props[5]`, stream).
fn decompress_valve_lzma(raw: &[u8]) -> Result<Vec<u8>, String> {
    let actual_size = u32::from_le_bytes(raw[4..8].try_into().unwrap()) as u64;
    let lzma_size = u32::from_le_bytes(raw[8..12].try_into().unwrap()) as usize;
    let payload_end = (17 + lzma_size).min(raw.len());
    let mut std_lzma = Vec::with_capacity(13 + (payload_end - 17));
    std_lzma.extend_from_slice(&raw[12..17]);
    std_lzma.extend_from_slice(&actual_size.to_le_bytes());
    std_lzma.extend_from_slice(&raw[17..payload_end]);

    let mut out = Vec::with_capacity(actual_size as usize);
    let mut cursor = Cursor::new(&std_lzma);
    lzma_rs::lzma_decompress(&mut cursor, &mut out)
        .map_err(|e| format!("LZMA BSP lump decompress failed: {e}"))?;
    Ok(out)
}

#[inline]
fn f32_le(b: &[u8], o: usize) -> f32 {
    f32::from_le_bytes(b[o..o + 4].try_into().unwrap())
}
#[inline]
fn i32_le(b: &[u8], o: usize) -> i32 {
    i32::from_le_bytes(b[o..o + 4].try_into().unwrap())
}
#[inline]
fn u16_le(b: &[u8], o: usize) -> u16 {
    u16::from_le_bytes(b[o..o + 2].try_into().unwrap())
}
#[inline]
fn i16_le(b: &[u8], o: usize) -> i16 {
    i16::from_le_bytes(b[o..o + 2].try_into().unwrap())
}
#[inline]
fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
#[inline]
fn dot4(p: [f32; 3], v: [f32; 4]) -> f32 {
    p[0] * v[0] + p[1] * v[1] + p[2] * v[2] + v[3]
}
#[inline]
fn lerp3(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    ]
}
#[inline]
fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
#[inline]
fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
#[inline]
fn norm3(v: [f32; 3]) -> [f32; 3] {
    let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if l > 1e-6 {
        [v[0] / l, v[1] / l, v[2] / l]
    } else {
        [0.0, 0.0, 1.0]
    }
}
#[inline]
fn dist3_sq(a: [f32; 3], b: [f32; 3]) -> f32 {
    let d = sub3(a, b);
    d[0] * d[0] + d[1] * d[1] + d[2] * d[2]
}
