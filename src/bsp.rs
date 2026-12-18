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
use crate::vpk::{decompress_lzma1, shared_tf2_vpks, AssetStore, VmtInfo, ZipPak};
use crate::vtf::{
    decode_vtf, decode_vtf_cubemap, decode_vtf_linear, decode_vtf_rgbs_hdr, f32_to_f16,
    DecodedCubemap, DecodedVtf, GpuTexFormat,
};
use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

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
        self.eval_world_lights_from_slice(&self.world_lights, pos, n, is_nocull, lm_scale)
    }

    fn eval_world_lights_from_slice(
        &self,
        lights: &[WorldLight],
        pos: [f32; 3],
        n: [f32; 3],
        is_nocull: bool,
        lm_scale: f32,
    ) -> [f32; 3] {
        if lights.is_empty() {
            return [0.0; 3];
        }
        let mut acc = [0.0f32; 3];
        for wl in lights {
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
/// Grows backing memory lazily in 512-row slabs so maps only touch the rows they actually pack!
struct LightmapAtlas {
    width: u32,
    max_height: u32,
    alloc_height: u32,
    pixels: Vec<u16>,
    def_f16: u16,
    one_f16: u16,
    exp_lut: [f32; 256],
    cur_x: u32,
    cur_y: u32,
    row_h: u32,
}

impl LightmapAtlas {
    fn new(width: u32, max_height: u32, scale: f32) -> Self {
        let def_f16 = f32_to_f16(0.55);
        let one_f16 = f32_to_f16(1.0);
        let init_h = 512.min(max_height);
        let mut pixels = vec![def_f16; (width * init_h * 4) as usize];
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
        let mut exp_lut = [0.0f32; 256];
        for b in 0..256usize {
            exp_lut[b] = (2.0f32.powi((b as u8 as i8) as i32) / 255.0) * scale;
        }
        Self {
            width,
            max_height,
            alloc_height: init_h,
            pixels,
            def_f16,
            one_f16,
            exp_lut,
            cur_x: 6,
            cur_y: 0,
            row_h: 6,
        }
    }

    #[inline(always)]
    fn decode_texel(&self, b: &[u8]) -> [u16; 4] {
        let sc = self.exp_lut[b[3] as usize];
        [
            f32_to_f16((b[0] as f32 * sc).min(32.0)),
            f32_to_f16((b[1] as f32 * sc).min(32.0)),
            f32_to_f16((b[2] as f32 * sc).min(32.0)),
            self.one_f16,
        ]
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
        let lw_u = lw as usize;
        let lh_u = lh as usize;
        let needed = lw_u * lh_u * 4;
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
        if self.cur_y + ph > self.max_height {
            return None;
        }
        let ox = self.cur_x;
        let oy = self.cur_y;
        self.cur_x += pw;
        self.row_h = self.row_h.max(ph);

        let needed_h = oy + ph;
        if needed_h > self.alloc_height {
            let new_h = ((needed_h + 511) & !511).min(self.max_height);
            self.pixels
                .resize((self.width * new_h * 4) as usize, self.def_f16);
            self.alloc_height = new_h;
        }

        let w_stride = (self.width * 4) as usize;
        let ox_u = ox as usize;
        let oy_u = oy as usize;

        // Decode interior `lw x lh` rows directly with left/right 1px clamped borders
        for ly in 0..lh_u {
            let src_row = start + ly * lw_u * 4;
            let dst_row = (oy_u + ly + 1) * w_stride + ox_u * 4;
            let first = self.decode_texel(&lighting[src_row..src_row + 4]);
            self.pixels[dst_row..dst_row + 4].copy_from_slice(&first);
            self.pixels[dst_row + 4..dst_row + 8].copy_from_slice(&first);
            for lx in 1..lw_u {
                let s = src_row + lx * 4;
                let px = self.decode_texel(&lighting[s..s + 4]);
                let d = dst_row + (lx + 1) * 4;
                self.pixels[d..d + 4].copy_from_slice(&px);
            }
            let last_src = dst_row + lw_u * 4;
            let last_dst = dst_row + (lw_u + 1) * 4;
            self.pixels.copy_within(last_src..last_src + 4, last_dst);
        }
        // Copy top and bottom 1px clamped border rows directly from first & last interior rows
        let row_elems = (pw as usize) * 4;
        let top_src = (oy_u + 1) * w_stride + ox_u * 4;
        let top_dst = oy_u * w_stride + ox_u * 4;
        self.pixels
            .copy_within(top_src..top_src + row_elems, top_dst);
        let bot_src = (oy_u + lh_u) * w_stride + ox_u * 4;
        let bot_dst = (oy_u + lh_u + 1) * w_stride + ox_u * 4;
        self.pixels
            .copy_within(bot_src..bot_src + row_elems, bot_dst);

        let inv_w = 1.0 / self.width as f32;
        let inv_h = 1.0 / self.max_height as f32;
        Some((
            (ox + 1) as f32 * inv_w,
            (oy + 1) as f32 * inv_h,
            lw as f32 * inv_w,
            lh as f32 * inv_h,
        ))
    }

    /// Trim unused trailing rows (rounded to 64px) and return `(final_height, v_uv_scale)`.
    fn trim_unused_rows(&mut self) -> (u32, f32) {
        let used = ((self.cur_y + self.row_h + 63) & !63).clamp(64, self.max_height);
        let v_scale = self.max_height as f32 / used as f32;
        let target_len = (self.width * used * 4) as usize;
        if target_len > self.pixels.len() {
            self.pixels.resize(target_len, self.def_f16);
        } else {
            self.pixels.truncate(target_len);
        }
        self.alloc_height = used;
        (used, v_scale)
    }
}

fn bsp_worker_threads() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .clamp(1, 16)
}

#[inline]
fn is_skip_tool_tex(lower: &str) -> bool {
    lower.starts_with("tools/")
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
        || lower.contains("toolsfog")
}

struct SprpInstance {
    prop_idx: usize,
    origin: [f32; 3],
    angles: [f32; 3],
    prop_type: usize,
    first_leaf: usize,
    p_leaf_cnt: usize,
    skin: i32,
    lighting_origin: Option<[f32; 3]>,
    uniform_scale: f32,
}

struct ParsedSprp {
    dict_names: Vec<String>,
    prop_leaves: Vec<u16>,
    instances: Vec<SprpInstance>,
    used_prop_types: Vec<usize>,
    used_type_skins: Vec<(usize, i32)>,
}

fn parse_sprp_header(raw: &[u8], sprp_version: u16) -> Option<ParsedSprp> {
    if raw.len() < 12 {
        return None;
    }
    let mut pos = 0usize;
    let dict_count = i32_le(raw, pos).max(0) as usize;
    pos += 4;
    if pos + dict_count * 128 > raw.len() {
        return None;
    }
    let mut dict_names: Vec<String> = Vec::with_capacity(dict_count);
    for i in 0..dict_count {
        let slice = &raw[pos + i * 128..pos + (i + 1) * 128];
        let end = slice.iter().position(|&b| b == 0).unwrap_or(128);
        dict_names.push(String::from_utf8_lossy(&slice[..end]).into_owned());
    }
    pos += dict_count * 128;

    if pos + 4 > raw.len() {
        return None;
    }
    let leaf_count = i32_le(raw, pos).max(0) as usize;
    pos += 4;
    if pos + leaf_count * 2 > raw.len() {
        return None;
    }
    let mut prop_leaves: Vec<u16> = Vec::with_capacity(leaf_count);
    for i in 0..leaf_count {
        prop_leaves.push(u16_le(raw, pos + i * 2));
    }
    pos += leaf_count * 2;

    if pos + 4 > raw.len() {
        return None;
    }
    let prop_count = i32_le(raw, pos).max(0) as usize;
    pos += 4;
    if prop_count == 0 || pos >= raw.len() {
        return None;
    }
    let rem = raw.len() - pos;
    let stride = rem / prop_count;
    if stride < 56 {
        return None;
    }

    let mut instances = Vec::with_capacity(prop_count);
    let mut pt_seen = vec![false; dict_count];
    let mut used_prop_types = Vec::with_capacity(dict_count);
    let mut type_skin_seen: HashMap<(usize, i32), ()> = HashMap::with_capacity(dict_count * 2);
    let mut used_type_skins = Vec::with_capacity(dict_count * 2);

    for i in 0..prop_count {
        let o = pos + i * stride;
        if o + 36 > raw.len() {
            break;
        }
        let origin = [f32_le(raw, o), f32_le(raw, o + 4), f32_le(raw, o + 8)];
        let angles = [f32_le(raw, o + 12), f32_le(raw, o + 16), f32_le(raw, o + 20)];
        let prop_type = u16_le(raw, o + 24) as usize;
        if prop_type >= dict_count {
            continue;
        }
        let first_leaf = u16_le(raw, o + 26) as usize;
        let p_leaf_cnt = u16_le(raw, o + 28) as usize;
        let flags_u8 = raw.get(o + 31).copied().unwrap_or(0);
        let skin = i32_le(raw, o + 32);
        let flags_v10 = if sprp_version >= 9 && stride >= 68 {
            i32_le(raw, o + 64) as u32
        } else {
            flags_u8 as u32
        };
        let use_lighting_origin = ((flags_u8 as u32 | flags_v10) & 0x02) != 0 && stride >= 56;
        let lighting_origin = if use_lighting_origin {
            let lo = [f32_le(raw, o + 44), f32_le(raw, o + 48), f32_le(raw, o + 52)];
            if lo[0].is_finite() && lo[1].is_finite() && lo[2].is_finite() {
                Some(lo)
            } else {
                None
            }
        } else {
            None
        };
        let uniform_scale = if sprp_version >= 11 && stride >= 76 {
            let sc = f32_le(raw, o + 72);
            if sc.is_finite() && sc > 0.05 && sc < 20.0 {
                sc
            } else {
                1.0
            }
        } else {
            1.0
        };

        if !pt_seen[prop_type] {
            pt_seen[prop_type] = true;
            used_prop_types.push(prop_type);
        }
        if type_skin_seen.insert((prop_type, skin), ()).is_none() {
            used_type_skins.push((prop_type, skin));
        }
        instances.push(SprpInstance {
            prop_idx: i,
            origin,
            angles,
            prop_type,
            first_leaf,
            p_leaf_cnt,
            skin,
            lighting_origin,
            uniform_scale,
        });
    }

    Some(ParsedSprp {
        dict_names,
        prop_leaves,
        instances,
        used_prop_types,
        used_type_skins,
    })
}

/// Load a TF2 `.bsp` map with PVS stage separation, 16x 3D skybox, overlays, translucent/water pass,
/// dynamic submodels, displacements, and static props.
pub fn load_bsp(bsp_path: &Path, tf_dir: &Path) -> Result<BspWorld, String> {
    load_bsp_with_pak(bsp_path, tf_dir).map(|(w, _)| w)
}

/// Load a TF2 `.bsp` map and also return its zero-copy parsed embedded `Arc<ZipPak>` so
/// `ClassModelPack::load_for_demo_with_pak` can reuse it without re-reading the BSP from disk!
pub fn load_bsp_with_pak(
    bsp_path: &Path,
    tf_dir: &Path,
) -> Result<(BspWorld, Option<Arc<ZipPak>>), String> {
    load_bsp_with_pak_hook(bsp_path, tf_dir, |_| {})
}

/// Same as `load_bsp_with_pak`, but invokes `on_pak_ready` as soon as the BSP's embedded
/// `ZipPak` index finishes (~15 ms in), allowing callers to kick off model loading while
/// lightmap LZMA decompression and geometry baking are still running in parallel!
pub fn load_bsp_with_pak_hook<F>(
    bsp_path: &Path,
    tf_dir: &Path,
    on_pak_ready: F,
) -> Result<(BspWorld, Option<Arc<ZipPak>>), String>
where
    F: FnOnce(Option<Arc<ZipPak>>),
{
    // Peek the 1036-byte VBSP header FIRST (~0.01 ms!) so we can immediately launch
    // `LUMP_LIGHTING(_HDR)` LZMA decompression on a background thread WHILE reading the rest
    // of the 100+ MB BSP file (hiding 25–55 ms of disk/page-cache read time behind LZMA)!
    let (hdr_lumps, file_len) = {
        use std::io::Read;
        let mut f = std::fs::File::open(bsp_path)
            .map_err(|e| format!("open {}: {e}", bsp_path.display()))?;
        let flen = f
            .metadata()
            .map_err(|e| format!("stat {}: {e}", bsp_path.display()))?
            .len() as usize;
        if flen < 1036 {
            return Err(format!("{} is not a VBSP file", bsp_path.display()));
        }
        let mut hdr = [0u8; 1036];
        f.read_exact(&mut hdr)
            .map_err(|e| format!("read header {}: {e}", bsp_path.display()))?;
        if &hdr[0..4] != b"VBSP" {
            return Err(format!("{} is not a VBSP file", bsp_path.display()));
        }
        let version = i32::from_le_bytes(hdr[4..8].try_into().unwrap());
        if !(19..=21).contains(&version) {
            return Err(format!("unsupported VBSP version {version}"));
        }
        let mut lumps = [LumpDir { ofs: 0, len: 0 }; 64];
        for i in 0..64 {
            let base = 8 + i * 16;
            lumps[i] = LumpDir {
                ofs: u32::from_le_bytes(hdr[base..base + 4].try_into().unwrap()) as usize,
                len: u32::from_le_bytes(hdr[base + 4..base + 8].try_into().unwrap()) as usize,
            };
        }
        (lumps, flen)
    };
    let lumps = hdr_lumps;

    // Determine HDR vs SDR lump choices upfront so `LUMP_LIGHTING(_HDR)` starts AT t=0!
    let is_hdr_lighting = lumps[LUMP_FACES_HDR].len > 0 && lumps[LUMP_LIGHTING_HDR].len > 0;
    let faces_lump = if is_hdr_lighting { LUMP_FACES_HDR } else { LUMP_FACES };
    let lighting_lump = if is_hdr_lighting { LUMP_LIGHTING_HDR } else { LUMP_LIGHTING };
    let wl_lump = if lumps[LUMP_WORLDLIGHTS_HDR].len >= 88 {
        Some(LUMP_WORLDLIGHTS_HDR)
    } else if lumps[LUMP_WORLDLIGHTS].len >= 88 {
        Some(LUMP_WORLDLIGHTS)
    } else {
        None
    };
    let (la_idx_lump, la_lit_lump) = if lumps[LUMP_LEAF_AMBIENT_INDEX_HDR].len > 0
        && lumps[LUMP_LEAF_AMBIENT_LIGHTING_HDR].len > 0
    {
        (LUMP_LEAF_AMBIENT_INDEX_HDR, LUMP_LEAF_AMBIENT_LIGHTING_HDR)
    } else {
        (LUMP_LEAF_AMBIENT_INDEX, LUMP_LEAF_AMBIENT_LIGHTING)
    };

    // Launch `LUMP_LIGHTING(_HDR)` read + LZMA decompression IMMEDIATELY on a dedicated thread!
    let lighting_dir = lumps[lighting_lump];
    let lighting_handle = if lighting_dir.len > 0 {
        if lighting_dir.ofs + lighting_dir.len > file_len {
            return Err(format!("lump {lighting_lump} out of bounds"));
        }
        let bsp_bg = bsp_path.to_path_buf();
        let ofs = lighting_dir.ofs as u64;
        let len = lighting_dir.len;
        Some(std::thread::spawn(move || -> Result<Vec<u8>, String> {
            use std::io::{Read, Seek, SeekFrom};
            let mut f = std::fs::File::open(&bsp_bg)
                .map_err(|e| format!("open {} for lighting: {e}", bsp_bg.display()))?;
            f.seek(SeekFrom::Start(ofs))
                .map_err(|e| format!("seek lighting lump: {e}"))?;
            let mut raw = vec![0u8; len];
            f.read_exact(&mut raw)
                .map_err(|e| format!("read lighting lump: {e}"))?;
            if raw.len() >= 17 && &raw[0..4] == b"LZMA" {
                decompress_valve_lzma(&raw)
            } else {
                Ok(raw)
            }
        }))
    } else {
        None
    };

    let file = Arc::new(
        std::fs::read(bsp_path).map_err(|e| format!("read {}: {e}", bsp_path.display()))?,
    );

    // Locate `sprp` inside `LUMP_GAME_LUMP` header (tiny uncompressed table) so it also decompresses in Stage 1!
    let mut sprp_loc: Option<(usize, usize, bool, u16)> = None;
    {
        let gl_dir = lumps[LUMP_GAME_LUMP];
        if gl_dir.len >= 4 && gl_dir.ofs + gl_dir.len <= file.len() {
            let gl = &file[gl_dir.ofs..gl_dir.ofs + gl_dir.len];
            let gl_count = i32_le(gl, 0).max(0) as usize;
            for i in 0..gl_count {
                let off = 4 + i * 16;
                if off + 16 > gl.len() {
                    break;
                }
                let id = &gl[off..off + 4];
                if id == b"prps" || id == b"sprp" {
                    let flags = u16_le(gl, off + 4);
                    let ver = u16_le(gl, off + 6);
                    let fofs = i32_le(gl, off + 8).max(0) as usize;
                    let flen = i32_le(gl, off + 12).max(0) as usize;
                    if flen > 0 && fofs + flen <= file.len() {
                        sprp_loc = Some((fofs, flen, (flags & 1) != 0, ver));
                    }
                    break;
                }
            }
        }
    }

    // =========================================================================
    // STAGE 1: Decompress fast BSP lumps + sprp + index ZipPak + VpkBundle IN PARALLEL!
    // =========================================================================
    let n_threads = bsp_worker_threads();

    enum Stage1Job {
        Lump { slot: usize, ofs: usize, len: usize, required: bool },
        Sprp { ofs: usize, len: usize, allow_lzma: bool },
        Pak { ofs: usize, len: usize },
        Vpks,
    }

    // Fixed slot IDs for decompressed lumps (SL_LIGHTING runs asynchronously above)
    const SL_ENTITIES: usize = 0;
    const SL_PLANES: usize = 1;
    const SL_VERTEXES: usize = 2;
    const SL_EDGES: usize = 3;
    const SL_SURFEDGES: usize = 4;
    const SL_TEXINFO: usize = 5;
    const SL_TEXDATA: usize = 6;
    const SL_STR_DATA: usize = 7;
    const SL_STR_TABLE: usize = 8;
    const SL_FACES: usize = 9;
    const SL_MODELS: usize = 10;
    const SL_NODES: usize = 11;
    const SL_LEAFS: usize = 12;
    const SL_LEAFFACES: usize = 13;
    const SL_VIS: usize = 14;
    const SL_WORLDLIGHTS: usize = 15;
    const SL_DISPINFO: usize = 16;
    const SL_DISPVERTS: usize = 17;
    const SL_LA_IDX: usize = 18;
    const SL_LA_LIT: usize = 19;
    const SL_CUBEMAPS: usize = 20;
    const SL_OVERLAYS: usize = 21;
    const NUM_LUMP_SLOTS: usize = 22;

    let lump_specs: [(usize, usize, bool); 21] = [
        (SL_ENTITIES, LUMP_ENTITIES, false),
        (SL_PLANES, LUMP_PLANES, true),
        (SL_VERTEXES, LUMP_VERTEXES, true),
        (SL_EDGES, LUMP_EDGES, true),
        (SL_SURFEDGES, LUMP_SURFEDGES, true),
        (SL_TEXINFO, LUMP_TEXINFO, true),
        (SL_TEXDATA, LUMP_TEXDATA, true),
        (SL_STR_DATA, LUMP_TEXDATA_STRING_DATA, true),
        (SL_STR_TABLE, LUMP_TEXDATA_STRING_TABLE, true),
        (SL_FACES, faces_lump, true),
        (SL_MODELS, LUMP_MODELS, true),
        (SL_NODES, LUMP_NODES, false),
        (SL_LEAFS, LUMP_LEAFS, false),
        (SL_LEAFFACES, LUMP_LEAFFACES, false),
        (SL_VIS, LUMP_VISIBILITY, false),
        (SL_DISPINFO, LUMP_DISPINFO, true),
        (SL_DISPVERTS, LUMP_DISP_VERTS, true),
        (SL_LA_IDX, la_idx_lump, false),
        (SL_LA_LIT, la_lit_lump, false),
        (SL_CUBEMAPS, LUMP_CUBEMAPS, false),
        (SL_OVERLAYS, LUMP_OVERLAYS, false),
    ];

    // Sort jobs by estimated cost descending (LPT) so largest lumps start first!
    let mut s1_jobs: Vec<(usize, Stage1Job)> = Vec::with_capacity(25);
    for (slot, lump_idx, required) in lump_specs {
        let l = lumps[lump_idx];
        if l.len > 0 {
            if l.ofs + l.len > file.len() {
                if required {
                    return Err(format!("lump {lump_idx} out of bounds"));
                }
                continue;
            }
            s1_jobs.push((
                l.len,
                Stage1Job::Lump {
                    slot,
                    ofs: l.ofs,
                    len: l.len,
                    required,
                },
            ));
        }
    }
    if let Some(wl_idx) = wl_lump {
        let l = lumps[wl_idx];
        if l.len > 0 && l.ofs + l.len <= file.len() {
            s1_jobs.push((
                l.len,
                Stage1Job::Lump {
                    slot: SL_WORLDLIGHTS,
                    ofs: l.ofs,
                    len: l.len,
                    required: false,
                },
            ));
        }
    }
    if let Some((ofs, len, allow_lzma, _)) = sprp_loc {
        s1_jobs.push((len, Stage1Job::Sprp { ofs, len, allow_lzma }));
    }
    let pak_lump = lumps[LUMP_PAKFILE];
    if pak_lump.len > 0 && pak_lump.ofs + pak_lump.len <= file.len() {
        // Give Pak high priority so it finishes alongside LUMP_LIGHTING_HDR
        s1_jobs.push((
            pak_lump.len,
            Stage1Job::Pak {
                ofs: pak_lump.ofs,
                len: pak_lump.len,
            },
        ));
    }
    s1_jobs.push((usize::MAX / 2, Stage1Job::Vpks));
    s1_jobs.sort_by(|a, b| b.0.cmp(&a.0));

    let lump_out: Vec<Mutex<Option<Result<Vec<u8>, String>>>> =
        (0..NUM_LUMP_SLOTS).map(|_| Mutex::new(None)).collect();
    let sprp_out: Mutex<Option<Vec<u8>>> = Mutex::new(None);
    let pak_out: Mutex<Option<Arc<ZipPak>>> = Mutex::new(None);
    let next_s1 = AtomicUsize::new(0);

    std::thread::scope(|s| {
        let file_ref = &file;
        let jobs_ref = &s1_jobs;
        let lump_out_ref = &lump_out;
        let sprp_out_ref = &sprp_out;
        let pak_out_ref = &pak_out;
        let next_ref = &next_s1;
        let workers = n_threads.min(jobs_ref.len()).max(1);
        for _ in 0..workers {
            s.spawn(move || loop {
                let ji = next_ref.fetch_add(1, Ordering::Relaxed);
                if ji >= jobs_ref.len() {
                    break;
                }
                match jobs_ref[ji].1 {
                    Stage1Job::Lump { slot, ofs, len, required } => {
                        let raw = &file_ref[ofs..ofs + len];
                        let res = if raw.len() >= 17 && &raw[0..4] == b"LZMA" {
                            decompress_valve_lzma(raw)
                        } else {
                            Ok(raw.to_vec())
                        };
                        let final_res = if required {
                            res
                        } else {
                            Ok(res.unwrap_or_default())
                        };
                        *lump_out_ref[slot].lock().unwrap() = Some(final_res);
                    }
                    Stage1Job::Sprp { ofs, len, allow_lzma } => {
                        let raw = &file_ref[ofs..ofs + len];
                        let res = if allow_lzma && raw.len() >= 17 && &raw[0..4] == b"LZMA" {
                            decompress_valve_lzma(raw).ok()
                        } else {
                            Some(raw.to_vec())
                        };
                        *sprp_out_ref.lock().unwrap() = res;
                    }
                    Stage1Job::Pak { ofs, len } => {
                        let p = Arc::new(ZipPak::from_arc_slice(Arc::clone(file_ref), ofs, len));
                        *pak_out_ref.lock().unwrap() = Some(p);
                    }
                    Stage1Job::Vpks => {
                        let _ = shared_tf2_vpks(tf_dir);
                    }
                }
            });
        }
    });

    let take_lump = |slot: usize| -> Result<Vec<u8>, String> {
        match lump_out[slot].lock().unwrap().take() {
            Some(Ok(v)) => Ok(v),
            Some(Err(e)) => Err(e),
            None => Ok(Vec::new()),
        }
    };

    let pak = pak_out.into_inner().unwrap();
    on_pak_ready(pak.clone());
    let assets = AssetStore::with_shared_pak(tf_dir, pak.clone());
    let sprp_raw_opt = sprp_out.into_inner().unwrap();
    let sprp_version = sprp_loc.map(|x| x.3).unwrap_or(0);

    let ents_raw = take_lump(SL_ENTITIES)?;
    let planes_raw = take_lump(SL_PLANES)?;
    let verts_raw = take_lump(SL_VERTEXES)?;
    let edges_raw = take_lump(SL_EDGES)?;
    let surfedges_raw = take_lump(SL_SURFEDGES)?;
    let texinfo_raw = take_lump(SL_TEXINFO)?;
    let texdata_raw = take_lump(SL_TEXDATA)?;
    let str_data = take_lump(SL_STR_DATA)?;
    let str_table_raw = take_lump(SL_STR_TABLE)?;
    let faces_raw = take_lump(SL_FACES)?;
    let models_raw = take_lump(SL_MODELS)?;
    let nodes_raw = take_lump(SL_NODES)?;
    let leaves_raw = take_lump(SL_LEAFS)?;
    let leaffaces_raw = take_lump(SL_LEAFFACES)?;
    let vis_raw = take_lump(SL_VIS)?;
    let worldlights_raw = take_lump(SL_WORLDLIGHTS)?;
    let disp_raw = take_lump(SL_DISPINFO)?;
    let disp_verts_raw = take_lump(SL_DISPVERTS)?;
    let la_idx_raw = take_lump(SL_LA_IDX)?;
    let la_lit_raw = take_lump(SL_LA_LIT)?;
    let cubemaps_raw = take_lump(SL_CUBEMAPS)?;
    let overlays_raw = take_lump(SL_OVERLAYS)?;

    // Parse compact binary lump arrays
    let mut parsed_ents = parse_entities(&ents_raw);

    let planes: Vec<Plane> = planes_raw
        .chunks_exact(20)
        .map(|c| Plane {
            normal: [f32_le(c, 0), f32_le(c, 4), f32_le(c, 8)],
            dist: f32_le(c, 12),
        })
        .collect();

    let verts: Vec<[f32; 3]> = verts_raw
        .chunks_exact(12)
        .map(|c| [f32_le(c, 0), f32_le(c, 4), f32_le(c, 8)])
        .collect();

    let edges: Vec<[u16; 2]> = edges_raw
        .chunks_exact(4)
        .map(|c| [u16_le(c, 0), u16_le(c, 2)])
        .collect();

    let surfedges: Vec<i32> = surfedges_raw
        .chunks_exact(4)
        .map(|c| i32_le(c, 0))
        .collect();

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

    let texdatas: Vec<TexData> = texdata_raw
        .chunks_exact(32)
        .map(|c| TexData {
            reflectivity: [f32_le(c, 0), f32_le(c, 4), f32_le(c, 8)],
            name_table_id: i32_le(c, 12),
            width: i32_le(c, 16).max(1),
            height: i32_le(c, 20).max(1),
        })
        .collect();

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

    let dispinfos: Vec<DispInfo> = disp_raw
        .chunks_exact(176)
        .map(|c| DispInfo {
            start_pos: [f32_le(c, 0), f32_le(c, 4), f32_le(c, 8)],
            disp_vert_start: i32_le(c, 12),
            power: i32_le(c, 20),
            map_face: u16_le(c, 36),
        })
        .collect();

    let disp_verts: Vec<DispVert> = disp_verts_raw
        .chunks_exact(20)
        .map(|c| DispVert {
            vec: [f32_le(c, 0), f32_le(c, 4), f32_le(c, 8)],
            dist: f32_le(c, 12),
            alpha: (f32_le(c, 16) / 255.0).clamp(0.0, 1.0),
        })
        .collect();

    let parsed_sprp = sprp_raw_opt
        .as_deref()
        .and_then(|r| parse_sprp_header(r, sprp_version));

    // Pre-collect all referenced non-tool `texdata` indices across brushes, disps, and overlays!
    let mut td_needed = vec![false; texdatas.len()];
    let mut mark_face_td = |face: Face, require_no_disp: bool| {
        if (require_no_disp && face.dispinfo >= 0) || face.numedges < 3 {
            return;
        }
        let Some(ti) = texinfos.get(face.texinfo as usize) else {
            return;
        };
        if (ti.flags & (SKY_SURF_MASK | SKIP_SURF_MASK)) != 0 {
            return;
        }
        if ti.texdata >= 0 && (ti.texdata as usize) < td_needed.len() {
            td_needed[ti.texdata as usize] = true;
        }
    };
    for fi in world_face_range.clone() {
        mark_face_td(faces[fi], true);
    }
    for ent in &parsed_ents.brush_entities {
        if let Some(bm) = bsp_models.get(ent.model_idx) {
            let end = (bm.first_face + bm.num_faces).min(faces.len());
            for fi in bm.first_face..end {
                mark_face_td(faces[fi], true);
            }
        }
    }
    for bm in bsp_models.iter().skip(1) {
        let end = (bm.first_face + bm.num_faces).min(faces.len());
        for fi in bm.first_face..end {
            mark_face_td(faces[fi], true);
        }
    }
    for disp in &dispinfos {
        if (2..=4).contains(&disp.power) {
            if let Some(&face) = faces.get(disp.map_face as usize) {
                if face.numedges == 4 {
                    mark_face_td(face, false);
                }
            }
        }
    }
    for chunk in overlays_raw.chunks_exact(352) {
        let n_texinfo = i16_le(chunk, 4);
        if let Some(ti) = texinfos.get(n_texinfo as usize) {
            if ti.texdata >= 0 && (ti.texdata as usize) < td_needed.len() {
                td_needed[ti.texdata as usize] = true;
            }
        }
    }

    // Build deduplicated list of unique world material names to resolve in parallel
    let mut td_names: Vec<(usize, String, String)> = Vec::with_capacity(texdatas.len());
    let mut td_is_skip = vec![false; texdatas.len()];
    let mut unique_world_mats: Vec<(String, String)> = Vec::with_capacity(512);
    let mut world_mat_idx_by_lower: HashMap<String, usize> = HashMap::with_capacity(512);
    let mut td_to_mat_idx: Vec<Option<usize>> = vec![None; texdatas.len()];
    for (td_idx, &needed) in td_needed.iter().enumerate() {
        if !needed {
            continue;
        }
        let name = tex_name(&texdatas[td_idx]);
        let lower = name.to_ascii_lowercase();
        if is_skip_tool_tex(&lower) {
            td_is_skip[td_idx] = true;
            continue;
        }
        let mid = *world_mat_idx_by_lower.entry(lower.clone()).or_insert_with(|| {
            let id = unique_world_mats.len();
            unique_world_mats.push((name.clone(), lower.clone()));
            id
        });
        td_to_mat_idx[td_idx] = Some(mid);
        td_names.push((td_idx, name, lower));
    }
    let _ = td_names;

    // =========================================================================
    // STAGE 2: Parallel PVS + WorldLights + LeafAmbient + Cubemaps + World VMTs + Prop MDLs!
    // =========================================================================
    let map_stem = bsp_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();

    // Prepare cubemap probe targets upfront so every cubemap decodes in parallel
    let (cube_map_dirs, cube_targets) = prepare_cubemap_targets(&assets, &map_stem, &cubemaps_raw);

    let prop_dict_len = parsed_sprp.as_ref().map(|s| s.dict_names.len()).unwrap_or(0);
    let used_prop_types: &[usize] = parsed_sprp
        .as_ref()
        .map(|s| s.used_prop_types.as_slice())
        .unwrap_or(&[]);

    let world_vmts_out: Vec<Mutex<Option<VmtInfo>>> =
        (0..unique_world_mats.len()).map(|_| Mutex::new(None)).collect();
    let prop_mdls_out: Vec<Mutex<Option<ParsedMdl>>> =
        (0..prop_dict_len).map(|_| Mutex::new(None)).collect();
    let cube_decoded_out: Vec<Mutex<Option<DecodedCubemap>>> =
        (0..cube_targets.len()).map(|_| Mutex::new(None)).collect();
    let pvs_out: Mutex<Option<(BspTree, usize, Vec<i16>, Option<SkyCameraInfo>)>> = Mutex::new(None);
    let wl_out: Mutex<Vec<WorldLight>> = Mutex::new(Vec::new());
    let la_out: Mutex<Vec<Option<AmbientCube>>> = Mutex::new(Vec::new());
    let lut_out: Mutex<Option<(Vec<u8>, f32)>> = Mutex::new(None);

    enum Stage2Job {
        Pvs,
        WorldLights,
        LeafAmbient,
        ColorLut,
        PropMdl(usize),
        Cubemap(usize),
        WorldVmt(usize),
    }

    let mut s2_jobs: Vec<Stage2Job> =
        Vec::with_capacity(4 + used_prop_types.len() + cube_targets.len() + unique_world_mats.len());
    s2_jobs.push(Stage2Job::Pvs);
    s2_jobs.push(Stage2Job::LeafAmbient);
    s2_jobs.push(Stage2Job::WorldLights);
    if parsed_ents.color_lut_file.is_some() {
        s2_jobs.push(Stage2Job::ColorLut);
    }
    for &pt in used_prop_types {
        s2_jobs.push(Stage2Job::PropMdl(pt));
    }
    for ci in 0..cube_targets.len() {
        s2_jobs.push(Stage2Job::Cubemap(ci));
    }
    for mi in 0..unique_world_mats.len() {
        s2_jobs.push(Stage2Job::WorldVmt(mi));
    }

    let next_s2 = AtomicUsize::new(0);
    std::thread::scope(|s| {
        let jobs = &s2_jobs;
        let next = &next_s2;
        let assets_ref = &assets;
        let planes_ref = &planes;
        let nodes_ref = &nodes_raw;
        let leaves_ref = &leaves_raw;
        let leaffaces_ref = &leaffaces_raw;
        let vis_ref = &vis_raw;
        let sky_cams_ref = &parsed_ents.sky_cameras;
        let wl_raw_ref = &worldlights_raw;
        let la_idx_ref = &la_idx_raw;
        let la_lit_ref = &la_lit_raw;
        let lut_cfg_ref = &parsed_ents.color_lut_file;
        let sprp_ref = &parsed_sprp;
        let cube_dirs_ref = &cube_map_dirs;
        let cube_targets_ref = &cube_targets;
        let world_mats_ref = &unique_world_mats;
        let pvs_o = &pvs_out;
        let wl_o = &wl_out;
        let la_o = &la_out;
        let lut_o = &lut_out;
        let mdls_o = &prop_mdls_out;
        let cubes_o = &cube_decoded_out;
        let vmts_o = &world_vmts_out;
        let faces_len = faces.len();

        let workers = n_threads.min(jobs.len()).max(1);
        for _ in 0..workers {
            s.spawn(move || loop {
                let ji = next.fetch_add(1, Ordering::Relaxed);
                if ji >= jobs.len() {
                    break;
                }
                match jobs[ji] {
                    Stage2Job::Pvs => {
                        let res = build_pvs_stages(
                            planes_ref,
                            nodes_ref,
                            leaves_ref,
                            leaffaces_ref,
                            vis_ref,
                            faces_len,
                            sky_cams_ref,
                        );
                        *pvs_o.lock().unwrap() = Some(res);
                    }
                    Stage2Job::WorldLights => {
                        *wl_o.lock().unwrap() = parse_world_lights_raw(wl_raw_ref);
                    }
                    Stage2Job::LeafAmbient => {
                        *la_o.lock().unwrap() = parse_leaf_ambient_raw(la_idx_ref, la_lit_ref);
                    }
                    Stage2Job::ColorLut => {
                        if let Some((path, weight)) = lut_cfg_ref.as_ref() {
                            if let Some(raw) = assets_ref.read_file(path) {
                                if raw.len() == 32 * 32 * 32 * 3 {
                                    let mut rgba = Vec::with_capacity(32 * 32 * 32 * 4);
                                    for rgb in raw.chunks_exact(3) {
                                        rgba.extend_from_slice(&[rgb[0], rgb[1], rgb[2], 255]);
                                    }
                                    *lut_o.lock().unwrap() = Some((rgba, *weight));
                                }
                            }
                        }
                    }
                    Stage2Job::PropMdl(pt) => {
                        if let Some(sprp) = sprp_ref.as_ref() {
                            if let Some(parsed) = load_mdl(assets_ref, &sprp.dict_names[pt]) {
                                *mdls_o[pt].lock().unwrap() = Some(parsed);
                            }
                        }
                    }
                    Stage2Job::Cubemap(ci) => {
                        let fname = &cube_targets_ref[ci].0;
                        if let Some(cm) = load_one_cubemap(assets_ref, cube_dirs_ref, fname) {
                            *cubes_o[ci].lock().unwrap() = Some(cm);
                        }
                    }
                    Stage2Job::WorldVmt(mi) => {
                        let vmt = assets_ref.resolve_vmt(&world_mats_ref[mi].0);
                        *vmts_o[mi].lock().unwrap() = Some(vmt);
                    }
                }
            });
        }
    });

    let (mut bsp_tree, num_stages, face_stage, primary_sky_camera) =
        pvs_out.into_inner().unwrap().unwrap();
    bsp_tree.world_lights = wl_out.into_inner().unwrap();
    let leaf_ambient = la_out.into_inner().unwrap();
    let color_lut_rgba = lut_out.into_inner().unwrap().map(|(rgba, weight)| {
        parsed_ents.env.color_lut_weight = weight;
        rgba
    });
    let mdl_cache: Vec<Option<ParsedMdl>> = prop_mdls_out
        .into_iter()
        .map(|m| m.into_inner().unwrap())
        .collect();
    let world_vmts: Vec<VmtInfo> = world_vmts_out
        .into_iter()
        .map(|m| m.into_inner().unwrap().unwrap_or_default())
        .collect();
    let (cubemaps, cubemap_probes, has_real_cubemaps) = assemble_cubemaps(
        &cube_targets,
        cube_decoded_out
            .into_iter()
            .map(|m| m.into_inner().unwrap())
            .collect(),
    );
    parsed_ents.env.has_cubemaps = has_real_cubemaps;

    // =========================================================================
    // STAGE 3: Resolve Prop Materials + Decode ALL World & Prop VTFs IN PARALLEL!
    // =========================================================================

    // Deduplicated bindless texture pool (slot 0 = 4x4 white fallback)
    let mut textures: Vec<DecodedVtf> = vec![DecodedVtf::solid_rgba8(
        4,
        4,
        vec![255u8; 4 * 4 * 4],
        true,
    )];
    let mut vtf_cache: HashMap<String, u32> = HashMap::with_capacity(1024);

    // Load 6-face TF2 skybox & 6 stock FX sprites first (tiny, preserves skybox/FX slot order)
    if !parsed_ents.skyname.is_empty() {
        load_skybox_faces(
            &assets,
            &parsed_ents.skyname,
            &mut textures,
            &mut vtf_cache,
            &mut parsed_ents.env,
        );
    }
    load_fx_sprites(&assets, &mut textures, &mut vtf_cache, &mut parsed_ents.env);

    // Build `vmt_cache` map from resolved world VMTs so shared prop materials hit it directly
    let mut vmt_cache: HashMap<String, VmtInfo> =
        HashMap::with_capacity(unique_world_mats.len() + 512);
    for (i, (_, lower)) in unique_world_mats.iter().enumerate() {
        vmt_cache.insert(lower.clone(), world_vmts[i].clone());
    }

    // Collect all unique static prop `(prop_type, skin, material_slot)` keys & resolve their mat paths
    let mut prop_mat_keys: Vec<(usize, i32, usize)> = Vec::new();
    let mut prop_mat_seen: HashMap<(usize, i32, usize), ()> = HashMap::with_capacity(1024);
    if let Some(sprp) = &parsed_sprp {
        for &(pt, skin) in &sprp.used_type_skins {
            if let Some(ref parsed) = mdl_cache[pt] {
                for sub in &parsed.submeshes {
                    let key = (pt, skin, sub.material_slot);
                    if prop_mat_seen.insert(key, ()).is_none() {
                        prop_mat_keys.push(key);
                    }
                }
            }
        }
    }

    // Resolve static prop material paths in parallel (fast HashMap `has_file` probes)
    let prop_mat_paths_out: Vec<Mutex<Option<String>>> =
        (0..prop_mat_keys.len()).map(|_| Mutex::new(None)).collect();
    if !prop_mat_keys.is_empty() {
        let next_pm = AtomicUsize::new(0);
        std::thread::scope(|s| {
            let keys = &prop_mat_keys;
            let mdls = &mdl_cache;
            let assets_ref = &assets;
            let out = &prop_mat_paths_out;
            let next = &next_pm;
            let workers = n_threads.min(keys.len()).max(1);
            for _ in 0..workers {
                s.spawn(move || loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    if i >= keys.len() {
                        break;
                    }
                    let (pt, skin, mslot) = keys[i];
                    if let Some(ref parsed) = mdls[pt] {
                        *out[i].lock().unwrap() = parsed.resolve_material(assets_ref, skin, mslot);
                    }
                });
            }
        });
    }
    let prop_mat_paths: Vec<Option<String>> = prop_mat_paths_out
        .into_iter()
        .map(|m| m.into_inner().unwrap())
        .collect();

    // Collect unique prop VMT paths not yet in `vmt_cache` and resolve them in parallel
    let mut extra_prop_vmt_paths: Vec<String> = Vec::new();
    let mut extra_vmt_seen: HashMap<String, ()> = HashMap::new();
    for mp in prop_mat_paths.iter().flatten() {
        if !vmt_cache.contains_key(mp) && extra_vmt_seen.insert(mp.clone(), ()).is_none() {
            extra_prop_vmt_paths.push(mp.clone());
        }
    }
    if !extra_prop_vmt_paths.is_empty() {
        let extra_out: Vec<Mutex<Option<VmtInfo>>> =
            (0..extra_prop_vmt_paths.len()).map(|_| Mutex::new(None)).collect();
        let next_ev = AtomicUsize::new(0);
        std::thread::scope(|s| {
            let paths = &extra_prop_vmt_paths;
            let assets_ref = &assets;
            let out = &extra_out;
            let next = &next_ev;
            let workers = n_threads.min(paths.len()).max(1);
            for _ in 0..workers {
                s.spawn(move || loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    if i >= paths.len() {
                        break;
                    }
                    *out[i].lock().unwrap() = Some(assets_ref.resolve_vmt(&paths[i]));
                });
            }
        });
        for (p, v) in extra_prop_vmt_paths.into_iter().zip(extra_out.into_iter()) {
            vmt_cache.insert(p, v.into_inner().unwrap().unwrap_or_default());
        }
    }

    // Collect ALL unique `(vtf_path, linear)` decode jobs across world AND static props!
    let mut vtf_jobs: Vec<(String, bool, String)> = Vec::with_capacity(1024);
    let mut vtf_queued: HashMap<String, ()> = HashMap::with_capacity(1024);
    let mut queue_vtf = |path: &str, linear: bool| {
        let key = if linear {
            format!("L:{path}")
        } else {
            path.to_string()
        };
        if vtf_cache.contains_key(&key) {
            return;
        }
        if vtf_queued.insert(key.clone(), ()).is_none() {
            vtf_jobs.push((path.to_string(), linear, key));
        }
    };

    for vmt in &world_vmts {
        let has_albedo = vmt
            .basetexture
            .as_deref()
            .map(|p| assets.has_file(p))
            .unwrap_or(false);
        if let Some(p) = vmt.basetexture.as_deref() {
            if has_albedo {
                queue_vtf(p, false);
            }
        }
        if has_albedo && !vmt.is_water {
            if let Some(p) = vmt.bumpmap.as_deref() {
                if assets.has_file(p) {
                    queue_vtf(p, true);
                }
            }
        }
        let has_albedo2 = vmt
            .basetexture2
            .as_deref()
            .map(|p| assets.has_file(p))
            .unwrap_or(false);
        if let Some(p) = vmt.basetexture2.as_deref() {
            if has_albedo2 {
                queue_vtf(p, false);
            }
        }
        let has_blend = has_albedo2
            && vmt
                .blendmodulatetexture
                .as_deref()
                .map(|p| assets.has_file(p))
                .unwrap_or(false);
        if has_blend {
            if let Some(p) = vmt.blendmodulatetexture.as_deref() {
                queue_vtf(p, true);
            }
        } else if has_albedo && !vmt.is_water && vmt.detail_blend_factor > 0.02 {
            if let Some(p) = vmt.detail.as_deref() {
                if assets.has_file(p) {
                    queue_vtf(p, true);
                }
            }
        }
    }

    for mp in prop_mat_paths.iter().flatten() {
        if let Some(vmt) = vmt_cache.get(mp) {
            let has_albedo = vmt
                .basetexture
                .as_deref()
                .map(|p| assets.has_file(p))
                .unwrap_or(false);
            if let Some(p) = vmt.basetexture.as_deref() {
                if has_albedo {
                    queue_vtf(p, false);
                }
            }
            if has_albedo {
                if let Some(p) = vmt.bumpmap.as_deref() {
                    if assets.has_file(p) {
                        queue_vtf(p, true);
                    }
                }
                if vmt.detail_blend_factor > 0.02 {
                    if let Some(p) = vmt.detail.as_deref() {
                        if assets.has_file(p) {
                            queue_vtf(p, true);
                        }
                    }
                }
            }
        }
    }

    // Decode ALL world + prop VTFs in parallel across all CPU cores!
    let vtf_decoded_out: Vec<Mutex<Option<DecodedVtf>>> =
        (0..vtf_jobs.len()).map(|_| Mutex::new(None)).collect();
    if !vtf_jobs.is_empty() {
        let next_vtf = AtomicUsize::new(0);
        std::thread::scope(|s| {
            let jobs = &vtf_jobs;
            let assets_ref = &assets;
            let out = &vtf_decoded_out;
            let next = &next_vtf;
            let workers = n_threads.min(jobs.len()).max(1);
            for _ in 0..workers {
                s.spawn(move || loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    if i >= jobs.len() {
                        break;
                    }
                    let (ref path, linear, _) = jobs[i];
                    if let Some(bytes) = assets_ref.read_file(path) {
                        let dec = if linear {
                            decode_vtf_linear(&bytes)
                        } else {
                            decode_vtf(&bytes)
                        };
                        if let Some(d) = dec {
                            *out[i].lock().unwrap() = Some(d);
                        }
                    }
                });
            }
        });
    }

    for ((_, _, key), slot_opt) in vtf_jobs.into_iter().zip(vtf_decoded_out.into_iter()) {
        if textures.len() >= MAX_WORLD_TEXTURES {
            break;
        }
        if let Some(dec) = slot_opt.into_inner().unwrap() {
            let slot = textures.len() as u32;
            textures.push(dec);
            vtf_cache.insert(key, slot);
        }
    }

    let lookup_vtf = |path: &str, linear: bool| -> Option<u32> {
        if linear {
            vtf_cache.get(&format!("L:{path}")).copied()
        } else {
            vtf_cache.get(path).copied()
        }
    };

    // Build flat O(1) `texdata_resolved` table
    let mut missing_textures: Vec<String> = Vec::new();
    let default_rt = ResolvedTex {
        slot: 0,
        slot2: 0,
        tint: [0.7, 0.7, 0.7],
        alpha: 1.0,
        flags: 0,
        bucket: BucketKind::Opaque,
        skip: false,
    };
    let skip_rt = ResolvedTex {
        slot: 0,
        slot2: 0,
        tint: [1.0, 1.0, 1.0],
        alpha: 1.0,
        flags: 0,
        bucket: BucketKind::Opaque,
        skip: true,
    };
    let mut texdata_resolved: Vec<ResolvedTex> = vec![default_rt; texdatas.len()];
    for (td_idx, td) in texdatas.iter().enumerate() {
        if td_is_skip[td_idx] {
            texdata_resolved[td_idx] = skip_rt;
            continue;
        }
        let Some(mid) = td_to_mat_idx[td_idx] else {
            continue;
        };
        let vmt = &world_vmts[mid];
        let albedo_slot = vmt
            .basetexture
            .as_deref()
            .and_then(|p| lookup_vtf(p, false))
            .unwrap_or(0);
        let bump_slot = if albedo_slot != 0 && !vmt.is_water {
            vmt.bumpmap
                .as_deref()
                .and_then(|p| lookup_vtf(p, true))
                .unwrap_or(0)
        } else {
            0
        };
        let slot = (albedo_slot & 0xFFFF) | ((bump_slot & 0xFFFF) << 16);
        let albedo2_slot = vmt
            .basetexture2
            .as_deref()
            .and_then(|p| lookup_vtf(p, false))
            .unwrap_or(0);
        let blend_mod_slot = if albedo2_slot != 0 {
            vmt.blendmodulatetexture
                .as_deref()
                .and_then(|p| lookup_vtf(p, true))
                .unwrap_or(0)
        } else {
            0
        };
        let detail_slot = if blend_mod_slot == 0
            && albedo_slot != 0
            && !vmt.is_water
            && vmt.detail_blend_factor > 0.02
        {
            vmt.detail
                .as_deref()
                .and_then(|p| lookup_vtf(p, true))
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
            missing_textures.push(unique_world_mats[mid].0.clone());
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

        texdata_resolved[td_idx] = ResolvedTex {
            slot,
            slot2,
            tint,
            alpha,
            flags,
            bucket,
            skip: false,
        };
    }

    // Build static prop `skin_mat_cache` from pre-decoded VTFs
    let mut prop_mat_map: HashMap<(usize, i32, usize), PropMatResolved> =
        HashMap::with_capacity(prop_mat_keys.len());
    for (key, mat_path_opt) in prop_mat_keys.into_iter().zip(prop_mat_paths.into_iter()) {
        let pm = if let Some(mat_path) = mat_path_opt {
            if let Some(vmt) = vmt_cache.get(&mat_path) {
                let albedo_slot = vmt
                    .basetexture
                    .as_deref()
                    .and_then(|p| lookup_vtf(p, false))
                    .unwrap_or(0);
                let bump_slot = if albedo_slot != 0 {
                    vmt.bumpmap
                        .as_deref()
                        .and_then(|p| lookup_vtf(p, true))
                        .unwrap_or(0)
                } else {
                    0
                };
                let detail_slot = if albedo_slot != 0 && vmt.detail_blend_factor > 0.02 {
                    vmt.detail
                        .as_deref()
                        .and_then(|p| lookup_vtf(p, true))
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
        } else {
            PropMatResolved {
                slot: 0,
                detail_pack: 0,
                tint: [0.75, 0.75, 0.75],
                alpha: 1.0,
                flags: WORLD_FLAG_IS_PROP,
                bucket: BucketKind::Opaque,
            }
        };
        prop_mat_map.insert(key, pm);
    }

    // Source Engine applies `cOverbright = 2.0` to linear VRAD HDR lightmaps (and 4.0 to SDR-only lightmaps).
    let lm_scale = if is_hdr_lighting { 2.0 } else { 3.5 };

    // Bake static props IN PARALLEL right now — BEFORE joining `lighting_handle`!
    // Static props only use `.vhv` + `leaf_ambient` + `world_lights` (never `LUMP_LIGHTING_HDR`),
    // so baking them here completely overlaps with `LUMP_LIGHTING_HDR`'s background LZMA thread!
    let prop_chunks = if let Some(ref sprp) = parsed_sprp {
        bake_static_props_chunks(
            sprp,
            &mdl_cache,
            &prop_mat_map,
            &assets,
            &bsp_tree,
            &leaf_ambient,
            &parsed_ents.env,
            is_hdr_lighting,
            lm_scale,
            num_stages.max(1),
            n_threads,
        )
    } else {
        Vec::new()
    };

    // Now join the background `LUMP_LIGHTING(_HDR)` decompression right before brushes need it!
    let lighting_raw = match lighting_handle {
        Some(h) => h.join().map_err(|_| "lighting thread panicked".to_string())??,
        None => Vec::new(),
    };

    let mut resolve_texdata = |td_idx: i32| -> ResolvedTex {
        texdata_resolved
            .get(td_idx as usize)
            .copied()
            .unwrap_or(default_rt)
    };

    let total_prop_verts: usize = prop_chunks.iter().map(|c| c.vertices.len()).sum();
    let mut atlas = LightmapAtlas::new(4096, 4096, lm_scale);
    let mut vertices: Vec<WorldVertex> = Vec::with_capacity(faces.len() * 6 + total_prop_verts);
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
                [2.0 / atlas.width as f32, 2.0 / atlas.max_height as f32]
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
                    [2.0 / atlas.width as f32, 2.0 / atlas.max_height as f32]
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

    // Trim unused trailing rows of the HDR lightmap atlas and rescale V coordinates on brush/disp/overlay
    // vertices BEFORE merging static props (static props have lm_uv = [0, 0] and ignore lightmaps)!
    let (final_lm_h, lm_v_scale) = atlas.trim_unused_rows();
    if (lm_v_scale - 1.0).abs() > 1e-6 {
        for v in &mut vertices {
            v.lm_uv[1] *= lm_v_scale;
        }
    }

    // 5. Append pre-baked Static Prop vertices directly into `vertices` and record per-chunk vertex offsets,
    //    then pack BOTH brush/disp and static-prop indices directly into `indices` in a single pass
    //    (ZERO intermediate copying into `stage_buckets` and ZERO reallocations!).
    let mut prop_v_offs: Vec<u32> = Vec::with_capacity(prop_chunks.len());
    let mut static_props = 0usize;
    vertices.reserve(total_prop_verts);
    for ch in &prop_chunks {
        prop_v_offs.push(vertices.len() as u32);
        vertices.extend_from_slice(&ch.vertices);
        static_props += ch.baked_count;
    }

    let mut total_indices = 0usize;
    let mut total_sky_indices = 0usize;
    for b in &stage_buckets {
        total_indices += b.opaque.len() + b.nocull.len() + b.overlays.len() + b.translucent.len();
        total_sky_indices += b.sky_geom.len();
    }
    total_indices += sky3d_buckets.opaque.len()
        + sky3d_buckets.nocull.len()
        + sky3d_buckets.overlays.len()
        + sky3d_buckets.translucent.len();
    for (op, nc, tr) in &submodel_buckets {
        total_indices += op.len() + nc.len() + tr.len();
    }
    for ch in &prop_chunks {
        for sb in &ch.stage_buckets {
            total_indices += sb.opaque.len() + sb.nocull.len() + sb.translucent.len();
        }
        total_indices += ch.sky3d_buckets.opaque.len()
            + ch.sky3d_buckets.nocull.len()
            + ch.sky3d_buckets.translucent.len();
    }

    // 6. Pack all per-stage, sky3d, and submodel index lists into contiguous GPU index buffers!
    let mut indices: Vec<u32> = Vec::with_capacity(total_indices);
    let mut sky_indices: Vec<u32> = Vec::with_capacity(total_sky_indices);

    let push_slice = |dst: &mut Vec<u32>, src: &[u32]| -> IndexRange {
        let first_index = dst.len() as u32;
        dst.extend_from_slice(src);
        IndexRange {
            first_index,
            index_count: src.len() as u32,
        }
    };
    let push_with_props = |dst: &mut Vec<u32>,
                           brush_src: &[u32],
                           chunks: &[PropBakeChunk],
                           v_offs: &[u32],
                           pick: fn(&PropBakeChunk) -> &[u32]|
     -> IndexRange {
        let first_index = dst.len() as u32;
        dst.extend_from_slice(brush_src);
        for (ch, &off) in chunks.iter().zip(v_offs.iter()) {
            let src = pick(ch);
            dst.extend(src.iter().map(|&idx| idx + off));
        }
        IndexRange {
            first_index,
            index_count: (dst.len() as u32) - first_index,
        }
    };

    let mut stages = Vec::with_capacity(stage_buckets.len());
    for (si, b) in stage_buckets.iter().enumerate() {
        let first_op = indices.len() as u32;
        indices.extend_from_slice(&b.opaque);
        for (ch, &off) in prop_chunks.iter().zip(prop_v_offs.iter()) {
            indices.extend(ch.stage_buckets[si].opaque.iter().map(|&idx| idx + off));
        }
        let opaque = IndexRange {
            first_index: first_op,
            index_count: (indices.len() as u32) - first_op,
        };

        let first_nc = indices.len() as u32;
        indices.extend_from_slice(&b.nocull);
        for (ch, &off) in prop_chunks.iter().zip(prop_v_offs.iter()) {
            indices.extend(ch.stage_buckets[si].nocull.iter().map(|&idx| idx + off));
        }
        let nocull = IndexRange {
            first_index: first_nc,
            index_count: (indices.len() as u32) - first_nc,
        };

        let overlays = push_slice(&mut indices, &b.overlays);

        let first_tr = indices.len() as u32;
        indices.extend_from_slice(&b.translucent);
        for (ch, &off) in prop_chunks.iter().zip(prop_v_offs.iter()) {
            indices.extend(
                ch.stage_buckets[si]
                    .translucent
                    .iter()
                    .map(|&idx| idx + off),
            );
        }
        let translucent = IndexRange {
            first_index: first_tr,
            index_count: (indices.len() as u32) - first_tr,
        };

        stages.push(StageRanges {
            opaque,
            nocull,
            overlays,
            translucent,
            sky_geom: push_slice(&mut sky_indices, &b.sky_geom),
        });
    }

    let sky3d = StageRanges {
        opaque: push_with_props(
            &mut indices,
            &sky3d_buckets.opaque,
            &prop_chunks,
            &prop_v_offs,
            |c| &c.sky3d_buckets.opaque,
        ),
        nocull: push_with_props(
            &mut indices,
            &sky3d_buckets.nocull,
            &prop_chunks,
            &prop_v_offs,
            |c| &c.sky3d_buckets.nocull,
        ),
        overlays: push_slice(&mut indices, &sky3d_buckets.overlays),
        translucent: push_with_props(
            &mut indices,
            &sky3d_buckets.translucent,
            &prop_chunks,
            &prop_v_offs,
            |c| &c.sky3d_buckets.translucent,
        ),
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

    // Attach baked VRAD leaf ambient cubes & cubemap probes to `bsp_tree` for runtime entity/viewmodel lighting!
    bsp_tree.leaf_ambient = leaf_ambient;
    bsp_tree.cubemap_probes = cubemap_probes;

    Ok((
        BspWorld {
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
            lightmap_height: final_lm_h,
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
        },
        pak,
    ))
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

struct PropBakeChunk {
    vertices: Vec<WorldVertex>,
    stage_buckets: Vec<StageIndexBuckets>,
    sky3d_buckets: StageIndexBuckets,
    baked_count: usize,
}

#[allow(clippy::too_many_arguments)]
fn bake_static_props_chunks(
    sprp: &ParsedSprp,
    mdl_cache: &[Option<ParsedMdl>],
    prop_mat_map: &HashMap<(usize, i32, usize), PropMatResolved>,
    assets: &AssetStore,
    bsp_tree: &BspTree,
    leaf_ambient: &[Option<AmbientCube>],
    env: &BspEnvironment,
    is_hdr_lighting: bool,
    lm_scale: f32,
    num_stages: usize,
    n_threads: usize,
) -> Vec<PropBakeChunk> {
    let prop_count = sprp.instances.len();
    if prop_count == 0 {
        return Vec::new();
    }

    // Precompute exact 256-entry gamma LUT for VRAD BGRA8 `.vhv` vertex colors!
    let mut vhv_lut = [0.0f32; 256];
    for c in 0..256usize {
        let v = c as f32 / 255.0;
        vhv_lut[c] = ((v * 2.0).powf(2.2) * lm_scale).clamp(0.008, 6.5);
    }

    // Precompute per-model local bounding radius for fast O(1) `world_lights` sphere culling
    let mdl_radii: Vec<f32> = mdl_cache
        .iter()
        .map(|opt| {
            opt.as_ref()
                .map(|m| {
                    let mut r2 = 0.0f32;
                    for v in &m.vertices {
                        let d2 = v.pos[0] * v.pos[0] + v.pos[1] * v.pos[1] + v.pos[2] * v.pos[2];
                        if d2 > r2 {
                            r2 = d2;
                        }
                    }
                    r2.sqrt() + 16.0
                })
                .unwrap_or(64.0)
        })
        .collect();

    let num_stages = num_stages.max(1);
    let chunk_size = 48usize;
    let num_chunks = prop_count.div_ceil(chunk_size);
    let chunk_out: Vec<Mutex<Option<PropBakeChunk>>> =
        (0..num_chunks).map(|_| Mutex::new(None)).collect();
    let next_chunk = AtomicUsize::new(0);
    let default_pm = PropMatResolved {
        slot: 0,
        detail_pack: 0,
        tint: [0.75, 0.75, 0.75],
        alpha: 1.0,
        flags: WORLD_FLAG_IS_PROP,
        bucket: BucketKind::Opaque,
    };

    std::thread::scope(|s| {
        let workers = n_threads.min(num_chunks).max(1);
        let chunk_out_ref = &chunk_out;
        let next_ref = &next_chunk;
        let vhv_lut_ref = &vhv_lut;
        let mdl_radii_ref = &mdl_radii;
        for _ in 0..workers {
            s.spawn(move || {
                // Thread-local reusable scratch buffers (ZERO per-prop HashMaps or Vec allocs!)
                let mut remap_stamp: Vec<u32> = Vec::with_capacity(2048);
                let mut remap_val: Vec<u32> = Vec::with_capacity(2048);
                let mut cur_remap_stamp: u32 = 0;
                let mut vhv_stamp: Vec<u32> = Vec::with_capacity(2048);
                let mut vhv_rgb: Vec<[f32; 3]> = Vec::with_capacity(2048);
                let mut cur_vhv_stamp: u32 = 0;
                let mut lod0_meshes_scratch: Vec<(usize, usize)> = Vec::with_capacity(16);
                let mut nearby_lights: Vec<WorldLight> = Vec::with_capacity(32);

                loop {
                    let ci = next_ref.fetch_add(1, Ordering::Relaxed);
                    if ci >= num_chunks {
                        break;
                    }
                    let start = ci * chunk_size;
                    let end = (start + chunk_size).min(prop_count);

                    let mut local_verts: Vec<WorldVertex> =
                        Vec::with_capacity((end - start) * 512);
                    let mut local_stages: Vec<StageIndexBuckets> =
                        (0..num_stages).map(|_| StageIndexBuckets::default()).collect();
                    let mut local_sky3d = StageIndexBuckets::default();
                    let mut local_baked = 0usize;

                    for inst in &sprp.instances[start..end] {
                        let Some(ref parsed) = mdl_cache[inst.prop_type] else {
                            continue;
                        };
                        let v_cnt = parsed.vertices.len();
                        if remap_stamp.len() < v_cnt {
                            remap_stamp.resize(v_cnt, 0);
                            remap_val.resize(v_cnt, 0);
                        }

                        // Pick PVS stage AND baked VRAD leaf ambient cube from the prop's BSP leaves
                        let mut cube: Option<AmbientCube> = inst.lighting_origin.and_then(|lo| {
                            let l_idx = bsp_tree.point_leaf(lo)?;
                            leaf_ambient.get(l_idx).copied().flatten()
                        });
                        let mut prop_stage = STAGE_INVALID;
                        for li in 0..inst.p_leaf_cnt.min(16) {
                            if let Some(&leaf_id) = sprp.prop_leaves.get(inst.first_leaf + li) {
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
                            prop_stage = bsp_tree.raw_stage_for_pos(inst.origin);
                        }
                        if prop_stage == STAGE_INVALID {
                            prop_stage = 0;
                        }

                        let rot = angle_matrix(inst.angles);

                        // Decode exact VRAD baked per-vertex lighting (`.vhv`) into thread-local stamp buffer!
                        cur_vhv_stamp = cur_vhv_stamp.wrapping_add(1);
                        if cur_vhv_stamp == 0 {
                            vhv_stamp.fill(0);
                            cur_vhv_stamp = 1;
                        }
                        let has_vhv = load_static_prop_vhv_into(
                            assets,
                            inst.prop_idx,
                            parsed,
                            is_hdr_lighting,
                            vhv_lut_ref,
                            cur_vhv_stamp,
                            &mut vhv_stamp,
                            &mut vhv_rgb,
                            &mut lod0_meshes_scratch,
                        );
                        let mut nearby_ready = false;
                        let prop_radius = mdl_radii_ref[inst.prop_type] * inst.uniform_scale;

                        for sub in &parsed.submeshes {
                            let pm = prop_mat_map
                                .get(&(inst.prop_type, inst.skin, sub.material_slot))
                                .copied()
                                .unwrap_or(default_pm);

                            let alpha16 = (pm.alpha.clamp(0.0, 1.0) * 65535.0).round() as u32;
                            let blend_flags = pm.flags | (alpha16 & 0xffff);
                            let is_nocull = (pm.flags & WORLD_FLAG_NOCULL) != 0;
                            let is_unlit = (pm.flags & WORLD_FLAG_UNLIT) != 0;
                            let unlit_color = if is_unlit {
                                [
                                    pm.tint[0].clamp(0.0, 2.0).powf(2.2),
                                    pm.tint[1].clamp(0.0, 2.0).powf(2.2),
                                    pm.tint[2].clamp(0.0, 2.0).powf(2.2),
                                ]
                            } else {
                                [0.0; 3]
                            };

                            let dst = if prop_stage == STAGE_SKY3D {
                                local_sky3d.bucket_mut(pm.bucket)
                            } else {
                                local_stages[(prop_stage as usize).min(num_stages - 1)]
                                    .bucket_mut(pm.bucket)
                            };

                            cur_remap_stamp = cur_remap_stamp.wrapping_add(1);
                            if cur_remap_stamp == 0 {
                                remap_stamp.fill(0);
                                cur_remap_stamp = 1;
                            }
                            let base_v = local_verts.len() as u32;
                            dst.reserve(sub.indices.len());

                            for &src_idx in &sub.indices {
                                let si = src_idx as usize;
                                let dst_idx = if remap_stamp[si] == cur_remap_stamp {
                                    remap_val[si]
                                } else {
                                    let mv = parsed.vertices[si];
                                    let rp = mul_mat3(rot, mv.pos);
                                    let wpos = [
                                        rp[0] * inst.uniform_scale + inst.origin[0],
                                        rp[1] * inst.uniform_scale + inst.origin[1],
                                        rp[2] * inst.uniform_scale + inst.origin[2],
                                    ];
                                    let wn = norm3(mul_mat3(rot, mv.normal));

                                    let color = if is_unlit {
                                        unlit_color
                                    } else {
                                        let vhv_hit = has_vhv
                                            && si < vhv_stamp.len()
                                            && vhv_stamp[si] == cur_vhv_stamp;
                                        let baked = if vhv_hit {
                                            vhv_rgb[si]
                                        } else {
                                            if !nearby_ready {
                                                nearby_ready = true;
                                                nearby_lights.clear();
                                                for wl in &bsp_tree.world_lights {
                                                    let dx = wl.origin[0] - inst.origin[0];
                                                    let dy = wl.origin[1] - inst.origin[1];
                                                    let dz = wl.origin[2] - inst.origin[2];
                                                    let r = (if wl.radius > 1.0 {
                                                        wl.radius
                                                    } else {
                                                        1400.0
                                                    }) + prop_radius;
                                                    if dx * dx + dy * dy + dz * dz <= r * r {
                                                        nearby_lights.push(*wl);
                                                    }
                                                }
                                            }
                                            let wl_c = bsp_tree.eval_world_lights_from_slice(
                                                &nearby_lights,
                                                wpos,
                                                wn,
                                                is_nocull,
                                                lm_scale,
                                            );
                                            if has_vhv {
                                                if let Some(c) = cube {
                                                    let base_c = c.eval_mapped(wn);
                                                    [
                                                        (base_c[0] + wl_c[0]).min(8.0),
                                                        (base_c[1] + wl_c[1]).min(8.0),
                                                        (base_c[2] + wl_c[2]).min(8.0),
                                                    ]
                                                } else {
                                                    [
                                                        (env.ambient_color[0] * 0.55 + wl_c[0])
                                                            .min(8.0),
                                                        (env.ambient_color[1] * 0.55 + wl_c[1])
                                                            .min(8.0),
                                                        (env.ambient_color[2] * 0.55 + wl_c[2])
                                                            .min(8.0),
                                                    ]
                                                }
                                            } else if let Some(c) = cube {
                                                let base_c = if is_nocull {
                                                    let l_pos = c.eval_mapped(wn);
                                                    let l_neg =
                                                        c.eval_mapped([-wn[0], -wn[1], -wn[2]]);
                                                    [
                                                        l_pos[0].max(l_neg[0] * 0.85),
                                                        l_pos[1].max(l_neg[1] * 0.85),
                                                        l_pos[2].max(l_neg[2] * 0.85),
                                                    ]
                                                } else {
                                                    c.eval_mapped(wn)
                                                };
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
                                                [
                                                    (env.ambient_color[0] * 0.65
                                                        + env.sun_color[0] * hl * 0.65
                                                        + wl_c[0])
                                                        .min(8.0),
                                                    (env.ambient_color[1] * 0.65
                                                        + env.sun_color[1] * hl * 0.65
                                                        + wl_c[1])
                                                        .min(8.0),
                                                    (env.ambient_color[2] * 0.65
                                                        + env.sun_color[2] * hl * 0.65
                                                        + wl_c[2])
                                                        .min(8.0),
                                                ]
                                            }
                                        };
                                        [
                                            baked[0] * pm.tint[0],
                                            baked[1] * pm.tint[1],
                                            baked[2] * pm.tint[2],
                                        ]
                                    };

                                    let id = (local_verts.len() as u32) - base_v;
                                    local_verts.push(WorldVertex {
                                        pos: wpos,
                                        normal: wn,
                                        uv: mv.uv,
                                        lm_uv: [0.0, 0.0],
                                        color,
                                        tex_id: pm.slot,
                                        tex_id2: pm.detail_pack,
                                        blend_flags,
                                    });
                                    remap_stamp[si] = cur_remap_stamp;
                                    remap_val[si] = id;
                                    id
                                };
                                dst.push(base_v + dst_idx);
                            }
                        }
                        local_baked += 1;
                    }

                    *chunk_out_ref[ci].lock().unwrap() = Some(PropBakeChunk {
                        vertices: local_verts,
                        stage_buckets: local_stages,
                        sky3d_buckets: local_sky3d,
                        baked_count: local_baked,
                    });
                }
            });
        }
    });

    // Collect baked chunks in exact deterministic order!
    chunk_out
        .into_iter()
        .filter_map(|m| m.into_inner().unwrap())
        .collect()
}

/// Decode VRAD baked per-vertex static prop lighting (`sp_hdr_<i>.vhv` / `sp_<i>.vhv`) from BSP pakfile
/// directly into reusable thread-local stamp buffers using a precomputed 256-entry gamma LUT!
#[allow(clippy::too_many_arguments)]
fn load_static_prop_vhv_into(
    assets: &AssetStore,
    prop_idx: usize,
    parsed: &ParsedMdl,
    is_hdr: bool,
    vhv_lut: &[f32; 256],
    stamp: u32,
    out_stamp: &mut Vec<u32>,
    out_rgb: &mut Vec<[f32; 3]>,
    lod0_meshes: &mut Vec<(usize, usize)>,
) -> bool {
    if parsed.lod0_sg_vvd_indices.is_empty() {
        return false;
    }
    let Some(pak) = assets.pak.as_ref() else {
        return false;
    };
    let Some(bytes) = (if is_hdr {
        pak.read_file(&format!("sp_hdr_{prop_idx}.vhv"))
            .or_else(|| pak.read_file(&format!("sp_{prop_idx}.vhv")))
    } else {
        pak.read_file(&format!("sp_{prop_idx}.vhv"))
            .or_else(|| pak.read_file(&format!("sp_hdr_{prop_idx}.vhv")))
    }) else {
        return false;
    };
    if bytes.len() < 40 {
        return false;
    }
    let version = i32_le(&bytes, 0);
    let checksum = i32_le(&bytes, 4) as u32;
    let vertex_size = i32_le(&bytes, 12) as u32;
    let num_meshes = i32_le(&bytes, 20).max(0) as usize;
    if version != 2 || vertex_size != 4 || checksum != parsed.checksum {
        return false;
    }
    if 40 + num_meshes * 28 > bytes.len() {
        return false;
    }

    lod0_meshes.clear();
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
        return false;
    }
    for ((m_verts, _), sg_vvd) in lod0_meshes.iter().zip(parsed.lod0_sg_vvd_indices.iter()) {
        if *m_verts != sg_vvd.len() {
            return false;
        }
    }

    let n = parsed.vertices.len();
    if out_stamp.len() < n {
        out_stamp.resize(n, 0);
        out_rgb.resize(n, [0.0; 3]);
    }
    for (&(m_verts, m_ofs), sg_vvd) in lod0_meshes.iter().zip(parsed.lod0_sg_vvd_indices.iter()) {
        for v in 0..m_verts {
            let vvd_idx = sg_vvd[v] as usize;
            if vvd_idx >= n {
                continue;
            }
            let off = m_ofs + v * 4;
            // VRAD writes BGRA8 (`vradstaticprops.cpp:1585`)
            let lb = vhv_lut[bytes[off] as usize];
            let lg = vhv_lut[bytes[off + 1] as usize];
            let lr = vhv_lut[bytes[off + 2] as usize];
            out_stamp[vvd_idx] = stamp;
            out_rgb[vvd_idx] = [lr, lg, lb];
        }
    }
    true
}

/// Parse static point, spotlight, and surface lamps from `LUMP_WORLDLIGHTS_HDR` (fallback `LUMP_WORLDLIGHTS`).
fn parse_world_lights_raw(raw: &[u8]) -> Vec<WorldLight> {
    if raw.len() < 88 {
        return Vec::new();
    }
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

fn parse_leaf_ambient_raw(idx_raw: &[u8], lit_raw: &[u8]) -> Vec<Option<AmbientCube>> {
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

fn prepare_cubemap_targets(
    assets: &AssetStore,
    map_stem: &str,
    cubemaps_raw: &[u8],
) -> (Vec<String>, Vec<(String, Option<[f32; 3]>)>) {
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

    let mut targets: Vec<(String, Option<[f32; 3]>)> = Vec::with_capacity(MAX_CUBEMAPS);
    targets.push(("cubemapdefault".to_string(), None));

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
        while (cursor as usize) < raw_probes.len() && targets.len() < MAX_CUBEMAPS {
            let o = raw_probes[cursor as usize];
            targets.push((
                format!("c{}_{}_{}", o[0], o[1], o[2]),
                Some([o[0] as f32, o[1] as f32, o[2] as f32]),
            ));
            cursor += step;
        }
    }
    (map_dirs, targets)
}

fn load_one_cubemap(
    assets: &AssetStore,
    map_dirs: &[String],
    fname_no_ext: &str,
) -> Option<DecodedCubemap> {
    for pref in map_dirs {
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
}

fn assemble_cubemaps(
    targets: &[(String, Option<[f32; 3]>)],
    mut decoded: Vec<Option<DecodedCubemap>>,
) -> (Vec<DecodedCubemap>, Vec<CubemapProbe>, bool) {
    let mut cubemaps: Vec<DecodedCubemap> = Vec::with_capacity(MAX_CUBEMAPS);
    let mut probes: Vec<CubemapProbe> = Vec::with_capacity(MAX_CUBEMAPS);
    let mut default_loaded = false;

    if let Some(Some(def_cm)) = decoded.get_mut(0).map(Option::take) {
        cubemaps.push(def_cm);
        default_loaded = true;
    } else {
        cubemaps.push(fallback_cubemap());
    }

    for (i, (_, pos_opt)) in targets.iter().enumerate().skip(1) {
        if cubemaps.len() >= MAX_CUBEMAPS {
            break;
        }
        if let (Some(pos), Some(cm)) = (pos_opt, decoded[i].take()) {
            let slot = cubemaps.len() as u32;
            if !default_loaded {
                cubemaps[0] = cm.clone();
                default_loaded = true;
            }
            cubemaps.push(cm);
            probes.push(CubemapProbe { pos: *pos, slot });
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
    let props: [u8; 5] = raw[12..17].try_into().unwrap();
    decompress_lzma1(&props, actual_size, &raw[17..payload_end])
        .map_err(|e| format!("LZMA BSP lump decompress failed: {e}"))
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
