//! From-scratch Valve VBSP v20 loader with:
//! - LZMA lump decompression
//! - `LUMP_ENTITIES` parsing (`skyname`, `sky_camera`, `light_environment`, `env_fog_controller`, static brush entities)
//! - `LUMP_NODES` / `LUMP_LEAFS` / `LUMP_LEAFFACES` / `LUMP_VISIBILITY` PVS connected-component stage partitioning
//!   (cleanly isolates multi-stage maps like `pl_patagonia` and extracts the 16x 3D Skybox!)
//! - Authentic 6-face TF2 skybox loading (`rt, bk, lf, ft, up, dn`) + 16x 3D Skybox
//! - Worldspawn brushes + static `func_brush`/`func_illusionary`/`func_wall` + dynamic `*N` brush submodels
//! - Terrain displacements (`LUMP_DISPINFO` + `LUMP_DISP_VERTS`) with 2-texture `WorldVertexTransition` alpha blending
//! - Map overlays (`LUMP_OVERLAYS`) clipped against target BSP faces with VRAD leaf-cube illumination
//! - Dedicated opaque, double-sided (`$nocull`), overlay, and translucent/water index ranges
//! - Shelf-packed `4096x4096` baked VRAD HDR lightmap atlas
//! - `LUMP_GAME_LUMP` (`sprp`) static props decoded via StudioMDL (`.mdl`/`.vvd`/`.dx90.vtx`)
//!   with baked VRAD 6-sided leaf ambient cube lighting (`LUMP_LEAF_AMBIENT_LIGHTING_HDR`)

use crate::fxhash::FxHashMap;
use crate::mdl::{load_mdl, ParsedMdl};
use crate::mmap::{MappedFile, SharedBytes};
use crate::sched::CriticalSlotLease;
use crate::vpk::{decompress_lzma1, shared_tf2_vpks, AssetStore, VmtInfo, ZipPak};
use crate::vtf::{
    decode_vtf, decode_vtf_cubemap, decode_vtf_linear, decode_vtf_rgbs_hdr, f32_to_ufloat10,
    f32_to_ufloat11, pack_r11g11b10f, DecodedCubemap, DecodedVtf, GpuTexFormat,
};
use std::borrow::Cow;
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
const LUMP_LEAFBRUSHES: usize = 17;
const LUMP_BRUSHES: usize = 18;
const LUMP_BRUSHSIDES: usize = 19;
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
const SURF_BUMPLIGHT: i32 = 0x0800;

const SKY_SURF_MASK: i32 = SURF_SKY | SURF_SKY2D;
const SKIP_SURF_MASK: i32 = SURF_NODRAW | SURF_HINT | SURF_SKIP | SURF_TRIGGER;

// `CONTENTS_*` / `MASK_OPAQUE` / `LEAF_FLAGS_*` / `DWL_FLAGS_*` from `bspflags.h` & `bspfile.h`
const CONTENTS_SOLID: i32 = 0x0001;
const CONTENTS_WINDOW: i32 = 0x0002;
const CONTENTS_GRATE: i32 = 0x0008;
const CONTENTS_OPAQUE: i32 = 0x0080;
const CONTENTS_MOVEABLE: i32 = 0x4000;
const MASK_OPAQUE: i32 = CONTENTS_SOLID | CONTENTS_MOVEABLE | CONTENTS_OPAQUE;
/// Solid map brushes collided by `COLLISION_GROUP_DEBRIS` ragdolls (worldspawn, `func_detail`, windows, grates).
const MASK_RAGDOLL_SOLID: i32 = MASK_OPAQUE | CONTENTS_WINDOW | CONTENTS_GRATE;
const LEAF_FLAGS_SKY: u8 = 0x01;
const LEAF_FLAGS_SKY2D: u8 = 0x04;
const DWL_FLAGS_INAMBIENTCUBE: i32 = 0x01;
const BRUSHSIDE_SKY_BIT: u32 = 1 << 31;
const BRUSHSIDE_PLANE_MASK: u32 = !BRUSHSIDE_SKY_BIT;
/// Set on `BspTree::brushes[i].1` for brushes that are ragdoll-solid (window/grate) but NOT `MASK_OPAQUE`,
/// so `trace_hits_sky` skips them while `query_capsule_contacts` collides with them.
const BRUSH_NON_OPAQUE_BIT: u16 = 1 << 15;
const BRUSH_NSIDES_MASK: u16 = !BRUSH_NON_OPAQUE_BIT;

pub const MAX_WORLD_TEXTURES: usize = 4090;
pub const MAX_CUBEMAPS: usize = 256;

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
const STAGE_OFFMAP: i16 = -3;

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

const _: () = assert!(std::mem::size_of::<WorldVertex>() == 64);
unsafe impl crate::cache::Pod for WorldVertex {}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct IndexRange {
    pub first_index: u32,
    pub index_count: u32,
}

const _: () = assert!(std::mem::size_of::<IndexRange>() == 8);
unsafe impl crate::cache::Pod for IndexRange {}

impl IndexRange {
    #[inline]
    pub fn is_empty(self) -> bool {
        self.index_count == 0
    }
}

/// Per-PVS-stage (or 3D skybox) draw slices inside the unified `BspWorld` index buffers.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct StageRanges {
    pub opaque: IndexRange,
    pub nocull: IndexRange,
    pub overlays: IndexRange,
    pub translucent: IndexRange,
}

const _: () = assert!(std::mem::size_of::<StageRanges>() == 32);
unsafe impl crate::cache::Pod for StageRanges {}

/// Spatial chunk of contiguous indices inside `BspWorld::indices` with exact tight AABB
/// and conservative BSP PVS cluster list for runtime frustum + PVS + front-to-back culling.
#[derive(Debug, Clone)]
pub struct WorldChunk {
    pub range: IndexRange,
    /// Leading contiguous index count within `range` containing pure lightmapped opaque brush
    /// triangles safe for the specialized `WORLD_BRUSH_FAST` shader (`0` when unsplit).
    pub fast_count: u32,
    pub mins: [f32; 3],
    pub maxs: [f32; 3],
    /// Non-negative BSP clusters intersecting this chunk's padded AABB; empty => always PVS-visible.
    pub clusters: Vec<u16>,
    /// Compact 64-bit PVS bitmask spanning `pvs_word_base..(pvs_word_base + pvs_words.len())`.
    /// Empty => always PVS-visible.
    pub pvs_word_base: u16,
    pub pvs_words: Vec<u64>,
}

/// Per-stage spatial chunks partitioning `StageRanges::opaque` and `StageRanges::nocull`.
#[derive(Debug, Clone, Default)]
pub struct StageChunks {
    pub opaque: Vec<WorldChunk>,
    pub nocull: Vec<WorldChunk>,
}

/// Local-space draw slices for a dynamic BSP brush submodel (`*1`, `*2`, ...).
#[derive(Debug, Clone, Copy, Default)]
pub struct SubmodelRanges {
    pub opaque: IndexRange,
    pub nocull: IndexRange,
    pub translucent: IndexRange,
    /// Conservative local-space bounding sphere for per-frame frustum culling.
    pub bound_center: [f32; 3],
    pub bound_radius: f32,
}

/// 16x 3D Skybox camera & fog settings parsed from `sky_camera` in `LUMP_ENTITIES`.
#[derive(Debug, Clone, Copy)]
pub struct SkyCameraInfo {
    pub origin: [f32; 3],
    pub scale: f32,
    pub fog_color: [f32; 3],
    pub fog_color2: [f32; 3],
    pub fog_dir: [f32; 3],
    pub fog_blend: bool,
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
            fog_color2: [0.32, 0.44, 0.58],
            fog_dir: [1.0, 0.0, 0.0],
            fog_blend: false,
            fog_start: 500.0,
            fog_end: 10000.0,
            fog_max_density: 0.75,
            fog_enable: true,
        }
    }
}

/// Exact Valve `CViewRender::GetFogColor` directional dual-color fog blend (`viewrender.cpp:1563-1584`):
/// blends `fogcolor` (looking along `dir_primary`) and `fogcolor2` (looking opposite) in sRGB space
/// via `0.5 * dot(cam_fwd, dir_primary) + 0.5`, then returns linear HDR radiance.
#[inline]
pub fn eval_valve_fog_color(
    primary_lin: [f32; 3],
    secondary_lin: [f32; 3],
    dir_primary: [f32; 3],
    blend: bool,
    cam_fwd: [f32; 3],
) -> [f32; 3] {
    if !blend {
        return primary_lin;
    }
    let dot = cam_fwd[0] * dir_primary[0] + cam_fwd[1] * dir_primary[1] + cam_fwd[2] * dir_primary[2];
    let t = (0.5 * dot + 0.5).clamp(0.0, 1.0);
    let inv_t = 1.0 - t;
    let mix_ch = |a_lin: f32, b_lin: f32| -> f32 {
        let a_s = a_lin.max(0.0).powf(1.0 / 2.2);
        let b_s = b_lin.max(0.0).powf(1.0 / 2.2);
        (a_s * t + b_s * inv_t).clamp(0.0, 1.0).powf(2.2)
    };
    [
        mix_ch(primary_lin[0], secondary_lin[0]),
        mix_ch(primary_lin[1], secondary_lin[1]),
        mix_ch(primary_lin[2], secondary_lin[2]),
    ]
}

#[derive(Debug, Clone, Copy)]
struct BspNode {
    plane_normal: [f32; 3],
    plane_dist: f32,
    children: [i32; 2],
    /// Axial plane fast-path tag (`0 = +X, 1 = +Y, 2 = +Z, 3 = general`), matching Source `cplane_t::type`.
    plane_type: u8,
}

impl BspNode {
    #[inline]
    fn new(plane_normal: [f32; 3], plane_dist: f32, children: [i32; 2]) -> Self {
        let plane_type = if plane_normal[0] == 1.0 && plane_normal[1] == 0.0 && plane_normal[2] == 0.0
        {
            0
        } else if plane_normal[0] == 0.0 && plane_normal[1] == 1.0 && plane_normal[2] == 0.0 {
            1
        } else if plane_normal[0] == 0.0 && plane_normal[1] == 0.0 && plane_normal[2] == 1.0 {
            2
        } else {
            3
        };
        Self {
            plane_normal,
            plane_dist,
            children,
            plane_type,
        }
    }

    #[inline(always)]
    fn dist_point(&self, p: [f32; 3]) -> f32 {
        match self.plane_type {
            0 => p[0] - self.plane_dist,
            1 => p[1] - self.plane_dist,
            2 => p[2] - self.plane_dist,
            _ => {
                p[0] * self.plane_normal[0]
                    + p[1] * self.plane_normal[1]
                    + p[2] * self.plane_normal[2]
                    - self.plane_dist
            }
        }
    }

    #[inline(always)]
    fn dist_ray(&self, a: [f32; 3], delta: [f32; 3]) -> (f32, f32) {
        match self.plane_type {
            0 => (a[0] - self.plane_dist, delta[0]),
            1 => (a[1] - self.plane_dist, delta[1]),
            2 => (a[2] - self.plane_dist, delta[2]),
            _ => (
                a[0] * self.plane_normal[0]
                    + a[1] * self.plane_normal[1]
                    + a[2] * self.plane_normal[2]
                    - self.plane_dist,
                delta[0] * self.plane_normal[0]
                    + delta[1] * self.plane_normal[1]
                    + delta[2] * self.plane_normal[2],
            ),
        }
    }
}

/// Baked `env_cubemap` probe position and GPU bindless cubemap index.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct CubemapProbe {
    pub pos: [f32; 3],
    pub slot: u32,
}

const _: () = assert!(std::mem::size_of::<CubemapProbe>() == 16);
unsafe impl crate::cache::Pod for CubemapProbe {}

/// Static baked BSP world light (`dworldlight_t` from `LUMP_WORLDLIGHTS_HDR` / `LUMP_WORLDLIGHTS`).
#[repr(C)]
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

const _: () = assert!(std::mem::size_of::<WorldLight>() == 68);
unsafe impl crate::cache::Pod for WorldLight {}

/// One VRAD leaf ambient sample (`mleafambientlighting_t`: raw 6-sided RGBExp32 cube + packed 0..255
/// position inside leaf AABB). Stored compactly as 28 bytes (matching the BSP lump 1:1) and decoded
/// on demand via exact IEEE-754 exponent shifts so load time is O(1) memcpy and cache footprint is 2.7x smaller.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct LeafAmbientSample {
    raw_faces: [[u8; 4]; 6],
    pos_u8: [u8; 3],
    _pad: u8,
}

const _: () = assert!(std::mem::size_of::<LeafAmbientSample>() == 28);
unsafe impl crate::cache::Pod for LeafAmbientSample {}

impl LeafAmbientSample {
    #[inline]
    fn decode_cube(&self) -> AmbientCube {
        let mut faces = [[0.0f32; 3]; 6];
        for f in 0..6 {
            faces[f] = decode_rgbexp32_cube(&self.raw_faces[f]);
        }
        AmbientCube { faces }
    }
}

/// Compact 2D XY spatial hash grid accelerating `BspTree::eval_world_lights_hemi` from O(N_lights)
/// to O(local_lights) with 100% mathematically identical results.
#[derive(Debug, Clone, Default)]
struct WorldLightGrid {
    min_x: f32,
    min_y: f32,
    inv_cell: f32,
    nx: usize,
    ny: usize,
    /// Per-cell `(start, count)` slice into `indices`.
    cells: Vec<(u32, u16)>,
    /// Indices into `BspTree::world_lights`.
    indices: Vec<u16>,
}

impl WorldLightGrid {
    fn build(lights: &[WorldLight]) -> Self {
        if lights.is_empty() || lights.len() > u16::MAX as usize {
            return Self::default();
        }
        let mut min_x = f32::INFINITY;
        let mut min_y = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let mut max_y = f32::NEG_INFINITY;

        // Compute exact conservative influence radius per light (`lm_scale <= 4.0`, peak cutoff `0.011`).
        let mut eff_radii: Vec<f32> = Vec::with_capacity(lights.len());
        for wl in lights {
            let max_r = if wl.radius > 1.0 { wl.radius } else { 1400.0 };
            let max_c = wl.intensity[0].max(wl.intensity[1]).max(wl.intensity[2]);
            let d_cut = match wl.ltype {
                0 => (max_c * 365.0).sqrt(),
                1 | 2 => {
                    if wl.quad_attn > 1e-9 {
                        ((max_c * 365.0) / wl.quad_attn).sqrt()
                    } else if wl.lin_attn > 1e-9 {
                        (max_c * 365.0) / wl.lin_attn
                    } else {
                        max_r
                    }
                }
                _ => 0.0,
            };
            let r = max_r.min(d_cut + 2.0).max(0.0);
            eff_radii.push(r);
            if r > 0.0 {
                min_x = min_x.min(wl.origin[0] - r);
                min_y = min_y.min(wl.origin[1] - r);
                max_x = max_x.max(wl.origin[0] + r);
                max_y = max_y.max(wl.origin[1] + r);
            }
        }
        if !min_x.is_finite() {
            return Self::default();
        }

        const MAX_DIM: usize = 48;
        let span_x = (max_x - min_x).max(1.0);
        let span_y = (max_y - min_y).max(1.0);
        let cell = (span_x.max(span_y) / MAX_DIM as f32).max(512.0);
        let inv_cell = 1.0 / cell;
        let nx = ((span_x * inv_cell).ceil() as usize).clamp(1, MAX_DIM);
        let ny = ((span_y * inv_cell).ceil() as usize).clamp(1, MAX_DIM);
        let n_cells = nx * ny;

        // Pass 1: count entries per cell
        let mut counts = vec![0u32; n_cells];
        let mut total = 0usize;
        for (i, wl) in lights.iter().enumerate() {
            let r = eff_radii[i];
            if r <= 0.0 {
                continue;
            }
            let x0 = (((wl.origin[0] - r - min_x) * inv_cell).floor() as isize).clamp(0, nx as isize - 1) as usize;
            let x1 = (((wl.origin[0] + r - min_x) * inv_cell).floor() as isize).clamp(0, nx as isize - 1) as usize;
            let y0 = (((wl.origin[1] - r - min_y) * inv_cell).floor() as isize).clamp(0, ny as isize - 1) as usize;
            let y1 = (((wl.origin[1] + r - min_y) * inv_cell).floor() as isize).clamp(0, ny as isize - 1) as usize;
            for cy in y0..=y1 {
                let row = cy * nx;
                for cx in x0..=x1 {
                    counts[row + cx] += 1;
                    total += 1;
                }
            }
        }

        // Prefix sums -> CSR offsets
        let mut cells = Vec::with_capacity(n_cells);
        let mut offsets = vec![0u32; n_cells];
        let mut cur = 0u32;
        for c in 0..n_cells {
            let cnt = counts[c].min(u16::MAX as u32) as u16;
            cells.push((cur, cnt));
            offsets[c] = cur;
            cur += cnt as u32;
        }
        let mut indices = vec![0u16; total];

        // Pass 2: scatter light indices
        for (i, wl) in lights.iter().enumerate() {
            let r = eff_radii[i];
            if r <= 0.0 {
                continue;
            }
            let x0 = (((wl.origin[0] - r - min_x) * inv_cell).floor() as isize).clamp(0, nx as isize - 1) as usize;
            let x1 = (((wl.origin[0] + r - min_x) * inv_cell).floor() as isize).clamp(0, nx as isize - 1) as usize;
            let y0 = (((wl.origin[1] - r - min_y) * inv_cell).floor() as isize).clamp(0, ny as isize - 1) as usize;
            let y1 = (((wl.origin[1] + r - min_y) * inv_cell).floor() as isize).clamp(0, ny as isize - 1) as usize;
            let idx_u16 = i as u16;
            for cy in y0..=y1 {
                let row = cy * nx;
                for cx in x0..=x1 {
                    let ci = row + cx;
                    let dst = offsets[ci] as usize;
                    if dst < indices.len() {
                        indices[dst] = idx_u16;
                        offsets[ci] += 1;
                    }
                }
            }
        }

        Self {
            min_x,
            min_y,
            inv_cell,
            nx,
            ny,
            cells,
            indices,
        }
    }

    #[inline]
    fn cell_slice(&self, pos: [f32; 3]) -> Option<&[u16]> {
        if self.cells.is_empty() {
            return None;
        }
        let fx = (pos[0] - self.min_x) * self.inv_cell;
        let fy = (pos[1] - self.min_y) * self.inv_cell;
        if fx < 0.0 || fy < 0.0 {
            return Some(&[]);
        }
        let cx = fx as usize;
        let cy = fy as usize;
        if cx >= self.nx || cy >= self.ny {
            return Some(&[]);
        }
        let (start, count) = self.cells[cy * self.nx + cx];
        let s = start as usize;
        Some(&self.indices[s..s + count as usize])
    }

    /// Visit every unique world light index whose conservative influence disk overlaps the XY box
    /// `[pos.x - radius .. pos.x + radius] x [pos.y - radius .. pos.y + radius]`.
    /// Returns `false` if the grid is empty (caller should fall back to scanning all lights).
    #[inline]
    fn for_each_in_xy_radius<F: FnMut(usize)>(
        &self,
        pos: [f32; 3],
        radius: f32,
        seen_stamp: &mut Vec<u32>,
        cur_stamp: &mut u32,
        num_lights: usize,
        mut f: F,
    ) -> bool {
        if self.cells.is_empty() {
            return false;
        }
        let fx0 = (pos[0] - radius - self.min_x) * self.inv_cell;
        let fx1 = (pos[0] + radius - self.min_x) * self.inv_cell;
        let fy0 = (pos[1] - radius - self.min_y) * self.inv_cell;
        let fy1 = (pos[1] + radius - self.min_y) * self.inv_cell;
        if fx1 < 0.0 || fy1 < 0.0 || fx0 >= self.nx as f32 || fy0 >= self.ny as f32 {
            return true;
        }
        let x0 = (fx0.floor() as isize).clamp(0, self.nx as isize - 1) as usize;
        let x1 = (fx1.floor() as isize).clamp(0, self.nx as isize - 1) as usize;
        let y0 = (fy0.floor() as isize).clamp(0, self.ny as isize - 1) as usize;
        let y1 = (fy1.floor() as isize).clamp(0, self.ny as isize - 1) as usize;
        if x0 == x1 && y0 == y1 {
            let (start, count) = self.cells[y0 * self.nx + x0];
            let s = start as usize;
            let e = (s + count as usize).min(self.indices.len());
            for &li in &self.indices[s..e] {
                f(li as usize);
            }
            return true;
        }
        if seen_stamp.len() < num_lights {
            seen_stamp.resize(num_lights, 0);
        }
        *cur_stamp = cur_stamp.wrapping_add(1);
        if *cur_stamp == 0 {
            seen_stamp.fill(0);
            *cur_stamp = 1;
        }
        let stamp = *cur_stamp;
        for cy in y0..=y1 {
            let row = cy * self.nx;
            for cx in x0..=x1 {
                let (start, count) = self.cells[row + cx];
                let s = start as usize;
                let e = (s + count as usize).min(self.indices.len());
                for &li in &self.indices[s..e] {
                    let idx = li as usize;
                    if seen_stamp[idx] != stamp {
                        seen_stamp[idx] = stamp;
                        f(idx);
                    }
                }
            }
        }
        true
    }
}

struct ParsedLeafAmbient {
    leaf_idx: Vec<(u16, u16)>, // (sample_count, first_sample_or_neighbor_leaf)
    samples: Vec<LeafAmbientSample>,
}

struct ParsedWorldLights {
    local: Vec<WorldLight>,
    skylight: Option<([f32; 3], [f32; 3])>, // (intensity, shine_normal)
    skyambient: Option<[f32; 3]>,
}

/// Map-owned dynamic brush submodel (`func_door*`, `func_movelinear`, `func_rotating`)
/// seeded from BSP `LUMP_ENTITIES` so out-of-PVS doors/gates remain loaded in their
/// default pose until their live networked edict enters PVS.
#[derive(Debug, Clone, Copy)]
pub struct BspSeedSubmodel {
    pub model_idx: usize,
    pub origin: [f32; 3],
    pub angles: [f32; 3],
    pub stage: i16,
    /// BSP PVS cluster containing this submodel (`-1` if unresolved).
    pub cluster: i16,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BspSeedKind {
    PropDynamic,
    DoorParentedProp,
    Pickup,
    ControlPoint { cp_index: u8, default_owner: u8 },
}

/// Map-owned dynamic StudioMDL entity (`prop_dynamic*`, `item_healthkit_*`, `item_ammopack_*`,
/// `team_control_point`) seeded from BSP `LUMP_ENTITIES` so out-of-PVS map props, pickups,
/// and control point holograms stay rendered before the POV player visits their PVS.
#[derive(Debug, Clone)]
pub struct BspSeedProp {
    pub model: String,
    pub origin: [f32; 3],
    pub angles: [f32; 3],
    pub skin: i8,
    pub body: u16,
    pub scale: f32,
    pub stage: i16,
    /// BSP PVS cluster containing this prop (`-1` if unresolved).
    pub cluster: i16,
    pub kind: BspSeedKind,
    /// Optional per-team model overrides `[neutral, red, blu]` for `team_control_point`.
    pub cp_models: Option<[String; 3]>,
}

/// Contact point returned by `BspTree::query_capsule_contacts` for rigid-body XPBD ragdoll physics.
#[derive(Debug, Clone, Copy)]
pub struct WorldContact {
    /// Contact point on the static world surface (Source world inches).
    pub point_world: [f32; 3],
    /// Closest point on the capsule's inner segment `[a, b]` (Source world inches).
    pub seg_point: [f32; 3],
    /// Outward unit surface normal pointing from static world toward the dynamic body.
    pub normal: [f32; 3],
    /// Positive penetration depth (`> 0.0`) along `normal`.
    pub depth: f32,
}

/// Static world collision triangle (playable terrain displacement or solid static prop `.phy` hull).
#[derive(Debug, Clone, Copy)]
struct CollTri {
    v0: [f32; 3],
    v1: [f32; 3],
    v2: [f32; 3],
    /// Outward unit face normal.
    normal: [f32; 3],
    /// `true` for single-sided displacement terrain (enables backside push-out protection).
    one_sided: bool,
}

/// Compact 2D XY spatial hash grid accelerating capsule vs displacement & static-prop `.phy` collision.
/// Stores per-cell Z bounds and cell-order SoA triangle AABBs for SIMD 8-wide branchless filtering
/// with zero random `CollTri` memory reads on rejected triangles and 100% exact visit order.
#[derive(Debug, Clone, Default)]
struct CollTriGrid {
    min_x: f32,
    min_y: f32,
    inv_cell: f32,
    nx: usize,
    ny: usize,
    /// Flat `nx * ny` cell `(start, len)` ranges into `tri_indices` and cell-order AABB arrays.
    cells: Vec<(u32, u32)>,
    /// Per-cell `[min_z, max_z]` for O(1) Z-disjoint cell rejection.
    cell_z: Vec<[f32; 2]>,
    tri_indices: crate::cache::PodBuf<u32>,
    /// Cell-order SoA AABBs aligned 1-to-1 with `tri_indices` for L1 sequential 8-wide SIMD filtering.
    tri_min_z: crate::cache::PodBuf<f32>,
    tri_max_z: crate::cache::PodBuf<f32>,
    tri_min_x: crate::cache::PodBuf<f32>,
    tri_max_x: crate::cache::PodBuf<f32>,
    tri_min_y: crate::cache::PodBuf<f32>,
    tri_max_y: crate::cache::PodBuf<f32>,
    tris: Vec<CollTri>,
}

/// Reusable zero-memset scratch buffers for `BspTree::query_capsule_contacts_with_scratch`.
/// Uses generation-stamped 128-slot direct-mapped tags mathematically equivalent to per-query
/// `[u16::MAX; 128]` / `[u32::MAX; 128]` tables without paying 1.28 KiB of stack init per call.
pub struct BspCapsuleScratch {
    brush_gen: u32,
    tri_gen: u32,
    seen_brushes: [u64; 128],
    seen_tris: [u64; 128],
}

impl Default for BspCapsuleScratch {
    fn default() -> Self {
        Self {
            brush_gen: 0,
            tri_gen: 0,
            seen_brushes: [0; 128],
            seen_tris: [0; 128],
        }
    }
}

impl CollTriGrid {
    const CELL_SIZE: f32 = 128.0;
    const MAX_DIM: usize = 256;

    fn build(tris: Vec<CollTri>) -> Self {
        if tris.is_empty() {
            return Self::default();
        }
        let mut min_x = f32::MAX;
        let mut min_y = f32::MAX;
        let mut max_x = f32::MIN;
        let mut max_y = f32::MIN;
        for t in &tris {
            for v in [t.v0, t.v1, t.v2] {
                min_x = min_x.min(v[0]);
                min_y = min_y.min(v[1]);
                max_x = max_x.max(v[0]);
                max_y = max_y.max(v[1]);
            }
        }
        let span_x = (max_x - min_x).max(Self::CELL_SIZE);
        let span_y = (max_y - min_y).max(Self::CELL_SIZE);
        let cell_size = Self::CELL_SIZE
            .max(span_x / Self::MAX_DIM as f32)
            .max(span_y / Self::MAX_DIM as f32);
        let inv_cell = 1.0 / cell_size;
        let nx = ((span_x * inv_cell).ceil() as usize).clamp(1, Self::MAX_DIM);
        let ny = ((span_y * inv_cell).ceil() as usize).clamp(1, Self::MAX_DIM);
        let num_cells = nx * ny;
        let mut counts = vec![0u32; num_cells];
        for t in &tris {
            let tmin_x = t.v0[0].min(t.v1[0]).min(t.v2[0]);
            let tmax_x = t.v0[0].max(t.v1[0]).max(t.v2[0]);
            let tmin_y = t.v0[1].min(t.v1[1]).min(t.v2[1]);
            let tmax_y = t.v0[1].max(t.v1[1]).max(t.v2[1]);
            let x0 = (((tmin_x - min_x) * inv_cell).floor() as isize).clamp(0, nx as isize - 1) as usize;
            let x1 = (((tmax_x - min_x) * inv_cell).floor() as isize).clamp(0, nx as isize - 1) as usize;
            let y0 = (((tmin_y - min_y) * inv_cell).floor() as isize).clamp(0, ny as isize - 1) as usize;
            let y1 = (((tmax_y - min_y) * inv_cell).floor() as isize).clamp(0, ny as isize - 1) as usize;
            for cy in y0..=y1 {
                let row = cy * nx;
                for cx in x0..=x1 {
                    counts[row + cx] += 1;
                }
            }
        }
        let mut cells = vec![(0u32, 0u32); num_cells];
        let mut cell_z = vec![[f32::INFINITY, f32::NEG_INFINITY]; num_cells];
        let mut total = 0u32;
        for (i, &c) in counts.iter().enumerate() {
            cells[i] = (total, c);
            total = total.saturating_add(c);
        }
        let total_us = total as usize;
        let mut tri_indices = vec![0u32; total_us];
        let mut tri_min_z = vec![0.0f32; total_us];
        let mut tri_max_z = vec![0.0f32; total_us];
        let mut tri_min_x = vec![0.0f32; total_us];
        let mut tri_max_x = vec![0.0f32; total_us];
        let mut tri_min_y = vec![0.0f32; total_us];
        let mut tri_max_y = vec![0.0f32; total_us];
        let mut cursors: Vec<u32> = cells.iter().map(|&(s, _)| s).collect();
        for (ti, t) in tris.iter().enumerate() {
            let tmin_x = t.v0[0].min(t.v1[0]).min(t.v2[0]);
            let tmax_x = t.v0[0].max(t.v1[0]).max(t.v2[0]);
            let tmin_y = t.v0[1].min(t.v1[1]).min(t.v2[1]);
            let tmax_y = t.v0[1].max(t.v1[1]).max(t.v2[1]);
            let tmin_z = t.v0[2].min(t.v1[2]).min(t.v2[2]);
            let tmax_z = t.v0[2].max(t.v1[2]).max(t.v2[2]);
            let x0 = (((tmin_x - min_x) * inv_cell).floor() as isize).clamp(0, nx as isize - 1) as usize;
            let x1 = (((tmax_x - min_x) * inv_cell).floor() as isize).clamp(0, nx as isize - 1) as usize;
            let y0 = (((tmin_y - min_y) * inv_cell).floor() as isize).clamp(0, ny as isize - 1) as usize;
            let y1 = (((tmax_y - min_y) * inv_cell).floor() as isize).clamp(0, ny as isize - 1) as usize;
            for cy in y0..=y1 {
                let row = cy * nx;
                for cx in x0..=x1 {
                    let ci = row + cx;
                    let dst = cursors[ci] as usize;
                    if dst < tri_indices.len() {
                        tri_indices[dst] = ti as u32;
                        tri_min_z[dst] = tmin_z;
                        tri_max_z[dst] = tmax_z;
                        tri_min_x[dst] = tmin_x;
                        tri_max_x[dst] = tmax_x;
                        tri_min_y[dst] = tmin_y;
                        tri_max_y[dst] = tmax_y;
                        let cz = &mut cell_z[ci];
                        if tmin_z < cz[0] {
                            cz[0] = tmin_z;
                        }
                        if tmax_z > cz[1] {
                            cz[1] = tmax_z;
                        }
                        cursors[ci] += 1;
                    }
                }
            }
        }
        Self {
            min_x,
            min_y,
            inv_cell,
            nx,
            ny,
            cells,
            cell_z,
            tri_indices: tri_indices.into(),
            tri_min_z: tri_min_z.into(),
            tri_max_z: tri_max_z.into(),
            tri_min_x: tri_min_x.into(),
            tri_max_x: tri_max_x.into(),
            tri_min_y: tri_min_y.into(),
            tri_max_y: tri_max_y.into(),
            tris,
        }
    }
}

/// Compute strictly conservative axis-aligned bounding boxes `[min_x, min_y, min_z, max_x, max_y, max_z]`
/// for every BSP brush from its exact axial planes (padded outward by `1e-3` HU for IEEE-754 safety).
fn compute_brush_aabbs(
    brushes: &[(u32, u16)],
    brush_sides: &[u32],
    brush_planes: &[[f32; 4]],
) -> Vec<[f32; 6]> {
    let mut out = Vec::with_capacity(brushes.len());
    for &(first_side, packed_sides) in brushes {
        let num_sides = (packed_sides & BRUSH_NSIDES_MASK) as usize;
        if num_sides == 0 {
            out.push([f32::INFINITY, f32::INFINITY, f32::INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY]);
            continue;
        }
        let s_start = first_side as usize;
        let s_end = (s_start + num_sides).min(brush_sides.len());
        let mut mn = [f32::NEG_INFINITY; 3];
        let mut mx = [f32::INFINITY; 3];
        for &packed_side in &brush_sides[s_start..s_end] {
            let p_idx = (packed_side & BRUSHSIDE_PLANE_MASK) as usize;
            let Some(&pl) = brush_planes.get(p_idx) else {
                continue;
            };
            if pl[1] == 0.0 && pl[2] == 0.0 {
                if pl[0] == 1.0 {
                    mx[0] = mx[0].min(pl[3]);
                } else if pl[0] == -1.0 {
                    mn[0] = mn[0].max(-pl[3]);
                }
            } else if pl[0] == 0.0 && pl[2] == 0.0 {
                if pl[1] == 1.0 {
                    mx[1] = mx[1].min(pl[3]);
                } else if pl[1] == -1.0 {
                    mn[1] = mn[1].max(-pl[3]);
                }
            } else if pl[0] == 0.0 && pl[1] == 0.0 {
                if pl[2] == 1.0 {
                    mx[2] = mx[2].min(pl[3]);
                } else if pl[2] == -1.0 {
                    mn[2] = mn[2].max(-pl[3]);
                }
            }
        }
        out.push([
            mn[0] - 1e-3,
            mn[1] - 1e-3,
            mn[2] - 1e-3,
            mx[0] + 1e-3,
            mx[1] + 1e-3,
            mx[2] + 1e-3,
        ]);
    }
    out
}

/// Compact BSP tree for O(depth ~15) point-to-leaf, PVS-stage, VRAD ambient cube, worldlights,
/// sky-visibility brush raytracing, & cubemap lookups.
/// Static BSP `point_spotlight` volumetric light cone (clipped once against BSP geometry at load).
#[derive(Debug, Clone, Copy)]
pub struct MapSpotlight {
    pub origin: [f32; 3],
    pub end: [f32; 3],
    pub dir: [f32; 3],
    pub width: f32,
    pub color: [f32; 3],
    pub alpha: f32,
}

/// Static BSP `env_sprite` (worldglow/additive) or `env_lightglow` lamp halo.
#[derive(Debug, Clone, Copy)]
pub struct MapLightGlow {
    pub origin: [f32; 3],
    pub radius: f32,
    pub color: [f32; 3],
    pub max_dist: f32,
    pub outer_max_dist: f32,
}

/// Pack nearest cubemap slot (bits 0..7), octahedral unit direction (bits 8..23), and linear key
/// light radiance `[0..4.0]` (bits 24..31) into one `u32` for `ModelPush::cubemap_id`.
#[inline]
pub fn pack_cubemap_and_key_light(cubemap_id: u32, key_dir: [f32; 3], key_luma: f32) -> u32 {
    let cm = cubemap_id & 0xFF;
    let kl_q = ((key_luma.clamp(0.0, 4.0) * (255.0 / 4.0)).round() as u32) & 0xFF;
    if kl_q == 0 {
        return cm;
    }
    let l1 = key_dir[0].abs() + key_dir[1].abs() + key_dir[2].abs();
    let (mut ex, mut ey) = if l1 > 1e-6 {
        (key_dir[0] / l1, key_dir[1] / l1)
    } else {
        (0.0, 0.0)
    };
    if key_dir[2] < 0.0 {
        let ox = (1.0 - ey.abs()) * if ex >= 0.0 { 1.0 } else { -1.0 };
        let oy = (1.0 - ex.abs()) * if ey >= 0.0 { 1.0 } else { -1.0 };
        ex = ox;
        ey = oy;
    }
    let qx = (((ex * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u32) & 0xFF;
    let qy = (((ey * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u32) & 0xFF;
    cm | (qx << 8) | (qy << 16) | (kl_q << 24)
}

#[derive(Debug, Clone, Default)]
pub struct BspTree {
    nodes: Vec<BspNode>,
    leaf_stage: Vec<i16>, // >=0 = playable stage idx, -2 = 3D skybox, -3 = off-map utility room, -1 = solid/void
    leaf_cluster: Vec<i16>,
    num_clusters: usize,
    vis_raw: crate::cache::PodBuf<u8>,
    leaf_flags: Vec<u8>,  // dleaf_t::flags (`LEAF_FLAGS_SKY`, `LEAF_FLAGS_SKY2D`, ...)
    leaf_bounds: Vec<([f32; 3], [f32; 3])>, // (mins, maxs) per leaf for exact Mod_LeafAmbientColorAtPos
    stage_bounds: Vec<([f32; 3], [f32; 3])>, // (mins, maxs) per playable stage for nearest-stage fallback & chunk grid
    sky3d_bounds: Option<([f32; 3], [f32; 3])>, // (mins, maxs) of 3D skybox leaves
    leaf_ambient_idx: Vec<(u16, u16)>,
    leaf_ambient_samples: crate::cache::PodBuf<LeafAmbientSample>,
    // Compact MASK_OPAQUE brush collision for exact Source Engine `TraceRay(..., MASK_OPAQUE)` sky checks
    brush_planes: crate::cache::PodBuf<[f32; 4]>,
    brush_sides: crate::cache::PodBuf<u32>, // low 31 bits = plane_idx, bit 31 = SURF_SKY | SURF_SKY2D
    brushes: Vec<(u32, u16)>, // (first_side, num_sides); num_sides == 0 => non-opaque (skip)
    /// Conservative `[min_x, min_y, min_z, max_x, max_y, max_z]` per brush for O(1) AABB reject.
    brush_aabbs: crate::cache::PodBuf<[f32; 6]>,
    leaf_brushes: crate::cache::PodBuf<u16>,
    /// Per-leaf `(first_lb, num_opaque, num_total)` slices into compacted `leaf_brushes`
    /// (opaque `MASK_OPAQUE` brushes packed first, followed by ragdoll-only window/grate brushes).
    leaf_brush_ranges: Vec<(u32, u16, u16)>,
    pub lm_scale: f32,
    pub cubemap_probes: Vec<CubemapProbe>,
    pub world_lights: crate::cache::PodBuf<WorldLight>,
    /// `(prop_origin, light_origin)` pairs resolved from BSP `LightingOrigin` keyvalues
    /// (`info_lighting` / `info_target`), so doorway & embedded `prop_dynamic`s sample lighting
    /// from the map author's intended room instead of solid walls or outdoor thresholds.
    pub prop_lighting_origins: Vec<([f32; 3], [f32; 3])>,
    /// Map-owned dynamic brush submodels (`func_door*`, `func_movelinear`, `func_rotating`) seeded from `LUMP_ENTITIES`.
    pub seed_submodels: Vec<BspSeedSubmodel>,
    /// Map-owned dynamic `.mdl` entities (`prop_dynamic*`, pickups, control point holograms) seeded from `LUMP_ENTITIES`.
    pub seed_props: Vec<BspSeedProp>,
    /// Static active `point_spotlight` volumetric light cones parsed from `LUMP_ENTITIES`.
    pub map_spotlights: Vec<MapSpotlight>,
    /// Static active `env_sprite` / `env_lightglow` lamp halos parsed from `LUMP_ENTITIES`.
    pub map_light_glows: Vec<MapLightGlow>,
    wl_grid: WorldLightGrid,
    /// Spatial hash grid of playable displacement & solid static-prop `.phy` collision triangles.
    coll_tris: CollTriGrid,
}

impl BspTree {
    /// Collect deduplicated `(model_path_lower, skin)` pairs required to render all BSP-seeded
    /// dynamic props (including skins 0/1/2 for control point holograms so live team flips work).
    pub fn collect_seed_model_requests(&self) -> Vec<(String, i32)> {
        let mut seen: FxHashMap<(String, i32), ()> = FxHashMap::default();
        let mut out = Vec::with_capacity(self.seed_props.len());
        let mut push_req = |model: &str, skin: i32| {
            if model.is_empty() || !model.ends_with(".mdl") {
                return;
            }
            let key = (model.to_string(), skin);
            if seen.insert(key.clone(), ()).is_none() {
                out.push(key);
            }
        };
        for sp in &self.seed_props {
            if let Some(ref cp_models) = sp.cp_models {
                for m in cp_models {
                    for sk in 0..=2 {
                        push_req(m, sk);
                    }
                }
            } else {
                push_req(&sp.model, sp.skin as i32);
            }
        }
        out
    }

    /// Look up the `team_control_point` `point_index` (`0..8`) nearest to `origin` (within 24 HU),
    /// enabling out-of-PVS control point holograms to stay synced to `CTFObjectiveResource`.
    #[inline]
    pub fn cp_index_at(&self, origin: [f32; 3]) -> Option<u8> {
        let mut best: Option<(f32, u8)> = None;
        for sp in &self.seed_props {
            if let BspSeedKind::ControlPoint { cp_index, .. } = sp.kind {
                let dx = origin[0] - sp.origin[0];
                let dy = origin[1] - sp.origin[1];
                let dz = origin[2] - sp.origin[2];
                let d2 = dx * dx + dy * dy + dz * dz;
                if d2 <= 24.0 * 24.0 && best.map_or(true, |(bd, _)| d2 < bd) {
                    best = Some((d2, cp_index));
                }
            }
        }
        best.map(|(_, idx)| idx)
    }

    /// Resolve a BSP `LightingOrigin` override for a dynamic prop at `origin` (within 2 HU).
    #[inline]
    pub fn resolve_prop_lighting_origin(&self, origin: [f32; 3]) -> Option<[f32; 3]> {
        for &(prop_pos, light_pos) in &self.prop_lighting_origins {
            let dx = origin[0] - prop_pos[0];
            let dy = origin[1] - prop_pos[1];
            let dz = origin[2] - prop_pos[2];
            if dx * dx + dy * dy + dz * dz <= 4.0 {
                return Some(light_pos);
            }
        }
        None
    }
    #[inline]
    pub fn point_leaf(&self, pos: [f32; 3]) -> Option<usize> {
        let nodes = self.nodes.as_slice();
        if nodes.is_empty() {
            return None;
        }
        let mut idx: i32 = 0;
        let mut guard = 0usize;
        while idx >= 0 {
            let n = nodes.get(idx as usize)?;
            let d = n.dist_point(pos);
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

    /// Return the BSP PVS cluster index containing `pos`, or `-1` if solid/void/no vis data.
    #[inline]
    pub fn cluster_for_pos(&self, pos: [f32; 3]) -> i32 {
        if self.num_clusters == 0 || self.vis_raw.is_empty() {
            return -1;
        }
        let Some(leaf) = self.point_leaf(pos) else {
            return -1;
        };
        let cl = self.leaf_cluster.get(leaf).copied().unwrap_or(-1) as i32;
        if cl >= 0 && (cl as usize) < self.num_clusters {
            cl
        } else {
            -1
        }
    }

    /// Resolve a non-solid BSP PVS cluster at `pos`, probing small cardinal offsets (`±16`/`±32` HU)
    /// when an entity's origin sits flush inside a wall/floor brush (e.g. wall-mounted signs).
    pub fn cluster_near_pos(&self, pos: [f32; 3]) -> i16 {
        let c = self.cluster_for_pos(pos);
        if c >= 0 && c <= i16::MAX as i32 {
            return c as i16;
        }
        const OFFSETS: [[f32; 3]; 12] = [
            [0.0, 0.0, 16.0],
            [0.0, 0.0, -16.0],
            [16.0, 0.0, 0.0],
            [-16.0, 0.0, 0.0],
            [0.0, 16.0, 0.0],
            [0.0, -16.0, 0.0],
            [0.0, 0.0, 32.0],
            [0.0, 0.0, -32.0],
            [32.0, 0.0, 0.0],
            [-32.0, 0.0, 0.0],
            [0.0, 32.0, 0.0],
            [0.0, -32.0, 0.0],
        ];
        for o in OFFSETS {
            let c = self.cluster_for_pos([pos[0] + o[0], pos[1] + o[1], pos[2] + o[2]]);
            if c >= 0 && c <= i16::MAX as i32 {
                return c as i16;
            }
        }
        -1
    }

    /// Test whether a precomputed `cluster` is marked visible in a decompressed PVS bitset.
    #[inline]
    pub fn is_cluster_in_pvs(pvs_bits: &[u64], cluster: i16) -> bool {
        if cluster < 0 {
            return false;
        }
        let c = cluster as usize;
        let w = c >> 6;
        w < pvs_bits.len() && (pvs_bits[w] & (1u64 << (c & 63))) != 0
    }

    /// Decompress the RLE-encoded `LUMP_VISIBILITY` PVS bitset for `cluster` into `out_bits`.
    /// Returns `true` if `out_bits` is valid; `false` if vis data is unavailable.
    pub fn decompress_pvs_into(&self, cluster: usize, out_bits: &mut Vec<u64>) -> bool {
        if self.num_clusters == 0
            || cluster >= self.num_clusters
            || self.vis_raw.len() < 4 + self.num_clusters * 8
        {
            return false;
        }
        let ofs = i32_le(&self.vis_raw, 4 + cluster * 8);
        if ofs < 0 || (ofs as usize) >= self.vis_raw.len() {
            return false;
        }
        let words = (self.num_clusters + 63) / 64;
        out_bits.clear();
        out_bits.resize(words, 0u64);
        let mut i = ofs as usize;
        let mut c = 0usize;
        while c < self.num_clusters && i < self.vis_raw.len() {
            let b = self.vis_raw[i];
            i += 1;
            if b == 0 {
                if i >= self.vis_raw.len() {
                    break;
                }
                c += (self.vis_raw[i] as usize) * 8;
                i += 1;
            } else {
                let word = c >> 6;
                let shift = c & 63;
                if word < out_bits.len() {
                    out_bits[word] |= (b as u64) << shift;
                }
                c += 8;
            }
        }
        // Always include the camera's own cluster
        let cw = cluster >> 6;
        if cw < out_bits.len() {
            out_bits[cw] |= 1u64 << (cluster & 63);
        }
        true
    }

    /// Collect all non-negative BSP PVS clusters intersecting `[mins, maxs]` (conservative BoxOnPlaneSide).
    pub fn clusters_for_aabb(&self, mins: [f32; 3], maxs: [f32; 3], out: &mut Vec<u16>) {
        out.clear();
        if self.nodes.is_empty() || self.num_clusters == 0 || self.vis_raw.is_empty() {
            return;
        }
        let words = (self.num_clusters + 63) / 64;
        let mut seen = vec![0u64; words];
        self.clusters_for_aabb_node(0, mins, maxs, &mut seen, out);
        // If chunk spans >50% of all clusters, leave empty ("always PVS-visible") to skip per-frame test
        if out.len() * 2 >= self.num_clusters {
            out.clear();
        }
    }

    fn clusters_for_aabb_node(
        &self,
        node_idx: i32,
        mins: [f32; 3],
        maxs: [f32; 3],
        seen: &mut [u64],
        out: &mut Vec<u16>,
    ) {
        if node_idx < 0 {
            let leaf = (-1 - node_idx) as usize;
            if let Some(&cl) = self.leaf_cluster.get(leaf) {
                if cl >= 0 && (cl as usize) < self.num_clusters {
                    let c = cl as usize;
                    let w = c >> 6;
                    let m = 1u64 << (c & 63);
                    if w < seen.len() && (seen[w] & m) == 0 {
                        seen[w] |= m;
                        out.push(cl as u16);
                    }
                }
            }
            return;
        }
        let Some(n) = self.nodes.get(node_idx as usize) else {
            return;
        };
        let mut d_min = -n.plane_dist;
        let mut d_max = -n.plane_dist;
        for k in 0..3 {
            let a = n.plane_normal[k] * mins[k];
            let b = n.plane_normal[k] * maxs[k];
            if a < b {
                d_min += a;
                d_max += b;
            } else {
                d_min += b;
                d_max += a;
            }
        }
        if d_max >= 0.0 {
            self.clusters_for_aabb_node(n.children[0], mins, maxs, seen, out);
        }
        if d_min <= 0.0 {
            self.clusters_for_aabb_node(n.children[1], mins, maxs, seen, out);
        }
    }

    /// Compute XY bounds of all playable leaves belonging to stage `stage_idx`.
    fn stage_xy_bounds(&self, stage_idx: usize) -> Option<([f32; 2], [f32; 2])> {
        if let Some(&(mn, mx)) = self.stage_bounds.get(stage_idx) {
            if mn[0] <= mx[0] && mn[1] <= mx[1] {
                return Some(([mn[0], mn[1]], [mx[0], mx[1]]));
            }
        }
        let target = stage_idx as i16;
        let mut mn = [f32::MAX; 2];
        let mut mx = [f32::MIN; 2];
        let mut any = false;
        for (li, &st) in self.leaf_stage.iter().enumerate() {
            if st != target {
                continue;
            }
            if let Some(&(lmin, lmax)) = self.leaf_bounds.get(li) {
                mn[0] = mn[0].min(lmin[0]);
                mn[1] = mn[1].min(lmin[1]);
                mx[0] = mx[0].max(lmax[0]);
                mx[1] = mx[1].max(lmax[1]);
                any = true;
            }
        }
        if any { Some((mn, mx)) } else { None }
    }

    /// Determine the PVS stage of a world-space AABB by voting across all intersecting BSP leaves
    /// (matching Source Engine's `BoxOnPlaneSide` leaf linkage for displacements & brush entities).
    /// Prefers playable stages (`>= 0`) over `STAGE_SKY3D`, then `STAGE_OFFMAP`, else `STAGE_INVALID`.
    fn stage_for_aabb(&self, mins: [f32; 3], maxs: [f32; 3], num_stages: usize) -> i16 {
        if self.nodes.is_empty() || num_stages == 0 {
            return STAGE_INVALID;
        }
        const MAX_INLINE_STAGES: usize = 32;
        let n = num_stages.min(MAX_INLINE_STAGES);
        let mut votes = [0u32; MAX_INLINE_STAGES];
        let mut sky3d_votes = 0u32;
        let mut offmap_votes = 0u32;
        self.stage_for_aabb_node(
            0,
            mins,
            maxs,
            &mut votes[..n],
            &mut sky3d_votes,
            &mut offmap_votes,
        );
        let mut best_st = STAGE_INVALID;
        let mut best_cnt = 0u32;
        for (si, &cnt) in votes[..n].iter().enumerate() {
            if cnt > best_cnt {
                best_cnt = cnt;
                best_st = si as i16;
            }
        }
        if best_st != STAGE_INVALID {
            best_st
        } else if sky3d_votes > 0 {
            STAGE_SKY3D
        } else if offmap_votes > 0 {
            STAGE_OFFMAP
        } else {
            STAGE_INVALID
        }
    }

    fn stage_for_aabb_node(
        &self,
        node_idx: i32,
        mins: [f32; 3],
        maxs: [f32; 3],
        votes: &mut [u32],
        sky3d_votes: &mut u32,
        offmap_votes: &mut u32,
    ) {
        if node_idx < 0 {
            let leaf = (-1 - node_idx) as usize;
            if let Some(&st) = self.leaf_stage.get(leaf) {
                if st >= 0 && (st as usize) < votes.len() {
                    votes[st as usize] += 1;
                } else if st == STAGE_SKY3D {
                    *sky3d_votes += 1;
                } else if st == STAGE_OFFMAP {
                    *offmap_votes += 1;
                }
            }
            return;
        }
        let Some(n) = self.nodes.get(node_idx as usize) else {
            return;
        };
        let mut d_min = -n.plane_dist;
        let mut d_max = -n.plane_dist;
        for k in 0..3 {
            let a = n.plane_normal[k] * mins[k];
            let b = n.plane_normal[k] * maxs[k];
            if a < b {
                d_min += a;
                d_max += b;
            } else {
                d_min += b;
                d_max += a;
            }
        }
        if d_max >= 0.0 {
            self.stage_for_aabb_node(n.children[0], mins, maxs, votes, sky3d_votes, offmap_votes);
        }
        if d_min <= 0.0 {
            self.stage_for_aabb_node(n.children[1], mins, maxs, votes, sky3d_votes, offmap_votes);
        }
    }

    /// Fallback stage assignment for geometry embedded strictly inside solid BSP leaves:
    /// picks the stage (or 3D skybox) whose 3D leaf AABB is closest to `pos`.
    pub fn nearest_stage_for_pos(&self, pos: [f32; 3]) -> i16 {
        let mut best_st: i16 = 0;
        let mut best_d2 = f32::MAX;
        for (si, &(mn, mx)) in self.stage_bounds.iter().enumerate() {
            if mn[0] > mx[0] {
                continue;
            }
            let d2 = point_aabb_dist_sq(pos, mn, mx);
            if d2 < best_d2 {
                best_d2 = d2;
                best_st = si as i16;
            }
        }
        if let Some((smn, smx)) = self.sky3d_bounds {
            if smn[0] <= smx[0] {
                let d2 = point_aabb_dist_sq(pos, smn, smx);
                if d2 < best_d2 {
                    return STAGE_SKY3D;
                }
            }
        }
        best_st
    }

    /// Exact iterative BSP brush line-of-sight test between `a` and `b`
    /// (matching Source Engine `MASK_SOLID_BRUSHONLY` used by `CDamageAccountPanel`).
    /// Returns `true` if no solid BSP leaf blocks the segment from `a` to `b`.
    #[inline]
    pub fn trace_brush_los(&self, a: [f32; 3], b: [f32; 3]) -> bool {
        let nodes = self.nodes.as_slice();
        if nodes.is_empty() {
            return true;
        }
        // Inset 1% from both endpoints so entities grazing a wall surface don't false-occlude.
        let p0 = [
            a[0] + (b[0] - a[0]) * 0.01,
            a[1] + (b[1] - a[1]) * 0.01,
            a[2] + (b[2] - a[2]) * 0.01,
        ];
        let p1 = [
            b[0] + (a[0] - b[0]) * 0.01,
            b[1] + (a[1] - b[1]) * 0.01,
            b[2] + (a[2] - b[2]) * 0.01,
        ];
        let delta = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
        let leaf_stage = self.leaf_stage.as_slice();
        let mut stack: [std::mem::MaybeUninit<(i32, f32, f32)>; 128] =
            [const { std::mem::MaybeUninit::uninit() }; 128];
        let mut sp = 0usize;
        let mut idx = 0i32;
        let mut t0 = 0.0f32;
        let mut t1 = 1.0f32;
        loop {
            while idx >= 0 {
                let Some(n) = nodes.get(idx as usize) else {
                    break;
                };
                let (da, dd) = n.dist_ray(p0, delta);
                let d0 = da + dd * t0;
                let d1 = da + dd * t1;
                if d0 >= 0.0 && d1 >= 0.0 {
                    idx = n.children[0];
                    continue;
                }
                if d0 < 0.0 && d1 < 0.0 {
                    idx = n.children[1];
                    continue;
                }
                let denom = d0 - d1;
                let frac = if denom.abs() > 1e-6 {
                    (d0 / denom).clamp(0.0, 1.0)
                } else {
                    0.5
                };
                let t_mid = t0 + (t1 - t0) * frac;
                let side = if d0 < 0.0 { 1usize } else { 0usize };
                if sp < stack.len() {
                    stack[sp].write((n.children[1 - side], t_mid, t1));
                    sp += 1;
                }
                idx = n.children[side];
                t1 = t_mid;
            }
            if idx < 0 {
                let leaf = (-1 - idx) as usize;
                if leaf_stage.get(leaf).copied().unwrap_or(0) == STAGE_INVALID {
                    return false;
                }
            }
            if sp == 0 {
                return true;
            }
            sp -= 1;
            // SAFETY: `stack[sp]` was written before `sp` was incremented.
            let item = unsafe { stack[sp].assume_init() };
            idx = item.0;
            t0 = item.1;
            t1 = item.2;
        }
    }

    /// Exact iterative BSP brush segment raycast returning `Some((fraction, hit_normal))`
    /// for the first solid BSP leaf struck along `a -> b`.
    /// If `a` starts inside solid space, returns `Some((0.0, [0.0, 0.0, 0.0]))`.
    /// Used by Jungle Inferno `CTFFlameManager::OnPointHitWall` so flames slide and curl
    /// smoothly along walls, floors, and doorways, and by particle collision constraints.
    #[inline]
    pub fn trace_brush_ray(&self, a: [f32; 3], b: [f32; 3]) -> Option<(f32, [f32; 3])> {
        let nodes = self.nodes.as_slice();
        if nodes.is_empty() {
            return None;
        }
        let delta = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let leaf_stage = self.leaf_stage.as_slice();
        let mut stack: [std::mem::MaybeUninit<(i32, f32, f32, [f32; 3])>; 128] =
            [const { std::mem::MaybeUninit::uninit() }; 128];
        let mut sp = 0usize;
        let mut idx = 0i32;
        let mut t0 = 0.0f32;
        let mut t1 = 1.0f32;
        let mut enter_normal = [0.0f32; 3];
        loop {
            while idx >= 0 {
                let Some(n) = nodes.get(idx as usize) else {
                    break;
                };
                let (da, dd) = n.dist_ray(a, delta);
                let d0 = da + dd * t0;
                let d1 = da + dd * t1;
                if d0 >= 0.0 && d1 >= 0.0 {
                    idx = n.children[0];
                    continue;
                }
                if d0 < 0.0 && d1 < 0.0 {
                    idx = n.children[1];
                    continue;
                }
                let denom = d0 - d1;
                let frac = if denom.abs() > 1e-6 {
                    (d0 / denom).clamp(0.0, 1.0)
                } else {
                    0.5
                };
                let t_mid = t0 + (t1 - t0) * frac;
                let side = if d0 < 0.0 { 1usize } else { 0usize };
                let cross_normal = if side == 0 {
                    n.plane_normal
                } else {
                    [-n.plane_normal[0], -n.plane_normal[1], -n.plane_normal[2]]
                };
                if sp < stack.len() {
                    stack[sp].write((n.children[1 - side], t_mid, t1, cross_normal));
                    sp += 1;
                }
                idx = n.children[side];
                t1 = t_mid;
            }
            if idx < 0 {
                let leaf = (-1 - idx) as usize;
                if leaf_stage.get(leaf).copied().unwrap_or(0) == STAGE_INVALID {
                    return Some((t0, enter_normal));
                }
            }
            if sp == 0 {
                return None;
            }
            sp -= 1;
            // SAFETY: `stack[sp]` was written before `sp` was incremented.
            let item = unsafe { stack[sp].assume_init() };
            idx = item.0;
            t0 = item.1;
            t1 = item.2;
            enter_normal = item.3;
        }
    }

    /// Fast 5-step BSP leaf solid-space visibility check between `a` and `b` so indoor/wall-occluded
    /// point/spot lamps do not bleed through solid architecture onto players or static props.
    /// Tests the midpoint first so wall-occluded lights reject in 1–2 tree walks.
    #[inline]
    pub fn has_los(&self, a: [f32; 3], b: [f32; 3]) -> bool {
        if self.nodes.is_empty() {
            return true;
        }
        let dx = b[0] - a[0];
        let dy = b[1] - a[1];
        let dz = b[2] - a[2];
        for t in [0.52f32, 0.34, 0.70, 0.16, 0.88] {
            let p = [a[0] + dx * t, a[1] + dy * t, a[2] + dz * t];
            if self.raw_stage_for_pos(p) == STAGE_INVALID {
                return false;
            }
        }
        true
    }

    /// Build the 2D XY spatial acceleration grid over `self.world_lights`.
    pub fn rebuild_world_light_grid(&mut self) {
        self.wl_grid = WorldLightGrid::build(&self.world_lights);
    }

    #[inline]
    fn accum_world_light_key(
        &self,
        wl: &WorldLight,
        pos: [f32; 3],
        lm_scale: f32,
        top: &mut [f32; 3],
        bot: &mut [f32; 3],
        best_luma: &mut f32,
        best_dir: &mut [f32; 3],
        best_rad: &mut [f32; 3],
    ) {
        let dx = wl.origin[0] - pos[0];
        let dy = wl.origin[1] - pos[1];
        let dz = wl.origin[2] - pos[2];
        let d2 = dx * dx + dy * dy + dz * dz;
        let max_r = if wl.radius > 1.0 { wl.radius } else { 1400.0 };
        if d2 > max_r * max_r || d2 < 1e-4 {
            return;
        }
        let max_c = wl.intensity[0].max(wl.intensity[1]).max(wl.intensity[2]);
        let (falloff, inv_d_opt) = match wl.ltype {
            1 => {
                // emit_point: defer sqrt/inv_d until after peak & LOS pass when lin_attn == 0
                if wl.lin_attn == 0.0 {
                    let denom = (wl.const_attn + wl.quad_attn * d2).max(1.0);
                    (1.0 / denom, None)
                } else {
                    let dist = d2.sqrt();
                    let denom = (wl.const_attn + wl.lin_attn * dist + wl.quad_attn * d2).max(1.0);
                    (1.0 / denom, Some(1.0 / dist))
                }
            }
            0 => {
                // emit_surface: cheap backface reject before sqrt
                let raw_dot = -(dx * wl.normal[0] + dy * wl.normal[1] + dz * wl.normal[2]);
                if raw_dot <= 0.0 {
                    return;
                }
                let inv_d = 1.0 / d2.sqrt();
                let dot2 = raw_dot * inv_d;
                if dot2 <= 0.01 {
                    return;
                }
                (dot2 / d2.max(1.0), Some(inv_d))
            }
            2 => {
                // emit_spotlight: reject back hemisphere before sqrt when stopdot2 >= 0
                let raw_dot = -(dx * wl.normal[0] + dy * wl.normal[1] + dz * wl.normal[2]);
                if wl.stopdot2 >= 0.0 && raw_dot <= 0.0 {
                    return;
                }
                let dist = d2.sqrt();
                let inv_d = 1.0 / dist;
                let dot2 = raw_dot * inv_d;
                if dot2 <= wl.stopdot2 {
                    return;
                }
                let cone = if dot2 >= wl.stopdot {
                    1.0
                } else {
                    ((dot2 - wl.stopdot2) / (wl.stopdot - wl.stopdot2).max(1e-4))
                        .clamp(0.0, 1.0)
                        .powf(wl.exponent.max(1.0))
                };
                let denom = (wl.const_attn + wl.lin_attn * dist + wl.quad_attn * d2).max(1.0);
                (cone / denom, Some(inv_d))
            }
            _ => return,
        };
        let peak = max_c * falloff * lm_scale;
        if peak < 0.015 {
            return;
        }
        if !self.has_los(pos, wl.origin) {
            return;
        }
        let inv_d = inv_d_opt.unwrap_or_else(|| 1.0 / d2.sqrt());
        let dir = [dx * inv_d, dy * inv_d, dz * inv_d];
        let sc = falloff * lm_scale;
        let rad = [
            (wl.intensity[0] * sc).min(2.5),
            (wl.intensity[1] * sc).min(2.5),
            (wl.intensity[2] * sc).min(2.5),
        ];
        let luma = rad[0] * 0.299 + rad[1] * 0.587 + rad[2] * 0.114;
        if luma > *best_luma {
            // Demote previous best into soft directional fill before promoting the new key lamp
            if *best_luma > 0.0 {
                let pt = best_dir[2].clamp(0.04, 1.0) * 0.45;
                let pb = (-best_dir[2]).clamp(0.02, 0.85) * 0.45;
                for k in 0..3 {
                    top[k] += best_rad[k] * pt;
                    bot[k] += best_rad[k] * pb;
                }
            }
            *best_luma = luma;
            *best_dir = dir;
            *best_rad = rad;
        } else {
            // Secondary visible lamps contribute gentle directional fill (preserving underside shadow!)
            let w_top = dir[2].clamp(0.04, 1.0) * 0.45;
            let w_bot = (-dir[2]).clamp(0.02, 0.85) * 0.45;
            for k in 0..3 {
                top[k] += rad[k] * w_top;
                bot[k] += rad[k] * w_bot;
            }
        }
    }

    /// Evaluate nearby visible `LUMP_WORLDLIGHTS_HDR` lamps into `(fill_top, fill_bot, key_dir, key_luma)`.
    /// The strongest visible lamp is kept directional (`key_dir`, `key_luma`) for exact TF2 `$lightwarptexture`
    /// and `$phong` shading, while secondary lamps provide directional hemisphere fill.
    pub fn eval_world_lights_with_key(
        &self,
        pos: [f32; 3],
        lm_scale: f32,
    ) -> ([f32; 3], [f32; 3], [f32; 3], f32) {
        if self.world_lights.is_empty() {
            return ([0.0; 3], [0.0; 3], [0.0, 0.0, 1.0], 0.0);
        }
        let mut top = [0.0f32; 3];
        let mut bot = [0.0f32; 3];
        let mut best_luma = 0.0f32;
        let mut best_dir = [0.0f32, 0.0, 1.0];
        let mut best_rad = [0.0f32; 3];
        if let Some(cell) = self.wl_grid.cell_slice(pos) {
            for &li in cell {
                self.accum_world_light_key(
                    &self.world_lights[li as usize],
                    pos,
                    lm_scale,
                    &mut top,
                    &mut bot,
                    &mut best_luma,
                    &mut best_dir,
                    &mut best_rad,
                );
            }
        } else {
            for wl in &self.world_lights {
                self.accum_world_light_key(
                    wl,
                    pos,
                    lm_scale,
                    &mut top,
                    &mut bot,
                    &mut best_luma,
                    &mut best_dir,
                    &mut best_rad,
                );
            }
        }
        (
            [top[0].min(2.5), top[1].min(2.5), top[2].min(2.5)],
            [bot[0].min(2.0), bot[1].min(2.0), bot[2].min(2.0)],
            best_dir,
            best_luma.min(3.5),
        )
    }

    /// Evaluate nearby visible `LUMP_WORLDLIGHTS_HDR` point/spot/surface lamps into upper/lower
    /// hemisphere radiance (matching Source Engine `engine/l_studio.cpp` `Engine_WorldLightDistanceFalloff`).
    pub fn eval_world_lights_hemi(&self, pos: [f32; 3], lm_scale: f32) -> ([f32; 3], [f32; 3]) {
        let (mut top, mut bot, key_dir, key_luma) = self.eval_world_lights_with_key(pos, lm_scale);
        if key_luma > 0.0 {
            let w_top = (key_dir[2] * 0.45 + 0.55).clamp(0.15, 0.95);
            let w_bot = (1.0 - w_top * 0.78).clamp(0.10, 0.80);
            for k in 0..3 {
                top[k] = (top[k] + key_luma * w_top).min(3.0);
                bot[k] = (bot[k] + key_luma * w_bot).min(2.5);
            }
        }
        (top, bot)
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

    fn eval_world_lights_from_slice_no_los(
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
            let sc = falloff * ndl * lm_scale;
            let max_c = wl.intensity[0].max(wl.intensity[1]).max(wl.intensity[2]);
            if max_c * sc < 0.012 {
                continue;
            }
            for k in 0..3 {
                acc[k] += (wl.intensity[k] * sc).min(3.0);
            }
        }
        [acc[0].min(4.5), acc[1].min(4.5), acc[2].min(4.5)]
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

    #[inline]
    fn effective_lm_scale(&self) -> f32 {
        if self.lm_scale > 0.0 {
            self.lm_scale
        } else {
            1.0
        }
    }

    /// Exact Valve `Mod_LeafAmbientColorAtPos` (`engine/modelloader.cpp:6083-6129`):
    /// handles solid-leaf neighbor forwarding (`count == 0 && first > 0`) and inverse-distance-squared
    /// weighting across ALL ambient samples stored in the leaf using their packed `(x, y, z)` positions.
    fn eval_leaf_ambient_at_leaf(&self, mut leaf_idx: usize, pos: [f32; 3]) -> Option<AmbientCube> {
        let &(mut count, mut first) = self.leaf_ambient_idx.get(leaf_idx)?;
        if count == 0 && first > 0 {
            // Solid leaf borrows ambient samples from a neighboring empty leaf
            leaf_idx = first as usize;
            let &(c2, f2) = self.leaf_ambient_idx.get(leaf_idx)?;
            count = c2;
            first = f2;
        }
        let n = count as usize;
        let start = first as usize;
        if n == 0 || start >= self.leaf_ambient_samples.len() {
            return None;
        }
        let end = (start + n).min(self.leaf_ambient_samples.len());
        let slice = &self.leaf_ambient_samples[start..end];
        if slice.len() == 1 {
            return Some(slice[0].decode_cube());
        }

        let bounds = self.leaf_bounds.get(leaf_idx).copied().map(|(mn, mx)| {
            (
                mn,
                [
                    (mx[0] - mn[0]) * (1.0 / 255.0),
                    (mx[1] - mn[1]) * (1.0 / 255.0),
                    (mx[2] - mn[2]) * (1.0 / 255.0),
                ],
            )
        });
        let mut accum = [[0.0f32; 3]; 6];
        let mut total_w = 0.0f32;
        for s in slice {
            let w = if let Some((mn, step)) = bounds {
                let dx = mn[0] + (s.pos_u8[0] as f32) * step[0] - pos[0];
                let dy = mn[1] + (s.pos_u8[1] as f32) * step[1] - pos[1];
                let dz = mn[2] + (s.pos_u8[2] as f32) * step[2] - pos[2];
                1.0 / (dx * dx + dy * dy + dz * dz + 1.0)
            } else {
                1.0
            };
            total_w += w;
            for face in 0..6 {
                let b = &s.raw_faces[face];
                let sc = exp_scale_u8(b[3]) * w;
                accum[face][0] += (b[0] as f32) * sc;
                accum[face][1] += (b[1] as f32) * sc;
                accum[face][2] += (b[2] as f32) * sc;
            }
        }
        if total_w <= 0.0 {
            return None;
        }
        let inv = 1.0 / total_w;
        for face in 0..6 {
            for k in 0..3 {
                accum[face][k] *= inv;
            }
        }
        Some(AmbientCube { faces: accum })
    }

    /// Exact iterative Valve `CM_TraceToLeaf` / `LightIntensityAndDirectionAtPoint` (`emit_skylight`)
    /// raycast against `MASK_OPAQUE` BSP brushes (including `func_detail` roofs/overhangs).
    /// Returns `true` iff the first opaque brush face hit along `sun_dir` has `SURF_SKY | SURF_SKY2D`.
    pub fn trace_hits_sky(&self, start: [f32; 3], sun_dir: [f32; 3]) -> bool {
        let nodes = self.nodes.as_slice();
        if nodes.is_empty() || self.brushes.is_empty() || self.brush_planes.is_empty() {
            return false;
        }
        let delta = [
            sun_dir[0] * 16384.0,
            sun_dir[1] * 16384.0,
            sun_dir[2] * 16384.0,
        ];
        let ray_a = start;
        let ray_b = [start[0] + delta[0], start[1] + delta[1], start[2] + delta[2]];
        let planes = self.brush_planes.as_slice();
        let sides = self.brush_sides.as_slice();
        let brushes = self.brushes.as_slice();
        let brush_aabbs = self.brush_aabbs.as_slice();
        let has_aabbs = brush_aabbs.len() == brushes.len();
        let leaf_brushes = self.leaf_brushes.as_slice();
        let leaf_brush_ranges = self.leaf_brush_ranges.as_slice();

        // Precompute conservative ray-AABB slab parameters once per ray (0.125 HU pad > 0.03125 bevel eps).
        const AABB_EPS: f32 = 0.125;
        let mut inv_d = [0.0f32; 3];
        let mut off_near = [0.0f32; 3];
        let mut off_far = [0.0f32; 3];
        let mut near_idx = [0usize; 3];
        let mut far_idx = [3usize; 3];
        let mut ax_mask = 0u8;
        for k in 0..3 {
            if delta[k].abs() > 1e-6 {
                ax_mask |= 1u8 << k;
                let inv = 1.0 / delta[k];
                inv_d[k] = inv;
                if inv > 0.0 {
                    near_idx[k] = k;
                    far_idx[k] = k + 3;
                    off_near[k] = -(ray_a[k] + AABB_EPS) * inv;
                    off_far[k] = -(ray_a[k] - AABB_EPS) * inv;
                } else {
                    near_idx[k] = k + 3;
                    far_idx[k] = k;
                    off_near[k] = -(ray_a[k] - AABB_EPS) * inv;
                    off_far[k] = -(ray_a[k] + AABB_EPS) * inv;
                }
            }
        }
        let (nx0, nx1, nx2) = (near_idx[0], near_idx[1], near_idx[2]);
        let (fx0, fx1, fx2) = (far_idx[0], far_idx[1], far_idx[2]);

        let mut best_t = 1.0f32;
        let mut best_sky = false;
        // Direct-mapped 128-entry per-ray brush dedup cache (avoids re-testing multi-leaf brushes).
        let mut seen_brushes = [u16::MAX; 128];
        let mut stack: [std::mem::MaybeUninit<(i32, f32, f32)>; 128] =
            [const { std::mem::MaybeUninit::uninit() }; 128];
        let mut sp = 0usize;
        let mut idx = 0i32;
        let mut t0 = 0.0f32;
        let mut t1 = 1.0f32;
        loop {
            if t0 < best_t {
                while idx >= 0 {
                    let Some(n) = nodes.get(idx as usize) else {
                        break;
                    };
                    let (da, dd) = n.dist_ray(ray_a, delta);
                    let d0 = da + dd * t0;
                    let d1 = da + dd * t1;
                    if d0 >= 0.0 && d1 >= 0.0 {
                        idx = n.children[0];
                        continue;
                    }
                    if d0 < 0.0 && d1 < 0.0 {
                        idx = n.children[1];
                        continue;
                    }
                    let denom = d0 - d1;
                    let frac = if denom.abs() > 1e-6 {
                        (d0 / denom).clamp(0.0, 1.0)
                    } else {
                        0.5
                    };
                    let t_mid = t0 + (t1 - t0) * frac;
                    let side = if d0 < 0.0 { 1usize } else { 0usize };
                    if t_mid < best_t && sp < stack.len() {
                        stack[sp].write((n.children[1 - side], t_mid, t1));
                        sp += 1;
                    }
                    idx = n.children[side];
                    t1 = t_mid;
                }
                if idx < 0 {
                    let leaf = (-1 - idx) as usize;
                    if let Some(&(first_lb, num_opaque, _)) = leaf_brush_ranges.get(leaf) {
                        if num_opaque > 0 {
                            let lb_start = first_lb as usize;
                            let lb_end = (lb_start + num_opaque as usize).min(leaf_brushes.len());
                            for &bi in &leaf_brushes[lb_start..lb_end] {
                                let slot = (bi as usize) & 127;
                                if seen_brushes[slot] == bi {
                                    continue;
                                }
                                seen_brushes[slot] = bi;
                                let bi_us = bi as usize;
                                if has_aabbs && bi_us < brush_aabbs.len() {
                                    // SAFETY: bounds checked immediately above.
                                    let ab = unsafe { *brush_aabbs.get_unchecked(bi_us) };
                                    if ax_mask == 7 {
                                        let tmin = (ab[nx0] * inv_d[0] + off_near[0])
                                            .max(ab[nx1] * inv_d[1] + off_near[1])
                                            .max(ab[nx2] * inv_d[2] + off_near[2])
                                            .max(0.0);
                                        let tmax = (ab[fx0] * inv_d[0] + off_far[0])
                                            .min(ab[fx1] * inv_d[1] + off_far[1])
                                            .min(ab[fx2] * inv_d[2] + off_far[2])
                                            .min(best_t);
                                        if tmin > tmax {
                                            continue;
                                        }
                                    } else {
                                        let mut tmin = 0.0f32;
                                        let mut tmax = best_t;
                                        let mut aabb_miss = false;
                                        for k in 0..3 {
                                            if (ax_mask & (1u8 << k)) != 0 {
                                                tmin = tmin
                                                    .max(ab[near_idx[k]] * inv_d[k] + off_near[k]);
                                                tmax = tmax
                                                    .min(ab[far_idx[k]] * inv_d[k] + off_far[k]);
                                            } else if ray_a[k] + AABB_EPS < ab[k]
                                                || ray_a[k] - AABB_EPS > ab[k + 3]
                                            {
                                                aabb_miss = true;
                                                break;
                                            }
                                        }
                                        if aabb_miss || tmin > tmax {
                                            continue;
                                        }
                                    }
                                }
                                let Some(&(first_side, packed_sides)) = brushes.get(bi_us) else {
                                    continue;
                                };
                                if (packed_sides & BRUSH_NON_OPAQUE_BIT) != 0 {
                                    continue;
                                }
                                let num_sides = packed_sides & BRUSH_NSIDES_MASK;
                                if num_sides == 0 {
                                    continue;
                                }
                                let s_start = first_side as usize;
                                let s_end = (s_start + num_sides as usize).min(sides.len());
                                let mut enter_f = -1.0f32;
                                let mut leave_f = 1.0f32;
                                let mut starts_out = false;
                                let mut hit_sky = false;
                                let mut missed = false;
                                for &packed_side in &sides[s_start..s_end] {
                                    let plane_idx = (packed_side & BRUSHSIDE_PLANE_MASK) as usize;
                                    let Some(&pl) = planes.get(plane_idx) else {
                                        continue;
                                    };
                                    let d1 = ray_a[0] * pl[0]
                                        + ray_a[1] * pl[1]
                                        + ray_a[2] * pl[2]
                                        - pl[3];
                                    let d2 = ray_b[0] * pl[0]
                                        + ray_b[1] * pl[1]
                                        + ray_b[2] * pl[2]
                                        - pl[3];
                                    if d1 > 0.0 {
                                        starts_out = true;
                                        if d2 >= 0.0 {
                                            missed = true;
                                            break;
                                        }
                                    } else if d2 <= 0.0 {
                                        continue;
                                    }
                                    let denom = d1 - d2;
                                    if d1 > d2 {
                                        let f = ((d1 - 0.03125) / denom).max(0.0);
                                        if f > enter_f {
                                            enter_f = f;
                                            hit_sky = (packed_side & BRUSHSIDE_SKY_BIT) != 0;
                                            if enter_f >= leave_f || enter_f >= best_t {
                                                missed = true;
                                                break;
                                            }
                                        }
                                    } else {
                                        let f = ((d1 + 0.03125) / denom).min(1.0);
                                        if f < leave_f {
                                            leave_f = f;
                                            if enter_f >= leave_f {
                                                missed = true;
                                                break;
                                            }
                                        }
                                    }
                                }
                                if !missed
                                    && starts_out
                                    && enter_f < leave_f
                                    && enter_f >= 0.0
                                    && enter_f < best_t
                                {
                                    best_t = enter_f;
                                    best_sky = hit_sky;
                                }
                            }
                        }
                    }
                }
            }
            if sp == 0 {
                break;
            }
            sp -= 1;
            // SAFETY: `stack[sp]` was written before `sp` was incremented.
            let item = unsafe { stack[sp].assume_init() };
            idx = item.0;
            t0 = item.1;
            t1 = item.2;
        }
        best_sky
    }

    /// Query static world contacts for a rigid-body capsule `(a, b, radius)` against:
    /// 1. Solid BSP brushes (`CONTENTS_SOLID | CONTENTS_MOVEABLE | CONTENTS_WINDOW | CONTENTS_GRATE`,
    ///    including `func_detail` stairs/ramps/ledges) via exact segment clipping + closest-point projection.
    /// 2. Playable terrain displacements and solid static-prop `.phy` collision meshes via `coll_tris`.
    pub fn query_capsule_contacts(
        &self,
        a: [f32; 3],
        b: [f32; 3],
        radius: f32,
        out: &mut Vec<WorldContact>,
    ) {
        let mut scratch = BspCapsuleScratch::default();
        self.query_capsule_contacts_with_scratch(a, b, radius, &mut scratch, out);
    }

    /// Zero-stack-memset, SIMD-accelerated exact world contact query for `(a, b, radius)`.
    /// Preserves 100% bit-identical brush/triangle visit order and dedup semantics.
    pub fn query_capsule_contacts_with_scratch(
        &self,
        a: [f32; 3],
        b: [f32; 3],
        radius: f32,
        scratch: &mut BspCapsuleScratch,
        out: &mut Vec<WorldContact>,
    ) {
        let bmin = [
            a[0].min(b[0]) - radius,
            a[1].min(b[1]) - radius,
            a[2].min(b[2]) - radius,
        ];
        let bmax = [
            a[0].max(b[0]) + radius,
            a[1].max(b[1]) + radius,
            a[2].max(b[2]) + radius,
        ];

        // 1. Solid BSP brushes overlapping capsule AABB
        if !self.nodes.is_empty() && !self.brushes.is_empty() && !self.brush_planes.is_empty() {
            let nodes = self.nodes.as_slice();
            let planes = self.brush_planes.as_slice();
            let sides = self.brush_sides.as_slice();
            let brushes = self.brushes.as_slice();
            let brush_aabbs = self.brush_aabbs.as_slice();
            let has_aabbs = brush_aabbs.len() == brushes.len();
            let leaf_brushes = self.leaf_brushes.as_slice();
            let leaf_brush_ranges = self.leaf_brush_ranges.as_slice();

            scratch.brush_gen = scratch.brush_gen.wrapping_add(1);
            if scratch.brush_gen == 0 {
                scratch.seen_brushes.fill(0);
                scratch.brush_gen = 1;
            }
            let bgen_hi = (scratch.brush_gen as u64) << 16;
            let seen_brushes = &mut scratch.seen_brushes;

            let mut stack: [std::mem::MaybeUninit<i32>; 128] =
                [const { std::mem::MaybeUninit::uninit() }; 128];
            let mut sp = 1usize;
            stack[0].write(0);

            while sp > 0 {
                sp -= 1;
                // SAFETY: `stack[sp]` was written before `sp` was incremented.
                let idx = unsafe { stack[sp].assume_init() };
                if idx < 0 {
                    let leaf = (-1 - idx) as usize;
                    if let Some(&(first_lb, _, num_lb)) = leaf_brush_ranges.get(leaf) {
                        let lb_start = first_lb as usize;
                        let lb_end = (lb_start + num_lb as usize).min(leaf_brushes.len());
                        for &bi in &leaf_brushes[lb_start..lb_end] {
                            let slot = (bi as usize) & 127;
                            let tag = bgen_hi | (bi as u64);
                            if seen_brushes[slot] == tag {
                                continue;
                            }
                            seen_brushes[slot] = tag;
                            let bi_us = bi as usize;
                            let Some(&(first_side, packed_sides)) = brushes.get(bi_us) else {
                                continue;
                            };
                            let num_sides = (packed_sides & BRUSH_NSIDES_MASK) as usize;
                            if num_sides == 0 {
                                continue;
                            }
                            if has_aabbs {
                                // SAFETY: `has_aabbs` guarantees `bi_us < brush_aabbs.len()`.
                                let ab = unsafe { *brush_aabbs.get_unchecked(bi_us) };
                                if bmin[0] > ab[3]
                                    || bmax[0] < ab[0]
                                    || bmin[1] > ab[4]
                                    || bmax[1] < ab[1]
                                    || bmin[2] > ab[5]
                                    || bmax[2] < ab[2]
                                {
                                    continue;
                                }
                            }
                            let s_start = first_side as usize;
                            let s_end = (s_start + num_sides).min(sides.len());
                            collide_capsule_brush(a, b, radius, &sides[s_start..s_end], planes, out);
                        }
                    }
                    continue;
                }
                let Some(n) = nodes.get(idx as usize) else {
                    continue;
                };
                let (max_d, min_d) = match n.plane_type {
                    0 => (bmax[0] - n.plane_dist, bmin[0] - n.plane_dist),
                    1 => (bmax[1] - n.plane_dist, bmin[1] - n.plane_dist),
                    2 => (bmax[2] - n.plane_dist, bmin[2] - n.plane_dist),
                    _ => {
                        let nx = n.plane_normal[0];
                        let ny = n.plane_normal[1];
                        let nz = n.plane_normal[2];
                        (
                            (if nx >= 0.0 { bmax[0] } else { bmin[0] }) * nx
                                + (if ny >= 0.0 { bmax[1] } else { bmin[1] }) * ny
                                + (if nz >= 0.0 { bmax[2] } else { bmin[2] }) * nz
                                - n.plane_dist,
                            (if nx >= 0.0 { bmin[0] } else { bmax[0] }) * nx
                                + (if ny >= 0.0 { bmin[1] } else { bmax[1] }) * ny
                                + (if nz >= 0.0 { bmin[2] } else { bmax[2] }) * nz
                                - n.plane_dist,
                        )
                    }
                };
                if max_d >= 0.0 && sp < stack.len() {
                    stack[sp].write(n.children[0]);
                    sp += 1;
                }
                if min_d <= 0.0 && sp < stack.len() {
                    stack[sp].write(n.children[1]);
                    sp += 1;
                }
            }
        }

        // 2. Playable terrain displacements + solid static prop `.phy` collision triangles
        let grid = &self.coll_tris;
        if !grid.tris.is_empty() && grid.nx > 0 && grid.ny > 0 {
            let x0 = (((bmin[0] - grid.min_x) * grid.inv_cell).floor() as isize)
                .clamp(0, grid.nx as isize - 1) as usize;
            let x1 = (((bmax[0] - grid.min_x) * grid.inv_cell).floor() as isize)
                .clamp(0, grid.nx as isize - 1) as usize;
            let y0 = (((bmin[1] - grid.min_y) * grid.inv_cell).floor() as isize)
                .clamp(0, grid.ny as isize - 1) as usize;
            let y1 = (((bmax[1] - grid.min_y) * grid.inv_cell).floor() as isize)
                .clamp(0, grid.ny as isize - 1) as usize;
            let single_cell = x0 == x1 && y0 == y1;
            let tgen_hi = if single_cell {
                0u64
            } else {
                scratch.tri_gen = scratch.tri_gen.wrapping_add(1);
                if scratch.tri_gen == 0 {
                    scratch.seen_tris.fill(0);
                    scratch.tri_gen = 1;
                }
                (scratch.tri_gen as u64) << 32
            };
            let seen_tris = &mut scratch.seen_tris;
            let bmin_x = bmin[0];
            let bmax_x = bmax[0];
            let bmin_y = bmin[1];
            let bmax_y = bmax[1];
            let bmin_z = bmin[2];
            let bmax_z = bmax[2];
            let tri_indices = grid.tri_indices.as_slice();
            let tri_min_z = grid.tri_min_z.as_slice();
            let tri_max_z = grid.tri_max_z.as_slice();
            let tri_min_x = grid.tri_min_x.as_slice();
            let tri_max_x = grid.tri_max_x.as_slice();
            let tri_min_y = grid.tri_min_y.as_slice();
            let tri_max_y = grid.tri_max_y.as_slice();
            let tris = grid.tris.as_slice();

            for cy in y0..=y1 {
                let row = cy * grid.nx;
                for cx in x0..=x1 {
                    let ci = row + cx;
                    let (start, len) = grid.cells[ci];
                    if len == 0 {
                        continue;
                    }
                    let cz = grid.cell_z[ci];
                    if cz[1] < bmin_z || cz[0] > bmax_z {
                        continue;
                    }
                    let s = start as usize;
                    let e = (s + len as usize).min(tri_indices.len());
                    let n = e - s;
                    let idxs = &tri_indices[s..e];
                    let mz0 = &tri_min_z[s..e];
                    let mz1 = &tri_max_z[s..e];
                    let mx0 = &tri_min_x[s..e];
                    let mx1 = &tri_max_x[s..e];
                    let my0 = &tri_min_y[s..e];
                    let my1 = &tri_max_y[s..e];

                    // Explicit AVX-512F (16-wide) / AVX2 (8-wide) branchless Z-first AABB sweep with
                    // portable fallback — iterates surviving triangles in strictly ascending exact cell order!
                    let mut k = 0usize;
                    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
                    {
                        use std::arch::x86_64::*;
                        unsafe {
                            let vbmin_z = _mm512_set1_ps(bmin_z);
                            let vbmax_z = _mm512_set1_ps(bmax_z);
                            let vbmin_x = _mm512_set1_ps(bmin_x);
                            let vbmax_x = _mm512_set1_ps(bmax_x);
                            let vbmin_y = _mm512_set1_ps(bmin_y);
                            let vbmax_y = _mm512_set1_ps(bmax_y);
                            let p_mz0 = mz0.as_ptr();
                            let p_mz1 = mz1.as_ptr();
                            let p_mx0 = mx0.as_ptr();
                            let p_mx1 = mx1.as_ptr();
                            let p_my0 = my0.as_ptr();
                            let p_my1 = my1.as_ptr();
                            while k + 16 <= n {
                                let zmask = _mm512_cmp_ps_mask::<_CMP_GE_OQ>(
                                    _mm512_loadu_ps(p_mz1.add(k)),
                                    vbmin_z,
                                ) & _mm512_cmp_ps_mask::<_CMP_LE_OQ>(
                                    _mm512_loadu_ps(p_mz0.add(k)),
                                    vbmax_z,
                                );
                                if zmask != 0 {
                                    let mut mask = zmask
                                        & _mm512_cmp_ps_mask::<_CMP_GE_OQ>(
                                            _mm512_loadu_ps(p_mx1.add(k)),
                                            vbmin_x,
                                        )
                                        & _mm512_cmp_ps_mask::<_CMP_LE_OQ>(
                                            _mm512_loadu_ps(p_mx0.add(k)),
                                            vbmax_x,
                                        )
                                        & _mm512_cmp_ps_mask::<_CMP_GE_OQ>(
                                            _mm512_loadu_ps(p_my1.add(k)),
                                            vbmin_y,
                                        )
                                        & _mm512_cmp_ps_mask::<_CMP_LE_OQ>(
                                            _mm512_loadu_ps(p_my0.add(k)),
                                            vbmax_y,
                                        );
                                    while mask != 0 {
                                        let lane = mask.trailing_zeros() as usize;
                                        mask &= mask - 1;
                                        let ti = *idxs.get_unchecked(k + lane);
                                        if !single_cell {
                                            let slot = (ti as usize) & 127;
                                            let tag = tgen_hi | (ti as u64);
                                            if seen_tris[slot] == tag {
                                                continue;
                                            }
                                            seen_tris[slot] = tag;
                                        }
                                        collide_capsule_tri(
                                            a,
                                            b,
                                            radius,
                                            tris.get_unchecked(ti as usize),
                                            out,
                                        );
                                    }
                                }
                                k += 16;
                            }
                        }
                    }
                    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
                    {
                        use std::arch::x86_64::*;
                        unsafe {
                            let vbmin_z = _mm256_set1_ps(bmin_z);
                            let vbmax_z = _mm256_set1_ps(bmax_z);
                            let vbmin_x = _mm256_set1_ps(bmin_x);
                            let vbmax_x = _mm256_set1_ps(bmax_x);
                            let vbmin_y = _mm256_set1_ps(bmin_y);
                            let vbmax_y = _mm256_set1_ps(bmax_y);
                            let p_mz0 = mz0.as_ptr();
                            let p_mz1 = mz1.as_ptr();
                            let p_mx0 = mx0.as_ptr();
                            let p_mx1 = mx1.as_ptr();
                            let p_my0 = my0.as_ptr();
                            let p_my1 = my1.as_ptr();
                            while k + 8 <= n {
                                let zok = _mm256_and_ps(
                                    _mm256_cmp_ps::<_CMP_GE_OQ>(
                                        _mm256_loadu_ps(p_mz1.add(k)),
                                        vbmin_z,
                                    ),
                                    _mm256_cmp_ps::<_CMP_LE_OQ>(
                                        _mm256_loadu_ps(p_mz0.add(k)),
                                        vbmax_z,
                                    ),
                                );
                                let zmask = _mm256_movemask_ps(zok) as u32;
                                if zmask != 0 {
                                    let xyok = _mm256_and_ps(
                                        _mm256_and_ps(
                                            _mm256_cmp_ps::<_CMP_GE_OQ>(
                                                _mm256_loadu_ps(p_mx1.add(k)),
                                                vbmin_x,
                                            ),
                                            _mm256_cmp_ps::<_CMP_LE_OQ>(
                                                _mm256_loadu_ps(p_mx0.add(k)),
                                                vbmax_x,
                                            ),
                                        ),
                                        _mm256_and_ps(
                                            _mm256_cmp_ps::<_CMP_GE_OQ>(
                                                _mm256_loadu_ps(p_my1.add(k)),
                                                vbmin_y,
                                            ),
                                            _mm256_cmp_ps::<_CMP_LE_OQ>(
                                                _mm256_loadu_ps(p_my0.add(k)),
                                                vbmax_y,
                                            ),
                                        ),
                                    );
                                    let mut mask = zmask & (_mm256_movemask_ps(xyok) as u32);
                                    while mask != 0 {
                                        let lane = mask.trailing_zeros() as usize;
                                        mask &= mask - 1;
                                        let ti = *idxs.get_unchecked(k + lane);
                                        if !single_cell {
                                            let slot = (ti as usize) & 127;
                                            let tag = tgen_hi | (ti as u64);
                                            if seen_tris[slot] == tag {
                                                continue;
                                            }
                                            seen_tris[slot] = tag;
                                        }
                                        collide_capsule_tri(
                                            a,
                                            b,
                                            radius,
                                            tris.get_unchecked(ti as usize),
                                            out,
                                        );
                                    }
                                }
                                k += 8;
                            }
                        }
                    }
                    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
                    while k + 8 <= n {
                        let mut zmask = 0u8;
                        for lane in 0..8 {
                            let j = k + lane;
                            if mz1[j] >= bmin_z && mz0[j] <= bmax_z {
                                zmask |= 1u8 << lane;
                            }
                        }
                        if zmask != 0 {
                            let mut mask = 0u8;
                            for lane in 0..8 {
                                let j = k + lane;
                                if ((zmask >> lane) & 1) != 0
                                    && mx1[j] >= bmin_x
                                    && mx0[j] <= bmax_x
                                    && my1[j] >= bmin_y
                                    && my0[j] <= bmax_y
                                {
                                    mask |= 1u8 << lane;
                                }
                            }
                            while mask != 0 {
                                let lane = mask.trailing_zeros() as usize;
                                mask &= mask - 1;
                                let ti = idxs[k + lane];
                                if !single_cell {
                                    let slot = (ti as usize) & 127;
                                    let tag = tgen_hi | (ti as u64);
                                    if seen_tris[slot] == tag {
                                        continue;
                                    }
                                    seen_tris[slot] = tag;
                                }
                                collide_capsule_tri(a, b, radius, &tris[ti as usize], out);
                            }
                        }
                        k += 8;
                    }
                    while k < n {
                        if mz1[k] >= bmin_z
                            && mz0[k] <= bmax_z
                            && mx1[k] >= bmin_x
                            && mx0[k] <= bmax_x
                            && my1[k] >= bmin_y
                            && my0[k] <= bmax_y
                        {
                            let ti = idxs[k];
                            if !single_cell {
                                let slot = (ti as usize) & 127;
                                let tag = tgen_hi | (ti as u64);
                                if seen_tris[slot] == tag {
                                    k += 1;
                                    continue;
                                }
                                seen_tris[slot] = tag;
                            }
                            collide_capsule_tri(a, b, radius, &tris[ti as usize], out);
                        }
                        k += 1;
                    }
                }
            }
        }
    }

    /// Build a synthetic floor-plane `BspTree` (solid brush `z <= floor_z`) for unit tests.
    #[cfg(test)]
    pub(crate) fn test_floor_plane(floor_z: f32) -> Self {
        let planes = vec![
            [0.0, 0.0, 1.0, floor_z],     // top face z <= floor_z
            [0.0, 0.0, -1.0, 4096.0],     // bottom face z >= -4096
            [1.0, 0.0, 0.0, 8192.0],      // +X
            [-1.0, 0.0, 0.0, 8192.0],     // -X
            [0.0, 1.0, 0.0, 8192.0],      // +Y
            [0.0, -1.0, 0.0, 8192.0],     // -Y
        ];
        Self {
            nodes: vec![BspNode::new([0.0, 0.0, 1.0], floor_z, [-1, -2])],
            leaf_stage: vec![0, STAGE_INVALID],
            brush_planes: planes.into(),
            brush_sides: vec![0, 1, 2, 3, 4, 5].into(),
            brushes: vec![(0, 6)],
            leaf_brushes: vec![0, 0].into(),
            leaf_brush_ranges: vec![(0, 1, 1), (1, 1, 1)],
            ..Self::default()
        }
    }

    /// Compute direct sunlight visibility `[0.0..1.0]` at `pos` matching Source Engine
    /// `LightIntensityAndDirectionInBox(emit_skylight)`:
    /// 1. Fast PVS sky-flag reject (`LEAF_FLAGS_SKY | LEAF_FLAGS_SKY2D`) for deep indoor leaves.
    /// 2. 5-point box raycast against `MASK_OPAQUE` BSP brushes for smooth doorway/overhang penumbra.
    pub fn sample_sun_visibility(&self, pos: [f32; 3], env: &BspEnvironment) -> f32 {
        let leaf0 = self.point_leaf(pos);
        self.sample_sun_visibility_with_leaf(pos, leaf0, env)
    }

    fn sample_sun_visibility_with_leaf(
        &self,
        pos: [f32; 3],
        leaf0: Option<usize>,
        env: &BspEnvironment,
    ) -> f32 {
        if !self.brushes.is_empty() && !self.brush_planes.is_empty() {
            if !self.leaf_flags.is_empty() {
                let sky_mask = LEAF_FLAGS_SKY | LEAF_FLAGS_SKY2D;
                let leaf0_sky = leaf0
                    .and_then(|l| self.leaf_flags.get(l).copied())
                    .map_or(true, |fl| (fl & sky_mask) != 0);
                if !leaf0_sky {
                    let up_sky = self
                        .point_leaf([pos[0], pos[1], pos[2] + 24.0])
                        .and_then(|l| self.leaf_flags.get(l).copied())
                        .map_or(true, |fl| (fl & sky_mask) != 0);
                    if !up_sky {
                        return 0.0;
                    }
                }
            }
            const OFFSETS: [[f32; 3]; 5] = [
                [0.0, 0.0, 0.0],
                [10.0, 0.0, 6.0],
                [-10.0, 0.0, 6.0],
                [0.0, 10.0, 6.0],
                [0.0, -10.0, 6.0],
            ];
            let mut hits = 0u32;
            let mut valid = 0u32;
            for (i, off) in OFFSETS.iter().enumerate() {
                let p = [pos[0] + off[0], pos[1] + off[1], pos[2] + off[2]];
                if i > 0 && self.raw_stage_for_pos(p) == STAGE_INVALID {
                    continue;
                }
                valid += 1;
                if self.trace_hits_sky(p, env.sun_dir) {
                    hits += 1;
                }
            }
            return if valid > 0 {
                hits as f32 / valid as f32
            } else {
                0.0
            };
        }

        // Fallback when BSP brush collision data is unavailable
        let cube = leaf0.and_then(|l| self.eval_leaf_ambient_at_leaf(l, pos));
        if let Some(c) = cube {
            let sun_sample = c.eval(env.sun_dir);
            let sun_luma =
                sun_sample[0] * 0.299 + sun_sample[1] * 0.587 + sun_sample[2] * 0.114;
            ((sun_luma - 0.10) / 0.55).clamp(0.0, 1.0)
        } else {
            0.85
        }
    }

    /// Sample baked VRAD 6-sided ambient lighting + nearby `LUMP_WORLDLIGHTS_HDR` directional key lamp
    /// + exact BSP sky visibility at `pos`, returning `(amb_top, amb_bot, sun_vis, key_dir, key_luma)`
    /// calibrated to exact Valve `HDR_TYPE_FLOAT` linear radiance (`lm_scale = 1.0` on HDR maps).
    pub fn sample_entity_lighting_with_key(
        &self,
        pos: [f32; 3],
        env: &BspEnvironment,
    ) -> ([f32; 3], [f32; 3], f32, [f32; 3], f32) {
        let lm_scale = self.effective_lm_scale();
        let leaf0 = self.point_leaf(pos);
        let cube = leaf0
            .and_then(|l| self.eval_leaf_ambient_at_leaf(l, pos))
            .or_else(|| {
                let p_up = [pos[0], pos[1], pos[2] + 32.0];
                self.point_leaf(p_up)
                    .and_then(|l| self.eval_leaf_ambient_at_leaf(l, p_up))
            });
        let (wl_top, wl_bot, key_dir, key_luma) =
            self.eval_world_lights_with_key([pos[0], pos[1], pos[2] + 18.0], lm_scale);
        let sun_vis = self.sample_sun_visibility_with_leaf(pos, leaf0, env);
        if let Some(c) = cube {
            let amb_scale = lm_scale;
            let up = c.eval([0.0, 0.0, 1.0]);
            let dn = c.eval([0.0, 0.0, -1.0]);
            let sx = c.eval([1.0, 0.0, 0.0]);
            let nx = c.eval([-1.0, 0.0, 0.0]);
            let sy = c.eval([0.0, 1.0, 0.0]);
            let ny = c.eval([0.0, -1.0, 0.0]);
            let side_avg = [
                (sx[0] + nx[0] + sy[0] + ny[0]) * 0.25,
                (sx[1] + nx[1] + sy[1] + ny[1]) * 0.25,
                (sx[2] + nx[2] + sy[2] + ny[2]) * 0.25,
            ];
            let amb_top = [
                ((up[0] * 0.65 + side_avg[0] * 0.35) * amb_scale + wl_top[0]).clamp(0.012, 5.0),
                ((up[1] * 0.65 + side_avg[1] * 0.35) * amb_scale + wl_top[1]).clamp(0.012, 5.0),
                ((up[2] * 0.65 + side_avg[2] * 0.35) * amb_scale + wl_top[2]).clamp(0.012, 5.0),
            ];
            let amb_bot = [
                ((dn[0] * 0.72 + side_avg[0] * 0.28) * amb_scale + wl_bot[0]).clamp(0.008, 4.0),
                ((dn[1] * 0.72 + side_avg[1] * 0.28) * amb_scale + wl_bot[1]).clamp(0.008, 4.0),
                ((dn[2] * 0.72 + side_avg[2] * 0.28) * amb_scale + wl_bot[2]).clamp(0.008, 4.0),
            ];
            (amb_top, amb_bot, sun_vis, key_dir, key_luma)
        } else {
            let amb_scale = lm_scale;
            let amb_top = [
                ((env.ambient_color[0] * amb_scale).max(0.18) + wl_top[0]).min(5.0),
                ((env.ambient_color[1] * amb_scale).max(0.20) + wl_top[1]).min(5.0),
                ((env.ambient_color[2] * amb_scale).max(0.24) + wl_top[2]).min(5.0),
            ];
            let amb_bot = [
                (amb_top[0] * 0.55 + wl_bot[0]).min(4.0),
                (amb_top[1] * 0.55 + wl_bot[1]).min(4.0),
                (amb_top[2] * 0.55 + wl_bot[2]).min(4.0),
            ];
            (amb_top, amb_bot, sun_vis, key_dir, key_luma)
        }
    }

    /// Sample baked VRAD 6-sided ambient lighting + nearby `LUMP_WORLDLIGHTS_HDR` lamps + exact
    /// BSP sky visibility at `pos`, returning `(amb_top, amb_bot, sun_vis)`.
    pub fn sample_entity_lighting(
        &self,
        pos: [f32; 3],
        env: &BspEnvironment,
    ) -> ([f32; 3], [f32; 3], f32) {
        let (amb_top, amb_bot, sun_vis, _, _) = self.sample_entity_lighting_with_key(pos, env);
        (amb_top, amb_bot, sun_vis)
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

    /// Fill up to 16 nearest baked cubemap probes to `cam_pos` into `out` AND return
    /// `(probe_count, nearest_slot)` in a single scan over `self.cubemap_probes` (zero allocs!).
    pub fn nearest_cubemap_probes_and_closest(
        &self,
        cam_pos: [f32; 3],
        out: &mut [[f32; 4]; 16],
    ) -> (usize, u32) {
        let n = self.cubemap_probes.len();
        if n == 0 {
            return (0, 0);
        }
        if n <= 16 {
            let mut closest_slot = 0u32;
            let mut closest_d2 = f32::MAX;
            for (i, p) in self.cubemap_probes.iter().enumerate() {
                let d2 = dist3_sq(cam_pos, p.pos);
                if d2 < closest_d2 {
                    closest_d2 = d2;
                    closest_slot = p.slot;
                }
                out[i] = [p.pos[0], p.pos[1], p.pos[2], f32::from_bits(p.slot)];
            }
            return (n, closest_slot);
        }
        let mut best_d2 = [f32::INFINITY; 16];
        let mut best_idx = [0usize; 16];
        let mut worst_slot = 0usize;
        let mut worst_d2 = f32::INFINITY;
        let mut closest_slot = 0u32;
        let mut closest_d2 = f32::MAX;
        for (i, p) in self.cubemap_probes.iter().enumerate() {
            let d2 = dist3_sq(cam_pos, p.pos);
            if d2 < closest_d2 {
                closest_d2 = d2;
                closest_slot = p.slot;
            }
            if d2 < worst_d2 {
                best_d2[worst_slot] = d2;
                best_idx[worst_slot] = i;
                let mut w_i = 0usize;
                let mut w_v = best_d2[0];
                for k in 1..16 {
                    if best_d2[k] > w_v {
                        w_v = best_d2[k];
                        w_i = k;
                    }
                }
                worst_slot = w_i;
                worst_d2 = w_v;
            }
        }
        for k in 0..16 {
            let p = self.cubemap_probes[best_idx[k]];
            out[k] = [p.pos[0], p.pos[1], p.pos[2], f32::from_bits(p.slot)];
        }
        (16, closest_slot)
    }

    /// Fill up to 16 nearest baked cubemap probes to `cam_pos` into `out` (zero heap allocations!).
    /// Returns the number of probes written (0..=16) as `[x, y, z, f32::from_bits(slot)]`.
    pub fn nearest_cubemap_probes_into(&self, cam_pos: [f32; 3], out: &mut [[f32; 4]; 16]) -> usize {
        self.nearest_cubemap_probes_and_closest(cam_pos, out).0
    }

    /// Resolve BOTH the camera's active PVS stage AND leaf cluster in a single BSP tree walk.
    #[inline]
    pub fn stage_and_cluster_for_pos(&self, pos: [f32; 3]) -> (Option<usize>, i32) {
        let Some(leaf) = self.point_leaf(pos) else {
            return (None, -1);
        };
        let st = self.leaf_stage[leaf];
        let stage = if st >= 0 { Some(st as usize) } else { None };
        let cluster = if self.num_clusters == 0 || self.vis_raw.is_empty() {
            -1
        } else {
            let cl = self.leaf_cluster.get(leaf).copied().unwrap_or(-1) as i32;
            if cl >= 0 && (cl as usize) < self.num_clusters {
                cl
            } else {
                -1
            }
        };
        (stage, cluster)
    }

    /// Fill up to `max_out` nearest baked cubemap probes to `cam_pos` as `[x, y, z, f32::from_bits(slot)]`.
    pub fn nearest_cubemap_probes(&self, cam_pos: [f32; 3], max_out: usize) -> Vec<[f32; 4]> {
        if self.cubemap_probes.is_empty() || max_out == 0 {
            return Vec::new();
        }
        if max_out == 16 {
            let mut buf = [[0.0f32; 4]; 16];
            let cnt = self.nearest_cubemap_probes_into(cam_pos, &mut buf);
            return buf[..cnt].to_vec();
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
    pub fog_color2: [f32; 3],
    pub fog_dir: [f32; 3],
    pub fog_blend: bool,
    pub fog_start: f32,
    pub fog_end: f32,
    pub fog_max_density: f32,
    pub sky_tex_ids: [u32; 6], // order: rt, bk, lf, ft, up, dn
    pub sky_v_scale: [f32; 6], // 2.0 for half-height skyboxes (e.g. sky_tf2_04side), else 1.0
    pub has_skybox: bool,
    pub has_hdr_skybox: bool,
    pub has_cubemaps: bool,
    pub tonemap_min: f32,
    pub tonemap_max: f32,
    pub tonemap_exposure: f32,
    pub tonemap_bloom_scale: f32,
    pub lm_scale: f32,
    pub color_lut_weight: f32,
    pub shadow_color: [f32; 3],
    /// Normalized direction shadow rays travel (pointing downward from light toward ground, `z < 0`).
    /// Parsed from `shadow_control` (`angles`/`direction`) or derived from `-sun_dir`.
    pub shadow_dir: [f32; 3],
    /// Max shadow cast distance in Hammer Units from `shadow_control` (`distance`, default 50..75 HU).
    pub shadow_max_dist: f32,
    /// `shadow_control` `disableallshadows` flag.
    pub shadows_disabled: bool,
    /// True if the BSP explicitly contained a `shadow_control` entity.
    pub has_shadow_control: bool,
    /// Stock TF2 FX sprite bindless slots in `BspWorld::textures`:
    /// `[0]=softglow, [1]=largesmoke, [2]=fire_cloud, [3]=medicbeam_curl, [4]=beam_generic, [5]=starflash`
    pub fx_tex_ids: [u32; 6],
    /// Stock TF2 world combat decal bindless slots in `BspWorld::textures`:
    /// `[0..4]=decals/blood1..4, [4]=decals/scorch1`
    pub decal_tex_ids: [u32; 5],
}

impl Default for BspEnvironment {
    fn default() -> Self {
        Self {
            sun_dir: norm3([0.45, 0.35, 0.82]),
            sun_color: [1.0, 0.95, 0.85],
            ambient_color: [0.36, 0.42, 0.56],
            fog_color: [0.32, 0.44, 0.58],
            fog_color2: [0.32, 0.44, 0.58],
            fog_dir: [1.0, 0.0, 0.0],
            fog_blend: false,
            fog_start: 1800.0,
            fog_end: 11000.0,
            fog_max_density: 0.45,
            sky_tex_ids: [0; 6],
            sky_v_scale: [1.0; 6],
            has_skybox: false,
            has_hdr_skybox: false,
            has_cubemaps: false,
            tonemap_min: 0.55,
            tonemap_max: 1.00,
            tonemap_exposure: 0.85,
            tonemap_bloom_scale: 0.50,
            lm_scale: 1.0,
            color_lut_weight: 0.0,
            // Soft default linear shadow tint when a map omits `shadow_control` (e.g. `cp_hadal`),
            // matching Valve's soft ~50% RTT projected shadow darkening rather than 84% black.
            shadow_color: [0.34, 0.36, 0.42],
            // Exact Valve `CClientShadowMgr::Init()` defaults (`clientshadowmgr.cpp:1287-1289`)
            shadow_dir: norm3([0.1, 0.1, -1.0]),
            shadow_max_dist: 50.0,
            shadows_disabled: false,
            has_shadow_control: false,
            fx_tex_ids: [0; 6],
            decal_tex_ids: [0; 5],
        }
    }
}

/// Exact capsule `(a, b, radius)` vs convex BSP brush contact generation.
/// Clips segment `[a, b]` against Minkowski-expanded brush planes (`d_i + radius`) and projects
/// up to two surviving endpoints onto the unexpanded brush via alternating projection (eliminating
/// false corner bevel hits while giving flat-resting capsules two stable support contacts).
#[inline]
fn collide_capsule_brush(
    a: [f32; 3],
    b: [f32; 3],
    radius: f32,
    sides: &[u32],
    planes: &[[f32; 4]],
    out: &mut Vec<WorldContact>,
) {
    let mut t0 = 0.0f32;
    let mut t1 = 1.0f32;
    for &packed_side in sides {
        let p_idx = (packed_side & BRUSHSIDE_PLANE_MASK) as usize;
        let Some(&pl) = planes.get(p_idx) else {
            continue;
        };
        let d_exp = pl[3] + radius;
        let da = a[0] * pl[0] + a[1] * pl[1] + a[2] * pl[2] - d_exp;
        let db = b[0] * pl[0] + b[1] * pl[1] + b[2] * pl[2] - d_exp;
        if da >= 0.0 && db >= 0.0 {
            return;
        }
        if da <= 0.0 && db <= 0.0 {
            continue;
        }
        let denom = da - db;
        if denom.abs() > 1e-7 {
            let t_cross = (da / denom).clamp(0.0, 1.0);
            if da > 0.0 {
                t0 = t0.max(t_cross);
            } else {
                t1 = t1.min(t_cross);
            }
            if t0 > t1 {
                return;
            }
        }
    }

    let mut samples = [[0.0f32; 3]; 2];
    let n_samples = if (t1 - t0) > 0.02 && dist3_sq(a, b) > 1e-4 {
        samples[0] = lerp3(a, b, t0);
        samples[1] = lerp3(a, b, t1);
        2
    } else {
        samples[0] = lerp3(a, b, 0.5 * (t0 + t1));
        1
    };

    let r2 = radius * radius;
    for &p in &samples[..n_samples] {
        let mut max_sd = f32::NEG_INFINITY;
        let mut best_n = [0.0f32, 0.0, 1.0];
        for &packed_side in sides {
            let p_idx = (packed_side & BRUSHSIDE_PLANE_MASK) as usize;
            let Some(&pl) = planes.get(p_idx) else {
                continue;
            };
            let sd = p[0] * pl[0] + p[1] * pl[1] + p[2] * pl[2] - pl[3];
            if sd > max_sd {
                max_sd = sd;
                best_n = [pl[0], pl[1], pl[2]];
            }
        }
        if max_sd >= radius {
            continue;
        }
        if max_sd <= 0.0 {
            // Segment point is inside the unexpanded brush: push out along shallowest face.
            let depth = radius - max_sd;
            out.push(WorldContact {
                point_world: [
                    p[0] - best_n[0] * max_sd,
                    p[1] - best_n[1] * max_sd,
                    p[2] - best_n[2] * max_sd,
                ],
                seg_point: p,
                normal: best_n,
                depth,
            });
        } else {
            // Project onto the convex brush (3 alternating-projection passes) to reject bevel corners
            // and compute exact edge/vertex contact normals.
            let mut q = p;
            for _ in 0..3 {
                let mut moved = false;
                for &packed_side in sides {
                    let p_idx = (packed_side & BRUSHSIDE_PLANE_MASK) as usize;
                    let Some(&pl) = planes.get(p_idx) else {
                        continue;
                    };
                    let sd = q[0] * pl[0] + q[1] * pl[1] + q[2] * pl[2] - pl[3];
                    if sd > 0.0 {
                        q[0] -= pl[0] * sd;
                        q[1] -= pl[1] * sd;
                        q[2] -= pl[2] * sd;
                        moved = true;
                    }
                }
                if !moved {
                    break;
                }
            }
            let diff = sub3(p, q);
            let d2 = dot3(diff, diff);
            if d2 >= r2 {
                continue;
            }
            if d2 > 1e-8 {
                let d = d2.sqrt();
                let inv_d = 1.0 / d;
                out.push(WorldContact {
                    point_world: q,
                    seg_point: p,
                    normal: [diff[0] * inv_d, diff[1] * inv_d, diff[2] * inv_d],
                    depth: radius - d,
                });
            } else {
                out.push(WorldContact {
                    point_world: q,
                    seg_point: p,
                    normal: best_n,
                    depth: radius - max_sd,
                });
            }
        }
    }
}

/// Exact closest point on triangle `(a, b, c)` to query point `p` (Ericson, *Real-Time Collision Detection*).
#[inline]
fn closest_point_on_tri(p: [f32; 3], a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> [f32; 3] {
    let ab = sub3(b, a);
    let ac = sub3(c, a);
    let ap = sub3(p, a);
    let d1 = dot3(ab, ap);
    let d2 = dot3(ac, ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }
    let bp = sub3(p, b);
    let d3 = dot3(ab, bp);
    let d4 = dot3(ac, bp);
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return [a[0] + ab[0] * v, a[1] + ab[1] * v, a[2] + ab[2] * v];
    }
    let cp = sub3(p, c);
    let d5 = dot3(ab, cp);
    let d6 = dot3(ac, cp);
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return [a[0] + ac[0] * w, a[1] + ac[1] * w, a[2] + ac[2] * w];
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        let bc = sub3(c, b);
        return [b[0] + bc[0] * w, b[1] + bc[1] * w, b[2] + bc[2] * w];
    }
    let denom = 1.0 / (va + vb + vc);
    let v = vb * denom;
    let w = vc * denom;
    [
        a[0] + ab[0] * v + ac[0] * w,
        a[1] + ab[1] * v + ac[1] * w,
        a[2] + ab[2] * v + ac[2] * w,
    ]
}

/// Exact closest point pair `(c1 on [p1,q1], c2 on [p2,q2])` between two 3D segments.
#[inline]
fn closest_points_segments(
    p1: [f32; 3],
    q1: [f32; 3],
    p2: [f32; 3],
    q2: [f32; 3],
) -> ([f32; 3], [f32; 3]) {
    let d1 = sub3(q1, p1);
    let d2 = sub3(q2, p2);
    let r = sub3(p1, p2);
    let a = dot3(d1, d1);
    let e = dot3(d2, d2);
    let f = dot3(d2, r);
    let (s, t) = if a <= 1e-8 && e <= 1e-8 {
        (0.0, 0.0)
    } else if a <= 1e-8 {
        (0.0, (f / e).clamp(0.0, 1.0))
    } else {
        let c = dot3(d1, r);
        if e <= 1e-8 {
            ((-c / a).clamp(0.0, 1.0), 0.0)
        } else {
            let b = dot3(d1, d2);
            let denom = a * e - b * b;
            let mut s = if denom.abs() > 1e-8 {
                ((b * f - c * e) / denom).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let mut t = (b * s + f) / e;
            if t < 0.0 {
                t = 0.0;
                s = (-c / a).clamp(0.0, 1.0);
            } else if t > 1.0 {
                t = 1.0;
                s = ((b - c) / a).clamp(0.0, 1.0);
            }
            (s, t)
        }
    };
    (
        [p1[0] + d1[0] * s, p1[1] + d1[1] * s, p1[2] + d1[2] * s],
        [p2[0] + d2[0] * t, p2[1] + d2[1] * t, p2[2] + d2[2] * t],
    )
}

/// Exact capsule `(a, b, radius)` vs triangle contact generation (with one-sided push-out
/// protection for terrain displacements so fast limbs never sink under ground sheets).
#[inline]
fn collide_capsule_tri(
    a: [f32; 3],
    b: [f32; 3],
    radius: f32,
    tri: &CollTri,
    out: &mut Vec<WorldContact>,
) {
    let n = tri.normal;
    let da = dot3(sub3(a, tri.v0), n);
    let db = dot3(sub3(b, tri.v0), n);
    if da >= radius && db >= radius {
        return;
    }
    if tri.one_sided {
        if da < -2.5 * radius && db < -2.5 * radius {
            return;
        }
    } else if da <= -radius && db <= -radius {
        return;
    }

    let r2 = radius * radius;
    let qa = closest_point_on_tri(a, tri.v0, tri.v1, tri.v2);
    let d2_a = dist3_sq(a, qa);
    let qb = closest_point_on_tri(b, tri.v0, tri.v1, tri.v2);
    let d2_b = dist3_sq(b, qb);

    let emit_pair = |p_seg: [f32; 3], q_tri: [f32; 3], out: &mut Vec<WorldContact>| {
        let diff = sub3(p_seg, q_tri);
        let d2 = dot3(diff, diff);
        if d2 >= r2 {
            return;
        }
        let sd_plane = dot3(sub3(p_seg, tri.v0), n);
        if tri.one_sided {
            if sd_plane < -2.5 * radius {
                return;
            }
            if sd_plane <= 0.0 {
                let depth = (radius - sd_plane).min(radius * 2.5);
                out.push(WorldContact {
                    point_world: q_tri,
                    seg_point: p_seg,
                    normal: n,
                    depth,
                });
                return;
            }
        }
        if d2 > 1e-8 {
            let d = d2.sqrt();
            let inv_d = 1.0 / d;
            let mut cn = [diff[0] * inv_d, diff[1] * inv_d, diff[2] * inv_d];
            if tri.one_sided && dot3(cn, n) < 0.0 {
                cn = n;
            }
            out.push(WorldContact {
                point_world: q_tri,
                seg_point: p_seg,
                normal: cn,
                depth: radius - d,
            });
        } else {
            out.push(WorldContact {
                point_world: q_tri,
                seg_point: p_seg,
                normal: n,
                depth: radius,
            });
        }
    };

    // If both endpoints touch this triangle (capsule lying flat on slope/floor), emit both!
    if d2_a < r2 && d2_b < r2 && dist3_sq(a, b) > 1e-4 {
        emit_pair(a, qa, out);
        emit_pair(b, qb, out);
        return;
    }

    let mut best_d2 = d2_a;
    let mut best_p = a;
    let mut best_q = qa;
    if d2_b < best_d2 {
        best_d2 = d2_b;
        best_p = b;
        best_q = qb;
    }

    // Check segment-plane crossing (handles capsule mid-section piercing a triangle face)
    if (da > 0.0 && db < 0.0) || (da < 0.0 && db > 0.0) {
        let t = (da / (da - db)).clamp(0.0, 1.0);
        let pm = lerp3(a, b, t);
        let qm = closest_point_on_tri(pm, tri.v0, tri.v1, tri.v2);
        let d2_m = dist3_sq(pm, qm);
        if d2_m < best_d2 {
            best_d2 = d2_m;
            best_p = pm;
            best_q = qm;
        }
    }

    // Check segment vs 3 triangle edges (handles capsule straddling a ridge/ledge)
    for (e0, e1) in [(tri.v0, tri.v1), (tri.v1, tri.v2), (tri.v2, tri.v0)] {
        let (pe, qe) = closest_points_segments(a, b, e0, e1);
        let d2_e = dist3_sq(pe, qe);
        if d2_e < best_d2 {
            best_d2 = d2_e;
            best_p = pe;
            best_q = qe;
        }
    }

    if best_d2 < r2 {
        emit_pair(best_p, best_q, out);
    }
}

/// Complete GPU-ready map mesh + 3D skybox + per-PVS-stage ranges + submodels + textures + HDR lightmap + cubemaps + LUT.
pub struct BspWorld {
    pub vertices: crate::cache::PodBuf<WorldVertex>,
    pub indices: crate::cache::PodBuf<u32>,
    pub stages: Vec<StageRanges>,
    pub stage_chunks: Vec<StageChunks>,
    pub sky3d: StageRanges,
    pub sky3d_chunks: StageChunks,
    pub sky_camera: Option<SkyCameraInfo>,
    pub submodels: Vec<SubmodelRanges>,
    pub bsp_tree: Arc<BspTree>,
    pub textures: Vec<Arc<DecodedVtf>>,
    /// Number of world textures already streamed incrementally to Vulkan during BSP Stage 3.
    /// When `> 0`, `textures` is empty and Vulkan reuses the already-uploaded prefix slots!
    pub streamed_texture_count: usize,
    pub cubemaps: Vec<DecodedCubemap>,
    pub lightmap_width: u32,
    pub lightmap_height: u32,
    /// Linear HDR lightmap atlas (`B10G11R11_UFLOAT_PACK32`, 1 × `u32` per texel).
    pub lightmap_b10g11r11: crate::cache::PodBuf<u32>,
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
        Self {
            vertices: crate::cache::PodBuf::new(),
            indices: crate::cache::PodBuf::new(),
            stages: vec![StageRanges::default()],
            stage_chunks: vec![StageChunks::default()],
            sky3d: StageRanges::default(),
            sky3d_chunks: StageChunks::default(),
            sky_camera: None,
            submodels: Vec::new(),
            bsp_tree: Arc::new(BspTree::default()),
            textures: vec![Arc::new(DecodedVtf::solid_rgba8(
                1,
                1,
                vec![255, 255, 255, 255],
                true,
            ))],
            streamed_texture_count: 0,
            cubemaps: vec![fallback_cubemap()],
            lightmap_width: 1,
            lightmap_height: 1,
            lightmap_b10g11r11: vec![pack_r11g11b10f(1.0, 1.0, 1.0); 4].into(),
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
    uv_xform: Option<[f32; 6]>,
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

struct MapRope {
    p0: [f32; 3],
    p1: [f32; 3],
    slack: f32,
    width: f32,
    subdiv: u8,
    color: [f32; 3],
}

struct ParsedEntities {
    skyname: String,
    env: BspEnvironment,
    sky_cameras: Vec<(String, SkyCameraInfo)>,
    brush_entities: Vec<BrushEntityInstance>,
    seed_submodels: Vec<BrushEntityInstance>,
    seed_props: Vec<BspSeedProp>,
    color_lut_file: Option<(String, f32)>,
    prop_lighting_origins: Vec<([f32; 3], [f32; 3])>,
    map_spotlights: Vec<MapSpotlight>,
    map_light_glows: Vec<MapLightGlow>,
    map_ropes: Vec<MapRope>,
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

    /// True linear HDR evaluation calibrated to exact Source Engine `TexLightToLinear` scale.
    fn eval_mapped(&self, n: [f32; 3]) -> [f32; 3] {
        let raw_l = self.eval(n);
        [
            raw_l[0].clamp(0.006, 8.0),
            raw_l[1].clamp(0.006, 8.0),
            raw_l[2].clamp(0.006, 8.0),
        ]
    }
}

#[derive(Clone, Copy)]
struct LmPatchReq {
    face_idx: u32,
    start: u32,
    lw: u16,
    lh: u16,
    has_bumplight: bool,
}

#[derive(Clone, Copy)]
struct LmPackedPatch {
    ox: u16,
    oy: u16,
    lw: u16,
    lh: u16,
    start: u32,
    has_bumplight: bool,
}

#[derive(Clone, Copy)]
struct LmShelf {
    y: u32,
    h: u32,
    patch_start: usize,
    patch_end: usize,
}

/// Two-phase height-sorted shelf-packer for baked VRAD linear HDR lightmaps (`B10G11R11_UFLOAT_PACK32`).
/// Phase 1 (`pack_layout`) runs BEFORE `LUMP_LIGHTING_HDR` LZMA finishes so all brush/disp/overlay
/// geometry & index packing overlaps 100% with LZMA decompression.
/// Phase 2 (`decode_parallel`) decodes all patches across worker threads in ~1-2 ms using precomputed LUTs!
struct LightmapLayout {
    width: u32,
    height: u32,
    patches: Vec<LmPackedPatch>,
    shelves: Vec<LmShelf>,
    face_rects: Vec<Option<(f32, f32, f32, f32)>>,
}

/// Exact Valve `ColorSpace::LinearToBumpedLightmap` (`materialsystem/colorspace.h:221-275`,
/// called by `CMatLightmaps::BumpedLightmapBitsToPixelWriter_HDRI` for TF2 `mat_hdr_level 2`
/// `HDR_TYPE_INTEGER`): rescales `(l1, l2, l3)` per channel so their average equals `l0`,
/// clamped to `[0.0, 16.0]`. Preserves exact brightness parity between flat, `$bumpmap`,
/// and `$ssbump` surfaces.
#[inline]
pub(crate) fn normalize_bumped_luxel(
    l0: [f32; 3],
    l1: [f32; 3],
    l2: [f32; 3],
    l3: [f32; 3],
) -> ([f32; 3], [f32; 3], [f32; 3]) {
    let mut b1 = [0.0f32; 3];
    let mut b2 = [0.0f32; 3];
    let mut b3 = [0.0f32; 3];
    for c in 0..3 {
        let avg = (l1[c] + l2[c] + l3[c]) * (1.0 / 3.0);
        if avg > 1e-6 {
            let sc = l0[c] / avg;
            b1[c] = (l1[c] * sc).min(16.0);
            b2[c] = (l2[c] * sc).min(16.0);
            b3[c] = (l3[c] * sc).min(16.0);
        }
    }
    (b1, b2, b3)
}

impl LightmapLayout {
    fn pack_layout(
        width: u32,
        max_height: u32,
        num_faces: usize,
        reqs: &[LmPatchReq],
    ) -> Self {
        // O(N) counting sort by `ph = lh + 2` descending (lh <= 256 -> ph <= 258) for tight shelf packing!
        let mut counts = [0usize; 259];
        for r in reqs {
            let ph = (r.lh as usize) + 2;
            if ph < counts.len() {
                counts[ph] += 1;
            }
        }
        let mut offsets = [0usize; 259];
        let mut total = 0usize;
        for ph in (0..counts.len()).rev() {
            offsets[ph] = total;
            total += counts[ph];
        }
        let mut sorted: Vec<LmPatchReq> = vec![
            LmPatchReq {
                face_idx: 0,
                start: 0,
                lw: 0,
                lh: 0,
                has_bumplight: false,
            };
            total
        ];
        for &r in reqs {
            let ph = (r.lh as usize) + 2;
            if ph < offsets.len() {
                let dst = offsets[ph];
                sorted[dst] = r;
                offsets[ph] = dst + 1;
            }
        }

        // Reserve (0..6, 0..6) on shelf 0 for the 4x4 neutral fallback texel block
        let mut cur_x = 6u32;
        let mut cur_y = 0u32;
        let mut row_h = 6u32;
        let mut shelf_patch_start = 0usize;
        let mut patches: Vec<LmPackedPatch> = Vec::with_capacity(sorted.len());
        let mut patch_faces: Vec<u32> = Vec::with_capacity(sorted.len());
        let mut shelves: Vec<LmShelf> = Vec::with_capacity(256);

        for r in sorted {
            let pw = r.lw as u32 + 2;
            let ph = r.lh as u32 + 2;
            if cur_x + pw > width {
                if patches.len() > shelf_patch_start {
                    shelves.push(LmShelf {
                        y: cur_y,
                        h: row_h,
                        patch_start: shelf_patch_start,
                        patch_end: patches.len(),
                    });
                }
                cur_x = 0;
                cur_y += row_h;
                row_h = 0;
                shelf_patch_start = patches.len();
            }
            if cur_y + ph > max_height {
                continue;
            }
            let ox = cur_x;
            let oy = cur_y;
            cur_x += pw;
            row_h = row_h.max(ph);
            patches.push(LmPackedPatch {
                ox: ox as u16,
                oy: oy as u16,
                lw: r.lw,
                lh: r.lh,
                start: r.start,
                has_bumplight: r.has_bumplight,
            });
            patch_faces.push(r.face_idx);
        }
        if patches.len() > shelf_patch_start {
            shelves.push(LmShelf {
                y: cur_y,
                h: row_h,
                patch_start: shelf_patch_start,
                patch_end: patches.len(),
            });
        }

        let final_h = ((cur_y + row_h + 63) & !63).clamp(64, max_height);
        let inv_w = 1.0 / width as f32;
        let inv_h = 1.0 / final_h as f32;
        let mut face_rects: Vec<Option<(f32, f32, f32, f32)>> = vec![None; num_faces];
        for (p, fi) in patches.iter().zip(patch_faces.into_iter()) {
            face_rects[fi as usize] = Some((
                (p.ox as u32 + 1) as f32 * inv_w,
                (p.oy as u32 + 1) as f32 * inv_h,
                p.lw as f32 * inv_w,
                p.lh as f32 * inv_h,
            ));
        }

        Self {
            width,
            height: final_h,
            patches,
            shelves,
            face_rects,
        }
    }

    fn decode_parallel(&self, lighting: &[u8], lm_scale: f32, n_threads: usize) -> Vec<u32> {
        let w = self.width as usize;
        let h = self.height as usize;
        let layer_px = w * h;
        let total_px = layer_px * 4;
        let def_px = pack_r11g11b10f(0.55, 0.55, 0.55);
        let fb_px = pack_r11g11b10f(0.75, 0.75, 0.75);

        // Precompute exact 256x256 RGBExp32 -> linear f32 + ufloat11/ufloat10 LUTs (~512 KiB, ~0.2 ms):
        // - Flat faces use direct LUT bit-ORs (zero float math).
        // - `SURF_BUMPLIGHT` faces use `lut_f32` + exact Valve `ColorSpace::LinearToBumpedLightmap`
        //   (`colorspace.h:221-275`, `BumpedLightmapBitsToPixelWriter_HDRI` for `mat_hdr_level 2`)
        //   which rescales `L1..L3` per luxel so `avg(L1, L2, L3) == L0`!
        let mut lut_f32 = vec![0.0f32; 256 * 256];
        let mut lut11 = vec![0u16; 256 * 256];
        let mut lut10 = vec![0u16; 256 * 256];
        for e in 0..256usize {
            let sc = (2.0f32.powi((e as u8 as i8) as i32) / 255.0) * lm_scale;
            let base = e << 8;
            for c in 0..256usize {
                let v = (c as f32 * sc).min(16.0);
                lut_f32[base | c] = v;
                lut11[base | c] = f32_to_ufloat11(v) as u16;
                lut10[base | c] = f32_to_ufloat10(v) as u16;
            }
        }

        // Allocate uninitialized backing Vec for 4 array layers (0=flat, 1..3=VRAD bumpBasis[0..2])
        let mut pixels: Vec<u32> = Vec::with_capacity(total_px);
        unsafe {
            pixels.set_len(total_px);
        }

        #[inline]
        fn read_rgb_f32(lighting: &[u8], off: usize, lut_f32: &[f32]) -> [f32; 3] {
            let eb = (lighting[off + 3] as usize) << 8;
            [
                lut_f32[eb | (lighting[off] as usize)],
                lut_f32[eb | (lighting[off + 1] as usize)],
                lut_f32[eb | (lighting[off + 2] as usize)],
            ]
        }

        let decode_bands_4layer = |bands: [&mut [u32]; 4],
                                   y_base: usize,
                                   shelves: &[LmShelf],
                                   patches: &[LmPackedPatch],
                                   lighting: &[u8],
                                   lut_f32: &[f32],
                                   lut11: &[u16],
                                   lut10: &[u16]| {
            let [b0, b1, b2, b3] = bands;
            b0.fill(def_px);
            b1.fill(def_px);
            b2.fill(def_px);
            b3.fill(def_px);
            for sh in shelves {
                for p in &patches[sh.patch_start..sh.patch_end] {
                    let lw = p.lw as usize;
                    let lh = p.lh as usize;
                    let patch_bytes = lw * lh * 4;
                    let start = p.start as usize;
                    if start + patch_bytes > lighting.len() {
                        continue;
                    }
                    let ox = p.ox as usize;
                    let oy = (p.oy as usize) - y_base;
                    let pw = lw + 2;
                    let has_bump = p.has_bumplight && (start + patch_bytes * 4 <= lighting.len());

                    if has_bump {
                        let s1_base = start + patch_bytes;
                        let s2_base = start + patch_bytes * 2;
                        let s3_base = start + patch_bytes * 3;
                        for ly in 0..lh {
                            let row_off = ly * lw * 4;
                            let dst_row = (oy + ly + 1) * w + ox;
                            let mut last = [0u32; 4];
                            for lx in 0..lw {
                                let loff = row_off + lx * 4;
                                let l0 = read_rgb_f32(lighting, start + loff, lut_f32);
                                let l1 = read_rgb_f32(lighting, s1_base + loff, lut_f32);
                                let l2 = read_rgb_f32(lighting, s2_base + loff, lut_f32);
                                let l3 = read_rgb_f32(lighting, s3_base + loff, lut_f32);
                                let (n1, n2, n3) = normalize_bumped_luxel(l0, l1, l2, l3);
                                let p0 = pack_r11g11b10f(l0[0], l0[1], l0[2]);
                                let p1 = pack_r11g11b10f(n1[0], n1[1], n1[2]);
                                let p2 = pack_r11g11b10f(n2[0], n2[1], n2[2]);
                                let p3 = pack_r11g11b10f(n3[0], n3[1], n3[2]);
                                if lx == 0 {
                                    b0[dst_row] = p0;
                                    b1[dst_row] = p1;
                                    b2[dst_row] = p2;
                                    b3[dst_row] = p3;
                                }
                                b0[dst_row + lx + 1] = p0;
                                b1[dst_row + lx + 1] = p1;
                                b2[dst_row + lx + 1] = p2;
                                b3[dst_row + lx + 1] = p3;
                                last = [p0, p1, p2, p3];
                            }
                            b0[dst_row + lw + 1] = last[0];
                            b1[dst_row + lw + 1] = last[1];
                            b2[dst_row + lw + 1] = last[2];
                            b3[dst_row + lw + 1] = last[3];
                        }
                    } else {
                        for ly in 0..lh {
                            let src_row = start + ly * lw * 4;
                            let dst_row = (oy + ly + 1) * w + ox;
                            let s0 = &lighting[src_row..src_row + 4];
                            let eb0 = (s0[3] as usize) << 8;
                            let first = (lut11[eb0 | (s0[0] as usize)] as u32)
                                | ((lut11[eb0 | (s0[1] as usize)] as u32) << 11)
                                | ((lut10[eb0 | (s0[2] as usize)] as u32) << 22);
                            b0[dst_row] = first;
                            b0[dst_row + 1] = first;
                            let mut last = first;
                            for lx in 1..lw {
                                let s = src_row + lx * 4;
                                let eb = (lighting[s + 3] as usize) << 8;
                                last = (lut11[eb | (lighting[s] as usize)] as u32)
                                    | ((lut11[eb | (lighting[s + 1] as usize)] as u32) << 11)
                                    | ((lut10[eb | (lighting[s + 2] as usize)] as u32) << 22);
                                b0[dst_row + lx + 1] = last;
                            }
                            b0[dst_row + lw + 1] = last;
                            let row_slice = &b0[dst_row..dst_row + pw];
                            b1[dst_row..dst_row + pw].copy_from_slice(row_slice);
                            b2[dst_row..dst_row + pw].copy_from_slice(row_slice);
                            b3[dst_row..dst_row + pw].copy_from_slice(row_slice);
                        }
                    }
                    let top_src = (oy + 1) * w + ox;
                    let top_dst = oy * w + ox;
                    let bot_src = (oy + lh) * w + ox;
                    let bot_dst = (oy + lh + 1) * w + ox;
                    for b in [&mut *b0, &mut *b1, &mut *b2, &mut *b3] {
                        b.copy_within(top_src..top_src + pw, top_dst);
                        b.copy_within(bot_src..bot_src + pw, bot_dst);
                    }
                }
            }
        };

        let (l0_all, rest) = pixels.split_at_mut(layer_px);
        let (l1_all, rest) = rest.split_at_mut(layer_px);
        let (l2_all, l3_all) = rest.split_at_mut(layer_px);

        if self.shelves.is_empty() || lighting.is_empty() || n_threads <= 1 {
            decode_bands_4layer(
                [l0_all, l1_all, l2_all, l3_all],
                0,
                &self.shelves,
                &self.patches,
                lighting,
                &lut_f32,
                &lut11,
                &lut10,
            );
        } else {
            // Split all 4 layer slices in lockstep along shelf-aligned row bands and decode in parallel!
            let n_bands = n_threads.min(self.shelves.len()).max(1);
            let target_rows = (h / n_bands).max(1);
            let mut work: Vec<([&mut [u32]; 4], usize, &[LmShelf])> =
                Vec::with_capacity(n_bands + 1);
            let mut r0 = l0_all;
            let mut r1 = l1_all;
            let mut r2 = l2_all;
            let mut r3 = l3_all;
            let mut cur_y = 0usize;
            let mut s_start = 0usize;
            while s_start < self.shelves.len() && work.len() + 1 < n_bands {
                let mut s_end = s_start + 1;
                while s_end < self.shelves.len() {
                    let sh = &self.shelves[s_end - 1];
                    let band_end = (sh.y + sh.h) as usize;
                    if band_end - cur_y >= target_rows {
                        break;
                    }
                    s_end += 1;
                }
                let next_y = if s_end < self.shelves.len() {
                    self.shelves[s_end].y as usize
                } else {
                    h
                };
                let split_px = (next_y - cur_y) * w;
                let (h0, t0) = r0.split_at_mut(split_px);
                let (h1, t1) = r1.split_at_mut(split_px);
                let (h2, t2) = r2.split_at_mut(split_px);
                let (h3, t3) = r3.split_at_mut(split_px);
                work.push(([h0, h1, h2, h3], cur_y, &self.shelves[s_start..s_end]));
                r0 = t0;
                r1 = t1;
                r2 = t2;
                r3 = t3;
                cur_y = next_y;
                s_start = s_end;
            }
            if !r0.is_empty() {
                work.push(([r0, r1, r2, r3], cur_y, &self.shelves[s_start..]));
            }

            std::thread::scope(|s| {
                let patches_ref = &self.patches;
                let lut_f32_ref = &lut_f32;
                let lut11_ref = &lut11;
                let lut10_ref = &lut10;
                for (bands, y_base, sh_slice) in work {
                    s.spawn(move || {
                        decode_bands_4layer(
                            bands,
                            y_base,
                            sh_slice,
                            patches_ref,
                            lighting,
                            lut_f32_ref,
                            lut11_ref,
                            lut10_ref,
                        );
                    });
                }
            });
        }

        // Write 4x4 neutral fallback texel block at (0..4, 0..4) across all 4 layers
        for layer in 0..4usize {
            let base = layer * layer_px;
            for y in 0..4usize {
                for x in 0..4usize {
                    pixels[base + y * w + x] = fb_px;
                }
            }
        }
        pixels
    }
}

fn bsp_worker_threads() -> usize {
    crate::sched::worker_threads_live()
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
    solid: u8,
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
    let mut type_skin_seen: FxHashMap<(usize, i32), ()> = FxHashMap::default();
    type_skin_seen.reserve(dict_count * 2);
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
        let solid = raw.get(o + 30).copied().unwrap_or(0);
        let skin = i32_le(raw, o + 32);
        // Valve `public/gamebspfile.h:168-245`:
        // - v4..v8 (`stride <= 68`): `unsigned char m_Flags` is at offset 31.
        // - v9..v11+ (`GAMELUMP_STATIC_PROPS_VERSION = 10`, `stride >= 72` or `ver >= 9`):
        //   `unsigned int m_Flags` moved to offset 64, leaving byte 31 as uninitialized
        //   C++ struct alignment padding! Never OR byte 31 into v9+ flags or random bit 0x02
        //   falsely activates garbage `m_LightingOrigin` floats and blackens static props.
        let flags = if sprp_version >= 9 && stride >= 68 {
            i32_le(raw, o + 64) as u32
        } else {
            raw.get(o + 31).copied().unwrap_or(0) as u32
        };
        let use_lighting_origin = (flags & 0x02) != 0 && stride >= 56;
        let lighting_origin = if use_lighting_origin {
            let lo = [f32_le(raw, o + 44), f32_le(raw, o + 48), f32_le(raw, o + 52)];
            if lo.iter().all(|v| v.is_finite() && v.abs() <= 32768.0) {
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
            solid,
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

/// Decoded linear HDR lightmap atlas (`B10G11R11_UFLOAT_PACK32`) delivered asynchronously after
/// `BspWorld` meshes/textures/cubemaps have already started uploading to the GPU!
pub struct ReadyLightmap {
    pub width: u32,
    pub height: u32,
    pub pixels: Arc<Vec<u32>>,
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
    F: FnOnce(Option<Arc<ZipPak>>) + Send,
{
    let mut world_slot: Option<Arc<BspWorld>> = None;
    let mut lm_opt: Option<ReadyLightmap> = None;
    let pak = load_bsp_streaming_ex_inner(
        bsp_path,
        tf_dir,
        None,
        on_pak_ready,
        None::<fn(Vec<(String, i32)>)>,
        None::<fn(Vec<Arc<DecodedVtf>>)>,
        |w| {
            world_slot = Some(w);
        },
        |lm| {
            lm_opt = Some(lm);
        },
        false,
    )?;
    let world_arc = world_slot.ok_or_else(|| "BSP world missing".to_string())?;
    let mut world = Arc::try_unwrap(world_arc)
        .map_err(|_| "BSP world arc had extra references".to_string())?;
    if let Some(lm) = lm_opt {
        world.lightmap_width = lm.width;
        world.lightmap_height = lm.height;
        world.lightmap_b10g11r11 = Arc::try_unwrap(lm.pixels)
            .unwrap_or_else(|a| (*a).clone())
            .into();
    }
    Ok((world, pak))
}

/// Fully pipelined BSP loader:
/// 1. Invokes `on_pak_ready` as soon as Stage 1 `ZipPak` finishes (~15-80 ms)
/// 2. Invokes `on_world_ready` as soon as ALL meshes, textures, cubemaps, and LUT are built
///    — BEFORE joining `LUMP_LIGHTING_HDR`'s background LZMA thread when LZMA is still running!
///    That lets the renderer upload 100% of world geometry & textures to VRAM DURING the LZMA wait!
/// 3. Joins LZMA, parallel-decodes the `B10G11R11` lightmap (~1-2 ms), and returns `Some(ReadyLightmap)`
///    (or `None` if LZMA had already completed and was embedded directly in `BspWorld`!).
pub fn load_bsp_streaming<Fp, Fw>(
    bsp_path: &Path,
    tf_dir: &Path,
    on_pak_ready: Fp,
    on_world_ready: Fw,
) -> Result<(Option<ReadyLightmap>, Option<Arc<ZipPak>>), String>
where
    Fp: FnOnce(Option<Arc<ZipPak>>) + Send,
    Fw: FnOnce(Arc<BspWorld>),
{
    load_bsp_streaming_with_lease(bsp_path, tf_dir, None, on_pak_ready, on_world_ready)
}

/// Same as `load_bsp_streaming`, accepting a pre-reserved critical core 0 lease so no worker
/// thread launched at `t = 0` can ever schedule onto the LZMA core's SMT sibling during startup.
pub fn load_bsp_streaming_with_lease<Fp, Fw>(
    bsp_path: &Path,
    tf_dir: &Path,
    lit_lease: Option<CriticalSlotLease>,
    on_pak_ready: Fp,
    on_world_ready: Fw,
) -> Result<(Option<ReadyLightmap>, Option<Arc<ZipPak>>), String>
where
    Fp: FnOnce(Option<Arc<ZipPak>>) + Send,
    Fw: FnOnce(Arc<BspWorld>),
{
    let mut lm_out: Option<ReadyLightmap> = None;
    let pak = load_bsp_streaming_full(
        bsp_path,
        tf_dir,
        lit_lease,
        on_pak_ready,
        None::<fn(Vec<Arc<DecodedVtf>>)>,
        on_world_ready,
        |lm| {
            lm_out = Some(lm);
        },
    )?;
    Ok((lm_out, pak))
}

/// Full pipelined BSP loader with:
/// 1. `on_pak_ready`: fires in ~1-2 ms as soon as embedded `ZipPak` index finishes
/// 2. `on_world_tex_chunk`: optional incremental world-texture streamer fired DURING Stage 3
///    in strict prefix slot order (slot 0..N) so Vulkan uploads 100% of world textures while
///    Stage 3 / static prop baking / geometry packing are still running!
/// 3. `on_world_ready`: fires as soon as geometry/cubemaps/LUT finish (BEFORE joining LZMA!)
/// 4. `on_lightmap_ready`: fires immediately after `decode_parallel` (BEFORE dropping `lighting_raw`!)
pub fn load_bsp_streaming_full<Fp, Ft, Fw, Fl>(
    bsp_path: &Path,
    tf_dir: &Path,
    lit_lease: Option<CriticalSlotLease>,
    on_pak_ready: Fp,
    on_world_tex_chunk: Option<Ft>,
    on_world_ready: Fw,
    on_lightmap_ready: Fl,
) -> Result<Option<Arc<ZipPak>>, String>
where
    Fp: FnOnce(Option<Arc<ZipPak>>) + Send,
    Ft: FnMut(Vec<Arc<DecodedVtf>>) + Send,
    Fw: FnOnce(Arc<BspWorld>),
    Fl: FnOnce(ReadyLightmap),
{
    load_bsp_streaming_ex(
        bsp_path,
        tf_dir,
        lit_lease,
        on_pak_ready,
        None::<fn(Vec<(String, i32)>)>,
        on_world_tex_chunk,
        on_world_ready,
        on_lightmap_ready,
    )
}

/// Extended pipelined BSP loader that also emits `on_seed_models` right after Stage 2 PVS
/// partitioning so `ClassModelPack` can decode BSP-seeded dynamic props in parallel with
/// Stage 3 textures, geometry baking, lightmap LZMA, and demo parsing.
#[allow(clippy::too_many_arguments)]
pub fn load_bsp_streaming_ex<Fp, Fs, Ft, Fw, Fl>(
    bsp_path: &Path,
    tf_dir: &Path,
    lit_lease: Option<CriticalSlotLease>,
    on_pak_ready: Fp,
    on_seed_models: Option<Fs>,
    on_world_tex_chunk: Option<Ft>,
    on_world_ready: Fw,
    on_lightmap_ready: Fl,
) -> Result<Option<Arc<ZipPak>>, String>
where
    Fp: FnOnce(Option<Arc<ZipPak>>) + Send,
    Fs: FnOnce(Vec<(String, i32)>) + Send,
    Ft: FnMut(Vec<Arc<DecodedVtf>>) + Send,
    Fw: FnOnce(Arc<BspWorld>),
    Fl: FnOnce(ReadyLightmap),
{
    load_bsp_streaming_ex_inner(
        bsp_path,
        tf_dir,
        lit_lease,
        on_pak_ready,
        on_seed_models,
        on_world_tex_chunk,
        on_world_ready,
        on_lightmap_ready,
        true,
    )
}

#[allow(clippy::too_many_arguments)]
fn load_bsp_streaming_ex_inner<Fp, Fs, Ft, Fw, Fl>(
    bsp_path: &Path,
    tf_dir: &Path,
    lit_lease: Option<CriticalSlotLease>,
    on_pak_ready: Fp,
    on_seed_models: Option<Fs>,
    mut on_world_tex_chunk: Option<Ft>,
    on_world_ready: Fw,
    on_lightmap_ready: Fl,
    save_cache: bool,
) -> Result<Option<Arc<ZipPak>>, String>
where
    Fp: FnOnce(Option<Arc<ZipPak>>) + Send,
    Fs: FnOnce(Vec<(String, i32)>) + Send,
    Ft: FnMut(Vec<Arc<DecodedVtf>>) + Send,
    Fw: FnOnce(Arc<BspWorld>),
    Fl: FnOnce(ReadyLightmap),
{
    // Zero-copy read-only `mmap` of the entire `.bsp` (~0.05 ms instead of 40-55 ms `fs::read`!).
    let t_read = std::time::Instant::now();
    let file = Arc::new(
        MappedFile::open(bsp_path).map_err(|e| format!("mmap {}: {e}", bsp_path.display()))?,
    );
    crate::prof::mark("bsp.fs_read", t_read);

    let file_len = file.len();
    if file_len < 1036 || &file[0..4] != b"VBSP" {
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

    // Fast path: check zero-copy binary BSP cache (`bsp_<fp>.dfbsp`) BEFORE spawning LZMA or Stage 1!
    let cache_key = if crate::cache::enabled() {
        bsp_cache_key(bsp_path, tf_dir)
    } else {
        None
    };
    if let Some((ref cpath, fp)) = cache_key {
        let t_hit = std::time::Instant::now();
        if let Some(mut r) = crate::cache::BinReader::open(
            cpath,
            BSP_CACHE_MAGIC,
            crate::cache::CACHE_ABI_VERSION,
            fp,
        ) {
            r.backing().advise_willneed();
            if let Some((seed_reqs, world)) =
                BspWorld::read_cached_streaming(&mut r, on_world_tex_chunk.as_mut())
            {
                // Release critical slot 0 immediately (no LZMA needed!)
                drop(lit_lease);
                // Open embedded ZipPak (~0.3 ms from mmap) so custom map HUD icons/audio work!
                let pak_dir = lumps[LUMP_PAKFILE];
                let pak = if pak_dir.len > 0 && pak_dir.ofs + pak_dir.len <= file_len {
                    Some(Arc::new(ZipPak::from_shared_slice(
                        SharedBytes::Mmap(Arc::clone(&file)),
                        pak_dir.ofs,
                        pak_dir.len,
                    )))
                } else {
                    None
                };
                on_pak_ready(pak.clone());
                if let Some(cb) = on_seed_models {
                    if !seed_reqs.is_empty() {
                        cb(seed_reqs);
                    }
                }
                crate::prof::mark("bsp.cache_hit", t_hit);
                on_world_ready(Arc::new(world));
                return Ok(pak);
            }
        }
    }

    // Determine HDR vs SDR lump choices upfront so `LUMP_LIGHTING(_HDR)` and
    // `LUMP_LEAF_AMBIENT_LIGHTING(_HDR)` start AT t=0!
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

    // Reserve critical core slot 0 SYNCHRONOUSLY before spawning ANY workers so no Stage 1/2/3
    // or model/HUD thread can ever land on the LZMA core's SMT sibling!
    let lighting_dir = lumps[lighting_lump];
    let lighting_handle = if lighting_dir.len > 0 {
        if lighting_dir.ofs + lighting_dir.len > file_len {
            return Err(format!("lump {lighting_lump} out of bounds"));
        }
        let lease = lit_lease.unwrap_or_else(|| crate::sched::reserve_critical_slot(0));
        let file_bg = Arc::clone(&file);
        let ofs = lighting_dir.ofs;
        let len = lighting_dir.len;
        Some(std::thread::spawn(move || -> Result<Vec<u8>, String> {
            let _pin = lease.pin();
            let t_lit = std::time::Instant::now();
            let raw = &file_bg[ofs..ofs + len];
            let res = if raw.len() >= 17 && &raw[0..4] == b"LZMA" {
                decompress_valve_lzma(raw)
            } else {
                Ok(raw.to_vec())
            };
            crate::prof::mark("bsp.lighting_lzma_thread", t_lit);
            res
        }))
    } else {
        drop(lit_lease);
        None
    };

    // Keep BSP coordinator & workers off whichever critical cores (LZMA slot 0, DemoTimeline slot 1)
    // are currently active; as soon as a critical core finishes, it unlocks immediately!
    let _bsp_worker_guard = crate::sched::restrict_worker_live();

    // Launch `LUMP_LEAF_AMBIENT_{INDEX,LIGHTING}(_HDR)` decompression + parsing asynchronously
    // off critical cores! It is only needed in `bake_static_props` (15-55 ms later), so keeping
    // it out of Stage 1 eliminates the biggest Stage 1 barrier stall on modern TF2 maps!
    let la_idx_dir = lumps[la_idx_lump];
    let la_lit_dir = lumps[la_lit_lump];
    let leaf_ambient_handle = if la_idx_dir.len > 0
        && la_lit_dir.len > 0
        && la_idx_dir.ofs + la_idx_dir.len <= file_len
        && la_lit_dir.ofs + la_lit_dir.len <= file_len
    {
        let file_la = Arc::clone(&file);
        Some(std::thread::spawn(move || -> ParsedLeafAmbient {
            let _g = crate::sched::restrict_worker_live();
            let idx_slice = &file_la[la_idx_dir.ofs..la_idx_dir.ofs + la_idx_dir.len];
            let idx_cow: Cow<'_, [u8]> = if idx_slice.len() >= 17 && &idx_slice[0..4] == b"LZMA" {
                Cow::Owned(decompress_valve_lzma(idx_slice).unwrap_or_default())
            } else {
                Cow::Borrowed(idx_slice)
            };
            let lit_slice = &file_la[la_lit_dir.ofs..la_lit_dir.ofs + la_lit_dir.len];
            let lit_cow: Cow<'_, [u8]> = if lit_slice.len() >= 17 && &lit_slice[0..4] == b"LZMA" {
                Cow::Owned(decompress_valve_lzma(lit_slice).unwrap_or_default())
            } else {
                Cow::Borrowed(lit_slice)
            };
            parse_leaf_ambient_raw(&idx_cow, &lit_cow)
        }))
    } else {
        None
    };

    // Determine exact uncompressed length of `LUMP_LIGHTING(_HDR)` upfront from its 17-byte header
    // so lightmap layout + ALL brush/disp/overlay geometry & index packing can run BEFORE joining LZMA!
    let expected_lighting_len = if lighting_dir.len == 0 {
        0usize
    } else if lighting_dir.len >= 17 && &file[lighting_dir.ofs..lighting_dir.ofs + 4] == b"LZMA" {
        u32::from_le_bytes(
            file[lighting_dir.ofs + 4..lighting_dir.ofs + 8]
                .try_into()
                .unwrap(),
        ) as usize
    } else {
        lighting_dir.len
    };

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
    let t_s1 = std::time::Instant::now();
    let n_threads = bsp_worker_threads();

    enum Stage1Job {
        Lump { slot: usize, ofs: usize, len: usize, required: bool },
        Sprp { ofs: usize, len: usize, allow_lzma: bool },
        Pak { ofs: usize, len: usize },
        Vpks,
    }

    // Fixed slot IDs for decompressed lumps (SL_LIGHTING & LA_LIT run asynchronously above)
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
    const SL_CUBEMAPS: usize = 18;
    const SL_OVERLAYS: usize = 19;
    const SL_LEAFBRUSHES: usize = 20;
    const SL_BRUSHES: usize = 21;
    const SL_BRUSHSIDES: usize = 22;
    const NUM_LUMP_SLOTS: usize = 23;

    let lump_specs: [(usize, usize, bool); 22] = [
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
        (SL_CUBEMAPS, LUMP_CUBEMAPS, false),
        (SL_OVERLAYS, LUMP_OVERLAYS, false),
        (SL_LEAFBRUSHES, LUMP_LEAFBRUSHES, false),
        (SL_BRUSHES, LUMP_BRUSHES, false),
        (SL_BRUSHSIDES, LUMP_BRUSHSIDES, false),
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
    let has_pak_job = pak_lump.len > 0 && pak_lump.ofs + pak_lump.len <= file.len();
    if has_pak_job {
        // Run Pak indexing FIRST so `on_pak_ready` unblocks ClassModelPack in ~1-2 ms!
        s1_jobs.push((
            usize::MAX,
            Stage1Job::Pak {
                ofs: pak_lump.ofs,
                len: pak_lump.len,
            },
        ));
    }
    s1_jobs.push((usize::MAX / 2, Stage1Job::Vpks));
    s1_jobs.sort_by(|a, b| b.0.cmp(&a.0));

    let lump_out: Vec<Mutex<Option<Result<Cow<'_, [u8]>, String>>>> =
        (0..NUM_LUMP_SLOTS).map(|_| Mutex::new(None)).collect();
    let sprp_out: Mutex<Option<Cow<'_, [u8]>>> = Mutex::new(None);
    let pak_out: Mutex<Option<Arc<ZipPak>>> = Mutex::new(None);
    let on_pak_cb: Mutex<Option<Fp>> = Mutex::new(Some(on_pak_ready));
    let next_s1 = AtomicUsize::new(0);

    if !has_pak_job {
        if let Some(cb) = on_pak_cb.lock().unwrap().take() {
            cb(None);
        }
    }

    std::thread::scope(|s| {
        let file_ref: &Arc<MappedFile> = &file;
        let jobs_ref = &s1_jobs;
        let lump_out_ref = &lump_out;
        let sprp_out_ref = &sprp_out;
        let pak_out_ref = &pak_out;
        let on_pak_ref = &on_pak_cb;
        let next_ref = &next_s1;
        let workers = n_threads.min(jobs_ref.len()).max(1);
        for _ in 0..workers {
            s.spawn(move || {
                let _g = crate::sched::restrict_worker_live();
                loop {
                    let ji = next_ref.fetch_add(1, Ordering::Relaxed);
                    if ji >= jobs_ref.len() {
                        break;
                    }
                    match jobs_ref[ji].1 {
                        Stage1Job::Lump { slot, ofs, len, required } => {
                            let raw: &[u8] = &file_ref[ofs..ofs + len];
                            let res = if raw.len() >= 17 && &raw[0..4] == b"LZMA" {
                                decompress_valve_lzma(raw).map(Cow::Owned)
                            } else {
                                Ok(Cow::Borrowed(raw))
                            };
                            let final_res = if required {
                                res
                            } else {
                                Ok(res.unwrap_or(Cow::Borrowed(&[])))
                            };
                            *lump_out_ref[slot].lock().unwrap() = Some(final_res);
                        }
                        Stage1Job::Sprp { ofs, len, allow_lzma } => {
                            let raw: &[u8] = &file_ref[ofs..ofs + len];
                            let res = if allow_lzma && raw.len() >= 17 && &raw[0..4] == b"LZMA" {
                                decompress_valve_lzma(raw).ok().map(Cow::Owned)
                            } else {
                                Some(Cow::Borrowed(raw))
                            };
                            *sprp_out_ref.lock().unwrap() = res;
                        }
                        Stage1Job::Pak { ofs, len } => {
                            let p = Arc::new(ZipPak::from_shared_slice(
                                SharedBytes::Mmap(Arc::clone(file_ref)),
                                ofs,
                                len,
                            ));
                            *pak_out_ref.lock().unwrap() = Some(Arc::clone(&p));
                            if let Some(cb) = on_pak_ref.lock().unwrap().take() {
                                cb(Some(p));
                            }
                        }
                        Stage1Job::Vpks => {
                            let _ = shared_tf2_vpks(tf_dir);
                        }
                    }
                }
            });
        }
    });

    let take_lump = |slot: usize| -> Result<Cow<'_, [u8]>, String> {
        match lump_out[slot].lock().unwrap().take() {
            Some(Ok(v)) => Ok(v),
            Some(Err(e)) => Err(e),
            None => Ok(Cow::Borrowed(&[])),
        }
    };

    let pak = pak_out.into_inner().unwrap();
    if let Some(cb) = on_pak_cb.into_inner().unwrap() {
        cb(pak.clone());
    }
    crate::prof::mark("bsp.stage1_lumps_pak_vpks", t_s1);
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
    let cubemaps_raw = take_lump(SL_CUBEMAPS)?;
    let overlays_raw = take_lump(SL_OVERLAYS)?;
    let leafbrushes_raw = take_lump(SL_LEAFBRUSHES)?;
    let brushes_raw = take_lump(SL_BRUSHES)?;
    let brushsides_raw = take_lump(SL_BRUSHSIDES)?;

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
    let mut world_mat_idx_by_lower: FxHashMap<String, usize> = FxHashMap::default();
    world_mat_idx_by_lower.reserve(512);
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
    let t_s2 = std::time::Instant::now();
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
    let prop_phys_out: Vec<Mutex<Option<Vec<([f32; 3], [f32; 3], [f32; 3])>>>> =
        (0..prop_dict_len).map(|_| Mutex::new(None)).collect();
    let mut prop_needs_phy = vec![false; prop_dict_len];
    if let Some(ref sprp) = parsed_sprp {
        for inst in &sprp.instances {
            if inst.solid == 6 || inst.solid == 2 {
                if let Some(slot) = prop_needs_phy.get_mut(inst.prop_type) {
                    *slot = true;
                }
            }
        }
    }
    let cube_decoded_out: Vec<Mutex<Option<DecodedCubemap>>> =
        (0..cube_targets.len()).map(|_| Mutex::new(None)).collect();
    let pvs_out: Mutex<Option<(BspTree, usize, Vec<i16>, Option<SkyCameraInfo>)>> = Mutex::new(None);
    let wl_out: Mutex<ParsedWorldLights> = Mutex::new(ParsedWorldLights {
        local: Vec::new(),
        skylight: None,
        skyambient: None,
    });
    let lut_out: Mutex<Option<(Vec<u8>, f32)>> = Mutex::new(None);

    enum Stage2Job {
        Pvs,
        WorldLights,
        ColorLut,
        PropMdl(usize),
        Cubemap(usize),
        WorldVmt(usize),
    }

    let mut s2_jobs: Vec<Stage2Job> =
        Vec::with_capacity(3 + used_prop_types.len() + cube_targets.len() + unique_world_mats.len());
    s2_jobs.push(Stage2Job::Pvs);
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
        let texinfos_ref = &texinfos;
        let nodes_ref: &[u8] = &nodes_raw;
        let leaves_ref: &[u8] = &leaves_raw;
        let leaffaces_ref: &[u8] = &leaffaces_raw;
        let leafbrushes_ref: &[u8] = &leafbrushes_raw;
        let brushes_ref: &[u8] = &brushes_raw;
        let brushsides_ref: &[u8] = &brushsides_raw;
        let vis_ref: &[u8] = &vis_raw;
        let sky_cams_ref = &parsed_ents.sky_cameras;
        let wl_raw_ref: &[u8] = &worldlights_raw;
        let lut_cfg_ref = &parsed_ents.color_lut_file;
        let sprp_ref = &parsed_sprp;
        let cube_dirs_ref = &cube_map_dirs;
        let cube_targets_ref = &cube_targets;
        let world_mats_ref = &unique_world_mats;
        let pvs_o = &pvs_out;
        let wl_o = &wl_out;
        let lut_o = &lut_out;
        let mdls_o = &prop_mdls_out;
        let phys_o = &prop_phys_out;
        let prop_needs_phy_ref = prop_needs_phy.as_slice();
        let cubes_o = &cube_decoded_out;
        let vmts_o = &world_vmts_out;
        let faces_len = faces.len();

        let workers = bsp_worker_threads().min(jobs.len()).max(1);
        for _ in 0..workers {
            s.spawn(move || {
                let _g = crate::sched::restrict_worker_live();
                loop {
                    let ji = next.fetch_add(1, Ordering::Relaxed);
                    if ji >= jobs.len() {
                        break;
                    }
                    match jobs[ji] {
                    Stage2Job::Pvs => {
                        let res = build_pvs_stages(
                            planes_ref,
                            texinfos_ref,
                            nodes_ref,
                            leaves_ref,
                            leaffaces_ref,
                            leafbrushes_ref,
                            brushes_ref,
                            brushsides_ref,
                            vis_ref,
                            faces_len,
                            sky_cams_ref,
                        );
                        *pvs_o.lock().unwrap() = Some(res);
                    }
                    Stage2Job::WorldLights => {
                        *wl_o.lock().unwrap() = parse_world_lights_raw(wl_raw_ref);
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
                            let mpath = &sprp.dict_names[pt];
                            let parsed_opt = load_mdl(assets_ref, mpath);
                            if prop_needs_phy_ref.get(pt).copied().unwrap_or(false) {
                                let norm = mpath
                                    .replace('\\', "/")
                                    .trim_start_matches('/')
                                    .to_ascii_lowercase();
                                let stem = norm.strip_suffix(".mdl").unwrap_or(&norm);
                                let phy_tris = assets_ref
                                    .read_file(&format!("{stem}.phy"))
                                    .and_then(|b| crate::ragdoll::parse_phy_collision_tris(&b));
                                *phys_o[pt].lock().unwrap() = phy_tris;
                            }
                            if let Some(parsed) = parsed_opt {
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
                }
            });
        }
    });

    let (mut bsp_tree, num_stages, face_stage, primary_sky_camera) =
        pvs_out.into_inner().unwrap().unwrap();

    // Assign playable PVS stages to BSP-seeded dynamic submodels & StudioMDL props
    // (dropping off-map utility rooms and 3D skybox props) and immediately stream their
    // model requests to `ClassModelPack` so they load in parallel with Stage 3!
    {
        let mut seed_submodels = Vec::with_capacity(parsed_ents.seed_submodels.len());
        for ent in &parsed_ents.seed_submodels {
            let Some(bm) = bsp_models.get(ent.model_idx) else {
                continue;
            };
            let rot = if ent.angles == [0.0; 3] {
                None
            } else {
                Some(angle_matrix(ent.angles))
            };
            let (bmin, bmax) = if let Some(m) = rot {
                let mut mn = [f32::MAX; 3];
                let mut mx = [f32::MIN; 3];
                for cx in [bm.mins[0], bm.maxs[0]] {
                    for cy in [bm.mins[1], bm.maxs[1]] {
                        for cz in [bm.mins[2], bm.maxs[2]] {
                            let rp = mul_mat3(m, [cx, cy, cz]);
                            for k in 0..3 {
                                let w = rp[k] + ent.origin[k];
                                mn[k] = mn[k].min(w);
                                mx[k] = mx[k].max(w);
                            }
                        }
                    }
                }
                (mn, mx)
            } else {
                (
                    [
                        bm.mins[0] + ent.origin[0],
                        bm.mins[1] + ent.origin[1],
                        bm.mins[2] + ent.origin[2],
                    ],
                    [
                        bm.maxs[0] + ent.origin[0],
                        bm.maxs[1] + ent.origin[1],
                        bm.maxs[2] + ent.origin[2],
                    ],
                )
            };
            let center = [
                0.5 * (bmin[0] + bmax[0]),
                0.5 * (bmin[1] + bmax[1]),
                0.5 * (bmin[2] + bmax[2]),
            ];
            let mut st = bsp_tree.stage_for_aabb(
                [bmin[0] - 8.0, bmin[1] - 8.0, bmin[2] - 8.0],
                [bmax[0] + 8.0, bmax[1] + 8.0, bmax[2] + 8.0],
                num_stages,
            );
            if st == STAGE_INVALID {
                st = bsp_tree.nearest_stage_for_pos(center);
            }
            if st == STAGE_OFFMAP || st == STAGE_SKY3D {
                continue;
            }
            let mut sub_clusters = Vec::new();
            let mut sub_cl = bsp_tree.cluster_near_pos(center);
            if sub_cl < 0 {
                bsp_tree.clusters_for_aabb(
                    [bmin[0] - 8.0, bmin[1] - 8.0, bmin[2] - 8.0],
                    [bmax[0] + 8.0, bmax[1] + 8.0, bmax[2] + 8.0],
                    &mut sub_clusters,
                );
                if let Some(&c0) = sub_clusters.first() {
                    if c0 <= i16::MAX as u16 {
                        sub_cl = c0 as i16;
                    }
                }
            }
            seed_submodels.push(BspSeedSubmodel {
                model_idx: ent.model_idx,
                origin: ent.origin,
                angles: ent.angles,
                stage: st,
                cluster: sub_cl,
            });
        }
        bsp_tree.seed_submodels = seed_submodels;

        let mut seed_props = Vec::with_capacity(parsed_ents.seed_props.len());
        for mut sp in std::mem::take(&mut parsed_ents.seed_props) {
            let mut st = bsp_tree.raw_stage_for_pos(sp.origin);
            if st == STAGE_INVALID {
                st = bsp_tree.raw_stage_for_pos([sp.origin[0], sp.origin[1], sp.origin[2] + 16.0]);
            }
            if st == STAGE_INVALID {
                st = bsp_tree.raw_stage_for_pos([sp.origin[0], sp.origin[1], sp.origin[2] - 16.0]);
            }
            if st == STAGE_SKY3D || st == STAGE_OFFMAP {
                continue;
            }
            if st == STAGE_INVALID {
                if let Some((smin, smax)) = bsp_tree.sky3d_bounds {
                    if sp.origin[0] >= smin[0] - 32.0
                        && sp.origin[0] <= smax[0] + 32.0
                        && sp.origin[1] >= smin[1] - 32.0
                        && sp.origin[1] <= smax[1] + 32.0
                        && sp.origin[2] >= smin[2] - 32.0
                        && sp.origin[2] <= smax[2] + 32.0
                    {
                        continue;
                    }
                }
                st = bsp_tree.nearest_stage_for_pos(sp.origin);
            }
            if st == STAGE_SKY3D || st == STAGE_OFFMAP {
                continue;
            }
            sp.stage = st;
            sp.cluster = bsp_tree.cluster_near_pos(sp.origin);
            seed_props.push(sp);
        }
        bsp_tree.seed_props = seed_props;

        if let Some(cb) = on_seed_models {
            let reqs = bsp_tree.collect_seed_model_requests();
            if !reqs.is_empty() {
                cb(reqs);
            }
        }
    }

    let parsed_wl = wl_out.into_inner().unwrap();
    bsp_tree.world_lights = parsed_wl.local.into();
    bsp_tree.rebuild_world_light_grid();
    if let Some((sun_int, shine_n)) = parsed_wl.skylight {
        // Exact VRAD-baked `emit_skylight` direction & linear HDR radiance from `LUMP_WORLDLIGHTS(_HDR)`!
        parsed_ents.env.sun_dir = norm3([-shine_n[0], -shine_n[1], (-shine_n[2]).max(0.08)]);
        parsed_ents.env.sun_color = sun_int;
    }
    if !parsed_ents.env.has_shadow_control {
        // Exact Valve `CClientShadowMgr::Init()` (`clientshadowmgr.cpp:1287-1289`): maps without
        // a `shadow_control` entity (e.g. `cp_hadal`) keep `(0.1, 0.1, -1.0)` & `50.0 HU` rather
        // than stretching shadows along `light_environment`'s `-sun_dir`!
        parsed_ents.env.shadow_dir = norm3([0.1, 0.1, -1.0]);
        parsed_ents.env.shadow_max_dist = 50.0;
    }
    if let Some(amb_int) = parsed_wl.skyambient {
        parsed_ents.env.ambient_color = amb_int;
    }
    let color_lut_rgba = lut_out.into_inner().unwrap().map(|(rgba, weight)| {
        parsed_ents.env.color_lut_weight = weight;
        rgba
    });
    let mdl_cache: Vec<Option<ParsedMdl>> = prop_mdls_out
        .into_iter()
        .map(|m| m.into_inner().unwrap())
        .collect();
    let prop_phy_cache: Vec<Option<Vec<([f32; 3], [f32; 3], [f32; 3])>>> = prop_phys_out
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
    crate::prof::mark("bsp.stage2_pvs_mdls_cubes_vmts", t_s2);
    let t_s3 = std::time::Instant::now();

    // =========================================================================
    // STAGE 3: Resolve Prop Materials + Decode ALL World & Prop VTFs IN PARALLEL!
    // =========================================================================

    // Deduplicated bindless texture pool (slot 0 = 4x4 white fallback)
    let mut textures: Vec<Arc<DecodedVtf>> = vec![Arc::new(DecodedVtf::solid_rgba8(
        4,
        4,
        vec![255u8; 4 * 4 * 4],
        true,
    ))];
    let mut vtf_cache: FxHashMap<String, u32> = FxHashMap::default();
    vtf_cache.reserve(1024);

    // Build `vmt_cache` map from resolved world VMTs so shared prop materials hit it directly
    let mut vmt_cache: FxHashMap<String, VmtInfo> = FxHashMap::default();
    vmt_cache.reserve(unique_world_mats.len() + 512);
    for (i, (_, lower)) in unique_world_mats.iter().enumerate() {
        vmt_cache.insert(lower.clone(), world_vmts[i].clone());
    }

    // Collect all unique static prop `(prop_type, skin, material_slot)` keys & resolve their mat paths
    let mut prop_mat_keys: Vec<(usize, i32, usize)> = Vec::new();
    let mut prop_mat_seen: FxHashMap<(usize, i32, usize), ()> = FxHashMap::default();
    prop_mat_seen.reserve(1024);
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

    // Resolve static prop material paths in parallel (fast flat-index `has_file` probes)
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
    let mut extra_vmt_seen: FxHashMap<String, ()> = FxHashMap::default();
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

    // Collect ALL unique VTF decode jobs (skybox faces + FX sprites + world + static props) into ONE
    // LPT-sorted parallel pool so even LZMA-compressed custom skyboxes & huge pak VTFs never tail!
    #[derive(Clone, Copy)]
    enum VtfJobKind {
        Srgb,
        Linear,
        RgbsHdr([f32; 3]),
    }

    let mut vtf_jobs: Vec<(String, VtfJobKind, String)> = Vec::with_capacity(1024);
    let mut vtf_queued: FxHashMap<String, ()> = FxHashMap::default();
    vtf_queued.reserve(1024);
    let mut queue_vtf = |path: &str, kind: VtfJobKind| -> String {
        let key = match kind {
            VtfJobKind::Srgb => path.to_string(),
            VtfJobKind::Linear => format!("L:{path}"),
            VtfJobKind::RgbsHdr(t) => format!("rgbs:{path}:{:.2},{:.2},{:.2}", t[0], t[1], t[2]),
        };
        if !vtf_cache.contains_key(&key) && vtf_queued.insert(key.clone(), ()).is_none() {
            vtf_jobs.push((path.to_string(), kind, key.clone()));
        }
        key
    };

    // Plan 6-face skybox VTF jobs upfront (tiny 6 VMT lookups)
    let mut sky_plan: Option<[(Option<String>, bool); 6]> = None;
    if !parsed_ents.skyname.is_empty() {
        let suffixes = ["rt", "bk", "lf", "ft", "up", "dn"];
        let clean = parsed_ents.skyname.trim().to_ascii_lowercase();
        let base_candidates: Vec<String> = if let Some(no_hdr) = clean.strip_suffix("_hdr") {
            vec![clean.clone(), no_hdr.to_string()]
        } else {
            vec![clean.clone(), format!("{clean}_hdr")]
        };
        for base in base_candidates {
            let mut face_specs: [(Option<(String, VtfJobKind)>, bool); 6] =
                std::array::from_fn(|_| (None, false));
            let mut found = 0usize;
            for (i, suf) in suffixes.iter().enumerate() {
                let mat = format!("skybox/{base}{suf}");
                let vmt = assets.resolve_vmt(&mat);
                let chosen = vmt
                    .hdr_compressed_texture
                    .as_deref()
                    .filter(|p| assets.has_file(p))
                    .map(|p| (p.to_string(), VtfJobKind::RgbsHdr(vmt.color_tint)))
                    .or_else(|| {
                        vmt.hdr_basetexture
                            .as_deref()
                            .filter(|p| assets.has_file(p))
                            .map(|p| (p.to_string(), VtfJobKind::Srgb))
                    })
                    .or_else(|| {
                        vmt.basetexture
                            .as_deref()
                            .filter(|p| assets.has_file(p))
                            .map(|p| (p.to_string(), VtfJobKind::Srgb))
                    });
                if chosen.is_some() {
                    found += 1;
                }
                face_specs[i] = (chosen, vmt.half_height_sky);
            }
            if found >= 4 {
                let keys: [(Option<String>, bool); 6] = std::array::from_fn(|i| {
                    let (ref spec, half) = face_specs[i];
                    let k = spec.as_ref().map(|(p, kind)| queue_vtf(p, *kind));
                    (k, half)
                });
                sky_plan = Some(keys);
                break;
            }
        }
    }

    // Plan 6 stock FX sprite VTF jobs upfront
    const FX_CANDIDATES: [&[&str]; 6] = [
        &["materials/effects/softglow.vtf", "materials/effects/brightglow_y.vtf"],
        &["materials/effects/largesmoke.vtf", "materials/effects/wispy_smoke.vtf"],
        &["materials/effects/fire_cloud2.vtf", "materials/effects/fireball.vtf"],
        &["materials/effects/medicbeam_curl.vtf", "materials/effects/beam_generic_2.vtf"],
        &["materials/effects/beam_generic_2.vtf", "materials/effects/beam001.vtf"],
        &["materials/effects/starflash01.vtf", "materials/effects/star001.vtf"],
    ];
    let mut fx_plan: [Option<String>; 6] = std::array::from_fn(|_| None);
    for (slot_idx, cands) in FX_CANDIDATES.iter().enumerate() {
        for &path in *cands {
            if assets.has_file(path) {
                fx_plan[slot_idx] = Some(queue_vtf(path, VtfJobKind::Srgb));
                break;
            }
        }
    }
    // Plan 5 stock TF2 world combat decal VTF jobs (`blood1..4` + `scorch1`)
    const DECAL_CANDIDATES: [&str; 5] = [
        "materials/decals/blood1.vtf",
        "materials/decals/blood2.vtf",
        "materials/decals/blood3.vtf",
        "materials/decals/blood4.vtf",
        "materials/decals/scorch1.vtf",
    ];
    let mut decal_plan: [Option<String>; 5] = std::array::from_fn(|_| None);
    for (slot_idx, &path) in DECAL_CANDIDATES.iter().enumerate() {
        if assets.has_file(path) {
            decal_plan[slot_idx] = Some(queue_vtf(path, VtfJobKind::Srgb));
        }
    }

    for vmt in &world_vmts {
        let has_albedo = vmt
            .basetexture
            .as_deref()
            .map(|p| assets.has_file(p))
            .unwrap_or(false);
        if let Some(p) = vmt.basetexture.as_deref() {
            if has_albedo {
                queue_vtf(p, VtfJobKind::Srgb);
            }
        }
        if has_albedo || vmt.is_water {
            if let Some(p) = vmt.bumpmap.as_deref() {
                if assets.has_file(p) {
                    queue_vtf(p, VtfJobKind::Linear);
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
                queue_vtf(p, VtfJobKind::Srgb);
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
                queue_vtf(p, VtfJobKind::Linear);
            }
        } else if has_albedo && !vmt.is_water && vmt.detail_blend_factor > 0.02 {
            if let Some(p) = vmt.detail.as_deref() {
                if assets.has_file(p) {
                    queue_vtf(
                        p,
                        if vmt.detail_blend_mode == 5 {
                            VtfJobKind::Srgb
                        } else {
                            VtfJobKind::Linear
                        },
                    );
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
                    queue_vtf(p, VtfJobKind::Srgb);
                }
            }
            if has_albedo {
                if let Some(p) = vmt.bumpmap.as_deref() {
                    if assets.has_file(p) {
                        queue_vtf(p, VtfJobKind::Linear);
                    }
                }
                if vmt.selfillum {
                    if let Some(p) = vmt.selfillummask.as_deref() {
                        if assets.has_file(p) {
                            queue_vtf(p, VtfJobKind::Linear);
                        }
                    }
                }
                if vmt.detail_blend_factor > 0.02 {
                    if let Some(p) = vmt.detail.as_deref() {
                        if assets.has_file(p) {
                            queue_vtf(
                                p,
                                if vmt.detail_blend_mode == 5 {
                                    VtfJobKind::Srgb
                                } else {
                                    VtfJobKind::Linear
                                },
                            );
                        }
                    }
                }
            }
        }
    }

    // LPT schedule order: decode heaviest LZMA pak VTFs / largest files first while preserving
    // deterministic texture slot assignment by original `vtf_jobs` index!
    let mut vtf_order: Vec<(usize, usize)> = vtf_jobs
        .iter()
        .enumerate()
        .map(|(i, (path, kind, _))| {
            let mut cost = assets.est_read_cost(path);
            if matches!(kind, VtfJobKind::RgbsHdr(_)) {
                cost = cost.saturating_mul(2);
            }
            (cost, i)
        })
        .collect();
    vtf_order.sort_unstable_by(|a, b| b.0.cmp(&a.0));

    // Decode ALL skybox + FX + world + prop VTFs in parallel across all worker cores!
    // When `on_world_tex_chunk` is provided, stream decoded textures to Vulkan incrementally
    // in strict prefix slot order (every ~32 MiB / 64 textures) DURING Stage 3 so the GPU
    // uploads 100% of world textures while Stage 3 & prop baking are still running!
    let mut tex_meta: Vec<(GpuTexFormat, u32, u32)> = Vec::with_capacity(vtf_jobs.len() + 1);
    tex_meta.push((textures[0].format, textures[0].width, textures[0].height));
    let mut streamed_texture_count = 0usize;
    let capture_for_cache = save_cache && cache_key.is_some();
    let mut saved_stream_textures: Vec<Arc<DecodedVtf>> = Vec::new();

    if let Some(mut tex_cb) = on_world_tex_chunk {
        struct StreamWorldTexState<F> {
            next_slot: usize,
            vtf_cache: FxHashMap<String, u32>,
            tex_meta: Vec<(GpuTexFormat, u32, u32)>,
            pending_chunk: Vec<Arc<DecodedVtf>>,
            all_saved: Vec<Arc<DecodedVtf>>,
            capture_all: bool,
            pending_bytes: usize,
            cb: F,
        }
        let seed_chunk = std::mem::take(&mut textures);
        let all_saved = if capture_for_cache {
            let mut v = Vec::with_capacity(vtf_jobs.len() + seed_chunk.len());
            v.extend(seed_chunk.iter().cloned());
            v
        } else {
            Vec::new()
        };
        let state_mtx = Mutex::new(StreamWorldTexState {
            next_slot: seed_chunk.len(),
            vtf_cache: std::mem::take(&mut vtf_cache),
            tex_meta: std::mem::take(&mut tex_meta),
            pending_bytes: seed_chunk.iter().map(|t| t.data.len()).sum(),
            pending_chunk: seed_chunk,
            all_saved,
            capture_all: capture_for_cache,
            cb: tex_cb,
        });
        if !vtf_jobs.is_empty() {
            let next_vtf = AtomicUsize::new(0);
            std::thread::scope(|s| {
                let jobs = &vtf_jobs;
                let order = &vtf_order;
                let assets_ref = &assets;
                let state_ref = &state_mtx;
                let next = &next_vtf;
                let workers = bsp_worker_threads().min(jobs.len()).max(1);
                for _ in 0..workers {
                    s.spawn(move || {
                        let mut last_crit = crate::sched::critical_active_mask();
                        let _g = crate::sched::restrict_worker_live();
                        loop {
                            let wi = next.fetch_add(1, Ordering::Relaxed);
                            if wi >= order.len() {
                                break;
                            }
                            if (wi & 15) == 0 {
                                let cur_crit = crate::sched::critical_active_mask();
                                if cur_crit != last_crit {
                                    last_crit = cur_crit;
                                    crate::sched::refresh_worker_live();
                                }
                            }
                            let i = order[wi].1;
                            let (ref path, kind, ref key) = jobs[i];
                            if let Some(bytes) = assets_ref.read_file(path) {
                                let dec = match kind {
                                    VtfJobKind::Srgb => decode_vtf(&bytes),
                                    VtfJobKind::Linear => decode_vtf_linear(&bytes),
                                    VtfJobKind::RgbsHdr(tint) => decode_vtf_rgbs_hdr(&bytes, tint),
                                };
                                if let Some(d) = dec {
                                    let d = Arc::new(d);
                                    let mut st = state_ref.lock().unwrap();
                                    if st.next_slot < MAX_WORLD_TEXTURES {
                                        let slot = st.next_slot as u32;
                                        st.next_slot += 1;
                                        st.vtf_cache.insert(key.clone(), slot);
                                        st.tex_meta.push((d.format, d.width, d.height));
                                        st.pending_bytes += d.data.len();
                                        if st.capture_all {
                                            st.all_saved.push(Arc::clone(&d));
                                        }
                                        st.pending_chunk.push(d);
                                        if st.pending_bytes >= 32 * 1024 * 1024
                                            || st.pending_chunk.len() >= 64
                                        {
                                            let chunk = std::mem::take(&mut st.pending_chunk);
                                            st.pending_bytes = 0;
                                            // Send under mutex so receiver observes strictly ordered slots!
                                            (st.cb)(chunk);
                                        }
                                    }
                                }
                            }
                        }
                    });
                }
            });
        }
        let mut st = state_mtx.into_inner().unwrap();
        if !st.pending_chunk.is_empty() {
            let chunk = std::mem::take(&mut st.pending_chunk);
            (st.cb)(chunk);
        }
        streamed_texture_count = st.next_slot;
        vtf_cache = st.vtf_cache;
        tex_meta = st.tex_meta;
        saved_stream_textures = st.all_saved;
        tex_cb = st.cb;
        drop(tex_cb);
    } else {
        let vtf_decoded_out: Vec<Mutex<Option<DecodedVtf>>> =
            (0..vtf_jobs.len()).map(|_| Mutex::new(None)).collect();
        if !vtf_jobs.is_empty() {
            let next_vtf = AtomicUsize::new(0);
            std::thread::scope(|s| {
                let jobs = &vtf_jobs;
                let order = &vtf_order;
                let assets_ref = &assets;
                let out = &vtf_decoded_out;
                let next = &next_vtf;
                let workers = bsp_worker_threads().min(jobs.len()).max(1);
                for _ in 0..workers {
                    s.spawn(move || {
                        let mut last_crit = crate::sched::critical_active_mask();
                        let _g = crate::sched::restrict_worker_live();
                        loop {
                            let wi = next.fetch_add(1, Ordering::Relaxed);
                            if wi >= order.len() {
                                break;
                            }
                            if (wi & 15) == 0 {
                                let cur_crit = crate::sched::critical_active_mask();
                                if cur_crit != last_crit {
                                    last_crit = cur_crit;
                                    crate::sched::refresh_worker_live();
                                }
                            }
                            let i = order[wi].1;
                            let (ref path, kind, _) = jobs[i];
                            if let Some(bytes) = assets_ref.read_file(path) {
                                let dec = match kind {
                                    VtfJobKind::Srgb => decode_vtf(&bytes),
                                    VtfJobKind::Linear => decode_vtf_linear(&bytes),
                                    VtfJobKind::RgbsHdr(tint) => decode_vtf_rgbs_hdr(&bytes, tint),
                                };
                                if let Some(d) = dec {
                                    *out[i].lock().unwrap() = Some(d);
                                }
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
                tex_meta.push((dec.format, dec.width, dec.height));
                textures.push(Arc::new(dec));
                vtf_cache.insert(key, slot);
            }
        }
    }

    // Bind decoded skybox & FX sprite slots into `parsed_ents.env`
    if let Some(sky_keys) = sky_plan {
        let mut ids = [0u32; 6];
        let mut scales = [1.0f32; 6];
        let mut loaded = 0usize;
        let mut any_hdr = false;
        for (i, (key_opt, half_flag)) in sky_keys.iter().enumerate() {
            if let Some(slot) = key_opt.as_deref().and_then(|k| vtf_cache.get(k).copied()) {
                ids[i] = slot;
                let (fmt, w, h) = tex_meta[slot as usize];
                if matches!(
                    fmt,
                    GpuTexFormat::Rgba16Sfloat | GpuTexFormat::B10G11R11Ufloat
                ) {
                    any_hdr = true;
                }
                let is_half = i < 4 && (*half_flag || h * 2 == w);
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
            parsed_ents.env.sky_tex_ids = ids;
            parsed_ents.env.sky_v_scale = scales;
            parsed_ents.env.has_skybox = true;
            parsed_ents.env.has_hdr_skybox = any_hdr;
        }
    }
    for (slot_idx, key_opt) in fx_plan.iter().enumerate() {
        if let Some(id) = key_opt.as_deref().and_then(|k| vtf_cache.get(k).copied()) {
            parsed_ents.env.fx_tex_ids[slot_idx] = id;
        }
    }
    for (slot_idx, key_opt) in decal_plan.iter().enumerate() {
        if let Some(id) = key_opt.as_deref().and_then(|k| vtf_cache.get(k).copied()) {
            parsed_ents.env.decal_tex_ids[slot_idx] = id;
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
        uv_xform: None,
    };
    let skip_rt = ResolvedTex {
        slot: 0,
        slot2: 0,
        tint: [1.0, 1.0, 1.0],
        alpha: 1.0,
        flags: 0,
        bucket: BucketKind::Opaque,
        skip: true,
        uv_xform: None,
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
        let bump_slot = if albedo_slot != 0 || vmt.is_water {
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
                .and_then(|p| lookup_vtf(p, vmt.detail_blend_mode != 5))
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
            // Convert VMT `$fogcolor` from sRGB to linear HDR so deep water matches Source's
            // `GammaToLinear($fogcolor)` (`shaderapidx8.cpp:5882`) instead of washing milky-bright!
            [
                vmt.color_tint[0].clamp(0.0, 1.0).powf(2.2),
                vmt.color_tint[1].clamp(0.0, 1.0).powf(2.2),
                vmt.color_tint[2].clamp(0.0, 1.0).powf(2.2),
            ]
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
        if vmt.additive {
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
            if vmt.detail_blend_mode == 5 {
                flags |= WORLD_FLAG_DETAIL_ADDITIVE | WORLD_FLAG_DETAIL_SOFT;
            } else if vmt.detail_blend_mode == 1 {
                flags |= WORLD_FLAG_DETAIL_ADDITIVE;
            } else if vmt.detail_blend_factor < 0.70 {
                flags |= WORLD_FLAG_DETAIL_SOFT;
            }
        }

        let alpha = if vmt.is_water {
            // Compute authentic shallow-pond vs deep-water opacity from `$waterdepth` and
            // `$fogstart..$fogend` (e.g. `koth_suijin` `water_well` depth=72, fogend=300 => ~0.24
            // so the pond floor & lily pads show clearly through shallow water!).
            if let Some(depth) = vmt.water_depth {
                let fs = vmt.water_fog_start.unwrap_or(0.0);
                let fe = vmt.water_fog_end.unwrap_or(300.0).max(fs + 16.0);
                ((depth - fs) / (fe - fs)).clamp(0.14, 1.0)
            } else {
                let fs = vmt.water_fog_start.unwrap_or(0.0);
                let fe = vmt.water_fog_end.unwrap_or(300.0).max(fs + 16.0);
                if fe >= 250.0 {
                    0.28
                } else {
                    // Murky deep ocean/canal water (`$fogend <= 120`, e.g. `water_sawmill` `$fogend 100`)
                    // saturates to 100% opaque well above typical 160..256 HU seafloors (`WaterCheap_ps2x.fxc:126`),
                    // preventing underwater terrain from bleeding through playable-world ocean brushes.
                    ((160.0 - fs) / (fe - fs)).clamp(0.52, 1.0)
                }
            }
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
        } else if vmt.nocull || vmt.alphatest {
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
            uv_xform: vmt.base_tex_transform,
        };
    }

    // Build static prop `skin_mat_cache` from pre-decoded VTFs
    let mut prop_mat_map: FxHashMap<(usize, i32, usize), PropMatResolved> = FxHashMap::default();
    prop_mat_map.reserve(prop_mat_keys.len());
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
                        .and_then(|p| lookup_vtf(p, vmt.detail_blend_mode != 5))
                        .unwrap_or(0)
                } else {
                    0
                };
                let selfillum_mask_slot = if albedo_slot != 0 && vmt.selfillum {
                    vmt.selfillummask
                        .as_deref()
                        .and_then(|p| lookup_vtf(p, true))
                        .unwrap_or(0)
                } else {
                    0
                };
                let slot = (albedo_slot & 0xFFFF) | ((bump_slot & 0xFFFF) << 16);
                let detail_pack =
                    (selfillum_mask_slot & 0xFFFF) | pack_detail_hi16(detail_slot, vmt.detail_scale);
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
                if vmt.translucent || vmt.additive || vmt.is_refract {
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
                    if vmt.detail_blend_mode == 5 {
                        flags |= WORLD_FLAG_DETAIL_ADDITIVE | WORLD_FLAG_DETAIL_SOFT;
                    } else if vmt.detail_blend_mode == 1 {
                        flags |= WORLD_FLAG_DETAIL_ADDITIVE;
                    } else if vmt.detail_blend_factor < 0.70 {
                        flags |= WORLD_FLAG_DETAIL_SOFT;
                    }
                }
                let bucket = if vmt.translucent || vmt.additive || vmt.is_refract {
                    BucketKind::Translucent
                } else if vmt.nocull || vmt.alphatest {
                    BucketKind::NoCull
                } else {
                    BucketKind::Opaque
                };
                let prop_alpha = if vmt.is_refract && albedo_slot == 0 {
                    0.30
                } else {
                    vmt.alpha
                };
                PropMatResolved {
                    slot,
                    detail_pack,
                    tint: vmt.color_tint,
                    alpha: prop_alpha,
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

    // Exact Valve Source Engine HDR_TYPE_FLOAT (`mat_hdr_level 2`, `shaderapidx8.cpp:13128`,
    // `cmatlightmaps.cpp:1620`): `GetLightMapScaleFactor() == 1.0`, `LightmapBitsToPixelWriter_HDRF`
    // writes `1.0 * TexLightToLinear(r, exp)`! SDR-only maps without HDR lighting use `1.8`.
    let lm_scale = if is_hdr_lighting { 1.0 } else { 1.8 };
    parsed_ents.env.lm_scale = lm_scale;
    bsp_tree.lm_scale = lm_scale;
    bsp_tree.prop_lighting_origins = parsed_ents.prop_lighting_origins;
    // Clip static `point_spotlight` volumetric cones once against BSP walls/floors at load time
    let mut clipped_spots = parsed_ents.map_spotlights;
    for sp in &mut clipped_spots {
        let p0 = [
            sp.origin[0] + sp.dir[0] * 4.0,
            sp.origin[1] + sp.dir[1] * 4.0,
            sp.origin[2] + sp.dir[2] * 4.0,
        ];
        if let Some((frac, _)) = bsp_tree.trace_brush_ray(p0, sp.end) {
            if frac > 0.02 && frac < 1.0 {
                sp.end = [
                    p0[0] + (sp.end[0] - p0[0]) * frac,
                    p0[1] + (sp.end[1] - p0[1]) * frac,
                    p0[2] + (sp.end[2] - p0[2]) * frac,
                ];
            }
        }
    }
    bsp_tree.map_spotlights = clipped_spots;
    bsp_tree.map_light_glows = parsed_ents.map_light_glows;

    // Join async `LUMP_LEAF_AMBIENT_LIGHTING_HDR` (launched at t=0, already done by now!)
    // and attach directly onto `bsp_tree` for both static props/overlays and runtime entity lighting.
    if let Some(la) = leaf_ambient_handle.and_then(|h| h.join().ok()) {
        bsp_tree.leaf_ambient_idx = la.leaf_idx;
        bsp_tree.leaf_ambient_samples = la.samples.into();
    }

    // Bake static props IN PARALLEL right now — BEFORE joining `lighting_handle`!
    // Static props only use `.vhv` + `leaf_ambient` + `world_lights` (never `LUMP_LIGHTING_HDR`),
    // so baking them here completely overlaps with `LUMP_LIGHTING_HDR`'s background LZMA thread!
    crate::sched::refresh_worker_live();
    let n_threads = bsp_worker_threads();
    let t_props = std::time::Instant::now();
    crate::prof::mark("bsp.stage3_sky_prop_vmts_vtfs", t_s3);
    let prop_chunks = if let Some(ref sprp) = parsed_sprp {
        bake_static_props_chunks(
            sprp,
            &mdl_cache,
            &prop_mat_map,
            &assets,
            &bsp_tree,
            &parsed_ents.env,
            is_hdr_lighting,
            lm_scale,
            num_stages.max(1),
            n_threads,
        )
    } else {
        Vec::new()
    };

    crate::prof::mark("bsp.bake_static_props", t_props);

    // =========================================================================
    // STAGE 4: Height-sorted Lightmap Layout + ALL Brush/Disp/Overlay/Prop Geometry & Index Packing!
    // Runs COMPLETELY BEFORE `lighting_handle.join()`, overlapping 100% of geometry work (35-100 ms)
    // with `LUMP_LIGHTING_HDR`'s background LZMA thread!
    // =========================================================================
    let t_geom = std::time::Instant::now();

    let mut resolve_texdata = |td_idx: i32| -> ResolvedTex {
        texdata_resolved
            .get(td_idx as usize)
            .copied()
            .unwrap_or(default_rt)
    };

    // Collect unique rendered lightmap patch requests from faces (deduplicating brush_entities vs submodels!)
    let mut lm_reqs: Vec<LmPatchReq> = Vec::with_capacity(faces.len());
    let mut lm_seen = vec![false; faces.len()];
    let mut push_lm_req = |fi: usize, require_no_disp: bool| {
        if fi >= faces.len() || lm_seen[fi] {
            return;
        }
        let face = faces[fi];
        if (require_no_disp && face.dispinfo >= 0) || face.numedges < 3 || face.lightofs < 0 {
            return;
        }
        let Some(ti) = texinfos.get(face.texinfo as usize) else {
            return;
        };
        if (ti.flags & (SKY_SURF_MASK | SKIP_SURF_MASK)) != 0 {
            return;
        }
        if texdatas.get(ti.texdata as usize).is_none() || resolve_texdata(ti.texdata).skip {
            return;
        }
        let lw = (face.lm_size[0] + 1).max(0) as u32;
        let lh = (face.lm_size[1] + 1).max(0) as u32;
        if lw == 0 || lh == 0 || lw > 256 || lh > 256 {
            return;
        }
        let start = face.lightofs as usize;
        if start + (lw as usize) * (lh as usize) * 4 > expected_lighting_len {
            return;
        }
        lm_seen[fi] = true;
        lm_reqs.push(LmPatchReq {
            face_idx: fi as u32,
            start: start as u32,
            lw: lw as u16,
            lh: lh as u16,
            has_bumplight: (ti.flags & SURF_BUMPLIGHT) != 0,
        });
    };
    for fi in world_face_range.clone() {
        push_lm_req(fi, true);
    }
    for ent in &parsed_ents.brush_entities {
        if let Some(bm) = bsp_models.get(ent.model_idx) {
            let end = (bm.first_face + bm.num_faces).min(faces.len());
            for fi in bm.first_face..end {
                push_lm_req(fi, true);
            }
        }
    }
    for bm in bsp_models.iter().skip(1) {
        let end = (bm.first_face + bm.num_faces).min(faces.len());
        for fi in bm.first_face..end {
            push_lm_req(fi, true);
        }
    }
    for disp in &dispinfos {
        if (2..=4).contains(&disp.power) {
            let fi = disp.map_face as usize;
            if let Some(&face) = faces.get(fi) {
                if face.numedges == 4 {
                    push_lm_req(fi, false);
                }
            }
        }
    }
    drop(push_lm_req);

    let lm_layout = LightmapLayout::pack_layout(4096, 4096, faces.len(), &lm_reqs);
    let final_lm_h = lm_layout.height;
    let fallback_lm_uv = [2.0 / lm_layout.width as f32, 2.0 / final_lm_h as f32];

    let total_prop_verts: usize = prop_chunks.iter().map(|c| c.vertices.len()).sum();
    let mut vertices: Vec<WorldVertex> = Vec::with_capacity(faces.len() * 6 + total_prop_verts);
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
    let mut emit_brush_face_into = |fi: usize,
                                    face: Face,
                                    rot: Option<[[f32; 3]; 3]>,
                                    offset: [f32; 3],
                                    st: i16,
                                    out_opaque: &mut Vec<u32>,
                                    out_nocull: &mut Vec<u32>,
                                    out_translucent: &mut Vec<u32>| {
        if face.dispinfo >= 0 || face.numedges < 3 {
            return;
        }
        let Some(ti) = texinfos.get(face.texinfo as usize) else {
            return;
        };

        // Matching Source Engine (`gl_rsurf.cpp`), `SURF_SKY` / `SURF_SKY2D` faces are sky
        // visibility portals and are NEVER rasterized into world or depth geometry.
        if (ti.flags & (SKY_SURF_MASK | SKIP_SURF_MASK)) != 0 {
            return;
        }
        let Some(td) = texdatas.get(ti.texdata as usize) else {
            return;
        };
        let rt = resolve_texdata(ti.texdata);
        if rt.skip {
            return;
        }

        // In Source VBSP (`writebsp.cpp:462-464`), `df->planenum = f->planenum` already selects
        // the oriented plane whose normal points outward (`gl_rsurf.cpp:2532`); `face.side` is
        // only `planenum & 1` relative to the parent BSP node's even splitting plane.
        let normal = planes
            .get(face.planenum as usize)
            .map(|p| p.normal)
            .unwrap_or([0.0, 0.0, 1.0]);
        let world_normal = if let Some(m) = rot {
            norm3(mul_mat3(m, normal))
        } else {
            normal
        };

        let lw = (face.lm_size[0] + 1).max(0) as u32;
        let lh = (face.lm_size[1] + 1).max(0) as u32;
        let lm_rect = lm_layout.face_rects.get(fi).copied().flatten();
        let alpha16 = (rt.alpha.clamp(0.0, 1.0) * 65535.0).round() as u32;
        let mut brush_flags = rt.flags & !WORLD_FLAG_BLEND_MODULATE;
        if (ti.flags & SURF_BUMPLIGHT) == 0 {
            brush_flags &= !WORLD_FLAG_SSBUMP;
        }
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

            let u0 = dot4(local_pos, ti.tex_vecs[0]) / td.width as f32;
            let v0 = dot4(local_pos, ti.tex_vecs[1]) / td.height as f32;
            let [u, v] = if let Some(m) = rt.uv_xform {
                [m[0] * u0 + m[1] * v0 + m[2], m[3] * u0 + m[4] * v0 + m[5]]
            } else {
                [u0, v0]
            };

            let lm_uv = if let Some((u0, v0, us, vs)) = lm_rect {
                let lu =
                    (dot4(local_pos, ti.lm_vecs[0]) - face.lm_mins[0] as f32 + 0.5) / lw as f32;
                let lv =
                    (dot4(local_pos, ti.lm_vecs[1]) - face.lm_mins[1] as f32 + 0.5) / lh as f32;
                [u0 + lu.clamp(0.0, 1.0) * us, v0 + lv.clamp(0.0, 1.0) * vs]
            } else {
                fallback_lm_uv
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
        if st == STAGE_OFFMAP {
            continue;
        }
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
            fi,
            faces[fi],
            None,
            [0.0; 3],
            st,
            &mut b.opaque,
            &mut b.nocull,
            &mut b.translucent,
        );
    }

    // 2. Static brush entities (`func_brush`, `func_illusionary`, `func_wall`, `func_breakable`)
    let sb_len = stage_buckets.len();
    for ent in &parsed_ents.brush_entities {
        let Some(bm) = bsp_models.get(ent.model_idx) else {
            continue;
        };
        let rot = if ent.angles == [0.0; 3] {
            None
        } else {
            Some(angle_matrix(ent.angles))
        };
        let (bmin, bmax) = if let Some(m) = rot {
            let mut mn = [f32::MAX; 3];
            let mut mx = [f32::MIN; 3];
            for cx in [bm.mins[0], bm.maxs[0]] {
                for cy in [bm.mins[1], bm.maxs[1]] {
                    for cz in [bm.mins[2], bm.maxs[2]] {
                        let rp = mul_mat3(m, [cx, cy, cz]);
                        for k in 0..3 {
                            let w = rp[k] + ent.origin[k];
                            mn[k] = mn[k].min(w);
                            mx[k] = mx[k].max(w);
                        }
                    }
                }
            }
            (mn, mx)
        } else {
            (
                [
                    bm.mins[0] + ent.origin[0],
                    bm.mins[1] + ent.origin[1],
                    bm.mins[2] + ent.origin[2],
                ],
                [
                    bm.maxs[0] + ent.origin[0],
                    bm.maxs[1] + ent.origin[1],
                    bm.maxs[2] + ent.origin[2],
                ],
            )
        };
        let center = [
            0.5 * (bmin[0] + bmax[0]),
            0.5 * (bmin[1] + bmax[1]),
            0.5 * (bmin[2] + bmax[2]),
        ];
        let mut st = bsp_tree.stage_for_aabb(
            [bmin[0] - 8.0, bmin[1] - 8.0, bmin[2] - 8.0],
            [bmax[0] + 8.0, bmax[1] + 8.0, bmax[2] + 8.0],
            sb_len,
        );
        if st == STAGE_INVALID {
            st = bsp_tree.nearest_stage_for_pos(center);
        }
        if st == STAGE_OFFMAP {
            continue;
        }
        let b = if st == STAGE_SKY3D {
            &mut sky3d_buckets
        } else {
            &mut stage_buckets[(st as usize).min(sb_len - 1)]
        };
        let end = (bm.first_face + bm.num_faces).min(faces.len());
        for fi in bm.first_face..end {
            emit_brush_face_into(
                fi,
                faces[fi],
                rot,
                ent.origin,
                st,
                &mut b.opaque,
                &mut b.nocull,
                &mut b.translucent,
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
                fi,
                faces[fi],
                None,
                [0.0; 3],
                STAGE_SKY3D, // don't affect playable bounds
                &mut op,
                &mut nc,
                &mut tr,
            );
        }
        submodel_buckets.push((op, nc, tr));
    }
    drop(emit_brush_face_into);

    // 3. Displacement terrain surfaces with 2-texture `WorldVertexTransition` alpha blending!
    // Reuse scratch buffers across all displacements (eliminating ~10,000 small heap allocations!)
    let mut grid_pos: Vec<[f32; 3]> = Vec::with_capacity(17 * 17);
    let mut grid_uv: Vec<[f32; 2]> = Vec::with_capacity(17 * 17);
    let mut grid_lm: Vec<[f32; 2]> = Vec::with_capacity(17 * 17);
    let mut grid_alpha: Vec<f32> = Vec::with_capacity(17 * 17);
    let mut grid_n: Vec<[f32; 3]> = Vec::with_capacity(17 * 17);
    // Map `map_face -> (base_v, side)` so `bake_overlays` can clip terrain overlays directly
    // onto the actual displaced triangles with exact displaced positions, normals, & HDR lightmaps!
    let mut disp_face_mesh: FxHashMap<usize, (u32, usize)> = FxHashMap::default();
    disp_face_mesh.reserve(dispinfos.len());
    let mut coll_tris_acc: Vec<CollTri> = Vec::with_capacity(dispinfos.len() * 64);

    for disp in &dispinfos {
        if !(2..=4).contains(&disp.power) {
            continue;
        }
        let disp_fi = disp.map_face as usize;
        let Some(&face) = faces.get(disp_fi) else {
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
        let grid_len = side * side;
        let v_start = disp.disp_vert_start as usize;
        if v_start + grid_len > disp_verts.len() {
            continue;
        }

        let lw = (face.lm_size[0] + 1).max(0) as u32;
        let lh = (face.lm_size[1] + 1).max(0) as u32;
        let lm_rect = lm_layout.face_rects.get(disp_fi).copied().flatten();

        grid_pos.clear();
        grid_uv.clear();
        grid_lm.clear();
        grid_alpha.clear();
        let inv = 1.0 / (side - 1) as f32;

        let mut disp_min = [f32::MAX; 3];
        let mut disp_max = [f32::MIN; 3];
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
                for k in 0..3 {
                    disp_min[k] = disp_min[k].min(pos[k]);
                    disp_max[k] = disp_max[k].max(pos[k]);
                }
                grid_pos.push(pos);
                grid_alpha.push(dv.alpha);
                let u0 = dot4(base_p, ti.tex_vecs[0]) / td.width as f32;
                let v0 = dot4(base_p, ti.tex_vecs[1]) / td.height as f32;
                let uv = if let Some(m) = rt.uv_xform {
                    [m[0] * u0 + m[1] * v0 + m[2], m[3] * u0 + m[4] * v0 + m[5]]
                } else {
                    [u0, v0]
                };
                grid_uv.push(uv);
                grid_lm.push(if let Some((u0, v0, us, vs)) = lm_rect {
                    [
                        u0 + ((0.5 + u_frac * (lw - 1) as f32) / lw as f32) * us,
                        v0 + ((0.5 + v_frac * (lh - 1) as f32) / lh as f32) * vs,
                    ]
                } else {
                    fallback_lm_uv
                });
            }
        }

        grid_n.clear();
        for row in 0..side {
            for col in 0..side {
                let p_l = grid_pos[row * side + col.saturating_sub(1)];
                let p_r = grid_pos[row * side + (col + 1).min(side - 1)];
                let p_d = grid_pos[row.saturating_sub(1) * side + col];
                let p_u = grid_pos[(row + 1).min(side - 1) * side + col];
                let tx = sub3(p_r, p_l);
                let ty = sub3(p_u, p_d);
                // Source BSP displacement corners `(c0..c3)` wind clockwise from the front face,
                // so `tx` (c0->c3) x `ty` (c0->c1) yields the outward-facing geometric normal!
                grid_n.push(norm3(cross3(tx, ty)));
            }
        }

        // Determine PVS stage of this displacement via exact BSP AABB leaf voting
        // (matching Source Engine leaf linkage — VBSP omits displacement faces from LUMP_LEAFFACES,
        // and single-center probing fails whenever a cliff center dips into its sealing brush!).
        let mut st = face_stage
            .get(disp.map_face as usize)
            .copied()
            .unwrap_or(STAGE_INVALID);
        if st == STAGE_INVALID {
            st = bsp_tree.stage_for_aabb(
                [disp_min[0] - 8.0, disp_min[1] - 8.0, disp_min[2] - 8.0],
                [disp_max[0] + 8.0, disp_max[1] + 8.0, disp_max[2] + 8.0],
                sb_len,
            );
        }
        if st == STAGE_INVALID {
            let center = [
                0.5 * (disp_min[0] + disp_max[0]),
                0.5 * (disp_min[1] + disp_max[1]),
                0.5 * (disp_min[2] + disp_max[2]),
            ];
            st = bsp_tree.nearest_stage_for_pos(center);
        }
        if st == STAGE_OFFMAP {
            continue;
        }
        for &p in &grid_pos {
            update_bounds(p, st);
        }

        let base_v = vertices.len() as u32;
        disp_face_mesh.insert(disp_fi, (base_v, side));
        let disp_flags = if (ti.flags & SURF_BUMPLIGHT) == 0 {
            rt.flags & !WORLD_FLAG_SSBUMP
        } else {
            rt.flags
        };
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
                blend_flags: disp_flags | (a16 & 0xffff),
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
                if st != STAGE_SKY3D {
                    let p00 = grid_pos[row * side + col];
                    let p10 = grid_pos[row * side + col + 1];
                    let p01 = grid_pos[(row + 1) * side + col];
                    let p11 = grid_pos[(row + 1) * side + col + 1];
                    let n_ref = grid_n[row * side + col];
                    let mut push_disp_tri = |a: [f32; 3], b: [f32; 3], c: [f32; 3]| {
                        let raw_n = cross3(sub3(b, a), sub3(c, a));
                        let len = (raw_n[0] * raw_n[0] + raw_n[1] * raw_n[1] + raw_n[2] * raw_n[2]).sqrt();
                        if len > 1e-4 {
                            let inv_l = 1.0 / len;
                            let mut n = [raw_n[0] * inv_l, raw_n[1] * inv_l, raw_n[2] * inv_l];
                            if dot3(n, n_ref) < 0.0 {
                                n = [-n[0], -n[1], -n[2]];
                            }
                            coll_tris_acc.push(CollTri {
                                v0: a,
                                v1: b,
                                v2: c,
                                normal: n,
                                one_sided: true,
                            });
                        }
                    };
                    if ((row + col) & 1) == 0 {
                        push_disp_tri(p00, p10, p01);
                        push_disp_tri(p10, p11, p01);
                    } else {
                        push_disp_tri(p00, p11, p01);
                        push_disp_tri(p00, p10, p11);
                    }
                }
            }
        }
        disp_faces += 1;
    }

    // Build static collision grid from playable displacement triangles + solid static prop `.phy` hulls!
    if let Some(ref sprp) = parsed_sprp {
        let mut bbox_cache: Vec<Option<([f32; 3], [f32; 3])>> = vec![None; sprp.dict_names.len()];
        for inst in &sprp.instances {
            if inst.solid != 6 && inst.solid != 2 {
                continue;
            }
            let mut prop_stage = STAGE_INVALID;
            for li in 0..inst.p_leaf_cnt.min(64) {
                if let Some(&leaf_id) = sprp.prop_leaves.get(inst.first_leaf + li) {
                    if let Some(&st) = bsp_tree.leaf_stage.get(leaf_id as usize) {
                        if st != STAGE_INVALID {
                            prop_stage = st;
                            break;
                        }
                    }
                }
            }
            if prop_stage == STAGE_INVALID {
                prop_stage = bsp_tree.raw_stage_for_pos(inst.origin);
            }
            if prop_stage == STAGE_SKY3D || prop_stage == STAGE_OFFMAP {
                continue;
            }
            let rot = angle_matrix(inst.angles);
            let sc = inst.uniform_scale;
            let xform = |p: [f32; 3]| -> [f32; 3] {
                let r = mul_mat3(rot, p);
                [
                    r[0] * sc + inst.origin[0],
                    r[1] * sc + inst.origin[1],
                    r[2] * sc + inst.origin[2],
                ]
            };
            if let Some(Some(local_tris)) = prop_phy_cache.get(inst.prop_type) {
                for &(a, b, c) in local_tris {
                    let wa = xform(a);
                    let wb = xform(b);
                    let wc = xform(c);
                    let raw_n = cross3(sub3(wb, wa), sub3(wc, wa));
                    let len = (raw_n[0] * raw_n[0] + raw_n[1] * raw_n[1] + raw_n[2] * raw_n[2]).sqrt();
                    if len > 1e-4 {
                        let inv_l = 1.0 / len;
                        coll_tris_acc.push(CollTri {
                            v0: wa,
                            v1: wb,
                            v2: wc,
                            normal: [raw_n[0] * inv_l, raw_n[1] * inv_l, raw_n[2] * inv_l],
                            one_sided: false,
                        });
                    }
                }
            } else if inst.solid == 2 {
                let bb = bbox_cache[inst.prop_type].get_or_insert_with(|| {
                    if let Some(Some(m)) = mdl_cache.get(inst.prop_type) {
                        let mut mn = [f32::MAX; 3];
                        let mut mx = [f32::MIN; 3];
                        for v in &m.vertices {
                            for k in 0..3 {
                                mn[k] = mn[k].min(v.pos[k]);
                                mx[k] = mx[k].max(v.pos[k]);
                            }
                        }
                        if mn[0] < mx[0] {
                            return (mn, mx);
                        }
                    }
                    ([0.0; 3], [0.0; 3])
                });
                let (mn, mx) = *bb;
                if mx[0] - mn[0] > 2.0 && mx[1] - mn[1] > 2.0 && mx[2] - mn[2] > 2.0 {
                    let c = [
                        xform([mn[0], mn[1], mn[2]]),
                        xform([mx[0], mn[1], mn[2]]),
                        xform([mx[0], mx[1], mn[2]]),
                        xform([mn[0], mx[1], mn[2]]),
                        xform([mn[0], mn[1], mx[2]]),
                        xform([mx[0], mn[1], mx[2]]),
                        xform([mx[0], mx[1], mx[2]]),
                        xform([mn[0], mx[1], mx[2]]),
                    ];
                    const BOX_QUADS: [[usize; 4]; 6] = [
                        [0, 3, 2, 1], // -Z
                        [4, 5, 6, 7], // +Z
                        [0, 1, 5, 4], // -Y
                        [2, 3, 7, 6], // +Y
                        [0, 4, 7, 3], // -X
                        [1, 2, 6, 5], // +X
                    ];
                    for q in BOX_QUADS {
                        for (i0, i1, i2) in [(q[0], q[1], q[2]), (q[0], q[2], q[3])] {
                            let wa = c[i0];
                            let wb = c[i1];
                            let wc = c[i2];
                            let raw_n = cross3(sub3(wb, wa), sub3(wc, wa));
                            let len = (raw_n[0] * raw_n[0] + raw_n[1] * raw_n[1] + raw_n[2] * raw_n[2]).sqrt();
                            if len > 1e-4 {
                                let inv_l = 1.0 / len;
                                coll_tris_acc.push(CollTri {
                                    v0: wa,
                                    v1: wb,
                                    v2: wc,
                                    normal: [raw_n[0] * inv_l, raw_n[1] * inv_l, raw_n[2] * inv_l],
                                    one_sided: false,
                                });
                            }
                        }
                    }
                }
            }
        }
    }
    bsp_tree.coll_tris = CollTriGrid::build(coll_tris_acc);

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
        &disp_face_mesh,
        &lm_layout,
        &bsp_tree,
        &parsed_ents.env,
        &mut resolve_texdata,
        &mut vertices,
        &mut stage_buckets,
        &mut sky3d_buckets,
    );

    // 4b. Bake static `move_rope` / `keyframe_rope` overhead cables & catenary wires!
    if !parsed_ents.map_ropes.is_empty() {
        bake_ropes(
            &parsed_ents.map_ropes,
            &bsp_tree,
            &parsed_ents.env,
            &mut vertices,
            &mut stage_buckets,
            &mut sky3d_buckets,
        );
    }

    // 5. Append pre-baked Static Prop vertices + pack ALL stage/sky3d/submodel indices IN PARALLEL!
    //    Writing 150-230 MiB of static-prop vertices & 30-40 MiB of indices across worker threads
    //    parallelizes both Linux minor page faults and DDR5 write bandwidth (40-50 ms -> ~8-12 ms!).
    crate::sched::refresh_worker_live();
    let merge_threads = bsp_worker_threads();
    let brush_vert_len = vertices.len();
    let mut prop_v_offs: Vec<u32> = Vec::with_capacity(prop_chunks.len());
    let mut static_props = 0usize;
    {
        let mut cur_v = brush_vert_len as u32;
        for ch in &prop_chunks {
            prop_v_offs.push(cur_v);
            cur_v += ch.vertices.len() as u32;
            static_props += ch.baked_count;
        }
    }

    let mut total_indices = 0usize;
    for b in &stage_buckets {
        total_indices += b.opaque.len() + b.nocull.len() + b.overlays.len() + b.translucent.len();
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

    // 6. Plan exact contiguous IndexRange layout and copy ALL vertices + indices in parallel!
    let mut indices: Vec<u32> = Vec::with_capacity(total_indices);

    // Index copy plan: `(src_slice, v_off)` in exact contiguous destination order
    let mut idx_plan: Vec<(&[u32], u32)> = Vec::with_capacity(
        stage_buckets.len() * (4 + prop_chunks.len() * 3) + submodel_buckets.len() * 3 + 32,
    );
    let mut idx_cursor = 0usize;
    fn plan_slice<'a>(
        idx_plan: &mut Vec<(&'a [u32], u32)>,
        idx_cursor: &mut usize,
        src: &'a [u32],
        v_off: u32,
    ) -> IndexRange {
        let first = *idx_cursor as u32;
        if !src.is_empty() {
            idx_plan.push((src, v_off));
            *idx_cursor += src.len();
        }
        IndexRange {
            first_index: first,
            index_count: src.len() as u32,
        }
    }

    let mut stages = Vec::with_capacity(stage_buckets.len());
    for (si, b) in stage_buckets.iter().enumerate() {
        let first_op = idx_cursor as u32;
        plan_slice(&mut idx_plan, &mut idx_cursor, &b.opaque, 0);
        for (ch, &off) in prop_chunks.iter().zip(prop_v_offs.iter()) {
            plan_slice(&mut idx_plan, &mut idx_cursor, &ch.stage_buckets[si].opaque, off);
        }
        let opaque = IndexRange {
            first_index: first_op,
            index_count: (idx_cursor as u32) - first_op,
        };

        let first_nc = idx_cursor as u32;
        plan_slice(&mut idx_plan, &mut idx_cursor, &b.nocull, 0);
        for (ch, &off) in prop_chunks.iter().zip(prop_v_offs.iter()) {
            plan_slice(&mut idx_plan, &mut idx_cursor, &ch.stage_buckets[si].nocull, off);
        }
        let nocull = IndexRange {
            first_index: first_nc,
            index_count: (idx_cursor as u32) - first_nc,
        };

        let overlays = plan_slice(&mut idx_plan, &mut idx_cursor, &b.overlays, 0);

        let first_tr = idx_cursor as u32;
        plan_slice(&mut idx_plan, &mut idx_cursor, &b.translucent, 0);
        for (ch, &off) in prop_chunks.iter().zip(prop_v_offs.iter()) {
            plan_slice(
                &mut idx_plan,
                &mut idx_cursor,
                &ch.stage_buckets[si].translucent,
                off,
            );
        }
        let translucent = IndexRange {
            first_index: first_tr,
            index_count: (idx_cursor as u32) - first_tr,
        };

        stages.push(StageRanges {
            opaque,
            nocull,
            overlays,
            translucent,
        });
    }

    let sky3d = {
        let first_op = idx_cursor as u32;
        plan_slice(&mut idx_plan, &mut idx_cursor, &sky3d_buckets.opaque, 0);
        for (ch, &off) in prop_chunks.iter().zip(prop_v_offs.iter()) {
            plan_slice(&mut idx_plan, &mut idx_cursor, &ch.sky3d_buckets.opaque, off);
        }
        let opaque = IndexRange {
            first_index: first_op,
            index_count: (idx_cursor as u32) - first_op,
        };

        let first_nc = idx_cursor as u32;
        plan_slice(&mut idx_plan, &mut idx_cursor, &sky3d_buckets.nocull, 0);
        for (ch, &off) in prop_chunks.iter().zip(prop_v_offs.iter()) {
            plan_slice(&mut idx_plan, &mut idx_cursor, &ch.sky3d_buckets.nocull, off);
        }
        let nocull = IndexRange {
            first_index: first_nc,
            index_count: (idx_cursor as u32) - first_nc,
        };

        let overlays = plan_slice(&mut idx_plan, &mut idx_cursor, &sky3d_buckets.overlays, 0);

        let first_tr = idx_cursor as u32;
        plan_slice(&mut idx_plan, &mut idx_cursor, &sky3d_buckets.translucent, 0);
        for (ch, &off) in prop_chunks.iter().zip(prop_v_offs.iter()) {
            plan_slice(
                &mut idx_plan,
                &mut idx_cursor,
                &ch.sky3d_buckets.translucent,
                off,
            );
        }
        let translucent = IndexRange {
            first_index: first_tr,
            index_count: (idx_cursor as u32) - first_tr,
        };

        StageRanges {
            opaque,
            nocull,
            overlays,
            translucent,
        }
    };

    let mut submodels = Vec::with_capacity(submodel_buckets.len());
    for (op, nc, tr) in &submodel_buckets {
        let mut mn = [f32::MAX; 3];
        let mut mx = [f32::MIN; 3];
        let mut any_v = false;
        for slice in [op.as_slice(), nc.as_slice(), tr.as_slice()] {
            for &vi in slice {
                if let Some(v) = vertices.get(vi as usize) {
                    any_v = true;
                    for k in 0..3 {
                        mn[k] = mn[k].min(v.pos[k]);
                        mx[k] = mx[k].max(v.pos[k]);
                    }
                }
            }
        }
        let (bound_center, bound_radius) = if any_v {
            let c = [
                0.5 * (mn[0] + mx[0]),
                0.5 * (mn[1] + mx[1]),
                0.5 * (mn[2] + mx[2]),
            ];
            let hx = 0.5 * (mx[0] - mn[0]);
            let hy = 0.5 * (mx[1] - mn[1]);
            let hz = 0.5 * (mx[2] - mn[2]);
            (c, (hx * hx + hy * hy + hz * hz).sqrt() + 8.0)
        } else {
            ([0.0; 3], 0.0)
        };
        submodels.push(SubmodelRanges {
            opaque: plan_slice(&mut idx_plan, &mut idx_cursor, op, 0),
            nocull: plan_slice(&mut idx_plan, &mut idx_cursor, nc, 0),
            translucent: plan_slice(&mut idx_plan, &mut idx_cursor, tr, 0),
            bound_center,
            bound_radius,
        });
    }
    debug_assert_eq!(idx_cursor, total_indices);

    // Parallel fill of uninitialized prop-vertex tail & index buffer via disjoint `split_at_mut`!
    vertices.reserve_exact(total_prop_verts);
    let v_tail = &mut vertices.spare_capacity_mut()[..total_prop_verts];
    let i_tail = &mut indices.spare_capacity_mut()[..total_indices];

    let mut v_jobs: Vec<(&mut [std::mem::MaybeUninit<WorldVertex>], &[WorldVertex])> =
        Vec::with_capacity(prop_chunks.len());
    {
        let mut rem = v_tail;
        for ch in &prop_chunks {
            let n = ch.vertices.len();
            if n > 0 {
                let (head, tail) = rem.split_at_mut(n);
                v_jobs.push((head, &ch.vertices));
                rem = tail;
            }
        }
    }

    let mut i_jobs: Vec<(&mut [std::mem::MaybeUninit<u32>], &[u32], u32)> =
        Vec::with_capacity(idx_plan.len());
    {
        let mut rem = i_tail;
        for &(src, v_off) in &idx_plan {
            let n = src.len();
            let (head, tail) = rem.split_at_mut(n);
            i_jobs.push((head, src, v_off));
            rem = tail;
        }
    }

    if merge_threads <= 1 || (total_prop_verts < 16_384 && total_indices < 65_536) {
        for (dst, src) in v_jobs {
            dst.write_copy_of_slice(src);
        }
        for (dst, src, v_off) in i_jobs {
            if v_off == 0 {
                dst.write_copy_of_slice(src);
            } else {
                for (d, &s) in dst.iter_mut().zip(src.iter()) {
                    d.write(s + v_off);
                }
            }
        }
    } else {
        let v_slots: Vec<Mutex<Option<(&mut [std::mem::MaybeUninit<WorldVertex>], &[WorldVertex])>>> =
            v_jobs.into_iter().map(|j| Mutex::new(Some(j))).collect();
        let i_slots: Vec<Mutex<Option<(&mut [std::mem::MaybeUninit<u32>], &[u32], u32)>>> =
            i_jobs.into_iter().map(|j| Mutex::new(Some(j))).collect();
        let next_v = AtomicUsize::new(0);
        let next_i = AtomicUsize::new(0);
        let n_w = merge_threads.min(v_slots.len() + i_slots.len()).max(1);
        std::thread::scope(|s| {
            let v_ref = &v_slots;
            let i_ref = &i_slots;
            let nv = &next_v;
            let ni = &next_i;
            for _ in 0..n_w {
                s.spawn(move || {
                    let _g = crate::sched::restrict_worker_live();
                    loop {
                        let vi = nv.fetch_add(1, Ordering::Relaxed);
                        if vi < v_ref.len() {
                            if let Some((dst, src)) = v_ref[vi].lock().unwrap().take() {
                                dst.write_copy_of_slice(src);
                            }
                            continue;
                        }
                        let ii = ni.fetch_add(1, Ordering::Relaxed);
                        if ii < i_ref.len() {
                            if let Some((dst, src, v_off)) = i_ref[ii].lock().unwrap().take() {
                                if v_off == 0 {
                                    dst.write_copy_of_slice(src);
                                } else {
                                    for (d, &s) in dst.iter_mut().zip(src.iter()) {
                                        d.write(s + v_off);
                                    }
                                }
                            }
                            continue;
                        }
                        break;
                    }
                });
            }
        });
    }
    // SAFETY: Every element of `vertices[brush_vert_len..brush_vert_len+total_prop_verts]` and
    // `indices[0..total_indices]` was written exactly once above.
    unsafe {
        vertices.set_len(brush_vert_len + total_prop_verts);
        indices.set_len(total_indices);
    }

    // Attach baked cubemap probes to `bsp_tree` for runtime entity/viewmodel reflections!
    bsp_tree.cubemap_probes = cubemap_probes;

    // Partition each stage's `opaque` and `nocull` index slices into 16×16 XY spatial chunks with
    // exact tight AABBs & conservative BSP PVS cluster sets (in-place parallel scatter, ~3 ms!),
    // plus 4×4 frustum-culled chunks for the 16x 3D skybox so behind-camera skybox geometry is skipped!
    let t_chunks = std::time::Instant::now();
    let stage_chunks: Vec<StageChunks> = stages
        .iter()
        .enumerate()
        .map(|(si, st)| {
            let xy_b = bsp_tree
                .stage_xy_bounds(si)
                .unwrap_or(([bounds_min[0], bounds_min[1]], [bounds_max[0], bounds_max[1]]));
            StageChunks {
                opaque: partition_range_into_chunks::<16, 256>(
                    &vertices,
                    &mut indices,
                    st.opaque,
                    xy_b,
                    Some(&bsp_tree),
                    merge_threads,
                    true,
                ),
                nocull: partition_range_into_chunks::<16, 256>(
                    &vertices,
                    &mut indices,
                    st.nocull,
                    xy_b,
                    Some(&bsp_tree),
                    merge_threads,
                    false,
                ),
            }
        })
        .collect();
    let sky3d_chunks = if !sky3d.opaque.is_empty() || !sky3d.nocull.is_empty() {
        let mut smin = [f32::MAX; 2];
        let mut smax = [f32::MIN; 2];
        for r in [sky3d.opaque, sky3d.nocull] {
            let f = r.first_index as usize;
            let e = (f + r.index_count as usize).min(indices.len());
            for &vi in &indices[f..e] {
                let p = vertices[vi as usize].pos;
                smin[0] = smin[0].min(p[0]);
                smin[1] = smin[1].min(p[1]);
                smax[0] = smax[0].max(p[0]);
                smax[1] = smax[1].max(p[1]);
            }
        }
        let sky_xy = if smin[0] <= smax[0] {
            (smin, smax)
        } else {
            ([bounds_min[0], bounds_min[1]], [bounds_max[0], bounds_max[1]])
        };
        StageChunks {
            opaque: partition_range_into_chunks::<4, 16>(
                &vertices,
                &mut indices,
                sky3d.opaque,
                sky_xy,
                None,
                merge_threads,
                true,
            ),
            nocull: partition_range_into_chunks::<4, 16>(
                &vertices,
                &mut indices,
                sky3d.nocull,
                sky_xy,
                None,
                merge_threads,
                false,
            ),
        }
    } else {
        StageChunks::default()
    };
    crate::prof::mark("bsp.spatial_chunks", t_chunks);
    crate::prof::mark("bsp.brushes_disps_overlays_pack", t_geom);

    // =========================================================================
    // STAGE 5: Emit `BspWorld` early if LZMA is still running (overlapping GPU world upload with
    // LZMA!), then join `LUMP_LIGHTING(_HDR)` & parallel-decode B10G11R11 lightmap (~1-2 ms)!
    // =========================================================================
    let lzma_already_done = lighting_handle
        .as_ref()
        .map_or(true, |h| h.is_finished());

    if lzma_already_done {
        let t_lit_join = std::time::Instant::now();
        let lighting_raw = match lighting_handle {
            Some(h) => h.join().map_err(|_| "lighting thread panicked".to_string())??,
            None => Vec::new(),
        };
        crate::prof::mark("bsp.join_lighting_wait", t_lit_join);
        let t_lm_dec = std::time::Instant::now();
        let lightmap_b10g11r11 = lm_layout.decode_parallel(&lighting_raw, lm_scale, n_threads);
        crate::prof::mark("bsp.lightmap_decode_parallel", t_lm_dec);
        let world_arc = Arc::new(BspWorld {
            vertices: vertices.into(),
            indices: indices.into(),
            stages,
            stage_chunks,
            sky3d,
            sky3d_chunks,
            sky_camera: primary_sky_camera,
            submodels,
            bsp_tree: Arc::new(bsp_tree),
            textures,
            streamed_texture_count,
            cubemaps,
            lightmap_width: lm_layout.width,
            lightmap_height: final_lm_h,
            lightmap_b10g11r11: lightmap_b10g11r11.into(),
            color_lut_rgba,
            env: parsed_ents.env,
            bounds_min,
            bounds_max,
            brush_faces,
            disp_faces,
            static_props,
            overlay_count,
            missing_textures,
        });
        on_world_ready(Arc::clone(&world_arc));
        if save_cache {
            if let Some((cpath, fp)) = cache_key {
                let save_key = cpath.clone();
                crate::cache::enqueue_bg_save(save_key, move || {
                    let tex_override = if !saved_stream_textures.is_empty() {
                        Some(saved_stream_textures.as_slice())
                    } else {
                        None
                    };
                    world_arc.save_cached(&cpath, fp, tex_override, None);
                });
            }
        }
        return Ok(pak);
    }

    // LZMA is still running! Ship the full world (with 1x1 placeholder lightmap) NOW so the GPU
    // can upload all meshes, cubemaps, and any unstreamed textures while LZMA finishes!
    let world_arc = Arc::new(BspWorld {
        vertices: vertices.into(),
        indices: indices.into(),
        stages,
        stage_chunks,
        sky3d,
        sky3d_chunks,
        sky_camera: primary_sky_camera,
        submodels,
        bsp_tree: Arc::new(bsp_tree),
        textures,
        streamed_texture_count,
        cubemaps,
        lightmap_width: 1,
        lightmap_height: 1,
        lightmap_b10g11r11: vec![pack_r11g11b10f(0.75, 0.75, 0.75); 4].into(),
        color_lut_rgba,
        env: parsed_ents.env,
        bounds_min,
        bounds_max,
        brush_faces,
        disp_faces,
        static_props,
        overlay_count,
        missing_textures,
    });
    on_world_ready(Arc::clone(&world_arc));

    // Drop heavy BSP intermediates DURING `join_lighting_wait` (free CPU idle time while LZMA
    // finishes) instead of stalling for 3-12 ms AFTER `lightmap_decode_parallel`!
    drop(mdl_cache);
    drop(prop_phy_cache);
    drop(vmt_cache);
    drop(prop_mat_map);
    drop(vtf_cache);
    drop(tex_meta);
    drop(world_vmts);
    drop(texdata_resolved);
    drop(parsed_sprp);
    drop(faces);
    drop(edges);
    drop(surfedges);
    drop(verts);
    drop(texinfos);
    drop(texdatas);
    drop(disp_verts);
    drop(assets);
    drop(file);

    let t_lit_join = std::time::Instant::now();
    let lighting_raw = match lighting_handle {
        Some(h) => h.join().map_err(|_| "lighting thread panicked".to_string())??,
        None => Vec::new(),
    };
    crate::prof::mark("bsp.join_lighting_wait", t_lit_join);
    let t_lm_dec = std::time::Instant::now();
    let pixels = Arc::new(lm_layout.decode_parallel(&lighting_raw, lm_scale, n_threads));
    crate::prof::mark("bsp.lightmap_decode_parallel", t_lm_dec);

    // Emit the decoded HDR lightmap IMMEDIATELY before dropping `lighting_raw` (51 MiB) and
    // `lm_layout`, so `vk.update_lightmap` runs concurrently with cleanup!
    on_lightmap_ready(ReadyLightmap {
        width: lm_layout.width,
        height: final_lm_h,
        pixels: Arc::clone(&pixels),
    });

    if save_cache {
        if let Some((cpath, fp)) = cache_key {
            let lm_w = lm_layout.width;
            let save_key = cpath.clone();
            crate::cache::enqueue_bg_save(save_key, move || {
                let tex_override = if !saved_stream_textures.is_empty() {
                    Some(saved_stream_textures.as_slice())
                } else {
                    None
                };
                world_arc.save_cached(&cpath, fp, tex_override, Some((lm_w, final_lm_h, &pixels)));
            });
        }
    }

    Ok(pak)
}

// =============================================================================
// PVS CONNECTED-COMPONENT STAGE PARTITIONING + 3D SKYBOX DISCOVERY
// =============================================================================

#[allow(clippy::too_many_arguments)]
fn build_pvs_stages(
    planes: &[Plane],
    texinfos: &[TexInfo],
    nodes_raw: &[u8],
    leaves_raw: &[u8],
    leaffaces_raw: &[u8],
    leafbrushes_raw: &[u8],
    brushes_raw: &[u8],
    brushsides_raw: &[u8],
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
            BspNode::new(pl.normal, pl.dist, [i32_le(c, 4), i32_le(c, 8)])
        })
        .collect();

    let num_leaves = leaves_raw.len() / 32;
    let mut leaf_cluster = vec![-1i16; num_leaves];
    let mut leaf_flags = vec![0u8; num_leaves];
    let mut leaf_bounds = vec![([0.0f32; 3], [0.0f32; 3]); num_leaves];
    let mut leaf_first_lf = vec![0u16; num_leaves];
    let mut leaf_num_lf = vec![0u16; num_leaves];
    let mut raw_leaf_brush_ranges = vec![(0u32, 0u16); num_leaves];
    for i in 0..num_leaves {
        let base = i * 32;
        leaf_cluster[i] = i16_le(leaves_raw, base + 4);
        let area_flags = u16_le(leaves_raw, base + 6);
        leaf_flags[i] = ((area_flags >> 9) & 0x7F) as u8;
        leaf_bounds[i] = (
            [
                i16_le(leaves_raw, base + 8) as f32,
                i16_le(leaves_raw, base + 10) as f32,
                i16_le(leaves_raw, base + 12) as f32,
            ],
            [
                i16_le(leaves_raw, base + 14) as f32,
                i16_le(leaves_raw, base + 16) as f32,
                i16_le(leaves_raw, base + 18) as f32,
            ],
        );
        leaf_first_lf[i] = u16_le(leaves_raw, base + 20);
        leaf_num_lf[i] = u16_le(leaves_raw, base + 22);
        raw_leaf_brush_ranges[i] = (
            u16_le(leaves_raw, base + 24) as u32,
            u16_le(leaves_raw, base + 26),
        );
    }

    // Build compact MASK_OPAQUE / MASK_RAGDOLL_SOLID brush collision tables for exact
    // `TraceRay(..., MASK_OPAQUE)` sky checks and capsule ragdoll collision.
    let raw_leaf_brushes: Vec<u16> = leafbrushes_raw
        .chunks_exact(2)
        .map(|c| u16_le(c, 0))
        .collect();
    let brush_planes: Vec<[f32; 4]> = if !brushes_raw.is_empty() && !brushsides_raw.is_empty() {
        planes
            .iter()
            .map(|p| [p.normal[0], p.normal[1], p.normal[2], p.dist])
            .collect()
    } else {
        Vec::new()
    };
    let mut brushes: Vec<(u32, u16)> = Vec::with_capacity(brushes_raw.len() / 12);
    let mut brush_sides: Vec<u32> = Vec::with_capacity(brushsides_raw.len() / 8);
    let total_raw_sides = brushsides_raw.len() / 8;
    for bc in brushes_raw.chunks_exact(12) {
        let first_side = i32_le(bc, 0);
        let num_sides = i32_le(bc, 4);
        let contents = i32_le(bc, 8);
        if (contents & MASK_RAGDOLL_SOLID) == 0 || first_side < 0 || num_sides <= 0 {
            brushes.push((0, 0));
            continue;
        }
        let non_opaque_flag = if (contents & MASK_OPAQUE) == 0 {
            BRUSH_NON_OPAQUE_BIT
        } else {
            0
        };
        let fs = first_side as usize;
        let ns = num_sides as usize;
        if fs + ns > total_raw_sides {
            brushes.push((0, 0));
            continue;
        }
        let out_first = brush_sides.len() as u32;
        let mut out_cnt = 0u16;
        for s in fs..fs + ns {
            let so = s * 8;
            let pnum = u16_le(brushsides_raw, so) as u32;
            let ti = i16_le(brushsides_raw, so + 2);
            let bevel = i16_le(brushsides_raw, so + 6);
            if bevel != 0 || (pnum as usize) >= brush_planes.len() {
                continue;
            }
            let is_sky = if ti >= 0 {
                texinfos
                    .get(ti as usize)
                    .is_some_and(|t| (t.flags & SKY_SURF_MASK) != 0)
            } else {
                false
            };
            let packed = (pnum & BRUSHSIDE_PLANE_MASK) | if is_sky { BRUSHSIDE_SKY_BIT } else { 0 };
            brush_sides.push(packed);
            out_cnt = out_cnt.saturating_add(1).min(BRUSH_NSIDES_MASK);
        }
        brushes.push((out_first, out_cnt | non_opaque_flag));
    }

    // Compact `leaf_brushes` per leaf: drop all non-solid `(0, 0)` brushes (clip/trigger/hint/water)
    // and partition `MASK_OPAQUE` brushes ahead of ragdoll-only window/grate brushes so
    // `trace_hits_sky` scans strictly opaque solid brushes without skipping empty entries.
    let mut leaf_brushes: Vec<u16> = Vec::with_capacity(raw_leaf_brushes.len());
    let mut leaf_brush_ranges: Vec<(u32, u16, u16)> = Vec::with_capacity(num_leaves);
    for &(raw_first, raw_cnt) in &raw_leaf_brush_ranges {
        let s = raw_first as usize;
        let e = (s + raw_cnt as usize).min(raw_leaf_brushes.len());
        let out_first = leaf_brushes.len() as u32;
        let mut num_opaque = 0u16;
        let mut has_non_opaque = false;
        for &bi in &raw_leaf_brushes[s..e] {
            if let Some(&(_, packed)) = brushes.get(bi as usize) {
                let ns = packed & BRUSH_NSIDES_MASK;
                if ns == 0 {
                    continue;
                }
                if (packed & BRUSH_NON_OPAQUE_BIT) == 0 {
                    leaf_brushes.push(bi);
                    num_opaque = num_opaque.saturating_add(1);
                } else {
                    has_non_opaque = true;
                }
            }
        }
        let mut num_total = num_opaque;
        if has_non_opaque {
            for &bi in &raw_leaf_brushes[s..e] {
                if let Some(&(_, packed)) = brushes.get(bi as usize) {
                    if (packed & BRUSH_NON_OPAQUE_BIT) != 0 && (packed & BRUSH_NSIDES_MASK) > 0 {
                        leaf_brushes.push(bi);
                        num_total = num_total.saturating_add(1);
                    }
                }
            }
        }
        leaf_brush_ranges.push((out_first, num_opaque, num_total));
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
        let mut mn = [f32::MAX; 3];
        let mut mx = [f32::MIN; 3];
        for &(lmin, lmax) in &leaf_bounds {
            for k in 0..3 {
                mn[k] = mn[k].min(lmin[k]);
                mx[k] = mx[k].max(lmax[k]);
            }
        }
        let stage_bounds = if mn[0] <= mx[0] {
            vec![(mn, mx)]
        } else {
            Vec::new()
        };
        let brush_aabbs = compute_brush_aabbs(&brushes, &brush_sides, &brush_planes);
        let tree = BspTree {
            nodes,
            leaf_stage: vec![0; num_leaves],
            leaf_cluster,
            num_clusters: 0,
            vis_raw: crate::cache::PodBuf::new(),
            leaf_flags,
            leaf_bounds,
            stage_bounds,
            sky3d_bounds: None,
            leaf_ambient_idx: Vec::new(),
            leaf_ambient_samples: crate::cache::PodBuf::new(),
            brush_planes: brush_planes.into(),
            brush_sides: brush_sides.into(),
            brushes,
            brush_aabbs: brush_aabbs.into(),
            leaf_brushes: leaf_brushes.into(),
            leaf_brush_ranges,
            lm_scale: 1.0,
            cubemap_probes: Vec::new(),
            world_lights: crate::cache::PodBuf::new(),
            prop_lighting_origins: Vec::new(),
            seed_submodels: Vec::new(),
            seed_props: Vec::new(),
            map_spotlights: Vec::new(),
            map_light_glows: Vec::new(),
            wl_grid: WorldLightGrid::default(),
            coll_tris: CollTriGrid::default(),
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
        ..BspTree::default()
    };

    // Identify all PVS components containing a `sky_camera` entity -> STAGE_SKY3D
    let mut sky_roots: FxHashMap<usize, bool> = FxHashMap::default();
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
    let mut comp_counts: FxHashMap<usize, usize> = FxHashMap::default();
    for cl in 0..num_clusters {
        let root = uf_find(&mut parent, cl);
        if !sky_roots.contains_key(&root) {
            *comp_counts.entry(root).or_insert(0) += 1;
        }
    }
    let mut sorted_comps: Vec<(usize, usize)> = comp_counts.into_iter().collect();
    sorted_comps.sort_by(|a, b| b.1.cmp(&a.1));

    // Only keep meaningful disjoint stages (>= 16 clusters).
    let mut root_to_stage: FxHashMap<usize, i16> = FxHashMap::default();
    let mut tiny_roots: Vec<usize> = Vec::new();
    let mut num_stages = 0usize;
    for (root, count) in sorted_comps {
        if num_stages == 0 || count >= 16 {
            root_to_stage.insert(root, num_stages as i16);
            num_stages += 1;
        } else {
            tiny_roots.push(root);
        }
    }
    num_stages = num_stages.max(1);

    // Compute exact 3D AABB for each major stage and for the 3D skybox from leaf bounds.
    let mut stage_bounds = vec![([f32::MAX; 3], [f32::MIN; 3]); num_stages];
    let mut sky3d_min = [f32::MAX; 3];
    let mut sky3d_max = [f32::MIN; 3];
    let mut has_sky3d_bounds = false;
    let mut tiny_bounds: FxHashMap<usize, ([f32; 3], [f32; 3])> = FxHashMap::default();
    for li in 0..num_leaves {
        let cl = leaf_cluster[li];
        if cl < 0 || (cl as usize) >= num_clusters {
            continue;
        }
        let root = uf_find(&mut parent, cl as usize);
        let (lmin, lmax) = leaf_bounds[li];
        if sky_roots.contains_key(&root) {
            has_sky3d_bounds = true;
            for k in 0..3 {
                sky3d_min[k] = sky3d_min[k].min(lmin[k]);
                sky3d_max[k] = sky3d_max[k].max(lmax[k]);
            }
        } else if let Some(&st) = root_to_stage.get(&root) {
            let (smn, smx) = &mut stage_bounds[st as usize];
            for k in 0..3 {
                smn[k] = smn[k].min(lmin[k]);
                smx[k] = smx[k].max(lmax[k]);
            }
        } else if num_stages > 1 {
            let entry = tiny_bounds
                .entry(root)
                .or_insert(([f32::MAX; 3], [f32::MIN; 3]));
            for k in 0..3 {
                entry.0[k] = entry.0[k].min(lmin[k]);
                entry.1[k] = entry.1[k].max(lmax[k]);
            }
        }
    }

    // Assign tiny (< 16 cluster) components:
    // - On single-stage maps: keep in Stage 0 (without bloating Stage 0's spatial chunk bounds).
    // - On multi-stage maps: merge tiny pockets within 512u of a playable stage into THAT nearest
    //   stage, and isolate distant off-map utility / extra-skybox rooms as STAGE_OFFMAP.
    for root in tiny_roots {
        if num_stages <= 1 {
            root_to_stage.insert(root, 0);
            continue;
        }
        let assigned = if let Some(&(tmn, tmx)) = tiny_bounds.get(&root) {
            let mut best_st = STAGE_OFFMAP;
            let mut best_d2 = 512.0f32 * 512.0f32;
            for (si, &(smn, smx)) in stage_bounds.iter().enumerate() {
                if smn[0] > smx[0] {
                    continue;
                }
                let d2 = aabb_dist_sq(tmn, tmx, smn, smx);
                if d2 <= best_d2 {
                    best_d2 = d2;
                    best_st = si as i16;
                }
            }
            best_st
        } else {
            STAGE_OFFMAP
        };
        root_to_stage.insert(root, assigned);
    }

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

    let brush_aabbs = compute_brush_aabbs(&brushes, &brush_sides, &brush_planes);
    let bsp_tree = BspTree {
        nodes: tmp_tree.nodes,
        leaf_stage,
        leaf_cluster,
        num_clusters,
        vis_raw: vis_raw.to_vec().into(),
        leaf_flags,
        leaf_bounds,
        stage_bounds,
        sky3d_bounds: if has_sky3d_bounds {
            Some((sky3d_min, sky3d_max))
        } else {
            None
        },
        leaf_ambient_idx: Vec::new(),
        leaf_ambient_samples: crate::cache::PodBuf::new(),
        brush_planes: brush_planes.into(),
        brush_sides: brush_sides.into(),
        brushes,
        brush_aabbs: brush_aabbs.into(),
        leaf_brushes: leaf_brushes.into(),
        leaf_brush_ranges,
        lm_scale: 1.0,
        cubemap_probes: Vec::new(),
        world_lights: crate::cache::PodBuf::new(),
        prop_lighting_origins: Vec::new(),
        seed_submodels: Vec::new(),
        seed_props: Vec::new(),
        map_spotlights: Vec::new(),
        map_light_glows: Vec::new(),
        wl_grid: WorldLightGrid::default(),
        coll_tris: CollTriGrid::default(),
    };

    (bsp_tree, num_stages, face_stage, primary_sky)
}

#[inline]
fn is_fast_brush_vertex(v: &WorldVertex) -> bool {
    const SLOW_MASK: u32 = WORLD_FLAG_IS_PROP
        | WORLD_FLAG_SELFILLUM
        | WORLD_FLAG_UNLIT
        | WORLD_FLAG_PHONG
        | WORLD_FLAG_ENVMAP
        | WORLD_FLAG_SCROLL;
    const DETAIL_BOTH: u32 = WORLD_FLAG_DETAIL_SOFT | WORLD_FLAG_DETAIL_ADDITIVE;
    (v.blend_flags & SLOW_MASK) == 0
        && (v.tex_id2 & 0xFFFF) == 0
        && (v.blend_flags & DETAIL_BOTH) != DETAIL_BOTH
}

#[inline]
fn is_fast_brush_tri(vertices: &[WorldVertex], tri: &[u32]) -> bool {
    is_fast_brush_vertex(&vertices[tri[0] as usize])
        && is_fast_brush_vertex(&vertices[tri[1] as usize])
        && is_fast_brush_vertex(&vertices[tri[2] as usize])
}

/// Stable partition `src` triangles into `dst`: pure lightmapped fast brush triangles first,
/// followed by remaining opaque world triangles (static props, displacements, envmap/phong/etc.).
/// Returns the leading fast index count.
fn stable_partition_fast_brush(vertices: &[WorldVertex], src: &[u32], dst: &mut [u32]) -> u32 {
    let mut fast_cnt = 0usize;
    for tri in src.chunks_exact(3) {
        if is_fast_brush_tri(vertices, tri) {
            fast_cnt += 3;
        }
    }
    if fast_cnt == 0 || fast_cnt == src.len() {
        dst.copy_from_slice(src);
        return fast_cnt as u32;
    }
    let mut f_pos = 0usize;
    let mut s_pos = fast_cnt;
    for tri in src.chunks_exact(3) {
        if is_fast_brush_tri(vertices, tri) {
            dst[f_pos] = tri[0];
            dst[f_pos + 1] = tri[1];
            dst[f_pos + 2] = tri[2];
            f_pos += 3;
        } else {
            dst[s_pos] = tri[0];
            dst[s_pos + 1] = tri[1];
            dst[s_pos + 2] = tri[2];
            s_pos += 3;
        }
    }
    fast_cnt as u32
}

/// Partition `indices[range]` in-place into a `GRID_N × GRID_N` XY spatial grid of contiguous
/// `WorldChunk`s with exact tight vertex AABBs and optional conservative BSP PVS cluster sets.
fn partition_range_into_chunks<const GRID_N: usize, const CELLS: usize>(
    vertices: &[WorldVertex],
    indices: &mut [u32],
    range: IndexRange,
    xy_bounds: ([f32; 2], [f32; 2]),
    bsp_tree: Option<&BspTree>,
    n_threads: usize,
    split_fast_brush: bool,
) -> Vec<WorldChunk> {
    debug_assert_eq!(GRID_N * GRID_N, CELLS);
    debug_assert!(CELLS <= 256);
    let first = range.first_index as usize;
    let count = (range.index_count as usize / 3) * 3;
    if count == 0 || first + count > indices.len() {
        return Vec::new();
    }
    let slice = &mut indices[first..first + count];
    let n_tris = count / 3;

    // Tiny ranges: keep as a single unpartitioned chunk with exact AABB
    if n_tris < 2048 {
        let mut mn = [f32::MAX; 3];
        let mut mx = [f32::MIN; 3];
        for &vi in slice.iter() {
            let p = vertices[vi as usize].pos;
            for k in 0..3 {
                mn[k] = mn[k].min(p[k]);
                mx[k] = mx[k].max(p[k]);
            }
        }
        let fast_count = if split_fast_brush {
            let tmp = slice.to_vec();
            stable_partition_fast_brush(vertices, &tmp, slice)
        } else {
            0
        };
        let mut clusters = Vec::new();
        let (pvs_word_base, pvs_words) = if let Some(bt) = bsp_tree {
            bt.clusters_for_aabb(
                [mn[0] - 8.0, mn[1] - 8.0, mn[2] - 8.0],
                [mx[0] + 8.0, mx[1] + 8.0, mx[2] + 8.0],
                &mut clusters,
            );
            build_chunk_pvs_mask(&clusters)
        } else {
            (0, Vec::new())
        };
        return vec![WorldChunk {
            range: IndexRange {
                first_index: range.first_index,
                index_count: count as u32,
            },
            fast_count,
            mins: mn,
            maxs: mx,
            clusters,
            pvs_word_base,
            pvs_words,
        }];
    }

    let min_x = xy_bounds.0[0];
    let min_y = xy_bounds.0[1];
    let inv_dx = (GRID_N as f32) / (xy_bounds.1[0] - min_x).max(64.0);
    let inv_dy = (GRID_N as f32) / (xy_bounds.1[1] - min_y).max(64.0);
    let max_bin = (GRID_N - 1) as f32;

    let workers = if n_tris >= 32_768 && n_threads >= 2 {
        n_threads.min(8)
    } else {
        1
    };
    let tris_per_w = (n_tris + workers - 1) / workers;
    // Encode `(cell << 1) | slow_bit` so Pass 1 folds `is_fast_brush_tri` into the hot vertex read
    // and Pass 2 scatters fast/slow sub-ranges in parallel with ZERO extra vertex scans!
    let mut tri_key = vec![0u16; n_tris];

    // Pass 1: assign each triangle to its XY cell (+ fast/slow sub-bucket) and accumulate exact tight AABBs
    let mut w_fast_counts = vec![[0usize; CELLS]; workers];
    let mut w_slow_counts = vec![[0usize; CELLS]; workers];
    let mut w_mins = vec![[[f32::MAX; 3]; CELLS]; workers];
    let mut w_maxs = vec![[[f32::MIN; 3]; CELLS]; workers];

    let pass1_worker = |src: &[u32],
                        out_key: &mut [u16],
                        fast_counts: &mut [usize; CELLS],
                        slow_counts: &mut [usize; CELLS],
                        mins: &mut [[f32; 3]; CELLS],
                        maxs: &mut [[f32; 3]; CELLS]| {
        for (ti, tri) in src.chunks_exact(3).enumerate() {
            let v0 = &vertices[tri[0] as usize];
            let v1 = &vertices[tri[1] as usize];
            let v2 = &vertices[tri[2] as usize];
            let p0 = v0.pos;
            let p1 = v1.pos;
            let p2 = v2.pos;
            let cx = (p0[0] + p1[0] + p2[0]) * (1.0 / 3.0);
            let cy = (p0[1] + p1[1] + p2[1]) * (1.0 / 3.0);
            let bx = ((cx - min_x) * inv_dx).clamp(0.0, max_bin) as usize;
            let by = ((cy - min_y) * inv_dy).clamp(0.0, max_bin) as usize;
            let cell = by * GRID_N + bx;
            let is_fast = split_fast_brush
                && is_fast_brush_vertex(v0)
                && is_fast_brush_vertex(v1)
                && is_fast_brush_vertex(v2);
            if is_fast {
                out_key[ti] = (cell as u16) << 1;
                fast_counts[cell] += 3;
            } else {
                out_key[ti] = ((cell as u16) << 1) | 1;
                slow_counts[cell] += 3;
            }
            let mn = &mut mins[cell];
            let mx = &mut maxs[cell];
            for k in 0..3 {
                let lo = p0[k].min(p1[k]).min(p2[k]);
                let hi = p0[k].max(p1[k]).max(p2[k]);
                if lo < mn[k] {
                    mn[k] = lo;
                }
                if hi > mx[k] {
                    mx[k] = hi;
                }
            }
        }
    };

    if workers <= 1 {
        pass1_worker(
            slice,
            &mut tri_key,
            &mut w_fast_counts[0],
            &mut w_slow_counts[0],
            &mut w_mins[0],
            &mut w_maxs[0],
        );
    } else {
        std::thread::scope(|s| {
            let mut rem_keys = tri_key.as_mut_slice();
            let mut rem_fcounts = w_fast_counts.as_mut_slice();
            let mut rem_scounts = w_slow_counts.as_mut_slice();
            let mut rem_mins = w_mins.as_mut_slice();
            let mut rem_maxs = w_maxs.as_mut_slice();
            let mut t_off = 0usize;
            for _ in 0..workers {
                let t_len = (n_tris - t_off).min(tris_per_w);
                let src = &slice[t_off * 3..(t_off + t_len) * 3];
                let (k_head, k_tail) = rem_keys.split_at_mut(t_len);
                rem_keys = k_tail;
                let (fc_head, fc_tail) = rem_fcounts.split_at_mut(1);
                rem_fcounts = fc_tail;
                let (sc_head, sc_tail) = rem_scounts.split_at_mut(1);
                rem_scounts = sc_tail;
                let (mn_head, mn_tail) = rem_mins.split_at_mut(1);
                rem_mins = mn_tail;
                let (mx_head, mx_tail) = rem_maxs.split_at_mut(1);
                rem_maxs = mx_tail;
                t_off += t_len;
                s.spawn(move || {
                    let _g = crate::sched::restrict_worker_live();
                    pass1_worker(
                        src,
                        k_head,
                        &mut fc_head[0],
                        &mut sc_head[0],
                        &mut mn_head[0],
                        &mut mx_head[0],
                    );
                });
            }
        });
    }

    // Prefix sums per cell & merged tight AABBs
    let mut cell_starts = [0usize; CELLS];
    let mut cell_totals = [0usize; CELLS];
    let mut cell_fast = [0u32; CELLS];
    let mut cell_mins = [[f32::MAX; 3]; CELLS];
    let mut cell_maxs = [[f32::MIN; 3]; CELLS];
    let mut cursor = 0usize;
    for c in 0..CELLS {
        cell_starts[c] = cursor;
        let mut ftot = 0usize;
        let mut stot = 0usize;
        for w in 0..workers {
            let fn_ = w_fast_counts[w][c];
            let sn_ = w_slow_counts[w][c];
            if fn_ + sn_ > 0 {
                ftot += fn_;
                stot += sn_;
                for k in 0..3 {
                    cell_mins[c][k] = cell_mins[c][k].min(w_mins[w][c][k]);
                    cell_maxs[c][k] = cell_maxs[c][k].max(w_maxs[w][c][k]);
                }
            }
        }
        cell_fast[c] = ftot as u32;
        cell_totals[c] = ftot + stot;
        cursor += ftot + stot;
    }
    debug_assert_eq!(cursor, count);

    // Pass 2: scatter into contiguous scratch buffer (fast triangles first, then slow triangles per cell,
    // disjoint per-(cell, worker) slices, zero locks, zero extra vertex reads!)
    let mut scratch: Vec<u32> = Vec::with_capacity(count);
    {
        let mut worker_fast_slices: Vec<[&mut [std::mem::MaybeUninit<u32>]; CELLS]> =
            (0..workers)
                .map(|_| std::array::from_fn(|_| &mut [][..]))
                .collect();
        let mut worker_slow_slices: Vec<[&mut [std::mem::MaybeUninit<u32>]; CELLS]> =
            (0..workers)
                .map(|_| std::array::from_fn(|_| &mut [][..]))
                .collect();
        let mut rem = &mut scratch.spare_capacity_mut()[..count];
        for c in 0..CELLS {
            for w in 0..workers {
                let n = w_fast_counts[w][c];
                if n > 0 {
                    let (head, tail) = rem.split_at_mut(n);
                    worker_fast_slices[w][c] = head;
                    rem = tail;
                }
            }
            for w in 0..workers {
                let n = w_slow_counts[w][c];
                if n > 0 {
                    let (head, tail) = rem.split_at_mut(n);
                    worker_slow_slices[w][c] = head;
                    rem = tail;
                }
            }
        }
        let scatter_worker = |src: &[u32],
                              keys: &[u16],
                              f_dests: &mut [&mut [std::mem::MaybeUninit<u32>]; CELLS],
                              s_dests: &mut [&mut [std::mem::MaybeUninit<u32>]; CELLS]| {
            let mut fpos = [0usize; CELLS];
            let mut spos = [0usize; CELLS];
            for (ti, tri) in src.chunks_exact(3).enumerate() {
                let k = keys[ti] as usize;
                let c = k >> 1;
                if (k & 1) == 0 {
                    let p = fpos[c];
                    f_dests[c][p].write(tri[0]);
                    f_dests[c][p + 1].write(tri[1]);
                    f_dests[c][p + 2].write(tri[2]);
                    fpos[c] = p + 3;
                } else {
                    let p = spos[c];
                    s_dests[c][p].write(tri[0]);
                    s_dests[c][p + 1].write(tri[1]);
                    s_dests[c][p + 2].write(tri[2]);
                    spos[c] = p + 3;
                }
            }
        };
        if workers <= 1 {
            scatter_worker(
                slice,
                &tri_key,
                &mut worker_fast_slices[0],
                &mut worker_slow_slices[0],
            );
        } else {
            std::thread::scope(|s| {
                let mut t_off = 0usize;
                for (f_dests, s_dests) in worker_fast_slices
                    .iter_mut()
                    .zip(worker_slow_slices.iter_mut())
                {
                    let t_len = (n_tris - t_off).min(tris_per_w);
                    let src = &slice[t_off * 3..(t_off + t_len) * 3];
                    let k_sl = &tri_key[t_off..t_off + t_len];
                    t_off += t_len;
                    s.spawn(move || {
                        let _g = crate::sched::restrict_worker_live();
                        scatter_worker(src, k_sl, f_dests, s_dests);
                    });
                }
            });
        }
    }
    // SAFETY: Every element `0..count` in `scratch` was written exactly once above.
    unsafe {
        scratch.set_len(count);
    }
    slice.copy_from_slice(&scratch);

    // Build final non-empty chunks with exact tight `GRID_N×GRID_N` frustum AABBs and
    // conservative 8×8 super-cell PVS cluster masks (4x fewer BSP walks at load time and
    // guarantees cliffside/roof-overhang static props never miss an adjacent playable visleaf!).
    let super_pvs: Vec<(u16, Vec<u64>)> = if let Some(bt) = bsp_tree {
        if GRID_N == 16 {
            let mut s_mins = [[f32::MAX; 3]; 64];
            let mut s_maxs = [[f32::MIN; 3]; 64];
            let mut s_nonempty = [false; 64];
            for c in 0..CELLS {
                if cell_totals[c] == 0 {
                    continue;
                }
                let sc = ((c >> 4) >> 1) * 8 + ((c & 15) >> 1);
                s_nonempty[sc] = true;
                for k in 0..3 {
                    s_mins[sc][k] = s_mins[sc][k].min(cell_mins[c][k]);
                    s_maxs[sc][k] = s_maxs[sc][k].max(cell_maxs[c][k]);
                }
            }
            let mut clusters = Vec::new();
            (0..64)
                .map(|sc| {
                    if !s_nonempty[sc] {
                        (0u16, Vec::new())
                    } else {
                        let mn = s_mins[sc];
                        let mx = s_maxs[sc];
                        bt.clusters_for_aabb(
                            [mn[0] - 8.0, mn[1] - 8.0, mn[2] - 8.0],
                            [mx[0] + 8.0, mx[1] + 8.0, mx[2] + 8.0],
                            &mut clusters,
                        );
                        build_chunk_pvs_mask(&clusters)
                    }
                })
                .collect()
        } else {
            Vec::new()
        }
    } else {
        Vec::new()
    };

    let mut chunks = Vec::with_capacity(CELLS);
    for c in 0..CELLS {
        if cell_totals[c] == 0 {
            continue;
        }
        let mn = cell_mins[c];
        let mx = cell_maxs[c];
        let mut clusters = Vec::new();
        let (pvs_word_base, pvs_words) = if !super_pvs.is_empty() {
            let sc = ((c >> 4) >> 1) * 8 + ((c & 15) >> 1);
            super_pvs[sc].clone()
        } else if let Some(bt) = bsp_tree {
            bt.clusters_for_aabb(
                [mn[0] - 8.0, mn[1] - 8.0, mn[2] - 8.0],
                [mx[0] + 8.0, mx[1] + 8.0, mx[2] + 8.0],
                &mut clusters,
            );
            build_chunk_pvs_mask(&clusters)
        } else {
            (0, Vec::new())
        };
        chunks.push(WorldChunk {
            range: IndexRange {
                first_index: range.first_index + cell_starts[c] as u32,
                index_count: cell_totals[c] as u32,
            },
            fast_count: cell_fast[c],
            mins: mn,
            maxs: mx,
            clusters,
            pvs_word_base,
            pvs_words,
        });
    }
    chunks
}

fn build_chunk_pvs_mask(clusters: &[u16]) -> (u16, Vec<u64>) {
    if clusters.is_empty() {
        return (0, Vec::new());
    }
    let mut min_w = usize::MAX;
    let mut max_w = 0usize;
    for &c in clusters {
        let w = (c as usize) >> 6;
        min_w = min_w.min(w);
        max_w = max_w.max(w);
    }
    let mut words = vec![0u64; max_w - min_w + 1];
    for &c in clusters {
        words[((c as usize) >> 6) - min_w] |= 1u64 << (c & 63);
    }
    (min_w as u16, words)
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
    disp_face_mesh: &FxHashMap<usize, (u32, usize)>,
    lm_layout: &LightmapLayout,
    bsp_tree: &BspTree,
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
    let mut poly: Vec<([f32; 3], [f32; 2])> = Vec::with_capacity(16);
    let mut next: Vec<([f32; 3], [f32; 2])> = Vec::with_capacity(16);
    let mut disp_poly: Vec<([f32; 3], [f32; 3], [f32; 2], [f32; 2])> = Vec::with_capacity(16);
    let mut disp_next: Vec<([f32; 3], [f32; 3], [f32; 2], [f32; 2])> = Vec::with_capacity(16);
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
                .unwrap_or(STAGE_INVALID);
        }
        if st == STAGE_INVALID {
            st = bsp_tree.nearest_stage_for_pos(origin);
        }
        if st == STAGE_OFFMAP {
            continue;
        }

        let lm_scale = bsp_tree.effective_lm_scale();
        let lit_col = probe_leaf
            .and_then(|l| bsp_tree.eval_leaf_ambient_at_leaf(l, probe))
            .map(|c| {
                let raw = c.eval(basis_n);
                [
                    (raw[0] * lm_scale).clamp(0.015, 8.0),
                    (raw[1] * lm_scale).clamp(0.015, 8.0),
                    (raw[2] * lm_scale).clamp(0.015, 8.0),
                ]
            })
            .unwrap_or_else(|| {
                let hl = (dot3(basis_n, env.sun_dir) * 0.5 + 0.5).powi(2);
                [
                    (env.ambient_color[0] * 0.65 + env.sun_color[0] * hl * 0.65) * lm_scale,
                    (env.ambient_color[1] * 0.65 + env.sun_color[1] * hl * 0.65) * lm_scale,
                    (env.ambient_color[2] * 0.65 + env.sun_color[2] * hl * 0.65) * lm_scale,
                ]
            });
        let fallback_color = [
            lit_col[0] * rt.tint[0],
            lit_col[1] * rt.tint[1],
            lit_col[2] * rt.tint[2],
        ];
        let alpha16 = (rt.alpha.clamp(0.0, 1.0) * 65535.0).round() as u32;
        let base_flags = (rt.flags & (WORLD_FLAG_UNLIT | WORLD_FLAG_SELFILLUM | WORLD_FLAG_ADDITIVE))
            | WORLD_FLAG_TRANSLUCENT
            | (alpha16 & 0xffff);
        let fallback_flags = base_flags | WORLD_FLAG_OVERLAY;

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

        // Clip each target brush OR displacement face against the 4 overlay edges in overlay 2D `(basis_u, basis_v)` space!
        let mut emitted_clipped = false;
        // Winding sign of q2d so half-space clipping accepts interior regardless of CW/CCW
        let q_area = (q2d[1][0] - q2d[0][0]) * (q2d[2][1] - q2d[0][1])
            - (q2d[1][1] - q2d[0][1]) * (q2d[2][0] - q2d[0][0]);
        let clip_sign = if q_area >= 0.0 { 1.0f32 } else { -1.0f32 };
        let qmin_u = q2d[0][0].min(q2d[1][0]).min(q2d[2][0]).min(q2d[3][0]) - 0.5;
        let qmax_u = q2d[0][0].max(q2d[1][0]).max(q2d[2][0]).max(q2d[3][0]) + 0.5;
        let qmin_v = q2d[0][1].min(q2d[1][1]).min(q2d[2][1]).min(q2d[3][1]) - 0.5;
        let qmax_v = q2d[0][1].max(q2d[1][1]).max(q2d[2][1]).max(q2d[3][1]) + 0.5;

        for fi_i in 0..face_count {
            let fi = i32_le(chunk, 8 + fi_i * 4);
            let Some(&face) = faces.get(fi as usize) else {
                continue;
            };
            if face.dispinfo >= 0 {
                // Clip overlay directly onto the displaced terrain triangles so ground overlays
                // (leaves, dirt, road markings) conform to real hills & receive exact HDR lightmaps
                // instead of floating as unclipped quads through adjacent walls!
                let Some(&(disp_base, side)) = disp_face_mesh.get(&(fi as usize)) else {
                    continue;
                };
                let use_disp_lm = lm_layout.face_rects.get(fi as usize).copied().flatten().is_some();
                let (v_col, v_flags) = if use_disp_lm {
                    (rt.tint, base_flags)
                } else {
                    (fallback_color, fallback_flags)
                };
                for row in 0..(side - 1) {
                    for col in 0..(side - 1) {
                        let i00 = disp_base as usize + row * side + col;
                        let i10 = disp_base as usize + row * side + col + 1;
                        let i01 = disp_base as usize + (row + 1) * side + col;
                        let i11 = disp_base as usize + (row + 1) * side + col + 1;
                        let tris = if ((row + col) & 1) == 0 {
                            [[i00, i01, i10], [i10, i01, i11]]
                        } else {
                            [[i00, i01, i11], [i00, i11, i10]]
                        };
                        for tri in tris {
                            let v0 = vertices[tri[0]];
                            let v1 = vertices[tri[1]];
                            let v2 = vertices[tri[2]];
                            let r0 = sub3(v0.pos, origin);
                            let r1 = sub3(v1.pos, origin);
                            let r2 = sub3(v2.pos, origin);
                            let p0 = [dot3(r0, basis_u), dot3(r0, basis_v)];
                            let p1 = [dot3(r1, basis_u), dot3(r1, basis_v)];
                            let p2 = [dot3(r2, basis_u), dot3(r2, basis_v)];
                            if p0[0].max(p1[0]).max(p2[0]) < qmin_u
                                || p0[0].min(p1[0]).min(p2[0]) > qmax_u
                                || p0[1].max(p1[1]).max(p2[1]) < qmin_v
                                || p0[1].min(p1[1]).min(p2[1]) > qmax_v
                            {
                                continue;
                            }
                            let avg_nd = dot3(v0.normal, basis_n)
                                + dot3(v1.normal, basis_n)
                                + dot3(v2.normal, basis_n);
                            if avg_nd < -0.45 {
                                continue;
                            }
                            disp_poly.clear();
                            disp_poly.push((v0.pos, v0.normal, v0.lm_uv, p0));
                            disp_poly.push((v1.pos, v1.normal, v1.lm_uv, p1));
                            disp_poly.push((v2.pos, v2.normal, v2.lm_uv, p2));
                            for edge_i in 0..4 {
                                if disp_poly.len() < 3 {
                                    break;
                                }
                                let a = q2d[edge_i];
                                let b = q2d[(edge_i + 1) & 3];
                                let ex = b[0] - a[0];
                                let ey = b[1] - a[1];
                                let side_val = |p: [f32; 2]| -> f32 {
                                    ((p[0] - a[0]) * ey - (p[1] - a[1]) * ex) * (-clip_sign)
                                };
                                disp_next.clear();
                                let mut prev = *disp_poly.last().unwrap();
                                let mut prev_d = side_val(prev.3);
                                for &curr in &disp_poly {
                                    let curr_d = side_val(curr.3);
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
                                        let inrm = norm3(lerp3(prev.1, curr.1, t));
                                        let ilm = [
                                            prev.2[0] + (curr.2[0] - prev.2[0]) * t,
                                            prev.2[1] + (curr.2[1] - prev.2[1]) * t,
                                        ];
                                        let ip2 = [
                                            prev.3[0] + (curr.3[0] - prev.3[0]) * t,
                                            prev.3[1] + (curr.3[1] - prev.3[1]) * t,
                                        ];
                                        disp_next.push((ip3, inrm, ilm, ip2));
                                    }
                                    if curr_in {
                                        disp_next.push(curr);
                                    }
                                    prev = curr;
                                    prev_d = curr_d;
                                }
                                std::mem::swap(&mut disp_poly, &mut disp_next);
                            }
                            if disp_poly.len() >= 3 {
                                let base_v = vertices.len() as u32;
                                for &(wp, wn, wlm, p2d) in &disp_poly {
                                    vertices.push(WorldVertex {
                                        pos: [
                                            wp[0] + wn[0] * 0.38,
                                            wp[1] + wn[1] * 0.38,
                                            wp[2] + wn[2] * 0.38,
                                        ],
                                        normal: wn,
                                        uv: map_uv(p2d),
                                        lm_uv: if use_disp_lm { wlm } else { [0.0, 0.0] },
                                        color: v_col,
                                        tex_id: rt.slot,
                                        tex_id2: 0,
                                        blend_flags: v_flags,
                                    });
                                }
                                for k in 1..(disp_poly.len() as u32 - 1) {
                                    dst.push(base_v);
                                    dst.push(base_v + k);
                                    dst.push(base_v + k + 1);
                                }
                                emitted_clipped = true;
                            }
                        }
                    }
                }
                continue;
            }
            if face.numedges < 3 {
                continue;
            }
            let fnrm = planes
                .get(face.planenum as usize)
                .map(|p| p.normal)
                .unwrap_or(basis_n);
            if dot3(fnrm, basis_n) < 0.05 {
                continue;
            }

            // Build face polygon as `(world_pos, 2d_proj)` pairs
            poly.clear();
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

                next.clear();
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
                std::mem::swap(&mut poly, &mut next);
            }

            if poly.len() >= 3 {
                // Exact Source Engine overlay lightmapping: inherit the target brush face's baked
                // HDR lightmap UV so wall signs/posters/arrows match the exact light gradient and
                // shadows of the wall behind them (`DecalBaseTimesLightmapAlphaBlendSelfIllum`)!
                let face_lm_rect = lm_layout.face_rects.get(fi as usize).copied().flatten();
                let face_ti = texinfos.get(face.texinfo as usize);
                let lw = (face.lm_size[0] + 1).max(0) as u32;
                let lh = (face.lm_size[1] + 1).max(0) as u32;
                let use_face_lm = face_lm_rect.is_some() && face_ti.is_some() && lw > 0 && lh > 0;
                let (v_col, v_flags) = if use_face_lm {
                    (rt.tint, base_flags)
                } else {
                    (fallback_color, fallback_flags)
                };

                let base_v = vertices.len() as u32;
                for &(wp, p2) in &poly {
                    let lm_uv = if let (Some((u0, v0, us, vs)), Some(fti)) = (face_lm_rect, face_ti)
                    {
                        if lw > 0 && lh > 0 {
                            let lu = (dot4(wp, fti.lm_vecs[0]) - face.lm_mins[0] as f32 + 0.5)
                                / lw as f32;
                            let lv = (dot4(wp, fti.lm_vecs[1]) - face.lm_mins[1] as f32 + 0.5)
                                / lh as f32;
                            [u0 + lu.clamp(0.0, 1.0) * us, v0 + lv.clamp(0.0, 1.0) * vs]
                        } else {
                            [0.0, 0.0]
                        }
                    } else {
                        [0.0, 0.0]
                    };
                    vertices.push(WorldVertex {
                        pos: [
                            wp[0] + fnrm[0] * 0.35,
                            wp[1] + fnrm[1] * 0.35,
                            wp[2] + fnrm[2] * 0.35,
                        ],
                        normal: fnrm,
                        uv: map_uv(p2),
                        lm_uv,
                        color: v_col,
                        tex_id: rt.slot,
                        tex_id2: 0,
                        blend_flags: v_flags,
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

        // Fallback ONLY for targetless overlays (`face_count == 0`): never emit unclipped quads
        // for brush/displacement overlays whose clipped intersection was empty (prevents floating
        // decals poking through adjacent walls!).
        if !emitted_clipped && face_count == 0 {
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
                    color: fallback_color,
                    tex_id: rt.slot,
                    tex_id2: 0,
                    blend_flags: fallback_flags,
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
    prop_mat_map: &FxHashMap<(usize, i32, usize), PropMatResolved>,
    assets: &AssetStore,
    bsp_tree: &BspTree,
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

    // Precompute per-model local bounding `(center, radius)` for fast `world_lights` culling & per-prop LOS
    let mdl_bounds: Vec<([f32; 3], f32)> = mdl_cache
        .iter()
        .map(|opt| {
            opt.as_ref()
                .map(|m| {
                    if m.vertices.is_empty() {
                        return ([0.0; 3], 64.0);
                    }
                    let mut bmin = [f32::MAX; 3];
                    let mut bmax = [f32::MIN; 3];
                    for v in &m.vertices {
                        for k in 0..3 {
                            bmin[k] = bmin[k].min(v.pos[k]);
                            bmax[k] = bmax[k].max(v.pos[k]);
                        }
                    }
                    let c = [
                        0.5 * (bmin[0] + bmax[0]),
                        0.5 * (bmin[1] + bmax[1]),
                        0.5 * (bmin[2] + bmax[2]),
                    ];
                    let mut r2 = 0.0f32;
                    for v in &m.vertices {
                        let d2 = dist3_sq(v.pos, c);
                        if d2 > r2 {
                            r2 = d2;
                        }
                    }
                    (c, r2.sqrt() + 16.0)
                })
                .unwrap_or(([0.0; 3], 64.0))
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
        let mdl_bounds_ref = &mdl_bounds;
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
                let mut nearby_scored: Vec<(f32, WorldLight)> = Vec::with_capacity(32);
                let mut nearby_lights: Vec<WorldLight> = Vec::with_capacity(16);
                let mut seen_wl_stamp: Vec<u32> = Vec::new();
                let mut cur_wl_stamp: u32 = 0;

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

                        // Pick PVS stage from the prop's BSP leaves; defer `eval_leaf_ambient_at_leaf`
                        // lazily until a vertex actually misses `.vhv` (skips ~90%+ of HDR static props!).
                        let mut cube: Option<AmbientCube> = None;
                        let mut prop_stage = STAGE_INVALID;
                        for li in 0..inst.p_leaf_cnt.min(64) {
                            if let Some(&leaf_id) = sprp.prop_leaves.get(inst.first_leaf + li) {
                                let l_idx = leaf_id as usize;
                                if let Some(&st) = bsp_tree.leaf_stage.get(l_idx) {
                                    if st != STAGE_INVALID {
                                        prop_stage = st;
                                        break;
                                    }
                                }
                            }
                        }
                        if prop_stage == STAGE_INVALID {
                            prop_stage = bsp_tree.raw_stage_for_pos(inst.origin);
                        }
                        if prop_stage == STAGE_INVALID {
                            prop_stage = bsp_tree.nearest_stage_for_pos(inst.origin);
                        }
                        if prop_stage == STAGE_OFFMAP {
                            continue;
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
                        let (local_center, local_radius) = mdl_bounds_ref[inst.prop_type];
                        let prop_radius = local_radius * inst.uniform_scale;
                        let rc = mul_mat3(rot, local_center);
                        let world_center = [
                            rc[0] * inst.uniform_scale + inst.origin[0],
                            rc[1] * inst.uniform_scale + inst.origin[1],
                            rc[2] * inst.uniform_scale + inst.origin[2],
                        ];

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
                                                let lo_cube = inst.lighting_origin.and_then(|lo| {
                                                    let l_idx = bsp_tree.point_leaf(lo)?;
                                                    bsp_tree.eval_leaf_ambient_at_leaf(l_idx, lo)
                                                });
                                                cube = lo_cube;
                                                if cube.is_none() {
                                                    for li in 0..inst.p_leaf_cnt.min(16) {
                                                        if let Some(&leaf_id) =
                                                            sprp.prop_leaves.get(inst.first_leaf + li)
                                                        {
                                                            if let Some(c) = bsp_tree
                                                                .eval_leaf_ambient_at_leaf(
                                                                    leaf_id as usize,
                                                                    inst.origin,
                                                                )
                                                            {
                                                                cube = Some(c);
                                                                break;
                                                            }
                                                        }
                                                    }
                                                }
                                                nearby_scored.clear();
                                                nearby_lights.clear();
                                                let probe = if lo_cube.is_some() {
                                                    inst.lighting_origin.unwrap_or(world_center)
                                                } else {
                                                    world_center
                                                };
                                                let lift = (prop_radius * 0.45).clamp(16.0, 64.0);
                                                let probe_up = [
                                                    world_center[0],
                                                    world_center[1],
                                                    world_center[2] + lift,
                                                ];
                                                let mut eval_cand = |wl: &WorldLight| {
                                                    let dx = wl.origin[0] - world_center[0];
                                                    let dy = wl.origin[1] - world_center[1];
                                                    let dz = wl.origin[2] - world_center[2];
                                                    let max_r = if wl.radius > 1.0 {
                                                        wl.radius
                                                    } else {
                                                        1400.0
                                                    };
                                                    let r = max_r + prop_radius;
                                                    let d2 = dx * dx + dy * dy + dz * dz;
                                                    if d2 > r * r {
                                                        return;
                                                    }
                                                    let dist = d2.sqrt();
                                                    let d_min = (dist - prop_radius).max(8.0);
                                                    let falloff_ub = match wl.ltype {
                                                        0 => 1.0 / (d_min * d_min),
                                                        1 | 2 => {
                                                            1.0 / (wl.const_attn
                                                                + wl.lin_attn * d_min
                                                                + wl.quad_attn * d_min * d_min)
                                                                .max(1.0)
                                                        }
                                                        _ => return,
                                                    };
                                                    let max_c = wl.intensity[0]
                                                        .max(wl.intensity[1])
                                                        .max(wl.intensity[2]);
                                                    let peak = max_c * falloff_ub * lm_scale;
                                                    if peak < 0.012 {
                                                        return;
                                                    }
                                                    if bsp_tree.has_los(probe, wl.origin)
                                                        || bsp_tree.has_los(probe_up, wl.origin)
                                                    {
                                                        nearby_scored.push((peak, *wl));
                                                    }
                                                };
                                                if !bsp_tree.wl_grid.for_each_in_xy_radius(
                                                    world_center,
                                                    prop_radius,
                                                    &mut seen_wl_stamp,
                                                    &mut cur_wl_stamp,
                                                    bsp_tree.world_lights.len(),
                                                    |li| eval_cand(&bsp_tree.world_lights[li]),
                                                ) {
                                                    for wl in &bsp_tree.world_lights {
                                                        eval_cand(wl);
                                                    }
                                                }
                                                const MAX_PROP_LIGHTS: usize = 12;
                                                if nearby_scored.len() > MAX_PROP_LIGHTS {
                                                    nearby_scored.select_nth_unstable_by(
                                                        MAX_PROP_LIGHTS,
                                                        |a, b| b.0.total_cmp(&a.0),
                                                    );
                                                    nearby_scored.truncate(MAX_PROP_LIGHTS);
                                                }
                                                for &(_, wl) in &nearby_scored {
                                                    nearby_lights.push(wl);
                                                }
                                            }
                                            let wl_c = BspTree::eval_world_lights_from_slice_no_los(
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
    fn fmt_vhv<'a>(buf: &'a mut [u8; 32], prefix: &[u8], idx: usize) -> &'a str {
        let mut n = prefix.len();
        buf[..n].copy_from_slice(prefix);
        let mut tmp = [0u8; 20];
        let mut tlen = 0usize;
        let mut v = idx;
        if v == 0 {
            tmp[0] = b'0';
            tlen = 1;
        } else {
            while v > 0 {
                tmp[tlen] = b'0' + (v % 10) as u8;
                v /= 10;
                tlen += 1;
            }
        }
        for k in (0..tlen).rev() {
            buf[n] = tmp[k];
            n += 1;
        }
        let suf = b".vhv";
        buf[n..n + suf.len()].copy_from_slice(suf);
        n += suf.len();
        unsafe { std::str::from_utf8_unchecked(&buf[..n]) }
    }
    let mut name_buf = [0u8; 32];
    let Some(bytes) = (if is_hdr {
        pak.read_file(fmt_vhv(&mut name_buf, b"sp_hdr_", prop_idx))
            .or_else(|| pak.read_file(fmt_vhv(&mut name_buf, b"sp_", prop_idx)))
    } else {
        pak.read_file(fmt_vhv(&mut name_buf, b"sp_", prop_idx))
            .or_else(|| pak.read_file(fmt_vhv(&mut name_buf, b"sp_hdr_", prop_idx)))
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

/// Parse static point, spotlight, surface lamps, and VRAD-baked `emit_skylight` / `emit_skyambient`
/// from `LUMP_WORLDLIGHTS_HDR` (fallback `LUMP_WORLDLIGHTS`).
fn parse_world_lights_raw(raw: &[u8]) -> ParsedWorldLights {
    if raw.len() < 88 {
        return ParsedWorldLights {
            local: Vec::new(),
            skylight: None,
            skyambient: None,
        };
    }
    let mut lights = Vec::with_capacity(raw.len() / 88);
    let mut skylight: Option<([f32; 3], [f32; 3])> = None;
    let mut skyambient: Option<[f32; 3]> = None;
    for c in raw.chunks_exact(88) {
        let ltype = i32_le(c, 40);
        let intensity = [f32_le(c, 12), f32_le(c, 16), f32_le(c, 20)];
        let normal = norm3([f32_le(c, 24), f32_le(c, 28), f32_le(c, 32)]);
        let flags = i32_le(c, 84);
        match ltype {
            3 => {
                // `emit_skylight` (sun) — keep first valid VRAD sun (matches `lightcache.cpp:1361`)
                if skylight.is_none()
                    && (intensity[0] > 0.0 || intensity[1] > 0.0 || intensity[2] > 0.0)
                {
                    skylight = Some((intensity, normal));
                }
                continue;
            }
            5 => {
                // `emit_skyambient`
                if skyambient.is_none()
                    && (intensity[0] > 0.0 || intensity[1] > 0.0 || intensity[2] > 0.0)
                {
                    skyambient = Some(intensity);
                }
                continue;
            }
            0 => {
                // `emit_surface` lights flagged `DWL_FLAGS_INAMBIENTCUBE` are already baked into
                // `LUMP_LEAF_AMBIENT_LIGHTING*` (`vrad/leaf_ambient_lighting.cpp:104`).
                if (flags & DWL_FLAGS_INAMBIENTCUBE) != 0 {
                    continue;
                }
            }
            1 | 2 => {}
            _ => continue,
        }
        if intensity[0] <= 0.01 && intensity[1] <= 0.01 && intensity[2] <= 0.01 {
            continue;
        }
        lights.push(WorldLight {
            origin: [f32_le(c, 0), f32_le(c, 4), f32_le(c, 8)],
            intensity,
            normal,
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
    ParsedWorldLights {
        local: lights,
        skylight,
        skyambient,
    }
}

/// Parse ALL `LUMP_LEAF_AMBIENT_INDEX*` + `LUMP_LEAF_AMBIENT_LIGHTING*` samples (preserving exact
/// packed `(x, y, z)` sample positions and solid-leaf neighbor forwarding for `Mod_LeafAmbientColorAtPos`).
fn parse_leaf_ambient_raw(idx_raw: &[u8], lit_raw: &[u8]) -> ParsedLeafAmbient {
    if idx_raw.is_empty() || lit_raw.is_empty() {
        return ParsedLeafAmbient {
            leaf_idx: Vec::new(),
            samples: Vec::new(),
        };
    }

    let leaf_idx: Vec<(u16, u16)> = idx_raw
        .chunks_exact(4)
        .map(|c| (u16_le(c, 0), u16_le(c, 2)))
        .collect();

    let mut samples = Vec::with_capacity(lit_raw.len() / 28);
    for c in lit_raw.chunks_exact(28) {
        samples.push(LeafAmbientSample {
            raw_faces: [
                [c[0], c[1], c[2], c[3]],
                [c[4], c[5], c[6], c[7]],
                [c[8], c[9], c[10], c[11]],
                [c[12], c[13], c[14], c[15]],
                [c[16], c[17], c[18], c[19]],
                [c[20], c[21], c[22], c[23]],
            ],
            pos_u8: [c[24], c[25], c[26]],
            _pad: 0,
        });
    }

    ParsedLeafAmbient { leaf_idx, samples }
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
    let mut seed_submodels = Vec::new();
    let mut pending_seed_props: Vec<(BspSeedProp, Option<String>)> = Vec::new();
    // targetname (lowercase) -> (classname_lower, start_disabled, parentname_lower)
    let mut target_meta: FxHashMap<String, (String, bool, Option<String>)> = FxHashMap::default();
    let mut target_origins: FxHashMap<String, [f32; 3]> = FxHashMap::default();
    let mut pending_lighting_origins: Vec<([f32; 3], String)> = Vec::new();
    let mut map_spotlights: Vec<MapSpotlight> = Vec::new();
    let mut pending_light_glows: Vec<(MapLightGlow, bool)> = Vec::new();
    struct PendingRopeNode {
        origin: [f32; 3],
        next_key: String,
        slack: f32,
        width: f32,
        subdiv: u8,
        color: [f32; 3],
    }
    let mut rope_origins: FxHashMap<String, [f32; 3]> = FxHashMap::default();
    let mut pending_ropes: Vec<PendingRopeNode> = Vec::new();
    let mut got_light_env = false;
    let mut got_fog = false;
    let mut got_shadow_ctrl = false;
    let mut color_lut_file: Option<(String, f32)> = None;
    let mut tonemap_min: Option<f32> = None;
    let mut tonemap_max: Option<f32> = None;
    let mut tonemap_bloom: Option<f32> = None;

    let mut cur: FxHashMap<String, String> = FxHashMap::default();
    let mut on_map_spawn: Vec<String> = Vec::new();
    for line in text.lines() {
        let s = line.trim();
        if s == "{" {
            cur.clear();
            on_map_spawn.clear();
        } else if s == "}" {
            if let Some(orig) = cur.get("origin").and_then(|v| parse_vec3(v)) {
                if let Some(tn) = cur.get("targetname").filter(|t| !t.is_empty()) {
                    target_origins.entry(tn.to_ascii_lowercase()).or_insert(orig);
                }
                if let Some(lo) = cur.get("lightingorigin").filter(|t| !t.is_empty()) {
                    pending_lighting_origins.push((orig, lo.to_ascii_lowercase()));
                }
            }
            let cn = cur.get("classname").map(|x| x.as_str()).unwrap_or("");
            if let Some(tn) = cur.get("targetname").filter(|t| !t.is_empty()) {
                let start_dis = cur.get("startdisabled").map(|s| s == "1").unwrap_or(false);
                let par = cur
                    .get("parentname")
                    .filter(|p| !p.is_empty())
                    .map(|p| p.to_ascii_lowercase());
                target_meta
                    .entry(tn.to_ascii_lowercase())
                    .or_insert_with(|| (cn.to_ascii_lowercase(), start_dis, par));
            }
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
                    let fog_color2 = cur
                        .get("fogcolor2")
                        .and_then(|v| parse_rgb255(v))
                        .unwrap_or(fog_color);
                    let fog_blend = cur
                        .get("fogblend")
                        .map(|v| v.trim() != "0")
                        .unwrap_or(false);
                    let fog_dir = parse_fog_primary_dir(&cur);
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
                        .unwrap_or(1.0)
                        .clamp(0.0, 1.0);
                    // Exact Valve `CSkyCamera` default (`game/server/SkyCamera.cpp`): `m_skyboxData.fog.enable`
                    // starts `false`; maps omitting `fogenable` (e.g. `cp_snakewater_final1`) have NO 3D skybox fog!
                    let fog_enable = cur
                        .get("fogenable")
                        .map(|v| v.trim() != "0")
                        .unwrap_or(false);
                    let tname = cur.get("targetname").cloned().unwrap_or_default();
                    sky_cameras.push((
                        tname,
                        SkyCameraInfo {
                            origin,
                            scale,
                            fog_color,
                            fog_color2,
                            fog_dir,
                            fog_blend,
                            fog_start,
                            fog_end,
                            fog_max_density,
                            fog_enable,
                        },
                    ));
                }
                "light_environment" if !got_light_env => {
                    got_light_env = true;
                    // Exact Valve `SetupLightNormalFromProps` (`public/map_utils.cpp:13-47`):
                    // Hammer `pitch` is negative for downward sun rays (e.g. `-55` -> `sin(-55°) = -0.82`),
                    // so shine direction has `+sin(pitch)` and sun-toward direction is `-shine`.
                    let angles = cur
                        .get("angles")
                        .and_then(|v| parse_vec3(v))
                        .unwrap_or([-45.0, 200.0, 0.0]);
                    let angle_key = cur
                        .get("angle")
                        .and_then(|v| v.trim().parse::<f32>().ok())
                        .unwrap_or(0.0);
                    let yaw_deg = if angle_key != 0.0 && angle_key != -1.0 && angle_key != -2.0 {
                        angle_key
                    } else {
                        angles[1]
                    };
                    let pitch_key = cur
                        .get("pitch")
                        .and_then(|v| v.trim().parse::<f32>().ok())
                        .unwrap_or(0.0);
                    let pitch_deg = if pitch_key != 0.0 { pitch_key } else { angles[0] };
                    let p = pitch_deg.to_radians();
                    let y = yaw_deg.to_radians();
                    let shine = if angle_key == -1.0 {
                        [0.0, 0.0, 1.0]
                    } else if angle_key == -2.0 {
                        [0.0, 0.0, -1.0]
                    } else {
                        [p.cos() * y.cos(), p.cos() * y.sin(), p.sin()]
                    };
                    env.sun_dir = norm3([-shine[0], -shine[1], (-shine[2]).max(0.08)]);

                    // Exact Valve VRAD `LightForString` linear HDR irradiance fallback (`vrad/lightmap.cpp:1088-1116`),
                    // overridden by `LUMP_WORLDLIGHTS_HDR` `emit_skylight`/`emit_skyambient` when present.
                    let light_str = cur
                        .get("_lighthdr")
                        .filter(|v| !v.starts_with("-1"))
                        .or_else(|| cur.get("_light"));
                    if let Some((rgb, bright)) = light_str.and_then(|v| parse_light_rgba(v)) {
                        let scale_hdr = cur
                            .get("_lightscalehdr")
                            .and_then(|v| v.trim().parse::<f32>().ok())
                            .unwrap_or(1.0)
                            .clamp(0.1, 4.0);
                        let gain = ((bright * scale_hdr) / 255.0).clamp(0.05, 8.0);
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
                            .clamp(0.1, 4.0);
                        let gain = ((bright * scale_hdr) / 255.0).clamp(0.02, 5.0);
                        env.ambient_color = [rgb[0] * gain, rgb[1] * gain, rgb[2] * gain];
                    }
                }
                "env_fog_controller" if !got_fog => {
                    got_fog = true;
                    // Exact Valve `CFogController` constructor default (`game/server/fogcontroller.cpp:104`): `false`
                    let enabled = cur
                        .get("fogenable")
                        .map(|v| v.trim() != "0")
                        .unwrap_or(false);
                    if let Some(rgb) = cur.get("fogcolor").and_then(|v| parse_rgb255(v)) {
                        env.fog_color = rgb;
                    }
                    env.fog_color2 = cur
                        .get("fogcolor2")
                        .and_then(|v| parse_rgb255(v))
                        .unwrap_or(env.fog_color);
                    env.fog_blend = cur
                        .get("fogblend")
                        .map(|v| v.trim() != "0")
                        .unwrap_or(false);
                    env.fog_dir = parse_fog_primary_dir(&cur);
                    if let Some(fs) = cur.get("fogstart").and_then(|v| v.trim().parse::<f32>().ok())
                    {
                        env.fog_start = fs;
                    }
                    if let Some(fe) = cur.get("fogend").and_then(|v| v.trim().parse::<f32>().ok()) {
                        env.fog_end = fe.max(env.fog_start + 1.0);
                    }
                    if let Some(fd) = cur
                        .get("fogmaxdensity")
                        .and_then(|v| v.trim().parse::<f32>().ok())
                    {
                        env.fog_max_density = if enabled { fd.clamp(0.0, 1.0) } else { 0.0 };
                    } else if !enabled {
                        env.fog_max_density = 0.0;
                    } else {
                        env.fog_max_density = 1.0;
                    }
                }
                "shadow_control" if !got_shadow_ctrl => {
                    got_shadow_ctrl = true;
                    env.has_shadow_control = true;
                    // Exact Valve `CShadowControl` defaults (`game/server/shadowcontrol.cpp`)
                    env.shadow_dir = norm3([0.2, 0.2, -2.0]);
                    env.shadow_max_dist = 50.0;
                    if let Some(rgb) = cur.get("color").and_then(|v| parse_rgb255(v)) {
                        env.shadow_color = rgb;
                    }
                    if let Some(d) = cur
                        .get("distance")
                        .and_then(|v| v.trim().parse::<f32>().ok())
                        .filter(|d| d.is_finite() && *d > 0.0)
                    {
                        env.shadow_max_dist = d.clamp(24.0, 256.0);
                    }
                    if cur
                        .get("disableallshadows")
                        .map(|v| v.trim() == "1")
                        .unwrap_or(false)
                    {
                        env.shadows_disabled = true;
                    }
                    let mut got_angles = false;
                    if let Some(mut ang) = cur.get("angles").and_then(|v| parse_vec3(v)) {
                        got_angles = true;
                        if ang[0] == 0.0 && ang[1] == 0.0 && ang[2] == 0.0 {
                            ang = [80.0, 30.0, 0.0];
                        }
                        let p = ang[0].to_radians();
                        let y = ang[1].to_radians();
                        let dir = [p.cos() * y.cos(), p.cos() * y.sin(), -p.sin()];
                        env.shadow_dir = norm3([dir[0], dir[1], dir[2].min(-0.25)]);
                    }
                    if !got_angles {
                        if let Some(dir) = cur.get("direction").and_then(|v| parse_vec3(v)) {
                            let len_sq = dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2];
                            if len_sq > 1e-6 {
                                let nd = norm3(dir);
                                env.shadow_dir = norm3([nd[0], nd[1], nd[2].min(-0.25)]);
                            }
                        }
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
                "func_door" | "func_door_rotating" | "func_movelinear" | "func_rotating" => {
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
                                    seed_submodels.push(BrushEntityInstance {
                                        model_idx,
                                        origin,
                                        angles,
                                    });
                                }
                            }
                        }
                    }
                }
                "prop_dynamic" | "prop_dynamic_override" | "prop_door_rotating" => {
                    let disabled = cur.get("startdisabled").map(|s| s == "1").unwrap_or(false);
                    let render_mode = cur
                        .get("rendermode")
                        .and_then(|v| v.trim().parse::<u8>().ok())
                        .unwrap_or(0);
                    let render_amt = cur
                        .get("renderamt")
                        .and_then(|v| v.trim().parse::<u8>().ok())
                        .unwrap_or(255);
                    let effects = cur
                        .get("effects")
                        .and_then(|v| v.trim().parse::<u32>().ok())
                        .unwrap_or(0);
                    let hidden = disabled
                        || render_mode == 10
                        || (render_mode != 0 && render_amt == 0)
                        || (effects & (0x0020 | 0x0001)) != 0;
                    if !hidden {
                        if let (Some(raw_m), Some(origin)) = (
                            cur.get("model").filter(|m| !m.is_empty()),
                            cur.get("origin").and_then(|v| parse_vec3(v)),
                        ) {
                            let model = raw_m.trim().replace('\\', "/").to_ascii_lowercase();
                            if model.ends_with(".mdl")
                                && !model.starts_with("models/editor/")
                                && !model.starts_with("models/error")
                            {
                                let angles = cur
                                    .get("angles")
                                    .and_then(|v| parse_vec3(v))
                                    .unwrap_or([0.0; 3]);
                                let skin = cur
                                    .get("skin")
                                    .and_then(|v| v.trim().parse::<i32>().ok())
                                    .unwrap_or(0)
                                    .clamp(-128, 127) as i8;
                                let body = cur
                                    .get("body")
                                    .or_else(|| cur.get("setbodygroup"))
                                    .and_then(|v| v.trim().parse::<i32>().ok())
                                    .unwrap_or(0)
                                    .clamp(0, u16::MAX as i32) as u16;
                                let scale = cur
                                    .get("modelscale")
                                    .and_then(|v| v.trim().parse::<f32>().ok())
                                    .filter(|s| s.is_finite() && *s > 0.05 && *s < 20.0)
                                    .unwrap_or(1.0);
                                let parent = cur
                                    .get("parentname")
                                    .filter(|p| !p.is_empty())
                                    .map(|p| p.to_ascii_lowercase());
                                pending_seed_props.push((
                                    BspSeedProp {
                                        model,
                                        origin,
                                        angles,
                                        skin,
                                        body,
                                        scale,
                                        stage: 0,
                                        cluster: -1,
                                        kind: BspSeedKind::PropDynamic,
                                        cp_models: None,
                                    },
                                    parent,
                                ));
                            }
                        }
                    }
                }
                "item_healthkit_small"
                | "item_healthkit_medium"
                | "item_healthkit_full"
                | "item_ammopack_small"
                | "item_ammopack_medium"
                | "item_ammopack_full" => {
                    let disabled = cur.get("startdisabled").map(|s| s == "1").unwrap_or(false);
                    if !disabled {
                        if let Some(origin) = cur.get("origin").and_then(|v| parse_vec3(v)) {
                            let default_model = match cn {
                                "item_healthkit_small" => "models/items/medkit_small.mdl",
                                "item_healthkit_medium" => "models/items/medkit_medium.mdl",
                                "item_healthkit_full" => "models/items/medkit_large.mdl",
                                "item_ammopack_small" => "models/items/ammopack_small.mdl",
                                "item_ammopack_medium" => "models/items/ammopack_medium.mdl",
                                _ => "models/items/ammopack_large.mdl",
                            };
                            let model = cur
                                .get("powerup_model")
                                .filter(|m| !m.trim().is_empty())
                                .map(|m| m.trim().replace('\\', "/").to_ascii_lowercase())
                                .filter(|m| m.ends_with(".mdl"))
                                .unwrap_or_else(|| default_model.to_string());
                            let angles = cur
                                .get("angles")
                                .and_then(|v| parse_vec3(v))
                                .unwrap_or([0.0; 3]);
                            pending_seed_props.push((
                                BspSeedProp {
                                    model,
                                    origin,
                                    angles,
                                    skin: 0,
                                    body: 0,
                                    scale: 1.0,
                                    stage: 0,
                                    cluster: -1,
                                    kind: BspSeedKind::Pickup,
                                    cp_models: None,
                                },
                                None,
                            ));
                        }
                    }
                }
                "team_control_point" => {
                    let disabled = cur.get("startdisabled").map(|s| s == "1").unwrap_or(false);
                    let spawnflags = cur
                        .get("spawnflags")
                        .and_then(|v| v.trim().parse::<u32>().ok())
                        .unwrap_or(0);
                    // `SF_CAP_POINT_HIDE_MODEL = 1 << 1` (`team_control_point.h:17`)
                    if !disabled && (spawnflags & 2) == 0 {
                        if let Some(origin) = cur.get("origin").and_then(|v| parse_vec3(v)) {
                            let cp_index = cur
                                .get("point_index")
                                .and_then(|v| v.trim().parse::<i32>().ok())
                                .unwrap_or(0)
                                .clamp(0, 7) as u8;
                            let default_owner = cur
                                .get("point_default_owner")
                                .and_then(|v| v.trim().parse::<i32>().ok())
                                .unwrap_or(0)
                                .clamp(0, 3) as u8;
                            let angles = cur
                                .get("angles")
                                .and_then(|v| parse_vec3(v))
                                .unwrap_or([0.0; 3]);
                            let norm_cp_mdl = |k: &str| -> String {
                                cur.get(k)
                                    .map(|m| m.trim().replace('\\', "/").to_ascii_lowercase())
                                    .filter(|m| m.ends_with(".mdl"))
                                    .unwrap_or_else(|| {
                                        "models/effects/cappoint_hologram.mdl".to_string()
                                    })
                            };
                            let m0 = norm_cp_mdl("team_model_0");
                            let m2 = norm_cp_mdl("team_model_2");
                            let m3 = norm_cp_mdl("team_model_3");
                            let skin = if default_owner == 0 {
                                2i8
                            } else {
                                (default_owner.saturating_sub(2)) as i8
                            };
                            pending_seed_props.push((
                                BspSeedProp {
                                    model: m0.clone(),
                                    origin,
                                    angles,
                                    skin,
                                    body: default_owner as u16,
                                    scale: 1.0,
                                    stage: 0,
                                    cluster: -1,
                                    kind: BspSeedKind::ControlPoint {
                                        cp_index,
                                        default_owner,
                                    },
                                    cp_models: Some([m0, m2, m3]),
                                },
                                None,
                            ));
                        }
                    }
                }
                "point_spotlight" => {
                    let disabled = cur.get("startdisabled").map(|s| s == "1").unwrap_or(false);
                    let spawnflags = cur
                        .get("spawnflags")
                        .and_then(|v| v.trim().parse::<u32>().ok())
                        .unwrap_or(0);
                    let has_parent = cur.get("parentname").is_some_and(|p| !p.trim().is_empty());
                    // `SF_SPOTLIGHT_START_LIGHT_ON = 0x1` (`game/server/point_spotlight.cpp:15`)
                    if !disabled && !has_parent && (spawnflags & 1) != 0 {
                        if let Some(origin) = cur.get("origin").and_then(|v| parse_vec3(v)) {
                            let ang = cur
                                .get("angles")
                                .and_then(|v| parse_vec3(v))
                                .unwrap_or([90.0, 0.0, 0.0]);
                            let p = ang[0].to_radians();
                            let y = ang[1].to_radians();
                            let dir = norm3([p.cos() * y.cos(), p.cos() * y.sin(), -p.sin()]);
                            let length = cur
                                .get("spotlightlength")
                                .and_then(|v| v.trim().parse::<f32>().ok())
                                .filter(|v| v.is_finite() && *v > 8.0)
                                .unwrap_or(256.0)
                                .clamp(16.0, 2048.0);
                            let width = cur
                                .get("spotlightwidth")
                                .and_then(|v| v.trim().parse::<f32>().ok())
                                .filter(|v| v.is_finite() && *v > 4.0)
                                .unwrap_or(64.0)
                                .clamp(8.0, 320.0);
                            let rgb = cur
                                .get("rendercolor")
                                .and_then(|v| parse_rgb255(v))
                                .unwrap_or([0.65, 0.62, 0.56]);
                            let amt = cur
                                .get("renderamt")
                                .and_then(|v| v.trim().parse::<f32>().ok())
                                .unwrap_or(255.0)
                                .clamp(0.0, 255.0)
                                / 255.0;
                            let hdr_sc = cur
                                .get("hdrcolorscale")
                                .and_then(|v| v.trim().parse::<f32>().ok())
                                .filter(|v| v.is_finite() && *v > 0.0)
                                .unwrap_or(1.0)
                                .clamp(0.1, 4.0);
                            let end = [
                                origin[0] + dir[0] * length,
                                origin[1] + dir[1] * length,
                                origin[2] + dir[2] * length,
                            ];
                            map_spotlights.push(MapSpotlight {
                                origin,
                                end,
                                dir,
                                width,
                                color: [rgb[0] * hdr_sc, rgb[1] * hdr_sc, rgb[2] * hdr_sc],
                                alpha: amt,
                            });
                        }
                    }
                }
                "env_sprite" => {
                    let disabled = cur.get("startdisabled").map(|s| s == "1").unwrap_or(false);
                    let has_parent = cur.get("parentname").is_some_and(|p| !p.trim().is_empty());
                    let has_name = cur.get("targetname").is_some_and(|t| !t.trim().is_empty());
                    let spawnflags = cur
                        .get("spawnflags")
                        .and_then(|v| v.trim().parse::<u32>().ok())
                        .unwrap_or(0);
                    let rm = cur
                        .get("rendermode")
                        .and_then(|v| v.trim().parse::<u32>().ok())
                        .unwrap_or(0);
                    // Render static glow/additive sprites (`kRenderGlow=3`, `kRenderTransAdd=5`, `kRenderWorldGlow=9`)
                    // that are either unnamed (always-on map fixtures) or explicitly `SF_SPRITE_STARTON` (`0x1`).
                    if !disabled
                        && !has_parent
                        && matches!(rm, 3 | 5 | 9)
                        && (!has_name || (spawnflags & 1) != 0)
                    {
                        if let Some(origin) = cur.get("origin").and_then(|v| parse_vec3(v)) {
                            let scale = cur
                                .get("scale")
                                .and_then(|v| v.trim().parse::<f32>().ok())
                                .filter(|v| v.is_finite() && *v > 0.01)
                                .unwrap_or(1.0)
                                .clamp(0.1, 4.0);
                            let rgb = cur
                                .get("rendercolor")
                                .and_then(|v| parse_rgb255(v))
                                .unwrap_or([0.85, 0.72, 0.50]);
                            let amt = cur
                                .get("renderamt")
                                .and_then(|v| v.trim().parse::<f32>().ok())
                                .unwrap_or(255.0)
                                .clamp(0.0, 255.0)
                                / 255.0;
                            let hdr_sc = cur
                                .get("hdrcolorscale")
                                .and_then(|v| v.trim().parse::<f32>().ok())
                                .filter(|v| v.is_finite() && *v > 0.0)
                                .unwrap_or(1.0)
                                .clamp(0.1, 4.0);
                            let sc = amt * hdr_sc;
                            if sc > 0.02 {
                                pending_light_glows.push((
                                    MapLightGlow {
                                        origin,
                                        radius: (scale * 24.0).clamp(8.0, 72.0),
                                        color: [rgb[0] * sc, rgb[1] * sc, rgb[2] * sc],
                                        max_dist: 1800.0,
                                        outer_max_dist: 2800.0,
                                    },
                                    rm == 9,
                                ));
                            }
                        }
                    }
                }
                "env_lightglow" => {
                    let disabled = cur.get("startdisabled").map(|s| s == "1").unwrap_or(false);
                    let has_parent = cur.get("parentname").is_some_and(|p| !p.trim().is_empty());
                    if !disabled && !has_parent {
                        if let Some(origin) = cur.get("origin").and_then(|v| parse_vec3(v)) {
                            let hsz = cur
                                .get("horizontalglowsize")
                                .and_then(|v| v.trim().parse::<f32>().ok())
                                .unwrap_or(30.0);
                            let vsz = cur
                                .get("verticalglowsize")
                                .and_then(|v| v.trim().parse::<f32>().ok())
                                .unwrap_or(30.0);
                            let radius = (0.5 * (hsz + vsz)).clamp(6.0, 80.0);
                            let max_dist = cur
                                .get("maxdist")
                                .and_then(|v| v.trim().parse::<f32>().ok())
                                .filter(|v| v.is_finite() && *v > 0.0)
                                .unwrap_or(256.0);
                            let outer_max_dist = cur
                                .get("outermaxdist")
                                .and_then(|v| v.trim().parse::<f32>().ok())
                                .filter(|v| v.is_finite() && *v > 0.0)
                                .unwrap_or(800.0)
                                .max(max_dist + 64.0);
                            let rgb = cur
                                .get("rendercolor")
                                .and_then(|v| parse_rgb255(v))
                                .unwrap_or([0.55, 0.55, 0.55]);
                            let hdr_sc = cur
                                .get("hdrcolorscale")
                                .and_then(|v| v.trim().parse::<f32>().ok())
                                .filter(|v| v.is_finite() && *v > 0.0)
                                .unwrap_or(1.0)
                                .clamp(0.1, 4.0);
                            pending_light_glows.push((
                                MapLightGlow {
                                    origin,
                                    radius,
                                    color: [rgb[0] * hdr_sc, rgb[1] * hdr_sc, rgb[2] * hdr_sc],
                                    max_dist,
                                    outer_max_dist,
                                },
                                false,
                            ));
                        }
                    }
                }
                "move_rope" | "keyframe_rope" => {
                    let has_parent = cur.get("parentname").is_some_and(|p| !p.trim().is_empty());
                    if !has_parent {
                        if let Some(origin) = cur.get("origin").and_then(|v| parse_vec3(v)) {
                            if let Some(tn) = cur.get("targetname").filter(|t| !t.trim().is_empty()) {
                                rope_origins.insert(tn.trim().to_ascii_lowercase(), origin);
                            }
                            if let Some(nk) = cur.get("nextkey").filter(|t| !t.trim().is_empty()) {
                                let slack = cur
                                    .get("slack")
                                    .and_then(|v| v.trim().parse::<f32>().ok())
                                    .filter(|v| v.is_finite())
                                    .unwrap_or(25.0);
                                let width = cur
                                    .get("width")
                                    .and_then(|v| v.trim().parse::<f32>().ok())
                                    .filter(|v| v.is_finite() && *v > 0.1)
                                    .unwrap_or(2.0)
                                    .clamp(0.8, 10.0);
                                let subdiv = cur
                                    .get("subdiv")
                                    .and_then(|v| v.trim().parse::<u8>().ok())
                                    .unwrap_or(4);
                                let mat_l = cur
                                    .get("ropematerial")
                                    .map(|m| m.to_ascii_lowercase())
                                    .unwrap_or_default();
                                let color = if mat_l.contains("red") {
                                    [0.30, 0.035, 0.035]
                                } else if mat_l.contains("blue") {
                                    [0.035, 0.08, 0.24]
                                } else if mat_l.contains("chain") {
                                    [0.14, 0.14, 0.15]
                                } else if mat_l.contains("rope") {
                                    [0.22, 0.16, 0.095]
                                } else {
                                    [0.035, 0.037, 0.042]
                                };
                                pending_ropes.push(PendingRopeNode {
                                    origin,
                                    next_key: nk.trim().to_ascii_lowercase(),
                                    slack,
                                    width,
                                    subdiv,
                                    color,
                                });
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

    // Exact Valve `GetExposureRange` (`game/client/viewpostprocess.cpp:778-810`):
    // if `AutoExposureMin > AutoExposureMax` (e.g. `cp_sunshine` [0.8, 0.6]), clamp `max = min`!
    let (tm_lo, tm_hi) = match (tonemap_min, tonemap_max) {
        (Some(lo), Some(hi)) => (lo, hi.max(lo)),
        (Some(lo), None) => (lo, lo.max(1.0)),
        (None, Some(hi)) => (hi.min(0.55), hi),
        (None, None) => (0.55, 1.00),
    };
    env.tonemap_min = tm_lo.clamp(0.25, 2.5);
    env.tonemap_max = tm_hi.clamp(env.tonemap_min, 3.0);
    env.tonemap_exposure = (0.5 * (env.tonemap_min + env.tonemap_max))
        .clamp(env.tonemap_min, env.tonemap_max);
    if let Some(bs) = tonemap_bloom {
        env.tonemap_bloom_scale = bs;
    }

    let mut prop_lighting_origins = Vec::with_capacity(pending_lighting_origins.len());
    for (prop_orig, target_lower) in pending_lighting_origins {
        if let Some(&light_orig) = target_origins.get(&target_lower) {
            prop_lighting_origins.push((prop_orig, light_orig));
        }
    }

    if !got_shadow_ctrl {
        // Exact Valve `CClientShadowMgr::Init()` defaults (`clientshadowmgr.cpp:1287-1289`)
        env.shadow_dir = norm3([0.1, 0.1, -1.0]);
        env.shadow_max_dist = 50.0;
    }

    let mut seed_props = Vec::with_capacity(pending_seed_props.len());
    for (mut sp, parent_opt) in pending_seed_props {
        if let Some(mut p_name) = parent_opt {
            let mut skip_prop = false;
            let mut door_parented = false;
            for _ in 0..4 {
                let Some((p_cn, p_dis, next_par)) = target_meta.get(&p_name) else {
                    break;
                };
                if *p_dis
                    || matches!(
                        p_cn.as_str(),
                        "func_tracktrain"
                            | "func_train"
                            | "func_tanktrain"
                            | "func_physbox"
                            | "prop_physics"
                            | "prop_physics_multiplayer"
                    )
                {
                    // Payload cart visuals (already FL_EDICT_ALWAYS), physics movers, or disabled parents
                    skip_prop = true;
                    break;
                }
                if matches!(
                    p_cn.as_str(),
                    "func_door"
                        | "func_door_rotating"
                        | "func_movelinear"
                        | "func_rotating"
                        | "prop_door_rotating"
                ) {
                    door_parented = true;
                }
                match next_par {
                    Some(np) => p_name = np.clone(),
                    None => break,
                }
            }
            if skip_prop {
                continue;
            }
            if door_parented && sp.kind == BspSeedKind::PropDynamic {
                sp.kind = BspSeedKind::DoorParentedProp;
            }
        }
        seed_props.push(sp);
    }

    // Filter `kRenderWorldGlow` (`rendermode = 9`) `env_sprite`s embedded directly inside opaque
    // `prop_dynamic` meshes (e.g. `cp_snakewater_final1` / `cp_outpost` `lantern001.mdl` at dz=+9..11 HU),
    // which Source's hardware occlusion query (`PixelVisibility_FractionVisible`, `glowproxysize=4`)
    // depth-occludes inside the opaque lantern body!
    let mut map_light_glows = Vec::with_capacity(pending_light_glows.len());
    for (g, is_world_glow) in pending_light_glows {
        if is_world_glow {
            let inside_prop = seed_props.iter().any(|sp| {
                let dx = g.origin[0] - sp.origin[0];
                let dy = g.origin[1] - sp.origin[1];
                let dz = g.origin[2] - sp.origin[2];
                dx * dx + dy * dy < 10.0 * 10.0 && dz >= -2.0 && dz <= 18.0
            });
            if inside_prop {
                continue;
            }
        }
        map_light_glows.push(g);
    }

    let mut map_ropes = Vec::with_capacity(pending_ropes.len());
    for rn in pending_ropes {
        if let Some(&p1) = rope_origins.get(&rn.next_key) {
            map_ropes.push(MapRope {
                p0: rn.origin,
                p1,
                slack: rn.slack,
                width: rn.width,
                subdiv: rn.subdiv,
                color: rn.color,
            });
        }
    }

    ParsedEntities {
        skyname,
        env,
        sky_cameras,
        brush_entities,
        seed_submodels,
        seed_props,
        color_lut_file,
        prop_lighting_origins,
        map_spotlights,
        map_light_glows,
        map_ropes,
    }
}

/// Bake static `move_rope` / `keyframe_rope` catenary cables into 3-sided tubular geometry
/// using Valve's `ROPESLACK_FUDGEFACTOR = -100` (`public/rope_shared.h:45`) and VRAD ambient lighting.
fn bake_ropes(
    ropes: &[MapRope],
    bsp_tree: &BspTree,
    env: &BspEnvironment,
    vertices: &mut Vec<WorldVertex>,
    stage_buckets: &mut [StageIndexBuckets],
    sky3d_buckets: &mut StageIndexBuckets,
) {
    if ropes.is_empty() || stage_buckets.is_empty() {
        return;
    }
    const RING_ANGLES: [(f32, f32); 3] = [
        (1.0, 0.0),
        (-0.5, 0.8660254),
        (-0.5, -0.8660254),
    ];
    let num_stages = stage_buckets.len();
    for rope in ropes {
        let d = sub3(rope.p1, rope.p0);
        let chord = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        if !chord.is_finite() || chord < 4.0 || chord > 16384.0 {
            continue;
        }
        // Valve `c_rope.cpp:1254`: `total_length = chord + slack + ROPESLACK_FUDGEFACTOR(-100)`
        let extra = (rope.slack - 100.0).max(0.0);
        let sag = if extra > 0.5 {
            (0.375 * chord * extra).sqrt().min(chord * 0.45)
        } else {
            (chord * 0.015).min(6.0)
        };
        let mid = [
            0.5 * (rope.p0[0] + rope.p1[0]),
            0.5 * (rope.p0[1] + rope.p1[1]),
            0.5 * (rope.p0[2] + rope.p1[2]) - sag,
        ];
        let raw_st = {
            let s0 = bsp_tree.raw_stage_for_pos(mid);
            if s0 != STAGE_INVALID {
                s0
            } else {
                let s1 = bsp_tree.raw_stage_for_pos(rope.p0);
                if s1 != STAGE_INVALID {
                    s1
                } else {
                    bsp_tree.raw_stage_for_pos(rope.p1)
                }
            }
        };
        let dst_idx: &mut Vec<u32> = if raw_st == STAGE_SKY3D {
            &mut sky3d_buckets.nocull
        } else {
            let si = if raw_st >= 0 && (raw_st as usize) < num_stages {
                raw_st as usize
            } else {
                0
            };
            &mut stage_buckets[si].nocull
        };

        let (amb_top, amb_bot, sun_vis) = bsp_tree.sample_entity_lighting(mid, env);
        let color = [
            (rope.color[0] * (amb_top[0] * 0.65 + amb_bot[0] * 0.35 + env.sun_color[0] * sun_vis * 0.35))
                .max(0.010),
            (rope.color[1] * (amb_top[1] * 0.65 + amb_bot[1] * 0.35 + env.sun_color[1] * sun_vis * 0.35))
                .max(0.010),
            (rope.color[2] * (amb_top[2] * 0.65 + amb_bot[2] * 0.35 + env.sun_color[2] * sun_vis * 0.35))
                .max(0.010),
        ];

        let segs = (rope.subdiv as usize).clamp(6, 12);
        let radius = (rope.width * 0.5).clamp(0.75, 5.0);
        let blend_flags = WORLD_FLAG_IS_PROP | WORLD_FLAG_NOCULL | 0xFFFF;
        let base_v = vertices.len() as u32;

        for i in 0..=segs {
            let t = i as f32 / segs as f32;
            let c = [
                rope.p0[0] + d[0] * t,
                rope.p0[1] + d[1] * t,
                rope.p0[2] + d[2] * t - 4.0 * sag * t * (1.0 - t),
            ];
            let tang = norm3([d[0], d[1], d[2] - 4.0 * sag * (1.0 - 2.0 * t)]);
            let ref_up = if tang[2].abs() < 0.92 {
                [0.0, 0.0, 1.0]
            } else {
                [1.0, 0.0, 0.0]
            };
            let u = norm3(cross3(tang, ref_up));
            let v = cross3(u, tang);
            for &(ca, sa) in &RING_ANGLES {
                let n = [
                    u[0] * ca + v[0] * sa,
                    u[1] * ca + v[1] * sa,
                    u[2] * ca + v[2] * sa,
                ];
                vertices.push(WorldVertex {
                    pos: [
                        c[0] + n[0] * radius,
                        c[1] + n[1] * radius,
                        c[2] + n[2] * radius,
                    ],
                    normal: n,
                    uv: [t, 0.5],
                    lm_uv: [0.0, 0.0],
                    color,
                    tex_id: 0,
                    tex_id2: 0,
                    blend_flags,
                });
            }
        }
        for i in 0..segs {
            let r0 = base_v + (i * 3) as u32;
            let r1 = base_v + ((i + 1) * 3) as u32;
            for k in 0..3u32 {
                let kn = (k + 1) % 3;
                dst_idx.push(r0 + k);
                dst_idx.push(r0 + kn);
                dst_idx.push(r1 + k);
                dst_idx.push(r0 + kn);
                dst_idx.push(r1 + kn);
                dst_idx.push(r1 + k);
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
        data: data.into(),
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

/// Exact bit-for-bit `2.0f32.powi(e_byte as i8 as i32)` via IEEE-754 exponent construction.
#[inline(always)]
fn exp_scale_u8(e_byte: u8) -> f32 {
    let e = e_byte as i8 as i32;
    if e >= -126 {
        f32::from_bits(((e + 127) as u32) << 23)
    } else if e == -127 {
        f32::from_bits(1u32 << 22)
    } else {
        f32::from_bits(1u32 << 21)
    }
}

/// Exact Valve `ColorRGBExp32ToVector` (`mathlib/color_conversion.cpp:454`) used for `LUMP_LEAF_AMBIENT_LIGHTING*`.
#[inline(always)]
fn decode_rgbexp32_cube(b: &[u8]) -> [f32; 3] {
    let scale = exp_scale_u8(b[3]);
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

/// Exact Valve `CFogController` / `CSkyCamera` primary fog direction:
/// when `use_angles` is `1`, converts `angles` `(pitch, yaw, roll)` via `AngleVectors`;
/// otherwise normalizes `fogdir` (defaulting to `[1, 0, 0]`).
fn parse_fog_primary_dir(cur: &FxHashMap<String, String>) -> [f32; 3] {
    let use_angles = cur
        .get("use_angles")
        .map(|v| v.trim() != "0")
        .unwrap_or(false);
    if use_angles {
        if let Some(ang) = cur.get("angles").and_then(|v| parse_vec3(v)) {
            let p = ang[0].to_radians();
            let y = ang[1].to_radians();
            return norm3([p.cos() * y.cos(), p.cos() * y.sin(), -p.sin()]);
        }
    }
    if let Some(dir) = cur.get("fogdir").and_then(|v| parse_vec3(v)) {
        let len_sq = dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2];
        if len_sq > 1e-6 {
            return norm3(dir);
        }
    }
    [1.0, 0.0, 0.0]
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
#[inline]
fn point_aabb_dist_sq(p: [f32; 3], mn: [f32; 3], mx: [f32; 3]) -> f32 {
    let mut d2 = 0.0f32;
    for k in 0..3 {
        if p[k] < mn[k] {
            let d = mn[k] - p[k];
            d2 += d * d;
        } else if p[k] > mx[k] {
            let d = p[k] - mx[k];
            d2 += d * d;
        }
    }
    d2
}
#[inline]
fn aabb_dist_sq(a_min: [f32; 3], a_max: [f32; 3], b_min: [f32; 3], b_max: [f32; 3]) -> f32 {
    let mut d2 = 0.0f32;
    for k in 0..3 {
        if a_max[k] < b_min[k] {
            let d = b_min[k] - a_max[k];
            d2 += d * d;
        } else if b_max[k] < a_min[k] {
            let d = a_min[k] - b_max[k];
            d2 += d * d;
        }
    }
    d2
}

// =============================================================================
// ZERO-COPY BINARY DISK CACHE (`bsp_<fp>.dfbsp`) FOR INSTANT MAP LOAD (0ms LZMA!)
// =============================================================================

const BSP_CACHE_MAGIC: &[u8; 8] = b"DFBSP001";

fn bsp_cache_key(bsp_path: &Path, tf_dir: &Path) -> Option<(std::path::PathBuf, u64)> {
    let bsp_fp = crate::cache::file_fingerprint(bsp_path)?;
    let tf_fp = crate::cache::tf_dir_fingerprint(tf_dir);
    let mut h = crate::cache::Hasher64::new();
    h.write_u64(bsp_fp);
    h.write_u64(tf_fp);
    let fp = h.finish();
    let path = crate::cache::cache_path("bsp", fp, "dfbsp")?;
    Some((path, fp))
}

fn write_stage_chunks<W: std::io::Write>(
    w: &mut crate::cache::BinWriter<W>,
    sc: &StageChunks,
) -> std::io::Result<()> {
    let write_chunks =
        |w: &mut crate::cache::BinWriter<W>, chunks: &[WorldChunk]| -> std::io::Result<()> {
            w.write_vec(chunks, |w, c| {
                w.write_pod(&c.range)?;
                w.write_u32(c.fast_count)?;
                w.write_f32x3(c.mins)?;
                w.write_f32x3(c.maxs)?;
                w.write_pod_slice(&c.clusters)?;
                w.write_u16(c.pvs_word_base)?;
                w.write_pod_slice(&c.pvs_words)
            })
        };
    write_chunks(w, &sc.opaque)?;
    write_chunks(w, &sc.nocull)
}

fn read_stage_chunks(r: &mut crate::cache::BinReader) -> Option<StageChunks> {
    let read_chunks = |r: &mut crate::cache::BinReader| -> Option<Vec<WorldChunk>> {
        r.read_vec(|r| {
            Some(WorldChunk {
                range: r.read_pod()?,
                fast_count: r.read_u32()?,
                mins: r.read_f32x3()?,
                maxs: r.read_f32x3()?,
                clusters: r.read_pod_vec()?,
                pvs_word_base: r.read_u16()?,
                pvs_words: r.read_pod_vec()?,
            })
        })
    };
    Some(StageChunks {
        opaque: read_chunks(r)?,
        nocull: read_chunks(r)?,
    })
}

impl BspTree {
    fn write_binary<W: std::io::Write>(
        &self,
        w: &mut crate::cache::BinWriter<W>,
    ) -> std::io::Result<()> {
        w.write_vec(&self.nodes, |w, n| {
            w.write_f32x3(n.plane_normal)?;
            w.write_f32(n.plane_dist)?;
            w.write_pod(&n.children)?;
            w.write_u8(n.plane_type)
        })?;
        w.write_pod_slice(&self.leaf_stage)?;
        w.write_pod_slice(&self.leaf_cluster)?;
        w.write_usize(self.num_clusters)?;
        w.write_pod_slice(&self.vis_raw)?;
        w.write_pod_slice(&self.leaf_flags)?;
        w.write_vec(&self.leaf_bounds, |w, &(mn, mx)| {
            w.write_f32x3(mn)?;
            w.write_f32x3(mx)
        })?;
        w.write_vec(&self.stage_bounds, |w, &(mn, mx)| {
            w.write_f32x3(mn)?;
            w.write_f32x3(mx)
        })?;
        w.write_opt(self.sky3d_bounds.as_ref(), |w, &(mn, mx)| {
            w.write_f32x3(mn)?;
            w.write_f32x3(mx)
        })?;
        w.write_vec(&self.leaf_ambient_idx, |w, &(a, b)| {
            w.write_u16(a)?;
            w.write_u16(b)
        })?;
        w.write_pod_slice(&self.leaf_ambient_samples)?;
        w.write_pod_slice(&self.brush_planes)?;
        w.write_pod_slice(&self.brush_sides)?;
        w.write_vec(&self.brushes, |w, &(a, b)| {
            w.write_u32(a)?;
            w.write_u16(b)
        })?;
        w.write_pod_slice(&self.brush_aabbs)?;
        w.write_pod_slice(&self.leaf_brushes)?;
        w.write_vec(&self.leaf_brush_ranges, |w, &(a, b, c)| {
            w.write_u32(a)?;
            w.write_u16(b)?;
            w.write_u16(c)
        })?;
        w.write_f32(self.lm_scale)?;
        w.write_pod_slice(&self.cubemap_probes)?;
        w.write_pod_slice(&self.world_lights)?;
        w.write_vec(&self.prop_lighting_origins, |w, &(a, b)| {
            w.write_f32x3(a)?;
            w.write_f32x3(b)
        })?;
        w.write_vec(&self.seed_submodels, |w, s| {
            w.write_usize(s.model_idx)?;
            w.write_f32x3(s.origin)?;
            w.write_f32x3(s.angles)?;
            w.write_i16(s.stage)?;
            w.write_i16(s.cluster)
        })?;
        w.write_vec(&self.seed_props, |w, sp| {
            w.write_str(&sp.model)?;
            w.write_f32x3(sp.origin)?;
            w.write_f32x3(sp.angles)?;
            w.write_i8(sp.skin)?;
            w.write_u16(sp.body)?;
            w.write_f32(sp.scale)?;
            w.write_i16(sp.stage)?;
            w.write_i16(sp.cluster)?;
            match sp.kind {
                BspSeedKind::PropDynamic => w.write_u8(0)?,
                BspSeedKind::DoorParentedProp => w.write_u8(1)?,
                BspSeedKind::Pickup => w.write_u8(2)?,
                BspSeedKind::ControlPoint {
                    cp_index,
                    default_owner,
                } => {
                    w.write_u8(3)?;
                    w.write_u8(cp_index)?;
                    w.write_u8(default_owner)?;
                }
            }
            w.write_opt(sp.cp_models.as_ref(), |w, arr| {
                w.write_str(&arr[0])?;
                w.write_str(&arr[1])?;
                w.write_str(&arr[2])
            })
        })?;
        w.write_vec(&self.map_spotlights, |w, s| {
            w.write_f32x3(s.origin)?;
            w.write_f32x3(s.end)?;
            w.write_f32x3(s.dir)?;
            w.write_f32(s.width)?;
            w.write_f32x3(s.color)?;
            w.write_f32(s.alpha)
        })?;
        w.write_vec(&self.map_light_glows, |w, g| {
            w.write_f32x3(g.origin)?;
            w.write_f32(g.radius)?;
            w.write_f32x3(g.color)?;
            w.write_f32(g.max_dist)?;
            w.write_f32(g.outer_max_dist)
        })?;
        // WorldLightGrid
        w.write_f32(self.wl_grid.min_x)?;
        w.write_f32(self.wl_grid.min_y)?;
        w.write_f32(self.wl_grid.inv_cell)?;
        w.write_usize(self.wl_grid.nx)?;
        w.write_usize(self.wl_grid.ny)?;
        w.write_vec(&self.wl_grid.cells, |w, &(s, c)| {
            w.write_u32(s)?;
            w.write_u16(c)
        })?;
        w.write_pod_slice(&self.wl_grid.indices)?;
        // CollTriGrid
        w.write_f32(self.coll_tris.min_x)?;
        w.write_f32(self.coll_tris.min_y)?;
        w.write_f32(self.coll_tris.inv_cell)?;
        w.write_usize(self.coll_tris.nx)?;
        w.write_usize(self.coll_tris.ny)?;
        w.write_vec(&self.coll_tris.cells, |w, &(s, c)| {
            w.write_u32(s)?;
            w.write_u32(c)
        })?;
        w.write_pod_slice(&self.coll_tris.cell_z)?;
        w.write_pod_slice(&self.coll_tris.tri_indices)?;
        w.write_pod_slice(&self.coll_tris.tri_min_z)?;
        w.write_pod_slice(&self.coll_tris.tri_max_z)?;
        w.write_pod_slice(&self.coll_tris.tri_min_x)?;
        w.write_pod_slice(&self.coll_tris.tri_max_x)?;
        w.write_pod_slice(&self.coll_tris.tri_min_y)?;
        w.write_pod_slice(&self.coll_tris.tri_max_y)?;
        w.write_vec(&self.coll_tris.tris, |w, t| {
            w.write_f32x3(t.v0)?;
            w.write_f32x3(t.v1)?;
            w.write_f32x3(t.v2)?;
            w.write_f32x3(t.normal)?;
            w.write_bool(t.one_sided)
        })
    }

    fn read_binary(r: &mut crate::cache::BinReader) -> Option<Self> {
        let nodes = r.read_vec(|r| {
            Some(BspNode {
                plane_normal: r.read_f32x3()?,
                plane_dist: r.read_f32()?,
                children: r.read_pod()?,
                plane_type: r.read_u8()?,
            })
        })?;
        let leaf_stage = r.read_pod_vec()?;
        let leaf_cluster = r.read_pod_vec()?;
        let num_clusters = r.read_usize()?;
        let vis_raw = r.read_pod_buf()?;
        let leaf_flags = r.read_pod_vec()?;
        let leaf_bounds = r.read_vec(|r| Some((r.read_f32x3()?, r.read_f32x3()?)))?;
        let stage_bounds = r.read_vec(|r| Some((r.read_f32x3()?, r.read_f32x3()?)))?;
        let sky3d_bounds = r.read_opt(|r| Some((r.read_f32x3()?, r.read_f32x3()?)))?;
        let leaf_ambient_idx = r.read_vec(|r| Some((r.read_u16()?, r.read_u16()?)))?;
        let leaf_ambient_samples = r.read_pod_buf()?;
        let brush_planes = r.read_pod_buf()?;
        let brush_sides = r.read_pod_buf()?;
        let brushes = r.read_vec(|r| Some((r.read_u32()?, r.read_u16()?)))?;
        let brush_aabbs = r.read_pod_buf()?;
        let leaf_brushes = r.read_pod_buf()?;
        let leaf_brush_ranges =
            r.read_vec(|r| Some((r.read_u32()?, r.read_u16()?, r.read_u16()?)))?;
        let lm_scale = r.read_f32()?;
        let cubemap_probes = r.read_pod_vec()?;
        let world_lights = r.read_pod_buf()?;
        let prop_lighting_origins = r.read_vec(|r| Some((r.read_f32x3()?, r.read_f32x3()?)))?;
        let seed_submodels = r.read_vec(|r| {
            Some(BspSeedSubmodel {
                model_idx: r.read_usize()?,
                origin: r.read_f32x3()?,
                angles: r.read_f32x3()?,
                stage: r.read_i16()?,
                cluster: r.read_i16()?,
            })
        })?;
        let seed_props = r.read_vec(|r| {
            let model = r.read_string()?;
            let origin = r.read_f32x3()?;
            let angles = r.read_f32x3()?;
            let skin = r.read_i8()?;
            let body = r.read_u16()?;
            let scale = r.read_f32()?;
            let stage = r.read_i16()?;
            let cluster = r.read_i16()?;
            let kind = match r.read_u8()? {
                0 => BspSeedKind::PropDynamic,
                1 => BspSeedKind::DoorParentedProp,
                2 => BspSeedKind::Pickup,
                3 => BspSeedKind::ControlPoint {
                    cp_index: r.read_u8()?,
                    default_owner: r.read_u8()?,
                },
                _ => return None,
            };
            let cp_models = r.read_opt(|r| {
                Some([r.read_string()?, r.read_string()?, r.read_string()?])
            })?;
            Some(BspSeedProp {
                model,
                origin,
                angles,
                skin,
                body,
                scale,
                stage,
                cluster,
                kind,
                cp_models,
            })
        })?;
        let map_spotlights = r.read_vec(|r| {
            Some(MapSpotlight {
                origin: r.read_f32x3()?,
                end: r.read_f32x3()?,
                dir: r.read_f32x3()?,
                width: r.read_f32()?,
                color: r.read_f32x3()?,
                alpha: r.read_f32()?,
            })
        })?;
        let map_light_glows = r.read_vec(|r| {
            Some(MapLightGlow {
                origin: r.read_f32x3()?,
                radius: r.read_f32()?,
                color: r.read_f32x3()?,
                max_dist: r.read_f32()?,
                outer_max_dist: r.read_f32()?,
            })
        })?;
        let wl_grid = WorldLightGrid {
            min_x: r.read_f32()?,
            min_y: r.read_f32()?,
            inv_cell: r.read_f32()?,
            nx: r.read_usize()?,
            ny: r.read_usize()?,
            cells: r.read_vec(|r| Some((r.read_u32()?, r.read_u16()?)))?,
            indices: r.read_pod_vec()?,
        };
        let coll_tris = CollTriGrid {
            min_x: r.read_f32()?,
            min_y: r.read_f32()?,
            inv_cell: r.read_f32()?,
            nx: r.read_usize()?,
            ny: r.read_usize()?,
            cells: r.read_vec(|r| Some((r.read_u32()?, r.read_u32()?)))?,
            cell_z: r.read_pod_vec()?,
            tri_indices: r.read_pod_buf()?,
            tri_min_z: r.read_pod_buf()?,
            tri_max_z: r.read_pod_buf()?,
            tri_min_x: r.read_pod_buf()?,
            tri_max_x: r.read_pod_buf()?,
            tri_min_y: r.read_pod_buf()?,
            tri_max_y: r.read_pod_buf()?,
            tris: r.read_vec(|r| {
                Some(CollTri {
                    v0: r.read_f32x3()?,
                    v1: r.read_f32x3()?,
                    v2: r.read_f32x3()?,
                    normal: r.read_f32x3()?,
                    one_sided: r.read_bool()?,
                })
            })?,
        };
        Some(Self {
            nodes,
            leaf_stage,
            leaf_cluster,
            num_clusters,
            vis_raw,
            leaf_flags,
            leaf_bounds,
            stage_bounds,
            sky3d_bounds,
            leaf_ambient_idx,
            leaf_ambient_samples,
            brush_planes,
            brush_sides,
            brushes,
            brush_aabbs,
            leaf_brushes,
            leaf_brush_ranges,
            lm_scale,
            cubemap_probes,
            world_lights,
            prop_lighting_origins,
            seed_submodels,
            seed_props,
            map_spotlights,
            map_light_glows,
            wl_grid,
            coll_tris,
        })
    }
}

impl BspWorld {
    fn save_cached(
        &self,
        path: &Path,
        fp: u64,
        textures_override: Option<&[Arc<DecodedVtf>]>,
        lm_override: Option<(u32, u32, &[u32])>,
    ) {
        let texs: &[Arc<DecodedVtf>] = textures_override.unwrap_or(&self.textures);
        let (lm_w, lm_h, lm_pix): (u32, u32, &[u32]) = match lm_override {
            Some(v) => v,
            None => (
                self.lightmap_width,
                self.lightmap_height,
                &self.lightmap_b10g11r11,
            ),
        };
        let seed_reqs = self.bsp_tree.collect_seed_model_requests();
        let _ = crate::cache::save_atomic(
            path,
            BSP_CACHE_MAGIC,
            crate::cache::CACHE_ABI_VERSION,
            fp,
            |w| {
                // Section 1: seed model requests + zero-copy world textures
                w.write_vec(&seed_reqs, |w, (m, sk)| {
                    w.write_str(m)?;
                    w.write_i32(*sk)
                })?;
                w.write_vec(texs, |w, t| w.write_decoded_vtf(t))?;

                // Section 2: geometry, chunks, tree, cubemaps, pre-decoded HDR lightmap, env
                w.write_pod_slice(&self.vertices)?;
                w.write_pod_slice(&self.indices)?;
                w.write_pod_slice(&self.stages)?;
                w.write_vec(&self.stage_chunks, write_stage_chunks)?;
                w.write_pod(&self.sky3d)?;
                write_stage_chunks(w, &self.sky3d_chunks)?;
                w.write_opt(self.sky_camera.as_ref(), |w, sc| {
                    w.write_f32x3(sc.origin)?;
                    w.write_f32(sc.scale)?;
                    w.write_f32x3(sc.fog_color)?;
                    w.write_f32x3(sc.fog_color2)?;
                    w.write_f32x3(sc.fog_dir)?;
                    w.write_bool(sc.fog_blend)?;
                    w.write_f32(sc.fog_start)?;
                    w.write_f32(sc.fog_end)?;
                    w.write_f32(sc.fog_max_density)?;
                    w.write_bool(sc.fog_enable)
                })?;
                w.write_vec(&self.submodels, |w, sm| {
                    w.write_pod(&sm.opaque)?;
                    w.write_pod(&sm.nocull)?;
                    w.write_pod(&sm.translucent)?;
                    w.write_f32x3(sm.bound_center)?;
                    w.write_f32(sm.bound_radius)
                })?;
                self.bsp_tree.write_binary(w)?;
                w.write_vec(&self.cubemaps, |w, cm| w.write_decoded_cubemap(cm))?;
                w.write_u32(lm_w)?;
                w.write_u32(lm_h)?;
                w.write_pod_slice(lm_pix)?;
                w.write_opt(self.color_lut_rgba.as_ref(), |w, lut| w.write_pod_slice(lut))?;
                // BspEnvironment
                let e = &self.env;
                w.write_f32x3(e.sun_dir)?;
                w.write_f32x3(e.sun_color)?;
                w.write_f32x3(e.ambient_color)?;
                w.write_f32x3(e.fog_color)?;
                w.write_f32x3(e.fog_color2)?;
                w.write_f32x3(e.fog_dir)?;
                w.write_bool(e.fog_blend)?;
                w.write_f32(e.fog_start)?;
                w.write_f32(e.fog_end)?;
                w.write_f32(e.fog_max_density)?;
                w.write_pod(&e.sky_tex_ids)?;
                w.write_pod(&e.sky_v_scale)?;
                w.write_bool(e.has_skybox)?;
                w.write_bool(e.has_hdr_skybox)?;
                w.write_bool(e.has_cubemaps)?;
                w.write_f32(e.tonemap_min)?;
                w.write_f32(e.tonemap_max)?;
                w.write_f32(e.tonemap_exposure)?;
                w.write_f32(e.tonemap_bloom_scale)?;
                w.write_f32(e.lm_scale)?;
                w.write_f32(e.color_lut_weight)?;
                w.write_f32x3(e.shadow_color)?;
                w.write_f32x3(e.shadow_dir)?;
                w.write_f32(e.shadow_max_dist)?;
                w.write_bool(e.shadows_disabled)?;
                w.write_bool(e.has_shadow_control)?;
                w.write_pod(&e.fx_tex_ids)?;
                w.write_pod(&e.decal_tex_ids)?;

                w.write_f32x3(self.bounds_min)?;
                w.write_f32x3(self.bounds_max)?;
                w.write_usize(self.brush_faces)?;
                w.write_usize(self.disp_faces)?;
                w.write_usize(self.static_props)?;
                w.write_usize(self.overlay_count)?;
                w.write_vec(&self.missing_textures, |w, s| w.write_str(s))
            },
        );
    }

    fn read_cached_streaming<Ft>(
        r: &mut crate::cache::BinReader,
        mut on_world_tex_chunk: Option<&mut Ft>,
    ) -> Option<(Vec<(String, i32)>, Self)>
    where
        Ft: FnMut(Vec<Arc<DecodedVtf>>),
    {
        let seed_reqs = r.read_vec(|r| Some((r.read_string()?, r.read_i32()?)))?;
        let tex_count = r.read_u32()? as usize;
        let mut all_tex = Vec::with_capacity(tex_count);
        for _ in 0..tex_count {
            all_tex.push(Arc::new(r.read_decoded_vtf()?));
        }

        let vertices = r.read_pod_buf()?;
        let indices = r.read_pod_buf()?;
        let stages = r.read_pod_vec()?;
        let stage_chunks = r.read_vec(read_stage_chunks)?;
        let sky3d = r.read_pod()?;
        let sky3d_chunks = read_stage_chunks(r)?;
        let sky_camera = r.read_opt(|r| {
            Some(SkyCameraInfo {
                origin: r.read_f32x3()?,
                scale: r.read_f32()?,
                fog_color: r.read_f32x3()?,
                fog_color2: r.read_f32x3()?,
                fog_dir: r.read_f32x3()?,
                fog_blend: r.read_bool()?,
                fog_start: r.read_f32()?,
                fog_end: r.read_f32()?,
                fog_max_density: r.read_f32()?,
                fog_enable: r.read_bool()?,
            })
        })?;
        let submodels = r.read_vec(|r| {
            Some(SubmodelRanges {
                opaque: r.read_pod()?,
                nocull: r.read_pod()?,
                translucent: r.read_pod()?,
                bound_center: r.read_f32x3()?,
                bound_radius: r.read_f32()?,
            })
        })?;
        let bsp_tree = Arc::new(BspTree::read_binary(r)?);
        let cubemaps = r.read_vec(|r| r.read_decoded_cubemap())?;
        let lightmap_width = r.read_u32()?;
        let lightmap_height = r.read_u32()?;
        let lightmap_b10g11r11 = r.read_pod_buf()?;
        let color_lut_rgba = r.read_opt(|r| r.read_pod_vec())?;
        let env = BspEnvironment {
            sun_dir: r.read_f32x3()?,
            sun_color: r.read_f32x3()?,
            ambient_color: r.read_f32x3()?,
            fog_color: r.read_f32x3()?,
            fog_color2: r.read_f32x3()?,
            fog_dir: r.read_f32x3()?,
            fog_blend: r.read_bool()?,
            fog_start: r.read_f32()?,
            fog_end: r.read_f32()?,
            fog_max_density: r.read_f32()?,
            sky_tex_ids: r.read_pod()?,
            sky_v_scale: r.read_pod()?,
            has_skybox: r.read_bool()?,
            has_hdr_skybox: r.read_bool()?,
            has_cubemaps: r.read_bool()?,
            tonemap_min: r.read_f32()?,
            tonemap_max: r.read_f32()?,
            tonemap_exposure: r.read_f32()?,
            tonemap_bloom_scale: r.read_f32()?,
            lm_scale: r.read_f32()?,
            color_lut_weight: r.read_f32()?,
            shadow_color: r.read_f32x3()?,
            shadow_dir: r.read_f32x3()?,
            shadow_max_dist: r.read_f32()?,
            shadows_disabled: r.read_bool()?,
            has_shadow_control: r.read_bool()?,
            fx_tex_ids: r.read_pod()?,
            decal_tex_ids: r.read_pod()?,
        };
        let bounds_min = r.read_f32x3()?;
        let bounds_max = r.read_f32x3()?;
        let brush_faces = r.read_usize()?;
        let disp_faces = r.read_usize()?;
        let static_props = r.read_usize()?;
        let overlay_count = r.read_usize()?;
        let missing_textures = r.read_vec(|r| r.read_string())?;
        if !r.is_eof() {
            return None;
        }
        // Only emit streamed texture chunks AFTER full EOF validation so a corrupt cache
        // can never leak partial textures before falling back to cold load!
        let (textures, streamed_texture_count) = if let Some(cb) = on_world_tex_chunk.as_mut() {
            let mut chunk: Vec<Arc<DecodedVtf>> = Vec::with_capacity(64);
            let mut chunk_bytes = 0usize;
            for d in all_tex {
                chunk_bytes += d.data.len();
                chunk.push(d);
                if chunk_bytes >= 32 * 1024 * 1024 || chunk.len() >= 64 {
                    cb(std::mem::take(&mut chunk));
                    chunk_bytes = 0;
                }
            }
            if !chunk.is_empty() {
                cb(chunk);
            }
            (Vec::new(), tex_count)
        } else {
            (all_tex, 0)
        };
        Some((
            seed_reqs,
            Self {
                vertices,
                indices,
                stages,
                stage_chunks,
                sky3d,
                sky3d_chunks,
                sky_camera,
                submodels,
                bsp_tree,
                textures,
                streamed_texture_count,
                cubemaps,
                lightmap_width,
                lightmap_height,
                lightmap_b10g11r11,
                color_lut_rgba,
                env,
                bounds_min,
                bounds_max,
                brush_faces,
                disp_faces,
                static_props,
                overlay_count,
                missing_textures,
            },
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trace_brush_ray_returns_fraction_and_outward_normal() {
        // Single plane at x = 100: front (x >= 100) is solid leaf 0, back (x < 100) is empty leaf 1.
        let tree = BspTree {
            nodes: vec![BspNode::new([1.0, 0.0, 0.0], 100.0, [-1, -2])],
            leaf_stage: vec![STAGE_INVALID, 0],
            ..BspTree::default()
        };
        // Ray from x=0 to x=200 should hit at fraction 0.5 with outward normal [-1, 0, 0]
        let (frac, n) = tree
            .trace_brush_ray([0.0, 0.0, 0.0], [200.0, 0.0, 0.0])
            .expect("must hit wall");
        assert!((frac - 0.5).abs() < 1e-4, "frac={frac}");
        assert!((n[0] + 1.0).abs() < 1e-4 && n[1].abs() < 1e-4 && n[2].abs() < 1e-4);

        // Ray entirely in empty side misses
        assert!(tree
            .trace_brush_ray([0.0, 0.0, 0.0], [90.0, 0.0, 0.0])
            .is_none());

        // Start inside solid returns fraction 0
        let (sf, _) = tree
            .trace_brush_ray([150.0, 0.0, 0.0], [200.0, 0.0, 0.0])
            .expect("startsolid");
        assert!(sf == 0.0);
    }

    #[test]
    fn light_environment_negative_pitch_points_sun_upward_like_vrad() {
        let ents = br#"
{
"classname" "light_environment"
"pitch" "-55"
"angles" "45 0 0"
"_lightscaleHDR" "1"
"_lightHDR" "252 235 177 600"
"_AmbientScaleHDR" "1"
"_ambientHDR" "124 138 203 650"
}
"#;
        let parsed = parse_entities(ents);
        // Exact VRAD `SetupLightNormalFromProps`: shine = (+0.5736, 0, -0.8192) => sun_dir = (-0.5736, 0, +0.8192)
        assert!((parsed.env.sun_dir[0] + 0.5736).abs() < 0.005, "sun_dir={:?}", parsed.env.sun_dir);
        assert!(parsed.env.sun_dir[1].abs() < 0.005);
        assert!((parsed.env.sun_dir[2] - 0.8192).abs() < 0.005, "sun_dir={:?}", parsed.env.sun_dir);
        // Exact VRAD `LightForString`: (rgb/255)^2.2 * 600 / 255 = (2.292, 1.966, 1.054)
        assert!((parsed.env.sun_color[0] - 2.292).abs() < 0.02, "sun_color={:?}", parsed.env.sun_color);
        assert!((parsed.env.sun_color[1] - 1.966).abs() < 0.02, "sun_color={:?}", parsed.env.sun_color);
        assert!((parsed.env.sun_color[2] - 1.054).abs() < 0.02, "sun_color={:?}", parsed.env.sun_color);
    }

    #[test]
    fn leaf_ambient_interpolates_spatial_samples_and_follows_solid_leaf_redirect() {
        // RGBExp32 encoding: dark ~0.10156 (26 * 2^-8), bright 1.0 (128 * 2^-7)
        let dark_raw = [[26u8, 26, 26, (-8i8) as u8]; 6];
        let bright_raw = [[128u8, 128, 128, (-7i8) as u8]; 6];
        let mut samples = vec![
            LeafAmbientSample {
                raw_faces: dark_raw,
                pos_u8: [0, 128, 128],
                _pad: 0,
            };
            5
        ];
        samples.push(LeafAmbientSample {
            raw_faces: bright_raw,
            pos_u8: [255, 128, 128],
            _pad: 0,
        });
        let tree = BspTree {
            leaf_bounds: vec![
                ([0.0, 0.0, 0.0], [100.0, 100.0, 100.0]),
                ([0.0, 0.0, 0.0], [100.0, 100.0, 100.0]),
            ],
            leaf_ambient_idx: vec![(0, 1), (6, 0)],
            leaf_ambient_samples: samples.into(),
            ..BspTree::default()
        };
        // Query right next to the 6th (bright) sample at x=100 — must be dominated by bright_cube, not truncated at 4!
        let c_bright = tree
            .eval_leaf_ambient_at_leaf(1, [100.0, 50.0, 50.0])
            .expect("leaf 1 ambient");
        assert!(c_bright.faces[4][0] > 0.95, "expected bright sample near x=100, got {}", c_bright.faces[4][0]);

        // Solid leaf 0 redirects (`count=0, first=1`) to leaf 1
        let c_redirect = tree
            .eval_leaf_ambient_at_leaf(0, [0.0, 50.0, 50.0])
            .expect("solid leaf redirect");
        assert!(c_redirect.faces[4][0] < 0.15, "expected dark samples near x=0, got {}", c_redirect.faces[4][0]);
    }

    #[test]
    fn trace_hits_sky_distinguishes_sky_brush_from_opaque_roof() {
        // Two leaves split by x = 0:
        //   leaf 0 (x >= 0, outdoor): contains sky ceiling brush at z in [200, 220]
        //   leaf 1 (x <  0, covered): contains both sky ceiling brush AND opaque roof brush at z in [100, 110]
        let planes = vec![
            [0.0, 0.0, -1.0, -200.0], // 0: z >= 200 (bottom face of sky brush, facing down into room)
            [0.0, 0.0, 1.0, 220.0],   // 1: z <= 220 (top face of sky brush)
            [0.0, 0.0, -1.0, -100.0], // 2: z >= 100 (bottom face of opaque roof)
            [0.0, 0.0, 1.0, 110.0],   // 3: z <= 110 (top face of opaque roof)
            [1.0, 0.0, 0.0, 0.0],     // 4: x <= 0   (right edge of opaque roof)
        ];
        let brush_sides = vec![
            // Brush 0 (sky ceiling): plane 0 (SURF_SKY) + plane 1
            0 | BRUSHSIDE_SKY_BIT,
            1,
            // Brush 1 (opaque roof): planes 2, 3, 4 (non-sky)
            2,
            3,
            4,
        ];
        let tree = BspTree {
            nodes: vec![BspNode::new([1.0, 0.0, 0.0], 0.0, [-1, -2])],
            leaf_stage: vec![0, 0],
            leaf_flags: vec![LEAF_FLAGS_SKY, LEAF_FLAGS_SKY],
            brush_planes: planes.into(),
            brush_sides: brush_sides.into(),
            brushes: vec![(0, 2), (2, 3)],
            leaf_brushes: vec![0, 0, 1].into(),
            leaf_brush_ranges: vec![(0, 1, 1), (1, 2, 2)],
            lm_scale: 2.0,
            ..BspTree::default()
        };
        let env = BspEnvironment {
            sun_dir: [0.0, 0.0, 1.0],
            ..BspEnvironment::default()
        };
        assert!(tree.trace_hits_sky([50.0, 0.0, 20.0], env.sun_dir));
        assert!((tree.sample_sun_visibility([50.0, 0.0, 20.0], &env) - 1.0).abs() < 1e-4);
        assert!(!tree.trace_hits_sky([-50.0, 0.0, 20.0], env.sun_dir));
        assert!(tree.sample_sun_visibility([-50.0, 0.0, 20.0], &env) < 1e-4);
    }

    #[test]
    fn world_light_grid_matches_linear_scan() {
        let lights = vec![
            WorldLight {
                origin: [100.0, 100.0, 80.0],
                intensity: [50000.0, 30000.0, 10000.0],
                normal: [0.0, 0.0, -1.0],
                ltype: 1,
                stopdot: 0.0,
                stopdot2: 0.0,
                exponent: 1.0,
                radius: 600.0,
                const_attn: 0.0,
                lin_attn: 0.0,
                quad_attn: 1.0,
            },
            WorldLight {
                origin: [2400.0, -1800.0, 120.0],
                intensity: [10000.0, 40000.0, 80000.0],
                normal: [0.0, 0.0, -1.0],
                ltype: 1,
                stopdot: 0.0,
                stopdot2: 0.0,
                exponent: 1.0,
                radius: 800.0,
                const_attn: 0.0,
                lin_attn: 0.0,
                quad_attn: 1.0,
            },
        ];
        let mut tree_grid = BspTree {
            world_lights: lights.clone().into(),
            lm_scale: 2.0,
            ..BspTree::default()
        };
        tree_grid.rebuild_world_light_grid();
        let tree_linear = BspTree {
            world_lights: lights.into(),
            lm_scale: 2.0,
            ..BspTree::default()
        };
        for pos in [
            [120.0, 110.0, 20.0],
            [2350.0, -1750.0, 30.0],
            [1200.0, -900.0, 50.0],
            [-5000.0, 5000.0, 0.0],
        ] {
            let (t0, b0) = tree_grid.eval_world_lights_hemi(pos, 2.0);
            let (t1, b1) = tree_linear.eval_world_lights_hemi(pos, 2.0);
            for c in 0..3 {
                assert!((t0[c] - t1[c]).abs() < 1e-5, "top mismatch at {pos:?}");
                assert!((b0[c] - b1[c]).abs() < 1e-5, "bot mismatch at {pos:?}");
            }
        }
    }

    #[test]
    fn pvs_decompress_and_aabb_clusters_work() {
        // 4 clusters, split by x = 0 (leaf 0 -> cluster 0, leaf 1 -> cluster 2)
        // PVS raw header: num_clusters=4, then 4 pairs of (pvs_ofs, pas_ofs) = 4 + 32 = 36 bytes
        let mut vis = Vec::new();
        vis.extend_from_slice(&4i32.to_le_bytes());
        let pvs0_ofs = 36i32;
        let pvs2_ofs = 37i32;
        // cluster 0..3 offsets
        vis.extend_from_slice(&pvs0_ofs.to_le_bytes());
        vis.extend_from_slice(&0i32.to_le_bytes());
        vis.extend_from_slice(&pvs0_ofs.to_le_bytes());
        vis.extend_from_slice(&0i32.to_le_bytes());
        vis.extend_from_slice(&pvs2_ofs.to_le_bytes());
        vis.extend_from_slice(&0i32.to_le_bytes());
        vis.extend_from_slice(&pvs2_ofs.to_le_bytes());
        vis.extend_from_slice(&0i32.to_le_bytes());
        vis.push(0b0011); // cluster 0 sees clusters 0 & 1 (not 2)
        vis.push(0b1100); // cluster 2 sees clusters 2 & 3 (not 0)

        let tree = BspTree {
            nodes: vec![BspNode::new([1.0, 0.0, 0.0], 0.0, [-1, -2])],
            leaf_stage: vec![0, 0],
            leaf_cluster: vec![0, 2],
            num_clusters: 4,
            vis_raw: vis.into(),
            ..BspTree::default()
        };
        assert_eq!(tree.cluster_for_pos([10.0, 0.0, 0.0]), 0);
        assert_eq!(tree.cluster_for_pos([-10.0, 0.0, 0.0]), 2);

        let mut bits = Vec::new();
        assert!(tree.decompress_pvs_into(0, &mut bits));
        assert_ne!(bits[0] & (1 << 0), 0);
        assert_ne!(bits[0] & (1 << 1), 0);
        assert_eq!(bits[0] & (1 << 2), 0);

        let mut cl = Vec::new();
        tree.clusters_for_aabb([5.0, -5.0, -5.0], [20.0, 5.0, 5.0], &mut cl);
        assert_eq!(cl, vec![0]);
        tree.clusters_for_aabb([-20.0, -5.0, -5.0], [-5.0, 5.0, 5.0], &mut cl);
        assert_eq!(cl, vec![2]);
    }

    #[test]
    fn stage_for_aabb_and_nearest_stage_handle_solid_embedded_displacements() {
        // Plane x = 0 splits leaf 0 (solid: STAGE_INVALID) and leaf 1 (Stage 2)
        let tree = BspTree {
            nodes: vec![BspNode::new([1.0, 0.0, 0.0], 0.0, [-1, -2])],
            leaf_stage: vec![STAGE_INVALID, 2],
            stage_bounds: vec![
                ([-1000.0, -1000.0, -1000.0], [1000.0, 1000.0, 1000.0]),
                ([-1000.0, -1000.0, 6000.0], [1000.0, 1000.0, 9000.0]),
                ([-1000.0, -1000.0, -7000.0], [1000.0, 1000.0, -4000.0]),
            ],
            sky3d_bounds: Some(([-2000.0, -2000.0, -15000.0], [2000.0, 2000.0, -11000.0])),
            ..BspTree::default()
        };
        // Center is in solid x=+10, but AABB extends to x=-20 into Stage 2 leaf
        assert_eq!(tree.raw_stage_for_pos([10.0, 0.0, -6000.0]), STAGE_INVALID);
        assert_eq!(
            tree.stage_for_aabb([-20.0, -50.0, -6100.0], [40.0, 50.0, -5900.0], 3),
            2
        );
        // Entirely inside solid at Z=-6000 -> nearest stage fallback picks Stage 2 (not Stage 0!)
        assert_eq!(
            tree.stage_for_aabb([5.0, -10.0, -6100.0], [50.0, 10.0, -5900.0], 3),
            STAGE_INVALID
        );
        assert_eq!(tree.nearest_stage_for_pos([25.0, 0.0, -6000.0]), 2);
        assert_eq!(tree.nearest_stage_for_pos([25.0, 0.0, 7500.0]), 1);
        assert_eq!(tree.nearest_stage_for_pos([0.0, 0.0, -13000.0]), STAGE_SKY3D);
    }

    #[test]
    fn skip_tool_tex_skips_compiler_tool_and_areaportal_black_brushes() {
        assert!(is_skip_tool_tex("tools/toolsblack"));
        assert!(is_skip_tool_tex("tools/toolsnodraw"));
        assert!(is_skip_tool_tex("tools/toolsskybox"));
        assert!(is_skip_tool_tex("tools/toolsinvisibledisplacement"));
        assert!(!is_skip_tool_tex("custom/patagonia/rockwall014_rocky_blendtograss"));
    }

    #[test]
    fn parse_entities_resolves_prop_lighting_origins() {
        let ents = br#"
{
"classname" "prop_dynamic"
"origin" "1872 6406 -6352"
"LightingOrigin" "stage1_redspawn01_doors_lighting"
}
{
"classname" "info_target"
"targetname" "stage1_redspawn01_doors_lighting"
"origin" "1912 6488 -6344"
}
"#;
        let parsed = parse_entities(ents);
        assert_eq!(parsed.prop_lighting_origins.len(), 1);
        let tree = BspTree {
            prop_lighting_origins: parsed.prop_lighting_origins,
            ..BspTree::default()
        };
        assert_eq!(
            tree.resolve_prop_lighting_origin([1872.0, 6406.0, -6352.0]),
            Some([1912.0, 6488.0, -6344.0])
        );
        assert_eq!(tree.resolve_prop_lighting_origin([0.0, 0.0, 0.0]), None);
    }

    #[test]
    fn parse_entities_extracts_shadow_control_and_sun_fallback() {
        let ents = br#"
{
"classname" "shadow_control"
"angles" "35 29 0"
"color" "140 125 166"
"distance" "100"
"disableallshadows" "0"
}
"#;
        let parsed = parse_entities(ents);
        assert!(parsed.env.has_shadow_control);
        assert!(!parsed.env.shadows_disabled);
        assert!((parsed.env.shadow_max_dist - 100.0).abs() < 1e-4);
        assert!(parsed.env.shadow_dir[0] > 0.70 && parsed.env.shadow_dir[1] > 0.38);
        assert!((parsed.env.shadow_dir[2] + 35.0f32.to_radians().sin()).abs() < 1e-4);
        assert!(parsed.env.shadow_color[2] > parsed.env.shadow_color[0]);

        // Without shadow_control, Valve `CClientShadowMgr::Init()` keeps `(0.1, 0.1, -1.0)` & 50 HU
        let no_sc = br#"
{
"classname" "light_environment"
"pitch" "-37"
"angles" "0 51 0"
}
"#;
        let parsed2 = parse_entities(no_sc);
        assert!(!parsed2.env.has_shadow_control);
        assert!(parsed2.env.shadow_dir[2] < -0.95);
        assert!((parsed2.env.shadow_max_dist - 50.0).abs() < 1e-4);
        assert!(parsed2.env.shadow_dir[0] > 0.09 && parsed2.env.shadow_dir[1] > 0.09);
    }

    #[test]
    fn parse_entities_seeds_map_props_doors_pickups_and_skips_cart_and_hidden() {
        let ents = br#"
{
"classname" "func_door"
"targetname" "spawn_door_1"
"model" "*12"
"origin" "100 200 50"
"rendermode" "0"
}
{
"classname" "func_door"
"targetname" "invisible_door_mover"
"model" "*13"
"origin" "100 200 50"
"rendermode" "10"
}
{
"classname" "func_tracktrain"
"targetname" "payload_train"
"model" "*14"
"origin" "0 0 0"
}
{
"classname" "prop_dynamic"
"model" "models/props_trainyard/bomb_cart.mdl"
"origin" "0 0 10"
"parentname" "payload_train"
}
{
"classname" "prop_dynamic"
"model" "models/props_gameplay/door_grate002_top.mdl"
"origin" "100 200 80"
"parentname" "invisible_door_mover"
}
{
"classname" "prop_dynamic"
"model" "models/props_gameplay/resupply_locker.mdl"
"origin" "300 400 0"
"startdisabled" "1"
}
{
"classname" "item_healthkit_medium"
"origin" "500 500 16"
}
{
"classname" "item_ammopack_full"
"origin" "520 500 16"
}
{
"classname" "team_control_point"
"point_index" "2"
"point_default_owner" "3"
"spawnflags" "4"
"origin" "0 0 480"
}
{
"classname" "team_control_point"
"point_index" "4"
"point_default_owner" "2"
"spawnflags" "14"
"origin" "512 -384 476"
}
"#;
        let parsed = parse_entities(ents);
        // Only visible `*12` func_door is seeded (`*13` has rendermode 10)
        assert_eq!(parsed.seed_submodels.len(), 1);
        assert_eq!(parsed.seed_submodels[0].model_idx, 12);

        // Expect 4 StudioMDL seeds: door-parented grate, medkit, ammopack, visible CP 2.
        // Skipped: cart prop (parented to func_tracktrain), disabled locker, CP 4 (SF_CAP_POINT_HIDE_MODEL = bit 1).
        assert_eq!(parsed.seed_props.len(), 4);
        assert_eq!(parsed.seed_props[0].kind, BspSeedKind::DoorParentedProp);
        assert_eq!(parsed.seed_props[1].model, "models/items/medkit_medium.mdl");
        assert_eq!(parsed.seed_props[2].model, "models/items/ammopack_large.mdl");
        assert_eq!(
            parsed.seed_props[3].kind,
            BspSeedKind::ControlPoint {
                cp_index: 2,
                default_owner: 3,
            }
        );
    }

    #[test]
    fn normalize_bumped_luxel_matches_valve_linear_to_bumped_lightmap() {
        // Horizontal floor illuminated vertically: VRAD bumpBasis[0..2] have z = 1/sqrt(3) ≈ 0.577
        let l0 = [0.766, 0.653, 0.353];
        let l1 = [0.463, 0.392, 0.211];
        let l2 = [0.478, 0.407, 0.229];
        let l3 = [0.474, 0.405, 0.217];
        let (b1, b2, b3) = normalize_bumped_luxel(l0, l1, l2, l3);
        for c in 0..3 {
            let avg = (b1[c] + b2[c] + b3[c]) / 3.0;
            assert!((avg - l0[c]).abs() < 1e-4, "avg={avg} != l0={}", l0[c]);
        }
        // Zero-bump average must not produce NaN/Inf
        let (z1, z2, z3) = normalize_bumped_luxel([0.5, 0.5, 0.5], [0.0; 3], [0.0; 3], [0.0; 3]);
        assert_eq!(z1, [0.0; 3]);
        assert_eq!(z2, [0.0; 3]);
        assert_eq!(z3, [0.0; 3]);

        // Verify 4-layer `LightmapLayout::decode_parallel` replicates layer 0 on unbumped faces
        // and applies `normalize_bumped_luxel` across layers 1..3 on `SURF_BUMPLIGHT` faces!
        let mut lighting = Vec::new();
        // Patch 0 (1x1, bumped): L0 = 1.0 (255, e=0), L1 = 0.25 (64, e=0), L2 = 0.50 (128, e=0), L3 = 0.75 (191, e=0)
        lighting.extend_from_slice(&[255, 255, 255, 0]);
        lighting.extend_from_slice(&[64, 64, 64, 0]);
        lighting.extend_from_slice(&[128, 128, 128, 0]);
        lighting.extend_from_slice(&[191, 191, 191, 0]);
        // Patch 1 (1x1, flat): L0 = 0.5 (128, e=0)
        let flat_start = lighting.len() as u32;
        lighting.extend_from_slice(&[128, 128, 128, 0]);

        let reqs = [
            LmPatchReq {
                face_idx: 0,
                start: 0,
                lw: 1,
                lh: 1,
                has_bumplight: true,
            },
            LmPatchReq {
                face_idx: 1,
                start: flat_start,
                lw: 1,
                lh: 1,
                has_bumplight: false,
            },
        ];
        let layout = LightmapLayout::pack_layout(64, 64, 2, &reqs);
        let px = layout.decode_parallel(&lighting, 1.0, 2);
        let layer_px = (layout.width * layout.height) as usize;
        assert_eq!(px.len(), layer_px * 4);
        let p_bump = &layout.patches[0];
        let idx_bump = (p_bump.oy as usize + 1) * layout.width as usize + (p_bump.ox as usize + 1);
        // Layer 1, 2, 3 must be distinct & normalized upward (L1 < L0 < L3)
        assert_ne!(px[layer_px + idx_bump], px[2 * layer_px + idx_bump]);
        assert_ne!(px[2 * layer_px + idx_bump], px[3 * layer_px + idx_bump]);
        let p_flat = &layout.patches[1];
        let idx_flat = (p_flat.oy as usize + 1) * layout.width as usize + (p_flat.ox as usize + 1);
        // Flat face replicates exact layer-0 texel across all 4 layers
        assert_eq!(px[idx_flat], px[layer_px + idx_flat]);
        assert_eq!(px[idx_flat], px[2 * layer_px + idx_flat]);
        assert_eq!(px[idx_flat], px[3 * layer_px + idx_flat]);
    }

    #[test]
    fn pack_cubemap_and_key_light_roundtrips_slot_dir_and_luma() {
        // Zero-luma fast path leaves upper 24 bits zero
        assert_eq!(pack_cubemap_and_key_light(17, [0.0, 0.0, 1.0], 0.0), 17);

        let decode_oct = |p16: u32| -> [f32; 3] {
            let ex = ((p16 & 0xFF) as f32) * (2.0 / 255.0) - 1.0;
            let ey = (((p16 >> 8) & 0xFF) as f32) * (2.0 / 255.0) - 1.0;
            let mut v = [ex, ey, 1.0 - ex.abs() - ey.abs()];
            if v[2] < 0.0 {
                let sx = if v[0] >= 0.0 { 1.0 } else { -1.0 };
                let sy = if v[1] >= 0.0 { 1.0 } else { -1.0 };
                let nx = (1.0 - v[1].abs()) * sx;
                let ny = (1.0 - v[0].abs()) * sy;
                v[0] = nx;
                v[1] = ny;
            }
            norm3(v)
        };

        for dir in [
            [1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
            norm3([0.6, -0.5, 0.62]),
            norm3([-0.7, -0.4, -0.58]),
        ] {
            let packed = pack_cubemap_and_key_light(42, dir, 1.5);
            assert_eq!(packed & 0xFF, 42);
            let dec_dir = decode_oct((packed >> 8) & 0xFFFF);
            assert!(
                dot3(dir, dec_dir) > 0.998,
                "dir={dir:?} decoded={dec_dir:?}"
            );
            let dec_luma = ((packed >> 24) & 0xFF) as f32 * (4.0 / 255.0);
            assert!((dec_luma - 1.5).abs() < 0.03);
        }
    }

    #[test]
    fn parse_entities_preserves_fog_and_extracts_static_spotlights_and_glows() {
        let ents = br#"
{
"classname" "env_fog_controller"
"fogenable" "1"
"fogstart" "0"
"fogend" "4500"
"fogmaxdensity" "1"
"fogcolor" "180 190 210"
}
{
"classname" "point_spotlight"
"origin" "100 200 300"
"angles" "90 0 0"
"spotlightlength" "250"
"spotlightwidth" "80"
"rendercolor" "255 240 200"
"renderamt" "160"
"spawnflags" "1"
}
{
"classname" "point_spotlight"
"origin" "0 0 0"
"spawnflags" "0"
}
{
"classname" "env_sprite"
"origin" "10 20 30"
"rendermode" "9"
"scale" "0.75"
"rendercolor" "255 210 150"
}
{
"classname" "env_sprite"
"targetname" "off_sprite"
"origin" "10 20 30"
"rendermode" "9"
"spawnflags" "0"
}
{
"classname" "env_lightglow"
"origin" "40 50 60"
"horizontalglowsize" "48"
"verticalglowsize" "36"
"rendercolor" "255 230 180"
"maxdist" "1000"
"outermaxdist" "2000"
}
"#;
        let parsed = parse_entities(ents);
        assert_eq!(parsed.env.fog_start, 0.0);
        assert_eq!(parsed.env.fog_end, 4500.0);
        assert!((parsed.env.fog_max_density - 1.0).abs() < 1e-5);
        assert_eq!(parsed.map_spotlights.len(), 1);
        assert!(parsed.map_spotlights[0].dir[2] < -0.99);
        // Unnamed env_sprite (always-on) + env_lightglow = 2; named start-off env_sprite skipped
        assert_eq!(parsed.map_light_glows.len(), 2);
    }

    #[test]
    fn parse_sprp_v10_ignores_uninitialized_pad31_and_uses_offset64_flags() {
        // Construct a minimal sprp v10 buffer with 1 dict entry, 0 leaves, and 2 72-byte instances:
        // - inst 0: pad31 = 0xBF (has bit 0x02!), m_Flags @ +64 = 0x0140 (NO bit 0x02), garbage lo
        // - inst 1: pad31 = 0x00, m_Flags @ +64 = 0x0102 (HAS bit 0x02), valid lo (100, 200, 300)
        let mut raw = Vec::new();
        raw.extend_from_slice(&1i32.to_le_bytes()); // dict_count = 1
        let mut name = [0u8; 128];
        name[..26].copy_from_slice(b"models/props_vineyard/ivy1");
        raw.extend_from_slice(&name);
        raw.extend_from_slice(&0i32.to_le_bytes()); // leaf_count = 0
        raw.extend_from_slice(&2i32.to_le_bytes()); // prop_count = 2

        let mut push_inst = |pad31: u8, lo: [f32; 3], flags_v10: u32| {
            let mut rec = [0u8; 72];
            rec[31] = pad31;
            rec[44..48].copy_from_slice(&lo[0].to_le_bytes());
            rec[48..52].copy_from_slice(&lo[1].to_le_bytes());
            rec[52..56].copy_from_slice(&lo[2].to_le_bytes());
            rec[64..68].copy_from_slice(&flags_v10.to_le_bytes());
            raw.extend_from_slice(&rec);
        };
        push_inst(0xBF, [0.0, -2.0, 0.0], 0x0140);
        push_inst(0x00, [100.0, 200.0, 300.0], 0x0102);

        let parsed = parse_sprp_header(&raw, 10).expect("sprp v10 parse");
        assert_eq!(parsed.instances.len(), 2);
        assert_eq!(
            parsed.instances[0].lighting_origin, None,
            "v10 pad31 garbage must NOT trigger STATIC_PROP_USE_LIGHTING_ORIGIN"
        );
        assert_eq!(
            parsed.instances[1].lighting_origin,
            Some([100.0, 200.0, 300.0])
        );
    }

    #[test]
    fn is_cluster_in_pvs_checks_bounds_and_bit_positions() {
        let bits = [1u64 << 5, 1u64 << 2]; // clusters 5 and 66
        assert!(!BspTree::is_cluster_in_pvs(&bits, -1));
        assert!(!BspTree::is_cluster_in_pvs(&bits, 0));
        assert!(BspTree::is_cluster_in_pvs(&bits, 5));
        assert!(BspTree::is_cluster_in_pvs(&bits, 66));
        assert!(!BspTree::is_cluster_in_pvs(&bits, 67));
        assert!(!BspTree::is_cluster_in_pvs(&bits, 500));
    }

    #[test]
    fn parse_entities_pass5_sky_fog_default_tonemap_clamp_prop_sprite_and_ropes() {
        let ents = br#"
{
"classname" "sky_camera"
"origin" "-4374 -3786 229.5"
"scale" "16"
"fogcolor" "255 255 255"
"fogstart" "500"
"fogend" "2000"
}
{
"classname" "env_fog_controller"
"fogcolor" "255 255 255"
"fogstart" "100"
"fogend" "1000"
}
{
"classname" "logic_auto"
"OnMapSpawn" "tonemap_global,SetAutoExposureMin,0.8,0,-1"
"OnMapSpawn" "tonemap_global,SetAutoExposureMax,0.6,0,-1"
}
{
"classname" "prop_dynamic"
"origin" "-408.6 1327.6 157.7"
"model" "models/props_2fort/lantern001.mdl"
}
{
"classname" "env_sprite"
"origin" "-408.1 1328.3 168.5"
"rendermode" "9"
"scale" "1"
"rendercolor" "255 255 255"
}
{
"classname" "env_sprite"
"origin" "200 300 400"
"rendermode" "9"
"scale" "0.75"
"rendercolor" "255 200 120"
}
{
"classname" "move_rope"
"targetname" "wire_a"
"nextkey" "wire_b"
"origin" "0 0 300"
"slack" "125"
"width" "2"
"subdiv" "6"
"ropematerial" "cable/cable.vmt"
}
{
"classname" "keyframe_rope"
"targetname" "wire_b"
"origin" "400 0 300"
}
"#;
        let parsed = parse_entities(ents);
        // 1. Omitted `fogenable` defaults to false on both `sky_camera` and `env_fog_controller`
        assert_eq!(parsed.sky_cameras.len(), 1);
        assert!(
            !parsed.sky_cameras[0].1.fog_enable,
            "sky_camera omitting fogenable must default to disabled (cp_snakewater_final1)"
        );
        assert_eq!(parsed.env.fog_max_density, 0.0);

        // 2. Inverted tonemap range [0.8, 0.6] clamps max = min = 0.8 (cp_sunshine)
        assert!((parsed.env.tonemap_min - 0.8).abs() < 1e-5);
        assert!((parsed.env.tonemap_max - 0.8).abs() < 1e-5);
        assert!((parsed.env.tonemap_exposure - 0.8).abs() < 1e-5);

        // 3. Prop-embedded kRenderWorldGlow env_sprite (lantern001) is occluded, unobstructed sprite kept
        assert_eq!(parsed.map_light_glows.len(), 1);
        assert!((parsed.map_light_glows[0].origin[0] - 200.0).abs() < 1e-3);

        // 4. Static move_rope -> keyframe_rope chain resolves into MapRope
        assert_eq!(parsed.map_ropes.len(), 1);
        assert!((parsed.map_ropes[0].p1[0] - 400.0).abs() < 1e-3);
        assert!((parsed.map_ropes[0].slack - 125.0).abs() < 1e-3);
    }

    #[test]
    fn query_capsule_contacts_handles_brush_corners_and_one_sided_displacements() {
        // 1. Box brush `[0..100, 0..100, 0..100]`
        let planes = vec![
            [1.0, 0.0, 0.0, 100.0],
            [-1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 100.0],
            [0.0, -1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 100.0],
            [0.0, 0.0, -1.0, 0.0],
        ];
        // Plus one-sided displacement triangle at z = 0 spanning x in [200..300], y in [0..100]
        let disp_tri = CollTri {
            v0: [200.0, 0.0, 0.0],
            v1: [300.0, 0.0, 0.0],
            v2: [200.0, 100.0, 0.0],
            normal: [0.0, 0.0, 1.0],
            one_sided: true,
        };
        let tree = BspTree {
            nodes: vec![BspNode::new([1.0, 0.0, 0.0], 150.0, [-1, -2])],
            leaf_stage: vec![0, 0],
            brush_planes: planes.into(),
            brush_sides: vec![0, 1, 2, 3, 4, 5].into(),
            brushes: vec![(0, 6)],
            leaf_brushes: vec![0].into(),
            leaf_brush_ranges: vec![(0, 0, 0), (0, 1, 1)],
            coll_tris: CollTriGrid::build(vec![disp_tri]),
            ..BspTree::default()
        };

        let mut contacts = Vec::new();
        // Horizontal capsule resting on top of the box at z = 103 with radius = 5 -> 2 support points, depth = 2!
        tree.query_capsule_contacts([20.0, 50.0, 103.0], [80.0, 50.0, 103.0], 5.0, &mut contacts);
        assert_eq!(contacts.len(), 2, "flat capsule should produce 2 floor contacts");
        for c in &contacts {
            assert!((c.normal[2] - 1.0).abs() < 1e-4);
            assert!((c.depth - 2.0).abs() < 1e-4);
        }

        // Bevel corner outside true Euclidean radius: corner at (100, 100, 100), sphere at (104, 104, 104)
        // dist = sqrt(48) ≈ 6.93 > radius 5.0 -> MUST reject false bevel contact!
        contacts.clear();
        tree.query_capsule_contacts([104.0, 104.0, 104.0], [104.0, 104.0, 104.0], 5.0, &mut contacts);
        assert!(contacts.is_empty(), "must reject bevel corner outside sphere radius");

        // One-sided displacement backside push-out: capsule dipped to z = -1.5 below terrain z = 0 (r = 4)
        contacts.clear();
        tree.query_capsule_contacts([220.0, 20.0, -1.5], [220.0, 20.0, -1.5], 4.0, &mut contacts);
        assert_eq!(contacts.len(), 1);
        assert!((contacts[0].normal[2] - 1.0).abs() < 1e-4, "must push upward out of one-sided disp");
        assert!((contacts[0].depth - 5.5).abs() < 1e-4);
    }

    #[test]
    fn parse_entities_and_eval_valve_fogblend_direction() {
        let ents = r#"
{
"classname" "env_fog_controller"
"fogenable" "1"
"fogblend" "1"
"use_angles" "1"
"angles" "-90 0 0"
"fogcolor" "188 196 216"
"fogcolor2" "66 73 96"
"fogstart" "-500"
"fogend" "7500"
"fogmaxdensity" ".65"
}
{
"classname" "sky_camera"
"origin" "9363.5 -9393 480"
"scale" "16"
"fogenable" "1"
"fogblend" "1"
"use_angles" "1"
"angles" "-90 0 0"
"fogcolor" "188 196 216"
"fogcolor2" "66 73 96"
"fogstart" "-500"
"fogend" "7500"
"fogmaxdensity" ".65"
}
"#;
        let parsed = parse_entities(ents.as_bytes());
        assert!(parsed.env.fog_blend);
        assert!((parsed.env.fog_dir[2] - 1.0).abs() < 1e-4, "pitch -90 must point +Z");
        let sc = parsed.sky_cameras.first().expect("sky_camera").1;
        assert!(sc.fog_blend);
        assert!((sc.fog_dir[2] - 1.0).abs() < 1e-4);

        // Looking straight up (+Z) -> primary fogcolor; straight down (-Z) -> secondary fogcolor2;
        // horizontal (0 Z) -> exact sRGB midpoint!
        let up = eval_valve_fog_color(sc.fog_color, sc.fog_color2, sc.fog_dir, true, [0.0, 0.0, 1.0]);
        let dn = eval_valve_fog_color(sc.fog_color, sc.fog_color2, sc.fog_dir, true, [0.0, 0.0, -1.0]);
        let hz = eval_valve_fog_color(sc.fog_color, sc.fog_color2, sc.fog_dir, true, [1.0, 0.0, 0.0]);
        assert!((up[0] - sc.fog_color[0]).abs() < 1e-4);
        assert!((dn[0] - sc.fog_color2[0]).abs() < 1e-4);
        let mid_srgb: f32 = (188.0 + 66.0) * 0.5 / 255.0;
        assert!((hz[0] - mid_srgb.powf(2.2)).abs() < 1e-3);
    }
}
