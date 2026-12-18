//! From-scratch Valve VBSP v20 loader with:
//! - LZMA lump decompression
//! - `LUMP_ENTITIES` parsing (`skyname`, `light_environment`, `env_fog_controller`, static brush entities)
//! - Authentic 6-face TF2 skybox loading (`rt, bk, lf, ft, up, dn`) + `SURF_SKY` occlusion mesh
//! - Worldspawn brushes + static `func_brush`/`func_illusionary`/`func_wall` submodels
//! - Terrain displacements (`LUMP_DISPINFO` + `LUMP_DISP_VERTS`) with 2-texture `WorldVertexTransition` alpha blending
//! - Shelf-packed `4096x4096` baked VRAD HDR lightmap atlas
//! - `LUMP_GAME_LUMP` (`sprp`) static props decoded via StudioMDL (`.mdl`/`.vvd`/`.dx90.vtx`)
//!   with baked VRAD 6-sided leaf ambient cube lighting (`LUMP_LEAF_AMBIENT_LIGHTING_HDR`)

use crate::mdl::{load_mdl, ParsedMdl};
use crate::vpk::{AssetStore, VmtInfo};
use crate::vtf::{decode_vtf, DecodedVtf, GpuTexFormat};
use std::collections::HashMap;
use std::io::Cursor;
use std::path::Path;

const LUMP_ENTITIES: usize = 0;
const LUMP_PLANES: usize = 1;
const LUMP_TEXDATA: usize = 2;
const LUMP_VERTEXES: usize = 3;
const LUMP_TEXINFO: usize = 6;
const LUMP_FACES: usize = 7;
const LUMP_LIGHTING: usize = 8;
const LUMP_EDGES: usize = 12;
const LUMP_SURFEDGES: usize = 13;
const LUMP_MODELS: usize = 14;
const LUMP_DISPINFO: usize = 26;
const LUMP_DISP_VERTS: usize = 33;
const LUMP_GAME_LUMP: usize = 35;
const LUMP_PAKFILE: usize = 40;
const LUMP_TEXDATA_STRING_DATA: usize = 43;
const LUMP_TEXDATA_STRING_TABLE: usize = 44;
const LUMP_LEAF_AMBIENT_INDEX_HDR: usize = 51;
const LUMP_LEAF_AMBIENT_INDEX: usize = 52;
const LUMP_LIGHTING_HDR: usize = 53;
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

/// Bit flags packed into the upper 16 bits of `WorldVertex::blend_flags`.
pub const WORLD_FLAG_ALPHATEST: u32 = 1 << 16;
pub const WORLD_FLAG_IS_PROP: u32 = 1 << 17;

/// 64-byte cache-line-aligned vertex uploaded directly to Vulkan for single-draw-call
/// bindless world + displacement + static prop rendering.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct WorldVertex {
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
    pub lm_uv: [f32; 2],
    pub color: [f32; 3],  // tint / fallback reflectivity (or baked VRAD prop cube light)
    pub tex_id: u32,      // primary bindless texture slot
    pub tex_id2: u32,     // secondary blend texture slot (displacements), 0 if unused
    pub blend_flags: u32, // low 16 bits = unorm blend alpha [0..65535], high 16 bits = WORLD_FLAG_*
}

/// Map lighting, atmospheric fog, and 6-face skybox bindings parsed from `LUMP_ENTITIES`.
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
        }
    }
}

/// Complete GPU-ready map mesh + skybox occlusion mesh + textures + baked lightmap atlas.
pub struct BspWorld {
    pub vertices: Vec<WorldVertex>,
    pub indices: Vec<u32>,
    pub sky_vertices: Vec<[f32; 3]>,
    pub sky_indices: Vec<u32>,
    pub textures: Vec<DecodedVtf>,
    pub lightmap_width: u32,
    pub lightmap_height: u32,
    pub lightmap_rgba: Vec<u8>,
    pub env: BspEnvironment,
    pub bounds_min: [f32; 3],
    pub bounds_max: [f32; 3],
    pub brush_faces: usize,
    pub disp_faces: usize,
    pub static_props: usize,
    pub missing_textures: Vec<String>,
}

impl BspWorld {
    /// Minimal placeholder world for instant GUI startup before a demo/map is opened,
    /// or for entity-only preview when a demo's `.bsp` is not installed locally.
    pub fn empty() -> Self {
        Self {
            vertices: Vec::new(),
            indices: Vec::new(),
            sky_vertices: Vec::new(),
            sky_indices: Vec::new(),
            textures: vec![DecodedVtf {
                width: 1,
                height: 1,
                format: GpuTexFormat::Rgba8Srgb,
                data: vec![255, 255, 255, 255],
            }],
            lightmap_width: 1,
            lightmap_height: 1,
            lightmap_rgba: vec![255, 255, 255, 255],
            env: BspEnvironment::default(),
            bounds_min: [-512.0; 3],
            bounds_max: [512.0; 3],
            brush_faces: 0,
            disp_faces: 0,
            static_props: 0,
            missing_textures: Vec::new(),
        }
    }
}

#[derive(Clone, Copy)]
struct LumpDir {
    ofs: usize,
    len: usize,
}

#[derive(Clone, Copy)]
struct Plane {
    normal: [f32; 3],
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
    alphatest: bool,
    skip: bool,
}

struct BrushEntityInstance {
    model_idx: usize,
    origin: [f32; 3],
    angles: [f32; 3],
}

struct ParsedEntities {
    skyname: String,
    env: BspEnvironment,
    brush_entities: Vec<BrushEntityInstance>,
}

/// 6-sided VRAD ambient light cube decoded to linear RGB (`+X, -X, +Y, -Y, +Z, -Z`).
#[derive(Clone, Copy)]
struct AmbientCube {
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
}

/// Simple shelf-packer for baked VRAD lightmap patches with 1px clamped borders.
struct LightmapAtlas {
    width: u32,
    height: u32,
    pixels: Vec<u8>,
    cur_x: u32,
    cur_y: u32,
    row_h: u32,
}

impl LightmapAtlas {
    fn new(width: u32, height: u32) -> Self {
        let mut pixels = vec![190u8; (width * height * 4) as usize];
        for y in 0..4 {
            for x in 0..4 {
                let idx = ((y * width + x) * 4) as usize;
                pixels[idx] = 220;
                pixels[idx + 1] = 220;
                pixels[idx + 2] = 220;
                pixels[idx + 3] = 255;
            }
        }
        Self {
            width,
            height,
            pixels,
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

        let sample = |lx: i32, ly: i32| -> [u8; 4] {
            let cx = lx.clamp(0, lw as i32 - 1) as usize;
            let cy = ly.clamp(0, lh as i32 - 1) as usize;
            let off = start + (cy * lw as usize + cx) * 4;
            let rgb = decode_rgbexp32(&lighting[off..off + 4]);
            let to_u8 = |v: f32| -> u8 {
                let lin = (v * 0.72).max(0.0);
                let mapped = lin / (1.0 + lin * 0.25);
                let srgb = mapped.clamp(0.0, 1.0).powf(1.0 / 2.2);
                (srgb * 255.0) as u8
            };
            [to_u8(rgb[0]), to_u8(rgb[1]), to_u8(rgb[2]), 255]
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
}

/// Load a TF2 `.bsp` map, skybox, brush entities, displacements, and static props.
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

    // Parse LUMP_ENTITIES for skybox, sun/ambient, fog, and static brush entities
    let ents_raw = read_lump(LUMP_ENTITIES).unwrap_or_default();
    let mut parsed_ents = parse_entities(&ents_raw);

    // Parse core geometry lumps
    let planes_raw = read_lump(LUMP_PLANES)?;
    let planes: Vec<Plane> = planes_raw
        .chunks_exact(20)
        .map(|c| Plane {
            normal: [f32_le(c, 0), f32_le(c, 4), f32_le(c, 8)],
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
    let (faces_raw, lighting_raw) =
        if lumps[LUMP_FACES_HDR].len > 0 && lumps[LUMP_LIGHTING_HDR].len > 0 {
            (read_lump(LUMP_FACES_HDR)?, read_lump(LUMP_LIGHTING_HDR)?)
        } else {
            (read_lump(LUMP_FACES)?, read_lump(LUMP_LIGHTING)?)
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
            first_face: i32_le(c, 40).max(0) as usize,
            num_faces: i32_le(c, 44).max(0) as usize,
        })
        .collect();

    let world_face_range = bsp_models
        .first()
        .map(|m| m.first_face..(m.first_face + m.num_faces).min(faces.len()))
        .unwrap_or(0..faces.len());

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

    // Parse VRAD leaf ambient light cubes for authentic indoor/outdoor static prop lighting!
    let leaf_ambient = load_leaf_ambient_cubes(&read_lump, &lumps);

    // Deduplicated bindless texture pool (slot 0 = 4x4 white fallback)
    let mut textures: Vec<DecodedVtf> = vec![DecodedVtf {
        width: 4,
        height: 4,
        format: GpuTexFormat::Rgba8Srgb,
        data: vec![255u8; 4 * 4 * 4],
    }];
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
                alphatest: false,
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
            || lower.contains("toolsblack");
        if skip {
            let entry = ResolvedTex {
                slot: 0,
                slot2: 0,
                tint: [1.0, 1.0, 1.0],
                alphatest: false,
                skip: true,
            };
            texdata_to_slot.insert(td_idx, entry);
            return entry;
        }

        let vmt = vmt_cache
            .entry(lower.clone())
            .or_insert_with(|| assets.resolve_vmt(&name))
            .clone();

        let slot = vmt
            .basetexture
            .as_deref()
            .and_then(|p| load_vtf_cached(&assets, p, &mut textures, &mut vtf_cache))
            .unwrap_or(0);
        let slot2 = vmt
            .basetexture2
            .as_deref()
            .and_then(|p| load_vtf_cached(&assets, p, &mut textures, &mut vtf_cache))
            .unwrap_or(0);

        if slot == 0 {
            missing_textures.push(name);
        }

        let refl = [
            td.reflectivity[0].clamp(0.15, 1.0).powf(1.0 / 2.2),
            td.reflectivity[1].clamp(0.15, 1.0).powf(1.0 / 2.2),
            td.reflectivity[2].clamp(0.15, 1.0).powf(1.0 / 2.2),
        ];
        let tint = if slot == 0 { refl } else { vmt.color_tint };
        let entry = ResolvedTex {
            slot,
            slot2,
            tint,
            alphatest: vmt.alphatest || vmt.translucent,
            skip: false,
        };
        texdata_to_slot.insert(td_idx, entry);
        entry
    };

    let mut atlas = LightmapAtlas::new(4096, 4096);
    let mut vertices: Vec<WorldVertex> = Vec::with_capacity(faces.len() * 6);
    let mut indices: Vec<u32> = Vec::with_capacity(faces.len() * 12);
    let mut sky_vertices: Vec<[f32; 3]> = Vec::with_capacity(2048);
    let mut sky_indices: Vec<u32> = Vec::with_capacity(4096);
    let mut bounds_min = [f32::MAX; 3];
    let mut bounds_max = [f32::MIN; 3];
    let mut brush_faces = 0usize;
    let mut disp_faces = 0usize;

    let mut update_bounds = |p: [f32; 3]| {
        for k in 0..3 {
            bounds_min[k] = bounds_min[k].min(p[k]);
            bounds_max[k] = bounds_max[k].max(p[k]);
        }
    };

    // Helper closure to emit a brush face with an optional entity transform `(rot, origin)`
    let mut emit_brush_face = |face: Face,
                               rot: Option<[[f32; 3]; 3]>,
                               offset: [f32; 3],
                               collect_sky: bool| {
        if face.dispinfo >= 0 || face.numedges < 3 {
            return;
        }
        let Some(ti) = texinfos.get(face.texinfo as usize) else {
            return;
        };

        // Emit SURF_SKY / SURF_SKY2D into dedicated skybox occlusion mesh!
        // This paints the authentic TF2 skybox AND occludes stacked multi-stage maps (e.g. pl_patagonia Stage 3)!
        if (ti.flags & SKY_SURF_MASK) != 0 {
            if collect_sky {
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
                        sky_indices.push(base_v);
                        sky_indices.push(base_v + k);
                        sky_indices.push(base_v + k + 1);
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
        let flags = if rt.alphatest { WORLD_FLAG_ALPHATEST } else { 0 };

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
            update_bounds(pos);

            vertices.push(WorldVertex {
                pos,
                normal: world_normal,
                uv: [u, v],
                lm_uv,
                color: rt.tint,
                tex_id: rt.slot,
                tex_id2: 0,
                blend_flags: flags,
            });
            poly_verts += 1;
        }

        if poly_verts >= 3 {
            for k in 1..(poly_verts - 1) {
                indices.push(base_v);
                indices.push(base_v + k);
                indices.push(base_v + k + 1);
            }
            brush_faces += 1;
        }
    };

    // 1. Worldspawn brush faces (`models[0]`) + SURF_SKY occlusion faces
    for fi in world_face_range {
        emit_brush_face(faces[fi], None, [0.0; 3], true);
    }

    // 2. Static brush entities (`func_brush`, `func_illusionary`, `func_wall`, `func_breakable`)
    for ent in &parsed_ents.brush_entities {
        let Some(bm) = bsp_models.get(ent.model_idx) else {
            continue;
        };
        let rot = if ent.angles == [0.0; 3] {
            None
        } else {
            Some(angle_matrix(ent.angles))
        };
        let end = (bm.first_face + bm.num_faces).min(faces.len());
        for fi in bm.first_face..end {
            emit_brush_face(faces[fi], rot, ent.origin, false);
        }
    }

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
                update_bounds(pos);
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

        let base_flags = if rt.alphatest { WORLD_FLAG_ALPHATEST } else { 0 };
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
                blend_flags: base_flags | (a16 & 0xffff),
            });
        }

        for row in 0..(side - 1) {
            for col in 0..(side - 1) {
                let i00 = base_v + (row * side + col) as u32;
                let i10 = base_v + (row * side + col + 1) as u32;
                let i01 = base_v + ((row + 1) * side + col) as u32;
                let i11 = base_v + ((row + 1) * side + col + 1) as u32;
                if ((row + col) & 1) == 0 {
                    indices.extend_from_slice(&[i00, i01, i10, i10, i01, i11]);
                } else {
                    indices.extend_from_slice(&[i00, i01, i11, i00, i11, i10]);
                }
            }
        }
        disp_faces += 1;
    }

    // 4. Static Props (`LUMP_GAME_LUMP` `sprp`) baked directly into our bindless mesh!
    let static_props = bake_static_props(
        &file,
        lumps[LUMP_GAME_LUMP],
        &assets,
        &leaf_ambient,
        &parsed_ents.env,
        &mut textures,
        &mut vtf_cache,
        &mut vmt_cache,
        &mut vertices,
        &mut indices,
    );

    Ok(BspWorld {
        vertices,
        indices,
        sky_vertices,
        sky_indices,
        textures,
        lightmap_width: atlas.width,
        lightmap_height: atlas.height,
        lightmap_rgba: atlas.pixels,
        env: parsed_ents.env,
        bounds_min,
        bounds_max,
        brush_faces,
        disp_faces,
        static_props,
        missing_textures,
    })
}

// =============================================================================
// STATIC PROPS (`LUMP_GAME_LUMP` `sprp`) + VRAD LEAF AMBIENT CUBES
// =============================================================================

#[allow(clippy::too_many_arguments)]
fn bake_static_props(
    bsp_file: &[u8],
    gl_dir: LumpDir,
    assets: &AssetStore,
    leaf_ambient: &[Option<AmbientCube>],
    env: &BspEnvironment,
    textures: &mut Vec<DecodedVtf>,
    vtf_cache: &mut HashMap<String, u32>,
    vmt_cache: &mut HashMap<String, VmtInfo>,
    vertices: &mut Vec<WorldVertex>,
    indices: &mut Vec<u32>,
) -> usize {
    if gl_dir.len < 4 || gl_dir.ofs + gl_dir.len > bsp_file.len() {
        return 0;
    }
    let gl = &bsp_file[gl_dir.ofs..gl_dir.ofs + gl_dir.len];
    let gl_count = i32_le(gl, 0).max(0) as usize;

    // Locate the `sprp` (little-endian `b"prps"`) game lump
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

    // Parse unique models once and cache them
    let mut mdl_cache: Vec<Option<ParsedMdl>> = vec![None; dict_count];
    let mut mdl_loaded: Vec<bool> = vec![false; dict_count];
    let mut skin_mat_cache: HashMap<(usize, i32, usize), (u32, [f32; 3], bool)> =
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
        let skin = i32_le(&raw, o + 32);

        // Optional uniform scale in v11+ (76-byte stride)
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

        // Pick baked VRAD leaf ambient cube from the prop's BSP leaves (average first valid leaf)
        let mut cube: Option<AmbientCube> = None;
        for li in 0..p_leaf_cnt.min(4) {
            if let Some(&leaf_id) = prop_leaves.get(first_leaf + li) {
                if let Some(Some(c)) = leaf_ambient.get(leaf_id as usize) {
                    cube = Some(*c);
                    break;
                }
            }
        }

        let rot = angle_matrix(angles);

        for sub in &parsed.submeshes {
            let mat_key = (prop_type, skin, sub.material_slot);
            let (tex_slot, mat_tint, alphatest) = *skin_mat_cache.entry(mat_key).or_insert_with(|| {
                if let Some(mat_path) = parsed.resolve_material(assets, skin, sub.material_slot) {
                    let vmt = vmt_cache
                        .entry(mat_path.clone())
                        .or_insert_with(|| assets.resolve_vmt(&mat_path))
                        .clone();
                    let slot = vmt
                        .basetexture
                        .as_deref()
                        .and_then(|p| load_vtf_cached(assets, p, textures, vtf_cache))
                        .unwrap_or(0);
                    (slot, vmt.color_tint, vmt.alphatest || vmt.translucent)
                } else {
                    (0, [0.75, 0.75, 0.75], false)
                }
            });

            let flags = WORLD_FLAG_IS_PROP | if alphatest { WORLD_FLAG_ALPHATEST } else { 0 };

            // Emit compact local vertices referenced by this submesh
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

                    // Evaluate baked VRAD 6-sided ambient cube + mild sun directional fill!
                    let baked = if let Some(c) = cube {
                        let raw_l = c.eval(wn);
                        // Gentle Reinhard curve matching LightmapAtlas so props match brush lighting seamlessly
                        let map_c = |v: f32| -> f32 {
                            let lin = (v * 1.15).max(0.0);
                            (lin / (1.0 + lin * 0.25)).clamp(0.03, 1.8)
                        };
                        [map_c(raw_l[0]), map_c(raw_l[1]), map_c(raw_l[2])]
                    } else {
                        // Fallback TF2 Half-Lambert hemisphere when leaf has no ambient sample
                        let hl = (dot3(wn, env.sun_dir) * 0.5 + 0.5).powi(2);
                        [
                            env.ambient_color[0] * 0.65 + env.sun_color[0] * hl * 0.65,
                            env.ambient_color[1] * 0.65 + env.sun_color[1] * hl * 0.65,
                            env.ambient_color[2] * 0.65 + env.sun_color[2] * hl * 0.65,
                        ]
                    };

                    let color = [
                        baked[0] * mat_tint[0],
                        baked[1] * mat_tint[1],
                        baked[2] * mat_tint[2],
                    ];

                    let id = (vertices.len() as u32) - base_v;
                    vertices.push(WorldVertex {
                        pos: wpos,
                        normal: wn,
                        uv: mv.uv,
                        lm_uv: [0.0, 0.0],
                        color,
                        tex_id: tex_slot,
                        tex_id2: 0,
                        blend_flags: flags,
                    });
                    id
                });
                indices.push(base_v + dst_idx);
            }
        }
        baked_count += 1;
    }

    baked_count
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
        // Average up to 4 samples in the leaf for smooth stable prop illumination
        let n = count.min(4).min(sample_count_total - first);
        let mut accum = [[0.0f32; 3]; 6];
        for s in 0..n {
            let base = (first + s) * 28;
            for face in 0..6 {
                let rgb = decode_rgbexp32(&lit_raw[base + face * 4..base + face * 4 + 4]);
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
    let mut brush_entities = Vec::new();
    let mut got_light_env = false;
    let mut got_fog = false;

    let mut cur: HashMap<String, String> = HashMap::new();
    for line in text.lines() {
        let s = line.trim();
        if s == "{" {
            cur.clear();
        } else if s == "}" {
            let cn = cur.get("classname").map(|x| x.as_str()).unwrap_or("");
            match cn {
                "worldspawn" => {
                    if let Some(sky) = cur.get("skyname") {
                        skyname = sky.clone();
                    }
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
                    // Source light_environment shines FROM the sun in direction (pitch, yaw);
                    // sun_dir points TOWARD the sun (negated light direction!)
                    let p = pitch.to_radians();
                    let y = angles[1].to_radians();
                    let shine = [p.cos() * y.cos(), p.cos() * y.sin(), -p.sin()];
                    env.sun_dir = norm3([-shine[0], -shine[1], (-shine[2]).max(0.18)]);

                    if let Some((rgb, bright)) = cur.get("_light").and_then(|v| parse_light_rgba(v))
                    {
                        let gain = (bright / 450.0).clamp(0.15, 1.35);
                        env.sun_color = [rgb[0] * gain, rgb[1] * gain, rgb[2] * gain];
                    }
                    if let Some((rgb, bright)) =
                        cur.get("_ambient").and_then(|v| parse_light_rgba(v))
                    {
                        let gain = (bright / 400.0).clamp(0.08, 1.0);
                        env.ambient_color = [rgb[0] * gain, rgb[1] * gain, rgb[2] * gain];
                    }
                }
                "env_fog_controller" if !got_fog => {
                    got_fog = true;
                    if let Some(rgb) = cur.get("fogcolor").and_then(|v| parse_rgb255(v)) {
                        env.fog_color = rgb;
                    }
                    if let Some(fs) = cur.get("fogstart").and_then(|v| v.trim().parse::<f32>().ok())
                    {
                        env.fog_start = fs.max(200.0);
                    }
                    if let Some(fe) = cur.get("fogend").and_then(|v| v.trim().parse::<f32>().ok()) {
                        env.fog_end = fe.max(env.fog_start + 1000.0);
                    }
                    if let Some(fd) = cur
                        .get("fogmaxdensity")
                        .and_then(|v| v.trim().parse::<f32>().ok())
                    {
                        env.fog_max_density = fd.clamp(0.0, 0.72);
                    }
                }
                "func_brush"
                | "func_illusionary"
                | "func_wall"
                | "func_wall_toggle"
                | "func_breakable" => {
                    // Skip invisible / start-disabled brushes (StartDisabled = 1 or rendermode 10)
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
                cur.insert(k.to_ascii_lowercase(), v);
            }
        }
    }

    ParsedEntities {
        skyname,
        env,
        brush_entities,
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
        vec![no_hdr.to_string(), clean.clone()]
    } else {
        vec![clean.clone()]
    };

    for base in base_candidates {
        let mut ids = [0u32; 6];
        let mut scales = [1.0f32; 6];
        let mut loaded = 0usize;
        for (i, suf) in suffixes.iter().enumerate() {
            let mat = format!("skybox/{base}{suf}");
            let vmt = assets.resolve_vmt(&mat);
            if let Some(vtf_path) = &vmt.basetexture {
                if let Some(slot) = load_vtf_cached(assets, vtf_path, textures, vtf_cache) {
                    ids[i] = slot;
                    let tex = &textures[slot as usize];
                    // Side faces in TF2 half-skyboxes (like `sky_tf2_04side`) are 512x256 with scale 1 2!
                    let is_half = i < 4 && (vmt.half_height_sky || tex.height * 2 == tex.width);
                    scales[i] = if is_half { 2.0 } else { 1.0 };
                    loaded += 1;
                }
            }
        }
        if loaded >= 4 {
            // Fill any missing face (e.g., `dn`) from a loaded neighbor so nothing shows bright white
            let fallback = ids[0].max(ids[3]).max(ids[4]);
            for id in &mut ids {
                if *id == 0 {
                    *id = fallback;
                }
            }
            env.sky_tex_ids = ids;
            env.sky_v_scale = scales;
            env.has_skybox = true;
            return;
        }
    }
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

    // Row-major 3x3 matching `matrix[row][col]`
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
    // Convert sRGB 0..255 into linear RGB for our sRGB swapchain!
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
