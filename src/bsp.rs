//! From-scratch Valve VBSP v20 loader with LZMA lump decompression,
//! brush faces, terrain displacements (`LUMP_DISPINFO`), baked VRAD lightmap
//! atlas packing, and VPK/pakfile texture resolution.

use crate::vpk::AssetStore;
use crate::vtf::{decode_vtf, DecodedVtf, GpuTexFormat};
use std::collections::HashMap;
use std::io::Cursor;
use std::path::Path;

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
const LUMP_PAKFILE: usize = 40;
const LUMP_TEXDATA_STRING_DATA: usize = 43;
const LUMP_TEXDATA_STRING_TABLE: usize = 44;
const LUMP_LIGHTING_HDR: usize = 53;
const LUMP_FACES_HDR: usize = 58;

// `SURF_*` flags from `bspflags.h`
const SURF_SKY2D: i32 = 0x0002;
const SURF_SKY: i32 = 0x0004;
const SURF_TRIGGER: i32 = 0x0040;
const SURF_NODRAW: i32 = 0x0080;
const SURF_HINT: i32 = 0x0100;
const SURF_SKIP: i32 = 0x0200;

const SKIP_SURF_MASK: i32 = SURF_SKY | SURF_SKY2D | SURF_NODRAW | SURF_HINT | SURF_SKIP | SURF_TRIGGER;

/// Vertex uploaded directly to Vulkan for single-draw-call bindless world rendering.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct WorldVertex {
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
    pub lm_uv: [f32; 2],
    pub color: [f32; 3], // fallback reflectivity / tint
    pub tex_id: u32,     // index into bindless texture array
}

/// Complete GPU-ready map mesh + textures + baked lightmap atlas.
pub struct BspWorld {
    pub vertices: Vec<WorldVertex>,
    pub indices: Vec<u32>,
    pub textures: Vec<DecodedVtf>,
    pub lightmap_width: u32,
    pub lightmap_height: u32,
    pub lightmap_rgba: Vec<u8>,
    pub bounds_min: [f32; 3],
    pub bounds_max: [f32; 3],
    pub brush_faces: usize,
    pub disp_faces: usize,
    pub missing_textures: Vec<String>,
}

impl BspWorld {
    /// Minimal placeholder world for instant GUI startup before a demo/map is opened,
    /// or for entity-only preview when a demo's `.bsp` is not installed locally.
    pub fn empty() -> Self {
        Self {
            vertices: Vec::new(),
            indices: Vec::new(),
            textures: vec![DecodedVtf {
                width: 1,
                height: 1,
                format: GpuTexFormat::Rgba8Srgb,
                data: vec![255, 255, 255, 255],
            }],
            lightmap_width: 1,
            lightmap_height: 1,
            lightmap_rgba: vec![255, 255, 255, 255],
            bounds_min: [-512.0; 3],
            bounds_max: [512.0; 3],
            brush_faces: 0,
            disp_faces: 0,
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
        // Reserve top-left 4x4 as neutral fullbright white (for unlit surfaces)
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

    /// Pack an `(lw x lh)` RGBExp32 lightmap patch into the atlas.
    /// Returns `(u0, v0, u_span, v_span)` for mapping `[0..1]` inside the patch.
    fn pack_patch(&mut self, lighting: &[u8], lightofs: i32, lw: u32, lh: u32) -> Option<(f32, f32, f32, f32)> {
        if lightofs < 0 || lw == 0 || lh == 0 || lw > 256 || lh > 256 {
            return None;
        }
        let start = lightofs as usize;
        let needed = (lw as usize) * (lh as usize) * 4;
        if start + needed > lighting.len() {
            return None;
        }

        // Allocate `(lw + 2) x (lh + 2)` with 1px border clamp so bilinear filter never bleeds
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
            let r = lighting[off] as f32 / 255.0;
            let g = lighting[off + 1] as f32 / 255.0;
            let b = lighting[off + 2] as f32 / 255.0;
            let exp = lighting[off + 3] as i8;
            let scale = 2.0f32.powi(exp as i32);
            // Source VRAD linear-to-display curve (with mild overbright headroom)
            let to_u8 = |v: f32| -> u8 {
                let lin = (v * scale * 0.72).max(0.0);
                // Soft Reinhard-ish knee so bright lamps don't clip harshly
                let mapped = lin / (1.0 + lin * 0.25);
                let srgb = mapped.clamp(0.0, 1.0).powf(1.0 / 2.2);
                (srgb * 255.0) as u8
            };
            [to_u8(r), to_u8(g), to_u8(b), 255]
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
        // Inner texel rect starts at (ox + 1, oy + 1)
        Some((
            (ox + 1) as f32 * inv_w,
            (oy + 1) as f32 * inv_h,
            lw as f32 * inv_w,
            lh as f32 * inv_h,
        ))
    }
}

/// Load a TF2 `.bsp` map and resolve its textures from its embedded pakfile + TF2 VPKs.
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

    // Prefer HDR faces+lighting when present (modern TF2 maps are compiled HDR!)
    let (faces_raw, lighting_raw) = if lumps[LUMP_FACES_HDR].len > 0 && lumps[LUMP_LIGHTING_HDR].len > 0 {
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

    // Limit brush faces to worldspawn (`models[0]`) so moving doors/triggers/func_brushes
    // don't float at world origin (0,0,0)!
    let models_raw = read_lump(LUMP_MODELS)?;
    let world_face_range = if models_raw.len() >= 48 {
        let first = i32_le(&models_raw, 40).max(0) as usize;
        let count = i32_le(&models_raw, 44).max(0) as usize;
        first..(first + count).min(faces.len())
    } else {
        0..faces.len()
    };

    // Parse displacements (size of `ddispinfo_t` in BSP v20 is 176 bytes)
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
        })
        .collect();

    // Texture table: index 0 = 4x4 white fallback texture
    let mut textures: Vec<DecodedVtf> = vec![DecodedVtf {
        width: 4,
        height: 4,
        format: GpuTexFormat::Rgba8Srgb,
        data: vec![255u8; 4 * 4 * 4],
    }];
    let mut texdata_to_slot: HashMap<i32, (u32, [f32; 3], bool)> = HashMap::new();
    let mut missing_textures: Vec<String> = Vec::new();

    let mut resolve_tex = |td_idx: i32| -> (u32, [f32; 3], bool) {
        if let Some(&cached) = texdata_to_slot.get(&td_idx) {
            return cached;
        }
        let Some(td) = texdatas.get(td_idx as usize) else {
            return (0, [0.7, 0.7, 0.7], false);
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
            || lower.contains("toolsoccluder");
        if skip {
            let entry = (0, [1.0, 1.0, 1.0], true);
            texdata_to_slot.insert(td_idx, entry);
            return entry;
        }

        let refl = [
            td.reflectivity[0].clamp(0.15, 1.0).powf(1.0 / 2.2),
            td.reflectivity[1].clamp(0.15, 1.0).powf(1.0 / 2.2),
            td.reflectivity[2].clamp(0.15, 1.0).powf(1.0 / 2.2),
        ];

        let slot = if textures.len() < 1020 {
            assets
                .load_material_vtf(&name)
                .and_then(|vtf| decode_vtf(&vtf))
                .map(|decoded| {
                    let id = textures.len() as u32;
                    textures.push(decoded);
                    id
                })
                .unwrap_or(0)
        } else {
            0
        };
        if slot == 0 {
            missing_textures.push(name);
        }

        let tint = if slot == 0 { refl } else { [1.0, 1.0, 1.0] };
        let entry = (slot, tint, false);
        texdata_to_slot.insert(td_idx, entry);
        entry
    };

    let mut atlas = LightmapAtlas::new(4096, 4096);
    let mut vertices: Vec<WorldVertex> = Vec::with_capacity(faces.len() * 6);
    let mut indices: Vec<u32> = Vec::with_capacity(faces.len() * 12);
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

    // 1. Standard worldspawn brush faces (skipping displacement parent faces)
    for fi in world_face_range {
        let face = faces[fi];
        if face.dispinfo >= 0 || face.numedges < 3 {
            continue;
        }
        let Some(ti) = texinfos.get(face.texinfo as usize) else {
            continue;
        };
        if (ti.flags & SKIP_SURF_MASK) != 0 {
            continue;
        }
        let Some(td) = texdatas.get(ti.texdata as usize) else {
            continue;
        };
        let (tex_id, tint, skip) = resolve_tex(ti.texdata);
        if skip {
            continue;
        }

        let mut normal = planes
            .get(face.planenum as usize)
            .map(|p| p.normal)
            .unwrap_or([0.0, 0.0, 1.0]);
        if face.side != 0 {
            normal = [-normal[0], -normal[1], -normal[2]];
        }

        let lw = (face.lm_size[0] + 1).max(0) as u32;
        let lh = (face.lm_size[1] + 1).max(0) as u32;
        let lm_rect = atlas.pack_patch(&lighting_raw, face.lightofs, lw, lh);

        let base_v = vertices.len() as u32;
        let mut poly_verts = 0u32;
        for ei in 0..face.numedges as usize {
            let se_idx = face.firstedge as usize + ei;
            let Some(&se) = surfedges.get(se_idx) else {
                break;
            };
            let v_idx = if se >= 0 {
                edges.get(se as usize).map(|e| e[0])
            } else {
                edges.get((-se) as usize).map(|e| e[1])
            };
            let Some(vi) = v_idx else { break };
            let Some(&pos) = verts.get(vi as usize) else {
                break;
            };
            update_bounds(pos);

            let u = (dot4(pos, ti.tex_vecs[0])) / td.width as f32;
            let v = (dot4(pos, ti.tex_vecs[1])) / td.height as f32;

            let lm_uv = if let Some((u0, v0, us, vs)) = lm_rect {
                let lu = (dot4(pos, ti.lm_vecs[0]) - face.lm_mins[0] as f32 + 0.5) / lw as f32;
                let lv = (dot4(pos, ti.lm_vecs[1]) - face.lm_mins[1] as f32 + 0.5) / lh as f32;
                [u0 + lu.clamp(0.0, 1.0) * us, v0 + lv.clamp(0.0, 1.0) * vs]
            } else {
                [2.0 / atlas.width as f32, 2.0 / atlas.height as f32]
            };

            vertices.push(WorldVertex {
                pos,
                normal,
                uv: [u, v],
                lm_uv,
                color: tint,
                tex_id,
            });
            poly_verts += 1;
        }

        if poly_verts >= 3 {
            // Source brush faces are CW when viewed from front; fan-triangulate
            for k in 1..(poly_verts - 1) {
                indices.push(base_v);
                indices.push(base_v + k);
                indices.push(base_v + k + 1);
            }
            brush_faces += 1;
        }
    }

    // 2. Displacement terrain surfaces (`LUMP_DISPINFO` + `LUMP_DISP_VERTS`)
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
        if (ti.flags & SKIP_SURF_MASK) != 0 {
            continue;
        }
        let Some(td) = texdatas.get(ti.texdata as usize) else {
            continue;
        };
        let (tex_id, tint, skip) = resolve_tex(ti.texdata);
        if skip {
            continue;
        }

        // Gather the 4 base quad corners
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

        // Rotate corners so `corners[0]` is closest to `disp.start_pos`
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
                grid_pos[row * side + col] = pos;
                grid_uv[row * side + col] = [
                    dot4(base_p, ti.tex_vecs[0]) / td.width as f32,
                    dot4(base_p, ti.tex_vecs[1]) / td.height as f32,
                ];
                grid_lm[row * side + col] = if let Some((u0, v0, us, vs)) = lm_rect {
                    // Displacements map lightmap linearly across [0..1]x[0..1]
                    [
                        u0 + ((0.5 + u_frac * (lw - 1) as f32) / lw as f32) * us,
                        v0 + ((0.5 + v_frac * (lh - 1) as f32) / lh as f32) * vs,
                    ]
                } else {
                    [2.0 / atlas.width as f32, 2.0 / atlas.height as f32]
                };
            }
        }

        // Compute smooth grid normals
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

        let base_v = vertices.len() as u32;
        for i in 0..(side * side) {
            vertices.push(WorldVertex {
                pos: grid_pos[i],
                normal: grid_n[i],
                uv: grid_uv[i],
                lm_uv: grid_lm[i],
                color: tint,
                tex_id,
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

    Ok(BspWorld {
        vertices,
        indices,
        textures,
        lightmap_width: atlas.width,
        lightmap_height: atlas.height,
        lightmap_rgba: atlas.pixels,
        bounds_min,
        bounds_max,
        brush_faces,
        disp_faces,
        missing_textures,
    })
}

/// Decompress Valve's `LZMA` BSP lump (`b"LZMA"`, `u32 actualSize`, `u32 lzmaSize`, `u8 props[5]`, stream).
fn decompress_valve_lzma(raw: &[u8]) -> Result<Vec<u8>, String> {
    let actual_size = u32::from_le_bytes(raw[4..8].try_into().unwrap()) as u64;
    let lzma_size = u32::from_le_bytes(raw[8..12].try_into().unwrap()) as usize;
    let payload_end = (17 + lzma_size).min(raw.len());
    // Standard LZMA header is 5 props bytes + 8-byte little-endian uncompressed size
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
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    dx * dx + dy * dy + dz * dz
}
