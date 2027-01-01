//! From-scratch Valve StudioMDL v44–49 (`.mdl` + `.vvd` + `.dx90.vtx`) loader.
//!
//! Follows the exact binary layouts in `source-sdk-2013/src/public/studio.h`
//! and `source-sdk-2013/src/public/optimize.h`. Supports:
//! - Multi-bodypart meshes (default active bodygroup model 0)
//! - `.vvd` LOD-0 vertex fixup reconstruction
//! - `.dx90.vtx` packed triangle lists & triangle strips
//! - Skin families (`skin 0` = RED, `skin 1` = BLU, prop skin variants)
//! - Material resolution across `cdtextures` + VPK/BSP pakfile `AssetStore`

use crate::vpk::AssetStore;

const MSTUDIO_BONE_SIZE: usize = 216;
const MSTUDIO_ATTACHMENT_SIZE: usize = 92;
const MSTUDIO_HITBOXSET_SIZE: usize = 12;
const MSTUDIO_BBOX_SIZE: usize = 68;
const MSTUDIO_VERTEX_SIZE: usize = 48;
const MSTUDIO_TEXTURE_SIZE: usize = 64;
const MSTUDIO_BODYPART_SIZE: usize = 16;
const MSTUDIO_MODEL_SIZE: usize = 148;
const MSTUDIO_MESH_SIZE: usize = 116;
const MSTUDIO_EYEBALL_SIZE: usize = 172;

// Packed `OptimizedModel` (`.dx90.vtx`) struct sizes from `optimize.h` (`#pragma pack(1)`)
const VTX_BODYPART_SIZE: usize = 8;
const VTX_MODEL_SIZE: usize = 8;
const VTX_LOD_SIZE: usize = 12;
const VTX_MESH_SIZE: usize = 9;
const VTX_STRIPGROUP_SIZE: usize = 25;
const VTX_STRIP_SIZE: usize = 27;
const VTX_VERTEX_SIZE: usize = 9;

const STRIP_IS_TRISTRIP: u8 = 0x02;

/// Valve `STUDIOHDR_FLAGS_STATIC_PROP` (`studio.h`): vertices are already baked into final
/// Source Z-up orientation by `studiomdl` (`$staticprop`) with a single identity `static_prop` bone.
pub const STUDIOHDR_FLAGS_STATIC_PROP: u32 = 0x0000_0010;

#[derive(Debug, Clone, Copy)]
pub struct MdlVertex {
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
    pub bone_ids: [u8; 4],
    pub bone_weights: [f32; 4],
}

/// Decoded `mstudiobone_t` (216 bytes) skeleton joint + inverse bind matrix (`poseToBone`).
#[derive(Debug, Clone)]
pub struct MdlBone {
    pub name: String,
    pub parent: i32,
    pub pos: [f32; 3],
    pub quat: [f32; 4],
    pub rot: [f32; 3],
    pub pos_scale: [f32; 3],
    pub rot_scale: [f32; 3],
    pub pose_to_bone: [[f32; 4]; 3],
}

/// Decoded `mstudioattachment_t` (92 bytes) attachment point (e.g., weapon `"muzzle"`).
#[derive(Debug, Clone)]
pub struct MdlAttachment {
    pub name: String,
    pub bone_idx: usize,
    pub local: [[f32; 4]; 3],
}

/// Decoded `mstudiobbox_t` (68 bytes) hitbox attached to a StudioMDL skeleton bone
/// (used by Valve's `Position on Model Random` & `Movement Lock to Bone` particle ops!).
#[derive(Debug, Clone, Copy)]
pub struct MdlHitbox {
    pub bone_idx: usize,
    pub group: i32,
    pub bbmin: [f32; 3],
    pub bbmax: [f32; 3],
}

#[derive(Debug, Clone)]
pub struct MdlSubmesh {
    pub material_slot: usize, // index into skinref row
    pub indices: Vec<u32>,
}

/// One StudioMDL bodypart (`hat`, `headphones`, `head`, `rightarm`, etc.) with all its
/// selectable `m_nBody` model variants (`variant = (body / base) % variants.len()`).
#[derive(Debug, Clone)]
pub struct MdlBodyPart {
    pub name: String,
    pub base: u32,
    pub variants: Vec<Vec<MdlSubmesh>>,
}

/// Decoded StudioMDL mesh at LOD 0, ready to stamp out static prop instances
/// or upload directly as a dynamic / GPU-skinned TF2 class/weapon model.
#[derive(Debug, Clone)]
pub struct ParsedMdl {
    pub checksum: u32,
    pub flags: u32,
    pub vertices: Vec<MdlVertex>,
    pub submeshes: Vec<MdlSubmesh>,
    pub bodyparts: Vec<MdlBodyPart>,
    /// Per-strip-group LOD-0 VVD vertex index lists (for matching BSP `sp_hdr_*.vhv` vertex lighting).
    pub lod0_sg_vvd_indices: Vec<Vec<u32>>,
    pub bones: Vec<MdlBone>,
    pub attachments: Vec<MdlAttachment>,
    pub hitboxes: Vec<MdlHitbox>,
    pub texture_names: Vec<String>,
    pub cd_textures: Vec<String>,
    pub skin_table: Vec<i16>,
    pub num_skinref: usize,
    pub num_skinfamilies: usize,
}

fn join_and_normalize_mat_path(dir: &str, rel: &str) -> String {
    let mut parts: Vec<&str> = Vec::with_capacity(8);
    for seg in dir.split('/').chain(rel.split('/')) {
        match seg {
            "" | "." => {}
            ".." => {
                parts.pop();
            }
            s => parts.push(s),
        }
    }
    parts.join("/")
}

impl ParsedMdl {
    /// Resolve the best material path for `(skin, material_slot)` against `AssetStore`.
    pub fn resolve_material(&self, assets: &AssetStore, skin: i32, material_slot: usize) -> Option<String> {
        let tex_idx = self.texture_index_for_skin(skin, material_slot)?;
        let raw_tex = self.texture_names.get(tex_idx)?;
        let tex_clean = raw_tex
            .replace('\\', "/")
            .trim_start_matches('/')
            .to_ascii_lowercase();

        // Try exact path first if it already looks qualified (and does not use `..` traversal)
        if tex_clean.contains('/') && !tex_clean.contains("..") {
            let vmt = format!("materials/{tex_clean}.vmt");
            if assets.has_file(&vmt) {
                return Some(tex_clean);
            }
        }

        // Try each pre-normalized cdtexture search directory (collapsing `..` segments for
        // materials like Medic's `..\..\effects\invulnfx_red` or Spy's `/../../effects/invulnfx_red`!)
        for dir in &self.cd_textures {
            let cand = join_and_normalize_mat_path(dir, &tex_clean);
            if assets.has_file(&format!("materials/{cand}.vmt"))
                || assets.has_file(&format!("materials/{cand}.vtf"))
            {
                return Some(cand);
            }
        }

        // Fallback: try basename inside each cdtexture even if raw_tex had a stale prefix
        if let Some((_, base)) = tex_clean.rsplit_once('/') {
            for dir in &self.cd_textures {
                let cand = if dir.is_empty() {
                    base.to_string()
                } else {
                    format!("{dir}/{base}")
                };
                if assets.has_file(&format!("materials/{cand}.vmt")) {
                    return Some(cand);
                }
            }
        }

        Some(tex_clean)
    }

    fn texture_index_for_skin(&self, skin: i32, material_slot: usize) -> Option<usize> {
        if self.num_skinref > 0 && self.num_skinfamilies > 0 {
            let fam = (skin.max(0) as usize).min(self.num_skinfamilies - 1);
            let idx = fam * self.num_skinref + material_slot;
            if let Some(&ti) = self.skin_table.get(idx) {
                if ti >= 0 && (ti as usize) < self.texture_names.len() {
                    return Some(ti as usize);
                }
            }
        }
        if material_slot < self.texture_names.len() {
            Some(material_slot)
        } else {
            None
        }
    }

    /// Remap Maya Y-up player models (`+Y = up, +Z = front, +X = right`) into
    /// Source Z-up (`+X = forward, +Y = left, +Z = up`), preserving right-handed winding.
    pub fn convert_maya_yup_to_source_zup(&mut self) {
        for v in &mut self.vertices {
            v.pos = [v.pos[2], -v.pos[0], v.pos[1]];
            v.normal = [v.normal[2], -v.normal[0], v.normal[1]];
        }
    }

    /// Pre-bake constant StudioMDL skinning matrices (`global[b] * pose_to_bone[b]`) directly
    /// into LOD-0 vertices and normals for non-animated dynamic props whose single 1-frame
    /// reference/idle sequence carries a non-identity `$upaxis` or root bone orientation.
    pub fn bake_bone_skin(&mut self, skin_mats: &[[[f32; 4]; 3]]) {
        if skin_mats.is_empty() {
            return;
        }
        for v in &mut self.vertices {
            let mut p = [0.0f32; 3];
            let mut n = [0.0f32; 3];
            let mut w_sum = 0.0f32;
            for k in 0..3 {
                let w = v.bone_weights[k];
                if w <= 0.0 {
                    continue;
                }
                let bi = (v.bone_ids[k] as usize).min(skin_mats.len() - 1);
                let m = skin_mats[bi];
                p[0] += w * (m[0][0] * v.pos[0] + m[0][1] * v.pos[1] + m[0][2] * v.pos[2] + m[0][3]);
                p[1] += w * (m[1][0] * v.pos[0] + m[1][1] * v.pos[1] + m[1][2] * v.pos[2] + m[1][3]);
                p[2] += w * (m[2][0] * v.pos[0] + m[2][1] * v.pos[1] + m[2][2] * v.pos[2] + m[2][3]);
                n[0] += w * (m[0][0] * v.normal[0] + m[0][1] * v.normal[1] + m[0][2] * v.normal[2]);
                n[1] += w * (m[1][0] * v.normal[0] + m[1][1] * v.normal[1] + m[1][2] * v.normal[2]);
                n[2] += w * (m[2][0] * v.normal[0] + m[2][1] * v.normal[1] + m[2][2] * v.normal[2]);
                w_sum += w;
            }
            if w_sum > 0.0 {
                let inv_w = if (w_sum - 1.0).abs() > 1e-4 {
                    1.0 / w_sum
                } else {
                    1.0
                };
                v.pos = [p[0] * inv_w, p[1] * inv_w, p[2] * inv_w];
                let nlen = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
                if nlen > 1e-6 {
                    v.normal = [n[0] / nlen, n[1] / nlen, n[2] / nlen];
                }
            }
        }
    }
}

/// Load a `.mdl` + `.vvd` + `.dx90.vtx` model from `AssetStore`.
/// `model_path` may be e.g. `"models/props_forest/shrub_03b.mdl"` or `"models/player/soldier.mdl"`.
pub fn load_mdl(assets: &AssetStore, model_path: &str) -> Option<ParsedMdl> {
    let norm = model_path
        .replace('\\', "/")
        .trim_start_matches('/')
        .to_ascii_lowercase();
    let stem = norm.strip_suffix(".mdl").unwrap_or(&norm);

    let mdl = assets.read_file(&format!("{stem}.mdl"))?;
    let vvd = assets.read_file(&format!("{stem}.vvd"))?;
    let vtx = assets
        .read_file(&format!("{stem}.dx90.vtx"))
        .or_else(|| assets.read_file(&format!("{stem}.dx80.vtx")))
        .or_else(|| assets.read_file(&format!("{stem}.sw.vtx")))?;

    parse_mdl_buffers(&mdl, &vvd, &vtx)
}

/// Parse raw `.mdl`, `.vvd`, and `.dx90.vtx` byte buffers into LOD-0 vertices & submeshes.
pub fn parse_mdl_buffers(mdl: &[u8], vvd: &[u8], vtx: &[u8]) -> Option<ParsedMdl> {
    if mdl.len() < 244 || &mdl[0..4] != b"IDST" {
        return None;
    }
    let version = i32_le(mdl, 4);
    if !(44..=49).contains(&version) {
        return None;
    }
    let checksum = i32_le(mdl, 8) as u32;
    let flags = i32_le(mdl, 152) as u32;

    let num_textures = i32_le(mdl, 204).max(0) as usize;
    let texture_index = i32_le(mdl, 208).max(0) as usize;
    let num_cdtextures = i32_le(mdl, 212).max(0) as usize;
    let cdtexture_index = i32_le(mdl, 216).max(0) as usize;
    let num_skinref = i32_le(mdl, 220).max(0) as usize;
    let num_skinfamilies = i32_le(mdl, 224).max(0) as usize;
    let skin_index = i32_le(mdl, 228).max(0) as usize;
    let num_bodyparts = i32_le(mdl, 232).max(0) as usize;
    let bodypart_index = i32_le(mdl, 236).max(0) as usize;

    // 1. Read material names
    let mut texture_names = Vec::with_capacity(num_textures);
    for i in 0..num_textures {
        let base = texture_index + i * MSTUDIO_TEXTURE_SIZE;
        if base + 4 > mdl.len() {
            break;
        }
        let name_off = i32_le(mdl, base);
        let name = read_cstr_rel(mdl, base, name_off).unwrap_or_default();
        texture_names.push(name);
    }

    // 2. Read & pre-normalize cdtexture search paths (offsets are from start of MDL)
    let mut cd_textures = Vec::with_capacity(num_cdtextures);
    for i in 0..num_cdtextures {
        let p = cdtexture_index + i * 4;
        if p + 4 > mdl.len() {
            break;
        }
        let off = i32_le(mdl, p);
        if let Some(s) = read_cstr_rel(mdl, 0, off) {
            let mut dir = s.replace('\\', "/").trim_matches('/').to_ascii_lowercase();
            if let Some(stripped) = dir.strip_prefix("materials/") {
                dir = stripped.to_string();
            }
            cd_textures.push(dir);
        }
    }

    // 3. Read skin replacement table
    let total_skin_entries = num_skinref.saturating_mul(num_skinfamilies);
    let mut skin_table = Vec::with_capacity(total_skin_entries.min(4096));
    if skin_index + total_skin_entries * 2 <= mdl.len() {
        for i in 0..total_skin_entries {
            skin_table.push(i16_le(mdl, skin_index + i * 2));
        }
    }

    // 4. Parse `.vvd` vertex pool (applying LOD-0 fixup table when present)
    let mut vvd_verts = parse_vvd_lod0(vvd)?;
    if vvd_verts.is_empty() {
        return None;
    }

    let bones = parse_mdl_bones(mdl);
    let attachments = parse_mdl_attachments(mdl);
    let hitboxes = parse_mdl_hitboxes(mdl);

    // 5. Parse `.dx90.vtx` header & walk BodyParts -> Model[0] -> LOD[0] -> Meshes -> StripGroups -> Strips
    if vtx.len() < 36 || i32_le(vtx, 0) != 7 {
        return None;
    }
    let vtx_num_bp = i32_le(vtx, 28).max(0) as usize;
    let vtx_bp_off = i32_le(vtx, 32).max(0) as usize;

    let mut submeshes: Vec<MdlSubmesh> = Vec::new();
    let mut bodyparts: Vec<MdlBodyPart> = Vec::new();
    let mut lod0_sg_vvd_indices: Vec<Vec<u32>> = Vec::new();
    let bp_count = num_bodyparts.min(vtx_num_bp);

    for bp_i in 0..bp_count {
        let mdl_bp = bodypart_index + bp_i * MSTUDIO_BODYPART_SIZE;
        let vtx_bp = vtx_bp_off + bp_i * VTX_BODYPART_SIZE;
        if mdl_bp + MSTUDIO_BODYPART_SIZE > mdl.len() || vtx_bp + VTX_BODYPART_SIZE > vtx.len() {
            break;
        }
        let bp_name = read_cstr_rel(mdl, mdl_bp, i32_le(mdl, mdl_bp)).unwrap_or_default();
        let mdl_num_models = i32_le(mdl, mdl_bp + 4).max(0) as usize;
        let bp_base = i32_le(mdl, mdl_bp + 8).max(1) as u32;
        let mdl_model_off = i32_le(mdl, mdl_bp + 12);
        let vtx_num_models = i32_le(vtx, vtx_bp).max(0) as usize;
        let vtx_model_off = i32_le(vtx, vtx_bp + 4);
        let var_count = mdl_num_models.min(vtx_num_models);
        if var_count == 0 {
            continue;
        }

        let mut bp_variants: Vec<Vec<MdlSubmesh>> = Vec::with_capacity(var_count);

        for var_i in 0..var_count {
            let mut var_submeshes: Vec<MdlSubmesh> = Vec::new();
            let Some(mdl_mod) = checked_rel(
                mdl_bp,
                mdl_model_off + (var_i * MSTUDIO_MODEL_SIZE) as i32,
                mdl.len(),
                MSTUDIO_MODEL_SIZE,
            ) else {
                bp_variants.push(var_submeshes);
                continue;
            };
            let Some(vtx_mod) = checked_rel(
                vtx_bp,
                vtx_model_off + (var_i * VTX_MODEL_SIZE) as i32,
                vtx.len(),
                VTX_MODEL_SIZE,
            ) else {
                bp_variants.push(var_submeshes);
                continue;
            };

            let mdl_num_meshes = i32_le(mdl, mdl_mod + 72).max(0) as usize;
            let mdl_mesh_off = i32_le(mdl, mdl_mod + 76);
            let mdl_vert_byte_off = i32_le(mdl, mdl_mod + 84).max(0) as usize;
            let model_vert_base = mdl_vert_byte_off / MSTUDIO_VERTEX_SIZE;
            let mdl_num_eyeballs = i32_le(mdl, mdl_mod + 100).max(0) as usize;
            let mdl_eyeball_off = i32_le(mdl, mdl_mod + 104);

            let vtx_num_lods = i32_le(vtx, vtx_mod).max(0) as usize;
            let vtx_lod_off = i32_le(vtx, vtx_mod + 4);
            if mdl_num_meshes == 0 || vtx_num_lods == 0 {
                bp_variants.push(var_submeshes);
                continue;
            }

            // Always load LOD 0 (highest detail)
            let Some(vtx_lod) = checked_rel(vtx_mod, vtx_lod_off, vtx.len(), VTX_LOD_SIZE) else {
                bp_variants.push(var_submeshes);
                continue;
            };
            let vtx_num_meshes = i32_le(vtx, vtx_lod).max(0) as usize;
            let vtx_mesh_off = i32_le(vtx, vtx_lod + 4);
            let mesh_count = mdl_num_meshes.min(vtx_num_meshes);

            for m_i in 0..mesh_count {
                let Some(mdl_mesh) = checked_rel(
                    mdl_mod,
                    mdl_mesh_off + (m_i * MSTUDIO_MESH_SIZE) as i32,
                    mdl.len(),
                    MSTUDIO_MESH_SIZE,
                ) else {
                    break;
                };
                let Some(vtx_mesh) = checked_rel(
                    vtx_lod,
                    vtx_mesh_off + (m_i * VTX_MESH_SIZE) as i32,
                    vtx.len(),
                    VTX_MESH_SIZE,
                ) else {
                    break;
                };

                let material_slot = i32_le(mdl, mdl_mesh).max(0) as usize;
                let mesh_num_verts = i32_le(mdl, mdl_mesh + 8).max(0) as usize;
                let mesh_vert_off = i32_le(mdl, mdl_mesh + 12).max(0) as usize;
                let mesh_mat_type = i32_le(mdl, mdl_mesh + 24);
                let mesh_mat_param = i32_le(mdl, mdl_mesh + 28);
                let base_v = model_vert_base + mesh_vert_off;

                // Exact Valve `CStudioRender::R_StudioEyeballPosition` (`r_studioflex.cpp:45-95`):
                // `EyeRefract` eyeball meshes (`materialtype == 1`) store ambient-occlusion UVs
                // in VVD; project the real straight-ahead iris UVs from `mstudioeyeball_t` using
                // the head bone's `pose_to_bone` inverse bind matrix!
                if mesh_mat_type == 1
                    && mesh_mat_param >= 0
                    && (mesh_mat_param as usize) < mdl_num_eyeballs
                {
                    if let Some(eb_off) = checked_rel(
                        mdl_mod,
                        mdl_eyeball_off + (mesh_mat_param as usize * MSTUDIO_EYEBALL_SIZE) as i32,
                        mdl.len(),
                        MSTUDIO_EYEBALL_SIZE,
                    ) {
                        let eb_bone = i32_le(mdl, eb_off + 4);
                        if eb_bone >= 0 && (eb_bone as usize) < bones.len() {
                            let org = [
                                f32_le(mdl, eb_off + 8),
                                f32_le(mdl, eb_off + 12),
                                f32_le(mdl, eb_off + 16),
                            ];
                            let zoffset = f32_le(mdl, eb_off + 20);
                            let up_raw = [
                                f32_le(mdl, eb_off + 28),
                                f32_le(mdl, eb_off + 32),
                                f32_le(mdl, eb_off + 36),
                            ];
                            let fwd_raw = [
                                -f32_le(mdl, eb_off + 40),
                                -f32_le(mdl, eb_off + 44),
                                -f32_le(mdl, eb_off + 48),
                            ];
                            let iris_scale = f32_le(mdl, eb_off + 60);
                            if iris_scale.is_finite() && iris_scale > 0.05 {
                                let norm3 = |v: [f32; 3]| -> [f32; 3] {
                                    let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
                                    if l > 1e-8 {
                                        [v[0] / l, v[1] / l, v[2] / l]
                                    } else {
                                        [0.0, 0.0, 1.0]
                                    }
                                };
                                let cross3 = |a: [f32; 3], b: [f32; 3]| -> [f32; 3] {
                                    [
                                        a[1] * b[2] - a[2] * b[1],
                                        a[2] * b[0] - a[0] * b[2],
                                        a[0] * b[1] - a[1] * b[0],
                                    ]
                                };
                                let up0 = norm3(up_raw);
                                let fwd0 = norm3(fwd_raw);
                                let right0 = norm3(cross3(fwd0, up0));
                                let fwd1 = norm3([
                                    fwd0[0] + 2.0 * zoffset * right0[0],
                                    fwd0[1] + 2.0 * zoffset * right0[1],
                                    fwd0[2] + 2.0 * zoffset * right0[2],
                                ]);
                                let right = norm3(cross3(fwd1, up0));
                                let up = norm3(cross3(right, fwd1));
                                let p2b = bones[eb_bone as usize].pose_to_bone;
                                let v_end = (base_v + mesh_num_verts).min(vvd_verts.len());
                                for v in &mut vvd_verts[base_v..v_end] {
                                    let p = v.pos;
                                    let bx = p2b[0][0] * p[0]
                                        + p2b[0][1] * p[1]
                                        + p2b[0][2] * p[2]
                                        + p2b[0][3];
                                    let by = p2b[1][0] * p[0]
                                        + p2b[1][1] * p[1]
                                        + p2b[1][2] * p[2]
                                        + p2b[1][3];
                                    let bz = p2b[2][0] * p[0]
                                        + p2b[2][1] * p[1]
                                        + p2b[2][2] * p[2]
                                        + p2b[2][3];
                                    let dx = bx - org[0];
                                    let dy = by - org[1];
                                    let dz = bz - org[2];
                                    let u = -iris_scale
                                        * (dx * right[0] + dy * right[1] + dz * right[2])
                                        + 0.5;
                                    let vv = -iris_scale
                                        * (dx * up[0] + dy * up[1] + dz * up[2])
                                        + 0.5;
                                    v.uv = [u, vv];
                                }
                            }
                        }
                    }
                }

                let num_sg = i32_le(vtx, vtx_mesh).max(0) as usize;
                let sg_off = i32_le(vtx, vtx_mesh + 4);

                let mut indices = Vec::new();
                for sg_i in 0..num_sg {
                    let Some(sg) = checked_rel(
                        vtx_mesh,
                        sg_off + (sg_i * VTX_STRIPGROUP_SIZE) as i32,
                        vtx.len(),
                        VTX_STRIPGROUP_SIZE,
                    ) else {
                        break;
                    };
                    let sg_num_verts = i32_le(vtx, sg).max(0) as usize;
                    let sg_vert_off = i32_le(vtx, sg + 4);
                    let sg_num_idx = i32_le(vtx, sg + 8).max(0) as usize;
                    let sg_idx_off = i32_le(vtx, sg + 12);
                    let sg_num_strips = i32_le(vtx, sg + 16).max(0) as usize;
                    let sg_strip_off = i32_le(vtx, sg + 20);

                    let Some(sg_verts_base) = checked_rel(
                        sg,
                        sg_vert_off,
                        vtx.len(),
                        sg_num_verts.saturating_mul(VTX_VERTEX_SIZE),
                    ) else {
                        continue;
                    };
                    let Some(sg_idx_base) = checked_rel(
                        sg,
                        sg_idx_off,
                        vtx.len(),
                        sg_num_idx.saturating_mul(2),
                    ) else {
                        continue;
                    };

                    if var_i == 0 {
                        let mut sg_vvd = Vec::with_capacity(sg_num_verts);
                        for lv in 0..sg_num_verts {
                            let orig_mesh_vid =
                                u16_le(vtx, sg_verts_base + lv * VTX_VERTEX_SIZE + 4) as usize;
                            let global_v = base_v + orig_mesh_vid;
                            sg_vvd.push(if global_v < vvd_verts.len() {
                                global_v as u32
                            } else {
                                u32::MAX
                            });
                        }
                        lod0_sg_vvd_indices.push(sg_vvd);
                    }

                    let resolve_v = |sg_i_pos: usize| -> Option<u32> {
                        if sg_i_pos >= sg_num_idx {
                            return None;
                        }
                        let local_v = u16_le(vtx, sg_idx_base + sg_i_pos * 2) as usize;
                        if local_v >= sg_num_verts {
                            return None;
                        }
                        let orig_mesh_vid =
                            u16_le(vtx, sg_verts_base + local_v * VTX_VERTEX_SIZE + 4) as usize;
                        let global_v = base_v + orig_mesh_vid;
                        if global_v < vvd_verts.len() {
                            Some(global_v as u32)
                        } else {
                            None
                        }
                    };

                    for st_i in 0..sg_num_strips {
                        let Some(st) = checked_rel(
                            sg,
                            sg_strip_off + (st_i * VTX_STRIP_SIZE) as i32,
                            vtx.len(),
                            VTX_STRIP_SIZE,
                        ) else {
                            break;
                        };
                        let st_num_idx = i32_le(vtx, st).max(0) as usize;
                        let st_idx_off = i32_le(vtx, st + 4).max(0) as usize;
                        let st_flags = vtx[st + 18];

                        if (st_flags & STRIP_IS_TRISTRIP) != 0 {
                            if st_num_idx < 3 {
                                continue;
                            }
                            for k in 0..(st_num_idx - 2) {
                                let (Some(a), Some(b), Some(c)) = (
                                    resolve_v(st_idx_off + k),
                                    resolve_v(st_idx_off + k + 1),
                                    resolve_v(st_idx_off + k + 2),
                                ) else {
                                    continue;
                                };
                                if a == b || b == c || a == c {
                                    continue;
                                }
                                if (k & 1) == 0 {
                                    indices.extend_from_slice(&[a, b, c]);
                                } else {
                                    indices.extend_from_slice(&[a, c, b]);
                                }
                            }
                        } else {
                            let mut k = 0;
                            while k + 2 < st_num_idx {
                                if let (Some(a), Some(b), Some(c)) = (
                                    resolve_v(st_idx_off + k),
                                    resolve_v(st_idx_off + k + 1),
                                    resolve_v(st_idx_off + k + 2),
                                ) {
                                    indices.extend_from_slice(&[a, b, c]);
                                }
                                k += 3;
                            }
                        }
                    }
                }

                if !indices.is_empty() {
                    if var_i == 0 {
                        submeshes.push(MdlSubmesh {
                            material_slot,
                            indices: indices.clone(),
                        });
                    }
                    var_submeshes.push(MdlSubmesh {
                        material_slot,
                        indices,
                    });
                }
            }
            bp_variants.push(var_submeshes);
        }

        bodyparts.push(MdlBodyPart {
            name: bp_name,
            base: bp_base,
            variants: bp_variants,
        });
    }

    let has_any_bp_mesh = bodyparts
        .iter()
        .any(|bp| bp.variants.iter().any(|v| !v.is_empty()));
    if submeshes.is_empty() && !has_any_bp_mesh {
        return None;
    }

    Some(ParsedMdl {
        checksum,
        flags,
        vertices: vvd_verts,
        submeshes,
        bodyparts,
        lod0_sg_vvd_indices,
        bones,
        attachments,
        hitboxes,
        texture_names,
        cd_textures,
        skin_table,
        num_skinref,
        num_skinfamilies,
    })
}

/// Parse the `mstudiobone_t` skeleton hierarchy from a raw `.mdl` buffer.
pub fn parse_mdl_bones(mdl: &[u8]) -> Vec<MdlBone> {
    if mdl.len() < 164 || &mdl[0..4] != b"IDST" {
        return Vec::new();
    }
    let num_bones = i32_le(mdl, 156).max(0) as usize;
    let bone_index = i32_le(mdl, 160).max(0) as usize;
    let mut bones = Vec::with_capacity(num_bones.min(256));
    for i in 0..num_bones.min(256) {
        let base = bone_index + i * MSTUDIO_BONE_SIZE;
        if base + MSTUDIO_BONE_SIZE > mdl.len() {
            break;
        }
        let name_off = i32_le(mdl, base);
        let name = read_cstr_rel(mdl, base, name_off).unwrap_or_default();
        let parent = i32_le(mdl, base + 4);
        let pos = [
            f32_le(mdl, base + 32),
            f32_le(mdl, base + 36),
            f32_le(mdl, base + 40),
        ];
        let quat = [
            f32_le(mdl, base + 44),
            f32_le(mdl, base + 48),
            f32_le(mdl, base + 52),
            f32_le(mdl, base + 56),
        ];
        let rot = [
            f32_le(mdl, base + 60),
            f32_le(mdl, base + 64),
            f32_le(mdl, base + 68),
        ];
        let pos_scale = [
            f32_le(mdl, base + 72),
            f32_le(mdl, base + 76),
            f32_le(mdl, base + 80),
        ];
        let rot_scale = [
            f32_le(mdl, base + 84),
            f32_le(mdl, base + 88),
            f32_le(mdl, base + 92),
        ];
        let mut pose_to_bone = [[0.0f32; 4]; 3];
        for r in 0..3 {
            for c in 0..4 {
                pose_to_bone[r][c] = f32_le(mdl, base + 96 + (r * 4 + c) * 4);
            }
        }
        bones.push(MdlBone {
            name: name.to_ascii_lowercase(),
            parent,
            pos,
            quat,
            rot,
            pos_scale,
            rot_scale,
            pose_to_bone,
        });
    }
    bones
}

/// Parse `mstudioattachment_t` entries (`numlocalattachments` @ 240, `localattachmentindex` @ 244)
/// from a raw StudioMDL `.mdl` buffer (e.g., `"muzzle"` on TF2 `c_model` / `w_model` weapons).
pub fn parse_mdl_attachments(mdl: &[u8]) -> Vec<MdlAttachment> {
    if mdl.len() < 248 || &mdl[0..4] != b"IDST" {
        return Vec::new();
    }
    let num_att = i32_le(mdl, 240).max(0) as usize;
    let att_index = i32_le(mdl, 244).max(0) as usize;
    let mut out = Vec::with_capacity(num_att.min(64));
    for i in 0..num_att.min(64) {
        let base = att_index + i * MSTUDIO_ATTACHMENT_SIZE;
        if base + MSTUDIO_ATTACHMENT_SIZE > mdl.len() {
            break;
        }
        let name_off = i32_le(mdl, base);
        let name = read_cstr_rel(mdl, base, name_off).unwrap_or_default();
        let local_bone = i32_le(mdl, base + 8).max(0) as usize;
        let local = [
            [
                f32_le(mdl, base + 12),
                f32_le(mdl, base + 16),
                f32_le(mdl, base + 20),
                f32_le(mdl, base + 24),
            ],
            [
                f32_le(mdl, base + 28),
                f32_le(mdl, base + 32),
                f32_le(mdl, base + 36),
                f32_le(mdl, base + 40),
            ],
            [
                f32_le(mdl, base + 44),
                f32_le(mdl, base + 48),
                f32_le(mdl, base + 52),
                f32_le(mdl, base + 56),
            ],
        ];
        out.push(MdlAttachment {
            name,
            bone_idx: local_bone,
            local,
        });
    }
    out
}

/// Parse hitbox set 0 (`mstudiohitboxset_t` @ `numhitboxsets` 172 / `hitboxsetindex` 176 ->
/// `mstudiobbox_t` 68B entries) from a raw StudioMDL `.mdl` buffer.
pub fn parse_mdl_hitboxes(mdl: &[u8]) -> Vec<MdlHitbox> {
    if mdl.len() < 180 || &mdl[0..4] != b"IDST" {
        return Vec::new();
    }
    let num_sets = i32_le(mdl, 172).max(0) as usize;
    let set_index = i32_le(mdl, 176).max(0) as usize;
    if num_sets == 0 || set_index + MSTUDIO_HITBOXSET_SIZE > mdl.len() {
        return Vec::new();
    }
    let num_hitboxes = i32_le(mdl, set_index + 4).max(0) as usize;
    let hb_rel = i32_le(mdl, set_index + 8);
    let Some(hb_start) = checked_rel(set_index, hb_rel, mdl.len(), 0) else {
        return Vec::new();
    };
    let mut out = Vec::with_capacity(num_hitboxes.min(64));
    for i in 0..num_hitboxes.min(64) {
        let base = hb_start + i * MSTUDIO_BBOX_SIZE;
        if base + MSTUDIO_BBOX_SIZE > mdl.len() {
            break;
        }
        let bone = i32_le(mdl, base);
        if bone < 0 {
            continue;
        }
        let group = i32_le(mdl, base + 4);
        let bbmin = [
            f32_le(mdl, base + 8),
            f32_le(mdl, base + 12),
            f32_le(mdl, base + 16),
        ];
        let bbmax = [
            f32_le(mdl, base + 20),
            f32_le(mdl, base + 24),
            f32_le(mdl, base + 28),
        ];
        out.push(MdlHitbox {
            bone_idx: bone as usize,
            group,
            bbmin,
            bbmax,
        });
    }
    out
}

fn parse_vvd_lod0(vvd: &[u8]) -> Option<Vec<MdlVertex>> {
    if vvd.len() < 64 || &vvd[0..4] != b"IDSV" {
        return None;
    }
    let lod0_verts = i32_le(vvd, 16).max(0) as usize;
    let num_fixups = i32_le(vvd, 48).max(0) as usize;
    let fixup_start = i32_le(vvd, 52).max(0) as usize;
    let vert_start = i32_le(vvd, 56).max(0) as usize;

    let read_vert = |src_idx: usize| -> Option<MdlVertex> {
        let o = vert_start.checked_add(src_idx.checked_mul(MSTUDIO_VERTEX_SIZE)?)?;
        if o + MSTUDIO_VERTEX_SIZE > vvd.len() {
            return None;
        }
        let num_bones = (vvd[o + 15] as usize).min(3);
        let (bone_ids, bone_weights) = if num_bones == 1 {
            ([vvd[o + 12], 0, 0, 0], [1.0f32, 0.0, 0.0, 0.0])
        } else if num_bones == 0 {
            ([0u8; 4], [1.0f32, 0.0, 0.0, 0.0])
        } else {
            let mut bone_ids = [0u8; 4];
            let mut bone_weights = [0.0f32; 4];
            let mut w_sum = 0.0f32;
            for k in 0..num_bones {
                let b = vvd[o + 12 + k];
                let w = f32_le(vvd, o + k * 4).clamp(0.0, 1.0);
                bone_ids[k] = b;
                bone_weights[k] = w;
                w_sum += w;
            }
            if w_sum > 1e-4 {
                let inv = 1.0 / w_sum;
                for k in 0..num_bones {
                    bone_weights[k] *= inv;
                }
            } else {
                bone_weights[0] = 1.0;
            }
            (bone_ids, bone_weights)
        };
        Some(MdlVertex {
            pos: [f32_le(vvd, o + 16), f32_le(vvd, o + 20), f32_le(vvd, o + 24)],
            normal: [f32_le(vvd, o + 28), f32_le(vvd, o + 32), f32_le(vvd, o + 36)],
            uv: [f32_le(vvd, o + 40), f32_le(vvd, o + 44)],
            bone_ids,
            bone_weights,
        })
    };

    if num_fixups == 0 {
        let mut out = Vec::with_capacity(lod0_verts);
        for i in 0..lod0_verts {
            out.push(read_vert(i)?);
        }
        return Some(out);
    }

    let mut out = Vec::with_capacity(lod0_verts);
    for i in 0..num_fixups {
        let foff = fixup_start + i * 12;
        if foff + 12 > vvd.len() {
            break;
        }
        let lod = i32_le(vvd, foff);
        let src_id = i32_le(vvd, foff + 4).max(0) as usize;
        let count = i32_le(vvd, foff + 8).max(0) as usize;
        if lod >= 0 {
            for k in 0..count {
                if let Some(v) = read_vert(src_id + k) {
                    out.push(v);
                }
            }
        }
    }
    Some(out)
}

#[inline]
fn checked_rel(base: usize, rel: i32, buf_len: usize, need: usize) -> Option<usize> {
    let off = base.checked_add_signed(rel as isize)?;
    if off.checked_add(need)? <= buf_len {
        Some(off)
    } else {
        None
    }
}

fn read_cstr_rel(buf: &[u8], base: usize, rel: i32) -> Option<String> {
    let off = base.checked_add_signed(rel as isize)?;
    if off >= buf.len() {
        return None;
    }
    let end = buf[off..].iter().position(|&b| b == 0).unwrap_or(buf.len() - off);
    Some(String::from_utf8_lossy(&buf[off..off + end]).into_owned())
}

#[inline]
fn i32_le(b: &[u8], o: usize) -> i32 {
    i32::from_le_bytes(b[o..o + 4].try_into().unwrap())
}
#[inline]
fn i16_le(b: &[u8], o: usize) -> i16 {
    i16::from_le_bytes(b[o..o + 2].try_into().unwrap())
}
#[inline]
fn u16_le(b: &[u8], o: usize) -> u16 {
    u16::from_le_bytes(b[o..o + 2].try_into().unwrap())
}
#[inline]
fn f32_le(b: &[u8], o: usize) -> f32 {
    f32::from_le_bytes(b[o..o + 4].try_into().unwrap())
}

impl MdlBone {
    pub(crate) fn write_binary<W: std::io::Write>(
        &self,
        w: &mut crate::cache::BinWriter<W>,
    ) -> std::io::Result<()> {
        w.write_str(&self.name)?;
        w.write_i32(self.parent)?;
        w.write_f32x3(self.pos)?;
        w.write_f32x4(self.quat)?;
        w.write_f32x3(self.rot)?;
        w.write_f32x3(self.pos_scale)?;
        w.write_f32x3(self.rot_scale)?;
        w.write_mat3x4(&self.pose_to_bone)
    }

    pub(crate) fn read_binary(r: &mut crate::cache::BinReader) -> Option<Self> {
        Some(Self {
            name: r.read_string()?,
            parent: r.read_i32()?,
            pos: r.read_f32x3()?,
            quat: r.read_f32x4()?,
            rot: r.read_f32x3()?,
            pos_scale: r.read_f32x3()?,
            rot_scale: r.read_f32x3()?,
            pose_to_bone: r.read_mat3x4()?,
        })
    }
}

impl MdlAttachment {
    pub(crate) fn write_binary<W: std::io::Write>(
        &self,
        w: &mut crate::cache::BinWriter<W>,
    ) -> std::io::Result<()> {
        w.write_str(&self.name)?;
        w.write_usize(self.bone_idx)?;
        w.write_mat3x4(&self.local)
    }

    pub(crate) fn read_binary(r: &mut crate::cache::BinReader) -> Option<Self> {
        Some(Self {
            name: r.read_string()?,
            bone_idx: r.read_usize()?,
            local: r.read_mat3x4()?,
        })
    }
}

impl MdlHitbox {
    pub(crate) fn write_binary<W: std::io::Write>(
        &self,
        w: &mut crate::cache::BinWriter<W>,
    ) -> std::io::Result<()> {
        w.write_usize(self.bone_idx)?;
        w.write_i32(self.group)?;
        w.write_f32x3(self.bbmin)?;
        w.write_f32x3(self.bbmax)
    }

    pub(crate) fn read_binary(r: &mut crate::cache::BinReader) -> Option<Self> {
        Some(Self {
            bone_idx: r.read_usize()?,
            group: r.read_i32()?,
            bbmin: r.read_f32x3()?,
            bbmax: r.read_f32x3()?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::{parse_mdl_attachments, parse_mdl_hitboxes};

    #[test]
    fn parse_mdl_hitboxes_decodes_bone_and_bounds() {
        let set_off = 256usize;
        let hb_off = set_off + 12;
        let mut buf = vec![0u8; hb_off + 68];
        buf[0..4].copy_from_slice(b"IDST");
        // numhitboxsets @ 172, hitboxsetindex @ 176
        buf[172..176].copy_from_slice(&1i32.to_le_bytes());
        buf[176..180].copy_from_slice(&(set_off as i32).to_le_bytes());
        // mstudiohitboxset_t @ set_off: sznameindex=0, numhitboxes=1, hitboxindex=12
        buf[set_off + 4..set_off + 8].copy_from_slice(&1i32.to_le_bytes());
        buf[set_off + 8..set_off + 12].copy_from_slice(&12i32.to_le_bytes());
        // mstudiobbox_t @ hb_off: bone=6, group=1, bbmin, bbmax
        buf[hb_off..hb_off + 4].copy_from_slice(&6i32.to_le_bytes());
        buf[hb_off + 4..hb_off + 8].copy_from_slice(&1i32.to_le_bytes());
        let bmin = [-6.2f32, -9.0, -7.6];
        let bmax = [6.2f32, 5.0, 5.4];
        for k in 0..3 {
            buf[hb_off + 8 + k * 4..hb_off + 12 + k * 4].copy_from_slice(&bmin[k].to_le_bytes());
            buf[hb_off + 20 + k * 4..hb_off + 24 + k * 4].copy_from_slice(&bmax[k].to_le_bytes());
        }

        let hbs = parse_mdl_hitboxes(&buf);
        assert_eq!(hbs.len(), 1);
        assert_eq!(hbs[0].bone_idx, 6);
        assert_eq!(hbs[0].group, 1);
        assert_eq!(hbs[0].bbmin, bmin);
        assert_eq!(hbs[0].bbmax, bmax);
    }

    #[test]
    fn parse_mdl_attachments_decodes_name_bone_and_3x4_local() {
        let att_off = 256usize;
        let name_off = att_off + 92;
        let mut buf = vec![0u8; name_off + 16];
        buf[0..4].copy_from_slice(b"IDST");
        // numlocalattachments @ 240, localattachmentindex @ 244
        buf[240..244].copy_from_slice(&1i32.to_le_bytes());
        buf[244..248].copy_from_slice(&(att_off as i32).to_le_bytes());
        // mstudioattachment_t @ att_off (92 bytes):
        // sznameindex = 92, flags = 0, localbone = 3, local = 3x4 matrix
        buf[att_off..att_off + 4].copy_from_slice(&92i32.to_le_bytes());
        buf[att_off + 8..att_off + 12].copy_from_slice(&3i32.to_le_bytes());
        let mat: [[f32; 4]; 3] = [
            [1.0, 0.0, 0.0, 24.5],
            [0.0, 1.0, 0.0, -1.25],
            [0.0, 0.0, 1.0, 4.75],
        ];
        for r in 0..3 {
            for c in 0..4 {
                let o = att_off + 12 + (r * 4 + c) * 4;
                buf[o..o + 4].copy_from_slice(&mat[r][c].to_le_bytes());
            }
        }
        buf[name_off..name_off + 7].copy_from_slice(b"muzzle\0");

        let atts = parse_mdl_attachments(&buf);
        assert_eq!(atts.len(), 1);
        assert_eq!(atts[0].name, "muzzle");
        assert_eq!(atts[0].bone_idx, 3);
        assert_eq!(atts[0].local, mat);
    }

    #[test]
    fn bake_bone_skin_rotates_positions_and_renormalizes_normals() {
        // +90 deg yaw rotation matrix (matches `resupply_locker.mdl` root skin0)
        let skin = [[[0.0, -1.0, 0.0, 5.0], [1.0, 0.0, 0.0, -2.0], [0.0, 0.0, 1.0, 1.0]]];
        let mut mdl = super::ParsedMdl {
            checksum: 0,
            flags: 0,
            vertices: vec![super::MdlVertex {
                pos: [10.0, 20.0, 30.0],
                normal: [0.0, -1.0, 0.0],
                uv: [0.0, 0.0],
                bone_ids: [0, 0, 0, 0],
                bone_weights: [1.0, 0.0, 0.0, 0.0],
            }],
            submeshes: Vec::new(),
            bodyparts: Vec::new(),
            lod0_sg_vvd_indices: Vec::new(),
            bones: Vec::new(),
            attachments: Vec::new(),
            hitboxes: Vec::new(),
            texture_names: Vec::new(),
            cd_textures: Vec::new(),
            skin_table: Vec::new(),
            num_skinref: 0,
            num_skinfamilies: 0,
        };
        mdl.bake_bone_skin(&skin);
        let v = mdl.vertices[0];
        assert!((v.pos[0] - (-15.0)).abs() < 1e-4);
        assert!((v.pos[1] - 8.0).abs() < 1e-4);
        assert!((v.pos[2] - 31.0).abs() < 1e-4);
        assert!((v.normal[0] - 1.0).abs() < 1e-4);
        assert!(v.normal[1].abs() < 1e-4);
        assert!(v.normal[2].abs() < 1e-4);
    }

    #[test]
    fn join_and_normalize_collapses_invulnfx_relative_paths() {
        assert_eq!(
            super::join_and_normalize_mat_path("models/player/medic", "../../effects/invulnfx_red"),
            "models/effects/invulnfx_red"
        );
        assert_eq!(
            super::join_and_normalize_mat_path("models/player/spy", "../../effects/invulnfx_blue"),
            "models/effects/invulnfx_blue"
        );
        assert_eq!(
            super::join_and_normalize_mat_path("models/player/scout", "scout_red_invun"),
            "models/player/scout/scout_red_invun"
        );
    }
}
