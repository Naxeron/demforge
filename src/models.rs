//! GPU-ready pack of real Team Fortress 2 mercenary class models (all 9 classes × RED/BLU)
//! and projectile models loaded directly from TF2's VPKs via `src/mdl.rs`.

use crate::mdl::load_mdl;
use crate::vpk::AssetStore;
use crate::vtf::{decode_vtf, DecodedVtf, GpuTexFormat};
use std::collections::HashMap;
use std::path::Path;

pub const MAX_CHAR_TEXTURES: usize = 256;

/// Compact 40-byte vertex for dynamic TF2 character & projectile models.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ModelVertex {
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
    pub tex_id: u32,
    pub flags: u32, // bit 0 = alphatest
}

#[derive(Debug, Clone, Copy, Default)]
pub struct MeshSlice {
    pub first_index: u32,
    pub index_count: u32,
}

/// Complete packed geometry & textures for all 9 TF2 classes (RED & BLU) + rocket.
pub struct ClassModelPack {
    pub vertices: Vec<ModelVertex>,
    pub indices: Vec<u32>,
    pub textures: Vec<DecodedVtf>,
    /// Indexed by `[class_id (1..=9)][team_slot (0 = RED, 1 = BLU)]`.
    pub class_meshes: [[MeshSlice; 2]; 10],
    pub rocket_mesh: MeshSlice,
}

impl ClassModelPack {
    pub fn empty() -> Self {
        Self {
            vertices: Vec::new(),
            indices: Vec::new(),
            textures: vec![DecodedVtf {
                width: 4,
                height: 4,
                format: GpuTexFormat::Rgba8Srgb,
                data: vec![255u8; 4 * 4 * 4],
            }],
            class_meshes: [[MeshSlice::default(); 2]; 10],
            rocket_mesh: MeshSlice::default(),
        }
    }

    pub fn has_models(&self) -> bool {
        !self.indices.is_empty()
    }

    /// Load all 9 TF2 classes (RED skin 0 & BLU skin 1) + rocket model from `tf_dir`.
    pub fn load_from_tf_dir(tf_dir: &Path) -> Self {
        let assets = AssetStore::open_tf2(tf_dir, None);
        if assets.vpks.is_empty() {
            return Self::empty();
        }

        let mut pack = Self::empty();
        let mut vtf_cache: HashMap<String, u32> = HashMap::with_capacity(128);

        // TF2 `TFClass_*` enum order (1..=9):
        const CLASS_MODELS: [(usize, &str); 9] = [
            (1, "models/player/scout.mdl"),
            (2, "models/player/sniper.mdl"),
            (3, "models/player/soldier.mdl"),
            (4, "models/player/demo.mdl"),
            (5, "models/player/medic.mdl"),
            (6, "models/player/heavy.mdl"),
            (7, "models/player/pyro.mdl"),
            (8, "models/player/spy.mdl"),
            (9, "models/player/engineer.mdl"),
        ];

        for (cls_id, path) in CLASS_MODELS {
            let Some(mut parsed) = load_mdl(&assets, path) else {
                continue;
            };
            // All 9 TF2 player models are compiled in Maya Y-up (`+Y up, +Z front`).
            // Convert once to Source Z-up (`+X forward, +Y left, +Z up`)!
            parsed.convert_maya_yup_to_source_zup();

            for (team_slot, skin) in [(0usize, 0i32), (1usize, 1i32)] {
                let first_index = pack.indices.len() as u32;
                append_mdl_skin(
                    &assets,
                    &parsed,
                    skin,
                    &mut pack.vertices,
                    &mut pack.indices,
                    &mut pack.textures,
                    &mut vtf_cache,
                );
                let index_count = (pack.indices.len() as u32) - first_index;
                pack.class_meshes[cls_id][team_slot] = MeshSlice {
                    first_index,
                    index_count,
                };
            }
        }

        // Rocket projectile model (already Z/Y oriented; remap Y-forward to +X forward)
        if let Some(mut rocket) = load_mdl(&assets, "models/weapons/w_models/w_rocket.mdl") {
            for v in &mut rocket.vertices {
                v.pos = [v.pos[1], -v.pos[0], v.pos[2]];
                v.normal = [v.normal[1], -v.normal[0], v.normal[2]];
            }
            let first_index = pack.indices.len() as u32;
            append_mdl_skin(
                &assets,
                &rocket,
                0,
                &mut pack.vertices,
                &mut pack.indices,
                &mut pack.textures,
                &mut vtf_cache,
            );
            pack.rocket_mesh = MeshSlice {
                first_index,
                index_count: (pack.indices.len() as u32) - first_index,
            };
        }

        pack
    }
}

fn append_mdl_skin(
    assets: &AssetStore,
    parsed: &crate::mdl::ParsedMdl,
    skin: i32,
    vertices: &mut Vec<ModelVertex>,
    indices: &mut Vec<u32>,
    textures: &mut Vec<DecodedVtf>,
    vtf_cache: &mut HashMap<String, u32>,
) {
    for sub in &parsed.submeshes {
        let (tex_id, alphatest) = if let Some(mat_path) =
            parsed.resolve_material(assets, skin, sub.material_slot)
        {
            let vmt = assets.resolve_vmt(&mat_path);
            let slot = vmt
                .basetexture
                .as_deref()
                .and_then(|vtf_path| {
                    if let Some(&id) = vtf_cache.get(vtf_path) {
                        return Some(id);
                    }
                    if textures.len() >= MAX_CHAR_TEXTURES - 1 {
                        return None;
                    }
                    let bytes = assets.read_file(vtf_path)?;
                    let dec = decode_vtf(&bytes)?;
                    let id = textures.len() as u32;
                    textures.push(dec);
                    vtf_cache.insert(vtf_path.to_string(), id);
                    Some(id)
                })
                .unwrap_or(0);
            (slot, vmt.alphatest || vmt.translucent)
        } else {
            (0, false)
        };

        let flags = if alphatest { 1u32 } else { 0u32 };
        let base_v = vertices.len() as u32;
        let mut remap: HashMap<u32, u32> = HashMap::with_capacity(sub.indices.len() / 2);

        for &src_idx in &sub.indices {
            let local = *remap.entry(src_idx).or_insert_with(|| {
                let mv = parsed.vertices[src_idx as usize];
                let id = (vertices.len() as u32) - base_v;
                vertices.push(ModelVertex {
                    pos: mv.pos,
                    normal: mv.normal,
                    uv: mv.uv,
                    tex_id,
                    flags,
                });
                id
            });
            indices.push(base_v + local);
        }
    }
}
