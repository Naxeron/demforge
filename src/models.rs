//! GPU-ready pack of real Team Fortress 2 animated mercenary class models (all 9 classes x RED/BLU),
//! multi-bone cosmetics/hats (`CTFWearable`), first-person POV viewmodels (`c_arms`),
//! bone-merged active weapons, projectiles, Engineer buildings, payload carts, and live demo dynamic props
//! loaded directly from TF2's VPKs & BSP pakfiles via `src/mdl.rs` + `src/anim.rs`.

use crate::anim::{ClassAnimSet, ViewModelAnimSet, IDENTITY_3X4};
use crate::mdl::{load_mdl, MdlBone, MdlSubmesh, ParsedMdl};
use crate::timeline::DemoTimeline;
use crate::vpk::AssetStore;
use crate::vtf::{decode_vtf, decode_vtf_linear, DecodedVtf};
use std::collections::{HashMap, HashSet};
use std::path::Path;

pub const MAX_CHAR_TEXTURES: usize = 2048;

pub const MODEL_FLAG_ALPHATEST: u32 = 1 << 0;
pub const MODEL_FLAG_SELFILLUM: u32 = 1 << 1;
pub const MODEL_FLAG_NOCULL: u32 = 1 << 2;
pub const MODEL_FLAG_PHONG: u32 = 1 << 3;
pub const MODEL_FLAG_BASEMAP_ALPHA_PHONG: u32 = 1 << 4;
pub const MODEL_FLAG_RIMLIGHT: u32 = 1 << 5;
pub const MODEL_FLAG_ENVMAP: u32 = 1 << 6;
pub const MODEL_FLAG_BLEND_TINT_ALPHA: u32 = 1 << 7;

pub const MAT_EXTRA_HALFLAMBERT: u32 = 1 << 0;
pub const MAT_EXTRA_RIMMASK: u32 = 1 << 1;
pub const MAT_EXTRA_NORMAL_ALPHA_ENVMASK: u32 = 1 << 2;
pub const MAT_EXTRA_BASE_ALPHA_ENVMASK: u32 = 1 << 3;

/// Per-material DX9 TF2 `VertexLitGeneric` shading parameters uploaded to Set 1 binding 2 SSBO.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GpuModelMaterial {
    /// `x = phong_exp, y = phong_boost, z = phong_exp_factor, w = phong_albedo_tint (0/1)`
    pub phong_params: [f32; 4],
    /// `xyz = phong_fresnel_ranges, w = rimlight_exponent`
    pub fresnel_rim: [f32; 4],
    /// `xyz = envmap_tint, w = rimlight_boost`
    pub env_rim_tint: [f32; 4],
    /// `x = lightwarp_slot (0=none), y = phong_exp_tex_slot (0=none), z = MAT_EXTRA_*, w = selfillum_tint_rgb8`
    pub tex_slots: [u32; 4],
}

impl Default for GpuModelMaterial {
    fn default() -> Self {
        Self {
            phong_params: [12.0, 0.35, 150.0, 0.0],
            fresnel_rim: [0.05, 0.5, 1.0, 4.0],
            env_rim_tint: [0.35, 0.35, 0.35, 1.0],
            tex_slots: [0, 0, MAT_EXTRA_HALFLAMBERT, 0x00ff_ffff],
        }
    }
}

/// Compact 48-byte vertex for GPU-skinned TF2 characters, hats, viewmodels, weapons, buildings, & props.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ModelVertex {
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
    pub tex_id: u32,           // low 16 bits = albedo slot, high 16 bits = linear $bumpmap slot (0 = none)
    pub flags: u32,            // low 16 bits = MODEL_FLAG_*, high 16 bits = index into `u_materials[]`
    pub bone_ids: [u8; 4],     // up to 3 StudioMDL bone indices
    pub bone_weights: [u8; 4], // UNORM [0..255] skinning weights
}

#[derive(Debug, Clone, Copy, Default)]
pub struct MeshSlice {
    pub first_index: u32,
    pub index_count: u32,
}

impl MeshSlice {
    #[inline]
    pub fn is_empty(self) -> bool {
        self.index_count == 0
    }
}

/// Per-bodypart GPU mesh slices for live `m_nBody` bodygroup selection on TF2 player models
/// (hiding default helmets/headphones/head under cosmetics, Gunslinger robot arm, Spy mask, etc.).
#[derive(Debug, Clone)]
pub struct BodyPartSlices {
    pub base: u32,
    /// Indexed by `variant = (body / base) % variants.len()`, then `[0 = RED, 1 = BLU]`.
    pub variants: Vec<[MeshSlice; 2]>,
}

/// Bone-merged TF2 weapon mesh (`c_model` / `w_model`) with full bone hierarchy & root inverse bind.
#[derive(Debug, Clone)]
pub struct WeaponMesh {
    pub skins: [MeshSlice; 2], // 0 = RED/default, 1 = BLU
    pub bones: Vec<MdlBone>,
    pub root_pose_to_bone: [[f32; 4]; 3],
    pub use_left_hand: bool,
    pub path_lower: String,
}

/// Bone-merged TF2 player cosmetic / hat / coat / backpack / shield (`CTFWearable`).
#[derive(Debug, Clone)]
pub struct WearableMesh {
    pub skins: [MeshSlice; 2], // 0 = RED/default, 1 = BLU
    pub bones: Vec<MdlBone>,
    pub default_tint: [f32; 3],
}

/// First-person POV viewmodel arms (`models/weapons/c_models/c_<class>_arms.mdl`) + sequence decoder.
#[derive(Debug, Clone)]
pub struct ViewModelArmPack {
    pub skins: [MeshSlice; 2], // 0 = RED, 1 = BLU
    pub anim: ViewModelAnimSet,
}

/// Dynamic demo entity or projectile mesh loaded from `modelprecache`.
#[derive(Debug, Clone, Copy)]
pub struct DynamicModelEntry {
    pub slice: MeshSlice,
    pub is_y_aligned_proj: bool,
}

/// Complete packed geometry, textures, skeletal animation sets, cosmetics, viewmodels, weapons, and live demo models.
pub struct ClassModelPack {
    pub vertices: Vec<ModelVertex>,
    pub indices: Vec<u32>,
    pub textures: Vec<DecodedVtf>,
    /// Per-material TF2 `VertexLitGeneric` shading parameters (`$lightwarptexture`, `$phongexponenttexture`, etc.).
    pub materials: Vec<GpuModelMaterial>,
    /// Indexed by `[class_id (1..=9)][team_slot (0 = RED, 1 = BLU)]` (default body=0 fallback).
    pub class_meshes: [[MeshSlice; 2]; 10],
    /// Live `m_nBody` bodypart slices per class (`1..=9`).
    pub class_bodyparts: [Vec<BodyPartSlices>; 10],
    /// Skeletal animation sets per class (`1..=9`). When `Some`, class mesh uses GPU skinning!
    pub class_anims: [Option<ClassAnimSet>; 10],
    /// First-person POV viewmodel arms per class (`1..=9`).
    pub viewmodel_arms_by_class: [Option<ViewModelArmPack>; 10],
    /// First-person POV viewmodel arms indexed directly by demo `modelprecache` index.
    pub precache_vm_arms: HashMap<u16, ViewModelArmPack>,
    /// Fallback stock primary weapons per class (`1..=9`).
    pub class_default_weapons: [Option<WeaponMesh>; 10],
    /// Live active weapons indexed by demo `modelprecache` index.
    pub precache_weapons: HashMap<u16, WeaponMesh>,
    /// Live player cosmetics / hats / shields indexed by demo `modelprecache` index.
    pub precache_wearables: HashMap<u16, WearableMesh>,
    /// Live dynamic props & projectiles indexed by `(model_index, skin)`.
    pub precache_props: HashMap<(u16, i32), DynamicModelEntry>,
    /// Fallback rocket mesh when `model_index == 0`.
    pub rocket_mesh: MeshSlice,
    pub loaded_dynamic_models: usize,
    pub loaded_wearables: usize,
}

impl ClassModelPack {
    pub fn empty() -> Self {
        Self {
            vertices: Vec::new(),
            indices: Vec::new(),
            textures: vec![DecodedVtf::solid_rgba8(
                4,
                4,
                vec![255u8; 4 * 4 * 4],
                true,
            )],
            materials: vec![GpuModelMaterial::default()],
            class_meshes: [[MeshSlice::default(); 2]; 10],
            class_bodyparts: std::array::from_fn(|_| Vec::new()),
            class_anims: std::array::from_fn(|_| None),
            viewmodel_arms_by_class: std::array::from_fn(|_| None),
            precache_vm_arms: HashMap::new(),
            class_default_weapons: std::array::from_fn(|_| None),
            precache_weapons: HashMap::new(),
            precache_wearables: HashMap::new(),
            precache_props: HashMap::new(),
            rocket_mesh: MeshSlice::default(),
            loaded_dynamic_models: 0,
            loaded_wearables: 0,
        }
    }

    pub fn has_models(&self) -> bool {
        !self.indices.is_empty()
    }

    /// Load the 9 animated TF2 classes + stock weapons + rocket (for initial startup).
    pub fn load_from_tf_dir(tf_dir: &Path) -> Self {
        Self::load_for_demo(tf_dir, None, None)
    }

    /// Load the 9 animated TF2 classes + stock weapons + ALL live weapons, projectiles, buildings,
    /// payload carts, and dynamic props referenced by `timeline` (also mounting `bsp_path`'s pakfile!).
    pub fn load_for_demo(
        tf_dir: &Path,
        bsp_path: Option<&Path>,
        timeline: Option<&DemoTimeline>,
    ) -> Self {
        let pak_bytes = bsp_path.and_then(extract_bsp_pakfile);
        let assets = AssetStore::open_tf2(tf_dir, pak_bytes);
        if assets.vpks.is_empty() && assets.pak.is_none() {
            return Self::empty();
        }

        let mut pack = Self::empty();
        let mut vtf_cache: HashMap<String, u32> = HashMap::with_capacity(256);
        let mut mat_cache: HashMap<String, (u32, u32)> = HashMap::with_capacity(256);

        // TF2 `TFClass_*` enum order (1..=9):
        const CLASS_INFO: [(usize, &str, &str); 9] = [
            (1, "scout", "models/weapons/c_models/c_scattergun.mdl"),
            (2, "sniper", "models/weapons/c_models/c_sniperrifle/c_sniperrifle.mdl"),
            (3, "soldier", "models/weapons/c_models/c_rocketlauncher/c_rocketlauncher.mdl"),
            (4, "demo", "models/weapons/c_models/c_grenadelauncher/c_grenadelauncher.mdl"),
            (5, "medic", "models/weapons/c_models/c_medigun/c_medigun.mdl"),
            (6, "heavy", "models/weapons/c_models/c_minigun/c_minigun.mdl"),
            (7, "pyro", "models/weapons/c_models/c_flamethrower/c_flamethrower.mdl"),
            (8, "spy", "models/weapons/c_models/c_revolver/c_revolver.mdl"),
            (9, "engineer", "models/weapons/c_models/c_shotgun/c_shotgun.mdl"),
        ];

        for (cls_id, slug, default_weap_path) in CLASS_INFO {
            let mdl_path = format!("models/player/{slug}.mdl");
            let Some(mut parsed) = load_mdl(&assets, &mdl_path) else {
                continue;
            };

            // Load real skeletal animations from `models/player/<slug>_animations.mdl`.
            // IMPORTANT: When GPU-skinned, `.vvd` vertices stay in native Maya Y-up bind space
            // because `M_skin = G_anim_zup[b] * poseToBone[b]` transforms them straight to Z-up!
            let anim_set = ClassAnimSet::load(&assets, slug, parsed.bones.clone());
            if anim_set.is_none() {
                parsed.convert_maya_yup_to_source_zup();
            }
            pack.class_anims[cls_id] = anim_set;

            for (team_slot, skin) in [(0usize, 0i32), (1usize, 1i32)] {
                let slice = append_mdl_skin(
                    &assets,
                    &parsed,
                    skin,
                    &mut pack.vertices,
                    &mut pack.indices,
                    &mut pack.textures,
                    &mut pack.materials,
                    &mut vtf_cache,
                    &mut mat_cache,
                );
                pack.class_meshes[cls_id][team_slot] = slice;
            }
            // Bake per-bodypart variants so live `m_nBody` toggles hats, Pyro head, Gunslinger arm, etc.!
            let mut bp_slices: Vec<BodyPartSlices> = Vec::with_capacity(parsed.bodyparts.len());
            for bp in &parsed.bodyparts {
                let mut variants = Vec::with_capacity(bp.variants.len());
                for var_subs in &bp.variants {
                    if var_subs.is_empty() {
                        variants.push([MeshSlice::default(); 2]);
                    } else {
                        let s0 = append_submeshes_skin(
                            &assets,
                            &parsed,
                            var_subs,
                            0,
                            &mut pack.vertices,
                            &mut pack.indices,
                            &mut pack.textures,
                            &mut pack.materials,
                            &mut vtf_cache,
                            &mut mat_cache,
                        );
                        let s1 = append_submeshes_skin(
                            &assets,
                            &parsed,
                            var_subs,
                            1,
                            &mut pack.vertices,
                            &mut pack.indices,
                            &mut pack.textures,
                            &mut pack.materials,
                            &mut vtf_cache,
                            &mut mat_cache,
                        );
                        variants.push([s0, s1]);
                    }
                }
                bp_slices.push(BodyPartSlices {
                    base: bp.base,
                    variants,
                });
            }
            pack.class_bodyparts[cls_id] = bp_slices;

            // Load default stock primary weapon for this class
            if let Some(wm) = load_weapon_mesh(
                &assets,
                default_weap_path,
                &mut pack.vertices,
                &mut pack.indices,
                &mut pack.textures,
                &mut pack.materials,
                &mut vtf_cache,
                &mut mat_cache,
            ) {
                pack.class_default_weapons[cls_id] = Some(wm);
            }
        }

        // Fallback rocket projectile model
        if let Some(mut rocket) = load_mdl(&assets, "models/weapons/w_models/w_rocket.mdl") {
            rotate_y_forward_to_x(&mut rocket);
            pack.rocket_mesh = append_mdl_skin(
                &assets,
                &rocket,
                0,
                &mut pack.vertices,
                &mut pack.indices,
                &mut pack.textures,
                &mut pack.materials,
                &mut vtf_cache,
                &mut mat_cache,
            );
        }

        // Load all live weapons, cosmetics/hats, POV viewmodel arms, projectiles, buildings,
        // payload carts, and dynamic props used in this demo!
        if let Some(tl) = timeline {
            let mut used_weapons: HashSet<u16> = HashSet::new();
            let mut used_wearables: HashSet<u16> = HashSet::new();
            let mut used_projs: HashSet<(u16, i32)> = HashSet::new();
            let mut used_props: HashSet<(u16, i32)> = HashSet::new();
            let mut vm_seqs_by_arm_mi: HashMap<u16, Vec<u16>> = HashMap::new();
            let mut pov_classes: HashSet<usize> = HashSet::new();

            for p in &tl.players_flat {
                if p.weapon_model_index != 0 {
                    used_weapons.insert(p.weapon_model_index);
                }
                if p.is_pov() && p.class_id >= 1 && p.class_id <= 9 {
                    pov_classes.insert(p.class_id as usize);
                }
            }
            for tk in &tl.ticks {
                if tk.vm.visible {
                    if tk.vm.weapon_model_index != 0 {
                        used_weapons.insert(tk.vm.weapon_model_index);
                    }
                    if tk.vm.arms_model_index != 0 {
                        let list = vm_seqs_by_arm_mi.entry(tk.vm.arms_model_index).or_default();
                        if !list.contains(&tk.vm.sequence) {
                            list.push(tk.vm.sequence);
                        }
                    }
                }
            }
            for wr in &tl.wearables_flat {
                if wr.model_index != 0 {
                    used_wearables.insert(wr.model_index);
                }
            }
            for pr in &tl.projectiles_flat {
                if pr.model_index != 0 {
                    let skin = if pr.team == 3 { 1 } else { 0 };
                    used_projs.insert((pr.model_index, skin));
                    used_projs.insert((pr.model_index, 0));
                }
            }
            for dp in &tl.props_flat {
                if dp.model_index != 0 {
                    used_props.insert((dp.model_index, dp.skin as i32));
                }
            }

            // 0. First-person POV viewmodel arms (`c_<class>_arms.mdl` + `c_<class>_animations.mdl`)
            for (&arm_mi, seqs) in &vm_seqs_by_arm_mi {
                let Some(path) = tl.model_precache.get(arm_mi as usize) else {
                    continue;
                };
                let lower = path.to_ascii_lowercase();
                if !lower.ends_with(".mdl") || lower.starts_with('*') {
                    continue;
                }
                if let Some(vp) = load_viewmodel_arm_pack(
                    &assets,
                    &lower,
                    seqs,
                    &mut pack.vertices,
                    &mut pack.indices,
                    &mut pack.textures,
                    &mut pack.materials,
                    &mut vtf_cache,
                    &mut mat_cache,
                ) {
                    // Also register under its matching TF2 class slot if it's a standard c_<class>_arms
                    for (cls_id, slug, _) in CLASS_INFO {
                        if lower.contains(&format!("c_{slug}_arms")) {
                            pack.viewmodel_arms_by_class[cls_id] = Some(vp.clone());
                        }
                    }
                    pack.precache_vm_arms.insert(arm_mi, vp);
                }
            }
            // Fallback class arms for any POV class whose `CTFViewModel` wasn't caught directly
            for cls_id in pov_classes {
                if pack.viewmodel_arms_by_class[cls_id].is_none() {
                    if let Some(&(_, slug, _)) = CLASS_INFO.iter().find(|c| c.0 == cls_id) {
                        let arm_path = format!("models/weapons/c_models/c_{slug}_arms.mdl");
                        if let Some(vp) = load_viewmodel_arm_pack(
                            &assets,
                            &arm_path,
                            &[],
                            &mut pack.vertices,
                            &mut pack.indices,
                            &mut pack.textures,
                            &mut pack.materials,
                            &mut vtf_cache,
                            &mut mat_cache,
                        ) {
                            pack.viewmodel_arms_by_class[cls_id] = Some(vp);
                        }
                    }
                }
            }

            // 1. Live active weapons (bone-merged onto third-person hands AND first-person `c_arms`!)
            for weap_mi in used_weapons {
                let Some(path) = tl.model_precache.get(weap_mi as usize) else {
                    continue;
                };
                if !path.ends_with(".mdl") || path.starts_with('*') {
                    continue;
                }
                if let Some(wm) = load_weapon_mesh(
                    &assets,
                    path,
                    &mut pack.vertices,
                    &mut pack.indices,
                    &mut pack.textures,
                    &mut pack.materials,
                    &mut vtf_cache,
                    &mut mat_cache,
                ) {
                    pack.precache_weapons.insert(weap_mi, wm);
                    pack.loaded_dynamic_models += 1;
                }
            }

            // 1b. Live player cosmetics, hats, coats, backpacks, & shields (`CTFWearable`)
            for wr_mi in used_wearables {
                let Some(path) = tl.model_precache.get(wr_mi as usize) else {
                    continue;
                };
                let lower = path.to_ascii_lowercase();
                if !lower.ends_with(".mdl")
                    || lower.starts_with('*')
                    || lower.contains("v_models/")
                    || lower.contains("/gibs/")
                {
                    continue;
                }
                if let Some(wm) = load_wearable_mesh(
                    &assets,
                    path,
                    &mut pack.vertices,
                    &mut pack.indices,
                    &mut pack.textures,
                    &mut pack.materials,
                    &mut vtf_cache,
                    &mut mat_cache,
                ) {
                    pack.precache_wearables.insert(wr_mi, wm);
                    pack.loaded_wearables += 1;
                }
            }

            // Cache parsed MDLs by model_index so multi-skin props parse only once
            let mut parsed_cache: HashMap<u16, Option<(ParsedMdl, bool)>> = HashMap::new();

            // 2. Live projectiles (rockets, pipes, stickies, arrows, flares, syringes)
            for (mi, skin) in used_projs {
                let Some(path) = tl.model_precache.get(mi as usize) else {
                    continue;
                };
                if !path.ends_with(".mdl") || path.starts_with('*') {
                    continue;
                }
                let entry = parsed_cache.entry(mi).or_insert_with(|| {
                    let mut p = load_mdl(&assets, path)?;
                    let y_aligned = is_longer_along_y(&p);
                    if y_aligned {
                        rotate_y_forward_to_x(&mut p);
                    }
                    Some((p, y_aligned))
                });
                if let Some((parsed, y_aligned)) = entry {
                    let slice = append_mdl_skin(
                        &assets,
                        parsed,
                        skin,
                        &mut pack.vertices,
                        &mut pack.indices,
                        &mut pack.textures,
                        &mut pack.materials,
                        &mut vtf_cache,
                        &mut mat_cache,
                    );
                    if !slice.is_empty() {
                        pack.precache_props.insert(
                            (mi, skin),
                            DynamicModelEntry {
                                slice,
                                is_y_aligned_proj: *y_aligned,
                            },
                        );
                        pack.loaded_dynamic_models += 1;
                    }
                }
            }

            // 3. Live dynamic props (payload bomb cart, Engineer sentries/dispensers/teleporters,
            //    health & ammo packs, resupply lockers, control point holograms, etc.)
            for (mi, skin) in used_props {
                if pack.precache_props.contains_key(&(mi, skin)) {
                    continue;
                }
                let Some(path) = tl.model_precache.get(mi as usize) else {
                    continue;
                };
                if !path.ends_with(".mdl") || path.starts_with('*') {
                    continue;
                }
                let lower = path.to_ascii_lowercase();
                // Skip player/gib/viewmodel meshes if referenced on misc entities
                if lower.contains("models/player/") || lower.contains("v_models/") {
                    continue;
                }
                let entry = parsed_cache.entry(mi).or_insert_with(|| {
                    let mut p = load_mdl(&assets, path)?;
                    // TF2 Engineer buildings (`sentry1..3`, `dispenser`, `teleporter`) are Maya Y-up!
                    if lower.contains("/buildables/") {
                        p.convert_maya_yup_to_source_zup();
                    }
                    Some((p, false))
                });
                if let Some((parsed, _)) = entry {
                    let slice = append_mdl_skin(
                        &assets,
                        parsed,
                        skin,
                        &mut pack.vertices,
                        &mut pack.indices,
                        &mut pack.textures,
                        &mut pack.materials,
                        &mut vtf_cache,
                        &mut mat_cache,
                    );
                    if !slice.is_empty() {
                        pack.precache_props.insert(
                            (mi, skin),
                            DynamicModelEntry {
                                slice,
                                is_y_aligned_proj: false,
                            },
                        );
                        pack.loaded_dynamic_models += 1;
                    }
                }
            }
        }

        pack
    }
}

#[allow(clippy::too_many_arguments)]
fn load_weapon_mesh(
    assets: &AssetStore,
    path: &str,
    vertices: &mut Vec<ModelVertex>,
    indices: &mut Vec<u32>,
    textures: &mut Vec<DecodedVtf>,
    materials: &mut Vec<GpuModelMaterial>,
    vtf_cache: &mut HashMap<String, u32>,
    mat_cache: &mut HashMap<String, (u32, u32)>,
) -> Option<WeaponMesh> {
    let parsed = load_mdl(assets, path)?;
    // Find the weapon's root attachment bone (`weapon_bone` or `weapon_bone_L` or bone 0)
    let (root_pose_to_bone, use_left_hand) = if let Some(b) = parsed
        .bones
        .iter()
        .find(|b| b.name.eq_ignore_ascii_case("weapon_bone"))
    {
        (b.pose_to_bone, false)
    } else if let Some(b) = parsed
        .bones
        .iter()
        .find(|b| b.name.eq_ignore_ascii_case("weapon_bone_l"))
    {
        (b.pose_to_bone, true)
    } else if let Some(b) = parsed.bones.first() {
        (b.pose_to_bone, b.name.to_ascii_lowercase().contains("_l"))
    } else {
        (IDENTITY_3X4, false)
    };

    let s0 = append_mdl_skin(
        assets, &parsed, 0, vertices, indices, textures, materials, vtf_cache, mat_cache,
    );
    if s0.is_empty() {
        return None;
    }
    let s1 = if parsed.num_skinfamilies > 1 {
        let s = append_mdl_skin(
            assets, &parsed, 1, vertices, indices, textures, materials, vtf_cache, mat_cache,
        );
        if s.is_empty() { s0 } else { s }
    } else {
        s0
    };

    Some(WeaponMesh {
        skins: [s0, s1],
        bones: parsed.bones,
        root_pose_to_bone,
        use_left_hand,
        path_lower: path.replace('\\', "/").to_ascii_lowercase(),
    })
}

#[allow(clippy::too_many_arguments)]
fn load_wearable_mesh(
    assets: &AssetStore,
    path: &str,
    vertices: &mut Vec<ModelVertex>,
    indices: &mut Vec<u32>,
    textures: &mut Vec<DecodedVtf>,
    materials: &mut Vec<GpuModelMaterial>,
    vtf_cache: &mut HashMap<String, u32>,
    mat_cache: &mut HashMap<String, (u32, u32)>,
) -> Option<WearableMesh> {
    let parsed = load_mdl(assets, path)?;
    if parsed.bones.is_empty() {
        return None;
    }
    // Check if the cosmetic's primary VMT defines a `$colortint_base` for paintable hats!
    let default_tint = parsed
        .submeshes
        .first()
        .and_then(|sub| parsed.resolve_material(assets, 0, sub.material_slot))
        .map(|mp| assets.resolve_vmt(&mp))
        .and_then(|vmt| vmt.colortint_base)
        .unwrap_or([1.0, 1.0, 1.0]);

    let s0 = append_mdl_skin(
        assets, &parsed, 0, vertices, indices, textures, materials, vtf_cache, mat_cache,
    );
    if s0.is_empty() {
        return None;
    }
    let s1 = if parsed.num_skinfamilies > 1 {
        let s = append_mdl_skin(
            assets, &parsed, 1, vertices, indices, textures, materials, vtf_cache, mat_cache,
        );
        if s.is_empty() { s0 } else { s }
    } else {
        s0
    };

    Some(WearableMesh {
        skins: [s0, s1],
        bones: parsed.bones,
        default_tint,
    })
}

#[allow(clippy::too_many_arguments)]
fn load_viewmodel_arm_pack(
    assets: &AssetStore,
    arm_mdl_path: &str,
    needed_seqs: &[u16],
    vertices: &mut Vec<ModelVertex>,
    indices: &mut Vec<u32>,
    textures: &mut Vec<DecodedVtf>,
    materials: &mut Vec<GpuModelMaterial>,
    vtf_cache: &mut HashMap<String, u32>,
    mat_cache: &mut HashMap<String, (u32, u32)>,
) -> Option<ViewModelArmPack> {
    let parsed = load_mdl(assets, arm_mdl_path)?;
    let anim = ViewModelAnimSet::load(assets, arm_mdl_path, parsed.bones.clone(), needed_seqs)?;
    let s0 = append_mdl_skin(
        assets, &parsed, 0, vertices, indices, textures, materials, vtf_cache, mat_cache,
    );
    if s0.is_empty() {
        return None;
    }
    let s1 = if parsed.num_skinfamilies > 1 {
        let s = append_mdl_skin(
            assets, &parsed, 1, vertices, indices, textures, materials, vtf_cache, mat_cache,
        );
        if s.is_empty() { s0 } else { s }
    } else {
        s0
    };
    Some(ViewModelArmPack {
        skins: [s0, s1],
        anim,
    })
}

fn is_longer_along_y(p: &ParsedMdl) -> bool {
    let mut min_x = f32::MAX;
    let mut max_x = f32::MIN;
    let mut min_y = f32::MAX;
    let mut max_y = f32::MIN;
    for v in &p.vertices {
        min_x = min_x.min(v.pos[0]);
        max_x = max_x.max(v.pos[0]);
        min_y = min_y.min(v.pos[1]);
        max_y = max_y.max(v.pos[1]);
    }
    let dx = (max_x - min_x).max(0.1);
    let dy = (max_y - min_y).max(0.1);
    dy > dx * 1.45
}

fn rotate_y_forward_to_x(p: &mut ParsedMdl) {
    for v in &mut p.vertices {
        v.pos = [v.pos[1], -v.pos[0], v.pos[2]];
        v.normal = [v.normal[1], -v.normal[0], v.normal[2]];
    }
}

fn extract_bsp_pakfile(bsp_path: &Path) -> Option<Vec<u8>> {
    let file = std::fs::read(bsp_path).ok()?;
    if file.len() < 1036 || &file[0..4] != b"VBSP" {
        return None;
    }
    // LUMP_PAKFILE = 40
    let base = 8 + 40 * 16;
    let ofs = u32::from_le_bytes(file[base..base + 4].try_into().ok()?) as usize;
    let len = u32::from_le_bytes(file[base + 4..base + 8].try_into().ok()?) as usize;
    if len > 0 && ofs + len <= file.len() {
        Some(file[ofs..ofs + len].to_vec())
    } else {
        None
    }
}

#[allow(clippy::too_many_arguments)]
fn append_mdl_skin(
    assets: &AssetStore,
    parsed: &ParsedMdl,
    skin: i32,
    vertices: &mut Vec<ModelVertex>,
    indices: &mut Vec<u32>,
    textures: &mut Vec<DecodedVtf>,
    materials: &mut Vec<GpuModelMaterial>,
    vtf_cache: &mut HashMap<String, u32>,
    mat_cache: &mut HashMap<String, (u32, u32)>,
) -> MeshSlice {
    append_submeshes_skin(
        assets,
        parsed,
        &parsed.submeshes,
        skin,
        vertices,
        indices,
        textures,
        materials,
        vtf_cache,
        mat_cache,
    )
}

fn load_char_vtf_cached(
    assets: &AssetStore,
    vtf_path: &str,
    linear: bool,
    textures: &mut Vec<DecodedVtf>,
    vtf_cache: &mut HashMap<String, u32>,
) -> u32 {
    let key = if linear {
        format!("L:{vtf_path}")
    } else {
        vtf_path.to_string()
    };
    if let Some(&id) = vtf_cache.get(&key) {
        return id;
    }
    if textures.len() >= MAX_CHAR_TEXTURES - 1 {
        return 0;
    }
    let Some(bytes) = assets.read_file(vtf_path) else {
        return 0;
    };
    let dec = if linear {
        decode_vtf_linear(&bytes)
    } else {
        decode_vtf(&bytes)
    };
    let Some(dec) = dec else {
        return 0;
    };
    let id = textures.len() as u32;
    textures.push(dec);
    vtf_cache.insert(key, id);
    id
}

#[allow(clippy::too_many_arguments)]
fn append_submeshes_skin(
    assets: &AssetStore,
    parsed: &ParsedMdl,
    submeshes: &[MdlSubmesh],
    skin: i32,
    vertices: &mut Vec<ModelVertex>,
    indices: &mut Vec<u32>,
    textures: &mut Vec<DecodedVtf>,
    materials: &mut Vec<GpuModelMaterial>,
    vtf_cache: &mut HashMap<String, u32>,
    mat_cache: &mut HashMap<String, (u32, u32)>,
) -> MeshSlice {
    let first_index = indices.len() as u32;
    for sub in submeshes {
        let (tex_id, flags) = if let Some(mat_path) =
            parsed.resolve_material(assets, skin, sub.material_slot)
        {
            if let Some(&cached) = mat_cache.get(&mat_path) {
                cached
            } else {
                let vmt = assets.resolve_vmt(&mat_path);
                let albedo_slot = vmt
                    .basetexture
                    .as_deref()
                    .map(|p| load_char_vtf_cached(assets, p, false, textures, vtf_cache))
                    .unwrap_or(0);
                let bump_slot = vmt
                    .bumpmap
                    .as_deref()
                    .map(|p| load_char_vtf_cached(assets, p, true, textures, vtf_cache))
                    .unwrap_or(0);
                let lightwarp_slot = vmt
                    .lightwarptexture
                    .as_deref()
                    .map(|p| load_char_vtf_cached(assets, p, true, textures, vtf_cache))
                    .unwrap_or(0);
                let phong_exp_slot = vmt
                    .phongexponenttexture
                    .as_deref()
                    .map(|p| load_char_vtf_cached(assets, p, true, textures, vtf_cache))
                    .unwrap_or(0);

                let mut f = 0u32;
                if vmt.alphatest || vmt.translucent {
                    f |= MODEL_FLAG_ALPHATEST;
                }
                if vmt.selfillum || vmt.unlit {
                    f |= MODEL_FLAG_SELFILLUM;
                }
                if vmt.nocull {
                    f |= MODEL_FLAG_NOCULL;
                }
                if vmt.phong {
                    f |= MODEL_FLAG_PHONG;
                }
                if vmt.basemap_alpha_phong_mask {
                    f |= MODEL_FLAG_BASEMAP_ALPHA_PHONG;
                }
                if vmt.rimlight {
                    f |= MODEL_FLAG_RIMLIGHT;
                }
                if vmt.envmap {
                    f |= MODEL_FLAG_ENVMAP;
                }
                if vmt.blend_tint_by_base_alpha {
                    f |= MODEL_FLAG_BLEND_TINT_ALPHA;
                }

                let mut extra = 0u32;
                if vmt.halflambert || lightwarp_slot != 0 {
                    extra |= MAT_EXTRA_HALFLAMBERT;
                }
                if vmt.rimmask {
                    extra |= MAT_EXTRA_RIMMASK;
                }
                if vmt.normalmap_alpha_envmap_mask {
                    extra |= MAT_EXTRA_NORMAL_ALPHA_ENVMASK;
                }
                if vmt.basemap_alpha_envmap_mask {
                    extra |= MAT_EXTRA_BASE_ALPHA_ENVMASK;
                }
                let si_r = (vmt.selfillum_tint[0].clamp(0.0, 2.0) * 127.0).round() as u32;
                let si_g = (vmt.selfillum_tint[1].clamp(0.0, 2.0) * 127.0).round() as u32;
                let si_b = (vmt.selfillum_tint[2].clamp(0.0, 2.0) * 127.0).round() as u32;
                let si_packed = (si_r & 0xFF) | ((si_g & 0xFF) << 8) | ((si_b & 0xFF) << 16);

                let exp_factor = if vmt.phong_exponent_factor > 0.1 {
                    vmt.phong_exponent_factor
                } else {
                    150.0
                };
                let mat_idx = if materials.len() < 65535 {
                    let id = materials.len() as u32;
                    materials.push(GpuModelMaterial {
                        phong_params: [
                            vmt.phong_exponent,
                            vmt.phong_boost,
                            exp_factor,
                            if vmt.phong_albedo_tint { 1.0 } else { 0.0 },
                        ],
                        fresnel_rim: [
                            vmt.phong_fresnel_ranges[0],
                            vmt.phong_fresnel_ranges[1],
                            vmt.phong_fresnel_ranges[2],
                            vmt.rimlight_exponent,
                        ],
                        env_rim_tint: [
                            vmt.envmap_tint[0],
                            vmt.envmap_tint[1],
                            vmt.envmap_tint[2],
                            vmt.rimlight_boost,
                        ],
                        tex_slots: [lightwarp_slot, phong_exp_slot, extra, si_packed],
                    });
                    id
                } else {
                    0
                };

                let packed_tex = (albedo_slot & 0xFFFF) | ((bump_slot & 0xFFFF) << 16);
                let packed_flags = (f & 0xFFFF) | ((mat_idx & 0xFFFF) << 16);
                mat_cache.insert(mat_path, (packed_tex, packed_flags));
                (packed_tex, packed_flags)
            }
        } else {
            (0, 0)
        };

        let base_v = vertices.len() as u32;
        let mut remap: HashMap<u32, u32> = HashMap::with_capacity(sub.indices.len() / 2);

        for &src_idx in &sub.indices {
            let local = *remap.entry(src_idx).or_insert_with(|| {
                let mv = parsed.vertices[src_idx as usize];
                let id = (vertices.len() as u32) - base_v;
                let bw = [
                    (mv.bone_weights[0].clamp(0.0, 1.0) * 255.0).round() as u8,
                    (mv.bone_weights[1].clamp(0.0, 1.0) * 255.0).round() as u8,
                    (mv.bone_weights[2].clamp(0.0, 1.0) * 255.0).round() as u8,
                    (mv.bone_weights[3].clamp(0.0, 1.0) * 255.0).round() as u8,
                ];
                vertices.push(ModelVertex {
                    pos: mv.pos,
                    normal: mv.normal,
                    uv: mv.uv,
                    tex_id,
                    flags,
                    bone_ids: mv.bone_ids,
                    bone_weights: bw,
                });
                id
            });
            indices.push(base_v + local);
        }
    }
    MeshSlice {
        first_index,
        index_count: (indices.len() as u32) - first_index,
    }
}
