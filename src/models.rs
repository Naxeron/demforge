//! GPU-ready pack of real Team Fortress 2 animated mercenary class models (all 9 classes x RED/BLU),
//! multi-bone cosmetics/hats (`CTFWearable`), first-person POV viewmodels (`c_arms`),
//! bone-merged active weapons, projectiles, Engineer buildings, payload carts, and live demo dynamic props
//! loaded directly from TF2's VPKs & BSP pakfiles via `src/mdl.rs` + `src/anim.rs`.

use crate::anim::{
    build_bonemerge_table, build_child_local_binds, classify_weapon_stance, ClassAnimSet,
    PropAnimSet, PropPose, ViewModelAnimSet, WeaponStance, IDENTITY_3X4,
};
use crate::fxhash::{FxHashMap, FxHashSet};
use crate::items_game::{player_bodygroup_bit, ItemSchema};
use crate::mdl::{load_mdl, MdlAttachment, MdlBone, MdlHitbox, MdlSubmesh, ParsedMdl};
use crate::paintkit::{remap_paintkit_item_def, PaintKitCatalog, PaintKitScratch};
use crate::ragdoll::{
    fit_gib_piece_proxy, parse_phy_gib_props, GibPieceProxy, RagdollRig,
};
use crate::stringtable::resolve_model_path;
use crate::timeline::{DemoTimeline, ModelStreamBatch, UsedDemoModels, WeaponCosmeticSpec};
use crate::vpk::{AssetStore, VmtInfo, ZipPak};
use crate::vtf::{
    decode_vtf, decode_vtf_animated_atlas, decode_vtf_cubemap, decode_vtf_linear,
    shared_fire_layered_atlas, DecodedCubemap, DecodedVtf,
};
use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{Receiver, TryRecvError};
use std::sync::{Arc, Condvar, Mutex, OnceLock, RwLock};

pub const MAX_CHAR_TEXTURES: usize = 2048;
pub const MAX_CHAR_CUBEMAPS: usize = 8;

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
pub const MAT_EXTRA_BURN_DETAIL: u32 = 1 << 4;
pub const MAT_EXTRA_UNLIT: u32 = 1 << 5;
pub const MAT_EXTRA_TWO_TEXTURE: u32 = 1 << 6;
pub const MAT_EXTRA_ADDITIVE: u32 = 1 << 7;
pub const MAT_EXTRA_TRANSLUCENT: u32 = 1 << 8;
pub const MAT_EXTRA_MODULATE: u32 = 1 << 9;
pub const MAT_EXTRA_MOD2X: u32 = 1 << 10;
pub const MAT_EXTRA_SINE_COLOR: u32 = 1 << 11;
pub const MAT_EXTRA_SINE_ALPHA: u32 = 1 << 12;
pub const MAT_EXTRA_SELFILLUM_FRESNEL: u32 = 1 << 13;
pub const MAT_EXTRA_INVULN_PROXY: u32 = 1 << 14;
pub const MAT_EXTRA_ANIM_BUMP: u32 = 1 << 15;
pub const MAT_EXTRA_DETAIL_ADDITIVE_SELFILLUM: u32 = 1 << 16;
pub const MAT_EXTRA_CLAMP_UV: u32 = 1 << 17;
pub const MAT_EXTRA_REFRACT_GLASS: u32 = 1 << 18;
/// Material has Valve's `ItemTintColor` proxy (or `$colortint_base`), so cosmetic paint overrides
/// its tint color while unpainted submeshes (e.g. metal/eyes) keep their own VMT color.
pub const MAT_EXTRA_ITEM_TINT: u32 = 1 << 19;
/// Material uses a dedicated `$selfillummask` VTF stored in `fx_slots.x` (instead of `$basetexture` alpha).
pub const MAT_EXTRA_SELFILLUM_MASK: u32 = 1 << 20;
/// Material `$basetexture` is an animated multi-frame atlas (`AnimatedTexture` on `$basetexture` / `$frame`,
/// e.g. 3-frame 1 FPS blinking Festivizer bulbs); `fx_slots.x` packs `(frames & 0xFF) | ((cols & 0xFF) << 8) | ((fps_q4 & 0xFFFF) << 16)`.
pub const MAT_EXTRA_ANIM_BASE: u32 = 1 << 21;

#[inline]
pub fn srgb_to_linear_ch(c: f32) -> f32 {
    let c = c.max(0.0);
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

/// Hardware Vulkan blend pass for a model submesh slice.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ModelBlendPass {
    #[default]
    Opaque,
    OpaqueNoCull,
    Translucent,
    Additive,
    Mod2x,
}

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

/// Per-material DX9 TF2 `VertexLitGeneric` / `UnLitTwoTexture` / `Modulate` shading parameters
/// uploaded to Set 1 binding 2 SSBO (128B exact `std430`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GpuModelMaterial {
    /// `x = phong_exp, y = phong_boost, z = phong_exp_factor, w = phong_albedo_tint (0/1)`
    pub phong_params: [f32; 4],
    /// `xyz = phong_fresnel_ranges, w = rimlight_exponent`
    pub fresnel_rim: [f32; 4],
    /// `xyz = envmap_tint, w = rimlight_boost`
    pub env_rim_tint: [f32; 4],
    /// `x = lightwarp_slot (0=none), y = phong_exp_tex_slot (0=none), z = MAT_EXTRA_*, w = selfillum_tint_rgb8 | (detail_scale_q4 << 24)`
    pub tex_slots: [u32; 4],
    /// `xy = $basetexturetransform scroll vel, zw = $texture2transform scroll vel`
    pub scroll_vel: [f32; 4],
    /// `x = sine_period (0 = none), y = sine_min, z = sine_max, w = base $alpha`
    /// OR when `MAT_EXTRA_SELFILLUM_FRESNEL`: `xyz = $selfIllumFresnelMinMaxExp [min, max, exp], w = base $alpha`
    pub fx_params: [f32; 4],
    /// `xyz = VMT $color/$color2 tint, w = $detailblendfactor`
    pub fx_color: [f32; 4],
    /// `x = $texture2 / $detail slot (or packed anim_bump `(frames & 0xFF) | ((cols & 0xFF) << 8) | ((fps & 0xFF) << 16)`),
    ///  y = dedicated `u_char_cubemaps` slot (0 = map BSP `env_cubemap`),
    ///  z = packed_tex `(albedo & 0xFFFF) | (bump << 16)` for `ForcedMaterialOverride`,
    ///  w = packed_flags `(MODEL_FLAG_* & 0xFFFF) | (mat_id << 16)` for `ForcedMaterialOverride`
    pub fx_slots: [u32; 4],
}

const _: () = assert!(std::mem::size_of::<GpuModelMaterial>() == 128);
unsafe impl crate::cache::Pod for GpuModelMaterial {}

impl Default for GpuModelMaterial {
    fn default() -> Self {
        Self {
            phong_params: [12.0, 0.35, 150.0, 0.0],
            fresnel_rim: [0.05, 0.5, 1.0, 4.0],
            env_rim_tint: [0.35, 0.35, 0.35, 1.0],
            tex_slots: [0, 0, MAT_EXTRA_HALFLAMBERT, 0x00ff_ffff],
            scroll_vel: [0.0; 4],
            fx_params: [0.0, 1.0, 1.0, 1.0],
            fx_color: [1.0, 1.0, 1.0, 1.0],
            fx_slots: [0; 4],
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

const _: () = assert!(std::mem::size_of::<ModelVertex>() == 48);
unsafe impl crate::cache::Pod for ModelVertex {}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct MeshSlice {
    pub first_index: u32,
    pub index_count: u32,
}

const _: () = assert!(std::mem::size_of::<MeshSlice>() == 8);
unsafe impl crate::cache::Pod for MeshSlice {}

impl MeshSlice {
    #[inline]
    pub fn is_empty(self) -> bool {
        self.index_count == 0
    }
}

/// Per-blend-pass GPU mesh slices for models containing opaque, translucent, additive, or mod2x submeshes.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct ModelSlices {
    pub opaque: MeshSlice,
    pub opaque_nocull: MeshSlice,
    pub translucent: MeshSlice,
    pub additive: MeshSlice,
    pub mod2x: MeshSlice,
}

const _: () = assert!(std::mem::size_of::<ModelSlices>() == 40);
unsafe impl crate::cache::Pod for ModelSlices {}

impl ModelSlices {
    #[inline]
    pub fn is_empty(self) -> bool {
        self.opaque.is_empty()
            && self.opaque_nocull.is_empty()
            && self.translucent.is_empty()
            && self.additive.is_empty()
            && self.mod2x.is_empty()
    }

    #[inline]
    pub fn shifted(self, idx_off: u32) -> Self {
        let sh = |s: MeshSlice| {
            if s.is_empty() {
                s
            } else {
                MeshSlice {
                    first_index: s.first_index + idx_off,
                    index_count: s.index_count,
                }
            }
        };
        Self {
            opaque: sh(self.opaque),
            opaque_nocull: sh(self.opaque_nocull),
            translucent: sh(self.translucent),
            additive: sh(self.additive),
            mod2x: sh(self.mod2x),
        }
    }

    #[inline]
    pub fn for_each_non_empty(self, mut f: impl FnMut(MeshSlice, ModelBlendPass)) {
        if !self.opaque.is_empty() {
            f(self.opaque, ModelBlendPass::Opaque);
        }
        if !self.opaque_nocull.is_empty() {
            f(self.opaque_nocull, ModelBlendPass::OpaqueNoCull);
        }
        if !self.translucent.is_empty() {
            f(self.translucent, ModelBlendPass::Translucent);
        }
        if !self.additive.is_empty() {
            f(self.additive, ModelBlendPass::Additive);
        }
        if !self.mod2x.is_empty() {
            f(self.mod2x, ModelBlendPass::Mod2x);
        }
    }
}

/// Per-bodypart GPU mesh slices for live `m_nBody` bodygroup selection on TF2 player models
/// (hiding default helmets/headphones/head under cosmetics, Gunslinger robot arm, Spy mask, etc.).
#[derive(Debug, Clone)]
pub struct BodyPartSlices {
    pub base: u32,
    /// Canonical `items_game.txt` player bodygroup bit (`player_bodygroup_bit(&bp.name)`).
    pub hide_bit: u32,
    /// Indexed by `variant = (body / base) % variants.len()`, then `[0 = RED, 1 = BLU, 2 = RED invuln, 3 = BLU invuln]`.
    pub variants: Vec<[MeshSlice; 4]>,
}

/// Bone-merged TF2 weapon mesh (`c_model` / `w_model`) with full bone hierarchy & root inverse bind.
#[derive(Debug, Clone)]
pub struct WeaponMesh {
    pub skins: [ModelSlices; 2], // 0 = RED/default, 1 = BLU
    pub bones: Vec<MdlBone>,
    /// Precomputed bind-pose local 3×4 matrices (`quat_pos_to_mat3x4(b.quat, b.pos)`) per bone.
    pub local_binds: Vec<[[f32; 4]; 3]>,
    /// Index of `"barrel"` bone for Minigun procedural spin (if any).
    pub barrel_bone_idx: Option<usize>,
    /// Lazily cached child-to-parent bone index tables per player class `1..=9` (`-1` = unmatched).
    pub class_bone_maps: Arc<[OnceLock<Vec<i16>>; 10]>,
    pub root_pose_to_bone: [[f32; 4]; 3],
    pub use_left_hand: bool,
    pub path_lower: String,
    pub stance_by_class: [WeaponStance; 10],
    pub is_tfc_sniper: bool,
    pub muzzle_attachment: Option<MdlAttachment>,
}

impl WeaponMesh {
    #[inline]
    pub fn bonemerge_map_for_class(
        &self,
        class_id: usize,
        parent_name_to_idx: &FxHashMap<String, usize>,
    ) -> &[i16] {
        self.class_bone_maps[class_id.min(9)]
            .get_or_init(|| build_bonemerge_table(parent_name_to_idx, &self.bones))
    }
}

/// One selectable `m_nBody` bodypart on a multi-variant cosmetic wearable
/// (e.g. `id_badge.mdl` with 9 class variants, `pyro_pyromancers_mask.mdl`, `world_traveller_*.mdl`).
#[derive(Debug, Clone)]
pub struct WearableBodyPart {
    pub name: String,
    pub base: u32,
    /// Indexed by `[variant][skin_idx]` (each skin list matches `WearableMesh::skins.len()`).
    pub variants: Vec<Vec<ModelSlices>>,
}

/// Bone-merged TF2 player cosmetic / hat / coat / backpack / shield (`CTFWearable`).
#[derive(Debug, Clone)]
pub struct WearableMesh {
    /// Default bodygroup (`m_nBody == 0`) slices per skin family (`0..num_skins`, at least 1).
    pub skins: Vec<ModelSlices>,
    /// Non-empty when the MDL defines multi-variant `m_nBody` bodyparts.
    pub bodyparts: Vec<WearableBodyPart>,
    pub bones: Vec<MdlBone>,
    /// Precomputed bind-pose local 3×4 matrices per bone.
    pub local_binds: Vec<[[f32; 4]; 3]>,
    /// Lazily cached child-to-parent bone index tables per player class `1..=9`.
    pub class_bone_maps: Arc<[OnceLock<Vec<i16>>; 10]>,
    /// Vertex centroid in raw MDL space (for rigid-body dropped hat gib tumbling).
    pub local_com: [f32; 3],
    /// Approximate bounding radius around `local_com` (for dropped hat collision).
    pub local_radius: f32,
}

/// One packed rigid-body player gib mesh centered at its COM `(0, 0, 0)` with anatomical spawn offset.
#[derive(Debug, Clone, Copy)]
pub struct GibPieceMesh {
    /// `[0]` = RED skin (`skin 0`), `[1]` = BLU skin (`skin 1`, falls back to skin 0 for organs).
    pub skins: [MeshSlice; 2],
    /// Collision capsule, anatomical `com_local` spawn offset, & inertia properties.
    pub proxy: GibPieceProxy,
    /// Valve `.phy` `break` fadeout lifetime in seconds (`10.0`).
    pub fade_time: f32,
    /// `true` iff this piece is the class's head gib (`g_pszHeadGibs`, used for decapitations).
    pub is_head: bool,
}

impl WearableMesh {
    #[inline]
    pub fn bonemerge_map_for_class(
        &self,
        class_id: usize,
        parent_name_to_idx: &FxHashMap<String, usize>,
    ) -> &[i16] {
        self.class_bone_maps[class_id.min(9)]
            .get_or_init(|| build_bonemerge_table(parent_name_to_idx, &self.bones))
    }
}

/// First-person POV viewmodel arms (`models/weapons/c_models/c_<class>_arms.mdl`) + sequence decoder.
#[derive(Debug, Clone)]
pub struct ViewModelArmPack {
    pub skins: [MeshSlice; 2], // 0 = RED, 1 = BLU
    pub anim: ViewModelAnimSet,
}

/// One selectable `m_nBody` bodypart on a dynamic prop (e.g., `cappoint_hologram.mdl`
/// choosing 0=neutral, 1=empty, 2=RED, 3=BLU via `CTeamControlPoint::SetBodygroup`).
#[derive(Debug, Clone)]
pub struct DynamicBodyPart {
    pub base: u32,
    /// Indexed by `variant = (body / base) % variants.len()`.
    pub variants: Vec<ModelSlices>,
}

/// Dynamic demo entity or projectile mesh loaded from `modelprecache`.
#[derive(Debug, Clone)]
pub struct DynamicModelEntry {
    pub slices: ModelSlices,
    /// Non-empty when the MDL defines multi-variant `m_nBody` bodyparts.
    pub bodyparts: Vec<DynamicBodyPart>,
    /// Full StudioMDL sequence evaluator for animated / multi-sequence dynamic props
    /// (spawn doors, resupply lockers, control point holograms, pickups, buildings, etc.).
    pub prop_anim: Option<Arc<PropAnimSet>>,
    pub is_y_aligned_proj: bool,
    pub has_geometry: bool,
    /// Precomputed static model path flags: bit0 = payload cart model, bit1 = ground contact shadow.
    pub prop_flags: u8,
    /// Conservative local-space bounding sphere radius around entity origin (includes anim travel).
    pub bound_radius: f32,
}

pub const DYN_PROP_FLAG_CART: u8 = 1;
pub const DYN_PROP_FLAG_GROUND_SHADOW: u8 = 2;

impl DynamicModelEntry {
    #[inline]
    pub fn has_any_geometry(&self) -> bool {
        self.has_geometry
    }
}

/// O(1) exact per-triangle oracle determining whether a `ClassModelPack` index slice is
/// 100% safe for the specialized `MODEL_FAST` shader (zero unlit/two-texture/sine/scroll/
/// anim-base/anim-bump/selfillum-fresnel/invuln-proxy/detail-add-si/char-cubemap materials).
/// Built in parallel on cold load and memory-mapped zero-copy (`PodBuf::Mmap`) on warm cache!
#[derive(Clone, Default)]
pub struct CharFastIndex {
    slow_bits: crate::cache::PodBuf<u64>,
    word_prefix: crate::cache::PodBuf<u32>,
    n_tris: usize,
}

impl CharFastIndex {
    #[inline]
    fn mat_is_slow(m: &GpuModelMaterial) -> bool {
        const SLOW_EXTRA: u32 = MAT_EXTRA_UNLIT
            | MAT_EXTRA_TWO_TEXTURE
            | MAT_EXTRA_SINE_COLOR
            | MAT_EXTRA_SINE_ALPHA
            | MAT_EXTRA_SELFILLUM_FRESNEL
            | MAT_EXTRA_INVULN_PROXY
            | MAT_EXTRA_ANIM_BUMP
            | MAT_EXTRA_DETAIL_ADDITIVE_SELFILLUM
            | MAT_EXTRA_ANIM_BASE;
        (m.tex_slots[2] & SLOW_EXTRA) != 0
            || m.fx_slots[1] != 0
            || m.scroll_vel != [0.0; 4]
    }

    pub fn build(
        vertices: &[ModelVertex],
        indices: &[u32],
        materials: &[GpuModelMaterial],
    ) -> Self {
        let mat_slow: Vec<bool> = materials.iter().map(Self::mat_is_slow).collect();
        let n_tris = indices.len() / 3;
        let n_words = (n_tris + 63) >> 6;
        let mut slow_bits = vec![0u64; n_words];
        let mat_len = mat_slow.len();

        let eval_range = |word_start: usize, out: &mut [u64]| {
            let mat_slow_s = mat_slow.as_slice();
            for (local_w, slot) in out.iter_mut().enumerate() {
                let w = word_start + local_w;
                let t0 = w << 6;
                let t1 = (t0 + 64).min(n_tris);
                let mut mask = 0u64;
                let idx_slice = &indices[t0 * 3..t1 * 3];
                for (bit, tri) in idx_slice.chunks_exact(3).enumerate() {
                    let m0 = (vertices[tri[0] as usize].flags >> 16) as usize;
                    let m1 = (vertices[tri[1] as usize].flags >> 16) as usize;
                    let m2 = (vertices[tri[2] as usize].flags >> 16) as usize;
                    if m0 >= mat_len
                        || mat_slow_s[m0]
                        || m1 >= mat_len
                        || mat_slow_s[m1]
                        || m2 >= mat_len
                        || mat_slow_s[m2]
                    {
                        mask |= 1u64 << bit;
                    }
                }
                *slot = mask;
            }
        };

        if n_words >= 4096 {
            let workers = crate::sched::worker_threads_live().clamp(2, 8);
            let chunk_words = (n_words + workers - 1) / workers;
            std::thread::scope(|s| {
                for (ci, chunk) in slow_bits.chunks_mut(chunk_words).enumerate() {
                    let w_start = ci * chunk_words;
                    s.spawn(move || eval_range(w_start, chunk));
                }
            });
        } else {
            eval_range(0, &mut slow_bits);
        }

        let mut word_prefix = Vec::with_capacity(n_words + 1);
        word_prefix.push(0u32);
        let mut acc = 0u32;
        for &w in &slow_bits {
            acc += (w != 0) as u32;
            word_prefix.push(acc);
        }
        Self {
            slow_bits: slow_bits.into(),
            word_prefix: word_prefix.into(),
            n_tris,
        }
    }

    /// Incrementally extend `base` (immutable 9 TF2 classes) with ONLY demo delta triangles!
    /// Bit-exact identical to `CharFastIndex::build` over concatenated `(base + delta)`,
    /// while completely skipping rescanning all base mercenary triangles on cold demo loads!
    pub fn extend_from_base(
        base: &Self,
        base_vertices: &[ModelVertex],
        delta_vertices: &[ModelVertex],
        base_indices_len: usize,
        delta_indices: &[u32],
        base_materials: &[GpuModelMaterial],
        delta_materials: &[GpuModelMaterial],
    ) -> Self {
        let base_n_tris = base_indices_len / 3;
        let delta_n_tris = delta_indices.len() / 3;
        if delta_n_tris == 0 && base.n_tris == base_n_tris {
            return base.clone();
        }
        if base.n_tris != base_n_tris || (base_indices_len % 3) != 0 {
            // Fallback for non-aligned synthetic base inputs
            let mut all_v = Vec::with_capacity(base_vertices.len() + delta_vertices.len());
            all_v.extend_from_slice(base_vertices);
            all_v.extend_from_slice(delta_vertices);
            let mut all_m = Vec::with_capacity(base_materials.len() + delta_materials.len());
            all_m.extend_from_slice(base_materials);
            all_m.extend_from_slice(delta_materials);
            return Self::build(&all_v, delta_indices, &all_m);
        }

        let n_tris = base_n_tris + delta_n_tris;
        let n_words = (n_tris + 63) >> 6;
        let base_full_words = base_n_tris >> 6;
        let base_words = base.slow_bits.len();

        let mut mat_slow = Vec::with_capacity(base_materials.len() + delta_materials.len());
        mat_slow.extend(base_materials.iter().map(Self::mat_is_slow));
        mat_slow.extend(delta_materials.iter().map(Self::mat_is_slow));
        let mat_len = mat_slow.len();
        let base_v = base_vertices.len();

        let tri_is_slow = |tri: &[u32], mat_slow_s: &[bool]| -> bool {
            for &vi_u32 in &tri[..3] {
                let vi = vi_u32 as usize;
                let flags = if vi < base_v {
                    base_vertices[vi].flags
                } else {
                    delta_vertices[vi - base_v].flags
                };
                let m = (flags >> 16) as usize;
                if m >= mat_len || mat_slow_s[m] {
                    return true;
                }
            }
            false
        };

        let mut slow_bits = vec![0u64; n_words];
        if base_words > 0 {
            slow_bits[..base_words].copy_from_slice(&base.slow_bits[..base_words]);
        }

        // Complete the trailing partial word if `base_n_tris` wasn't a multiple of 64.
        let tail_bit = base_n_tris & 63;
        if tail_bit != 0 {
            let mut mask = slow_bits[base_full_words];
            let end_t = ((base_full_words + 1) << 6).min(n_tris);
            let mat_slow_s = mat_slow.as_slice();
            for t in base_n_tris..end_t {
                let di = (t - base_n_tris) * 3;
                if tri_is_slow(&delta_indices[di..di + 3], mat_slow_s) {
                    mask |= 1u64 << (t & 63);
                }
            }
            slow_bits[base_full_words] = mask;
        }

        let first_new_word = base_words;
        if first_new_word < n_words {
            let new_word_count = n_words - first_new_word;
            let eval_new = |word_start: usize, out: &mut [u64]| {
                let mat_slow_s = mat_slow.as_slice();
                for (local_w, slot) in out.iter_mut().enumerate() {
                    let w = word_start + local_w;
                    let t0 = w << 6;
                    let t1 = (t0 + 64).min(n_tris);
                    let mut mask = 0u64;
                    let d_start = (t0 - base_n_tris) * 3;
                    let d_end = (t1 - base_n_tris) * 3;
                    for (bit, tri) in delta_indices[d_start..d_end].chunks_exact(3).enumerate() {
                        if tri_is_slow(tri, mat_slow_s) {
                            mask |= 1u64 << bit;
                        }
                    }
                    *slot = mask;
                }
            };
            if new_word_count >= 2048 {
                let workers = crate::sched::worker_threads_live().clamp(2, 8);
                let chunk_words = (new_word_count + workers - 1) / workers;
                std::thread::scope(|s| {
                    for (ci, chunk) in slow_bits[first_new_word..]
                        .chunks_mut(chunk_words)
                        .enumerate()
                    {
                        let w_start = first_new_word + ci * chunk_words;
                        s.spawn(move || eval_new(w_start, chunk));
                    }
                });
            } else {
                eval_new(first_new_word, &mut slow_bits[first_new_word..]);
            }
        }

        let mut word_prefix = Vec::with_capacity(n_words + 1);
        word_prefix.extend_from_slice(&base.word_prefix[..=base_full_words]);
        let mut acc = word_prefix[base_full_words];
        for &w in &slow_bits[base_full_words..] {
            acc += (w != 0) as u32;
            word_prefix.push(acc);
        }
        Self {
            slow_bits: slow_bits.into(),
            word_prefix: word_prefix.into(),
            n_tris,
        }
    }

    #[inline]
    pub fn slice_is_fast(&self, slice: MeshSlice) -> bool {
        if slice.index_count == 0
            || (slice.first_index % 3) != 0
            || (slice.index_count % 3) != 0
        {
            return false;
        }
        let t0 = (slice.first_index / 3) as usize;
        let t1 = t0 + (slice.index_count / 3) as usize;
        if t1 > self.n_tris {
            return false;
        }
        let w0 = t0 >> 6;
        let w1 = (t1 - 1) >> 6;
        let lo_mask = !0u64 << (t0 & 63);
        let hi_rem = t1 & 63;
        let hi_mask = if hi_rem == 0 {
            !0u64
        } else {
            (1u64 << hi_rem) - 1
        };
        if w0 == w1 {
            (self.slow_bits[w0] & lo_mask & hi_mask) == 0
        } else {
            (self.slow_bits[w0] & lo_mask) == 0
                && (self.slow_bits[w1] & hi_mask) == 0
                && self.word_prefix[w1] == self.word_prefix[w0 + 1]
        }
    }

    fn write_binary<W: std::io::Write>(&self, w: &mut crate::cache::BinWriter<W>) -> std::io::Result<()> {
        w.write_usize(self.n_tris)?;
        w.write_pod_slice(&self.slow_bits)?;
        w.write_pod_slice(&self.word_prefix)
    }

    fn read_binary(r: &mut crate::cache::BinReader) -> Option<Self> {
        let n_tris = r.read_usize()?;
        let slow_bits: crate::cache::PodBuf<u64> = r.read_pod_buf()?;
        let word_prefix: crate::cache::PodBuf<u32> = r.read_pod_buf()?;
        let n_words = (n_tris + 63) >> 6;
        if slow_bits.len() != n_words || word_prefix.len() != n_words + 1 {
            return None;
        }
        Some(Self {
            slow_bits,
            word_prefix,
            n_tris,
        })
    }
}

/// Complete packed geometry, textures, skeletal animation sets, cosmetics, viewmodels, weapons, and live demo models.
pub struct ClassModelPack {
    /// Zero-copy base mercenary geometry & materials shared via `Arc<MappedFile>` from `BaseModelCache`!
    /// Eliminates ~60 MiB RAM cloning on cold miss, ~60 MiB/demo duplication in `dmod_*.dfmod`,
    /// AND ~60 MiB GPU ReBAR re-upload on every Studio demo switch!
    pub base_vertices: crate::cache::PodBuf<ModelVertex>,
    pub base_indices: crate::cache::PodBuf<u32>,
    pub base_materials: crate::cache::PodBuf<GpuModelMaterial>,
    /// Fingerprint identifying `base_*` geometry for safe persistent VRAM reuse across demo switches.
    pub base_geo_fp: u64,
    /// Per-demo delta vertices, global-indexed delta indices, and delta materials appended right after `base_*`.
    pub vertices: crate::cache::PodBuf<ModelVertex>,
    pub indices: crate::cache::PodBuf<u32>,
    pub textures: Vec<Arc<DecodedVtf>>,
    /// Dedicated model cubemaps (`0 = neutral fallback, 1 = effects/invun_red, 2 = effects/cubemapper`).
    pub cubemaps: Vec<Arc<DecodedCubemap>>,
    /// Per-demo delta TF2 `VertexLitGeneric` shading parameters appended right after `base_materials`.
    pub materials: crate::cache::PodBuf<GpuModelMaterial>,
    /// Precomputed O(1) fast-shader triangle index (zero-copy mmapped from `dmod_*.dfmod` on warm cache).
    pub char_fast_idx: CharFastIndex,
    /// Indexed by `[class_id (1..=9)][skin_slot (0 = RED, 1 = BLU, 2 = RED invuln, 3 = BLU invuln)]`.
    pub class_meshes: [[MeshSlice; 4]; 10],
    /// Live `m_nBody` bodypart slices per class (`1..=9`).
    pub class_bodyparts: [Vec<BodyPartSlices>; 10],
    /// StudioMDL hitbox sets per class (`1..=9`) for Valve `Position on Model Random` & `Lock to Bone`.
    pub class_hitboxes: [Vec<MdlHitbox>; 10],
    /// Skeletal animation sets per class (`1..=9`). When `Some`, class mesh uses GPU skinning!
    pub class_anims: [Option<Arc<ClassAnimSet>>; 10],
    /// Articulated `.phy` ragdoll physics rigs per class (`1..=9`).
    pub class_ragdolls: [Option<Arc<RagdollRig>>; 10],
    /// Rigid-body gib pieces per class (`1..=9`), parsed from each class's `.phy` `break` blocks.
    pub class_gibs: [Vec<GibPieceMesh>; 10],
    /// Animated 121-frame `effects/tiledfire/fireLayeredSlowTiled512.vtf` atlas slot in `textures` (0 = none).
    pub burn_detail_tex_id: u32,
    /// Packed burn fire atlas metadata: `(cols << 16) | frame_count`.
    pub burn_detail_meta: u32,
    /// Material indices into `materials` for Valve `ForcedMaterialOverride` (`[0] = invulnfx_red, [1] = invulnfx_blue`).
    pub invuln_mat_ids: [u16; 2],
    /// Material override IDs for Australium gold (`gold_player.vmt`) and Spy-cicle ice (`ice_player.vmt`) statues.
    pub gold_mat_id: u16,
    pub ice_mat_id: u16,
    /// Shared animated water normal & uber cubemap slot bindings for material resolution.
    special_mat_assets: SpecialMatAssets,
    /// First-person POV invulnerability screen overlay normal map (`effects/invuln_overlay_normal.vtf`, linear).
    pub invuln_overlay_normal: Option<Arc<DecodedVtf>>,
    /// First-person POV invulnerability screen overlay tint map (`effects/invulnoverlay/invuln_overlay.vtf`, sRGB).
    pub invuln_overlay_tint: Option<Arc<DecodedVtf>>,
    /// First-person POV viewmodel arms per class (`1..=9`).
    pub viewmodel_arms_by_class: [Option<ViewModelArmPack>; 10],
    /// First-person POV viewmodel arms indexed directly by demo `modelprecache` index.
    pub precache_vm_arms: FxHashMap<u16, ViewModelArmPack>,
    /// Fallback stock primary weapons per class (`1..=9`).
    pub class_default_weapons: [Option<WeaponMesh>; 10],
    /// Live active weapons indexed by demo `modelprecache` index.
    pub precache_weapons: FxHashMap<u16, WeaponMesh>,
    /// Live player cosmetics / hats / shields indexed by unified model index
    /// (`1..4096` precached, `4096..8192` networked `DynamicModels`).
    pub precache_wearables: FxHashMap<u16, WearableMesh>,
    /// Live dynamic props & projectiles indexed by `(model_index, skin)`.
    pub precache_props: FxHashMap<(u16, i32), DynamicModelEntry>,
    /// BSP-seeded dynamic props (and shared prop entries) indexed by normalized lowercase model path -> `[(skin, entry)]`.
    pub path_props: FxHashMap<String, Vec<(i32, DynamicModelEntry)>>,
    /// Session-cached TF2 `scripts/items/items_game.txt` bodygroup/style/skin schema.
    pub item_schema: Arc<ItemSchema>,
    /// Session-cached TF2 `scripts/protodefs/proto_defs.vpd` War Paint catalog.
    pub paintkit_catalog: Arc<PaintKitCatalog>,
    /// Weapon cosmetic attachments (`attached_models` / `attached_models_festive`, e.g. Festivizers & pilot lights)
    /// keyed by normalized lowercase model path.
    pub weapon_attachments: FxHashMap<String, WearableMesh>,
    /// Extra weapon skins (`skin >= 2`, e.g. Australium gold skins 8/9) keyed by `(weapon_mi, skin_idx)`.
    pub weapon_extra_skins: FxHashMap<(u16, usize), ModelSlices>,
    /// War Painted weapon geometry slices keyed by `(cosmetic_id, weapon_mi, team_2_or_3)`.
    pub paintkit_weapons: FxHashMap<(u16, u16, u8), ModelSlices>,
    /// Fallback rocket mesh when `model_index == 0`.
    pub rocket_mesh: MeshSlice,
    /// Number of leading textures belonging to `BaseModelCache` (immutable across demos for same `tf_dir`).
    pub base_tex_count: usize,
    pub loaded_dynamic_models: usize,
    pub loaded_wearables: usize,
}

#[inline]
fn model_worker_threads() -> usize {
    crate::sched::worker_threads_live().clamp(1, 8)
}

/// Reusable O(1) vertex deduplication table (replaces per-submesh `HashMap<u32, u32>`).
struct ModelRemapScratch {
    stamp: Vec<u32>,
    val: Vec<u32>,
    cur: u32,
}

impl ModelRemapScratch {
    fn new() -> Self {
        Self {
            stamp: Vec::with_capacity(4096),
            val: Vec::with_capacity(4096),
            cur: 0,
        }
    }

    #[inline]
    fn begin(&mut self, n_verts: usize) {
        if self.stamp.len() < n_verts {
            self.stamp.resize(n_verts, 0);
            self.val.resize(n_verts, 0);
        }
        self.cur = self.cur.wrapping_add(1);
        if self.cur == 0 {
            self.stamp.fill(0);
            self.cur = 1;
        }
    }
}

/// Process-wide session cache for stock TF2 VPK model assets (`ParsedMdl`, `VmtInfo`, `DecodedVtf`).
/// Only caches assets NOT overridden by a map's embedded `pak` so custom map assets stay 100% exact,
/// while making demo-to-demo switching in DemForge Studio skip ~95% of VPK I/O & VTF decoding!
struct StockAssetCache {
    mdls: RwLock<FxHashMap<String, Option<Arc<ParsedMdl>>>>,
    vmts: RwLock<FxHashMap<String, VmtInfo>>,
    vtfs: RwLock<FxHashMap<String, Option<Arc<DecodedVtf>>>>,
    anim_vtfs: RwLock<FxHashMap<String, Option<(Arc<DecodedVtf>, u16)>>>,
}

impl StockAssetCache {
    fn for_tf_dir(tf_dir: &Path) -> Arc<Self> {
        static CACHE: OnceLock<Mutex<HashMap<PathBuf, Arc<StockAssetCache>>>> = OnceLock::new();
        let map = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
        let mut guard = map.lock().unwrap();
        Arc::clone(guard.entry(tf_dir.to_path_buf()).or_insert_with(|| {
            Arc::new(Self {
                mdls: RwLock::new(FxHashMap::default()),
                vmts: RwLock::new(FxHashMap::default()),
                vtfs: RwLock::new(FxHashMap::default()),
                anim_vtfs: RwLock::new(FxHashMap::default()),
            })
        }))
    }

    #[inline]
    fn is_stock_path(assets: &AssetStore, path: &str) -> bool {
        match assets.pak.as_deref() {
            None => true,
            Some(pak) => {
                let norm = path.replace('\\', "/").to_ascii_lowercase();
                !pak.contains_key(&norm)
            }
        }
    }

    fn load_mdl_cached(&self, assets: &AssetStore, path: &str) -> Option<Arc<ParsedMdl>> {
        let norm = path.replace('\\', "/").to_ascii_lowercase();
        let stock = assets
            .pak
            .as_deref()
            .map_or(true, |pak| !pak.contains_key(&norm));
        if stock {
            if let Some(hit) = self.mdls.read().unwrap().get(&norm) {
                return hit.clone();
            }
        }
        let parsed = load_mdl(assets, path).map(Arc::new);
        if stock {
            self.mdls.write().unwrap().insert(norm, parsed.clone());
        }
        parsed
    }

    fn resolve_vmt_cached(&self, assets: &AssetStore, mat_path: &str) -> VmtInfo {
        let mut norm = mat_path.replace('\\', "/").to_ascii_lowercase();
        let vmt_file = if norm.starts_with("materials/") {
            if norm.ends_with(".vmt") {
                norm.clone()
            } else {
                format!("{norm}.vmt")
            }
        } else if norm.ends_with(".vmt") {
            format!("materials/{norm}")
        } else {
            format!("materials/{norm}.vmt")
        };
        let stock = assets
            .pak
            .as_deref()
            .map_or(true, |pak| !pak.contains_key(&vmt_file));
        if stock {
            if let Some(hit) = self.vmts.read().unwrap().get(&vmt_file) {
                return hit.clone();
            }
        }
        let info = assets.resolve_vmt(mat_path);
        if stock {
            let _ = &mut norm;
            self.vmts.write().unwrap().insert(vmt_file, info.clone());
        }
        info
    }

    fn decode_vtf_cached(
        &self,
        assets: &AssetStore,
        cache_key: &str,
        vtf_path: &str,
        linear: bool,
    ) -> Option<Arc<DecodedVtf>> {
        let stock = Self::is_stock_path(assets, vtf_path);
        if stock {
            if let Some(hit) = self.vtfs.read().unwrap().get(cache_key) {
                return hit.clone();
            }
        }
        let dec = assets.read_file(vtf_path).and_then(|bytes| {
            let d = if linear {
                decode_vtf_linear(&bytes)
            } else {
                decode_vtf(&bytes)
            };
            d.map(Arc::new)
        });
        if stock {
            self.vtfs
                .write()
                .unwrap()
                .insert(cache_key.to_string(), dec.clone());
        }
        dec
    }

    fn decode_vtf_anim_cached(
        &self,
        assets: &AssetStore,
        cache_key: &str,
        vtf_path: &str,
        linear: bool,
    ) -> Option<(Arc<DecodedVtf>, u16)> {
        let stock = Self::is_stock_path(assets, vtf_path);
        if stock {
            if let Some(hit) = self.anim_vtfs.read().unwrap().get(cache_key) {
                return hit.clone();
            }
        }
        let dec = assets.read_file(vtf_path).and_then(|bytes| {
            if let Some(atlas) = decode_vtf_animated_atlas(&bytes, !linear, 2) {
                if atlas.frame_count > 1 && atlas.frame_count <= 255 && atlas.cols <= 255 {
                    let meta = ((atlas.frame_count & 0xFF) | ((atlas.cols & 0xFF) << 8)) as u16;
                    return Some((Arc::new(atlas.vtf), meta));
                }
            }
            let d = if linear {
                decode_vtf_linear(&bytes)
            } else {
                decode_vtf(&bytes)
            };
            d.map(|v| (Arc::new(v), 0u16))
        });
        if stock {
            self.anim_vtfs
                .write()
                .unwrap()
                .insert(cache_key.to_string(), dec.clone());
        }
        dec
    }
}

type MatCacheEntry = (u32, u32, ModelBlendPass);

#[derive(Debug, Clone, Copy, Default)]
struct SpecialMatAssets {
    water_bump_tex_id: u32,
    water_bump_meta: u32, // (frames & 0xFF) | ((cols & 0xFF) << 8)
    invun_red_cm_slot: u32,
    cubemapper_cm_slot: u32,
}

fn fallback_char_cubemap() -> DecodedCubemap {
    let mut data = Vec::with_capacity(6 * 4);
    for _ in 0..6 {
        data.extend_from_slice(&[64u8, 72, 84, 255]);
    }
    DecodedCubemap {
        size: 1,
        format: crate::vtf::GpuTexFormat::Rgba8Srgb,
        mips: vec![crate::vtf::DecodedMip {
            width: 1,
            height: 1,
            offset: 0,
            size: data.len(),
        }],
        data: data.into(),
    }
}

/// Lazy container for `BaseModelCache::{vtf_cache, mat_cache}`:
/// on a `dmod` warm-cache hit, these ~10k `String` map entries are NEVER deserialized (0 ms!).
/// On a brand-new demo miss, they are parsed ONCE on demand from the mmapped tail of `base_*.dfbase`.
struct LazyBaseCaches {
    loaded: OnceLock<(FxHashMap<String, u32>, FxHashMap<String, MatCacheEntry>)>,
    mmap_tail: Option<(Arc<crate::mmap::MappedFile>, usize, usize)>,
}

impl LazyBaseCaches {
    fn eager(
        vtf_cache: FxHashMap<String, u32>,
        mat_cache: FxHashMap<String, MatCacheEntry>,
    ) -> Self {
        let loaded = OnceLock::new();
        let _ = loaded.set((vtf_cache, mat_cache));
        Self {
            loaded,
            mmap_tail: None,
        }
    }

    fn lazy(backing: Arc<crate::mmap::MappedFile>, start: usize, end: usize) -> Self {
        Self {
            loaded: OnceLock::new(),
            mmap_tail: Some((backing, start, end)),
        }
    }

    fn get(&self) -> &(FxHashMap<String, u32>, FxHashMap<String, MatCacheEntry>) {
        self.loaded.get_or_init(|| {
            let Some((ref backing, start, end)) = self.mmap_tail else {
                return (FxHashMap::default(), FxHashMap::default());
            };
            let Some(mut r) =
                crate::cache::BinReader::from_mapped_range(Arc::clone(backing), start, end)
            else {
                return (FxHashMap::default(), FxHashMap::default());
            };
            let parse = (|| -> Option<(FxHashMap<String, u32>, FxHashMap<String, MatCacheEntry>)> {
                let n_vtf = r.read_u32()? as usize;
                let mut vtf_cache = FxHashMap::with_capacity_and_hasher(n_vtf, Default::default());
                for _ in 0..n_vtf {
                    let k = r.read_string()?;
                    let v = r.read_u32()?;
                    vtf_cache.insert(k, v);
                }
                let n_mat = r.read_u32()? as usize;
                let mut mat_cache = FxHashMap::with_capacity_and_hasher(n_mat, Default::default());
                for _ in 0..n_mat {
                    let k = r.read_string()?;
                    let t = r.read_u32()?;
                    let fl = r.read_u32()?;
                    let pass = u8_to_blend_pass(r.read_u8()?)?;
                    mat_cache.insert(k, (t, fl, pass));
                }
                if !r.is_eof() {
                    return None;
                }
                Some((vtf_cache, mat_cache))
            })();
            parse.unwrap_or_else(|| (FxHashMap::default(), FxHashMap::default()))
        })
    }
}

/// Session-cached base pack of all 9 animated TF2 classes + bodyparts + stock primary weapons + fallback rocket.
/// Built ONCE per `tf_dir` across all CPU cores, then cloned in ~1.5 ms on every subsequent demo load!
struct BaseModelCache {
    vertices: crate::cache::PodBuf<ModelVertex>,
    indices: crate::cache::PodBuf<u32>,
    textures: Vec<Arc<DecodedVtf>>,
    cubemaps: Vec<Arc<DecodedCubemap>>,
    materials: crate::cache::PodBuf<GpuModelMaterial>,
    caches: LazyBaseCaches,
    class_meshes: [[MeshSlice; 4]; 10],
    class_bodyparts: [Vec<BodyPartSlices>; 10],
    class_hitboxes: [Vec<MdlHitbox>; 10],
    class_anims: [Option<Arc<ClassAnimSet>>; 10],
    class_ragdolls: [Option<Arc<RagdollRig>>; 10],
    class_gibs: [Vec<GibPieceMesh>; 10],
    burn_detail_tex_id: u32,
    burn_detail_meta: u32,
    invuln_mat_ids: [u16; 2],
    gold_mat_id: u16,
    ice_mat_id: u16,
    special_mat_assets: SpecialMatAssets,
    invuln_overlay_normal: Option<Arc<DecodedVtf>>,
    invuln_overlay_tint: Option<Arc<DecodedVtf>>,
    class_default_weapons: [Option<WeaponMesh>; 10],
    item_schema: Arc<ItemSchema>,
    paintkit_catalog: Arc<PaintKitCatalog>,
    rocket_mesh: MeshSlice,
    char_fast_idx: CharFastIndex,
}

impl BaseModelCache {
    fn get_or_build(tf_dir: &Path) -> Arc<Self> {
        static CACHE: OnceLock<Mutex<HashMap<PathBuf, Arc<OnceLock<Arc<BaseModelCache>>>>>> =
            OnceLock::new();
        let map = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
        let cell = {
            let mut guard = map.lock().unwrap();
            Arc::clone(
                guard
                    .entry(tf_dir.to_path_buf())
                    .or_insert_with(|| Arc::new(OnceLock::new())),
            )
        };
        Arc::clone(cell.get_or_init(|| {
            let cache_key = if crate::cache::enabled() {
                let fp = crate::cache::tf_dir_fingerprint(tf_dir);
                crate::cache::cache_path("base", fp, "dfbase").map(|p| (p, fp))
            } else {
                None
            };
            if let Some((ref cpath, fp)) = cache_key {
                let t_hit = std::time::Instant::now();
                if let Some(cached) = Self::load_cached(cpath, fp, tf_dir) {
                    crate::prof::mark("models.base.cache_hit", t_hit);
                    return Arc::new(cached);
                }
            }
            let built = Arc::new(Self::build(tf_dir));
            if let Some((cpath, fp)) = cache_key {
                if !built.vertices.is_empty() {
                    let save_arc = Arc::clone(&built);
                    let save_key = cpath.clone();
                    crate::cache::enqueue_bg_save(save_key, move || {
                        save_arc.save_cached(&cpath, fp);
                    });
                }
            }
            built
        }))
    }

    fn build(tf_dir: &Path) -> Self {
        let _mod_worker_guard = crate::sched::restrict_worker_live();
        let t_base = std::time::Instant::now();
        // Launch `items_game.txt` (8.1 MiB) asynchronously BEFORE `AssetStore::open_tf2` so it
        // overlaps 100% with VPK open + Stage A/A2/B/C and NEVER stalls the Stage A barrier!
        let tf_dir_schema = tf_dir.to_path_buf();
        let item_schema_handle = std::thread::spawn(move || {
            let _g = crate::sched::restrict_worker_live();
            let t = std::time::Instant::now();
            let schema = Arc::new(ItemSchema::load_from_tf_dir(&tf_dir_schema));
            crate::prof::mark("models.base.item_schema", t);
            schema
        });
        let assets = AssetStore::open_tf2(tf_dir, None);
        if assets.is_empty() {
            let _ = item_schema_handle.join();
            return Self::empty();
        }
        let n_threads = model_worker_threads();

        // Stage A: Parse all 9 classes + 9 ClassAnimSets + 9 stock weapons + 1 rocket IN PARALLEL!
        enum BaseJob {
            Class(usize, &'static str),
            StockWeap(usize, &'static str),
            Rocket,
            PaintKitCatalog,
        }

        struct ClassLoaded {
            parsed: ParsedMdl,
            anim: Option<ClassAnimSet>,
            ragdoll: Option<RagdollRig>,
            /// Resolved material paths for `parsed.submeshes` for skins [0=RED, 1=BLU, 2=RED invuln, 3=BLU invuln].
            main_mats: [Vec<Option<String>>; 4],
            /// Resolved material paths for `bp.variants[v]` for skins [0=RED, 1=BLU, 2=RED invuln, 3=BLU invuln].
            bp_mats: Vec<Vec<[Vec<Option<String>>; 4]>>,
        }

        struct WeaponLoaded {
            parsed: ParsedMdl,
            skin_mats: [Vec<Option<String>>; 2],
            has_skin1: bool,
            path: &'static str,
        }

        struct RocketLoaded {
            parsed: ParsedMdl,
            skin0_mats: Vec<Option<String>>,
        }

        let mut jobs: Vec<BaseJob> = Vec::with_capacity(20);
        jobs.push(BaseJob::PaintKitCatalog);
        for &(cls_id, slug, _) in &CLASS_INFO {
            jobs.push(BaseJob::Class(cls_id, slug));
        }
        for &(cls_id, _, weap_path) in &CLASS_INFO {
            jobs.push(BaseJob::StockWeap(cls_id, weap_path));
        }
        jobs.push(BaseJob::Rocket);

        let class_out: [Mutex<Option<ClassLoaded>>; 10] = std::array::from_fn(|_| Mutex::new(None));
        let weap_out: [Mutex<Option<WeaponLoaded>>; 10] = std::array::from_fn(|_| Mutex::new(None));
        let rocket_out: Mutex<Option<RocketLoaded>> = Mutex::new(None);
        let pk_out: Mutex<Option<PaintKitCatalog>> = Mutex::new(None);
        let next_job = AtomicUsize::new(0);

        std::thread::scope(|s| {
            let assets_ref = &assets;
            let jobs_ref = &jobs;
            let class_out_ref = &class_out;
            let weap_out_ref = &weap_out;
            let rocket_out_ref = &rocket_out;
            let pk_out_ref = &pk_out;
            let next_ref = &next_job;
            let workers = n_threads.min(jobs_ref.len()).max(1);
            for _ in 0..workers {
                s.spawn(move || loop {
                    let ji = next_ref.fetch_add(1, Ordering::Relaxed);
                    if ji >= jobs_ref.len() {
                        break;
                    }
                    match jobs_ref[ji] {
                        BaseJob::Class(cls_id, slug) => {
                            let mdl_path = format!("models/player/{slug}.mdl");
                            let Some(mut parsed) = load_mdl(assets_ref, &mdl_path) else {
                                continue;
                            };
                            let anim =
                                ClassAnimSet::load(assets_ref, slug, parsed.bones.clone());
                            let ragdoll = anim.as_ref().and_then(|a| {
                                let phy = assets_ref.read_file(&format!("models/player/{slug}.phy"))?;
                                RagdollRig::parse(&phy, a)
                            });
                            if anim.is_none() {
                                parsed.convert_maya_yup_to_source_zup();
                            }
                            let main_mats = [
                                resolve_submesh_mats(assets_ref, &parsed, &parsed.submeshes, 0),
                                resolve_submesh_mats(assets_ref, &parsed, &parsed.submeshes, 1),
                                resolve_submesh_mats(assets_ref, &parsed, &parsed.submeshes, 2),
                                resolve_submesh_mats(assets_ref, &parsed, &parsed.submeshes, 3),
                            ];
                            let mut bp_mats = Vec::with_capacity(parsed.bodyparts.len());
                            for bp in &parsed.bodyparts {
                                let mut var_mats = Vec::with_capacity(bp.variants.len());
                                for var_subs in &bp.variants {
                                    if var_subs.is_empty() {
                                        var_mats.push([
                                            Vec::new(),
                                            Vec::new(),
                                            Vec::new(),
                                            Vec::new(),
                                        ]);
                                    } else {
                                        var_mats.push([
                                            resolve_submesh_mats(assets_ref, &parsed, var_subs, 0),
                                            resolve_submesh_mats(assets_ref, &parsed, var_subs, 1),
                                            resolve_submesh_mats(assets_ref, &parsed, var_subs, 2),
                                            resolve_submesh_mats(assets_ref, &parsed, var_subs, 3),
                                        ]);
                                    }
                                }
                                bp_mats.push(var_mats);
                            }
                            *class_out_ref[cls_id].lock().unwrap() = Some(ClassLoaded {
                                parsed,
                                anim,
                                ragdoll,
                                main_mats,
                                bp_mats,
                            });
                        }
                        BaseJob::StockWeap(cls_id, path) => {
                            let Some(parsed) = load_mdl(assets_ref, path) else {
                                continue;
                            };
                            let has_skin1 = parsed.num_skinfamilies > 1;
                            let s0 = resolve_submesh_mats(assets_ref, &parsed, &parsed.submeshes, 0);
                            let s1 = if has_skin1 {
                                resolve_submesh_mats(assets_ref, &parsed, &parsed.submeshes, 1)
                            } else {
                                Vec::new()
                            };
                            *weap_out_ref[cls_id].lock().unwrap() = Some(WeaponLoaded {
                                parsed,
                                skin_mats: [s0, s1],
                                has_skin1,
                                path,
                            });
                        }
                        BaseJob::PaintKitCatalog => {
                            let t = std::time::Instant::now();
                            *pk_out_ref.lock().unwrap() =
                                Some(PaintKitCatalog::load_from_tf_dir(tf_dir));
                            crate::prof::mark("models.base.paintkit_cat", t);
                        }
                        BaseJob::Rocket => {
                            if let Some(mut rocket) =
                                load_mdl(assets_ref, "models/weapons/w_models/w_rocket.mdl")
                            {
                                rotate_y_forward_to_x(&mut rocket);
                                let skin0_mats = resolve_submesh_mats(
                                    assets_ref,
                                    &rocket,
                                    &rocket.submeshes,
                                    0,
                                );
                                *rocket_out_ref.lock().unwrap() = Some(RocketLoaded {
                                    parsed: rocket,
                                    skin0_mats,
                                });
                            }
                        }
                    }
                });
            }
        });

        let mut classes: [Option<ClassLoaded>; 10] =
            std::array::from_fn(|i| class_out[i].lock().unwrap().take());
        let mut stock_weaps: [Option<WeaponLoaded>; 10] =
            std::array::from_fn(|i| weap_out[i].lock().unwrap().take());
        let rocket_loaded = rocket_out.into_inner().unwrap();
        let paintkit_catalog = Arc::new(pk_out.into_inner().unwrap().unwrap_or_default());

        // Stage A2: Deduplicate & load all player gib models referenced by class `.phy` `break` blocks IN PARALLEL!
        struct GibLoaded {
            parsed: ParsedMdl,
            proxy: GibPieceProxy,
            skin_mats: [Vec<Option<String>>; 2],
            has_skin1: bool,
        }
        let mut unique_gib_paths: Vec<String> = Vec::with_capacity(72);
        let mut gib_path_idx: FxHashMap<String, usize> = FxHashMap::default();
        for &(cls_id, _, _) in &CLASS_INFO {
            if let Some(ref c) = classes[cls_id] {
                if let Some(ref rig) = c.ragdoll {
                    for g in &rig.gib_specs {
                        if !gib_path_idx.contains_key(&g.model_path) {
                            let idx = unique_gib_paths.len();
                            gib_path_idx.insert(g.model_path.clone(), idx);
                            unique_gib_paths.push(g.model_path.clone());
                        }
                    }
                }
            }
        }
        let gibs_out: Vec<Mutex<Option<GibLoaded>>> =
            (0..unique_gib_paths.len()).map(|_| Mutex::new(None)).collect();
        if !unique_gib_paths.is_empty() {
            let next_gib = AtomicUsize::new(0);
            std::thread::scope(|s| {
                let assets_ref = &assets;
                let paths_ref = &unique_gib_paths;
                let out_ref = &gibs_out;
                let next_ref = &next_gib;
                let workers = n_threads.min(paths_ref.len()).max(1);
                for _ in 0..workers {
                    s.spawn(move || loop {
                        let gi = next_ref.fetch_add(1, Ordering::Relaxed);
                        if gi >= paths_ref.len() {
                            break;
                        }
                        let gpath = &paths_ref[gi];
                        let Some(mut parsed) = load_mdl(assets_ref, gpath) else {
                            continue;
                        };
                        if let PropPose::StaticBake(skins) =
                            PropAnimSet::load_pose(assets_ref, gpath, parsed.bones.clone())
                        {
                            parsed.bake_bone_skin(&skins);
                        }
                        let stem = gpath.strip_suffix(".mdl").unwrap_or(gpath);
                        let (mass_kg, damping, rotdamping) = assets_ref
                            .read_file(&format!("{stem}.phy"))
                            .and_then(|b| parse_phy_gib_props(&b))
                            .unwrap_or((2.5, 0.0, 0.5));
                        let v_pts: Vec<[f32; 3]> =
                            parsed.vertices.iter().map(|v| v.pos).collect();
                        let proxy = fit_gib_piece_proxy(&v_pts, mass_kg, damping, rotdamping);
                        // Recenter baked gib vertices around `proxy.com_local` so rigid-body XPBD
                        // renders each gib with `model_mat = quat_pos_to_mat4(q, x)` and 0 bone slots!
                        let com = proxy.com_local;
                        for v in &mut parsed.vertices {
                            v.pos[0] -= com[0];
                            v.pos[1] -= com[1];
                            v.pos[2] -= com[2];
                        }
                        let has_skin1 = parsed.num_skinfamilies > 1;
                        let s0 = resolve_submesh_mats(assets_ref, &parsed, &parsed.submeshes, 0);
                        let s1 = if has_skin1 {
                            resolve_submesh_mats(assets_ref, &parsed, &parsed.submeshes, 1)
                        } else {
                            Vec::new()
                        };
                        *out_ref[gi].lock().unwrap() = Some(GibLoaded {
                            parsed,
                            proxy,
                            skin_mats: [s0, s1],
                            has_skin1,
                        });
                    });
                }
            });
        }
        let mut gibs_loaded: Vec<Option<GibLoaded>> =
            gibs_out.into_iter().map(|m| m.into_inner().unwrap()).collect();

        crate::prof::mark("models.base_stageA_mdls_anims", t_base);
        let t_base_b = std::time::Instant::now();
        // Stage B: Collect all unique material paths in deterministic order & resolve VMTs + VTFs IN PARALLEL!
        let stock_cache = StockAssetCache::for_tf_dir(tf_dir);
        let mut unique_mats: Vec<String> = Vec::with_capacity(128);
        let mut seen_mats: FxHashSet<String> = FxHashSet::default();
        seen_mats.reserve(128);
        let mut add_mats = |list: &[Option<String>]| {
            for mp in list.iter().flatten() {
                if seen_mats.insert(mp.clone()) {
                    unique_mats.push(mp.clone());
                }
            }
        };
        for &(cls_id, _, _) in &CLASS_INFO {
            if let Some(ref c) = classes[cls_id] {
                for skin_i in 0..4 {
                    add_mats(&c.main_mats[skin_i]);
                }
                for bp in &c.bp_mats {
                    for vm in bp {
                        for skin_i in 0..4 {
                            add_mats(&vm[skin_i]);
                        }
                    }
                }
            }
            if let Some(ref w) = stock_weaps[cls_id] {
                add_mats(&w.skin_mats[0]);
                add_mats(&w.skin_mats[1]);
            }
        }
        if let Some(ref r) = rocket_loaded {
            add_mats(&r.skin0_mats);
        }
        for g in gibs_loaded.iter().flatten() {
            add_mats(&g.skin_mats[0]);
            if g.has_skin1 {
                add_mats(&g.skin_mats[1]);
            }
        }
        // Always include Valve's `ForcedMaterialOverride` Ubercharge & Gold/Ice statue materials!
        for special_mat in [
            "models/effects/invulnfx_red",
            "models/effects/invulnfx_blue",
            "models/player/shared/gold_player",
            "models/player/shared/ice_player",
        ] {
            if seen_mats.insert(special_mat.to_string()) {
                unique_mats.push(special_mat.to_string());
            }
        }

        let mut textures = vec![Arc::new(DecodedVtf::solid_rgba8(4, 4, vec![255u8; 4 * 4 * 4], true))];
        let mut cubemaps: Vec<Arc<DecodedCubemap>> = vec![Arc::new(fallback_char_cubemap())];

        // Decode all 6 standalone special textures/cubemaps IN PARALLEL (sharing `firelayeredslowtiled512.vtf`
        // with `ParticleBank` via process-wide cache so it is never decoded twice!).
        let mut burn_atlas_res: Option<(Arc<DecodedVtf>, u32)> = None;
        let mut water_atlas_res: Option<(Arc<DecodedVtf>, u32)> = None;
        let mut invun_red_res: Option<Arc<DecodedCubemap>> = None;
        let mut cubemapper_res: Option<Arc<DecodedCubemap>> = None;
        let mut invuln_overlay_normal: Option<Arc<DecodedVtf>> = None;
        let mut invuln_overlay_tint: Option<Arc<DecodedVtf>> = None;
        std::thread::scope(|s| {
            let a = &assets;
            let t0 = s.spawn(move || shared_fire_layered_atlas(tf_dir, a));
            let t1 = s.spawn(move || {
                a.read_file("materials/water/tfwater001_normal.vtf")
                    .and_then(|raw| decode_vtf_animated_atlas(&raw, false, 2))
                    .map(|atlas| {
                        let meta = (atlas.frame_count & 0xFF) | ((atlas.cols & 0xFF) << 8);
                        (Arc::new(atlas.vtf), meta)
                    })
            });
            let t2 = s.spawn(move || {
                a.read_file("materials/effects/invun_red.vtf")
                    .and_then(|raw| decode_vtf_cubemap(&raw))
                    .map(Arc::new)
            });
            let t3 = s.spawn(move || {
                a.read_file("materials/effects/cubemapper.vtf")
                    .and_then(|raw| decode_vtf_cubemap(&raw))
                    .map(Arc::new)
            });
            let t4 = s.spawn(move || {
                a.read_file("materials/effects/invuln_overlay_normal.vtf")
                    .and_then(|raw| decode_vtf_linear(&raw))
                    .map(Arc::new)
            });
            let t5 = s.spawn(move || {
                a.read_file("materials/effects/invulnoverlay/invuln_overlay.vtf")
                    .and_then(|raw| decode_vtf(&raw))
                    .map(Arc::new)
            });
            burn_atlas_res = t0.join().ok().flatten();
            water_atlas_res = t1.join().ok().flatten();
            invun_red_res = t2.join().ok().flatten();
            cubemapper_res = t3.join().ok().flatten();
            invuln_overlay_normal = t4.join().ok().flatten();
            invuln_overlay_tint = t5.join().ok().flatten();
        });

        let (burn_detail_tex_id, burn_detail_meta) = burn_atlas_res
            .map(|(vtf, meta)| {
                let id = textures.len() as u32;
                textures.push(vtf);
                (id, meta)
            })
            .unwrap_or((0, 0));
        let (water_bump_tex_id, water_bump_meta) = water_atlas_res
            .map(|(vtf, meta)| {
                let id = textures.len() as u32;
                textures.push(vtf);
                (id, meta)
            })
            .unwrap_or((0, 0));
        let invun_red_cm_slot = invun_red_res
            .map(|cm| {
                let slot = cubemaps.len() as u32;
                cubemaps.push(cm);
                slot
            })
            .unwrap_or(0);
        let cubemapper_cm_slot = cubemapper_res
            .map(|cm| {
                let slot = cubemaps.len() as u32;
                cubemaps.push(cm);
                slot
            })
            .unwrap_or(0);

        let special_mat_assets = SpecialMatAssets {
            water_bump_tex_id,
            water_bump_meta,
            invun_red_cm_slot,
            cubemapper_cm_slot,
        };

        let mut materials = vec![GpuModelMaterial::default()];
        let mut vtf_cache: FxHashMap<String, u32> = FxHashMap::default();
        vtf_cache.reserve(192);
        let mut mat_cache: FxHashMap<String, MatCacheEntry> = FxHashMap::default();
        mat_cache.reserve(192);

        resolve_and_load_materials_parallel(
            &assets,
            &stock_cache,
            &unique_mats,
            special_mat_assets,
            &mut textures,
            0,
            &mut materials,
            &mut vtf_cache,
            &mut mat_cache,
            n_threads,
            None,
        );

        let invuln_mat_ids = [
            mat_cache
                .get("models/effects/invulnfx_red")
                .map(|&(_, flags, _)| (flags >> 16) as u16)
                .unwrap_or(0),
            mat_cache
                .get("models/effects/invulnfx_blue")
                .map(|&(_, flags, _)| (flags >> 16) as u16)
                .unwrap_or(0),
        ];
        let gold_mat_id = mat_cache
            .get("models/player/shared/gold_player")
            .map(|&(_, flags, _)| (flags >> 16) as u16)
            .unwrap_or(0);
        let ice_mat_id = mat_cache
            .get("models/player/shared/ice_player")
            .map(|&(_, flags, _)| (flags >> 16) as u16)
            .unwrap_or(0);

        crate::prof::mark("models.base_stageB_mats_vtfs", t_base_b);
        let t_base_c = std::time::Instant::now();
        // Stage C: Pack vertices/indices cleanly with ZERO duplicate class default-variant packing!
        // `parsed.submeshes` is the exact concatenation of `bp.variants[0]` across bodyparts, so
        // packing `bp[0..K].variants[0]` contiguously per skin slot serves BOTH `class_meshes[cls][skin]`
        // and `class_bodyparts[cls][bpi].variants[0][skin]` in a single pass (~2x smaller & faster!).
        let mut vertices: Vec<ModelVertex> = Vec::with_capacity(90_000);
        let mut indices: Vec<u32> = Vec::with_capacity(280_000);
        let mut remap = ModelRemapScratch::new();
        let mut class_meshes = [[MeshSlice::default(); 4]; 10];
        let mut class_bodyparts: [Vec<BodyPartSlices>; 10] = std::array::from_fn(|_| Vec::new());
        let mut class_hitboxes: [Vec<MdlHitbox>; 10] = std::array::from_fn(|_| Vec::new());
        let mut class_anims: [Option<Arc<ClassAnimSet>>; 10] = std::array::from_fn(|_| None);
        let mut class_ragdolls: [Option<Arc<RagdollRig>>; 10] = std::array::from_fn(|_| None);
        let mut class_gibs: [Vec<GibPieceMesh>; 10] = std::array::from_fn(|_| Vec::new());
        let mut class_default_weapons: [Option<WeaponMesh>; 10] = std::array::from_fn(|_| None);
        let mut rocket_mesh = MeshSlice::default();

        for &(cls_id, _, _) in &CLASS_INFO {
            if let Some(c) = classes[cls_id].take() {
                class_anims[cls_id] = c.anim.map(Arc::new);
                class_ragdolls[cls_id] = c.ragdoll.map(Arc::new);
                class_hitboxes[cls_id] = c.parsed.hitboxes.clone();
                let mut bp_slices: Vec<BodyPartSlices> = c
                    .parsed
                    .bodyparts
                    .iter()
                    .map(|bp| BodyPartSlices {
                        base: bp.base,
                        hide_bit: player_bodygroup_bit(&bp.name),
                        variants: vec![[MeshSlice::default(); 4]; bp.variants.len()],
                    })
                    .collect();

                // Pack default variant (`vi == 0`) contiguously across all bodyparts per skin slot
                // so `class_meshes[cls_id][skin_slot]` spans them directly without duplicating geometry!
                if !bp_slices.is_empty() {
                    for skin_slot in 0..4 {
                        let cls_first = indices.len() as u32;
                        for (bpi, bp) in c.parsed.bodyparts.iter().enumerate() {
                            if let Some(var_subs) = bp.variants.first() {
                                if !var_subs.is_empty() {
                                    let sl = append_submeshes_preresolved(
                                        &c.parsed,
                                        var_subs,
                                        &c.bp_mats[bpi][0][skin_slot],
                                        &mat_cache,
                                        &mut vertices,
                                        &mut indices,
                                        &mut remap,
                                    );
                                    bp_slices[bpi].variants[0][skin_slot] = sl;
                                }
                            }
                        }
                        class_meshes[cls_id][skin_slot] = MeshSlice {
                            first_index: cls_first,
                            index_count: (indices.len() as u32) - cls_first,
                        };
                    }
                    // Pack alternate bodypart variants (`vi >= 1`)
                    for (bpi, bp) in c.parsed.bodyparts.iter().enumerate() {
                        for (vi, var_subs) in bp.variants.iter().enumerate().skip(1) {
                            if !var_subs.is_empty() {
                                for skin_slot in 0..4 {
                                    bp_slices[bpi].variants[vi][skin_slot] =
                                        append_submeshes_preresolved(
                                            &c.parsed,
                                            var_subs,
                                            &c.bp_mats[bpi][vi][skin_slot],
                                            &mat_cache,
                                            &mut vertices,
                                            &mut indices,
                                            &mut remap,
                                        );
                                }
                            }
                        }
                    }
                } else {
                    for skin_slot in 0..4 {
                        class_meshes[cls_id][skin_slot] = append_submeshes_preresolved(
                            &c.parsed,
                            &c.parsed.submeshes,
                            &c.main_mats[skin_slot],
                            &mat_cache,
                            &mut vertices,
                            &mut indices,
                            &mut remap,
                        );
                    }
                }
                class_bodyparts[cls_id] = bp_slices;
            }
            if let Some(w) = stock_weaps[cls_id].take() {
                if let Some(wm) = pack_weapon_mesh(
                    w.parsed,
                    w.path,
                    &w.skin_mats,
                    w.has_skin1,
                    &mat_cache,
                    &mut vertices,
                    &mut indices,
                    &mut remap,
                ) {
                    class_default_weapons[cls_id] = Some(wm);
                }
            }
        }
        if let Some(r) = rocket_loaded {
            rocket_mesh = append_submeshes_preresolved(
                &r.parsed,
                &r.parsed.submeshes,
                &r.skin0_mats,
                &mat_cache,
                &mut vertices,
                &mut indices,
                &mut remap,
            );
        }
        // Pack each unique player gib once (deduplicating skin 1 when identical to skin 0)
        let mut packed_unique_gibs: Vec<Option<([MeshSlice; 2], GibPieceProxy)>> =
            Vec::with_capacity(gibs_loaded.len());
        for g_opt in gibs_loaded.iter_mut() {
            if let Some(g) = g_opt.take() {
                let sl0 = append_submeshes_preresolved(
                    &g.parsed,
                    &g.parsed.submeshes,
                    &g.skin_mats[0],
                    &mat_cache,
                    &mut vertices,
                    &mut indices,
                    &mut remap,
                );
                let sl1 = if g.has_skin1 && g.skin_mats[1] != g.skin_mats[0] {
                    append_submeshes_preresolved(
                        &g.parsed,
                        &g.parsed.submeshes,
                        &g.skin_mats[1],
                        &mat_cache,
                        &mut vertices,
                        &mut indices,
                        &mut remap,
                    )
                } else {
                    sl0
                };
                packed_unique_gibs.push(Some(([sl0, sl1], g.proxy)));
            } else {
                packed_unique_gibs.push(None);
            }
        }
        for &(cls_id, _, _) in &CLASS_INFO {
            if let Some(ref rig) = class_ragdolls[cls_id] {
                let mut list = Vec::with_capacity(rig.gib_specs.len());
                for spec in &rig.gib_specs {
                    if let Some(&ui) = gib_path_idx.get(&spec.model_path) {
                        if let Some((skins, proxy)) = packed_unique_gibs[ui] {
                            if skins[0].index_count > 0 {
                                list.push(GibPieceMesh {
                                    skins,
                                    proxy,
                                    fade_time: spec.fade_time,
                                    is_head: spec.is_head,
                                });
                            }
                        }
                    }
                }
                class_gibs[cls_id] = list;
            }
        }

        let item_schema = item_schema_handle
            .join()
            .unwrap_or_else(|_| Arc::new(ItemSchema::default()));
        let char_fast_idx = CharFastIndex::build(&vertices, &indices, &materials);
        crate::prof::mark("models.base_stageC_pack", t_base_c);
        Self {
            vertices: crate::cache::PodBuf::Vec(vertices),
            indices: crate::cache::PodBuf::Vec(indices),
            textures,
            cubemaps,
            materials: crate::cache::PodBuf::Vec(materials),
            caches: LazyBaseCaches::eager(vtf_cache, mat_cache),
            class_meshes,
            class_bodyparts,
            class_hitboxes,
            class_anims,
            class_ragdolls,
            class_gibs,
            burn_detail_tex_id,
            burn_detail_meta,
            invuln_mat_ids,
            gold_mat_id,
            ice_mat_id,
            special_mat_assets,
            invuln_overlay_normal,
            invuln_overlay_tint,
            class_default_weapons,
            item_schema,
            paintkit_catalog,
            rocket_mesh,
            char_fast_idx,
        }
    }

    fn empty() -> Self {
        Self {
            vertices: crate::cache::PodBuf::new(),
            indices: crate::cache::PodBuf::new(),
            textures: vec![Arc::new(DecodedVtf::solid_rgba8(4, 4, vec![255u8; 4 * 4 * 4], true))],
            cubemaps: vec![Arc::new(fallback_char_cubemap())],
            materials: crate::cache::PodBuf::Vec(vec![GpuModelMaterial::default()]),
            caches: LazyBaseCaches::eager(FxHashMap::default(), FxHashMap::default()),
            class_meshes: [[MeshSlice::default(); 4]; 10],
            class_bodyparts: std::array::from_fn(|_| Vec::new()),
            class_hitboxes: std::array::from_fn(|_| Vec::new()),
            class_anims: std::array::from_fn(|_| None),
            class_ragdolls: std::array::from_fn(|_| None),
            class_gibs: std::array::from_fn(|_| Vec::new()),
            burn_detail_tex_id: 0,
            burn_detail_meta: 0,
            invuln_mat_ids: [0, 0],
            gold_mat_id: 0,
            ice_mat_id: 0,
            special_mat_assets: SpecialMatAssets::default(),
            invuln_overlay_normal: None,
            invuln_overlay_tint: None,
            class_default_weapons: std::array::from_fn(|_| None),
            item_schema: Arc::new(ItemSchema::default()),
            paintkit_catalog: Arc::new(PaintKitCatalog::default()),
            rocket_mesh: MeshSlice::default(),
            char_fast_idx: CharFastIndex::default(),
        }
    }

    fn base_geo_fp(&self) -> u64 {
        let mut h = crate::cache::Hasher64::new();
        h.write_u64(self.vertices.len() as u64);
        h.write_u64(self.indices.len() as u64);
        h.write_u64(self.materials.len() as u64);
        h.write_u64(self.textures.len() as u64);
        for cid in 1..=9 {
            h.write_u32(self.class_meshes[cid][0].first_index);
            h.write_u32(self.class_meshes[cid][0].index_count);
        }
        h.write_u32(self.rocket_mesh.first_index);
        h.write_u32(self.rocket_mesh.index_count);
        h.finish()
    }

    /// Zero-copy pack shell for `dmod` warm-cache hits: shares base `PodBuf` geometry by `Arc`
    /// refcount bump + supplies mmapped delta `PodBuf` geometry & delta textures directly!
    fn clone_into_pack_shell(
        &self,
        delta_vertices: crate::cache::PodBuf<ModelVertex>,
        delta_indices: crate::cache::PodBuf<u32>,
        delta_materials: crate::cache::PodBuf<GpuModelMaterial>,
        delta_textures: Vec<Arc<DecodedVtf>>,
        char_fast_idx: CharFastIndex,
    ) -> ClassModelPack {
        let mut textures = Vec::with_capacity(self.textures.len() + delta_textures.len());
        textures.extend(self.textures.iter().cloned());
        textures.extend(delta_textures);
        ClassModelPack {
            base_vertices: self.vertices.clone(),
            base_indices: self.indices.clone(),
            base_materials: self.materials.clone(),
            base_geo_fp: self.base_geo_fp(),
            vertices: delta_vertices,
            indices: delta_indices,
            textures,
            cubemaps: self.cubemaps.clone(),
            materials: delta_materials,
            char_fast_idx,
            class_meshes: self.class_meshes,
            class_bodyparts: self.class_bodyparts.clone(),
            class_hitboxes: self.class_hitboxes.clone(),
            class_anims: self.class_anims.clone(),
            class_ragdolls: self.class_ragdolls.clone(),
            class_gibs: self.class_gibs.clone(),
            burn_detail_tex_id: self.burn_detail_tex_id,
            burn_detail_meta: self.burn_detail_meta,
            invuln_mat_ids: self.invuln_mat_ids,
            gold_mat_id: self.gold_mat_id,
            ice_mat_id: self.ice_mat_id,
            special_mat_assets: self.special_mat_assets,
            invuln_overlay_normal: self.invuln_overlay_normal.clone(),
            invuln_overlay_tint: self.invuln_overlay_tint.clone(),
            viewmodel_arms_by_class: std::array::from_fn(|_| None),
            precache_vm_arms: FxHashMap::default(),
            class_default_weapons: self.class_default_weapons.clone(),
            precache_weapons: FxHashMap::default(),
            precache_wearables: FxHashMap::default(),
            precache_props: FxHashMap::default(),
            path_props: FxHashMap::default(),
            item_schema: Arc::clone(&self.item_schema),
            paintkit_catalog: Arc::clone(&self.paintkit_catalog),
            weapon_attachments: FxHashMap::default(),
            weapon_extra_skins: FxHashMap::default(),
            paintkit_weapons: FxHashMap::default(),
            rocket_mesh: self.rocket_mesh,
            base_tex_count: self.textures.len(),
            loaded_dynamic_models: 0,
            loaded_wearables: 0,
        }
    }

    fn clone_into_pack(
        &self,
    ) -> (
        ClassModelPack,
        FxHashMap<String, u32>,
        FxHashMap<String, MatCacheEntry>,
    ) {
        let pack = ClassModelPack {
            base_vertices: self.vertices.clone(),
            base_indices: self.indices.clone(),
            base_materials: self.materials.clone(),
            base_geo_fp: self.base_geo_fp(),
            vertices: crate::cache::PodBuf::new(),
            indices: crate::cache::PodBuf::new(),
            textures: self.textures.clone(),
            cubemaps: self.cubemaps.clone(),
            materials: crate::cache::PodBuf::new(),
            char_fast_idx: self.char_fast_idx.clone(),
            class_meshes: self.class_meshes,
            class_bodyparts: self.class_bodyparts.clone(),
            class_hitboxes: self.class_hitboxes.clone(),
            class_anims: self.class_anims.clone(),
            class_ragdolls: self.class_ragdolls.clone(),
            class_gibs: self.class_gibs.clone(),
            burn_detail_tex_id: self.burn_detail_tex_id,
            burn_detail_meta: self.burn_detail_meta,
            invuln_mat_ids: self.invuln_mat_ids,
            gold_mat_id: self.gold_mat_id,
            ice_mat_id: self.ice_mat_id,
            special_mat_assets: self.special_mat_assets,
            invuln_overlay_normal: self.invuln_overlay_normal.clone(),
            invuln_overlay_tint: self.invuln_overlay_tint.clone(),
            viewmodel_arms_by_class: std::array::from_fn(|_| None),
            precache_vm_arms: FxHashMap::default(),
            class_default_weapons: self.class_default_weapons.clone(),
            precache_weapons: FxHashMap::default(),
            precache_wearables: FxHashMap::default(),
            precache_props: FxHashMap::default(),
            path_props: FxHashMap::default(),
            item_schema: Arc::clone(&self.item_schema),
            paintkit_catalog: Arc::clone(&self.paintkit_catalog),
            weapon_attachments: FxHashMap::default(),
            weapon_extra_skins: FxHashMap::default(),
            paintkit_weapons: FxHashMap::default(),
            rocket_mesh: self.rocket_mesh,
            base_tex_count: self.textures.len(),
            loaded_dynamic_models: 0,
            loaded_wearables: 0,
        };
        let (vtf_cache, mat_cache) = self.caches.get();
        (pack, vtf_cache.clone(), mat_cache.clone())
    }
}

impl ClassModelPack {
    pub fn empty() -> Self {
        Self {
            base_vertices: crate::cache::PodBuf::new(),
            base_indices: crate::cache::PodBuf::new(),
            base_materials: crate::cache::PodBuf::Vec(vec![GpuModelMaterial::default()]),
            base_geo_fp: 0,
            vertices: crate::cache::PodBuf::new(),
            indices: crate::cache::PodBuf::new(),
            textures: vec![Arc::new(DecodedVtf::solid_rgba8(
                4,
                4,
                vec![255u8; 4 * 4 * 4],
                true,
            ))],
            cubemaps: vec![Arc::new(fallback_char_cubemap())],
            materials: crate::cache::PodBuf::new(),
            char_fast_idx: CharFastIndex::default(),
            class_meshes: [[MeshSlice::default(); 4]; 10],
            class_bodyparts: std::array::from_fn(|_| Vec::new()),
            class_hitboxes: std::array::from_fn(|_| Vec::new()),
            class_anims: std::array::from_fn(|_| None),
            class_ragdolls: std::array::from_fn(|_| None),
            class_gibs: std::array::from_fn(|_| Vec::new()),
            burn_detail_tex_id: 0,
            burn_detail_meta: 0,
            invuln_mat_ids: [0, 0],
            gold_mat_id: 0,
            ice_mat_id: 0,
            special_mat_assets: SpecialMatAssets::default(),
            invuln_overlay_normal: None,
            invuln_overlay_tint: None,
            viewmodel_arms_by_class: std::array::from_fn(|_| None),
            precache_vm_arms: FxHashMap::default(),
            class_default_weapons: std::array::from_fn(|_| None),
            precache_weapons: FxHashMap::default(),
            precache_wearables: FxHashMap::default(),
            precache_props: FxHashMap::default(),
            path_props: FxHashMap::default(),
            item_schema: Arc::new(ItemSchema::default()),
            paintkit_catalog: Arc::new(PaintKitCatalog::default()),
            weapon_attachments: FxHashMap::default(),
            weapon_extra_skins: FxHashMap::default(),
            paintkit_weapons: FxHashMap::default(),
            rocket_mesh: MeshSlice::default(),
            base_tex_count: 0,
            loaded_dynamic_models: 0,
            loaded_wearables: 0,
        }
    }

    pub fn has_models(&self) -> bool {
        !self.base_indices.is_empty() || !self.indices.is_empty()
    }

    #[inline]
    pub fn total_vertices(&self) -> usize {
        self.base_vertices.len() + self.vertices.len()
    }

    #[inline]
    pub fn total_indices(&self) -> usize {
        self.base_indices.len() + self.indices.len()
    }

    #[inline]
    pub fn total_materials(&self) -> usize {
        self.base_materials.len() + self.materials.len()
    }

    #[inline]
    pub fn vertex_at(&self, i: usize) -> ModelVertex {
        let bv = self.base_vertices.len();
        if i < bv {
            self.base_vertices[i]
        } else {
            self.vertices[i - bv]
        }
    }

    #[inline]
    pub fn index_at(&self, i: usize) -> u32 {
        let bi = self.base_indices.len();
        if i < bi {
            self.base_indices[i]
        } else {
            self.indices[i - bi]
        }
    }

    #[inline]
    pub fn material_at(&self, i: usize) -> GpuModelMaterial {
        let bm = self.base_materials.len();
        if i < bm {
            self.base_materials[i]
        } else {
            self.materials[i - bm]
        }
    }

    /// Zero-allocation lookup of a BSP-seeded or shared dynamic prop entry by normalized
    /// lowercase model path and `skin` (falling back to skin `0` if the exact skin isn't packed).
    #[inline]
    pub fn get_path_prop(&self, path_lower: &str, skin: i32) -> Option<&DynamicModelEntry> {
        let skins = self.path_props.get(path_lower)?;
        skins
            .iter()
            .find(|(sk, _)| *sk == skin)
            .or_else(|| skins.iter().find(|(sk, _)| *sk == 0))
            .or_else(|| skins.first())
            .map(|(_, e)| e)
    }

    /// Exact-skin lookup in `path_props` (no fallback to skin `0`), used while streaming batches
    /// so skin-1 aliases wait for skin-1 to finish packing instead of prematurely binding skin-0.
    #[inline]
    fn get_path_prop_exact(&self, path_lower: &str, skin: i32) -> Option<&DynamicModelEntry> {
        self.path_props
            .get(path_lower)?
            .iter()
            .find(|(sk, _)| *sk == skin)
            .map(|(_, e)| e)
    }

    /// Insert a `(path_lower, skin)` entry into `path_props` if that exact skin isn't already present.
    fn insert_path_prop(&mut self, path_lower: String, skin: i32, entry: DynamicModelEntry) -> bool {
        let list = self.path_props.entry(path_lower).or_default();
        if list.iter().any(|(sk, _)| *sk == skin) {
            return false;
        }
        list.push((skin, entry));
        true
    }

    /// Warm the process-wide cached 9 base TF2 classes + stock weapons + rocket cache.
    pub fn preload_base_models(tf_dir: &Path) {
        let _ = BaseModelCache::get_or_build(tf_dir);
    }

    /// Load the 9 animated TF2 classes + stock weapons + rocket (session-cached).
    pub fn load_from_tf_dir(tf_dir: &Path) -> Self {
        BaseModelCache::get_or_build(tf_dir).clone_into_pack().0
    }

    /// Load the 9 animated TF2 classes + stock weapons + ALL live weapons, projectiles, buildings,
    /// payload carts, and dynamic props referenced by `timeline` (mounting `bsp_path`'s pakfile).
    pub fn load_for_demo(
        tf_dir: &Path,
        bsp_path: Option<&Path>,
        timeline: Option<&DemoTimeline>,
    ) -> Self {
        let pak = bsp_path.and_then(ZipPak::open_from_bsp);
        Self::load_for_demo_with_pak(tf_dir, pak, timeline)
    }

    /// Load the 9 animated TF2 classes + stock weapons + ALL live demo models using an already-parsed
    /// `Arc<ZipPak>` (zero redundant BSP disk reads!) and `timeline.used_models` (zero timeline scans!).
    pub fn load_for_demo_with_pak(
        tf_dir: &Path,
        pak: Option<Arc<ZipPak>>,
        timeline: Option<&DemoTimeline>,
    ) -> Self {
        match timeline {
            Some(tl) => Self::load_for_used_models(
                tf_dir,
                pak,
                &tl.model_precache,
                &tl.dynamic_models,
                &tl.used_models,
            ),
            None => Self::load_from_tf_dir(tf_dir),
        }
    }

    /// Load the 9 animated TF2 classes + stock weapons + ALL live demo models directly from
    /// `(model_precache, dynamic_models, used_models)` so model loading can overlap with `smooth_player_trajectories`!
    pub fn load_for_used_models(
        tf_dir: &Path,
        pak: Option<Arc<ZipPak>>,
        model_precache: &[String],
        dynamic_models: &[String],
        used_models: &UsedDemoModels,
    ) -> Self {
        let _mod_worker_guard = crate::sched::restrict_worker_off_critical(2);
        let t_dm = std::time::Instant::now();
        let base = BaseModelCache::get_or_build(tf_dir);
        let (mut pack, mut vtf_cache, mut mat_cache) = base.clone_into_pack();
        crate::prof::mark("models.demo_wait_base", t_dm);

        let assets = AssetStore::with_shared_pak(tf_dir, pak);
        if assets.is_empty() {
            return pack;
        }
        let stock_cache = StockAssetCache::for_tf_dir(tf_dir);
        let n_threads = model_worker_threads();

        let mut jobs: Vec<DemoModelJob> = Vec::with_capacity(
            used_models.vm_seqs_by_arm_mi.len()
                + used_models.weapons.len()
                + used_models.wearables.len()
                + used_models.projs.len()
                + used_models.props.len(),
        );

        // 0. Viewmodel arms (`vm_seqs_by_arm_mi` + `pov_classes` fallbacks)
        let mut covered_vm_classes = [false; 10];
        for (arm_mi, seqs) in &used_models.vm_seqs_by_arm_mi {
            let Some(path) = resolve_model_path(model_precache, dynamic_models, *arm_mi) else {
                continue;
            };
            let lower = path.to_ascii_lowercase();
            if !lower.ends_with(".mdl") || lower.starts_with('*') {
                continue;
            }
            for &(cls_id, slug, _) in &CLASS_INFO {
                if lower.contains(&format!("c_{slug}_arms")) {
                    covered_vm_classes[cls_id] = true;
                }
            }
            jobs.push(DemoModelJob::VmArm {
                arm_mi: Some(*arm_mi),
                fallback_cls: None,
                path: lower,
                seqs: seqs.clone(),
            });
        }
        for cls_id in 1..=9 {
            if used_models.pov_classes[cls_id] && !covered_vm_classes[cls_id] {
                if let Some(&(_, slug, _)) = CLASS_INFO.iter().find(|c| c.0 == cls_id) {
                    jobs.push(DemoModelJob::VmArm {
                        arm_mi: None,
                        fallback_cls: Some(cls_id),
                        path: format!("models/weapons/c_models/c_{slug}_arms.mdl"),
                        seqs: Vec::new(),
                    });
                }
            }
        }

        // 1. Live active weapons
        for &weap_mi in &used_models.weapons {
            let Some(path) = resolve_model_path(model_precache, dynamic_models, weap_mi) else {
                continue;
            };
            if !path.to_ascii_lowercase().ends_with(".mdl") || path.starts_with('*') {
                continue;
            }
            jobs.push(DemoModelJob::Weapon {
                mi: weap_mi,
                path: path.to_string(),
            });
        }

        // 1b. Live cosmetics / wearables (both precached & `DynamicModels` streamed cosmetics!)
        for &wr_mi in &used_models.wearables {
            let Some(path) = resolve_model_path(model_precache, dynamic_models, wr_mi) else {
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
            jobs.push(DemoModelJob::Wearable {
                mi: wr_mi,
                path: path.to_string(),
            });
        }

        // 2 & 3. Projectiles + Dynamic Props deduplicated by `model_index`
        struct ProjPropSpec {
            mi: u16,
            path: String,
            is_proj: bool,
            proj_skins: Vec<i32>,
            prop_skins: Vec<i32>,
        }
        let mut pp_specs: Vec<ProjPropSpec> = Vec::new();
        let mut pp_by_mi: FxHashMap<u16, usize> = FxHashMap::default();

        for &(mi, skin) in &used_models.projs {
            let Some(path) = resolve_model_path(model_precache, dynamic_models, mi) else {
                continue;
            };
            if !path.to_ascii_lowercase().ends_with(".mdl") || path.starts_with('*') {
                continue;
            }
            if let Some(&idx) = pp_by_mi.get(&mi) {
                if !pp_specs[idx].proj_skins.contains(&skin) {
                    pp_specs[idx].proj_skins.push(skin);
                }
            } else {
                let idx = pp_specs.len();
                pp_by_mi.insert(mi, idx);
                pp_specs.push(ProjPropSpec {
                    mi,
                    path: path.to_string(),
                    is_proj: true,
                    proj_skins: vec![skin],
                    prop_skins: Vec::new(),
                });
            }
        }
        for &(mi, skin) in &used_models.props {
            let Some(path) = resolve_model_path(model_precache, dynamic_models, mi) else {
                continue;
            };
            let lower = path.to_ascii_lowercase();
            if !lower.ends_with(".mdl") || lower.starts_with('*') {
                continue;
            }
            if lower.contains("models/player/") || lower.contains("v_models/") {
                continue;
            }
            if let Some(&idx) = pp_by_mi.get(&mi) {
                let spec = &mut pp_specs[idx];
                if !spec.proj_skins.contains(&skin) && !spec.prop_skins.contains(&skin) {
                    spec.prop_skins.push(skin);
                }
            } else {
                let idx = pp_specs.len();
                pp_by_mi.insert(mi, idx);
                pp_specs.push(ProjPropSpec {
                    mi,
                    path: path.to_string(),
                    is_proj: false,
                    proj_skins: Vec::new(),
                    prop_skins: vec![skin],
                });
            }
        }
        for sp in pp_specs {
            jobs.push(DemoModelJob::ProjOrProp {
                mi: sp.mi,
                path: sp.path,
                is_proj: sp.is_proj,
                proj_skins: sp.proj_skins,
                prop_skins: sp.prop_skins,
            });
        }

        process_demo_model_jobs(
            &assets,
            &stock_cache,
            &jobs,
            &mut pack,
            &mut vtf_cache,
            &mut mat_cache,
            n_threads,
            true,
            None,
        );
        finalize_weapon_cosmetics(
            &assets,
            &stock_cache,
            model_precache,
            dynamic_models,
            &used_models.weapon_cosmetics,
            &mut pack,
            &mut vtf_cache,
            &mut mat_cache,
            n_threads,
            None,
            None,
            crate::cache::tf_dir_fingerprint(tf_dir),
        );
        pack.char_fast_idx = CharFastIndex::extend_from_base(
            &base.char_fast_idx,
            &pack.base_vertices,
            &pack.vertices,
            pack.base_indices.len(),
            &pack.indices,
            &pack.base_materials,
            &pack.materials,
        );
        pack
    }

    /// Incrementally decode, texture, and pack live demo models as `ModelStreamBatch`es arrive
    /// DURING `DemoTimeline`'s frame loop — overlapping ~95% of demo model loading with parsing!
    pub fn load_streaming(
        tf_dir: &Path,
        pak_rx: Receiver<Option<Arc<ZipPak>>>,
        batch_rx: Receiver<ModelStreamBatch>,
    ) -> Self {
        Self::load_streaming_inner(
            tf_dir,
            pak_rx,
            batch_rx,
            0,
            None::<fn(Vec<Arc<DecodedVtf>>, bool)>,
        )
        .0
    }

    /// Same as `load_streaming`, but also invokes `on_tex_chunk` with newly appended
    /// `Vec<Arc<DecodedVtf>>` batches (starting with the base 9 class textures at ~58 ms, then
    /// every >=16 MiB / >=20-texture batch during `tl.frame_loop`) so Vulkan uploads model textures
    /// incrementally while the GPU would otherwise sit idle! Returns `(pack, streamed_tex_count)`.
    pub fn load_streaming_with_tex_hook<F>(
        tf_dir: &Path,
        pak_rx: Receiver<Option<Arc<ZipPak>>>,
        batch_rx: Receiver<ModelStreamBatch>,
        on_tex_chunk: F,
    ) -> (Self, usize)
    where
        F: FnMut(Vec<Arc<DecodedVtf>>) + Send,
    {
        let mut cb = on_tex_chunk;
        Self::load_streaming_inner(
            tf_dir,
            pak_rx,
            batch_rx,
            0,
            Some(move |chunk, _is_base| cb(chunk)),
        )
    }

    /// Cache-aware streaming loader returning `Arc<ClassModelPack>`:
    /// - Checks per-demo delta cache `dmod_<fp>.dfmod` on top of `BaseModelCache` (~2-4 ms hit!)
    /// - Skips streaming base textures when `resident_base_tex_count == base.textures.len()`
    ///   (preserving 161 MiB of resident TF2 class textures in VRAM across Studio switches!)
    /// - Tags each emitted texture chunk with `is_base: bool` so Vulkan pins base textures cleanly
    /// - Enqueues a zero-clone background save of `dmod_<fp>.dfmod` on cold miss.
    pub fn load_streaming_arc_cached<F>(
        tf_dir: &Path,
        pak_rx: Receiver<Option<Arc<ZipPak>>>,
        batch_rx: Receiver<ModelStreamBatch>,
        demo_cache_fp: Option<u64>,
        resident_base_tex_count: usize,
        mut on_tex_chunk: Option<F>,
    ) -> (Arc<Self>, usize)
    where
        F: FnMut(Vec<Arc<DecodedVtf>>, bool) + Send,
    {
        let _mod_worker_guard = crate::sched::restrict_worker_live();
        let base = BaseModelCache::get_or_build(tf_dir);
        let base_t = base.textures.len();
        let skip_base = resident_base_tex_count > 0 && resident_base_tex_count == base_t;

        // Stream base textures IMMEDIATELY so GPU DMA overlaps with `dmod` open (or cold miss prep)!
        let mut base_already_sent = false;
        if let Some(ref mut cb) = on_tex_chunk {
            if !skip_base && base_t > 0 {
                cb(base.textures.clone(), true);
                base_already_sent = true;
            }
        }

        let dmod_key = if crate::cache::enabled() {
            demo_cache_fp
                .and_then(|fp| crate::cache::cache_path("dmod", fp, "dfmod").map(|p| (p, fp)))
        } else {
            None
        };
        if let Some((ref cpath, fp)) = dmod_key {
            let t_hit = std::time::Instant::now();
            if let Some(pack) = Self::load_delta_cached(cpath, fp, &base) {
                drop(pak_rx);
                drop(batch_rx);
                let mut sent_tex = if skip_base || base_already_sent { base_t } else { 0 };
                if let Some(ref mut cb) = on_tex_chunk {
                    if pack.textures.len() > sent_tex {
                        let mut cur = sent_tex;
                        let mut first_chunk = true;
                        while cur < pack.textures.len() {
                            let start = cur;
                            let mut bytes = 0usize;
                            // First delta chunk smaller (32 MiB) so GPU starts DMA immediately;
                            // subsequent chunks 96 MiB to saturate the ReBAR StagingRing slots!
                            let target_bytes = if first_chunk {
                                32 * 1024 * 1024
                            } else {
                                96 * 1024 * 1024
                            };
                            while cur < pack.textures.len()
                                && (cur == start
                                    || (bytes < target_bytes && cur - start < 192))
                            {
                                bytes += pack.textures[cur].data.len();
                                cur += 1;
                            }
                            first_chunk = false;
                            cb(pack.textures[start..cur].to_vec(), false);
                        }
                        sent_tex = pack.textures.len();
                    }
                }
                crate::prof::mark("models.dmod.cache_hit", t_hit);
                return (Arc::new(pack), sent_tex);
            }
        }

        let (pack, sent_tex) = Self::load_streaming_inner_with_base(
            tf_dir,
            base,
            pak_rx,
            batch_rx,
            resident_base_tex_count,
            base_already_sent,
            on_tex_chunk,
        );
        let pack_arc = Arc::new(pack);
        if let Some((cpath, fp)) = dmod_key {
            let save_arc = Arc::clone(&pack_arc);
            let save_key = cpath.clone();
            crate::cache::enqueue_bg_save(save_key, move || {
                save_arc.save_delta_cached(&cpath, fp, base_t);
            });
        }
        (pack_arc, sent_tex)
    }

    fn load_streaming_inner<F>(
        tf_dir: &Path,
        pak_rx: Receiver<Option<Arc<ZipPak>>>,
        batch_rx: Receiver<ModelStreamBatch>,
        resident_base_tex_count: usize,
        on_tex_chunk: Option<F>,
    ) -> (Self, usize)
    where
        F: FnMut(Vec<Arc<DecodedVtf>>, bool) + Send,
    {
        let base = BaseModelCache::get_or_build(tf_dir);
        Self::load_streaming_inner_with_base(
            tf_dir,
            base,
            pak_rx,
            batch_rx,
            resident_base_tex_count,
            false,
            on_tex_chunk,
        )
    }

    fn load_streaming_inner_with_base<F>(
        tf_dir: &Path,
        base: Arc<BaseModelCache>,
        pak_rx: Receiver<Option<Arc<ZipPak>>>,
        batch_rx: Receiver<ModelStreamBatch>,
        resident_base_tex_count: usize,
        base_already_sent: bool,
        mut on_tex_chunk: Option<F>,
    ) -> (Self, usize)
    where
        F: FnMut(Vec<Arc<DecodedVtf>>, bool) + Send,
    {
        let _mod_worker_guard = crate::sched::restrict_worker_live();
        let t_stream = std::time::Instant::now();
        let (mut pack, mut vtf_cache, mut mat_cache) = base.clone_into_pack();
        crate::prof::mark("models.stream_base_ready", t_stream);

        let skip_base =
            resident_base_tex_count > 0 && resident_base_tex_count == pack.textures.len();
        let mut sent_tex = if skip_base || base_already_sent {
            pack.textures.len()
        } else {
            0
        };
        if let Some(ref mut cb) = on_tex_chunk {
            if !skip_base && !base_already_sent && !pack.textures.is_empty() {
                cb(pack.textures.clone(), true);
                sent_tex = pack.textures.len();
            }
        }

        let pak = pak_rx.recv().ok().flatten();
        let assets = AssetStore::with_shared_pak(tf_dir, pak);
        if assets.is_empty() {
            return (pack, sent_tex);
        }
        let stock_cache = StockAssetCache::for_tf_dir(tf_dir);
        let tf_fp = crate::cache::tf_dir_fingerprint(tf_dir);

        let mut model_precache: Vec<String> = Vec::new();
        let mut dynamic_models: Vec<String> = Vec::new();
        let mut deferred_wearables: Vec<u16> = Vec::new();
        let mut seen_weapons: FxHashSet<u16> = FxHashSet::default();
        let mut seen_wearables: FxHashSet<u16> = FxHashSet::default();
        let mut seen_proj_skins: FxHashSet<(u16, i32)> = FxHashSet::default();
        let mut seen_prop_skins: FxHashSet<(u16, i32)> = FxHashSet::default();
        let mut seen_path_props: FxHashSet<(String, i32)> = FxHashSet::default();
        let mut deferred_prop_aliases: Vec<(u16, String, i32)> = Vec::new();
        let mut pp_is_proj: FxHashMap<u16, bool> = FxHashMap::default();
        let mut vm_seqs_by_arm_mi: FxHashMap<u16, Vec<u16>> = FxHashMap::default();
        let mut vm_arm_order: Vec<u16> = Vec::new();
        let mut pov_classes = [false; 10];
        let mut collected_weapon_cosmetics: Vec<(u16, u16, u8, WeaponCosmeticSpec)> = Vec::new();
        let mut seen_weap_cos: FxHashSet<(u16, u16, u8)> = FxHashSet::default();
        let mut pk_async = PaintKitAsyncPool::new(
            assets.clone(),
            Arc::clone(&pack.paintkit_catalog),
            Arc::clone(&pack.item_schema),
            tf_fp,
        );
        let mut batch_jobs: Vec<DemoModelJob> = Vec::with_capacity(128);

        let mut ingest_batch = |b: ModelStreamBatch,
                                model_precache: &mut Vec<String>,
                                dynamic_models: &mut Vec<String>,
                                deferred_wearables: &mut Vec<u16>,
                                deferred_prop_aliases: &mut Vec<(u16, String, i32)>,
                                batch_jobs: &mut Vec<DemoModelJob>,
                                pp_batch_idx: &mut FxHashMap<u16, usize>,
                                seed_batch_idx: &mut FxHashMap<String, usize>,
                                vm_seqs_by_arm_mi: &mut FxHashMap<u16, Vec<u16>>,
                                vm_arm_order: &mut Vec<u16>,
                                pov_classes: &mut [bool; 10],
                                collected_weapon_cosmetics: &mut Vec<(u16, u16, u8, WeaponCosmeticSpec)>,
                                pk_async: &mut PaintKitAsyncPool| {
            for wc in b.weapon_cosmetics {
                if seen_weap_cos.insert((wc.0, wc.1, wc.2)) {
                    pk_async.submit_spec(wc.2, wc.3);
                    collected_weapon_cosmetics.push(wc);
                }
            }
            if let Some(mp) = b.model_precache {
                *model_precache = mp;
            }
            let dyn_updated = if let Some(dm) = b.dynamic_models {
                *dynamic_models = dm;
                true
            } else {
                false
            };
            for cls in 1..=9 {
                if b.pov_classes[cls] {
                    pov_classes[cls] = true;
                }
            }
            for (arm_mi, seq) in b.vm_seqs {
                let entry = vm_seqs_by_arm_mi.entry(arm_mi).or_insert_with(|| {
                    vm_arm_order.push(arm_mi);
                    Vec::new()
                });
                if !entry.contains(&seq) {
                    entry.push(seq);
                }
            }
            for weap_mi in b.weapons {
                let Some(path) = resolve_model_path(model_precache, dynamic_models, weap_mi) else {
                    continue;
                };
                if !seen_weapons.insert(weap_mi) {
                    continue;
                }
                if path.to_ascii_lowercase().ends_with(".mdl") && !path.starts_with('*') {
                    batch_jobs.push(DemoModelJob::Weapon {
                        mi: weap_mi,
                        path: path.to_string(),
                    });
                }
            }
            if dyn_updated && !deferred_wearables.is_empty() {
                let mut still_deferred = Vec::new();
                for wr_mi in deferred_wearables.drain(..) {
                    if let Some(path) = resolve_model_path(model_precache, dynamic_models, wr_mi) {
                        if seen_wearables.insert(wr_mi) {
                            let lower = path.to_ascii_lowercase();
                            if lower.ends_with(".mdl")
                                && !lower.starts_with('*')
                                && !lower.contains("v_models/")
                                && !lower.contains("/gibs/")
                            {
                                batch_jobs.push(DemoModelJob::Wearable {
                                    mi: wr_mi,
                                    path: path.to_string(),
                                });
                            }
                        }
                    } else {
                        still_deferred.push(wr_mi);
                    }
                }
                *deferred_wearables = still_deferred;
            }
            for wr_mi in b.wearables {
                if seen_wearables.contains(&wr_mi) {
                    continue;
                }
                if let Some(path) = resolve_model_path(model_precache, dynamic_models, wr_mi) {
                    seen_wearables.insert(wr_mi);
                    let lower = path.to_ascii_lowercase();
                    if lower.ends_with(".mdl")
                        && !lower.starts_with('*')
                        && !lower.contains("v_models/")
                        && !lower.contains("/gibs/")
                    {
                        batch_jobs.push(DemoModelJob::Wearable {
                            mi: wr_mi,
                            path: path.to_string(),
                        });
                    }
                } else if !deferred_wearables.contains(&wr_mi) {
                    deferred_wearables.push(wr_mi);
                }
            }
            for (mi, skin) in b.projs {
                let Some(path) = resolve_model_path(model_precache, dynamic_models, mi) else {
                    continue;
                };
                if !seen_proj_skins.insert((mi, skin)) {
                    continue;
                }
                if !path.to_ascii_lowercase().ends_with(".mdl") || path.starts_with('*') {
                    continue;
                }
                pp_is_proj.insert(mi, true);
                if let Some(&ji) = pp_batch_idx.get(&mi) {
                    if let DemoModelJob::ProjOrProp {
                        is_proj,
                        proj_skins,
                        ..
                    } = &mut batch_jobs[ji]
                    {
                        *is_proj = true;
                        if !proj_skins.contains(&skin) {
                            proj_skins.push(skin);
                        }
                    }
                } else {
                    let ji = batch_jobs.len();
                    pp_batch_idx.insert(mi, ji);
                    batch_jobs.push(DemoModelJob::ProjOrProp {
                        mi,
                        path: path.to_string(),
                        is_proj: true,
                        proj_skins: vec![skin],
                        prop_skins: Vec::new(),
                    });
                }
            }
            for (mi, skin) in b.props {
                let Some(path) = resolve_model_path(model_precache, dynamic_models, mi) else {
                    continue;
                };
                if seen_proj_skins.contains(&(mi, skin)) || !seen_prop_skins.insert((mi, skin)) {
                    continue;
                }
                let lower = path.trim().replace('\\', "/").to_ascii_lowercase();
                if !lower.ends_with(".mdl") || lower.starts_with('*') {
                    continue;
                }
                if lower.contains("models/player/") || lower.contains("v_models/") {
                    continue;
                }
                let already_proj = pp_is_proj.get(&mi).copied().unwrap_or(false);
                if !already_proj && !seen_path_props.insert((lower.clone(), skin)) {
                    // Already decoded or queued by a BSP seed batch (or duplicate model_index);
                    // alias `(mi, skin)` to `pack.path_props[(lower, skin)]` without re-decoding!
                    deferred_prop_aliases.push((mi, lower, skin));
                    continue;
                }
                if let Some(&ji) = pp_batch_idx.get(&mi) {
                    if let DemoModelJob::ProjOrProp {
                        proj_skins,
                        prop_skins,
                        ..
                    } = &mut batch_jobs[ji]
                    {
                        if !proj_skins.contains(&skin) && !prop_skins.contains(&skin) {
                            prop_skins.push(skin);
                        }
                    }
                } else {
                    let ji = batch_jobs.len();
                    pp_batch_idx.insert(mi, ji);
                    batch_jobs.push(DemoModelJob::ProjOrProp {
                        mi,
                        path: path.to_string(),
                        is_proj: already_proj,
                        proj_skins: Vec::new(),
                        prop_skins: vec![skin],
                    });
                }
            }
            for (raw_path, skin) in b.seed_props {
                let lower = raw_path.trim().replace('\\', "/").to_ascii_lowercase();
                if !lower.ends_with(".mdl")
                    || lower.starts_with('*')
                    || lower.contains("models/player/")
                    || lower.contains("v_models/")
                {
                    continue;
                }
                if !seen_path_props.insert((lower.clone(), skin)) {
                    continue;
                }
                if let Some(&ji) = seed_batch_idx.get(&lower) {
                    if let DemoModelJob::ProjOrProp { prop_skins, .. } = &mut batch_jobs[ji] {
                        if !prop_skins.contains(&skin) {
                            prop_skins.push(skin);
                        }
                    }
                } else {
                    let ji = batch_jobs.len();
                    seed_batch_idx.insert(lower.clone(), ji);
                    batch_jobs.push(DemoModelJob::ProjOrProp {
                        mi: 0,
                        path: lower,
                        is_proj: false,
                        proj_skins: Vec::new(),
                        prop_skins: vec![skin],
                    });
                }
            }
        };

        let push_vm_jobs = |model_precache: &[String],
                            dynamic_models: &[String],
                            vm_arm_order: &mut Vec<u16>,
                            vm_seqs_by_arm_mi: &mut FxHashMap<u16, Vec<u16>>,
                            pov_classes: &[bool; 10],
                            dst: &mut Vec<DemoModelJob>| {
            let mut covered_vm_classes = [false; 10];
            for arm_mi in vm_arm_order.drain(..) {
                let Some(path) = resolve_model_path(model_precache, dynamic_models, arm_mi) else {
                    continue;
                };
                let lower = path.to_ascii_lowercase();
                if !lower.ends_with(".mdl") || lower.starts_with('*') {
                    continue;
                }
                for &(cls_id, slug, _) in &CLASS_INFO {
                    if lower.contains(&format!("c_{slug}_arms")) {
                        covered_vm_classes[cls_id] = true;
                    }
                }
                let seqs = vm_seqs_by_arm_mi.remove(&arm_mi).unwrap_or_default();
                dst.push(DemoModelJob::VmArm {
                    arm_mi: Some(arm_mi),
                    fallback_cls: None,
                    path: lower,
                    seqs,
                });
            }
            for cls_id in 1..=9 {
                if pov_classes[cls_id] && !covered_vm_classes[cls_id] {
                    if let Some(&(_, slug, _)) = CLASS_INFO.iter().find(|c| c.0 == cls_id) {
                        dst.push(DemoModelJob::VmArm {
                            arm_mi: None,
                            fallback_cls: Some(cls_id),
                            path: format!("models/weapons/c_models/c_{slug}_arms.mdl"),
                            seqs: Vec::new(),
                        });
                    }
                }
            }
        };

        let mut vm_jobs_enqueued = false;
        let mut channel_closed = false;
        let mut pp_batch_idx: FxHashMap<u16, usize> = FxHashMap::default();
        let mut seed_batch_idx: FxHashMap<String, usize> = FxHashMap::default();
        while !channel_closed {
            let first = match batch_rx.recv() {
                Ok(b) => b,
                Err(_) => break,
            };
            batch_jobs.clear();
            pp_batch_idx.clear();
            seed_batch_idx.clear();
            ingest_batch(
                first,
                &mut model_precache,
                &mut dynamic_models,
                &mut deferred_wearables,
                &mut deferred_prop_aliases,
                &mut batch_jobs,
                &mut pp_batch_idx,
                &mut seed_batch_idx,
                &mut vm_seqs_by_arm_mi,
                &mut vm_arm_order,
                &mut pov_classes,
                &mut collected_weapon_cosmetics,
                &mut pk_async,
            );
            loop {
                match batch_rx.try_recv() {
                    Ok(more) => {
                        ingest_batch(
                            more,
                            &mut model_precache,
                            &mut dynamic_models,
                            &mut deferred_wearables,
                            &mut deferred_prop_aliases,
                            &mut batch_jobs,
                            &mut pp_batch_idx,
                            &mut seed_batch_idx,
                            &mut vm_seqs_by_arm_mi,
                            &mut vm_arm_order,
                            &mut pov_classes,
                            &mut collected_weapon_cosmetics,
                            &mut pk_async,
                        );
                    }
                    Err(TryRecvError::Empty) => break,
                    Err(TryRecvError::Disconnected) => {
                        channel_closed = true;
                        break;
                    }
                }
            }
            // If `DemoTimeline` already finished (`batch_rx` disconnected), fold POV viewmodel arms
            // straight into this batch so they load IN PARALLEL with dynamic models and stream out
            // their textures instead of adding a serial ~7-8 ms tail!
            if channel_closed && !vm_jobs_enqueued {
                vm_jobs_enqueued = true;
                push_vm_jobs(
                    &model_precache,
                    &dynamic_models,
                    &mut vm_arm_order,
                    &mut vm_seqs_by_arm_mi,
                    &pov_classes,
                    &mut batch_jobs,
                );
            }
            if !batch_jobs.is_empty() {
                crate::sched::refresh_worker_live();
                let n_threads = model_worker_threads();
                let mut loaded_models =
                    stage_a_load_demo_models(&assets, &stock_cache, &batch_jobs, n_threads);

                // Drain any additional batches that arrived DURING Stage A (e.g. when
                // `DemoTimeline` finished right after Batch 1 started!) and load their MDLs too,
                // so Stage B LPT-sorts ALL pending custom LZMA pak VTFs together instead of
                // deferring a huge 2 MiB LZMA VTF to a serial second batch at the end!
                if !channel_closed {
                    batch_jobs.clear();
                    pp_batch_idx.clear();
                    seed_batch_idx.clear();
                    loop {
                        match batch_rx.try_recv() {
                            Ok(more) => {
                                ingest_batch(
                                    more,
                                    &mut model_precache,
                                    &mut dynamic_models,
                                    &mut deferred_wearables,
                                    &mut deferred_prop_aliases,
                                    &mut batch_jobs,
                                    &mut pp_batch_idx,
                                    &mut seed_batch_idx,
                                    &mut vm_seqs_by_arm_mi,
                                    &mut vm_arm_order,
                                    &mut pov_classes,
                                    &mut collected_weapon_cosmetics,
                                    &mut pk_async,
                                );
                            }
                            Err(TryRecvError::Empty) => break,
                            Err(TryRecvError::Disconnected) => {
                                channel_closed = true;
                                break;
                            }
                        }
                    }
                    if channel_closed && !vm_jobs_enqueued {
                        vm_jobs_enqueued = true;
                        push_vm_jobs(
                            &model_precache,
                            &dynamic_models,
                            &mut vm_arm_order,
                            &mut vm_seqs_by_arm_mi,
                            &pov_classes,
                            &mut batch_jobs,
                        );
                    }
                    if !batch_jobs.is_empty() {
                        crate::sched::refresh_worker_live();
                        let n_t2 = model_worker_threads();
                        loaded_models.extend(stage_a_load_demo_models(
                            &assets,
                            &stock_cache,
                            &batch_jobs,
                            n_t2,
                        ));
                    }
                }

                crate::sched::refresh_worker_live();
                let n_threads_bc = model_worker_threads();
                let has_cb = on_tex_chunk.is_some();
                let mut dyn_cb = |chunk: Vec<Arc<DecodedVtf>>| {
                    if let Some(ref mut cb) = on_tex_chunk {
                        cb(chunk, false);
                    }
                };
                let mut stream_ctx = has_cb.then(|| TexStreamCtx {
                    cb: &mut dyn_cb as &mut (dyn FnMut(Vec<Arc<DecodedVtf>>) + Send),
                    sent_tex: &mut sent_tex,
                });
                finish_demo_models_stage_bc(
                    &assets,
                    &stock_cache,
                    loaded_models,
                    &mut pack,
                    &mut vtf_cache,
                    &mut mat_cache,
                    n_threads_bc,
                    false,
                    stream_ctx.as_mut(),
                );
                drop(stream_ctx);
                drop(dyn_cb);
                if !deferred_prop_aliases.is_empty() {
                    deferred_prop_aliases.retain(|(mi, lower, skin)| {
                        if let Some(entry) = pack.get_path_prop_exact(lower, *skin).cloned() {
                            pack.precache_props.entry((*mi, *skin)).or_insert(entry);
                            false
                        } else {
                            true
                        }
                    });
                }
                if let Some(ref mut cb) = on_tex_chunk {
                    let new_cnt = pack.textures.len() - sent_tex;
                    if new_cnt > 0 {
                        let new_bytes: usize = pack.textures[sent_tex..]
                            .iter()
                            .map(|t| t.data.len())
                            .sum();
                        if new_cnt >= 20 || new_bytes >= 16 * 1024 * 1024 {
                            cb(pack.textures[sent_tex..].to_vec(), false);
                            sent_tex = pack.textures.len();
                        }
                    }
                }
            }
        }
        if !deferred_prop_aliases.is_empty() {
            for (mi, lower, skin) in deferred_prop_aliases.drain(..) {
                if let Some(entry) = pack.get_path_prop(&lower, skin).cloned() {
                    pack.precache_props.entry((mi, skin)).or_insert(entry);
                }
            }
        }
        if let Some(ref mut cb) = on_tex_chunk {
            if pack.textures.len() > sent_tex {
                cb(pack.textures[sent_tex..].to_vec(), false);
                sent_tex = pack.textures.len();
            }
        }

        // Load POV viewmodel arms if they weren't already folded into the final batch
        let t_vm = std::time::Instant::now();
        if !vm_jobs_enqueued {
            let mut vm_jobs: Vec<DemoModelJob> = Vec::with_capacity(vm_arm_order.len() + 2);
            push_vm_jobs(
                &model_precache,
                &dynamic_models,
                &mut vm_arm_order,
                &mut vm_seqs_by_arm_mi,
                &pov_classes,
                &mut vm_jobs,
            );
            if !vm_jobs.is_empty() {
                crate::sched::refresh_worker_live();
                let n_threads = model_worker_threads();
                let has_cb = on_tex_chunk.is_some();
                let mut dyn_cb = |chunk: Vec<Arc<DecodedVtf>>| {
                    if let Some(ref mut cb) = on_tex_chunk {
                        cb(chunk, false);
                    }
                };
                let mut stream_ctx = has_cb.then(|| TexStreamCtx {
                    cb: &mut dyn_cb as &mut (dyn FnMut(Vec<Arc<DecodedVtf>>) + Send),
                    sent_tex: &mut sent_tex,
                });
                process_demo_model_jobs(
                    &assets,
                    &stock_cache,
                    &vm_jobs,
                    &mut pack,
                    &mut vtf_cache,
                    &mut mat_cache,
                    n_threads,
                    false,
                    stream_ctx.as_mut(),
                );
            }
        }
        if !collected_weapon_cosmetics.is_empty() {
            crate::sched::refresh_worker_live();
            let n_threads = model_worker_threads();
            let has_cb = on_tex_chunk.is_some();
            let mut dyn_cb = |chunk: Vec<Arc<DecodedVtf>>| {
                if let Some(ref mut cb) = on_tex_chunk {
                    cb(chunk, false);
                }
            };
            let mut stream_ctx = has_cb.then(|| TexStreamCtx {
                cb: &mut dyn_cb as &mut (dyn FnMut(Vec<Arc<DecodedVtf>>) + Send),
                sent_tex: &mut sent_tex,
            });
            finalize_weapon_cosmetics(
                &assets,
                &stock_cache,
                &model_precache,
                &dynamic_models,
                &collected_weapon_cosmetics,
                &mut pack,
                &mut vtf_cache,
                &mut mat_cache,
                n_threads,
                stream_ctx.as_mut(),
                Some(&mut pk_async),
                tf_fp,
            );
        } else {
            pk_async.shutdown();
        }
        if let Some(ref mut cb) = on_tex_chunk {
            if pack.textures.len() > sent_tex {
                cb(pack.textures[sent_tex..].to_vec(), false);
                sent_tex = pack.textures.len();
            }
        }
        pack.char_fast_idx = CharFastIndex::extend_from_base(
            &base.char_fast_idx,
            &pack.base_vertices,
            &pack.vertices,
            pack.base_indices.len(),
            &pack.indices,
            &pack.base_materials,
            &pack.materials,
        );
        crate::prof::mark("models.stream_final_vm_arms", t_vm);
        (pack, sent_tex)
    }
}

enum DemoModelJob {
    VmArm {
        arm_mi: Option<u16>,
        fallback_cls: Option<usize>,
        path: String,
        seqs: Vec<u16>,
    },
    Weapon {
        mi: u16,
        path: String,
    },
    Wearable {
        mi: u16,
        path: String,
    },
    WeaponAttachment {
        path: String,
    },
    ProjOrProp {
        mi: u16,
        path: String,
        is_proj: bool,
        proj_skins: Vec<i32>,
        prop_skins: Vec<i32>,
    },
}

struct TexStreamCtx<'a> {
    cb: &'a mut (dyn FnMut(Vec<Arc<DecodedVtf>>) + Send),
    sent_tex: &'a mut usize,
}

enum LoadedDemoModel {
    VmArm {
        arm_mi: Option<u16>,
        fallback_cls: Option<usize>,
        path: String,
        parsed: Arc<ParsedMdl>,
        anim: ViewModelAnimSet,
        skin_mats: [Vec<Option<String>>; 2],
        has_skin1: bool,
    },
    Weapon {
        mi: u16,
        path: String,
        parsed: Arc<ParsedMdl>,
        skin_mats: [Vec<Option<String>>; 2],
        has_skin1: bool,
    },
    Wearable {
        mi: u16,
        parsed: Arc<ParsedMdl>,
        /// Resolved material paths per skin (`0..num_skins`, up to 16).
        skin_mats: Vec<Vec<Option<String>>>,
        /// Optional multi-variant bodypart materials `[skin][bp][var][sub]`.
        bp_mats: Option<Vec<Vec<Vec<Vec<Option<String>>>>>>,
    },
    WeaponAttachment {
        path_lower: String,
        parsed: Arc<ParsedMdl>,
        skin_mats: Vec<Vec<Option<String>>>,
        bp_mats: Option<Vec<Vec<Vec<Vec<Option<String>>>>>>,
    },
    ProjOrProp {
        mi: u16,
        path_lower: String,
        parsed: Arc<ParsedMdl>,
        y_aligned: bool,
        prop_anim: Option<Arc<PropAnimSet>>,
        /// `(skin, is_proj_entry, resolved_submesh_mats, optional_bp_mats[bp][var][sub])`
        skin_entries: Vec<(i32, bool, Vec<Option<String>>, Option<Vec<Vec<Vec<Option<String>>>>>)>,
    },
}

fn stage_a_load_demo_models(
    assets: &AssetStore,
    stock_cache: &StockAssetCache,
    jobs: &[DemoModelJob],
    n_threads: usize,
) -> Vec<LoadedDemoModel> {
    if jobs.is_empty() {
        return Vec::new();
    }
    let results: Vec<Mutex<Option<LoadedDemoModel>>> =
        (0..jobs.len()).map(|_| Mutex::new(None)).collect();
    let next_job = AtomicUsize::new(0);

    std::thread::scope(|s| {
        let results_ref = &results;
        let next_ref = &next_job;
        let workers = n_threads.min(jobs.len()).max(1);
        for _ in 0..workers {
            s.spawn(move || loop {
                let ji = next_ref.fetch_add(1, Ordering::Relaxed);
                if ji >= jobs.len() {
                    break;
                }
                let loaded = match &jobs[ji] {
                    DemoModelJob::VmArm {
                        arm_mi,
                        fallback_cls,
                        path,
                        seqs,
                    } => stock_cache.load_mdl_cached(assets, path).and_then(|parsed| {
                        let anim =
                            ViewModelAnimSet::load(assets, path, parsed.bones.clone(), seqs)?;
                        let raw_has_skin1 = parsed.num_skinfamilies > 1;
                        let s0 = resolve_submesh_mats(assets, &parsed, &parsed.submeshes, 0);
                        let s1 = if raw_has_skin1 {
                            resolve_submesh_mats(assets, &parsed, &parsed.submeshes, 1)
                        } else {
                            Vec::new()
                        };
                        let has_skin1 = raw_has_skin1 && s1 != s0;
                        Some(LoadedDemoModel::VmArm {
                            arm_mi: *arm_mi,
                            fallback_cls: *fallback_cls,
                            path: path.clone(),
                            parsed,
                            anim,
                            skin_mats: [s0, s1],
                            has_skin1,
                        })
                    }),
                    DemoModelJob::Weapon { mi, path } => {
                        stock_cache.load_mdl_cached(assets, path).map(|parsed| {
                            let raw_has_skin1 = parsed.num_skinfamilies > 1;
                            let s0 = resolve_submesh_mats(assets, &parsed, &parsed.submeshes, 0);
                            let s1 = if raw_has_skin1 {
                                resolve_submesh_mats(assets, &parsed, &parsed.submeshes, 1)
                            } else {
                                Vec::new()
                            };
                            let has_skin1 = raw_has_skin1 && s1 != s0;
                            LoadedDemoModel::Weapon {
                                mi: *mi,
                                path: path.clone(),
                                parsed,
                                skin_mats: [s0, s1],
                                has_skin1,
                            }
                        })
                    }
                    DemoModelJob::Wearable { mi, path } => {
                        stock_cache.load_mdl_cached(assets, path).and_then(|parsed| {
                            if parsed.bones.is_empty() {
                                return None;
                            }
                            let num_skins = parsed.num_skinfamilies.clamp(1, 16);
                            let mut skin_mats = Vec::with_capacity(num_skins);
                            for sk in 0..num_skins {
                                skin_mats.push(resolve_submesh_mats(
                                    assets,
                                    &parsed,
                                    &parsed.submeshes,
                                    sk as i32,
                                ));
                            }
                            let has_multi_bp =
                                parsed.bodyparts.iter().any(|bp| bp.variants.len() > 1);
                            let bp_mats = if has_multi_bp {
                                let mut all_sk = Vec::with_capacity(num_skins);
                                for sk in 0..num_skins {
                                    let mut sk_bps = Vec::with_capacity(parsed.bodyparts.len());
                                    for bp in &parsed.bodyparts {
                                        let mut vars = Vec::with_capacity(bp.variants.len());
                                        for var_subs in &bp.variants {
                                            vars.push(resolve_submesh_mats(
                                                assets, &parsed, var_subs, sk as i32,
                                            ));
                                        }
                                        sk_bps.push(vars);
                                    }
                                    all_sk.push(sk_bps);
                                }
                                Some(all_sk)
                            } else {
                                None
                            };
                            Some(LoadedDemoModel::Wearable {
                                mi: *mi,
                                parsed,
                                skin_mats,
                                bp_mats,
                            })
                        })
                    }
                    DemoModelJob::WeaponAttachment { path } => {
                        stock_cache.load_mdl_cached(assets, path).and_then(|parsed| {
                            if parsed.bones.is_empty() {
                                return None;
                            }
                            let num_skins = parsed.num_skinfamilies.clamp(1, 16);
                            let mut skin_mats = Vec::with_capacity(num_skins);
                            for sk in 0..num_skins {
                                skin_mats.push(resolve_submesh_mats(
                                    assets,
                                    &parsed,
                                    &parsed.submeshes,
                                    sk as i32,
                                ));
                            }
                            Some(LoadedDemoModel::WeaponAttachment {
                                path_lower: path.clone(),
                                parsed,
                                skin_mats,
                                bp_mats: None,
                            })
                        })
                    }
                    DemoModelJob::ProjOrProp {
                        mi,
                        path,
                        is_proj,
                        proj_skins,
                        prop_skins,
                    } => stock_cache.load_mdl_cached(assets, path).map(|parsed_arc| {
                        let (parsed, y_aligned, prop_anim) = if *is_proj {
                            let ya = is_longer_along_y(&parsed_arc);
                            if ya {
                                let mut cloned = (*parsed_arc).clone();
                                rotate_y_forward_to_x(&mut cloned);
                                (Arc::new(cloned), true, None)
                            } else {
                                (parsed_arc, false, None)
                            }
                        } else {
                            match PropAnimSet::load_pose(assets, path, parsed_arc.bones.clone()) {
                                PropPose::Identity => (parsed_arc, false, None),
                                PropPose::StaticBake(skins) => {
                                    let mut cloned = (*parsed_arc).clone();
                                    cloned.bake_bone_skin(&skins);
                                    (Arc::new(cloned), false, None)
                                }
                                PropPose::Animated(anim_set) => {
                                    (parsed_arc, false, Some(Arc::new(anim_set)))
                                }
                            }
                        };
                        let has_multi_bp =
                            !*is_proj && parsed.bodyparts.iter().any(|bp| bp.variants.len() > 1);
                        let mut skin_entries =
                            Vec::with_capacity(proj_skins.len() + prop_skins.len());
                        for &sk in proj_skins {
                            let mats = resolve_submesh_mats(assets, &parsed, &parsed.submeshes, sk);
                            skin_entries.push((sk, true, mats, None));
                        }
                        for &sk in prop_skins {
                            let mats = resolve_submesh_mats(assets, &parsed, &parsed.submeshes, sk);
                            let bp_mats = if has_multi_bp {
                                let mut all_bp = Vec::with_capacity(parsed.bodyparts.len());
                                for bp in &parsed.bodyparts {
                                    let mut vm = Vec::with_capacity(bp.variants.len());
                                    for var_subs in &bp.variants {
                                        if var_subs.is_empty() {
                                            vm.push(Vec::new());
                                        } else {
                                            vm.push(resolve_submesh_mats(assets, &parsed, var_subs, sk));
                                        }
                                    }
                                    all_bp.push(vm);
                                }
                                Some(all_bp)
                            } else {
                                None
                            };
                            skin_entries.push((sk, false, mats, bp_mats));
                        }
                        LoadedDemoModel::ProjOrProp {
                            mi: *mi,
                            path_lower: path.trim().replace('\\', "/").to_ascii_lowercase(),
                            parsed,
                            y_aligned,
                            prop_anim,
                            skin_entries,
                        }
                    }),
                };
                if let Some(m) = loaded {
                    *results_ref[ji].lock().unwrap() = Some(m);
                }
            });
        }
    });
    results
        .into_iter()
        .filter_map(|m| m.into_inner().unwrap())
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn process_demo_model_jobs(
    assets: &AssetStore,
    stock_cache: &StockAssetCache,
    jobs: &[DemoModelJob],
    pack: &mut ClassModelPack,
    vtf_cache: &mut FxHashMap<String, u32>,
    mat_cache: &mut FxHashMap<String, MatCacheEntry>,
    n_threads: usize,
    log_prof: bool,
    tex_stream: Option<&mut TexStreamCtx<'_>>,
) {
    if jobs.is_empty() {
        return;
    }
    let t_dm_a = std::time::Instant::now();
    let loaded_models = stage_a_load_demo_models(assets, stock_cache, jobs, n_threads);
    if log_prof {
        crate::prof::mark("models.demo_stageA_mdls", t_dm_a);
    }
    finish_demo_models_stage_bc(
        assets,
        stock_cache,
        loaded_models,
        pack,
        vtf_cache,
        mat_cache,
        n_threads,
        log_prof,
        tex_stream,
    );
}

#[allow(clippy::too_many_arguments)]
fn finish_demo_models_stage_bc(
    assets: &AssetStore,
    stock_cache: &StockAssetCache,
    loaded_models: Vec<LoadedDemoModel>,
    pack: &mut ClassModelPack,
    vtf_cache: &mut FxHashMap<String, u32>,
    mat_cache: &mut FxHashMap<String, MatCacheEntry>,
    n_threads: usize,
    log_prof: bool,
    tex_stream: Option<&mut TexStreamCtx<'_>>,
) {
    if loaded_models.is_empty() {
        return;
    }
    let t_dm_b = std::time::Instant::now();

    let mut new_mats: Vec<String> = Vec::with_capacity(256);
    let mut seen_new_mats: FxHashSet<String> = FxHashSet::default();
    seen_new_mats.reserve(256);
    let mut collect_mats = |list: &[Option<String>]| {
        for mp in list.iter().flatten() {
            if !mat_cache.contains_key(mp) && seen_new_mats.insert(mp.clone()) {
                new_mats.push(mp.clone());
            }
        }
    };
    for m in &loaded_models {
        match m {
            LoadedDemoModel::VmArm { skin_mats, .. }
            | LoadedDemoModel::Weapon { skin_mats, .. } => {
                collect_mats(&skin_mats[0]);
                collect_mats(&skin_mats[1]);
            }
            LoadedDemoModel::Wearable {
                skin_mats,
                bp_mats,
                ..
            }
            | LoadedDemoModel::WeaponAttachment {
                skin_mats,
                bp_mats,
                ..
            } => {
                for sm in skin_mats {
                    collect_mats(sm);
                }
                if let Some(all_sk) = bp_mats {
                    for sk_bps in all_sk {
                        for bp in sk_bps {
                            for var_mats in bp {
                                collect_mats(var_mats);
                            }
                        }
                    }
                }
            }
            LoadedDemoModel::ProjOrProp { skin_entries, .. } => {
                for (_, _, mats, bp_mats) in skin_entries {
                    collect_mats(mats);
                    if let Some(bps) = bp_mats {
                        for bp in bps {
                            for var_mats in bp {
                                collect_mats(var_mats);
                            }
                        }
                    }
                }
            }
        }
    }

    resolve_and_load_materials_parallel(
        assets,
        stock_cache,
        &new_mats,
        pack.special_mat_assets,
        &mut pack.textures,
        pack.base_materials.len(),
        pack.materials.make_mut(),
        vtf_cache,
        mat_cache,
        n_threads,
        tex_stream,
    );

    if log_prof {
        crate::prof::mark("models.demo_stageB_mats_vtfs", t_dm_b);
    }
    let t_dm_c = std::time::Instant::now();

    enum PackedModelMeta {
        VmArm {
            arm_mi: Option<u16>,
            fallback_cls: Option<usize>,
            path: String,
            vp: ViewModelArmPack,
        },
        Weapon {
            mi: u16,
            wm: WeaponMesh,
        },
        Wearable {
            mi: u16,
            wm: WearableMesh,
        },
        WeaponAttachment {
            path_lower: String,
            wm: WearableMesh,
        },
        ProjOrProp {
            mi: u16,
            path_lower: String,
            entries: Vec<(i32, DynamicModelEntry)>,
        },
    }
    struct PackedModelChunk {
        vertices: Vec<ModelVertex>,
        indices: Vec<u32>,
        meta: PackedModelMeta,
    }

    let packed_slots: Vec<Mutex<Option<PackedModelChunk>>> =
        (0..loaded_models.len()).map(|_| Mutex::new(None)).collect();
    let next_pack = AtomicUsize::new(0);
    let loaded_slots: Vec<Mutex<Option<LoadedDemoModel>>> =
        loaded_models.into_iter().map(|m| Mutex::new(Some(m))).collect();

    std::thread::scope(|s| {
        let loaded_ref = &loaded_slots;
        let packed_ref = &packed_slots;
        let mat_cache_ref = &*mat_cache;
        let next_ref = &next_pack;
        let workers = n_threads.min(loaded_ref.len()).max(1);
        for _ in 0..workers {
            s.spawn(move || {
                let mut remap = ModelRemapScratch::new();
                loop {
                    let i = next_ref.fetch_add(1, Ordering::Relaxed);
                    if i >= loaded_ref.len() {
                        break;
                    }
                    let Some(m) = loaded_ref[i].lock().unwrap().take() else {
                        continue;
                    };
                    let mut lv: Vec<ModelVertex> = Vec::new();
                    let mut li: Vec<u32> = Vec::new();
                    let meta_opt = match m {
                        LoadedDemoModel::VmArm {
                            arm_mi,
                            fallback_cls,
                            path,
                            parsed,
                            anim,
                            skin_mats,
                            has_skin1,
                        } => {
                            let s0 = append_submeshes_preresolved(
                                &parsed,
                                &parsed.submeshes,
                                &skin_mats[0],
                                mat_cache_ref,
                                &mut lv,
                                &mut li,
                                &mut remap,
                            );
                            if s0.is_empty() {
                                None
                            } else {
                                let s1 = if has_skin1 {
                                    let s = append_submeshes_preresolved(
                                        &parsed,
                                        &parsed.submeshes,
                                        &skin_mats[1],
                                        mat_cache_ref,
                                        &mut lv,
                                        &mut li,
                                        &mut remap,
                                    );
                                    if s.is_empty() { s0 } else { s }
                                } else {
                                    s0
                                };
                                Some(PackedModelMeta::VmArm {
                                    arm_mi,
                                    fallback_cls,
                                    path,
                                    vp: ViewModelArmPack {
                                        skins: [s0, s1],
                                        anim,
                                    },
                                })
                            }
                        }
                        LoadedDemoModel::Weapon {
                            mi,
                            path,
                            parsed,
                            skin_mats,
                            has_skin1,
                        } => pack_weapon_mesh_ref(
                            &parsed,
                            &path,
                            &skin_mats,
                            has_skin1,
                            mat_cache_ref,
                            &mut lv,
                            &mut li,
                            &mut remap,
                        )
                        .map(|wm| PackedModelMeta::Weapon { mi, wm }),
                        LoadedDemoModel::WeaponAttachment {
                            path_lower,
                            parsed,
                            skin_mats,
                            bp_mats: _,
                        } => {
                            let num_skins = skin_mats.len().max(1);
                            let mut skins: Vec<ModelSlices> = Vec::with_capacity(num_skins);
                            let mut emitted_skins: Vec<(&[Option<String>], ModelSlices)> =
                                Vec::with_capacity(num_skins);
                            for sm in &skin_mats {
                                let sl = if let Some((_, existing)) =
                                    emitted_skins.iter().find(|(m, _)| *m == sm.as_slice())
                                {
                                    *existing
                                } else {
                                    let built = append_submeshes_by_pass(
                                        &parsed,
                                        &parsed.submeshes,
                                        sm,
                                        mat_cache_ref,
                                        &mut lv,
                                        &mut li,
                                        &mut remap,
                                    );
                                    emitted_skins.push((sm.as_slice(), built));
                                    built
                                };
                                skins.push(sl);
                            }
                            if !skins.iter().any(|s| !s.is_empty()) {
                                None
                            } else {
                                let local_binds = build_child_local_binds(&parsed.bones);
                                Some(PackedModelMeta::WeaponAttachment {
                                    path_lower,
                                    wm: WearableMesh {
                                        skins,
                                        bodyparts: Vec::new(),
                                        bones: parsed.bones.clone(),
                                        local_binds,
                                        class_bone_maps: Arc::new(std::array::from_fn(|_| {
                                            OnceLock::new()
                                        })),
                                        local_com: [0.0; 3],
                                        local_radius: 16.0,
                                    },
                                })
                            }
                        }
                        LoadedDemoModel::Wearable {
                            mi,
                            parsed,
                            skin_mats,
                            bp_mats,
                        } => {
                            let num_skins = skin_mats.len().max(1);
                            let mut skins: Vec<ModelSlices> = Vec::with_capacity(num_skins);
                            let mut emitted_skins: Vec<(&[Option<String>], ModelSlices)> =
                                Vec::with_capacity(num_skins);
                            for sm in &skin_mats {
                                let sl = if let Some((_, existing)) =
                                    emitted_skins.iter().find(|(m, _)| *m == sm.as_slice())
                                {
                                    *existing
                                } else {
                                    let built = append_submeshes_by_pass(
                                        &parsed,
                                        &parsed.submeshes,
                                        sm,
                                        mat_cache_ref,
                                        &mut lv,
                                        &mut li,
                                        &mut remap,
                                    );
                                    emitted_skins.push((sm.as_slice(), built));
                                    built
                                };
                                skins.push(sl);
                            }

                            let mut bodyparts: Vec<WearableBodyPart> = Vec::new();
                            if let Some(ref all_sk_bps) = bp_mats {
                                for (bpi, bp) in parsed.bodyparts.iter().enumerate() {
                                    let mut variants: Vec<Vec<ModelSlices>> =
                                        Vec::with_capacity(bp.variants.len());
                                    for (vi, var_subs) in bp.variants.iter().enumerate() {
                                        let mut var_skins: Vec<ModelSlices> =
                                            Vec::with_capacity(num_skins);
                                        if var_subs.is_empty() {
                                            var_skins.resize(num_skins, ModelSlices::default());
                                        } else {
                                            let mut emitted_var: Vec<
                                                (&[Option<String>], ModelSlices),
                                            > = Vec::with_capacity(num_skins);
                                            for sk in 0..num_skins {
                                                let vmats = &all_sk_bps[sk][bpi][vi];
                                                let sl = if let Some((_, ex)) = emitted_var
                                                    .iter()
                                                    .find(|(m, _)| *m == vmats.as_slice())
                                                {
                                                    *ex
                                                } else {
                                                    let built = append_submeshes_by_pass(
                                                        &parsed,
                                                        var_subs,
                                                        vmats,
                                                        mat_cache_ref,
                                                        &mut lv,
                                                        &mut li,
                                                        &mut remap,
                                                    );
                                                    emitted_var.push((vmats.as_slice(), built));
                                                    built
                                                };
                                                var_skins.push(sl);
                                            }
                                        }
                                        variants.push(var_skins);
                                    }
                                    bodyparts.push(WearableBodyPart {
                                        name: bp.name.clone(),
                                        base: bp.base,
                                        variants,
                                    });
                                }
                            }

                            let has_any = skins.iter().any(|s| !s.is_empty())
                                || bodyparts.iter().any(|bp| {
                                    bp.variants
                                        .iter()
                                        .any(|vs| vs.iter().any(|s| !s.is_empty()))
                                });
                            if !has_any {
                                None
                            } else {
                                let local_binds = build_child_local_binds(&parsed.bones);
                                let (local_com, local_radius) = if parsed.vertices.is_empty() {
                                    ([0.0; 3], 4.0)
                                } else {
                                    let mut mean = [0.0f32; 3];
                                    for v in &parsed.vertices {
                                        mean[0] += v.pos[0];
                                        mean[1] += v.pos[1];
                                        mean[2] += v.pos[2];
                                    }
                                    let inv = 1.0 / parsed.vertices.len() as f32;
                                    let c = [mean[0] * inv, mean[1] * inv, mean[2] * inv];
                                    let mut max_r2 = 4.0f32;
                                    for v in &parsed.vertices {
                                        let dx = v.pos[0] - c[0];
                                        let dy = v.pos[1] - c[1];
                                        let dz = v.pos[2] - c[2];
                                        max_r2 = max_r2.max(dx * dx + dy * dy + dz * dz);
                                    }
                                    (c, (max_r2.sqrt() * 0.55).clamp(2.2, 7.0))
                                };
                                Some(PackedModelMeta::Wearable {
                                    mi,
                                    wm: WearableMesh {
                                        skins,
                                        bodyparts,
                                        bones: parsed.bones.clone(),
                                        local_binds,
                                        class_bone_maps: Arc::new(std::array::from_fn(|_| {
                                            OnceLock::new()
                                        })),
                                        local_com,
                                        local_radius,
                                    },
                                })
                            }
                        }
                        LoadedDemoModel::ProjOrProp {
                            mi,
                            path_lower,
                            parsed,
                            y_aligned,
                            prop_anim,
                            skin_entries,
                        } => {
                            let mut entries = Vec::with_capacity(skin_entries.len());
                            let mut emitted_by_mats: Vec<(
                                Vec<Option<String>>,
                                Option<Vec<Vec<Vec<Option<String>>>>>,
                                ModelSlices,
                                Vec<DynamicBodyPart>,
                            )> = Vec::with_capacity(skin_entries.len());
                            for (skin, is_proj_entry, mats, bp_mats) in skin_entries {
                                let (slices, bodyparts) = if let Some((_, _, ex_s, ex_bp)) =
                                    emitted_by_mats
                                        .iter()
                                        .find(|(m, bm, _, _)| m == &mats && bm == &bp_mats)
                                {
                                    (*ex_s, ex_bp.clone())
                                } else {
                                    let s = append_submeshes_by_pass(
                                        &parsed,
                                        &parsed.submeshes,
                                        &mats,
                                        mat_cache_ref,
                                        &mut lv,
                                        &mut li,
                                        &mut remap,
                                    );
                                    let mut packed_bps = Vec::new();
                                    if let Some(ref bps_mats) = bp_mats {
                                        packed_bps.reserve(parsed.bodyparts.len());
                                        for (bpi, bp) in parsed.bodyparts.iter().enumerate() {
                                            let mut variants = Vec::with_capacity(bp.variants.len());
                                            for (vi, var_subs) in bp.variants.iter().enumerate() {
                                                if var_subs.is_empty() {
                                                    variants.push(ModelSlices::default());
                                                } else {
                                                    let vs = append_submeshes_by_pass(
                                                        &parsed,
                                                        var_subs,
                                                        &bps_mats[bpi][vi],
                                                        mat_cache_ref,
                                                        &mut lv,
                                                        &mut li,
                                                        &mut remap,
                                                    );
                                                    variants.push(vs);
                                                }
                                            }
                                            packed_bps.push(DynamicBodyPart {
                                                base: bp.base,
                                                variants,
                                            });
                                        }
                                    }
                                    let has_geom = !s.is_empty()
                                        || packed_bps
                                            .iter()
                                            .any(|bp| bp.variants.iter().any(|v| !v.is_empty()));
                                    if has_geom {
                                        emitted_by_mats.push((mats, bp_mats, s, packed_bps.clone()));
                                    }
                                    (s, packed_bps)
                                };
                                let has_geometry = !slices.is_empty()
                                    || bodyparts
                                        .iter()
                                        .any(|bp| bp.variants.iter().any(|v| !v.is_empty()));
                                let bound_radius = {
                                    let mut max_r2 = 0.0f32;
                                    for v in &parsed.vertices {
                                        let p = v.pos;
                                        let r2 = p[0] * p[0] + p[1] * p[1] + p[2] * p[2];
                                        if r2 > max_r2 {
                                            max_r2 = r2;
                                        }
                                    }
                                    let mut max_anim_disp = 0.0f32;
                                    if let Some(ref pa) = prop_anim {
                                        for seq in pa.sequences.iter().flatten() {
                                            for clip in &seq.clips {
                                                let nb = clip.num_bones;
                                                if nb == 0 || clip.num_frames <= 1 {
                                                    continue;
                                                }
                                                for f in 1..clip.num_frames {
                                                    let b0 = f * nb;
                                                    for bi in 0..nb {
                                                        let p0 = clip.pos[bi];
                                                        let pf = clip.pos[b0 + bi];
                                                        let dx = pf[0] - p0[0];
                                                        let dy = pf[1] - p0[1];
                                                        let dz = pf[2] - p0[2];
                                                        let d = (dx * dx + dy * dy + dz * dz).sqrt();
                                                        if d > max_anim_disp {
                                                            max_anim_disp = d;
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                    (max_r2.sqrt() * 1.18 + max_anim_disp + 20.0).max(32.0)
                                };
                                let prop_flags = (if path_lower.contains("bomb_cart")
                                    || path_lower.contains("lil_chewchew")
                                    || path_lower.contains("cart_bomb")
                                {
                                    DYN_PROP_FLAG_CART
                                } else {
                                    0
                                }) | (if path_lower.contains("sentry")
                                    || path_lower.contains("dispenser")
                                    || path_lower.contains("cart")
                                    || path_lower.contains("bomb_cart")
                                {
                                    DYN_PROP_FLAG_GROUND_SHADOW
                                } else {
                                    0
                                });
                                let entry = DynamicModelEntry {
                                    slices,
                                    bodyparts,
                                    prop_anim: prop_anim.clone(),
                                    is_y_aligned_proj: if is_proj_entry {
                                        y_aligned
                                    } else {
                                        false
                                    },
                                    has_geometry,
                                    prop_flags,
                                    bound_radius,
                                };
                                if entry.has_any_geometry() {
                                    entries.push((skin, entry));
                                }
                            }
                            if entries.is_empty() {
                                None
                            } else {
                                Some(PackedModelMeta::ProjOrProp {
                                    mi,
                                    path_lower,
                                    entries,
                                })
                            }
                        }
                    };
                    if let Some(meta) = meta_opt {
                        *packed_ref[i].lock().unwrap() = Some(PackedModelChunk {
                            vertices: lv,
                            indices: li,
                            meta,
                        });
                    }
                }
            });
        }
    });

    let chunks: Vec<PackedModelChunk> = packed_slots
        .into_iter()
        .filter_map(|m| m.into_inner().unwrap())
        .collect();
    let extra_verts: usize = chunks.iter().map(|c| c.vertices.len()).sum();
    let extra_indices: usize = chunks.iter().map(|c| c.indices.len()).sum();
    {
        let verts_mut = pack.vertices.make_mut();
        let inds_mut = pack.indices.make_mut();
        verts_mut.reserve(extra_verts);
        inds_mut.reserve(extra_indices);
    }

    let shift_slice = |s: MeshSlice, idx_off: u32| -> MeshSlice {
        if s.is_empty() {
            s
        } else {
            MeshSlice {
                first_index: s.first_index + idx_off,
                index_count: s.index_count,
            }
        }
    };

    let base_v = pack.base_vertices.len() as u32;
    let base_i = pack.base_indices.len() as u32;
    for ch in chunks {
        let v_off = base_v + pack.vertices.len() as u32;
        let idx_off = base_i + pack.indices.len() as u32;
        pack.vertices.make_mut().extend_from_slice(&ch.vertices);
        pack.indices
            .make_mut()
            .extend(ch.indices.iter().map(|&idx| idx + v_off));

        match ch.meta {
            PackedModelMeta::VmArm {
                arm_mi,
                fallback_cls,
                path,
                mut vp,
            } => {
                vp.skins[0] = shift_slice(vp.skins[0], idx_off);
                vp.skins[1] = shift_slice(vp.skins[1], idx_off);
                if let Some(mi) = arm_mi {
                    for &(cls_id, slug, _) in &CLASS_INFO {
                        if path.contains(&format!("c_{slug}_arms")) {
                            pack.viewmodel_arms_by_class[cls_id] = Some(vp.clone());
                        }
                    }
                    pack.precache_vm_arms.insert(mi, vp);
                } else if let Some(cls_id) = fallback_cls {
                    if pack.viewmodel_arms_by_class[cls_id].is_none() {
                        pack.viewmodel_arms_by_class[cls_id] = Some(vp);
                    }
                }
            }
            PackedModelMeta::Weapon { mi, mut wm } => {
                wm.skins[0] = wm.skins[0].shifted(idx_off);
                wm.skins[1] = wm.skins[1].shifted(idx_off);
                pack.precache_weapons.insert(mi, wm);
                pack.loaded_dynamic_models += 1;
            }
            PackedModelMeta::Wearable { mi, mut wm } => {
                for sk in &mut wm.skins {
                    *sk = sk.shifted(idx_off);
                }
                for bp in &mut wm.bodyparts {
                    for var_skins in &mut bp.variants {
                        for sk in var_skins {
                            *sk = sk.shifted(idx_off);
                        }
                    }
                }
                pack.precache_wearables.insert(mi, wm);
                pack.loaded_wearables += 1;
            }
            PackedModelMeta::WeaponAttachment { path_lower, mut wm } => {
                for sk in &mut wm.skins {
                    *sk = sk.shifted(idx_off);
                }
                pack.weapon_attachments.insert(path_lower, wm);
                pack.loaded_wearables += 1;
            }
            PackedModelMeta::ProjOrProp {
                mi,
                path_lower,
                entries,
            } => {
                for (skin, mut entry) in entries {
                    entry.slices = entry.slices.shifted(idx_off);
                    for bp in &mut entry.bodyparts {
                        for var in &mut bp.variants {
                            *var = var.shifted(idx_off);
                        }
                    }
                    if mi == 0 {
                        if pack.insert_path_prop(path_lower.clone(), skin, entry) {
                            pack.loaded_dynamic_models += 1;
                        }
                    } else {
                        if !entry.is_y_aligned_proj {
                            pack.insert_path_prop(path_lower.clone(), skin, entry.clone());
                        }
                        if !pack.precache_props.contains_key(&(mi, skin)) {
                            pack.precache_props.insert((mi, skin), entry);
                            pack.loaded_dynamic_models += 1;
                        }
                    }
                }
            }
        }
    }

    if log_prof {
        crate::prof::mark("models.demo_stageC_pack_merge", t_dm_c);
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct PaintKitSynthKey {
    pk_id: u16,
    remapped_def: u16,
    wear: u8,
    seed: u64,
    eff_team: u8,
}

const PK_CACHE_MAGIC: &[u8; 8] = b"DFPKV001";

fn paintkit_cache_key(k: PaintKitSynthKey, tf_fp: u64) -> Option<(PathBuf, u64)> {
    if !crate::cache::enabled() {
        return None;
    }
    let mut h = crate::cache::Hasher64::new();
    h.write_u64(tf_fp);
    h.write_u32(k.pk_id as u32);
    h.write_u32(k.remapped_def as u32);
    h.write_u32(k.wear as u32);
    h.write_u64(k.seed);
    h.write_u32(k.eff_team as u32);
    let fp = h.finish();
    let path = crate::cache::cache_path("pk", fp, "dfvtf")?;
    Some((path, fp))
}

fn synth_or_load_paintkit(
    cat: &PaintKitCatalog,
    assets: &AssetStore,
    k: PaintKitSynthKey,
    orig_def: u16,
    tf_fp: u64,
    scratch: &mut PaintKitScratch,
) -> Option<Arc<DecodedVtf>> {
    let ckey = paintkit_cache_key(k, tf_fp);
    if let Some((ref cpath, fp)) = ckey {
        if let Some(mut r) = crate::cache::BinReader::open(
            cpath,
            PK_CACHE_MAGIC,
            crate::cache::CACHE_ABI_VERSION,
            fp,
        ) {
            if let Some(vtf) = r.read_decoded_vtf() {
                if r.is_eof() {
                    return Some(Arc::new(vtf));
                }
            }
        }
    }
    let vtf = cat
        .synthesize_weapon_albedo_with_scratch(
            assets, k.pk_id, orig_def, k.wear, k.seed, k.eff_team, scratch,
        )
        .map(Arc::new);
    if let (Some(v), Some((cpath, fp))) = (&vtf, ckey) {
        let save_arc = Arc::clone(v);
        let save_key = cpath.clone();
        crate::cache::enqueue_bg_save(save_key, move || {
            let _ = crate::cache::save_atomic(
                &cpath,
                PK_CACHE_MAGIC,
                crate::cache::CACHE_ABI_VERSION,
                fp,
                |w| w.write_decoded_vtf(&save_arc),
            );
        });
    }
    vtf
}

struct PkAsyncShared {
    queue: Mutex<VecDeque<(PaintKitSynthKey, u16)>>,
    cv: Condvar,
    results: Mutex<FxHashMap<PaintKitSynthKey, Option<Arc<DecodedVtf>>>>,
    closed: AtomicBool,
}

/// Incremental background War Paint pre-synthesizer that overlaps CPU paintkit baking
/// with `tl.frame_loop` and dynamic model streaming on idle non-critical cores, then unlocks
/// full SMT parallelism to drain any remaining tail keys during `finalize_weapon_cosmetics`.
struct PaintKitAsyncPool {
    assets: AssetStore,
    catalog: Arc<PaintKitCatalog>,
    item_schema: Arc<ItemSchema>,
    tf_fp: u64,
    shared: Arc<PkAsyncShared>,
    dispatched: FxHashSet<PaintKitSynthKey>,
    workers: Vec<std::thread::JoinHandle<()>>,
}

impl PaintKitAsyncPool {
    fn new(
        assets: AssetStore,
        catalog: Arc<PaintKitCatalog>,
        item_schema: Arc<ItemSchema>,
        tf_fp: u64,
    ) -> Self {
        Self {
            assets,
            catalog,
            item_schema,
            tf_fp,
            shared: Arc::new(PkAsyncShared {
                queue: Mutex::new(VecDeque::new()),
                cv: Condvar::new(),
                results: Mutex::new(FxHashMap::default()),
                closed: AtomicBool::new(false),
            }),
            dispatched: FxHashSet::default(),
            workers: Vec::new(),
        }
    }

    fn ensure_workers_started(&mut self) {
        if !self.workers.is_empty() {
            return;
        }
        let hw = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4);
        let bg_workers = if hw >= 12 {
            4
        } else if hw >= 8 {
            2
        } else {
            1
        };
        for _ in 0..bg_workers {
            let shared = Arc::clone(&self.shared);
            let assets = self.assets.clone();
            let cat = Arc::clone(&self.catalog);
            let tf_fp = self.tf_fp;
            self.workers.push(std::thread::spawn(move || {
                let _g = crate::sched::restrict_worker_live();
                let mut scratch = PaintKitScratch::default();
                loop {
                    let job = {
                        let mut q = shared.queue.lock().unwrap();
                        loop {
                            if let Some(j) = q.pop_front() {
                                break Some(j);
                            }
                            if shared.closed.load(Ordering::Acquire) {
                                break None;
                            }
                            q = shared.cv.wait(q).unwrap();
                        }
                    };
                    let Some((k, orig_def)) = job else {
                        break;
                    };
                    crate::sched::refresh_worker_live();
                    let vtf =
                        synth_or_load_paintkit(&cat, &assets, k, orig_def, tf_fp, &mut scratch);
                    shared.results.lock().unwrap().insert(k, vtf);
                }
            }));
        }
    }

    fn submit_spec(&mut self, team: u8, spec: WeaponCosmeticSpec) {
        if self.catalog.is_empty() {
            return;
        }
        let pk_id = if spec.paintkit_id > 0 {
            spec.paintkit_id
        } else {
            self.item_schema
                .static_paintkit_id(spec.item_def_index)
                .unwrap_or(0)
        };
        if pk_id == 0 {
            return;
        }
        let eff_team = if self.catalog.has_team_textures(pk_id) {
            team
        } else {
            2
        };
        let skey = PaintKitSynthKey {
            pk_id,
            remapped_def: remap_paintkit_item_def(spec.item_def_index),
            wear: spec.paintkit_wear,
            seed: spec.paintkit_seed,
            eff_team,
        };
        if !self.dispatched.insert(skey) {
            return;
        }
        self.ensure_workers_started();
        self.shared
            .queue
            .lock()
            .unwrap()
            .push_back((skey, spec.item_def_index));
        self.shared.cv.notify_one();
    }

    fn finish_and_drain(
        &mut self,
        extra_keys: &[(PaintKitSynthKey, u16)],
        full_threads: usize,
    ) -> FxHashMap<PaintKitSynthKey, Option<Arc<DecodedVtf>>> {
        let mut remaining = {
            let mut q = self.shared.queue.lock().unwrap();
            for &(k, orig_def) in extra_keys {
                if self.dispatched.insert(k) {
                    q.push_back((k, orig_def));
                }
            }
            self.shared.closed.store(true, Ordering::Release);
            q.len()
        };
        self.shared.cv.notify_all();

        // Help drain any still-queued War Paints across full SMT parallelism!
        if remaining > 0 {
            let help_threads = full_threads
                .saturating_sub(self.workers.len())
                .min(remaining)
                .max(1);
            let tf_fp = self.tf_fp;
            std::thread::scope(|s| {
                let shared_ref = &self.shared;
                let assets_ref = &self.assets;
                let cat_ref = &self.catalog;
                for _ in 0..help_threads {
                    s.spawn(move || {
                        let mut scratch = PaintKitScratch::default();
                        loop {
                            let job = shared_ref.queue.lock().unwrap().pop_front();
                            let Some((k, orig_def)) = job else {
                                break;
                            };
                            let vtf = synth_or_load_paintkit(
                                cat_ref,
                                assets_ref,
                                k,
                                orig_def,
                                tf_fp,
                                &mut scratch,
                            );
                            shared_ref.results.lock().unwrap().insert(k, vtf);
                        }
                    });
                }
            });
            remaining = 0;
        }
        let _ = remaining;
        for h in self.workers.drain(..) {
            let _ = h.join();
        }
        std::mem::take(&mut *self.shared.results.lock().unwrap())
    }

    fn shutdown(&mut self) {
        self.shared.closed.store(true, Ordering::Release);
        self.shared.cv.notify_all();
        for h in self.workers.drain(..) {
            let _ = h.join();
        }
    }
}

impl Drop for PaintKitAsyncPool {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// Load & synthesize weapon cosmetic attachments (Festivizers, Flamethrower pilot lights),
/// Australium / styled weapon skins (`skin >= 2`), and TF2 War Paint (`proto_defs.vpd`) weapon
/// albedos for all `(cosmetic_id, weapon_mi, team, spec)` entries referenced in a demo.
#[allow(clippy::too_many_arguments)]
fn finalize_weapon_cosmetics(
    assets: &AssetStore,
    stock_cache: &StockAssetCache,
    model_precache: &[String],
    dynamic_models: &[String],
    weapon_cosmetics: &[(u16, u16, u8, WeaponCosmeticSpec)],
    pack: &mut ClassModelPack,
    vtf_cache: &mut FxHashMap<String, u32>,
    mat_cache: &mut FxHashMap<String, MatCacheEntry>,
    n_threads: usize,
    mut tex_stream: Option<&mut TexStreamCtx<'_>>,
    pk_async: Option<&mut PaintKitAsyncPool>,
    tf_fp: u64,
) {
    if weapon_cosmetics.is_empty() {
        return;
    }
    let t_wc = std::time::Instant::now();

    // 1. Collect & load weapon attachments (`attached_models` + `attached_models_festive`)
    let mut att_jobs: Vec<DemoModelJob> = Vec::new();
    let mut seen_atts: FxHashSet<String> = FxHashSet::default();
    for &(_, _, _, spec) in weapon_cosmetics {
        for att in pack
            .item_schema
            .weapon_attached_models(spec.item_def_index, spec.is_festivized())
        {
            if !pack.weapon_attachments.contains_key(att) && seen_atts.insert(att.to_owned()) {
                att_jobs.push(DemoModelJob::WeaponAttachment {
                    path: att.to_owned(),
                });
            }
        }
    }
    if !att_jobs.is_empty() {
        let t_att = std::time::Instant::now();
        process_demo_model_jobs(
            assets,
            stock_cache,
            &att_jobs,
            pack,
            vtf_cache,
            mat_cache,
            n_threads,
            false,
            tex_stream.as_deref_mut(),
        );
        crate::prof::mark("models.wc.att_jobs", t_att);
    }

    // 2. Load extra weapon skins (`skin >= 2`, e.g. Australium gold skins 8/9)
    let mut extra_skins_todo: Vec<(u16, usize, Arc<ParsedMdl>, Vec<Option<String>>)> = Vec::new();
    let mut seen_extra_skins: FxHashSet<(u16, usize)> = FxHashSet::default();
    let mut new_extra_mats: Vec<String> = Vec::new();
    let mut seen_new_mats: FxHashSet<String> = FxHashSet::default();
    for &(_, wmi, team, spec) in weapon_cosmetics {
        let Some(path) = resolve_model_path(model_precache, dynamic_models, wmi) else {
            continue;
        };
        for is_vm in [false, true] {
            let Some(sk) = pack.item_schema.resolve_weapon_skin(
                spec.item_def_index,
                spec.item_style,
                spec.is_australium(),
                team,
                is_vm,
            ) else {
                continue;
            };
            if sk < 2 || pack.weapon_extra_skins.contains_key(&(wmi, sk)) {
                continue;
            }
            if !seen_extra_skins.insert((wmi, sk)) {
                continue;
            }
            let Some(parsed) = stock_cache.load_mdl_cached(assets, path) else {
                continue;
            };
            if sk >= parsed.num_skinfamilies {
                continue;
            }
            let mats = resolve_submesh_mats(assets, &parsed, &parsed.submeshes, sk as i32);
            for mp in mats.iter().flatten() {
                if !mat_cache.contains_key(mp) && seen_new_mats.insert(mp.clone()) {
                    new_extra_mats.push(mp.clone());
                }
            }
            extra_skins_todo.push((wmi, sk, parsed, mats));
        }
    }
    if !new_extra_mats.is_empty() {
        let t_es = std::time::Instant::now();
        resolve_and_load_materials_parallel(
            assets,
            stock_cache,
            &new_extra_mats,
            pack.special_mat_assets,
            &mut pack.textures,
            pack.base_materials.len(),
            pack.materials.make_mut(),
            vtf_cache,
            mat_cache,
            n_threads,
            tex_stream.as_deref_mut(),
        );
        crate::prof::mark("models.wc.extra_skins", t_es);
    }
    if !extra_skins_todo.is_empty() {
        let mut remap = ModelRemapScratch::new();
        let mut lv = Vec::new();
        let mut li = Vec::new();
        let base_v = pack.base_vertices.len() as u32;
        let base_i = pack.base_indices.len() as u32;
        for (wmi, sk, parsed, mats) in extra_skins_todo {
            lv.clear();
            li.clear();
            let sl = append_submeshes_by_pass(
                &parsed,
                &parsed.submeshes,
                &mats,
                mat_cache,
                &mut lv,
                &mut li,
                &mut remap,
            );
            if !sl.is_empty() {
                let v_off = base_v + pack.vertices.len() as u32;
                let idx_off = base_i + pack.indices.len() as u32;
                pack.vertices.make_mut().extend_from_slice(&lv);
                pack.indices.make_mut().extend(li.iter().map(|&i| i + v_off));
                pack.weapon_extra_skins.insert((wmi, sk), sl.shifted(idx_off));
            }
        }
    }

    // 3. Synthesize TF2 War Paint (`proto_defs.vpd`) weapon albedos in parallel!
    if !pack.paintkit_catalog.is_empty() {
        struct PkTarget {
            cos_id: u16,
            wmi: u16,
            team: u8,
            synth_idx: usize,
            path: String,
        }

        let mut unique_keys: Vec<(PaintKitSynthKey, u16)> = Vec::new();
        let mut key_to_idx: FxHashMap<PaintKitSynthKey, usize> = FxHashMap::default();
        let mut targets: Vec<PkTarget> = Vec::new();
        for &(cos_id, wmi, team, spec) in weapon_cosmetics {
            if pack.paintkit_weapons.contains_key(&(cos_id, wmi, team)) {
                continue;
            }
            let pk_id = if spec.paintkit_id > 0 {
                spec.paintkit_id
            } else {
                pack.item_schema
                    .static_paintkit_id(spec.item_def_index)
                    .unwrap_or(0)
            };
            if pk_id == 0 {
                continue;
            }
            let Some(path) = resolve_model_path(model_precache, dynamic_models, wmi) else {
                continue;
            };
            let eff_team = if pack.paintkit_catalog.has_team_textures(pk_id) {
                team
            } else {
                2
            };
            let skey = PaintKitSynthKey {
                pk_id,
                remapped_def: remap_paintkit_item_def(spec.item_def_index),
                wear: spec.paintkit_wear,
                seed: spec.paintkit_seed,
                eff_team,
            };
            let sidx = if let Some(&idx) = key_to_idx.get(&skey) {
                idx
            } else {
                let idx = unique_keys.len();
                key_to_idx.insert(skey, idx);
                unique_keys.push((skey, spec.item_def_index));
                idx
            };
            targets.push(PkTarget {
                cos_id,
                wmi,
                team,
                synth_idx: sidx,
                path: path.to_owned(),
            });
        }

        if !unique_keys.is_empty() {
            let t_pk = std::time::Instant::now();
            // By the time War Paint synthesis finishes, BSP & timeline loading are done: unlock full CPU
            // parallelism (up to 16 threads) so independent War Paints saturate all SMT hardware threads!
            let full_threads = std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(n_threads)
                .clamp(n_threads, 16);
            let synth_out: Vec<Option<Arc<DecodedVtf>>> = if let Some(pool) = pk_async {
                let mut res_map = pool.finish_and_drain(&unique_keys, full_threads);
                unique_keys
                    .iter()
                    .map(|(k, _)| res_map.remove(k).flatten())
                    .collect()
            } else {
                let cells: Vec<Mutex<Option<Arc<DecodedVtf>>>> =
                    (0..unique_keys.len()).map(|_| Mutex::new(None)).collect();
                let next_pk = AtomicUsize::new(0);
                let cat_ref = &pack.paintkit_catalog;
                std::thread::scope(|s| {
                    let workers = full_threads.min(unique_keys.len()).max(1);
                    let keys_ref = &unique_keys;
                    let out_ref = &cells;
                    let next_ref = &next_pk;
                    for _ in 0..workers {
                        s.spawn(move || {
                            let mut scratch = PaintKitScratch::default();
                            loop {
                                let i = next_ref.fetch_add(1, Ordering::Relaxed);
                                if i >= keys_ref.len() {
                                    break;
                                }
                                let (k, orig_def) = keys_ref[i];
                                if let Some(vtf) = synth_or_load_paintkit(
                                    cat_ref,
                                    assets,
                                    k,
                                    orig_def,
                                    tf_fp,
                                    &mut scratch,
                                ) {
                                    *out_ref[i].lock().unwrap() = Some(vtf);
                                }
                            }
                        });
                    }
                });
                cells
                    .into_iter()
                    .map(|c| c.into_inner().unwrap())
                    .collect()
            };
            crate::prof::mark("models.wc.paintkit_synth", t_pk);
            let t_pk_pack = std::time::Instant::now();

            // Upload synthesized War Paint textures into `pack.textures` and stream them to Vulkan
            // immediately so GPU DMA overlaps with War Paint geometry packing & CharFastIndex!
            let mut synth_slots: Vec<Option<u32>> = vec![None; unique_keys.len()];
            for (i, vtf_opt) in synth_out.into_iter().enumerate() {
                if let Some(vtf) = vtf_opt {
                    if pack.textures.len() < MAX_CHAR_TEXTURES {
                        let slot = pack.textures.len() as u32;
                        pack.textures.push(vtf);
                        synth_slots[i] = Some(slot);
                    }
                }
            }
            if let Some(st) = tex_stream.as_deref_mut() {
                if pack.textures.len() > *st.sent_tex {
                    let chunk = pack.textures[*st.sent_tex..].to_vec();
                    *st.sent_tex = pack.textures.len();
                    (st.cb)(chunk);
                }
            }

            // Pack War Painted weapon slices, preserving non-painted submeshes (grenades, scopes, etc.)!
            let mut remap = ModelRemapScratch::new();
            let mut lv = Vec::new();
            let mut li = Vec::new();
            let base_v = pack.base_vertices.len() as u32;
            let base_i = pack.base_indices.len() as u32;
            for tgt in targets {
                let Some(synth_slot) = synth_slots[tgt.synth_idx] else {
                    continue;
                };
                let Some(parsed) = stock_cache.load_mdl_cached(assets, &tgt.path) else {
                    continue;
                };
                let skin = if tgt.team == 3 && parsed.num_skinfamilies > 1 {
                    1
                } else {
                    0
                };
                let mats = resolve_submesh_mats(assets, &parsed, &parsed.submeshes, skin);
                // Match Valve `CWeaponSkinProxy`: override ONLY submeshes whose VMT declares
                // `"WeaponSkin"` proxy (falling back to submesh 0 if none declares it).
                let mut proxy_mask: Vec<bool> = mats
                    .iter()
                    .map(|mp| {
                        mp.as_ref().is_some_and(|p| {
                            stock_cache.resolve_vmt_cached(assets, p).has_weapon_skin_proxy
                        })
                    })
                    .collect();
                if !proxy_mask.iter().any(|&b| b) && !proxy_mask.is_empty() {
                    proxy_mask[0] = true;
                }
                lv.clear();
                li.clear();
                let sl = append_submeshes_by_pass_albedo_override(
                    &parsed,
                    &parsed.submeshes,
                    &mats,
                    &proxy_mask,
                    synth_slot,
                    mat_cache,
                    &mut lv,
                    &mut li,
                    &mut remap,
                );
                if !sl.is_empty() {
                    let v_off = base_v + pack.vertices.len() as u32;
                    let idx_off = base_i + pack.indices.len() as u32;
                    pack.vertices.make_mut().extend_from_slice(&lv);
                    pack.indices.make_mut().extend(li.iter().map(|&i| i + v_off));
                    pack.paintkit_weapons
                        .insert((tgt.cos_id, tgt.wmi, tgt.team), sl.shifted(idx_off));
                }
            }
            crate::prof::mark("models.wc.paintkit_pack", t_pk_pack);
        }
    }

    crate::prof::mark("models.weapon_cosmetics", t_wc);
}

fn append_submeshes_by_pass_albedo_override(
    parsed: &ParsedMdl,
    submeshes: &[MdlSubmesh],
    mat_paths: &[Option<String>],
    override_mask: &[bool],
    override_albedo_slot: u32,
    mat_cache: &FxHashMap<String, MatCacheEntry>,
    vertices: &mut Vec<ModelVertex>,
    indices: &mut Vec<u32>,
    remap: &mut ModelRemapScratch,
) -> ModelSlices {
    let mut out = ModelSlices::default();
    let mut has_pass = [false; 5];
    for sub_i in 0..submeshes.len() {
        let pass = mat_paths
            .get(sub_i)
            .and_then(|o| o.as_ref())
            .and_then(|mp| mat_cache.get(mp).map(|e| e.2))
            .unwrap_or(ModelBlendPass::Opaque);
        has_pass[pass as usize] = true;
    }
    let passes = [
        ModelBlendPass::Opaque,
        ModelBlendPass::OpaqueNoCull,
        ModelBlendPass::Translucent,
        ModelBlendPass::Additive,
        ModelBlendPass::Mod2x,
    ];
    for target_pass in passes {
        if !has_pass[target_pass as usize] {
            continue;
        }
        let first_index = indices.len() as u32;
        for (sub_i, sub) in submeshes.iter().enumerate() {
            let (mut tex_id, flags, pass) = mat_paths
                .get(sub_i)
                .and_then(|o| o.as_ref())
                .and_then(|mp| mat_cache.get(mp).copied())
                .unwrap_or((0, 0, ModelBlendPass::Opaque));
            if pass != target_pass {
                continue;
            }
            if override_mask.get(sub_i).copied().unwrap_or(false) {
                tex_id = (tex_id & 0xFFFF_0000) | (override_albedo_slot & 0xFFFF);
            }
            append_submesh_one(parsed, sub, tex_id, flags, vertices, indices, remap);
        }
        let slice = MeshSlice {
            first_index,
            index_count: (indices.len() as u32) - first_index,
        };
        match target_pass {
            ModelBlendPass::Opaque => out.opaque = slice,
            ModelBlendPass::OpaqueNoCull => out.opaque_nocull = slice,
            ModelBlendPass::Translucent => out.translucent = slice,
            ModelBlendPass::Additive => out.additive = slice,
            ModelBlendPass::Mod2x => out.mod2x = slice,
        }
    }
    out
}

#[inline]
fn resolve_submesh_mats(
    assets: &AssetStore,
    parsed: &ParsedMdl,
    submeshes: &[MdlSubmesh],
    skin: i32,
) -> Vec<Option<String>> {
    submeshes
        .iter()
        .map(|sub| parsed.resolve_material(assets, skin, sub.material_slot))
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn resolve_and_load_materials_parallel(
    assets: &AssetStore,
    stock_cache: &StockAssetCache,
    new_mats: &[String],
    special: SpecialMatAssets,
    textures: &mut Vec<Arc<DecodedVtf>>,
    mat_id_base: usize,
    materials: &mut Vec<GpuModelMaterial>,
    vtf_cache: &mut FxHashMap<String, u32>,
    mat_cache: &mut FxHashMap<String, MatCacheEntry>,
    n_threads: usize,
    tex_stream: Option<&mut TexStreamCtx<'_>>,
) {
    if new_mats.is_empty() {
        return;
    }

    // 1. Resolve all VMTs in parallel (hitting session `StockAssetCache` for stock VPK materials)!
    let vmt_slots: Vec<Mutex<Option<VmtInfo>>> =
        (0..new_mats.len()).map(|_| Mutex::new(None)).collect();
    let next_vmt = AtomicUsize::new(0);
    std::thread::scope(|s| {
        let slots_ref = &vmt_slots;
        let next_ref = &next_vmt;
        let workers = n_threads.min(new_mats.len()).max(1);
        for _ in 0..workers {
            s.spawn(move || loop {
                let i = next_ref.fetch_add(1, Ordering::Relaxed);
                if i >= new_mats.len() {
                    break;
                }
                let info = stock_cache.resolve_vmt_cached(assets, &new_mats[i]);
                *slots_ref[i].lock().unwrap() = Some(info);
            });
        }
    });
    let resolved_vmts: Vec<VmtInfo> = vmt_slots
        .into_iter()
        .map(|m| m.into_inner().unwrap().unwrap())
        .collect();

    // 2. Collect unique `(key, vtf_path, linear, anim_atlas)` not already in `vtf_cache`!
    let mut vtf_jobs: Vec<(String, String, bool, bool)> = Vec::with_capacity(resolved_vmts.len() * 2);
    let mut queued_vtfs: FxHashSet<String> = FxHashSet::default();
    queued_vtfs.reserve(resolved_vmts.len() * 2);
    let mut enqueue_vtf_ex = |opt_path: Option<&str>, linear: bool, anim_atlas: bool| {
        let Some(p) = opt_path else {
            return;
        };
        let key = match (anim_atlas, linear) {
            (true, true) => format!("AL:{p}"),
            (true, false) => format!("A:{p}"),
            (false, true) => format!("L:{p}"),
            (false, false) => p.to_string(),
        };
        if !vtf_cache.contains_key(&key) && queued_vtfs.insert(key.clone()) {
            vtf_jobs.push((key, p.to_string(), linear, anim_atlas));
        }
    };
    for vmt in &resolved_vmts {
        // Valve `modulate_dx9.cpp:104` calls `LoadTexture(BASETEXTURE)` WITHOUT `TEXTUREFLAGS_SRGB`
        // (raw UNORM fetch), whereas `UnLitTwoTexture`/`UnlitGeneric`/`VertexLitGeneric` read sRGB!
        enqueue_vtf_ex(
            vmt.basetexture.as_deref(),
            vmt.is_modulate,
            vmt.animated_base_fps > 0.1,
        );
        enqueue_vtf_ex(vmt.texture2.as_deref(), false, false);
        let uses_water_anim_bump = special.water_bump_tex_id != 0
            && vmt.animated_bump_fps > 0.1
            && vmt
                .bumpmap
                .as_deref()
                .is_some_and(|b| b.ends_with("water/tfwater001_normal.vtf"));
        if !uses_water_anim_bump {
            enqueue_vtf_ex(vmt.bumpmap.as_deref(), true, false);
        }
        enqueue_vtf_ex(vmt.lightwarptexture.as_deref(), true, false);
        enqueue_vtf_ex(vmt.phongexponenttexture.as_deref(), true, false);
        if vmt.selfillum {
            enqueue_vtf_ex(vmt.selfillummask.as_deref(), true, false);
        }
        // Load `$detail` sRGB texture for `$detailblendmode 5` (`TCOMBINE_RGB_ADDITIVE_SELFILLUM`,
        // e.g. glowing yellow Ubercharge `eyeball_invun.vmt`!).
        if vmt.detail_blend_mode == 5 {
            enqueue_vtf_ex(vmt.detail.as_deref(), false, false);
        }
    }

    // 3. Read + decode ALL unique VTFs in parallel (LPT-sorted + session `StockAssetCache`!)
    // When `tex_stream` is active, commit decoded textures directly in completion order and
    // flush `>= 32 MiB` / `>= 48 tex` chunks to Vulkan DURING decoding so giant dynamic-model
    // texture batches upload while Stage B & Stage C are still running!
    if !vtf_jobs.is_empty() {
        let mut order: Vec<(usize, usize)> = vtf_jobs
            .iter()
            .enumerate()
            .map(|(i, (_, path, _, _))| (assets.est_read_cost(path), i))
            .collect();
        order.sort_unstable_by(|a, b| b.0.cmp(&a.0));

        if let Some(stream) = tex_stream {
            const STREAM_BYTES: usize = 32 * 1024 * 1024;
            const STREAM_COUNT: usize = 48;
            let init_pending: usize = textures[*stream.sent_tex..]
                .iter()
                .map(|t| t.data.len())
                .sum();
            let sink = Mutex::new((&mut *textures, &mut *vtf_cache, stream, init_pending));
            let next_vtf = AtomicUsize::new(0);
            std::thread::scope(|s| {
                let jobs_ref = &vtf_jobs;
                let order_ref = &order;
                let sink_ref = &sink;
                let next_ref = &next_vtf;
                let workers = n_threads.min(jobs_ref.len()).max(1);
                for _ in 0..workers {
                    s.spawn(move || loop {
                        let wi = next_ref.fetch_add(1, Ordering::Relaxed);
                        if wi >= order_ref.len() {
                            break;
                        }
                        let i = order_ref[wi].1;
                        let (ref key, ref path, linear, anim_atlas) = jobs_ref[i];
                        let dec_res = if anim_atlas {
                            stock_cache.decode_vtf_anim_cached(assets, key, path, linear)
                        } else {
                            stock_cache
                                .decode_vtf_cached(assets, key, path, linear)
                                .map(|d| (d, 0u16))
                        };
                        if let Some((d, meta)) = dec_res {
                            let mut guard = sink_ref.lock().unwrap();
                            let (texs, cache, st, pending_bytes) = &mut *guard;
                            if texs.len() < MAX_CHAR_TEXTURES - 1 {
                                let id = texs.len() as u32;
                                *pending_bytes += d.data.len();
                                texs.push(d);
                                cache.insert(key.clone(), (id & 0xFFFF) | ((meta as u32) << 16));
                                let unsent = texs.len() - *st.sent_tex;
                                if *pending_bytes >= STREAM_BYTES || unsent >= STREAM_COUNT {
                                    let chunk = texs[*st.sent_tex..].to_vec();
                                    *st.sent_tex = texs.len();
                                    *pending_bytes = 0;
                                    (st.cb)(chunk);
                                }
                            }
                        }
                    });
                }
            });
            let (texs, _, st, pending_bytes) = sink.into_inner().unwrap();
            let unsent = texs.len() - *st.sent_tex;
            if unsent > 0 && (pending_bytes >= 16 * 1024 * 1024 || unsent >= 20) {
                let chunk = texs[*st.sent_tex..].to_vec();
                *st.sent_tex = texs.len();
                (st.cb)(chunk);
            }
        } else {
            let dec_slots: Vec<Mutex<Option<(Arc<DecodedVtf>, u16)>>> =
                (0..vtf_jobs.len()).map(|_| Mutex::new(None)).collect();
            let next_vtf = AtomicUsize::new(0);
            std::thread::scope(|s| {
                let jobs_ref = &vtf_jobs;
                let order_ref = &order;
                let slots_ref = &dec_slots;
                let next_ref = &next_vtf;
                let workers = n_threads.min(jobs_ref.len()).max(1);
                for _ in 0..workers {
                    s.spawn(move || loop {
                        let wi = next_ref.fetch_add(1, Ordering::Relaxed);
                        if wi >= order_ref.len() {
                            break;
                        }
                        let i = order_ref[wi].1;
                        let (ref key, ref path, linear, anim_atlas) = jobs_ref[i];
                        let dec_res = if anim_atlas {
                            stock_cache.decode_vtf_anim_cached(assets, key, path, linear)
                        } else {
                            stock_cache
                                .decode_vtf_cached(assets, key, path, linear)
                                .map(|d| (d, 0u16))
                        };
                        if let Some(pair) = dec_res {
                            *slots_ref[i].lock().unwrap() = Some(pair);
                        }
                    });
                }
            });
            for ((key, _, _, _), slot) in vtf_jobs.into_iter().zip(dec_slots.into_iter()) {
                if textures.len() >= MAX_CHAR_TEXTURES - 1 {
                    break;
                }
                if let Some((dec, meta)) = slot.into_inner().unwrap() {
                    let id = textures.len() as u32;
                    textures.push(dec);
                    vtf_cache.insert(key, (id & 0xFFFF) | ((meta as u32) << 16));
                }
            }
        }
    }

    // 4. Register GpuModelMaterials + packed material cache entries!
    let lookup_vtf = |vtf_cache: &FxHashMap<String, u32>, opt_path: Option<&str>, linear: bool| -> u32 {
        let Some(p) = opt_path else {
            return 0;
        };
        let raw = if linear {
            let key = format!("L:{p}");
            vtf_cache.get(&key).copied().unwrap_or(0)
        } else {
            vtf_cache.get(p).copied().unwrap_or(0)
        };
        raw & 0xFFFF
    };
    let lookup_vtf_anim = |vtf_cache: &FxHashMap<String, u32>, opt_path: Option<&str>, linear: bool| -> (u32, u16) {
        let Some(p) = opt_path else {
            return (0, 0);
        };
        let key = if linear {
            format!("AL:{p}")
        } else {
            format!("A:{p}")
        };
        let raw = vtf_cache.get(&key).copied().unwrap_or(0);
        (raw & 0xFFFF, (raw >> 16) as u16)
    };

    for (mat_path, vmt) in new_mats.iter().zip(resolved_vmts.into_iter()) {
        let (albedo_slot, anim_base_meta) = if vmt.animated_base_fps > 0.1 {
            lookup_vtf_anim(vtf_cache, vmt.basetexture.as_deref(), vmt.is_modulate)
        } else {
            (lookup_vtf(vtf_cache, vmt.basetexture.as_deref(), vmt.is_modulate), 0)
        };
        let tex2_slot = lookup_vtf(vtf_cache, vmt.texture2.as_deref(), false);
        let uses_water_anim_bump = special.water_bump_tex_id != 0
            && vmt.animated_bump_fps > 0.1
            && vmt
                .bumpmap
                .as_deref()
                .is_some_and(|b| b.ends_with("water/tfwater001_normal.vtf"));
        let bump_slot = if uses_water_anim_bump {
            special.water_bump_tex_id
        } else {
            lookup_vtf(vtf_cache, vmt.bumpmap.as_deref(), true)
        };
        let lightwarp_slot = lookup_vtf(vtf_cache, vmt.lightwarptexture.as_deref(), true);
        let phong_exp_slot = lookup_vtf(vtf_cache, vmt.phongexponenttexture.as_deref(), true);
        let selfillum_mask_slot = if vmt.selfillum {
            lookup_vtf(vtf_cache, vmt.selfillummask.as_deref(), true)
        } else {
            0
        };
        let detail_add_slot = if vmt.detail_blend_mode == 5 {
            lookup_vtf(vtf_cache, vmt.detail.as_deref(), false)
        } else {
            0
        };
        let char_cm_slot = match vmt.envmap_name.as_deref() {
            Some(n) if n == "effects/invun_red" || n.ends_with("/invun_red") => {
                special.invun_red_cm_slot
            }
            Some(n) if n == "effects/cubemapper" || n.ends_with("/cubemapper") => {
                special.cubemapper_cm_slot
            }
            _ => 0,
        };

        let is_refract_glass = vmt.is_refract && albedo_slot == 0;
        let blend_pass = if vmt.is_modulate {
            ModelBlendPass::Mod2x
        } else if vmt.additive {
            ModelBlendPass::Additive
        } else if (vmt.translucent && !vmt.alphatest) || is_refract_glass {
            ModelBlendPass::Translucent
        } else if vmt.alphatest || vmt.nocull {
            ModelBlendPass::OpaqueNoCull
        } else {
            ModelBlendPass::Opaque
        };
        let mut f = 0u32;
        if vmt.alphatest && blend_pass == ModelBlendPass::OpaqueNoCull {
            f |= MODEL_FLAG_ALPHATEST;
        }
        if vmt.selfillum {
            f |= MODEL_FLAG_SELFILLUM;
        }
        if vmt.nocull {
            f |= MODEL_FLAG_NOCULL;
        }
        if vmt.phong || is_refract_glass {
            f |= MODEL_FLAG_PHONG;
        }
        if vmt.basemap_alpha_phong_mask {
            f |= MODEL_FLAG_BASEMAP_ALPHA_PHONG;
        }
        if vmt.rimlight {
            f |= MODEL_FLAG_RIMLIGHT;
        }
        if vmt.envmap || is_refract_glass {
            f |= MODEL_FLAG_ENVMAP;
        }
        if vmt.blend_tint_by_base_alpha {
            f |= MODEL_FLAG_BLEND_TINT_ALPHA;
        }

        let mut extra = 0u32;
        if vmt.is_eye {
            extra |= MAT_EXTRA_CLAMP_UV;
        }
        if is_refract_glass {
            extra |= MAT_EXTRA_REFRACT_GLASS;
        }
        let uses_item_tint = vmt.has_item_tint_proxy || vmt.colortint_base.is_some();
        if uses_item_tint {
            extra |= MAT_EXTRA_ITEM_TINT;
        }
        let overbase_q8 = (vmt.blend_tint_color_over_base.clamp(0.0, 1.0) * 255.0).round() as u32;
        extra |= (overbase_q8 & 0xFF) << 24;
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
        let has_burn_detail = vmt.detail_blend_mode == 6
            || vmt
                .detail
                .as_deref()
                .is_some_and(|d| d.contains("firelayeredslowtiled"));
        if has_burn_detail {
            extra |= MAT_EXTRA_BURN_DETAIL;
        }
        if vmt.unlit {
            extra |= MAT_EXTRA_UNLIT;
        }
        if vmt.is_two_texture {
            extra |= MAT_EXTRA_TWO_TEXTURE;
        }
        if vmt.additive {
            extra |= MAT_EXTRA_ADDITIVE;
        }
        if blend_pass == ModelBlendPass::Translucent {
            extra |= MAT_EXTRA_TRANSLUCENT;
        }
        if vmt.is_modulate {
            extra |= MAT_EXTRA_MODULATE;
            if vmt.mod2x {
                extra |= MAT_EXTRA_MOD2X;
            }
        }
        let fx_params = if is_refract_glass {
            [0.0, 1.0, 1.0, (vmt.alpha * 0.36).min(0.45)]
        } else if vmt.selfillum && vmt.selfillum_fresnel {
            extra |= MAT_EXTRA_SELFILLUM_FRESNEL;
            if vmt.has_invuln_proxy {
                extra |= MAT_EXTRA_INVULN_PROXY;
            }
            [
                vmt.selfillum_fresnel_minmaxexp[0],
                vmt.selfillum_fresnel_minmaxexp[1],
                vmt.selfillum_fresnel_minmaxexp[2],
                vmt.alpha,
            ]
        } else if let Some([p, mn, mx]) = vmt.sine_color {
            extra |= MAT_EXTRA_SINE_COLOR;
            [p, mn, mx, vmt.alpha]
        } else if let Some([p, mn, mx]) = vmt.sine_alpha {
            extra |= MAT_EXTRA_SINE_ALPHA;
            [p, mn, mx, vmt.alpha]
        } else {
            [0.0, 1.0, 1.0, vmt.alpha]
        };
        let fx_slot_x = if uses_water_anim_bump {
            extra |= MAT_EXTRA_ANIM_BUMP;
            let fps_u8 = (vmt.animated_bump_fps.round().clamp(1.0, 240.0) as u32) & 0xFF;
            special.water_bump_meta | (fps_u8 << 16)
        } else if detail_add_slot != 0 {
            extra |= MAT_EXTRA_DETAIL_ADDITIVE_SELFILLUM;
            detail_add_slot
        } else if selfillum_mask_slot != 0 && !vmt.is_two_texture {
            extra |= MAT_EXTRA_SELFILLUM_MASK;
            selfillum_mask_slot
        } else if anim_base_meta != 0 && !vmt.is_two_texture {
            extra |= MAT_EXTRA_ANIM_BASE;
            let fps_q4 = (vmt.animated_base_fps * 16.0).round().clamp(1.0, 65535.0) as u32;
            (anim_base_meta as u32) | (fps_q4 << 16)
        } else {
            tex2_slot
        };
        let si_r = (vmt.selfillum_tint[0].clamp(0.0, 2.0) * 127.0).round() as u32;
        let si_g = (vmt.selfillum_tint[1].clamp(0.0, 2.0) * 127.0).round() as u32;
        let si_b = (vmt.selfillum_tint[2].clamp(0.0, 2.0) * 127.0).round() as u32;
        // Pack `$detailscale` as U4.4 fixed point (0.0..15.9375, e.g. 5.0 -> 80, 1.0 -> 16) in top byte!
        let detail_scale_q4 = (vmt.detail_scale.clamp(0.25, 15.9) * 16.0).round() as u32;
        let si_packed = (si_r & 0xFF)
            | ((si_g & 0xFF) << 8)
            | ((si_b & 0xFF) << 16)
            | ((detail_scale_q4 & 0xFF) << 24);

        let exp_factor = if vmt.phong_exponent_factor > 0.1 {
            vmt.phong_exponent_factor
        } else {
            150.0
        };
        let packed_tex = (albedo_slot & 0xFFFF) | ((bump_slot & 0xFFFF) << 16);
        let global_mat_len = mat_id_base + materials.len();
        let mat_idx = if global_mat_len < 65535 {
            let id = global_mat_len as u32;
            let packed_flags_self = (f & 0xFFFF) | ((id & 0xFFFF) << 16);
            materials.push(GpuModelMaterial {
                phong_params: if is_refract_glass {
                    [64.0, 1.15, exp_factor, 0.0]
                } else {
                    [
                        vmt.phong_exponent,
                        vmt.phong_boost,
                        exp_factor,
                        if vmt.phong_albedo_tint { 1.0 } else { 0.0 },
                    ]
                },
                fresnel_rim: [
                    vmt.phong_fresnel_ranges[0],
                    vmt.phong_fresnel_ranges[1],
                    vmt.phong_fresnel_ranges[2],
                    vmt.rimlight_exponent,
                ],
                env_rim_tint: if is_refract_glass {
                    [0.65, 0.72, 0.80, 0.0]
                } else {
                    [
                        vmt.envmap_tint[0],
                        vmt.envmap_tint[1],
                        vmt.envmap_tint[2],
                        vmt.rimlight_boost,
                    ]
                },
                tex_slots: [lightwarp_slot, phong_exp_slot, extra, si_packed],
                scroll_vel: [
                    vmt.scroll1_vel[0],
                    vmt.scroll1_vel[1],
                    vmt.scroll2_vel[0],
                    vmt.scroll2_vel[1],
                ],
                fx_params,
                fx_color: if is_refract_glass {
                    [0.08, 0.12, 0.16, 0.0]
                } else if !vmt.is_modulate
                    && !vmt.unlit
                    && (uses_item_tint || vmt.blend_tint_by_base_alpha)
                {
                    // Valve `SetModulationPixelShaderDynamicState_LinearColorSpace`:
                    // `$colortint_base` / `$color2` is authored in sRGB and linearized into shader space!
                    let c = vmt.colortint_base.unwrap_or(vmt.color_tint);
                    [
                        srgb_to_linear_ch(c[0]),
                        srgb_to_linear_ch(c[1]),
                        srgb_to_linear_ch(c[2]),
                        vmt.detail_blend_factor,
                    ]
                } else {
                    [
                        vmt.color_tint[0],
                        vmt.color_tint[1],
                        vmt.color_tint[2],
                        vmt.detail_blend_factor,
                    ]
                },
                fx_slots: [fx_slot_x, char_cm_slot, packed_tex, packed_flags_self],
            });
            id
        } else {
            0
        };

        let packed_flags = (f & 0xFFFF) | ((mat_idx & 0xFFFF) << 16);
        mat_cache.insert(mat_path.clone(), (packed_tex, packed_flags, blend_pass));
    }
}

#[allow(clippy::too_many_arguments)]
fn pack_weapon_mesh(
    parsed: ParsedMdl,
    path: &str,
    skin_mats: &[Vec<Option<String>>; 2],
    has_skin1: bool,
    mat_cache: &FxHashMap<String, MatCacheEntry>,
    vertices: &mut Vec<ModelVertex>,
    indices: &mut Vec<u32>,
    remap: &mut ModelRemapScratch,
) -> Option<WeaponMesh> {
    pack_weapon_mesh_ref(&parsed, path, skin_mats, has_skin1, mat_cache, vertices, indices, remap)
}

#[allow(clippy::too_many_arguments)]
fn pack_weapon_mesh_ref(
    parsed: &ParsedMdl,
    path: &str,
    skin_mats: &[Vec<Option<String>>; 2],
    has_skin1: bool,
    mat_cache: &FxHashMap<String, MatCacheEntry>,
    vertices: &mut Vec<ModelVertex>,
    indices: &mut Vec<u32>,
    remap: &mut ModelRemapScratch,
) -> Option<WeaponMesh> {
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

    let s0 = append_submeshes_by_pass(
        parsed,
        &parsed.submeshes,
        &skin_mats[0],
        mat_cache,
        vertices,
        indices,
        remap,
    );
    if s0.is_empty() {
        return None;
    }
    let s1 = if has_skin1 {
        let s = append_submeshes_by_pass(
            parsed,
            &parsed.submeshes,
            &skin_mats[1],
            mat_cache,
            vertices,
            indices,
            remap,
        );
        if s.is_empty() { s0 } else { s }
    } else {
        s0
    };

    let muzzle_attachment = parsed
        .attachments
        .iter()
        .find(|a| a.name.eq_ignore_ascii_case("muzzle"))
        .or_else(|| {
            parsed
                .attachments
                .iter()
                .find(|a| a.name.eq_ignore_ascii_case("muzzle_flash"))
        })
        .cloned();

    let path_lower = path.replace('\\', "/").to_ascii_lowercase();
    let stance_by_class = std::array::from_fn(|cid| classify_weapon_stance(cid, &path_lower));
    let is_tfc_sniper = path_lower.contains("tfc_sniper");
    let local_binds = build_child_local_binds(&parsed.bones);
    let barrel_bone_idx = parsed
        .bones
        .iter()
        .position(|b| b.name.eq_ignore_ascii_case("barrel"));

    Some(WeaponMesh {
        skins: [s0, s1],
        bones: parsed.bones.clone(),
        local_binds,
        barrel_bone_idx,
        class_bone_maps: Arc::new(std::array::from_fn(|_| OnceLock::new())),
        root_pose_to_bone,
        use_left_hand,
        path_lower,
        stance_by_class,
        is_tfc_sniper,
        muzzle_attachment,
    })
}

fn append_submesh_one(
    parsed: &ParsedMdl,
    sub: &MdlSubmesh,
    tex_id: u32,
    flags: u32,
    vertices: &mut Vec<ModelVertex>,
    indices: &mut Vec<u32>,
    remap: &mut ModelRemapScratch,
) {
    let n_verts = parsed.vertices.len();
    let base_v = vertices.len() as u32;
    remap.begin(n_verts);
    let stamp_cur = remap.cur;
    indices.reserve(sub.indices.len());

    for &src_idx in &sub.indices {
        let si = src_idx as usize;
        let local = if remap.stamp[si] == stamp_cur {
            remap.val[si]
        } else {
            let mv = parsed.vertices[si];
            let id = (vertices.len() as u32) - base_v;
            let bw = [
                (mv.bone_weights[0].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                (mv.bone_weights[1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                (mv.bone_weights[2].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                (mv.bone_weights[3].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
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
            remap.stamp[si] = stamp_cur;
            remap.val[si] = id;
            id
        };
        indices.push(base_v + local);
    }
}

fn append_submeshes_preresolved(
    parsed: &ParsedMdl,
    submeshes: &[MdlSubmesh],
    mat_paths: &[Option<String>],
    mat_cache: &FxHashMap<String, MatCacheEntry>,
    vertices: &mut Vec<ModelVertex>,
    indices: &mut Vec<u32>,
    remap: &mut ModelRemapScratch,
) -> MeshSlice {
    let first_index = indices.len() as u32;
    for (sub_i, sub) in submeshes.iter().enumerate() {
        let (tex_id, flags, _) = mat_paths
            .get(sub_i)
            .and_then(|o| o.as_ref())
            .and_then(|mp| mat_cache.get(mp).copied())
            .unwrap_or((0, 0, ModelBlendPass::Opaque));
        append_submesh_one(parsed, sub, tex_id, flags, vertices, indices, remap);
    }
    MeshSlice {
        first_index,
        index_count: (indices.len() as u32) - first_index,
    }
}

fn append_submeshes_by_pass(
    parsed: &ParsedMdl,
    submeshes: &[MdlSubmesh],
    mat_paths: &[Option<String>],
    mat_cache: &FxHashMap<String, MatCacheEntry>,
    vertices: &mut Vec<ModelVertex>,
    indices: &mut Vec<u32>,
    remap: &mut ModelRemapScratch,
) -> ModelSlices {
    let mut out = ModelSlices::default();
    let mut has_pass = [false; 5];
    for sub_i in 0..submeshes.len() {
        let pass = mat_paths
            .get(sub_i)
            .and_then(|o| o.as_ref())
            .and_then(|mp| mat_cache.get(mp).map(|e| e.2))
            .unwrap_or(ModelBlendPass::Opaque);
        has_pass[pass as usize] = true;
    }
    let passes = [
        ModelBlendPass::Opaque,
        ModelBlendPass::OpaqueNoCull,
        ModelBlendPass::Translucent,
        ModelBlendPass::Additive,
        ModelBlendPass::Mod2x,
    ];
    for target_pass in passes {
        if !has_pass[target_pass as usize] {
            continue;
        }
        let first_index = indices.len() as u32;
        for (sub_i, sub) in submeshes.iter().enumerate() {
            let (tex_id, flags, pass) = mat_paths
                .get(sub_i)
                .and_then(|o| o.as_ref())
                .and_then(|mp| mat_cache.get(mp).copied())
                .unwrap_or((0, 0, ModelBlendPass::Opaque));
            if pass != target_pass {
                continue;
            }
            append_submesh_one(parsed, sub, tex_id, flags, vertices, indices, remap);
        }
        let slice = MeshSlice {
            first_index,
            index_count: (indices.len() as u32) - first_index,
        };
        match target_pass {
            ModelBlendPass::Opaque => out.opaque = slice,
            ModelBlendPass::OpaqueNoCull => out.opaque_nocull = slice,
            ModelBlendPass::Translucent => out.translucent = slice,
            ModelBlendPass::Additive => out.additive = slice,
            ModelBlendPass::Mod2x => out.mod2x = slice,
        }
    }
    out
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

// =============================================================================
// ZERO-COPY BINARY DISK CACHES: `BaseModelCache` (`base_*.dfbase`) &
// Per-Demo `ClassModelPack` Delta (`dmod_*.dfmod`)
// =============================================================================

const BASE_MODEL_CACHE_MAGIC: &[u8; 8] = b"DFBAS001";
const DEMO_MODEL_CACHE_MAGIC: &[u8; 8] = b"DFMOD001";

#[inline]
fn blend_pass_to_u8(p: ModelBlendPass) -> u8 {
    match p {
        ModelBlendPass::Opaque => 0,
        ModelBlendPass::OpaqueNoCull => 1,
        ModelBlendPass::Translucent => 2,
        ModelBlendPass::Additive => 3,
        ModelBlendPass::Mod2x => 4,
    }
}

#[inline]
fn u8_to_blend_pass(v: u8) -> Option<ModelBlendPass> {
    Some(match v {
        0 => ModelBlendPass::Opaque,
        1 => ModelBlendPass::OpaqueNoCull,
        2 => ModelBlendPass::Translucent,
        3 => ModelBlendPass::Additive,
        4 => ModelBlendPass::Mod2x,
        _ => return None,
    })
}

#[inline]
fn weapon_stance_to_u8(s: WeaponStance) -> u8 {
    s as u8
}

#[inline]
fn u8_to_weapon_stance(v: u8) -> Option<WeaponStance> {
    Some(match v {
        0 => WeaponStance::Primary,
        1 => WeaponStance::Secondary,
        2 => WeaponStance::Melee,
        3 => WeaponStance::Building,
        4 => WeaponStance::BuildingDeployed,
        5 => WeaponStance::Pda,
        _ => return None,
    })
}

fn write_weapon_mesh<W: std::io::Write>(
    w: &mut crate::cache::BinWriter<W>,
    wm: &WeaponMesh,
) -> std::io::Result<()> {
    w.write_pod(&wm.skins)?;
    w.write_vec(&wm.bones, |w, b| b.write_binary(w))?;
    w.write_pod_slice(&wm.local_binds)?;
    w.write_opt(wm.barrel_bone_idx.as_ref(), |w, &v| w.write_usize(v))?;
    w.write_mat3x4(&wm.root_pose_to_bone)?;
    w.write_bool(wm.use_left_hand)?;
    w.write_str(&wm.path_lower)?;
    for &st in &wm.stance_by_class {
        w.write_u8(weapon_stance_to_u8(st))?;
    }
    w.write_bool(wm.is_tfc_sniper)?;
    w.write_opt(wm.muzzle_attachment.as_ref(), |w, a| a.write_binary(w))
}

fn read_weapon_mesh(r: &mut crate::cache::BinReader) -> Option<WeaponMesh> {
    let skins = r.read_pod()?;
    let bones = r.read_vec(MdlBone::read_binary)?;
    let local_binds = r.read_pod_vec()?;
    let barrel_bone_idx = r.read_opt(|r| r.read_usize())?;
    let root_pose_to_bone = r.read_mat3x4()?;
    let use_left_hand = r.read_bool()?;
    let path_lower = r.read_string()?;
    let mut stance_by_class = [WeaponStance::Primary; 10];
    for st in &mut stance_by_class {
        *st = u8_to_weapon_stance(r.read_u8()?)?;
    }
    let is_tfc_sniper = r.read_bool()?;
    let muzzle_attachment = r.read_opt(MdlAttachment::read_binary)?;
    Some(WeaponMesh {
        skins,
        bones,
        local_binds,
        barrel_bone_idx,
        class_bone_maps: Arc::new(std::array::from_fn(|_| OnceLock::new())),
        root_pose_to_bone,
        use_left_hand,
        path_lower,
        stance_by_class,
        is_tfc_sniper,
        muzzle_attachment,
    })
}

fn write_wearable_mesh<W: std::io::Write>(
    w: &mut crate::cache::BinWriter<W>,
    wm: &WearableMesh,
) -> std::io::Result<()> {
    w.write_pod_slice(&wm.skins)?;
    w.write_vec(&wm.bodyparts, |w, bp| {
        w.write_str(&bp.name)?;
        w.write_u32(bp.base)?;
        w.write_vec(&bp.variants, |w, skins| w.write_pod_slice(skins))
    })?;
    w.write_vec(&wm.bones, |w, b| b.write_binary(w))?;
    w.write_pod_slice(&wm.local_binds)?;
    w.write_f32x3(wm.local_com)?;
    w.write_f32(wm.local_radius)
}

fn read_wearable_mesh(r: &mut crate::cache::BinReader) -> Option<WearableMesh> {
    let skins = r.read_pod_vec()?;
    let bodyparts = r.read_vec(|r| {
        Some(WearableBodyPart {
            name: r.read_string()?,
            base: r.read_u32()?,
            variants: r.read_vec(|r| r.read_pod_vec())?,
        })
    })?;
    let bones = r.read_vec(MdlBone::read_binary)?;
    let local_binds = r.read_pod_vec()?;
    let local_com = r.read_f32x3()?;
    let local_radius = r.read_f32()?;
    Some(WearableMesh {
        skins,
        bodyparts,
        bones,
        local_binds,
        class_bone_maps: Arc::new(std::array::from_fn(|_| OnceLock::new())),
        local_com,
        local_radius,
    })
}

fn write_vm_arm_pack<W: std::io::Write>(
    w: &mut crate::cache::BinWriter<W>,
    vp: &ViewModelArmPack,
) -> std::io::Result<()> {
    w.write_pod(&vp.skins)?;
    vp.anim.write_binary(w)
}

fn read_vm_arm_pack(r: &mut crate::cache::BinReader) -> Option<ViewModelArmPack> {
    Some(ViewModelArmPack {
        skins: r.read_pod()?,
        anim: ViewModelAnimSet::read_binary(r)?,
    })
}

fn write_dyn_entry<W: std::io::Write>(
    w: &mut crate::cache::BinWriter<W>,
    e: &DynamicModelEntry,
    prop_anim_ptrs: &mut FxHashMap<usize, u32>,
    uniq_prop_anims: &mut Vec<Arc<PropAnimSet>>,
) -> std::io::Result<()> {
    w.write_pod(&e.slices)?;
    w.write_vec(&e.bodyparts, |w, bp| {
        w.write_u32(bp.base)?;
        w.write_pod_slice(&bp.variants)
    })?;
    match e.prop_anim {
        None => w.write_u32(u32::MAX)?,
        Some(ref pa) => {
            let ptr = Arc::as_ptr(pa) as usize;
            let idx = *prop_anim_ptrs.entry(ptr).or_insert_with(|| {
                let i = uniq_prop_anims.len() as u32;
                uniq_prop_anims.push(Arc::clone(pa));
                i
            });
            w.write_u32(idx)?;
        }
    }
    w.write_bool(e.is_y_aligned_proj)?;
    w.write_bool(e.has_geometry)?;
    w.write_u8(e.prop_flags)?;
    w.write_f32(e.bound_radius)
}

fn read_dyn_entry(
    r: &mut crate::cache::BinReader,
    prop_anims: &[Arc<PropAnimSet>],
) -> Option<DynamicModelEntry> {
    let slices = r.read_pod()?;
    let bodyparts = r.read_vec(|r| {
        Some(DynamicBodyPart {
            base: r.read_u32()?,
            variants: r.read_pod_vec()?,
        })
    })?;
    let pa_idx = r.read_u32()?;
    let prop_anim = if pa_idx == u32::MAX {
        None
    } else {
        Some(Arc::clone(prop_anims.get(pa_idx as usize)?))
    };
    let is_y_aligned_proj = r.read_bool()?;
    let has_geometry = r.read_bool()?;
    let prop_flags = r.read_u8()?;
    let bound_radius = r.read_f32()?;
    Some(DynamicModelEntry {
        slices,
        bodyparts,
        prop_anim,
        is_y_aligned_proj,
        has_geometry,
        prop_flags,
        bound_radius,
    })
}

const BASE_TAIL_SENTINEL: u32 = 0xBA5E_7A11;
const BASE_EOF_SENTINEL: u32 = 0xBA5E_E0F0;

impl BaseModelCache {
    fn save_cached(&self, path: &Path, fp: u64) {
        let (vtf_cache, mat_cache) = self.caches.get();
        let _ = crate::cache::save_atomic(
            path,
            BASE_MODEL_CACHE_MAGIC,
            crate::cache::CACHE_ABI_VERSION,
            fp,
            |w| {
                w.write_pod_slice(&self.vertices)?;
                w.write_pod_slice(&self.indices)?;
                w.write_pod_slice(&self.materials)?;
                w.write_vec(&self.textures, |w, t| w.write_decoded_vtf(t))?;
                w.write_vec(&self.cubemaps, |w, c| w.write_decoded_cubemap(c))?;
                w.write_pod(&self.class_meshes)?;
                for bps in &self.class_bodyparts {
                    w.write_vec(bps, |w, bp| {
                        w.write_u32(bp.base)?;
                        w.write_u32(bp.hide_bit)?;
                        w.write_pod_slice(&bp.variants)
                    })?;
                }
                for hbs in &self.class_hitboxes {
                    w.write_vec(hbs, |w, hb| hb.write_binary(w))?;
                }
                for anim_opt in &self.class_anims {
                    w.write_opt(anim_opt.as_deref(), |w, a| a.write_binary(w))?;
                }
                for rag_opt in &self.class_ragdolls {
                    w.write_opt(rag_opt.as_deref(), |w, r| r.write_binary(w))?;
                }
                for gibs in &self.class_gibs {
                    w.write_vec(gibs, |w, g| {
                        w.write_pod(&g.skins)?;
                        g.proxy.write_binary(w)?;
                        w.write_f32(g.fade_time)?;
                        w.write_bool(g.is_head)
                    })?;
                }
                w.write_u32(self.burn_detail_tex_id)?;
                w.write_u32(self.burn_detail_meta)?;
                w.write_pod(&self.invuln_mat_ids)?;
                w.write_u16(self.gold_mat_id)?;
                w.write_u16(self.ice_mat_id)?;
                w.write_u32(self.special_mat_assets.water_bump_tex_id)?;
                w.write_u32(self.special_mat_assets.water_bump_meta)?;
                w.write_u32(self.special_mat_assets.invun_red_cm_slot)?;
                w.write_u32(self.special_mat_assets.cubemapper_cm_slot)?;
                w.write_opt(self.invuln_overlay_normal.as_deref(), |w, v| {
                    w.write_decoded_vtf(v)
                })?;
                w.write_opt(self.invuln_overlay_tint.as_deref(), |w, v| {
                    w.write_decoded_vtf(v)
                })?;
                for weap_opt in &self.class_default_weapons {
                    w.write_opt(weap_opt.as_ref(), write_weapon_mesh)?;
                }
                self.item_schema.write_binary(w)?;
                w.write_pod(&self.rocket_mesh)?;
                self.char_fast_idx.write_binary(w)?;

                // Write vtf_cache + mat_cache at the very end so `dmod` cache hits skip parsing them!
                w.write_u32(BASE_TAIL_SENTINEL)?;
                w.write_u32(vtf_cache.len() as u32)?;
                for (k, &v) in vtf_cache {
                    w.write_str(k)?;
                    w.write_u32(v)?;
                }
                w.write_u32(mat_cache.len() as u32)?;
                for (k, &(t, fl, pass)) in mat_cache {
                    w.write_str(k)?;
                    w.write_u32(t)?;
                    w.write_u32(fl)?;
                    w.write_u8(blend_pass_to_u8(pass))?;
                }
                w.write_u32(BASE_EOF_SENTINEL)
            },
        );
    }

    fn load_cached(path: &Path, fp: u64, tf_dir: &Path) -> Option<Self> {
        let mut r = crate::cache::BinReader::open(
            path,
            BASE_MODEL_CACHE_MAGIC,
            crate::cache::CACHE_ABI_VERSION,
            fp,
        )?;
        r.backing().advise_willneed();
        let vertices = r.read_pod_buf()?;
        let indices = r.read_pod_buf()?;
        let materials = r.read_pod_buf()?;
        let textures = r.read_vec(|r| r.read_decoded_vtf().map(Arc::new))?;
        let cubemaps = r.read_vec(|r| r.read_decoded_cubemap().map(Arc::new))?;

        let class_meshes = r.read_pod()?;
        let mut class_bodyparts: [Vec<BodyPartSlices>; 10] = std::array::from_fn(|_| Vec::new());
        for slot in &mut class_bodyparts {
            *slot = r.read_vec(|r| {
                Some(BodyPartSlices {
                    base: r.read_u32()?,
                    hide_bit: r.read_u32()?,
                    variants: r.read_pod_vec()?,
                })
            })?;
        }
        let mut class_hitboxes: [Vec<MdlHitbox>; 10] = std::array::from_fn(|_| Vec::new());
        for slot in &mut class_hitboxes {
            *slot = r.read_vec(MdlHitbox::read_binary)?;
        }
        let mut class_anims: [Option<Arc<ClassAnimSet>>; 10] = std::array::from_fn(|_| None);
        for slot in &mut class_anims {
            *slot = r.read_opt(ClassAnimSet::read_binary)?.map(Arc::new);
        }
        let mut class_ragdolls: [Option<Arc<RagdollRig>>; 10] = std::array::from_fn(|_| None);
        for slot in &mut class_ragdolls {
            *slot = r.read_opt(RagdollRig::read_binary)?.map(Arc::new);
        }
        let mut class_gibs: [Vec<GibPieceMesh>; 10] = std::array::from_fn(|_| Vec::new());
        for slot in &mut class_gibs {
            *slot = r.read_vec(|r| {
                Some(GibPieceMesh {
                    skins: r.read_pod()?,
                    proxy: GibPieceProxy::read_binary(r)?,
                    fade_time: r.read_f32()?,
                    is_head: r.read_bool()?,
                })
            })?;
        }

        let burn_detail_tex_id = r.read_u32()?;
        let burn_detail_meta = r.read_u32()?;
        let invuln_mat_ids = r.read_pod()?;
        let gold_mat_id = r.read_u16()?;
        let ice_mat_id = r.read_u16()?;
        let special_mat_assets = SpecialMatAssets {
            water_bump_tex_id: r.read_u32()?,
            water_bump_meta: r.read_u32()?,
            invun_red_cm_slot: r.read_u32()?,
            cubemapper_cm_slot: r.read_u32()?,
        };
        let invuln_overlay_normal = r.read_opt(|r| r.read_decoded_vtf())?.map(Arc::new);
        let invuln_overlay_tint = r.read_opt(|r| r.read_decoded_vtf())?.map(Arc::new);

        let mut class_default_weapons: [Option<WeaponMesh>; 10] = std::array::from_fn(|_| None);
        for slot in &mut class_default_weapons {
            *slot = r.read_opt(read_weapon_mesh)?;
        }
        let item_schema = Arc::new(ItemSchema::read_binary(&mut r)?);
        let rocket_mesh = r.read_pod()?;
        let char_fast_idx = CharFastIndex::read_binary(&mut r)?;

        if r.read_u32()? != BASE_TAIL_SENTINEL {
            return None;
        }
        let tail_start = r.pos();
        let file_len = r.backing().len();
        if file_len < tail_start + 4 {
            return None;
        }
        let eof_bytes: [u8; 4] = r.backing().as_slice()[file_len - 4..file_len].try_into().ok()?;
        if u32::from_le_bytes(eof_bytes) != BASE_EOF_SENTINEL {
            return None;
        }
        let caches = LazyBaseCaches::lazy(Arc::clone(r.backing()), tail_start, file_len - 4);
        // PaintKitCatalog is lazy mmap (~0.4 ms) — load directly from proto_defs.vpd!
        let paintkit_catalog = Arc::new(PaintKitCatalog::load_from_tf_dir(tf_dir));
        Some(Self {
            vertices,
            indices,
            textures,
            cubemaps,
            materials,
            caches,
            class_meshes,
            class_bodyparts,
            class_hitboxes,
            class_anims,
            class_ragdolls,
            class_gibs,
            burn_detail_tex_id,
            burn_detail_meta,
            invuln_mat_ids,
            gold_mat_id,
            ice_mat_id,
            special_mat_assets,
            invuln_overlay_normal,
            invuln_overlay_tint,
            class_default_weapons,
            item_schema,
            paintkit_catalog,
            rocket_mesh,
            char_fast_idx,
        })
    }
}

impl ClassModelPack {
    fn save_delta_cached(&self, path: &Path, fp: u64, base_t: usize) {
        if self.textures.len() < base_t {
            return;
        }
        let _ = crate::cache::save_atomic(
            path,
            DEMO_MODEL_CACHE_MAGIC,
            crate::cache::CACHE_ABI_VERSION,
            fp,
            |w| {
                w.write_usize(self.base_vertices.len())?;
                w.write_usize(self.base_indices.len())?;
                w.write_usize(self.base_materials.len())?;
                w.write_usize(base_t)?;

                // Store DELTA-ONLY geometry & materials (~50-60 MiB smaller per demo than duplicating
                // BaseModelCache!) mapped zero-copy via `PodBuf::Mmap` on warm hits!
                w.write_pod_slice(&self.vertices)?;
                w.write_pod_slice(&self.indices)?;
                w.write_pod_slice(&self.materials)?;
                self.char_fast_idx.write_binary(w)?;
                w.write_vec(&self.textures[base_t..], |w, t| w.write_decoded_vtf(t))?;

                for slot in &self.viewmodel_arms_by_class {
                    w.write_opt(slot.as_ref(), write_vm_arm_pack)?;
                }
                w.write_u32(self.precache_vm_arms.len() as u32)?;
                for (&mi, vp) in &self.precache_vm_arms {
                    w.write_u16(mi)?;
                    write_vm_arm_pack(w, vp)?;
                }

                w.write_u32(self.precache_weapons.len() as u32)?;
                for (&mi, wm) in &self.precache_weapons {
                    w.write_u16(mi)?;
                    write_weapon_mesh(w, wm)?;
                }
                w.write_u32(self.precache_wearables.len() as u32)?;
                for (&mi, wm) in &self.precache_wearables {
                    w.write_u16(mi)?;
                    write_wearable_mesh(w, wm)?;
                }

                let mut prop_anim_ptrs: FxHashMap<usize, u32> = FxHashMap::default();
                let mut uniq_prop_anims: Vec<Arc<PropAnimSet>> = Vec::new();
                for e in self.precache_props.values() {
                    if let Some(ref pa) = e.prop_anim {
                        let ptr = Arc::as_ptr(pa) as usize;
                        prop_anim_ptrs.entry(ptr).or_insert_with(|| {
                            let i = uniq_prop_anims.len() as u32;
                            uniq_prop_anims.push(Arc::clone(pa));
                            i
                        });
                    }
                }
                for list in self.path_props.values() {
                    for (_, e) in list {
                        if let Some(ref pa) = e.prop_anim {
                            let ptr = Arc::as_ptr(pa) as usize;
                            prop_anim_ptrs.entry(ptr).or_insert_with(|| {
                                let i = uniq_prop_anims.len() as u32;
                                uniq_prop_anims.push(Arc::clone(pa));
                                i
                            });
                        }
                    }
                }
                w.write_vec(&uniq_prop_anims, |w, pa| pa.write_binary(w))?;

                w.write_u32(self.precache_props.len() as u32)?;
                for (&(mi, sk), e) in &self.precache_props {
                    w.write_u16(mi)?;
                    w.write_i32(sk)?;
                    write_dyn_entry(w, e, &mut prop_anim_ptrs, &mut uniq_prop_anims)?;
                }
                w.write_u32(self.path_props.len() as u32)?;
                for (p, list) in &self.path_props {
                    w.write_str(p)?;
                    w.write_u32(list.len() as u32)?;
                    for (sk, e) in list {
                        w.write_i32(*sk)?;
                        write_dyn_entry(w, e, &mut prop_anim_ptrs, &mut uniq_prop_anims)?;
                    }
                }

                w.write_u32(self.weapon_attachments.len() as u32)?;
                for (p, wm) in &self.weapon_attachments {
                    w.write_str(p)?;
                    write_wearable_mesh(w, wm)?;
                }
                w.write_u32(self.weapon_extra_skins.len() as u32)?;
                for (&(mi, sk), sl) in &self.weapon_extra_skins {
                    w.write_u16(mi)?;
                    w.write_usize(sk)?;
                    w.write_pod(sl)?;
                }
                w.write_u32(self.paintkit_weapons.len() as u32)?;
                for (&(cid, mi, team), sl) in &self.paintkit_weapons {
                    w.write_u16(cid)?;
                    w.write_u16(mi)?;
                    w.write_u8(team)?;
                    w.write_pod(sl)?;
                }
                w.write_usize(self.loaded_dynamic_models)?;
                w.write_usize(self.loaded_wearables)
            },
        );
    }

    fn load_delta_cached(path: &Path, fp: u64, base: &BaseModelCache) -> Option<Self> {
        let mut r = crate::cache::BinReader::open(
            path,
            DEMO_MODEL_CACHE_MAGIC,
            crate::cache::CACHE_ABI_VERSION,
            fp,
        )?;
        r.backing().advise_willneed();
        let base_v = r.read_usize()?;
        let base_i = r.read_usize()?;
        let base_m = r.read_usize()?;
        let base_t = r.read_usize()?;
        if base_v != base.vertices.len()
            || base_i != base.indices.len()
            || base_m != base.materials.len()
            || base_t != base.textures.len()
        {
            return None;
        }

        let delta_vertices: crate::cache::PodBuf<ModelVertex> = r.read_pod_buf()?;
        let delta_indices: crate::cache::PodBuf<u32> = r.read_pod_buf()?;
        let delta_materials: crate::cache::PodBuf<GpuModelMaterial> = r.read_pod_buf()?;
        let char_fast_idx = CharFastIndex::read_binary(&mut r)?;
        let delta_t: Vec<Arc<DecodedVtf>> = r.read_vec(|r| r.read_decoded_vtf().map(Arc::new))?;

        let mut viewmodel_arms_by_class: [Option<ViewModelArmPack>; 10] =
            std::array::from_fn(|_| None);
        for slot in &mut viewmodel_arms_by_class {
            *slot = r.read_opt(read_vm_arm_pack)?;
        }
        let n_pvm = r.read_u32()? as usize;
        let mut precache_vm_arms = FxHashMap::with_capacity_and_hasher(n_pvm, Default::default());
        for _ in 0..n_pvm {
            let mi = r.read_u16()?;
            let vp = read_vm_arm_pack(&mut r)?;
            precache_vm_arms.insert(mi, vp);
        }

        let n_pw = r.read_u32()? as usize;
        let mut precache_weapons = FxHashMap::with_capacity_and_hasher(n_pw, Default::default());
        for _ in 0..n_pw {
            let mi = r.read_u16()?;
            let wm = read_weapon_mesh(&mut r)?;
            precache_weapons.insert(mi, wm);
        }
        let n_pwr = r.read_u32()? as usize;
        let mut precache_wearables =
            FxHashMap::with_capacity_and_hasher(n_pwr, Default::default());
        for _ in 0..n_pwr {
            let mi = r.read_u16()?;
            let wm = read_wearable_mesh(&mut r)?;
            precache_wearables.insert(mi, wm);
        }

        let uniq_prop_anims: Vec<Arc<PropAnimSet>> =
            r.read_vec(|r| PropAnimSet::read_binary(r).map(Arc::new))?;

        let n_pp = r.read_u32()? as usize;
        let mut precache_props = FxHashMap::with_capacity_and_hasher(n_pp, Default::default());
        for _ in 0..n_pp {
            let mi = r.read_u16()?;
            let sk = r.read_i32()?;
            let e = read_dyn_entry(&mut r, &uniq_prop_anims)?;
            precache_props.insert((mi, sk), e);
        }
        let n_pathp = r.read_u32()? as usize;
        let mut path_props = FxHashMap::with_capacity_and_hasher(n_pathp, Default::default());
        for _ in 0..n_pathp {
            let p = r.read_string()?;
            let cnt = r.read_u32()? as usize;
            let mut list = Vec::with_capacity(cnt);
            for _ in 0..cnt {
                let sk = r.read_i32()?;
                let e = read_dyn_entry(&mut r, &uniq_prop_anims)?;
                list.push((sk, e));
            }
            path_props.insert(p, list);
        }

        let n_att = r.read_u32()? as usize;
        let mut weapon_attachments =
            FxHashMap::with_capacity_and_hasher(n_att, Default::default());
        for _ in 0..n_att {
            let p = r.read_string()?;
            let wm = read_wearable_mesh(&mut r)?;
            weapon_attachments.insert(p, wm);
        }
        let n_es = r.read_u32()? as usize;
        let mut weapon_extra_skins = FxHashMap::with_capacity_and_hasher(n_es, Default::default());
        for _ in 0..n_es {
            let mi = r.read_u16()?;
            let sk = r.read_usize()?;
            let sl: ModelSlices = r.read_pod()?;
            weapon_extra_skins.insert((mi, sk), sl);
        }
        let n_pk = r.read_u32()? as usize;
        let mut paintkit_weapons = FxHashMap::with_capacity_and_hasher(n_pk, Default::default());
        for _ in 0..n_pk {
            let cid = r.read_u16()?;
            let mi = r.read_u16()?;
            let team = r.read_u8()?;
            let sl: ModelSlices = r.read_pod()?;
            paintkit_weapons.insert((cid, mi, team), sl);
        }
        let loaded_dynamic_models = r.read_usize()?;
        let loaded_wearables = r.read_usize()?;
        if !r.is_eof() {
            return None;
        }

        let mut pack = base.clone_into_pack_shell(
            delta_vertices,
            delta_indices,
            delta_materials,
            delta_t,
            char_fast_idx,
        );
        pack.viewmodel_arms_by_class = viewmodel_arms_by_class;
        pack.precache_vm_arms = precache_vm_arms;
        pack.precache_weapons = precache_weapons;
        pack.precache_wearables = precache_wearables;
        pack.precache_props = precache_props;
        pack.path_props = path_props;
        pack.weapon_attachments = weapon_attachments;
        pack.weapon_extra_skins = weapon_extra_skins;
        pack.paintkit_weapons = paintkit_weapons;
        pack.loaded_dynamic_models = loaded_dynamic_models;
        pack.loaded_wearables = loaded_wearables;
        Some(pack)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mdl::MdlVertex;

    #[test]
    fn append_submeshes_by_pass_buckets_hologram_additive_and_mod2x() {
        let v = MdlVertex {
            pos: [0.0, 0.0, 0.0],
            normal: [0.0, 0.0, 1.0],
            uv: [0.0, 0.0],
            bone_ids: [0; 4],
            bone_weights: [1.0, 0.0, 0.0, 0.0],
        };
        let parsed = ParsedMdl {
            checksum: 0,
            flags: 0,
            vertices: vec![v, v, v],
            submeshes: vec![
                MdlSubmesh { material_slot: 0, indices: vec![0, 1, 2] },
                MdlSubmesh { material_slot: 1, indices: vec![0, 1, 2] },
                MdlSubmesh { material_slot: 2, indices: vec![0, 1, 2] },
            ],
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
        let mats = vec![
            Some("models/effects/cappoint_beam_red".to_string()),
            Some("models/effects/cappoint_logo_red".to_string()),
            Some("models/effects/cappoint_logo_red_dark".to_string()),
        ];
        let mut mat_cache: FxHashMap<String, MatCacheEntry> = FxHashMap::default();
        mat_cache.insert(
            "models/effects/cappoint_beam_red".to_string(),
            (1, 0, ModelBlendPass::Additive),
        );
        mat_cache.insert(
            "models/effects/cappoint_logo_red".to_string(),
            (2, 0, ModelBlendPass::Additive),
        );
        mat_cache.insert(
            "models/effects/cappoint_logo_red_dark".to_string(),
            (3, 0, ModelBlendPass::Mod2x),
        );

        let mut verts = Vec::new();
        let mut indices = Vec::new();
        let mut remap = ModelRemapScratch::new();
        let slices = append_submeshes_by_pass(
            &parsed,
            &parsed.submeshes,
            &mats,
            &mat_cache,
            &mut verts,
            &mut indices,
            &mut remap,
        );
        assert!(slices.opaque.is_empty());
        assert!(slices.translucent.is_empty());
        assert_eq!(slices.additive.first_index, 0);
        assert_eq!(slices.additive.index_count, 6);
        assert_eq!(slices.mod2x.first_index, 6);
        assert_eq!(slices.mod2x.index_count, 3);

        let shifted = slices.shifted(100);
        assert!(shifted.opaque.is_empty());
        assert_eq!(shifted.additive.first_index, 100);
        assert_eq!(shifted.mod2x.first_index, 106);
    }

    #[test]
    fn loads_tf2_uber_invuln_skins_overrides_cubemaps_and_overlays() {
        let tf_dir = PathBuf::from(std::env::var("HOME").unwrap_or_default())
            .join(".local/share/Steam/steamapps/common/Team Fortress 2/tf");
        if !tf_dir.join("tf2_misc_dir.vpk").exists() {
            return;
        }
        let pack = ClassModelPack::load_from_tf_dir(&tf_dir);
        for cid in 1..=9 {
            for skin in 0..4 {
                assert!(
                    !pack.class_meshes[cid][skin].is_empty(),
                    "class {cid} skin {skin} should have geometry"
                );
            }
        }
        assert!(pack.cubemaps.len() >= 3, "expected fallback + invun_red + cubemapper cubemaps");
        assert!(pack.invuln_overlay_normal.is_some(), "missing invuln_overlay_normal.vtf");
        assert!(pack.invuln_overlay_tint.is_some(), "missing invuln_overlay.vtf");
        for (team_i, &mid) in pack.invuln_mat_ids.iter().enumerate() {
            assert!(mid != 0, "invuln_mat_ids[{team_i}] should be non-zero");
            let m = pack.material_at(mid as usize);
            let extra = m.tex_slots[2];
            assert!((extra & MAT_EXTRA_SELFILLUM_FRESNEL) != 0);
            assert!((extra & MAT_EXTRA_INVULN_PROXY) != 0);
            assert!((extra & MAT_EXTRA_ANIM_BUMP) != 0);
            assert_eq!(m.fx_slots[1], (team_i as u32) + 1);
            assert_eq!(m.fresnel_rim, [11.0, 1.0, 8.0, 11.0]);
            assert!((m.env_rim_tint[3] - 5.0).abs() < 1e-4);
            assert_eq!(m.fx_params[1], 18.0);
            assert_eq!(m.fx_params[2], 13.0);
            assert_ne!(m.fx_slots[2] & 0xFFFF, 0, "invulnfx albedo missing");
            assert_ne!(m.fx_slots[2] >> 16, 0, "invulnfx animated water bump missing");
        }
        // Verify Medic & Spy skin 2/3 vertices all resolved non-zero albedo (including backpack/mask `../../effects/invulnfx_*`!)
        for cid in [5usize, 8usize] {
            for skin in [2usize, 3usize] {
                let sl = pack.class_meshes[cid][skin];
                let start = sl.first_index as usize;
                let end = start + sl.index_count as usize;
                for i in start..end {
                    let vi = pack.index_at(i);
                    let v = pack.vertex_at(vi as usize);
                    assert_ne!(
                        v.tex_id & 0xFFFF,
                        0,
                        "class {cid} skin {skin} has unresolved material (albedo=0)"
                    );
                }
            }
        }
    }

    #[test]
    fn refract_scope_lens_routes_to_translucent_pass() {
        let tf_dir = PathBuf::from(std::env::var("HOME").unwrap_or_default())
            .join(".local/share/Steam/steamapps/common/Team Fortress 2/tf");
        if !tf_dir.join("tf2_misc_dir.vpk").exists() {
            return;
        }
        let assets = AssetStore::open_tf2(&tf_dir, None);
        let stock = StockAssetCache::for_tf_dir(&tf_dir);
        let mut textures = vec![Arc::new(DecodedVtf::solid_rgba8(
            1,
            1,
            vec![255, 255, 255, 255],
            true,
        ))];
        let mut materials = vec![GpuModelMaterial::default()];
        let mut vtf_cache = FxHashMap::default();
        let mut mat_cache = FxHashMap::default();
        let mats = vec![
            "models/weapons/c_items/c_bazaar_sniper_lens".to_string(),
            "models/props_gameplay/security_fence_light01_on".to_string(),
        ];
        resolve_and_load_materials_parallel(
            &assets,
            &stock,
            &mats,
            SpecialMatAssets::default(),
            &mut textures,
            0,
            &mut materials,
            &mut vtf_cache,
            &mut mat_cache,
            2,
            None,
        );
        let (_, lens_flags, lens_pass) = mat_cache[&mats[0]];
        assert_eq!(
            lens_pass,
            ModelBlendPass::Translucent,
            "Refract glass scope lens must use Translucent pass"
        );
        let lens_mat = materials[(lens_flags >> 16) as usize];
        assert_ne!(lens_mat.tex_slots[2] & MAT_EXTRA_REFRACT_GLASS, 0);
        assert_ne!(lens_mat.tex_slots[2] & MAT_EXTRA_TRANSLUCENT, 0);

        let (_, fence_flags, _) = mat_cache[&mats[1]];
        let fence_mat = materials[(fence_flags >> 16) as usize];
        assert_ne!(
            fence_mat.tex_slots[2] & MAT_EXTRA_SELFILLUM_MASK,
            0,
            "security_fence_light01_on must load $selfillummask"
        );
        assert_ne!(fence_mat.fx_slots[0], 0);
    }

    #[test]
    fn char_fast_index_extend_from_base_matches_full_build_bit_exact() {
        let fast_mat = GpuModelMaterial::default();
        let mut slow_mat = GpuModelMaterial::default();
        slow_mat.tex_slots[2] = MAT_EXTRA_UNLIT;
        let mut scroll_mat = GpuModelMaterial::default();
        scroll_mat.scroll_vel = [0.5, 0.0, 0.0, 0.0];

        let base_mats = vec![fast_mat, slow_mat, fast_mat];
        let delta_mats = vec![fast_mat, scroll_mat];
        let mut all_mats = base_mats.clone();
        all_mats.extend_from_slice(&delta_mats);

        let mk_v = |mat_id: u32| ModelVertex {
            pos: [0.0; 3],
            normal: [0.0, 0.0, 1.0],
            uv: [0.0; 2],
            tex_id: 1,
            flags: mat_id << 16,
            bone_ids: [0; 4],
            bone_weights: [255, 0, 0, 0],
        };

        for &(base_tris, delta_tris) in &[(0usize, 150usize), (128, 0), (64, 130), (65, 1), (73, 211)] {
            let mut base_verts = Vec::with_capacity(base_tris * 3);
            let mut base_inds = Vec::with_capacity(base_tris * 3);
            for t in 0..base_tris {
                let m = if t % 17 == 3 { 1 } else { 0 };
                for k in 0..3 {
                    let vi = (t * 3 + k) as u32;
                    base_verts.push(mk_v(if k == 1 { m } else { 0 }));
                    base_inds.push(vi);
                }
            }
            let base_v = base_verts.len() as u32;
            let mut delta_verts = Vec::with_capacity(delta_tris * 3);
            let mut delta_inds = Vec::with_capacity(delta_tris * 3);
            for t in 0..delta_tris {
                // Mix base material 1 (slow), delta material 4 (scroll/slow), and fast materials 0/3
                let m = match t % 19 {
                    2 => 1,
                    7 => 4,
                    _ => if t % 2 == 0 { 3 } else { 0 },
                };
                for k in 0..3 {
                    let local_vi = (t * 3 + k) as u32;
                    delta_verts.push(mk_v(if k == 2 { m } else { 3 }));
                    // Also test referencing a base vertex on every 11th delta triangle
                    if k == 0 && base_v > 0 && t % 11 == 0 {
                        delta_inds.push((t as u32) % base_v);
                    } else {
                        delta_inds.push(base_v + local_vi);
                    }
                }
            }

            let base_idx = CharFastIndex::build(&base_verts, &base_inds, &base_mats);
            let extended = CharFastIndex::extend_from_base(
                &base_idx,
                &base_verts,
                &delta_verts,
                base_inds.len(),
                &delta_inds,
                &base_mats,
                &delta_mats,
            );

            let mut all_verts = base_verts.clone();
            all_verts.extend_from_slice(&delta_verts);
            let mut all_inds = base_inds.clone();
            all_inds.extend_from_slice(&delta_inds);
            let expected = CharFastIndex::build(&all_verts, &all_inds, &all_mats);

            assert_eq!(extended.n_tris, expected.n_tris, "case ({base_tris}, {delta_tris})");
            assert_eq!(&*extended.slow_bits, &*expected.slow_bits, "slow_bits case ({base_tris}, {delta_tris})");
            assert_eq!(&*extended.word_prefix, &*expected.word_prefix, "word_prefix case ({base_tris}, {delta_tris})");

            // Verify slice_is_fast across boundaries straddling base -> delta & 64-tri word edges!
            let total_tris = base_tris + delta_tris;
            for start in (0..total_tris).step_by(7) {
                for len in [1usize, 3, 19, 64, 95] {
                    if start + len <= total_tris {
                        let sl = MeshSlice {
                            first_index: (start * 3) as u32,
                            index_count: (len * 3) as u32,
                        };
                        assert_eq!(
                            extended.slice_is_fast(sl),
                            expected.slice_is_fast(sl),
                            "slice_is_fast mismatch at ({start}, {len}) for ({base_tris}, {delta_tris})"
                        );
                    }
                }
            }
        }
    }
}
