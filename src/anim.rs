//! Valve StudioMDL v48 skeletal animation decoder & runtime GPU skinning pose evaluator.
//!
//! Decodes `models/player/<class>_animations.mdl` directly from TF2 VPKs using the exact
//! Valve RLE/compressed track formats (`Quaternion48`, `Quaternion64`, `Vector48`,
//! `mstudioanimvalue_t`) from `source-sdk-2013/src/public/{studio.h,bone_setup.cpp,compressed_vector.h}`.

use crate::mdl::{parse_mdl_bones, MdlBone};
use crate::vpk::AssetStore;
use std::collections::{HashMap, HashSet};

const STUDIO_ANIM_RAWPOS: u8 = 0x01;
const STUDIO_ANIM_RAWROT: u8 = 0x02;
const STUDIO_ANIM_ANIMPOS: u8 = 0x04;
const STUDIO_ANIM_ANIMROT: u8 = 0x08;
const STUDIO_ANIM_DELTA: u8 = 0x10;
const STUDIO_ANIM_RAWROT2: u8 = 0x20;
const STUDIO_LOOPING: i32 = 0x0001;
const STUDIO_OVERRIDE: i32 = 0x0800;

const MSTUDIO_ANIMDESC_SIZE: usize = 100;
const MSTUDIO_SEQDESC_SIZE: usize = 212;

/// One pre-decoded skeletal animation clip mapped onto the target mesh's bone indices.
#[derive(Debug, Clone)]
pub struct AnimClip {
    pub fps: f32,
    pub num_frames: usize,
    pub num_bones: usize,
    pub looping: bool,
    /// Flat `[frame * num_bones + bone]` local translation.
    pub pos: Vec<[f32; 3]>,
    /// Flat `[frame * num_bones + bone]` local unit quaternion `(x, y, z, w)`.
    pub quat: Vec<[f32; 4]>,
}

/// Third-person weapon locomotion stance matching TF2's `*_PRIMARY`, `*_SECONDARY`, `*_MELEE` pose sets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WeaponStance {
    Primary = 0,
    Secondary = 1,
    Melee = 2,
}

/// Classify a TF2 weapon model path into its third-person animation stance for a given `class_id` (1..=9).
pub fn classify_weapon_stance(class_id: usize, model_path_lower: &str) -> WeaponStance {
    let p = model_path_lower;
    if p.is_empty() {
        return WeaponStance::Primary;
    }
    // Melee weapons across all 9 classes + all-class melees
    if p.contains("shovel")
        || p.contains("pickaxe")
        || p.contains("market_gardener")
        || p.contains("whip")
        || p.contains("katana")
        || p.contains("bat")
        || p.contains("fish")
        || p.contains("candy_cane")
        || p.contains("boston_basher")
        || p.contains("fan_o_war")
        || p.contains("atomizer")
        || p.contains("wrap_assassin")
        || p.contains("bottle")
        || p.contains("sword")
        || p.contains("claymore")
        || p.contains("eyelander")
        || p.contains("scimitar")
        || p.contains("caber")
        || p.contains("golfclub")
        || p.contains("skullcutter")
        || p.contains("claidheamohmor")
        || p.contains("axe")
        || p.contains("axtinguisher")
        || p.contains("powerjack")
        || p.contains("homewrecker")
        || p.contains("back_scratcher")
        || p.contains("sledgehammer")
        || p.contains("neon_annihilator")
        || p.contains("hot_hand")
        || p.contains("fists")
        || p.contains("boxing")
        || p.contains("gloves")
        || p.contains("kgb")
        || p.contains("gru")
        || p.contains("warrior_spirit")
        || p.contains("eviction")
        || p.contains("wrench")
        || p.contains("jag")
        || p.contains("gunslinger")
        || p.contains("eureka")
        || p.contains("bonesaw")
        || p.contains("ubersaw")
        || p.contains("amputator")
        || p.contains("vitasaw")
        || p.contains("solemn")
        || p.contains("kukri")
        || p.contains("machete")
        || p.contains("shahanshah")
        || p.contains("shiv")
        || p.contains("bushwacka")
        || p.contains("knife")
        || p.contains("kunai")
        || p.contains("eternal_reward")
        || p.contains("big_earner")
        || p.contains("spycicle")
        || p.contains("pan")
        || p.contains("ham")
        || p.contains("sign")
        || p.contains("paintrain")
        || p.contains("necro_smasher")
        || p.contains("saxxy")
        || p.contains("crossing_guard")
    {
        return WeaponStance::Melee;
    }
    // Secondary weapons (note: Engineer Shotgun is Primary; Spy Revolver is Secondary!)
    if p.contains("medigun")
        || p.contains("sticky")
        || p.contains("scottish")
        || p.contains("quickiebomb")
        || p.contains("pistol")
        || p.contains("winger")
        || p.contains("pocket_pistol")
        || p.contains("lugermorph")
        || p.contains("flare")
        || p.contains("detonator")
        || p.contains("scorch")
        || p.contains("manmelter")
        || p.contains("thermal_thruster")
        || p.contains("gas_passer")
        || p.contains("smg")
        || p.contains("carbine")
        || p.contains("jar")
        || p.contains("urine")
        || p.contains("milk")
        || p.contains("bonk")
        || p.contains("crit_a_cola")
        || p.contains("cleaver")
        || p.contains("sandvich")
        || p.contains("banana")
        || p.contains("steak")
        || p.contains("dalokohs")
        || p.contains("wrangler")
        || p.contains("short_circuit")
        || p.contains("buff")
        || p.contains("banner")
        || p.contains("conch")
        || p.contains("bison")
        || p.contains("revolver")
        || p.contains("ambassador")
        || p.contains("letranger")
        || p.contains("diamondback")
        || p.contains("enforcer")
        || p.contains("sapper")
    {
        return WeaponStance::Secondary;
    }
    // Multi-class shotguns: Primary on Engineer (9), Secondary on Soldier (3)/Pyro (7)/Heavy (6)
    if (p.contains("shotgun") || p.contains("reserve_shooter") || p.contains("panic_attack") || p.contains("family_business"))
        && class_id != 9
    {
        return WeaponStance::Secondary;
    }
    WeaponStance::Primary
}

/// Complete locomotion set for one weapon stance (`PRIMARY`, `SECONDARY`, or `MELEE`).
#[derive(Debug, Clone)]
pub struct StanceClips {
    pub stand: AnimClip,
    pub crouch: AnimClip,
    pub airwalk: AnimClip,
    pub run_n: AnimClip,
    pub run_s: AnimClip,
    pub run_w: AnimClip,
    pub run_e: AnimClip,
}

/// Complete animation state & skeleton for one TF2 mercenary class (`1..=9`).
#[derive(Debug, Clone)]
pub struct ClassAnimSet {
    pub mesh_bones: Vec<MdlBone>,
    pub bone_name_to_idx: HashMap<String, usize>,
    pub head_bone_idx: Option<usize>,
    pub weapon_bone_idx: Option<usize>,
    pub weapon_bone_l_idx: Option<usize>,
    pub spine_pivot_idx: Option<usize>,
    pub upper_body_mask: Vec<bool>,
    pub stances: [StanceClips; 3], // 0 = Primary, 1 = Secondary, 2 = Melee
}

/// Result of bone-merging a cosmetic/hat or weapon onto an animated parent skeleton.
#[derive(Debug, Clone, Copy)]
pub enum BoneMergeResult {
    /// Single-bone (or rigid) attachment in parent-local Source Z-up space (uses 0 GPU bone slots!).
    Rigid([[f32; 4]; 3]),
    /// Multi-bone GPU-skinned attachment starting at `bone_offset` inside the frame bone SSBO.
    Skinned(u32),
}

/// First-person POV viewmodel (`c_<class>_arms.mdl` + `c_<class>_animations.mdl`) animation set
/// using Valve's exact `virtualmodel_t::AppendSequences` sequence table indexing.
#[derive(Debug, Clone)]
pub struct ViewModelAnimSet {
    pub mesh_bones: Vec<MdlBone>,
    pub bone_name_to_idx: HashMap<String, usize>,
    pub weapon_bone_idx: Option<usize>,
    pub weapon_bone_l_idx: Option<usize>,
    /// Decoded clips indexed by Valve virtual sequence ID (`CTFViewModel::m_nSequence`).
    pub seq_clips: HashMap<u16, AnimClip>,
    /// Virtual sequence IDs corresponding to active weapon firing/shooting (for POV muzzle flash & dlight!).
    pub fire_seqs: HashSet<u16>,
    /// Default fallback idle clip when `m_nSequence` isn't present or zero.
    pub fallback_idle: AnimClip,
}

impl ClassAnimSet {
    /// Load and pre-decode locomotion clips from `models/player/<cls>_animations.mdl`
    /// mapped cleanly onto `mesh_bones` (from `models/player/<cls>.mdl`).
    pub fn load(assets: &AssetStore, class_slug: &str, mesh_bones: Vec<MdlBone>) -> Option<Self> {
        if mesh_bones.is_empty() {
            return None;
        }
        let anim_path = format!("models/player/{class_slug}_animations.mdl");
        let anim_mdl = assets.read_file(&anim_path)?;
        if anim_mdl.len() < 200 || &anim_mdl[0..4] != b"IDST" {
            return None;
        }
        let anim_bones = parse_mdl_bones(&anim_mdl);
        if anim_bones.is_empty() {
            return None;
        }

        // Map `anim_bones` indices by lowercase bone name for O(1) mesh-to-anim matching
        let mut anim_by_name: HashMap<String, usize> = HashMap::with_capacity(anim_bones.len());
        for (i, b) in anim_bones.iter().enumerate() {
            anim_by_name.insert(b.name.to_ascii_lowercase(), i);
        }
        let mesh_to_anim: Vec<Option<usize>> = mesh_bones
            .iter()
            .map(|b| anim_by_name.get(&b.name.to_ascii_lowercase()).copied())
            .collect();

        // Find weapon_bone (fallback bip_hand_R) and upper-body spine subtree for aim pitch
        let weapon_bone_idx = mesh_bones
            .iter()
            .position(|b| b.name.eq_ignore_ascii_case("weapon_bone"))
            .or_else(|| {
                mesh_bones
                    .iter()
                    .position(|b| b.name.eq_ignore_ascii_case("bip_hand_r"))
            });
        let weapon_bone_l_idx = mesh_bones
            .iter()
            .position(|b| b.name.eq_ignore_ascii_case("weapon_bone_l"))
            .or_else(|| {
                mesh_bones
                    .iter()
                    .position(|b| b.name.eq_ignore_ascii_case("bip_hand_l"))
            });

        let spine_pivot_idx = mesh_bones
            .iter()
            .position(|b| b.name.eq_ignore_ascii_case("bip_spine_1"))
            .or_else(|| {
                mesh_bones
                    .iter()
                    .position(|b| b.name.eq_ignore_ascii_case("bip_spine_0"))
            });

        let mut upper_body_mask = vec![false; mesh_bones.len()];
        if let Some(sp) = spine_pivot_idx {
            for i in 0..mesh_bones.len() {
                let mut cur = i as i32;
                let mut guard = 0;
                while cur >= 0 && (cur as usize) < mesh_bones.len() && guard < 32 {
                    if cur as usize == sp {
                        upper_body_mask[i] = true;
                        break;
                    }
                    cur = mesh_bones[cur as usize].parent;
                    guard += 1;
                }
            }
        }

        // Index sequence -> anim_id list inside `*_animations.mdl`
        let seqs = parse_seq_table(&anim_mdl);
        let anim_names = parse_anim_names(&anim_mdl);

        let find_seq_first = |candidates: &[&str]| -> Option<usize> {
            for cand in candidates {
                if let Some(aids) = seqs.get(&cand.to_ascii_lowercase()) {
                    if let Some(&aid) = aids.first() {
                        return Some(aid);
                    }
                }
            }
            None
        };

        let load_stance = |tag: &str, fallbacks: &[&str]| -> Option<StanceClips> {
            let mut stand_cands: Vec<String> = vec![format!("stand_{tag}")];
            let mut crouch_cands: Vec<String> = vec![format!("crouch_{tag}")];
            let mut air_cands: Vec<String> = vec![format!("airwalk_{tag}"), format!("a_jumpfloat_{tag}")];
            let mut run_cands: Vec<String> = vec![format!("run_{tag}")];
            for fb in fallbacks {
                stand_cands.push(format!("stand_{fb}"));
                crouch_cands.push(format!("crouch_{fb}"));
                air_cands.push(format!("airwalk_{fb}"));
                run_cands.push(format!("run_{fb}"));
            }
            let stand_refs: Vec<&str> = stand_cands.iter().map(|s| s.as_str()).collect();
            let crouch_refs: Vec<&str> = crouch_cands.iter().map(|s| s.as_str()).collect();
            let air_refs: Vec<&str> = air_cands.iter().map(|s| s.as_str()).collect();

            let stand_id = find_seq_first(&stand_refs)?;
            let crouch_id = find_seq_first(&crouch_refs).unwrap_or(stand_id);
            let airwalk_id = find_seq_first(&air_refs).unwrap_or(crouch_id);

            let mut run_n_id = stand_id;
            let mut run_s_id = stand_id;
            let mut run_w_id = stand_id;
            let mut run_e_id = stand_id;
            if let Some(aids) = run_cands.iter().find_map(|k| seqs.get(k)) {
                if aids.len() >= 9 {
                    run_s_id = aids[1];
                    run_w_id = aids[3];
                    run_e_id = aids[5];
                    run_n_id = aids[7];
                } else if let Some(&first) = aids.first() {
                    run_n_id = first;
                    run_s_id = first;
                    run_w_id = first;
                    run_e_id = first;
                }
                for &aid in aids {
                    if let Some(an) = anim_names.get(aid) {
                        let al = an.to_ascii_lowercase();
                        if al.contains("runn_") || al.ends_with("runn") {
                            run_n_id = aid;
                        } else if al.contains("runs_") || al.ends_with("runs") {
                            run_s_id = aid;
                        } else if al.contains("runw_") || al.ends_with("runw") {
                            run_w_id = aid;
                        } else if al.contains("rune_") || al.ends_with("rune") {
                            run_e_id = aid;
                        }
                    }
                }
            }

            let stand = decode_anim_clip(&anim_mdl, &anim_bones, &mesh_bones, &mesh_to_anim, stand_id)?;
            let crouch = decode_anim_clip(&anim_mdl, &anim_bones, &mesh_bones, &mesh_to_anim, crouch_id)
                .unwrap_or_else(|| stand.clone());
            let airwalk =
                decode_anim_clip(&anim_mdl, &anim_bones, &mesh_bones, &mesh_to_anim, airwalk_id)
                    .unwrap_or_else(|| crouch.clone());
            let run_n = decode_anim_clip(&anim_mdl, &anim_bones, &mesh_bones, &mesh_to_anim, run_n_id)
                .unwrap_or_else(|| stand.clone());
            let run_s = decode_anim_clip(&anim_mdl, &anim_bones, &mesh_bones, &mesh_to_anim, run_s_id)
                .unwrap_or_else(|| run_n.clone());
            let run_w = decode_anim_clip(&anim_mdl, &anim_bones, &mesh_bones, &mesh_to_anim, run_w_id)
                .unwrap_or_else(|| run_n.clone());
            let run_e = decode_anim_clip(&anim_mdl, &anim_bones, &mesh_bones, &mesh_to_anim, run_e_id)
                .unwrap_or_else(|| run_n.clone());

            Some(StanceClips {
                stand,
                crouch,
                airwalk,
                run_n,
                run_s,
                run_w,
                run_e,
            })
        };

        // Spy uses SECONDARY (Revolver) as default primary stance; all other classes use PRIMARY
        let is_spy = class_slug.eq_ignore_ascii_case("spy");
        let primary = if is_spy {
            load_stance("secondary", &["melee", "primary"])?
        } else {
            load_stance("primary", &["secondary", "melee"])?
        };
        let secondary = load_stance("secondary", &["primary", "melee"])
            .unwrap_or_else(|| primary.clone());
        let melee = load_stance("melee", &["melee_allclass", "secondary", "primary"])
            .unwrap_or_else(|| primary.clone());

        let mut bone_name_to_idx: HashMap<String, usize> = HashMap::with_capacity(mesh_bones.len());
        for (i, b) in mesh_bones.iter().enumerate() {
            bone_name_to_idx.insert(b.name.to_ascii_lowercase(), i);
        }
        let head_bone_idx = bone_name_to_idx
            .get("bip_head")
            .or_else(|| bone_name_to_idx.get("prp_helmet"))
            .or_else(|| bone_name_to_idx.get("bip_spine_3"))
            .copied();

        Some(Self {
            mesh_bones,
            bone_name_to_idx,
            head_bone_idx,
            weapon_bone_idx,
            weapon_bone_l_idx,
            spine_pivot_idx,
            upper_body_mask,
            stances: [primary, secondary, melee],
        })
    }

    /// Evaluate animated Source Z-up GPU skinning matrices (`mat4`, column-major) for a live player,
    /// appending `self.mesh_bones.len()` matrices into `out_gpu_mats` and writing player-local
    /// global bone transforms `G[0..nb]` into `out_globals` for multi-bone wearable/weapon bone-merge!
    /// Returns `(bone_offset, weapon_bone_R_mat, weapon_bone_L_mat)` in player-local Source Z-up space.
    #[allow(clippy::too_many_arguments)]
    pub fn evaluate_pose(
        &self,
        time_secs: f32,
        vel: [f32; 3],
        yaw_deg: f32,
        pitch_deg: f32,
        is_airborne: bool,
        is_ducking: bool,
        stance: WeaponStance,
        out_gpu_mats: &mut Vec<[[f32; 4]; 4]>,
        out_globals: &mut Vec<[[f32; 4]; 3]>,
    ) -> (u32, Option<[[f32; 4]; 3]>, Option<[[f32; 4]; 3]>) {
        let nb = self.mesh_bones.len();
        let bone_offset = out_gpu_mats.len() as u32;
        let sc = &self.stances[stance as usize];

        // Compute horizontal speed and local forward/right velocity components
        let speed_xy = (vel[0] * vel[0] + vel[1] * vel[1]).sqrt();
        let yaw_rad = yaw_deg.to_radians();
        let fwd_v = vel[0] * yaw_rad.cos() + vel[1] * yaw_rad.sin();
        let right_v = vel[0] * yaw_rad.sin() - vel[1] * yaw_rad.cos();

        // Pick locomotion clip for active weapon stance + smooth speed-scaled cycle phase
        let (clip, cycle_rate) = if is_airborne {
            (&sc.airwalk, 1.0f32)
        } else if is_ducking {
            (&sc.crouch, if speed_xy > 25.0 { 1.4 } else { 0.85 })
        } else if speed_xy > 35.0 {
            let dir_clip = if fwd_v.abs() >= right_v.abs() * 0.85 {
                if fwd_v >= 0.0 {
                    &sc.run_n
                } else {
                    &sc.run_s
                }
            } else if right_v >= 0.0 {
                &sc.run_e
            } else {
                &sc.run_w
            };
            (dir_clip, (speed_xy / 280.0).clamp(0.45, 1.45))
        } else {
            (&sc.stand, 1.0f32)
        };

        // Sample two consecutive frames with sub-frame linear/nlerp interpolation
        let total_frames = clip.num_frames.max(1);
        let (f0, f1, frac) = if total_frames <= 1 {
            (0usize, 0usize, 0.0f32)
        } else {
            let raw_f = (time_secs.max(0.0) * clip.fps * cycle_rate) % (total_frames as f32);
            let i0 = (raw_f.floor() as usize) % total_frames;
            let i1 = (i0 + 1) % total_frames;
            (i0, i1, raw_f - raw_f.floor())
        };

        let base0 = f0 * nb;
        let base1 = f1 * nb;

        // Build global Z-up bone transforms `G[i]`
        out_globals.clear();
        out_globals.resize(nb, IDENTITY_3X4);
        for i in 0..nb {
            let p0 = clip.pos[base0 + i];
            let p1 = clip.pos[base1 + i];
            let q0 = clip.quat[base0 + i];
            let q1 = clip.quat[base1 + i];

            let lp = [
                p0[0] + (p1[0] - p0[0]) * frac,
                p0[1] + (p1[1] - p0[1]) * frac,
                p0[2] + (p1[2] - p0[2]) * frac,
            ];
            let lq = nlerp_quat(q0, q1, frac);
            let local_m = quat_pos_to_mat3x4(lq, lp);
            let par = self.mesh_bones[i].parent;
            out_globals[i] = if par >= 0 && (par as usize) < i {
                mul_mat3x4(out_globals[par as usize], local_m)
            } else {
                local_m
            };
        }

        // Apply subtle aim pitch rotation around the spine's world-aligned +Y (left) axis
        // so mercenaries visibly look & aim their held weapons up/down!
        let clamped_pitch = pitch_deg.clamp(-65.0, 65.0);
        if clamped_pitch.abs() > 1.5 {
            if let Some(sp) = self.spine_pivot_idx {
                let pivot = [out_globals[sp][0][3], out_globals[sp][1][3], out_globals[sp][2][3]];
                let pitch_m = pitch_around_pivot(pivot, (clamped_pitch * 0.65).to_radians());
                for i in 0..nb {
                    if self.upper_body_mask[i] {
                        out_globals[i] = mul_mat3x4(pitch_m, out_globals[i]);
                    }
                }
            }
        }

        // Emit GPU skinning matrices: `M_skin[i] = G[i] * poseToBone[i]` in column-major `mat4`
        out_gpu_mats.reserve(nb);
        for i in 0..nb {
            let skin = mul_mat3x4(out_globals[i], self.mesh_bones[i].pose_to_bone);
            out_gpu_mats.push(mat3x4_to_col_major_mat4(skin));
        }

        let weapon_r = self.weapon_bone_idx.map(|wi| out_globals[wi]);
        let weapon_l = self.weapon_bone_l_idx.map(|wi| out_globals[wi]);
        (bone_offset, weapon_r, weapon_l)
    }
}

/// True Valve `EF_BONEMERGE` solver (`C_BaseAnimating::BuildTransformations`) for hats,
/// multi-bone coats/capes/shields, third-person weapons, and first-person POV viewmodel weapons!
///
/// Matches each child bone by lowercase name against `parent_name_to_idx`; unmatched child bones
/// (e.g. hat jigglebones or extra weapon parts) inherit smoothly from their local parent bone!
pub fn bonemerge_onto_skeleton(
    parent_globals: &[[[f32; 4]; 3]],
    parent_name_to_idx: &HashMap<String, usize>,
    fallback_parent_bone: Option<usize>,
    child_bones: &[MdlBone],
    max_bone_mats: usize,
    out_gpu_mats: &mut Vec<[[f32; 4]; 4]>,
) -> Option<BoneMergeResult> {
    if child_bones.is_empty() || parent_globals.is_empty() {
        return None;
    }

    // Fast path: 1-bone cosmetic or weapon (most hats & weapons!) uses 0 GPU SSBO bone slots!
    if child_bones.len() == 1 {
        let cb = &child_bones[0];
        let p_idx = parent_name_to_idx
            .get(&cb.name.to_ascii_lowercase())
            .copied()
            .or(fallback_parent_bone)?;
        let pg = *parent_globals.get(p_idx)?;
        let local_m = mul_mat3x4(pg, cb.pose_to_bone);
        return Some(BoneMergeResult::Rigid(local_m));
    }

    // Multi-bone wearable or multi-bone weapon (coats, capes, shields, reloadable rocket launchers)
    let nb = child_bones.len();
    if out_gpu_mats.len() + nb > max_bone_mats {
        return None;
    }
    let mut c_globals = vec![IDENTITY_3X4; nb];
    let mut matched_any = false;
    for (i, cb) in child_bones.iter().enumerate() {
        let lname = cb.name.to_ascii_lowercase();
        if let Some(&pi) = parent_name_to_idx.get(&lname) {
            if let Some(&pg) = parent_globals.get(pi) {
                c_globals[i] = pg;
                matched_any = true;
                continue;
            }
        }
        if cb.parent >= 0 && (cb.parent as usize) < i {
            let local_bind = quat_pos_to_mat3x4(cb.quat, cb.pos);
            c_globals[i] = mul_mat3x4(c_globals[cb.parent as usize], local_bind);
        } else if let Some(fb) = fallback_parent_bone.and_then(|idx| parent_globals.get(idx)) {
            c_globals[i] = *fb;
            matched_any = true;
        }
    }
    if !matched_any {
        return None;
    }
    let bone_offset = out_gpu_mats.len() as u32;
    out_gpu_mats.reserve(nb);
    for (i, cb) in child_bones.iter().enumerate() {
        let skin = mul_mat3x4(c_globals[i], cb.pose_to_bone);
        out_gpu_mats.push(mat3x4_to_col_major_mat4(skin));
    }
    Some(BoneMergeResult::Skinned(bone_offset))
}

impl ViewModelAnimSet {
    /// Load a first-person viewmodel (`c_<class>_arms.mdl`) and its `$includemodel`
    /// (`c_<class>_animations.mdl`), replicating Valve's `virtualmodel_t::AppendSequences`
    /// so `CTFViewModel::m_nSequence` resolves bit-for-bit to the exact animation clip!
    pub fn load(
        assets: &AssetStore,
        arms_mdl_path: &str,
        mesh_bones: Vec<MdlBone>,
        needed_seqs: &[u16],
    ) -> Option<Self> {
        if mesh_bones.is_empty() {
            return None;
        }
        let arms_bytes = assets.read_file(arms_mdl_path)?;
        if arms_bytes.len() < 344 || &arms_bytes[0..4] != b"IDST" {
            return None;
        }

        // Gather include model paths (`numincludemodels` @ 336, `includemodelindex` @ 340)
        let num_inc = i32_le(&arms_bytes, 336).max(0).min(16) as usize;
        let inc_idx = i32_le(&arms_bytes, 340).max(0) as usize;
        let mut group_mdls: Vec<Vec<u8>> = vec![arms_bytes];
        for i in 0..num_inc {
            let io = inc_idx + i * 8;
            if io + 8 > group_mdls[0].len() {
                break;
            }
            let name_rel = i32_le(&group_mdls[0], io + 4);
            if let Some(inc_path) = read_cstr_rel(&group_mdls[0], io, name_rel) {
                let norm = inc_path.replace('\\', "/").to_ascii_lowercase();
                if let Some(bytes) = assets.read_file(&norm) {
                    if bytes.len() >= 200 && &bytes[0..4] == b"IDST" {
                        group_mdls.push(bytes);
                    }
                }
            }
        }

        // Exact Valve `virtualmodel_t::AppendSequences` merge across group 0 + includes!
        #[derive(Clone)]
        struct VirtSeq {
            name_lower: String,
            group: usize,
            local_seq_idx: usize,
            flags: i32,
            anim_id: usize,
        }
        let mut vseqs: Vec<VirtSeq> = Vec::with_capacity(128);
        for (g, mdl) in group_mdls.iter().enumerate() {
            let num_check = vseqs.len();
            let num_seq = i32_le(mdl, 188).max(0) as usize;
            let seq_idx = i32_le(mdl, 192).max(0) as usize;
            for j in 0..num_seq {
                let so = seq_idx + j * MSTUDIO_SEQDESC_SIZE;
                if so + MSTUDIO_SEQDESC_SIZE > mdl.len() {
                    break;
                }
                let lbl_off = i32_le(mdl, so + 4);
                let Some(lbl) = read_cstr_rel(mdl, so, lbl_off) else {
                    continue;
                };
                let flags = i32_le(mdl, so + 12);
                let anim_idx_off = i32_le(mdl, so + 60);
                let aid = checked_rel(so, anim_idx_off, mdl.len(), 2)
                    .map(|o| i16_le(mdl, o).max(0) as usize)
                    .unwrap_or(0);
                let lname = lbl.to_ascii_lowercase();
                let mut found = None;
                for k in 0..num_check {
                    if vseqs[k].name_lower == lname {
                        found = Some(k);
                        break;
                    }
                }
                match found {
                    None => {
                        vseqs.push(VirtSeq {
                            name_lower: lname,
                            group: g,
                            local_seq_idx: j,
                            flags,
                            anim_id: aid,
                        });
                    }
                    Some(k) => {
                        if (vseqs[k].flags & STUDIO_OVERRIDE) != 0 {
                            vseqs[k] = VirtSeq {
                                name_lower: lname,
                                group: g,
                                local_seq_idx: j,
                                flags,
                                anim_id: aid,
                            };
                        }
                    }
                }
            }
        }
        if vseqs.is_empty() {
            return None;
        }

        // Precompute per-group bone tables & mesh-to-anim bone index maps
        let mut group_bones: Vec<(Vec<MdlBone>, Vec<Option<usize>>)> = Vec::with_capacity(group_mdls.len());
        for mdl in &group_mdls {
            let abones = parse_mdl_bones(mdl);
            let mut by_name: HashMap<String, usize> = HashMap::with_capacity(abones.len());
            for (i, b) in abones.iter().enumerate() {
                by_name.insert(b.name.to_ascii_lowercase(), i);
            }
            let m2a: Vec<Option<usize>> = mesh_bones
                .iter()
                .map(|b| by_name.get(&b.name.to_ascii_lowercase()).copied())
                .collect();
            group_bones.push((abones, m2a));
        }

        let decode_vseq = |seq_idx: usize| -> Option<AnimClip> {
            let vs = vseqs.get(seq_idx)?;
            if (vs.flags & STUDIO_OVERRIDE) != 0 {
                return None;
            }
            let mdl = &group_mdls[vs.group];
            let (abones, m2a) = &group_bones[vs.group];
            let _ = vs.local_seq_idx;
            let mut clip = decode_anim_clip(mdl, abones, &mesh_bones, m2a, vs.anim_id)?;
            if (vs.flags & STUDIO_LOOPING) != 0 {
                clip.looping = true;
            }
            Some(clip)
        };

        // Pick a good fallback idle sequence (prefers `*_idle` / `idle`)
        let fallback_seq_idx = vseqs
            .iter()
            .position(|v| {
                (v.flags & STUDIO_OVERRIDE) == 0
                    && (v.name_lower == "idle"
                        || v.name_lower == "dh_idle"
                        || v.name_lower == "sg_idle"
                        || v.name_lower == "rl_idle"
                        || v.name_lower.ends_with("_idle"))
            })
            .or_else(|| vseqs.iter().position(|v| (v.flags & STUDIO_OVERRIDE) == 0 && v.group > 0))
            .unwrap_or(0);
        let fallback_idle = decode_vseq(fallback_seq_idx).or_else(|| {
            for i in 0..vseqs.len() {
                if let Some(c) = decode_vseq(i) {
                    return Some(c);
                }
            }
            None
        })?;

        // Decode all sequence indices observed in the demo timeline (typically 5..30 clips, <2ms!)
        let mut seq_clips: HashMap<u16, AnimClip> = HashMap::new();
        for &sid in needed_seqs {
            if seq_clips.contains_key(&sid) {
                continue;
            }
            if let Some(clip) = decode_vseq(sid as usize) {
                seq_clips.insert(sid, clip);
            }
        }
        // Also decode common idle sequences so switching/fallbacks always look crisp
        for (idx, vs) in vseqs.iter().enumerate() {
            if vs.name_lower.ends_with("_idle") || vs.name_lower == "idle" {
                let sid = idx as u16;
                if !seq_clips.contains_key(&sid) {
                    if let Some(clip) = decode_vseq(idx) {
                        seq_clips.insert(sid, clip);
                    }
                }
            }
        }

        let mut bone_name_to_idx: HashMap<String, usize> = HashMap::with_capacity(mesh_bones.len());
        for (i, b) in mesh_bones.iter().enumerate() {
            bone_name_to_idx.insert(b.name.to_ascii_lowercase(), i);
        }
        let weapon_bone_idx = bone_name_to_idx
            .get("weapon_bone")
            .or_else(|| bone_name_to_idx.get("vm_weapon_bone"))
            .or_else(|| bone_name_to_idx.get("bip_hand_r"))
            .copied();
        let weapon_bone_l_idx = bone_name_to_idx
            .get("weapon_bone_l")
            .or_else(|| bone_name_to_idx.get("vm_weapon_bone_l"))
            .or_else(|| bone_name_to_idx.get("bip_hand_l"))
            .copied();

        // Tag firing/shooting sequences so POV muzzle flashes & recoil dlights sync to exact shots!
        let mut fire_seqs: HashSet<u16> = HashSet::new();
        for (idx, vs) in vseqs.iter().enumerate() {
            let n = &vs.name_lower;
            if (n.contains("fire") || n.contains("shoot") || n.contains("launch") || n.contains("blast"))
                && !n.contains("idle")
                && !n.contains("draw")
                && !n.contains("reload")
                && !n.contains("dry")
                && !n.contains("alt")
            {
                fire_seqs.insert(idx as u16);
            }
        }

        Some(Self {
            mesh_bones,
            bone_name_to_idx,
            weapon_bone_idx,
            weapon_bone_l_idx,
            seq_clips,
            fire_seqs,
            fallback_idle,
        })
    }

    #[inline]
    pub fn is_fire_sequence(&self, seq: u16) -> bool {
        self.fire_seqs.contains(&seq)
    }

    /// Evaluate a live first-person viewmodel animation sequence into `out_gpu_mats` and `out_globals`.
    pub fn evaluate_sequence(
        &self,
        sequence: u16,
        elapsed_secs: f32,
        playback_rate: f32,
        out_gpu_mats: &mut Vec<[[f32; 4]; 4]>,
        out_globals: &mut Vec<[[f32; 4]; 3]>,
    ) -> u32 {
        let nb = self.mesh_bones.len();
        let bone_offset = out_gpu_mats.len() as u32;
        let clip = self.seq_clips.get(&sequence).unwrap_or(&self.fallback_idle);

        let total_frames = clip.num_frames.max(1);
        let rate = playback_rate.clamp(0.1, 4.0);
        let raw_f = elapsed_secs.max(0.0) * clip.fps * rate;
        let (f0, f1, frac) = if total_frames <= 1 {
            (0usize, 0usize, 0.0f32)
        } else if clip.looping {
            let wrapped = raw_f % (total_frames as f32);
            let i0 = (wrapped.floor() as usize) % total_frames;
            let i1 = (i0 + 1) % total_frames;
            (i0, i1, wrapped - wrapped.floor())
        } else {
            let max_f = (total_frames - 1) as f32;
            let clamped = raw_f.clamp(0.0, max_f);
            let i0 = (clamped.floor() as usize).min(total_frames - 1);
            let i1 = (i0 + 1).min(total_frames - 1);
            (i0, i1, clamped - clamped.floor())
        };

        let base0 = f0 * nb;
        let base1 = f1 * nb;

        out_globals.clear();
        out_globals.resize(nb, IDENTITY_3X4);
        for i in 0..nb {
            let p0 = clip.pos[base0 + i];
            let p1 = clip.pos[base1 + i];
            let q0 = clip.quat[base0 + i];
            let q1 = clip.quat[base1 + i];
            let lp = [
                p0[0] + (p1[0] - p0[0]) * frac,
                p0[1] + (p1[1] - p0[1]) * frac,
                p0[2] + (p1[2] - p0[2]) * frac,
            ];
            let lq = nlerp_quat(q0, q1, frac);
            let local_m = quat_pos_to_mat3x4(lq, lp);
            let par = self.mesh_bones[i].parent;
            out_globals[i] = if par >= 0 && (par as usize) < i {
                mul_mat3x4(out_globals[par as usize], local_m)
            } else {
                local_m
            };
        }

        out_gpu_mats.reserve(nb);
        for i in 0..nb {
            let skin = mul_mat3x4(out_globals[i], self.mesh_bones[i].pose_to_bone);
            out_gpu_mats.push(mat3x4_to_col_major_mat4(skin));
        }

        bone_offset
    }
}

// =============================================================================
// STUDIOMDL V48 SEQUENCE & ANIMATION RLE DECODER
// =============================================================================

fn parse_seq_table(mdl: &[u8]) -> HashMap<String, Vec<usize>> {
    let mut out = HashMap::new();
    let num_seq = i32_le(mdl, 188).max(0) as usize;
    let seq_idx = i32_le(mdl, 192).max(0) as usize;
    for i in 0..num_seq {
        let so = seq_idx + i * MSTUDIO_SEQDESC_SIZE;
        if so + MSTUDIO_SEQDESC_SIZE > mdl.len() {
            break;
        }
        let lbl_off = i32_le(mdl, so + 4);
        let Some(name) = read_cstr_rel(mdl, so, lbl_off) else {
            continue;
        };
        let anim_idx_off = i32_le(mdl, so + 60);
        let g0 = i32_le(mdl, so + 68).max(1) as usize;
        let g1 = i32_le(mdl, so + 72).max(1) as usize;
        let total = g0.saturating_mul(g1).min(64);
        let Some(table_off) = checked_rel(so, anim_idx_off, mdl.len(), total * 2) else {
            continue;
        };
        let mut aids = Vec::with_capacity(total);
        for k in 0..total {
            let aid = i16_le(mdl, table_off + k * 2);
            if aid >= 0 {
                aids.push(aid as usize);
            }
        }
        if !aids.is_empty() {
            out.entry(name.to_ascii_lowercase()).or_insert(aids);
        }
    }
    out
}

fn parse_anim_names(mdl: &[u8]) -> Vec<String> {
    let num_anim = i32_le(mdl, 180).max(0) as usize;
    let anim_idx = i32_le(mdl, 184).max(0) as usize;
    let mut out = Vec::with_capacity(num_anim);
    for i in 0..num_anim {
        let ao = anim_idx + i * MSTUDIO_ANIMDESC_SIZE;
        if ao + MSTUDIO_ANIMDESC_SIZE > mdl.len() {
            break;
        }
        let name_off = i32_le(mdl, ao + 4);
        out.push(read_cstr_rel(mdl, ao, name_off).unwrap_or_default());
    }
    out
}

fn decode_anim_clip(
    mdl: &[u8],
    anim_bones: &[MdlBone],
    mesh_bones: &[MdlBone],
    mesh_to_anim: &[Option<usize>],
    anim_id: usize,
) -> Option<AnimClip> {
    let num_anim = i32_le(mdl, 180).max(0) as usize;
    let anim_idx = i32_le(mdl, 184).max(0) as usize;
    if anim_id >= num_anim {
        return None;
    }
    let ao = anim_idx + anim_id * MSTUDIO_ANIMDESC_SIZE;
    if ao + MSTUDIO_ANIMDESC_SIZE > mdl.len() {
        return None;
    }
    let fps = f32_le(mdl, ao + 8).clamp(1.0, 120.0);
    let anim_flags = i32_le(mdl, ao + 12);
    let looping = (anim_flags & STUDIO_LOOPING) != 0;
    let num_frames = (i32_le(mdl, ao + 16).max(1) as usize).min(240);
    let anim_block = i32_le(mdl, ao + 52);
    let anim_data_rel = i32_le(mdl, ao + 56);
    let sec_idx_rel = i32_le(mdl, ao + 80);
    let sec_frames = i32_le(mdl, ao + 84).max(0) as usize;
    if anim_block != 0 {
        return None;
    }

    let walk_tracks = |start_off: usize| -> Vec<Option<usize>> {
        let mut track_offs: Vec<Option<usize>> = vec![None; anim_bones.len()];
        let mut p = start_off;
        let mut guard = 0usize;
        while p + 4 <= mdl.len() && guard < 512 {
            let bone = mdl[p] as usize;
            let next = i16_le(mdl, p + 2);
            if bone < anim_bones.len() {
                track_offs[bone] = Some(p);
            }
            if next == 0 {
                break;
            }
            let Some(np) = checked_rel(p, next as i32, mdl.len(), 4) else {
                break;
            };
            p = np;
            guard += 1;
        }
        track_offs
    };

    // Resolve either a single inline track table OR multi-section `mstudioanimsections_t` tables!
    let mut section_tables: Vec<Vec<Option<usize>>> = Vec::new();
    let use_sections = sec_idx_rel != 0 && sec_frames > 0;
    if use_sections {
        let num_secs = ((num_frames.saturating_sub(1)) / sec_frames) + 1;
        let sec_base = checked_rel(ao, sec_idx_rel, mdl.len(), num_secs * 8)?;
        for s in 0..num_secs {
            let so = sec_base + s * 8;
            let s_blk = i32_le(mdl, so);
            let s_idx = i32_le(mdl, so + 4);
            if s_blk != 0 || s_idx == 0 {
                section_tables.push(vec![None; anim_bones.len()]);
            } else if let Some(off) = checked_rel(ao, s_idx, mdl.len(), 4) {
                section_tables.push(walk_tracks(off));
            } else {
                section_tables.push(vec![None; anim_bones.len()]);
            }
        }
    } else {
        if anim_data_rel == 0 {
            return None;
        }
        let start_off = checked_rel(ao, anim_data_rel, mdl.len(), 4)?;
        section_tables.push(walk_tracks(start_off));
    }

    let nb = mesh_bones.len();
    let mut out_pos = vec![[0.0f32; 3]; num_frames * nb];
    let mut out_quat = vec![[0.0f32, 0.0, 0.0, 1.0]; num_frames * nb];

    for frame in 0..num_frames {
        let (track_offs, local_frame) = if use_sections {
            let s = (frame / sec_frames).min(section_tables.len() - 1);
            (&section_tables[s], frame - s * sec_frames)
        } else {
            (&section_tables[0], frame)
        };
        let fbase = frame * nb;
        for (mi, mb) in mesh_bones.iter().enumerate() {
            if let Some(ai) = mesh_to_anim[mi] {
                let ab = &anim_bones[ai];
                if let Some(track_p) = track_offs[ai] {
                    let (pos, quat) = eval_bone_track(mdl, track_p, ab, local_frame);
                    out_pos[fbase + mi] = pos;
                    out_quat[fbase + mi] = quat;
                } else {
                    out_pos[fbase + mi] = ab.pos;
                    out_quat[fbase + mi] = ab.quat;
                }
            } else {
                out_pos[fbase + mi] = mb.pos;
                out_quat[fbase + mi] = mb.quat;
            }
        }
    }

    Some(AnimClip {
        fps,
        num_frames,
        num_bones: nb,
        looping,
        pos: out_pos,
        quat: out_quat,
    })
}

fn eval_bone_track(mdl: &[u8], p: usize, bone: &MdlBone, frame: usize) -> ([f32; 3], [f32; 4]) {
    let flags = mdl[p + 1];
    let is_delta = (flags & STUDIO_ANIM_DELTA) != 0;
    let mut dp = p + 4;

    // 1. Rotation
    let quat = if (flags & STUDIO_ANIM_RAWROT2) != 0 {
        let q = if dp + 8 <= mdl.len() {
            decode_quat64(mdl, dp)
        } else {
            bone.quat
        };
        dp += 8;
        q
    } else if (flags & STUDIO_ANIM_RAWROT) != 0 {
        let q = if dp + 6 <= mdl.len() {
            decode_quat48(mdl, dp)
        } else {
            bone.quat
        };
        dp += 6;
        q
    } else if (flags & STUDIO_ANIM_ANIMROT) != 0 {
        let mut r = [0.0f32; 3];
        if dp + 6 <= mdl.len() {
            for j in 0..3 {
                let off = i16_le(mdl, dp + j * 2);
                r[j] = extract_anim_value(mdl, dp, off, frame, bone.rot_scale[j]);
            }
        }
        if !is_delta {
            r[0] += bone.rot[0];
            r[1] += bone.rot[1];
            r[2] += bone.rot[2];
        }
        dp += 6;
        radian_euler_to_quat(r)
    } else if is_delta {
        [0.0, 0.0, 0.0, 1.0]
    } else {
        bone.quat
    };

    // 2. Position
    let pos = if (flags & STUDIO_ANIM_RAWPOS) != 0 {
        if dp + 6 <= mdl.len() {
            decode_vec48(mdl, dp)
        } else {
            bone.pos
        }
    } else if (flags & STUDIO_ANIM_ANIMPOS) != 0 {
        let mut v = [0.0f32; 3];
        if dp + 6 <= mdl.len() {
            for j in 0..3 {
                let off = i16_le(mdl, dp + j * 2);
                v[j] = extract_anim_value(mdl, dp, off, frame, bone.pos_scale[j]);
            }
        }
        if !is_delta {
            v[0] += bone.pos[0];
            v[1] += bone.pos[1];
            v[2] += bone.pos[2];
        }
        v
    } else if is_delta {
        [0.0, 0.0, 0.0]
    } else {
        bone.pos
    };

    (pos, quat)
}

/// Exact Valve `ExtractAnimValue` RLE track decoder (`bone_setup.cpp`).
fn extract_anim_value(mdl: &[u8], base: usize, rel_off: i16, frame: usize, scale: f32) -> f32 {
    if rel_off == 0 {
        return 0.0;
    }
    let Some(mut p) = checked_rel(base, rel_off as i32, mdl.len(), 2) else {
        return 0.0;
    };
    let mut k = frame;
    let mut guard = 0usize;
    while p + 2 <= mdl.len() && guard < 1024 {
        let valid = mdl[p] as usize;
        let total = mdl[p + 1] as usize;
        if total == 0 {
            return 0.0;
        }
        if total <= k {
            k -= total;
            p += (valid + 1) * 2;
            guard += 1;
            continue;
        }
        let idx = if valid > k {
            k + 1
        } else if valid > 0 {
            valid
        } else {
            return 0.0;
        };
        let vo = p + idx * 2;
        if vo + 2 <= mdl.len() {
            return i16_le(mdl, vo) as f32 * scale;
        }
        return 0.0;
    }
    0.0
}

fn decode_quat64(b: &[u8], off: usize) -> [f32; 4] {
    let v = u64::from_le_bytes(b[off..off + 8].try_into().unwrap());
    let x = ((v & 0x1f_ffff) as i32 - 1_048_576) as f32 * (1.0 / 1_048_576.5);
    let y = (((v >> 21) & 0x1f_ffff) as i32 - 1_048_576) as f32 * (1.0 / 1_048_576.5);
    let z = (((v >> 42) & 0x1f_ffff) as i32 - 1_048_576) as f32 * (1.0 / 1_048_576.5);
    let wneg = (v >> 63) != 0;
    let w = (1.0 - x * x - y * y - z * z).max(0.0).sqrt();
    [x, y, z, if wneg { -w } else { w }]
}

fn decode_quat48(b: &[u8], off: usize) -> [f32; 4] {
    let ux = u16_le(b, off);
    let uy = u16_le(b, off + 2);
    let uz = u16_le(b, off + 4);
    let x = (ux as i32 - 32768) as f32 * (1.0 / 32768.0);
    let y = (uy as i32 - 32768) as f32 * (1.0 / 32768.0);
    let z = ((uz & 0x7fff) as i32 - 16384) as f32 * (1.0 / 16384.0);
    let wneg = (uz & 0x8000) != 0;
    let w = (1.0 - x * x - y * y - z * z).max(0.0).sqrt();
    [x, y, z, if wneg { -w } else { w }]
}

fn decode_vec48(b: &[u8], off: usize) -> [f32; 3] {
    [
        f16_to_f32(u16_le(b, off)),
        f16_to_f32(u16_le(b, off + 2)),
        f16_to_f32(u16_le(b, off + 4)),
    ]
}

fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) & 1) as u32;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let mant = (bits & 0x3ff) as u32;
    if exp == 31 {
        if mant == 0 {
            return if sign != 0 { -65504.0 } else { 65504.0 };
        }
        return 0.0;
    }
    if exp == 0 {
        if mant == 0 {
            return if sign != 0 { -0.0 } else { 0.0 };
        }
        let v = (mant as f32 / 1024.0) * (1.0 / 16384.0);
        return if sign != 0 { -v } else { v };
    }
    let f_bits = (sign << 31) | ((exp + 112) << 23) | (mant << 13);
    f32::from_bits(f_bits)
}

/// Exact Valve `AngleQuaternion(RadianEuler, Quaternion)` (`mathlib_base.cpp:2016`).
fn radian_euler_to_quat(r: [f32; 3]) -> [f32; 4] {
    let (sy, cy) = (r[2] * 0.5).sin_cos();
    let (sp, cp) = (r[1] * 0.5).sin_cos();
    let (sr, cr) = (r[0] * 0.5).sin_cos();
    let sr_cp = sr * cp;
    let cr_sp = cr * sp;
    let cr_cp = cr * cp;
    let sr_sp = sr * sp;
    [
        sr_cp * cy - cr_sp * sy,
        cr_sp * cy + sr_cp * sy,
        cr_cp * sy - sr_sp * cy,
        cr_cp * cy + sr_sp * sy,
    ]
}

fn nlerp_quat(a: [f32; 4], mut b: [f32; 4], t: f32) -> [f32; 4] {
    let dot = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
    if dot < 0.0 {
        b = [-b[0], -b[1], -b[2], -b[3]];
    }
    let q = [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
        a[3] + (b[3] - a[3]) * t,
    ];
    let len = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    if len > 1e-6 {
        [q[0] / len, q[1] / len, q[2] / len, q[3] / len]
    } else {
        [0.0, 0.0, 0.0, 1.0]
    }
}

pub const IDENTITY_3X4: [[f32; 4]; 3] = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
];

fn quat_pos_to_mat3x4(q: [f32; 4], p: [f32; 3]) -> [[f32; 4]; 3] {
    let [x, y, z, w] = q;
    [
        [
            1.0 - 2.0 * (y * y + z * z),
            2.0 * (x * y - w * z),
            2.0 * (x * z + w * y),
            p[0],
        ],
        [
            2.0 * (x * y + w * z),
            1.0 - 2.0 * (x * x + z * z),
            2.0 * (y * z - w * x),
            p[1],
        ],
        [
            2.0 * (x * z - w * y),
            2.0 * (y * z + w * x),
            1.0 - 2.0 * (x * x + y * y),
            p[2],
        ],
    ]
}

#[inline]
pub fn mul_mat3x4(a: [[f32; 4]; 3], b: [[f32; 4]; 3]) -> [[f32; 4]; 3] {
    let mut out = [[0.0f32; 4]; 3];
    for r in 0..3 {
        for c in 0..3 {
            out[r][c] = a[r][0] * b[0][c] + a[r][1] * b[1][c] + a[r][2] * b[2][c];
        }
        out[r][3] = a[r][0] * b[0][3] + a[r][1] * b[1][3] + a[r][2] * b[2][3] + a[r][3];
    }
    out
}

/// Convert a row-major `3x4` affine matrix into a GLSL column-major `mat4`.
#[inline]
pub fn mat3x4_to_col_major_mat4(m: [[f32; 4]; 3]) -> [[f32; 4]; 4] {
    [
        [m[0][0], m[1][0], m[2][0], 0.0],
        [m[0][1], m[1][1], m[2][1], 0.0],
        [m[0][2], m[1][2], m[2][2], 0.0],
        [m[0][3], m[1][3], m[2][3], 1.0],
    ]
}

/// Rotation by `pitch_rad` around the model-space `+Y` (left) axis passing through `pivot`.
/// In Source Z-up, positive pitch looks DOWN (`+X` rotates toward `-Z`).
fn pitch_around_pivot(pivot: [f32; 3], pitch_rad: f32) -> [[f32; 4]; 3] {
    let (sp, cp) = pitch_rad.sin_cos();
    let t_neg = [
        [1.0, 0.0, 0.0, -pivot[0]],
        [0.0, 1.0, 0.0, -pivot[1]],
        [0.0, 0.0, 1.0, -pivot[2]],
    ];
    let rot_y = [
        [cp, 0.0, sp, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [-sp, 0.0, cp, 0.0],
    ];
    let t_pos = [
        [1.0, 0.0, 0.0, pivot[0]],
        [0.0, 1.0, 0.0, pivot[1]],
        [0.0, 0.0, 1.0, pivot[2]],
    ];
    mul_mat3x4(t_pos, mul_mat3x4(rot_y, t_neg))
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
