//! Valve StudioMDL v48 skeletal animation decoder & runtime GPU skinning pose evaluator.
//!
//! Decodes `models/player/<class>_animations.mdl` directly from TF2 VPKs using the exact
//! Valve RLE/compressed track formats (`Quaternion48`, `Quaternion64`, `Vector48`,
//! `mstudioanimvalue_t`) from `source-sdk-2013/src/public/{studio.h,bone_setup.cpp,compressed_vector.h}`.

use crate::mdl::{parse_mdl_bones, MdlBone};
use crate::vpk::AssetStore;
use std::collections::HashMap;

const STUDIO_ANIM_RAWPOS: u8 = 0x01;
const STUDIO_ANIM_RAWROT: u8 = 0x02;
const STUDIO_ANIM_ANIMPOS: u8 = 0x04;
const STUDIO_ANIM_ANIMROT: u8 = 0x08;
const STUDIO_ANIM_DELTA: u8 = 0x10;
const STUDIO_ANIM_RAWROT2: u8 = 0x20;

const MSTUDIO_ANIMDESC_SIZE: usize = 100;
const MSTUDIO_SEQDESC_SIZE: usize = 212;

/// One pre-decoded skeletal animation clip mapped onto the target player mesh's bone indices.
#[derive(Debug, Clone)]
pub struct AnimClip {
    pub fps: f32,
    pub num_frames: usize,
    pub num_bones: usize,
    /// Flat `[frame * num_bones + bone]` local translation.
    pub pos: Vec<[f32; 3]>,
    /// Flat `[frame * num_bones + bone]` local unit quaternion `(x, y, z, w)`.
    pub quat: Vec<[f32; 4]>,
}

/// Complete animation state & skeleton for one TF2 mercenary class (`1..=9`).
#[derive(Debug, Clone)]
pub struct ClassAnimSet {
    pub mesh_bones: Vec<MdlBone>,
    pub weapon_bone_idx: Option<usize>,
    pub weapon_bone_l_idx: Option<usize>,
    pub spine_pivot_idx: Option<usize>,
    pub upper_body_mask: Vec<bool>,
    pub stand: AnimClip,
    pub crouch: AnimClip,
    pub airwalk: AnimClip,
    pub run_n: AnimClip,
    pub run_s: AnimClip,
    pub run_w: AnimClip,
    pub run_e: AnimClip,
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

        // Spy uses SECONDARY (Revolver) as default primary stance; all other classes use PRIMARY
        let is_spy = class_slug.eq_ignore_ascii_case("spy");
        let stand_id = if is_spy {
            find_seq_first(&["stand_secondary", "stand_melee", "stand_primary"])
        } else {
            find_seq_first(&["stand_primary", "stand_secondary", "stand_melee"])
        }?;
        let crouch_id = if is_spy {
            find_seq_first(&["crouch_secondary", "crouch_melee", "crouch_primary"])
        } else {
            find_seq_first(&["crouch_primary", "crouch_secondary", "crouch_melee"])
        }
        .unwrap_or(stand_id);
        let airwalk_id = if is_spy {
            find_seq_first(&[
                "airwalk_secondary",
                "a_jumpfloat_secondary",
                "airwalk_melee",
            ])
        } else {
            find_seq_first(&[
                "airwalk_primary",
                "a_jumpfloat_primary",
                "airwalk_secondary",
                "crouch_primary",
            ])
        }
        .unwrap_or(crouch_id);

        // Extract directional run clips (`run_PRIMARY` or `run_SECONDARY` 3x3 blendspace)
        let run_seq_key = if is_spy {
            "run_secondary"
        } else {
            "run_primary"
        };
        let mut run_n_id = stand_id;
        let mut run_s_id = stand_id;
        let mut run_w_id = stand_id;
        let mut run_e_id = stand_id;

        if let Some(aids) = seqs
            .get(run_seq_key)
            .or_else(|| seqs.get("run_secondary"))
            .or_else(|| seqs.get("run_melee"))
        {
            if aids.len() >= 9 {
                // Standard TF2 3x3 move_x/move_y grid: (SW, S, SE, W, C, E, NW, N, NE)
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
            // Refine by exact anim name if present (e.g. `a_runN_PRIMARY`)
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

        Some(Self {
            mesh_bones,
            weapon_bone_idx,
            weapon_bone_l_idx,
            spine_pivot_idx,
            upper_body_mask,
            stand,
            crouch,
            airwalk,
            run_n,
            run_s,
            run_w,
            run_e,
        })
    }

    /// Evaluate animated Source Z-up GPU skinning matrices (`mat4`, column-major) for a live player,
    /// appending `self.mesh_bones.len()` matrices into `out_gpu_mats`.
    /// Returns `(bone_offset, weapon_bone_R_mat, weapon_bone_L_mat)` in player-local Source Z-up space.
    pub fn evaluate_pose(
        &self,
        time_secs: f32,
        vel: [f32; 3],
        yaw_deg: f32,
        pitch_deg: f32,
        is_airborne: bool,
        is_ducking: bool,
        out_gpu_mats: &mut Vec<[[f32; 4]; 4]>,
    ) -> (u32, Option<[[f32; 4]; 3]>, Option<[[f32; 4]; 3]>) {
        let nb = self.mesh_bones.len();
        let bone_offset = out_gpu_mats.len() as u32;

        // Compute horizontal speed and local forward/right velocity components
        let speed_xy = (vel[0] * vel[0] + vel[1] * vel[1]).sqrt();
        let yaw_rad = yaw_deg.to_radians();
        let fwd_v = vel[0] * yaw_rad.cos() + vel[1] * yaw_rad.sin();
        let right_v = vel[0] * yaw_rad.sin() - vel[1] * yaw_rad.cos();

        // Pick primary locomotion clip + smooth speed-scaled cycle phase
        let (clip, cycle_rate) = if is_airborne {
            (&self.airwalk, 1.0f32)
        } else if is_ducking {
            (&self.crouch, if speed_xy > 25.0 { 1.4 } else { 0.85 })
        } else if speed_xy > 35.0 {
            let dir_clip = if fwd_v.abs() >= right_v.abs() * 0.85 {
                if fwd_v >= 0.0 {
                    &self.run_n
                } else {
                    &self.run_s
                }
            } else if right_v >= 0.0 {
                &self.run_e
            } else {
                &self.run_w
            };
            (dir_clip, (speed_xy / 280.0).clamp(0.45, 1.45))
        } else {
            (&self.stand, 1.0f32)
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
        let mut globals = vec![IDENTITY_3X4; nb];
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
            globals[i] = if par >= 0 && (par as usize) < i {
                mul_mat3x4(globals[par as usize], local_m)
            } else {
                local_m
            };
        }

        // Apply subtle aim pitch rotation around the spine's world-aligned +Y (left) axis
        // so mercenaries visibly look & aim their held weapons up/down!
        let clamped_pitch = pitch_deg.clamp(-65.0, 65.0);
        if clamped_pitch.abs() > 1.5 {
            if let Some(sp) = self.spine_pivot_idx {
                let pivot = [globals[sp][0][3], globals[sp][1][3], globals[sp][2][3]];
                let pitch_m = pitch_around_pivot(pivot, (clamped_pitch * 0.65).to_radians());
                for i in 0..nb {
                    if self.upper_body_mask[i] {
                        globals[i] = mul_mat3x4(pitch_m, globals[i]);
                    }
                }
            }
        }

        // Emit GPU skinning matrices: `M_skin[i] = G[i] * poseToBone[i]` in column-major `mat4`
        out_gpu_mats.reserve(nb);
        for i in 0..nb {
            let skin = mul_mat3x4(globals[i], self.mesh_bones[i].pose_to_bone);
            out_gpu_mats.push(mat3x4_to_col_major_mat4(skin));
        }

        let weapon_r = self.weapon_bone_idx.map(|wi| globals[wi]);
        let weapon_l = self.weapon_bone_l_idx.map(|wi| globals[wi]);
        (bone_offset, weapon_r, weapon_l)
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
    let num_frames = (i32_le(mdl, ao + 16).max(1) as usize).min(240);
    let anim_block = i32_le(mdl, ao + 52);
    let anim_data_rel = i32_le(mdl, ao + 56);
    if anim_block != 0 || anim_data_rel == 0 {
        return None;
    }
    let start_off = checked_rel(ao, anim_data_rel, mdl.len(), 4)?;

    // Walk `mstudioanim_t` linked list once to map `anim_bone_idx -> track_offset`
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

    let nb = mesh_bones.len();
    let mut out_pos = vec![[0.0f32; 3]; num_frames * nb];
    let mut out_quat = vec![[0.0f32, 0.0, 0.0, 1.0]; num_frames * nb];

    for frame in 0..num_frames {
        let fbase = frame * nb;
        for (mi, mb) in mesh_bones.iter().enumerate() {
            if let Some(ai) = mesh_to_anim[mi] {
                let ab = &anim_bones[ai];
                if let Some(track_p) = track_offs[ai] {
                    let (pos, quat) = eval_bone_track(mdl, track_p, ab, frame);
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
