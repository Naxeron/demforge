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
const STUDIO_DELTA: i32 = 0x0004;
const STUDIO_POST: i32 = 0x0010;
const STUDIO_ALLZEROS: i32 = 0x0020;
const STUDIO_OVERRIDE: i32 = 0x0800;

const MSTUDIO_ANIMDESC_SIZE: usize = 100;
const MSTUDIO_SEQDESC_SIZE: usize = 212;
const MSTUDIO_AUTOLAYER_SIZE: usize = 24;
const MSTUDIO_POSEPARAM_SIZE: usize = 20;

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

impl AnimClip {
    /// Authored cycles per second (`Studio_CPS`: `fps / max(num_frames - 1, 1)`).
    #[inline]
    pub fn cps(&self) -> f32 {
        if self.num_frames <= 1 {
            1.0
        } else {
            (self.fps / (self.num_frames - 1) as f32).clamp(0.2, 6.0)
        }
    }

    /// Sample this clip at normalized `cycle in [0, 1)` into `out_pos` and `out_quat`.
    pub fn sample_cycle(
        &self,
        cycle: f32,
        out_pos: &mut [[f32; 3]],
        out_quat: &mut [[f32; 4]],
    ) {
        let nb = self.num_bones.min(out_pos.len()).min(out_quat.len());
        if self.num_frames <= 1 {
            out_pos[..nb].copy_from_slice(&self.pos[..nb]);
            out_quat[..nb].copy_from_slice(&self.quat[..nb]);
            return;
        }
        // Valve `CalcAnimation`: `fFrame = cycle * (numframes - 1)` (SMD stores wrap frame at numframes-1)
        let span = (self.num_frames - 1) as f32;
        let f = cycle.rem_euclid(1.0) * span;
        let f0 = (f.floor() as usize).min(self.num_frames - 2);
        let f1 = f0 + 1;
        let frac = (f - f0 as f32).clamp(0.0, 1.0);
        let base0 = f0 * self.num_bones;
        let base1 = f1 * self.num_bones;
        for i in 0..nb {
            let p0 = self.pos[base0 + i];
            let p1 = self.pos[base1 + i];
            out_pos[i] = [
                p0[0] + (p1[0] - p0[0]) * frac,
                p0[1] + (p1[1] - p0[1]) * frac,
                p0[2] + (p1[2] - p0[2]) * frac,
            ];
            out_quat[i] = nlerp_quat(self.quat[base0 + i], self.quat[base1 + i], frac);
        }
    }
}

const MAX_STACK_BONES: usize = 128;

/// Locomotion animation clip supporting either a single clip or Valve's 9-way `3x3` blend grid
/// (`[SW, S, SE, W, Center, E, NW, N, NE]` indexed by `move_y` cols × `move_x` rows).
#[derive(Debug, Clone)]
pub enum LocomotionClip {
    Single(AnimClip),
    Grid3x3(Box<[AnimClip; 9]>),
}

impl LocomotionClip {
    #[inline]
    pub fn cps(&self) -> f32 {
        match self {
            LocomotionClip::Single(c) => c.cps(),
            // Use North (`runN`, cell 7) authored cycle rate (fallback South/Center)
            LocomotionClip::Grid3x3(g) => {
                if g[7].num_frames > 1 {
                    g[7].cps()
                } else if g[1].num_frames > 1 {
                    g[1].cps()
                } else {
                    g[4].cps()
                }
            }
        }
    }

    pub fn sample(
        &self,
        cycle: f32,
        move_x: f32,
        move_y: f32,
        out_pos: &mut [[f32; 3]],
        out_quat: &mut [[f32; 4]],
    ) {
        match self {
            LocomotionClip::Single(c) => c.sample_cycle(cycle, out_pos, out_quat),
            LocomotionClip::Grid3x3(g) => {
                // Param 0 (`col`) = `move_y` in [-1 (W), 0 (C), +1 (E)]
                // Param 1 (`row`) = `move_x` in [-1 (S), 0 (C), +1 (N)]
                let cu = (move_y.clamp(-1.0, 1.0) + 1.0).clamp(0.0, 2.0);
                let (c0, c1, sx) = if cu <= 1.0 {
                    (0usize, 1usize, cu)
                } else {
                    (1usize, 2usize, cu - 1.0)
                };
                let ru = (move_x.clamp(-1.0, 1.0) + 1.0).clamp(0.0, 2.0);
                let (r0, r1, sy) = if ru <= 1.0 {
                    (0usize, 1usize, ru)
                } else {
                    (1usize, 2usize, ru - 1.0)
                };

                let nb = out_pos.len().min(out_quat.len());
                let x_lo = sx < 0.001;
                let x_hi = sx > 0.999;
                let y_lo = sy < 0.001;
                let y_hi = sy > 0.999;

                if (x_lo || x_hi) && (y_lo || y_hi) {
                    let c = if x_hi { c1 } else { c0 };
                    let r = if y_hi { r1 } else { r0 };
                    g[r * 3 + c].sample_cycle(cycle, out_pos, out_quat);
                    return;
                }

                let mut tmp_p_stack = [[0.0f32; 3]; MAX_STACK_BONES];
                let mut tmp_q_stack = [[0.0f32, 0.0, 0.0, 1.0]; MAX_STACK_BONES];
                let mut tmp_p_heap = Vec::new();
                let mut tmp_q_heap = Vec::new();
                let (tmp_p, tmp_q): (&mut [[f32; 3]], &mut [[f32; 4]]) = if nb <= MAX_STACK_BONES {
                    (&mut tmp_p_stack[..nb], &mut tmp_q_stack[..nb])
                } else {
                    tmp_p_heap.resize(nb, [0.0f32; 3]);
                    tmp_q_heap.resize(nb, [0.0f32, 0.0, 0.0, 1.0]);
                    (&mut tmp_p_heap, &mut tmp_q_heap)
                };

                if x_lo || x_hi {
                    let c = if x_hi { c1 } else { c0 };
                    g[r0 * 3 + c].sample_cycle(cycle, out_pos, out_quat);
                    g[r1 * 3 + c].sample_cycle(cycle, tmp_p, tmp_q);
                    blend_pose_in_place(out_pos, out_quat, tmp_p, tmp_q, sy);
                    return;
                }
                if y_lo || y_hi {
                    let r = if y_hi { r1 } else { r0 };
                    g[r * 3 + c0].sample_cycle(cycle, out_pos, out_quat);
                    g[r * 3 + c1].sample_cycle(cycle, tmp_p, tmp_q);
                    blend_pose_in_place(out_pos, out_quat, tmp_p, tmp_q, sx);
                    return;
                }

                // General 4-corner bilinear blend
                let mut row1_p_stack = [[0.0f32; 3]; MAX_STACK_BONES];
                let mut row1_q_stack = [[0.0f32, 0.0, 0.0, 1.0]; MAX_STACK_BONES];
                let mut row1_p_heap = Vec::new();
                let mut row1_q_heap = Vec::new();
                let (row1_p, row1_q): (&mut [[f32; 3]], &mut [[f32; 4]]) = if nb <= MAX_STACK_BONES {
                    (&mut row1_p_stack[..nb], &mut row1_q_stack[..nb])
                } else {
                    row1_p_heap.resize(nb, [0.0f32; 3]);
                    row1_q_heap.resize(nb, [0.0f32, 0.0, 0.0, 1.0]);
                    (&mut row1_p_heap, &mut row1_q_heap)
                };

                g[r0 * 3 + c0].sample_cycle(cycle, out_pos, out_quat);
                g[r0 * 3 + c1].sample_cycle(cycle, tmp_p, tmp_q);
                blend_pose_in_place(out_pos, out_quat, tmp_p, tmp_q, sx);

                g[r1 * 3 + c0].sample_cycle(cycle, row1_p, row1_q);
                g[r1 * 3 + c1].sample_cycle(cycle, tmp_p, tmp_q);
                blend_pose_in_place(row1_p, row1_q, tmp_p, tmp_q, sx);

                blend_pose_in_place(out_pos, out_quat, row1_p, row1_q, sy);
            }
        }
    }
}

/// Single-frame delta pose cell inside a TF2 `3x4` additive `*_aimmatrix_*` layer.
#[derive(Debug, Clone)]
pub struct AimPose {
    pub pos: Vec<[f32; 3]>,
    pub quat: Vec<[f32; 4]>,
}

/// Pre-decoded Valve StudioMDL `3x4` additive aim matrix (`STUDIO_DELTA | STUDIO_POST`),
/// driven by `body_yaw` (`-AngleNormalize(eye_yaw - feet_yaw)`) and `body_pitch` (`-eye_pitch`).
#[derive(Debug, Clone)]
pub struct AimMatrix {
    pub cols: usize,
    pub rows: usize,
    pub is_post: bool,
    pub is_delta: bool,
    pub yaw_keys: Vec<f32>,
    pub pitch_keys: Vec<f32>,
    pub bone_weights: Vec<f32>,
    /// Row-major `[row * cols + col]` cells.
    pub cells: Vec<AimPose>,
}

impl AimMatrix {
    /// Apply this aim matrix additively onto local bone `(pos, quat)` matching Valve's
    /// `CalcPoseSingle` + `SlerpBones` (`bone_setup.cpp:1435-1475`).
    pub fn apply_additive(
        &self,
        aim_yaw_deg: f32,
        aim_pitch_deg: f32,
        pos: &mut [[f32; 3]],
        quat: &mut [[f32; 4]],
    ) {
        if self.cells.is_empty() || self.cols == 0 || self.rows == 0 {
            return;
        }
        // Valve `CMultiPlayerAnimState`:
        //   SetPoseParameter(body_yaw, -AngleNormalize(eye_yaw - feet_yaw))
        //   SetPoseParameter(body_pitch, -eye_pitch)
        let body_yaw = -aim_yaw_deg;
        let body_pitch = -aim_pitch_deg;

        let (c0, sx) = eval_pose_key(&self.yaw_keys, body_yaw);
        let (r0, sy) = eval_pose_key(&self.pitch_keys, body_pitch);
        let c1 = (c0 + 1).min(self.cols - 1);
        let r1 = (r0 + 1).min(self.rows - 1);

        let cell00 = &self.cells[r0 * self.cols + c0];
        let cell10 = &self.cells[r0 * self.cols + c1];
        let cell01 = &self.cells[r1 * self.cols + c0];
        let cell11 = &self.cells[r1 * self.cols + c1];

        let nb = pos
            .len()
            .min(quat.len())
            .min(self.bone_weights.len())
            .min(cell00.pos.len());

        for i in 0..nb {
            let w = self.bone_weights[i];
            if w <= 1e-5 {
                continue;
            }
            let dp0 = lerp3(cell00.pos[i], cell10.pos[i], sx);
            let dp1 = lerp3(cell01.pos[i], cell11.pos[i], sx);
            let dp = lerp3(dp0, dp1, sy);

            let dq0 = nlerp_quat(cell00.quat[i], cell10.quat[i], sx);
            let dq1 = nlerp_quat(cell01.quat[i], cell11.quat[i], sx);
            let dq = nlerp_quat(dq0, dq1, sy);

            if self.is_delta {
                pos[i][0] += dp[0] * w;
                pos[i][1] += dp[1] * w;
                pos[i][2] += dp[2] * w;
                quat[i] = if self.is_post {
                    quat_ma(quat[i], w, dq)
                } else {
                    quat_sm(w, dq, quat[i])
                };
            } else {
                pos[i] = lerp3(pos[i], dp, w);
                quat[i] = nlerp_quat(quat[i], dq, w);
            }
        }
    }
}

/// Per-player stateful animation controller mirroring Valve's `CMultiPlayerAnimState`.
/// Integrates animation cycle incrementally (zero speed-modulation phase jumps), manages
/// independent feet/torso yaw (`±45°` upper-body aim with 720°/s foot turn), and damps
/// directional 9-way blend & stance/air/crouch transitions smoothly at 360Hz+.
#[derive(Debug, Clone, Copy)]
pub struct PlayerAnimState {
    pub initialized: bool,
    pub last_tick_f: f64,
    pub last_origin: [f32; 3],
    pub last_class: u8,
    pub stance: WeaponStance,
    pub prev_stance: WeaponStance,
    pub stance_blend: f32,
    pub cycle: f32,
    pub feet_yaw: f32,
    pub goal_feet_yaw: f32,
    pub move_x: f32,
    pub move_y: f32,
    pub air_blend: f32,
    pub crouch_blend: f32,
}

impl Default for PlayerAnimState {
    fn default() -> Self {
        Self {
            initialized: false,
            last_tick_f: 0.0,
            last_origin: [0.0; 3],
            last_class: 0,
            stance: WeaponStance::Primary,
            prev_stance: WeaponStance::Primary,
            stance_blend: 1.0,
            cycle: 0.0,
            feet_yaw: 0.0,
            goal_feet_yaw: 0.0,
            move_x: 0.0,
            move_y: 0.0,
            air_blend: 0.0,
            crouch_blend: 0.0,
        }
    }
}

impl PlayerAnimState {
    /// Advance this player's animation state to `tick_f`. Handles pauses (`dt == 0`),
    /// reverse playback (`dt < 0`), scrubbing/seeks (`|dt| > 0.35s`), teleports, and class changes.
    #[allow(clippy::too_many_arguments)]
    pub fn update(
        &mut self,
        tick_f: f64,
        tick_interval: f32,
        origin: [f32; 3],
        vel: [f32; 3],
        eye_yaw: f32,
        class_id: u8,
        stance: WeaponStance,
        is_airborne: bool,
        is_ducking: bool,
        cps: (f32, f32, f32, f32), // (run_cps, crouch_walk_cps, stand_cps, airwalk_cps)
    ) {
        let (run_cps, crouch_cps, stand_cps, air_cps) = cps;
        let dt_demo = ((tick_f - self.last_tick_f) * tick_interval as f64) as f32;
        let dx = origin[0] - self.last_origin[0];
        let dy = origin[1] - self.last_origin[1];
        let dz = origin[2] - self.last_origin[2];
        let teleported = dx * dx + dy * dy + dz * dz > 192.0 * 192.0;

        let reset = !self.initialized
            || self.last_class != class_id
            || teleported
            || dt_demo.abs() > 0.35;

        let speed_xy = (vel[0] * vel[0] + vel[1] * vel[1]).sqrt();
        let ref_speed = class_max_run_speed(class_id);
        let move_ref = if is_ducking {
            ref_speed * 0.34
        } else {
            ref_speed
        };

        let compute_move = |ref_yaw: f32| -> (f32, f32) {
            if speed_xy <= 8.0 {
                return (0.0, 0.0);
            }
            let vel_yaw = vel[1].atan2(vel[0]).to_degrees();
            // Valve `ComputePoseParam_MoveYaw`:
            //   flYaw = AngleNormalize(vel_yaw - eye_yaw)
            //   move_x = cos(flYaw), move_y = -sin(flYaw), projected onto [-1, 1] box
            let rel_rad = angle_normalize(vel_yaw - ref_yaw).to_radians();
            let mut mx = rel_rad.cos();
            let mut my = -rel_rad.sin();
            let max_c = mx.abs().max(my.abs());
            if max_c > 1e-5 {
                mx /= max_c;
                my /= max_c;
            }
            let scale = (speed_xy / move_ref).clamp(0.0, 1.0);
            (mx * scale, my * scale)
        };

        if reset {
            let ey = angle_normalize(eye_yaw);
            let (tmx, tmy) = compute_move(ey);
            self.initialized = true;
            self.last_class = class_id;
            self.stance = stance;
            self.prev_stance = stance;
            self.stance_blend = 1.0;
            self.feet_yaw = ey;
            self.goal_feet_yaw = ey;
            self.move_x = tmx;
            self.move_y = tmy;
            self.air_blend = if is_airborne { 1.0 } else { 0.0 };
            self.crouch_blend = if is_ducking { 1.0 } else { 0.0 };
            // Deterministic initial phase on seek/first-frame so scrubbed frames show natural stride
            let init_cps = if is_airborne {
                air_cps
            } else if speed_xy > 12.0 {
                if is_ducking {
                    crouch_cps
                } else {
                    run_cps
                }
            } else {
                stand_cps
            };
            self.cycle = ((tick_f * tick_interval as f64 * init_cps as f64) as f32).rem_euclid(1.0);
            self.last_tick_f = tick_f;
            self.last_origin = origin;
            return;
        }

        if dt_demo.abs() < 1e-6 {
            self.last_tick_f = tick_f;
            self.last_origin = origin;
            return;
        }

        let adt = dt_demo.abs();

        // 1. Stance crossfade (~140ms)
        if stance != self.stance {
            self.prev_stance = self.stance;
            self.stance = stance;
            self.stance_blend = 0.0;
        }
        if self.stance_blend < 1.0 {
            self.stance_blend = (self.stance_blend + adt / 0.14).min(1.0);
        }

        // 2. Valve `CMultiPlayerAnimState::ComputePoseParam_AimYaw` (feet follow & ±45° torso twist)
        let b_moving = speed_xy > 10.0 || is_airborne;
        if b_moving {
            self.goal_feet_yaw = angle_normalize(eye_yaw);
        } else {
            let yaw_delta = angle_normalize(self.goal_feet_yaw - eye_yaw);
            if yaw_delta.abs() > 45.0 {
                let side = if yaw_delta > 0.0 { -45.0 } else { 45.0 };
                self.goal_feet_yaw = angle_normalize(self.goal_feet_yaw + side);
                let rem = angle_normalize(self.goal_feet_yaw - eye_yaw);
                if rem.abs() > 45.0 {
                    self.goal_feet_yaw = angle_normalize(eye_yaw + rem.signum() * 45.0);
                }
            }
        }

        // Valve `ConvergeYawAngles(goal, 720.0 deg/s, adt, current)` with `FADE_TURN_DEGREES = 60`
        let delta = angle_normalize(self.goal_feet_yaw - self.feet_yaw);
        let ad = delta.abs();
        let scale = (ad / 60.0).clamp(0.01, 1.0);
        let max_step = 720.0 * adt * scale;
        if ad <= max_step {
            self.feet_yaw = self.goal_feet_yaw;
        } else {
            self.feet_yaw = angle_normalize(self.feet_yaw + max_step * delta.signum());
        }
        // Keep feet within ±50° of eye_yaw during extreme 180° rocket-jump flicks so weapon aim never lags
        let lag = angle_normalize(self.feet_yaw - eye_yaw);
        if lag.abs() > 50.0 {
            self.feet_yaw = angle_normalize(eye_yaw + lag.signum() * 50.0);
        }

        // 3. Smoothly damp 9-way directional blend params (`move_x`, `move_y`)
        let (target_mx, target_my) = compute_move(self.feet_yaw);
        let move_alpha = 1.0 - (-adt / 0.055).exp();
        self.move_x += (target_mx - self.move_x) * move_alpha;
        self.move_y += (target_my - self.move_y) * move_alpha;
        if target_mx == 0.0 && self.move_x.abs() < 1e-3 {
            self.move_x = 0.0;
        }
        if target_my == 0.0 && self.move_y.abs() < 1e-3 {
            self.move_y = 0.0;
        }

        // 4. Smoothly transition grounded <-> airborne & standing <-> crouched (~100ms)
        let step = adt / 0.10;
        self.air_blend = move_toward(self.air_blend, if is_airborne { 1.0 } else { 0.0 }, step);
        self.crouch_blend =
            move_toward(self.crouch_blend, if is_ducking { 1.0 } else { 0.0 }, step);

        // 5. Incrementally integrate normalized cycle (immune to speed-modulation phase jumps!)
        let move_mag = (self.move_x * self.move_x + self.move_y * self.move_y)
            .sqrt()
            .min(1.0);
        let ground_cps = if move_mag > 0.05 {
            let r_cps = run_cps * (speed_xy / ref_speed).clamp(0.45, 1.45);
            let c_cps = crouch_cps * (speed_xy / (ref_speed * 0.34)).clamp(0.45, 1.45);
            r_cps + (c_cps - r_cps) * self.crouch_blend
        } else {
            stand_cps
        };
        let active_cps = ground_cps + (air_cps - ground_cps) * self.air_blend;
        self.cycle = (self.cycle + dt_demo * active_cps).rem_euclid(1.0);

        self.last_tick_f = tick_f;
        self.last_origin = origin;
    }

    /// Relative upper-body aim yaw (`eye_yaw - feet_yaw`) in `[-180, 180]`.
    #[inline]
    pub fn aim_yaw(&self, eye_yaw: f32) -> f32 {
        angle_normalize(eye_yaw - self.feet_yaw)
    }
}

/// Standard TF2 base ground run speeds (HU/s) per class ID (`1..=9`).
#[inline]
fn class_max_run_speed(class_id: u8) -> f32 {
    match class_id {
        1 => 400.0, // Scout
        2 => 300.0, // Sniper
        3 => 240.0, // Soldier
        4 => 280.0, // Demoman
        5 => 320.0, // Medic
        6 => 230.0, // Heavy
        7 => 300.0, // Pyro
        8 => 320.0, // Spy
        9 => 300.0, // Engineer
        _ => 300.0,
    }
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

/// Complete locomotion & aim-matrix set for one weapon stance (`PRIMARY`, `SECONDARY`, or `MELEE`).
#[derive(Debug, Clone)]
pub struct StanceClips {
    pub stand: AnimClip,
    pub crouch: AnimClip,
    pub run: LocomotionClip,
    pub crouch_walk: LocomotionClip,
    pub airwalk: LocomotionClip,
    /// Indices into `ClassAnimSet::aim_matrices` for each locomotion state's authored autolayer.
    pub aim_stand: Option<usize>,
    pub aim_run: Option<usize>,
    pub aim_crouch: Option<usize>,
    pub aim_crouch_walk: Option<usize>,
    pub aim_air: Option<usize>,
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
    pub aim_matrices: Vec<AimMatrix>,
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

        // Parse pose parameters and rich sequence metadata (including autolayers, weights, posekeys)
        let pose_params = parse_pose_param_names(&anim_mdl);
        let (seq_metas, seq_by_name) = parse_seq_meta(&anim_mdl, anim_bones.len());

        let find_seq = |candidates: &[String]| -> Option<usize> {
            for cand in candidates {
                if let Some(&si) = seq_by_name.get(&cand.to_ascii_lowercase()) {
                    return Some(si);
                }
            }
            None
        };

        // Deduplicated loader for `3x4` additive `*_aimmatrix_*` sequences
        let mut aim_matrices: Vec<AimMatrix> = Vec::new();
        let mut aim_cache: HashMap<usize, Option<usize>> = HashMap::new();
        let mut get_or_load_aim = |seq_idx: usize| -> Option<usize> {
            if let Some(&cached) = aim_cache.get(&seq_idx) {
                return cached;
            }
            let loaded = seq_metas
                .get(seq_idx)
                .and_then(|meta| {
                    decode_aim_matrix(
                        &anim_mdl,
                        &anim_bones,
                        &mesh_bones,
                        &mesh_to_anim,
                        &pose_params,
                        meta,
                    )
                })
                .map(|am| {
                    let idx = aim_matrices.len();
                    aim_matrices.push(am);
                    idx
                });
            aim_cache.insert(seq_idx, loaded);
            loaded
        };

        let decode_loco_seq = |seq_idx: usize, fallback: &AnimClip| -> LocomotionClip {
            let Some(meta) = seq_metas.get(seq_idx) else {
                return LocomotionClip::Single(fallback.clone());
            };
            if meta.groupsize == [3, 3] && meta.anim_ids.len() >= 9 {
                // Check if param0/param1 are ever transposed (`move_x` first instead of `move_y`)
                let p0_is_move_x = meta.param_idx[0] >= 0
                    && pose_params
                        .get(meta.param_idx[0] as usize)
                        .map(|n| n.eq_ignore_ascii_case("move_x"))
                        .unwrap_or(false);
                let mut cells: Vec<AnimClip> = Vec::with_capacity(9);
                for r in 0..3 {
                    for c in 0..3 {
                        let raw_idx = if p0_is_move_x { c * 3 + r } else { r * 3 + c };
                        let aid = meta.anim_ids[raw_idx];
                        let clip = decode_anim_clip(
                            &anim_mdl,
                            &anim_bones,
                            &mesh_bones,
                            &mesh_to_anim,
                            aid,
                        )
                        .unwrap_or_else(|| fallback.clone());
                        cells.push(clip);
                    }
                }
                if let Ok(arr) = <[AnimClip; 9]>::try_from(cells) {
                    return LocomotionClip::Grid3x3(Box::new(arr));
                }
            }
            let aid = meta.anim_ids.first().copied().unwrap_or(0);
            let clip = decode_anim_clip(&anim_mdl, &anim_bones, &mesh_bones, &mesh_to_anim, aid)
                .unwrap_or_else(|| fallback.clone());
            LocomotionClip::Single(clip)
        };

        let mut load_stance = |tag: &str, fallbacks: &[&str]| -> Option<StanceClips> {
            let mut stand_cands = vec![format!("stand_{tag}")];
            let mut crouch_cands = vec![format!("crouch_{tag}")];
            let mut run_cands = vec![format!("run_{tag}")];
            let mut cwalk_cands = vec![format!("crouch_walk_{tag}")];
            let mut air_cands = vec![format!("airwalk_{tag}"), format!("a_jumpfloat_{tag}")];
            for fb in fallbacks {
                stand_cands.push(format!("stand_{fb}"));
                crouch_cands.push(format!("crouch_{fb}"));
                run_cands.push(format!("run_{fb}"));
                cwalk_cands.push(format!("crouch_walk_{fb}"));
                air_cands.push(format!("airwalk_{fb}"));
            }

            let stand_si = find_seq(&stand_cands)?;
            let crouch_si = find_seq(&crouch_cands).unwrap_or(stand_si);
            let run_si = find_seq(&run_cands).unwrap_or(stand_si);
            let cwalk_si = find_seq(&cwalk_cands).unwrap_or(crouch_si);
            let air_si = find_seq(&air_cands).unwrap_or(crouch_si);

            let stand_aid = *seq_metas[stand_si].anim_ids.first()?;
            let stand =
                decode_anim_clip(&anim_mdl, &anim_bones, &mesh_bones, &mesh_to_anim, stand_aid)?;
            let crouch_aid = seq_metas[crouch_si].anim_ids.first().copied().unwrap_or(stand_aid);
            let crouch =
                decode_anim_clip(&anim_mdl, &anim_bones, &mesh_bones, &mesh_to_anim, crouch_aid)
                    .unwrap_or_else(|| stand.clone());
            let run = decode_loco_seq(run_si, &stand);
            let crouch_walk = decode_loco_seq(cwalk_si, &crouch);
            let airwalk = decode_loco_seq(air_si, &crouch);

            // Resolve authored `*_aimmatrix_*` autolayers from each sequence (with name fallback)
            let fallback_aim_si = seq_metas[stand_si]
                .aim_autolayer
                .or_else(|| seq_by_name.get(&format!("{tag}_aimmatrix_idle")).copied());
            let aim_stand = seq_metas[stand_si]
                .aim_autolayer
                .or(fallback_aim_si)
                .and_then(&mut get_or_load_aim);
            let aim_run = seq_metas[run_si]
                .aim_autolayer
                .or(fallback_aim_si)
                .and_then(&mut get_or_load_aim);
            let aim_crouch = seq_metas[crouch_si]
                .aim_autolayer
                .or(fallback_aim_si)
                .and_then(&mut get_or_load_aim);
            let aim_crouch_walk = seq_metas[cwalk_si]
                .aim_autolayer
                .or(seq_metas[crouch_si].aim_autolayer)
                .or(fallback_aim_si)
                .and_then(&mut get_or_load_aim);
            let aim_air = seq_metas[air_si]
                .aim_autolayer
                .or(fallback_aim_si)
                .and_then(&mut get_or_load_aim);

            Some(StanceClips {
                stand,
                crouch,
                run,
                crouch_walk,
                airwalk,
                aim_stand,
                aim_run,
                aim_crouch,
                aim_crouch_walk,
                aim_air,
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
            aim_matrices,
            stances: [primary, secondary, melee],
        })
    }

    /// Return authored cycles-per-second `(run, crouch_walk, stand, airwalk)` for `stance`.
    #[inline]
    pub fn stance_cps(&self, stance: WeaponStance) -> (f32, f32, f32, f32) {
        let sc = &self.stances[stance as usize];
        (
            sc.run.cps(),
            sc.crouch_walk.cps(),
            sc.stand.cps(),
            sc.airwalk.cps(),
        )
    }

    /// Evaluate one stance's local `(pos, quat)` pose including 9-way locomotion,
    /// stand/crouch/air transitions, and exact Valve `3x4` additive `*_aimmatrix_*` layer.
    /// Returns `true` if a real `AimMatrix` was applied.
    fn eval_stance_pose(
        &self,
        sc: &StanceClips,
        st: &PlayerAnimState,
        aim_yaw_deg: f32,
        aim_pitch_deg: f32,
        out_pos: &mut [[f32; 3]],
        out_quat: &mut [[f32; 4]],
    ) -> bool {
        let nb = out_pos.len().min(out_quat.len());
        let move_mag = (st.move_x * st.move_x + st.move_y * st.move_y)
            .sqrt()
            .min(1.0);
        let mut applied_aim = false;

        let apply_aim = |aim_idx: Option<usize>,
                         p: &mut [[f32; 3]],
                         q: &mut [[f32; 4]],
                         applied: &mut bool| {
            if let Some(ai) = aim_idx {
                if let Some(am) = self.aim_matrices.get(ai) {
                    am.apply_additive(aim_yaw_deg, aim_pitch_deg, p, q);
                    *applied = true;
                }
            }
        };

        let eval_ground = |p: &mut [[f32; 3]], q: &mut [[f32; 4]], applied: &mut bool| {
            let mut tmp_p_s = [[0.0f32; 3]; MAX_STACK_BONES];
            let mut tmp_q_s = [[0.0f32, 0.0, 0.0, 1.0]; MAX_STACK_BONES];
            let mut tmp_p_h = Vec::new();
            let mut tmp_q_h = Vec::new();
            let (tmp_p, tmp_q): (&mut [[f32; 3]], &mut [[f32; 4]]) = if nb <= MAX_STACK_BONES {
                (&mut tmp_p_s[..nb], &mut tmp_q_s[..nb])
            } else {
                tmp_p_h.resize(nb, [0.0f32; 3]);
                tmp_q_h.resize(nb, [0.0f32, 0.0, 0.0, 1.0]);
                (&mut tmp_p_h, &mut tmp_q_h)
            };

            // Upright pose: smooth crossfade from idle breathing `stand` -> 9-way `run` grid
            let eval_upright = |up_p: &mut [[f32; 3]], up_q: &mut [[f32; 4]], app: &mut bool| {
                if move_mag < 0.02 {
                    sc.stand.sample_cycle(st.cycle, up_p, up_q);
                    apply_aim(sc.aim_stand, up_p, up_q, app);
                } else if move_mag >= 0.20 {
                    sc.run.sample(st.cycle, st.move_x, st.move_y, up_p, up_q);
                    apply_aim(sc.aim_run, up_p, up_q, app);
                } else {
                    let t = (move_mag - 0.02) / 0.18;
                    let mut run_p_s = [[0.0f32; 3]; MAX_STACK_BONES];
                    let mut run_q_s = [[0.0f32, 0.0, 0.0, 1.0]; MAX_STACK_BONES];
                    let mut run_p_h = Vec::new();
                    let mut run_q_h = Vec::new();
                    let (run_p, run_q): (&mut [[f32; 3]], &mut [[f32; 4]]) =
                        if nb <= MAX_STACK_BONES {
                            (&mut run_p_s[..nb], &mut run_q_s[..nb])
                        } else {
                            run_p_h.resize(nb, [0.0f32; 3]);
                            run_q_h.resize(nb, [0.0f32, 0.0, 0.0, 1.0]);
                            (&mut run_p_h, &mut run_q_h)
                        };
                    sc.stand.sample_cycle(st.cycle, up_p, up_q);
                    apply_aim(sc.aim_stand, up_p, up_q, app);
                    sc.run.sample(st.cycle, st.move_x, st.move_y, run_p, run_q);
                    apply_aim(sc.aim_run, run_p, run_q, app);
                    blend_pose_in_place(up_p, up_q, run_p, run_q, t);
                }
            };

            // Crouched pose: smooth crossfade from `crouch` -> 9-way `crouch_walk` grid
            let eval_crouch = |cr_p: &mut [[f32; 3]], cr_q: &mut [[f32; 4]], app: &mut bool| {
                if move_mag < 0.02 {
                    sc.crouch.sample_cycle(st.cycle, cr_p, cr_q);
                    apply_aim(sc.aim_crouch, cr_p, cr_q, app);
                } else if move_mag >= 0.20 {
                    sc.crouch_walk
                        .sample(st.cycle, st.move_x, st.move_y, cr_p, cr_q);
                    apply_aim(sc.aim_crouch_walk, cr_p, cr_q, app);
                } else {
                    let t = (move_mag - 0.02) / 0.18;
                    let mut cw_p_s = [[0.0f32; 3]; MAX_STACK_BONES];
                    let mut cw_q_s = [[0.0f32, 0.0, 0.0, 1.0]; MAX_STACK_BONES];
                    let mut cw_p_h = Vec::new();
                    let mut cw_q_h = Vec::new();
                    let (cw_p, cw_q): (&mut [[f32; 3]], &mut [[f32; 4]]) = if nb <= MAX_STACK_BONES
                    {
                        (&mut cw_p_s[..nb], &mut cw_q_s[..nb])
                    } else {
                        cw_p_h.resize(nb, [0.0f32; 3]);
                        cw_q_h.resize(nb, [0.0f32, 0.0, 0.0, 1.0]);
                        (&mut cw_p_h, &mut cw_q_h)
                    };
                    sc.crouch.sample_cycle(st.cycle, cr_p, cr_q);
                    apply_aim(sc.aim_crouch, cr_p, cr_q, app);
                    sc.crouch_walk
                        .sample(st.cycle, st.move_x, st.move_y, cw_p, cw_q);
                    apply_aim(sc.aim_crouch_walk, cw_p, cw_q, app);
                    blend_pose_in_place(cr_p, cr_q, cw_p, cw_q, t);
                }
            };

            if st.crouch_blend <= 0.001 {
                eval_upright(p, q, applied);
            } else if st.crouch_blend >= 0.999 {
                eval_crouch(p, q, applied);
            } else {
                eval_upright(p, q, applied);
                eval_crouch(tmp_p, tmp_q, applied);
                blend_pose_in_place(p, q, tmp_p, tmp_q, st.crouch_blend);
            }
        };

        if st.air_blend <= 0.001 {
            eval_ground(out_pos, out_quat, &mut applied_aim);
        } else if st.air_blend >= 0.999 {
            sc.airwalk
                .sample(st.cycle, st.move_x, st.move_y, out_pos, out_quat);
            apply_aim(sc.aim_air, out_pos, out_quat, &mut applied_aim);
        } else {
            let mut air_p_s = [[0.0f32; 3]; MAX_STACK_BONES];
            let mut air_q_s = [[0.0f32, 0.0, 0.0, 1.0]; MAX_STACK_BONES];
            let mut air_p_h = Vec::new();
            let mut air_q_h = Vec::new();
            let (air_p, air_q): (&mut [[f32; 3]], &mut [[f32; 4]]) = if nb <= MAX_STACK_BONES {
                (&mut air_p_s[..nb], &mut air_q_s[..nb])
            } else {
                air_p_h.resize(nb, [0.0f32; 3]);
                air_q_h.resize(nb, [0.0f32, 0.0, 0.0, 1.0]);
                (&mut air_p_h, &mut air_q_h)
            };
            eval_ground(out_pos, out_quat, &mut applied_aim);
            sc.airwalk
                .sample(st.cycle, st.move_x, st.move_y, air_p, air_q);
            apply_aim(sc.aim_air, air_p, air_q, &mut applied_aim);
            blend_pose_in_place(out_pos, out_quat, air_p, air_q, st.air_blend);
        }

        applied_aim
    }

    /// Evaluate animated Source Z-up GPU skinning matrices (`mat4`, column-major) for a live player,
    /// appending `self.mesh_bones.len()` matrices into `out_gpu_mats` and writing player-local
    /// global bone transforms `G[0..nb]` into `out_globals` for multi-bone wearable/weapon bone-merge!
    /// Returns `(bone_offset, weapon_bone_R_mat, weapon_bone_L_mat)` in player-local Source Z-up space.
    pub fn evaluate_pose(
        &self,
        anim_state: &PlayerAnimState,
        aim_yaw_deg: f32,
        aim_pitch_deg: f32,
        out_gpu_mats: &mut Vec<[[f32; 4]; 4]>,
        out_globals: &mut Vec<[[f32; 4]; 3]>,
    ) -> (u32, Option<[[f32; 4]; 3]>, Option<[[f32; 4]; 3]>) {
        let nb = self.mesh_bones.len();
        let bone_offset = out_gpu_mats.len() as u32;

        let mut pos_stack = [[0.0f32; 3]; MAX_STACK_BONES];
        let mut quat_stack = [[0.0f32, 0.0, 0.0, 1.0]; MAX_STACK_BONES];
        let mut pos_heap = Vec::new();
        let mut quat_heap = Vec::new();
        let (local_pos, local_quat): (&mut [[f32; 3]], &mut [[f32; 4]]) = if nb <= MAX_STACK_BONES {
            (&mut pos_stack[..nb], &mut quat_stack[..nb])
        } else {
            pos_heap.resize(nb, [0.0f32; 3]);
            quat_heap.resize(nb, [0.0f32, 0.0, 0.0, 1.0]);
            (&mut pos_heap, &mut quat_heap)
        };

        let sc = &self.stances[anim_state.stance as usize];
        let mut applied_aim = self.eval_stance_pose(
            sc,
            anim_state,
            aim_yaw_deg,
            aim_pitch_deg,
            local_pos,
            local_quat,
        );

        // Smooth weapon-switch stance crossfade
        if anim_state.stance_blend < 0.999 && anim_state.prev_stance != anim_state.stance {
            let mut prev_p_s = [[0.0f32; 3]; MAX_STACK_BONES];
            let mut prev_q_s = [[0.0f32, 0.0, 0.0, 1.0]; MAX_STACK_BONES];
            let mut prev_p_h = Vec::new();
            let mut prev_q_h = Vec::new();
            let (prev_p, prev_q): (&mut [[f32; 3]], &mut [[f32; 4]]) = if nb <= MAX_STACK_BONES {
                (&mut prev_p_s[..nb], &mut prev_q_s[..nb])
            } else {
                prev_p_h.resize(nb, [0.0f32; 3]);
                prev_q_h.resize(nb, [0.0f32, 0.0, 0.0, 1.0]);
                (&mut prev_p_h, &mut prev_q_h)
            };
            let prev_sc = &self.stances[anim_state.prev_stance as usize];
            let prev_aim = self.eval_stance_pose(
                prev_sc,
                anim_state,
                aim_yaw_deg,
                aim_pitch_deg,
                prev_p,
                prev_q,
            );
            applied_aim = applied_aim || prev_aim;
            // Blend from `prev` (weight 1 - stance_blend) toward `cur` (weight stance_blend)
            blend_pose_in_place(
                local_pos,
                local_quat,
                prev_p,
                prev_q,
                1.0 - anim_state.stance_blend,
            );
        }

        // Build global Z-up bone transforms `G[i]`
        out_globals.clear();
        out_globals.resize(nb, IDENTITY_3X4);
        for i in 0..nb {
            let local_m = quat_pos_to_mat3x4(local_quat[i], local_pos[i]);
            let par = self.mesh_bones[i].parent;
            out_globals[i] = if par >= 0 && (par as usize) < i {
                mul_mat3x4(out_globals[par as usize], local_m)
            } else {
                local_m
            };
        }

        // Fallback spine pitch only if a custom model lacked any `*_aimmatrix_*` layer
        if !applied_aim {
            let clamped_pitch = aim_pitch_deg.clamp(-65.0, 65.0);
            if clamped_pitch.abs() > 1.5 {
                if let Some(sp) = self.spine_pivot_idx {
                    let pivot = [
                        out_globals[sp][0][3],
                        out_globals[sp][1][3],
                        out_globals[sp][2][3],
                    ];
                    let pitch_m = pitch_around_pivot(pivot, (clamped_pitch * 0.65).to_radians());
                    for i in 0..nb {
                        if self.upper_body_mask[i] {
                            out_globals[i] = mul_mat3x4(pitch_m, out_globals[i]);
                        }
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
// STUDIOMDL V48 SEQUENCE, AIM-MATRIX & ANIMATION RLE DECODER
// =============================================================================

struct SeqMeta {
    flags: i32,
    groupsize: [usize; 2],
    param_idx: [i32; 2],
    param_start: [f32; 2],
    param_end: [f32; 2],
    anim_ids: Vec<usize>,
    aim_autolayer: Option<usize>,
    weightlist_off: Option<usize>,
    posekey_off: Option<usize>,
}

fn parse_pose_param_names(mdl: &[u8]) -> Vec<String> {
    if mdl.len() < 308 {
        return Vec::new();
    }
    let num_pp = i32_le(mdl, 300).clamp(0, 64) as usize;
    let pp_idx = i32_le(mdl, 304).max(0) as usize;
    let mut out = Vec::with_capacity(num_pp);
    for i in 0..num_pp {
        let po = pp_idx + i * MSTUDIO_POSEPARAM_SIZE;
        if po + MSTUDIO_POSEPARAM_SIZE > mdl.len() {
            break;
        }
        let name_rel = i32_le(mdl, po);
        out.push(read_cstr_rel(mdl, po, name_rel).unwrap_or_default());
    }
    out
}

fn parse_seq_meta(mdl: &[u8], num_anim_bones: usize) -> (Vec<SeqMeta>, HashMap<String, usize>) {
    let num_seq = i32_le(mdl, 188).max(0) as usize;
    let seq_idx = i32_le(mdl, 192).max(0) as usize;

    // First pass: collect lowercase sequence labels so autolayers can resolve target names cleanly
    let mut seq_names = Vec::with_capacity(num_seq);
    let mut by_name: HashMap<String, usize> = HashMap::with_capacity(num_seq);
    for i in 0..num_seq {
        let so = seq_idx + i * MSTUDIO_SEQDESC_SIZE;
        if so + MSTUDIO_SEQDESC_SIZE > mdl.len() {
            break;
        }
        let lbl_off = i32_le(mdl, so + 4);
        let lname = read_cstr_rel(mdl, so, lbl_off)
            .unwrap_or_default()
            .to_ascii_lowercase();
        if !lname.is_empty() {
            by_name.entry(lname.clone()).or_insert(i);
        }
        seq_names.push(lname);
    }

    // Second pass: parse full blend grid, pose keys, weightlists, and aimmatrix autolayers
    let mut metas = Vec::with_capacity(seq_names.len());
    for i in 0..seq_names.len() {
        let so = seq_idx + i * MSTUDIO_SEQDESC_SIZE;
        let flags = i32_le(mdl, so + 12);
        let anim_idx_off = i32_le(mdl, so + 60);
        let g0 = i32_le(mdl, so + 68).max(1) as usize;
        let g1 = i32_le(mdl, so + 72).max(1) as usize;
        let p0 = i32_le(mdl, so + 76);
        let p1 = i32_le(mdl, so + 80);
        let ps0 = f32_le(mdl, so + 84);
        let ps1 = f32_le(mdl, so + 88);
        let pe0 = f32_le(mdl, so + 92);
        let pe1 = f32_le(mdl, so + 96);

        let total = g0.saturating_mul(g1).min(64);
        let mut anim_ids = Vec::with_capacity(total);
        if let Some(table_off) = checked_rel(so, anim_idx_off, mdl.len(), total * 2) {
            for k in 0..total {
                let aid = i16_le(mdl, table_off + k * 2);
                if aid >= 0 {
                    anim_ids.push(aid as usize);
                }
            }
        }

        // First autolayer whose target sequence name contains `"aimmatrix"`
        let num_al = i32_le(mdl, so + 148).clamp(0, 32) as usize;
        let al_rel = i32_le(mdl, so + 152);
        let mut aim_autolayer = None;
        if num_al > 0 && al_rel != 0 {
            if let Some(al_base) = checked_rel(so, al_rel, mdl.len(), num_al * MSTUDIO_AUTOLAYER_SIZE)
            {
                for k in 0..num_al {
                    let ao = al_base + k * MSTUDIO_AUTOLAYER_SIZE;
                    let aseq = i16_le(mdl, ao);
                    if aseq >= 0 {
                        if let Some(aname) = seq_names.get(aseq as usize) {
                            if aname.contains("aimmatrix") {
                                aim_autolayer = Some(aseq as usize);
                                break;
                            }
                        }
                    }
                }
            }
        }

        let wl_rel = i32_le(mdl, so + 156);
        let weightlist_off = if wl_rel != 0 && num_anim_bones > 0 {
            checked_rel(so, wl_rel, mdl.len(), num_anim_bones * 4)
        } else {
            None
        };

        let pk_rel = i32_le(mdl, so + 160);
        let posekey_off = if pk_rel != 0 {
            // `pPoseKey(iParam, iAnim) = base + iParam * g0 + iAnim` -> needs `g0 + g1` floats
            checked_rel(so, pk_rel, mdl.len(), (g0 + g1) * 4)
        } else {
            None
        };

        metas.push(SeqMeta {
            flags,
            groupsize: [g0, g1],
            param_idx: [p0, p1],
            param_start: [ps0, ps1],
            param_end: [pe0, pe1],
            anim_ids,
            aim_autolayer,
            weightlist_off,
            posekey_off,
        });
    }

    (metas, by_name)
}

fn decode_aim_matrix(
    mdl: &[u8],
    anim_bones: &[MdlBone],
    mesh_bones: &[MdlBone],
    mesh_to_anim: &[Option<usize>],
    pose_params: &[String],
    meta: &SeqMeta,
) -> Option<AimMatrix> {
    let raw_g0 = meta.groupsize[0];
    let raw_g1 = meta.groupsize[1];
    if raw_g0 == 0 || raw_g1 == 0 || meta.anim_ids.len() < raw_g0 * raw_g1 {
        return None;
    }

    let is_delta = (meta.flags & STUDIO_DELTA) != 0;
    let is_post = (meta.flags & STUDIO_POST) != 0;

    // Check if param0/param1 are swapped (`body_pitch` before `body_yaw`); TF2 is `[body_yaw, body_pitch]`
    let transposed = meta.param_idx[0] >= 0
        && pose_params
            .get(meta.param_idx[0] as usize)
            .map(|n| n.eq_ignore_ascii_case("body_pitch"))
            .unwrap_or(false);

    let (cols, rows) = if transposed {
        (raw_g1, raw_g0)
    } else {
        (raw_g0, raw_g1)
    };

    // Read pose keys (`pPoseKey(0, c)` and `pPoseKey(1, r)`) or build linear fallback from param bounds
    let read_keys = |param_slot: usize, count: usize, default_lo: f32, default_hi: f32| -> Vec<f32> {
        if let Some(pk_base) = meta.posekey_off {
            let start = pk_base + param_slot * raw_g0 * 4;
            if start + count * 4 <= mdl.len() {
                let mut ks = Vec::with_capacity(count);
                let mut valid = true;
                for k in 0..count {
                    let v = f32_le(mdl, start + k * 4);
                    if !v.is_finite() {
                        valid = false;
                        break;
                    }
                    ks.push(v);
                }
                if valid && ks.len() == count {
                    return ks;
                }
            }
        }
        let s = meta.param_start[param_slot];
        let e = meta.param_end[param_slot];
        let (lo, hi) = if (e - s).abs() > 1e-3 {
            (s, e)
        } else {
            (default_lo, default_hi)
        };
        if count <= 1 {
            return vec![lo];
        }
        (0..count)
            .map(|k| lo + (hi - lo) * (k as f32 / (count - 1) as f32))
            .collect()
    };

    let (yaw_keys, pitch_keys) = if transposed {
        (
            read_keys(1, cols, 45.0, -45.0),
            read_keys(0, rows, 90.0, -45.0),
        )
    } else {
        (
            read_keys(0, cols, 45.0, -45.0),
            read_keys(1, rows, 90.0, -45.0),
        )
    };

    // Map per-bone sequence weightlist onto `mesh_bones`
    let nb = mesh_bones.len();
    let mut bone_weights = vec![0.0f32; nb];
    if let Some(wl_off) = meta.weightlist_off {
        for (mi, ai_opt) in mesh_to_anim.iter().enumerate() {
            if let Some(ai) = *ai_opt {
                if ai < anim_bones.len() && wl_off + (ai + 1) * 4 <= mdl.len() {
                    let w = f32_le(mdl, wl_off + ai * 4);
                    bone_weights[mi] = if w.is_finite() { w.clamp(0.0, 1.0) } else { 0.0 };
                }
            }
        }
    } else {
        bone_weights.fill(1.0);
    }

    // Decode frame 0 of each `cols x rows` cell (handles `STUDIO_ALLZEROS` / delta identity cleanly)
    let mut cells = Vec::with_capacity(cols * rows);
    for r in 0..rows {
        for c in 0..cols {
            let raw_idx = if transposed {
                c * raw_g0 + r
            } else {
                r * raw_g0 + c
            };
            let aid = meta.anim_ids[raw_idx];
            let pose = decode_aim_pose(mdl, anim_bones, mesh_bones, mesh_to_anim, aid, is_delta);
            cells.push(pose);
        }
    }

    Some(AimMatrix {
        cols,
        rows,
        is_post,
        is_delta,
        yaw_keys,
        pitch_keys,
        bone_weights,
        cells,
    })
}

fn decode_aim_pose(
    mdl: &[u8],
    anim_bones: &[MdlBone],
    mesh_bones: &[MdlBone],
    mesh_to_anim: &[Option<usize>],
    anim_id: usize,
    seq_is_delta: bool,
) -> AimPose {
    let nb = mesh_bones.len();
    let identity_pose = || AimPose {
        pos: vec![[0.0f32; 3]; nb],
        quat: vec![[0.0f32, 0.0, 0.0, 1.0]; nb],
    };

    let num_anim = i32_le(mdl, 180).max(0) as usize;
    let anim_idx = i32_le(mdl, 184).max(0) as usize;
    if anim_id >= num_anim {
        return identity_pose();
    }
    let ao = anim_idx + anim_id * MSTUDIO_ANIMDESC_SIZE;
    if ao + MSTUDIO_ANIMDESC_SIZE > mdl.len() {
        return identity_pose();
    }
    let anim_flags = i32_le(mdl, ao + 12);
    let is_delta = seq_is_delta || (anim_flags & STUDIO_DELTA) != 0;
    if (anim_flags & STUDIO_ALLZEROS) != 0 {
        return identity_pose();
    }
    let anim_block = i32_le(mdl, ao + 52);
    let anim_data_rel = i32_le(mdl, ao + 56);
    let sec_idx_rel = i32_le(mdl, ao + 80);
    let sec_frames = i32_le(mdl, ao + 84).max(0) as usize;
    if anim_block != 0 {
        return identity_pose();
    }

    let start_off = if sec_idx_rel != 0 && sec_frames > 0 {
        let Some(sec_base) = checked_rel(ao, sec_idx_rel, mdl.len(), 8) else {
            return identity_pose();
        };
        let s_blk = i32_le(mdl, sec_base);
        let s_idx = i32_le(mdl, sec_base + 4);
        if s_blk != 0 || s_idx == 0 {
            return identity_pose();
        }
        let Some(off) = checked_rel(ao, s_idx, mdl.len(), 4) else {
            return identity_pose();
        };
        off
    } else if anim_data_rel != 0 {
        let Some(off) = checked_rel(ao, anim_data_rel, mdl.len(), 4) else {
            return identity_pose();
        };
        off
    } else {
        return identity_pose();
    };

    let track_offs = walk_anim_tracks(mdl, start_off, anim_bones.len());
    let mut out_pos = vec![[0.0f32; 3]; nb];
    let mut out_quat = vec![[0.0f32, 0.0, 0.0, 1.0]; nb];
    for (mi, mb) in mesh_bones.iter().enumerate() {
        if let Some(ai) = mesh_to_anim[mi] {
            let ab = &anim_bones[ai];
            if let Some(track_p) = track_offs[ai] {
                let (p, q) = eval_bone_track(mdl, track_p, ab, 0);
                out_pos[mi] = p;
                out_quat[mi] = q;
            } else if !is_delta {
                out_pos[mi] = ab.pos;
                out_quat[mi] = ab.quat;
            }
        } else if !is_delta {
            out_pos[mi] = mb.pos;
            out_quat[mi] = mb.quat;
        }
    }

    AimPose {
        pos: out_pos,
        quat: out_quat,
    }
}

fn walk_anim_tracks(mdl: &[u8], start_off: usize, num_anim_bones: usize) -> Vec<Option<usize>> {
    let mut track_offs: Vec<Option<usize>> = vec![None; num_anim_bones];
    let mut p = start_off;
    let mut guard = 0usize;
    while p + 4 <= mdl.len() && guard < 512 {
        let bone = mdl[p] as usize;
        let next = i16_le(mdl, p + 2);
        if bone < num_anim_bones {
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
    let is_delta = (anim_flags & STUDIO_DELTA) != 0;
    let all_zeros = (anim_flags & STUDIO_ALLZEROS) != 0;
    let num_frames = (i32_le(mdl, ao + 16).max(1) as usize).min(240);
    let anim_block = i32_le(mdl, ao + 52);
    let anim_data_rel = i32_le(mdl, ao + 56);
    let sec_idx_rel = i32_le(mdl, ao + 80);
    let sec_frames = i32_le(mdl, ao + 84).max(0) as usize;
    if anim_block != 0 {
        return None;
    }

    let nb = mesh_bones.len();
    if all_zeros {
        let mut out_pos = vec![[0.0f32; 3]; num_frames * nb];
        let mut out_quat = vec![[0.0f32, 0.0, 0.0, 1.0]; num_frames * nb];
        if !is_delta {
            for frame in 0..num_frames {
                let fbase = frame * nb;
                for (mi, mb) in mesh_bones.iter().enumerate() {
                    if let Some(ai) = mesh_to_anim[mi] {
                        out_pos[fbase + mi] = anim_bones[ai].pos;
                        out_quat[fbase + mi] = anim_bones[ai].quat;
                    } else {
                        out_pos[fbase + mi] = mb.pos;
                        out_quat[fbase + mi] = mb.quat;
                    }
                }
            }
        }
        return Some(AnimClip {
            fps,
            num_frames,
            num_bones: nb,
            looping,
            pos: out_pos,
            quat: out_quat,
        });
    }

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
                section_tables.push(walk_anim_tracks(mdl, off, anim_bones.len()));
            } else {
                section_tables.push(vec![None; anim_bones.len()]);
            }
        }
    } else {
        if anim_data_rel == 0 {
            return None;
        }
        let start_off = checked_rel(ao, anim_data_rel, mdl.len(), 4)?;
        section_tables.push(walk_anim_tracks(mdl, start_off, anim_bones.len()));
    }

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
                } else if !is_delta {
                    out_pos[fbase + mi] = ab.pos;
                    out_quat[fbase + mi] = ab.quat;
                }
            } else if !is_delta {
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

#[inline]
fn lerp3(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    ]
}

#[inline]
fn blend_pose_in_place(
    dst_pos: &mut [[f32; 3]],
    dst_quat: &mut [[f32; 4]],
    src_pos: &[[f32; 3]],
    src_quat: &[[f32; 4]],
    t: f32,
) {
    let nb = dst_pos
        .len()
        .min(dst_quat.len())
        .min(src_pos.len())
        .min(src_quat.len());
    for i in 0..nb {
        dst_pos[i] = lerp3(dst_pos[i], src_pos[i], t);
        dst_quat[i] = nlerp_quat(dst_quat[i], src_quat[i], t);
    }
}

/// Exact Valve `Studio_LocalPoseParameter` pose-key lookup (`bone_setup.cpp:1744-1765`).
/// Handles both ascending (`[-1, 0, 1]`) and descending (`[90, 45, 0, -45]`) key tables.
#[inline]
fn eval_pose_key(keys: &[f32], value: f32) -> (usize, f32) {
    if keys.len() < 2 {
        return (0, 0.0);
    }
    let mut idx = 0usize;
    let mut s;
    loop {
        let denom = keys[idx + 1] - keys[idx];
        s = if denom.abs() > 1e-6 {
            (value - keys[idx]) / denom
        } else {
            0.0
        };
        if idx + 2 < keys.len() && s > 1.0 {
            idx += 1;
            continue;
        }
        break;
    }
    (idx, s.clamp(0.0, 1.0))
}

#[inline]
fn normalize_quat(q: [f32; 4]) -> [f32; 4] {
    let len = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    if len > 1e-6 {
        [q[0] / len, q[1] / len, q[2] / len, q[3] / len]
    } else {
        [0.0, 0.0, 0.0, 1.0]
    }
}

/// Exact Valve `QuaternionScale` (`mathlib_base.cpp:1757-1803`).
#[inline]
fn quat_scale(p: [f32; 4], t: f32) -> [f32; 4] {
    if (t - 1.0).abs() < 1e-4 {
        return p;
    }
    if t.abs() < 1e-5 {
        return [0.0, 0.0, 0.0, if p[3] < 0.0 { -1.0 } else { 1.0 }];
    }
    let sinom = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt().min(1.0);
    let sinsom = (sinom.asin() * t).sin();
    let s = sinsom / (sinom + f32::EPSILON);
    let r = (1.0 - sinsom * sinsom).max(0.0).sqrt();
    [
        p[0] * s,
        p[1] * s,
        p[2] * s,
        if p[3] < 0.0 { -r } else { r },
    ]
}

/// Exact Valve `QuaternionMult` (`mathlib_base.cpp:1833-1855`).
#[inline]
fn quat_mult(p: [f32; 4], mut q: [f32; 4]) -> [f32; 4] {
    let dot = p[0] * q[0] + p[1] * q[1] + p[2] * q[2] + p[3] * q[3];
    if dot < 0.0 {
        q = [-q[0], -q[1], -q[2], -q[3]];
    }
    [
        p[0] * q[3] + p[1] * q[2] - p[2] * q[1] + p[3] * q[0],
        -p[0] * q[2] + p[1] * q[3] + p[2] * q[0] + p[3] * q[1],
        p[0] * q[1] - p[1] * q[0] + p[2] * q[3] + p[3] * q[2],
        -p[0] * q[0] - p[1] * q[1] - p[2] * q[2] + p[3] * q[3],
    ]
}

/// Exact Valve `QuaternionMA`: `normalize(p * scale(q, s))` (`bone_setup.cpp:1192`, `STUDIO_POST`).
#[inline]
fn quat_ma(p: [f32; 4], s: f32, q: [f32; 4]) -> [f32; 4] {
    let qs = quat_scale(q, s);
    normalize_quat(quat_mult(p, qs))
}

/// Exact Valve `QuaternionSM`: `normalize(scale(p, s) * q)` (`bone_setup.cpp:1165`).
#[inline]
fn quat_sm(s: f32, p: [f32; 4], q: [f32; 4]) -> [f32; 4] {
    let ps = quat_scale(p, s);
    normalize_quat(quat_mult(ps, q))
}

#[inline]
pub fn angle_normalize(a: f32) -> f32 {
    let mut r = a % 360.0;
    if r > 180.0 {
        r -= 360.0;
    } else if r < -180.0 {
        r += 360.0;
    }
    r
}

#[inline]
fn move_toward(cur: f32, target: f32, max_delta: f32) -> f32 {
    let d = target - cur;
    if d.abs() <= max_delta {
        target
    } else {
        cur + d.signum() * max_delta
    }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn eval_pose_key_handles_tf2_descending_aim_tables() {
        let pitch_keys = [90.0, 45.0, 0.0, -45.0];
        // Looking straight up (-89 deg -> body_pitch = +89)
        let (r, s) = eval_pose_key(&pitch_keys, 89.0);
        assert_eq!(r, 0);
        assert!((s - (1.0 / 45.0)).abs() < 1e-4);

        // Looking level (0 deg -> body_pitch = 0 -> row 2)
        let (r, s) = eval_pose_key(&pitch_keys, 0.0);
        assert_eq!(r, 1);
        assert!((s - 1.0).abs() < 1e-4);

        // Looking halfway down (+22.5 deg -> body_pitch = -22.5 -> midpoint rows 2..3)
        let (r, s) = eval_pose_key(&pitch_keys, -22.5);
        assert_eq!(r, 2);
        assert!((s - 0.5).abs() < 1e-4);

        // Looking steep down (+70 deg -> body_pitch = -70 -> clamped to row 3)
        let (r, s) = eval_pose_key(&pitch_keys, -70.0);
        assert_eq!(r, 2);
        assert!((s - 1.0).abs() < 1e-4);

        let yaw_keys = [45.0, 0.0, -45.0];
        // Aiming left (+45 deg eye-feet -> body_yaw = -45 -> col 2)
        let (c, sx) = eval_pose_key(&yaw_keys, -45.0);
        assert_eq!(c, 1);
        assert!((sx - 1.0).abs() < 1e-4);
        // Aiming right (-45 deg eye-feet -> body_yaw = +45 -> col 0)
        let (c, sx) = eval_pose_key(&yaw_keys, 45.0);
        assert_eq!(c, 0);
        assert!(sx.abs() < 1e-4);
    }

    #[test]
    fn quat_ma_and_sm_compose_and_scale_rotations() {
        let half = std::f32::consts::FRAC_PI_4; // 90 deg around +Y
        let q90 = [0.0, half.sin(), 0.0, half.cos()];
        let ident = [0.0, 0.0, 0.0, 1.0];

        // Scaling a 90 deg rotation by 0.5 yields a 45 deg rotation
        let q45 = quat_ma(ident, 0.5, q90);
        let exp = std::f32::consts::FRAC_PI_8;
        assert!((q45[1].abs() - exp.sin()).abs() < 1e-4);
        assert!((q45[3].abs() - exp.cos()).abs() < 1e-4);

        // Composing two 45 deg rotations around +Y gives 90 deg
        let q90_check = quat_ma(q45, 1.0, q45);
        assert!((q90_check[1].abs() - half.sin()).abs() < 1e-4);
        assert!((q90_check[3].abs() - half.cos()).abs() < 1e-4);
    }

    #[test]
    fn player_anim_state_has_no_phase_jump_on_speed_change_at_large_time() {
        let mut st = PlayerAnimState::default();
        let cps = (1.6, 1.2, 0.5, 1.0);
        // Start at 600 seconds into a match (tick 40000)
        let mut tick = 40_000.0f64;
        st.update(
            tick,
            0.015,
            [0.0, 0.0, 0.0],
            [240.0, 0.0, 0.0],
            0.0,
            3,
            WeaponStance::Primary,
            false,
            false,
            cps,
        );
        // Step at 360 Hz while speed fluctuates between 235 and 245 HU/s
        for step in 1..=360 {
            let prev_cycle = st.cycle;
            tick += 1.0 / 5.4; // ~1/360s at 66.67 tick/s
            let spd = if step % 2 == 0 { 245.0 } else { 235.0 };
            st.update(
                tick,
                0.015,
                [step as f32 * 0.66, 0.0, 0.0],
                [spd, 0.0, 0.0],
                0.0,
                3,
                WeaponStance::Primary,
                false,
                false,
                cps,
            );
            let mut d = st.cycle - prev_cycle;
            if d < -0.5 {
                d += 1.0;
            }
            assert!(
                d > 0.0 && d < 0.02,
                "step {step}: unexpected cycle jump {d} (prev={prev_cycle}, cur={})",
                st.cycle
            );
        }
    }

    #[test]
    fn player_anim_state_feet_hold_within_45_deg_when_standing() {
        let mut st = PlayerAnimState::default();
        let cps = (1.6, 1.2, 0.5, 1.0);
        st.update(
            100.0,
            0.015,
            [0.0; 3],
            [0.0; 3],
            0.0,
            3,
            WeaponStance::Primary,
            false,
            false,
            cps,
        );
        // Look 30 deg left while standing still: feet stay at 0, upper body twists +30 deg!
        st.update(
            101.0,
            0.015,
            [0.0; 3],
            [0.0; 3],
            30.0,
            3,
            WeaponStance::Primary,
            false,
            false,
            cps,
        );
        assert!(st.feet_yaw.abs() < 1e-3);
        assert!((st.aim_yaw(30.0) - 30.0).abs() < 1e-3);
    }
}
