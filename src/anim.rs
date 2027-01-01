//! Valve StudioMDL v48 skeletal animation decoder & runtime GPU skinning pose evaluator.
//!
//! Decodes `models/player/<class>_animations.mdl` directly from TF2 VPKs using the exact
//! Valve RLE/compressed track formats (`Quaternion48`, `Quaternion64`, `Vector48`,
//! `mstudioanimvalue_t`) from `source-sdk-2013/src/public/{studio.h,bone_setup.cpp,compressed_vector.h}`.

use crate::entity::PropAnimOverlay;
use crate::fxhash::FxHashMap;
use crate::mdl::{parse_mdl_bones, MdlAttachment, MdlBone, STUDIOHDR_FLAGS_STATIC_PROP};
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
const STUDIO_AUTOPLAY: i32 = 0x0008;
const STUDIO_POST: i32 = 0x0010;
const STUDIO_ALLZEROS: i32 = 0x0020;
const STUDIO_CYCLEPOSE: i32 = 0x0080;
const STUDIO_REALTIME: i32 = 0x0100;
const STUDIO_OVERRIDE: i32 = 0x0800;

const STUDIO_AL_SPLINE: i32 = 0x0040;
const STUDIO_AL_XFADE: i32 = 0x0080;
const STUDIO_AL_NOBLEND: i32 = 0x0200;
const STUDIO_AL_LOCAL: i32 = 0x1000;
const STUDIO_AL_POSE: i32 = 0x4000;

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
    pub pos: crate::cache::PodBuf<[f32; 3]>,
    /// Flat `[frame * num_bones + bone]` local unit quaternion `(x, y, z, w)`.
    pub quat: crate::cache::PodBuf<[f32; 4]>,
}

#[inline(always)]
fn wrap01(x: f32) -> f32 {
    let v = x - x.floor();
    if v >= 1.0 { 0.0 } else { v }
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

    /// Unclamped authored cycles per second for fast gestures (SMG/Pistol 5-frame recoil, 60fps swings).
    #[inline]
    pub fn raw_cps(&self) -> f32 {
        if self.num_frames <= 1 {
            1.0
        } else {
            (self.fps / (self.num_frames - 1) as f32).clamp(0.05, 30.0)
        }
    }

    /// Authored duration in seconds (`max(num_frames - 1, 1) / fps`).
    #[inline]
    pub fn duration_secs(&self) -> f32 {
        if self.num_frames <= 1 {
            0.05
        } else {
            ((self.num_frames - 1) as f32 / self.fps.max(1.0)).max(0.03)
        }
    }

    #[inline(always)]
    fn frame_bases(&self, cycle: f32, wrap: bool) -> (usize, usize, f32) {
        if self.num_frames <= 1 {
            return (0, 0, 0.0);
        }
        let span = (self.num_frames - 1) as f32;
        let c = if wrap {
            wrap01(cycle)
        } else {
            cycle.clamp(0.0, 1.0)
        };
        let f = c * span;
        let f0 = (f.floor() as usize).min(self.num_frames - 2);
        let frac = (f - f0 as f32).clamp(0.0, 1.0);
        let b0 = f0 * self.num_bones;
        (b0, b0 + self.num_bones, frac)
    }

    #[inline(always)]
    fn sample_bone_at(&self, b0: usize, b1: usize, frac: f32, i: usize) -> ([f32; 3], [f32; 4]) {
        if b0 == b1 || frac <= 1e-6 {
            (self.pos[b0 + i], self.quat[b0 + i])
        } else if frac >= 1.0 - 1e-6 {
            (self.pos[b1 + i], self.quat[b1 + i])
        } else {
            let p0 = self.pos[b0 + i];
            let p1 = self.pos[b1 + i];
            (
                [
                    p0[0] + (p1[0] - p0[0]) * frac,
                    p0[1] + (p1[1] - p0[1]) * frac,
                    p0[2] + (p1[2] - p0[2]) * frac,
                ],
                nlerp_quat(self.quat[b0 + i], self.quat[b1 + i], frac),
            )
        }
    }

    /// Sample this clip at normalized `cycle` (wrapping in `[0, 1)` when `wrap` is true, or
    /// clamping to `[0, 1]` for one-shot jump/attack/reload clips so frame `N-1` never wraps to 0).
    #[inline]
    fn sample_inner(
        &self,
        cycle: f32,
        wrap: bool,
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
        let (base0, base1, frac) = self.frame_bases(cycle, wrap);
        if frac <= 1e-6 {
            out_pos[..nb].copy_from_slice(&self.pos[base0..base0 + nb]);
            out_quat[..nb].copy_from_slice(&self.quat[base0..base0 + nb]);
            return;
        }
        if frac >= 1.0 - 1e-6 {
            out_pos[..nb].copy_from_slice(&self.pos[base1..base1 + nb]);
            out_quat[..nb].copy_from_slice(&self.quat[base1..base1 + nb]);
            return;
        }
        let p0s = &self.pos[base0..base0 + nb];
        let p1s = &self.pos[base1..base1 + nb];
        let q0s = &self.quat[base0..base0 + nb];
        let q1s = &self.quat[base1..base1 + nb];
        for i in 0..nb {
            let p0 = p0s[i];
            let p1 = p1s[i];
            out_pos[i] = [
                p0[0] + (p1[0] - p0[0]) * frac,
                p0[1] + (p1[1] - p0[1]) * frac,
                p0[2] + (p1[2] - p0[2]) * frac,
            ];
            out_quat[i] = nlerp_quat(q0s[i], q1s[i], frac);
        }
    }

    /// Sample this clip at wrapping normalized `cycle in [0, 1)` into `out_pos` and `out_quat`.
    pub fn sample_cycle(
        &self,
        cycle: f32,
        out_pos: &mut [[f32; 3]],
        out_quat: &mut [[f32; 4]],
    ) {
        self.sample_inner(cycle, true, out_pos, out_quat);
    }

    /// Sample this one-shot clip at clamped normalized `cycle in [0, 1]` into `out_pos` and `out_quat`.
    pub fn sample_clamped(
        &self,
        cycle: f32,
        out_pos: &mut [[f32; 3]],
        out_quat: &mut [[f32; 4]],
    ) {
        self.sample_inner(cycle, false, out_pos, out_quat);
    }
}

const MAX_STACK_BONES: usize = 128;

/// Safe, zero-memset reusable pose scratch pool per thread (eliminates ~10-30 KiB/call
/// stack zero-fills on `[[0.0f32; 3]; 128]` / `[[0.0, 0.0, 0.0, 1.0]; 128]` scratch buffers!).
struct PoseScratchPool {
    pos: Vec<Vec<[f32; 3]>>,
    quat: Vec<Vec<[f32; 4]>>,
}

impl PoseScratchPool {
    fn new() -> Self {
        Self {
            pos: Vec::with_capacity(8),
            quat: Vec::with_capacity(8),
        }
    }

    #[inline]
    fn acquire(&mut self, nb: usize) -> (Vec<[f32; 3]>, Vec<[f32; 4]>) {
        let mut p = self.pos.pop().unwrap_or_else(|| Vec::with_capacity(nb.max(MAX_STACK_BONES)));
        let mut q = self.quat.pop().unwrap_or_else(|| Vec::with_capacity(nb.max(MAX_STACK_BONES)));
        if p.len() < nb {
            p.resize(nb, [0.0; 3]);
        }
        if q.len() < nb {
            q.resize(nb, [0.0, 0.0, 0.0, 1.0]);
        }
        (p, q)
    }

    #[inline]
    fn release(&mut self, p: Vec<[f32; 3]>, q: Vec<[f32; 4]>) {
        if self.pos.len() < 12 {
            self.pos.push(p);
            self.quat.push(q);
        }
    }
}

thread_local! {
    static POSE_SCRATCH_POOL: std::cell::RefCell<PoseScratchPool> =
        std::cell::RefCell::new(PoseScratchPool::new());
}

#[inline]
fn with_pose_scratch<R>(nb: usize, f: impl FnOnce(&mut [[f32; 3]], &mut [[f32; 4]]) -> R) -> R {
    let (mut p, mut q) = POSE_SCRATCH_POOL.with(|cell| cell.borrow_mut().acquire(nb));
    let res = f(&mut p[..nb], &mut q[..nb]);
    POSE_SCRATCH_POOL.with(|cell| cell.borrow_mut().release(p, q));
    res
}

#[inline(always)]
fn normalize_frame_slice(_clip: &AnimClip, b0: usize, b1: usize, frac: f32) -> (usize, usize, f32) {
    if b0 == b1 || frac <= 1e-6 {
        (b0, b0, 0.0)
    } else if frac >= 1.0 - 1e-6 {
        (b1, b1, 0.0)
    } else {
        (b0, b1, frac)
    }
}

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

    #[inline]
    pub fn raw_cps(&self) -> f32 {
        match self {
            LocomotionClip::Single(c) => c.raw_cps(),
            LocomotionClip::Grid3x3(g) => {
                if g[7].num_frames > 1 {
                    g[7].raw_cps()
                } else if g[1].num_frames > 1 {
                    g[1].raw_cps()
                } else {
                    g[4].raw_cps()
                }
            }
        }
    }

    #[inline]
    pub fn set_looping(&mut self, looping: bool) {
        match self {
            LocomotionClip::Single(c) => c.looping = looping,
            LocomotionClip::Grid3x3(g) => {
                for c in g.iter_mut() {
                    c.looping = looping;
                }
            }
        }
    }

    #[inline]
    fn sample_inner(
        &self,
        cycle: f32,
        wrap: bool,
        move_x: f32,
        move_y: f32,
        out_pos: &mut [[f32; 3]],
        out_quat: &mut [[f32; 4]],
    ) {
        let sample_one = |c: &AnimClip, p: &mut [[f32; 3]], q: &mut [[f32; 4]]| {
            if wrap {
                c.sample_cycle(cycle, p, q);
            } else {
                c.sample_clamped(cycle, p, q);
            }
        };
        match self {
            LocomotionClip::Single(c) => sample_one(c, out_pos, out_quat),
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
                    sample_one(&g[r * 3 + c], out_pos, out_quat);
                    return;
                }

                // Zero-scratch fused 1D (2-corner) and 2D (4-corner) per-bone bilinear sampling
                // with hoisted frame bounds & branch-free slice iteration!
                if x_lo || x_hi {
                    let c = if x_hi { c1 } else { c0 };
                    let ca = &g[r0 * 3 + c];
                    let cb = &g[r1 * 3 + c];
                    let (a0, a1, af) = ca.frame_bases(cycle, wrap);
                    let (a0, a1, af) = normalize_frame_slice(ca, a0, a1, af);
                    let (b0, b1, bf) = cb.frame_bases(cycle, wrap);
                    let (b0, b1, bf) = normalize_frame_slice(cb, b0, b1, bf);
                    let n = nb.min(ca.num_bones).min(cb.num_bones);
                    let ap0 = &ca.pos[a0..a0 + n];
                    let ap1 = &ca.pos[a1..a1 + n];
                    let aq0 = &ca.quat[a0..a0 + n];
                    let aq1 = &ca.quat[a1..a1 + n];
                    let bp0 = &cb.pos[b0..b0 + n];
                    let bp1 = &cb.pos[b1..b1 + n];
                    let bq0 = &cb.quat[b0..b0 + n];
                    let bq1 = &cb.quat[b1..b1 + n];
                    let op = &mut out_pos[..n];
                    let oq = &mut out_quat[..n];
                    if af > 0.0 && bf > 0.0 {
                        for i in 0..n {
                            let pa = lerp3(ap0[i], ap1[i], af);
                            let qa = nlerp_quat(aq0[i], aq1[i], af);
                            let pb = lerp3(bp0[i], bp1[i], bf);
                            let qb = nlerp_quat(bq0[i], bq1[i], bf);
                            op[i] = lerp3(pa, pb, sy);
                            oq[i] = nlerp_quat(qa, qb, sy);
                        }
                    } else {
                        for i in 0..n {
                            let (pa, qa) = if af > 0.0 {
                                (lerp3(ap0[i], ap1[i], af), nlerp_quat(aq0[i], aq1[i], af))
                            } else {
                                (ap0[i], aq0[i])
                            };
                            let (pb, qb) = if bf > 0.0 {
                                (lerp3(bp0[i], bp1[i], bf), nlerp_quat(bq0[i], bq1[i], bf))
                            } else {
                                (bp0[i], bq0[i])
                            };
                            op[i] = lerp3(pa, pb, sy);
                            oq[i] = nlerp_quat(qa, qb, sy);
                        }
                    }
                    return;
                }
                if y_lo || y_hi {
                    let r = if y_hi { r1 } else { r0 };
                    let ca = &g[r * 3 + c0];
                    let cb = &g[r * 3 + c1];
                    let (a0, a1, af) = ca.frame_bases(cycle, wrap);
                    let (a0, a1, af) = normalize_frame_slice(ca, a0, a1, af);
                    let (b0, b1, bf) = cb.frame_bases(cycle, wrap);
                    let (b0, b1, bf) = normalize_frame_slice(cb, b0, b1, bf);
                    let n = nb.min(ca.num_bones).min(cb.num_bones);
                    let ap0 = &ca.pos[a0..a0 + n];
                    let ap1 = &ca.pos[a1..a1 + n];
                    let aq0 = &ca.quat[a0..a0 + n];
                    let aq1 = &ca.quat[a1..a1 + n];
                    let bp0 = &cb.pos[b0..b0 + n];
                    let bp1 = &cb.pos[b1..b1 + n];
                    let bq0 = &cb.quat[b0..b0 + n];
                    let bq1 = &cb.quat[b1..b1 + n];
                    let op = &mut out_pos[..n];
                    let oq = &mut out_quat[..n];
                    if af > 0.0 && bf > 0.0 {
                        for i in 0..n {
                            let pa = lerp3(ap0[i], ap1[i], af);
                            let qa = nlerp_quat(aq0[i], aq1[i], af);
                            let pb = lerp3(bp0[i], bp1[i], bf);
                            let qb = nlerp_quat(bq0[i], bq1[i], bf);
                            op[i] = lerp3(pa, pb, sx);
                            oq[i] = nlerp_quat(qa, qb, sx);
                        }
                    } else {
                        for i in 0..n {
                            let (pa, qa) = if af > 0.0 {
                                (lerp3(ap0[i], ap1[i], af), nlerp_quat(aq0[i], aq1[i], af))
                            } else {
                                (ap0[i], aq0[i])
                            };
                            let (pb, qb) = if bf > 0.0 {
                                (lerp3(bp0[i], bp1[i], bf), nlerp_quat(bq0[i], bq1[i], bf))
                            } else {
                                (bp0[i], bq0[i])
                            };
                            op[i] = lerp3(pa, pb, sx);
                            oq[i] = nlerp_quat(qa, qb, sx);
                        }
                    }
                    return;
                }

                // General 4-corner bilinear blend fused in registers with hoisted frame slices!
                let c00 = &g[r0 * 3 + c0];
                let c10 = &g[r0 * 3 + c1];
                let c01 = &g[r1 * 3 + c0];
                let c11 = &g[r1 * 3 + c1];
                let (b00_0, b00_1, f00) = c00.frame_bases(cycle, wrap);
                let (b00_0, b00_1, f00) = normalize_frame_slice(c00, b00_0, b00_1, f00);
                let (b10_0, b10_1, f10) = c10.frame_bases(cycle, wrap);
                let (b10_0, b10_1, f10) = normalize_frame_slice(c10, b10_0, b10_1, f10);
                let (b01_0, b01_1, f01) = c01.frame_bases(cycle, wrap);
                let (b01_0, b01_1, f01) = normalize_frame_slice(c01, b01_0, b01_1, f01);
                let (b11_0, b11_1, f11) = c11.frame_bases(cycle, wrap);
                let (b11_0, b11_1, f11) = normalize_frame_slice(c11, b11_0, b11_1, f11);
                let n = nb
                    .min(c00.num_bones)
                    .min(c10.num_bones)
                    .min(c01.num_bones)
                    .min(c11.num_bones);
                let p00_0 = &c00.pos[b00_0..b00_0 + n];
                let p00_1 = &c00.pos[b00_1..b00_1 + n];
                let q00_0 = &c00.quat[b00_0..b00_0 + n];
                let q00_1 = &c00.quat[b00_1..b00_1 + n];
                let p10_0 = &c10.pos[b10_0..b10_0 + n];
                let p10_1 = &c10.pos[b10_1..b10_1 + n];
                let q10_0 = &c10.quat[b10_0..b10_0 + n];
                let q10_1 = &c10.quat[b10_1..b10_1 + n];
                let p01_0 = &c01.pos[b01_0..b01_0 + n];
                let p01_1 = &c01.pos[b01_1..b01_1 + n];
                let q01_0 = &c01.quat[b01_0..b01_0 + n];
                let q01_1 = &c01.quat[b01_1..b01_1 + n];
                let p11_0 = &c11.pos[b11_0..b11_0 + n];
                let p11_1 = &c11.pos[b11_1..b11_1 + n];
                let q11_0 = &c11.quat[b11_0..b11_0 + n];
                let q11_1 = &c11.quat[b11_1..b11_1 + n];
                let op = &mut out_pos[..n];
                let oq = &mut out_quat[..n];
                if f00 > 0.0 && f10 > 0.0 && f01 > 0.0 && f11 > 0.0 {
                    for i in 0..n {
                        let p00 = lerp3(p00_0[i], p00_1[i], f00);
                        let q00 = nlerp_quat(q00_0[i], q00_1[i], f00);
                        let p10 = lerp3(p10_0[i], p10_1[i], f10);
                        let q10 = nlerp_quat(q10_0[i], q10_1[i], f10);
                        let pr0 = lerp3(p00, p10, sx);
                        let qr0 = nlerp_quat(q00, q10, sx);
                        let p01 = lerp3(p01_0[i], p01_1[i], f01);
                        let q01 = nlerp_quat(q01_0[i], q01_1[i], f01);
                        let p11 = lerp3(p11_0[i], p11_1[i], f11);
                        let q11 = nlerp_quat(q11_0[i], q11_1[i], f11);
                        let pr1 = lerp3(p01, p11, sx);
                        let qr1 = nlerp_quat(q01, q11, sx);
                        op[i] = lerp3(pr0, pr1, sy);
                        oq[i] = nlerp_quat(qr0, qr1, sy);
                    }
                } else {
                    for i in 0..n {
                        let (p00, q00) = if f00 > 0.0 {
                            (lerp3(p00_0[i], p00_1[i], f00), nlerp_quat(q00_0[i], q00_1[i], f00))
                        } else {
                            (p00_0[i], q00_0[i])
                        };
                        let (p10, q10) = if f10 > 0.0 {
                            (lerp3(p10_0[i], p10_1[i], f10), nlerp_quat(q10_0[i], q10_1[i], f10))
                        } else {
                            (p10_0[i], q10_0[i])
                        };
                        let pr0 = lerp3(p00, p10, sx);
                        let qr0 = nlerp_quat(q00, q10, sx);
                        let (p01, q01) = if f01 > 0.0 {
                            (lerp3(p01_0[i], p01_1[i], f01), nlerp_quat(q01_0[i], q01_1[i], f01))
                        } else {
                            (p01_0[i], q01_0[i])
                        };
                        let (p11, q11) = if f11 > 0.0 {
                            (lerp3(p11_0[i], p11_1[i], f11), nlerp_quat(q11_0[i], q11_1[i], f11))
                        } else {
                            (p11_0[i], q11_0[i])
                        };
                        let pr1 = lerp3(p01, p11, sx);
                        let qr1 = nlerp_quat(q01, q11, sx);
                        op[i] = lerp3(pr0, pr1, sy);
                        oq[i] = nlerp_quat(qr0, qr1, sy);
                    }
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
        self.sample_inner(cycle, true, move_x, move_y, out_pos, out_quat);
    }

    pub fn sample_clamped(
        &self,
        cycle: f32,
        move_x: f32,
        move_y: f32,
        out_pos: &mut [[f32; 3]],
        out_quat: &mut [[f32; 4]],
    ) {
        self.sample_inner(cycle, false, move_x, move_y, out_pos, out_quat);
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
    pub has_pos_delta: bool,
    pub yaw_keys: Vec<f32>,
    pub pitch_keys: Vec<f32>,
    pub bone_weights: Vec<f32>,
    /// Compact list of `(bone_idx, weight)` for non-identity bones with `weight > 1e-5`.
    pub active_bones: Vec<(u16, f32)>,
    /// Row-major `[row * cols + col]` cells (retained for fallback/tests).
    pub cells: Vec<AimPose>,
    /// Contiguous active-bone SoA layout `[cell * active_bones.len() + k]` for linear L1 streaming.
    pub packed_pos: crate::cache::PodBuf<[f32; 3]>,
    pub packed_quat: crate::cache::PodBuf<[f32; 4]>,
}

impl AimMatrix {
    /// Apply this aim matrix additively with `weight in [0, 1]` onto local bone `(pos, quat)`
    /// matching Valve's `CalcPoseSingle` + `SlerpBones` (`bone_setup.cpp:1435-1475`).
    pub fn apply_additive_weighted(
        &self,
        weight: f32,
        aim_yaw_deg: f32,
        aim_pitch_deg: f32,
        pos: &mut [[f32; 3]],
        quat: &mut [[f32; 4]],
    ) {
        let layer_w = weight.clamp(0.0, 1.0);
        if layer_w <= 1e-4 || self.cells.is_empty() || self.cols == 0 || self.rows == 0 {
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

        let idx00 = r0 * self.cols + c0;
        let idx10 = r0 * self.cols + c1;
        let idx01 = r1 * self.cols + c0;
        let idx11 = r1 * self.cols + c1;

        let nb = pos.len().min(quat.len()).min(self.bone_weights.len());
        let x_lo = sx <= 1e-5;
        let x_hi = sx >= 1.0 - 1e-5;
        let y_lo = sy <= 1e-5;
        let y_hi = sy >= 1.0 - 1e-5;

        // Fast contiguous SoA path for pre-packed aim matrices (all real TF2 classes!)
        let na = self.active_bones.len();
        if na > 0 && self.packed_quat.len() == self.cells.len() * na {
            let b00 = idx00 * na;
            let b10 = idx10 * na;
            let b01 = idx01 * na;
            let b11 = idx11 * na;
            let pq = &self.packed_quat;
            let pp = &self.packed_pos;
            let is_delta = self.is_delta;
            let is_post = self.is_post;
            let has_pos = self.has_pos_delta;

            #[inline(always)]
            fn commit_bone(
                is_delta: bool,
                is_post: bool,
                has_pos: bool,
                w: f32,
                dp: [f32; 3],
                dq: [f32; 4],
                dst_p: &mut [f32; 3],
                dst_q: &mut [f32; 4],
            ) {
                if is_delta {
                    if has_pos {
                        dst_p[0] += dp[0] * w;
                        dst_p[1] += dp[1] * w;
                        dst_p[2] += dp[2] * w;
                    }
                    *dst_q = if is_post {
                        quat_ma(*dst_q, w, dq)
                    } else {
                        quat_sm(w, dq, *dst_q)
                    };
                } else {
                    *dst_p = lerp3(*dst_p, dp, w);
                    *dst_q = nlerp_quat(*dst_q, dq, w);
                }
            }

            if (x_lo || x_hi) && (y_lo || y_hi) {
                let b = match (x_hi, y_hi) {
                    (false, false) => b00,
                    (true, false) => b10,
                    (false, true) => b01,
                    (true, true) => b11,
                };
                for (k, &(bi, bw)) in self.active_bones.iter().enumerate() {
                    let i = bi as usize;
                    if i < nb {
                        let w = bw * layer_w;
                        if w > 1e-5 {
                            let dp = if has_pos || !is_delta { pp[b + k] } else { [0.0; 3] };
                            commit_bone(is_delta, is_post, has_pos, w, dp, pq[b + k], &mut pos[i], &mut quat[i]);
                        }
                    }
                }
            } else if x_lo || x_hi {
                let (ba, bb) = if x_hi { (b10, b11) } else { (b00, b01) };
                for (k, &(bi, bw)) in self.active_bones.iter().enumerate() {
                    let i = bi as usize;
                    if i < nb {
                        let w = bw * layer_w;
                        if w > 1e-5 {
                            let dp = if has_pos || !is_delta {
                                lerp3(pp[ba + k], pp[bb + k], sy)
                            } else {
                                [0.0; 3]
                            };
                            let dq = if is_delta {
                                nlerp_quat_aligned(pq[ba + k], pq[bb + k], sy)
                            } else {
                                nlerp_quat(pq[ba + k], pq[bb + k], sy)
                            };
                            commit_bone(is_delta, is_post, has_pos, w, dp, dq, &mut pos[i], &mut quat[i]);
                        }
                    }
                }
            } else if y_lo || y_hi {
                let (ba, bb) = if y_hi { (b01, b11) } else { (b00, b10) };
                for (k, &(bi, bw)) in self.active_bones.iter().enumerate() {
                    let i = bi as usize;
                    if i < nb {
                        let w = bw * layer_w;
                        if w > 1e-5 {
                            let dp = if has_pos || !is_delta {
                                lerp3(pp[ba + k], pp[bb + k], sx)
                            } else {
                                [0.0; 3]
                            };
                            let dq = if is_delta {
                                nlerp_quat_aligned(pq[ba + k], pq[bb + k], sx)
                            } else {
                                nlerp_quat(pq[ba + k], pq[bb + k], sx)
                            };
                            commit_bone(is_delta, is_post, has_pos, w, dp, dq, &mut pos[i], &mut quat[i]);
                        }
                    }
                }
            } else {
                for (k, &(bi, bw)) in self.active_bones.iter().enumerate() {
                    let i = bi as usize;
                    if i < nb {
                        let w = bw * layer_w;
                        if w > 1e-5 {
                            let dp = if has_pos || !is_delta {
                                let dp0 = lerp3(pp[b00 + k], pp[b10 + k], sx);
                                let dp1 = lerp3(pp[b01 + k], pp[b11 + k], sx);
                                lerp3(dp0, dp1, sy)
                            } else {
                                [0.0; 3]
                            };
                            let dq = if is_delta {
                                let dq0 = nlerp_quat_aligned(pq[b00 + k], pq[b10 + k], sx);
                                let dq1 = nlerp_quat_aligned(pq[b01 + k], pq[b11 + k], sx);
                                nlerp_quat_aligned(dq0, dq1, sy)
                            } else {
                                let dq0 = nlerp_quat(pq[b00 + k], pq[b10 + k], sx);
                                let dq1 = nlerp_quat(pq[b01 + k], pq[b11 + k], sx);
                                nlerp_quat(dq0, dq1, sy)
                            };
                            commit_bone(is_delta, is_post, has_pos, w, dp, dq, &mut pos[i], &mut quat[i]);
                        }
                    }
                }
            }
            return;
        }

        // Fallback for unpacked unit-test `AimMatrix` instances
        let cell00 = &self.cells[idx00];
        let cell10 = &self.cells[idx10];
        let cell01 = &self.cells[idx01];
        let cell11 = &self.cells[idx11];
        let nb = nb.min(cell00.pos.len());

        let apply_one = |i: usize, bw: f32, pos: &mut [[f32; 3]], quat: &mut [[f32; 4]]| {
            let w = bw * layer_w;
            if w <= 1e-5 {
                return;
            }
            let (dp, dq) = if (x_lo || x_hi) && (y_lo || y_hi) {
                let c = match (x_hi, y_hi) {
                    (false, false) => cell00,
                    (true, false) => cell10,
                    (false, true) => cell01,
                    (true, true) => cell11,
                };
                (c.pos[i], c.quat[i])
            } else if x_lo || x_hi {
                let (ca, cb) = if x_hi { (cell10, cell11) } else { (cell00, cell01) };
                (lerp3(ca.pos[i], cb.pos[i], sy), nlerp_quat(ca.quat[i], cb.quat[i], sy))
            } else if y_lo || y_hi {
                let (ca, cb) = if y_hi { (cell01, cell11) } else { (cell00, cell10) };
                (lerp3(ca.pos[i], cb.pos[i], sx), nlerp_quat(ca.quat[i], cb.quat[i], sx))
            } else {
                let dp0 = lerp3(cell00.pos[i], cell10.pos[i], sx);
                let dp1 = lerp3(cell01.pos[i], cell11.pos[i], sx);
                let dq0 = nlerp_quat(cell00.quat[i], cell10.quat[i], sx);
                let dq1 = nlerp_quat(cell01.quat[i], cell11.quat[i], sx);
                (lerp3(dp0, dp1, sy), nlerp_quat(dq0, dq1, sy))
            };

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
        };

        if !self.active_bones.is_empty() {
            for &(bi, bw) in &self.active_bones {
                let i = bi as usize;
                if i < nb {
                    apply_one(i, bw, pos, quat);
                }
            }
        } else {
            for i in 0..nb {
                let bw = self.bone_weights[i];
                if bw > 1e-5 {
                    apply_one(i, bw, pos, quat);
                }
            }
        }
    }
}

/// One compiled `*_aimmatrix_*` autolayer (supports pose-gated forward/reverse aim matrices
/// such as Scout `PRIMARY_aimmatrix_run` + `PRIMARY_aimmatrix_runS` driven by `move_x`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CompiledAimLayer {
    pub aim_idx: usize,
    pub flags: i32,
    pub pose_param: AutoLayerPoseParam,
    pub start: f32,
    pub peak: f32,
    pub tail: f32,
    pub end: f32,
}

/// Which pose parameter drives a `STUDIO_AL_POSE` autolayer (e.g., `move_x` on Scout/Medic melee swings).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AutoLayerPoseParam {
    None,
    MoveX,
    MoveY,
    BodyYaw,
    BodyPitch,
}

/// One compiled `mstudioautolayer_t` entry attached to a sequence (`bone_setup.cpp:AddSequenceLayers`).
#[derive(Debug, Clone)]
pub struct CompiledAutoLayer {
    pub target: OverlaySeq,
    pub flags: i32,
    pub pose_param: AutoLayerPoseParam,
    pub start: f32,
    pub peak: f32,
    pub tail: f32,
    pub end: f32,
}

/// Pre-decoded Valve StudioMDL gesture or autolayer sequence (`AccumulatePose` + `SlerpBones`).
/// Handles direct delta clips (`AttackStand_*`, `jumpland_*`, `jump_double_*`), pure autolayer
/// containers (`STUDIO_ALLZEROS` `Melee_Swing` -> `bodylayer_*` + `armslayer_*`,
/// `attackStand_PRIMARY_spoolup` -> `layer_attackStand_PRIMARY_spoolup`), `STUDIO_AL_POSE`
/// movement-gated layers, `STUDIO_REALTIME` ambient noise layers, and nested `*_aimmatrix_*`
/// autolayers (e.g., Heavy spoolup/spooldown blending `PRIMARY_aimmatrix_idle` <-> `_deployed`).
#[derive(Debug, Clone)]
pub struct OverlaySeq {
    pub clip: Option<LocomotionClip>,
    pub cps: f32,
    pub duration_secs: f32,
    pub is_delta: bool,
    pub is_post: bool,
    pub is_looping: bool,
    pub is_realtime: bool,
    /// Per-mesh-bone weights from `mstudioseqdesc_t::weightlistindex` (empty => all 1.0).
    pub bone_weights: Vec<f32>,
    pub autolayers: Vec<CompiledAutoLayer>,
    /// Nested `*_aimmatrix_*` autolayers attached to this overlay (e.g., Heavy spoolup/spooldown).
    pub aim_autolayers: Vec<CompiledAimLayer>,
}

impl OverlaySeq {
    /// Blend this sequence (and its autolayers) onto local bone `(pos, quat)` matching Valve's
    /// `CBoneSetup::AccumulatePose` + `SlerpBones` + `AddSequenceLayers`.
    #[allow(clippy::too_many_arguments)]
    pub fn apply(
        &self,
        cycle: f32,
        weight: f32,
        time_secs: f32,
        move_x: f32,
        move_y: f32,
        aim_yaw_deg: f32,
        aim_pitch_deg: f32,
        aim_matrices: &[AimMatrix],
        pos: &mut [[f32; 3]],
        quat: &mut [[f32; 4]],
    ) {
        let w_clamped = weight.clamp(0.0, 1.0);
        if w_clamped <= 1e-4 {
            return;
        }
        let eval_cycle = if self.is_realtime {
            wrap01(time_secs * self.cps)
        } else if self.is_looping {
            wrap01(cycle)
        } else {
            cycle.clamp(0.0, 1.0)
        };

        let nb = pos.len().min(quat.len());
        if let Some(clip) = &self.clip {
            let has_wl = self.bone_weights.len() >= nb;
            // Fast sparse path: single-clip overlay with no nested aim autolayers samples ONLY
            // bones with non-zero weight (skips ~65-75% of lower-body bones on upper-body gestures!).
            if has_wl && (self.is_delta || self.aim_autolayers.is_empty()) {
                if let LocomotionClip::Single(c) = clip {
                    let c_nb = c.num_bones.min(nb);
                    if c.num_frames <= 1 {
                        for i in 0..c_nb {
                            let s2 = w_clamped * self.bone_weights[i];
                            if s2 <= 1e-5 {
                                continue;
                            }
                            let tp = c.pos[i];
                            let tq = c.quat[i];
                            if self.is_delta {
                                pos[i][0] += tp[0] * s2;
                                pos[i][1] += tp[1] * s2;
                                pos[i][2] += tp[2] * s2;
                                quat[i] = if self.is_post {
                                    quat_ma(quat[i], s2, tq)
                                } else {
                                    quat_sm(s2, tq, quat[i])
                                };
                            } else {
                                pos[i] = lerp3(pos[i], tp, s2);
                                quat[i] = nlerp_quat(quat[i], tq, s2);
                            }
                        }
                    } else {
                        let span = (c.num_frames - 1) as f32;
                        let cyc = if self.is_looping || self.is_realtime {
                            wrap01(eval_cycle)
                        } else {
                            eval_cycle.clamp(0.0, 1.0)
                        };
                        let f = cyc * span;
                        let f0 = (f.floor() as usize).min(c.num_frames - 2);
                        let f1 = f0 + 1;
                        let frac = (f - f0 as f32).clamp(0.0, 1.0);
                        let base0 = f0 * c.num_bones;
                        let base1 = f1 * c.num_bones;
                        for i in 0..c_nb {
                            let s2 = w_clamped * self.bone_weights[i];
                            if s2 <= 1e-5 {
                                continue;
                            }
                            let p0 = c.pos[base0 + i];
                            let p1 = c.pos[base1 + i];
                            let tp = [
                                p0[0] + (p1[0] - p0[0]) * frac,
                                p0[1] + (p1[1] - p0[1]) * frac,
                                p0[2] + (p1[2] - p0[2]) * frac,
                            ];
                            let tq = nlerp_quat(c.quat[base0 + i], c.quat[base1 + i], frac);
                            if self.is_delta {
                                pos[i][0] += tp[0] * s2;
                                pos[i][1] += tp[1] * s2;
                                pos[i][2] += tp[2] * s2;
                                quat[i] = if self.is_post {
                                    quat_ma(quat[i], s2, tq)
                                } else {
                                    quat_sm(s2, tq, quat[i])
                                };
                            } else {
                                pos[i] = lerp3(pos[i], tp, s2);
                                quat[i] = nlerp_quat(quat[i], tq, s2);
                            }
                        }
                    }
                    // Fall through to autolayers below without allocating/zeroing `tmp_p_s`!
                    apply_autolayers(
                        &self.autolayers,
                        eval_cycle,
                        w_clamped,
                        time_secs,
                        move_x,
                        move_y,
                        aim_yaw_deg,
                        aim_pitch_deg,
                        aim_matrices,
                        pos,
                        quat,
                    );
                    if self.is_delta && !self.aim_autolayers.is_empty() {
                        apply_aim_autolayers(
                            &self.aim_autolayers,
                            aim_matrices,
                            eval_cycle,
                            w_clamped,
                            move_x,
                            move_y,
                            aim_yaw_deg,
                            aim_pitch_deg,
                            pos,
                            quat,
                        );
                    }
                    return;
                }
            }

            with_pose_scratch(nb, |tmp_p, tmp_q| {
                if self.is_looping || self.is_realtime {
                    clip.sample(eval_cycle, move_x, move_y, tmp_p, tmp_q);
                } else {
                    clip.sample_clamped(eval_cycle, move_x, move_y, tmp_p, tmp_q);
                }

                // For non-delta override layers with embedded aimmatrix autolayers (e.g., Heavy
                // `layer_attackStand_PRIMARY_spoolup` / `_spooldown`), apply the aim layers onto
                // the layer's own pose BEFORE weighted bone blending so bones with partial weight
                // (`bip_pelvis=0.5..bip_spine_3=0.9`) blend smoothly between aimed base and aimed
                // overlay with exact 1.0x aim instead of double-aiming.
                if !self.is_delta && !self.aim_autolayers.is_empty() {
                    apply_aim_autolayers(
                        &self.aim_autolayers,
                        aim_matrices,
                        eval_cycle,
                        1.0,
                        move_x,
                        move_y,
                        aim_yaw_deg,
                        aim_pitch_deg,
                        tmp_p,
                        tmp_q,
                    );
                }

                for i in 0..nb {
                    let bw = if has_wl { self.bone_weights[i] } else { 1.0 };
                    let s2 = w_clamped * bw;
                    if s2 <= 1e-5 {
                        continue;
                    }
                    if self.is_delta {
                        pos[i][0] += tmp_p[i][0] * s2;
                        pos[i][1] += tmp_p[i][1] * s2;
                        pos[i][2] += tmp_p[i][2] * s2;
                        quat[i] = if self.is_post {
                            quat_ma(quat[i], s2, tmp_q[i])
                        } else {
                            quat_sm(s2, tmp_q[i], quat[i])
                        };
                    } else {
                        pos[i] = lerp3(pos[i], tmp_p[i], s2);
                        quat[i] = nlerp_quat(quat[i], tmp_q[i], s2);
                    }
                }
            });
        }

        apply_autolayers(
            &self.autolayers,
            eval_cycle,
            w_clamped,
            time_secs,
            move_x,
            move_y,
            aim_yaw_deg,
            aim_pitch_deg,
            aim_matrices,
            pos,
            quat,
        );
        if (self.clip.is_none() || self.is_delta) && !self.aim_autolayers.is_empty() {
            apply_aim_autolayers(
                &self.aim_autolayers,
                aim_matrices,
                eval_cycle,
                w_clamped,
                move_x,
                move_y,
                aim_yaw_deg,
                aim_pitch_deg,
                pos,
                quat,
            );
        }
    }
}

/// Evaluate Valve `CBoneSetup::AddSequenceLayers` trapezoid/spline weight & cycle envelope
/// (`bone_setup.cpp:2125-2211`). Returns `None` when the layer is outside `[start, end)`.
#[allow(clippy::too_many_arguments)]
#[inline]
fn eval_autolayer_envelope(
    flags: i32,
    pose_param: AutoLayerPoseParam,
    start: f32,
    peak: f32,
    tail: f32,
    end: f32,
    cycle: f32,
    weight: f32,
    move_x: f32,
    move_y: f32,
    aim_yaw_deg: f32,
    aim_pitch_deg: f32,
) -> Option<(f32, f32)> {
    if (flags & STUDIO_AL_LOCAL) != 0 {
        return None;
    }
    let mut layer_cycle = cycle;
    let mut layer_weight = weight;

    if start != end {
        let index = if (flags & STUDIO_AL_POSE) == 0 {
            cycle
        } else {
            match pose_param {
                AutoLayerPoseParam::MoveX => move_x,
                AutoLayerPoseParam::MoveY => move_y,
                AutoLayerPoseParam::BodyYaw => -aim_yaw_deg,
                AutoLayerPoseParam::BodyPitch => -aim_pitch_deg,
                AutoLayerPoseParam::None => 0.0,
            }
        };

        if index < start || index >= end {
            return None;
        }
        let mut s = if index < peak && start != peak {
            (index - start) / (peak - start)
        } else if index > tail && end != tail {
            (end - index) / (end - tail)
        } else {
            1.0
        };
        s = s.clamp(0.0, 1.0);
        if (flags & STUDIO_AL_SPLINE) != 0 {
            s = s * s * (3.0 - 2.0 * s);
        }
        if (flags & STUDIO_AL_XFADE) != 0 && index > tail {
            let denom = 1.0 - weight + s * weight;
            layer_weight = if denom > 1e-6 {
                (s * weight) / denom
            } else {
                s
            };
        } else if (flags & STUDIO_AL_NOBLEND) != 0 {
            layer_weight = s;
        } else {
            layer_weight = weight * s;
        }
        if (flags & STUDIO_AL_POSE) == 0 {
            layer_cycle = (cycle - start) / (end - start);
        }
    }

    Some((layer_cycle, layer_weight))
}

/// Exact Valve `CBoneSetup::AddSequenceLayers` (`bone_setup.cpp:2125-2211`) for nested overlays.
#[allow(clippy::too_many_arguments)]
fn apply_autolayers(
    layers: &[CompiledAutoLayer],
    cycle: f32,
    weight: f32,
    time_secs: f32,
    move_x: f32,
    move_y: f32,
    aim_yaw_deg: f32,
    aim_pitch_deg: f32,
    aim_matrices: &[AimMatrix],
    pos: &mut [[f32; 3]],
    quat: &mut [[f32; 4]],
) {
    for al in layers {
        let Some((layer_cycle, layer_weight)) = eval_autolayer_envelope(
            al.flags,
            al.pose_param,
            al.start,
            al.peak,
            al.tail,
            al.end,
            cycle,
            weight,
            move_x,
            move_y,
            aim_yaw_deg,
            aim_pitch_deg,
        ) else {
            continue;
        };

        al.target.apply(
            layer_cycle,
            layer_weight,
            time_secs,
            move_x,
            move_y,
            aim_yaw_deg,
            aim_pitch_deg,
            aim_matrices,
            pos,
            quat,
        );
    }
}

/// Apply cycle- or pose-gated `*_aimmatrix_*` autolayers attached to an `OverlaySeq`
/// (e.g., Heavy `layer_attackStand_PRIMARY_spoolup` crossfading `PRIMARY_aimmatrix_idle` -> `_deployed`).
#[allow(clippy::too_many_arguments)]
fn apply_aim_autolayers(
    layers: &[CompiledAimLayer],
    aim_matrices: &[AimMatrix],
    cycle: f32,
    weight: f32,
    move_x: f32,
    move_y: f32,
    aim_yaw_deg: f32,
    aim_pitch_deg: f32,
    pos: &mut [[f32; 3]],
    quat: &mut [[f32; 4]],
) {
    for al in layers {
        let Some((_, layer_weight)) = eval_autolayer_envelope(
            al.flags,
            al.pose_param,
            al.start,
            al.peak,
            al.tail,
            al.end,
            cycle,
            weight,
            move_x,
            move_y,
            aim_yaw_deg,
            aim_pitch_deg,
        ) else {
            continue;
        };
        if layer_weight > 1e-4 {
            if let Some(am) = aim_matrices.get(al.aim_idx) {
                am.apply_additive_weighted(layer_weight, aim_yaw_deg, aim_pitch_deg, pos, quat);
            }
        }
    }
}

/// Active airborne / jump locomotion mode matching Valve's `CTFPlayerAnimState::HandleJumping`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AirMode {
    #[default]
    Ground,
    /// Standard TF2 jump (`ACT_MP_JUMP_START_*` for first `0.5s`, then `ACT_MP_JUMP_FLOAT_*`).
    Jump,
    /// Scout double-jump crouch (`ACT_MP_DOUBLEJUMP_CROUCH_*`).
    DoubleJumpCrouch,
    /// High-velocity blast/knockback airwalk (`ACT_MP_AIRWALK_*`, `vel.z > 300 && !ducking`).
    Airwalk,
}

/// Active action gesture in Valve `GESTURE_SLOT_ATTACK_AND_RELOAD`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActionGestureKind {
    AttackPrimary,
    AttackSecondary,
    AttackPre,
    AttackPost,
    ReloadStart,
    ReloadLoop,
    ReloadEnd,
}

/// Active jump/landing gesture in Valve `GESTURE_SLOT_JUMP`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JumpGestureKind {
    JumpLand,
    DoubleJump,
}

/// Timeline-resolved gesture inputs for one player at the current playback time `tick_f`.
/// Deterministic across normal playback, slow-mo, pause, reverse playback, and random-access scrubbing.
#[derive(Debug, Clone, Copy, Default)]
pub struct PlayerGestureInput {
    /// Seconds elapsed since the start of the active jump arc (`None` if entered PVS mid-jump).
    pub jump_elapsed: Option<f32>,
    /// Active `GESTURE_SLOT_ATTACK_AND_RELOAD`: `(kind, elapsed_secs, variant_parity)`.
    pub action: Option<(ActionGestureKind, f32, u8)>,
    /// Active `GESTURE_SLOT_JUMP`: `(kind, elapsed_secs)`.
    pub jump_gesture: Option<(JumpGestureKind, f32)>,
    /// Whether this player is a Medic actively channeling a healing beam (loops Medigun fire anim).
    pub is_healing_beam: bool,
}

/// Authored locomotion cycle rates (cycles/sec) & deployed ground speed for one `WeaponStance`.
#[derive(Debug, Clone, Copy)]
pub struct StanceCps {
    pub run: f32,
    pub crouch_walk: f32,
    pub stand: f32,
    pub airwalk: f32,
    pub jump_float: f32,
    pub deployed_stand: f32,
    pub deployed_run: f32,
    pub deployed_crouch_walk: f32,
    /// Authored ground speed (HU/s) of `ACT_MP_DEPLOYED_PRIMARY` (e.g., ~72 HU/s Heavy, 80 Sniper).
    pub deployed_move_speed: f32,
}

/// Per-player stateful animation controller mirroring Valve's `CTFPlayerAnimState`.
/// Integrates animation cycle incrementally (zero speed-modulation phase jumps), manages
/// independent feet/torso yaw (`±45°` upper-body aim with 720°/s foot turn), drives authentic
/// TF2 3-stage jumps vs high-impulse airwalks, deployed Heavy/Sniper stances, minigun barrel
/// spin velocity/angle, and overlays deterministic firing/melee/landing gestures.
#[derive(Debug, Clone, Copy)]
pub struct PlayerAnimState {
    pub initialized: bool,
    pub last_tick_f: f64,
    pub last_origin: [f32; 3],
    pub last_class: u8,
    pub stance: WeaponStance,
    pub prev_stance: WeaponStance,
    pub stance_blend: f32,
    pub stance_change_time: f32,
    pub time_secs: f32,
    pub cycle: f32,
    pub feet_yaw: f32,
    pub goal_feet_yaw: f32,
    pub move_x: f32,
    pub move_y: f32,
    pub air_mode: AirMode,
    pub air_blend: f32,
    pub jump_blend: f32,
    pub jump_elapsed: f32,
    pub crouch_blend: f32,
    /// Smooth crossfade (`0.0 = normal`, `1.0 = deployed/aiming`, e.g., Heavy spun-up or Sniper scoped).
    pub deployed_blend: f32,
    /// Procedural Minigun `"barrel"` angular velocity (rad/s, `0..=20.0`, `tf_weapon_minigun.cpp:34`).
    pub barrel_vel: f32,
    /// Procedural Minigun `"barrel"` local Z rotation angle in `[0, TAU)` radians.
    pub barrel_angle: f32,
    pub action_gesture: Option<(ActionGestureKind, f32, u8)>,
    pub jump_gesture: Option<(JumpGestureKind, f32)>,
    pub is_healing_beam: bool,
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
            stance_change_time: -10.0,
            time_secs: 0.0,
            cycle: 0.0,
            feet_yaw: 0.0,
            goal_feet_yaw: 0.0,
            move_x: 0.0,
            move_y: 0.0,
            air_mode: AirMode::Ground,
            air_blend: 0.0,
            jump_blend: 0.0,
            jump_elapsed: 0.0,
            crouch_blend: 0.0,
            deployed_blend: 0.0,
            barrel_vel: 0.0,
            barrel_angle: 0.0,
            action_gesture: None,
            jump_gesture: None,
            is_healing_beam: false,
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
        air_mode: AirMode,
        is_ducking: bool,
        is_deployed: bool,
        cps: StanceCps,
        gestures: PlayerGestureInput,
    ) {
        let time_secs = (tick_f * tick_interval as f64) as f32;
        self.time_secs = time_secs;
        self.action_gesture = gestures.action;
        self.jump_gesture = gestures.jump_gesture;
        self.is_healing_beam = gestures.is_healing_beam;

        let is_air_state = air_mode != AirMode::Ground;
        let is_jump_mode = matches!(air_mode, AirMode::Jump | AirMode::DoubleJumpCrouch);
        let is_airwalk_mode = air_mode == AirMode::Airwalk;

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
        // Valve `CTFPlayer::TeamFortress_CalculateMaxSpeed` (`tf_player_shared.cpp:10985`):
        // carrying a building slows Engineer to 90% max speed (270 HU/s).
        let ref_speed = if stance == WeaponStance::BuildingDeployed {
            class_max_run_speed(class_id) * 0.90
        } else {
            class_max_run_speed(class_id)
        };
        let deployed_ref = if cps.deployed_move_speed > 1.0 {
            cps.deployed_move_speed
        } else {
            ref_speed
        };
        let move_ref = if is_ducking && !is_air_state {
            ref_speed * 0.34
        } else if is_deployed && !is_air_state && cps.deployed_move_speed > 1.0 {
            deployed_ref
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

        let spin_active = is_deployed && class_id == 6 && stance == WeaponStance::Primary;

        if reset {
            let ey = angle_normalize(eye_yaw);
            let (tmx, tmy) = compute_move(ey);
            self.initialized = true;
            self.last_class = class_id;
            self.stance = stance;
            self.prev_stance = stance;
            self.stance_blend = 1.0;
            self.stance_change_time = time_secs - 10.0;
            self.feet_yaw = ey;
            self.goal_feet_yaw = ey;
            self.move_x = tmx;
            self.move_y = tmy;
            self.air_mode = air_mode;
            self.air_blend = if is_airwalk_mode { 1.0 } else { 0.0 };
            self.jump_blend = if is_jump_mode { 1.0 } else { 0.0 };
            self.jump_elapsed = if is_jump_mode {
                gestures.jump_elapsed.unwrap_or(0.6)
            } else {
                0.0
            };
            self.crouch_blend = if is_ducking { 1.0 } else { 0.0 };
            self.deployed_blend = if is_deployed { 1.0 } else { 0.0 };
            self.barrel_vel = if spin_active { 20.0 } else { 0.0 };
            self.barrel_angle = if spin_active {
                (time_secs * 20.0).rem_euclid(std::f32::consts::TAU)
            } else {
                0.0
            };
            // Deterministic initial phase on seek/first-frame so scrubbed frames show natural stride
            let init_cps = if is_airwalk_mode {
                cps.airwalk
            } else if is_jump_mode {
                cps.jump_float
            } else if speed_xy > 12.0 {
                if is_ducking {
                    if is_deployed {
                        cps.deployed_crouch_walk
                    } else {
                        cps.crouch_walk
                    }
                } else if is_deployed {
                    cps.deployed_run
                } else {
                    cps.run
                }
            } else if is_deployed {
                cps.deployed_stand
            } else {
                cps.stand
            };
            self.cycle = ((tick_f * tick_interval as f64 * init_cps as f64) as f32).rem_euclid(1.0);
            self.last_tick_f = tick_f;
            self.last_origin = origin;
            return;
        }

        if dt_demo.abs() < 1e-6 {
            if let Some(je) = gestures.jump_elapsed {
                self.jump_elapsed = je;
            }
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
            self.stance_change_time = time_secs;
        }
        if self.stance_blend < 1.0 {
            self.stance_blend = (self.stance_blend + adt / 0.14).min(1.0);
        }

        // 2. Valve `CMultiPlayerAnimState::ComputePoseParam_AimYaw` (feet follow & ±45° torso twist)
        let b_moving = speed_xy > 10.0 || is_air_state;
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

        // 3. Responsively track 9-way directional blend params (`move_x`, `move_y`), matching Valve's
        //    undamped `ComputePoseParam_MoveYaw` with just 20ms (~1.3 tick) micro-smoothing for jitter.
        let (target_mx, target_my) = compute_move(self.feet_yaw);
        let move_alpha = 1.0 - (-adt / 0.020).exp();
        self.move_x += (target_mx - self.move_x) * move_alpha;
        self.move_y += (target_my - self.move_y) * move_alpha;
        if target_mx == 0.0 && self.move_x.abs() < 1e-3 {
            self.move_x = 0.0;
        }
        if target_my == 0.0 && self.move_y.abs() < 1e-3 {
            self.move_y = 0.0;
        }

        // 4. Smoothly transition grounded <-> jump <-> airwalk, standing <-> crouched, & deployed <-> normal
        let prev_jump_mode = matches!(self.air_mode, AirMode::Jump | AirMode::DoubleJumpCrouch);
        self.air_mode = air_mode;
        if let Some(je) = gestures.jump_elapsed {
            self.jump_elapsed = je;
        } else if is_jump_mode {
            if !prev_jump_mode {
                self.jump_elapsed = 0.0;
            } else {
                self.jump_elapsed = (self.jump_elapsed + dt_demo).max(0.0);
            }
        } else if self.jump_blend <= 0.001 {
            self.jump_elapsed = 0.0;
        }

        let crouch_step = adt / 0.10;
        let air_step = adt / 0.085;
        let jump_step = if is_jump_mode { adt / 0.05 } else { adt / 0.075 };
        // Matches Valve's 0.20s `fadein` on `stand_deployed_PRIMARY` / `PRIMARY_deployed_movement`
        let deploy_step = adt / 0.20;
        self.air_blend = move_toward(self.air_blend, if is_airwalk_mode { 1.0 } else { 0.0 }, air_step);
        self.jump_blend = move_toward(self.jump_blend, if is_jump_mode { 1.0 } else { 0.0 }, jump_step);
        self.crouch_blend =
            move_toward(self.crouch_blend, if is_ducking { 1.0 } else { 0.0 }, crouch_step);
        self.deployed_blend = move_toward(
            self.deployed_blend,
            if is_deployed { 1.0 } else { 0.0 },
            deploy_step,
        );

        // Procedural Minigun barrel spin (`CTFMinigun::UpdateBarrelMovement`, `MAX_BARREL_SPIN_VELOCITY = 20`)
        let target_bvel = if spin_active { 20.0 } else { 0.0 };
        let barrel_accel = if target_bvel > self.barrel_vel { 26.7 } else { 20.0 };
        self.barrel_vel = move_toward(self.barrel_vel, target_bvel, barrel_accel * adt);
        if self.barrel_vel > 1e-4 {
            self.barrel_angle =
                (self.barrel_angle + dt_demo * self.barrel_vel).rem_euclid(std::f32::consts::TAU);
        }

        // 5. Incrementally integrate normalized cycle (immune to speed-modulation phase jumps!)
        let move_mag = (self.move_x * self.move_x + self.move_y * self.move_y)
            .sqrt()
            .min(1.0);
        let ground_cps = if move_mag > 0.05 {
            let r_norm = cps.run * (speed_xy / ref_speed).clamp(0.45, 1.45);
            let r_dep = cps.deployed_run * (speed_xy / deployed_ref).clamp(0.45, 2.0);
            let r_cps = r_norm + (r_dep - r_norm) * self.deployed_blend;
            let c_norm = cps.crouch_walk * (speed_xy / (ref_speed * 0.34)).clamp(0.45, 1.45);
            let c_dep =
                cps.deployed_crouch_walk * (speed_xy / (ref_speed * 0.34)).clamp(0.45, 1.45);
            let c_cps = c_norm + (c_dep - c_norm) * self.deployed_blend;
            r_cps + (c_cps - r_cps) * self.crouch_blend
        } else {
            cps.stand + (cps.deployed_stand - cps.stand) * self.deployed_blend
        };
        let mut active_cps = ground_cps + (cps.jump_float - ground_cps) * self.jump_blend;
        active_cps = active_cps + (cps.airwalk - active_cps) * self.air_blend;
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

/// Third-person weapon locomotion stance matching TF2's `*_PRIMARY`, `*_SECONDARY`, `*_MELEE`,
/// `*_BUILDING`, `*_BUILDING_DEPLOYED`, and `*_PDA` pose sets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WeaponStance {
    Primary = 0,
    Secondary = 1,
    Melee = 2,
    /// Engineer holding a toolbox to place a new building, or Spy holding a Sapper (`ACT_MP_*_BUILDING`).
    Building = 3,
    /// Engineer hauling a picked-up building on his shoulder (`m_bCarryingObject`, `ACT_MP_*_BUILDING_DEPLOYED`).
    BuildingDeployed = 4,
    /// Engineer Build/Destroy PDA or Spy Disguise Kit (`ACT_MP_*_PDA`).
    Pda = 5,
}

/// Classify a TF2 weapon model path into its third-person animation stance for a given `class_id` (1..=9).
pub fn classify_weapon_stance(class_id: usize, model_path_lower: &str) -> WeaponStance {
    let p = model_path_lower;
    if p.is_empty() {
        return WeaponStance::Primary;
    }
    // Engineer toolbox (`c_toolbox` / `w_toolbox`) & Spy Sappers (`TF_WPN_TYPE_BUILDING`)
    if p.contains("toolbox") || p.contains("sapper") || p.contains("p2rec") {
        return WeaponStance::Building;
    }
    // Engineer Build/Destroy PDAs & Spy Disguise Kit (`TF_WPN_TYPE_PDA`)
    if p.contains("c_builder") || p.contains("pda_engineer") || p.contains("cigarette_case") {
        return WeaponStance::Pda;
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
        || p.contains("switchblade")
        || p.contains("voodoo_pin")
        || p.contains("hookblade")
        || p.contains("spycicle")
        || p.contains("cold_shoulder")
        || p.contains("pan")
        || p.contains("ham")
        || p.contains("sign")
        || p.contains("paintrain")
        || p.contains("necro_smasher")
        || p.contains("carnival_mallet")
        || p.contains("saxxy")
        || p.contains("crossing_guard")
    {
        return WeaponStance::Melee;
    }
    // Demoman (`class_id == 4`) swaps PRIMARY and SECONDARY animation tables in Valve's
    // `items_game.txt` (`weapon_grenade_launcher` -> `anim_slot = "secondary"`,
    // `weapon_stickybomb_launcher` -> `anim_slot = "primary"`):
    // Grenade Launchers use `ACT_MP_*_SECONDARY`, Stickybomb Launchers use `ACT_MP_*_PRIMARY`!
    if class_id == 4 {
        if p.contains("sticky") || p.contains("scottish") || p.contains("quickiebomb") {
            return WeaponStance::Primary;
        }
        if p.contains("grenadelauncher")
            || p.contains("lochnload")
            || p.contains("iron_bomber")
            || p.contains("quadball")
            || p.contains("cannon")
            || p.contains("demo_cannon")
        {
            return WeaponStance::Secondary;
        }
    }
    // Secondary weapons (note: Engineer Shotgun is Primary; Spy Revolver is Secondary!)
    if p.contains("medigun")
        || p.contains("pistol")
        || p.contains("winger")
        || p.contains("pocket_pistol")
        || p.contains("lugermorph")
        || p.contains("ttg_max_gun")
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
        || p.contains("dex_arm")
        || p.contains("buff")
        || p.contains("banner")
        || p.contains("conch")
        || p.contains("bison")
        || p.contains("revolver")
        || p.contains("ambassador")
        || p.contains("letranger")
        || p.contains("diamondback")
        || p.contains("enforcer")
        || p.contains("snub_nose")
        || p.contains("ttg_sam_gun")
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

/// Complete locomotion, jump, attack/reload gesture & aim-matrix set for one weapon stance
/// (`PRIMARY`, `SECONDARY`, or `MELEE`).
#[derive(Debug, Clone)]
pub struct StanceClips {
    pub stand: AnimClip,
    pub crouch: AnimClip,
    pub run: LocomotionClip,
    pub crouch_walk: LocomotionClip,
    /// Deployed / aiming locomotion poses (`ACT_MP_DEPLOYED_IDLE`, `ACT_MP_DEPLOYED_PRIMARY`,
    /// `ACT_MP_CROUCH_DEPLOYED_IDLE`, `ACT_MP_CROUCHWALK_DEPLOYED` — Heavy spun-up & Sniper scoped).
    pub deployed_stand: Option<AnimClip>,
    pub deployed_run: Option<LocomotionClip>,
    pub deployed_crouch: Option<AnimClip>,
    pub deployed_crouch_walk: Option<LocomotionClip>,
    /// Authored ground speed (HU/s) of `deployed_run` from StudioMDL `mstudio_movement_t`.
    pub deployed_move_speed: f32,
    pub airwalk: LocomotionClip,
    /// Non-aim autolayers on `airwalk` (e.g., Medic `layer_airwalkXtraNoise`, Scout `layer_swim_*_wepGrip`).
    pub airwalk_layers: Vec<CompiledAutoLayer>,
    /// TF2 3-stage jump animations (`ACT_MP_JUMP_START_*`, `ACT_MP_JUMP_FLOAT_*`, `ACT_MP_JUMP_LAND_*`).
    /// Scout & Medic author full `3x3` directional jump blend grids (`move_y × move_x`).
    pub jump_start: LocomotionClip,
    pub jump_float: LocomotionClip,
    /// Non-aim autolayers on `jump_start` / `jump_float` (e.g., Scout/Soldier/Medic `layer_*_jump_floatNoise`).
    pub jump_start_layers: Vec<CompiledAutoLayer>,
    pub jump_float_layers: Vec<CompiledAutoLayer>,
    pub jump_land: Option<OverlaySeq>,
    /// Scout double-jump crouch pose (`ACT_MP_DOUBLEJUMP_CROUCH_*`, 3x3 directional grid).
    pub double_jump_crouch: Option<LocomotionClip>,
    /// Third-person weapon attack / firing gesture overlays (`ACT_MP_ATTACK_STAND_*`, `ACT_MP_ATTACK_CROUCH_*`).
    pub attack_stand: Option<OverlaySeq>,
    /// Alternate primary attack variant (e.g. Heavy right-hand punch `attackStand_MELEE_R`).
    pub attack_stand_alt: Option<OverlaySeq>,
    pub attack_crouch: Option<OverlaySeq>,
    pub attack_crouch_alt: Option<OverlaySeq>,
    /// Secondary attack / alt-swing (`ACT_MP_ATTACK_STAND_MELEE_SECONDARY` Spy backstab / Heavy uppercut, etc.).
    pub attack_secondary: Option<OverlaySeq>,
    /// Pre-fire / post-fire (Minigun spoolup/down, Flamethrower start/stop, Medigun start/stop).
    pub attack_pre: Option<OverlaySeq>,
    pub attack_post: Option<OverlaySeq>,
    pub attack_pre_crouch: Option<OverlaySeq>,
    pub attack_post_crouch: Option<OverlaySeq>,
    /// Third-person reload gestures (`ACT_MP_RELOAD_STAND_*`, `_LOOP`, `_END`).
    pub reload_start: Option<OverlaySeq>,
    pub reload_loop: Option<OverlaySeq>,
    pub reload_end: Option<OverlaySeq>,
    /// Compiled `*_aimmatrix_*` autolayers for each locomotion state (supports pose-gated
    /// forward/reverse pairs like Scout `PRIMARY_aimmatrix_run` + `PRIMARY_aimmatrix_runS`).
    pub aim_stand: Vec<CompiledAimLayer>,
    pub aim_run: Vec<CompiledAimLayer>,
    pub aim_crouch: Vec<CompiledAimLayer>,
    pub aim_crouch_walk: Vec<CompiledAimLayer>,
    pub aim_deployed_stand: Vec<CompiledAimLayer>,
    pub aim_deployed_run: Vec<CompiledAimLayer>,
    pub aim_deployed_crouch: Vec<CompiledAimLayer>,
    pub aim_deployed_crouch_walk: Vec<CompiledAimLayer>,
    pub aim_air: Vec<CompiledAimLayer>,
    pub aim_jump_start: Vec<CompiledAimLayer>,
    pub aim_jump_float: Vec<CompiledAimLayer>,
}

impl StanceClips {
    #[inline]
    pub fn has_deployed(&self) -> bool {
        self.deployed_stand.is_some()
            || self.deployed_run.is_some()
            || self.deployed_crouch.is_some()
    }
}

/// Complete animation state & skeleton for one TF2 mercenary class (`1..=9`).
#[derive(Debug, Clone)]
pub struct ClassAnimSet {
    pub mesh_bones: Vec<MdlBone>,
    /// Compact SoA bone hierarchy for L1-hot `evaluate_pose` (avoids touching 160B `MdlBone`).
    pub bone_parents: Vec<i16>,
    pub pose_to_bone: Vec<[[f32; 4]; 3]>,
    pub bone_name_to_idx: FxHashMap<String, usize>,
    pub head_bone_idx: Option<usize>,
    pub weapon_bone_idx: Option<usize>,
    pub weapon_bone_l_idx: Option<usize>,
    pub spine_pivot_idx: Option<usize>,
    pub upper_body_mask: Vec<bool>,
    pub aim_matrices: Vec<AimMatrix>,
    /// Scout double-jump gesture (`ACT_MP_DOUBLEJUMP`, `jump_double_primary`).
    pub double_jump: Option<OverlaySeq>,
    pub stances: [StanceClips; 3], // 0 = Primary, 1 = Secondary, 2 = Melee
    /// Optional `ACT_MP_*_BUILDING` stance (Engineer toolbox placement, Spy Sapper).
    pub building_stance: Option<Box<StanceClips>>,
    /// Optional `ACT_MP_*_BUILDING_DEPLOYED` stance (Engineer hauling a carried building on his shoulder).
    pub building_deployed_stance: Option<Box<StanceClips>>,
    /// Optional `ACT_MP_*_PDA` stance (Engineer Build/Destroy PDA, Spy Disguise Kit).
    pub pda_stance: Option<Box<StanceClips>>,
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
    pub bone_name_to_idx: FxHashMap<String, usize>,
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

        // Parse pose parameters and rich sequence metadata (including activities, autolayers, weights, posekeys)
        let pose_params = parse_pose_param_names(&anim_mdl);
        let (seq_metas, seq_by_name, seq_by_act) = parse_seq_meta(&anim_mdl, anim_bones.len());

        let find_seq = |candidates: &[String]| -> Option<usize> {
            for cand in candidates {
                if let Some(&si) = seq_by_name.get(&cand.to_ascii_lowercase()) {
                    return Some(si);
                }
            }
            None
        };

        let find_act = |act_candidates: &[String]| -> Option<usize> {
            for act in act_candidates {
                if let Some(list) = seq_by_act.get(&act.to_ascii_lowercase()) {
                    if let Some(&si) = list.first() {
                        return Some(si);
                    }
                }
            }
            None
        };

        let find_act_nth = |act: &str, nth: usize| -> Option<usize> {
            seq_by_act
                .get(&act.to_ascii_lowercase())
                .and_then(|list| list.get(nth).copied())
        };

        // Shared deduplicated decode context for `AnimClip`, `AimMatrix`, and `OverlaySeq`.
        let mut decode_ctx = AnimDecodeCtx {
            mdl: &anim_mdl,
            anim_bones: &anim_bones,
            mesh_bones: &mesh_bones,
            mesh_to_anim: &mesh_to_anim,
            pose_params: &pose_params,
            seq_metas: &seq_metas,
            aim_matrices: Vec::new(),
            aim_cache: HashMap::new(),
            overlay_cache: HashMap::new(),
            clip_cache: FxHashMap::default(),
        };

        let mut load_stance = |tag: &str, fallbacks: &[&str]| -> Option<StanceClips> {
            let mut stand_cands = vec![format!("stand_{tag}")];
            let mut crouch_cands = vec![format!("crouch_{tag}")];
            let mut run_cands = vec![format!("run_{tag}")];
            let mut cwalk_cands = vec![format!("crouch_walk_{tag}")];
            let mut air_cands = vec![format!("airwalk_{tag}"), format!("a_jumpfloat_{tag}")];
            let mut stand_acts = vec![format!("act_mp_stand_{tag}")];
            let mut crouch_acts = vec![format!("act_mp_crouch_{tag}")];
            let mut run_acts = vec![format!("act_mp_run_{tag}")];
            let mut cwalk_acts = vec![format!("act_mp_crouchwalk_{tag}")];
            let mut air_acts = vec![format!("act_mp_airwalk_{tag}")];
            let mut jstart_acts = vec![format!("act_mp_jump_start_{tag}")];
            let mut jfloat_acts = vec![format!("act_mp_jump_float_{tag}")];
            let mut jland_acts = vec![format!("act_mp_jump_land_{tag}")];
            let mut atk_stand_acts = vec![format!("act_mp_attack_stand_{tag}")];
            if tag.eq_ignore_ascii_case("building") {
                atk_stand_acts.push("act_mp_attack_stand_grenade_building".to_string());
            }
            let mut atk_crouch_acts = vec![format!("act_mp_attack_crouch_{tag}")];
            let mut rel_start_acts = vec![format!("act_mp_reload_stand_{tag}")];
            let mut rel_loop_acts = vec![format!("act_mp_reload_stand_{tag}_loop")];
            let mut rel_end_acts = vec![format!("act_mp_reload_stand_{tag}_end")];
            for fb in fallbacks {
                stand_cands.push(format!("stand_{fb}"));
                crouch_cands.push(format!("crouch_{fb}"));
                run_cands.push(format!("run_{fb}"));
                cwalk_cands.push(format!("crouch_walk_{fb}"));
                air_cands.push(format!("airwalk_{fb}"));
                stand_acts.push(format!("act_mp_stand_{fb}"));
                crouch_acts.push(format!("act_mp_crouch_{fb}"));
                run_acts.push(format!("act_mp_run_{fb}"));
                cwalk_acts.push(format!("act_mp_crouchwalk_{fb}"));
                air_acts.push(format!("act_mp_airwalk_{fb}"));
                jstart_acts.push(format!("act_mp_jump_start_{fb}"));
                jfloat_acts.push(format!("act_mp_jump_float_{fb}"));
                jland_acts.push(format!("act_mp_jump_land_{fb}"));
                atk_stand_acts.push(format!("act_mp_attack_stand_{fb}"));
                atk_crouch_acts.push(format!("act_mp_attack_crouch_{fb}"));
                rel_start_acts.push(format!("act_mp_reload_stand_{fb}"));
                rel_loop_acts.push(format!("act_mp_reload_stand_{fb}_loop"));
                rel_end_acts.push(format!("act_mp_reload_stand_{fb}_end"));
            }

            let stand_si = find_seq(&stand_cands).or_else(|| find_act(&stand_acts))?;
            let crouch_si = find_seq(&crouch_cands)
                .or_else(|| find_act(&crouch_acts))
                .unwrap_or(stand_si);
            let run_si = find_seq(&run_cands)
                .or_else(|| find_act(&run_acts))
                .unwrap_or(stand_si);
            let cwalk_si = find_seq(&cwalk_cands)
                .or_else(|| find_act(&cwalk_acts))
                .unwrap_or(crouch_si);
            let air_si = find_seq(&air_cands)
                .or_else(|| find_act(&air_acts))
                .unwrap_or(crouch_si);

            let jstart_si = find_act(&jstart_acts)
                .or_else(|| {
                    find_seq(&[
                        format!("a_jumpstart_{tag}"),
                        format!("jump_start_{tag}"),
                        format!("jumpstart_{tag}"),
                    ])
                })
                .unwrap_or(air_si);
            let jfloat_si = find_act(&jfloat_acts)
                .or_else(|| {
                    find_seq(&[
                        format!("a_jumpfloat_{tag}"),
                        format!("jump_float_{tag}"),
                        format!("jumpfloat_{tag}"),
                    ])
                })
                .unwrap_or(jstart_si);
            let jland_si = find_act(&jland_acts)
                .or_else(|| find_seq(&[format!("jumpland_{tag}")]));
            let dj_crouch_si = find_act(&[
                format!("act_mp_doublejump_crouch_{tag}"),
                "act_mp_doublejump_crouch_primary".to_string(),
            ]);

            let stand_aid = *seq_metas[stand_si].anim_ids.first()?;
            let stand = decode_ctx.get_or_decode_clip(stand_aid, false)?;
            let crouch_aid = seq_metas[crouch_si].anim_ids.first().copied().unwrap_or(stand_aid);
            let crouch = decode_ctx
                .get_or_decode_clip(crouch_aid, false)
                .unwrap_or_else(|| stand.clone());
            let run = decode_ctx.decode_loco_seq(run_si, &stand);
            let crouch_walk = decode_ctx.decode_loco_seq(cwalk_si, &crouch);
            let airwalk = decode_ctx.decode_loco_seq(air_si, &crouch);

            // Deployed / aiming locomotion poses (Heavy spun-up Minigun, Sniper scoped Rifle)
            let is_primary_tag = tag.eq_ignore_ascii_case("primary");
            let dep_stand_si = if is_primary_tag {
                find_act(&["act_mp_deployed_idle".to_string()])
                    .or_else(|| find_seq(&["stand_deployed_primary".to_string()]))
            } else {
                None
            };
            let dep_run_si = if is_primary_tag {
                find_act(&["act_mp_deployed_primary".to_string()])
                    .or_else(|| find_seq(&["primary_deployed_movement".to_string()]))
            } else {
                None
            };
            let dep_crouch_si = if is_primary_tag {
                find_act(&["act_mp_crouch_deployed_idle".to_string()])
                    .or_else(|| find_seq(&["crouch_deployed_primary".to_string()]))
            } else {
                None
            };
            let dep_cwalk_si = if is_primary_tag {
                find_act(&["act_mp_crouchwalk_deployed".to_string()])
                    .or_else(|| find_seq(&["deployed_crouch_walk_primary".to_string()]))
            } else {
                None
            };

            let deployed_stand = dep_stand_si.and_then(|si| {
                let aid = *seq_metas[si].anim_ids.first()?;
                decode_ctx.get_or_decode_clip(aid, false)
            });
            let deployed_run = dep_run_si.map(|si| {
                let fb = deployed_stand.as_ref().unwrap_or(&stand);
                decode_ctx.decode_loco_seq(si, fb)
            });
            let deployed_crouch = dep_crouch_si.and_then(|si| {
                let aid = *seq_metas[si].anim_ids.first()?;
                decode_ctx.get_or_decode_clip(aid, false)
            });
            let deployed_crouch_walk = dep_cwalk_si.map(|si| {
                let fb = deployed_crouch.as_ref().unwrap_or(&crouch);
                decode_ctx.decode_loco_seq(si, fb)
            });
            let deployed_move_speed = dep_run_si
                .map(|si| read_seq_avg_ground_speed(&anim_mdl, &seq_metas[si]))
                .filter(|&v| v > 1.0)
                .unwrap_or_else(|| if deployed_run.is_some() { 72.0 } else { 0.0 });

            let mut jump_start = decode_ctx.decode_loco_seq(jstart_si, &stand);
            jump_start.set_looping(false);

            let mut jump_float = decode_ctx.decode_loco_seq(jfloat_si, &stand);
            jump_float.set_looping(true);

            let double_jump_crouch = dj_crouch_si.map(|si| {
                let mut dj = decode_ctx.decode_loco_seq(si, &crouch);
                dj.set_looping(false);
                dj
            });

            // Non-aim autolayers on airwalk / jump_start / jump_float (e.g. floatNoise, wepGrip)
            let airwalk_layers = decode_ctx.decode_seq_autolayers(air_si, 0);
            let jump_start_layers = decode_ctx.decode_seq_autolayers(jstart_si, 0);
            let jump_float_layers = decode_ctx.decode_seq_autolayers(jfloat_si, 0);

            let jump_land = jland_si.and_then(|si| decode_ctx.get_or_load_overlay(si));

            // Firing / attack / melee-swing / reload gesture overlays
            let atk_stand_si = find_act(&atk_stand_acts);
            let atk_stand_alt_si = find_act_nth(&format!("act_mp_attack_stand_{tag}"), 1);
            let atk_crouch_si = find_act(&atk_crouch_acts).or(atk_stand_si);
            let atk_crouch_alt_si = find_act_nth(&format!("act_mp_attack_crouch_{tag}"), 1);

            let attack_stand = atk_stand_si.and_then(|si| decode_ctx.get_or_load_overlay(si));
            let attack_stand_alt =
                atk_stand_alt_si.and_then(|si| decode_ctx.get_or_load_overlay(si));
            let attack_crouch = atk_crouch_si.and_then(|si| decode_ctx.get_or_load_overlay(si));
            let attack_crouch_alt =
                atk_crouch_alt_si.and_then(|si| decode_ctx.get_or_load_overlay(si));

            // Secondary attack (Spy backstab overhand swing, Heavy uppercut, Sandman ball, Pyro airblast)
            let tag_lower = tag.to_ascii_lowercase();
            let atk_sec_si = if tag.eq_ignore_ascii_case("melee") {
                find_act(&["act_mp_attack_stand_melee_secondary".to_string()])
            } else {
                find_act(&[
                    format!("act_mp_attack_stand_{tag}_alt"),
                    format!("act_mp_attack_stand_{tag}_secondary"),
                    format!("act_mp_push_stand_{tag}"),
                ])
                .or_else(|| {
                    seq_by_act
                        .get("act_mp_attack_stand_secondaryfire")
                        .and_then(|list| {
                            list.iter()
                                .copied()
                                .find(|&si| seq_metas[si].label.contains(&tag_lower))
                        })
                })
            };
            let attack_secondary = atk_sec_si.and_then(|si| decode_ctx.get_or_load_overlay(si));

            // Pre/Post fire (standing + crouching: Heavy Minigun spoolup/down, Pyro, Medic)
            let attack_pre = seq_by_act
                .get("act_mp_attack_stand_prefire")
                .and_then(|list| {
                    list.iter()
                        .copied()
                        .find(|&si| seq_metas[si].label.contains(&tag_lower))
                })
                .and_then(|si| decode_ctx.get_or_load_overlay(si));
            let attack_post = seq_by_act
                .get("act_mp_attack_stand_postfire")
                .and_then(|list| {
                    list.iter()
                        .copied()
                        .find(|&si| seq_metas[si].label.contains(&tag_lower))
                })
                .and_then(|si| decode_ctx.get_or_load_overlay(si));
            let attack_pre_crouch = seq_by_act
                .get("act_mp_attack_crouch_prefire")
                .and_then(|list| {
                    list.iter()
                        .copied()
                        .find(|&si| seq_metas[si].label.contains(&tag_lower))
                })
                .and_then(|si| decode_ctx.get_or_load_overlay(si));
            let attack_post_crouch = seq_by_act
                .get("act_mp_attack_crouch_postfire")
                .and_then(|list| {
                    list.iter()
                        .copied()
                        .find(|&si| seq_metas[si].label.contains(&tag_lower))
                })
                .and_then(|si| decode_ctx.get_or_load_overlay(si));

            let reload_start =
                find_act(&rel_start_acts).and_then(|si| decode_ctx.get_or_load_overlay(si));
            let reload_loop =
                find_act(&rel_loop_acts).and_then(|si| decode_ctx.get_or_load_overlay(si));
            let reload_end =
                find_act(&rel_end_acts).and_then(|si| decode_ctx.get_or_load_overlay(si));

            // Resolve authored `*_aimmatrix_*` autolayers from each sequence (preserving
            // pose-gated forward/reverse pairs like Scout `PRIMARY_aimmatrix_run` + `_runS`).
            let fallback_aim_si = seq_metas[stand_si]
                .aim_autolayers
                .first()
                .map(|al| al.seq_idx)
                .or_else(|| seq_by_name.get(&format!("{tag}_aimmatrix_idle")).copied());
            let mut load_aim_layers = |si: usize, extra_fb: Option<usize>| -> Vec<CompiledAimLayer> {
                let mut out = decode_ctx.compile_aim_autolayers(si);
                if out.is_empty() {
                    if let Some(fb_si) = extra_fb.or(fallback_aim_si) {
                        if let Some(aim_idx) = decode_ctx.get_or_load_aim(fb_si) {
                            out.push(CompiledAimLayer {
                                aim_idx,
                                flags: 0,
                                pose_param: AutoLayerPoseParam::None,
                                start: 0.0,
                                peak: 0.0,
                                tail: 0.0,
                                end: 0.0,
                            });
                        }
                    }
                }
                out
            };
            let aim_stand = load_aim_layers(stand_si, None);
            let aim_run = load_aim_layers(run_si, None);
            let aim_crouch = load_aim_layers(crouch_si, None);
            let crouch_fb = seq_metas[crouch_si].aim_autolayers.first().map(|al| al.seq_idx);
            let aim_crouch_walk = load_aim_layers(cwalk_si, crouch_fb);
            let aim_deployed_stand = dep_stand_si
                .map(|si| load_aim_layers(si, None))
                .unwrap_or_default();
            let dep_stand_fb = dep_stand_si
                .and_then(|si| seq_metas[si].aim_autolayers.first().map(|al| al.seq_idx));
            let aim_deployed_run = dep_run_si
                .map(|si| load_aim_layers(si, dep_stand_fb))
                .unwrap_or_default();
            let aim_deployed_crouch = dep_crouch_si
                .map(|si| load_aim_layers(si, dep_stand_fb))
                .unwrap_or_default();
            let dep_crouch_fb = dep_crouch_si
                .and_then(|si| seq_metas[si].aim_autolayers.first().map(|al| al.seq_idx))
                .or(dep_stand_fb);
            let aim_deployed_crouch_walk = dep_cwalk_si
                .map(|si| load_aim_layers(si, dep_crouch_fb))
                .unwrap_or_default();
            let aim_air = load_aim_layers(air_si, None);
            let aim_jump_start = load_aim_layers(jstart_si, None);
            let aim_jump_float = load_aim_layers(jfloat_si, None);

            Some(StanceClips {
                stand,
                crouch,
                run,
                crouch_walk,
                deployed_stand,
                deployed_run,
                deployed_crouch,
                deployed_crouch_walk,
                deployed_move_speed,
                airwalk,
                airwalk_layers,
                jump_start,
                jump_float,
                jump_start_layers,
                jump_float_layers,
                jump_land,
                double_jump_crouch,
                attack_stand,
                attack_stand_alt,
                attack_crouch,
                attack_crouch_alt,
                attack_secondary,
                attack_pre,
                attack_post,
                attack_pre_crouch,
                attack_post_crouch,
                reload_start,
                reload_loop,
                reload_end,
                aim_stand,
                aim_run,
                aim_crouch,
                aim_crouch_walk,
                aim_deployed_stand,
                aim_deployed_run,
                aim_deployed_crouch,
                aim_deployed_crouch_walk,
                aim_air,
                aim_jump_start,
                aim_jump_float,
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
        let building_stance = load_stance("building", &[]).map(Box::new);
        let building_deployed_stance = load_stance("building_deployed", &[]).map(Box::new);
        let pda_stance = load_stance("pda", &[]).map(Box::new);

        let double_jump = find_act(&["act_mp_doublejump".to_string()])
            .and_then(|si| decode_ctx.get_or_load_overlay(si));
        let aim_matrices = decode_ctx.aim_matrices;

        let mut bone_name_to_idx: FxHashMap<String, usize> =
            FxHashMap::with_capacity_and_hasher(mesh_bones.len(), Default::default());
        for (i, b) in mesh_bones.iter().enumerate() {
            bone_name_to_idx.insert(b.name.to_ascii_lowercase(), i);
        }
        let head_bone_idx = bone_name_to_idx
            .get("bip_head")
            .or_else(|| bone_name_to_idx.get("prp_helmet"))
            .or_else(|| bone_name_to_idx.get("bip_spine_3"))
            .copied();

        let bone_parents: Vec<i16> = mesh_bones.iter().map(|b| b.parent as i16).collect();
        let pose_to_bone: Vec<[[f32; 4]; 3]> = mesh_bones.iter().map(|b| b.pose_to_bone).collect();

        Some(Self {
            mesh_bones,
            bone_parents,
            pose_to_bone,
            bone_name_to_idx,
            head_bone_idx,
            weapon_bone_idx,
            weapon_bone_l_idx,
            spine_pivot_idx,
            upper_body_mask,
            aim_matrices,
            double_jump,
            stances: [primary, secondary, melee],
            building_stance,
            building_deployed_stance,
            pda_stance,
        })
    }

    /// Resolve the `StanceClips` for `stance`, falling back cleanly when a class has no
    /// class-specific building/PDA pose set.
    #[inline]
    pub fn stance_clips(&self, stance: WeaponStance) -> &StanceClips {
        match stance {
            WeaponStance::Primary => &self.stances[0],
            WeaponStance::Secondary => &self.stances[1],
            WeaponStance::Melee => &self.stances[2],
            WeaponStance::Building => self.building_stance.as_deref().unwrap_or(&self.stances[0]),
            WeaponStance::BuildingDeployed => self
                .building_deployed_stance
                .as_deref()
                .or(self.building_stance.as_deref())
                .unwrap_or(&self.stances[0]),
            WeaponStance::Pda => self.pda_stance.as_deref().unwrap_or(&self.stances[0]),
        }
    }

    /// Return authored cycles-per-second & deployed ground speed for `stance`.
    #[inline]
    pub fn stance_cps(&self, stance: WeaponStance) -> StanceCps {
        let sc = self.stance_clips(stance);
        let stand = sc.stand.cps();
        let run = sc.run.cps();
        let crouch_walk = sc.crouch_walk.cps();
        StanceCps {
            run,
            crouch_walk,
            stand,
            airwalk: sc.airwalk.cps(),
            jump_float: sc.jump_float.cps(),
            deployed_stand: sc.deployed_stand.as_ref().map(|c| c.cps()).unwrap_or(stand),
            deployed_run: sc.deployed_run.as_ref().map(|c| c.cps()).unwrap_or(run),
            deployed_crouch_walk: sc
                .deployed_crouch_walk
                .as_ref()
                .map(|c| c.cps())
                .unwrap_or(crouch_walk),
            deployed_move_speed: sc.deployed_move_speed,
        }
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

        let apply_aim = |aim_layers: &[CompiledAimLayer],
                         p: &mut [[f32; 3]],
                         q: &mut [[f32; 4]],
                         applied: &mut bool| {
            for al in aim_layers {
                let mut w = 1.0f32;
                if al.start != al.end && (al.flags & STUDIO_AL_POSE) != 0 {
                    let index = match al.pose_param {
                        AutoLayerPoseParam::MoveX => st.move_x,
                        AutoLayerPoseParam::MoveY => st.move_y,
                        AutoLayerPoseParam::BodyYaw => -aim_yaw_deg,
                        AutoLayerPoseParam::BodyPitch => -aim_pitch_deg,
                        AutoLayerPoseParam::None => 0.0,
                    };
                    if index < al.start || index >= al.end {
                        continue;
                    }
                    let mut s = if index < al.peak && al.start != al.peak {
                        (index - al.start) / (al.peak - al.start)
                    } else if index > al.tail && al.end != al.tail {
                        (al.end - index) / (al.end - al.tail)
                    } else {
                        1.0
                    };
                    s = s.clamp(0.0, 1.0);
                    if (al.flags & STUDIO_AL_SPLINE) != 0 {
                        s = s * s * (3.0 - 2.0 * s);
                    }
                    w = s;
                }
                if w > 1e-4 {
                    if let Some(am) = self.aim_matrices.get(al.aim_idx) {
                        am.apply_additive_weighted(w, aim_yaw_deg, aim_pitch_deg, p, q);
                        *applied = true;
                    }
                }
            }
        };

        let eval_ground_normal = |p: &mut [[f32; 3]], q: &mut [[f32; 4]], applied: &mut bool| {
            // Upright pose: smooth crossfade from idle breathing `stand` -> 9-way `run` grid
            let eval_upright = |up_p: &mut [[f32; 3]], up_q: &mut [[f32; 4]], app: &mut bool| {
                if move_mag < 0.02 {
                    sc.stand.sample_cycle(st.cycle, up_p, up_q);
                    apply_aim(&sc.aim_stand, up_p, up_q, app);
                } else if move_mag >= 0.20 {
                    sc.run.sample(st.cycle, st.move_x, st.move_y, up_p, up_q);
                    apply_aim(&sc.aim_run, up_p, up_q, app);
                } else {
                    let t = (move_mag - 0.02) / 0.18;
                    with_pose_scratch(nb, |run_p, run_q| {
                        sc.stand.sample_cycle(st.cycle, up_p, up_q);
                        sc.run.sample(st.cycle, st.move_x, st.move_y, run_p, run_q);
                        if sc.aim_stand == sc.aim_run {
                            blend_pose_in_place(up_p, up_q, run_p, run_q, t);
                            apply_aim(&sc.aim_stand, up_p, up_q, app);
                        } else {
                            apply_aim(&sc.aim_stand, up_p, up_q, app);
                            apply_aim(&sc.aim_run, run_p, run_q, app);
                            blend_pose_in_place(up_p, up_q, run_p, run_q, t);
                        }
                    });
                }
            };

            // Crouched pose: smooth crossfade from `crouch` -> 9-way `crouch_walk` grid
            let eval_crouch = |cr_p: &mut [[f32; 3]], cr_q: &mut [[f32; 4]], app: &mut bool| {
                if move_mag < 0.02 {
                    sc.crouch.sample_cycle(st.cycle, cr_p, cr_q);
                    apply_aim(&sc.aim_crouch, cr_p, cr_q, app);
                } else if move_mag >= 0.20 {
                    sc.crouch_walk
                        .sample(st.cycle, st.move_x, st.move_y, cr_p, cr_q);
                    apply_aim(&sc.aim_crouch_walk, cr_p, cr_q, app);
                } else {
                    let t = (move_mag - 0.02) / 0.18;
                    with_pose_scratch(nb, |cw_p, cw_q| {
                        sc.crouch.sample_cycle(st.cycle, cr_p, cr_q);
                        sc.crouch_walk
                            .sample(st.cycle, st.move_x, st.move_y, cw_p, cw_q);
                        if sc.aim_crouch == sc.aim_crouch_walk {
                            blend_pose_in_place(cr_p, cr_q, cw_p, cw_q, t);
                            apply_aim(&sc.aim_crouch, cr_p, cr_q, app);
                        } else {
                            apply_aim(&sc.aim_crouch, cr_p, cr_q, app);
                            apply_aim(&sc.aim_crouch_walk, cw_p, cw_q, app);
                            blend_pose_in_place(cr_p, cr_q, cw_p, cw_q, t);
                        }
                    });
                }
            };

            if st.crouch_blend <= 0.001 {
                eval_upright(p, q, applied);
            } else if st.crouch_blend >= 0.999 {
                eval_crouch(p, q, applied);
            } else {
                with_pose_scratch(nb, |tmp_p, tmp_q| {
                    eval_upright(p, q, applied);
                    eval_crouch(tmp_p, tmp_q, applied);
                    blend_pose_in_place(p, q, tmp_p, tmp_q, st.crouch_blend);
                });
            }
        };

        // Deployed ground pose matching `CTFPlayerAnimState::HandleMoving` & `HandleDucking`
        // (`ACT_MP_DEPLOYED_IDLE`, `ACT_MP_DEPLOYED_PRIMARY`, `ACT_MP_CROUCH_DEPLOYED_IDLE`,
        // `ACT_MP_CROUCHWALK_DEPLOYED` for Sniper; Heavy omits crouch-walk deployed per SDK:1372).
        let eval_ground_deployed = |p: &mut [[f32; 3]], q: &mut [[f32; 4]], applied: &mut bool| {
            let dep_stand = sc.deployed_stand.as_ref().unwrap_or(&sc.stand);
            let aim_ds = if sc.aim_deployed_stand.is_empty() {
                &sc.aim_stand
            } else {
                &sc.aim_deployed_stand
            };
            let dep_run = sc.deployed_run.as_ref().unwrap_or(&sc.run);
            let aim_dr = if sc.aim_deployed_run.is_empty() {
                aim_ds
            } else {
                &sc.aim_deployed_run
            };
            let dep_crouch = sc.deployed_crouch.as_ref().unwrap_or(&sc.crouch);
            let aim_dc = if sc.aim_deployed_crouch.is_empty() {
                &sc.aim_crouch
            } else {
                &sc.aim_deployed_crouch
            };
            let (dep_cwalk, aim_dcw) = match &sc.deployed_crouch_walk {
                Some(dcw) => (
                    dcw,
                    if sc.aim_deployed_crouch_walk.is_empty() {
                        aim_dc
                    } else {
                        &sc.aim_deployed_crouch_walk
                    },
                ),
                // Heavy has no `ACT_MP_CROUCHWALK_DEPLOYED` (`tf_playeranimstate.cpp:1372-1384`)
                None => (&sc.crouch_walk, &sc.aim_crouch_walk),
            };

            let eval_upright_dep =
                |up_p: &mut [[f32; 3]], up_q: &mut [[f32; 4]], app: &mut bool| {
                    if move_mag < 0.02 {
                        dep_stand.sample_cycle(st.cycle, up_p, up_q);
                        apply_aim(aim_ds, up_p, up_q, app);
                    } else if move_mag >= 0.20 {
                        dep_run.sample(st.cycle, st.move_x, st.move_y, up_p, up_q);
                        apply_aim(aim_dr, up_p, up_q, app);
                    } else {
                        let t = (move_mag - 0.02) / 0.18;
                        with_pose_scratch(nb, |run_p, run_q| {
                            dep_stand.sample_cycle(st.cycle, up_p, up_q);
                            dep_run.sample(st.cycle, st.move_x, st.move_y, run_p, run_q);
                            if aim_ds == aim_dr {
                                blend_pose_in_place(up_p, up_q, run_p, run_q, t);
                                apply_aim(aim_ds, up_p, up_q, app);
                            } else {
                                apply_aim(aim_ds, up_p, up_q, app);
                                apply_aim(aim_dr, run_p, run_q, app);
                                blend_pose_in_place(up_p, up_q, run_p, run_q, t);
                            }
                        });
                    }
                };

            let eval_crouch_dep =
                |cr_p: &mut [[f32; 3]], cr_q: &mut [[f32; 4]], app: &mut bool| {
                    if move_mag < 0.02 {
                        dep_crouch.sample_cycle(st.cycle, cr_p, cr_q);
                        apply_aim(aim_dc, cr_p, cr_q, app);
                    } else if move_mag >= 0.20 {
                        dep_cwalk.sample(st.cycle, st.move_x, st.move_y, cr_p, cr_q);
                        apply_aim(aim_dcw, cr_p, cr_q, app);
                    } else {
                        let t = (move_mag - 0.02) / 0.18;
                        with_pose_scratch(nb, |cw_p, cw_q| {
                            dep_crouch.sample_cycle(st.cycle, cr_p, cr_q);
                            dep_cwalk.sample(st.cycle, st.move_x, st.move_y, cw_p, cw_q);
                            if aim_dc == aim_dcw {
                                blend_pose_in_place(cr_p, cr_q, cw_p, cw_q, t);
                                apply_aim(aim_dc, cr_p, cr_q, app);
                            } else {
                                apply_aim(aim_dc, cr_p, cr_q, app);
                                apply_aim(aim_dcw, cw_p, cw_q, app);
                                blend_pose_in_place(cr_p, cr_q, cw_p, cw_q, t);
                            }
                        });
                    }
                };

            if st.crouch_blend <= 0.001 {
                eval_upright_dep(p, q, applied);
            } else if st.crouch_blend >= 0.999 {
                eval_crouch_dep(p, q, applied);
            } else {
                with_pose_scratch(nb, |tmp_p, tmp_q| {
                    eval_upright_dep(p, q, applied);
                    eval_crouch_dep(tmp_p, tmp_q, applied);
                    blend_pose_in_place(p, q, tmp_p, tmp_q, st.crouch_blend);
                });
            }
        };

        let eval_ground = |p: &mut [[f32; 3]], q: &mut [[f32; 4]], applied: &mut bool| {
            if !sc.has_deployed() || st.deployed_blend <= 0.001 {
                eval_ground_normal(p, q, applied);
            } else if st.deployed_blend >= 0.999 {
                eval_ground_deployed(p, q, applied);
            } else {
                with_pose_scratch(nb, |dep_p, dep_q| {
                    eval_ground_normal(p, q, applied);
                    eval_ground_deployed(dep_p, dep_q, applied);
                    blend_pose_in_place(p, q, dep_p, dep_q, st.deployed_blend);
                });
            }
        };

        let eval_jump = |p: &mut [[f32; 3]], q: &mut [[f32; 4]], applied: &mut bool| {
            if st.air_mode == AirMode::DoubleJumpCrouch {
                if let Some(dj) = &sc.double_jump_crouch {
                    let c = (st.jump_elapsed.max(0.0) * dj.raw_cps()).clamp(0.0, 1.0);
                    dj.sample_clamped(c, st.move_x, st.move_y, p, q);
                    apply_aim(&sc.aim_jump_float, p, q, applied);
                    return;
                }
            }
            let elapsed = st.jump_elapsed.max(0.0);
            let js_cycle = (elapsed * sc.jump_start.raw_cps()).clamp(0.0, 1.0);
            if elapsed <= 0.45 {
                sc.jump_start
                    .sample_clamped(js_cycle, st.move_x, st.move_y, p, q);
                apply_autolayers(
                    &sc.jump_start_layers,
                    js_cycle,
                    1.0,
                    st.time_secs,
                    st.move_x,
                    st.move_y,
                    aim_yaw_deg,
                    aim_pitch_deg,
                    &self.aim_matrices,
                    p,
                    q,
                );
                apply_aim(&sc.aim_jump_start, p, q, applied);
            } else if elapsed >= 0.55 {
                sc.jump_float
                    .sample(st.cycle, st.move_x, st.move_y, p, q);
                apply_autolayers(
                    &sc.jump_float_layers,
                    st.cycle,
                    1.0,
                    st.time_secs,
                    st.move_x,
                    st.move_y,
                    aim_yaw_deg,
                    aim_pitch_deg,
                    &self.aim_matrices,
                    p,
                    q,
                );
                apply_aim(&sc.aim_jump_float, p, q, applied);
            } else {
                // Smooth 100ms crossfade centered at TF2's 0.50s `JUMP_START -> JUMP_FLOAT` threshold
                let t = (elapsed - 0.45) / 0.10;
                with_pose_scratch(nb, |jf_p, jf_q| {
                    sc.jump_start
                        .sample_clamped(js_cycle, st.move_x, st.move_y, p, q);
                    apply_autolayers(
                        &sc.jump_start_layers,
                        js_cycle,
                        1.0,
                        st.time_secs,
                        st.move_x,
                        st.move_y,
                        aim_yaw_deg,
                        aim_pitch_deg,
                        &self.aim_matrices,
                        p,
                        q,
                    );
                    apply_aim(&sc.aim_jump_start, p, q, applied);

                    sc.jump_float
                        .sample(st.cycle, st.move_x, st.move_y, jf_p, jf_q);
                    apply_autolayers(
                        &sc.jump_float_layers,
                        st.cycle,
                        1.0,
                        st.time_secs,
                        st.move_x,
                        st.move_y,
                        aim_yaw_deg,
                        aim_pitch_deg,
                        &self.aim_matrices,
                        jf_p,
                        jf_q,
                    );
                    apply_aim(&sc.aim_jump_float, jf_p, jf_q, applied);
                    blend_pose_in_place(p, q, jf_p, jf_q, t);
                });
            }
        };

        let eval_airwalk = |p: &mut [[f32; 3]], q: &mut [[f32; 4]], applied: &mut bool| {
            sc.airwalk.sample(st.cycle, st.move_x, st.move_y, p, q);
            apply_autolayers(
                &sc.airwalk_layers,
                st.cycle,
                1.0,
                st.time_secs,
                st.move_x,
                st.move_y,
                aim_yaw_deg,
                aim_pitch_deg,
                &self.aim_matrices,
                p,
                q,
            );
            apply_aim(&sc.aim_air, p, q, applied);
        };

        // Compose Ground <-> Jump <-> Airwalk smoothly (exact Valve precedence: Airwalk > Jump > Ground)
        if st.air_blend >= 0.999 {
            eval_airwalk(out_pos, out_quat, &mut applied_aim);
        } else if st.jump_blend >= 0.999 && st.air_blend <= 0.001 {
            eval_jump(out_pos, out_quat, &mut applied_aim);
        } else if st.jump_blend <= 0.001 && st.air_blend <= 0.001 {
            eval_ground(out_pos, out_quat, &mut applied_aim);
        } else {
            with_pose_scratch(nb, |tmp_p, tmp_q| {
                if st.jump_blend >= 0.999 {
                    eval_jump(out_pos, out_quat, &mut applied_aim);
                } else if st.jump_blend <= 0.001 {
                    eval_ground(out_pos, out_quat, &mut applied_aim);
                } else {
                    eval_ground(out_pos, out_quat, &mut applied_aim);
                    eval_jump(tmp_p, tmp_q, &mut applied_aim);
                    blend_pose_in_place(out_pos, out_quat, tmp_p, tmp_q, st.jump_blend);
                }

                if st.air_blend > 0.001 {
                    eval_airwalk(tmp_p, tmp_q, &mut applied_aim);
                    blend_pose_in_place(out_pos, out_quat, tmp_p, tmp_q, st.air_blend);
                }
            });
        }

        applied_aim
    }

    /// Evaluate animated Source Z-up GPU skinning matrices (`[[f32; 4]; 3]`, row-major 3×4 affine)
    /// for a live player, appending `self.mesh_bones.len()` matrices into `out_gpu_mats` and writing
    /// player-local global bone transforms `G[0..nb]` into `out_globals` for multi-bone wearable/weapon bone-merge!
    /// Returns `(bone_offset, weapon_bone_R_mat, weapon_bone_L_mat)` in player-local Source Z-up space.
    pub fn evaluate_pose(
        &self,
        anim_state: &PlayerAnimState,
        aim_yaw_deg: f32,
        aim_pitch_deg: f32,
        out_gpu_mats: &mut Vec<[[f32; 4]; 3]>,
        out_globals: &mut Vec<[[f32; 4]; 3]>,
    ) -> (u32, Option<[[f32; 4]; 3]>, Option<[[f32; 4]; 3]>) {
        let nb = self.mesh_bones.len();
        let bone_offset = out_gpu_mats.len() as u32;

        with_pose_scratch(nb, |local_pos, local_quat| {
            let sc = self.stance_clips(anim_state.stance);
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
                with_pose_scratch(nb, |prev_p, prev_q| {
                    let prev_sc = self.stance_clips(anim_state.prev_stance);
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
                });
            }

            // Overlay active Valve gesture slots (`C_BaseAnimatingOverlay::AccumulateLayers`):
            // 1. `GESTURE_SLOT_ATTACK_AND_RELOAD`: firing recoil, melee swing, spoolup/down, reload
            let stance_age = anim_state.time_secs - anim_state.stance_change_time;
            let mut applied_action = false;
            if let Some((kind, elapsed, variant)) = anim_state.action_gesture {
                // Suppress firing/reload gesture from a previously holstered weapon right after weapon switch
                let from_prev_stance = stance_age >= 0.0 && stance_age < elapsed && stance_age < 1.5;
                if !from_prev_stance && elapsed >= 0.0 {
                    let crouch_pose = anim_state.crouch_blend > 0.5;
                    let seq_opt: Option<&OverlaySeq> = match kind {
                        ActionGestureKind::AttackPrimary => {
                            if crouch_pose {
                                if (variant & 1) != 0 {
                                    sc.attack_crouch_alt
                                        .as_ref()
                                        .or(sc.attack_crouch.as_ref())
                                        .or(sc.attack_stand_alt.as_ref())
                                        .or(sc.attack_stand.as_ref())
                                } else {
                                    sc.attack_crouch.as_ref().or(sc.attack_stand.as_ref())
                                }
                            } else if (variant & 1) != 0 {
                                sc.attack_stand_alt.as_ref().or(sc.attack_stand.as_ref())
                            } else {
                                sc.attack_stand.as_ref()
                            }
                        }
                        ActionGestureKind::AttackSecondary => {
                            sc.attack_secondary.as_ref().or(sc.attack_stand.as_ref())
                        }
                        ActionGestureKind::AttackPre => {
                            if crouch_pose {
                                sc.attack_pre_crouch.as_ref().or(sc.attack_pre.as_ref())
                            } else {
                                sc.attack_pre.as_ref()
                            }
                        }
                        ActionGestureKind::AttackPost => {
                            if crouch_pose {
                                sc.attack_post_crouch.as_ref().or(sc.attack_post.as_ref())
                            } else {
                                sc.attack_post.as_ref()
                            }
                        }
                        ActionGestureKind::ReloadStart => sc.reload_start.as_ref(),
                        ActionGestureKind::ReloadLoop => {
                            sc.reload_loop.as_ref().or(sc.reload_start.as_ref())
                        }
                        ActionGestureKind::ReloadEnd => sc.reload_end.as_ref(),
                    };
                    if let Some(seq) = seq_opt {
                        let dur = seq.duration_secs.max(0.03);
                        if seq.is_looping {
                            if elapsed < dur * 1.35 || anim_state.is_healing_beam {
                                let cycle = wrap01(elapsed * seq.cps);
                                seq.apply(
                                    cycle,
                                    1.0,
                                    anim_state.time_secs,
                                    anim_state.move_x,
                                    anim_state.move_y,
                                    aim_yaw_deg,
                                    aim_pitch_deg,
                                    &self.aim_matrices,
                                    local_pos,
                                    local_quat,
                                );
                                applied_action = true;
                            }
                        } else if elapsed < dur {
                            let cycle = (elapsed / dur).clamp(0.0, 1.0);
                            seq.apply(
                                cycle,
                                1.0,
                                anim_state.time_secs,
                                anim_state.move_x,
                                anim_state.move_y,
                                aim_yaw_deg,
                                aim_pitch_deg,
                                &self.aim_matrices,
                                local_pos,
                                local_quat,
                            );
                            applied_action = true;
                        }
                    }
                }
            }
            // Continuous Medic healing beam (`AttackStand_SECONDARY` loops while beam is active)
            if !applied_action
                && anim_state.is_healing_beam
                && anim_state.stance == WeaponStance::Secondary
            {
                if let Some(seq) = sc.attack_stand.as_ref() {
                    let cycle = wrap01(anim_state.time_secs * seq.cps);
                    seq.apply(
                        cycle,
                        1.0,
                        anim_state.time_secs,
                        anim_state.move_x,
                        anim_state.move_y,
                        aim_yaw_deg,
                        aim_pitch_deg,
                        &self.aim_matrices,
                        local_pos,
                        local_quat,
                    );
                }
            }

            // 2. `GESTURE_SLOT_JUMP`: Scout double-jump kick/spin & all-class jump-land knee bend
            if let Some((jkind, elapsed)) = anim_state.jump_gesture {
                if elapsed >= 0.0 {
                    let seq_opt: Option<&OverlaySeq> = match jkind {
                        JumpGestureKind::DoubleJump => self.double_jump.as_ref(),
                        JumpGestureKind::JumpLand => sc.jump_land.as_ref(),
                    };
                    if let Some(seq) = seq_opt {
                        let dur = seq.duration_secs.max(0.03);
                        if elapsed < dur {
                            let cycle = (elapsed / dur).clamp(0.0, 1.0);
                            seq.apply(
                                cycle,
                                1.0,
                                anim_state.time_secs,
                                anim_state.move_x,
                                anim_state.move_y,
                                aim_yaw_deg,
                                aim_pitch_deg,
                                &self.aim_matrices,
                                local_pos,
                                local_quat,
                            );
                        }
                    }
                }
            }

            // Fused global bone hierarchy + GPU skinning emit using compact SoA arrays
            // and direct spare-capacity writes (zero per-bone push/capacity branches!).
            out_globals.clear();
            out_globals.reserve(nb);
            out_gpu_mats.reserve(nb);
            let parents = &self.bone_parents;
            let p2b = &self.pose_to_bone;
            if applied_aim {
                let g_base = out_globals.as_mut_ptr();
                let gpu_start = out_gpu_mats.len();
                let gpu_base = unsafe { out_gpu_mats.as_mut_ptr().add(gpu_start) };
                for i in 0..nb {
                    // SAFETY: `i < nb <= local_quat.len(), local_pos.len(), parents.len(), p2b.len()`.
                    let local_m = unsafe {
                        quat_pos_to_mat3x4(*local_quat.get_unchecked(i), *local_pos.get_unchecked(i))
                    };
                    let par = unsafe { *parents.get_unchecked(i) };
                    let g = if par >= 0 && (par as usize) < i {
                        // SAFETY: `par < i`, so `g_base[par]` was written in an earlier iteration.
                        mul_mat3x4(unsafe { *g_base.add(par as usize) }, local_m)
                    } else {
                        local_m
                    };
                    unsafe {
                        g_base.add(i).write(g);
                        gpu_base.add(i).write(mul_mat3x4(g, *p2b.get_unchecked(i)));
                    }
                }
                // SAFETY: all `0..nb` elements of `out_globals` and `gpu_start..gpu_start+nb` of `out_gpu_mats` were written.
                unsafe {
                    out_globals.set_len(nb);
                    out_gpu_mats.set_len(gpu_start + nb);
                }
            } else {
                let g_base = out_globals.as_mut_ptr();
                for i in 0..nb {
                    let local_m = unsafe {
                        quat_pos_to_mat3x4(*local_quat.get_unchecked(i), *local_pos.get_unchecked(i))
                    };
                    let par = unsafe { *parents.get_unchecked(i) };
                    let g = if par >= 0 && (par as usize) < i {
                        mul_mat3x4(unsafe { *g_base.add(par as usize) }, local_m)
                    } else {
                        local_m
                    };
                    unsafe { g_base.add(i).write(g) };
                }
                unsafe { out_globals.set_len(nb) };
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
                let gpu_start = out_gpu_mats.len();
                let gpu_base = unsafe { out_gpu_mats.as_mut_ptr().add(gpu_start) };
                for i in 0..nb {
                    unsafe {
                        gpu_base
                            .add(i)
                            .write(mul_mat3x4(*out_globals.get_unchecked(i), *p2b.get_unchecked(i)));
                    }
                }
                unsafe { out_gpu_mats.set_len(gpu_start + nb) };
            }
        });

        let weapon_r = self.weapon_bone_idx.map(|wi| out_globals[wi]);
        let weapon_l = self.weapon_bone_l_idx.map(|wi| out_globals[wi]);
        (bone_offset, weapon_r, weapon_l)
    }
}

/// Pre-resolve child bone indices into a parent skeleton's `bone_name_to_idx` map (`-1` = unmatched).
pub fn build_bonemerge_table(
    parent_name_to_idx: &FxHashMap<String, usize>,
    child_bones: &[MdlBone],
) -> Vec<i16> {
    child_bones
        .iter()
        .map(|cb| {
            lookup_bone_idx(parent_name_to_idx, &cb.name)
                .map(|i| i as i16)
                .unwrap_or(-1)
        })
        .collect()
}

/// Precompute static bind-pose 3×4 matrices (`quat_pos_to_mat3x4(b.quat, b.pos)`) for child bones.
pub fn build_child_local_binds(child_bones: &[MdlBone]) -> Vec<[[f32; 4]; 3]> {
    child_bones
        .iter()
        .map(|cb| quat_pos_to_mat3x4(cb.quat, cb.pos))
        .collect()
}

/// Zero-hash-lookup, zero-stack-zero-fill `EF_BONEMERGE` solver using pre-resolved `parent_map`
/// (`build_bonemerge_table`) and precomputed `local_binds` (`build_child_local_binds`).
#[allow(clippy::too_many_arguments)]
pub fn bonemerge_onto_skeleton_mapped(
    parent_globals: &[[[f32; 4]; 3]],
    parent_map: &[i16],
    fallback_parent_bone: Option<usize>,
    child_bones: &[MdlBone],
    local_binds: &[[[f32; 4]; 3]],
    barrel_bone_idx: Option<usize>,
    max_bone_mats: usize,
    barrel_angle_rad: f32,
    attachment: Option<&MdlAttachment>,
    out_gpu_mats: &mut Vec<[[f32; 4]; 3]>,
) -> Option<(BoneMergeResult, Option<[[f32; 4]; 3]>)> {
    let nb = child_bones.len();
    if nb == 0 || parent_globals.is_empty() {
        return None;
    }

    // Fast path: 1-bone cosmetic or weapon (0 GPU bone slots, 0 hash lookups!)
    if nb == 1 {
        let cb = &child_bones[0];
        let mapped = parent_map.first().copied().unwrap_or(-1);
        let p_idx = if mapped >= 0 {
            mapped as usize
        } else {
            fallback_parent_bone?
        };
        let pg = *parent_globals.get(p_idx)?;
        let local_m = mul_mat3x4(pg, cb.pose_to_bone);
        let att_m = attachment.map(|att| mul_mat3x4(pg, att.local));
        return Some((BoneMergeResult::Rigid(local_m), att_m));
    }

    if out_gpu_mats.len() + nb > max_bone_mats {
        return None;
    }

    let spin_barrel = barrel_angle_rad.abs() > 1e-5 && barrel_bone_idx.is_some();
    let barrel_q_rot = if spin_barrel {
        let (s, c) = (barrel_angle_rad * 0.5).sin_cos();
        [0.0, 0.0, s, c]
    } else {
        [0.0, 0.0, 0.0, 1.0]
    };
    let fb_mat = fallback_parent_bone.and_then(|idx| parent_globals.get(idx).copied());

    let mut matched_any = false;
    if nb <= MAX_STACK_BONES {
        // Sound MaybeUninit stack buffer: avoids 6 KB stack zero-fill every wearable/weapon!
        let mut cg: [std::mem::MaybeUninit<[[f32; 4]; 3]>; MAX_STACK_BONES] =
            [const { std::mem::MaybeUninit::uninit() }; MAX_STACK_BONES];
        for (i, cb) in child_bones.iter().enumerate() {
            let mapped = parent_map.get(i).copied().unwrap_or(-1);
            let mat = if mapped >= 0 {
                if let Some(&pg) = parent_globals.get(mapped as usize) {
                    matched_any = true;
                    pg
                } else {
                    IDENTITY_3X4
                }
            } else if cb.parent >= 0 && (cb.parent as usize) < i {
                // SAFETY: `cb.parent < i`, so `cg[cb.parent]` was initialized in an earlier iteration.
                let par_m = unsafe { cg[cb.parent as usize].assume_init() };
                let local_bind = if spin_barrel && barrel_bone_idx == Some(i) {
                    quat_pos_to_mat3x4(quat_mult(cb.quat, barrel_q_rot), cb.pos)
                } else {
                    local_binds[i]
                };
                mul_mat3x4(par_m, local_bind)
            } else if let Some(fb) = fb_mat {
                matched_any = true;
                fb
            } else {
                IDENTITY_3X4
            };
            cg[i].write(mat);
        }
        if !matched_any {
            return None;
        }
        let att_m = attachment.map(|att| {
            let bi = att.bone_idx.min(nb - 1);
            // SAFETY: all `0..nb` entries were written above.
            let gm = unsafe { cg[bi].assume_init() };
            mul_mat3x4(gm, att.local)
        });
        let bone_offset = out_gpu_mats.len() as u32;
        out_gpu_mats.reserve(nb);
        let gpu_start = out_gpu_mats.len();
        let gpu_base = unsafe { out_gpu_mats.as_mut_ptr().add(gpu_start) };
        for (i, cb) in child_bones.iter().enumerate() {
            // SAFETY: all `0..nb` entries were written above and `out_gpu_mats` reserved `nb`.
            unsafe {
                let gm = cg.get_unchecked(i).assume_init();
                gpu_base.add(i).write(mul_mat3x4(gm, cb.pose_to_bone));
            }
        }
        unsafe { out_gpu_mats.set_len(gpu_start + nb) };
        Some((BoneMergeResult::Skinned(bone_offset), att_m))
    } else {
        let mut c_globals = Vec::with_capacity(nb);
        for (i, cb) in child_bones.iter().enumerate() {
            let mapped = parent_map.get(i).copied().unwrap_or(-1);
            let mat = if mapped >= 0 {
                if let Some(&pg) = parent_globals.get(mapped as usize) {
                    matched_any = true;
                    pg
                } else {
                    IDENTITY_3X4
                }
            } else if cb.parent >= 0 && (cb.parent as usize) < i {
                let local_bind = if spin_barrel && barrel_bone_idx == Some(i) {
                    quat_pos_to_mat3x4(quat_mult(cb.quat, barrel_q_rot), cb.pos)
                } else {
                    local_binds[i]
                };
                mul_mat3x4(c_globals[cb.parent as usize], local_bind)
            } else if let Some(fb) = fb_mat {
                matched_any = true;
                fb
            } else {
                IDENTITY_3X4
            };
            c_globals.push(mat);
        }
        if !matched_any {
            return None;
        }
        let att_m = attachment.map(|att| {
            let bi = att.bone_idx.min(nb - 1);
            mul_mat3x4(c_globals[bi], att.local)
        });
        let bone_offset = out_gpu_mats.len() as u32;
        out_gpu_mats.reserve(nb);
        for (i, cb) in child_bones.iter().enumerate() {
            out_gpu_mats.push(mul_mat3x4(c_globals[i], cb.pose_to_bone));
        }
        Some((BoneMergeResult::Skinned(bone_offset), att_m))
    }
}

#[inline]
fn lookup_bone_idx(parent_name_to_idx: &FxHashMap<String, usize>, name: &str) -> Option<usize> {
    if name.bytes().all(|b| !b.is_ascii_uppercase()) {
        parent_name_to_idx.get(name).copied()
    } else {
        parent_name_to_idx.get(&name.to_ascii_lowercase()).copied()
    }
}

/// True Valve `EF_BONEMERGE` solver (`C_BaseAnimating::BuildTransformations`) for hats,
/// multi-bone coats/capes/shields, third-person weapons, and first-person POV viewmodel weapons!
///
/// Matches each child bone by lowercase name against `parent_name_to_idx`; unmatched child bones
/// (e.g. hat jigglebones or extra weapon parts) inherit smoothly from their local parent bone!
pub fn bonemerge_onto_skeleton(
    parent_globals: &[[[f32; 4]; 3]],
    parent_name_to_idx: &FxHashMap<String, usize>,
    fallback_parent_bone: Option<usize>,
    child_bones: &[MdlBone],
    max_bone_mats: usize,
    out_gpu_mats: &mut Vec<[[f32; 4]; 3]>,
) -> Option<BoneMergeResult> {
    bonemerge_onto_skeleton_with_att(
        parent_globals,
        parent_name_to_idx,
        fallback_parent_bone,
        child_bones,
        max_bone_mats,
        0.0,
        None,
        out_gpu_mats,
    )
    .map(|(r, _)| r)
}

/// Valve `EF_BONEMERGE` solver with optional procedural Minigun `"barrel"` Z-axis spin
/// (`CTFMinigun::StandardBlendingRules` & `ViewModelAttachmentBlending`, `tf_weapon_minigun.cpp:1089,1356`).
pub fn bonemerge_onto_skeleton_ex(
    parent_globals: &[[[f32; 4]; 3]],
    parent_name_to_idx: &FxHashMap<String, usize>,
    fallback_parent_bone: Option<usize>,
    child_bones: &[MdlBone],
    max_bone_mats: usize,
    barrel_angle_rad: f32,
    out_gpu_mats: &mut Vec<[[f32; 4]; 3]>,
) -> Option<BoneMergeResult> {
    bonemerge_onto_skeleton_with_att(
        parent_globals,
        parent_name_to_idx,
        fallback_parent_bone,
        child_bones,
        max_bone_mats,
        barrel_angle_rad,
        None,
        out_gpu_mats,
    )
    .map(|(r, _)| r)
}

/// Same as `bonemerge_onto_skeleton_ex`, and optionally evaluates a StudioMDL attachment
/// (e.g. `"muzzle"`) in parent-local space directly from the already-computed `c_globals`
/// (zero heap allocations, zero redundant skeleton walks or hash lookups!).
#[allow(clippy::too_many_arguments)]
pub fn bonemerge_onto_skeleton_with_att(
    parent_globals: &[[[f32; 4]; 3]],
    parent_name_to_idx: &FxHashMap<String, usize>,
    fallback_parent_bone: Option<usize>,
    child_bones: &[MdlBone],
    max_bone_mats: usize,
    barrel_angle_rad: f32,
    attachment: Option<&MdlAttachment>,
    out_gpu_mats: &mut Vec<[[f32; 4]; 3]>,
) -> Option<(BoneMergeResult, Option<[[f32; 4]; 3]>)> {
    if child_bones.is_empty() || parent_globals.is_empty() {
        return None;
    }

    // Fast path: 1-bone cosmetic or weapon (most hats & weapons!) uses 0 GPU SSBO bone slots!
    if child_bones.len() == 1 {
        let cb = &child_bones[0];
        let p_idx = lookup_bone_idx(parent_name_to_idx, &cb.name).or(fallback_parent_bone)?;
        let pg = *parent_globals.get(p_idx)?;
        let local_m = mul_mat3x4(pg, cb.pose_to_bone);
        let att_m = attachment.map(|att| mul_mat3x4(pg, att.local));
        return Some((BoneMergeResult::Rigid(local_m), att_m));
    }

    // Multi-bone wearable or multi-bone weapon (coats, capes, shields, spinning minigun barrel)
    let nb = child_bones.len();
    if out_gpu_mats.len() + nb > max_bone_mats {
        return None;
    }
    let mut cg_stack = [IDENTITY_3X4; MAX_STACK_BONES];
    let mut cg_heap = Vec::new();
    let c_globals: &mut [[[f32; 4]; 3]] = if nb <= MAX_STACK_BONES {
        &mut cg_stack[..nb]
    } else {
        cg_heap.resize(nb, IDENTITY_3X4);
        &mut cg_heap
    };
    let mut matched_any = false;
    let spin_barrel = barrel_angle_rad.abs() > 1e-5;
    let barrel_q_rot = if spin_barrel {
        let (s, c) = (barrel_angle_rad * 0.5).sin_cos();
        [0.0, 0.0, s, c]
    } else {
        [0.0, 0.0, 0.0, 1.0]
    };
    let fb_mat = fallback_parent_bone.and_then(|idx| parent_globals.get(idx).copied());
    for (i, cb) in child_bones.iter().enumerate() {
        if let Some(pi) = lookup_bone_idx(parent_name_to_idx, &cb.name) {
            if let Some(&pg) = parent_globals.get(pi) {
                c_globals[i] = pg;
                matched_any = true;
                continue;
            }
        }
        if cb.parent >= 0 && (cb.parent as usize) < i {
            let local_q = if spin_barrel && cb.name.eq_ignore_ascii_case("barrel") {
                quat_mult(cb.quat, barrel_q_rot)
            } else {
                cb.quat
            };
            let local_bind = quat_pos_to_mat3x4(local_q, cb.pos);
            c_globals[i] = mul_mat3x4(c_globals[cb.parent as usize], local_bind);
        } else if let Some(fb) = fb_mat {
            c_globals[i] = fb;
            matched_any = true;
        }
    }
    if !matched_any {
        return None;
    }
    let att_m = attachment.map(|att| {
        let bi = att.bone_idx.min(nb - 1);
        mul_mat3x4(c_globals[bi], att.local)
    });
    let bone_offset = out_gpu_mats.len() as u32;
    out_gpu_mats.reserve(nb);
    for (i, cb) in child_bones.iter().enumerate() {
        out_gpu_mats.push(mul_mat3x4(c_globals[i], cb.pose_to_bone));
    }
    Some((BoneMergeResult::Skinned(bone_offset), att_m))
}

/// Evaluate the exact world-space 3×4 transform of a StudioMDL attachment (e.g., `"muzzle"`)
/// on a bone-merged weapon (`ConcatTransforms(GetBone(iBone), pattachment.local, world)`).
/// Walks only the ancestor chain of `att.bone_idx` with zero heap allocations!
pub fn eval_bonemerged_attachment(
    world_parent_3x4: [[f32; 4]; 3],
    parent_globals: &[[[f32; 4]; 3]],
    parent_name_to_idx: &FxHashMap<String, usize>,
    fallback_parent_bone: Option<usize>,
    child_bones: &[MdlBone],
    att: &MdlAttachment,
) -> Option<[[f32; 4]; 3]> {
    if child_bones.is_empty() || parent_globals.is_empty() {
        return None;
    }
    // Collect ancestor chain from `att.bone_idx` up to the first matched parent bone or root
    let mut chain = [0usize; 16];
    let mut chain_len = 0usize;
    let mut cur = att.bone_idx.min(child_bones.len() - 1);
    let mut base_mat: Option<[[f32; 4]; 3]> = None;

    for _ in 0..chain.len() {
        let cb = &child_bones[cur];
        if let Some(pi) = lookup_bone_idx(parent_name_to_idx, &cb.name) {
            if let Some(&pg) = parent_globals.get(pi) {
                base_mat = Some(pg);
                break;
            }
        }
        chain[chain_len] = cur;
        chain_len += 1;
        if cb.parent >= 0 && (cb.parent as usize) < cur {
            cur = cb.parent as usize;
        } else {
            break;
        }
    }

    let mut bone_global = match base_mat {
        Some(m) => m,
        None => {
            // Root bone binds directly to `fallback_parent_bone` (matching `bonemerge_onto_skeleton`)
            chain_len = chain_len.saturating_sub(1);
            *fallback_parent_bone.and_then(|idx| parent_globals.get(idx))?
        }
    };
    for k in (0..chain_len).rev() {
        let cb = &child_bones[chain[k]];
        let local_bind = quat_pos_to_mat3x4(cb.quat, cb.pos);
        bone_global = mul_mat3x4(bone_global, local_bind);
    }
    let att_parent = mul_mat3x4(bone_global, att.local);
    Some(mul_mat3x4(world_parent_3x4, att_parent))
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

        let mut bone_name_to_idx: FxHashMap<String, usize> =
            FxHashMap::with_capacity_and_hasher(mesh_bones.len(), Default::default());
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
    /// Uses `elapsed_secs` (reset on `m_nAnimationParity`) for one-shot sequences and
    /// `loop_elapsed_secs` (reset only when `m_nSequence` changes) for `STUDIO_LOOPING` sequences
    /// so Heavy's `m_spool_idle` / `m_fire` never freeze when `SendWeaponAnim` re-fires every tick.
    pub fn evaluate_sequence(
        &self,
        sequence: u16,
        elapsed_secs: f32,
        loop_elapsed_secs: f32,
        playback_rate: f32,
        out_gpu_mats: &mut Vec<[[f32; 4]; 3]>,
        out_globals: &mut Vec<[[f32; 4]; 3]>,
    ) -> u32 {
        let nb = self.mesh_bones.len();
        let bone_offset = out_gpu_mats.len() as u32;
        let clip = self.seq_clips.get(&sequence).unwrap_or(&self.fallback_idle);

        let total_frames = clip.num_frames.max(1);
        let rate = playback_rate.clamp(0.1, 4.0);
        let eff_elapsed = if clip.looping {
            loop_elapsed_secs
        } else {
            elapsed_secs
        };
        let raw_f = eff_elapsed.max(0.0) * clip.fps * rate;
        let (f0, f1, frac) = if total_frames <= 1 {
            (0usize, 0usize, 0.0f32)
        } else if clip.looping {
            // SMD looping clips store the wrap frame at `num_frames - 1` (matches Valve `CalcAnimation`)
            let span = (total_frames - 1) as f32;
            let wrapped = raw_f.rem_euclid(span);
            let i0 = (wrapped.floor() as usize).min(total_frames - 2);
            let i1 = i0 + 1;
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
        out_globals.reserve(nb);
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
            let g = if par >= 0 && (par as usize) < i {
                mul_mat3x4(out_globals[par as usize], local_m)
            } else {
                local_m
            };
            out_globals.push(g);
        }

        out_gpu_mats.reserve(nb);
        for i in 0..nb {
            out_gpu_mats.push(mul_mat3x4(out_globals[i], self.mesh_bones[i].pose_to_bone));
        }

        bone_offset
    }
}

/// Decoded `mstudioposeparamdesc_t` for dynamic props (`aim_pitch`, `aim_yaw`, `direction`, etc.).
#[derive(Debug, Clone, Copy)]
pub struct PropPoseParam {
    pub start: f32,
    pub end: f32,
    pub loop_span: f32,
}

/// Compiled `mstudioautolayer_t` entry attached to a `PropSeq` (e.g. `layer_aim_yaw`, `layer_aim_pitch`).
#[derive(Debug, Clone, Copy)]
pub struct PropAutoLayer {
    /// Virtual sequence index inside `PropAnimSet::sequences`.
    pub target_seq: u16,
    /// Shared virtual pose parameter index when `STUDIO_AL_POSE` is set (`-1` if unused).
    pub pose_idx: i16,
    pub flags: i32,
    pub start: f32,
    pub peak: f32,
    pub tail: f32,
    pub end: f32,
}

/// One decoded StudioMDL sequence for a dynamic map/gameplay prop (`CDynamicProp`,
/// `CBaseAnimating`, `CObjectSentrygun`, `CObjectDispenser`, `CObjectTeleporter`, etc.).
///
/// Supports single clips, 1D/2D pose-parameter blend grids (`layer_aim_yaw` 5x1,
/// `layer_aim_pitch` 3x1, `layer_direction` 5x1), `STUDIO_DELTA`/`STUDIO_POST` additive
/// layers with per-bone `weightlist`s, sequence `AutoLayer`s, and `STUDIO_AUTOPLAY`.
#[derive(Debug, Clone)]
pub struct PropSeq {
    pub flags: i32,
    pub groupsize: [usize; 2],
    /// Shared virtual pose parameter indices (`-1` if unused) for axis 0 and axis 1.
    pub param_idx: [i32; 2],
    pub param_start: [f32; 2],
    pub param_end: [f32; 2],
    /// Explicit pose keys for axis 0 (`len == g0` when present).
    pub pose_keys_0: Vec<f32>,
    /// Explicit pose keys for axis 1 (`len == g1` when present).
    pub pose_keys_1: Vec<f32>,
    /// Shared pose parameter index for `STUDIO_CYCLEPOSE` (`-1` if unused).
    pub cycle_pose_idx: i32,
    /// Decoded clips in `i1 * g0 + i0` layout matching Valve `mstudioseqdesc_t::anim(i0, i1)`.
    pub clips: Vec<AnimClip>,
    /// Optional per-mesh-bone weightlist (`None` means all bones have weight `1.0`).
    pub bone_weights: Option<Vec<f32>>,
    /// Compact list of `(bone_idx, weight)` when `bone_weights.is_some()` (skips zero-weight bones).
    pub active_bones: Vec<(u16, f32)>,
    /// Sequence autolayers evaluated via Valve `AddSequenceLayers`.
    pub autolayers: Vec<PropAutoLayer>,
    /// Precomputed GPU skinning matrices for frame 0 of non-delta, non-grid, no-autolayer poses
    /// (O(1) slice copy when 1-frame or clamped at `base_cycle == 0.0`).
    pub static_gpu_mats: Option<Vec<[[f32; 4]; 3]>>,
    /// Precomputed GPU skinning matrices for the final frame (`num_frames - 1`) of clamped
    /// multi-frame sequences (e.g. open spawn doors & resupply lockers at `base_cycle == 1.0`).
    pub static_gpu_mats_end: Option<Vec<[[f32; 4]; 3]>>,
}

impl PropSeq {
    #[inline]
    fn clip_at(&self, i0: usize, i1: usize) -> &AnimClip {
        let g0 = self.groupsize[0].max(1);
        let g1 = self.groupsize[1].max(1);
        let idx = (i1.min(g1 - 1) * g0 + i0.min(g0 - 1)).min(self.clips.len() - 1);
        &self.clips[idx]
    }

    #[inline]
    fn primary_clip(&self) -> &AnimClip {
        &self.clips[0]
    }
}

/// Complete StudioMDL virtual sequence & pose-parameter table for an animated dynamic prop
/// (`door_slide_large_dynamic`, `resupply_locker`, `cappoint_hologram`, Engineer sentries,
/// dispensers, teleporters, sappers, etc.).
#[derive(Debug, Clone)]
pub struct PropAnimSet {
    pub mesh_bones: Vec<MdlBone>,
    /// Merged virtual pose parameters (`virtualmodel_t::AppendPoseParameters`).
    pub pose_params: Vec<PropPoseParam>,
    /// Virtual sequences indexed by Valve `m_nSequence` (`None` for forward-declared overrides).
    pub sequences: Vec<Option<PropSeq>>,
    /// Virtual sequence indices with `STUDIO_AUTOPLAY` set.
    pub autoplay_seqs: Vec<u16>,
    /// Default fallback non-delta sequence index (typically `0`, e.g. `idle` / `idle_off` / `ref`).
    pub default_seq: usize,
}

/// Load-time pose classification for a dynamic prop `.mdl`:
/// - `Identity`: `$staticprop` or single 1-frame identity pose (zero runtime skinning).
/// - `StaticBake`: single 1-frame non-identity pose -> pre-bake into vertices at load time.
/// - `Animated`: multi-sequence, multi-frame, pose-driven, or layered prop -> runtime GPU skinning.
#[derive(Debug, Clone)]
pub enum PropPose {
    Identity,
    StaticBake(Vec<[[f32; 4]; 3]>),
    Animated(PropAnimSet),
}

fn compute_frame_skins(mesh_bones: &[MdlBone], clip: &AnimClip, frame: usize) -> Vec<[[f32; 4]; 3]> {
    let nb = mesh_bones.len();
    let f = frame.min(clip.num_frames.saturating_sub(1));
    let fbase = f * clip.num_bones;
    let mut globals = vec![IDENTITY_3X4; nb];
    let mut skins = vec![IDENTITY_3X4; nb];
    for i in 0..nb {
        let lpos = clip.pos.get(fbase + i).copied().unwrap_or(mesh_bones[i].pos);
        let lquat = clip.quat.get(fbase + i).copied().unwrap_or(mesh_bones[i].quat);
        let local_m = quat_pos_to_mat3x4(lquat, lpos);
        let par = mesh_bones[i].parent;
        globals[i] = if par >= 0 && (par as usize) < i {
            mul_mat3x4(globals[par as usize], local_m)
        } else {
            local_m
        };
        skins[i] = mul_mat3x4(globals[i], mesh_bones[i].pose_to_bone);
    }
    skins
}

fn compute_frame0_skins(mesh_bones: &[MdlBone], clip: &AnimClip) -> Vec<[[f32; 4]; 3]> {
    compute_frame_skins(mesh_bones, clip, 0)
}

fn is_identity_skin(skins: &[[[f32; 4]; 3]]) -> bool {
    for m in skins {
        for r in 0..3 {
            for c in 0..4 {
                let target = if r == c { 1.0 } else { 0.0 };
                if (m[r][c] - target).abs() > 1e-3 {
                    return false;
                }
            }
        }
    }
    true
}

fn make_fallback_prop_clip(mesh_bones: &[MdlBone], is_delta: bool) -> AnimClip {
    let nb = mesh_bones.len();
    if is_delta {
        AnimClip {
            fps: 30.0,
            num_frames: 1,
            num_bones: nb,
            looping: false,
            pos: vec![[0.0; 3]; nb].into(),
            quat: vec![[0.0, 0.0, 0.0, 1.0]; nb].into(),
        }
    } else {
        AnimClip {
            fps: 30.0,
            num_frames: 1,
            num_bones: nb,
            looping: false,
            pos: mesh_bones.iter().map(|b| b.pos).collect::<Vec<_>>().into(),
            quat: mesh_bones.iter().map(|b| b.quat).collect::<Vec<_>>().into(),
        }
    }
}

impl PropAnimSet {
    /// Load and classify the full StudioMDL virtual sequence, `$includemodel`, pose-parameter,
    /// and autolayer table for a dynamic prop `.mdl`.
    ///
    /// Mirrors Valve's `virtualmodel_t::AppendModels` + `AppendSequences` + `AppendPoseParameters`
    /// (`studio_virtualmodel.cpp`), so models with `$includemodel` (e.g. `sentry1_heavy.mdl` ->
    /// `sentry1_animations.mdl`), pose-parameter aim layers (`sentry1..3.mdl`, `teleporter_light.mdl`),
    /// and server overlay gestures (`fire`, `fire_empty`, `fire_rocket`) match live TF2 bit-for-bit.
    pub fn load_pose(assets: &AssetStore, mdl_path: &str, mesh_bones: Vec<MdlBone>) -> PropPose {
        if mesh_bones.is_empty() {
            return PropPose::Identity;
        }
        let norm = mdl_path
            .replace('\\', "/")
            .trim_start_matches('/')
            .to_ascii_lowercase();
        let Some(root_mdl) = assets.read_file(&norm) else {
            return PropPose::Identity;
        };
        if root_mdl.len() < 244 || &root_mdl[0..4] != b"IDST" {
            return PropPose::Identity;
        }
        let hdr_flags = i32_le(&root_mdl, 152) as u32;
        let root_num_seq = i32_le(&root_mdl, 188).max(0) as usize;
        let root_num_inc = if root_mdl.len() >= 344 {
            i32_le(&root_mdl, 336).max(0).min(16) as usize
        } else {
            0
        };
        if (hdr_flags & STUDIOHDR_FLAGS_STATIC_PROP) != 0
            && root_num_seq <= 1
            && root_num_inc == 0
            && mesh_bones.len() <= 1
        {
            return PropPose::Identity;
        }
        if root_num_seq == 0 && root_num_inc == 0 {
            return PropPose::Identity;
        }

        // Gather group 0 + transitive `$includemodel` files (`virtualmodel_t::AppendModels`)
        let mut group_mdls: Vec<Vec<u8>> = vec![root_mdl];
        let mut visited: HashSet<String> = HashSet::new();
        visited.insert(norm);
        let mut g_scan = 0usize;
        while g_scan < group_mdls.len() && group_mdls.len() < 16 {
            let inc_paths: Vec<String> = {
                let m = &group_mdls[g_scan];
                if m.len() < 344 {
                    Vec::new()
                } else {
                    let n_inc = i32_le(m, 336).max(0).min(16) as usize;
                    let inc_idx = i32_le(m, 340).max(0) as usize;
                    let mut out = Vec::with_capacity(n_inc);
                    for i in 0..n_inc {
                        let io = inc_idx + i * 8;
                        if io + 8 > m.len() {
                            break;
                        }
                        let name_rel = i32_le(m, io + 4);
                        if let Some(p) = read_cstr_rel(m, io, name_rel) {
                            let np = p
                                .replace('\\', "/")
                                .trim_start_matches('/')
                                .to_ascii_lowercase();
                            if !np.is_empty() {
                                out.push(np);
                            }
                        }
                    }
                    out
                }
            };
            g_scan += 1;
            for ip in inc_paths {
                if group_mdls.len() >= 16 || !visited.insert(ip.clone()) {
                    continue;
                }
                if let Some(bytes) = assets.read_file(&ip) {
                    if bytes.len() >= 244 && &bytes[0..4] == b"IDST" {
                        group_mdls.push(bytes);
                    }
                }
            }
        }

        // Parse per-group bones and map mesh bones -> group anim bones by name
        let mut group_abones: Vec<Vec<MdlBone>> = Vec::with_capacity(group_mdls.len());
        let mut group_m2a: Vec<Vec<Option<usize>>> = Vec::with_capacity(group_mdls.len());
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
            group_abones.push(abones);
            group_m2a.push(m2a);
        }

        // Exact Valve `virtualmodel_t::AppendPoseParameters`
        let mut pose_params: Vec<PropPoseParam> = Vec::new();
        let mut pose_names: Vec<String> = Vec::new();
        let mut master_pose: Vec<Vec<usize>> = Vec::with_capacity(group_mdls.len());
        for mdl in &group_mdls {
            let num_check = pose_params.len();
            let (num_pp, pp_idx) = if mdl.len() >= 308 {
                (
                    i32_le(mdl, 300).clamp(0, 64) as usize,
                    i32_le(mdl, 304).max(0) as usize,
                )
            } else {
                (0, 0)
            };
            let mut mp = Vec::with_capacity(num_pp);
            for j in 0..num_pp {
                let po = pp_idx + j * MSTUDIO_POSEPARAM_SIZE;
                if po + MSTUDIO_POSEPARAM_SIZE > mdl.len() {
                    break;
                }
                let name_rel = i32_le(mdl, po);
                let pname = read_cstr_rel(mdl, po, name_rel)
                    .unwrap_or_default()
                    .to_ascii_lowercase();
                let start = f32_le(mdl, po + 8);
                let end = f32_le(mdl, po + 12);
                let loop_span = f32_le(mdl, po + 16);
                let mut found = None;
                for (k, existing) in pose_names.iter().enumerate().take(num_check) {
                    if *existing == pname {
                        found = Some(k);
                        break;
                    }
                }
                let shared_idx = if let Some(k) = found {
                    let s = pose_params[k].start.min(start).min(pose_params[k].end).min(end);
                    let e = pose_params[k].end.max(end).max(pose_params[k].start).max(start);
                    pose_params[k].start = s;
                    pose_params[k].end = e;
                    if pose_params[k].loop_span == 0.0 && loop_span != 0.0 {
                        pose_params[k].loop_span = loop_span;
                    }
                    k
                } else {
                    let k = pose_params.len();
                    pose_names.push(pname);
                    pose_params.push(PropPoseParam {
                        start,
                        end,
                        loop_span,
                    });
                    k
                };
                mp.push(shared_idx);
            }
            master_pose.push(mp);
        }

        // Exact Valve `virtualmodel_t::AppendSequences`
        #[derive(Clone)]
        struct VirtSeq {
            name_lower: String,
            group: usize,
            local_seq_idx: usize,
            flags: i32,
        }
        let mut vseqs: Vec<VirtSeq> = Vec::with_capacity(64);
        let mut master_seq: Vec<Vec<usize>> = Vec::with_capacity(group_mdls.len());
        for (g, mdl) in group_mdls.iter().enumerate() {
            let num_check = vseqs.len();
            let num_seq = i32_le(mdl, 188).max(0) as usize;
            let seq_idx = i32_le(mdl, 192).max(0) as usize;
            let mut ms = Vec::with_capacity(num_seq);
            for j in 0..num_seq {
                let so = seq_idx + j * MSTUDIO_SEQDESC_SIZE;
                if so + MSTUDIO_SEQDESC_SIZE > mdl.len() {
                    break;
                }
                let lbl_off = i32_le(mdl, so + 4);
                let name_lower = read_cstr_rel(mdl, so, lbl_off)
                    .unwrap_or_default()
                    .to_ascii_lowercase();
                let flags = i32_le(mdl, so + 12);
                let mut k = num_check;
                for (ci, existing) in vseqs.iter().enumerate().take(num_check) {
                    if existing.name_lower == name_lower {
                        k = ci;
                        break;
                    }
                }
                if k == num_check {
                    k = vseqs.len();
                    vseqs.push(VirtSeq {
                        name_lower,
                        group: g,
                        local_seq_idx: j,
                        flags,
                    });
                } else if (vseqs[k].flags & STUDIO_OVERRIDE) != 0 {
                    vseqs[k] = VirtSeq {
                        name_lower,
                        group: g,
                        local_seq_idx: j,
                        flags,
                    };
                }
                ms.push(k);
            }
            master_seq.push(ms);
        }

        let cap = vseqs.len().min(128);
        let mut sequences: Vec<Option<PropSeq>> = Vec::with_capacity(cap);
        let mut autoplay_seqs: Vec<u16> = Vec::new();
        let mut non_empty_count = 0usize;
        let mut any_multiframe = false;
        let mut any_autolayers = false;
        let mut any_delta_seqs = false;
        let mut default_seq: Option<usize> = None;

        for (vi, vs) in vseqs.iter().enumerate().take(cap) {
            if (vs.flags & STUDIO_OVERRIDE) != 0 {
                sequences.push(None);
                continue;
            }
            let mdl = &group_mdls[vs.group];
            let abones = &group_abones[vs.group];
            let m2a = &group_m2a[vs.group];
            let seq_idx_base = i32_le(mdl, 192).max(0) as usize;
            let so = seq_idx_base + vs.local_seq_idx * MSTUDIO_SEQDESC_SIZE;
            if so + MSTUDIO_SEQDESC_SIZE > mdl.len() {
                sequences.push(None);
                continue;
            }
            let sflags = i32_le(mdl, so + 12);
            let is_delta = (sflags & STUDIO_DELTA) != 0;
            let anim_idx_off = i32_le(mdl, so + 60);
            let g0 = i32_le(mdl, so + 68).clamp(1, 16) as usize;
            let g1 = i32_le(mdl, so + 72).clamp(1, 16) as usize;
            let local_p0 = i32_le(mdl, so + 76);
            let local_p1 = i32_le(mdl, so + 80);
            let ps0 = f32_le(mdl, so + 84);
            let ps1 = f32_le(mdl, so + 88);
            let pe0 = f32_le(mdl, so + 92);
            let pe1 = f32_le(mdl, so + 96);
            let local_cycle_pose = i32_le(mdl, so + 180);

            let map_pose = |lp: i32| -> i32 {
                if lp >= 0 {
                    master_pose[vs.group]
                        .get(lp as usize)
                        .map(|&v| v as i32)
                        .unwrap_or(-1)
                } else {
                    -1
                }
            };
            let param_idx = [map_pose(local_p0), map_pose(local_p1)];
            let cycle_pose_idx = map_pose(local_cycle_pose);

            let total_cells = g0.saturating_mul(g1);
            let Some(table_off) = checked_rel(so, anim_idx_off, mdl.len(), total_cells * 2) else {
                sequences.push(None);
                continue;
            };
            let mut clips = Vec::with_capacity(total_cells);
            let mut any_decoded = false;
            for k in 0..total_cells {
                let aid = i16_le(mdl, table_off + k * 2);
                let clip_opt = if aid >= 0 {
                    decode_anim_clip_ex(mdl, abones, &mesh_bones, m2a, aid as usize, is_delta)
                } else {
                    None
                };
                let mut clip = match clip_opt {
                    Some(c) => {
                        any_decoded = true;
                        c
                    }
                    None => make_fallback_prop_clip(&mesh_bones, is_delta),
                };
                if (sflags & STUDIO_LOOPING) != 0 {
                    clip.looping = true;
                }
                if clip.num_frames > 1 {
                    any_multiframe = true;
                }
                clips.push(clip);
            }
            if !any_decoded {
                sequences.push(None);
                continue;
            }

            // Explicit pose keys (`mstudioseqdesc_t::pPoseKey(iParam, iAnim)`)
            let pk_rel = i32_le(mdl, so + 160);
            let mut pose_keys_0 = Vec::new();
            let mut pose_keys_1 = Vec::new();
            if pk_rel != 0 {
                if g0 > 1 {
                    if let Some(pk_base) = checked_rel(so, pk_rel, mdl.len(), g0 * 4) {
                        pose_keys_0 = (0..g0).map(|k| f32_le(mdl, pk_base + k * 4)).collect();
                    }
                }
                if g1 > 1 {
                    if let Some(pk_base) = checked_rel(so, pk_rel, mdl.len(), (g0 + g1) * 4) {
                        pose_keys_1 = (0..g1)
                            .map(|k| f32_le(mdl, pk_base + (g0 + k) * 4))
                            .collect();
                    }
                }
            }

            // Per-bone weightlist mapped through `m2a` (`bone_setup.cpp:1423`)
            let wl_rel = i32_le(mdl, so + 156);
            let bone_weights = if wl_rel != 0 && !abones.is_empty() {
                checked_rel(so, wl_rel, mdl.len(), abones.len() * 4).and_then(|wl_base| {
                    let mut weights = Vec::with_capacity(mesh_bones.len());
                    let mut any_non_one = false;
                    for &ai_opt in m2a {
                        let w = match ai_opt {
                            Some(ai) => f32_le(mdl, wl_base + ai * 4).clamp(0.0, 1.0),
                            None => 0.0,
                        };
                        if (w - 1.0).abs() > 1e-4 {
                            any_non_one = true;
                        }
                        weights.push(w);
                    }
                    if any_non_one { Some(weights) } else { None }
                })
            } else {
                None
            };

            // Sequence autolayers (`mstudioautolayer_t`)
            let num_al = i32_le(mdl, so + 148).clamp(0, 32) as usize;
            let al_rel = i32_le(mdl, so + 152);
            let mut autolayers = Vec::new();
            if num_al > 0 && al_rel != 0 {
                if let Some(al_base) =
                    checked_rel(so, al_rel, mdl.len(), num_al * MSTUDIO_AUTOLAYER_SIZE)
                {
                    for k in 0..num_al {
                        let ao = al_base + k * MSTUDIO_AUTOLAYER_SIZE;
                        let local_seq = i16_le(mdl, ao);
                        let local_pose = i16_le(mdl, ao + 2);
                        let al_flags = i32_le(mdl, ao + 4);
                        let start = f32_le(mdl, ao + 8);
                        let peak = f32_le(mdl, ao + 12);
                        let tail = f32_le(mdl, ao + 16);
                        let end = f32_le(mdl, ao + 20);
                        if local_seq < 0 {
                            continue;
                        }
                        let Some(&vtarget) = master_seq[vs.group].get(local_seq as usize) else {
                            continue;
                        };
                        if vtarget == vi || vtarget >= cap {
                            continue;
                        }
                        let mapped_pose = if (al_flags & STUDIO_AL_POSE) != 0 && local_pose >= 0 {
                            master_pose[vs.group]
                                .get(local_pose as usize)
                                .map(|&p| p as i16)
                                .unwrap_or(-1)
                        } else {
                            -1
                        };
                        autolayers.push(PropAutoLayer {
                            target_seq: vtarget as u16,
                            pose_idx: mapped_pose,
                            flags: al_flags,
                            start,
                            peak,
                            tail,
                            end,
                        });
                    }
                }
            }
            if !autolayers.is_empty() {
                any_autolayers = true;
            }
            if is_delta {
                any_delta_seqs = true;
            }
            if (sflags & STUDIO_AUTOPLAY) != 0 {
                autoplay_seqs.push(vi as u16);
            }

            let active_bones: Vec<(u16, f32)> = match &bone_weights {
                Some(ws) => ws
                    .iter()
                    .enumerate()
                    .filter(|&(_, &w)| w > 1e-5)
                    .map(|(i, &w)| (i as u16, w))
                    .collect(),
                None => Vec::new(),
            };

            let can_static_cache = !is_delta
                && (sflags & (STUDIO_REALTIME | STUDIO_CYCLEPOSE | STUDIO_AUTOPLAY)) == 0
                && g0 == 1
                && g1 == 1
                && autolayers.is_empty()
                && bone_weights.is_none();
            let static_gpu_mats = if can_static_cache {
                Some(compute_frame_skins(&mesh_bones, &clips[0], 0))
            } else {
                None
            };
            let static_gpu_mats_end = if can_static_cache && clips[0].num_frames > 1 {
                Some(compute_frame_skins(&mesh_bones, &clips[0], clips[0].num_frames - 1))
            } else {
                None
            };

            if !is_delta && default_seq.is_none() {
                default_seq = Some(vi);
            }
            non_empty_count += 1;
            sequences.push(Some(PropSeq {
                flags: sflags,
                groupsize: [g0, g1],
                param_idx,
                param_start: [ps0, ps1],
                param_end: [pe0, pe1],
                pose_keys_0,
                pose_keys_1,
                cycle_pose_idx,
                clips,
                bone_weights,
                active_bones,
                autolayers,
                static_gpu_mats,
                static_gpu_mats_end,
            }));
        }

        let Some(def_idx) = default_seq else {
            return PropPose::Identity;
        };

        // Single constant 1-frame pose with no pose params, autolayers, delta seqs, or autoplay ->
        // bake directly into vertices at load time (0 per-frame GPU skinning cost)!
        if non_empty_count == 1
            && !any_multiframe
            && pose_params.is_empty()
            && !any_autolayers
            && !any_delta_seqs
            && autoplay_seqs.is_empty()
        {
            if let Some(Some(sc)) = sequences.get(def_idx) {
                let skins = compute_frame0_skins(&mesh_bones, sc.primary_clip());
                return if is_identity_skin(&skins) {
                    PropPose::Identity
                } else {
                    PropPose::StaticBake(skins)
                };
            }
        }

        PropPose::Animated(Self {
            mesh_bones,
            pose_params,
            sequences,
            autoplay_seqs,
            default_seq: def_idx,
        })
    }

    /// Exact Valve `Studio_LocalPoseParameter` (`bone_setup.cpp:1682-1765`) for a `PropSeq` axis.
    #[inline]
    fn eval_local_pose(&self, seq: &PropSeq, axis: usize, pose_params: &[f32; 4]) -> (usize, f32) {
        let g = seq.groupsize[axis];
        if g <= 1 {
            return (0, 0.0);
        }
        let pi = seq.param_idx[axis];
        if pi < 0 {
            return (0, 0.0);
        }
        let Some(pp) = self.pose_params.get(pi as usize) else {
            return (0, 0.0);
        };
        let raw = pose_params
            .get(pi as usize)
            .copied()
            .unwrap_or(0.0)
            .clamp(0.0, 1.0);
        let keys = if axis == 0 {
            &seq.pose_keys_0
        } else {
            &seq.pose_keys_1
        };
        if keys.len() >= 2 {
            let val = raw * (pp.end - pp.start) + pp.start;
            eval_pose_key(keys, val)
        } else {
            let span = pp.end - pp.start;
            let s = if span.abs() > 1e-6 {
                let ls = (seq.param_start[axis] - pp.start) / span;
                let le = (seq.param_end[axis] - pp.start) / span;
                let ld = le - ls;
                if ld.abs() > 1e-6 {
                    ((raw - ls) / ld).clamp(0.0, 1.0)
                } else {
                    0.0
                }
            } else {
                raw
            };
            if g > 2 {
                let scaled = s * (g - 1) as f32;
                let idx = (scaled as usize).min(g - 2);
                (idx, (scaled - idx as f32).clamp(0.0, 1.0))
            } else {
                (0, s)
            }
        }
    }

    /// Exact Valve `CalcPoseSingle` + `SlerpBones` + `AddSequenceLayers` (`bone_setup.cpp`).
    #[allow(clippy::too_many_arguments)]
    fn accumulate_pose(
        &self,
        seq_idx: usize,
        cycle: f32,
        fl_weight: f32,
        pose_params: &[f32; 4],
        time_secs: f32,
        dst_pos: &mut [[f32; 3]],
        dst_quat: &mut [[f32; 4]],
        depth: u8,
    ) {
        if depth > 4 || fl_weight <= 1e-4 {
            return;
        }
        let Some(Some(seq)) = self.sequences.get(seq_idx) else {
            return;
        };
        let nb = self.mesh_bones.len();
        let (i0, s0) = self.eval_local_pose(seq, 0, pose_params);
        let (i1, s1) = self.eval_local_pose(seq, 1, pose_params);
        let wrap = (seq.flags & STUDIO_LOOPING) != 0;
        let eff_cycle = if (seq.flags & STUDIO_REALTIME) != 0 {
            let c0 = seq.clip_at(i0, i1);
            let span = (c0.num_frames.saturating_sub(1)).max(1) as f32;
            wrap01(time_secs * c0.fps / span)
        } else if (seq.flags & STUDIO_CYCLEPOSE) != 0 {
            if seq.cycle_pose_idx >= 0 {
                pose_params
                    .get(seq.cycle_pose_idx as usize)
                    .copied()
                    .unwrap_or(0.0)
                    .clamp(0.0, 1.0)
            } else {
                0.0
            }
        } else if wrap {
            wrap01(cycle)
        } else {
            cycle.clamp(0.0, 1.0)
        };

        // 1. Valve `CalcPoseSingle` (fused in-register 1D/2D pose blend with zero 10.5 KiB stack fills!)
        let eval_pose_into = |out_p: &mut [[f32; 3]], out_q: &mut [[f32; 4]]| {
            if s0 < 0.001 {
                if s1 < 0.001 {
                    seq.clip_at(i0, i1).sample_inner(eff_cycle, wrap, out_p, out_q);
                } else if s1 > 0.999 {
                    seq.clip_at(i0, i1 + 1).sample_inner(eff_cycle, wrap, out_p, out_q);
                } else {
                    let ca = seq.clip_at(i0, i1);
                    let cb = seq.clip_at(i0, i1 + 1);
                    let (a0, a1, af) = ca.frame_bases(eff_cycle, wrap);
                    let (b0, b1, bf) = cb.frame_bases(eff_cycle, wrap);
                    let n = nb.min(ca.num_bones).min(cb.num_bones);
                    for i in 0..n {
                        let (pa, qa) = ca.sample_bone_at(a0, a1, af, i);
                        let (pb, qb) = cb.sample_bone_at(b0, b1, bf, i);
                        out_p[i] = lerp3(pa, pb, s1);
                        out_q[i] = slerp_quat(qa, qb, s1);
                    }
                }
            } else if s0 > 0.999 {
                if s1 < 0.001 {
                    seq.clip_at(i0 + 1, i1).sample_inner(eff_cycle, wrap, out_p, out_q);
                } else if s1 > 0.999 {
                    seq.clip_at(i0 + 1, i1 + 1)
                        .sample_inner(eff_cycle, wrap, out_p, out_q);
                } else {
                    let ca = seq.clip_at(i0 + 1, i1);
                    let cb = seq.clip_at(i0 + 1, i1 + 1);
                    let (a0, a1, af) = ca.frame_bases(eff_cycle, wrap);
                    let (b0, b1, bf) = cb.frame_bases(eff_cycle, wrap);
                    let n = nb.min(ca.num_bones).min(cb.num_bones);
                    for i in 0..n {
                        let (pa, qa) = ca.sample_bone_at(a0, a1, af, i);
                        let (pb, qb) = cb.sample_bone_at(b0, b1, bf, i);
                        out_p[i] = lerp3(pa, pb, s1);
                        out_q[i] = slerp_quat(qa, qb, s1);
                    }
                }
            } else if s1 < 0.001 {
                let ca = seq.clip_at(i0, i1);
                let cb = seq.clip_at(i0 + 1, i1);
                let (a0, a1, af) = ca.frame_bases(eff_cycle, wrap);
                let (b0, b1, bf) = cb.frame_bases(eff_cycle, wrap);
                let n = nb.min(ca.num_bones).min(cb.num_bones);
                for i in 0..n {
                    let (pa, qa) = ca.sample_bone_at(a0, a1, af, i);
                    let (pb, qb) = cb.sample_bone_at(b0, b1, bf, i);
                    out_p[i] = lerp3(pa, pb, s0);
                    out_q[i] = slerp_quat(qa, qb, s0);
                }
            } else if s1 > 0.999 {
                let ca = seq.clip_at(i0, i1 + 1);
                let cb = seq.clip_at(i0 + 1, i1 + 1);
                let (a0, a1, af) = ca.frame_bases(eff_cycle, wrap);
                let (b0, b1, bf) = cb.frame_bases(eff_cycle, wrap);
                let n = nb.min(ca.num_bones).min(cb.num_bones);
                for i in 0..n {
                    let (pa, qa) = ca.sample_bone_at(a0, a1, af, i);
                    let (pb, qb) = cb.sample_bone_at(b0, b1, bf, i);
                    out_p[i] = lerp3(pa, pb, s0);
                    out_q[i] = slerp_quat(qa, qb, s0);
                }
            } else {
                let c00 = seq.clip_at(i0, i1);
                let c10 = seq.clip_at(i0 + 1, i1);
                let c01 = seq.clip_at(i0, i1 + 1);
                let c11 = seq.clip_at(i0 + 1, i1 + 1);
                let (b00_0, b00_1, f00) = c00.frame_bases(eff_cycle, wrap);
                let (b10_0, b10_1, f10) = c10.frame_bases(eff_cycle, wrap);
                let (b01_0, b01_1, f01) = c01.frame_bases(eff_cycle, wrap);
                let (b11_0, b11_1, f11) = c11.frame_bases(eff_cycle, wrap);
                let n = nb
                    .min(c00.num_bones)
                    .min(c10.num_bones)
                    .min(c01.num_bones)
                    .min(c11.num_bones);
                for i in 0..n {
                    let (p00, q00) = c00.sample_bone_at(b00_0, b00_1, f00, i);
                    let (p10, q10) = c10.sample_bone_at(b10_0, b10_1, f10, i);
                    let pr0 = lerp3(p00, p10, s0);
                    let qr0 = slerp_quat(q00, q10, s0);
                    let (p01, q01) = c01.sample_bone_at(b01_0, b01_1, f01, i);
                    let (p11, q11) = c11.sample_bone_at(b11_0, b11_1, f11, i);
                    let pr1 = lerp3(p01, p11, s0);
                    let qr1 = slerp_quat(q01, q11, s0);
                    out_p[i] = lerp3(pr0, pr1, s1);
                    out_q[i] = slerp_quat(qr0, qr1, s1);
                }
            }
        };

        // 2. Valve `SlerpBones`: direct zero-scratch write into `dst` for full-weight base sequences!
        let is_delta = (seq.flags & STUDIO_DELTA) != 0;
        let is_post = (seq.flags & STUDIO_POST) != 0;
        if !is_delta
            && seq.active_bones.is_empty()
            && seq.bone_weights.is_none()
            && fl_weight >= 0.9999
        {
            eval_pose_into(dst_pos, dst_quat);
        } else {
            with_pose_scratch(nb, |p1, q1| {
                eval_pose_into(p1, q1);
                if is_delta {
                    if !seq.active_bones.is_empty() {
                        for &(bi, bw) in &seq.active_bones {
                            let i = bi as usize;
                            if i >= nb {
                                continue;
                            }
                            let s2 = fl_weight * bw;
                            if s2 <= 1e-5 {
                                continue;
                            }
                            dst_quat[i] = if is_post {
                                quat_ma(dst_quat[i], s2, q1[i])
                            } else {
                                quat_sm(s2, q1[i], dst_quat[i])
                            };
                            dst_pos[i][0] += p1[i][0] * s2;
                            dst_pos[i][1] += p1[i][1] * s2;
                            dst_pos[i][2] += p1[i][2] * s2;
                        }
                    } else if seq.bone_weights.is_none() {
                        let s2 = fl_weight;
                        for i in 0..nb {
                            dst_quat[i] = if is_post {
                                quat_ma(dst_quat[i], s2, q1[i])
                            } else {
                                quat_sm(s2, q1[i], dst_quat[i])
                            };
                            dst_pos[i][0] += p1[i][0] * s2;
                            dst_pos[i][1] += p1[i][1] * s2;
                            dst_pos[i][2] += p1[i][2] * s2;
                        }
                    } else if let Some(ref ws) = seq.bone_weights {
                        for i in 0..nb {
                            let s2 = fl_weight * ws.get(i).copied().unwrap_or(0.0);
                            if s2 <= 1e-5 {
                                continue;
                            }
                            dst_quat[i] = if is_post {
                                quat_ma(dst_quat[i], s2, q1[i])
                            } else {
                                quat_sm(s2, q1[i], dst_quat[i])
                            };
                            dst_pos[i][0] += p1[i][0] * s2;
                            dst_pos[i][1] += p1[i][1] * s2;
                            dst_pos[i][2] += p1[i][2] * s2;
                        }
                    }
                } else if !seq.active_bones.is_empty() {
                    for &(bi, bw) in &seq.active_bones {
                        let i = bi as usize;
                        if i >= nb {
                            continue;
                        }
                        let s2 = (fl_weight * bw).clamp(0.0, 1.0);
                        if s2 <= 1e-5 {
                            continue;
                        }
                        if s2 >= 0.9999 {
                            dst_pos[i] = p1[i];
                            dst_quat[i] = q1[i];
                        } else {
                            dst_pos[i] = lerp3(dst_pos[i], p1[i], s2);
                            dst_quat[i] = slerp_quat(dst_quat[i], q1[i], s2);
                        }
                    }
                } else if seq.bone_weights.is_none() {
                    let s2 = fl_weight.clamp(0.0, 1.0);
                    for i in 0..nb {
                        dst_pos[i] = lerp3(dst_pos[i], p1[i], s2);
                        dst_quat[i] = slerp_quat(dst_quat[i], q1[i], s2);
                    }
                } else if let Some(ref ws) = seq.bone_weights {
                    for i in 0..nb {
                        let s2 = (fl_weight * ws.get(i).copied().unwrap_or(0.0)).clamp(0.0, 1.0);
                        if s2 <= 1e-5 {
                            continue;
                        }
                        if s2 >= 0.9999 {
                            dst_pos[i] = p1[i];
                            dst_quat[i] = q1[i];
                        } else {
                            dst_pos[i] = lerp3(dst_pos[i], p1[i], s2);
                            dst_quat[i] = slerp_quat(dst_quat[i], q1[i], s2);
                        }
                    }
                }
            });
        }

        // 3. Valve `AddSequenceLayers` (e.g. Sentry `idle_off` -> `layer_aim_yaw` + `layer_aim_pitch`,
        //    Teleporter `running` -> `layer_direction`)
        for al in &seq.autolayers {
            if (al.flags & STUDIO_AL_LOCAL) != 0 {
                continue;
            }
            let mut layer_cycle = eff_cycle;
            let mut layer_weight = fl_weight;
            if al.start != al.end {
                let index = if (al.flags & STUDIO_AL_POSE) != 0 {
                    if al.pose_idx >= 0 {
                        if let Some(pp) = self.pose_params.get(al.pose_idx as usize) {
                            let raw = pose_params
                                .get(al.pose_idx as usize)
                                .copied()
                                .unwrap_or(0.0)
                                .clamp(0.0, 1.0);
                            raw * (pp.end - pp.start) + pp.start
                        } else {
                            0.0
                        }
                    } else {
                        0.0
                    }
                } else {
                    eff_cycle
                };
                if index < al.start || index >= al.end {
                    continue;
                }
                let mut s = 1.0f32;
                if index < al.peak && al.start != al.peak {
                    s = (index - al.start) / (al.peak - al.start);
                } else if index > al.tail && al.end != al.tail {
                    s = (al.end - index) / (al.end - al.tail);
                }
                if (al.flags & STUDIO_AL_SPLINE) != 0 {
                    s = s * s * (3.0 - 2.0 * s);
                }
                if (al.flags & STUDIO_AL_XFADE) != 0 && index > al.tail {
                    let denom = 1.0 - fl_weight + s * fl_weight;
                    layer_weight = if denom > 1e-5 { (s * fl_weight) / denom } else { 0.0 };
                } else if (al.flags & STUDIO_AL_NOBLEND) != 0 {
                    layer_weight = s;
                } else {
                    layer_weight = fl_weight * s;
                }
                if (al.flags & STUDIO_AL_POSE) == 0 {
                    layer_cycle = (eff_cycle - al.start) / (al.end - al.start);
                }
            }
            self.accumulate_pose(
                al.target_seq as usize,
                layer_cycle,
                layer_weight,
                pose_params,
                time_secs,
                dst_pos,
                dst_quat,
                depth + 1,
            );
        }
    }

    /// Evaluate GPU skinning matrices for a live `DynamicPropSnapshot` into `out_gpu_mats`.
    /// Returns the starting `bone_offset` inside `out_gpu_mats`.
    #[allow(clippy::too_many_arguments)]
    pub fn evaluate(
        &self,
        sequence: u16,
        seq_start_tick: i32,
        playback_rate: f32,
        server_cycle: f32,
        client_side_anim: bool,
        pose_params: &[f32; 4],
        overlays: &[PropAnimOverlay],
        cur_tick_f: f64,
        tick_interval: f64,
        time_secs: f32,
        out_gpu_mats: &mut Vec<[[f32; 4]; 3]>,
    ) -> u32 {
        let nb = self.mesh_bones.len();
        if nb == 0 {
            return u32::MAX;
        }
        let seq_idx = if self
            .sequences
            .get(sequence as usize)
            .and_then(|s| s.as_ref())
            .is_some()
        {
            sequence as usize
        } else {
            self.default_seq
        };
        let Some(Some(sc)) = self.sequences.get(seq_idx) else {
            return u32::MAX;
        };

        let has_active_overlays = overlays.iter().any(|o| o.is_active());
        let clip = sc.primary_clip();

        // O(1) memcpy fast path for 1-frame poses with no autolayers, overlays, or autoplay!
        if !has_active_overlays && self.autoplay_seqs.is_empty() && clip.num_frames <= 1 {
            if let Some(ref mats) = sc.static_gpu_mats {
                let bone_offset = out_gpu_mats.len() as u32;
                out_gpu_mats.extend_from_slice(mats);
                return bone_offset;
            }
        }

        let span = (clip.num_frames.saturating_sub(1)).max(1) as f32;
        let base_cycle = if client_side_anim {
            if clip.looping {
                if playback_rate.abs() < 1e-4 {
                    wrap01(server_cycle)
                } else {
                    let base_t = if seq_start_tick > 0 {
                        ((cur_tick_f - seq_start_tick as f64) * tick_interval) as f32
                    } else {
                        time_secs
                    };
                    wrap01(base_t * playback_rate * clip.fps / span)
                }
            } else if playback_rate.abs() < 1e-4 {
                server_cycle.clamp(0.0, 1.0)
            } else {
                let elapsed =
                    ((cur_tick_f - seq_start_tick as f64) * tick_interval).max(0.0) as f32;
                if playback_rate > 0.0 {
                    (elapsed * playback_rate * clip.fps / span).clamp(0.0, 1.0)
                } else {
                    (1.0 + elapsed * playback_rate * clip.fps / span).clamp(0.0, 1.0)
                }
            }
        } else if clip.looping {
            wrap01(server_cycle)
        } else {
            server_cycle.clamp(0.0, 1.0)
        };

        // O(1) memcpy fast path for idle/clamped multi-frame sequences (closed/open spawn doors,
        // resupply lockers, resting props sitting at `base_cycle == 0.0` or `1.0`)!
        if !has_active_overlays && self.autoplay_seqs.is_empty() {
            if base_cycle <= 1e-5 {
                if let Some(ref mats) = sc.static_gpu_mats {
                    let bone_offset = out_gpu_mats.len() as u32;
                    out_gpu_mats.extend_from_slice(mats);
                    return bone_offset;
                }
            } else if base_cycle >= 1.0 - 1e-5 {
                if let Some(ref mats) = sc.static_gpu_mats_end {
                    let bone_offset = out_gpu_mats.len() as u32;
                    out_gpu_mats.extend_from_slice(mats);
                    return bone_offset;
                }
            }
        }

        let bone_offset = out_gpu_mats.len() as u32;
        with_pose_scratch(nb, |lpos, lquat| {
            // 1. Valve `InitPose` (skip when base sequence unconditionally overwrites all `nb` bones!)
            let base_overwrites_all = (sc.flags & STUDIO_DELTA) == 0
                && sc.active_bones.is_empty()
                && sc.bone_weights.is_none()
                && sc.clips.iter().all(|c| c.num_bones >= nb);
            if !base_overwrites_all {
                for i in 0..nb {
                    lpos[i] = self.mesh_bones[i].pos;
                    lquat[i] = self.mesh_bones[i].quat;
                }
            }

            // 2. Base sequence + its AutoLayers (`layer_aim_yaw`, `layer_aim_pitch`, `layer_direction`)
            self.accumulate_pose(
                seq_idx,
                base_cycle,
                1.0,
                pose_params,
                time_secs,
                lpos,
                lquat,
                0,
            );

            // 3. Server-driven `DT_BaseAnimatingOverlay` layers sorted by `m_nOrder`
            //    (e.g. Sentry `fire`, `fire_empty`, `fire_rocket`)
            if has_active_overlays {
                let mut active = [PropAnimOverlay::INACTIVE; 4];
                let mut count = 0usize;
                for &ov in overlays {
                    if ov.is_active() && count < 4 {
                        active[count] = ov;
                        count += 1;
                    }
                }
                for i in 1..count {
                    let mut j = i;
                    while j > 0 && active[j].order < active[j - 1].order {
                        active.swap(j, j - 1);
                        j -= 1;
                    }
                }
                for ov in &active[..count] {
                    self.accumulate_pose(
                        ov.sequence as usize,
                        ov.cycle,
                        ov.weight,
                        pose_params,
                        time_secs,
                        lpos,
                        lquat,
                        0,
                    );
                }
            }

            // 4. `STUDIO_AUTOPLAY` sequences (e.g. Breadmonster sapper idle wiggle)
            for &ap_seq in &self.autoplay_seqs {
                if let Some(Some(aps)) = self.sequences.get(ap_seq as usize) {
                    let c0 = aps.primary_clip();
                    let ap_span = (c0.num_frames.saturating_sub(1)).max(1) as f32;
                    let ap_cycle = wrap01(time_secs * c0.fps / ap_span);
                    self.accumulate_pose(
                        ap_seq as usize,
                        ap_cycle,
                        1.0,
                        pose_params,
                        time_secs,
                        lpos,
                        lquat,
                        0,
                    );
                }
            }

            // 5. Bone hierarchy -> GPU skinning matrices (`global[b] * pose_to_bone[b]`)
            //    Uses sound MaybeUninit stack buffer (eliminates 6 KB stack zero-fill per prop!).
            out_gpu_mats.reserve(nb);
            if nb <= MAX_STACK_BONES {
                let mut globals: [std::mem::MaybeUninit<[[f32; 4]; 3]>; MAX_STACK_BONES] =
                    [const { std::mem::MaybeUninit::uninit() }; MAX_STACK_BONES];
                for i in 0..nb {
                    let local_m = quat_pos_to_mat3x4(lquat[i], lpos[i]);
                    let par = self.mesh_bones[i].parent;
                    let g = if par >= 0 && (par as usize) < i {
                        // SAFETY: `par < i`, so `globals[par]` was written in an earlier iteration.
                        mul_mat3x4(unsafe { globals[par as usize].assume_init() }, local_m)
                    } else {
                        local_m
                    };
                    globals[i].write(g);
                    out_gpu_mats.push(mul_mat3x4(g, self.mesh_bones[i].pose_to_bone));
                }
            } else {
                let mut globals = Vec::with_capacity(nb);
                for i in 0..nb {
                    let local_m = quat_pos_to_mat3x4(lquat[i], lpos[i]);
                    let par = self.mesh_bones[i].parent;
                    let g = if par >= 0 && (par as usize) < i {
                        mul_mat3x4(globals[par as usize], local_m)
                    } else {
                        local_m
                    };
                    globals.push(g);
                    out_gpu_mats.push(mul_mat3x4(g, self.mesh_bones[i].pose_to_bone));
                }
            }
        });
        bone_offset
    }
}

// =============================================================================
// STUDIOMDL V48 SEQUENCE, AIM-MATRIX & ANIMATION RLE DECODER
// =============================================================================

#[derive(Clone, Copy)]
struct RawAutoLayer {
    seq_idx: usize,
    pose_idx: i16,
    flags: i32,
    start: f32,
    peak: f32,
    tail: f32,
    end: f32,
}

struct SeqMeta {
    label: String,
    flags: i32,
    groupsize: [usize; 2],
    param_idx: [i32; 2],
    param_start: [f32; 2],
    param_end: [f32; 2],
    anim_ids: Vec<usize>,
    aim_autolayers: Vec<RawAutoLayer>,
    raw_autolayers: Vec<RawAutoLayer>,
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

fn parse_seq_meta(
    mdl: &[u8],
    num_anim_bones: usize,
) -> (Vec<SeqMeta>, HashMap<String, usize>, HashMap<String, Vec<usize>>) {
    let num_seq = i32_le(mdl, 188).max(0) as usize;
    let seq_idx = i32_le(mdl, 192).max(0) as usize;

    // First pass: collect lowercase sequence labels and activity names
    let mut seq_names = Vec::with_capacity(num_seq);
    let mut by_name: HashMap<String, usize> = HashMap::with_capacity(num_seq);
    let mut by_act_weighted: HashMap<String, Vec<(i32, usize)>> = HashMap::with_capacity(num_seq);
    for i in 0..num_seq {
        let so = seq_idx + i * MSTUDIO_SEQDESC_SIZE;
        if so + MSTUDIO_SEQDESC_SIZE > mdl.len() {
            break;
        }
        let lbl_off = i32_le(mdl, so + 4);
        let act_off = i32_le(mdl, so + 8);
        let flags = i32_le(mdl, so + 12);
        let act_weight = i32_le(mdl, so + 20);
        let lname = read_cstr_rel(mdl, so, lbl_off)
            .unwrap_or_default()
            .to_ascii_lowercase();
        let aname = read_cstr_rel(mdl, so, act_off)
            .unwrap_or_default()
            .to_ascii_lowercase();
        if !lname.is_empty() {
            by_name.entry(lname.clone()).or_insert(i);
        }
        if !aname.is_empty() && (flags & STUDIO_OVERRIDE) == 0 {
            by_act_weighted
                .entry(aname)
                .or_default()
                .push((act_weight, i));
        }
        seq_names.push(lname);
    }

    let mut by_act: HashMap<String, Vec<usize>> = HashMap::with_capacity(by_act_weighted.len());
    for (k, mut v) in by_act_weighted {
        // Stable sort by descending `act_weight` (preserving MDL declaration order on ties)
        v.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        by_act.insert(k, v.into_iter().map(|(_, idx)| idx).collect());
    }

    // Second pass: parse full blend grid, pose keys, weightlists, and all autolayers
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

        // Parse aimmatrix autolayers AND all non-aimmatrix autolayers
        let num_al = i32_le(mdl, so + 148).clamp(0, 32) as usize;
        let al_rel = i32_le(mdl, so + 152);
        let mut aim_autolayers = Vec::new();
        let mut raw_autolayers = Vec::new();
        if num_al > 0 && al_rel != 0 {
            if let Some(al_base) = checked_rel(so, al_rel, mdl.len(), num_al * MSTUDIO_AUTOLAYER_SIZE)
            {
                for k in 0..num_al {
                    let ao = al_base + k * MSTUDIO_AUTOLAYER_SIZE;
                    let aseq = i16_le(mdl, ao);
                    let ipose = i16_le(mdl, ao + 2);
                    let al_flags = i32_le(mdl, ao + 4);
                    let start = f32_le(mdl, ao + 8);
                    let peak = f32_le(mdl, ao + 12);
                    let tail = f32_le(mdl, ao + 16);
                    let end = f32_le(mdl, ao + 20);
                    if aseq >= 0 {
                        let asi = aseq as usize;
                        if let Some(aname) = seq_names.get(asi) {
                            let raw_al = RawAutoLayer {
                                seq_idx: asi,
                                pose_idx: ipose,
                                flags: al_flags,
                                start,
                                peak,
                                tail,
                                end,
                            };
                            if aname.contains("aimmatrix") {
                                aim_autolayers.push(raw_al);
                            } else if (al_flags & STUDIO_AL_LOCAL) == 0 && asi != i {
                                raw_autolayers.push(raw_al);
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
            label: seq_names[i].clone(),
            flags,
            groupsize: [g0, g1],
            param_idx: [p0, p1],
            param_start: [ps0, ps1],
            param_end: [pe0, pe1],
            anim_ids,
            aim_autolayers,
            raw_autolayers,
            weightlist_off,
            posekey_off,
        });
    }

    (metas, by_name, by_act)
}

const MSTUDIO_MOVEMENT_SIZE: usize = 44;

/// Shared deduplicated decoder context for `AnimClip`, `AimMatrix`, and `OverlaySeq` during `ClassAnimSet::load`.
struct AnimDecodeCtx<'a> {
    mdl: &'a [u8],
    anim_bones: &'a [MdlBone],
    mesh_bones: &'a [MdlBone],
    mesh_to_anim: &'a [Option<usize>],
    pose_params: &'a [String],
    seq_metas: &'a [SeqMeta],
    aim_matrices: Vec<AimMatrix>,
    aim_cache: HashMap<usize, Option<usize>>,
    overlay_cache: HashMap<usize, Option<OverlaySeq>>,
    clip_cache: FxHashMap<(usize, bool), Option<AnimClip>>,
}

impl<'a> AnimDecodeCtx<'a> {
    fn get_or_decode_clip(&mut self, anim_id: usize, seq_is_delta: bool) -> Option<AnimClip> {
        let key = (anim_id, seq_is_delta);
        if let Some(cached) = self.clip_cache.get(&key) {
            return cached.clone();
        }
        let decoded = decode_anim_clip_ex(
            self.mdl,
            self.anim_bones,
            self.mesh_bones,
            self.mesh_to_anim,
            anim_id,
            seq_is_delta,
        );
        self.clip_cache.insert(key, decoded.clone());
        decoded
    }

    fn decode_loco_seq(&mut self, seq_idx: usize, fallback: &AnimClip) -> LocomotionClip {
        let Some(meta) = self.seq_metas.get(seq_idx) else {
            return LocomotionClip::Single(fallback.clone());
        };
        if meta.groupsize == [3, 3] && meta.anim_ids.len() >= 9 {
            let p0_is_move_x = meta.param_idx[0] >= 0
                && self
                    .pose_params
                    .get(meta.param_idx[0] as usize)
                    .map(|n| n.eq_ignore_ascii_case("move_x"))
                    .unwrap_or(false);
            let mut anim_ids = [0usize; 9];
            for r in 0..3 {
                for c in 0..3 {
                    let raw_idx = if p0_is_move_x { c * 3 + r } else { r * 3 + c };
                    anim_ids[r * 3 + c] = meta.anim_ids[raw_idx];
                }
            }
            let mut cells: Vec<AnimClip> = Vec::with_capacity(9);
            for aid in anim_ids {
                let clip = self
                    .get_or_decode_clip(aid, false)
                    .unwrap_or_else(|| fallback.clone());
                cells.push(clip);
            }
            if let Ok(arr) = <[AnimClip; 9]>::try_from(cells) {
                return LocomotionClip::Grid3x3(Box::new(arr));
            }
        }
        let aid = meta.anim_ids.first().copied().unwrap_or(0);
        let clip = self
            .get_or_decode_clip(aid, false)
            .unwrap_or_else(|| fallback.clone());
        LocomotionClip::Single(clip)
    }
    fn resolve_pose_param(&self, flags: i32, pose_idx: i16) -> AutoLayerPoseParam {
        if (flags & STUDIO_AL_POSE) != 0 && pose_idx >= 0 {
            match self
                .pose_params
                .get(pose_idx as usize)
                .map(|s| s.to_ascii_lowercase())
                .as_deref()
            {
                Some("move_x") => AutoLayerPoseParam::MoveX,
                Some("move_y") => AutoLayerPoseParam::MoveY,
                Some("body_yaw") => AutoLayerPoseParam::BodyYaw,
                Some("body_pitch") => AutoLayerPoseParam::BodyPitch,
                _ => AutoLayerPoseParam::None,
            }
        } else {
            AutoLayerPoseParam::None
        }
    }

    fn get_or_load_aim(&mut self, seq_idx: usize) -> Option<usize> {
        if let Some(&cached) = self.aim_cache.get(&seq_idx) {
            return cached;
        }
        let decoded = self.seq_metas.get(seq_idx).and_then(|meta| {
            decode_aim_matrix(
                self.mdl,
                self.anim_bones,
                self.mesh_bones,
                self.mesh_to_anim,
                self.pose_params,
                meta,
            )
        });
        let idx = decoded.map(|am| {
            let i = self.aim_matrices.len();
            self.aim_matrices.push(am);
            i
        });
        self.aim_cache.insert(seq_idx, idx);
        idx
    }

    fn compile_aim_autolayers(&mut self, seq_idx: usize) -> Vec<CompiledAimLayer> {
        let Some(meta) = self.seq_metas.get(seq_idx) else {
            return Vec::new();
        };
        let mut out = Vec::with_capacity(meta.aim_autolayers.len());
        for al in &meta.aim_autolayers {
            let Some(aim_idx) = self.get_or_load_aim(al.seq_idx) else {
                continue;
            };
            let pose_param = self.resolve_pose_param(al.flags, al.pose_idx);
            out.push(CompiledAimLayer {
                aim_idx,
                flags: al.flags,
                pose_param,
                start: al.start,
                peak: al.peak,
                tail: al.tail,
                end: al.end,
            });
        }
        out
    }

    fn get_or_load_overlay(&mut self, seq_idx: usize) -> Option<OverlaySeq> {
        if let Some(cached) = self.overlay_cache.get(&seq_idx) {
            return cached.clone();
        }
        let decoded = self.decode_overlay_seq(seq_idx, 0);
        self.overlay_cache.insert(seq_idx, decoded.clone());
        decoded
    }

    fn decode_seq_autolayers(&mut self, seq_idx: usize, depth: usize) -> Vec<CompiledAutoLayer> {
        if depth >= 2 {
            return Vec::new();
        }
        let Some(meta) = self.seq_metas.get(seq_idx) else {
            return Vec::new();
        };
        let mut out = Vec::new();
        for al in &meta.raw_autolayers {
            let Some(target) = self.decode_overlay_seq(al.seq_idx, depth + 1) else {
                continue;
            };
            let pose_param = self.resolve_pose_param(al.flags, al.pose_idx);
            out.push(CompiledAutoLayer {
                target,
                flags: al.flags,
                pose_param,
                start: al.start,
                peak: al.peak,
                tail: al.tail,
                end: al.end,
            });
        }
        out
    }

    fn decode_overlay_seq(&mut self, seq_idx: usize, depth: usize) -> Option<OverlaySeq> {
        let meta = self.seq_metas.get(seq_idx)?;
        if (meta.flags & STUDIO_OVERRIDE) != 0 {
            return None;
        }
        let aid = *meta.anim_ids.first()?;
        let num_anim = i32_le(self.mdl, 180).max(0) as usize;
        let anim_idx = i32_le(self.mdl, 184).max(0) as usize;
        if aid >= num_anim {
            return None;
        }
        let ao = anim_idx + aid * MSTUDIO_ANIMDESC_SIZE;
        if ao + MSTUDIO_ANIMDESC_SIZE > self.mdl.len() {
            return None;
        }

        let fps = f32_le(self.mdl, ao + 8).clamp(1.0, 120.0);
        let anim_flags = i32_le(self.mdl, ao + 12);
        let num_frames = (i32_le(self.mdl, ao + 16).max(1) as usize).min(240);
        let duration_secs = if num_frames <= 1 {
            0.05
        } else {
            ((num_frames - 1) as f32 / fps).max(0.03)
        };
        let cps = (1.0 / duration_secs).clamp(0.05, 30.0);

        let is_delta = (meta.flags & STUDIO_DELTA) != 0 || (anim_flags & STUDIO_DELTA) != 0;
        let is_post = (meta.flags & STUDIO_POST) != 0;
        let is_looping = (meta.flags & STUDIO_LOOPING) != 0 || (anim_flags & STUDIO_LOOPING) != 0;
        let is_realtime = (meta.flags & STUDIO_REALTIME) != 0;
        let is_all_zeros =
            (meta.flags & STUDIO_ALLZEROS) != 0 || (anim_flags & STUDIO_ALLZEROS) != 0;

        let clip = if is_all_zeros {
            None
        } else if meta.groupsize == [3, 3] && meta.anim_ids.len() >= 9 {
            // 3x3 directional gesture grid (e.g., Scout `jump_double_primary` `ACT_MP_DOUBLEJUMP`)
            let p0_is_move_x = meta.param_idx[0] >= 0
                && self
                    .pose_params
                    .get(meta.param_idx[0] as usize)
                    .map(|n| n.eq_ignore_ascii_case("move_x"))
                    .unwrap_or(false);
            let fallback = self.get_or_decode_clip(aid, is_delta);
            if let Some(fb) = fallback {
                let mut cell_aids = [0usize; 9];
                for r in 0..3 {
                    for c in 0..3 {
                        let raw_idx = if p0_is_move_x { c * 3 + r } else { r * 3 + c };
                        cell_aids[r * 3 + c] = meta.anim_ids[raw_idx];
                    }
                }
                let mut cells = Vec::with_capacity(9);
                for cell_aid in cell_aids {
                    let cell = self
                        .get_or_decode_clip(cell_aid, is_delta)
                        .unwrap_or_else(|| fb.clone());
                    cells.push(cell);
                }
                <[AnimClip; 9]>::try_from(cells)
                    .ok()
                    .map(|arr| LocomotionClip::Grid3x3(Box::new(arr)))
                    .or(Some(LocomotionClip::Single(fb)))
            } else {
                None
            }
        } else {
            self.get_or_decode_clip(aid, is_delta)
                .map(LocomotionClip::Single)
        };

        // Map per-bone sequence weightlist onto `mesh_bones` (empty fast-path if all 1.0)
        let mut bone_weights = Vec::new();
        if let Some(wl_off) = meta.weightlist_off {
            let nb = self.mesh_bones.len();
            let mut ws = vec![0.0f32; nb];
            let mut all_one = true;
            for (mi, ai_opt) in self.mesh_to_anim.iter().enumerate() {
                if let Some(ai) = *ai_opt {
                    if ai < self.anim_bones.len() && wl_off + (ai + 1) * 4 <= self.mdl.len() {
                        let w = f32_le(self.mdl, wl_off + ai * 4);
                        let cw = if w.is_finite() {
                            w.clamp(0.0, 1.0)
                        } else {
                            0.0
                        };
                        ws[mi] = cw;
                        if (cw - 1.0).abs() > 1e-4 {
                            all_one = false;
                        }
                    } else {
                        all_one = false;
                    }
                } else {
                    all_one = false;
                }
            }
            if !all_one {
                bone_weights = ws;
            }
        }

        let autolayers = self.decode_seq_autolayers(seq_idx, depth);
        let aim_autolayers = self.compile_aim_autolayers(seq_idx);

        if clip.is_none() && autolayers.is_empty() && aim_autolayers.is_empty() {
            return None;
        }

        Some(OverlaySeq {
            clip,
            cps,
            duration_secs,
            is_delta,
            is_post,
            is_looping,
            is_realtime,
            bone_weights,
            autolayers,
            aim_autolayers,
        })
    }
}

/// Read the mean authored ground speed (`mstudiomovement_t::v0`, HU/s) across a sequence's
/// directional cells (e.g., Heavy `PRIMARY_deployed_movement` = 72 HU/s, Sniper = 80 HU/s).
fn read_seq_avg_ground_speed(mdl: &[u8], meta: &SeqMeta) -> f32 {
    let num_anim = i32_le(mdl, 180).max(0) as usize;
    let anim_idx = i32_le(mdl, 184).max(0) as usize;
    let mut sum = 0.0f32;
    let mut count = 0u32;
    for &aid in &meta.anim_ids {
        if aid >= num_anim {
            continue;
        }
        let ao = anim_idx + aid * MSTUDIO_ANIMDESC_SIZE;
        if ao + MSTUDIO_ANIMDESC_SIZE > mdl.len() {
            continue;
        }
        let num_mov = i32_le(mdl, ao + 20).clamp(0, 16) as usize;
        let mov_rel = i32_le(mdl, ao + 24);
        if num_mov == 0 || mov_rel == 0 {
            continue;
        }
        let Some(mov_base) = checked_rel(ao, mov_rel, mdl.len(), num_mov * MSTUDIO_MOVEMENT_SIZE)
        else {
            continue;
        };
        let v0 = f32_le(mdl, mov_base + 8);
        if v0.is_finite() && v0 > 1.0 && v0 < 1000.0 {
            sum += v0;
            count += 1;
        }
    }
    if count > 0 {
        sum / count as f32
    } else {
        0.0
    }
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

    // Prune identity-delta bones and pack active bones into contiguous `[cell * n_active + k]` SoA!
    let mut active_bones: Vec<(u16, f32)> = Vec::new();
    let mut has_pos_delta = !is_delta;
    for (i, &w) in bone_weights.iter().enumerate() {
        if w <= 1e-5 {
            continue;
        }
        if is_delta {
            let mut any_pos = false;
            let mut any_rot = false;
            for c in &cells {
                let p = c.pos[i];
                let q = c.quat[i];
                if p[0] * p[0] + p[1] * p[1] + p[2] * p[2] > 1e-12 {
                    any_pos = true;
                }
                if q[0] * q[0] + q[1] * q[1] + q[2] * q[2] > 1e-10 {
                    any_rot = true;
                }
            }
            if !any_pos && !any_rot {
                continue;
            }
            if any_pos {
                has_pos_delta = true;
            }
        }
        active_bones.push((i as u16, w));
    }

    let na = active_bones.len();
    let mut packed_pos = Vec::with_capacity(if has_pos_delta || !is_delta {
        cells.len() * na
    } else {
        0
    });
    let mut packed_quat = Vec::with_capacity(cells.len() * na);
    for c in &cells {
        for &(bi, _) in &active_bones {
            let i = bi as usize;
            if has_pos_delta || !is_delta {
                packed_pos.push(c.pos[i]);
            }
            let mut q = c.quat[i];
            if is_delta && q[3] < 0.0 {
                q = [-q[0], -q[1], -q[2], -q[3]];
            }
            packed_quat.push(q);
        }
    }

    Some(AimMatrix {
        cols,
        rows,
        is_post,
        is_delta,
        has_pos_delta,
        yaw_keys,
        pitch_keys,
        bone_weights,
        active_bones,
        cells,
        packed_pos: packed_pos.into(),
        packed_quat: packed_quat.into(),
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
    decode_anim_clip_ex(mdl, anim_bones, mesh_bones, mesh_to_anim, anim_id, false)
}

fn decode_anim_clip_ex(
    mdl: &[u8],
    anim_bones: &[MdlBone],
    mesh_bones: &[MdlBone],
    mesh_to_anim: &[Option<usize>],
    anim_id: usize,
    seq_is_delta: bool,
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
    let is_delta = seq_is_delta || (anim_flags & STUDIO_DELTA) != 0;
    let all_zeros = (anim_flags & STUDIO_ALLZEROS) != 0;
    let num_frames = (i32_le(mdl, ao + 16).max(1) as usize).min(360);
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
            pos: out_pos.into(),
            quat: out_quat.into(),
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
    } else if anim_data_rel == 0 {
        if is_delta {
            return Some(AnimClip {
                fps,
                num_frames,
                num_bones: nb,
                looping,
                pos: vec![[0.0; 3]; num_frames * nb].into(),
                quat: vec![[0.0, 0.0, 0.0, 1.0]; num_frames * nb].into(),
            });
        }
        return None;
    } else {
        let start_off = checked_rel(ao, anim_data_rel, mdl.len(), 4)?;
        section_tables.push(walk_anim_tracks(mdl, start_off, anim_bones.len()));
    }

    let mut out_pos = vec![[0.0f32; 3]; num_frames * nb];
    let mut out_quat = vec![[0.0f32, 0.0, 0.0, 1.0]; num_frames * nb];

    // Inverted `(section, bone, frame)` decoding:
    // - Constant `RAWROT`/`RAWROT2`/`RAWPOS` decoded ONCE per section instead of `num_frames`x
    // - RLE `ANIMROT`/`ANIMPOS` decoded in a single O(sec_len) streaming pass instead of O(sec_len^2)
    // - Held RLE frames reuse previous `radian_euler_to_quat` (skips 3x `sin_cos`)!
    let mut rx_buf = [0.0f32; 360];
    let mut ry_buf = [0.0f32; 360];
    let mut rz_buf = [0.0f32; 360];
    let mut px_buf = [0.0f32; 360];
    let mut py_buf = [0.0f32; 360];
    let mut pz_buf = [0.0f32; 360];

    let num_secs = section_tables.len();
    for s in 0..num_secs {
        let f_start = if use_sections { s * sec_frames } else { 0 };
        let f_end = if use_sections {
            ((s + 1) * sec_frames).min(num_frames)
        } else {
            num_frames
        };
        let f_count = f_end.saturating_sub(f_start);
        if f_count == 0 {
            continue;
        }
        let track_offs = &section_tables[s];
        for (mi, mb) in mesh_bones.iter().enumerate() {
            if let Some(ai) = mesh_to_anim[mi] {
                let ab = &anim_bones[ai];
                if let Some(track_p) = track_offs[ai] {
                    let flags = mdl[track_p + 1];
                    let t_delta = (flags & STUDIO_ANIM_DELTA) != 0;
                    let mut dp = track_p + 4;

                    // 1. Rotation across `f_start..f_end`
                    if (flags & STUDIO_ANIM_RAWROT2) != 0 {
                        let q = if dp + 8 <= mdl.len() {
                            decode_quat64(mdl, dp)
                        } else {
                            ab.quat
                        };
                        dp += 8;
                        for lf in 0..f_count {
                            out_quat[(f_start + lf) * nb + mi] = q;
                        }
                    } else if (flags & STUDIO_ANIM_RAWROT) != 0 {
                        let q = if dp + 6 <= mdl.len() {
                            decode_quat48(mdl, dp)
                        } else {
                            ab.quat
                        };
                        dp += 6;
                        for lf in 0..f_count {
                            out_quat[(f_start + lf) * nb + mi] = q;
                        }
                    } else if (flags & STUDIO_ANIM_ANIMROT) != 0 {
                        if dp + 6 <= mdl.len() {
                            let o0 = i16_le(mdl, dp);
                            let o1 = i16_le(mdl, dp + 2);
                            let o2 = i16_le(mdl, dp + 4);
                            let base_r = if t_delta { [0.0; 3] } else { ab.rot };
                            decode_anim_channel_rle(mdl, dp, o0, f_count, ab.rot_scale[0], base_r[0], &mut rx_buf[..f_count]);
                            decode_anim_channel_rle(mdl, dp, o1, f_count, ab.rot_scale[1], base_r[1], &mut ry_buf[..f_count]);
                            decode_anim_channel_rle(mdl, dp, o2, f_count, ab.rot_scale[2], base_r[2], &mut rz_buf[..f_count]);
                            let mut prev_r = [rx_buf[0], ry_buf[0], rz_buf[0]];
                            let mut prev_q = radian_euler_to_quat(prev_r);
                            out_quat[f_start * nb + mi] = prev_q;
                            for lf in 1..f_count {
                                let r = [rx_buf[lf], ry_buf[lf], rz_buf[lf]];
                                if r != prev_r {
                                    prev_r = r;
                                    prev_q = radian_euler_to_quat(r);
                                }
                                out_quat[(f_start + lf) * nb + mi] = prev_q;
                            }
                        } else {
                            let q = if t_delta { [0.0, 0.0, 0.0, 1.0] } else { ab.quat };
                            for lf in 0..f_count {
                                out_quat[(f_start + lf) * nb + mi] = q;
                            }
                        }
                        dp += 6;
                    } else if !t_delta {
                        for lf in 0..f_count {
                            out_quat[(f_start + lf) * nb + mi] = ab.quat;
                        }
                    }

                    // 2. Position across `f_start..f_end`
                    if (flags & STUDIO_ANIM_RAWPOS) != 0 {
                        let v = if dp + 6 <= mdl.len() {
                            decode_vec48(mdl, dp)
                        } else {
                            ab.pos
                        };
                        for lf in 0..f_count {
                            out_pos[(f_start + lf) * nb + mi] = v;
                        }
                    } else if (flags & STUDIO_ANIM_ANIMPOS) != 0 {
                        if dp + 6 <= mdl.len() {
                            let o0 = i16_le(mdl, dp);
                            let o1 = i16_le(mdl, dp + 2);
                            let o2 = i16_le(mdl, dp + 4);
                            let base_p = if t_delta { [0.0; 3] } else { ab.pos };
                            decode_anim_channel_rle(mdl, dp, o0, f_count, ab.pos_scale[0], base_p[0], &mut px_buf[..f_count]);
                            decode_anim_channel_rle(mdl, dp, o1, f_count, ab.pos_scale[1], base_p[1], &mut py_buf[..f_count]);
                            decode_anim_channel_rle(mdl, dp, o2, f_count, ab.pos_scale[2], base_p[2], &mut pz_buf[..f_count]);
                            for lf in 0..f_count {
                                out_pos[(f_start + lf) * nb + mi] = [px_buf[lf], py_buf[lf], pz_buf[lf]];
                            }
                        } else if !t_delta {
                            for lf in 0..f_count {
                                out_pos[(f_start + lf) * nb + mi] = ab.pos;
                            }
                        }
                    } else if !t_delta {
                        for lf in 0..f_count {
                            out_pos[(f_start + lf) * nb + mi] = ab.pos;
                        }
                    }
                } else if !is_delta {
                    for lf in 0..f_count {
                        let idx = (f_start + lf) * nb + mi;
                        out_pos[idx] = ab.pos;
                        out_quat[idx] = ab.quat;
                    }
                }
            } else if !is_delta {
                for lf in 0..f_count {
                    let idx = (f_start + lf) * nb + mi;
                    out_pos[idx] = mb.pos;
                    out_quat[idx] = mb.quat;
                }
            }
        }
    }

    Some(AnimClip {
        fps,
        num_frames,
        num_bones: nb,
        looping,
        pos: out_pos.into(),
        quat: out_quat.into(),
    })
}

/// Single-pass O(N) streaming RLE channel decoder matching Valve `ExtractAnimValue`.
#[inline]
fn decode_anim_channel_rle(
    mdl: &[u8],
    base: usize,
    rel_off: i16,
    count: usize,
    scale: f32,
    bias: f32,
    out: &mut [f32],
) {
    if rel_off == 0 {
        out[..count].fill(bias);
        return;
    }
    let Some(mut p) = checked_rel(base, rel_off as i32, mdl.len(), 2) else {
        out[..count].fill(bias);
        return;
    };
    let mut written = 0usize;
    let mut guard = 0usize;
    while written < count && p + 2 <= mdl.len() && guard < 1024 {
        let valid = mdl[p] as usize;
        let total = mdl[p + 1] as usize;
        if total == 0 {
            break;
        }
        let span = total.min(count - written);
        let valid_n = valid.min(span);
        let mut last_val = bias;
        for k in 0..valid_n {
            let vo = p + (k + 1) * 2;
            let val = if vo + 2 <= mdl.len() {
                bias + i16_le(mdl, vo) as f32 * scale
            } else {
                bias
            };
            out[written + k] = val;
            last_val = val;
        }
        if span > valid_n {
            let hold_val = if valid > 0 {
                if valid_n == valid {
                    last_val
                } else {
                    let vo = p + valid * 2;
                    if vo + 2 <= mdl.len() {
                        bias + i16_le(mdl, vo) as f32 * scale
                    } else {
                        bias
                    }
                }
            } else {
                bias
            };
            out[written + valid_n..written + span].fill(hold_val);
        }
        written += span;
        p += (valid + 1) * 2;
        guard += 1;
    }
    if written < count {
        out[written..count].fill(bias);
    }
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
#[allow(dead_code)]
fn normalize_quat(q: [f32; 4]) -> [f32; 4] {
    let len = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    if len > 1e-6 {
        let inv = 1.0 / len;
        [q[0] * inv, q[1] * inv, q[2] * inv, q[3] * inv]
    } else {
        [0.0, 0.0, 0.0, 1.0]
    }
}

/// Exact Valve `QuaternionScale` (`mathlib_base.cpp:1757-1803`).
#[inline(always)]
fn quat_scale(p: [f32; 4], t: f32) -> [f32; 4] {
    if (t - 1.0).abs() < 1e-4 {
        return p;
    }
    if t.abs() < 1e-5 {
        return [0.0, 0.0, 0.0, if p[3] < 0.0 { -1.0 } else { 1.0 }];
    }
    let v2 = p[0] * p[0] + p[1] * p[1] + p[2] * p[2];
    if v2 < 1e-10 {
        return [0.0, 0.0, 0.0, if p[3] < 0.0 { -1.0 } else { 1.0 }];
    }
    let sinom = v2.sqrt().min(1.0);
    let (sinsom, r) = (sinom.asin() * t).sin_cos();
    let s = sinsom / (sinom + f32::EPSILON);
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

/// Exact Valve `QuaternionMA`: `p * scale(q, s)` (`bone_setup.cpp:1192`, `STUDIO_POST`).
/// Both `p` and `quat_scale(q, s)` are unit length so their product is already unit length.
#[inline]
fn quat_ma(p: [f32; 4], s: f32, q: [f32; 4]) -> [f32; 4] {
    let qs = quat_scale(q, s);
    quat_mult(p, qs)
}

/// Exact Valve `QuaternionSM`: `scale(p, s) * q` (`bone_setup.cpp:1165`).
#[inline]
fn quat_sm(s: f32, p: [f32; 4], q: [f32; 4]) -> [f32; 4] {
    let ps = quat_scale(p, s);
    quat_mult(ps, q)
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

#[inline]
fn slerp_quat(a: [f32; 4], mut b: [f32; 4], t: f32) -> [f32; 4] {
    let mut dot = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
    if dot < 0.0 {
        b = [-b[0], -b[1], -b[2], -b[3]];
        dot = -dot;
    }
    if dot > 0.9995 {
        return nlerp_quat(a, b, t);
    }
    let omega = dot.clamp(-1.0, 1.0).acos();
    let sin_omega = omega.sin();
    let s0 = ((1.0 - t) * omega).sin() / sin_omega;
    let s1 = (t * omega).sin() / sin_omega;
    [
        a[0] * s0 + b[0] * s1,
        a[1] * s0 + b[1] * s1,
        a[2] * s0 + b[2] * s1,
        a[3] * s0 + b[3] * s1,
    ]
}

#[inline(always)]
fn nlerp_quat_aligned(a: [f32; 4], b: [f32; 4], t: f32) -> [f32; 4] {
    let q0 = a[0] + (b[0] - a[0]) * t;
    let q1 = a[1] + (b[1] - a[1]) * t;
    let q2 = a[2] + (b[2] - a[2]) * t;
    let q3 = a[3] + (b[3] - a[3]) * t;
    let len2 = q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3;
    if len2 > 1e-12 {
        let inv = 1.0 / len2.sqrt();
        [q0 * inv, q1 * inv, q2 * inv, q3 * inv]
    } else {
        [0.0, 0.0, 0.0, 1.0]
    }
}

#[inline(always)]
fn nlerp_quat(a: [f32; 4], b: [f32; 4], t: f32) -> [f32; 4] {
    let dot = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
    let s = if dot < 0.0 { -1.0 } else { 1.0 };
    let q0 = a[0] + (b[0] * s - a[0]) * t;
    let q1 = a[1] + (b[1] * s - a[1]) * t;
    let q2 = a[2] + (b[2] * s - a[2]) * t;
    let q3 = a[3] + (b[3] * s - a[3]) * t;
    let len2 = q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3;
    if len2 > 1e-12 {
        let inv = 1.0 / len2.sqrt();
        [q0 * inv, q1 * inv, q2 * inv, q3 * inv]
    } else {
        [0.0, 0.0, 0.0, 1.0]
    }
}

pub const IDENTITY_3X4: [[f32; 4]; 3] = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
];

#[inline(always)]
fn quat_pos_to_mat3x4(q: [f32; 4], p: [f32; 3]) -> [[f32; 4]; 3] {
    let [x, y, z, w] = q;
    let x2 = x + x;
    let y2 = y + y;
    let z2 = z + z;
    let xx = x * x2;
    let yy = y * y2;
    let zz = z * z2;
    let xy = x * y2;
    let xz = x * z2;
    let yz = y * z2;
    let wx = w * x2;
    let wy = w * y2;
    let wz = w * z2;
    [
        [1.0 - (yy + zz), xy - wz, xz + wy, p[0]],
        [xy + wz, 1.0 - (xx + zz), yz - wx, p[1]],
        [xz - wy, yz + wx, 1.0 - (xx + yy), p[2]],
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

// =============================================================================
// BINARY CACHE CODECS FOR `ClassAnimSet`, `ViewModelAnimSet`, & `PropAnimSet`
// =============================================================================

impl AnimClip {
    pub(crate) fn write_binary<W: std::io::Write>(
        &self,
        w: &mut crate::cache::BinWriter<W>,
    ) -> std::io::Result<()> {
        w.write_f32(self.fps)?;
        w.write_usize(self.num_frames)?;
        w.write_usize(self.num_bones)?;
        w.write_bool(self.looping)?;
        w.write_pod_slice(&self.pos)?;
        w.write_pod_slice(&self.quat)
    }

    pub(crate) fn read_binary(r: &mut crate::cache::BinReader) -> Option<Self> {
        Some(Self {
            fps: r.read_f32()?,
            num_frames: r.read_usize()?,
            num_bones: r.read_usize()?,
            looping: r.read_bool()?,
            pos: r.read_pod_buf()?,
            quat: r.read_pod_buf()?,
        })
    }
}

fn write_locomotion_clip<W: std::io::Write>(
    w: &mut crate::cache::BinWriter<W>,
    lc: &LocomotionClip,
) -> std::io::Result<()> {
    match lc {
        LocomotionClip::Single(c) => {
            w.write_u8(0)?;
            c.write_binary(w)
        }
        LocomotionClip::Grid3x3(g) => {
            w.write_u8(1)?;
            for c in g.iter() {
                c.write_binary(w)?;
            }
            Ok(())
        }
    }
}

fn read_locomotion_clip(r: &mut crate::cache::BinReader) -> Option<LocomotionClip> {
    match r.read_u8()? {
        0 => Some(LocomotionClip::Single(AnimClip::read_binary(r)?)),
        1 => {
            let mut v = Vec::with_capacity(9);
            for _ in 0..9 {
                v.push(AnimClip::read_binary(r)?);
            }
            let arr: [AnimClip; 9] = v.try_into().ok()?;
            Some(LocomotionClip::Grid3x3(Box::new(arr)))
        }
        _ => None,
    }
}

#[inline]
fn pose_param_to_u8(p: AutoLayerPoseParam) -> u8 {
    match p {
        AutoLayerPoseParam::None => 0,
        AutoLayerPoseParam::MoveX => 1,
        AutoLayerPoseParam::MoveY => 2,
        AutoLayerPoseParam::BodyYaw => 3,
        AutoLayerPoseParam::BodyPitch => 4,
    }
}

#[inline]
fn u8_to_pose_param(v: u8) -> Option<AutoLayerPoseParam> {
    Some(match v {
        0 => AutoLayerPoseParam::None,
        1 => AutoLayerPoseParam::MoveX,
        2 => AutoLayerPoseParam::MoveY,
        3 => AutoLayerPoseParam::BodyYaw,
        4 => AutoLayerPoseParam::BodyPitch,
        _ => return None,
    })
}

fn write_compiled_aim_layer<W: std::io::Write>(
    w: &mut crate::cache::BinWriter<W>,
    l: &CompiledAimLayer,
) -> std::io::Result<()> {
    w.write_usize(l.aim_idx)?;
    w.write_i32(l.flags)?;
    w.write_u8(pose_param_to_u8(l.pose_param))?;
    w.write_f32(l.start)?;
    w.write_f32(l.peak)?;
    w.write_f32(l.tail)?;
    w.write_f32(l.end)
}

fn read_compiled_aim_layer(r: &mut crate::cache::BinReader) -> Option<CompiledAimLayer> {
    Some(CompiledAimLayer {
        aim_idx: r.read_usize()?,
        flags: r.read_i32()?,
        pose_param: u8_to_pose_param(r.read_u8()?)?,
        start: r.read_f32()?,
        peak: r.read_f32()?,
        tail: r.read_f32()?,
        end: r.read_f32()?,
    })
}

fn write_overlay_seq<W: std::io::Write>(
    w: &mut crate::cache::BinWriter<W>,
    o: &OverlaySeq,
) -> std::io::Result<()> {
    w.write_opt(o.clip.as_ref(), write_locomotion_clip)?;
    w.write_f32(o.cps)?;
    w.write_f32(o.duration_secs)?;
    w.write_bool(o.is_delta)?;
    w.write_bool(o.is_post)?;
    w.write_bool(o.is_looping)?;
    w.write_bool(o.is_realtime)?;
    w.write_pod_slice(&o.bone_weights)?;
    w.write_vec(&o.autolayers, write_compiled_auto_layer)?;
    w.write_vec(&o.aim_autolayers, write_compiled_aim_layer)
}

fn read_overlay_seq(r: &mut crate::cache::BinReader) -> Option<OverlaySeq> {
    Some(OverlaySeq {
        clip: r.read_opt(read_locomotion_clip)?,
        cps: r.read_f32()?,
        duration_secs: r.read_f32()?,
        is_delta: r.read_bool()?,
        is_post: r.read_bool()?,
        is_looping: r.read_bool()?,
        is_realtime: r.read_bool()?,
        bone_weights: r.read_pod_vec()?,
        autolayers: r.read_vec(read_compiled_auto_layer)?,
        aim_autolayers: r.read_vec(read_compiled_aim_layer)?,
    })
}

fn write_compiled_auto_layer<W: std::io::Write>(
    w: &mut crate::cache::BinWriter<W>,
    l: &CompiledAutoLayer,
) -> std::io::Result<()> {
    write_overlay_seq(w, &l.target)?;
    w.write_i32(l.flags)?;
    w.write_u8(pose_param_to_u8(l.pose_param))?;
    w.write_f32(l.start)?;
    w.write_f32(l.peak)?;
    w.write_f32(l.tail)?;
    w.write_f32(l.end)
}

fn read_compiled_auto_layer(r: &mut crate::cache::BinReader) -> Option<CompiledAutoLayer> {
    Some(CompiledAutoLayer {
        target: read_overlay_seq(r)?,
        flags: r.read_i32()?,
        pose_param: u8_to_pose_param(r.read_u8()?)?,
        start: r.read_f32()?,
        peak: r.read_f32()?,
        tail: r.read_f32()?,
        end: r.read_f32()?,
    })
}

fn write_stance_clips<W: std::io::Write>(
    w: &mut crate::cache::BinWriter<W>,
    s: &StanceClips,
) -> std::io::Result<()> {
    s.stand.write_binary(w)?;
    s.crouch.write_binary(w)?;
    write_locomotion_clip(w, &s.run)?;
    write_locomotion_clip(w, &s.crouch_walk)?;
    w.write_opt(s.deployed_stand.as_ref(), |w, c| c.write_binary(w))?;
    w.write_opt(s.deployed_run.as_ref(), write_locomotion_clip)?;
    w.write_opt(s.deployed_crouch.as_ref(), |w, c| c.write_binary(w))?;
    w.write_opt(s.deployed_crouch_walk.as_ref(), write_locomotion_clip)?;
    w.write_f32(s.deployed_move_speed)?;
    write_locomotion_clip(w, &s.airwalk)?;
    w.write_vec(&s.airwalk_layers, write_compiled_auto_layer)?;
    write_locomotion_clip(w, &s.jump_start)?;
    write_locomotion_clip(w, &s.jump_float)?;
    w.write_vec(&s.jump_start_layers, write_compiled_auto_layer)?;
    w.write_vec(&s.jump_float_layers, write_compiled_auto_layer)?;
    w.write_opt(s.jump_land.as_ref(), write_overlay_seq)?;
    w.write_opt(s.double_jump_crouch.as_ref(), write_locomotion_clip)?;
    w.write_opt(s.attack_stand.as_ref(), write_overlay_seq)?;
    w.write_opt(s.attack_stand_alt.as_ref(), write_overlay_seq)?;
    w.write_opt(s.attack_crouch.as_ref(), write_overlay_seq)?;
    w.write_opt(s.attack_crouch_alt.as_ref(), write_overlay_seq)?;
    w.write_opt(s.attack_secondary.as_ref(), write_overlay_seq)?;
    w.write_opt(s.attack_pre.as_ref(), write_overlay_seq)?;
    w.write_opt(s.attack_post.as_ref(), write_overlay_seq)?;
    w.write_opt(s.attack_pre_crouch.as_ref(), write_overlay_seq)?;
    w.write_opt(s.attack_post_crouch.as_ref(), write_overlay_seq)?;
    w.write_opt(s.reload_start.as_ref(), write_overlay_seq)?;
    w.write_opt(s.reload_loop.as_ref(), write_overlay_seq)?;
    w.write_opt(s.reload_end.as_ref(), write_overlay_seq)?;
    w.write_vec(&s.aim_stand, write_compiled_aim_layer)?;
    w.write_vec(&s.aim_run, write_compiled_aim_layer)?;
    w.write_vec(&s.aim_crouch, write_compiled_aim_layer)?;
    w.write_vec(&s.aim_crouch_walk, write_compiled_aim_layer)?;
    w.write_vec(&s.aim_deployed_stand, write_compiled_aim_layer)?;
    w.write_vec(&s.aim_deployed_run, write_compiled_aim_layer)?;
    w.write_vec(&s.aim_deployed_crouch, write_compiled_aim_layer)?;
    w.write_vec(&s.aim_deployed_crouch_walk, write_compiled_aim_layer)?;
    w.write_vec(&s.aim_air, write_compiled_aim_layer)?;
    w.write_vec(&s.aim_jump_start, write_compiled_aim_layer)?;
    w.write_vec(&s.aim_jump_float, write_compiled_aim_layer)
}

fn read_stance_clips(r: &mut crate::cache::BinReader) -> Option<StanceClips> {
    Some(StanceClips {
        stand: AnimClip::read_binary(r)?,
        crouch: AnimClip::read_binary(r)?,
        run: read_locomotion_clip(r)?,
        crouch_walk: read_locomotion_clip(r)?,
        deployed_stand: r.read_opt(AnimClip::read_binary)?,
        deployed_run: r.read_opt(read_locomotion_clip)?,
        deployed_crouch: r.read_opt(AnimClip::read_binary)?,
        deployed_crouch_walk: r.read_opt(read_locomotion_clip)?,
        deployed_move_speed: r.read_f32()?,
        airwalk: read_locomotion_clip(r)?,
        airwalk_layers: r.read_vec(read_compiled_auto_layer)?,
        jump_start: read_locomotion_clip(r)?,
        jump_float: read_locomotion_clip(r)?,
        jump_start_layers: r.read_vec(read_compiled_auto_layer)?,
        jump_float_layers: r.read_vec(read_compiled_auto_layer)?,
        jump_land: r.read_opt(read_overlay_seq)?,
        double_jump_crouch: r.read_opt(read_locomotion_clip)?,
        attack_stand: r.read_opt(read_overlay_seq)?,
        attack_stand_alt: r.read_opt(read_overlay_seq)?,
        attack_crouch: r.read_opt(read_overlay_seq)?,
        attack_crouch_alt: r.read_opt(read_overlay_seq)?,
        attack_secondary: r.read_opt(read_overlay_seq)?,
        attack_pre: r.read_opt(read_overlay_seq)?,
        attack_post: r.read_opt(read_overlay_seq)?,
        attack_pre_crouch: r.read_opt(read_overlay_seq)?,
        attack_post_crouch: r.read_opt(read_overlay_seq)?,
        reload_start: r.read_opt(read_overlay_seq)?,
        reload_loop: r.read_opt(read_overlay_seq)?,
        reload_end: r.read_opt(read_overlay_seq)?,
        aim_stand: r.read_vec(read_compiled_aim_layer)?,
        aim_run: r.read_vec(read_compiled_aim_layer)?,
        aim_crouch: r.read_vec(read_compiled_aim_layer)?,
        aim_crouch_walk: r.read_vec(read_compiled_aim_layer)?,
        aim_deployed_stand: r.read_vec(read_compiled_aim_layer)?,
        aim_deployed_run: r.read_vec(read_compiled_aim_layer)?,
        aim_deployed_crouch: r.read_vec(read_compiled_aim_layer)?,
        aim_deployed_crouch_walk: r.read_vec(read_compiled_aim_layer)?,
        aim_air: r.read_vec(read_compiled_aim_layer)?,
        aim_jump_start: r.read_vec(read_compiled_aim_layer)?,
        aim_jump_float: r.read_vec(read_compiled_aim_layer)?,
    })
}

impl ClassAnimSet {
    pub(crate) fn write_binary<W: std::io::Write>(
        &self,
        w: &mut crate::cache::BinWriter<W>,
    ) -> std::io::Result<()> {
        w.write_vec(&self.mesh_bones, |w, b| b.write_binary(w))?;
        w.write_pod_slice(&self.bone_parents)?;
        w.write_pod_slice(&self.pose_to_bone)?;
        w.write_opt(self.head_bone_idx.as_ref(), |w, &v| w.write_usize(v))?;
        w.write_opt(self.weapon_bone_idx.as_ref(), |w, &v| w.write_usize(v))?;
        w.write_opt(self.weapon_bone_l_idx.as_ref(), |w, &v| w.write_usize(v))?;
        w.write_opt(self.spine_pivot_idx.as_ref(), |w, &v| w.write_usize(v))?;
        w.write_vec(&self.upper_body_mask, |w, &b| w.write_bool(b))?;
        w.write_vec(&self.aim_matrices, |w, am| {
            w.write_usize(am.cols)?;
            w.write_usize(am.rows)?;
            w.write_bool(am.is_post)?;
            w.write_bool(am.is_delta)?;
            w.write_bool(am.has_pos_delta)?;
            w.write_pod_slice(&am.yaw_keys)?;
            w.write_pod_slice(&am.pitch_keys)?;
            w.write_pod_slice(&am.bone_weights)?;
            w.write_vec(&am.active_bones, |w, &(bi, wt)| {
                w.write_u16(bi)?;
                w.write_f32(wt)
            })?;
            w.write_vec(&am.cells, |w, c| {
                w.write_pod_slice(&c.pos)?;
                w.write_pod_slice(&c.quat)
            })?;
            w.write_pod_slice(&am.packed_pos)?;
            w.write_pod_slice(&am.packed_quat)
        })?;
        w.write_opt(self.double_jump.as_ref(), write_overlay_seq)?;
        for st in &self.stances {
            write_stance_clips(w, st)?;
        }
        w.write_opt(self.building_stance.as_deref(), write_stance_clips)?;
        w.write_opt(self.building_deployed_stance.as_deref(), write_stance_clips)?;
        w.write_opt(self.pda_stance.as_deref(), write_stance_clips)
    }

    pub(crate) fn read_binary(r: &mut crate::cache::BinReader) -> Option<Self> {
        let mesh_bones = r.read_vec(MdlBone::read_binary)?;
        let bone_parents = r.read_pod_vec()?;
        let pose_to_bone = r.read_pod_vec()?;
        let mut bone_name_to_idx =
            FxHashMap::with_capacity_and_hasher(mesh_bones.len(), Default::default());
        for (i, b) in mesh_bones.iter().enumerate() {
            bone_name_to_idx.insert(b.name.to_ascii_lowercase(), i);
        }
        let head_bone_idx = r.read_opt(|r| r.read_usize())?;
        let weapon_bone_idx = r.read_opt(|r| r.read_usize())?;
        let weapon_bone_l_idx = r.read_opt(|r| r.read_usize())?;
        let spine_pivot_idx = r.read_opt(|r| r.read_usize())?;
        let upper_body_mask = r.read_vec(|r| r.read_bool())?;
        let aim_matrices = r.read_vec(|r| {
            Some(AimMatrix {
                cols: r.read_usize()?,
                rows: r.read_usize()?,
                is_post: r.read_bool()?,
                is_delta: r.read_bool()?,
                has_pos_delta: r.read_bool()?,
                yaw_keys: r.read_pod_vec()?,
                pitch_keys: r.read_pod_vec()?,
                bone_weights: r.read_pod_vec()?,
                active_bones: r.read_vec(|r| Some((r.read_u16()?, r.read_f32()?)))?,
                cells: r.read_vec(|r| {
                    Some(AimPose {
                        pos: r.read_pod_vec()?,
                        quat: r.read_pod_vec()?,
                    })
                })?,
                packed_pos: r.read_pod_buf()?,
                packed_quat: r.read_pod_buf()?,
            })
        })?;
        let double_jump = r.read_opt(read_overlay_seq)?;
        let s0 = read_stance_clips(r)?;
        let s1 = read_stance_clips(r)?;
        let s2 = read_stance_clips(r)?;
        let building_stance = r.read_opt(read_stance_clips)?.map(Box::new);
        let building_deployed_stance = r.read_opt(read_stance_clips)?.map(Box::new);
        let pda_stance = r.read_opt(read_stance_clips)?.map(Box::new);
        Some(Self {
            mesh_bones,
            bone_parents,
            pose_to_bone,
            bone_name_to_idx,
            head_bone_idx,
            weapon_bone_idx,
            weapon_bone_l_idx,
            spine_pivot_idx,
            upper_body_mask,
            aim_matrices,
            double_jump,
            stances: [s0, s1, s2],
            building_stance,
            building_deployed_stance,
            pda_stance,
        })
    }
}

impl ViewModelAnimSet {
    pub(crate) fn write_binary<W: std::io::Write>(
        &self,
        w: &mut crate::cache::BinWriter<W>,
    ) -> std::io::Result<()> {
        w.write_vec(&self.mesh_bones, |w, b| b.write_binary(w))?;
        w.write_opt(self.weapon_bone_idx.as_ref(), |w, &v| w.write_usize(v))?;
        w.write_opt(self.weapon_bone_l_idx.as_ref(), |w, &v| w.write_usize(v))?;
        w.write_u32(self.seq_clips.len() as u32)?;
        for (&seq, clip) in &self.seq_clips {
            w.write_u16(seq)?;
            clip.write_binary(w)?;
        }
        w.write_u32(self.fire_seqs.len() as u32)?;
        for &seq in &self.fire_seqs {
            w.write_u16(seq)?;
        }
        self.fallback_idle.write_binary(w)
    }

    pub(crate) fn read_binary(r: &mut crate::cache::BinReader) -> Option<Self> {
        let mesh_bones = r.read_vec(MdlBone::read_binary)?;
        let mut bone_name_to_idx =
            FxHashMap::with_capacity_and_hasher(mesh_bones.len(), Default::default());
        for (i, b) in mesh_bones.iter().enumerate() {
            bone_name_to_idx.insert(b.name.to_ascii_lowercase(), i);
        }
        let weapon_bone_idx = r.read_opt(|r| r.read_usize())?;
        let weapon_bone_l_idx = r.read_opt(|r| r.read_usize())?;
        let n_clips = r.read_u32()? as usize;
        let mut seq_clips = HashMap::with_capacity(n_clips);
        for _ in 0..n_clips {
            let seq = r.read_u16()?;
            let clip = AnimClip::read_binary(r)?;
            seq_clips.insert(seq, clip);
        }
        let n_fire = r.read_u32()? as usize;
        let mut fire_seqs = HashSet::with_capacity(n_fire);
        for _ in 0..n_fire {
            fire_seqs.insert(r.read_u16()?);
        }
        let fallback_idle = AnimClip::read_binary(r)?;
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
}

impl PropAnimSet {
    pub(crate) fn write_binary<W: std::io::Write>(
        &self,
        w: &mut crate::cache::BinWriter<W>,
    ) -> std::io::Result<()> {
        w.write_vec(&self.mesh_bones, |w, b| b.write_binary(w))?;
        w.write_vec(&self.pose_params, |w, p| {
            w.write_f32(p.start)?;
            w.write_f32(p.end)?;
            w.write_f32(p.loop_span)
        })?;
        w.write_vec(&self.sequences, |w, opt| {
            w.write_opt(opt.as_ref(), |w, s| {
                w.write_i32(s.flags)?;
                w.write_usize(s.groupsize[0])?;
                w.write_usize(s.groupsize[1])?;
                w.write_pod(&s.param_idx)?;
                w.write_pod(&s.param_start)?;
                w.write_pod(&s.param_end)?;
                w.write_pod_slice(&s.pose_keys_0)?;
                w.write_pod_slice(&s.pose_keys_1)?;
                w.write_i32(s.cycle_pose_idx)?;
                w.write_vec(&s.clips, |w, c| c.write_binary(w))?;
                w.write_opt(s.bone_weights.as_ref(), |w, v| w.write_pod_slice(v))?;
                w.write_vec(&s.active_bones, |w, &(bi, wt)| {
                    w.write_u16(bi)?;
                    w.write_f32(wt)
                })?;
                w.write_vec(&s.autolayers, |w, al| {
                    w.write_u16(al.target_seq)?;
                    w.write_i16(al.pose_idx)?;
                    w.write_i32(al.flags)?;
                    w.write_f32(al.start)?;
                    w.write_f32(al.peak)?;
                    w.write_f32(al.tail)?;
                    w.write_f32(al.end)
                })?;
                w.write_opt(s.static_gpu_mats.as_ref(), |w, v| w.write_pod_slice(v))?;
                w.write_opt(s.static_gpu_mats_end.as_ref(), |w, v| w.write_pod_slice(v))
            })
        })?;
        w.write_pod_slice(&self.autoplay_seqs)?;
        w.write_usize(self.default_seq)
    }

    pub(crate) fn read_binary(r: &mut crate::cache::BinReader) -> Option<Self> {
        let mesh_bones = r.read_vec(MdlBone::read_binary)?;
        let pose_params = r.read_vec(|r| {
            Some(PropPoseParam {
                start: r.read_f32()?,
                end: r.read_f32()?,
                loop_span: r.read_f32()?,
            })
        })?;
        let sequences = r.read_vec(|r| {
            r.read_opt(|r| {
                Some(PropSeq {
                    flags: r.read_i32()?,
                    groupsize: [r.read_usize()?, r.read_usize()?],
                    param_idx: r.read_pod()?,
                    param_start: r.read_pod()?,
                    param_end: r.read_pod()?,
                    pose_keys_0: r.read_pod_vec()?,
                    pose_keys_1: r.read_pod_vec()?,
                    cycle_pose_idx: r.read_i32()?,
                    clips: r.read_vec(AnimClip::read_binary)?,
                    bone_weights: r.read_opt(|r| r.read_pod_vec())?,
                    active_bones: r.read_vec(|r| Some((r.read_u16()?, r.read_f32()?)))?,
                    autolayers: r.read_vec(|r| {
                        Some(PropAutoLayer {
                            target_seq: r.read_u16()?,
                            pose_idx: r.read_i16()?,
                            flags: r.read_i32()?,
                            start: r.read_f32()?,
                            peak: r.read_f32()?,
                            tail: r.read_f32()?,
                            end: r.read_f32()?,
                        })
                    })?,
                    static_gpu_mats: r.read_opt(|r| r.read_pod_vec())?,
                    static_gpu_mats_end: r.read_opt(|r| r.read_pod_vec())?,
                })
            })
        })?;
        let autoplay_seqs = r.read_pod_vec()?;
        let default_seq = r.read_usize()?;
        Some(Self {
            mesh_bones,
            pose_params,
            sequences,
            autoplay_seqs,
            default_seq,
        })
    }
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
        let cps = StanceCps {
            run: 1.6,
            crouch_walk: 1.2,
            stand: 0.5,
            airwalk: 1.0,
            jump_float: 1.0,
            deployed_stand: 0.5,
            deployed_run: 1.25,
            deployed_crouch_walk: 1.2,
            deployed_move_speed: 0.0,
        };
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
            AirMode::Ground,
            false,
            false,
            cps,
            PlayerGestureInput::default(),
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
                AirMode::Ground,
                false,
                false,
                cps,
                PlayerGestureInput::default(),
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
        let cps = StanceCps {
            run: 1.6,
            crouch_walk: 1.2,
            stand: 0.5,
            airwalk: 1.0,
            jump_float: 1.0,
            deployed_stand: 0.5,
            deployed_run: 1.25,
            deployed_crouch_walk: 1.2,
            deployed_move_speed: 0.0,
        };
        st.update(
            100.0,
            0.015,
            [0.0; 3],
            [0.0; 3],
            0.0,
            3,
            WeaponStance::Primary,
            AirMode::Ground,
            false,
            false,
            cps,
            PlayerGestureInput::default(),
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
            AirMode::Ground,
            false,
            false,
            cps,
            PlayerGestureInput::default(),
        );
        assert!(st.feet_yaw.abs() < 1e-3);
        assert!((st.aim_yaw(30.0) - 30.0).abs() < 1e-3);
    }

    #[test]
    fn player_anim_state_separates_jump_from_airwalk() {
        let mut st = PlayerAnimState::default();
        let cps = StanceCps {
            run: 1.5,
            crouch_walk: 1.0,
            stand: 0.4,
            airwalk: 1.0,
            jump_float: 1.0,
            deployed_stand: 0.4,
            deployed_run: 1.25,
            deployed_crouch_walk: 1.0,
            deployed_move_speed: 0.0,
        };
        // Normal jump: jump_blend rises to 1.0, air_blend stays 0.0!
        st.update(
            200.0,
            0.015,
            [0.0, 0.0, 0.0],
            [200.0, 0.0, 270.0],
            0.0,
            3,
            WeaponStance::Primary,
            AirMode::Jump,
            false,
            false,
            cps,
            PlayerGestureInput {
                jump_elapsed: Some(0.15),
                ..Default::default()
            },
        );
        assert!((st.jump_blend - 1.0).abs() < 1e-4);
        assert!(st.air_blend.abs() < 1e-4);
        assert!((st.jump_elapsed - 0.15).abs() < 1e-4);
    }

    #[test]
    fn anim_clip_sample_clamped_holds_final_frame() {
        let clip = AnimClip {
            fps: 30.0,
            num_frames: 3,
            num_bones: 1,
            looping: false,
            pos: vec![[0.0, 0.0, 0.0], [5.0, 0.0, 0.0], [10.0, 0.0, 0.0]].into(),
            quat: vec![
                [0.0, 0.0, 0.0, 1.0],
                [0.0, 0.0, 0.0, 1.0],
                [0.0, 0.0, 0.0, 1.0],
            ]
            .into(),
        };
        let mut p = [[0.0; 3]; 1];
        let mut q = [[0.0, 0.0, 0.0, 1.0]; 1];

        // Wrapping cycle=1.0 loops back to frame 0, whereas clamped cycle>=1.0 holds frame N-1
        clip.sample_cycle(1.0, &mut p, &mut q);
        assert!((p[0][0] - 0.0).abs() < 1e-4);

        clip.sample_clamped(1.0, &mut p, &mut q);
        assert!((p[0][0] - 10.0).abs() < 1e-4);

        clip.sample_clamped(1.5, &mut p, &mut q);
        assert!((p[0][0] - 10.0).abs() < 1e-4);

        clip.sample_clamped(0.5, &mut p, &mut q);
        assert!((p[0][0] - 5.0).abs() < 1e-4);
    }

    #[test]
    fn overlay_seq_applies_delta_override_and_pose_gated_autolayer() {
        // Two-bone skeleton: bone 0 = pelvis (weight 0 on arms layer), bone 1 = right arm (weight 1)
        let ident = [0.0f32, 0.0, 0.0, 1.0];
        let half45 = std::f32::consts::FRAC_PI_8;
        let q45y = [0.0, half45.sin(), 0.0, half45.cos()];

        // 1. Additive STUDIO_DELTA | STUDIO_POST sequence weighted onto bone 1 only
        let delta_seq = OverlaySeq {
            clip: Some(LocomotionClip::Single(AnimClip {
                fps: 30.0,
                num_frames: 2,
                num_bones: 2,
                looping: false,
                pos: vec![[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [1.0, 0.0, 0.0], [0.0, 4.0, 0.0]].into(),
                quat: vec![q45y, q45y, q45y, q45y].into(),
            })),
            cps: 30.0,
            duration_secs: 0.1,
            is_delta: true,
            is_post: true,
            is_looping: false,
            is_realtime: false,
            bone_weights: vec![0.0, 1.0],
            autolayers: Vec::new(),
            aim_autolayers: Vec::new(),
        };

        let mut pos = [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0]];
        let mut quat = [ident, ident];
        delta_seq.apply(
            1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, &[], &mut pos, &mut quat,
        );
        // Pelvis untouched (weight 0), arm receives +4.0 Y translation and 45 deg Y rotation
        assert!((pos[0][0] - 10.0).abs() < 1e-4);
        assert!((quat[0][3] - 1.0).abs() < 1e-4);
        assert!((pos[1][1] - 14.0).abs() < 1e-4);
        assert!((quat[1][1].abs() - half45.sin()).abs() < 1e-4);

        // 2. Pure autolayer container (STUDIO_ALLZEROS Melee_Swing pattern) with STUDIO_AL_POSE gating
        let fwd_override = OverlaySeq {
            clip: Some(LocomotionClip::Single(AnimClip {
                fps: 30.0,
                num_frames: 2,
                num_bones: 2,
                looping: false,
                pos: vec![[0.0; 3], [0.0, 0.0, 20.0], [0.0; 3], [0.0, 0.0, 20.0]].into(),
                quat: vec![ident, ident, ident, ident].into(),
            })),
            cps: 30.0,
            duration_secs: 0.2,
            is_delta: false,
            is_post: false,
            is_looping: false,
            is_realtime: false,
            bone_weights: vec![0.0, 1.0],
            autolayers: Vec::new(),
            aim_autolayers: Vec::new(),
        };
        let back_override = OverlaySeq {
            clip: Some(LocomotionClip::Single(AnimClip {
                fps: 30.0,
                num_frames: 2,
                num_bones: 2,
                looping: false,
                pos: vec![[0.0; 3], [0.0, 0.0, -20.0], [0.0; 3], [0.0, 0.0, -20.0]].into(),
                quat: vec![ident, ident, ident, ident].into(),
            })),
            cps: 30.0,
            duration_secs: 0.2,
            is_delta: false,
            is_post: false,
            is_looping: false,
            is_realtime: false,
            bone_weights: vec![0.0, 1.0],
            autolayers: Vec::new(),
            aim_autolayers: Vec::new(),
        };
        let melee_container = OverlaySeq {
            clip: None,
            cps: 3.0,
            duration_secs: 0.33,
            is_delta: false,
            is_post: false,
            is_looping: false,
            is_realtime: false,
            bone_weights: Vec::new(),
            autolayers: vec![
                CompiledAutoLayer {
                    target: fwd_override,
                    flags: STUDIO_AL_POSE,
                    pose_param: AutoLayerPoseParam::MoveX,
                    start: 0.0,
                    peak: 0.0,
                    tail: 1.0,
                    end: 1.01,
                },
                CompiledAutoLayer {
                    target: back_override,
                    flags: STUDIO_AL_POSE,
                    pose_param: AutoLayerPoseParam::MoveX,
                    start: -1.01,
                    peak: -1.0,
                    tail: 0.0,
                    end: 0.0,
                },
            ],
            aim_autolayers: Vec::new(),
        };

        // Running forward (move_x = +0.8) activates forward arm layer, leaves pelvis at 10.0
        let mut p_fwd = [[10.0, 0.0, 0.0], [0.0, 0.0, 0.0]];
        let mut q_fwd = [ident, ident];
        melee_container.apply(
            0.5, 1.0, 0.0, 0.8, 0.0, 0.0, 0.0, &[], &mut p_fwd, &mut q_fwd,
        );
        assert!((p_fwd[0][0] - 10.0).abs() < 1e-4);
        assert!((p_fwd[1][2] - 20.0).abs() < 1e-4);

        // Running backward (move_x = -0.8) activates backward arm layer instead
        let mut p_back = [[10.0, 0.0, 0.0], [0.0, 0.0, 0.0]];
        let mut q_back = [ident, ident];
        melee_container.apply(
            0.5, 1.0, 0.0, -0.8, 0.0, 0.0, 0.0, &[], &mut p_back, &mut q_back,
        );
        assert!((p_back[1][2] + 20.0).abs() < 1e-4);
    }

    #[test]
    fn locomotion_grid_3x3_sample_clamped_blends_directions_without_wrapping() {
        let ident = [0.0f32, 0.0, 0.0, 1.0];
        let mk_cell = |dir_x: f32, dir_y: f32| AnimClip {
            fps: 30.0,
            num_frames: 2,
            num_bones: 1,
            looping: false,
            pos: vec![[0.0, 0.0, 0.0], [dir_x, dir_y, 10.0]].into(),
            quat: vec![ident, ident].into(),
        };
        // Row-major [SW, S, SE, W, C, E, NW, N, NE] (col = move_y, row = move_x)
        let grid = LocomotionClip::Grid3x3(Box::new([
            mk_cell(-1.0, -1.0),
            mk_cell(-1.0, 0.0),
            mk_cell(-1.0, 1.0),
            mk_cell(0.0, -1.0),
            mk_cell(0.0, 0.0),
            mk_cell(0.0, 1.0),
            mk_cell(1.0, -1.0),
            mk_cell(1.0, 0.0),
            mk_cell(1.0, 1.0),
        ]));
        let mut p = [[0.0; 3]; 1];
        let mut q = [ident; 1];

        // Clamped cycle >= 1.0 holds final jump pose (z = 10.0) and selects E (move_y = +1)
        grid.sample_clamped(1.2, 0.0, 1.0, &mut p, &mut q);
        assert!((p[0][0] - 0.0).abs() < 1e-4);
        assert!((p[0][1] - 1.0).abs() < 1e-4);
        assert!((p[0][2] - 10.0).abs() < 1e-4);

        // W (move_y = -1) selects opposite lateral cell
        grid.sample_clamped(1.0, 0.0, -1.0, &mut p, &mut q);
        assert!((p[0][1] + 1.0).abs() < 1e-4);

        // N (move_x = +1) selects forward cell
        grid.sample_clamped(1.0, 1.0, 0.0, &mut p, &mut q);
        assert!((p[0][0] - 1.0).abs() < 1e-4);
    }

    #[test]
    fn prop_idle_anim_rotates_spinner_around_z_and_wraps_cleanly() {
        // Mirror `cappoint_hologram.mdl`: base rotated +90 deg X, child spinner at local (0, 192, 0)
        // spinning 360 deg around local Y (= model Z) over 5 frames at 4 fps (1.0 s revolution).
        let q_base = [std::f32::consts::FRAC_1_SQRT_2, 0.0, 0.0, std::f32::consts::FRAC_1_SQRT_2];
        let base_bone = MdlBone {
            name: "base".into(),
            parent: -1,
            pos: [0.0; 3],
            quat: q_base,
            rot: [std::f32::consts::FRAC_PI_2, 0.0, 0.0],
            pos_scale: [1.0; 3],
            rot_scale: [1.0; 3],
            pose_to_bone: [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, -1.0, 0.0, 0.0],
            ],
        };
        let spinner_bone = MdlBone {
            name: "spinner".into(),
            parent: 0,
            pos: [0.0, 192.0, 0.0],
            quat: [0.0, 0.0, 0.0, 1.0],
            rot: [0.0; 3],
            pos_scale: [1.0; 3],
            rot_scale: [1.0; 3],
            pose_to_bone: [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, -192.0],
                [0.0, -1.0, 0.0, 0.0],
            ],
        };
        let mut pos = Vec::new();
        let mut quat = Vec::new();
        for f in 0..5 {
            let ang = (f as f32) * std::f32::consts::FRAC_PI_2;
            let (s, c) = (ang * 0.5).sin_cos();
            pos.push([0.0, 0.0, 0.0]);
            quat.push(q_base);
            pos.push([0.0, 192.0, 0.0]);
            quat.push([0.0, s, 0.0, c]);
        }
        let anim = PropAnimSet {
            mesh_bones: vec![base_bone, spinner_bone],
            pose_params: Vec::new(),
            sequences: vec![Some(PropSeq {
                flags: STUDIO_LOOPING,
                groupsize: [1, 1],
                param_idx: [-1, -1],
                param_start: [0.0, 0.0],
                param_end: [0.0, 0.0],
                pose_keys_0: Vec::new(),
                pose_keys_1: Vec::new(),
                cycle_pose_idx: -1,
                clips: vec![AnimClip {
                    fps: 4.0,
                    num_frames: 5,
                    num_bones: 2,
                    looping: true,
                    pos: pos.into(),
                    quat: quat.into(),
                }],
                bone_weights: None,
                active_bones: Vec::new(),
                autolayers: Vec::new(),
                static_gpu_mats: None,
                static_gpu_mats_end: None,
            })],
            autoplay_seqs: Vec::new(),
            default_seq: 0,
        };

        let mut mats = Vec::new();
        let zero_pp = [0.0f32; 4];
        // t = 0.0 s -> identity skin matrix on spinner
        let off0 = anim.evaluate(0, 0, 1.0, 0.0, true, &zero_pp, &[], 0.0, 0.015, 0.0, &mut mats)
            as usize;
        let m0 = mats[off0 + 1];
        assert!((m0[0][0] - 1.0).abs() < 1e-4 && m0[2][3].abs() < 1e-4);

        // t = 0.5 s -> 180 deg rotation around Z: (10, 20, 150) -> (-10, -20, 150)
        let off_half =
            anim.evaluate(0, 0, 1.0, 0.0, true, &zero_pp, &[], 0.0, 0.015, 0.5, &mut mats) as usize;
        let mh = mats[off_half + 1];
        let vx = mh[0][0] * 10.0 + mh[0][1] * 20.0 + mh[0][2] * 150.0 + mh[0][3];
        let vy = mh[1][0] * 10.0 + mh[1][1] * 20.0 + mh[1][2] * 150.0 + mh[1][3];
        let vz = mh[2][0] * 10.0 + mh[2][1] * 20.0 + mh[2][2] * 150.0 + mh[2][3];
        assert!((vx + 10.0).abs() < 1e-3);
        assert!((vy + 20.0).abs() < 1e-3);
        assert!((vz - 150.0).abs() < 1e-3);

        // t = 1.0 s -> wraps seamlessly back to identity
        let off1 = anim.evaluate(0, 0, 1.0, 0.0, true, &zero_pp, &[], 0.0, 0.015, 1.0, &mut mats)
            as usize;
        let m1 = mats[off1 + 1];
        assert!((m1[0][0] - 1.0).abs() < 1e-4 && (m1[1][1] - 1.0).abs() < 1e-4);
    }

    #[test]
    fn prop_anim_set_clamps_non_looping_door_open_and_rotates_root_pose() {
        // Mirror `door_slide_large_dynamic.mdl`: root bone rotated by q=(0.5,0.5,0.5,0.5)
        // mapping Maya Y-up VVD (x, y, z) -> Source Z-up (z, x, y), plus non-looping `open`
        // sequence sliding child slat up along local +Y (= world +Z) and holding at frame N-1.
        let root_bone = MdlBone {
            name: "root".into(),
            parent: -1,
            pos: [0.0; 3],
            quat: [0.0, 0.0, 0.0, 1.0],
            rot: [0.0; 3],
            pos_scale: [1.0; 3],
            rot_scale: [1.0; 3],
            pose_to_bone: IDENTITY_3X4,
        };
        let slat_bone = MdlBone {
            name: "slat".into(),
            parent: 0,
            pos: [0.0, 0.0, 0.0],
            quat: [0.0, 0.0, 0.0, 1.0],
            rot: [0.0; 3],
            pos_scale: [1.0; 3],
            rot_scale: [1.0; 3],
            pose_to_bone: IDENTITY_3X4,
        };
        let q_root = [0.5, 0.5, 0.5, 0.5];
        let idle_clip = AnimClip {
            fps: 30.0,
            num_frames: 1,
            num_bones: 2,
            looping: false,
            pos: vec![[0.0; 3], [0.0; 3]].into(),
            quat: vec![q_root, [0.0, 0.0, 0.0, 1.0]].into(),
        };
        let idle_mats: Vec<[[f32; 4]; 3]> =
            compute_frame0_skins(&[root_bone.clone(), slat_bone.clone()], &idle_clip);
        let open_clip = AnimClip {
            fps: 10.0,
            num_frames: 2,
            num_bones: 2,
            looping: false,
            pos: vec![[0.0; 3], [0.0, 0.0, 0.0], [0.0; 3], [0.0, 60.0, 0.0]].into(),
            quat: vec![q_root, [0.0, 0.0, 0.0, 1.0], q_root, [0.0, 0.0, 0.0, 1.0]].into(),
        };
        let anim = PropAnimSet {
            mesh_bones: vec![root_bone, slat_bone],
            pose_params: Vec::new(),
            sequences: vec![
                Some(PropSeq {
                    flags: 0,
                    groupsize: [1, 1],
                    param_idx: [-1, -1],
                    param_start: [0.0, 0.0],
                    param_end: [0.0, 0.0],
                    pose_keys_0: Vec::new(),
                    pose_keys_1: Vec::new(),
                    cycle_pose_idx: -1,
                    clips: vec![idle_clip],
                    bone_weights: None,
                    active_bones: Vec::new(),
                    autolayers: Vec::new(),
                    static_gpu_mats: Some(idle_mats),
                    static_gpu_mats_end: None,
                }),
                Some(PropSeq {
                    flags: 0,
                    groupsize: [1, 1],
                    param_idx: [-1, -1],
                    param_start: [0.0, 0.0],
                    param_end: [0.0, 0.0],
                    pose_keys_0: Vec::new(),
                    pose_keys_1: Vec::new(),
                    cycle_pose_idx: -1,
                    clips: vec![open_clip],
                    bone_weights: None,
                    active_bones: Vec::new(),
                    autolayers: Vec::new(),
                    static_gpu_mats: None,
                    static_gpu_mats_end: None,
                }),
            ],
            autoplay_seqs: Vec::new(),
            default_seq: 0,
        };

        let mut mats = Vec::new();
        let zero_pp = [0.0f32; 4];
        // seq 0 (idle): VVD point (10, 20, 96) -> Source (96, 10, 20)
        let off_idle =
            anim.evaluate(0, 0, 0.0, 0.0, true, &zero_pp, &[], 0.0, 0.015, 0.0, &mut mats) as usize;
        let mi = mats[off_idle];
        let ix = mi[0][0] * 10.0 + mi[0][1] * 20.0 + mi[0][2] * 96.0 + mi[0][3];
        let iy = mi[1][0] * 10.0 + mi[1][1] * 20.0 + mi[1][2] * 96.0 + mi[1][3];
        let iz = mi[2][0] * 10.0 + mi[2][1] * 20.0 + mi[2][2] * 96.0 + mi[2][3];
        assert!((ix - 96.0).abs() < 1e-3 && (iy - 10.0).abs() < 1e-3 && (iz - 20.0).abs() < 1e-3);

        // seq 1 (open) started at tick 100; at tick 200 (1.5 s > 0.1 s duration), must stay clamped at Z = +60!
        let off_open =
            anim.evaluate(1, 100, 1.0, 0.0, true, &zero_pp, &[], 200.0, 0.015, 3.0, &mut mats)
                as usize;
        let ms = mats[off_open + 1];
        assert!((ms[2][3] - 60.0).abs() < 1e-3, "open door must stay held at +60, got {}", ms[2][3]);
    }

    #[test]
    fn player_anim_state_heavy_deployed_normalizes_speed_and_spins_barrel() {
        let mut st = PlayerAnimState::default();
        let cps = StanceCps {
            run: 1.875,
            crouch_walk: 1.0,
            stand: 0.5,
            airwalk: 1.0,
            jump_float: 1.0,
            deployed_stand: 0.5,
            deployed_run: 1.25,
            deployed_crouch_walk: 1.0,
            deployed_move_speed: 72.0,
        };
        // Start undeployed walking at 110 HU/s -> normalized against Heavy 230 HU/s (~0.48)
        st.update(
            100.0,
            0.015,
            [0.0; 3],
            [110.0, 0.0, 0.0],
            0.0,
            6,
            WeaponStance::Primary,
            AirMode::Ground,
            false,
            false,
            cps,
            PlayerGestureInput::default(),
        );
        assert!(st.deployed_blend.abs() < 1e-4);
        assert!(st.barrel_vel.abs() < 1e-4);
        assert!((st.move_x - (110.0 / 230.0)).abs() < 0.02);

        // Spin up for 0.9s (60 ticks @ 0.015s, past stock 0.75s windup): deployed_blend -> 1.0,
        // move_x -> 1.0 (110/72 clamped), and barrel_vel ramps to 20.0 rad/s while barrel_angle spins.
        for i in 1..=60 {
            st.update(
                100.0 + i as f64,
                0.015,
                [i as f32 * 1.65, 0.0, 0.0],
                [110.0, 0.0, 0.0],
                0.0,
                6,
                WeaponStance::Primary,
                AirMode::Ground,
                false,
                true,
                cps,
                PlayerGestureInput::default(),
            );
        }
        assert!((st.deployed_blend - 1.0).abs() < 1e-4);
        assert!((st.move_x - 1.0).abs() < 0.02);
        assert!((st.barrel_vel - 20.0).abs() < 1e-3);
        assert!(st.barrel_angle > 0.0 && st.barrel_angle < std::f32::consts::TAU);

        // Wind down for 1.05s (70 ticks): deployed_blend -> 0.0 and barrel coasts to 0.0 rad/s
        for i in 61..=130 {
            st.update(
                100.0 + i as f64,
                0.015,
                [i as f32 * 1.65, 0.0, 0.0],
                [0.0; 3],
                0.0,
                6,
                WeaponStance::Primary,
                AirMode::Ground,
                false,
                false,
                cps,
                PlayerGestureInput::default(),
            );
        }
        assert!(st.deployed_blend.abs() < 1e-4);
        assert!(st.barrel_vel.abs() < 1e-4);

        // Scoped Sniper (`class_id = 2`) enters deployed stance without spinning a barrel
        let mut sniper = PlayerAnimState::default();
        sniper.update(
            200.0,
            0.015,
            [0.0; 3],
            [80.0, 0.0, 0.0],
            0.0,
            2,
            WeaponStance::Primary,
            AirMode::Ground,
            false,
            true,
            StanceCps {
                deployed_move_speed: 80.0,
                ..cps
            },
            PlayerGestureInput::default(),
        );
        assert!((sniper.deployed_blend - 1.0).abs() < 1e-4);
        assert!((sniper.move_x - 1.0).abs() < 0.02);
        assert!(sniper.barrel_vel.abs() < 1e-4);
        assert!(sniper.barrel_angle.abs() < 1e-4);
    }

    #[test]
    fn overlay_seq_nested_aim_autolayers_crossfade_without_double_aim() {
        let ident = [0.0f32, 0.0, 0.0, 1.0];
        // Aim matrix 0 (idle): adds +10.0 Z on both bones; Aim matrix 1 (deployed): adds +20.0 Z
        let mk_aim = |dz: f32| AimMatrix {
            cols: 1,
            rows: 1,
            is_post: true,
            is_delta: true,
            has_pos_delta: true,
            yaw_keys: vec![0.0],
            pitch_keys: vec![0.0],
            bone_weights: vec![1.0, 1.0],
            active_bones: vec![(0, 1.0), (1, 1.0)],
            cells: vec![AimPose {
                pos: vec![[0.0, 0.0, dz], [0.0, 0.0, dz]],
                quat: vec![ident, ident],
            }],
            packed_pos: crate::cache::PodBuf::new(),
            packed_quat: crate::cache::PodBuf::new(),
        };
        let aims = [mk_aim(10.0), mk_aim(20.0)];

        // Mirrors `layer_attackStand_PRIMARY_spoolup` (partial weight 0.5 on bone 0, 1.0 on bone 1)
        let spool_layer = OverlaySeq {
            clip: Some(LocomotionClip::Single(AnimClip {
                fps: 30.0,
                num_frames: 2,
                num_bones: 2,
                looping: false,
                pos: vec![[0.0; 3], [0.0; 3], [0.0; 3], [0.0; 3]].into(),
                quat: vec![ident, ident, ident, ident].into(),
            })),
            cps: 2.0,
            duration_secs: 0.5,
            is_delta: false,
            is_post: false,
            is_looping: false,
            is_realtime: false,
            bone_weights: vec![0.5, 1.0],
            autolayers: Vec::new(),
            aim_autolayers: vec![
                CompiledAimLayer {
                    aim_idx: 0,
                    flags: STUDIO_AL_SPLINE,
                    pose_param: AutoLayerPoseParam::None,
                    start: 0.0,
                    peak: 0.0,
                    tail: 0.0,
                    end: 0.33,
                },
                CompiledAimLayer {
                    aim_idx: 1,
                    flags: STUDIO_AL_SPLINE,
                    pose_param: AutoLayerPoseParam::None,
                    start: 0.0,
                    peak: 0.33,
                    tail: 1.0,
                    end: 1.0,
                },
            ],
        };

        // Base pose already has deployed aim (+20 Z) applied. At cycle = 0.50 (100% deployed aim),
        // BOTH partial-weight bone 0 (bw=0.5) AND full-weight bone 1 (bw=1.0) must stay at exact +20 Z!
        let mut p_mid = [[0.0, 0.0, 20.0], [0.0, 0.0, 20.0]];
        let mut q_mid = [ident, ident];
        spool_layer.apply(0.50, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, &aims, &mut p_mid, &mut q_mid);
        assert!(
            (p_mid[0][2] - 20.0).abs() < 1e-4,
            "partial-weight bone double-aimed: {}",
            p_mid[0][2]
        );
        assert!((p_mid[1][2] - 20.0).abs() < 1e-4);

        // At cycle = 0.165 (halfway through 0..0.33 spline), bone 1 sees 50% idle (+10) + 50% deployed (+20) = +15 Z
        let mut p_xf = [[0.0, 0.0, 20.0], [0.0, 0.0, 20.0]];
        let mut q_xf = [ident, ident];
        spool_layer.apply(0.165, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, &aims, &mut p_xf, &mut q_xf);
        assert!((p_xf[1][2] - 15.0).abs() < 1e-3);
        // Bone 0 blends 50% base (+20) + 50% layer (+15) = +17.5 Z (never exceeds 20!)
        assert!((p_xf[0][2] - 17.5).abs() < 1e-3);
    }

    #[test]
    fn bonemerge_onto_skeleton_ex_spins_only_barrel_around_local_z() {
        let ident = [0.0f32, 0.0, 0.0, 1.0];
        let parent_globals = [IDENTITY_3X4];
        let mut parent_map = FxHashMap::default();
        parent_map.insert("weapon_bone".to_string(), 0usize);

        let child_bones = [
            MdlBone {
                name: "weapon_bone".into(),
                parent: -1,
                pos: [0.0; 3],
                quat: ident,
                rot: [0.0; 3],
                pos_scale: [1.0; 3],
                rot_scale: [1.0; 3],
                pose_to_bone: IDENTITY_3X4,
            },
            MdlBone {
                name: "barrel".into(),
                parent: 0,
                pos: [0.0, -7.765, 20.0],
                quat: ident,
                rot: [0.0; 3],
                pos_scale: [1.0; 3],
                rot_scale: [1.0; 3],
                pose_to_bone: [
                    [1.0, 0.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0, 7.765],
                    [0.0, 0.0, 1.0, -20.0],
                ],
            },
            MdlBone {
                name: "ammo_drum".into(),
                parent: 0,
                pos: [0.0, 5.0, 10.0],
                quat: ident,
                rot: [0.0; 3],
                pos_scale: [1.0; 3],
                rot_scale: [1.0; 3],
                pose_to_bone: [
                    [1.0, 0.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0, -5.0],
                    [0.0, 0.0, 1.0, -10.0],
                ],
            },
        ];

        let mut mats = Vec::new();
        let res = bonemerge_onto_skeleton_ex(
            &parent_globals,
            &parent_map,
            Some(0),
            &child_bones,
            64,
            std::f32::consts::PI,
            &mut mats,
        )
        .expect("skinned bonemerge");
        let BoneMergeResult::Skinned(boff) = res else {
            panic!("expected Skinned result for 3-bone weapon");
        };
        let b = boff as usize;

        // weapon_bone and ammo_drum stay identity
        assert!((mats[b][0][0] - 1.0).abs() < 1e-4 && (mats[b][1][1] - 1.0).abs() < 1e-4);
        assert!((mats[b + 2][0][0] - 1.0).abs() < 1e-4 && (mats[b + 2][1][1] - 1.0).abs() < 1e-4);

        // A vertex at (2.0, -7.765, 30.0) on the barrel ring rotates 180 deg around Z centered at
        // (0.0, -7.765, *) -> (-2.0, -7.765, 30.0)!
        let mb = mats[b + 1];
        let vx = mb[0][0] * 2.0 + mb[0][1] * -7.765 + mb[0][2] * 30.0 + mb[0][3];
        let vy = mb[1][0] * 2.0 + mb[1][1] * -7.765 + mb[1][2] * 30.0 + mb[1][3];
        let vz = mb[2][0] * 2.0 + mb[2][1] * -7.765 + mb[2][2] * 30.0 + mb[2][3];
        assert!((vx + 2.0).abs() < 1e-3, "vx={vx}");
        assert!((vy + 7.765).abs() < 1e-3, "vy={vy}");
        assert!((vz - 30.0).abs() < 1e-3, "vz={vz}");
    }

    #[test]
    fn viewmodel_anim_set_uses_loop_elapsed_for_looping_sequences() {
        let ident = [0.0f32, 0.0, 0.0, 1.0];
        let bone = MdlBone {
            name: "weapon_bone".into(),
            parent: -1,
            pos: [0.0; 3],
            quat: ident,
            rot: [0.0; 3],
            pos_scale: [1.0; 3],
            rot_scale: [1.0; 3],
            pose_to_bone: IDENTITY_3X4,
        };
        let mk_clip = |looping: bool| AnimClip {
            fps: 10.0,
            num_frames: 5,
            num_bones: 1,
            looping,
            pos: (0..5).map(|f| [f as f32, 0.0, 0.0]).collect::<Vec<_>>().into(),
            quat: vec![ident; 5].into(),
        };
        let mut seq_clips = HashMap::new();
        seq_clips.insert(25u16, mk_clip(true)); // looping `m_spool_idle`
        seq_clips.insert(22u16, mk_clip(false)); // one-shot `m_spool_up`
        let vm = ViewModelAnimSet {
            mesh_bones: vec![bone],
            bone_name_to_idx: FxHashMap::from_iter([("weapon_bone".into(), 0)]),
            weapon_bone_idx: Some(0),
            weapon_bone_l_idx: None,
            seq_clips,
            fire_seqs: HashSet::new(),
            fallback_idle: mk_clip(true),
        };

        let mut mats = Vec::new();
        let mut globals = Vec::new();
        // Even with elapsed_secs == 0.0 (m_nAnimationParity bumped every tick!), looping seq 25
        // advances via loop_elapsed_secs = 0.25s -> frame 2.5 (wrapping cleanly across 4-frame span)!
        vm.evaluate_sequence(25, 0.0, 0.25, 1.0, &mut mats, &mut globals);
        assert!((globals[0][0][3] - 2.5).abs() < 1e-4, "pos_x={}", globals[0][0][3]);

        // Wrapping past full 4-frame loop (0.55s = 5.5 frames -> 1.5 mod 4)
        vm.evaluate_sequence(25, 0.0, 0.55, 1.0, &mut mats, &mut globals);
        assert!((globals[0][0][3] - 1.5).abs() < 1e-4, "pos_x={}", globals[0][0][3]);

        // One-shot seq 22 uses elapsed_secs (NOT loop_elapsed_secs) and clamps at final frame 4.0
        vm.evaluate_sequence(22, 0.1, 0.9, 1.0, &mut mats, &mut globals);
        assert!((globals[0][0][3] - 1.0).abs() < 1e-4, "pos_x={}", globals[0][0][3]);
        vm.evaluate_sequence(22, 2.0, 2.0, 1.0, &mut mats, &mut globals);
        assert!((globals[0][0][3] - 4.0).abs() < 1e-4, "pos_x={}", globals[0][0][3]);
    }

    #[test]
    fn classify_weapon_stance_covers_spy_knives_and_engineer_building_pda() {
        // Every Spy knife variant must resolve to Melee so `Melee_Overhand_Swing` plays on backstab
        for knife in [
            "models/weapons/c_models/c_knife/c_knife.mdl",
            "models/workshop/weapons/c_models/c_eternal_reward/c_eternal_reward.mdl",
            "models/workshop_partner/weapons/c_models/c_shogun_kunai/c_shogun_kunai.mdl",
            "models/workshop/weapons/c_models/c_switchblade/c_switchblade.mdl",
            "models/workshop/weapons/c_models/c_voodoo_pin/c_voodoo_pin.mdl",
            "models/workshop/weapons/c_models/c_acr_hookblade/c_acr_hookblade.mdl",
            "models/workshop/weapons/c_models/c_xms_cold_shoulder/c_xms_cold_shoulder.mdl",
            "models/workshop/weapons/c_models/c_ava_roseknife/c_ava_roseknife.mdl",
        ] {
            assert_eq!(classify_weapon_stance(8, knife), WeaponStance::Melee, "{knife}");
        }
        // Spy Sappers -> Building (`stand_SAPPER`), Disguise Kit -> PDA (`stand_PDA`)
        assert_eq!(
            classify_weapon_stance(8, "models/weapons/c_models/c_sapper/c_sapper.mdl"),
            WeaponStance::Building
        );
        assert_eq!(
            classify_weapon_stance(8, "models/weapons/c_models/c_p2rec/c_p2rec.mdl"),
            WeaponStance::Building
        );
        assert_eq!(
            classify_weapon_stance(8, "models/weapons/w_models/w_cigarette_case.mdl"),
            WeaponStance::Pda
        );

        // Engineer toolbox -> Building, Build/Destroy PDAs -> PDA, Short Circuit & Lugermorph -> Secondary
        assert_eq!(
            classify_weapon_stance(9, "models/weapons/c_models/c_toolbox/c_toolbox.mdl"),
            WeaponStance::Building
        );
        assert_eq!(
            classify_weapon_stance(9, "models/weapons/c_models/c_builder/c_builder.mdl"),
            WeaponStance::Pda
        );
        assert_eq!(
            classify_weapon_stance(9, "models/weapons/c_models/c_pda_engineer/c_pda_engineer.mdl"),
            WeaponStance::Pda
        );
        assert_eq!(
            classify_weapon_stance(9, "models/workshop_partner/weapons/c_models/c_dex_arm/c_dex_arm.mdl"),
            WeaponStance::Secondary
        );
        assert_eq!(
            classify_weapon_stance(9, "models/workshop/weapons/c_models/c_ttg_max_gun/c_ttg_max_gun.mdl"),
            WeaponStance::Secondary
        );
    }

    #[test]
    fn loads_tf2_spy_backstab_and_engineer_building_carry_animations() {
        let tf_dir = std::path::PathBuf::from(std::env::var("HOME").unwrap_or_default())
            .join(".local/share/Steam/steamapps/common/Team Fortress 2/tf");
        if !tf_dir.join("tf2_misc_dir.vpk").exists() {
            return;
        }
        let assets = AssetStore::open_tf2(&tf_dir, None);

        // 1. Spy third-person backstab (`Melee_Overhand_Swing`) raises knife overhead then drives forward
        let spy_bones = parse_mdl_bones(&assets.read_file("models/player/spy.mdl").unwrap());
        let spy = ClassAnimSet::load(&assets, "spy", spy_bones).expect("load spy anims");
        let backstab = spy.stances[2]
            .attack_secondary
            .as_ref()
            .expect("Spy Melee_Overhand_Swing must decode");
        assert!(backstab.duration_secs > 0.7 && backstab.duration_secs < 1.1);
        assert!(spy.building_stance.is_some(), "Spy Sapper stance must decode");
        assert!(spy.pda_stance.is_some(), "Spy PDA stance must decode");

        let hand_r = spy.bone_name_to_idx["bip_hand_r"];
        let eval_spy_hand_r = |action: Option<(ActionGestureKind, f32, u8)>| -> [f32; 3] {
            let mut st = PlayerAnimState::default();
            st.update(
                100.0,
                0.015,
                [0.0; 3],
                [0.0; 3],
                0.0,
                8,
                WeaponStance::Melee,
                AirMode::Ground,
                false,
                false,
                spy.stance_cps(WeaponStance::Melee),
                PlayerGestureInput {
                    action,
                    ..Default::default()
                },
            );
            let mut gpu = Vec::new();
            let mut glob = Vec::new();
            spy.evaluate_pose(&st, 0.0, 0.0, &mut gpu, &mut glob);
            let m = glob[hand_r];
            [m[0][3], m[1][3], m[2][3]]
        };
        let idle_hr = eval_spy_hand_r(None);
        let slash_hr = eval_spy_hand_r(Some((ActionGestureKind::AttackPrimary, 0.25, 0)));
        let stab_up = eval_spy_hand_r(Some((ActionGestureKind::AttackSecondary, 0.05, 0)));
        let stab_down = eval_spy_hand_r(Some((ActionGestureKind::AttackSecondary, 0.25, 0)));
        assert!(
            stab_up[2] > idle_hr[2] + 10.0,
            "backstab windup should raise hand above idle: up={stab_up:?}, idle={idle_hr:?}"
        );
        assert!(
            stab_down[0] > idle_hr[0] + 25.0 && stab_down[2] + 8.0 < slash_hr[2],
            "backstab strike should lunge downward distinctly from slash: down={stab_down:?}, slash={slash_hr:?}"
        );

        // 2. Engineer building placement (`BUILDING`) vs building carry (`BUILDING_DEPLOYED`)
        let eng_bones = parse_mdl_bones(&assets.read_file("models/player/engineer.mdl").unwrap());
        let eng = ClassAnimSet::load(&assets, "engineer", eng_bones).expect("load engineer anims");
        assert!(eng.building_stance.is_some(), "Engineer BUILDING stance must decode");
        assert!(
            eng.building_deployed_stance.is_some(),
            "Engineer BUILDING_DEPLOYED carry stance must decode"
        );
        assert!(eng.pda_stance.is_some(), "Engineer PDA stance must decode");

        let e_wb = eng.weapon_bone_idx.expect("engineer weapon_bone");
        let e_hl = eng.bone_name_to_idx["bip_hand_l"];
        let eval_eng = |stance: WeaponStance, vel: [f32; 3]| -> ([f32; 3], [f32; 3], f32) {
            let mut st = PlayerAnimState::default();
            st.update(
                100.0,
                0.015,
                [0.0; 3],
                vel,
                0.0,
                9,
                stance,
                AirMode::Ground,
                false,
                false,
                eng.stance_cps(stance),
                PlayerGestureInput::default(),
            );
            let mut gpu = Vec::new();
            let mut glob = Vec::new();
            eng.evaluate_pose(&st, 0.0, 0.0, &mut gpu, &mut glob);
            let wb = glob[e_wb];
            let hl = glob[e_hl];
            ([wb[0][3], wb[1][3], wb[2][3]], [hl[0][3], hl[1][3], hl[2][3]], st.move_x)
        };
        let (place_wb, place_hl, _) = eval_eng(WeaponStance::Building, [0.0; 3]);
        let (carry_wb, carry_hl, _) = eval_eng(WeaponStance::BuildingDeployed, [0.0; 3]);
        let (_, _, carry_mx) = eval_eng(WeaponStance::BuildingDeployed, [270.0, 0.0, 0.0]);
        assert!(
            carry_wb[2] > place_wb[2] + 15.0 && carry_hl[2] > place_hl[2] + 20.0,
            "BUILDING_DEPLOYED must hoist toolbox onto shoulder: carry=({carry_wb:?},{carry_hl:?}), place=({place_wb:?},{place_hl:?})"
        );
        assert!(
            (carry_mx - 1.0).abs() < 1e-3,
            "Engineer hauling at 270 HU/s (90% max speed) should normalize move_x to 1.0, got {carry_mx}"
        );
    }

    #[test]
    fn loads_tf2_sentry_and_teleporter_pose_autolayers_overlays_and_includes() {
        let tf_dir = std::path::PathBuf::from(std::env::var("HOME").unwrap_or_default())
            .join(".local/share/Steam/steamapps/common/Team Fortress 2/tf");
        if !tf_dir.join("tf2_misc_dir.vpk").exists() {
            return;
        }
        let assets = AssetStore::open_tf2(&tf_dir, None);

        let load_prop = |path: &str| -> PropAnimSet {
            let mdl = assets.read_file(path).expect(path);
            let bones = parse_mdl_bones(&mdl);
            match PropAnimSet::load_pose(&assets, path, bones) {
                PropPose::Animated(a) => a,
                other => panic!("{path} must load as PropPose::Animated, got {other:?}"),
            }
        };
        let find_bone = |a: &PropAnimSet, name: &str| -> usize {
            a.mesh_bones
                .iter()
                .position(|b| b.name.eq_ignore_ascii_case(name))
                .unwrap_or_else(|| panic!("bone {name} missing"))
        };
        // Transform a rest-pose point on `bone` through its skinning matrix `m = global * pose_to_bone`
        let bone_rest_pos = |a: &PropAnimSet, bi: usize| -> [f32; 3] {
            // Invert rigid `pose_to_bone` to get rest-pose bone origin in model space
            let p2b = a.mesh_bones[bi].pose_to_bone;
            let t = [p2b[0][3], p2b[1][3], p2b[2][3]];
            [
                -(p2b[0][0] * t[0] + p2b[1][0] * t[1] + p2b[2][0] * t[2]),
                -(p2b[0][1] * t[0] + p2b[1][1] * t[1] + p2b[2][1] * t[2]),
                -(p2b[0][2] * t[0] + p2b[1][2] * t[1] + p2b[2][2] * t[2]),
            ]
        };
        let xform_pt = |m: [[f32; 4]; 3], p: [f32; 3]| -> [f32; 3] {
            [
                m[0][0] * p[0] + m[0][1] * p[1] + m[0][2] * p[2] + m[0][3],
                m[1][0] * p[0] + m[1][1] * p[1] + m[1][2] * p[2] + m[1][3],
                m[2][0] * p[0] + m[2][1] * p[1] + m[2][2] * p[2] + m[2][3],
            ]
        };

        // 1. Level 1 Sentry (`sentry1.mdl`): aim_yaw + aim_pitch autolayers & `fire` overlay
        let s1 = load_prop("models/buildables/sentry1.mdl");
        assert_eq!(s1.pose_params.len(), 2);
        let b_root = find_bone(&s1, "root");
        let b_muzzle = find_bone(&s1, "turret_muzzle");
        let muzzle_rest = bone_rest_pos(&s1, b_muzzle);
        let root_rest = bone_rest_pos(&s1, b_root);

        let eval_s1 = |pitch_n: f32, yaw_n: f32, ov: &[PropAnimOverlay]| -> ([f32; 3], [f32; 3]) {
            let mut mats = Vec::new();
            let off = s1.evaluate(
                0,
                0,
                1.0,
                0.0,
                false,
                &[pitch_n, yaw_n, 0.0, 0.0],
                ov,
                0.0,
                0.015,
                0.0,
                &mut mats,
            ) as usize;
            (
                xform_pt(mats[off + b_root], root_rest),
                xform_pt(mats[off + b_muzzle], muzzle_rest),
            )
        };
        let (r_fwd, m_fwd) = eval_s1(0.5, 0.5, &[]);
        let (r_left, m_left) = eval_s1(0.5, 0.25, &[]);   // -90 deg aim_yaw -> turret turns left (+Y)
        let (r_right, m_right) = eval_s1(0.5, 0.75, &[]); // +90 deg aim_yaw -> turret turns right (-Y)
        let (r_back, m_back) = eval_s1(0.5, 0.0, &[]);    // -180 deg aim_yaw -> turret faces back (-X)
        let (_, m_up) = eval_s1(1.0, 0.5, &[]);           // +50 deg aim_pitch -> muzzle aims up (+Z)
        let (_, m_down) = eval_s1(0.0, 0.5, &[]);         // -50 deg aim_pitch -> muzzle aims down (-Z)
        let (_, m_mid45) = eval_s1(0.5, 0.625, &[]);      // +45 deg aim_yaw -> smooth midpoint!

        eprintln!(
            "[sentry1] fwd={m_fwd:?} left={m_left:?} right={m_right:?} back={m_back:?} mid45={m_mid45:?} up={m_up:?} down={m_down:?}"
        );

        // Tripod root must stay stationary while turret rotates!
        for r in [r_left, r_right, r_back] {
            for k in 0..3 {
                assert!((r[k] - r_fwd[k]).abs() < 1e-3, "sentry tripod root must not move");
            }
        }
        // Compute exact horizontal rotation pivot (upper_telescope_01 center) from fwd & back
        let pivot = [0.5 * (m_fwd[0] + m_back[0]), 0.5 * (m_fwd[1] + m_back[1])];
        let rel = |p: [f32; 3]| [p[0] - pivot[0], p[1] - pivot[1]];
        let rf = rel(m_fwd);
        let rl = rel(m_left);
        let rr = rel(m_right);
        let rb = rel(m_back);
        let r45 = rel(m_mid45);
        // Exact 90° CCW (left: (-y, x)), 90° CW (right: (y, -x)), 180° (back: (-x, -y)), and 45° CW!
        assert!(rf[0] > 10.0, "fwd muzzle offset from pivot must be +X: {rf:?}");
        assert!((rl[0] + rf[1]).abs() < 0.2 && (rl[1] - rf[0]).abs() < 0.2, "left must be exact +90° CCW: fwd={rf:?} left={rl:?}");
        assert!((rr[0] - rf[1]).abs() < 0.2 && (rr[1] + rf[0]).abs() < 0.2, "right must be exact -90° CW: fwd={rf:?} right={rr:?}");
        assert!((rb[0] + rf[0]).abs() < 0.2 && (rb[1] + rf[1]).abs() < 0.2, "back must be exact 180°: fwd={rf:?} back={rb:?}");
        let c45 = std::f32::consts::FRAC_1_SQRT_2;
        let exp45 = [rf[0] * c45 + rf[1] * c45, -rf[0] * c45 + rf[1] * c45];
        assert!(
            (r45[0] - exp45[0]).abs() < 0.2 && (r45[1] - exp45[1]).abs() < 0.2,
            "+45° CW must match exact SLERP rotation: got={r45:?} exp={exp45:?}"
        );
        // Pitch up raises muzzle Z, pitch down lowers muzzle Z
        assert!(m_up[2] > m_fwd[2] + 7.5, "pitch up must raise muzzle Z: up={m_up:?} fwd={m_fwd:?}");
        assert!(m_down[2] + 8.0 < m_fwd[2], "pitch down must lower muzzle Z: down={m_down:?} fwd={m_fwd:?}");

        // Server `fire` overlay (Seq[1]) must recoil `turret_muzzle` along -X!
        let fire_ov = [PropAnimOverlay {
            sequence: 1,
            order: 0,
            cycle: 0.12,
            weight: 1.0,
        }];
        let (_, m_fire) = eval_s1(0.5, 0.5, &fire_ov);
        let recoil_dist = ((m_fire[0] - m_fwd[0]).powi(2)
            + (m_fire[1] - m_fwd[1]).powi(2)
            + (m_fire[2] - m_fwd[2]).powi(2))
        .sqrt();
        eprintln!("[sentry1] fire recoil muzzle={m_fire:?} delta={recoil_dist:.2}");
        assert!(
            recoil_dist > 1.0,
            "sentry1 fire overlay must visibly recoil muzzle: fwd={m_fwd:?}, fire={m_fire:?}"
        );

        // 2. Level 1 Building (`sentry1_heavy.mdl` -> `$includemodel sentry1_animations.mdl`, Seq[2] = `build`)
        let s1h = load_prop("models/buildables/sentry1_heavy.mdl");
        assert!(s1h.sequences.len() >= 8, "sentry1_heavy must merge sentry1_animations sequences");
        let b_tback = find_bone(&s1h, "turret_back");
        let tback_rest = bone_rest_pos(&s1h, b_tback);
        let eval_s1h = |cycle: f32| -> [f32; 3] {
            let mut mats = Vec::new();
            let off = s1h.evaluate(
                2,
                0,
                1.0,
                cycle,
                false,
                &[0.5, 0.5, 0.0, 0.0],
                &[],
                0.0,
                0.015,
                0.0,
                &mut mats,
            ) as usize;
            xform_pt(mats[off + b_tback], tback_rest)
        };
        let b0 = eval_s1h(0.0);
        let b1 = eval_s1h(1.0);
        eprintln!("[sentry1_heavy build] cycle=0.0 turret_back={b0:?} -> cycle=1.0 turret_back={b1:?}");
        assert!(
            b1[2] > b0[2] + 15.0,
            "sentry1_heavy build seq[2] must raise turret from toolbox: c0={b0:?} c1={b1:?}"
        );

        // 3. Level 2 & 3 Sentries (`sentry2.mdl`, `sentry3.mdl`, `sentry2_heavy.mdl`, `sentry3_heavy.mdl`)
        let s2 = load_prop("models/buildables/sentry2.mdl");
        let b_gun_l2 = find_bone(&s2, "S2chaingunL_02");
        let mut mats2 = Vec::new();
        let o2_a = s2.evaluate(0, 0, 1.0, 0.0, false, &[0.5, 0.5, 0.0, 0.0], &[], 0.0, 0.015, 0.0, &mut mats2) as usize;
        let o2_b = s2.evaluate(0, 0, 1.0, 0.0, false, &[0.5, 0.75, 0.0, 0.0], &[], 0.0, 0.015, 0.0, &mut mats2) as usize;
        let o2_fire = s2.evaluate(
            0, 0, 1.0, 0.0, false, &[0.5, 0.5, 0.0, 0.0],
            &[PropAnimOverlay { sequence: 1, order: 0, cycle: 0.25, weight: 1.0 }],
            0.0, 0.015, 0.0, &mut mats2,
        ) as usize;
        let g2_rest = bone_rest_pos(&s2, b_gun_l2);
        let g2_a = xform_pt(mats2[o2_a + b_gun_l2], g2_rest);
        let g2_b = xform_pt(mats2[o2_b + b_gun_l2], g2_rest);
        let yaw_move_2 = ((g2_a[0] - g2_b[0]).powi(2) + (g2_a[1] - g2_b[1]).powi(2)).sqrt();
        assert!(yaw_move_2 > 10.0, "sentry2 must rotate turret on aim_yaw: a={g2_a:?} b={g2_b:?}");
        // Minigun barrel must spin during `fire` overlay (rotation columns differ from idle!)
        let mf = mats2[o2_fire + b_gun_l2];
        let ma = mats2[o2_a + b_gun_l2];
        let rot_diff_2: f32 = (0..3)
            .flat_map(|c| (0..3).map(move |r| (mf[c][r] - ma[c][r]).abs()))
            .sum();
        assert!(rot_diff_2 > 0.5, "sentry2 fire overlay must spin minigun barrels, rot_diff={rot_diff_2}");

        let s3 = load_prop("models/buildables/sentry3.mdl");
        let b_rkt = find_bone(&s3, "boxRocket");
        let rkt_rest = bone_rest_pos(&s3, b_rkt);
        let mut mats3 = Vec::new();
        let o3_idle = s3.evaluate(0, 0, 1.0, 0.0, false, &[0.5, 0.5, 0.0, 0.0], &[], 0.0, 0.015, 0.0, &mut mats3) as usize;
        let o3_rkt = s3.evaluate(
            0, 0, 1.0, 0.0, false, &[0.5, 0.5, 0.0, 0.0],
            &[PropAnimOverlay { sequence: 3, order: 0, cycle: 0.1, weight: 1.0 }],
            0.0, 0.015, 0.0, &mut mats3,
        ) as usize;
        let r3_idle = xform_pt(mats3[o3_idle + b_rkt], rkt_rest);
        let r3_fire = xform_pt(mats3[o3_rkt + b_rkt], rkt_rest);
        let rkt_move = ((r3_fire[0] - r3_idle[0]).powi(2) + (r3_fire[1] - r3_idle[1]).powi(2) + (r3_fire[2] - r3_idle[2]).powi(2)).sqrt();
        assert!(rkt_move > 1.0, "sentry3 fire_rocket overlay must move rocket pod: idle={r3_idle:?} fire={r3_fire:?}");

        // Upgrade models must load as Animated and respect pose params
        let _s2h = load_prop("models/buildables/sentry2_heavy.mdl");
        let _s3h = load_prop("models/buildables/sentry3_heavy.mdl");

        // 4. Teleporter (`teleporter_light.mdl`): `direction` pose parameter rotates arrow bone!
        let tp = load_prop("models/buildables/teleporter_light.mdl");
        let b_dir = find_bone(&tp, "direction");
        let mut matst = Vec::new();
        let ot_a = tp.evaluate(2, 0, 1.0, 0.0, true, &[0.5, 0.0, 0.0, 0.0], &[], 0.0, 0.015, 0.0, &mut matst) as usize;
        let ot_b = tp.evaluate(2, 0, 1.0, 0.0, true, &[0.75, 0.0, 0.0, 0.0], &[], 0.0, 0.015, 0.0, &mut matst) as usize;
        let mtb = matst[ot_b + b_dir];
        let mta = matst[ot_a + b_dir];
        let tp_diff: f32 = (0..3)
            .flat_map(|c| (0..3).map(move |r| (mtb[c][r] - mta[c][r]).abs()))
            .sum();
        assert!(tp_diff > 1.0, "teleporter_light direction pose param must rotate arrow bone, diff={tp_diff}");
    }

    #[test]
    fn demoman_weapon_stance_matches_valve_items_game_swap() {
        // Valve `items_game.txt` swaps Demoman's animation slots:
        // Grenade Launchers use `ACT_MP_*_SECONDARY`, Stickybomb Launchers use `ACT_MP_*_PRIMARY`!
        assert_eq!(
            classify_weapon_stance(4, "models/weapons/c_models/c_grenadelauncher/c_grenadelauncher.mdl"),
            WeaponStance::Secondary
        );
        assert_eq!(
            classify_weapon_stance(4, "models/weapons/c_models/c_lochnload/c_lochnload.mdl"),
            WeaponStance::Secondary
        );
        assert_eq!(
            classify_weapon_stance(4, "models/workshop/weapons/c_models/c_quadball/c_quadball.mdl"),
            WeaponStance::Secondary
        );
        assert_eq!(
            classify_weapon_stance(4, "models/weapons/c_models/c_demo_cannon/c_demo_cannon.mdl"),
            WeaponStance::Secondary
        );
        assert_eq!(
            classify_weapon_stance(4, "models/weapons/c_models/c_stickybomb_launcher/c_stickybomb_launcher.mdl"),
            WeaponStance::Primary
        );
        assert_eq!(
            classify_weapon_stance(4, "models/workshop/weapons/c_models/c_kingmaker_sticky/c_kingmaker_sticky.mdl"),
            WeaponStance::Primary
        );
        assert_eq!(
            classify_weapon_stance(4, "models/weapons/c_models/c_bottle/c_bottle.mdl"),
            WeaponStance::Melee
        );
    }
}
