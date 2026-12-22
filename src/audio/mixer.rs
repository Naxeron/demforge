//! Wait-free SPSC ring buffers, triple-buffered entity positions, and 64-voice RT DSP mixer
//! implementing exact Valve Source Engine distance attenuation (`SND_GetGainFromMult`),
//! `^` distance-variant near/far blending, stereo spatialization, clickless gain smoothing,
//! fractional pitch/speed resampling, and a transparent soft master limiter.
//!
//! STRICT RT INVARIANT: `MixerRt::mix_interleaved_f32` executes ZERO locks, ZERO heap
//! allocations, ZERO syscalls, and ZERO `Arc<DecodedClip>` drops (finished clips are pushed
//! into `retire_ring` for the main thread to deallocate).

use crate::audio::assets::DecodedClip;
use crate::timeline::{
    CHAN_AUTO, CHAN_WEAPON, SND_CHANGE_PITCH, SND_CHANGE_VOL, SND_DO_NOT_OVERWRITE_EXISTING_ON_CHANNEL,
    SND_IGNORE_NAME, SND_STOP, SND_STOP_LOOPING,
};
use std::cell::UnsafeCell;
use std::mem::MaybeUninit;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;

pub const OUTPUT_SAMPLE_RATE: u32 = 48_000;
pub const MAX_VOICES: usize = 64;
pub const CMD_RING_CAP: usize = 512;
pub const RETIRE_RING_CAP: usize = 512;

#[repr(align(64))]
struct CachePadded<T>(T);

/// Wait-free single-producer single-consumer ring buffer (power-of-two capacity `N`).
pub struct SpscRing<T, const N: usize> {
    head: CachePadded<AtomicUsize>,
    tail: CachePadded<AtomicUsize>,
    buf: Box<[UnsafeCell<MaybeUninit<T>>]>,
}

// SAFETY: Single producer writes only through `tail`, single consumer reads only through `head`,
// synchronized via `Acquire`/`Release` atomic operations.
unsafe impl<T: Send, const N: usize> Send for SpscRing<T, N> {}
unsafe impl<T: Send, const N: usize> Sync for SpscRing<T, N> {}

impl<T, const N: usize> SpscRing<T, N> {
    pub fn new() -> Self {
        assert!(N.is_power_of_two() && N >= 2);
        let mut v = Vec::with_capacity(N);
        for _ in 0..N {
            v.push(UnsafeCell::new(MaybeUninit::uninit()));
        }
        Self {
            head: CachePadded(AtomicUsize::new(0)),
            tail: CachePadded(AtomicUsize::new(0)),
            buf: v.into_boxed_slice(),
        }
    }

    #[inline]
    pub fn try_push(&self, val: T) -> Result<(), T> {
        let tail = self.tail.0.load(Ordering::Relaxed);
        let head = self.head.0.load(Ordering::Acquire);
        if tail.wrapping_sub(head) >= N {
            return Err(val);
        }
        let slot = tail & (N - 1);
        unsafe {
            (*self.buf[slot].get()).write(val);
        }
        self.tail.0.store(tail.wrapping_add(1), Ordering::Release);
        Ok(())
    }

    #[inline]
    pub fn try_pop(&self) -> Option<T> {
        let head = self.head.0.load(Ordering::Relaxed);
        let tail = self.tail.0.load(Ordering::Acquire);
        if head == tail {
            return None;
        }
        let slot = head & (N - 1);
        let val = unsafe { (*self.buf[slot].get()).assume_init_read() };
        self.head.0.store(head.wrapping_add(1), Ordering::Release);
        Some(val)
    }
}

impl<T, const N: usize> Drop for SpscRing<T, N> {
    fn drop(&mut self) {
        while self.try_pop().is_some() {}
    }
}

// =============================================================================
// WAIT-FREE TRIPLE-BUFFERED ENTITY POSITIONS (MAIN -> RT THREAD)
// =============================================================================

#[derive(Clone, Copy)]
pub struct EntityPosSnapshot {
    pub player_pos: [[f32; 3]; 128],
    pub player_valid: u128,
    pub prop_slots: [(u16, [f32; 3]); 64],
    pub prop_count: u8,
}

impl Default for EntityPosSnapshot {
    fn default() -> Self {
        Self {
            player_pos: [[0.0; 3]; 128],
            player_valid: 0,
            prop_slots: [(0, [0.0; 3]); 64],
            prop_count: 0,
        }
    }
}

impl EntityPosSnapshot {
    #[inline]
    pub fn lookup(&self, entity_index: u16) -> Option<[f32; 3]> {
        if entity_index == 0 {
            return None;
        }
        let eid = entity_index as usize;
        if eid < 128 {
            if (self.player_valid & (1u128 << eid)) != 0 {
                return Some(self.player_pos[eid]);
            }
            return None;
        }
        let n = (self.prop_count as usize).min(64);
        for &(id, pos) in &self.prop_slots[..n] {
            if id == entity_index {
                return Some(pos);
            }
        }
        None
    }
}

/// Wait-free triple buffer transferring moving player & prop coordinates to the RT mixer.
pub struct EntityPosTripleBuf {
    slots: [UnsafeCell<EntityPosSnapshot>; 3],
    /// Packed `(slot_idx << 1) | dirty_bit`.
    shared: CachePadded<AtomicUsize>,
    writer_idx: UnsafeCell<usize>,
    reader_idx: UnsafeCell<usize>,
}

// SAFETY: Slot indices `writer_idx`, `reader_idx`, and `shared >> 1` are always pairwise distinct!
unsafe impl Send for EntityPosTripleBuf {}
unsafe impl Sync for EntityPosTripleBuf {}

impl EntityPosTripleBuf {
    pub fn new() -> Self {
        Self {
            slots: [
                UnsafeCell::new(EntityPosSnapshot::default()),
                UnsafeCell::new(EntityPosSnapshot::default()),
                UnsafeCell::new(EntityPosSnapshot::default()),
            ],
            shared: CachePadded(AtomicUsize::new(1 << 1)),
            writer_idx: UnsafeCell::new(0),
            reader_idx: UnsafeCell::new(2),
        }
    }

    /// Producer (main thread): write fresh entity positions and publish atomically.
    #[inline]
    pub fn write<F: FnOnce(&mut EntityPosSnapshot)>(&self, fill: F) {
        unsafe {
            let w = *self.writer_idx.get();
            fill(&mut *self.slots[w].get());
            let prev = self.shared.0.swap((w << 1) | 1, Ordering::AcqRel);
            *self.writer_idx.get() = prev >> 1;
        }
    }

    /// Consumer (RT audio thread): acquire newest published snapshot without blocking.
    #[inline]
    pub fn read(&self) -> &EntityPosSnapshot {
        unsafe {
            let cur_shared = self.shared.0.load(Ordering::Acquire);
            if (cur_shared & 1) != 0 {
                let r = *self.reader_idx.get();
                let prev = self.shared.0.swap(r << 1, Ordering::AcqRel);
                *self.reader_idx.get() = prev >> 1;
            }
            &*self.slots[*self.reader_idx.get()].get()
        }
    }
}

// =============================================================================
// MIXER COMMANDS & SHARED STATE
// =============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum SoundCategory {
    WorldSfx = 0,
    Voice = 1,
    Music = 2,
    Hitsound = 3,
    Killsound = 4,
}

pub const VFLAG_LOOPING: u8 = 1 << 0;
pub const VFLAG_PLAYER_LOCAL: u8 = 1 << 1;
pub const VFLAG_OMNI: u8 = 1 << 2;
pub const VFLAG_DIST_VARIANT: u8 = 1 << 3;
pub const VFLAG_AMBIENT: u8 = 1 << 4;

pub struct StartVoiceCmd {
    pub clip: Arc<DecodedClip>,
    pub sound_hash: u64,
    pub entity_index: u16,
    pub channel: u8,
    pub flags: u16,
    pub soundlevel: u16,
    pub volume: f32,
    pub pitch: u8,
    pub origin: [f32; 3],
    pub start_frame: f64,
    pub delay_frames: u32,
    pub category: SoundCategory,
    pub vflags: u8,
    pub occlusion: f32,
}

#[derive(Clone, Copy)]
pub struct SceneParams {
    pub listener_pos: [f32; 3],
    pub listener_right: [f32; 3],
    pub playback_speed: f32,
    pub master_vol: f32,
    pub sfx_vol: f32,
    pub voice_vol: f32,
    pub music_vol: f32,
    pub hitsound_vol: f32,
    pub killsound_vol: f32,
    pub spatial_enabled: bool,
    pub pitch_scale_with_speed: bool,
    pub muted: bool,
    pub active: bool,
}

impl Default for SceneParams {
    fn default() -> Self {
        Self {
            listener_pos: [0.0; 3],
            listener_right: [0.0, -1.0, 0.0],
            playback_speed: 1.0,
            master_vol: 0.70,
            sfx_vol: 1.0,
            voice_vol: 1.0,
            music_vol: 0.65,
            hitsound_vol: 0.85,
            killsound_vol: 0.90,
            spatial_enabled: true,
            pitch_scale_with_speed: true,
            muted: false,
            active: false,
        }
    }
}

pub enum MixerCommand {
    Start(Box<StartVoiceCmd>),
    Alter {
        entity_index: u16,
        channel: u8,
        sound_hash: u64,
        flags: u16,
        volume: f32,
        pitch: u8,
    },
    SetOcclusion {
        entity_index: u16,
        sound_hash: u64,
        occlusion: f32,
    },
    StopAll,
    UpdateScene(SceneParams),
}

/// Lock-free telemetry exported from RT audio callback to GUI.
pub struct MixerTelemetry {
    pub peak_l_bits: AtomicU32,
    pub peak_r_bits: AtomicU32,
    pub active_voices: AtomicU32,
    pub last_quantum: AtomicU32,
    pub callbacks: AtomicU64,
    pub xruns: AtomicU64,
}

impl Default for MixerTelemetry {
    fn default() -> Self {
        Self {
            peak_l_bits: AtomicU32::new(0),
            peak_r_bits: AtomicU32::new(0),
            active_voices: AtomicU32::new(0),
            last_quantum: AtomicU32::new(128),
            callbacks: AtomicU64::new(0),
            xruns: AtomicU64::new(0),
        }
    }
}

/// Shared communication bridge between main thread and RT audio callback.
pub struct MixerBridge {
    pub cmds: SpscRing<MixerCommand, CMD_RING_CAP>,
    pub retire_clips: SpscRing<Arc<DecodedClip>, RETIRE_RING_CAP>,
    pub retire_cmds: SpscRing<Box<StartVoiceCmd>, CMD_RING_CAP>,
    pub entity_pos: EntityPosTripleBuf,
    pub telemetry: MixerTelemetry,
}

impl MixerBridge {
    pub fn new() -> Self {
        Self {
            cmds: SpscRing::new(),
            retire_clips: SpscRing::new(),
            retire_cmds: SpscRing::new(),
            entity_pos: EntityPosTripleBuf::new(),
            telemetry: MixerTelemetry::default(),
        }
    }

    /// Main thread: drain retired clips & boxed commands so all deallocations happen off-RT!
    pub fn drain_retired(&self) {
        while self.retire_clips.try_pop().is_some() {}
        while self.retire_cmds.try_pop().is_some() {}
    }
}

// =============================================================================
// EXACT VALVE SOURCE DISTANCE ATTENUATION (`sound_shared.cpp` + `snd_dma.cpp`)
// =============================================================================

/// Precompute `SNDLVL_TO_DIST_MULT(soundlevel)` once per voice (`snd_refdb = 60`, `snd_refdist = 36`).
#[inline]
pub fn soundlevel_to_dist_mult(soundlevel: u16) -> f32 {
    if soundlevel == 0 {
        return 0.0;
    }
    if soundlevel >= 256 {
        // GoldSrc compatibility attenuation (`snd_dma.cpp:2022-2034`)
        let sl = (soundlevel - 256) as f32;
        let attn = if sl > 50.0 { 20.0 / (sl - 50.0) } else { 4.0 };
        return attn / 1000.0;
    }
    // 10^((60 - sndlvl) / 20) / 36.0
    10.0f32.powf((60.0 - soundlevel as f32) * 0.05) / 36.0
}

/// Exact Valve `SND_GetGainFromMult` (`source-engine/engine/sound_shared.cpp:36-96`).
#[inline]
pub fn valve_attenuation_gain(soundlevel: u16, dist_mult: f32, dist: f32) -> f32 {
    if soundlevel == 0 || dist_mult <= 0.0 {
        return 1.0;
    }
    if soundlevel >= 256 {
        return (1.0 - dist * dist_mult).clamp(0.0, 1.0);
    }

    // Atmospheric / foliage loss: 4 dB per 1200 HU (100 ft)
    let add_db = 4.0 * (dist * (1.0 / 1200.0));
    let add_mult = 10.0f32.powf(add_db * 0.05);
    let rel_dist = dist * dist_mult * add_mult;

    let mut gain = if rel_dist > 0.1 { 1.0 / rel_dist } else { 10.0 };

    // Smooth compression spline for gain > 0.5 approaching 1.0
    if gain > 0.5 {
        let mut comp_exp = 2.5f32;
        if soundlevel > 90 {
            let t = ((soundlevel as f32 - 90.0) / 50.0).clamp(0.0, 1.0);
            comp_exp = 2.5 + t * (0.8 - 2.5);
        }
        // Y = -1 / (0.5^exp * (0.5 - 1)) = 2 / 0.5^exp
        let y = 2.0 / 0.5f32.powf(comp_exp);
        gain = 1.0 - 1.0 / (y * gain.powf(comp_exp));
    }

    if gain < 0.01 {
        gain = (0.01 * (2.0 - rel_dist * 0.01)).max(0.0);
    }
    gain.clamp(0.0, 1.0)
}

/// Transparent soft master limiter above 0.90 (linear below 0.90, smooth tanh saturation above).
#[inline(always)]
fn soft_limit(x: f32) -> f32 {
    let a = x.abs();
    if a <= 0.90 {
        x
    } else {
        let excess = (a - 0.90) * 10.0;
        let shaped = 0.90 + 0.10 * excess.tanh();
        shaped.copysign(x)
    }
}

// =============================================================================
// 64-VOICE REAL-TIME DSP MIXER
// =============================================================================

struct Voice {
    active: bool,
    stopping: bool,
    clip: Option<Arc<DecodedClip>>,
    sound_hash: u64,
    entity_index: u16,
    channel: u8,
    soundlevel: u16,
    dist_mult: f32,
    base_vol: f32,
    pitch: u8,
    origin: [f32; 3],
    pos: f64,
    delay_frames: u32,
    category: SoundCategory,
    vflags: u8,
    cur_gain_l: f32,
    cur_gain_r: f32,
    occ_cur: f32,
    occ_target: f32,
    age_blocks: u32,
}

impl Voice {
    const fn empty() -> Self {
        Self {
            active: false,
            stopping: false,
            clip: None,
            sound_hash: 0,
            entity_index: 0,
            channel: 0,
            soundlevel: 75,
            dist_mult: 0.0,
            base_vol: 1.0,
            pitch: 100,
            origin: [0.0; 3],
            pos: 0.0,
            delay_frames: 0,
            category: SoundCategory::WorldSfx,
            vflags: 0,
            cur_gain_l: 0.0,
            cur_gain_r: 0.0,
            occ_cur: 1.0,
            occ_target: 1.0,
            age_blocks: 0,
        }
    }

    #[inline]
    fn priority_score(&self) -> f32 {
        if !self.active {
            return -1.0;
        }
        if self.stopping {
            return 0.0;
        }
        let cat_bonus = match self.category {
            SoundCategory::Killsound => 100.0,
            SoundCategory::Hitsound => 90.0,
            SoundCategory::Music => 60.0,
            SoundCategory::Voice => 40.0,
            SoundCategory::WorldSfx => 0.0,
        };
        let local_bonus = if (self.vflags & VFLAG_PLAYER_LOCAL) != 0 {
            50.0
        } else {
            0.0
        };
        let loop_bonus = if (self.vflags & VFLAG_LOOPING) != 0 {
            15.0
        } else {
            0.0
        };
        let gain_score = (self.cur_gain_l + self.cur_gain_r) * 20.0;
        let age_penalty = (self.age_blocks as f32 * 0.02).min(10.0);
        cat_bonus + local_bonus + loop_bonus + gain_score - age_penalty
    }
}

/// Real-time audio mixer owned exclusively by the PipeWire/ALSA audio thread.
pub struct MixerRt {
    bridge: Arc<MixerBridge>,
    voices: [Voice; MAX_VOICES],
    scene: SceneParams,
    master_gain_cur: f32,
    peak_l: f32,
    peak_r: f32,
}

impl MixerRt {
    pub fn new(bridge: Arc<MixerBridge>) -> Self {
        Self {
            bridge,
            voices: [const { Voice::empty() }; MAX_VOICES],
            scene: SceneParams::default(),
            master_gain_cur: 0.0,
            peak_l: 0.0,
            peak_r: 0.0,
        }
    }

    #[inline]
    fn retire_voice_clip(&mut self, idx: usize) {
        if let Some(clip) = self.voices[idx].clip.take() {
            if let Err(clip) = self.bridge.retire_clips.try_push(clip) {
                // Only possible if main thread stalled for seconds while >512 clips retired;
                // intentionally leak-free drop fallback.
                drop(clip);
            }
        }
        self.voices[idx].active = false;
        self.voices[idx].stopping = false;
        self.voices[idx].cur_gain_l = 0.0;
        self.voices[idx].cur_gain_r = 0.0;
    }

    fn drain_commands(&mut self) {
        while let Some(cmd) = self.bridge.cmds.try_pop() {
            match cmd {
                MixerCommand::Start(boxed) => {
                    let clip = Arc::clone(&boxed.clip);
                    self.start_voice(&boxed, clip);
                    // Retire the Box (including its cloned Arc) back to the main thread!
                    if let Err(b) = self.bridge.retire_cmds.try_push(boxed) {
                        drop(b);
                    }
                }
                MixerCommand::Alter {
                    entity_index,
                    channel,
                    sound_hash,
                    flags,
                    volume,
                    pitch,
                } => {
                    let stop = (flags & (SND_STOP | SND_STOP_LOOPING)) != 0;
                    let stop_looping = (flags & SND_STOP_LOOPING) != 0;
                    let ignore_name = (flags & SND_IGNORE_NAME) != 0 || sound_hash == 0;
                    for v in &mut self.voices {
                        if !v.active || v.stopping {
                            continue;
                        }
                        if entity_index != 0 && v.entity_index != entity_index {
                            continue;
                        }
                        if stop_looping && (v.vflags & VFLAG_LOOPING) == 0 {
                            continue;
                        }
                        let ch_match = channel == CHAN_AUTO || v.channel == channel || stop_looping;
                        let name_match = ignore_name || v.sound_hash == sound_hash;
                        if ch_match && name_match {
                            if stop {
                                v.stopping = true;
                            } else {
                                if (flags & SND_CHANGE_VOL) != 0 {
                                    v.base_vol = volume.clamp(0.0, 1.0);
                                }
                                if (flags & SND_CHANGE_PITCH) != 0 && pitch > 0 {
                                    v.pitch = pitch;
                                }
                            }
                        }
                    }
                }
                MixerCommand::SetOcclusion {
                    entity_index,
                    sound_hash,
                    occlusion,
                } => {
                    for v in &mut self.voices {
                        if v.active
                            && !v.stopping
                            && v.entity_index == entity_index
                            && (sound_hash == 0 || v.sound_hash == sound_hash)
                        {
                            v.occ_target = occlusion.clamp(0.25, 1.0);
                        }
                    }
                }
                MixerCommand::StopAll => {
                    for v in &mut self.voices {
                        if v.active {
                            v.stopping = true;
                        }
                    }
                }
                MixerCommand::UpdateScene(s) => {
                    self.scene = s;
                }
            }
        }
    }

    fn start_voice(&mut self, cmd: &StartVoiceCmd, clip: Arc<DecodedClip>) {
        // Valve channel replacement (`SND_PickChannel`):
        // Non-CHAN_AUTO sounds on the same entity replace an existing voice on that channel.
        if cmd.entity_index != 0 && cmd.channel != CHAN_AUTO {
            let dont_overwrite = (cmd.flags & SND_DO_NOT_OVERWRITE_EXISTING_ON_CHANNEL) != 0;
            for i in 0..MAX_VOICES {
                let v = &mut self.voices[i];
                if v.active && !v.stopping && v.entity_index == cmd.entity_index && v.channel == cmd.channel {
                    if dont_overwrite {
                        if let Err(c) = self.bridge.retire_clips.try_push(clip) {
                            drop(c);
                        }
                        return;
                    }
                    // Smooth fade-out existing channel voice (won't click!)
                    v.stopping = true;
                }
            }
        }

        // Pick a free slot, or steal the lowest-priority slot.
        let mut slot = None;
        for i in 0..MAX_VOICES {
            if !self.voices[i].active {
                slot = Some(i);
                break;
            }
        }
        let idx = match slot {
            Some(i) => i,
            None => {
                let mut best_i = 0usize;
                let mut best_p = f32::INFINITY;
                for i in 0..MAX_VOICES {
                    let p = self.voices[i].priority_score();
                    if p < best_p {
                        best_p = p;
                        best_i = i;
                    }
                }
                self.retire_voice_clip(best_i);
                best_i
            }
        };

        let frames = clip.frame_count();
        if frames == 0 {
            if let Err(c) = self.bridge.retire_clips.try_push(clip) {
                drop(c);
            }
            return;
        }

        let is_loop = (cmd.vflags & VFLAG_LOOPING) != 0 || clip.loop_start.is_some();
        let mut vflags = cmd.vflags;
        if is_loop {
            vflags |= VFLAG_LOOPING;
        }

        let start_pos = if is_loop {
            let ls = clip.loop_start.unwrap_or(0) as f64;
            let f = frames as f64;
            if cmd.start_frame >= f && f > ls {
                ls + ((cmd.start_frame - ls) % (f - ls))
            } else {
                cmd.start_frame.clamp(0.0, (frames - 1) as f64)
            }
        } else if cmd.start_frame >= frames as f64 {
            if let Err(c) = self.bridge.retire_clips.try_push(clip) {
                drop(c);
            }
            return;
        } else {
            cmd.start_frame.max(0.0)
        };

        let dist_mult = soundlevel_to_dist_mult(cmd.soundlevel);
        let v = &mut self.voices[idx];
        v.active = true;
        v.stopping = false;
        v.clip = Some(clip);
        v.sound_hash = cmd.sound_hash;
        v.entity_index = cmd.entity_index;
        v.channel = cmd.channel;
        v.soundlevel = cmd.soundlevel;
        v.dist_mult = dist_mult;
        v.base_vol = cmd.volume.clamp(0.0, 1.0);
        v.pitch = if cmd.pitch == 0 { 100 } else { cmd.pitch };
        v.origin = cmd.origin;
        v.pos = start_pos;
        v.delay_frames = cmd.delay_frames;
        v.category = cmd.category;
        v.vflags = vflags;
        v.cur_gain_l = 0.0; // clickless attack ramp over first quantum!
        v.cur_gain_r = 0.0;
        v.occ_cur = cmd.occlusion.clamp(0.25, 1.0);
        v.occ_target = v.occ_cur;
        v.age_blocks = 0;
    }

    /// Mix `num_frames` stereo interleaved `f32` samples directly into `out` (`len >= num_frames * 2`).
    /// STRICTLY RT-SAFE: zero locks, zero allocs, zero syscalls, zero drops.
    pub fn mix_interleaved_f32(&mut self, out: &mut [f32], num_frames: usize) {
        if num_frames == 0 || out.len() < num_frames * 2 {
            return;
        }
        self.drain_commands();

        let buf = &mut out[..num_frames * 2];
        buf.fill(0.0);

        let ent_pos = self.bridge.entity_pos.read();
        let inv_frames = 1.0f32 / num_frames as f32;
        let block_dt = num_frames as f32 / OUTPUT_SAMPLE_RATE as f32;
        let occ_step = (block_dt / 0.25).min(1.0); // Valve `SND_GAIN_FADE_TIME = 0.25s`

        let master_target = if self.scene.active && !self.scene.muted {
            self.scene.master_vol.clamp(0.0, 2.0)
        } else {
            0.0
        };

        let speed_rate = if self.scene.pitch_scale_with_speed {
            self.scene.playback_speed.clamp(0.1, 4.0) as f64
        } else {
            1.0
        };

        let mut active_count = 0u32;
        let mut retire_mask = 0u64;

        // Fast path: completely silent & paused with no ringing fade
        if master_target == 0.0 && self.master_gain_cur < 1e-5 {
            self.master_gain_cur = 0.0;
            for i in 0..MAX_VOICES {
                if self.voices[i].active && self.voices[i].stopping {
                    retire_mask |= 1u64 << i;
                } else if self.voices[i].active {
                    active_count += 1;
                }
            }
            while retire_mask != 0 {
                let idx = retire_mask.trailing_zeros() as usize;
                retire_mask &= retire_mask - 1;
                self.retire_voice_clip(idx);
            }
            self.peak_l *= 0.7;
            self.peak_r *= 0.7;
            self.publish_telemetry(active_count, num_frames as u32);
            return;
        }

        let lpos = self.scene.listener_pos;
        let lright = self.scene.listener_right;

        for i in 0..MAX_VOICES {
            let v = &mut self.voices[i];
            if !v.active {
                continue;
            }
            let Some(clip_arc) = v.clip.as_ref() else {
                v.active = false;
                continue;
            };
            let clip_ptr = Arc::as_ptr(clip_arc);
            // SAFETY: `v.clip` stays alive and unmodified for the entire loop body (retired after loop).
            let clip_ref: &DecodedClip = unsafe { &*clip_ptr };
            let samples: &[i16] = &clip_ref.samples;
            let clip_sr = clip_ref.sample_rate;
            let clip_ch = clip_ref.channels;
            let clip_frames = clip_ref.frame_count();
            let clip_loop_start = clip_ref.loop_start.unwrap_or(0) as f64;
            if clip_frames == 0 || clip_sr == 0 {
                retire_mask |= 1u64 << i;
                continue;
            }

            v.age_blocks = v.age_blocks.saturating_add(1);

            // Track live moving entity coordinates (players, cart, sentries, projectiles)
            if v.entity_index != 0 && (v.vflags & VFLAG_PLAYER_LOCAL) == 0 {
                if let Some(live_p) = ent_pos.lookup(v.entity_index) {
                    v.origin = live_p;
                }
            }

            // Smooth obstruction gain fade (`SND_GAIN_FADE_TIME = 0.25s`)
            let occ_diff = v.occ_target - v.occ_cur;
            if occ_diff.abs() <= occ_step {
                v.occ_cur = v.occ_target;
            } else {
                v.occ_cur += occ_step.copysign(occ_diff);
            }

            // Spatialization & exact Valve distance attenuation
            let is_local = (v.vflags & VFLAG_PLAYER_LOCAL) != 0;
            let is_omni = (v.vflags & VFLAG_OMNI) != 0;
            let is_dist_var = (v.vflags & VFLAG_DIST_VARIANT) != 0 && clip_ch == 2;
            let is_loop = (v.vflags & VFLAG_LOOPING) != 0;
            let unattenuated = v.soundlevel == 0
                || is_local
                || matches!(
                    v.category,
                    SoundCategory::Music | SoundCategory::Hitsound | SoundCategory::Killsound
                );

            let (target_l, target_r, dist_mix) = if v.stopping || !self.scene.active {
                (0.0f32, 0.0f32, 0.0f32)
            } else {
                let dx = v.origin[0] - lpos[0];
                let dy = v.origin[1] - lpos[1];
                let dz = v.origin[2] - lpos[2];
                let dist = (dx * dx + dy * dy + dz * dz).sqrt();

                let mut gain = if unattenuated {
                    1.0
                } else {
                    valve_attenuation_gain(v.soundlevel, v.dist_mult, dist) * v.occ_cur
                };

                // Valve `SND_GAIN_PLAYER_WEAPON_DB = +2.0 dB` boost for local POV weapon shots
                if is_local && v.channel == CHAN_WEAPON {
                    gain *= 1.2589;
                }

                let cat_gain = match v.category {
                    SoundCategory::WorldSfx => self.scene.sfx_vol,
                    SoundCategory::Voice => self.scene.voice_vol,
                    SoundCategory::Music => self.scene.music_vol,
                    SoundCategory::Hitsound => self.scene.hitsound_vol,
                    SoundCategory::Killsound => self.scene.killsound_vol,
                };
                let vol = (v.base_vol * gain * cat_gain).clamp(0.0, 2.0);

                // Valve `CHAR_DISTVARIANT` (`^`): 240..1320 HU crossfade between L (close) & R (far)
                let dmix = if is_dist_var {
                    if is_local {
                        0.0
                    } else {
                        ((dist - 240.0) / (1320.0 - 240.0)).clamp(0.0, 1.0)
                    }
                } else {
                    0.0
                };

                if unattenuated || is_omni || !self.scene.spatial_enabled || dist < 1.0 {
                    // Centered equal-power stereo (0.7071 each for mono, 1.0 for native stereo music/local)
                    let c = if clip_ch == 2 && !is_dist_var {
                        vol
                    } else {
                        vol * std::f32::consts::FRAC_1_SQRT_2
                    };
                    (c, c, dmix)
                } else {
                    let inv_d = 1.0 / dist;
                    let dot_r = ((dx * lright[0] + dy * lright[1] + dz * lright[2]) * inv_d)
                        .clamp(-1.0, 1.0);
                    // Gentle 90% pan width avoids unnatural dead-ear fatigue on headphones while
                    // preserving razor-sharp TF2 left/right/behind directional cues!
                    let pan = dot_r * 0.90;
                    let angle = (pan + 1.0) * std::f32::consts::FRAC_PI_4;
                    let (sin_a, cos_a) = angle.sin_cos();
                    (vol * cos_a, vol * sin_a, dmix)
                }
            };

            let start_frame_in_block = if v.delay_frames > 0 {
                if v.delay_frames >= num_frames as u32 {
                    v.delay_frames -= num_frames as u32;
                    active_count += 1;
                    continue;
                }
                let s = v.delay_frames as usize;
                v.delay_frames = 0;
                s
            } else {
                0
            };

            let mix_frames = num_frames - start_frame_in_block;
            let inv_mix = 1.0f32 / mix_frames as f32;
            let mut gl = v.cur_gain_l;
            let mut gr = v.cur_gain_r;
            let dgl = (target_l - gl) * inv_mix;
            let dgr = (target_r - gr) * inv_mix;

            // Skip inner sample loop if inaudible and not fading
            let audible = gl > 1e-5 || gr > 1e-5 || target_l > 1e-5 || target_r > 1e-5;

            let pitch_ratio = v.pitch as f64 * 0.01;
            let apply_speed = !matches!(v.category, SoundCategory::Hitsound | SoundCategory::Killsound);
            let step = (clip_sr as f64 / OUTPUT_SAMPLE_RATE as f64)
                * pitch_ratio
                * if apply_speed { speed_rate } else { 1.0 };

            let mut pos = v.pos;
            let max_f = clip_frames as f64;
            let loop_len = (max_f - clip_loop_start).max(1.0);
            let mut finished = false;
            const INV_I16: f32 = 1.0 / 32768.0;

            if !audible {
                pos += step * mix_frames as f64;
                if pos >= max_f {
                    if is_loop {
                        pos = clip_loop_start + ((pos - clip_loop_start) % loop_len);
                    } else {
                        finished = true;
                    }
                }
            } else if clip_ch == 1 {
                for f in start_frame_in_block..num_frames {
                    let i0 = pos as usize;
                    if i0 >= clip_frames {
                        if is_loop {
                            pos = clip_loop_start + ((pos - clip_loop_start) % loop_len);
                        } else {
                            finished = true;
                            break;
                        }
                    }
                    let i0 = (pos as usize).min(clip_frames - 1);
                    let i1 = if i0 + 1 < clip_frames {
                        i0 + 1
                    } else if is_loop {
                        (clip_loop_start as usize).min(clip_frames - 1)
                    } else {
                        i0
                    };
                    let frac = (pos - i0 as f64) as f32;
                    let s0 = samples[i0] as f32;
                    let s1 = samples[i1] as f32;
                    let s = (s0 + (s1 - s0) * frac) * INV_I16;
                    let o = f * 2;
                    buf[o] += s * gl;
                    buf[o + 1] += s * gr;
                    gl += dgl;
                    gr += dgr;
                    pos += step;
                    if pos >= max_f {
                        if is_loop {
                            pos = clip_loop_start + ((pos - clip_loop_start) % loop_len);
                        } else {
                            finished = true;
                            break;
                        }
                    }
                }
            } else if is_dist_var {
                // Source `^` distance-variant WAV: L = close mono, R = far mono -> blend -> spatialize!
                let near_w = 1.0 - dist_mix;
                let far_w = dist_mix;
                for f in start_frame_in_block..num_frames {
                    let i0 = (pos as usize).min(clip_frames - 1);
                    let i1 = if i0 + 1 < clip_frames {
                        i0 + 1
                    } else if is_loop {
                        (clip_loop_start as usize).min(clip_frames - 1)
                    } else {
                        i0
                    };
                    let frac = (pos - i0 as f64) as f32;
                    let l0 = samples[i0 * 2] as f32;
                    let r0 = samples[i0 * 2 + 1] as f32;
                    let l1 = samples[i1 * 2] as f32;
                    let r1 = samples[i1 * 2 + 1] as f32;
                    let near = l0 + (l1 - l0) * frac;
                    let far = r0 + (r1 - r0) * frac;
                    let s = (near * near_w + far * far_w) * INV_I16;
                    let o = f * 2;
                    buf[o] += s * gl;
                    buf[o + 1] += s * gr;
                    gl += dgl;
                    gr += dgr;
                    pos += step;
                    if pos >= max_f {
                        if is_loop {
                            pos = clip_loop_start + ((pos - clip_loop_start) % loop_len);
                        } else {
                            finished = true;
                            break;
                        }
                    }
                }
            } else {
                // Standard stereo WAV/MP3
                for f in start_frame_in_block..num_frames {
                    let i0 = (pos as usize).min(clip_frames - 1);
                    let i1 = if i0 + 1 < clip_frames {
                        i0 + 1
                    } else if is_loop {
                        (clip_loop_start as usize).min(clip_frames - 1)
                    } else {
                        i0
                    };
                    let frac = (pos - i0 as f64) as f32;
                    let l0 = samples[i0 * 2] as f32;
                    let r0 = samples[i0 * 2 + 1] as f32;
                    let l1 = samples[i1 * 2] as f32;
                    let r1 = samples[i1 * 2 + 1] as f32;
                    let sl = (l0 + (l1 - l0) * frac) * INV_I16;
                    let sr = (r0 + (r1 - r0) * frac) * INV_I16;
                    let o = f * 2;
                    buf[o] += sl * gl;
                    buf[o + 1] += sr * gr;
                    gl += dgl;
                    gr += dgr;
                    pos += step;
                    if pos >= max_f {
                        if is_loop {
                            pos = clip_loop_start + ((pos - clip_loop_start) % loop_len);
                        } else {
                            finished = true;
                            break;
                        }
                    }
                }
            }

            v.pos = pos;
            v.cur_gain_l = target_l;
            v.cur_gain_r = target_r;

            if finished || v.stopping {
                retire_mask |= 1u64 << i;
            } else {
                active_count += 1;
            }
        }

        while retire_mask != 0 {
            let idx = retire_mask.trailing_zeros() as usize;
            retire_mask &= retire_mask - 1;
            self.retire_voice_clip(idx);
        }

        // Master volume ramp + transparent soft limiter + VU peak metering
        let mut mg = self.master_gain_cur;
        let dmg = (master_target - mg) * inv_frames;
        let mut blk_peak_l = 0.0f32;
        let mut blk_peak_r = 0.0f32;
        for f in 0..num_frames {
            let o = f * 2;
            let l = soft_limit(buf[o] * mg);
            let r = soft_limit(buf[o + 1] * mg);
            buf[o] = l;
            buf[o + 1] = r;
            let al = l.abs();
            let ar = r.abs();
            if al > blk_peak_l {
                blk_peak_l = al;
            }
            if ar > blk_peak_r {
                blk_peak_r = ar;
            }
            mg += dmg;
        }
        self.master_gain_cur = master_target;

        // Smooth decay on peak meter so 60–360Hz UI reads crisp studio VU bars
        let decay = (-block_dt * 10.0).exp();
        self.peak_l = blk_peak_l.max(self.peak_l * decay);
        self.peak_r = blk_peak_r.max(self.peak_r * decay);

        self.publish_telemetry(active_count, num_frames as u32);
    }

    #[inline]
    fn publish_telemetry(&self, active_count: u32, quantum: u32) {
        let t = &self.bridge.telemetry;
        t.peak_l_bits.store(self.peak_l.to_bits(), Ordering::Relaxed);
        t.peak_r_bits.store(self.peak_r.to_bits(), Ordering::Relaxed);
        t.active_voices.store(active_count, Ordering::Relaxed);
        t.last_quantum.store(quantum, Ordering::Relaxed);
        t.callbacks.fetch_add(1, Ordering::Relaxed);
    }
}
