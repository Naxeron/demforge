//! Low-latency native TF2 audio engine for `demforge-view`:
//! - Bit-exact `svc_Sounds` playback + `SND_STOP`/`SND_CHANGE_VOL`/`SND_CHANGE_PITCH` channel management
//! - Authentic client-side `TETFExplosion` audio, POV client-predicted weapon shots (`items_game.txt`
//!   + `game_sounds_weapons.txt`), and TF2 hitsounds / killsounds (`tf_dingalingaling*`)
//! - 1.5s timeline lookahead async prefetcher + 128 MiB LRU PCM cache (WAV PCM/Float/ADPCM + `libmpg123` MP3)
//! - Wait-free SPSC + triple-buffer bridge into a 64-voice RT DSP mixer running natively on PipeWire
//!   (`128/48000` `SCHED_FIFO` `PW_STREAM_FLAG_RT_PROCESS`) with ALSA fallback.

pub mod assets;
pub mod backend;
pub mod mixer;

use crate::audio::assets::{
    mp3_decoder_available, parse_sound_path, shared_sound_scripts, shared_sound_vpks, CacheLookup,
    DecodedClip, ParsedSoundPath, PendingTriggerQueue, SoundAssetStore, SoundClipCache,
    SoundScriptDb, SFLAG_DISTVARIANT, SFLAG_OMNI,
};
use crate::audio::backend::{AudioBackend, BackendKind};
use crate::audio::mixer::{
    MixerBridge, MixerCommand, SceneParams, SoundCategory, StartVoiceCmd, OUTPUT_SAMPLE_RATE,
    VFLAG_AMBIENT, VFLAG_DIST_VARIANT, VFLAG_OMNI, VFLAG_PLAYER_LOCAL,
};
use crate::bsp::BspTree;
use crate::gui::CameraMode;
use crate::items_game::ItemSchema;
use crate::math::source_angles_right;
use crate::stringtable::resolve_model_path;
use crate::timeline::{
    CombatTextKind, DemoSoundEvent, DemoTimeline, PlayerAnimEventKind, SampledFrame, CHAN_AUTO,
    CHAN_STATIC, CHAN_VOICE, CHAN_WEAPON, DEMO_SOUND_AMBIENT, SND_CHANGE_PITCH, SND_CHANGE_VOL,
    SND_STOP, SND_STOP_LOOPING,
};
use crate::vpk::ZipPak;
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use std::sync::mpsc::{self, Receiver};
use std::sync::Arc;
use std::time::Instant;

// =============================================================================
// HITSOUND / KILLSOUND PRESETS & AUDIO CONFIGURATION
// =============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum HitsoundPreset {
    Custom = 0,
    DefaultDing = 1,
    Electro = 2,
    Notes = 3,
    Percussion = 4,
    Retro = 5,
    Space = 6,
    Beepo = 7,
    Vortex = 8,
    Squasher = 9,
}

impl HitsoundPreset {
    pub const ALL: &'static [HitsoundPreset] = &[
        Self::Custom,
        Self::DefaultDing,
        Self::Electro,
        Self::Notes,
        Self::Percussion,
        Self::Retro,
        Self::Space,
        Self::Beepo,
        Self::Vortex,
        Self::Squasher,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Custom => "Custom (tf/custom)",
            Self::DefaultDing => "Default Ding",
            Self::Electro => "Electro",
            Self::Notes => "Notes",
            Self::Percussion => "Percussion",
            Self::Retro => "Retro",
            Self::Space => "Space",
            Self::Beepo => "Beepo",
            Self::Vortex => "Vortex",
            Self::Squasher => "Squasher",
        }
    }

    pub fn vpk_path(self, seed: u64) -> (&'static str, bool) {
        match self {
            Self::Custom => ("sound/ui/hitsound.wav", true),
            Self::DefaultDing => ("sound/ui/hitsound.wav", false),
            Self::Electro => {
                const V: &[&str] = &[
                    "sound/ui/hitsound_electro1.wav",
                    "sound/ui/hitsound_electro2.wav",
                    "sound/ui/hitsound_electro3.wav",
                ];
                (V[(seed as usize) % V.len()], false)
            }
            Self::Notes => {
                const V: &[&str] = &[
                    "sound/ui/hitsound_menu_note1.wav",
                    "sound/ui/hitsound_menu_note2.wav",
                    "sound/ui/hitsound_menu_note3.wav",
                    "sound/ui/hitsound_menu_note4.wav",
                    "sound/ui/hitsound_menu_note5.wav",
                    "sound/ui/hitsound_menu_note6.wav",
                ];
                (V[(seed as usize) % V.len()], false)
            }
            Self::Percussion => {
                const V: &[&str] = &[
                    "sound/ui/hitsound_percussion1.wav",
                    "sound/ui/hitsound_percussion2.wav",
                    "sound/ui/hitsound_percussion3.wav",
                    "sound/ui/hitsound_percussion4.wav",
                    "sound/ui/hitsound_percussion5.wav",
                ];
                (V[(seed as usize) % V.len()], false)
            }
            Self::Retro => {
                const V: &[&str] = &[
                    "sound/ui/hitsound_retro1.wav",
                    "sound/ui/hitsound_retro2.wav",
                    "sound/ui/hitsound_retro3.wav",
                    "sound/ui/hitsound_retro4.wav",
                    "sound/ui/hitsound_retro5.wav",
                ];
                (V[(seed as usize) % V.len()], false)
            }
            Self::Space => ("sound/ui/hitsound_space.wav", false),
            Self::Beepo => ("sound/ui/hitsound_beepo.wav", false),
            Self::Vortex => {
                const V: &[&str] = &[
                    "sound/ui/hitsound_vortex1.wav",
                    "sound/ui/hitsound_vortex2.wav",
                    "sound/ui/hitsound_vortex3.wav",
                    "sound/ui/hitsound_vortex4.wav",
                    "sound/ui/hitsound_vortex5.wav",
                ];
                (V[(seed as usize) % V.len()], false)
            }
            Self::Squasher => ("sound/ui/hitsound_squasher.wav", false),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum KillsoundPreset {
    Custom = 0,
    DefaultDing = 1,
    Electro = 2,
    Notes = 3,
    Percussion = 4,
    Retro = 5,
    Space = 6,
    Beepo = 7,
    Vortex = 8,
    Squasher = 9,
}

impl KillsoundPreset {
    pub const ALL: &'static [KillsoundPreset] = &[
        Self::Custom,
        Self::DefaultDing,
        Self::Electro,
        Self::Notes,
        Self::Percussion,
        Self::Retro,
        Self::Space,
        Self::Beepo,
        Self::Vortex,
        Self::Squasher,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Custom => "Custom (tf/custom)",
            Self::DefaultDing => "Default Ding",
            Self::Electro => "Electro",
            Self::Notes => "Notes",
            Self::Percussion => "Percussion",
            Self::Retro => "Retro",
            Self::Space => "Space",
            Self::Beepo => "Beepo",
            Self::Vortex => "Vortex",
            Self::Squasher => "Squasher",
        }
    }

    pub fn vpk_path(self) -> (&'static str, bool) {
        match self {
            Self::Custom => ("sound/ui/killsound.wav", true),
            Self::DefaultDing => ("sound/ui/killsound.wav", false),
            Self::Electro => ("sound/ui/killsound_electro.wav", false),
            Self::Notes => ("sound/ui/killsound_note.wav", false),
            Self::Percussion => ("sound/ui/killsound_percussion.wav", false),
            Self::Retro => ("sound/ui/killsound_retro.wav", false),
            Self::Space => ("sound/ui/killsound_space.wav", false),
            Self::Beepo => ("sound/ui/killsound_beepo.wav", false),
            Self::Vortex => ("sound/ui/killsound_vortex.wav", false),
            Self::Squasher => ("sound/ui/killsound_squasher.wav", false),
        }
    }
}

/// Live Studio Audio settings exposed in the top bar & Inspector Audio section.
#[derive(Debug, Clone)]
pub struct AudioConfig {
    pub muted: bool,
    pub master_vol: f32,
    pub sfx_vol: f32,
    pub voice_vol: f32,
    pub music_vol: f32,
    pub hitsound_enabled: bool,
    pub killsound_enabled: bool,
    pub hitsound_vol: f32,
    pub killsound_vol: f32,
    pub hitsound_preset: HitsoundPreset,
    pub killsound_preset: KillsoundPreset,
    pub hitsound_pitch_min: u8,
    pub hitsound_pitch_max: u8,
    pub killsound_pitch_min: u8,
    pub killsound_pitch_max: u8,
    pub spatial_enabled: bool,
    pub occlusion_enabled: bool,
    pub pitch_scale_with_speed: bool,
    pub pov_synth_weapons: bool,
    pub explosion_sounds: bool,
}

impl Default for AudioConfig {
    fn default() -> Self {
        Self {
            muted: false,
            master_vol: 0.70,
            sfx_vol: 1.0,
            voice_vol: 1.0,
            music_vol: 0.65,
            hitsound_enabled: true,
            killsound_enabled: true,
            hitsound_vol: 0.80,
            killsound_vol: 0.90,
            hitsound_preset: HitsoundPreset::Custom,
            killsound_preset: KillsoundPreset::Custom,
            hitsound_pitch_min: 125,
            hitsound_pitch_max: 50,
            killsound_pitch_min: 115,
            killsound_pitch_max: 75,
            spatial_enabled: true,
            occlusion_enabled: true,
            pitch_scale_with_speed: true,
            pov_synth_weapons: true,
            explosion_sounds: true,
        }
    }
}

/// Live read-only audio telemetry rendered in the Studio UI.
#[derive(Debug, Clone, Copy, Default)]
pub struct AudioTelemetry {
    pub backend: &'static str,
    pub sample_rate: u32,
    pub quantum_frames: u32,
    pub active_voices: u32,
    pub peak_l: f32,
    pub peak_r: f32,
    pub cached_clips: usize,
    pub cached_mib: f32,
    pub mp3_enabled: bool,
    pub assets_ready: bool,
}

/// Per-frame snapshot passed from `ViewerApp::update_and_render` into `AudioEngine::update`.
pub struct AudioFrameInput<'a> {
    pub timeline: &'a DemoTimeline,
    pub sampled: &'a SampledFrame,
    pub cur_tick: f64,
    pub playing: bool,
    pub playback_speed: f32,
    pub cam_pos: [f32; 3],
    pub cam_yaw: f32,
    pub cam_mode: CameraMode,
    pub follow_entity: u8,
    pub item_schema: &'a ItemSchema,
    pub bsp_tree: Option<&'a BspTree>,
    pub config: &'a AudioConfig,
}

// =============================================================================
// PENDING TRIGGER PAYLOAD (FOR COLD-START ASYNC DECODE RETRY)
// =============================================================================

struct PendingPlay {
    vpk_path: String,
    allow_custom: bool,
    entity_index: u16,
    channel: u8,
    flags: u16,
    soundlevel: u16,
    volume: f32,
    pitch: u8,
    origin: [f32; 3],
    start_offset_secs: f64,
    delay_frames: u32,
    category: SoundCategory,
    vflags: u8,
    occlusion: f32,
}

// =============================================================================
// MAIN AUDIO ENGINE
// =============================================================================

pub struct AudioEngine {
    bridge: Arc<MixerBridge>,
    backend: AudioBackend,
    cache: Option<SoundClipCache>,
    store: Option<SoundAssetStore>,
    scripts: Option<Arc<SoundScriptDb>>,
    init_rx: Option<Receiver<(SoundAssetStore, Arc<SoundScriptDb>)>>,
    pending_pak: Option<Arc<ZipPak>>,

    // Per-demo pre-parsed precache table (0 runtime string allocs!)
    demo_ptr: usize,
    parsed_precache: Vec<Option<ParsedSoundPath>>,

    // Playhead tracking & lookahead prefetcher
    last_tick: Option<f64>,
    was_active: bool,
    prefetch_sound_idx: usize,
    prefetch_exp_idx: usize,
    last_hitsound_time: Option<Instant>,
    last_pov_synth_tick: i32,
    pending_triggers: PendingTriggerQueue<PendingPlay>,
}

impl AudioEngine {
    /// Start the audio engine without blocking startup.
    /// Pass `enabled = false` in `--bench-frames`, `--screenshot`, or `--no-audio` for zero overhead.
    pub fn new(tf_dir: Option<&Path>, enabled: bool) -> Self {
        let bridge = Arc::new(MixerBridge::new());
        if !enabled {
            return Self {
                bridge,
                backend: AudioBackend::silent(),
                cache: None,
                store: None,
                scripts: None,
                init_rx: None,
                pending_pak: None,
                demo_ptr: 0,
                parsed_precache: Vec::new(),
                last_tick: None,
                was_active: false,
                prefetch_sound_idx: 0,
                prefetch_exp_idx: 0,
                last_hitsound_time: None,
                last_pov_synth_tick: i32::MIN / 2,
                pending_triggers: PendingTriggerQueue::new(),
            };
        }

        let backend = AudioBackend::start(Arc::clone(&bridge));
        let active_backend = backend.kind() != BackendKind::Silent;
        let cache = if active_backend {
            Some(SoundClipCache::new())
        } else {
            None
        };
        let init_rx = if active_backend {
            tf_dir.map(|d| spawn_audio_asset_loader(d.to_path_buf()))
        } else {
            None
        };

        Self {
            bridge,
            backend,
            cache,
            store: None,
            scripts: None,
            init_rx,
            pending_pak: None,
            demo_ptr: 0,
            parsed_precache: Vec::new(),
            last_tick: None,
            was_active: false,
            prefetch_sound_idx: 0,
            prefetch_exp_idx: 0,
            last_hitsound_time: None,
            last_pov_synth_tick: i32::MIN / 2,
            pending_triggers: PendingTriggerQueue::new(),
        }
    }

    #[inline]
    pub fn is_enabled(&self) -> bool {
        self.backend.kind() != BackendKind::Silent
    }

    /// Update TF2 installation directory (e.g. changed via Studio Inspector).
    pub fn set_tf_dir(&mut self, tf_dir: &Path) {
        if !self.is_enabled() {
            return;
        }
        self.store = None;
        self.scripts = None;
        self.init_rx = Some(spawn_audio_asset_loader(tf_dir.to_path_buf()));
        if let Some(c) = self.cache.as_mut() {
            c.clear_missing();
        }
    }

    /// Attach the active map's embedded BSP `LUMP_PAKFILE` (for map-packed custom sounds).
    pub fn set_map_pak(&mut self, pak: Option<Arc<ZipPak>>) {
        self.pending_pak = pak.clone();
        if let Some(store) = self.store.as_mut() {
            *store = store.with_pak(pak);
        }
        if let Some(c) = self.cache.as_mut() {
            c.clear_missing();
        }
    }

    /// Stop all voices immediately (clickless 2.67ms fade) when unloading/switching demos.
    pub fn stop_all(&mut self) {
        if !self.is_enabled() {
            return;
        }
        let _ = self.bridge.cmds.try_push(MixerCommand::StopAll);
        self.pending_triggers.clear();
        self.last_tick = None;
        self.was_active = false;
    }

    /// Collect lock-free audio telemetry for the Studio top bar / Inspector.
    pub fn telemetry(&self) -> AudioTelemetry {
        let t = &self.bridge.telemetry;
        let (cached_clips, cached_mib) = self
            .cache
            .as_ref()
            .map(|c| (c.cached_count(), c.cached_bytes() as f32 / (1024.0 * 1024.0)))
            .unwrap_or((0, 0.0));
        AudioTelemetry {
            backend: self.backend.kind().label(),
            sample_rate: OUTPUT_SAMPLE_RATE,
            quantum_frames: t.last_quantum.load(Ordering::Relaxed),
            active_voices: t.active_voices.load(Ordering::Relaxed),
            peak_l: f32::from_bits(t.peak_l_bits.load(Ordering::Relaxed)),
            peak_r: f32::from_bits(t.peak_r_bits.load(Ordering::Relaxed)),
            cached_clips,
            cached_mib,
            mp3_enabled: mp3_decoder_available(),
            assets_ready: self.store.is_some(),
        }
    }

    /// Poll background asset loader and retire finished clips even when no demo is open.
    pub fn poll_idle(&mut self) {
        if !self.is_enabled() {
            return;
        }
        self.bridge.drain_retired();
        self.poll_asset_init();
        if let Some(c) = self.cache.as_mut() {
            c.poll_completed();
        }
        if self.was_active {
            self.was_active = false;
            let _ = self.bridge.cmds.try_push(MixerCommand::StopAll);
            let _ = self
                .bridge
                .cmds
                .try_push(MixerCommand::UpdateScene(SceneParams::default()));
        }
    }

    fn poll_asset_init(&mut self) {
        if let Some(rx) = &self.init_rx {
            if let Ok((mut store, scripts)) = rx.try_recv() {
                if self.pending_pak.is_some() {
                    store = store.with_pak(self.pending_pak.clone());
                }
                self.store = Some(store);
                self.scripts = Some(scripts);
                self.init_rx = None;
                // Warm stock/custom hitsound & killsound immediately
                self.prewarm_ui_sounds();
            }
        }
    }

    fn prewarm_ui_sounds(&mut self) {
        let (Some(store), Some(cache)) = (self.store.as_ref(), self.cache.as_mut()) else {
            return;
        };
        for (path, custom) in [
            ("sound/ui/hitsound.wav", true),
            ("sound/ui/hitsound.wav", false),
            ("sound/ui/killsound.wav", true),
            ("sound/ui/killsound.wav", false),
        ] {
            let h = crate::fxhash::hash_bytes(path.as_bytes());
            cache.prefetch(h, path, custom, store);
        }
    }

    fn sync_demo_table(&mut self, tl: &DemoTimeline) {
        let ptr = tl as *const DemoTimeline as usize;
        if ptr == self.demo_ptr {
            return;
        }
        self.demo_ptr = ptr;
        self.parsed_precache = tl
            .sound_precache
            .iter()
            .map(|s| parse_sound_path(s))
            .collect();
        self.last_tick = None;
        self.prefetch_sound_idx = 0;
        self.prefetch_exp_idx = 0;
        self.last_pov_synth_tick = i32::MIN / 2;
        self.pending_triggers.clear();
        let _ = self.bridge.cmds.try_push(MixerCommand::StopAll);
    }

    /// Main per-frame audio update (non-blocking, typically <10 µs).
    pub fn update(&mut self, input: AudioFrameInput<'_>) {
        if !self.is_enabled() {
            return;
        }

        // 1. Always drain retired RT clips & boxes on main thread (ZERO deallocs on RT thread!)
        self.bridge.drain_retired();
        self.poll_asset_init();
        if let Some(c) = self.cache.as_mut() {
            c.poll_completed();
        }

        let tl = input.timeline;
        self.sync_demo_table(tl);

        // 2. Publish live moving entity positions to RT thread via wait-free triple buffer
        self.bridge.entity_pos.write(|snap| {
            let mut valid = 0u128;
            for p in &input.sampled.players {
                let eid = p.entity_id as usize;
                if eid >= 1 && eid < 128 {
                    valid |= 1u128 << eid;
                    // Center of player torso (+40 HU) for accurate 3D voice/weapon origin
                    snap.player_pos[eid] = [p.origin[0], p.origin[1], p.origin[2] + 40.0];
                }
            }
            snap.player_valid = valid;
            let mut n = 0usize;
            for pr in &input.sampled.dynamic_props {
                if n >= 64 {
                    break;
                }
                if pr.entity_id >= 128 {
                    snap.prop_slots[n] = (pr.entity_id, pr.origin);
                    n += 1;
                }
            }
            snap.prop_count = n as u8;
        });

        // 3. Push live scene & listener parameters to RT thread
        let active = input.playing && input.playback_speed <= 4.05;
        let lright = source_angles_right(input.cam_yaw);
        let cfg = input.config;
        let scene = SceneParams {
            listener_pos: input.cam_pos,
            listener_right: lright,
            playback_speed: input.playback_speed,
            master_vol: cfg.master_vol,
            sfx_vol: cfg.sfx_vol,
            voice_vol: cfg.voice_vol,
            music_vol: cfg.music_vol,
            hitsound_vol: cfg.hitsound_vol,
            killsound_vol: cfg.killsound_vol,
            spatial_enabled: cfg.spatial_enabled,
            pitch_scale_with_speed: cfg.pitch_scale_with_speed,
            muted: cfg.muted,
            active,
        };
        let _ = self.bridge.cmds.try_push(MixerCommand::UpdateScene(scene));

        // 4. Pause / >4x fast-forward handling
        if !active {
            if self.was_active {
                self.was_active = false;
                self.pending_triggers.clear();
            }
            self.last_tick = Some(input.cur_tick);
            // Still prefetch around paused scrub cursor so pressing Play is 100% instant!
            self.prefetch_lookahead(tl, input.cur_tick, input.item_schema, cfg);
            return;
        }
        self.was_active = true;

        // 5. Lookahead prefetch (+1.5s ahead of playhead!)
        self.prefetch_lookahead(tl, input.cur_tick, input.item_schema, cfg);

        // 6. Retry any cold-start sound whose async decode just finished
        self.drain_pending_triggers();

        let cur_tick = input.cur_tick;
        let Some(prev_tick) = self.last_tick else {
            self.last_tick = Some(cur_tick);
            self.reconstruct_on_seek(&input, cur_tick);
            return;
        };

        // Detect seek / scrub / demo loop / large jump
        let delta_ticks = cur_tick - prev_tick;
        if delta_ticks < -0.001 || delta_ticks > 20.0 {
            self.last_tick = Some(cur_tick);
            self.pending_triggers.clear();
            let _ = self.bridge.cmds.try_push(MixerCommand::StopAll);
            self.reconstruct_on_seek(&input, cur_tick);
            return;
        }
        self.last_tick = Some(cur_tick);
        if delta_ticks <= 0.0 {
            return;
        }

        let prev_i = prev_tick.floor() as i32;
        let cur_i = cur_tick.floor() as i32;
        if cur_i <= prev_i {
            return;
        }

        // Determine active POV/observed entity for local sound handling & hitsounds
        let pov_viewer_eid = resolve_viewer_entity(tl, input.sampled, input.cam_mode, input.follow_entity);

        // 7A. Emit server `svc_Sounds` in `(prev_i, cur_i]`
        let s_lo = tl.sounds.partition_point(|e| e.tick <= prev_i);
        let s_hi = tl.sounds.partition_point(|e| e.tick <= cur_i);
        for ev in &tl.sounds[s_lo..s_hi] {
            self.dispatch_svc_sound(ev, &input, pov_viewer_eid, 0.0);
        }

        // 7B. Emit client-side `TETFExplosion` sounds in `(prev_i, cur_i]`
        if cfg.explosion_sounds {
            let e_lo = tl.explosions.partition_point(|e| e.tick <= prev_i);
            let e_hi = tl.explosions.partition_point(|e| e.tick <= cur_i);
            for (ei, ev) in tl.explosions[e_lo..e_hi].iter().enumerate() {
                self.dispatch_explosion_sound(ev, (e_lo + ei) as u64, &input);
            }
        }

        // 7C. Emit POV client-predicted weapon shots (in POV demos where Valve's prediction filter
        // strips the local player's own `WeaponSound` from `svc_Sounds`!)
        if cfg.pov_synth_weapons && !tl.is_stv {
            if let Some(pov_eid) = tl.pov_entity_id {
                self.dispatch_pov_weapon_shots(prev_i, cur_i, pov_eid as u8, &input, pov_viewer_eid);
            }
        }

        // 7D. Emit TF2 Hitsounds & Killsounds (`tf_dingalingaling` / `tf_dingalingaling_lasthit`)
        if (cfg.hitsound_enabled || cfg.killsound_enabled) && pov_viewer_eid != 0 {
            self.dispatch_hit_and_kill_sounds_tl(tl, prev_i, cur_i, pov_viewer_eid, cfg);
        }
    }

    fn prefetch_lookahead(
        &mut self,
        tl: &DemoTimeline,
        cur_tick: f64,
        item_schema: &ItemSchema,
        cfg: &AudioConfig,
    ) {
        let (Some(store), Some(cache)) = (self.store.as_ref(), self.cache.as_mut()) else {
            return;
        };
        let tick_dt = tl.tick_interval.max(0.001) as f64;
        let ahead_ticks = (1.5 / tick_dt) as i32;
        let cur_i = cur_tick.floor() as i32;
        let target_i = cur_i + ahead_ticks;

        // Re-anchor cursor if seeked backwards or far ahead
        if self.prefetch_sound_idx >= tl.sounds.len()
            || tl.sounds[self.prefetch_sound_idx].tick > target_i
            || (self.prefetch_sound_idx > 0
                && tl.sounds[self.prefetch_sound_idx - 1].tick < cur_i - 32)
        {
            self.prefetch_sound_idx = tl.sounds.partition_point(|e| e.tick < cur_i);
        }

        // Cap per-frame prefetch submissions to keep frame time flat
        let mut budget = 12usize;
        while self.prefetch_sound_idx < tl.sounds.len()
            && tl.sounds[self.prefetch_sound_idx].tick <= target_i
            && budget > 0
        {
            let ev = &tl.sounds[self.prefetch_sound_idx];
            self.prefetch_sound_idx += 1;
            if (ev.flags & (SND_STOP | SND_STOP_LOOPING)) != 0 {
                continue;
            }
            if let Some(Some(parsed)) = self.parsed_precache.get(ev.sound_index as usize) {
                cache.prefetch(parsed.hash, &parsed.vpk_path, true, store);
                budget -= 1;
            }
        }

        if cfg.explosion_sounds {
            if let Some(scripts) = self.scripts.as_ref() {
                if self.prefetch_exp_idx >= tl.explosions.len()
                    || tl.explosions[self.prefetch_exp_idx].tick > target_i
                    || (self.prefetch_exp_idx > 0
                        && tl.explosions[self.prefetch_exp_idx - 1].tick < cur_i - 32)
                {
                    self.prefetch_exp_idx = tl.explosions.partition_point(|e| e.tick < cur_i);
                }
                while self.prefetch_exp_idx < tl.explosions.len()
                    && tl.explosions[self.prefetch_exp_idx].tick <= target_i
                    && budget > 0
                {
                    let idx = self.prefetch_exp_idx;
                    let ev = &tl.explosions[idx];
                    self.prefetch_exp_idx += 1;
                    if let Some(entry) = scripts.resolve_explosion(ev, item_schema) {
                        if let Some(wave) = entry.pick_wave(idx as u64 ^ (ev.tick as u64)) {
                            if let Some(p) = parse_sound_path(wave) {
                                cache.prefetch(p.hash, &p.vpk_path, true, store);
                                budget -= 1;
                            }
                        }
                    }
                }
            }
        }

        // Ensure currently selected hitsound / killsound preset is always hot
        if cfg.hitsound_enabled {
            let (p, custom) = cfg.hitsound_preset.vpk_path(0);
            cache.prefetch(crate::fxhash::hash_bytes(p.as_bytes()), p, custom, store);
        }
        if cfg.killsound_enabled {
            let (p, custom) = cfg.killsound_preset.vpk_path();
            cache.prefetch(crate::fxhash::hash_bytes(p.as_bytes()), p, custom, store);
        }
    }

    /// Reconstruct active looping & long-running sounds (payload hum, medigun, voicelines, music)
    /// when scrubbing or jumping to an arbitrary tick `cur_tick`.
    fn reconstruct_on_seek(&mut self, input: &AudioFrameInput<'_>, cur_tick: f64) {
        let tl = input.timeline;
        let tick_dt = tl.tick_interval.max(0.001) as f64;
        let cur_i = cur_tick.floor() as i32;
        let lookback_ticks = (12.0 / tick_dt) as i32;
        let start_t = cur_i - lookback_ticks;

        let lo = tl.sounds.partition_point(|e| e.tick < start_t);
        let hi = tl.sounds.partition_point(|e| e.tick <= cur_i);
        if lo >= hi {
            return;
        }

        let pov_viewer_eid =
            resolve_viewer_entity(tl, input.sampled, input.cam_mode, input.follow_entity);

        // Track the latest non-stopped sound per `(entity_index, channel, sound_index)`
        let mut candidates: Vec<(usize, &DemoSoundEvent)> = Vec::new();
        for (rel_i, ev) in tl.sounds[lo..hi].iter().enumerate() {
            let stop = (ev.flags & (SND_STOP | SND_STOP_LOOPING)) != 0;
            let stop_loop = (ev.flags & SND_STOP_LOOPING) != 0;
            if stop {
                candidates.retain(|&(_, prev)| {
                    if ev.entity_index != 0 && prev.entity_index != ev.entity_index {
                        return true;
                    }
                    if !stop_loop
                        && ev.channel != CHAN_AUTO
                        && prev.channel != ev.channel
                    {
                        return true;
                    }
                    if ev.sound_index != 0
                        && (ev.flags & crate::timeline::SND_IGNORE_NAME) == 0
                        && prev.sound_index != ev.sound_index
                    {
                        return true;
                    }
                    false
                });
                continue;
            }
            if (ev.flags & (SND_CHANGE_VOL | SND_CHANGE_PITCH)) != 0 {
                continue;
            }
            // Only keep sounds likely to be looping, ambient, music, or voice lines
            let Some(Some(parsed)) = self.parsed_precache.get(ev.sound_index as usize) else {
                continue;
            };
            let is_long_or_loop = (ev.meta & DEMO_SOUND_AMBIENT) != 0
                || parsed.is_music
                || parsed.is_voice
                || parsed.vpk_path.contains("loop")
                || parsed.vpk_path.contains("hum")
                || parsed.vpk_path.contains("beam")
                || parsed.vpk_path.contains("spin")
                || parsed.vpk_path.contains("cart");
            if !is_long_or_loop {
                continue;
            }
            // Replace same (entity, channel) if non-AUTO
            if ev.entity_index != 0 && ev.channel != CHAN_AUTO {
                candidates.retain(|&(_, prev)| {
                    !(prev.entity_index == ev.entity_index && prev.channel == ev.channel)
                });
            }
            candidates.push((lo + rel_i, ev));
        }

        // Start only the 12 most recent surviving long/looping sounds at exact seek offset!
        let keep_start = candidates.len().saturating_sub(12);
        for &(_, ev) in &candidates[keep_start..] {
            let elapsed_secs = ((cur_tick - ev.tick as f64) * tick_dt).max(0.0);
            self.dispatch_svc_sound(ev, input, pov_viewer_eid, elapsed_secs);
        }
    }

    fn dispatch_svc_sound(
        &mut self,
        ev: &DemoSoundEvent,
        input: &AudioFrameInput<'_>,
        pov_viewer_eid: u8,
        seek_offset_secs: f64,
    ) {
        let parsed = self
            .parsed_precache
            .get(ev.sound_index as usize)
            .and_then(|o| o.as_ref());

        // Handle SND_STOP / SND_STOP_LOOPING / SND_CHANGE_VOL / SND_CHANGE_PITCH
        let alter_mask = SND_STOP | SND_STOP_LOOPING | SND_CHANGE_VOL | SND_CHANGE_PITCH;
        if (ev.flags & alter_mask) != 0 {
            let hash = parsed.map(|p| p.hash).unwrap_or(0);
            let _ = self.bridge.cmds.try_push(MixerCommand::Alter {
                entity_index: ev.entity_index,
                channel: ev.channel,
                sound_hash: hash,
                flags: ev.flags,
                volume: ev.volume as f32 / 255.0,
                pitch: ev.pitch,
            });
            return;
        }

        let Some(parsed) = parsed.cloned() else {
            return;
        };

        let is_local = input.cam_mode == CameraMode::Pov
            && pov_viewer_eid != 0
            && ev.entity_index == pov_viewer_eid as u16;

        let mut origin = ev.origin;
        if origin == [0.0; 3] && ev.entity_index > 0 {
            if let Some(p) = input
                .sampled
                .players
                .iter()
                .find(|p| p.entity_id as u16 == ev.entity_index)
            {
                origin = [p.origin[0], p.origin[1], p.origin[2] + 40.0];
            } else if let Some(pr) = input
                .sampled
                .dynamic_props
                .iter()
                .find(|pr| pr.entity_id == ev.entity_index)
            {
                origin = pr.origin;
            }
        }

        let category = if parsed.is_music {
            SoundCategory::Music
        } else if parsed.is_voice || ev.channel == CHAN_VOICE {
            SoundCategory::Voice
        } else {
            SoundCategory::WorldSfx
        };

        let mut vflags = 0u8;
        if is_local {
            vflags |= VFLAG_PLAYER_LOCAL;
        }
        if (parsed.char_flags & SFLAG_OMNI) != 0 {
            vflags |= VFLAG_OMNI;
        }
        if (parsed.char_flags & SFLAG_DISTVARIANT) != 0 {
            vflags |= VFLAG_DIST_VARIANT;
        }
        if (ev.meta & DEMO_SOUND_AMBIENT) != 0 {
            vflags |= VFLAG_AMBIENT;
        }

        let (start_offset_secs, delay_frames) = if seek_offset_secs > 0.0 {
            (seek_offset_secs - ev.delay_secs.min(0.0) as f64, 0u32)
        } else if ev.delay_secs < 0.0 {
            (-ev.delay_secs as f64, 0u32)
        } else if ev.delay_secs > 0.0 {
            (
                0.0,
                ((ev.delay_secs.min(4.0) * OUTPUT_SAMPLE_RATE as f32).round()) as u32,
            )
        } else {
            (0.0, 0u32)
        };

        let occ = compute_occlusion(
            input.config.occlusion_enabled,
            is_local || ev.soundlevel == 0 || parsed.is_music,
            input.cam_pos,
            origin,
            input.bsp_tree,
        );

        self.fire_or_queue(
            parsed.hash,
            &parsed.vpk_path,
            true,
            ev.entity_index,
            ev.channel,
            ev.flags,
            ev.soundlevel,
            ev.volume as f32 / 255.0,
            ev.pitch,
            origin,
            start_offset_secs,
            delay_frames,
            category,
            vflags,
            occ,
        );
    }

    fn dispatch_explosion_sound(
        &mut self,
        ev: &crate::timeline::ExplosionEvent,
        seed: u64,
        input: &AudioFrameInput<'_>,
    ) {
        let Some(scripts) = self.scripts.as_ref() else {
            return;
        };
        // Avoid double-playing if a server `svc_Sounds` explosion already fired nearby on the same tick
        let lo = input.timeline.sounds.partition_point(|s| s.tick < ev.tick - 2);
        let hi = input.timeline.sounds.partition_point(|s| s.tick <= ev.tick + 2);
        for s in &input.timeline.sounds[lo..hi] {
            let d2 = dist3_sq(s.origin, ev.pos);
            if d2 < 96.0 * 96.0 {
                if let Some(Some(p)) = self.parsed_precache.get(s.sound_index as usize) {
                    if p.vpk_path.contains("explode") || p.vpk_path.contains("detonate") {
                        return;
                    }
                }
            }
        }

        let Some(entry) = scripts.resolve_explosion(ev, input.item_schema) else {
            return;
        };
        let Some(wave) = entry.pick_wave(seed ^ (ev.tick as u64)) else {
            return;
        };
        let Some(parsed) = parse_sound_path(wave) else {
            return;
        };
        let pitch = entry.pick_pitch(seed.wrapping_add(ev.tick as u64));
        let mut vflags = 0u8;
        if (parsed.char_flags & SFLAG_DISTVARIANT) != 0 {
            vflags |= VFLAG_DIST_VARIANT;
        }
        if (parsed.char_flags & SFLAG_OMNI) != 0 {
            vflags |= VFLAG_OMNI;
        }
        let occ = compute_occlusion(
            input.config.occlusion_enabled,
            false,
            input.cam_pos,
            ev.pos,
            input.bsp_tree,
        );

        self.fire_or_queue(
            parsed.hash,
            &parsed.vpk_path,
            true,
            0,
            CHAN_STATIC,
            0,
            entry.soundlevel,
            entry.volume,
            pitch,
            ev.pos,
            0.0,
            0,
            SoundCategory::WorldSfx,
            vflags,
            occ,
        );
    }

    fn dispatch_pov_weapon_shots(
        &mut self,
        prev_i: i32,
        cur_i: i32,
        pov_eid: u8,
        input: &AudioFrameInput<'_>,
        pov_viewer_eid: u8,
    ) {
        let Some(scripts) = self.scripts.as_ref().cloned() else {
            return;
        };
        let tl = input.timeline;

        // Gather shot ticks for POV player from muzzle flashes + AttackPrimary anim events
        let mut shot_tick: Option<(i32, bool)> = None;

        let mf_lo = tl.muzzle_flashes.partition_point(|e| e.tick <= prev_i);
        let mf_hi = tl.muzzle_flashes.partition_point(|e| e.tick <= cur_i);
        for m in &tl.muzzle_flashes[mf_lo..mf_hi] {
            if m.entity_id == pov_eid {
                shot_tick = Some((m.tick, false));
                break;
            }
        }

        if shot_tick.is_none() {
            let ae_lo = tl.anim_events.partition_point(|e| e.tick <= prev_i);
            let ae_hi = tl.anim_events.partition_point(|e| e.tick <= cur_i);
            for a in &tl.anim_events[ae_lo..ae_hi] {
                if a.entity_id == pov_eid && a.kind() == PlayerAnimEventKind::AttackPrimary {
                    shot_tick = Some((a.tick, false));
                    break;
                }
            }
        }

        let Some((st, mut is_crit)) = shot_tick else {
            return;
        };

        // Minimum spacing (~75ms / 5 ticks) prevents Minigun/Flamethrower tick spam
        if st - self.last_pov_synth_tick < 5 {
            return;
        }

        // Check if `svc_Sounds` ALREADY emitted a `CHAN_WEAPON` sound for `pov_eid` within ±3 ticks!
        let s_lo = tl.sounds.partition_point(|s| s.tick < st - 3);
        let s_hi = tl.sounds.partition_point(|s| s.tick <= st + 3);
        for s in &tl.sounds[s_lo..s_hi] {
            if s.entity_index == pov_eid as u16
                && s.channel == CHAN_WEAPON
                && (s.flags & (SND_STOP | SND_STOP_LOOPING)) == 0
            {
                return;
            }
        }

        // Check if this shot was a crit via tracers or newly spawned POV projectiles
        let tr_lo = tl.tracers.partition_point(|t| t.tick < st - 1);
        let tr_hi = tl.tracers.partition_point(|t| t.tick <= st + 1);
        for t in &tl.tracers[tr_lo..tr_hi] {
            if t.entity_id == pov_eid && t.is_crit() {
                is_crit = true;
                break;
            }
        }

        let pov_player = input
            .sampled
            .players
            .iter()
            .find(|p| p.entity_id == pov_eid);
        let class_id = pov_player.map(|p| p.class_id).unwrap_or(0);
        let origin = pov_player
            .map(|p| [p.origin[0], p.origin[1], p.origin[2] + 56.0])
            .unwrap_or(input.cam_pos);
        let w_mi = if input.sampled.pov_viewmodel.weapon_model_index != 0 {
            input.sampled.pov_viewmodel.weapon_model_index
        } else {
            pov_player.map(|p| p.weapon_model_index).unwrap_or(0)
        };
        let w_path = resolve_model_path(&tl.model_precache, &tl.dynamic_models, w_mi);
        // Skip continuous beam/melee/medigun weapons that rely on loop/swing audio unless explicitly overridden
        if let Some(wp) = w_path {
            let lp = wp.to_ascii_lowercase();
            if lp.contains("medigun") || lp.contains("pda") || lp.contains("sapper") || lp.contains("lunchbox") {
                return;
            }
        }

        let Some(entry) = scripts.resolve_pov_weapon_shot(
            input.sampled.pov_hud.item_def_index,
            w_path,
            class_id,
            is_crit,
            input.item_schema,
        ) else {
            return;
        };
        let Some(wave) = entry.pick_wave(st as u64) else {
            return;
        };
        let Some(parsed) = parse_sound_path(wave) else {
            return;
        };

        self.last_pov_synth_tick = st;
        let is_local = input.cam_mode == CameraMode::Pov && pov_viewer_eid == pov_eid;
        let mut vflags = 0u8;
        if is_local {
            vflags |= VFLAG_PLAYER_LOCAL;
        }
        if (parsed.char_flags & SFLAG_DISTVARIANT) != 0 {
            vflags |= VFLAG_DIST_VARIANT;
        }
        if (parsed.char_flags & SFLAG_OMNI) != 0 {
            vflags |= VFLAG_OMNI;
        }

        self.fire_or_queue(
            parsed.hash,
            &parsed.vpk_path,
            true,
            pov_eid as u16,
            CHAN_WEAPON,
            0,
            entry.soundlevel,
            entry.volume * 0.92,
            entry.pick_pitch(st as u64),
            origin,
            0.0,
            0,
            SoundCategory::WorldSfx,
            vflags,
            1.0,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn fire_or_queue(
        &mut self,
        hash: u64,
        vpk_path: &str,
        allow_custom: bool,
        entity_index: u16,
        channel: u8,
        flags: u16,
        soundlevel: u16,
        volume: f32,
        pitch: u8,
        origin: [f32; 3],
        start_offset_secs: f64,
        delay_frames: u32,
        category: SoundCategory,
        vflags: u8,
        occlusion: f32,
    ) {
        let (Some(store), Some(cache)) = (self.store.as_ref(), self.cache.as_mut()) else {
            return;
        };
        match cache.get_or_prefetch(hash, vpk_path, allow_custom, store) {
            CacheLookup::Hit(clip) => {
                self.push_start_cmd(
                    clip,
                    hash,
                    entity_index,
                    channel,
                    flags,
                    soundlevel,
                    volume,
                    pitch,
                    origin,
                    start_offset_secs,
                    delay_frames,
                    category,
                    vflags,
                    occlusion,
                );
            }
            CacheLookup::Pending => {
                self.pending_triggers.push(
                    hash,
                    PendingPlay {
                        vpk_path: vpk_path.to_string(),
                        allow_custom,
                        entity_index,
                        channel,
                        flags,
                        soundlevel,
                        volume,
                        pitch,
                        origin,
                        start_offset_secs,
                        delay_frames,
                        category,
                        vflags,
                        occlusion,
                    },
                );
            }
            CacheLookup::Missing => {}
        }
    }

    fn drain_pending_triggers(&mut self) {
        let (Some(store), Some(cache)) = (self.store.as_ref(), self.cache.as_mut()) else {
            return;
        };
        let bridge = Arc::clone(&self.bridge);
        self.pending_triggers.drain_ready(|hash, p| {
            match cache.get_or_prefetch(hash, &p.vpk_path, p.allow_custom, store) {
                CacheLookup::Hit(clip) => {
                    let start_frame = p.start_offset_secs * clip.sample_rate as f64;
                    let cmd = Box::new(StartVoiceCmd {
                        clip,
                        sound_hash: hash,
                        entity_index: p.entity_index,
                        channel: p.channel,
                        flags: p.flags,
                        soundlevel: p.soundlevel,
                        volume: p.volume,
                        pitch: p.pitch,
                        origin: p.origin,
                        start_frame,
                        delay_frames: p.delay_frames,
                        category: p.category,
                        vflags: p.vflags,
                        occlusion: p.occlusion,
                    });
                    let _ = bridge.cmds.try_push(MixerCommand::Start(cmd));
                    Some(true)
                }
                CacheLookup::Missing => Some(false),
                CacheLookup::Pending => None,
            }
        });
    }

    #[allow(clippy::too_many_arguments)]
    fn push_start_cmd(
        &self,
        clip: Arc<DecodedClip>,
        sound_hash: u64,
        entity_index: u16,
        channel: u8,
        flags: u16,
        soundlevel: u16,
        volume: f32,
        pitch: u8,
        origin: [f32; 3],
        start_offset_secs: f64,
        delay_frames: u32,
        category: SoundCategory,
        vflags: u8,
        occlusion: f32,
    ) {
        let start_frame = start_offset_secs * clip.sample_rate as f64;
        let cmd = Box::new(StartVoiceCmd {
            clip,
            sound_hash,
            entity_index,
            channel,
            flags,
            soundlevel,
            volume,
            pitch,
            origin,
            start_frame,
            delay_frames,
            category,
            vflags,
            occlusion,
        });
        let _ = self.bridge.cmds.try_push(MixerCommand::Start(cmd));
    }
}

impl AudioEngine {
    /// Emit TF2 hitsounds & killsounds (`tf_dingalingaling` / `tf_dingalingaling_lasthit`)
    /// matching Valve's exact `CHudAccountPanel` damage-to-pitch formula.
    fn dispatch_hit_and_kill_sounds_tl(
        &mut self,
        tl: &DemoTimeline,
        prev_i: i32,
        cur_i: i32,
        viewer_eid: u8,
        cfg: &AudioConfig,
    ) {
        // Check if viewer scored a kill in `(prev_i, cur_i]`
        let mut kill_tick: Option<i32> = None;
        let k_lo = tl.kills.partition_point(|k| k.tick <= prev_i);
        let k_hi = tl.kills.partition_point(|k| k.tick <= cur_i);
        for k in &tl.kills[k_lo..k_hi] {
            if k.attacker_entity == viewer_eid && k.victim_entity != viewer_eid {
                kill_tick = Some(k.tick);
                break;
            }
        }

        // Check damage dealt by viewer in `(prev_i, cur_i]`
        let mut max_dmg: i32 = 0;
        let mut dmg_tick: i32 = cur_i;
        let d_lo = tl.damage_numbers.partition_point(|d| d.tick <= prev_i);
        let d_hi = tl.damage_numbers.partition_point(|d| d.tick <= cur_i);
        for d in &tl.damage_numbers[d_lo..d_hi] {
            if d.attacker_entity == viewer_eid
                && !d.victim_stealthed()
                && matches!(d.kind(), CombatTextKind::Damage | CombatTextKind::BuildingDamage)
                && d.damage > 0
            {
                if (d.damage as i32) > max_dmg {
                    max_dmg = d.damage as i32;
                    dmg_tick = d.tick;
                }
            }
        }

        if let Some(kt) = kill_tick {
            if cfg.killsound_enabled {
                let (path, allow_custom) = cfg.killsound_preset.vpk_path();
                let dmg_for_pitch = if max_dmg > 0 { max_dmg } else { 100 };
                let pitch = remap_dmg_pitch(
                    dmg_for_pitch,
                    cfg.killsound_pitch_min,
                    cfg.killsound_pitch_max,
                );
                let hash = crate::fxhash::hash_bytes(path.as_bytes());
                self.last_hitsound_time = Some(Instant::now());
                self.fire_or_queue(
                    hash,
                    path,
                    allow_custom,
                    0,
                    CHAN_AUTO,
                    0,
                    0,
                    1.0,
                    pitch,
                    [0.0; 3],
                    0.0,
                    0,
                    SoundCategory::Killsound,
                    VFLAG_PLAYER_LOCAL | VFLAG_OMNI,
                    1.0,
                );
                let _ = kt;
                return;
            }
        }

        if max_dmg > 0 && cfg.hitsound_enabled {
            let now = Instant::now();
            if let Some(prev) = self.last_hitsound_time {
                if now.duration_since(prev).as_millis() < 22 {
                    return;
                }
            }
            self.last_hitsound_time = Some(now);
            let (path, allow_custom) = cfg.hitsound_preset.vpk_path(dmg_tick as u64);
            let pitch = remap_dmg_pitch(max_dmg, cfg.hitsound_pitch_min, cfg.hitsound_pitch_max);
            let hash = crate::fxhash::hash_bytes(path.as_bytes());
            self.fire_or_queue(
                hash,
                path,
                allow_custom,
                0,
                CHAN_AUTO,
                0,
                0,
                1.0,
                pitch,
                [0.0; 3],
                0.0,
                0,
                SoundCategory::Hitsound,
                VFLAG_PLAYER_LOCAL | VFLAG_OMNI,
                1.0,
            );
        }
    }
}

/// Exact Valve TF2 `RemapValClamped(damage, 10, 150, pitch_min_dmg, pitch_max_dmg)`.
#[inline]
fn remap_dmg_pitch(damage: i32, pitch_min_dmg: u8, pitch_max_dmg: u8) -> u8 {
    let t = ((damage as f32 - 10.0) / (150.0 - 10.0)).clamp(0.0, 1.0);
    let p = pitch_min_dmg as f32 + t * (pitch_max_dmg as f32 - pitch_min_dmg as f32);
    p.round().clamp(1.0, 255.0) as u8
}

#[inline]
fn resolve_viewer_entity(
    tl: &DemoTimeline,
    sampled: &SampledFrame,
    cam_mode: CameraMode,
    follow_entity: u8,
) -> u8 {
    match cam_mode {
        CameraMode::Pov => {
            if sampled.pov_obs_mode == 4 && sampled.pov_obs_target != 0 {
                sampled.pov_obs_target
            } else {
                tl.pov_entity_id.unwrap_or(0) as u8
            }
        }
        CameraMode::Follow => follow_entity,
        CameraMode::Free => 0,
    }
}

#[inline]
fn compute_occlusion(
    enabled: bool,
    bypass: bool,
    cam_pos: [f32; 3],
    src_pos: [f32; 3],
    bsp_tree: Option<&BspTree>,
) -> f32 {
    if !enabled || bypass {
        return 1.0;
    }
    let Some(bsp) = bsp_tree else {
        return 1.0;
    };
    let d2 = dist3_sq(cam_pos, src_pos);
    if d2 < 32.0 * 32.0 || d2 > 4000.0 * 4000.0 {
        return 1.0;
    }
    if bsp.trace_brush_los(cam_pos, src_pos) {
        1.0
    } else {
        0.52 // Subtle authentic Source obstructed wall attenuation
    }
}

#[inline]
fn dist3_sq(a: [f32; 3], b: [f32; 3]) -> f32 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    dx * dx + dy * dy + dz * dz
}

fn spawn_audio_asset_loader(tf_dir: PathBuf) -> Receiver<(SoundAssetStore, Arc<SoundScriptDb>)> {
    let (tx, rx) = mpsc::channel();
    let _ = std::thread::Builder::new()
        .name("demforge-snd-init".into())
        .spawn(move || {
            let _g = crate::sched::restrict_worker_live();
            let store = SoundAssetStore {
                pak: None,
                base: shared_sound_vpks(&tf_dir),
            };
            let scripts = shared_sound_scripts(&tf_dir);
            let _ = tx.send((store, scripts));
        });
    rx
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio::assets::{decode_mp3, decode_wav};
    use crate::audio::mixer::{
        soundlevel_to_dist_mult, valve_attenuation_gain, MixerRt, SpscRing,
    };

    #[test]
    fn spsc_ring_fifo_and_wraparound() {
        let r: SpscRing<u32, 8> = SpscRing::new();
        for round in 0..20u32 {
            for i in 0..8u32 {
                assert!(r.try_push(round * 100 + i).is_ok());
            }
            assert!(r.try_push(999).is_err());
            for i in 0..8u32 {
                assert_eq!(r.try_pop(), Some(round * 100 + i));
            }
            assert_eq!(r.try_pop(), None);
        }
    }

    #[test]
    fn valve_attenuation_curve_matches_source_engine() {
        let dm_norm = soundlevel_to_dist_mult(75);
        let dm_gun = soundlevel_to_dist_mult(140);
        // Unattenuated (SNDLVL_NONE = 0) stays 1.0 at any distance
        assert_eq!(valve_attenuation_gain(0, 0.0, 5000.0), 1.0);
        // Close distance compresses smoothly toward 1.0
        let g_close = valve_attenuation_gain(75, dm_norm, 20.0);
        assert!(g_close > 0.90 && g_close <= 1.0, "g_close={g_close}");
        // Gunfire (140 dB) carries much farther than normal (75 dB)
        let g_norm_far = valve_attenuation_gain(75, dm_norm, 1200.0);
        let g_gun_far = valve_attenuation_gain(140, dm_gun, 1200.0);
        assert!(g_gun_far > g_norm_far * 3.0, "gun={g_gun_far} norm={g_norm_far}");
    }

    #[test]
    fn wav_decoder_handles_pcm16_and_cue_loop() {
        // Construct minimal valid 16-bit mono WAV with 4 samples + cue loop at frame 2
        let mut wav = Vec::new();
        let data_bytes: [i16; 4] = [0, 16384, -16384, 32767];
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&0u32.to_le_bytes()); // patched below
        wav.extend_from_slice(b"WAVE");
        // fmt chunk
        wav.extend_from_slice(b"fmt ");
        wav.extend_from_slice(&16u32.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes()); // PCM
        wav.extend_from_slice(&1u16.to_le_bytes()); // mono
        wav.extend_from_slice(&44100u32.to_le_bytes());
        wav.extend_from_slice(&88200u32.to_le_bytes());
        wav.extend_from_slice(&2u16.to_le_bytes());
        wav.extend_from_slice(&16u16.to_le_bytes());
        // data chunk
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&8u32.to_le_bytes());
        for s in data_bytes {
            wav.extend_from_slice(&s.to_le_bytes());
        }
        // cue chunk (1 cue point at sample_offset = 2)
        wav.extend_from_slice(b"cue ");
        wav.extend_from_slice(&28u32.to_le_bytes());
        wav.extend_from_slice(&1u32.to_le_bytes()); // num cues
        wav.extend_from_slice(&0u32.to_le_bytes()); // id
        wav.extend_from_slice(&2u32.to_le_bytes()); // position
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&0u32.to_le_bytes()); // chunk start
        wav.extend_from_slice(&0u32.to_le_bytes()); // block start
        wav.extend_from_slice(&2u32.to_le_bytes()); // sample offset
        let riff_sz = (wav.len() - 8) as u32;
        wav[4..8].copy_from_slice(&riff_sz.to_le_bytes());

        let clip = decode_wav(&wav).expect("decode_wav failed");
        assert_eq!(clip.sample_rate, 44100);
        assert_eq!(clip.channels, 1);
        assert_eq!(clip.samples.as_ref(), &data_bytes);
        assert_eq!(clip.loop_start, Some(2));
    }

    #[test]
    fn real_tf2_sound_vpk_wav_mp3_and_scripts_decode() {
        let tf_dir = Path::new("/home/naxeron/.local/share/Steam/steamapps/common/Team Fortress 2/tf");
        if !tf_dir.join("tf2_sound_misc_dir.vpk").is_file() {
            return;
        }
        let store = SoundAssetStore::open(tf_dir, None);
        let scripts = SoundScriptDb::load_from_tf_dir(tf_dir);
        assert!(scripts.len() > 200, "expected >200 soundscripts, got {}", scripts.len());
        assert!(scripts.get("BaseExplosionEffect.Sound").is_some());
        assert!(scripts.get("Weapon_RPG.Single").is_some());

        // Real TF2 WAV (hitsound + distance-variant explosion)
        let hit_raw = store
            .read_sound("sound/ui/hitsound.wav", false)
            .expect("missing stock hitsound.wav");
        let hit = decode_wav(&hit_raw).expect("hitsound.wav decode failed");
        assert!(hit.frame_count() > 500 && hit.sample_rate >= 22050);

        let exp_raw = store
            .read_sound("sound/weapons/explode3.wav", false)
            .expect("missing explode3.wav");
        let exp = decode_wav(&exp_raw).expect("explode3.wav decode failed");
        assert!(exp.frame_count() > 1000);

        // Real TF2 MP3 voiceline via dynamic libmpg123
        if mp3_decoder_available() {
            let vo_raw = store
                .read_sound("sound/vo/scout_painsharp04.mp3", false)
                .expect("missing scout_painsharp04.mp3");
            let vo = decode_mp3(&vo_raw).expect("mp3 decode failed");
            assert!(vo.frame_count() > 1000 && vo.sample_rate >= 22050);
            eprintln!(
                "[AUDIO ASSET TEST] scripts={} hitsound={}f@{}Hz explode3={}f@{}Hz/{}ch vo_mp3={}f@{}Hz/{}ch",
                scripts.len(),
                hit.frame_count(),
                hit.sample_rate,
                exp.frame_count(),
                exp.sample_rate,
                exp.channels,
                vo.frame_count(),
                vo.sample_rate,
                vo.channels,
            );
        }

        // Exercise RT mixer on real decoded clip & confirm zero panics, real non-zero stereo output,
        // and clean Arc retirement!
        let bridge = Arc::new(MixerBridge::new());
        let mut rt = MixerRt::new(Arc::clone(&bridge));
        let mut scene = SceneParams::default();
        scene.active = true;
        scene.master_vol = 1.0;
        let _ = bridge.cmds.try_push(MixerCommand::UpdateScene(scene));
        let clip_arc = Arc::new(hit);
        let _ = bridge.cmds.try_push(MixerCommand::Start(Box::new(StartVoiceCmd {
            clip: clip_arc,
            sound_hash: 1,
            entity_index: 0,
            channel: CHAN_AUTO,
            flags: 0,
            soundlevel: 0,
            volume: 1.0,
            pitch: 100,
            origin: [0.0; 3],
            start_frame: 0.0,
            delay_frames: 0,
            category: SoundCategory::Hitsound,
            vflags: VFLAG_PLAYER_LOCAL | VFLAG_OMNI,
            occlusion: 1.0,
        })));
        let mut out = [0.0f32; 256];
        rt.mix_interleaved_f32(&mut out, 128);
        let energy: f32 = out.iter().map(|s| s * s).sum();
        assert!(energy > 1e-4, "expected audible mixed signal, got energy={energy}");
        let _ = bridge.cmds.try_push(MixerCommand::StopAll);
        rt.mix_interleaved_f32(&mut out, 128);
        assert!(bridge.retire_clips.try_pop().is_some(), "expected clip retired off-RT");
    }

    #[test]
    fn live_pipewire_silent_rt_handshake() {
        let bridge = Arc::new(MixerBridge::new());
        let backend = AudioBackend::start(Arc::clone(&bridge));
        eprintln!("[AUDIO BACKEND TEST] started backend = {:?}", backend.kind());
        if backend.kind() == BackendKind::PipeWire {
            // Wait up to 250ms for PipeWire's SCHED_FIFO RT callback to fire on silence
            let t0 = Instant::now();
            while bridge.telemetry.callbacks.load(Ordering::Relaxed) == 0
                && t0.elapsed().as_millis() < 250
            {
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
            let cbs = bridge.telemetry.callbacks.load(Ordering::Relaxed);
            let q = bridge.telemetry.last_quantum.load(Ordering::Relaxed);
            eprintln!("[AUDIO BACKEND TEST] PipeWire RT callbacks={cbs}, quantum={q} frames");
            assert!(cbs > 0, "expected PipeWire RT process callback to execute");
        }
        drop(backend);
    }

    #[test]
    fn real_demo_sound_coverage_and_rt_mixer_perf() {
        let tf_dir = Path::new("/home/naxeron/.local/share/Steam/steamapps/common/Team Fortress 2/tf");
        let demo = tf_dir.join("demos/naxeron2026-12-13_20-15-12.dem");
        if !demo.is_file() || !tf_dir.join("tf2_sound_misc_dir.vpk").is_file() {
            return;
        }
        let tl = DemoTimeline::load(&demo, false).expect("load demo");
        let bsp_path = tf_dir.join("maps").join(format!("{}.bsp", tl.header.map_name));
        let pak = if bsp_path.is_file() {
            crate::vpk::ZipPak::open_from_bsp(&bsp_path)
        } else {
            None
        };
        let store = SoundAssetStore::open(tf_dir, pak);

        let mut unique_paths: Vec<String> = Vec::new();
        let mut seen = crate::fxhash::FxHashSet::default();
        for ev in &tl.sounds {
            if (ev.flags & (SND_STOP | SND_STOP_LOOPING)) != 0 {
                continue;
            }
            if let Some(raw) = tl.sound_precache.get(ev.sound_index as usize) {
                if let Some(p) = parse_sound_path(raw) {
                    if seen.insert(p.hash) {
                        unique_paths.push(p.vpk_path);
                    }
                }
            }
        }
        let mut found = 0usize;
        let mut decoded = 0usize;
        let mut missing_samples: Vec<String> = Vec::new();
        let mut decode_fail_samples: Vec<String> = Vec::new();
        let mut first_clip: Option<Arc<DecodedClip>> = None;
        for p in &unique_paths {
            if let Some(raw) = store.read_sound(p, true) {
                found += 1;
                if let Some(c) = crate::audio::assets::decode_audio_bytes(p, &raw) {
                    decoded += 1;
                    if first_clip.is_none() && c.frame_count() > 2000 {
                        first_clip = Some(Arc::new(c));
                    }
                } else if decode_fail_samples.len() < 10 {
                    decode_fail_samples.push(p.clone());
                }
            } else if missing_samples.len() < 10 {
                missing_samples.push(p.clone());
            }
        }
        eprintln!(
            "[SOUND COVERAGE] unique_played={} found={} ({:.1}%) decoded={} ({:.1}%) missing_ex={:?} decode_fail_ex={:?}",
            unique_paths.len(),
            found,
            100.0 * found as f64 / unique_paths.len().max(1) as f64,
            decoded,
            100.0 * decoded as f64 / found.max(1) as f64,
            missing_samples,
            decode_fail_samples,
        );
        assert!(
            found * 100 >= unique_paths.len() * 90,
            "expected >=90% sound file resolution"
        );
        assert!(
            decoded * 100 >= found * 98,
            "expected >=98% decode success of found files"
        );

        // Worst-case 64 simultaneous spatialized voices x 128-frame PipeWire quantum perf test
        if let Some(clip) = first_clip {
            let bridge = Arc::new(MixerBridge::new());
            let mut rt = MixerRt::new(Arc::clone(&bridge));
            let mut scene = SceneParams::default();
            scene.active = true;
            scene.master_vol = 0.7;
            let _ = bridge.cmds.try_push(MixerCommand::UpdateScene(scene));
            for i in 0..crate::audio::mixer::MAX_VOICES {
                let ang = (i as f32) * 0.2;
                let _ = bridge.cmds.try_push(MixerCommand::Start(Box::new(StartVoiceCmd {
                    clip: Arc::clone(&clip),
                    sound_hash: i as u64 + 1,
                    entity_index: (i % 32) as u16 + 1,
                    channel: CHAN_AUTO,
                    flags: 0,
                    soundlevel: 95,
                    volume: 0.8,
                    pitch: 95 + (i % 15) as u8,
                    origin: [ang.cos() * 400.0, ang.sin() * 400.0, 64.0],
                    start_frame: 0.0,
                    delay_frames: 0,
                    category: SoundCategory::WorldSfx,
                    vflags: crate::audio::mixer::VFLAG_LOOPING,
                    occlusion: 1.0,
                })));
            }
            let mut out = [0.0f32; 256];
            rt.mix_interleaved_f32(&mut out, 128); // warm
            const ITERS: usize = 2000;
            let t0 = Instant::now();
            for _ in 0..ITERS {
                rt.mix_interleaved_f32(&mut out, 128);
            }
            let us_per_block = t0.elapsed().as_secs_f64() * 1e6 / ITERS as f64;
            eprintln!(
                "[RT MIXER PERF] 64 simultaneous spatialized voices x 128f: {:.2} us / quantum (budget = 2666.7 us, CPU = {:.2}%)",
                us_per_block,
                us_per_block / 26.667,
            );
            bridge.drain_retired();
        }
    }
}
