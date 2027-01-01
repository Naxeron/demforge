//! Compact, flat-array random-access TF2 demo timeline for instant (<1 ms)
//! forward/backward scrubbing and smooth high-refresh (360Hz+) sub-tick interpolation.

use crate::analyzer::{AnalyzerConfig, ClipWindow, Highlight, HighlightTracker, ScanMode};
use crate::bitreader::{BitReader, PaddedBuf};
use crate::datatable::{BulletTracerStyle, ClassKind, DataTables, MuzzleFlashStyle};
use crate::demo::{parse_header, DemoError, DemoFrame, DemoHeader, FrameIter};
use crate::entity::{
    decode_temp_entities, iter_u128_ones, read_usercmd_buttons, DecodedTempEvent, EntityWorld,
    MatchHudState, ObjectiveResourceState, PovHudSnapshot, ProjectileState, PropAnimOverlay,
};
use crate::fxhash::FxHashMap;
use crate::gameevent::{
    parse_building_healed, parse_capture_blocked, parse_cp_touch, parse_flag_event, parse_npc_hurt,
    parse_object_destroyed, parse_player_death, parse_player_healed, parse_player_hurt,
    parse_point_captured, parse_round_start_full_reset, EventValue, GameEventSchema,
    KnownEventKind, EVENT_MASK_TIMELINE,
};
use crate::netmsg::{read_net_message_fast, NetMessage};
use crate::stringtable::StringTableStore;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

const EF_BONEMERGE: u16 = 0x0001;
const EF_NODRAW: u16 = 0x0020;
const K_RENDER_NONE: u8 = 10;

/// `ProjectileSnapshot::flags` bitmask.
pub const PROJ_FLAG_NO_MODEL: u8 = 1 << 0; // `kRenderNone` (e.g. Dragon's Fury fireball / Bison ring)
pub const PROJ_FLAG_FIREBALL: u8 = 1 << 1; // `CTFProjectile_BallOfFire` (`projectile_fireball` PCF)

/// Compact per-player snapshot stored contiguously in a single flat buffer.
/// Deduplicated weapon cosmetic/attachment/War Paint specification referenced by
/// `PlayerSnapshot::weapon_cosmetic_id` and `PovViewModelSnapshot::weapon_cosmetic_id`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct WeaponCosmeticSpec {
    pub paintkit_seed: u64,
    pub item_def_index: u16,
    pub paintkit_id: u16,
    pub paintkit_wear: u8,
    pub item_style: u8,
    /// bit 0 = `is_festivized` (attr 2053), bit 1 = `is_australium_item` (attr 2027).
    pub flags: u8,
    pub _pad: u8,
}

const _: () = assert!(std::mem::size_of::<WeaponCosmeticSpec>() == 16);
unsafe impl crate::cache::Pod for WeaponCosmeticSpec {}

impl WeaponCosmeticSpec {
    #[inline]
    pub fn is_festivized(self) -> bool {
        (self.flags & 1) != 0
    }

    #[inline]
    pub fn is_australium(self) -> bool {
        (self.flags & 2) != 0
    }

    #[inline]
    pub fn from_weapon(w: &crate::entity::WeaponState) -> Option<Self> {
        if w.item_def_index == 0
            && !w.is_festivized
            && !w.is_australium
            && w.paintkit_id == 0
            && w.item_style == 0
        {
            return None;
        }
        let mut flags = 0u8;
        if w.is_festivized {
            flags |= 1;
        }
        if w.is_australium {
            flags |= 2;
        }
        Some(Self {
            paintkit_seed: w.paintkit_seed(),
            item_def_index: w.item_def_index,
            paintkit_id: w.paintkit_id,
            paintkit_wear: w.paintkit_wear,
            item_style: w.item_style,
            flags,
            _pad: 0,
        })
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PlayerSnapshot {
    pub origin: [f32; 3],
    pub vel: [f32; 3],
    pub pitch: f32,
    pub yaw: f32,
    pub cond: u32, // TF_COND_* bitmask (bits 0..31)
    pub flags: u16, // bit0=alive, bit1=airborne, bit2=is_pov, bit3=ducking, bit4=jumping, bit5=airwalk, bit6=air_dashing, bit7=flamethrowing, bit8=carrying_object, bit9=flamethrower_crit, bit10=phlogistinator
    pub health: i16,
    pub weapon_model_index: u16,
    /// Index into `DemoTimeline::weapon_cosmetics` (`0` = stock / no item def).
    pub weapon_cosmetic_id: u16,
    pub body: u16,
    pub clip1: i16,
    pub entity_id: u8,
    pub team: u8,     // 2 = RED, 3 = BLU
    pub class_id: u8, // 1..=9
    pub uber_pct: u8,
    /// Valve `CTFPlayerShared::m_flInvisibility` quantized to `0..=255` (`0.0..=1.0`).
    pub invis_pct: u8,
    pub _pad: [u8; 3],
}

const _: () = assert!(std::mem::size_of::<PlayerSnapshot>() == 56);
unsafe impl crate::cache::Pod for PlayerSnapshot {}

impl PlayerSnapshot {
    #[inline]
    pub fn is_alive(self) -> bool {
        (self.flags & 1) != 0
    }

    #[inline]
    pub fn is_airborne(self) -> bool {
        (self.flags & 2) != 0
    }

    #[inline]
    pub fn is_pov(self) -> bool {
        (self.flags & 4) != 0
    }

    #[inline]
    pub fn is_ducking(self) -> bool {
        (self.flags & 8) != 0
    }

    #[inline]
    pub fn is_jumping(self) -> bool {
        (self.flags & 16) != 0
    }

    #[inline]
    pub fn is_airwalk(self) -> bool {
        (self.flags & 32) != 0
    }

    #[inline]
    pub fn is_air_dashing(self) -> bool {
        (self.flags & 64) != 0
    }

    #[inline]
    pub fn is_flamethrowing(self) -> bool {
        (self.flags & 128) != 0
    }

    #[inline]
    pub fn is_carrying_object(self) -> bool {
        (self.flags & 256) != 0
    }

    #[inline]
    pub fn is_flamethrower_crit(self) -> bool {
        (self.flags & 512) != 0
    }

    #[inline]
    pub fn is_phlogistinator(self) -> bool {
        (self.flags & 1024) != 0
    }

    #[inline]
    pub fn has_team_glows(self) -> bool {
        (self.flags & 2048) != 0
    }

    #[inline]
    pub fn has_glow_enabled(self) -> bool {
        (self.flags & 4096) != 0
    }

    #[inline]
    pub fn is_aiming(self) -> bool {
        (self.cond & (1 << 0)) != 0
    }

    #[inline]
    pub fn is_zoomed(self) -> bool {
        (self.cond & (1 << 1)) != 0
    }

    #[inline]
    pub fn is_stealthed(self) -> bool {
        (self.cond & (1 << 4)) != 0
    }

    #[inline]
    pub fn is_stealthed_blink(self) -> bool {
        (self.cond & (1 << 9)) != 0
    }

    #[inline]
    pub fn is_feign_death(self) -> bool {
        (self.cond & (1 << 13)) != 0
    }

    #[inline]
    pub fn is_jarated(self) -> bool {
        (self.cond & (1 << 24)) != 0
    }

    #[inline]
    pub fn invis_level(self) -> f32 {
        self.invis_pct as f32 * (1.0 / 255.0)
    }

    #[inline]
    pub fn is_invulnerable(self) -> bool {
        (self.cond & ((1 << 5) | (1 << 8))) != 0
    }

    #[inline]
    pub fn is_invuln_wearing_off(self) -> bool {
        (self.cond & (1 << 8)) != 0
    }

    #[inline]
    pub fn is_megahealed(self) -> bool {
        (self.cond & (1 << 28)) != 0
    }

    #[inline]
    pub fn is_critboosted(self) -> bool {
        (self.cond & (1 << 11)) != 0
    }

    #[inline]
    pub fn is_burning(self) -> bool {
        (self.cond & (1 << 22)) != 0
    }
}

/// Compact per-projectile snapshot stored contiguously in a single flat buffer.
#[derive(Debug, Clone, Copy)]
pub struct ProjectileSnapshot {
    pub entity_id: u16,
    pub serial: u16,
    pub model_index: u16,
    pub team: u8,
    pub critical: bool,
    pub flags: u8,
    /// Per-projectile `m_flSimulationTime - server_tick` lead (`-16..=24` ticks) for exact
    /// Valve `C_BaseEntity::Interpolate` alignment when `--cl-interp > 0`.
    pub sim_lead: i8,
    pub origin: [f32; 3],
    pub dir: [f32; 3],
    pub angles: [f32; 3],
}

impl ProjectileSnapshot {
    #[inline]
    pub fn no_model(self) -> bool {
        (self.flags & PROJ_FLAG_NO_MODEL) != 0
    }

    #[inline]
    pub fn is_fireball(self) -> bool {
        (self.flags & PROJ_FLAG_FIREBALL) != 0
    }
}

/// Compact live dynamic entity snapshot (payload cart, sentries, dispensers, moving doors, ammo/health).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DynamicPropSnapshot {
    pub entity_id: u16,
    pub model_index: u16,
    pub skin: i8,
    pub body: u16,
    pub team: u8,
    /// `0` = generic, `1` = Sentry, `2` = Dispenser, `3` = Teleporter, `4` = Sapper, `5` = CaptureFlag, `6` = DroppedWeapon.
    pub obj_kind: u8,
    pub health: i16,
    pub max_health: i16,
    pub upgrade_level: u8,
    pub obj_mode: u8,
    pub builder_entity: u8,
    pub item_def_index: u16,
    pub sequence: u16,
    pub seq_start_tick: i32,
    pub playback_rate: f32,
    pub cycle: f32,
    pub client_side_anim: bool,
    pub pose_loop_mask: u8,
    pub scale: f32,
    pub origin: [f32; 3],
    pub angles: [f32; 3],
    pub pose_params: [f32; 4],
    pub overlays: [PropAnimOverlay; 4],
}

/// Compact player cosmetic / hat / shield / backpack snapshot (`CTFWearable` bone-merged onto player).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct WearableSnapshot {
    /// Resolved paint color `0x00RRGGBB` for this wearable's team (`0` = unpainted).
    pub paint_rgb: u32,
    pub model_index: u16,
    pub item_def_index: u16,
    pub body: u16,
    pub owner_entity: u8,
    pub team: u8,
    pub skin: i8,
    pub item_style: u8,
    pub _pad: [u8; 2],
}

const _: () = assert!(std::mem::size_of::<WearableSnapshot>() == 16);
unsafe impl crate::cache::Pod for WearableSnapshot {}

/// Resolve TF2 cosmetic paint color matching `CEconItemView::GetModifiedRGBValue(bAltColor)`
/// (`econ_item_view.cpp:1565-1635`): attr 142 (`set item tint RGB`), attr 261 (`set item tint RGB 2`),
/// plus `kPaintConstant_OldTeamColor == 1` -> Team Spirit (`0xB8383B` RED / `0x5885A2` BLU).
#[inline]
fn resolve_wearable_paint(paint_rgb: u32, paint_rgb2: u32, team: u8) -> u32 {
    const OLD_TEAM_COLOR: u32 = 1;
    const RGB_INT_RED: u32 = 0x00B8_383B;
    const RGB_INT_BLUE: u32 = 0x0058_85A2;
    let is_blu = team == 3;
    if paint_rgb == OLD_TEAM_COLOR {
        if is_blu { RGB_INT_BLUE } else { RGB_INT_RED }
    } else if is_blu && paint_rgb2 != 0 {
        paint_rgb2
    } else {
        paint_rgb
    }
}

/// `MediBeamSnapshot::flags` bitmask matching live TF2 `CWeaponMedigun::UpdateEffects` & `ManageChargeEffect`.
pub const MEDIBEAM_FLAG_CHARGE_RELEASE: u8 = 1 << 0; // `m_bChargeRelease` -> `medicgun_beam_*_invun`
pub const MEDIBEAM_FLAG_FULL_CHARGE: u8 = 1 << 1; // `!m_bHolstered && (charge >= min_deploy || release)` -> `medicgun_invulnstatus_fullcharge_*`
pub const MEDIBEAM_FLAG_CUSTOM_OVERHEAL: u8 = 1 << 2; // Kritzkrieg (35) / Quick-Fix (411) / Vaccinator (998) -> `medicgun_beam_attrib_overheal_*`

/// Active Medigun healing beam (and/or full-charge muzzle spark state) for a live Medic.
/// When `target_entity == 0`, the Medic is not actively healing anyone, only holding a charged
/// unholstered Medigun (`MEDIBEAM_FLAG_FULL_CHARGE`) emitting `medicgun_invulnstatus_fullcharge_*`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct MediBeamSnapshot {
    pub healer_entity: u8,
    pub target_entity: u8,
    pub team: u8,
    pub uber_pct: u8,
    pub flags: u8,
}

const _: () = assert!(std::mem::size_of::<MediBeamSnapshot>() == 5);
unsafe impl crate::cache::Pod for MediBeamSnapshot {}

impl MediBeamSnapshot {
    #[inline]
    pub fn is_charge_release(self) -> bool {
        (self.flags & MEDIBEAM_FLAG_CHARGE_RELEASE) != 0
    }

    #[inline]
    pub fn is_full_charge_spark(self) -> bool {
        (self.flags & MEDIBEAM_FLAG_FULL_CHARGE) != 0
    }

    #[inline]
    pub fn has_custom_overheal(self) -> bool {
        (self.flags & MEDIBEAM_FLAG_CUSTOM_OVERHEAL) != 0
    }
}

/// First-person POV viewmodel state captured directly from `CTFViewModel` + `CTFWearableVM`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct PovViewModelSnapshot {
    pub seq_start_tick: i32,
    /// Tick when `sequence` itself changed (stable across `m_nAnimationParity` bumps on loops).
    pub seq_change_tick: i32,
    pub playback_rate: f32,
    pub arms_model_index: u16,
    pub weapon_model_index: u16,
    /// Index into `DemoTimeline::weapon_cosmetics` (`0` = stock / no item def).
    pub weapon_cosmetic_id: u16,
    pub sequence: u16,
    pub skin: i8,
    pub visible: u8,
    pub _pad: [u8; 2],
}

const _: () = assert!(std::mem::size_of::<PovViewModelSnapshot>() == 24);
unsafe impl crate::cache::Pod for PovViewModelSnapshot {}

impl PovViewModelSnapshot {
    #[inline]
    pub fn is_visible(self) -> bool {
        self.visible != 0
    }
}

/// Compact precomputed Valve `BobState_t` checkpoint at a demo tick (`tf_weaponbase.h:70-86`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct PovBobKey {
    /// Speed-integrated `m_flBobTime` wrapped into `[0, 2 * cl_bobcycle)` (`1.6s`) so phase
    /// preserves full `f32` precision over arbitrarily long demos with zero drift.
    pub bob_time: f32,
    /// Slew-rate-limited horizontal speed `m_flLastSpeed` clamped to `[-320, 320]` HU/s.
    pub last_speed: f32,
}

const _: () = assert!(std::mem::size_of::<PovBobKey>() == 8);
unsafe impl crate::cache::Pod for PovBobKey {}

/// Evaluated Valve `CalcViewModelBobHelper` output at an arbitrary continuous demo tick
/// (`game/shared/tf/tf_weaponbase.cpp:4720-4803`).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct PovViewModelBob {
    pub vertical: f32,
    pub lateral: f32,
}

/// Classification of a TF2 explosion matching `tf_fx_explosions.cpp` & `tf_obj.cpp`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum ExplosionKind {
    /// `ExplosionCore_MidAir` (airshot / direct player hit / mid-air sticky).
    MidAir = 0,
    /// `ExplosionCore_Wall` (world / brush impact oriented along surface normal `normal`).
    Wall = 1,
    /// `ExplosionCore_MidAir_Flare` (Detonator / Scorch Shot flare detonation).
    Flare = 2,
    /// `ExplosionCore_buildings` (destroyed Sentry / Dispenser / Teleporter).
    Building = 3,
    /// `ExplosionCore_sapperdestroyed` (destroyed Sapper).
    Sapper = 4,
    /// `ExplosionCore_MidAir_Jumper` / `ExplosionCore_Wall_Jumper`.
    Jumper = 5,
}

impl ExplosionKind {
    #[inline]
    pub fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Wall,
            2 => Self::Flare,
            3 => Self::Building,
            4 => Self::Sapper,
            5 => Self::Jumper,
            _ => Self::MidAir,
        }
    }
}

/// Recorded projectile / building detonation for authentic TF2 `.pcf` explosion FX & audio.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ExplosionEvent {
    pub tick: i32,
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    pub radius_scale: f32,
    /// Valve `ETFWeaponType` (`DT_TETFExplosion::m_iWeaponID`, `0` if synthesized).
    pub weapon_id: u16,
    /// Weapon econ item def index (`DT_TETFExplosion::m_nDefID`, `-1` if none).
    pub item_def_index: i16,
    pub team: u8,
    pub is_crit_u8: u8,
    pub kind_u8: u8,
    /// Valve `WeaponSound_t` (`DT_TETFExplosion::m_nSound`, e.g. `SPECIAL1 = 11`).
    pub sound_type: u8,
}

const _: () = assert!(std::mem::size_of::<ExplosionEvent>() == 40);
unsafe impl crate::cache::Pod for ExplosionEvent {}

impl ExplosionEvent {
    #[inline]
    pub fn is_crit(self) -> bool {
        self.is_crit_u8 != 0
    }

    #[inline]
    pub fn kind(self) -> ExplosionKind {
        ExplosionKind::from_u8(self.kind_u8)
    }
}

// Source Engine `SoundFlags_t` (`tf2_src/public/soundflags.h`).
pub const SND_CHANGE_VOL: u16 = 1 << 0;
pub const SND_CHANGE_PITCH: u16 = 1 << 1;
pub const SND_STOP: u16 = 1 << 2;
pub const SND_SPAWNING: u16 = 1 << 3;
pub const SND_DELAY: u16 = 1 << 4;
pub const SND_STOP_LOOPING: u16 = 1 << 5;
pub const SND_SPEAKER: u16 = 1 << 6;
pub const SND_SHOULDPAUSE: u16 = 1 << 7;
pub const SND_IGNORE_PHONEMES: u16 = 1 << 8;
pub const SND_IGNORE_NAME: u16 = 1 << 9;
pub const SND_DO_NOT_OVERWRITE_EXISTING_ON_CHANNEL: u16 = 1 << 10;

// Source Engine `CHAN_*` (`tf2_src/public/soundflags.h`).
pub const CHAN_AUTO: u8 = 0;
pub const CHAN_WEAPON: u8 = 1;
pub const CHAN_VOICE: u8 = 2;
pub const CHAN_ITEM: u8 = 3;
pub const CHAN_BODY: u8 = 4;
pub const CHAN_STREAM: u8 = 5;
pub const CHAN_STATIC: u8 = 6;
pub const CHAN_VOICE2: u8 = 7;

/// Bitmask flags on `DemoSoundEvent::meta`.
pub const DEMO_SOUND_AMBIENT: u8 = 1 << 0;
pub const DEMO_SOUND_SENTENCE: u8 = 1 << 1;

/// Compact 32-byte server-emitted `svc_Sounds` event decoded bit-for-bit from `SoundInfo_t::ReadDelta`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct DemoSoundEvent {
    pub tick: i32,
    /// Sub-tick delay or skipahead in seconds (`SoundInfo_t::fDelay`, negative = seek ahead).
    pub delay_secs: f32,
    pub entity_index: u16,
    /// Index into `DemoTimeline::sound_precache`.
    pub sound_index: u16,
    pub flags: u16,
    /// Source `soundlevel_t` (`0` = unattenuated, `1..=255` = dB, `256..=511` = GoldSrc compat).
    pub soundlevel: u16,
    pub channel: u8,
    pub pitch: u8,
    /// Volume quantized `0..=255` (`(fVolume * 255.0).round()`).
    pub volume: u8,
    pub meta: u8,
    pub origin: [f32; 3],
}

const _: () = assert!(std::mem::size_of::<DemoSoundEvent>() == 32);
unsafe impl crate::cache::Pod for DemoSoundEvent {}

/// Zero-padding `Pod` wire/storage layout for `ProjectileSnapshot` (`PodBuf::Mmap` zero-copy load!).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PackedProjectile {
    pub origin: [f32; 3],
    pub dir: [f32; 3],
    pub angles: [f32; 3],
    pub entity_id: u16,
    pub serial: u16,
    pub model_index: u16,
    pub team: u8,
    pub critical: u8,
    pub flags: u8,
    pub sim_lead: i8,
    pub _pad: [u8; 2],
}

const _: () = assert!(std::mem::size_of::<PackedProjectile>() == 48);
unsafe impl crate::cache::Pod for PackedProjectile {}

impl PackedProjectile {
    #[inline]
    pub fn from_snap(p: ProjectileSnapshot) -> Self {
        Self {
            origin: p.origin,
            dir: p.dir,
            angles: p.angles,
            entity_id: p.entity_id,
            serial: p.serial,
            model_index: p.model_index,
            team: p.team,
            critical: p.critical as u8,
            flags: p.flags,
            sim_lead: p.sim_lead,
            _pad: [0; 2],
        }
    }

    #[inline]
    pub fn to_snap(self) -> ProjectileSnapshot {
        ProjectileSnapshot {
            entity_id: self.entity_id,
            serial: self.serial,
            model_index: self.model_index,
            team: self.team,
            critical: self.critical != 0,
            flags: self.flags,
            sim_lead: self.sim_lead,
            origin: self.origin,
            dir: self.dir,
            angles: self.angles,
        }
    }
}

/// Zero-padding `Pod` wire/storage layout for `Option<DynamicPropSnapshot>` (`PodBuf::Mmap` zero-copy!).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PackedPropState {
    pub origin: [f32; 3],
    pub angles: [f32; 3],
    pub pose_params: [f32; 4],
    pub ov_cycle: [f32; 4],
    pub ov_weight: [f32; 4],
    pub seq_start_tick: i32,
    pub playback_rate: f32,
    pub cycle: f32,
    pub scale: f32,
    pub ov_sequence: [u16; 4],
    pub entity_id: u16,
    pub model_index: u16,
    pub body: u16,
    pub health: i16,
    pub max_health: i16,
    pub item_def_index: u16,
    pub sequence: u16,
    pub ov_order: [u8; 4],
    pub skin: i8,
    pub team: u8,
    pub obj_kind: u8,
    pub upgrade_level: u8,
    pub obj_mode: u8,
    pub builder_entity: u8,
    pub pose_loop_mask: u8,
    pub present: u8,
    pub client_side_anim: u8,
    pub _pad: [u8; 1],
}

const _: () = assert!(std::mem::size_of::<PackedPropState>() == 124);
unsafe impl crate::cache::Pod for PackedPropState {}

impl PackedPropState {
    pub const NONE: Self = Self {
        origin: [0.0; 3],
        angles: [0.0; 3],
        pose_params: [0.0; 4],
        ov_cycle: [0.0; 4],
        ov_weight: [0.0; 4],
        seq_start_tick: 0,
        playback_rate: 0.0,
        cycle: 0.0,
        scale: 0.0,
        ov_sequence: [0; 4],
        entity_id: 0,
        model_index: 0,
        body: 0,
        health: 0,
        max_health: 0,
        item_def_index: 0,
        sequence: 0,
        ov_order: [15; 4],
        skin: 0,
        team: 0,
        obj_kind: 0,
        upgrade_level: 0,
        obj_mode: 0,
        builder_entity: 0,
        pose_loop_mask: 0,
        present: 0,
        client_side_anim: 0,
        _pad: [0; 1],
    };

    #[inline]
    pub fn from_opt(opt: Option<DynamicPropSnapshot>) -> Self {
        let Some(s) = opt else {
            return Self::NONE;
        };
        Self {
            origin: s.origin,
            angles: s.angles,
            pose_params: s.pose_params,
            ov_cycle: [
                s.overlays[0].cycle,
                s.overlays[1].cycle,
                s.overlays[2].cycle,
                s.overlays[3].cycle,
            ],
            ov_weight: [
                s.overlays[0].weight,
                s.overlays[1].weight,
                s.overlays[2].weight,
                s.overlays[3].weight,
            ],
            seq_start_tick: s.seq_start_tick,
            playback_rate: s.playback_rate,
            cycle: s.cycle,
            scale: s.scale,
            ov_sequence: [
                s.overlays[0].sequence,
                s.overlays[1].sequence,
                s.overlays[2].sequence,
                s.overlays[3].sequence,
            ],
            entity_id: s.entity_id,
            model_index: s.model_index,
            body: s.body,
            health: s.health,
            max_health: s.max_health,
            item_def_index: s.item_def_index,
            sequence: s.sequence,
            ov_order: [
                s.overlays[0].order,
                s.overlays[1].order,
                s.overlays[2].order,
                s.overlays[3].order,
            ],
            skin: s.skin,
            team: s.team,
            obj_kind: s.obj_kind,
            upgrade_level: s.upgrade_level,
            obj_mode: s.obj_mode,
            builder_entity: s.builder_entity,
            pose_loop_mask: s.pose_loop_mask,
            present: 1,
            client_side_anim: s.client_side_anim as u8,
            _pad: [0; 1],
        }
    }

    #[inline]
    pub fn to_opt(self) -> Option<DynamicPropSnapshot> {
        if self.present == 0 {
            return None;
        }
        Some(DynamicPropSnapshot {
            entity_id: self.entity_id,
            model_index: self.model_index,
            skin: self.skin,
            body: self.body,
            team: self.team,
            obj_kind: self.obj_kind,
            health: self.health,
            max_health: self.max_health,
            upgrade_level: self.upgrade_level,
            obj_mode: self.obj_mode,
            builder_entity: self.builder_entity,
            item_def_index: self.item_def_index,
            sequence: self.sequence,
            seq_start_tick: self.seq_start_tick,
            playback_rate: self.playback_rate,
            cycle: self.cycle,
            client_side_anim: self.client_side_anim != 0,
            pose_loop_mask: self.pose_loop_mask,
            scale: self.scale,
            origin: self.origin,
            angles: self.angles,
            pose_params: self.pose_params,
            overlays: std::array::from_fn(|k| PropAnimOverlay {
                sequence: self.ov_sequence[k],
                order: self.ov_order[k],
                cycle: self.ov_cycle[k],
                weight: self.ov_weight[k],
            }),
        })
    }
}

/// Zero-padding `Pod` wire/storage layout for `PovHudSnapshot` (`PodBuf::Mmap` zero-copy load!).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PackedPovHud {
    pub active_fov_43: f32,
    pub b_constructed: [f32; 4],
    pub b_tele_recharge_time: [f32; 4],
    pub reserve_ammo: i16,
    pub metal: u16,
    pub item_def_index: u16,
    pub max_health: i16,
    pub disguise_health: i16,
    pub killstreak_count: u16,
    pub healer_medigun_def: u16,
    pub b_health: [i16; 4],
    pub b_max_health: [i16; 4],
    pub b_ammo_shells: [u16; 4],
    pub b_kills: [u16; 4],
    pub b_tele_times_used: [u16; 4],
    pub b_disp_metal: [u16; 4],
    pub b_upgrade_level: [u8; 4],
    pub b_ammo_rockets: [u8; 4],
    pub b_flags: [u8; 4],
    pub active_ammo_type: i8,
    pub weapon_hud_flags: u8,
    pub active_pipes: u8,
    pub cloak_pct: u8,
    pub effect_meter_pct: u8,
    pub charge_pct: u8,
    pub medigun_target: u8,
    pub disguise_team: u8,
    pub disguise_class: u8,
    pub disguise_target: u8,
    pub healer_entity: u8,
    pub healer_uber_pct: u8,
    pub bool_flags: u8,
    pub _pad: [u8; 1],
}

const _: () = assert!(std::mem::size_of::<PackedPovHud>() == 124);
unsafe impl crate::cache::Pod for PackedPovHud {}

impl PackedPovHud {
    pub fn from_snap(h: PovHudSnapshot) -> Self {
        let mut bool_flags = 0u8;
        if h.has_pipebomb_launcher {
            bool_flags |= 1 << 0;
        }
        if h.has_demoman_shield {
            bool_flags |= 1 << 1;
        }
        if h.has_active_charge {
            bool_flags |= 1 << 2;
        }
        if h.has_killstreak_weapon {
            bool_flags |= 1 << 3;
        }
        Self {
            active_fov_43: h.active_fov_43,
            b_constructed: std::array::from_fn(|i| h.buildings[i].constructed),
            b_tele_recharge_time: std::array::from_fn(|i| h.buildings[i].tele_recharge_time),
            reserve_ammo: h.reserve_ammo,
            metal: h.metal,
            item_def_index: h.item_def_index,
            max_health: h.max_health,
            disguise_health: h.disguise_health,
            killstreak_count: h.killstreak_count,
            healer_medigun_def: h.healer_medigun_def,
            b_health: std::array::from_fn(|i| h.buildings[i].health),
            b_max_health: std::array::from_fn(|i| h.buildings[i].max_health),
            b_ammo_shells: std::array::from_fn(|i| h.buildings[i].ammo_shells),
            b_kills: std::array::from_fn(|i| h.buildings[i].kills),
            b_tele_times_used: std::array::from_fn(|i| h.buildings[i].tele_times_used),
            b_disp_metal: std::array::from_fn(|i| h.buildings[i].disp_metal),
            b_upgrade_level: std::array::from_fn(|i| h.buildings[i].upgrade_level),
            b_ammo_rockets: std::array::from_fn(|i| h.buildings[i].ammo_rockets),
            b_flags: std::array::from_fn(|i| {
                (h.buildings[i].active as u8)
                    | ((h.buildings[i].has_sapper as u8) << 1)
                    | ((h.buildings[i].is_building as u8) << 2)
            }),
            active_ammo_type: h.active_ammo_type,
            weapon_hud_flags: h.weapon_hud_flags,
            active_pipes: h.active_pipes,
            cloak_pct: h.cloak_pct,
            effect_meter_pct: h.effect_meter_pct,
            charge_pct: h.charge_pct,
            medigun_target: h.medigun_target,
            disguise_team: h.disguise_team,
            disguise_class: h.disguise_class,
            disguise_target: h.disguise_target,
            healer_entity: h.healer_entity,
            healer_uber_pct: h.healer_uber_pct,
            bool_flags,
            _pad: [0; 1],
        }
    }

    #[inline]
    pub fn to_snap(self) -> PovHudSnapshot {
        PovHudSnapshot {
            reserve_ammo: self.reserve_ammo,
            metal: self.metal,
            active_ammo_type: self.active_ammo_type,
            weapon_hud_flags: self.weapon_hud_flags,
            item_def_index: self.item_def_index,
            active_pipes: self.active_pipes,
            cloak_pct: self.cloak_pct,
            effect_meter_pct: self.effect_meter_pct,
            charge_pct: self.charge_pct,
            medigun_target: self.medigun_target,
            max_health: self.max_health,
            disguise_team: self.disguise_team,
            disguise_class: self.disguise_class,
            disguise_target: self.disguise_target,
            disguise_health: self.disguise_health,
            has_pipebomb_launcher: (self.bool_flags & (1 << 0)) != 0,
            has_demoman_shield: (self.bool_flags & (1 << 1)) != 0,
            has_active_charge: (self.bool_flags & (1 << 2)) != 0,
            killstreak_count: self.killstreak_count,
            has_killstreak_weapon: (self.bool_flags & (1 << 3)) != 0,
            healer_entity: self.healer_entity,
            healer_uber_pct: self.healer_uber_pct,
            healer_medigun_def: self.healer_medigun_def,
            active_fov_43: self.active_fov_43,
            buildings: std::array::from_fn(|i| crate::entity::BuildingHudSlot {
                active: (self.b_flags[i] & (1 << 0)) != 0,
                health: self.b_health[i],
                max_health: self.b_max_health[i],
                constructed: self.b_constructed[i],
                upgrade_level: self.b_upgrade_level[i],
                ammo_shells: self.b_ammo_shells[i],
                ammo_rockets: self.b_ammo_rockets[i],
                kills: self.b_kills[i],
                has_sapper: (self.b_flags[i] & (1 << 1)) != 0,
                is_building: (self.b_flags[i] & (1 << 2)) != 0,
                tele_recharge_time: self.b_tele_recharge_time[i],
                tele_times_used: self.b_tele_times_used[i],
                disp_metal: self.b_disp_metal[i],
            }),
        }
    }
}



#[derive(Clone, Copy)]
struct RawSoundInfo {
    entity_index: u16,
    sound_num: u16,
    flags: u16,
    channel: u8,
    is_ambient: bool,
    is_sentence: bool,
    seq: u16,
    volume: f32,
    soundlevel: u16,
    pitch: u8,
    special_dsp: u8,
    delay: f32,
    origin: [f32; 3],
    speaker_entity: i32,
}

impl RawSoundInfo {
    #[inline]
    fn default_valve() -> Self {
        Self {
            entity_index: 0,
            sound_num: 0,
            flags: 0,
            channel: CHAN_STATIC,
            is_ambient: false,
            is_sentence: false,
            seq: 0,
            volume: 1.0,
            soundlevel: 75, // SNDLVL_NORM
            pitch: 100,     // PITCH_NORM
            special_dsp: 0,
            delay: 0.0,
            origin: [0.0; 3],
            speaker_entity: -1,
        }
    }

    #[inline]
    fn clear_stop_fields(&mut self) {
        self.volume = 0.0;
        self.soundlevel = 0;
        self.pitch = 100;
        self.special_dsp = 0;
        self.delay = 0.0;
        self.seq = 0;
        self.origin = [0.0; 3];
        self.speaker_entity = -1;
    }

    /// Exact Valve `SoundInfo_t::ReadDelta` (`tf2_src/public/soundinfo.h:269-370`).
    #[inline]
    fn read_delta(delta: &Self, r: &mut BitReader<'_>, proto: u16) -> Result<Self, DemoError> {
        let mut s = *delta;
        if r.read_bit()? {
            s.entity_index = if r.read_bit()? {
                r.read_u32(5)? as u16
            } else {
                r.read_u32(11)? as u16
            };
        }
        if r.read_bit()? {
            let bits = if proto > 22 { 14 } else { 13 };
            s.sound_num = r.read_u32(bits)? as u16;
        }
        if r.read_bit()? {
            let bits = if proto > 18 { 11 } else { 9 };
            s.flags = r.read_u32(bits)? as u16;
        }
        if r.read_bit()? {
            s.channel = r.read_u32(3)? as u8;
        }
        s.is_ambient = r.read_bit()?;
        s.is_sentence = r.read_bit()?;

        if s.flags != SND_STOP {
            if r.read_bit()? {
                // seq unchanged
            } else if r.read_bit()? {
                s.seq = s.seq.wrapping_add(1);
            } else {
                s.seq = r.read_u32(10)? as u16;
            }
            if r.read_bit()? {
                s.volume = r.read_u32(7)? as f32 / 127.0;
            }
            if r.read_bit()? {
                s.soundlevel = r.read_u32(9)? as u16;
            }
            if r.read_bit()? {
                s.pitch = r.read_u32(8)? as u8;
            }
            if proto > 21 && r.read_bit()? {
                s.special_dsp = r.read_u32(8)? as u8;
            }
            if r.read_bit()? {
                let mut d = r.read_i32(13)? as f32 / 1000.0;
                if d < 0.0 {
                    d *= 10.0;
                }
                d -= 0.100; // SOUND_DELAY_OFFSET
                s.delay = d;
            }
            for axis in 0..3 {
                if r.read_bit()? {
                    s.origin[axis] = 8.0 * r.read_i32(12)? as f32; // COORD_INTEGER_BITS - 2 = 12
                }
            }
            if r.read_bit()? {
                s.speaker_entity = r.read_i32(12)?; // MAX_EDICT_BITS + 1 = 12
            }
        } else {
            s.clear_stop_fields();
        }
        Ok(s)
    }
}

/// Decode a `svc_Sounds` payload into `DemoSoundEvent`s, matching Valve's `CClientState::ProcessSounds`.
/// Returns the number of decoded sounds (0 if protocol/bit-length verification failed cleanly).
pub fn decode_svc_sounds(
    tick: i32,
    reliable: bool,
    num_sounds: u8,
    proto: u16,
    data: BitReader<'_>,
    out: &mut Vec<DemoSoundEvent>,
) -> usize {
    let try_proto = |p: u16, mut r: BitReader<'_>, tmp: &mut Vec<RawSoundInfo>| -> bool {
        tmp.clear();
        let mut delta = RawSoundInfo::default_valve();
        for _ in 0..num_sounds {
            let Ok(s) = RawSoundInfo::read_delta(&delta, &mut r, p) else {
                return false;
            };
            delta = s;
            tmp.push(s);
        }
        r.bits_left() == 0
    };

    let mut tmp = Vec::with_capacity(num_sounds as usize);
    let ok = if try_proto(proto, data, &mut tmp) {
        true
    } else if proto == 18 {
        try_proto(19, data, &mut tmp)
    } else if proto == 19 {
        try_proto(18, data, &mut tmp)
    } else {
        false
    };
    if !ok {
        return 0;
    }

    let _ = reliable; // sequence numbers are monotonic per reliable packet; unused in timeline seek
    let mut added = 0usize;
    for s in tmp {
        let mut meta = 0u8;
        if s.is_ambient {
            meta |= DEMO_SOUND_AMBIENT;
        }
        if s.is_sentence {
            meta |= DEMO_SOUND_SENTENCE;
        }
        out.push(DemoSoundEvent {
            tick,
            delay_secs: s.delay,
            entity_index: s.entity_index,
            sound_index: s.sound_num,
            flags: s.flags,
            soundlevel: s.soundlevel,
            channel: s.channel,
            pitch: if s.pitch == 0 { 100 } else { s.pitch },
            volume: (s.volume.clamp(0.0, 1.0) * 255.0).round() as u8,
            meta,
            origin: s.origin,
        });
        added += 1;
    }
    added
}

/// Recorded `CTETFBlood` blood impact event for projected world blood splatters (`decals/blood1..4`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct BloodEvent {
    pub tick: i32,
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    pub entity_id: u16,
    pub _pad: [u8; 2],
}

const _: () = assert!(std::mem::size_of::<BloodEvent>() == 32);
unsafe impl crate::cache::Pod for BloodEvent {}

/// Recorded `CTFRagdoll` death event (articulated ragdoll corpse or explosive gib burst).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct RagdollEvent {
    pub tick: i32,
    pub origin: [f32; 3],
    pub force: [f32; 3],
    pub vel: [f32; 3],
    pub yaw: f32,
    pub head_scale: f32,
    pub hand_scale: f32,
    pub force_bone: i16,
    pub player_id: u8,
    pub class_id: u8,
    pub team: u8,
    pub damage_custom: u8,
    /// Bit 0 = burning, bit 1 = gold (Australium/Saxxy), bit 2 = ice (Spy-cicle),
    /// bit 3 = on_ground, bit 4 = gib (`m_bGib`), bit 5 = become_ash (`m_bBecomeAsh`).
    pub flags: u8,
    pub _pad: u8,
}

const _: () = assert!(std::mem::size_of::<RagdollEvent>() == 60);
unsafe impl crate::cache::Pod for RagdollEvent {}

impl RagdollEvent {
    #[inline]
    pub fn is_gib(self) -> bool {
        (self.flags & 16) != 0
    }

    #[inline]
    pub fn is_become_ash(self) -> bool {
        (self.flags & 32) != 0
    }

    /// Exact Valve `C_TFRagdoll::ClientThink` plasma dissolve (`TF_DMG_CUSTOM_PLASMA*`, `tf_shareddefs.h:1223`).
    #[inline]
    pub fn is_plasma_dissolve(self) -> bool {
        matches!(self.damage_custom, 46 | 47 | 48)
    }

    /// Exact Valve `C_TFRagdoll::IsDecapitation` (`c_tf_player.cpp:1300-1308`).
    #[inline]
    pub fn is_decapitation(self) -> bool {
        matches!(self.damage_custom, 20 | 24 | 41 | 51 | 60)
    }
}

/// Type of in-world TF2 floating combat text (`CDamageAccountPanel`, `tf_hud_account.cpp`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum CombatTextKind {
    Damage = 0,
    BuildingDamage = 1,
    Healing = 2,
    BuildingHealing = 3,
}

impl CombatTextKind {
    #[inline]
    pub fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::BuildingDamage,
            2 => Self::Healing,
            3 => Self::BuildingHealing,
            _ => Self::Damage,
        }
    }
}

pub const DMG_NUM_FLAG_LARGE: u8 = 1 << 0;
pub const DMG_NUM_FLAG_CRIT: u8 = 1 << 1;
pub const DMG_NUM_FLAG_MINICRIT: u8 = 1 << 2;
pub const DMG_NUM_FLAG_VICTIM_STEALTHED: u8 = 1 << 3;

/// Recorded in-world floating damage/healing number event matching Valve `CDamageAccountPanel`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct DamageNumberEvent {
    pub tick: i32,
    /// Victim `GetAbsOrigin()` at hit time (anchor X/Y/Z before `+ 82 * scale + height_offset`).
    pub victim_origin: [f32; 3],
    /// Victim `WorldSpaceCenter()` for `MASK_SOLID_BRUSHONLY` line-of-sight check.
    pub victim_center: [f32; 3],
    pub victim_scale: f32,
    pub victim_entity: u16,
    pub damage: i16,
    pub attacker_entity: u8,
    pub flags: u8,
    pub kind_u8: u8,
    pub _pad: u8,
}

const _: () = assert!(std::mem::size_of::<DamageNumberEvent>() == 40);
unsafe impl crate::cache::Pod for DamageNumberEvent {}

impl DamageNumberEvent {
    #[inline]
    pub fn flags_from_bools(
        is_large: bool,
        is_crit: bool,
        is_minicrit: bool,
        victim_stealthed: bool,
    ) -> u8 {
        (if is_large { DMG_NUM_FLAG_LARGE } else { 0 })
            | (if is_crit { DMG_NUM_FLAG_CRIT } else { 0 })
            | (if is_minicrit { DMG_NUM_FLAG_MINICRIT } else { 0 })
            | (if victim_stealthed {
                DMG_NUM_FLAG_VICTIM_STEALTHED
            } else {
                0
            })
    }

    #[inline]
    pub fn is_large(self) -> bool {
        (self.flags & DMG_NUM_FLAG_LARGE) != 0
    }

    #[inline]
    pub fn is_crit(self) -> bool {
        (self.flags & DMG_NUM_FLAG_CRIT) != 0
    }

    #[inline]
    pub fn is_minicrit(self) -> bool {
        (self.flags & DMG_NUM_FLAG_MINICRIT) != 0
    }

    #[inline]
    pub fn victim_stealthed(self) -> bool {
        (self.flags & DMG_NUM_FLAG_VICTIM_STEALTHED) != 0
    }

    #[inline]
    pub fn kind(self) -> CombatTextKind {
        CombatTextKind::from_u8(self.kind_u8)
    }
}

/// Recorded Pyro airblast (`pyro_blast`) burst event.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct AirblastEvent {
    pub tick: i32,
    pub origin: [f32; 3],
    pub angles: [f32; 3],
    pub entity_id: u8,
    pub _pad: [u8; 3],
}

const _: () = assert!(std::mem::size_of::<AirblastEvent>() == 32);
unsafe impl crate::cache::Pod for AirblastEvent {}

/// Exact server-synced weapon muzzle flash event (POV & third-person), captured from
/// `CTFWeaponBase::m_nMuzzleFlashParity`, `CTFViewModel::m_nMuzzleFlashParity`,
/// `CTEFireBullets`, and `CTFMinigun::m_iWeaponState == 2`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct MuzzleFlashEvent {
    pub tick: i32,
    pub entity_id: u8,
    pub style_u8: u8,
    pub _pad: [u8; 2],
}

const _: () = assert!(std::mem::size_of::<MuzzleFlashEvent>() == 8);
unsafe impl crate::cache::Pod for MuzzleFlashEvent {}

impl MuzzleFlashEvent {
    #[inline]
    pub fn style(self) -> MuzzleFlashStyle {
        MuzzleFlashStyle::from_u8(self.style_u8)
    }
}

pub const BULLET_FLAG_CRIT: u8 = 1 << 0;
pub const BULLET_FLAG_FROM_TE: u8 = 1 << 1;

/// Synced TF2 hitscan bullet shot event (`CTEFireBullets` + POV hitscan synthesis)
/// for authentic `particles/bullet_tracers.pcf` projectile streaks and impact sparks.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct BulletShotEvent {
    pub tick: i32,
    pub origin: [f32; 3],
    pub pitch: f32,
    pub yaw: f32,
    pub spread: f32,
    pub shot_seq: u32,
    pub entity_id: u8,
    pub team: u8,
    pub style_u8: u8,
    pub seed: u8,
    pub flags: u8,
    pub _pad: [u8; 3],
}

const _: () = assert!(std::mem::size_of::<BulletShotEvent>() == 40);
unsafe impl crate::cache::Pod for BulletShotEvent {}

impl BulletShotEvent {
    #[inline]
    pub fn style(self) -> BulletTracerStyle {
        BulletTracerStyle::from_u8(self.style_u8)
    }

    #[inline]
    pub fn is_crit(self) -> bool {
        (self.flags & BULLET_FLAG_CRIT) != 0
    }

    #[inline]
    pub fn from_te(self) -> bool {
        (self.flags & BULLET_FLAG_FROM_TE) != 0
    }
}

/// Explicit server-dispatched Sniper railgun beam (`dxhr_sniper_rail_red/blue` Machina/Shooting Star/Heatmaker
/// or `tfc_sniper_distortion_trail` Classic) from `CTETFParticleEffect`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SniperRailEvent {
    pub tick: i32,
    pub start_pos: [f32; 3],
    pub end_pos: [f32; 3],
    pub team: u8,
    pub is_classic_u8: u8,
    pub _pad: [u8; 2],
}

const _: () = assert!(std::mem::size_of::<SniperRailEvent>() == 32);
unsafe impl crate::cache::Pod for SniperRailEvent {}

impl SniperRailEvent {
    #[inline]
    pub fn is_classic(self) -> bool {
        self.is_classic_u8 != 0
    }
}

/// Kill event indexed along the timeline for killfeed / marker rendering.
#[derive(Debug, Clone)]
pub struct KillMarker {
    pub tick: i32,
    pub attacker: String,
    pub assister: String,
    pub victim: String,
    pub weapon: String,
    pub attacker_entity: u8,
    pub assister_entity: u8,
    pub victim_entity: u8,
    pub attacker_team: u8,
    pub assister_team: u8,
    pub victim_team: u8,
    pub custom_kill: i32,
    pub damage_bits: i32,
    pub death_flags: i32,
    pub crit_type: i32,
    pub kill_streak_wep: u16,
    pub kill_streak_total: u16,
    pub kill_streak_victim: u16,
    pub penetrate_count: u8,
    pub silent_kill: bool,
}

/// Unified chronological HUD feed event (`HudDeathNotice` & `HudKillStreakNotice`):
/// captures kills, building destructions, CP captures/defenses, flag events,
/// domination/revenge rows, and killstreak milestone/ended banners!
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum HudFeedKind {
    Kill = 0,
    ObjectDestroyed = 1,
    PointCaptured = 2,
    CaptureBlocked = 3,
    FlagEvent = 4,
    Domination = 5,
    Revenge = 6,
    StreakBanner = 7,
    StreakEndedBanner = 8,
}

#[derive(Debug, Clone)]
pub struct HudFeedEvent {
    pub tick: i32,
    pub kind: HudFeedKind,
    pub killer_name: String,
    pub assister_name: String,
    pub victim_name: String,
    pub weapon_or_info: String,
    pub killer_entity: u8,
    pub assister_entity: u8,
    pub victim_entity: u8,
    pub killer_team: u8,
    pub assister_team: u8,
    pub victim_team: u8,
    pub local_involved: bool,
    pub custom_kill: i32,
    pub damage_bits: i32,
    pub death_flags: i32,
    pub crit_type: i32,
    pub streak_count: u16,
    pub penetrate_count: u8,
    pub silent_kill: bool,
    pub extra_int: i32, // objecttype / flag event_type / capper count
}

/// Directional incoming damage indicator (`svc_UserMessage` `Damage`, msg_type 18) for `HudDamageIndicator`.
/// Stores the snapshotted unit direction vector `normalize(vecOrigin - MainViewOrigin())` at the
/// damage tick, matching Valve's `CHudDamageIndicator::MsgFunc_Damage` (`tf_hud_damageindicator.cpp:304`)!
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct DamageIndicatorEvent {
    pub tick: i32,
    pub dir: [f32; 3],
    pub damage: i16,
    pub _pad: [u8; 2],
}

const _: () = assert!(std::mem::size_of::<DamageIndicatorEvent>() == 20);
unsafe impl crate::cache::Pod for DamageIndicatorEvent {}

/// Canonical TF2 third-person player animation event (`PlayerAnimEvent_t` + synthesized landing).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum PlayerAnimEventKind {
    AttackPrimary = 0,
    AttackSecondary = 1,
    AttackPre = 2,
    AttackPost = 3,
    AttackPrimarySuper = 4,
    Reload = 5,
    ReloadLoop = 6,
    ReloadEnd = 7,
    Jump = 8,
    DoubleJump = 9,
    JumpLand = 10,
    Flinch = 11,
}

impl PlayerAnimEventKind {
    #[inline]
    pub fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::AttackSecondary,
            2 => Self::AttackPre,
            3 => Self::AttackPost,
            4 => Self::AttackPrimarySuper,
            5 => Self::Reload,
            6 => Self::ReloadLoop,
            7 => Self::ReloadEnd,
            8 => Self::Jump,
            9 => Self::DoubleJump,
            10 => Self::JumpLand,
            11 => Self::Flinch,
            _ => Self::AttackPrimary,
        }
    }
}

/// Compact 8-byte timeline-indexed player animation event (sorted by `tick`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PlayerAnimEvent {
    pub tick: i32,
    pub data: u16,
    pub entity_id: u8,
    pub kind_u8: u8,
}

const _: () = assert!(std::mem::size_of::<PlayerAnimEvent>() == 8);
unsafe impl crate::cache::Pod for PlayerAnimEvent {}

impl PlayerAnimEvent {
    #[inline]
    pub fn kind(self) -> PlayerAnimEventKind {
        PlayerAnimEventKind::from_u8(self.kind_u8)
    }
}

/// Compact 8-byte POD control-point touch transition (`controlpoint_starttouch` / `endtouch`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PovCpTouch {
    pub tick: i32,
    pub cp: i8,
    pub _pad: [u8; 3],
}

const _: () = assert!(std::mem::size_of::<PovCpTouch>() == 8);
unsafe impl crate::cache::Pod for PovCpTouch {}

/// Compact 20-byte POD record of the earliest wire observation of a networked dynamic prop edict.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ObservedPropSeed {
    pub origin: [f32; 3],
    pub first_tick: i32,
    pub model_index: u16,
    pub _pad: [u8; 2],
}

const _: () = assert!(std::mem::size_of::<ObservedPropSeed>() == 20);
unsafe impl crate::cache::Pod for ObservedPropSeed {}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct TimelineTick {
    pub tick: i32,
    pub pov_origin: [f32; 3],
    pub pov_angles: [f32; 3],
    /// `DT_Local::m_vecPunchAngle` at this tick (applied to alive POV & `OBS_MODE_IN_EYE`).
    pub pov_punch: [f32; 3],
    /// Smooth spectator eye height (`OBS_MODE_IN_EYE` `GetViewOffset().z` or `OBS_MODE_CHASE` `VEC_VIEW`).
    pub pov_obs_vz: f32,
    pub proj_start: u32,
    pub wearable_start: u32,
    pub beam_start: u32,
    pub pov_hud_idx: u32,
    pub vm: PovViewModelSnapshot,
    pub proj_len: u16,
    pub wearable_len: u16,
    pub beam_len: u16,
    pub pov_obs_mode: u8,
    pub pov_obs_target: u8,
}

const _: () = assert!(std::mem::size_of::<TimelineTick>() == 92);
unsafe impl crate::cache::Pod for TimelineTick {}

/// Per-entity contiguous player trajectory track (stored directly per entity during parsing,
/// enabling zero-gather/zero-scatter in-place parallel smoothing and O(log N) sampling).
pub struct PlayerTrack {
    pub entity_id: u8,
    pub min_tick: i32,
    pub max_tick: i32,
    pub ticks: crate::cache::PodBuf<i32>,
    pub samples: crate::cache::PodBuf<PlayerSnapshot>,
    /// Per-sample lead of the smoothed `m_flSimulationTime` coordinate over `NetMessage::Tick`
    /// (`(demo_tick + cur_shift) - server_tick`, clamped to `-16..=24` ticks). Used when
    /// `--cl-interp > 0` to reproduce Valve's exact `C_BaseEntity::Interpolate` lookup by
    /// `m_flSimulationTime`!
    pub sim_lead: crate::cache::PodBuf<i8>,
    /// Precomputed contiguous burning intervals `[start_tick, valid_end_tick]` for O(1) `burn_level_at`.
    pub burn_runs: crate::cache::PodBuf<[i32; 2]>,
}

/// Sparse per-entity dynamic prop track storing only state change-points `(tick, PackedPropState)`.
pub struct DynamicPropTrack {
    pub entity_id: u16,
    pub min_tick: i32,
    pub max_tick: i32,
    pub ticks: crate::cache::PodBuf<i32>,
    pub states: crate::cache::PodBuf<PackedPropState>,
}

/// Interpolated scene state sampled at an arbitrary continuous demo tick `f64`.
#[derive(Debug, Clone, Default)]
pub struct SampledFrame {
    pub tick_f: f64,
    pub tick: i32,
    /// Remote-entity render clock (`tick_f - cl_interp / tick_interval`), matching Source's
    /// `C_BaseEntity::Interpolate` split clock (`== tick_f` when `cl_interp == 0`).
    pub entity_tick_f: f64,
    pub pov_origin: [f32; 3],
    pub pov_angles: [f32; 3],
    pub pov_obs_mode: u8,
    pub pov_obs_target: u8,
    pub pov_hud: PovHudSnapshot,
    pub pov_viewmodel: PovViewModelSnapshot,
    pub pov_bob: PovViewModelBob,
    pub players: Vec<PlayerSnapshot>,
    /// Per-player effective continuous tick parallel to `players` (equals `tick_f` for local POV
    /// or when `cl_interp == 0`, and `tick_f - (TIME_TO_TICKS(cl_interp) + 1 + sim_lead)` for
    /// remote players when `cl_interp > 0`).
    pub player_ticks_f: Vec<f64>,
    pub projectiles: Vec<ProjectileSnapshot>,
    pub dynamic_props: Vec<DynamicPropSnapshot>,
    pub wearables: Vec<WearableSnapshot>,
    pub medibeams: Vec<MediBeamSnapshot>,
    /// Globally networked `CTFObjectiveResource` control point owners at this tick (if present).
    pub objective: Option<ObjectiveResourceState>,
    /// Globally networked match HUD state (`CTFPlayerResource`, round/KOTH timers, payload cart).
    pub match_hud: Option<MatchHudState>,
    // Internal sequential playback cursors (always validated; fall back to binary search on seeks).
    cursor_tick_idx: usize,
    cursor_entity_tick_idx: usize,
    cursor_player_idx: Vec<usize>,
    cursor_player_lead_idx: Vec<usize>,
    cursor_prop_idx: Vec<usize>,
}

/// Incremental batch of newly-discovered model references streamed out of `DemoTimeline`
/// DURING `tl.frame_loop`, so `ClassModelPack` can decode & pack weapons, hats, projectiles,
/// props, and viewmodel arms IN PARALLEL with demo parsing instead of waiting until EOF!
#[derive(Debug, Clone, Default)]
pub struct ModelStreamBatch {
    /// Populated on the first batch (and again only if `model_precache` grows later in the demo).
    pub model_precache: Option<Vec<String>>,
    /// Populated whenever Valve's `DynamicModels` string table adds or updates streamed cosmetic paths.
    pub dynamic_models: Option<Vec<String>>,
    pub weapons: Vec<u16>,
    pub wearables: Vec<u16>,
    pub projs: Vec<(u16, i32)>,
    pub props: Vec<(u16, i32)>,
    /// BSP-seeded dynamic prop models (`(model_path_lower, skin)`) streamed from `LUMP_ENTITIES`.
    pub seed_props: Vec<(String, i32)>,
    pub vm_seqs: Vec<(u16, u16)>,
    /// Newly discovered weapon cosmetic combinations: `(cosmetic_id, weapon_model_index, team, spec)`.
    pub weapon_cosmetics: Vec<(u16, u16, u8, WeaponCosmeticSpec)>,
    pub pov_classes: [bool; 10],
}

impl ModelStreamBatch {
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.model_precache.is_none()
            && self.dynamic_models.is_none()
            && self.weapons.is_empty()
            && self.wearables.is_empty()
            && self.projs.is_empty()
            && self.props.is_empty()
            && self.seed_props.is_empty()
            && self.vm_seqs.is_empty()
            && self.weapon_cosmetics.is_empty()
            && !self.pov_classes.iter().any(|&b| b)
    }
}

/// Pre-collected set of model indices & POV viewmodel sequences observed during `DemoTimeline::load`,
/// eliminating multi-million-entry post-load scans in `ClassModelPack::load_for_demo`.
#[derive(Debug, Clone, Default)]
pub struct UsedDemoModels {
    pub weapons: Vec<u16>,
    pub wearables: Vec<u16>,
    pub projs: Vec<(u16, i32)>,
    pub props: Vec<(u16, i32)>,
    pub vm_seqs_by_arm_mi: Vec<(u16, Vec<u16>)>,
    pub weapon_cosmetics: Vec<(u16, u16, u8, WeaponCosmeticSpec)>,
    pub pov_classes: [bool; 10],
}

pub struct DemoTimeline {
    pub header: DemoHeader,
    pub tick_interval: f32,
    pub is_stv: bool,
    pub pov_entity_id: Option<u16>,
    /// Sorted, deduplicated `userid`s belonging to `pov_entity_id` (for instant shared-cache POV filtering).
    pub pov_userids: Vec<u16>,
    pub player_names: Vec<String>,   // indexed by entity_id (0..128)
    pub model_precache: Vec<String>, // indexed by m_nModelIndex (1..4096)
    pub dynamic_models: Vec<String>, // indexed by unified mi - DYNAMIC_MODEL_INDEX_BASE (4096..8192)
    /// Precached `"Materials"` string table (`GetMaterialNameFromIndex`, e.g. custom CP icons & overlays!).
    pub materials: Vec<String>,
    /// Precached `"soundprecache"` string table indexed by `DemoSoundEvent::sound_index`.
    pub sound_precache: Vec<String>,
    /// All server-emitted `svc_Sounds` events ordered chronologically by tick.
    pub sounds: crate::cache::PodBuf<DemoSoundEvent>,
    pub ticks: crate::cache::PodBuf<TimelineTick>,
    /// Deduplicated POV HUD telemetry states indexed by `TimelineTick::pov_hud_idx`.
    pub pov_hud_states: crate::cache::PodBuf<PackedPovHud>,
    pub pov_bob_keys: crate::cache::PodBuf<PovBobKey>,
    pub player_tracks: Vec<PlayerTrack>,
    /// Direct O(1) lookup from `entity_id (0..128)` -> index in `player_tracks` (`u16::MAX` = absent).
    pub player_track_by_eid: [u16; 128],
    pub projectiles_flat: crate::cache::PodBuf<PackedProjectile>,
    pub prop_tracks: Vec<DynamicPropTrack>,
    /// Earliest `(model_index, first_tick, world_origin)` observed on the wire for each networked
    /// `DynamicProp` edict (including ones first seen hidden / `EF_NODRAW`) to suppress BSP seeds.
    pub observed_prop_seeds: crate::cache::PodBuf<ObservedPropSeed>,
    /// Sparse change-points of `CTFObjectiveResource` (`FL_EDICT_ALWAYS` global control point owners).
    pub objective_ticks: Vec<i32>,
    pub objective_states: Vec<ObjectiveResourceState>,
    /// Sparse change-points of `MatchHudState` (`CTFPlayerResource`, round/KOTH timers, payload cart).
    pub match_hud_ticks: Vec<i32>,
    pub match_hud_states: Vec<MatchHudState>,
    pub wearables_flat: crate::cache::PodBuf<WearableSnapshot>,
    pub medibeams_flat: crate::cache::PodBuf<MediBeamSnapshot>,
    pub explosions: crate::cache::PodBuf<ExplosionEvent>,
    pub blood_events: crate::cache::PodBuf<BloodEvent>,
    pub ragdolls: crate::cache::PodBuf<RagdollEvent>,
    pub damage_numbers: crate::cache::PodBuf<DamageNumberEvent>,
    pub airblasts: crate::cache::PodBuf<AirblastEvent>,
    pub muzzle_flashes: crate::cache::PodBuf<MuzzleFlashEvent>,
    pub tracers: crate::cache::PodBuf<BulletShotEvent>,
    pub sniper_rails: crate::cache::PodBuf<SniperRailEvent>,
    pub kills: Vec<KillMarker>,
    pub feed_events: Vec<HudFeedEvent>,
    pub damage_indicators: crate::cache::PodBuf<DamageIndicatorEvent>,
    /// Deduplicated weapon cosmetic/festivizer/australium/War Paint specs (`[0]` = stock/none).
    pub weapon_cosmetics: crate::cache::PodBuf<WeaponCosmeticSpec>,
    /// `(tick, cp_index)` transitions from `controlpoint_starttouch`/`controlpoint_endtouch` (`-1` = none).
    pub pov_cp_touch: crate::cache::PodBuf<PovCpTouch>,
    pub anim_events: crate::cache::PodBuf<PlayerAnimEvent>,
    /// Full unfiltered highlights persisted to the shared `tl_*.dftl` cache.
    pub all_highlights: Vec<Highlight>,
    pub highlights: Vec<Highlight>,
    pub clips: Vec<ClipWindow>,
    pub used_models: UsedDemoModels,
}

const PT_BATCH: usize = 16;

/// L1D-friendly per-player track builder: batches 16 ticks (1 full 64B cache line for `ticks`
/// and `sim_ticks`) to eliminate 48-way L1D cache-set aliasing across 24+ page-aligned `i32`
/// vectors, while writing `PlayerSnapshot` directly once with zero double-copy!
struct PlayerTrackBuilder {
    buf_len: usize,
    buf_ticks: [i32; PT_BATCH],
    buf_sims: [i32; PT_BATCH],
    ticks: Vec<i32>,
    samples: Vec<PlayerSnapshot>,
    sim_ticks: Vec<i32>,
}

impl PlayerTrackBuilder {
    fn new() -> Self {
        Self {
            buf_len: 0,
            buf_ticks: [0; PT_BATCH],
            buf_sims: [0; PT_BATCH],
            ticks: Vec::new(),
            samples: Vec::new(),
            sim_ticks: Vec::new(),
        }
    }

    #[inline(always)]
    fn push(&mut self, tick: i32, sim_tick: i32, snap: PlayerSnapshot, est_ticks: usize) {
        if self.samples.capacity() == 0 {
            self.init_vecs(est_ticks);
        }
        self.samples.push(snap);
        let n = self.buf_len;
        self.buf_ticks[n] = tick;
        self.buf_sims[n] = sim_tick;
        let next = n + 1;
        self.buf_len = next;
        if next == PT_BATCH {
            self.flush_ticks();
        }
    }

    #[cold]
    #[inline(never)]
    fn init_vecs(&mut self, est_ticks: usize) {
        self.ticks.reserve(est_ticks);
        self.samples.reserve(est_ticks);
        self.sim_ticks.reserve(est_ticks);
        let cap_bytes = self.samples.capacity() * std::mem::size_of::<PlayerSnapshot>();
        if cap_bytes >= 2 * 1024 * 1024 {
            crate::mmap::hint_hugepage(self.samples.as_mut_ptr() as *mut u8, cap_bytes);
        }
    }

    #[cold]
    #[inline(never)]
    fn flush_ticks(&mut self) {
        let n = self.buf_len;
        if n == 0 {
            return;
        }
        self.ticks.extend_from_slice(&self.buf_ticks[..n]);
        self.sim_ticks.extend_from_slice(&self.buf_sims[..n]);
        self.buf_len = 0;
    }

    #[cold]
    #[inline(never)]
    fn pop_if_tick(&mut self, tick: i32) {
        if self.buf_len > 0 {
            if self.buf_ticks[self.buf_len - 1] == tick {
                self.buf_len -= 1;
                self.samples.pop();
            }
        } else if self.ticks.last() == Some(&tick) {
            self.ticks.pop();
            self.samples.pop();
            self.sim_ticks.pop();
        }
    }
}

#[inline(always)]
fn bit8192_test_and_set(bits: &mut [u64; 128], idx: u16) -> bool {
    let i = idx as usize;
    if i >= 8192 {
        return false;
    }
    let w = &mut bits[i >> 6];
    let m = 1u64 << (i & 63);
    if (*w & m) != 0 {
        false
    } else {
        *w |= m;
        true
    }
}

impl DemoTimeline {
    /// Load and index a `.dem` file into a random-access in-memory timeline in a single pass.
    pub fn load(path: &Path, pov_only_highlights: bool) -> Result<Self, DemoError> {
        Self::load_inner(path, pov_only_highlights, None, |_| {}, None::<fn(Vec<String>, Vec<String>, UsedDemoModels)>, || {})
    }

    /// Same as `DemoTimeline::load`, but invokes `on_models_ready(model_precache, dynamic_models, used_models)`
    /// immediately after the frame loop finishes — BEFORE highlight finalization and trajectory
    /// smoothing — so callers can kick off `ClassModelPack::load_for_used_models` in parallel!
    pub fn load_with_models_hook<F>(
        path: &Path,
        pov_only_highlights: bool,
        on_models_ready: F,
    ) -> Result<Self, DemoError>
    where
        F: FnOnce(Vec<String>, Vec<String>, UsedDemoModels),
    {
        Self::load_inner(path, pov_only_highlights, None, |_| {}, Some(on_models_ready), || {})
    }

    /// Same as `DemoTimeline::load`, but streams newly discovered model references incrementally
    /// via `on_batch` DURING the frame loop (and invokes `on_stream_done` immediately when the
    /// frame loop ends, before smoothing) so `ClassModelPack` overlaps ~95% of its work with parsing!
    pub fn load_with_model_stream<B, D>(
        path: &Path,
        pov_only_highlights: bool,
        on_batch: B,
        on_stream_done: D,
    ) -> Result<Self, DemoError>
    where
        B: FnMut(ModelStreamBatch),
        D: FnOnce(),
    {
        Self::load_inner(path, pov_only_highlights, None, on_batch, None::<fn(Vec<String>, Vec<String>, UsedDemoModels)>, on_stream_done)
    }

    /// Same as `load_with_model_stream`, accepting a pre-reserved critical core slot 1 lease.
    pub fn load_with_model_stream_and_lease<B, D>(
        path: &Path,
        pov_only_highlights: bool,
        tl_lease: Option<crate::sched::CriticalSlotLease>,
        on_batch: B,
        on_stream_done: D,
    ) -> Result<Self, DemoError>
    where
        B: FnMut(ModelStreamBatch),
        D: FnOnce(),
    {
        Self::load_inner(path, pov_only_highlights, tl_lease, on_batch, None::<fn(Vec<String>, Vec<String>, UsedDemoModels)>, on_stream_done)
    }

    /// Load (or zero-copy hit binary cache `tl_<fp>.dftl`) and return `Arc<DemoTimeline>`,
    /// persisting cold loads to disk on a background thread with zero memory cloning.
    /// `on_batch` returns `false` if the downstream model consumer has already finished (e.g.
    /// hit `dmod_*.dfmod`), allowing cache hits to skip cloning `model_precache` completely!
    pub fn load_with_model_stream_arc<B, D>(
        path: &Path,
        pov_only_highlights: bool,
        tl_lease: Option<crate::sched::CriticalSlotLease>,
        on_batch: B,
        on_stream_done: D,
    ) -> Result<Arc<Self>, DemoError>
    where
        B: FnMut(ModelStreamBatch) -> bool,
        D: FnOnce(),
    {
        Self::load_with_model_stream_arc_inner(
            path,
            pov_only_highlights,
            tl_lease,
            true,
            on_batch,
            on_stream_done,
        )
    }

    fn load_with_model_stream_arc_inner<B, D>(
        path: &Path,
        pov_only_highlights: bool,
        tl_lease: Option<crate::sched::CriticalSlotLease>,
        emit_models: bool,
        mut on_batch: B,
        on_stream_done: D,
    ) -> Result<Arc<Self>, DemoError>
    where
        B: FnMut(ModelStreamBatch) -> bool,
        D: FnOnce(),
    {
        let cache_key = Self::cache_key(path);
        if let Some((ref cpath, fp)) = cache_key {
            let t_hit = std::time::Instant::now();
            if let Some(tl) = Self::load_cached(cpath, fp, pov_only_highlights) {
                crate::prof::mark("tl.cache_hit", t_hit);
                // Probe downstream receiver with a zero-allocation empty batch before cloning
                // `model_precache` (1,000+ Strings) — skips all cloning when `dmod_*.dfmod` hit!
                if emit_models && on_batch(ModelStreamBatch::default()) {
                    let mut vm_seqs = Vec::new();
                    for (arm_mi, seqs) in &tl.used_models.vm_seqs_by_arm_mi {
                        for &sq in seqs {
                            vm_seqs.push((*arm_mi, sq));
                        }
                    }
                    let batch = ModelStreamBatch {
                        model_precache: Some(tl.model_precache.clone()),
                        dynamic_models: if tl.dynamic_models.is_empty() {
                            None
                        } else {
                            Some(tl.dynamic_models.clone())
                        },
                        weapons: tl.used_models.weapons.clone(),
                        wearables: tl.used_models.wearables.clone(),
                        projs: tl.used_models.projs.clone(),
                        props: tl.used_models.props.clone(),
                        seed_props: Vec::new(),
                        vm_seqs,
                        weapon_cosmetics: tl.used_models.weapon_cosmetics.clone(),
                        pov_classes: tl.used_models.pov_classes,
                    };
                    if !batch.is_empty() {
                        let _ = on_batch(batch);
                    }
                }
                on_stream_done();
                return Ok(Arc::new(tl));
            }
        }

        let tl = Arc::new(Self::load_inner(
            path,
            pov_only_highlights,
            tl_lease,
            |b| {
                let _ = on_batch(b);
            },
            None::<fn(Vec<String>, Vec<String>, UsedDemoModels)>,
            on_stream_done,
        )?);
        if let Some((cpath, fp)) = cache_key {
            let save_arc = Arc::clone(&tl);
            let save_key = cpath.clone();
            crate::cache::enqueue_bg_save(save_key, move || {
                save_arc.save_cached(&cpath, fp);
            });
        }
        Ok(tl)
    }

    /// Cache-aware `Arc<DemoTimeline>` loader without model streaming callbacks.
    pub fn load_arc(path: &Path, pov_only_highlights: bool) -> Result<Arc<Self>, DemoError> {
        Self::load_with_model_stream_arc_inner(
            path,
            pov_only_highlights,
            None,
            false,
            |_| false,
            || {},
        )
    }

    fn load_inner<B, F, D>(
        path: &Path,
        pov_only_highlights: bool,
        tl_lease: Option<crate::sched::CriticalSlotLease>,
        mut on_batch: B,
        on_models_ready: Option<F>,
        on_stream_done: D,
    ) -> Result<Self, DemoError>
    where
        B: FnMut(ModelStreamBatch),
        F: FnOnce(Vec<String>, Vec<String>, UsedDemoModels),
        D: FnOnce(),
    {
        let _tl_pin = match tl_lease {
            Some(lease) => lease.pin(),
            None => crate::sched::pin_critical_slot(1),
        };
        let t_read = std::time::Instant::now();
        let buf = PaddedBuf::from_file(path)?;
        crate::prof::mark("tl.read_file", t_read);
        let t_loop = std::time::Instant::now();
        let header = parse_header(&buf)?;

        let mut cfg = AnalyzerConfig::default();
        cfg.mode = ScanMode::FullSpatial;
        // Always collect all highlights so a single `tl_*.dftl` cache serves both POV and All modes!
        cfg.pov_only = false;
        let mut tracker = HighlightTracker::new(cfg);

        let mut iter = FrameIter::new(&buf);
        let mut schema = GameEventSchema::default();
        let mut st = StringTableStore::default();
        let mut dt = DataTables::default();
        let mut world = EntityWorld::new();

        let mut tick_interval = 0.015f32;
        let mut net_protocol: u16 = 24;
        let mut is_stv = false;
        let mut pov_entity_id: Option<u16> = None;

        let raw_ticks = if header.playback_ticks > 0 {
            header.playback_ticks as usize
        } else {
            buf.len() / 512
        };
        let est_ticks = (raw_ticks + (raw_ticks >> 5) + 512).clamp(1024, 220_000);
        let mut ticks: Vec<TimelineTick> = Vec::with_capacity(est_ticks);
        let mut pov_hud_states: Vec<PovHudSnapshot> = Vec::with_capacity((est_ticks / 8).max(256));
        pov_hud_states.push(PovHudSnapshot::default());
        let remote_est_ticks = (est_ticks / 3).max(1024);
        // Temporary per-tick local spectator `m_vecViewOffset[2]` used after PCHIP track smoothing
        // to bind `OBS_MODE_IN_EYE` / `OBS_MODE_CHASE` camera height cleanly to the observed player.
        let mut obs_pov_vz: Vec<f32> = Vec::with_capacity(est_ticks);
        // Temporary `(demo_tick, server_tick)` pairs for exact `m_flSimulationTime` lead tracking.
        let mut demo_srv_ticks: Vec<(i32, i32)> = Vec::with_capacity(est_ticks);
        let mut last_alive_feet: Option<[f32; 3]> = None;
        let mut p_builders: Vec<PlayerTrackBuilder> =
            (0..128).map(|_| PlayerTrackBuilder::new()).collect();
        let mut projectiles_flat: Vec<ProjectileSnapshot> = Vec::with_capacity(est_ticks * 2);
        let mut proj_meta: Vec<u8> = Vec::with_capacity(est_ticks * 2);
        let mut prop_tracks: Vec<(u16, Vec<i32>, Vec<PackedPropState>)> = Vec::with_capacity(128);
        let mut prop_track_idx: Vec<u16> = vec![u16::MAX; 2048];
        let mut prop_ever_observed: Vec<bool> = vec![false; 2048];
        let mut observed_prop_seeds: Vec<ObservedPropSeed> = Vec::with_capacity(128);
        let mut objective_ticks: Vec<i32> = Vec::with_capacity(16);
        let mut objective_states: Vec<ObjectiveResourceState> = Vec::with_capacity(16);
        let mut match_hud_ticks: Vec<i32> = Vec::with_capacity(128);
        let mut match_hud_states: Vec<MatchHudState> = Vec::with_capacity(128);
        let mut wearables_flat: Vec<WearableSnapshot> = Vec::with_capacity((est_ticks / 4).max(4096).min(256_000));
        let mut medibeams_flat: Vec<MediBeamSnapshot> = Vec::with_capacity(est_ticks);
        let mut explosions: Vec<ExplosionEvent> = Vec::with_capacity(256);
        let mut sounds: Vec<DemoSoundEvent> = Vec::with_capacity((est_ticks / 2).max(256));
        let mut blood_events: Vec<BloodEvent> = Vec::with_capacity(512);
        let mut ragdolls: Vec<RagdollEvent> = Vec::with_capacity(128);
        let mut damage_numbers: Vec<DamageNumberEvent> = Vec::with_capacity(1024);
        let mut airblasts: Vec<AirblastEvent> = Vec::with_capacity(64);
        let mut muzzle_flashes: Vec<MuzzleFlashEvent> = Vec::with_capacity(1024);
        let mut tracers: Vec<BulletShotEvent> = Vec::with_capacity(1024);
        let mut sniper_rails: Vec<SniperRailEvent> = Vec::with_capacity(64);
        let mut pov_crit_hurt_ticks: Vec<i32> = Vec::with_capacity(64);
        let mut last_minigun_mf_tick = [i32::MIN / 2; 128];
        let mut last_pov_minigun_shot_tick = i32::MIN / 2;
        let mut prev_weapon_state = [0u8; 128];
        let mut prev_proj_range: (usize, usize) = (0, 0);
        let mut vanished_scratch: Vec<(u16, u16, [f32; 3], u8, bool, u16, u8)> =
            Vec::with_capacity(16);
        let mut last_vm_arm_seq: (u16, u16) = (0, u16::MAX);
        let mut kills: Vec<KillMarker> = Vec::with_capacity(256);
        let mut feed_events: Vec<HudFeedEvent> = Vec::with_capacity(512);
        let mut damage_indicators: Vec<DamageIndicatorEvent> = Vec::with_capacity(128);
        let mut damage_ind_is_fallback: Vec<bool> = Vec::with_capacity(128);
        let mut pov_cp_touch: Vec<PovCpTouch> = Vec::with_capacity(64);
        let mut anim_events: Vec<PlayerAnimEvent> = Vec::with_capacity(2048);
        let mut te_scratch: Vec<DecodedTempEvent> = Vec::with_capacity(16);
        let mut ev_vals: Vec<EventValue> = Vec::with_capacity(24);
        // Per-entity dedup tick for AttackPrimary/Secondary so CTEPlayerAnimEvent + CTEFireBullets
        // firing on the exact same tick for the same shot never emit duplicate events.
        let mut last_atk1_tick = [i32::MIN / 2; 128];
        let mut last_atk2_tick = [i32::MIN / 2; 128];
        // POV-demo synthesis state (`TE_PlayerAnimEvent` & `TE_FireBullets` exclude the local POV client!)
        let mut pov_last_in_attack_tick = i32::MIN / 2;
        let mut pov_last_in_attack2_tick = i32::MIN / 2;
        let mut pov_in_attack2_edges: Vec<i32> = Vec::with_capacity(256);
        let mut pov_prev_weapon_ehandle = 0u32;
        let mut pov_weapon_switch_tick = i32::MIN / 2;
        let mut pov_prev_clip = -1i16;
        let mut pov_last_vm_seq_start = i32::MIN / 2;
        let mut seen_pov_proj_spawn = vec![i32::MIN; 2048];

        // O(1) L1-resident deduplication of used model indices during snapshotting
        let mut used_models = UsedDemoModels::default();
        let mut pending_batch = ModelStreamBatch::default();
        let mut pending_has_new = false;
        let mut sent_precache_len = 0usize;
        let mut sent_dynamic_rev = 0u32;
        let mut known_team = [0u8; 128];
        let mut weapon_seen = [0u64; 128];
        let mut wearable_seen = [0u64; 128];
        let mut proj_seen_s0 = [0u64; 128];
        let mut proj_seen_s1 = [0u64; 128];
        let mut prop_seen_s0 = [0u64; 128];
        let mut prop_seen_s1 = [0u64; 128];
        let mut prop_other_skins: Vec<(u16, i32)> = Vec::new();
        let mut uber_by_owner = [0u8; 128];
        let mut last_wearable_slice: (u32, u16) = (0, 0);
        let mut has_wearable_slice = false;
        let mut weapon_cosmetics: Vec<WeaponCosmeticSpec> = vec![WeaponCosmeticSpec::default()];
        let mut weapon_cosmetic_intern: FxHashMap<WeaponCosmeticSpec, u16> = FxHashMap::default();
        let mut weapon_cosmetic_used_seen: FxHashMap<(u16, u16, u8), ()> = FxHashMap::default();
        // L1D-resident per-weapon-edict cache `(cosmetic_gen, cid, last_wmi, seen_team_mask)`
        // eliminating ~3M HashMap lookups per demo when active weapon cosmetics are unchanged.
        let mut weapon_cos_cache: Vec<(u32, u16, u16, u8)> = vec![(0, 0, 0, 0); 2048];

        while let Some(frame) = iter.next_frame()? {
            match frame {
                DemoFrame::DataTables { mut payload, .. } => {
                    dt = DataTables::parse_with_scene(&mut payload, true)?;
                }
                DemoFrame::StringTables { mut payload, .. } => {
                    st.parse_demo_stringtables(&mut payload)?;
                }
                DemoFrame::UserCmd {
                    tick, mut payload, ..
                } => {
                    if let Ok(buttons) = read_usercmd_buttons(&mut payload) {
                        const IN_ATTACK: u32 = 1 << 0;
                        const IN_ATTACK2: u32 = 1 << 11;
                        if (buttons & IN_ATTACK) != 0 {
                            pov_last_in_attack_tick = tick;
                        }
                        if (buttons & IN_ATTACK2) != 0 {
                            if tick > pov_last_in_attack2_tick + 1 {
                                pov_in_attack2_edges.push(tick);
                            }
                            pov_last_in_attack2_tick = tick;
                        }
                    }
                }
                DemoFrame::Packet {
                    is_signon,
                    tick,
                    cmd_info,
                    mut payload,
                    ..
                } => {
                    if let Some(pov_eid) = pov_entity_id {
                        let ang = cmd_info.active_view_angles();
                        tracker.record_pov_aim(pov_eid, tick, ang[0], ang[1]);
                    }
                    let mut saw_entities = false;
                    while let Some(msg) = read_net_message_fast(&mut payload)? {
                        match msg {
                            NetMessage::Tick { tick: srv_tick, .. } => {
                                world.set_server_tick(srv_tick);
                            }
                            NetMessage::SetConVar(vars) => {
                                for (k, v) in vars {
                                    if k == "mp_timelimit" {
                                        if let Ok(mins) = v.trim().parse::<f32>() {
                                            let m = mins.round().clamp(0.0, 32000.0) as i16;
                                            if world.match_hud.mp_timelimit_mins != m {
                                                world.match_hud.mp_timelimit_mins = m;
                                                world.match_hud.valid = true;
                                                world.match_hud_dirty = true;
                                            }
                                        }
                                    } else if k == "mp_winlimit" {
                                        if let Ok(wl) = v.trim().parse::<f32>() {
                                            let w = wl.round().clamp(0.0, 16.0) as u8;
                                            if world.match_hud.mp_winlimit != w {
                                                world.match_hud.mp_winlimit = w;
                                                world.match_hud.valid = true;
                                                world.match_hud_dirty = true;
                                            }
                                        }
                                    } else if k == "tf_attack_defend_map" {
                                        let ad = v.trim().parse::<f32>().is_ok_and(|x| x != 0.0);
                                        if world.match_hud.is_attack_defend_map != ad {
                                            world.match_hud.is_attack_defend_map = ad;
                                            world.match_hud.valid = true;
                                            world.match_hud_dirty = true;
                                        }
                                    }
                                }
                            }
                            NetMessage::ServerInfo(info) => {
                                if info.protocol > 0 {
                                    net_protocol = info.protocol;
                                }
                                if info.tick_interval > 0.0 {
                                    tick_interval = info.tick_interval;
                                }
                                is_stv = info.is_hltv || info.is_replay;
                                if !is_stv {
                                    pov_entity_id = Some(info.player_slot as u16 + 1);
                                }
                            }
                            NetMessage::Sounds {
                                reliable,
                                num_sounds,
                                data,
                            } => {
                                if !is_signon && tick >= 0 && num_sounds > 0 {
                                    decode_svc_sounds(
                                        tick,
                                        reliable,
                                        num_sounds,
                                        net_protocol,
                                        data,
                                        &mut sounds,
                                    );
                                }
                            }
                            NetMessage::GameEventList {
                                num_events,
                                mut data,
                            } => {
                                schema.parse_event_list(num_events, &mut data)?;
                            }
                            NetMessage::CreateStringTable {
                                name,
                                max_entries,
                                num_entries,
                                user_data_fixed_size,
                                user_data_size,
                                user_data_size_bits,
                                is_compressed,
                                data,
                            } => {
                                st.handle_create(
                                    name,
                                    max_entries,
                                    num_entries,
                                    user_data_fixed_size,
                                    user_data_size,
                                    user_data_size_bits,
                                    is_compressed,
                                    data,
                                )?;
                            }
                            NetMessage::UpdateStringTable {
                                table_id,
                                changed_entries,
                                data,
                            } => {
                                st.handle_update(table_id, changed_entries, data)?;
                            }
                            NetMessage::PacketEntities {
                                is_delta,
                                delta_from,
                                baseline,
                                updated_entries,
                                update_baseline,
                                mut data,
                                ..
                            } => {
                                if !dt.classes.is_empty() {
                                    world.apply_packet_entities(
                                        tick,
                                        is_delta,
                                        delta_from,
                                        baseline,
                                        update_baseline,
                                        updated_entries,
                                        &dt,
                                        &st,
                                        &mut data,
                                    )?;
                                    tracker.record_updated_players_aim(tick, pov_entity_id, &world);
                                    saw_entities = true;
                                }
                            }
                            NetMessage::TempEntities {
                                num_entries,
                                mut data,
                            } => {
                                if !is_signon && tick >= 0 && !dt.classes.is_empty() {
                                    te_scratch.clear();
                                    if decode_temp_entities(num_entries, &dt, &mut data, &mut te_scratch)
                                        .is_ok()
                                    {
                                        for &te in &te_scratch {
                                            match te {
                                                DecodedTempEvent::PlayerAnimEvent {
                                                    entity_id,
                                                    event,
                                                    data: ev_data,
                                                    delay_cs,
                                                } => {
                                                    let delay_t = if delay_cs != 0 && tick_interval > 0.0 {
                                                        ((delay_cs as f32 * 0.01) / tick_interval).round() as i32
                                                    } else {
                                                        0
                                                    };
                                                    let ev_tick = (tick + delay_t).max(0);
                                                    let kind = classify_player_anim_event(event, ev_data);
                                                    if let Some(k) = kind {
                                                        let eid = entity_id as usize;
                                                        if k == PlayerAnimEventKind::AttackPrimary {
                                                            if ev_tick - last_atk1_tick[eid] <= 1 {
                                                                continue;
                                                            }
                                                            last_atk1_tick[eid] = ev_tick;
                                                        } else if k == PlayerAnimEventKind::AttackSecondary {
                                                            if ev_tick - last_atk2_tick[eid] <= 1 {
                                                                continue;
                                                            }
                                                            last_atk2_tick[eid] = ev_tick;
                                                        }
                                                        anim_events.push(PlayerAnimEvent {
                                                            tick: ev_tick,
                                                            data: ev_data,
                                                            entity_id,
                                                            kind_u8: k as u8,
                                                        });
                                                    }
                                                }
                                                DecodedTempEvent::FireBullets {
                                                    entity_id,
                                                    weapon_id,
                                                    mode,
                                                    origin,
                                                    pitch,
                                                    yaw,
                                                    seed,
                                                    spread,
                                                    is_crit,
                                                    delay_cs,
                                                } => {
                                                    let delay_t = if delay_cs != 0 && tick_interval > 0.0 {
                                                        ((delay_cs as f32 * 0.01) / tick_interval).round() as i32
                                                    } else {
                                                        0
                                                    };
                                                    let ev_tick = (tick + delay_t).max(0);
                                                    let mf_style = MuzzleFlashStyle::from_tf_weapon_id(weapon_id);
                                                    if mf_style != MuzzleFlashStyle::None
                                                        && entity_id >= 1
                                                        && entity_id < 128
                                                    {
                                                        muzzle_flashes.push(MuzzleFlashEvent {
                                                            tick: ev_tick,
                                                            entity_id,
                                                            style_u8: mf_style as u8,
                                                            _pad: [0; 2],
                                                        });
                                                    }
                                                    let tr_style = BulletTracerStyle::from_tf_weapon_id(weapon_id);
                                                    if tr_style != BulletTracerStyle::None
                                                        && entity_id >= 1
                                                        && entity_id < 128
                                                    {
                                                        let eid = entity_id as usize;
                                                        let team = world
                                                            .players
                                                            .get(eid)
                                                            .map(|p| p.team as u8)
                                                            .filter(|&t| t == 2 || t == 3)
                                                            .unwrap_or(known_team[eid]);
                                                        tracers.push(BulletShotEvent {
                                                            tick: ev_tick,
                                                            origin,
                                                            pitch,
                                                            yaw,
                                                            spread,
                                                            shot_seq: 0,
                                                            entity_id,
                                                            team,
                                                            style_u8: tr_style as u8,
                                                            seed,
                                                            flags: (if is_crit { BULLET_FLAG_CRIT } else { 0 }) | BULLET_FLAG_FROM_TE,
                                                            _pad: [0; 3],
                                                        });
                                                    }
                                                    // Exact Valve `tf_fx_shared.cpp:196`: skip Minigun (18),
                                                    // which drives its firing gesture via CTEPlayerAnimEvent.
                                                    if weapon_id == 18 {
                                                        continue;
                                                    }
                                                    let eid = entity_id as usize;
                                                    let k = if mode == 0 {
                                                        if ev_tick - last_atk1_tick[eid] <= 1 {
                                                            continue;
                                                        }
                                                        last_atk1_tick[eid] = ev_tick;
                                                        PlayerAnimEventKind::AttackPrimary
                                                    } else {
                                                        if ev_tick - last_atk2_tick[eid] <= 1 {
                                                            continue;
                                                        }
                                                        last_atk2_tick[eid] = ev_tick;
                                                        PlayerAnimEventKind::AttackSecondary
                                                    };
                                                    anim_events.push(PlayerAnimEvent {
                                                        tick: ev_tick,
                                                        data: weapon_id,
                                                        entity_id,
                                                        kind_u8: k as u8,
                                                    });
                                                }
                                                DecodedTempEvent::TfExplosion {
                                                    origin,
                                                    normal,
                                                    weapon_id,
                                                    ent_index,
                                                    custom_particle_idx,
                                                    def_id,
                                                    sound_type,
                                                    delay_cs,
                                                } => {
                                                    let delay_t = if delay_cs != 0 && tick_interval > 0.0 {
                                                        ((delay_cs as f32 * 0.01) / tick_interval).round() as i32
                                                    } else {
                                                        0
                                                    };
                                                    let ev_tick = (tick + delay_t).max(0);
                                                    let in_air = normal[0].abs() < 0.05
                                                        && normal[1].abs() < 0.05
                                                        && normal[2].abs() < 0.05;
                                                    let is_player = ent_index >= 1 && ent_index <= 127;
                                                    let custom_name = if custom_particle_idx >= 0 {
                                                        st.particle_effect_names
                                                            .get(custom_particle_idx as usize)
                                                            .map(|s| s.as_str())
                                                    } else {
                                                        None
                                                    };
                                                    let kind = if let Some(cn) = custom_name {
                                                        if contains_ascii_ci(cn, b"flare") {
                                                            ExplosionKind::Flare
                                                        } else if contains_ascii_ci(cn, b"jumper") {
                                                            ExplosionKind::Jumper
                                                        } else if contains_ascii_ci(cn, b"building") {
                                                            ExplosionKind::Building
                                                        } else if contains_ascii_ci(cn, b"sapper") {
                                                            ExplosionKind::Sapper
                                                        } else if contains_ascii_ci(cn, b"midair") {
                                                            ExplosionKind::MidAir
                                                        } else if contains_ascii_ci(cn, b"wall") {
                                                            ExplosionKind::Wall
                                                        } else if in_air || is_player {
                                                            ExplosionKind::MidAir
                                                        } else {
                                                            ExplosionKind::Wall
                                                        }
                                                    } else if weapon_id == 56 {
                                                        // TF_WEAPON_FLAREGUN
                                                        ExplosionKind::Flare
                                                    } else if in_air || is_player {
                                                        ExplosionKind::MidAir
                                                    } else {
                                                        ExplosionKind::Wall
                                                    };
                                                    // Inherit team/crit from any projectile near detonation point
                                                    let mut team = 0u8;
                                                    let mut is_crit = false;
                                                    let mut best_d2 = 96.0f32 * 96.0;
                                                    for pr in &projectiles_flat[prev_proj_range.0..prev_proj_range.1] {
                                                        let d2 = dist3_sq(pr.origin, origin);
                                                        if d2 < best_d2 {
                                                            best_d2 = d2;
                                                            team = pr.team;
                                                            is_crit = pr.critical;
                                                        }
                                                    }
                                                    let r_scale = if kind == ExplosionKind::Flare { 0.55 } else { 1.0 };
                                                    explosions.push(ExplosionEvent {
                                                        tick: ev_tick,
                                                        pos: origin,
                                                        normal: if in_air { [0.0, 0.0, 1.0] } else { normal },
                                                        radius_scale: r_scale,
                                                        weapon_id,
                                                        item_def_index: def_id,
                                                        team,
                                                        is_crit_u8: is_crit as u8,
                                                        kind_u8: kind as u8,
                                                        sound_type,
                                                    });
                                                }
                                                DecodedTempEvent::TfParticleEffect {
                                                    origin,
                                                    start: _,
                                                    cp1,
                                                    angles,
                                                    particle_idx,
                                                    ent_index: _,
                                                    attach_type: _,
                                                    delay_cs,
                                                } => {
                                                    let Some(pname) = st.particle_effect_names.get(particle_idx as usize) else {
                                                        continue;
                                                    };
                                                    let delay_t = if delay_cs != 0 && tick_interval > 0.0 {
                                                        ((delay_cs as f32 * 0.01) / tick_interval).round() as i32
                                                    } else {
                                                        0
                                                    };
                                                    let ev_tick = (tick + delay_t).max(0);
                                                    if pname.eq_ignore_ascii_case("dxhr_sniper_rail_red")
                                                        || pname.eq_ignore_ascii_case("dxhr_sniper_rail_blue")
                                                        || pname.eq_ignore_ascii_case("tfc_sniper_distortion_trail")
                                                    {
                                                        if let Some(end_pos) = cp1 {
                                                            if dist3_sq(origin, end_pos) > 16.0 * 16.0 {
                                                                let team = if ends_with_ascii_ci(pname, b"_blue") {
                                                                    3
                                                                } else if ends_with_ascii_ci(pname, b"_red") {
                                                                    2
                                                                } else {
                                                                    0
                                                                };
                                                                sniper_rails.push(SniperRailEvent {
                                                                    tick: ev_tick,
                                                                    start_pos: origin,
                                                                    end_pos,
                                                                    team,
                                                                    is_classic_u8: pname.eq_ignore_ascii_case("tfc_sniper_distortion_trail") as u8,
                                                                    _pad: [0; 2],
                                                                });
                                                            }
                                                        }
                                                        continue;
                                                    }
                                                    let kind_opt = if pname.eq_ignore_ascii_case("explosioncore_buildings") {
                                                        Some((ExplosionKind::Building, 1.15))
                                                    } else if pname.eq_ignore_ascii_case("explosioncore_sapperdestroyed") {
                                                        Some((ExplosionKind::Sapper, 0.75))
                                                    } else if pname.eq_ignore_ascii_case("explosioncore_midair_flare") {
                                                        Some((ExplosionKind::Flare, 0.55))
                                                    } else if pname.eq_ignore_ascii_case("explosioncore_wall") {
                                                        Some((ExplosionKind::Wall, 1.0))
                                                    } else if pname.eq_ignore_ascii_case("explosioncore_midair") {
                                                        Some((ExplosionKind::MidAir, 1.0))
                                                    } else {
                                                        None
                                                    };
                                                    if let Some((kind, r_scale)) = kind_opt {
                                                        let dup = explosions.iter().rev().take(8).any(|e| {
                                                            (e.tick - ev_tick).abs() <= 2
                                                                && dist3_sq(e.pos, origin) < 48.0 * 48.0
                                                        });
                                                        if !dup {
                                                            let p = angles[0].to_radians();
                                                            let y = angles[1].to_radians();
                                                            let cp = p.cos();
                                                            let norm = [cp * y.cos(), cp * y.sin(), -p.sin()];
                                                            explosions.push(ExplosionEvent {
                                                                tick: ev_tick,
                                                                pos: origin,
                                                                normal: norm,
                                                                radius_scale: r_scale,
                                                                weapon_id: 0,
                                                                item_def_index: -1,
                                                                team: 0,
                                                                is_crit_u8: 0,
                                                                kind_u8: kind as u8,
                                                                sound_type: 0,
                                                            });
                                                        }
                                                    }
                                                }
                                                DecodedTempEvent::TfBlood {
                                                    origin,
                                                    normal,
                                                    ent_index,
                                                    delay_cs,
                                                } => {
                                                    let delay_t = if delay_cs != 0 && tick_interval > 0.0 {
                                                        ((delay_cs as f32 * 0.01) / tick_interval).round() as i32
                                                    } else {
                                                        0
                                                    };
                                                    let ev_tick = (tick + delay_t).max(0);
                                                    blood_events.push(BloodEvent {
                                                        tick: ev_tick,
                                                        pos: origin,
                                                        normal,
                                                        entity_id: ent_index,
                                                        _pad: [0; 2],
                                                    });
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            NetMessage::GameEvent { mut data } => {
                                if let Some(desc) = schema.decode_event_into(
                                    &mut data,
                                    EVENT_MASK_TIMELINE,
                                    &mut ev_vals,
                                )? {
                                    let vals = ev_vals.as_slice();
                                    match desc.kind {
                                        KnownEventKind::PlayerHurt => {
                                            let ev = parse_player_hurt(tick, desc, &vals);
                                            tracker.on_player_hurt(
                                                ev.attacker,
                                                ev.userid,
                                                ev.damage,
                                                &st,
                                            );
                                            if ev.attacker != 0 && ev.attacker != ev.userid && ev.damage > 0 {
                                                if let (Some(ai), Some(vi)) = (
                                                    st.players_by_userid.get(&ev.attacker),
                                                    st.players_by_userid.get(&ev.userid),
                                                ) {
                                                    let aeid = ai.entity_id as usize;
                                                    let veid = vi.entity_id as usize;
                                                    if let Some(vp) = world.players.get(veid) {
                                                        if vp.in_pvs && vp.origin != [0.0; 3] {
                                                            let v_scale = if vp.model_scale > 0.05 { vp.model_scale } else { 1.0 };
                                                            // Exact Valve `tf_hud_account.cpp:688-696` + `g_BonusEffects`:
                                                            // Crit(0), MiniCrit(1), DoubleDonk(2), DragonsFury(5), Stomp(6) -> large font
                                                            let is_large = match ev.bonus_effect {
                                                                0 | 1 | 2 | 5 | 6 => true,
                                                                3 => false, // WaterBalloonSploosh
                                                                _ => ev.crit || ev.minicrit,
                                                            };
                                                            damage_numbers.push(DamageNumberEvent {
                                                                tick,
                                                                victim_origin: vp.origin,
                                                                victim_center: [
                                                                    vp.origin[0],
                                                                    vp.origin[1],
                                                                    vp.origin[2] + 41.0 * v_scale,
                                                                ],
                                                                victim_scale: v_scale,
                                                                victim_entity: veid as u16,
                                                                damage: ev.damage,
                                                                attacker_entity: aeid as u8,
                                                                flags: DamageNumberEvent::flags_from_bools(
                                                                    is_large,
                                                                    ev.crit || ev.bonus_effect == 0,
                                                                    ev.minicrit || ev.bonus_effect == 1,
                                                                    (vp.effective_cond() & (1 << 4)) != 0,
                                                                ),
                                                                kind_u8: CombatTextKind::Damage as u8,
                                                                _pad: 0,
                                                            });
                                                        }
                                                        if ev.crit && Some(aeid as u16) == pov_entity_id {
                                                            pov_crit_hurt_ticks.push(tick);
                                                        }
                                                    }
                                                }
                                                // Fallback directional damage indicator if POV took hurt without UserMessage
                                                if let (Some(ai), Some(vi)) = (
                                                    st.players_by_userid.get(&ev.attacker),
                                                    st.players_by_userid.get(&ev.userid),
                                                ) {
                                                    if pov_entity_id == Some(vi.entity_id) && ai.entity_id != vi.entity_id {
                                                        if let Some(ap) = world.players.get(ai.entity_id as usize) {
                                                            if ap.origin != [0.0; 3] {
                                                                let dup = damage_indicators.last().map_or(false, |d| (tick - d.tick).abs() <= 2);
                                                                if !dup {
                                                                    let mut eye = cmd_info.active_origin();
                                                                    if let Some(vp) = world.players.get(vi.entity_id as usize) {
                                                                        if eye == [0.0; 3] {
                                                                            eye = vp.origin;
                                                                        }
                                                                        eye[2] += vp.view_offset_z;
                                                                    }
                                                                    let d = [
                                                                        ap.origin[0] - eye[0],
                                                                        ap.origin[1] - eye[1],
                                                                        (ap.origin[2] + 44.0) - eye[2],
                                                                    ];
                                                                    let len = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
                                                                    if len > 1e-3 {
                                                                        damage_indicators.push(DamageIndicatorEvent {
                                                                            tick,
                                                                            dir: [d[0] / len, d[1] / len, d[2] / len],
                                                                            damage: ev.damage,
                                                                            _pad: [0; 2],
                                                                        });
                                                                        damage_ind_is_fallback.push(true);
                                                                    }
                                                                }
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                        KnownEventKind::NpcHurt => {
                                            let ev = parse_npc_hurt(tick, desc, &vals);
                                            if ev.attacker_player != 0 && ev.damage > 0 {
                                                if let Some(ai) = st.players_by_userid.get(&ev.attacker_player) {
                                                    let aeid = ai.entity_id as u8;
                                                    let veid = ev.entindex as usize;
                                                    if let Some((orig, _)) = world.resolve_dynamic_prop_world(veid) {
                                                        if orig != [0.0; 3] {
                                                            let scale = world
                                                                .dynamic_props
                                                                .get(veid)
                                                                .map(|d| if d.scale > 0.05 { d.scale } else { 1.0 })
                                                                .unwrap_or(1.0);
                                                            damage_numbers.push(DamageNumberEvent {
                                                                tick,
                                                                victim_origin: orig,
                                                                victim_center: [orig[0], orig[1], orig[2] + 24.0 * scale],
                                                                victim_scale: scale,
                                                                victim_entity: ev.entindex,
                                                                damage: ev.damage,
                                                                attacker_entity: aeid,
                                                                flags: DamageNumberEvent::flags_from_bools(
                                                                    ev.crit,
                                                                    ev.crit,
                                                                    false,
                                                                    false,
                                                                ),
                                                                kind_u8: CombatTextKind::BuildingDamage as u8,
                                                                _pad: 0,
                                                            });
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                        KnownEventKind::PlayerHealed => {
                                            let ev = parse_player_healed(tick, desc, &vals);
                                            if ev.healer != 0 && ev.patient != 0 && ev.amount > 0 {
                                                if let (Some(hi), Some(pi)) = (
                                                    st.players_by_userid.get(&ev.healer),
                                                    st.players_by_userid.get(&ev.patient),
                                                ) {
                                                    let heid = hi.entity_id as u8;
                                                    let peid = pi.entity_id as usize;
                                                    if let Some(pp) = world.players.get(peid) {
                                                        if pp.in_pvs && pp.origin != [0.0; 3] {
                                                            let p_scale = if pp.model_scale > 0.05 { pp.model_scale } else { 1.0 };
                                                            damage_numbers.push(DamageNumberEvent {
                                                                tick,
                                                                victim_origin: pp.origin,
                                                                victim_center: [
                                                                    pp.origin[0],
                                                                    pp.origin[1],
                                                                    pp.origin[2] + 41.0 * p_scale,
                                                                ],
                                                                victim_scale: p_scale,
                                                                victim_entity: peid as u16,
                                                                damage: ev.amount,
                                                                attacker_entity: heid,
                                                                flags: 0,
                                                                kind_u8: CombatTextKind::Healing as u8,
                                                                _pad: 0,
                                                            });
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                        KnownEventKind::BuildingHealed => {
                                            let ev = parse_building_healed(tick, desc, &vals);
                                            if ev.healer != 0 && ev.building != 0 && ev.amount > 0 {
                                                if let Some(hi) = st.players_by_userid.get(&ev.healer) {
                                                    let heid = hi.entity_id as u8;
                                                    let beid = ev.building as usize;
                                                    if let Some((orig, _)) = world.resolve_dynamic_prop_world(beid) {
                                                        if orig != [0.0; 3] {
                                                            damage_numbers.push(DamageNumberEvent {
                                                                tick,
                                                                victim_origin: orig,
                                                                victim_center: [orig[0], orig[1], orig[2] + 24.0],
                                                                victim_scale: 1.0,
                                                                victim_entity: ev.building,
                                                                damage: ev.amount,
                                                                attacker_entity: heid,
                                                                flags: 0,
                                                                kind_u8: CombatTextKind::BuildingHealing as u8,
                                                                _pad: 0,
                                                            });
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                        KnownEventKind::PlayerDeath => {
                                            let ev = parse_player_death(tick, desc, &vals);
                                            tracker.on_player_death(
                                                &ev,
                                                tick_interval,
                                                pov_entity_id,
                                                &st,
                                                &world,
                                            );
                                            let is_feign = (ev.death_flags & 32) != 0;
                                            let atk_info = st.players_by_userid.get(&ev.attacker);
                                            let ast_info = if ev.assister != 0 {
                                                st.players_by_userid.get(&ev.assister)
                                            } else {
                                                None
                                            };
                                            let vic_info = st.players_by_userid.get(&ev.userid);
                                            let atk_eid = atk_info
                                                .map(|p| p.entity_id as u8)
                                                .unwrap_or(0);
                                            let ast_eid = ast_info
                                                .map(|p| p.entity_id as u8)
                                                .unwrap_or(0);
                                            let vic_eid = vic_info
                                                .map(|p| p.entity_id as u8)
                                                .unwrap_or(0);
                                            let atk_team = world
                                                .players
                                                .get(atk_eid as usize)
                                                .map(|p| p.team as u8)
                                                .unwrap_or(0);
                                            let ast_team = world
                                                .players
                                                .get(ast_eid as usize)
                                                .map(|p| p.team as u8)
                                                .unwrap_or(0);
                                            let vic_team = world
                                                .players
                                                .get(vic_eid as usize)
                                                .map(|p| p.team as u8)
                                                .unwrap_or(0);
                                            let atk_name = atk_info
                                                .map(|p| p.name.clone())
                                                .unwrap_or_default();
                                            let ast_name = ast_info
                                                .map(|p| p.name.clone())
                                                .unwrap_or_default();
                                            let vic_name = vic_info
                                                .map(|p| p.name.clone())
                                                .unwrap_or_default();
                                            let local_inv = pov_entity_id.map_or(false, |pe| {
                                                let p8 = pe as u8;
                                                p8 == atk_eid || p8 == ast_eid || p8 == vic_eid
                                            });
                                            // Dead Ringer feigns (`death_flags & 32`) are excluded from
                                            // real `kills` / highlight scoring, but MUST still be emitted
                                            // to `feed_events` (shown to the enemy team per
                                            // `hud_basedeathnotice.cpp:425-443`)!
                                            if !is_feign {
                                                kills.push(KillMarker {
                                                    tick,
                                                    attacker: atk_name.clone(),
                                                    assister: ast_name.clone(),
                                                    victim: vic_name.clone(),
                                                    weapon: ev.weapon.clone(),
                                                    attacker_entity: atk_eid,
                                                    assister_entity: ast_eid,
                                                    victim_entity: vic_eid,
                                                    attacker_team: atk_team,
                                                    assister_team: ast_team,
                                                    victim_team: vic_team,
                                                    custom_kill: ev.custom_kill,
                                                    damage_bits: ev.damage_bits,
                                                    death_flags: ev.death_flags,
                                                    crit_type: ev.crit_type,
                                                    kill_streak_wep: ev.kill_streak_wep,
                                                    kill_streak_total: ev.kill_streak_total,
                                                    kill_streak_victim: ev.kill_streak_victim,
                                                    penetrate_count: ev.penetrate_count,
                                                    silent_kill: ev.silent_kill,
                                                });
                                            }
                                            feed_events.push(HudFeedEvent {
                                                tick,
                                                kind: HudFeedKind::Kill,
                                                killer_name: atk_name.clone(),
                                                assister_name: ast_name.clone(),
                                                victim_name: vic_name.clone(),
                                                weapon_or_info: ev.weapon.clone(),
                                                killer_entity: atk_eid,
                                                assister_entity: ast_eid,
                                                victim_entity: vic_eid,
                                                killer_team: atk_team,
                                                assister_team: ast_team,
                                                victim_team: vic_team,
                                                local_involved: local_inv,
                                                custom_kill: ev.custom_kill,
                                                damage_bits: ev.damage_bits,
                                                death_flags: ev.death_flags,
                                                crit_type: ev.crit_type,
                                                streak_count: ev.kill_streak_wep,
                                                penetrate_count: ev.penetrate_count,
                                                silent_kill: ev.silent_kill,
                                                extra_int: 0,
                                            });
                                            // Additional Domination / Revenge rows (`tf_hud_deathnotice.cpp:832-851`)
                                            for (flag_bit, who_eid, who_name, who_team, kind) in [
                                                (1, atk_eid, &atk_name, atk_team, HudFeedKind::Domination),
                                                (2, ast_eid, &ast_name, ast_team, HudFeedKind::Domination),
                                                (4, atk_eid, &atk_name, atk_team, HudFeedKind::Revenge),
                                                (8, ast_eid, &ast_name, ast_team, HudFeedKind::Revenge),
                                            ] {
                                                if (ev.death_flags & flag_bit) != 0 && who_eid != 0 {
                                                    feed_events.push(HudFeedEvent {
                                                        tick,
                                                        kind,
                                                        killer_name: who_name.clone(),
                                                        assister_name: String::new(),
                                                        victim_name: vic_name.clone(),
                                                        weapon_or_info: String::new(),
                                                        killer_entity: who_eid,
                                                        assister_entity: 0,
                                                        victim_entity: vic_eid,
                                                        killer_team: who_team,
                                                        assister_team: 0,
                                                        victim_team: vic_team,
                                                        local_involved: pov_entity_id.map_or(false, |pe| pe as u8 == who_eid || pe as u8 == vic_eid),
                                                        custom_kill: 0,
                                                        damage_bits: 0,
                                                        death_flags: ev.death_flags,
                                                        crit_type: 0,
                                                        streak_count: 0,
                                                        penetrate_count: 0,
                                                        silent_kill: false,
                                                        extra_int: 0,
                                                    });
                                                }
                                            }
                                            // Killstreak milestone banners (`5, 10, 15, 20, ...`) & streak ended (>= 10)!
                                            if !is_feign {
                                                for (ks, who_eid, who_name, who_team) in [
                                                    (ev.kill_streak_total, atk_eid, &atk_name, atk_team),
                                                    (ev.kill_streak_assist, ast_eid, &ast_name, ast_team),
                                                ] {
                                                    if ks >= 5 && ks % 5 == 0 && who_eid != 0 {
                                                        feed_events.push(HudFeedEvent {
                                                            tick,
                                                            kind: HudFeedKind::StreakBanner,
                                                            killer_name: who_name.clone(),
                                                            assister_name: String::new(),
                                                            victim_name: String::new(),
                                                            weapon_or_info: String::new(),
                                                            killer_entity: who_eid,
                                                            assister_entity: 0,
                                                            victim_entity: 0,
                                                            killer_team: who_team,
                                                            assister_team: 0,
                                                            victim_team: 0,
                                                            local_involved: pov_entity_id == Some(who_eid as u16),
                                                            custom_kill: 0,
                                                            damage_bits: 0,
                                                            death_flags: 0,
                                                            crit_type: 0,
                                                            streak_count: ks,
                                                            penetrate_count: 0,
                                                            silent_kill: false,
                                                            extra_int: 0,
                                                        });
                                                    }
                                                }
                                                if ev.kill_streak_victim >= 10 && vic_eid != 0 {
                                                    feed_events.push(HudFeedEvent {
                                                        tick,
                                                        kind: HudFeedKind::StreakEndedBanner,
                                                        killer_name: atk_name,
                                                        assister_name: String::new(),
                                                        victim_name: vic_name,
                                                        weapon_or_info: String::new(),
                                                        killer_entity: atk_eid,
                                                        assister_entity: 0,
                                                        victim_entity: vic_eid,
                                                        killer_team: atk_team,
                                                        assister_team: 0,
                                                        victim_team: vic_team,
                                                        local_involved: local_inv,
                                                        custom_kill: 0,
                                                        damage_bits: 0,
                                                        death_flags: 0,
                                                        crit_type: 0,
                                                        streak_count: ev.kill_streak_victim,
                                                        penetrate_count: 0,
                                                        silent_kill: false,
                                                        extra_int: 0,
                                                    });
                                                }
                                            }
                                        }
                                        KnownEventKind::MedicDeath => {
                                            tracker.on_medic_death(
                                                tick,
                                                desc,
                                                &vals,
                                                pov_entity_id,
                                                &st,
                                                &world,
                                            );
                                        }
                                        KnownEventKind::ObjectDestroyed => {
                                            let ev = parse_object_destroyed(tick, desc, &vals);
                                            if ev.index != 0 {
                                                world.on_object_destroyed(ev.index as usize);
                                            }
                                            if ev.userid != 0 {
                                                let atk_info = st.players_by_userid.get(&ev.attacker);
                                                let ast_info = if ev.assister != 0 {
                                                    st.players_by_userid.get(&ev.assister)
                                                } else {
                                                    None
                                                };
                                                let vic_info = st.players_by_userid.get(&ev.userid);
                                                let atk_eid = atk_info.map(|p| p.entity_id as u8).unwrap_or(0);
                                                let ast_eid = ast_info.map(|p| p.entity_id as u8).unwrap_or(0);
                                                let vic_eid = vic_info.map(|p| p.entity_id as u8).unwrap_or(0);
                                                let atk_team = world.players.get(atk_eid as usize).map(|p| p.team as u8).unwrap_or(0);
                                                let ast_team = world.players.get(ast_eid as usize).map(|p| p.team as u8).unwrap_or(0);
                                                let vic_team = world.players.get(vic_eid as usize).map(|p| p.team as u8).unwrap_or(0);
                                                if atk_eid != 0 && atk_eid != vic_eid {
                                                    let local_inv = pov_entity_id.map_or(false, |pe| {
                                                        let p8 = pe as u8;
                                                        p8 == atk_eid || p8 == ast_eid || p8 == vic_eid
                                                    });
                                                    feed_events.push(HudFeedEvent {
                                                        tick,
                                                        kind: HudFeedKind::ObjectDestroyed,
                                                        killer_name: atk_info.map(|p| p.name.clone()).unwrap_or_default(),
                                                        assister_name: ast_info.map(|p| p.name.clone()).unwrap_or_default(),
                                                        victim_name: vic_info.map(|p| p.name.clone()).unwrap_or_default(),
                                                        weapon_or_info: ev.weapon,
                                                        killer_entity: atk_eid,
                                                        assister_entity: ast_eid,
                                                        victim_entity: vic_eid,
                                                        killer_team: atk_team,
                                                        assister_team: ast_team,
                                                        victim_team: vic_team,
                                                        local_involved: local_inv,
                                                        custom_kill: 0,
                                                        damage_bits: ev.damage_bits,
                                                        death_flags: 0,
                                                        crit_type: 0,
                                                        streak_count: 0,
                                                        penetrate_count: 0,
                                                        silent_kill: false,
                                                        extra_int: ev.object_type,
                                                    });
                                                }
                                            }
                                        }
                                        KnownEventKind::TeamplayPointCaptured => {
                                            let ev = parse_point_captured(tick, desc, &vals);
                                            if !ev.capper_entities.is_empty() {
                                                let mut names = String::new();
                                                let mut local_inv = false;
                                                let first_eid = ev.capper_entities[0];
                                                let team = if ev.team == 2 || ev.team == 3 {
                                                    ev.team
                                                } else {
                                                    world.players.get(first_eid as usize).map(|p| p.team as u8).unwrap_or(0)
                                                };
                                                for (idx_c, &ceid) in ev.capper_entities.iter().enumerate() {
                                                    if idx_c > 0 {
                                                        names.push_str(", ");
                                                    }
                                                    if let Some(pi) = st.players_by_entity.get(&(ceid as u16)) {
                                                        names.push_str(&pi.name);
                                                    }
                                                    if pov_entity_id == Some(ceid as u16) {
                                                        local_inv = true;
                                                    }
                                                }
                                                feed_events.push(HudFeedEvent {
                                                    tick,
                                                    kind: HudFeedKind::PointCaptured,
                                                    killer_name: names,
                                                    assister_name: String::new(),
                                                    victim_name: ev.cp_name,
                                                    weapon_or_info: String::new(),
                                                    killer_entity: first_eid,
                                                    assister_entity: 0,
                                                    victim_entity: 0,
                                                    killer_team: team,
                                                    assister_team: 0,
                                                    victim_team: 0,
                                                    local_involved: local_inv,
                                                    custom_kill: 0,
                                                    damage_bits: 0,
                                                    death_flags: 0,
                                                    crit_type: 0,
                                                    streak_count: 0,
                                                    penetrate_count: 0,
                                                    silent_kill: false,
                                                    extra_int: ev.capper_entities.len() as i32,
                                                });
                                            }
                                        }
                                        KnownEventKind::TeamplayCaptureBlocked => {
                                            let ev = parse_capture_blocked(tick, desc, &vals);
                                            if ev.blocker_entity != 0 {
                                                let bname = st
                                                    .players_by_entity
                                                    .get(&(ev.blocker_entity as u16))
                                                    .map(|p| p.name.clone())
                                                    .unwrap_or_default();
                                                let bteam = world
                                                    .players
                                                    .get(ev.blocker_entity as usize)
                                                    .map(|p| p.team as u8)
                                                    .unwrap_or(0);
                                                feed_events.push(HudFeedEvent {
                                                    tick,
                                                    kind: HudFeedKind::CaptureBlocked,
                                                    killer_name: bname,
                                                    assister_name: String::new(),
                                                    victim_name: ev.cp_name,
                                                    weapon_or_info: String::new(),
                                                    killer_entity: ev.blocker_entity,
                                                    assister_entity: 0,
                                                    victim_entity: 0,
                                                    killer_team: bteam,
                                                    assister_team: 0,
                                                    victim_team: 0,
                                                    local_involved: pov_entity_id == Some(ev.blocker_entity as u16),
                                                    custom_kill: 0,
                                                    damage_bits: 0,
                                                    death_flags: 0,
                                                    crit_type: 0,
                                                    streak_count: 0,
                                                    penetrate_count: 0,
                                                    silent_kill: false,
                                                    extra_int: 0,
                                                });
                                            }
                                        }
                                        KnownEventKind::TeamplayFlagEvent => {
                                            let ev = parse_flag_event(tick, desc, &vals);
                                            if ev.player_entity != 0 && matches!(ev.event_type, 1 | 2 | 3) {
                                                let pname = st
                                                    .players_by_entity
                                                    .get(&(ev.player_entity as u16))
                                                    .map(|p| p.name.clone())
                                                    .unwrap_or_default();
                                                let pteam = if ev.team == 2 || ev.team == 3 {
                                                    ev.team
                                                } else {
                                                    world.players.get(ev.player_entity as usize).map(|p| p.team as u8).unwrap_or(0)
                                                };
                                                feed_events.push(HudFeedEvent {
                                                    tick,
                                                    kind: HudFeedKind::FlagEvent,
                                                    killer_name: pname,
                                                    assister_name: String::new(),
                                                    victim_name: String::new(),
                                                    weapon_or_info: String::new(),
                                                    killer_entity: ev.player_entity,
                                                    assister_entity: 0,
                                                    victim_entity: 0,
                                                    killer_team: pteam,
                                                    assister_team: 0,
                                                    victim_team: 0,
                                                    local_involved: pov_entity_id == Some(ev.player_entity as u16),
                                                    custom_kill: 0,
                                                    damage_bits: 0,
                                                    death_flags: 0,
                                                    crit_type: 0,
                                                    streak_count: 0,
                                                    penetrate_count: 0,
                                                    silent_kill: false,
                                                    extra_int: ev.event_type,
                                                });
                                            }
                                        }
                                        KnownEventKind::ControlPointStartTouch => {
                                            let ev = parse_cp_touch(tick, desc, &vals);
                                            if pov_entity_id == Some(ev.player_entity as u16) {
                                                pov_cp_touch.push(PovCpTouch { tick, cp: ev.area, _pad: [0; 3] });
                                            }
                                        }
                                        KnownEventKind::ControlPointEndTouch => {
                                            let ev = parse_cp_touch(tick, desc, &vals);
                                            if pov_entity_id == Some(ev.player_entity as u16) {
                                                pov_cp_touch.push(PovCpTouch { tick, cp: -1, _pad: [0; 3] });
                                            }
                                        }
                                        KnownEventKind::RoundStart => {
                                            if parse_round_start_full_reset(desc, &vals) {
                                                world.on_round_reset();
                                                pov_cp_touch.push(PovCpTouch { tick, cp: -1, _pad: [0; 3] });
                                            }
                                        }
                                        _ => {}
                                    }
                                }
                            }
                            NetMessage::UserMessage { msg_type: 18, mut data } => {
                                // Valve TF2 `Damage` UserMessage (`tf_hud_damageindicator.cpp:283-310`):
                                // `short iScale`, `long dmgBits`, `1-bit hasOrigin`, `BitVec3Coord vecOrigin`!
                                if let (Ok(scale), Ok(_bits), Ok(has_origin)) = (
                                    data.read_i32(16),
                                    data.read_i32(32),
                                    data.read_bit(),
                                ) {
                                    if has_origin && scale > 0 {
                                        if let Ok(origin) = data.read_bit_vec3_coord() {
                                            if origin != [0.0; 3] {
                                                let mut eye = cmd_info.active_origin();
                                                if let Some(peid) = pov_entity_id {
                                                    if let Some(p) = world.players.get(peid as usize) {
                                                        if eye == [0.0; 3] {
                                                            eye = p.origin;
                                                        }
                                                        eye[2] += p.view_offset_z;
                                                    }
                                                }
                                                let d = [
                                                    origin[0] - eye[0],
                                                    origin[1] - eye[1],
                                                    origin[2] - eye[2],
                                                ];
                                                let len = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
                                                if len > 1e-3 {
                                                    // Exact Valve `Damage` UserMessage supersedes any
                                                    // `player_hurt` fallback pushed earlier in this
                                                    // packet (or within 2 ticks), eliminating 2x
                                                    // stacked additive arcs (`koth_harvest_combat`!).
                                                    while let (Some(last_d), Some(&is_fb)) = (
                                                        damage_indicators.last(),
                                                        damage_ind_is_fallback.last(),
                                                    ) {
                                                        if is_fb && (tick - last_d.tick).abs() <= 2 {
                                                            damage_indicators.pop();
                                                            damage_ind_is_fallback.pop();
                                                        } else {
                                                            break;
                                                        }
                                                    }
                                                    damage_indicators.push(DamageIndicatorEvent {
                                                        tick,
                                                        dir: [d[0] / len, d[1] / len, d[2] / len],
                                                        damage: scale.clamp(1, 32767) as i16,
                                                        _pad: [0; 2],
                                                    });
                                                    damage_ind_is_fallback.push(false);
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            _ => {}
                        }
                    }

                    if !is_signon && saw_entities && tick >= 0 {
                        let mut pov_origin = cmd_info.active_origin();
                        let mut pov_angles = cmd_info.active_view_angles();
                        let mut pov_punch = [0.0f32; 3];
                        let mut pov_obs_mode = 0u8;
                        let mut pov_obs_target = 0u8;
                        let mut cur_obs_pov_vz = 0.0f32;
                        if let Some(pov_eid) = pov_entity_id {
                            if let Some(p) = world.players.get(pov_eid as usize) {
                                pov_punch = p.punch_angle;
                                if p.in_pvs && pov_origin != [0.0; 3] {
                                    if p.life_state == 0 {
                                        last_alive_feet = Some(pov_origin);
                                        pov_origin[2] += p.view_offset_z;
                                        // Exact Valve `C_BasePlayer::CalcFirstPersonView` (`c_baseplayer.cpp:1730` / `in_camera`):
                                        // `demo_recorder` captures pre-punch `engine->GetViewAngles()`, then the
                                        // renderer adds `DT_Local::m_vecPunchAngle` on top!
                                        pov_angles[0] = (pov_angles[0] + pov_punch[0]).clamp(-89.0, 89.0);
                                        pov_angles[1] = wrap_angle_360(pov_angles[1] + pov_punch[1]);
                                        pov_angles[2] += pov_punch[2];
                                    } else {
                                        pov_obs_mode = p.observer_mode;
                                        cur_obs_pov_vz = p.view_offset_z;
                                        let target_eid = p.observer_target as usize;
                                        let target_player = if target_eid >= 1
                                            && target_eid < world.players.len()
                                            && target_eid != pov_eid as usize
                                            && world.players[target_eid].in_pvs
                                        {
                                            Some((target_eid as u8, world.players[target_eid]))
                                        } else {
                                            None
                                        };
                                        match p.observer_mode {
                                            4 | 5 => {
                                                // `OBS_MODE_IN_EYE` (4) / `OBS_MODE_CHASE` (5):
                                                // record target & initial eye position here; finalized
                                                // after PCHIP player track smoothing in
                                                // `finalize_spectator_pov_camera`.
                                                if let Some((teid, tp)) = target_player {
                                                    pov_obs_target = teid;
                                                    let vz = if tp.life_state == 0 {
                                                        if p.observer_mode == 5 {
                                                            // Exact Valve `C_BasePlayer::GetChaseCamViewOffset` (`c_baseplayer.cpp:1429`):
                                                            // `VEC_VIEW` (72 HU) standing / `VEC_DUCK_VIEW` (45 HU) ducking!
                                                            if tp.is_ducking() { 45.0 } else { 72.0 }
                                                        } else {
                                                            let stand = tf2_class_view_offset_z(
                                                                tp.class_id as u8,
                                                                false,
                                                            );
                                                            if p.view_offset_z >= 38.0
                                                                && p.view_offset_z <= stand + 4.0
                                                            {
                                                                p.view_offset_z.min(stand)
                                                            } else {
                                                                tf2_class_view_offset_z(
                                                                    tp.class_id as u8,
                                                                    tp.is_ducking(),
                                                                )
                                                            }
                                                        }
                                                    } else {
                                                        14.0
                                                    };
                                                    pov_origin = [
                                                        tp.origin[0],
                                                        tp.origin[1],
                                                        tp.origin[2] + vz,
                                                    ];
                                                } else {
                                                    pov_origin[2] += 14.0;
                                                }
                                            }
                                            1 | 2 => {
                                                // `OBS_MODE_DEATHCAM` / `OBS_MODE_FREEZECAM`:
                                                // anchor stably to the death feet position + dead eye
                                                // height (`VEC_DEAD_VIEWHEIGHT` + ragdoll margin),
                                                // avoiding server observer-entity +75 HU pops and
                                                // ±20 HU crouch-tap bounces while dead.
                                                if let Some(df) = last_alive_feet {
                                                    let dx = pov_origin[0] - df[0];
                                                    let dy = pov_origin[1] - df[1];
                                                    if dx * dx + dy * dy <= 192.0 * 192.0 {
                                                        pov_origin = [df[0], df[1], df[2] + 38.0];
                                                    } else {
                                                        pov_origin[2] += 14.0;
                                                    }
                                                } else {
                                                    pov_origin[2] += 14.0;
                                                }
                                            }
                                            3 | 6 => {
                                                // `OBS_MODE_FIXED` / `OBS_MODE_ROAMING`: `cmd_info`
                                                // is already the exact camera position (`info_observer_point`).
                                            }
                                            _ => {
                                                // Brief `LIFE_DYING` transition before `OBS_MODE_DEATHCAM`
                                                if let Some(df) = last_alive_feet {
                                                    let dx = pov_origin[0] - df[0];
                                                    let dy = pov_origin[1] - df[1];
                                                    if dx * dx + dy * dy <= 192.0 * 192.0 {
                                                        pov_origin = [df[0], df[1], df[2] + 38.0];
                                                    } else {
                                                        pov_origin[2] += 14.0;
                                                    }
                                                } else {
                                                    pov_origin[2] += 14.0;
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }

                        // Precompute per-owner Ubercharge + Medibeams in ONE pass over active mediguns (0..4 items)!
                        let has_mediguns = !world.active_mediguns.is_empty();
                        let beam_start = medibeams_flat.len() as u32;
                        if has_mediguns {
                            for eid in world.active_mediguns.iter_ones() {
                                if let Some(m) = world.mediguns[eid] {
                                    let h = m.owner_entity as usize;
                                    let pct = (m.charge_level * 100.0).clamp(0.0, 100.0) as u8;
                                    if h >= 1 && h < 128 && pct > uber_by_owner[h] {
                                        uber_by_owner[h] = pct;
                                    }
                                    if !(h >= 1
                                        && h < world.players.len()
                                        && world.players[h].in_pvs
                                        && world.players[h].life_state == 0
                                        && world.players[h].class_id == 5)
                                    {
                                        continue;
                                    }
                                    let hp = &world.players[h];
                                    let h_cond = hp.player_cond | hp.condition_bits;
                                    // `TF_COND_TAUNTING = 1 << 7` (`tf_weapon_medigun.cpp:2131`)
                                    let taunting = (h_cond & (1 << 7)) != 0;
                                    // Vaccinator (998) deploys at 25% (`GetMinChargeAmount`), others at 100%
                                    let min_deploy = if m.item_def_index == 998 { 0.25 } else { 1.0 };
                                    let held_active = !m.holstered
                                        && (hp.active_weapon_ehandle == 0
                                            || hp.active_weapon_ehandle == 0x1F_FFFF
                                            || (hp.active_weapon_ehandle & 0x7FF) as usize == eid);
                                    // `CWeaponMedigun::ManageChargeEffect` (`tf_weapon_medigun.cpp:2138`)
                                    let full_charge = !taunting
                                        && held_active
                                        && (m.charge_level >= min_deploy - 1e-4 || m.charge_release);
                                    // `items_game.txt` `custom_particlesystem` (`iCustomType == 1`):
                                    // Kritzkrieg (35), Quick-Fix (411), & Vaccinator (998)
                                    let custom_overheal =
                                        matches!(m.item_def_index, 35 | 411 | 998);
                                    let mut flags = 0u8;
                                    if m.charge_release {
                                        flags |= MEDIBEAM_FLAG_CHARGE_RELEASE;
                                    }
                                    if full_charge {
                                        flags |= MEDIBEAM_FLAG_FULL_CHARGE;
                                    }
                                    if custom_overheal {
                                        flags |= MEDIBEAM_FLAG_CUSTOM_OVERHEAL;
                                    }
                                    let t = m.healing_target as usize;
                                    let valid_target = m.healing
                                        && held_active
                                        && t >= 1
                                        && t < world.players.len()
                                        && h != t
                                        && world.players[t].in_pvs
                                        && world.players[t].life_state == 0;
                                    if valid_target {
                                        medibeams_flat.push(MediBeamSnapshot {
                                            healer_entity: h as u8,
                                            target_entity: t as u8,
                                            team: hp.team as u8,
                                            uber_pct: pct,
                                            flags,
                                        });
                                    } else if full_charge {
                                        medibeams_flat.push(MediBeamSnapshot {
                                            healer_entity: h as u8,
                                            target_entity: 0,
                                            team: hp.team as u8,
                                            uber_pct: pct,
                                            flags,
                                        });
                                    }
                                }
                            }
                        }
                        let beam_len = (medibeams_flat.len() as u32 - beam_start) as u16;

                        let is_dup_tick = ticks.last().is_some_and(|t| t.tick == tick);
                        if is_dup_tick {
                            for tb in &mut p_builders[1..128] {
                                tb.pop_if_tick(tick);
                            }
                        }

                        let (fm_firing_mask, fm_phlog_mask, fm_crit_mask) =
                            world.active_flamethrower_masks(&st);
                        for eid in iter_u128_ones(world.active_players & !1u128) {
                            let p = &world.players[eid];
                            if p.origin == [0.0; 3] {
                                continue;
                            }
                            let is_pov = pov_entity_id == Some(eid as u16);
                            let mut flags = 0u16;
                            if p.life_state == 0 {
                                flags |= 1;
                            }
                            if p.is_airborne() {
                                flags |= 2;
                            }
                            if is_pov {
                                flags |= 4;
                            }
                            if p.is_ducking() {
                                flags |= 8;
                            }
                            if p.jumping {
                                flags |= 16;
                            }
                            if p.air_dash > 0 {
                                flags |= 64;
                            }
                            if p.carrying_object {
                                flags |= 256;
                            }
                            let (pitch, yaw) = if is_pov {
                                (pov_angles[0], pov_angles[1])
                            } else {
                                (p.eye_pitch, p.eye_yaw)
                            };
                            let uber = if has_mediguns { uber_by_owner[eid] } else { 0 };
                            let (
                                weapon_model_index,
                                clip1,
                                w_state,
                                w_muzzle_style,
                                w_item_def,
                                w_crit_fire,
                            ) = world.player_weapon_info_ex(p.active_weapon_ehandle);
                            if w_muzzle_style == MuzzleFlashStyle::Minigun
                                && w_state == 2
                                && p.life_state == 0
                                && tick - last_minigun_mf_tick[eid] >= 4
                            {
                                last_minigun_mf_tick[eid] = tick;
                                muzzle_flashes.push(MuzzleFlashEvent {
                                    tick,
                                    entity_id: eid as u8,
                                    style_u8: MuzzleFlashStyle::Minigun as u8,
                                    _pad: [0; 2],
                                });
                            }
                            if is_pov
                                && !is_stv
                                && w_muzzle_style == MuzzleFlashStyle::Minigun
                                && p.life_state == 0
                            {
                                // Drive POV Heavy third-person spoolup / firing / spooldown directly
                                // from `CTFMinigun::m_iWeaponState` (`0=IDLE, 1=STARTFIRING, 2=FIRING,
                                // 3=SPINNING, 4=DRYFIRE`), mirroring `tf_weapon_minigun.cpp`.
                                let prev_w = prev_weapon_state[eid];
                                if prev_w == 0 && w_state > 0 {
                                    anim_events.push(PlayerAnimEvent {
                                        tick,
                                        data: 0,
                                        entity_id: eid as u8,
                                        kind_u8: PlayerAnimEventKind::AttackPre as u8,
                                    });
                                } else if prev_w > 0 && w_state == 0 {
                                    anim_events.push(PlayerAnimEvent {
                                        tick,
                                        data: 0,
                                        entity_id: eid as u8,
                                        kind_u8: PlayerAnimEventKind::AttackPost as u8,
                                    });
                                }
                                if w_state == 2 && tick - last_atk1_tick[eid] >= 6 {
                                    last_atk1_tick[eid] = tick;
                                    anim_events.push(PlayerAnimEvent {
                                        tick,
                                        data: 0,
                                        entity_id: eid as u8,
                                        kind_u8: PlayerAnimEventKind::AttackPrimary as u8,
                                    });
                                }
                            }
                            if is_pov
                                && !is_stv
                                && w_muzzle_style == MuzzleFlashStyle::Minigun
                                && w_state == 2
                                && p.life_state == 0
                                && tick - last_pov_minigun_shot_tick >= 7
                            {
                                last_pov_minigun_shot_tick = tick;
                                let eye_orig = if pov_origin != [0.0; 3] {
                                    pov_origin
                                } else {
                                    [p.origin[0], p.origin[1], p.origin[2] + p.view_offset_z.clamp(32.0, 74.0)]
                                };
                                tracers.push(BulletShotEvent {
                                    tick,
                                    origin: eye_orig,
                                    pitch,
                                    yaw,
                                    spread: 0.08,
                                    shot_seq: 0,
                                    entity_id: eid as u8,
                                    team: p.team as u8,
                                    style_u8: BulletTracerStyle::Minigun as u8,
                                    seed: (tick as u8).wrapping_mul(37).wrapping_add(eid as u8),
                                    flags: if (p.effective_cond() & (1 << 11)) != 0 { BULLET_FLAG_CRIT } else { 0 },
                                    _pad: [0; 3],
                                });
                            }
                            let (w_is_phlog, w_is_flamethrower) = if p.class_id == 7 {
                                let ph = w_item_def == 594
                                    || st.is_phlogistinator_model(weapon_model_index)
                                    || ((fm_phlog_mask & (1u128 << eid)) != 0);
                                (ph, ph || st.is_flamethrower_model(weapon_model_index))
                            } else {
                                (false, false)
                            };
                            let is_flaming = (fm_firing_mask & (1u128 << eid)) != 0
                                || (w_is_flamethrower && (w_state == 1 || w_state == 2))
                                || (is_pov
                                    && !is_stv
                                    && w_is_flamethrower
                                    && (tick - pov_last_in_attack_tick <= 3));
                            let mut eff_cond = p.effective_cond();
                            // Exact Valve `CTFPlayerShared::IsCritBoosted()` (`tf_player_shared.cpp:8078`):
                            // `TF_COND_CRITBOOSTED_RAGE_BUFF` (Phlogistinator Mmmph!) crits the primary weapon.
                            if w_is_flamethrower && p.has_rage_crit_buff() {
                                eff_cond |= 1 << 11;
                            }
                            if w_is_phlog && p.life_state == 0 {
                                flags |= 1024;
                            }
                            if (p.player_cond_ex3 & (1 << 18)) != 0 {
                                flags |= 2048; // TF_COND_TEAM_GLOWS (bit 114 = post-spawn 10s teammate X-ray!)
                            }
                            if p.glow_enabled {
                                flags |= 4096;
                            }
                            if is_flaming && p.life_state == 0 {
                                flags |= 128;
                                if w_crit_fire
                                    || ((fm_crit_mask & (1u128 << eid)) != 0)
                                    || ((eff_cond & (1 << 11)) != 0)
                                {
                                    flags |= 512;
                                }
                            }
                            if w_is_flamethrower
                                && w_state == 3
                                && prev_weapon_state[eid] != 3
                                && p.life_state == 0
                            {
                                airblasts.push(AirblastEvent {
                                    tick,
                                    origin: [p.origin[0], p.origin[1], p.origin[2] + p.view_offset_z.clamp(32.0, 74.0) - 6.0],
                                    angles: [pitch, yaw, 0.0],
                                    entity_id: eid as u8,
                                    _pad: [0; 3],
                                });
                            }
                            prev_weapon_state[eid] = if p.life_state == 0 { w_state } else { 0 };
                            if weapon_model_index != 0
                                && bit8192_test_and_set(&mut weapon_seen, weapon_model_index)
                            {
                                used_models.weapons.push(weapon_model_index);
                                pending_batch.weapons.push(weapon_model_index);
                                pending_has_new = true;
                            }
                            if is_pov && p.class_id >= 1 && p.class_id <= 9 {
                                let ci = p.class_id as usize;
                                if !used_models.pov_classes[ci] {
                                    used_models.pov_classes[ci] = true;
                                    pending_batch.pov_classes[ci] = true;
                                    pending_has_new = true;
                                }
                            }
                            if p.team != 0 {
                                known_team[eid] = p.team as u8;
                            }
                            if is_pov && !is_stv && p.life_state == 0 {
                                if p.active_weapon_ehandle != pov_prev_weapon_ehandle {
                                    pov_prev_weapon_ehandle = p.active_weapon_ehandle;
                                    pov_weapon_switch_tick = tick;
                                    pov_prev_clip = clip1;
                                } else if clip1 >= 0 && pov_prev_clip > clip1 {
                                    if tick - last_atk1_tick[eid] >= 3 {
                                        last_atk1_tick[eid] = tick;
                                        anim_events.push(PlayerAnimEvent {
                                            tick,
                                            data: 0,
                                            entity_id: eid as u8,
                                            kind_u8: PlayerAnimEventKind::AttackPrimary as u8,
                                        });
                                    }
                                    pov_prev_clip = clip1;
                                } else {
                                    pov_prev_clip = clip1;
                                }
                            }
                            // Exact Valve `CTFPlayerShared::UpdateInvisibility()` (`tf_player_shared.cpp:7645-7695`)
                            let invis_pct: u8 = if p.class_id == 8 && p.life_state == 0 {
                                let srv_t = (if world.server_tick > 0 {
                                    world.server_tick
                                } else {
                                    tick
                                }) as f32
                                    * tick_interval;
                                let invis = eval_tf2_spy_invis(
                                    eff_cond,
                                    p.invis_change_complete_time,
                                    srv_t,
                                );
                                (invis * 255.0).round() as u8
                            } else {
                                0
                            };
                            let weapon_cosmetic_id = if p.active_weapon_ehandle != 0
                                && p.active_weapon_ehandle != 0x1F_FFFF
                            {
                                let weid = (p.active_weapon_ehandle & 0x7FF) as usize;
                                if weid < world.weapons.len() && world.weapons[weid].active {
                                    let w = &world.weapons[weid];
                                    let tm = if p.team == 3 { 3u8 } else { 2u8 };
                                    let tm_bit = 1u8 << (tm - 2);
                                    let ce = &mut weapon_cos_cache[weid];
                                    if ce.0 == w.cosmetic_gen
                                        && (ce.1 == 0
                                            || weapon_model_index == 0
                                            || (ce.2 == weapon_model_index && (ce.3 & tm_bit) != 0))
                                    {
                                        ce.1
                                    } else if let Some(spec) = WeaponCosmeticSpec::from_weapon(w) {
                                        let cid = if ce.0 == w.cosmetic_gen {
                                            ce.1
                                        } else if let Some(&id) = weapon_cosmetic_intern.get(&spec) {
                                            id
                                        } else if weapon_cosmetics.len() < u16::MAX as usize {
                                            let id = weapon_cosmetics.len() as u16;
                                            weapon_cosmetics.push(spec);
                                            weapon_cosmetic_intern.insert(spec, id);
                                            id
                                        } else {
                                            0
                                        };
                                        if ce.0 != w.cosmetic_gen || ce.2 != weapon_model_index {
                                            *ce = (w.cosmetic_gen, cid, weapon_model_index, 0);
                                        }
                                        if cid != 0 && weapon_model_index != 0 {
                                            ce.3 |= tm_bit;
                                            if weapon_cosmetic_used_seen
                                                .insert((cid, weapon_model_index, tm), ())
                                                .is_none()
                                            {
                                                used_models.weapon_cosmetics.push((
                                                    cid,
                                                    weapon_model_index,
                                                    tm,
                                                    spec,
                                                ));
                                                pending_batch.weapon_cosmetics.push((
                                                    cid,
                                                    weapon_model_index,
                                                    tm,
                                                    spec,
                                                ));
                                                pending_has_new = true;
                                            }
                                        }
                                        cid
                                    } else {
                                        *ce = (w.cosmetic_gen, 0, weapon_model_index, 0x3);
                                        0
                                    }
                                } else {
                                    0
                                }
                            } else {
                                0
                            };
                            p_builders[eid].push(
                                tick,
                                if p.has_sim_tick { p.sim_tick } else { i32::MIN },
                                PlayerSnapshot {
                                    entity_id: eid as u8,
                                    team: p.team as u8,
                                    class_id: p.class_id as u8,
                                    flags,
                                    health: p.health.clamp(-32768, 32767) as i16,
                                    uber_pct: uber,
                                    invis_pct,
                                    weapon_model_index,
                                    weapon_cosmetic_id,
                                    body: p.body,
                                    clip1,
                                    cond: eff_cond,
                                    origin: p.origin,
                                    vel: p.velocity,
                                    pitch,
                                    yaw,
                                    _pad: [0; 3],
                                },
                                if is_pov { est_ticks } else { remote_est_ticks },
                            );
                        }
                        if has_mediguns {
                            for eid in world.active_mediguns.iter_ones() {
                                if let Some(m) = world.mediguns[eid] {
                                    let h = m.owner_entity as usize;
                                    if h < 128 {
                                        uber_by_owner[h] = 0;
                                    }
                                }
                            }
                        }

                        let proj_start = projectiles_flat.len() as u32;
                        for eid in world.active_projectiles.iter_ones() {
                            let pr = &world.projectiles[eid];
                            if !pr.active
                                || pr.origin == [0.0; 3]
                                || (pr.effects & EF_NODRAW) != 0
                            {
                                continue;
                            }
                            if let Some(pov_eid) = pov_entity_id {
                                if !is_stv
                                    && pr.owner_entity == pov_eid
                                    && pr.spawn_tick == tick
                                    && seen_pov_proj_spawn[eid] != tick
                                {
                                    seen_pov_proj_spawn[eid] = tick;
                                    let pe = (pov_eid as usize).min(127);
                                    if tick - last_atk1_tick[pe] >= 3 {
                                        last_atk1_tick[pe] = tick;
                                        anim_events.push(PlayerAnimEvent {
                                            tick,
                                            data: 0,
                                            entity_id: pe as u8,
                                            kind_u8: PlayerAnimEventKind::AttackPrimary as u8,
                                        });
                                    }
                                }
                            }
                            let owner_team = if pr.team != 0 {
                                pr.team
                            } else {
                                world
                                    .players
                                    .get(pr.owner_entity as usize)
                                    .map(|p| p.team as u8)
                                    .unwrap_or(0)
                            };
                            if pr.model_index != 0 {
                                if bit8192_test_and_set(&mut proj_seen_s0, pr.model_index) {
                                    used_models.projs.push((pr.model_index, 0));
                                    pending_batch.projs.push((pr.model_index, 0));
                                    pending_has_new = true;
                                }
                                if owner_team == 3
                                    && bit8192_test_and_set(&mut proj_seen_s1, pr.model_index)
                                {
                                    used_models.projs.push((pr.model_index, 1));
                                    pending_batch.projs.push((pr.model_index, 1));
                                    pending_has_new = true;
                                }
                            }
                            let (init_dir, has_exact_iv) = compute_projectile_intrinsic_dir(pr);
                            let cls_opt = dt.get_class(pr.class_id);
                            let is_straight = cls_opt.is_some_and(|c| c.is_straight_proj);
                            let is_fireball = cls_opt.is_some_and(|c| c.is_fireball_proj);
                            let is_no_model = pr.render_mode == K_RENDER_NONE
                                || cls_opt.is_some_and(|c| c.is_no_model_proj);
                            let pflags = (if is_no_model { PROJ_FLAG_NO_MODEL } else { 0 })
                                | (if is_fireball { PROJ_FLAG_FIREBALL } else { 0 });
                            let meta = (if is_straight { PMETA_STRAIGHT } else { 0 })
                                | (if has_exact_iv { PMETA_HAS_EXACT_IV } else { 0 })
                                | (pr.deflected.min(15) << 4);
                            let proj_sim_lead = if pr.has_sim_tick && world.server_tick > 0 {
                                (pr.sim_tick - world.server_tick).clamp(-16, 24) as i8
                            } else {
                                0
                            };
                            proj_meta.push(meta);
                            projectiles_flat.push(ProjectileSnapshot {
                                entity_id: eid as u16,
                                serial: world.entity_serial(eid),
                                model_index: pr.model_index,
                                team: owner_team,
                                critical: pr.critical,
                                flags: pflags,
                                sim_lead: proj_sim_lead,
                                origin: pr.origin,
                                dir: init_dir,
                                angles: pr.angles,
                            });
                        }
                        let proj_len = (projectiles_flat.len() as u32 - proj_start) as u16;

                        // Sparse per-entity dynamic prop tracking: visit ONLY dirty props (+ parented
                        // props when any prop moved, or only player-parented props when none moved).
                        let has_dirty_props = !world.dirty_props.is_empty();
                        if has_dirty_props || !world.player_parented_props.is_empty() {
                            let mut process_prop = |eid: usize| {
                                let dp = &world.dynamic_props[eid];
                                // Fast skip: if a parented prop is NOT itself dirty and its direct
                                // move_parent is an active non-player prop that is also NOT dirty
                                // (and has no further ancestor), skip trig + world transform!
                                if has_dirty_props && !world.dirty_props.contains(eid) && dp.move_parent != 0 {
                                    let p1 = dp.move_parent as usize;
                                    if p1 < world.dynamic_props.len()
                                        && world.dynamic_props[p1].active
                                        && !world.dirty_props.contains(p1)
                                        && world.dynamic_props[p1].move_parent == 0
                                    {
                                        return;
                                    }
                                }
                                const RENDER_MODE_NONE: u8 = 10; // Source Engine `kRenderNone` ("Don't Render")
                                let eff_mi = dp.effective_model_index();
                                let resolved_world = if dp.active && eff_mi != 0 {
                                    world.resolve_dynamic_prop_world_ex(eid)
                                } else {
                                    None
                                };
                                if !prop_ever_observed[eid] && dp.active && eff_mi != 0 {
                                    let obs_orig = resolved_world
                                        .map(|(o, _, _)| o)
                                        .unwrap_or(dp.origin);
                                    if obs_orig != [0.0; 3] {
                                        prop_ever_observed[eid] = true;
                                        observed_prop_seeds.push(ObservedPropSeed {
                                            origin: obs_orig,
                                            first_tick: tick,
                                            model_index: eff_mi,
                                            _pad: [0; 2],
                                        });
                                    }
                                }
                                let new_state = if !dp.active
                                    || dp.carried
                                    || eff_mi == 0
                                    || (dp.effects & (EF_NODRAW | EF_BONEMERGE)) != 0
                                    || dp.render_mode == RENDER_MODE_NONE
                                {
                                    None
                                } else if let Some((w_orig, w_ang, _)) = resolved_world {
                                    if w_orig == [0.0; 3] {
                                        None
                                    } else {
                                        Some(DynamicPropSnapshot {
                                            entity_id: eid as u16,
                                            model_index: eff_mi,
                                            skin: dp.skin,
                                            body: dp.body,
                                            team: dp.team,
                                            obj_kind: dp.obj_kind,
                                            health: dp.health,
                                            max_health: dp.max_health,
                                            upgrade_level: dp.upgrade_level,
                                            obj_mode: dp.obj_mode,
                                            builder_entity: dp.builder_entity.min(255) as u8,
                                            item_def_index: dp.item_def_index,
                                            sequence: dp.sequence,
                                            seq_start_tick: dp.seq_start_tick,
                                            playback_rate: dp.playback_rate,
                                            cycle: dp.cycle,
                                            client_side_anim: dp.client_side_anim,
                                            pose_loop_mask: dp.pose_loop_mask,
                                            scale: dp.scale,
                                            origin: w_orig,
                                            angles: w_ang,
                                            pose_params: dp.pose_params,
                                            overlays: dp.active_overlays(),
                                        })
                                    }
                                } else {
                                    None
                                };

                                let ti = prop_track_idx[eid];
                                let packed_new = PackedPropState::from_opt(new_state);
                                let record_model = if ti == u16::MAX {
                                    if let Some(snap) = new_state {
                                        let idx = prop_tracks.len() as u16;
                                        prop_track_idx[eid] = idx;
                                        prop_tracks.push((
                                            eid as u16,
                                            vec![tick],
                                            vec![packed_new],
                                        ));
                                        Some(snap)
                                    } else {
                                        None
                                    }
                                } else {
                                    let (_, tr_ticks, tr_states) = &mut prop_tracks[ti as usize];
                                    let changed = if tr_ticks.last() == Some(&tick) {
                                        let last = tr_states.last_mut().unwrap();
                                        if *last != packed_new {
                                            *last = packed_new;
                                            true
                                        } else {
                                            false
                                        }
                                    } else if *tr_states.last().unwrap() != packed_new {
                                        tr_ticks.push(tick);
                                        tr_states.push(packed_new);
                                        true
                                    } else {
                                        false
                                    };
                                    if changed { new_state } else { None }
                                };

                                if let Some(snap) = record_model {
                                    let mi = snap.model_index;
                                    let sk = snap.skin as i32;
                                    if sk == 0 {
                                        if bit8192_test_and_set(&mut prop_seen_s0, mi) {
                                            used_models.props.push((mi, 0));
                                            pending_batch.props.push((mi, 0));
                                            pending_has_new = true;
                                        }
                                    } else if sk == 1 {
                                        if bit8192_test_and_set(&mut prop_seen_s1, mi) {
                                            used_models.props.push((mi, 1));
                                            pending_batch.props.push((mi, 1));
                                            pending_has_new = true;
                                        }
                                    } else if !prop_other_skins.contains(&(mi, sk)) {
                                        prop_other_skins.push((mi, sk));
                                        used_models.props.push((mi, sk));
                                        pending_batch.props.push((mi, sk));
                                        pending_has_new = true;
                                    }
                                }
                            };
                            if has_dirty_props {
                                world.dirty_props.for_each_union(&world.parented_props, process_prop);
                                world.dirty_props.clear();
                            } else {
                                for eid in world.player_parented_props.iter_ones() {
                                    process_prop(eid);
                                }
                            }
                            world.props_dirty = false;
                        }

                        // Snapshot active player cosmetics & hats (`CTFWearable`) — O(1) reuse when unchanged!
                        let (wearable_start, wearable_len) = if has_wearable_slice
                            && !world.wearables_dirty
                            && !world.wearable_player_dirty
                        {
                            last_wearable_slice
                        } else {
                            let ws = wearables_flat.len() as u32;
                            let mut weap_wr_players = 0u128;
                            for eid in world.active_wearables.iter_ones() {
                                let wr = &world.wearables[eid];
                                if !wr.active
                                    || (wr.model_index == 0 && wr.item_def_index == 0)
                                    || wr.disguise_wearable
                                    || (wr.effects & EF_NODRAW) != 0
                                {
                                    continue;
                                }
                                let owner = if wr.owner_entity >= 1
                                    && (wr.owner_entity as usize) < world.players.len()
                                {
                                    wr.owner_entity as usize
                                } else if wr.move_parent >= 1
                                    && (wr.move_parent as usize) < world.players.len()
                                {
                                    wr.move_parent as usize
                                } else {
                                    continue;
                                };
                                if wr.weapon_assoc != 0 {
                                    weap_wr_players |= 1u128 << owner;
                                }
                                let pl = &world.players[owner];
                                if pl.life_state != 0 || (pl.team != 2 && pl.team != 3) {
                                    continue;
                                }
                                // Exact Valve `CTFWearable::ShouldDraw` (`tf_item_wearable.cpp:378`):
                                // weapon-attached wearables (botkiller skulls, festivizers) only draw
                                // while their associated weapon is the owner's active weapon.
                                if wr.weapon_assoc != 0 {
                                    let active_weap = if pl.active_weapon_ehandle == 0
                                        || pl.active_weapon_ehandle == 0x1F_FFFF
                                    {
                                        0u16
                                    } else {
                                        (pl.active_weapon_ehandle & 0x7FF) as u16
                                    };
                                    if active_weap != wr.weapon_assoc {
                                        continue;
                                    }
                                }
                                let team = if wr.team != 0 { wr.team } else { pl.team as u8 };
                                if wr.model_index != 0
                                    && bit8192_test_and_set(&mut wearable_seen, wr.model_index)
                                {
                                    used_models.wearables.push(wr.model_index);
                                    pending_batch.wearables.push(wr.model_index);
                                    pending_has_new = true;
                                }
                                wearables_flat.push(WearableSnapshot {
                                    owner_entity: owner as u8,
                                    team,
                                    skin: wr.skin,
                                    item_style: wr.item_style,
                                    model_index: wr.model_index,
                                    item_def_index: wr.item_def_index,
                                    body: wr.body,
                                    paint_rgb: resolve_wearable_paint(
                                        wr.paint_rgb,
                                        wr.paint_rgb2,
                                        team,
                                    ),
                                    _pad: [0; 2],
                                });
                            }
                            let wl = (wearables_flat.len() as u32 - ws) as u16;
                            world.players_with_weapon_wearable = weap_wr_players;
                            world.wearables_dirty = false;
                            world.wearable_player_dirty = false;
                            last_wearable_slice = (ws, wl);
                            has_wearable_slice = true;
                            (ws, wl)
                        };

                        // Detect projectile detonations (explosive projectile vanished from active set)
                        let cur_proj_range = (proj_start as usize, proj_start as usize + proj_len as usize);
                        if prev_proj_range.0 < prev_proj_range.1 || proj_len > 0 {
                            let prev_slice = &projectiles_flat[prev_proj_range.0..prev_proj_range.1];
                            let cur_slice = &projectiles_flat[cur_proj_range.0..cur_proj_range.1];
                            vanished_scratch.clear();
                            for pr in prev_slice {
                                if !cur_slice
                                    .iter()
                                    .any(|p| p.entity_id == pr.entity_id && p.serial == pr.serial)
                                {
                                    vanished_scratch.push((
                                        pr.entity_id,
                                        pr.serial,
                                        pr.origin,
                                        pr.team,
                                        pr.critical,
                                        pr.model_index,
                                        pr.flags,
                                    ));
                                }
                            }
                            // Guard against round-restart mass entity cleanup
                            if !vanished_scratch.is_empty() && vanished_scratch.len() <= 4 {
                                for &(_, _, ppos, pteam, pcrit, pmi, pflags) in &vanished_scratch {
                                    if (pflags & PROJ_FLAG_NO_MODEL) != 0 {
                                        continue;
                                    }
                                    let mpath = st
                                        .model_precache
                                        .get(pmi as usize)
                                        .map(|s| s.as_str())
                                        .unwrap_or("");
                                    let is_explosive = pmi == 0
                                        || mpath.contains("rocket")
                                        || mpath.contains("grenade")
                                        || mpath.contains("sticky")
                                        || mpath.contains("pipe")
                                        || mpath.contains("cannon")
                                        || mpath.contains("flare")
                                        || mpath.contains("shell")
                                        || mpath.contains("bomblet");
                                    if is_explosive {
                                        // Only synthesize fallback explosion if CTETFExplosion did not already fire nearby!
                                        let has_te = explosions.iter().rev().take(12).any(|e| {
                                            (e.tick - tick).abs() <= 3
                                                && dist3_sq(e.pos, ppos) < 110.0 * 110.0
                                        });
                                        if !has_te {
                                            let is_flare = mpath.contains("flare");
                                            let r_scale = if is_flare { 0.55 } else { 1.0 };
                                            explosions.push(ExplosionEvent {
                                                tick,
                                                pos: ppos,
                                                normal: [0.0, 0.0, 1.0],
                                                radius_scale: r_scale,
                                                weapon_id: 0,
                                                item_def_index: -1,
                                                team: pteam,
                                                is_crit_u8: pcrit as u8,
                                                kind_u8: if is_flare {
                                                    ExplosionKind::Flare as u8
                                                } else {
                                                    ExplosionKind::MidAir as u8
                                                },
                                                sound_type: 0,
                                            });
                                        }
                                    }
                                }
                            }
                            prev_proj_range = cur_proj_range;
                        }

                        // Snapshot POV first-person viewmodel state (both alive POV & `OBS_MODE_IN_EYE` spectating!)
                        let mut vm_snap = PovViewModelSnapshot::default();
                        if let Some(pov_eid) = pov_entity_id {
                            let pov_alive = world
                                .players
                                .get(pov_eid as usize)
                                .map(|p| p.in_pvs && p.life_state == 0)
                                .unwrap_or(false);
                            let obs_in_eye_target = if !pov_alive
                                && pov_obs_mode == 4
                                && pov_obs_target != 0
                                && world
                                    .players
                                    .get(pov_obs_target as usize)
                                    .map(|p| p.life_state == 0)
                                    .unwrap_or(false)
                            {
                                Some(pov_obs_target as u16)
                            } else {
                                None
                            };
                            if pov_alive || obs_in_eye_target.is_some() {
                                let actor_eid = obs_in_eye_target.unwrap_or(pov_eid);
                                if let Some(ap) = world.players.get(actor_eid as usize) {
                                    let cid = ap.class_id as usize;
                                    if (1..=9).contains(&cid) && !used_models.pov_classes[cid] {
                                        used_models.pov_classes[cid] = true;
                                        pending_batch.pov_classes[cid] = true;
                                        pending_has_new = true;
                                    }
                                }
                                if let Some((_, vm, wmi, weid)) =
                                    world.resolve_pov_viewmodel_ex(pov_eid, obs_in_eye_target)
                                {
                                    let actor_team = world
                                        .players
                                        .get(actor_eid as usize)
                                        .map(|p| if p.team == 3 { 3u8 } else { 2u8 })
                                        .unwrap_or(2u8);
                                    let vm_cosmetic_id = if weid < world.weapons.len() {
                                        let w = &world.weapons[weid];
                                        let tm_bit = 1u8 << (actor_team - 2);
                                        let ce = &mut weapon_cos_cache[weid];
                                        if ce.0 == w.cosmetic_gen
                                            && (ce.1 == 0
                                                || wmi == 0
                                                || (ce.2 == wmi && (ce.3 & tm_bit) != 0))
                                        {
                                            ce.1
                                        } else if let Some(spec) = WeaponCosmeticSpec::from_weapon(w)
                                        {
                                            let cid = if ce.0 == w.cosmetic_gen {
                                                ce.1
                                            } else if let Some(&id) =
                                                weapon_cosmetic_intern.get(&spec)
                                            {
                                                id
                                            } else if weapon_cosmetics.len() < u16::MAX as usize {
                                                let id = weapon_cosmetics.len() as u16;
                                                weapon_cosmetics.push(spec);
                                                weapon_cosmetic_intern.insert(spec, id);
                                                id
                                            } else {
                                                0
                                            };
                                            if ce.0 != w.cosmetic_gen || ce.2 != wmi {
                                                *ce = (w.cosmetic_gen, cid, wmi, 0);
                                            }
                                            if cid != 0 && wmi != 0 {
                                                ce.3 |= tm_bit;
                                                if weapon_cosmetic_used_seen
                                                    .insert((cid, wmi, actor_team), ())
                                                    .is_none()
                                                {
                                                    used_models.weapon_cosmetics.push((
                                                        cid,
                                                        wmi,
                                                        actor_team,
                                                        spec,
                                                    ));
                                                    pending_batch.weapon_cosmetics.push((
                                                        cid,
                                                        wmi,
                                                        actor_team,
                                                        spec,
                                                    ));
                                                    pending_has_new = true;
                                                }
                                            }
                                            cid
                                        } else {
                                            *ce = (w.cosmetic_gen, 0, wmi, 0x3);
                                            0
                                        }
                                    } else {
                                        0
                                    };
                                    if vm.last_muzzle_tick == tick {
                                        let mut style =
                                            world.weapon_muzzle_style_from_ehandle(vm.weapon_ehandle);
                                        let mut tr_style =
                                            world.weapon_tracer_style_from_ehandle(vm.weapon_ehandle);
                                        if let Some(pp) = world.players.get(actor_eid as usize) {
                                            if style == MuzzleFlashStyle::None {
                                                style = world.weapon_muzzle_style_from_ehandle(
                                                    pp.active_weapon_ehandle,
                                                );
                                            }
                                            if tr_style == BulletTracerStyle::None {
                                                tr_style = world.weapon_tracer_style_from_ehandle(
                                                    pp.active_weapon_ehandle,
                                                );
                                            }
                                            if !is_stv
                                                && pov_alive
                                                && tr_style != BulletTracerStyle::None
                                                && tr_style != BulletTracerStyle::Minigun
                                            {
                                                let eye_orig = if pov_origin != [0.0; 3] {
                                                    pov_origin
                                                } else {
                                                    [
                                                        pp.origin[0],
                                                        pp.origin[1],
                                                        pp.origin[2] + pp.view_offset_z.clamp(32.0, 74.0),
                                                    ]
                                                };
                                                let (_, default_spread, _) = tr_style.firing_params();
                                                tracers.push(BulletShotEvent {
                                                    tick,
                                                    origin: eye_orig,
                                                    pitch: pov_angles[0],
                                                    yaw: pov_angles[1],
                                                    spread: default_spread,
                                                    shot_seq: 0,
                                                    entity_id: actor_eid as u8,
                                                    team: pp.team as u8,
                                                    style_u8: tr_style as u8,
                                                    seed: (tick as u8)
                                                        .wrapping_mul(37)
                                                        .wrapping_add(actor_eid as u8),
                                                    flags: if (pp.effective_cond() & (1 << 11)) != 0 { BULLET_FLAG_CRIT } else { 0 },
                                                    _pad: [0; 3],
                                                });
                                            }
                                        }
                                        if style != MuzzleFlashStyle::None {
                                            muzzle_flashes.push(MuzzleFlashEvent {
                                                tick,
                                                entity_id: actor_eid as u8,
                                                style_u8: style as u8,
                                                _pad: [0; 2],
                                            });
                                        }
                                    }
                                    vm_snap = PovViewModelSnapshot {
                                        seq_start_tick: vm.seq_start_tick,
                                        seq_change_tick: vm.seq_change_tick,
                                        playback_rate: vm.playback_rate,
                                        arms_model_index: vm.model_index,
                                        weapon_model_index: wmi,
                                        weapon_cosmetic_id: vm_cosmetic_id,
                                        sequence: vm.sequence,
                                        skin: vm.skin,
                                        visible: 1,
                                        _pad: [0; 2],
                                    };
                                } else {
                                    let wmi = world.player_weapon_model_index(actor_eid as usize);
                                    if wmi != 0 {
                                        let fallback_cid = world
                                            .players
                                            .get(actor_eid as usize)
                                            .and_then(|p| {
                                                world.weapon_state_from_ehandle(
                                                    p.active_weapon_ehandle,
                                                )
                                            })
                                            .and_then(WeaponCosmeticSpec::from_weapon)
                                            .and_then(|spec| weapon_cosmetic_intern.get(&spec).copied())
                                            .unwrap_or(0);
                                        vm_snap = PovViewModelSnapshot {
                                            seq_start_tick: tick,
                                            seq_change_tick: tick,
                                            playback_rate: 1.0,
                                            arms_model_index: 0,
                                            weapon_model_index: wmi,
                                            weapon_cosmetic_id: fallback_cid,
                                            sequence: 0,
                                            skin: 0,
                                            visible: 1,
                                            _pad: [0; 2],
                                        };
                                    }
                                }
                            }
                        }
                        if vm_snap.is_visible() {
                            if let Some(pov_eid) = pov_entity_id {
                                if !is_stv {
                                    let pe = (pov_eid as usize).min(127);
                                    let pov_is_minigun = world.players.get(pe).is_some_and(|p| {
                                        world.weapon_muzzle_style_from_ehandle(
                                            p.active_weapon_ehandle,
                                        ) == MuzzleFlashStyle::Minigun
                                    });
                                    if vm_snap.seq_start_tick != pov_last_vm_seq_start
                                        && vm_snap.seq_start_tick >= tick - 2
                                    {
                                        pov_last_vm_seq_start = vm_snap.seq_start_tick;
                                        if !pov_is_minigun && tick - pov_weapon_switch_tick > 12 {
                                            if tick - pov_last_in_attack_tick <= 6
                                                && tick - last_atk1_tick[pe] >= 4
                                                && (tick - last_atk2_tick[pe]).abs() > 6
                                            {
                                                last_atk1_tick[pe] = tick;
                                                anim_events.push(PlayerAnimEvent {
                                                    tick,
                                                    data: 0,
                                                    entity_id: pe as u8,
                                                    kind_u8: PlayerAnimEventKind::AttackPrimary as u8,
                                                });
                                            } else if tick - pov_last_in_attack2_tick <= 6
                                                && tick - last_atk2_tick[pe] >= 4
                                            {
                                                last_atk2_tick[pe] = tick;
                                                anim_events.push(PlayerAnimEvent {
                                                    tick,
                                                    data: 0,
                                                    entity_id: pe as u8,
                                                    kind_u8: PlayerAnimEventKind::AttackSecondary as u8,
                                                });
                                            }
                                        }
                                    } else if !pov_is_minigun
                                        && tick - pov_last_in_attack_tick <= 2
                                        && tick - pov_weapon_switch_tick > 12
                                        && tick - last_atk1_tick[pe] >= 12
                                    {
                                        // Continuous POV fire (Pyro Flamethrower looping VM;
                                        // Heavy Minigun is driven directly from `m_iWeaponState` above)
                                        let pov_cls = world
                                            .players
                                            .get(pe)
                                            .map(|p| p.class_id)
                                            .unwrap_or(0);
                                        if pov_cls == 7 {
                                            last_atk1_tick[pe] = tick;
                                            anim_events.push(PlayerAnimEvent {
                                                tick,
                                                data: 0,
                                                entity_id: pe as u8,
                                                kind_u8: PlayerAnimEventKind::AttackPrimary as u8,
                                            });
                                        }
                                    }
                                }
                            }
                            if vm_snap.weapon_model_index != 0
                                && bit8192_test_and_set(&mut weapon_seen, vm_snap.weapon_model_index)
                            {
                                used_models.weapons.push(vm_snap.weapon_model_index);
                                pending_batch.weapons.push(vm_snap.weapon_model_index);
                                pending_has_new = true;
                            }
                            if vm_snap.arms_model_index != 0
                                && (vm_snap.arms_model_index, vm_snap.sequence) != last_vm_arm_seq
                            {
                                last_vm_arm_seq = (vm_snap.arms_model_index, vm_snap.sequence);
                                if let Some((_, seqs)) = used_models
                                    .vm_seqs_by_arm_mi
                                    .iter_mut()
                                    .find(|(mi, _)| *mi == vm_snap.arms_model_index)
                                {
                                    if !seqs.contains(&vm_snap.sequence) {
                                        seqs.push(vm_snap.sequence);
                                        pending_batch
                                            .vm_seqs
                                            .push((vm_snap.arms_model_index, vm_snap.sequence));
                                        pending_has_new = true;
                                    }
                                } else {
                                    used_models
                                        .vm_seqs_by_arm_mi
                                        .push((vm_snap.arms_model_index, vec![vm_snap.sequence]));
                                    pending_batch
                                        .vm_seqs
                                        .push((vm_snap.arms_model_index, vm_snap.sequence));
                                    pending_has_new = true;
                                }
                            }
                        }

                        // Drain exact weapon `m_nMuzzleFlashParity` shot events recorded this tick
                        if !world.fired_weapons.is_empty() {
                            for &(weid, style) in &world.fired_weapons {
                                let w = &world.weapons[weid as usize];
                                let mut owner = w.owner_entity as usize;
                                if owner == 0 || owner >= 128 {
                                    owner = 0;
                                    for peid in iter_u128_ones(world.active_players) {
                                        if (world.players[peid].active_weapon_ehandle & 0x7FF) as u16
                                            == weid
                                        {
                                            owner = peid;
                                            break;
                                        }
                                    }
                                }
                                if owner >= 1 && owner < 128 && world.players[owner].life_state == 0 {
                                    muzzle_flashes.push(MuzzleFlashEvent {
                                        tick,
                                        entity_id: owner as u8,
                                        style_u8: style as u8,
                                        _pad: [0; 2],
                                    });
                                    // Synthesize POV hitscan tracers (since CTEFireBullets excludes local POV client!)
                                    if !is_stv
                                        && Some(owner as u16) == pov_entity_id
                                        && w.tracer_style != BulletTracerStyle::None
                                        && w.tracer_style != BulletTracerStyle::Minigun
                                    {
                                        let pp = &world.players[owner];
                                        let eye_orig = if pov_origin != [0.0; 3] {
                                            pov_origin
                                        } else {
                                            [
                                                pp.origin[0],
                                                pp.origin[1],
                                                pp.origin[2] + pp.view_offset_z.clamp(32.0, 74.0),
                                            ]
                                        };
                                        let (_, default_spread, _) = w.tracer_style.firing_params();
                                        tracers.push(BulletShotEvent {
                                            tick,
                                            origin: eye_orig,
                                            pitch: pov_angles[0],
                                            yaw: pov_angles[1],
                                            spread: default_spread,
                                            shot_seq: 0,
                                            entity_id: owner as u8,
                                            team: pp.team as u8,
                                            style_u8: w.tracer_style as u8,
                                            seed: (tick as u8)
                                                .wrapping_mul(37)
                                                .wrapping_add(owner as u8),
                                            flags: if (pp.player_cond & (1 << 11)) != 0 { BULLET_FLAG_CRIT } else { 0 },
                                            _pad: [0; 3],
                                        });
                                    }
                                }
                            }
                            world.fired_weapons.clear();
                        }
                        if !world.spawned_ragdolls.is_empty() {
                            for rs in world.spawned_ragdolls.drain(..) {
                                // Deduplicate RTT re-transmissions of the same `CTFRagdoll` across
                                // consecutive delta frames so deaths spawn once at their true tick.
                                let is_dup = ragdolls
                                    .iter()
                                    .rev()
                                    .take_while(|p| tick - p.tick <= 66)
                                    .any(|p| {
                                        let dx = p.origin[0] - rs.origin[0];
                                        let dy = p.origin[1] - rs.origin[1];
                                        let dz = p.origin[2] - rs.origin[2];
                                        p.player_id == rs.player_index
                                            && p.class_id == rs.class_id
                                            && p.team == rs.team
                                            && dx * dx + dy * dy + dz * dz <= 16.0
                                    });
                                if is_dup {
                                    continue;
                                }
                                let yaw = world
                                    .players
                                    .get(rs.player_index as usize)
                                    .map(|p| p.eye_yaw)
                                    .unwrap_or(0.0);
                                let flags = (rs.burning as u8)
                                    | ((rs.gold as u8) << 1)
                                    | ((rs.ice as u8) << 2)
                                    | ((rs.on_ground as u8) << 3)
                                    | ((rs.gib as u8) << 4)
                                    | ((rs.become_ash as u8) << 5);
                                ragdolls.push(RagdollEvent {
                                    tick,
                                    origin: rs.origin,
                                    force: rs.force,
                                    vel: rs.vel,
                                    yaw,
                                    head_scale: rs.head_scale,
                                    hand_scale: rs.hand_scale,
                                    force_bone: rs.force_bone,
                                    player_id: rs.player_index,
                                    class_id: rs.class_id,
                                    team: rs.team,
                                    damage_custom: rs.damage_custom,
                                    flags,
                                    _pad: 0,
                                });
                            }
                        }

                        // Stream newly discovered models to `ClassModelPack` incrementally while parsing!
                        if (pending_has_new || st.dynamic_models_rev != sent_dynamic_rev)
                            && !st.model_precache.is_empty()
                            && (sent_precache_len == 0
                                || ticks.len() <= 32
                                || (ticks.len() & 511) == 0)
                        {
                            if st.model_precache.len() > sent_precache_len {
                                pending_batch.model_precache = Some(st.model_precache.clone());
                                sent_precache_len = st.model_precache.len();
                            }
                            if st.dynamic_models_rev != sent_dynamic_rev {
                                pending_batch.dynamic_models = Some(st.dynamic_models.clone());
                                sent_dynamic_rev = st.dynamic_models_rev;
                            }
                            on_batch(std::mem::take(&mut pending_batch));
                            pending_has_new = false;
                        }

                        if world.objective_dirty && world.objective_resource.valid {
                            world.objective_dirty = false;
                            let obj = world.objective_resource;
                            if objective_ticks.last() == Some(&tick) {
                                *objective_states.last_mut().unwrap() = obj;
                            } else if objective_states.last() != Some(&obj) {
                                objective_ticks.push(tick);
                                objective_states.push(obj);
                            }
                        }

                        if world.match_hud_dirty && world.match_hud.valid {
                            world.match_hud_dirty = false;
                            let mut mh = world.match_hud;
                            if world.server_tick > 0 {
                                mh.server_tick_offset = world.server_tick - tick;
                            }
                            if match_hud_ticks.last() == Some(&tick) {
                                *match_hud_states.last_mut().unwrap() = mh;
                            } else if match_hud_states.last() != Some(&mh) {
                                match_hud_ticks.push(tick);
                                match_hud_states.push(mh);
                            }
                        }

                        let pov_hud_idx = if let Some(pe) = pov_entity_id {
                            let hud = world.snapshot_pov_hud(pe as usize, tick, tick_interval);
                            if pov_hud_states.last() == Some(&hud) {
                                (pov_hud_states.len() - 1) as u32
                            } else {
                                let idx = pov_hud_states.len() as u32;
                                pov_hud_states.push(hud);
                                idx
                            }
                        } else {
                            0
                        };

                        if let Some(last) = ticks.last_mut() {
                            if last.tick == tick {
                                *last = TimelineTick {
                                    tick,
                                    pov_origin,
                                    pov_angles,
                                    pov_punch,
                                    pov_obs_vz: cur_obs_pov_vz,
                                    proj_start,
                                    proj_len,
                                    wearable_start,
                                    wearable_len,
                                    beam_start,
                                    beam_len,
                                    pov_obs_mode,
                                    pov_obs_target,
                                    pov_hud_idx,
                                    vm: vm_snap,
                                };
                                if let Some(last_vz) = obs_pov_vz.last_mut() {
                                    *last_vz = cur_obs_pov_vz;
                                }
                                if let Some(last_srv) = demo_srv_ticks.last_mut() {
                                    *last_srv = (tick, world.server_tick);
                                }
                                continue;
                            }
                        }

                        ticks.push(TimelineTick {
                            tick,
                            pov_origin,
                            pov_angles,
                            pov_punch,
                            pov_obs_vz: cur_obs_pov_vz,
                            proj_start,
                            proj_len,
                            wearable_start,
                            wearable_len,
                            beam_start,
                            beam_len,
                            pov_obs_mode,
                            pov_obs_target,
                            pov_hud_idx,
                            vm: vm_snap,
                        });
                        obs_pov_vz.push(cur_obs_pov_vz);
                        demo_srv_ticks.push((tick, world.server_tick));
                    } else {
                        if !world.fired_weapons.is_empty() {
                            world.fired_weapons.clear();
                        }
                        if !world.spawned_ragdolls.is_empty() {
                            world.spawned_ragdolls.clear();
                        }
                    }
                }
                _ => {}
            }
        }

        crate::prof::mark("tl.frame_loop", t_loop);
        drop(_tl_pin);
        let t_post = std::time::Instant::now();
        // Flush any final incremental batch of discovered models & notify callers before smoothing!
        if pending_has_new
            || st.model_precache.len() > sent_precache_len
            || st.dynamic_models_rev != sent_dynamic_rev
        {
            if st.model_precache.len() > sent_precache_len {
                pending_batch.model_precache = Some(st.model_precache.clone());
            }
            if st.dynamic_models_rev != sent_dynamic_rev {
                pending_batch.dynamic_models = Some(st.dynamic_models.clone());
            }
            if !pending_batch.is_empty() {
                on_batch(std::mem::take(&mut pending_batch));
            }
        }
        drop(on_batch);
        if let Some(cb) = on_models_ready {
            cb(
                st.model_precache.clone(),
                st.dynamic_models.clone(),
                used_models.clone(),
            );
        }
        on_stream_done();

        let (_total_kills, _player_stats, all_highlights, all_clips) =
            tracker.finish(pov_entity_id, &st);
        let mut pov_userids: Vec<u16> = if let Some(pov_eid) = pov_entity_id {
            st.players_by_userid
                .iter()
                .filter(|(_, info)| info.entity_id == pov_eid)
                .map(|(&uid, _)| uid)
                .collect()
        } else {
            Vec::new()
        };
        pov_userids.sort_unstable();
        pov_userids.dedup();
        let (highlights, clips) = if pov_only_highlights && pov_entity_id.is_some() {
            Self::filter_highlights_pov(&all_highlights, &pov_userids)
        } else {
            (all_highlights.clone(), all_clips)
        };
        crate::prof::mark("tl.tracker_finish", t_post);

        let mut player_names = vec![String::new(); 128];
        for (eid, info) in &st.players_by_entity {
            if (*eid as usize) < player_names.len() {
                player_names[*eid as usize] = info.name.clone();
            }
        }

        // Back-fill any unknown killfeed team colors (for players killed outside POV PVS)
        // using teams tracked inline during the frame loop (zero 3M-entry rescan!).
        for k in &mut kills {
            if k.attacker_team == 0 && (k.attacker_entity as usize) < known_team.len() {
                k.attacker_team = known_team[k.attacker_entity as usize];
            }
            if k.assister_team == 0 && (k.assister_entity as usize) < known_team.len() {
                k.assister_team = known_team[k.assister_entity as usize];
            }
            if k.victim_team == 0 && (k.victim_entity as usize) < known_team.len() {
                k.victim_team = known_team[k.victim_entity as usize];
            }
            // In TF2, non-suicide kills are almost always cross-team; infer missing opponent team!
            if k.attacker_entity != 0 && k.victim_entity != 0 && k.attacker_entity != k.victim_entity {
                if k.attacker_team == 0 && (k.victim_team == 2 || k.victim_team == 3) {
                    k.attacker_team = if k.victim_team == 2 { 3 } else { 2 };
                } else if k.victim_team == 0 && (k.attacker_team == 2 || k.attacker_team == 3) {
                    k.victim_team = if k.attacker_team == 2 { 3 } else { 2 };
                }
            }
        }
        for fe in &mut feed_events {
            if fe.killer_team == 0 && (fe.killer_entity as usize) < known_team.len() {
                fe.killer_team = known_team[fe.killer_entity as usize];
            }
            if fe.assister_team == 0 && (fe.assister_entity as usize) < known_team.len() {
                fe.assister_team = known_team[fe.assister_entity as usize];
            }
            if fe.victim_team == 0 && (fe.victim_entity as usize) < known_team.len() {
                fe.victim_team = known_team[fe.victim_entity as usize];
            }
            if matches!(fe.kind, HudFeedKind::Kill | HudFeedKind::ObjectDestroyed | HudFeedKind::Domination | HudFeedKind::Revenge)
                && fe.killer_entity != 0
                && fe.victim_entity != 0
                && fe.killer_entity != fe.victim_entity
            {
                if fe.killer_team == 0 && (fe.victim_team == 2 || fe.victim_team == 3) {
                    fe.killer_team = if fe.victim_team == 2 { 3 } else { 2 };
                } else if fe.victim_team == 0 && (fe.killer_team == 2 || fe.killer_team == 3) {
                    fe.victim_team = if fe.killer_team == 2 { 3 } else { 2 };
                }
            }
            if fe.assister_team == 0 && fe.assister_entity != 0 {
                fe.assister_team = fe.killer_team;
            }
        }
        let _ = ClassKind::Other;

        let mut prop_tracks: Vec<DynamicPropTrack> = prop_tracks
            .into_iter()
            .map(|(entity_id, ticks, states)| {
                let min_tick = ticks.first().copied().unwrap_or(i32::MAX);
                let max_tick = match states.last() {
                    Some(s) if s.present == 0 => {
                        ticks.last().copied().unwrap_or(i32::MIN).saturating_sub(1)
                    }
                    Some(_) => i32::MAX,
                    None => i32::MIN,
                };
                DynamicPropTrack {
                    entity_id,
                    min_tick,
                    max_tick,
                    ticks: ticks.into(),
                    states: states.into(),
                }
            })
            .collect();
        prop_tracks.sort_unstable_by_key(|tr| tr.entity_id);

        // Compact per-entity player tracks (flush remaining micro-batches; already sorted by ascending entity_id!)
        let mut player_tracks: Vec<PlayerTrack> = Vec::with_capacity(32);
        let mut track_sim_ticks: Vec<Vec<i32>> = Vec::with_capacity(32);
        for (eid, tb) in p_builders.iter_mut().enumerate().skip(1) {
            tb.flush_ticks();
            if tb.samples.is_empty() {
                continue;
            }
            let ticks_v = std::mem::take(&mut tb.ticks);
            let samples_v = std::mem::take(&mut tb.samples);
            let sims_v = std::mem::take(&mut tb.sim_ticks);
            let min_tick = *ticks_v.first().unwrap();
            let max_tick = *ticks_v.last().unwrap();
            player_tracks.push(PlayerTrack {
                entity_id: eid as u8,
                min_tick,
                max_tick,
                ticks: ticks_v.into(),
                samples: samples_v.into(),
                sim_lead: crate::cache::PodBuf::new(),
                burn_runs: crate::cache::PodBuf::new(),
            });
            track_sim_ticks.push(sims_v);
        }

        // In-place parallel per-entity PCHIP trajectory smooth + TF2 jump/airwalk finalization!
        // Zero count pass, zero gather allocation, zero scatter pass!
        let t_smooth = std::time::Instant::now();
        smooth_and_finalize_player_tracks(
            &mut player_tracks,
            &track_sim_ticks,
            &demo_srv_ticks,
            &mut anim_events,
            tick_interval,
        );
        drop(track_sim_ticks);
        drop(demo_srv_ticks);
        finalize_spectator_pov_camera(&mut ticks, &player_tracks, &obs_pov_vz, tick_interval);
        drop(obs_pov_vz);
        if !is_stv {
            finalize_pov_predicted_zoom(
                &mut ticks,
                &mut pov_hud_states,
                &mut player_tracks,
                pov_entity_id,
                &pov_in_attack2_edges,
                tick_interval,
            );
        }
        finalize_projectile_directions(&ticks, &mut projectiles_flat, &proj_meta);
        drop(proj_meta);
        crate::prof::mark("tl.smooth_and_jumps", t_smooth);

        let pov_bob_keys = compute_pov_viewmodel_bob_track(
            &ticks,
            &player_tracks,
            pov_entity_id,
            tick_interval,
        );

        explosions.sort_by_key(|e| e.tick);
        blood_events.sort_by_key(|e| e.tick);
        ragdolls.sort_by_key(|e| e.tick);
        damage_numbers.sort_by_key(|e| e.tick);
        airblasts.sort_by_key(|e| e.tick);

        // Sort & deduplicate muzzle flash events (collapses simultaneous Weapon MF_PARITY,
        // ViewModel MF_PARITY, and CTEFireBullets for the same shot into one exact burst!).
        muzzle_flashes.sort_by_key(|e| (e.tick, e.entity_id));
        if muzzle_flashes.len() > 1 {
            let mut last_by_ent = [i32::MIN / 2; 128];
            let mut write = 0usize;
            for read in 0..muzzle_flashes.len() {
                let ev = muzzle_flashes[read];
                let ei = (ev.entity_id as usize).min(127);
                if ev.tick - last_by_ent[ei] <= 2 {
                    continue;
                }
                last_by_ent[ei] = ev.tick;
                muzzle_flashes[write] = ev;
                write += 1;
            }
            muzzle_flashes.truncate(write);
        }

        // Sort & deduplicate hitscan bullet shot events: exact `CTEFireBullets` (`from_te = true`)
        // always takes priority over synthesized POV shots on the same tick; back-fill team & random crits,
        // and assign deterministic global `shot_seq` matching Valve's `static int tracerCount`!
        tracers.sort_by_key(|e| (e.tick, e.entity_id, !e.from_te()));
        if !tracers.is_empty() {
            pov_crit_hurt_ticks.sort_unstable();
            let mut last_by_ent = [i32::MIN / 2; 128];
            let mut write = 0usize;
            let mut global_pellet_seq = 0u32;
            for read in 0..tracers.len() {
                let mut ev = tracers[read];
                let ei = (ev.entity_id as usize).min(127);
                if !ev.from_te() && ev.tick - last_by_ent[ei] <= 2 {
                    continue;
                }
                last_by_ent[ei] = ev.tick;
                if ev.team == 0 {
                    ev.team = known_team[ei];
                }
                if !ev.from_te() && !ev.is_crit() && !pov_crit_hurt_ticks.is_empty() {
                    let i = pov_crit_hurt_ticks.partition_point(|&t| t < ev.tick);
                    if let Some(&ht) = pov_crit_hurt_ticks.get(i) {
                        if ht <= ev.tick + 2 {
                            ev.flags |= BULLET_FLAG_CRIT;
                        }
                    }
                }
                ev.shot_seq = global_pellet_seq;
                global_pellet_seq =
                    global_pellet_seq.wrapping_add(ev.style().firing_params().0.max(1) as u32);
                tracers[write] = ev;
                write += 1;
            }
            tracers.truncate(write);
        }
        sniper_rails.sort_by_key(|e| e.tick);
        sounds.sort_by_key(|e| e.tick);

        let mut player_track_by_eid = [u16::MAX; 128];
        for (ti, tr) in player_tracks.iter().enumerate() {
            let eid = tr.entity_id as usize;
            if eid < 128 {
                player_track_by_eid[eid] = ti as u16;
            }
        }

        let packed_hud: Vec<PackedPovHud> = pov_hud_states
            .into_iter()
            .map(PackedPovHud::from_snap)
            .collect();
        let packed_projs: Vec<PackedProjectile> = projectiles_flat
            .into_iter()
            .map(PackedProjectile::from_snap)
            .collect();
        Ok(Self {
            header,
            tick_interval,
            is_stv,
            pov_entity_id,
            pov_userids,
            player_names,
            model_precache: st.model_precache,
            dynamic_models: st.dynamic_models,
            materials: st.materials,
            sound_precache: st.sound_precache,
            sounds: sounds.into(),
            ticks: ticks.into(),
            pov_hud_states: packed_hud.into(),
            pov_bob_keys: pov_bob_keys.into(),
            player_tracks,
            player_track_by_eid,
            projectiles_flat: packed_projs.into(),
            prop_tracks,
            observed_prop_seeds: observed_prop_seeds.into(),
            objective_ticks,
            objective_states,
            match_hud_ticks,
            match_hud_states,
            wearables_flat: wearables_flat.into(),
            medibeams_flat: medibeams_flat.into(),
            explosions: explosions.into(),
            blood_events: blood_events.into(),
            ragdolls: ragdolls.into(),
            damage_numbers: damage_numbers.into(),
            airblasts: airblasts.into(),
            muzzle_flashes: muzzle_flashes.into(),
            tracers: tracers.into(),
            sniper_rails: sniper_rails.into(),
            kills,
            feed_events,
            damage_indicators: damage_indicators.into(),
            weapon_cosmetics: weapon_cosmetics.into(),
            pov_cp_touch: pov_cp_touch.into(),
            anim_events: anim_events.into(),
            all_highlights,
            highlights,
            clips,
            used_models,
        })
    }

    pub fn min_tick(&self) -> i32 {
        self.ticks.first().map(|t| t.tick).unwrap_or(0)
    }

    pub fn max_tick(&self) -> i32 {
        self.ticks.last().map(|t| t.tick).unwrap_or(0)
    }

    pub fn duration_secs(&self) -> f64 {
        (self.max_tick() - self.min_tick()).max(0) as f64 * self.tick_interval as f64
    }

    /// Instant O(log N) lookup + smooth sub-tick linear/angular interpolation into `out`
    /// with zero entity interpolation delay (`cl_interp = 0`).
    pub fn sample_into(&self, tick_f: f64, out: &mut SampledFrame) {
        self.sample_into_with_interp(tick_f, 0.0, out);
    }

    /// Instant O(log N) lookup + smooth sub-tick linear/angular interpolation into `out`,
    /// optionally emulating Source's `cl_interp` split clock (`C_BaseEntity::Interpolate`):
    /// - POV camera (alive first-person), local POV player, POV viewmodel, HUD timers, killfeed,
    ///   and objectives sample at `tick_f`.
    /// - Remote players, projectiles, dynamic props, remote wearables, medibeams, and spectated
    ///   `OBS_MODE_IN_EYE` / `OBS_MODE_CHASE` target cameras sample at
    ///   `entity_tick_f = tick_f - entity_interp_secs / tick_interval`.
    pub fn sample_into_with_interp(
        &self,
        tick_f: f64,
        entity_interp_secs: f32,
        out: &mut SampledFrame,
    ) {
        out.players.clear();
        out.player_ticks_f.clear();
        out.projectiles.clear();
        out.dynamic_props.clear();
        out.wearables.clear();
        out.medibeams.clear();
        out.objective = None;
        out.match_hud = None;
        out.pov_hud = PovHudSnapshot::default();
        out.pov_viewmodel = PovViewModelSnapshot::default();
        out.pov_bob = PovViewModelBob::default();
        if self.ticks.is_empty() {
            return;
        }
        let min_t = self.min_tick() as f64;
        let max_t = self.max_tick() as f64;
        let clamped = tick_f.clamp(min_t, max_t);
        out.tick_f = clamped;
        let target = clamped.floor() as i32;
        out.tick = target;

        let n_ticks = self.ticks.len();
        let bracket = |ticks: &[TimelineTick], t_f: f64, cursor: &mut usize| -> (usize, f32) {
            let tgt = t_f.floor() as i32;
            let mut i = *cursor;
            if i < n_ticks
                && ticks[i].tick <= tgt
                && (i + 1 >= n_ticks || ticks[i + 1].tick > tgt)
            {
                // Sequential same-tick hit (common during sub-tick interpolation & pause)
            } else if i + 1 < n_ticks
                && ticks[i + 1].tick <= tgt
                && (i + 2 >= n_ticks || ticks[i + 2].tick > tgt)
            {
                i += 1;
            } else {
                i = match ticks.binary_search_by_key(&tgt, |t| t.tick) {
                    Ok(pos) => pos,
                    Err(pos) => pos.saturating_sub(1),
                };
            }
            *cursor = i;
            let ta = ticks[i].tick;
            let tb = ticks.get(i + 1).map_or(ta, |t| t.tick);
            let span = (tb - ta) as f64;
            let al = if span > 0.0 && span <= 16.0 {
                ((t_f - ta as f64) / span).clamp(0.0, 1.0) as f32
            } else {
                0.0
            };
            (i, al)
        };

        let (idx, alpha) = bracket(&self.ticks, clamped, &mut out.cursor_tick_idx);
        let a = &self.ticks[idx];
        let b = self.ticks.get(idx + 1).unwrap_or(a);

        let use_interp = entity_interp_secs > 1e-6;
        let tick_dt = self.tick_interval.max(0.001) as f64;
        // Exact Valve `C_BaseEntity::GetInterpolationAmount` (`c_baseentity.cpp:5901`):
        //   TICKS_TO_TIME( TIME_TO_TICKS( GetClientInterpAmount() ) + serverTickMultiple )
        let base_interp_ticks = if use_interp {
            (0.5 + (entity_interp_secs as f64) / tick_dt).floor() + 1.0
        } else {
            0.0
        };
        let (entity_clamped, e_idx, e_alpha) = if use_interp {
            let ec = (clamped - base_interp_ticks).clamp(min_t, max_t);
            let (ei, eal) = bracket(&self.ticks, ec, &mut out.cursor_entity_tick_idx);
            (ec, ei, eal)
        } else {
            out.cursor_entity_tick_idx = idx;
            (clamped, idx, alpha)
        };
        out.entity_tick_f = entity_clamped;
        let ea = &self.ticks[e_idx];
        let eb = self.ticks.get(e_idx + 1).unwrap_or(ea);

        let track_sim_lead = |tr: &PlayerTrack, ref_tick: i32, cursor: &mut usize| -> f64 {
            let n = tr.ticks.len();
            if tr.sim_lead.is_empty() || n == 0 {
                return 0.0;
            }
            let mut c = *cursor;
            if c < n && tr.ticks[c] <= ref_tick && (c + 1 >= n || tr.ticks[c + 1] > ref_tick) {
                // sequential hit
            } else if c + 1 < n
                && tr.ticks[c + 1] <= ref_tick
                && (c + 2 >= n || tr.ticks[c + 2] > ref_tick)
            {
                c += 1;
            } else {
                c = tr.ticks.partition_point(|&t| t <= ref_tick).saturating_sub(1);
            }
            *cursor = c;
            let li = c.min(tr.sim_lead.len() - 1);
            tr.sim_lead[li].max(0) as f64
        };

        // Guard against camera teleport or observer mode/target switch interpolation.
        // Alive POV (`mode == 0`) uses the un-delayed `cmd_info` clock (`clamped`); spectated
        // `OBS_MODE_IN_EYE` (4) / `OBS_MODE_CHASE` (5) cameras are re-anchored right below to the
        // target's already `cl_interp` + `sim_lead`-sampled pose in `out.players` (even if the
        // spectator just switched observer modes within the interpolation window!).
        out.pov_obs_mode = a.pov_obs_mode;
        out.pov_obs_target = a.pov_obs_target;
        if a.pov_obs_mode == b.pov_obs_mode
            && a.pov_obs_target == b.pov_obs_target
            && dist3_sq(a.pov_origin, b.pov_origin) < 256.0 * 256.0
        {
            out.pov_origin = lerp3(a.pov_origin, b.pov_origin, alpha);
            out.pov_angles = [
                lerp_angle(a.pov_angles[0], b.pov_angles[0], alpha),
                lerp_angle(a.pov_angles[1], b.pov_angles[1], alpha),
                lerp_angle(a.pov_angles[2], b.pov_angles[2], alpha),
            ];
        } else {
            out.pov_origin = a.pov_origin;
            out.pov_angles = a.pov_angles;
        }

        let mut pov_speed_a = 0.0f32;
        let mut pov_speed_b = 0.0f32;
        // Bridge brief PVS-seam / areaportal blinks (~0.55s) smoothly without creating statues
        // for players who are genuinely out of PVS long-term.
        let max_bridge_ticks = ((0.55 / self.tick_interval.max(0.005)).round() as i32).clamp(16, 48);
        if out.cursor_player_idx.len() < self.player_tracks.len() {
            out.cursor_player_idx.resize(self.player_tracks.len(), 0);
        }
        if out.cursor_player_lead_idx.len() < self.player_tracks.len() {
            out.cursor_player_lead_idx.resize(self.player_tracks.len(), 0);
        }
        for (ti, track) in self.player_tracks.iter().enumerate() {
            let is_pov_track = match self.pov_entity_id {
                Some(pe) => track.entity_id as u16 == pe,
                None => track.samples.first().is_some_and(|s| s.is_pov()),
            };
            let (ta_tick, tb_tick, t_clamped, t_alpha) = if !use_interp || is_pov_track {
                (a.tick, b.tick, clamped, alpha)
            } else {
                let lead = track_sim_lead(track, a.tick, &mut out.cursor_player_lead_idx[ti]);
                let pc = (clamped - base_interp_ticks - lead).clamp(min_t, max_t);
                let pf = pc.floor() as i32;
                let pfrac = (pc - pf as f64).clamp(0.0, 1.0) as f32;
                (pf, pf + 1, pc, pfrac)
            };
            if ta_tick < track.min_tick || ta_tick > track.max_tick {
                continue;
            }
            let n = track.ticks.len();
            let c = out.cursor_player_idx[ti];
            let (ia, exact_hit) = if c < n && track.ticks[c] == ta_tick {
                (c, true)
            } else if c + 1 < n && track.ticks[c + 1] == ta_tick {
                out.cursor_player_idx[ti] = c + 1;
                (c + 1, true)
            } else if c + 1 < n && track.ticks[c] < ta_tick && ta_tick < track.ticks[c + 1] {
                (c, false)
            } else {
                match track.ticks.binary_search(&ta_tick) {
                    Ok(i) => {
                        out.cursor_player_idx[ti] = i;
                        (i, true)
                    }
                    Err(ib) => {
                        if ib == 0 || ib >= n {
                            continue;
                        }
                        out.cursor_player_idx[ti] = ib - 1;
                        (ib - 1, false)
                    }
                }
            };
            let sa = track.samples[ia];
            if exact_hit {
                let mut snap = sa;
                if sa.is_pov() && sa.is_alive() {
                    pov_speed_a = (sa.vel[0] * sa.vel[0] + sa.vel[1] * sa.vel[1]).sqrt();
                }
                if t_alpha > 0.0 && tb_tick > ta_tick {
                    if track.ticks.get(ia + 1) == Some(&tb_tick) {
                        let sb = track.samples[ia + 1];
                        if sb.is_pov() && sb.is_alive() {
                            pov_speed_b = (sb.vel[0] * sb.vel[0] + sb.vel[1] * sb.vel[1]).sqrt();
                        }
                        if dist3_sq(sa.origin, sb.origin) < 192.0 * 192.0 {
                            snap.origin = lerp3(sa.origin, sb.origin, t_alpha);
                            snap.vel = lerp3(sa.vel, sb.vel, t_alpha);
                            snap.pitch = lerp_angle(sa.pitch, sb.pitch, t_alpha);
                            snap.yaw = lerp_angle(sa.yaw, sb.yaw, t_alpha);
                            snap.invis_pct = (sa.invis_pct as f32
                                + (sb.invis_pct as f32 - sa.invis_pct as f32) * t_alpha)
                                .round()
                                .clamp(0.0, 255.0) as u8;
                        }
                    } else if let Some(&tb) = track.ticks.get(ia + 1) {
                        // Entering a brief PVS blink right after `ta_tick`: keep C0-continuous
                        // motion from `ta_tick` toward `tb` instead of stalling for 1 tick!
                        let ta = track.ticks[ia];
                        let gap_ticks = tb - ta;
                        if gap_ticks > 0 && gap_ticks <= max_bridge_ticks && !sa.is_pov() {
                            let sb = track.samples[ia + 1];
                            if let Some(bridged) = bridge_pvs_blink_player(
                                sa,
                                sb,
                                ta,
                                tb,
                                t_clamped,
                                self.tick_interval,
                            ) {
                                snap = bridged;
                            }
                        }
                    }
                }
                out.players.push(snap);
                out.player_ticks_f.push(t_clamped);
            } else if ia + 1 < n {
                let ta = track.ticks[ia];
                let tb = track.ticks[ia + 1];
                let gap_ticks = tb - ta;
                if gap_ticks > 0 && gap_ticks <= max_bridge_ticks && !sa.is_pov() {
                    let sb = track.samples[ia + 1];
                    if let Some(bridged) =
                        bridge_pvs_blink_player(sa, sb, ta, tb, t_clamped, self.tick_interval)
                    {
                        out.players.push(bridged);
                        out.player_ticks_f.push(t_clamped);
                    }
                }
            }
        }

        if use_interp && matches!(a.pov_obs_mode, 4 | 5) && a.pov_obs_target != 0 {
            if let Some(tp) = out
                .players
                .iter()
                .find(|p| p.entity_id == a.pov_obs_target && p.is_alive())
            {
                let eye_z = if a.pov_obs_mode == 5 {
                    // Exact Valve `C_BasePlayer::GetChaseCamViewOffset` (`c_baseplayer.cpp:1429`):
                    // `VEC_VIEW` (72 HU) standing / `VEC_DUCK_VIEW` (45 HU) ducking!
                    if tp.is_ducking() { 45.0 } else { 72.0 }
                } else {
                    // `OBS_MODE_IN_EYE`: preserve smooth spectator `GetViewOffset()` (`pov_obs_vz`)
                    // computed in `finalize_spectator_pov_camera` (`c_baseplayer.cpp:1754`).
                    let stand = tf2_class_view_offset_z(tp.class_id, false);
                    if a.pov_obs_vz >= 38.0 && a.pov_obs_vz <= stand + 4.0 {
                        let vz_b = if b.pov_obs_mode == a.pov_obs_mode
                            && b.pov_obs_target == a.pov_obs_target
                            && b.pov_obs_vz >= 38.0
                            && b.pov_obs_vz <= stand + 4.0
                        {
                            b.pov_obs_vz
                        } else {
                            a.pov_obs_vz
                        };
                        (a.pov_obs_vz + (vz_b - a.pov_obs_vz) * alpha).min(stand)
                    } else {
                        tf2_class_view_offset_z(tp.class_id, tp.is_ducking())
                    }
                };
                out.pov_origin = [tp.origin[0], tp.origin[1], tp.origin[2] + eye_z];
                if a.pov_obs_mode == 4 {
                    let punch = if b.pov_obs_mode == a.pov_obs_mode
                        && b.pov_obs_target == a.pov_obs_target
                    {
                        lerp3(a.pov_punch, b.pov_punch, alpha)
                    } else {
                        a.pov_punch
                    };
                    out.pov_angles = [
                        (tp.pitch + punch[0]).clamp(-89.0, 89.0),
                        wrap_angle_360(tp.yaw + punch[1]),
                        punch[2],
                    ];
                }
            }
        }

        if let Some(&key_a) = self.pov_bob_keys.get(idx) {
            let (bob_time, speed) = if alpha > 0.0 {
                let dt_sub = ((clamped - a.tick as f64) as f32) * self.tick_interval;
                let target_speed = pov_speed_a + (pov_speed_b - pov_speed_a) * alpha;
                step_tf2_viewmodel_bob(
                    key_a.bob_time as f64,
                    key_a.last_speed,
                    target_speed,
                    dt_sub,
                )
            } else {
                (key_a.bob_time as f64, key_a.last_speed)
            };
            out.pov_bob = eval_tf2_viewmodel_bob(bob_time, speed);
        }

        let lerp_proj = |sa: PackedProjectile,
                         pr_next: &[PackedProjectile],
                         t_al: f32|
         -> ProjectileSnapshot {
            let mut snap = sa.to_snap();
            if let Some(&sb) = pr_next
                .iter()
                .find(|x| x.entity_id == sa.entity_id && x.serial == sa.serial)
            {
                let dsq = dist3_sq(sa.origin, sb.origin);
                if dsq < 256.0 * 256.0 && t_al > 0.0 {
                    snap.origin = lerp3(sa.origin, sb.origin, t_al);
                    if sa.team == sb.team {
                        snap.angles = [
                            lerp_angle(sa.angles[0], sb.angles[0], t_al),
                            lerp_angle(sa.angles[1], sb.angles[1], t_al),
                            lerp_angle(sa.angles[2], sb.angles[2], t_al),
                        ];
                        let dot = sa.dir[0] * sb.dir[0]
                            + sa.dir[1] * sb.dir[1]
                            + sa.dir[2] * sb.dir[2];
                        if dot > 0.0 {
                            let d = lerp3(sa.dir, sb.dir, t_al);
                            let lsq = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                            if lsq > 1e-6 {
                                let inv = 1.0 / lsq.sqrt();
                                snap.dir = [d[0] * inv, d[1] * inv, d[2] * inv];
                            }
                        } else if t_al >= 0.5 {
                            snap.dir = sb.dir;
                        }
                    } else if t_al >= 0.5 {
                        snap.angles = sb.angles;
                        snap.dir = sb.dir;
                    }
                }
            }
            snap
        };

        let pra = &self.projectiles_flat
            [ea.proj_start as usize..ea.proj_start as usize + ea.proj_len as usize];
        let prb = &self.projectiles_flat
            [eb.proj_start as usize..eb.proj_start as usize + eb.proj_len as usize];
        for &sa in pra {
            let lead = if use_interp && sa.sim_lead > 0 {
                sa.sim_lead as f64
            } else {
                0.0
            };
            if lead > 0.0 {
                let pc = (clamped - base_interp_ticks - lead).clamp(min_t, max_t);
                let mut tmp_cur = e_idx;
                let (pi_a, p_al) = bracket(&self.ticks, pc, &mut tmp_cur);
                let pa_tick = &self.ticks[pi_a];
                let pb_tick = self.ticks.get(pi_a + 1).unwrap_or(pa_tick);
                let slice_a = &self.projectiles_flat[pa_tick.proj_start as usize
                    ..pa_tick.proj_start as usize + pa_tick.proj_len as usize];
                if let Some(&da) = slice_a
                    .iter()
                    .find(|x| x.entity_id == sa.entity_id && x.serial == sa.serial)
                {
                    let slice_b = &self.projectiles_flat[pb_tick.proj_start as usize
                        ..pb_tick.proj_start as usize + pb_tick.proj_len as usize];
                    out.projectiles.push(lerp_proj(da, slice_b, p_al));
                } else {
                    // Projectile spawned within the last `sim_lead` ticks: clamp to its earliest
                    // recorded spawn sample matching Source `CInterpolatedVar::Interpolate`.
                    let mut earliest = sa;
                    for ti in (pi_a + 1)..=e_idx {
                        let tk = &self.ticks[ti];
                        let sl = &self.projectiles_flat[tk.proj_start as usize
                            ..tk.proj_start as usize + tk.proj_len as usize];
                        if let Some(&first) = sl
                            .iter()
                            .find(|x| x.entity_id == sa.entity_id && x.serial == sa.serial)
                        {
                            earliest = first;
                            break;
                        }
                    }
                    out.projectiles.push(earliest.to_snap());
                }
            } else {
                out.projectiles.push(lerp_proj(sa, prb, e_alpha));
            }
        }

        if out.cursor_prop_idx.len() < self.prop_tracks.len() {
            out.cursor_prop_idx.resize(self.prop_tracks.len(), 0);
        }
        for (pi, tr) in self.prop_tracks.iter().enumerate() {
            if ea.tick < tr.min_tick || ea.tick > tr.max_tick {
                continue;
            }
            let n = tr.ticks.len();
            let ia = if n == 1 {
                0
            } else {
                let c = out.cursor_prop_idx[pi];
                if c < n && tr.ticks[c] <= ea.tick && (c + 1 >= n || tr.ticks[c + 1] > ea.tick) {
                    c
                } else if c + 1 < n
                    && tr.ticks[c + 1] <= ea.tick
                    && (c + 2 >= n || tr.ticks[c + 2] > ea.tick)
                {
                    out.cursor_prop_idx[pi] = c + 1;
                    c + 1
                } else {
                    let pos = tr.ticks.partition_point(|&t| t <= ea.tick);
                    if pos == 0 {
                        continue;
                    }
                    out.cursor_prop_idx[pi] = pos - 1;
                    pos - 1
                }
            };
            let Some(sa) = tr.states[ia].to_opt() else {
                continue;
            };
            let mut snap = sa;
            if e_alpha > 0.0
                && eb.tick > ea.tick
                && ia + 1 < tr.ticks.len()
                && tr.ticks[ia + 1] <= eb.tick
            {
                let mut ib = ia + 1;
                while ib + 1 < tr.ticks.len() && tr.ticks[ib + 1] <= eb.tick {
                    ib += 1;
                }
                if let Some(sb) = tr.states[ib].to_opt() {
                    if dist3_sq(sa.origin, sb.origin) < 256.0 * 256.0 {
                        snap.origin = lerp3(sa.origin, sb.origin, e_alpha);
                        snap.angles = [
                            lerp_angle(sa.angles[0], sb.angles[0], e_alpha),
                            lerp_angle(sa.angles[1], sb.angles[1], e_alpha),
                            lerp_angle(sa.angles[2], sb.angles[2], e_alpha),
                        ];
                    }
                }
            }
            // Smoothly interpolate server-driven animation cycle, pose parameters (e.g. Sentry
            // `aim_pitch`/`aim_yaw` updated every ~3-4 ticks by 20Hz `SentryThink`), and overlay
            // layers across short sparse server-update spans (<= 12 ticks / ~180ms).
            if ia + 1 < tr.ticks.len() {
                let ta = tr.ticks[ia];
                let tb = tr.ticks[ia + 1];
                let dt_prop = tb - ta;
                if dt_prop > 0 && dt_prop <= 12 {
                    if let Some(sb) = tr.states[ia + 1].to_opt() {
                        if sa.model_index == sb.model_index {
                            let t_prop =
                                ((entity_clamped - ta as f64) / dt_prop as f64).clamp(0.0, 1.0)
                                    as f32;
                            if t_prop > 0.0 {
                                if !sa.client_side_anim
                                    && !sb.client_side_anim
                                    && sa.sequence == sb.sequence
                                {
                                    snap.cycle = lerp_cycle_01(sa.cycle, sb.cycle, t_prop);
                                }
                                if sa.pose_params != sb.pose_params {
                                    for k in 0..4 {
                                        if sa.pose_params[k] != sb.pose_params[k] {
                                            if (sa.pose_loop_mask & (1 << k)) != 0 {
                                                snap.pose_params[k] = lerp_cycle_01(
                                                    sa.pose_params[k],
                                                    sb.pose_params[k],
                                                    t_prop,
                                                );
                                            } else {
                                                snap.pose_params[k] = (sa.pose_params[k]
                                                    + (sb.pose_params[k] - sa.pose_params[k])
                                                        * t_prop)
                                                    .clamp(0.0, 1.0);
                                            }
                                        }
                                    }
                                }
                                if sa.overlays != sb.overlays {
                                    for s in 0..4 {
                                        let oa = sa.overlays[s];
                                        let ob = sb.overlays[s];
                                        if oa.is_active()
                                            && ob.is_active()
                                            && oa.sequence == ob.sequence
                                        {
                                            snap.overlays[s].cycle =
                                                lerp_cycle_01(oa.cycle, ob.cycle, t_prop);
                                            snap.overlays[s].weight =
                                                (oa.weight + (ob.weight - oa.weight) * t_prop)
                                                    .clamp(0.0, 1.0);
                                        } else if oa.is_active() && !ob.is_active() {
                                            snap.overlays[s].weight =
                                                (oa.weight * (1.0 - t_prop)).clamp(0.0, 1.0);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            out.dynamic_props.push(snap);
        }

        let hud_a = self
            .pov_hud_states
            .get(a.pov_hud_idx as usize)
            .map(|h| h.to_snap())
            .unwrap_or_default();
        out.pov_hud = hud_a;
        if alpha > 0.0
            && a.pov_obs_mode == b.pov_obs_mode
            && a.pov_obs_target == b.pov_obs_target
            && a.pov_hud_idx != b.pov_hud_idx
        {
            let hud_b = self
                .pov_hud_states
                .get(b.pov_hud_idx as usize)
                .map(|h| h.to_snap())
                .unwrap_or_default();
            let fa = hud_a.active_fov_43;
            let fb = hud_b.active_fov_43;
            if (fa >= 10.0 || fb >= 10.0) && (fa - fb).abs() > 1e-4 {
                let ra = if fa >= 10.0 { fa } else { 90.0 };
                let rb = if fb >= 10.0 { fb } else { 90.0 };
                if (ra - rb).abs() < 65.0 {
                    out.pov_hud.active_fov_43 = ra + (rb - ra) * alpha;
                }
            }
        }
        out.pov_viewmodel = a.vm;
        if use_interp {
            let pov_u8 = self.pov_entity_id.map(|p| p as u8);
            let wa = &self.wearables_flat
                [a.wearable_start as usize..a.wearable_start as usize + a.wearable_len as usize];
            for &w in wa {
                if pov_u8 == Some(w.owner_entity) {
                    out.wearables.push(w);
                }
            }
            let wea = &self.wearables_flat
                [ea.wearable_start as usize..ea.wearable_start as usize + ea.wearable_len as usize];
            for &w in wea {
                if pov_u8 != Some(w.owner_entity) {
                    out.wearables.push(w);
                }
            }
        } else {
            let wa = &self.wearables_flat
                [a.wearable_start as usize..a.wearable_start as usize + a.wearable_len as usize];
            out.wearables.extend_from_slice(wa);
        }

        let ba = &self.medibeams_flat
            [ea.beam_start as usize..ea.beam_start as usize + ea.beam_len as usize];
        out.medibeams.extend_from_slice(ba);

        if !self.objective_ticks.is_empty() {
            let pos = self.objective_ticks.partition_point(|&t| t <= a.tick);
            if pos > 0 {
                out.objective = Some(self.objective_states[pos - 1]);
            }
        }
        if !self.match_hud_ticks.is_empty() {
            let pos = self.match_hud_ticks.partition_point(|&t| t <= a.tick);
            if pos > 0 {
                out.match_hud = Some(self.match_hud_states[pos - 1]);
            }
        }
    }

    /// Continuous elapsed seconds since the current `OBS_MODE_DEATHCAM` / `OBS_MODE_FREEZECAM`
    /// (`1 | 2`) sequence began, clamped to `[0.0, 2.5]` for deterministic pullback matching
    /// Valve `C_BasePlayer::CalcDeathCamView` (`c_baseplayer.cpp:1780`).
    pub fn deathcam_age_secs(&self, tick_f: f64) -> f32 {
        if self.ticks.is_empty() {
            return 0.0;
        }
        let tick_dt = self.tick_interval.max(0.001) as f64;
        let cur_tick = tick_f.floor() as i32;
        let mut idx = self
            .ticks
            .partition_point(|t| t.tick <= cur_tick)
            .saturating_sub(1);
        if !matches!(self.ticks[idx].pov_obs_mode, 1 | 2) {
            return 0.0;
        }
        let max_ticks = (2.5 / tick_dt).ceil() as i32;
        let min_tick = cur_tick - max_ticks;
        let mut start_tick = self.ticks[idx].tick;
        while idx > 0 {
            idx -= 1;
            let ts = &self.ticks[idx];
            if ts.tick < min_tick || !matches!(ts.pov_obs_mode, 1 | 2) {
                break;
            }
            start_tick = ts.tick;
        }
        ((tick_f - start_tick as f64).max(0.0) * tick_dt).clamp(0.0, 2.5) as f32
    }

    /// Continuous elapsed seconds that `(healer_entity, target_entity, charge_release)` has been
    /// active up to `tick_f` (clamped to `max_lookback_secs`), so scrubbed/paused frames warm-sim
    /// freshly connected beams through `stage1`/`stage2` and steady-state beams cleanly into `stage3`.
    pub fn medibeam_age_secs(
        &self,
        healer_entity: u8,
        target_entity: u8,
        charge_release: bool,
        tick_f: f64,
        max_lookback_secs: f32,
    ) -> f32 {
        if self.ticks.is_empty() || target_entity == 0 {
            return 0.0;
        }
        let tick_dt = self.tick_interval.max(0.001) as f64;
        let cur_tick = tick_f.floor() as i32;
        let mut idx = self
            .ticks
            .partition_point(|t| t.tick <= cur_tick)
            .saturating_sub(1);
        let max_ticks = (max_lookback_secs as f64 / tick_dt).ceil() as i32;
        let min_tick = cur_tick - max_ticks;
        let mut start_tick = cur_tick;
        let mut gap = 0u8;
        loop {
            let ts = &self.ticks[idx];
            if ts.tick < min_tick {
                start_tick = min_tick;
                break;
            }
            let bs = &self.medibeams_flat
                [ts.beam_start as usize..ts.beam_start as usize + ts.beam_len as usize];
            let active = bs.iter().any(|b| {
                b.healer_entity == healer_entity
                    && b.target_entity == target_entity
                    && b.is_charge_release() == charge_release
            });
            if active {
                start_tick = ts.tick;
                gap = 0;
            } else {
                gap += 1;
                if gap >= 2 {
                    break;
                }
            }
            if idx == 0 {
                break;
            }
            idx -= 1;
        }
        (((tick_f - start_tick as f64) * tick_dt) as f32).clamp(0.05, max_lookback_secs)
    }

    /// Exact Valve `CProxyBurnLevel::OnBind` (`c_tf_player.cpp:1868-1885`) burn skin intensity
    /// in `[0.0, 1.0]` for `entity_id` at `tick_f`: ramps `0 -> 1` in `0.3s`, then fades `1 -> 0`
    /// over `TF_BURNING_FLAME_LIFE = 10.0s` from the tick `TF_COND_BURNING` was applied.
    pub fn burn_level_at(&self, entity_id: u8, tick_f: f64) -> f32 {
        let idx_slot = self.player_track_by_eid.get(entity_id as usize).copied().unwrap_or(u16::MAX);
        let track = if idx_slot != u16::MAX {
            &self.player_tracks[idx_slot as usize]
        } else {
            let Some(tr) = self.player_tracks.iter().find(|tr| tr.entity_id == entity_id) else {
                return 0.0;
            };
            tr
        };
        let target = tick_f.floor() as i32;
        if target < track.min_tick || target > track.max_tick || track.burn_runs.is_empty() {
            return 0.0;
        }
        let pos = track.burn_runs.partition_point(|&[start, _]| start <= target);
        if pos == 0 {
            return 0.0;
        }
        let [start_tick, valid_end] = track.burn_runs[pos - 1];
        if target > valid_end {
            return 0.0;
        }
        let elapsed = ((tick_f - start_tick as f64) * self.tick_interval as f64).max(0.0) as f32;
        eval_tf2_burn_level(elapsed)
    }

    /// Exact Valve `C_TFPlayer::BuildTransformations` mid-air crouch-jump bone Z smoothing
    /// (`c_tf_player.cpp:9155-9196`): when `FL_DUCKING` toggles while airborne, `FinishDuck` /
    /// `FinishUnDuck` instantaneously shifts `m_vecOrigin.z` by `±20 HU` (`VEC_HULL - VEC_DUCK_HULL`).
    /// Valve counter-shifts all rendered bones smoothly back over `0.15 s` (`m_flDuckJumpInterp`).
    /// Stateless track lookup so direct `--tick` seeks, pausing, and reverse scrubbing match live TF2!
    pub fn duck_jump_z_offset(
        &self,
        entity_id: u8,
        tick_f: f64,
        is_airborne: bool,
        is_ducking: bool,
    ) -> f32 {
        if !is_airborne {
            return 0.0;
        }
        let idx_slot = self
            .player_track_by_eid
            .get(entity_id as usize)
            .copied()
            .unwrap_or(u16::MAX);
        let track = if idx_slot != u16::MAX {
            &self.player_tracks[idx_slot as usize]
        } else {
            let Some(tr) = self.player_tracks.iter().find(|tr| tr.entity_id == entity_id) else {
                return 0.0;
            };
            tr
        };
        let dt = self.tick_interval.max(0.005) as f64;
        let max_win_ticks = (0.16 / dt).ceil() as i32;
        let target = tick_f.floor() as i32;
        if target < track.min_tick || target > track.max_tick || track.ticks.is_empty() {
            return 0.0;
        }
        let mut idx = track.ticks.partition_point(|&t| t <= target);
        if idx == 0 {
            return 0.0;
        }
        idx -= 1;
        // Require the current/latest track sample to be close to `target`
        if target - track.ticks[idx] > 4 {
            return 0.0;
        }
        const DUCK_HULL_DIFF: f32 = 20.0; // (82 - 0) - (62 - 0) = 20 HU
        const INTERP_DUR: f32 = 0.15;

        if is_ducking {
            // Walk back while continuously alive, airborne, and ducking to find `m_flFirstDuckJumpInterp`
            let mut first_duck_tick = track.ticks[idx];
            let mut j = idx;
            while j > 0 {
                let prev_t = track.ticks[j - 1];
                if target - prev_t > max_win_ticks || track.ticks[j] - prev_t > 6 {
                    // Air-ducking already started before the 0.15s window -> fully settled (0.0)
                    if target - prev_t > max_win_ticks {
                        return 0.0;
                    }
                    break;
                }
                let ps = track.samples[j - 1];
                if !ps.is_alive() || !ps.is_airborne() || !ps.is_ducking() {
                    break;
                }
                first_duck_tick = prev_t;
                j -= 1;
            }
            let elapsed = ((tick_f - first_duck_tick as f64) * dt).max(0.0) as f32;
            if elapsed < INTERP_DUR {
                let ratio = (elapsed / INTERP_DUR).clamp(0.0, 1.0);
                -DUCK_HULL_DIFF * (1.0 - ratio)
            } else {
                0.0
            }
        } else {
            // Currently airborne & NOT ducking: walk back up to 0.15s while airborne to see if
            // player just uncrouched in midair (`m_flLastDuckJumpInterp`).
            let mut j = idx;
            while j > 0 {
                let prev_t = track.ticks[j - 1];
                if target - prev_t > max_win_ticks || track.ticks[j] - prev_t > 6 {
                    break;
                }
                let ps = track.samples[j - 1];
                if !ps.is_alive() || !ps.is_airborne() {
                    break;
                }
                if ps.is_ducking() {
                    let first_unduck_tick = track.ticks[j];
                    let elapsed = ((tick_f - first_unduck_tick as f64) * dt).max(0.0) as f32;
                    if elapsed < INTERP_DUR {
                        let ratio = (elapsed / INTERP_DUR).clamp(0.0, 1.0);
                        return DUCK_HULL_DIFF * (1.0 - ratio);
                    }
                    break;
                }
                j -= 1;
            }
            0.0
        }
    }

    /// Sample up to `max_pts` recent historical positions for a live projectile (head -> tail),
    /// enabling deterministic curling rocket smoke/flare trails during forward, backward, or paused playback!
    pub fn sample_projectile_trail(
        &self,
        entity_id: u16,
        serial: u16,
        cur_pos: [f32; 3],
        tick_f: f64,
        max_pts: usize,
        out_pts: &mut Vec<[f32; 3]>,
    ) {
        out_pts.clear();
        out_pts.push(cur_pos);
        if self.ticks.is_empty() || max_pts <= 1 {
            return;
        }
        let target = tick_f.floor() as i32;
        let idx = match self.ticks.binary_search_by_key(&target, |t| t.tick) {
            Ok(i) => i,
            Err(i) => i.saturating_sub(1),
        };
        let mut last = cur_pos;
        let mut cursor = idx;
        for _ in 0..max_pts * 2 {
            if out_pts.len() >= max_pts || cursor == 0 {
                break;
            }
            cursor -= 1;
            let tk = &self.ticks[cursor];
            if target - tk.tick > 36 {
                break;
            }
            let pr_slice = &self.projectiles_flat
                [tk.proj_start as usize..tk.proj_start as usize + tk.proj_len as usize];
            if let Some(p) = pr_slice
                .iter()
                .find(|x| x.entity_id == entity_id && x.serial == serial)
            {
                let dsq = dist3_sq(last, p.origin);
                if dsq > 256.0 * 256.0 {
                    break;
                }
                if dsq > 4.0 * 4.0 {
                    out_pts.push(p.origin);
                    last = p.origin;
                }
            } else {
                break;
            }
        }
    }

    /// Return the slice of recorded `anim_events` whose tick falls in `[min_tick, max_tick]` in O(log N).
    #[inline]
    pub fn anim_events_in_range(&self, min_tick: i32, max_tick: i32) -> &[PlayerAnimEvent] {
        if self.anim_events.is_empty() || max_tick < min_tick {
            return &[];
        }
        let start = self.anim_events.partition_point(|e| e.tick < min_tick);
        let end = start + self.anim_events[start..].partition_point(|e| e.tick <= max_tick);
        if start < end {
            &self.anim_events[start..end]
        } else {
            &[]
        }
    }

    /// Sample a Pyro's recent motion, aim, and flamethrower state over `[cur_tick - lookback_secs, cur_tick]`
    /// (oldest -> newest) for trajectory-accurate post-Jungle Inferno `CTFFlameManager` warm-simulation
    /// on paused frames and timeline scrubs.
    /// Emits `(time_offset_secs, origin_or_eye, vel, pitch, yaw, is_flamethrowing)`.
    pub fn sample_player_flame_history(
        &self,
        entity_id: u8,
        cur_tick: f64,
        lookback_secs: f32,
        is_local_pov_eye: bool,
        out: &mut Vec<(f32, [f32; 3], [f32; 3], f32, f32, bool)>,
    ) {
        out.clear();
        let idx_slot = self
            .player_track_by_eid
            .get(entity_id as usize)
            .copied()
            .unwrap_or(u16::MAX);
        let track = if idx_slot != u16::MAX {
            &self.player_tracks[idx_slot as usize]
        } else {
            let Some(tr) = self.player_tracks.iter().find(|t| t.entity_id == entity_id) else {
                return;
            };
            tr
        };
        if track.ticks.is_empty() {
            return;
        }
        let tick_dt = self.tick_interval.max(0.001) as f64;
        let min_tick = (cur_tick - lookback_secs as f64 / tick_dt).floor() as i32;
        let max_tick = cur_tick.ceil() as i32;
        let start = track.ticks.partition_point(|&t| t < min_tick);
        let end = track.ticks.partition_point(|&t| t <= max_tick);
        if start >= end {
            return;
        }
        let mut tick_cursor = if is_local_pov_eye {
            self.ticks.partition_point(|t| t.tick < min_tick)
        } else {
            0
        };
        for i in start..end {
            let tk = track.ticks[i];
            let s = track.samples[i];
            if !s.is_alive() {
                continue;
            }
            let t_off = ((tk as f64 - cur_tick) * tick_dt) as f32;
            let (pos, pitch, yaw) = if is_local_pov_eye {
                while tick_cursor + 1 < self.ticks.len() && self.ticks[tick_cursor].tick < tk {
                    tick_cursor += 1;
                }
                if let Some(rec) = self.ticks.get(tick_cursor) {
                    if rec.pov_origin != [0.0; 3] {
                        (rec.pov_origin, rec.pov_angles[0], rec.pov_angles[1])
                    } else {
                        ([s.origin[0], s.origin[1], s.origin[2] + 64.0], s.pitch, s.yaw)
                    }
                } else {
                    ([s.origin[0], s.origin[1], s.origin[2] + 64.0], s.pitch, s.yaw)
                }
            } else {
                (s.origin, s.pitch, s.yaw)
            };
            out.push((t_off, pos, s.vel, pitch, yaw, s.is_flamethrowing()));
        }
    }
}

/// Smoothly bridge a brief PVS dropout (`ta < tick_f < tb`, e.g. <= 0.55s behind an
/// areaportal or corner pillar) when both endpoints belong to the same live, unstealthed
/// player within a plausible TF2 movement envelope.
#[inline]
fn bridge_pvs_blink_player(
    sa: PlayerSnapshot,
    sb: PlayerSnapshot,
    ta: i32,
    tb: i32,
    tick_f: f64,
    tick_interval: f32,
) -> Option<PlayerSnapshot> {
    if !sa.is_alive()
        || !sb.is_alive()
        || sa.team != sb.team
        || sa.class_id != sb.class_id
        || sa.is_stealthed()
        || sb.is_stealthed()
    {
        return None;
    }
    let gap_ticks = tb - ta;
    if gap_ticks <= 0 {
        return None;
    }
    let dt_secs = (gap_ticks as f32 * tick_interval.max(0.001)).max(0.001);
    let max_dist = (dt_secs * 1200.0).max(96.0);
    let dsq = dist3_sq(sa.origin, sb.origin);
    if dsq > max_dist * max_dist {
        return None;
    }
    let t = ((tick_f - ta as f64) / gap_ticks as f64).clamp(0.0, 1.0) as f32;
    let mut snap = if t < 0.5 { sa } else { sb };
    snap.origin = lerp3(sa.origin, sb.origin, t);
    snap.pitch = lerp_angle(sa.pitch, sb.pitch, t);
    snap.yaw = lerp_angle(sa.yaw, sb.yaw, t);
    snap.vel = if dsq >= 16.0 {
        let inv_dt = 1.0 / dt_secs;
        [
            (sb.origin[0] - sa.origin[0]) * inv_dt,
            (sb.origin[1] - sa.origin[1]) * inv_dt,
            (sb.origin[2] - sa.origin[2]) * inv_dt,
        ]
    } else {
        [0.0; 3]
    };
    if !(sa.is_airborne() && sb.is_airborne()) {
        // Avoid mid-air float posture if player landed/walked behind cover
        snap.flags &= !(2 | 16 | 32 | 64);
    }
    Some(snap)
}

/// Per-entity jump/airwalk finalization matching Valve's `CTFPlayerAnimState::HandleJumping`.
/// Runs directly in-place on a contiguous per-entity `PlayerTrack`!
fn finalize_entity_track_jumps(
    eid: usize,
    ticks: &[i32],
    samples: &mut [PlayerSnapshot],
    jump_ev_ticks: &[i32],
    djump_ev_ticks: &[i32],
    tick_interval: f32,
    extra_events: &mut Vec<PlayerAnimEvent>,
) {
    let mut last_seen_tick = i32::MIN / 2;
    let mut in_jump = false;
    let mut jump_start_tick = 0i32;
    let mut in_airwalk = false;
    let mut prev_prop_jumping = false;
    let mut prev_air_dash = false;
    let mut jump_cursor = 0usize;
    let mut djump_cursor = 0usize;
    const Z_HIST: usize = 4;
    let mut z_hist_t = [i32::MIN / 2; Z_HIST];
    let mut z_hist_z = [0.0f32; Z_HIST];
    let mut z_hist_len = 0usize;
    let mut prev_ducking = false;
    let mut duck_change_tick = i32::MIN / 2;
    let mut high_vz_streak = 0u8;
    let mut inv_dt_lut = [0.0f32; 13];
    let inv_tick = if tick_interval > 0.0 { 1.0 / tick_interval } else { 0.0 };
    for dt in 2..inv_dt_lut.len() {
        inv_dt_lut[dt] = inv_tick / (dt as f32);
    }

    for (&t, s) in ticks.iter().zip(samples.iter_mut()) {
        let alive = s.is_alive();
        let gap = t - last_seen_tick;
        if !alive || gap > 16 || gap < 0 {
            in_jump = false;
            in_airwalk = false;
            prev_prop_jumping = false;
            prev_air_dash = false;
            prev_ducking = false;
            duck_change_tick = i32::MIN / 2;
            high_vz_streak = 0;
            z_hist_len = 0;
            while jump_cursor < jump_ev_ticks.len() && jump_ev_ticks[jump_cursor] < t {
                jump_cursor += 1;
            }
            while djump_cursor < djump_ev_ticks.len() && djump_ev_ticks[djump_cursor] < t {
                djump_cursor += 1;
            }
            if !alive {
                s.flags &= !(16 | 32);
                last_seen_tick = t;
                continue;
            }
        }
        last_seen_tick = t;

        let mut saw_jump_ev = false;
        let mut jump_ev_t = t;
        while jump_cursor < jump_ev_ticks.len() && jump_ev_ticks[jump_cursor] <= t {
            saw_jump_ev = true;
            jump_ev_t = jump_ev_ticks[jump_cursor];
            jump_cursor += 1;
        }

        let mut saw_djump_ev = false;
        let mut djump_ev_t = t;
        while djump_cursor < djump_ev_ticks.len() && djump_ev_ticks[djump_cursor] <= t {
            saw_djump_ev = true;
            djump_ev_t = djump_ev_ticks[djump_cursor];
            djump_cursor += 1;
        }

        let prop_jumping = (s.flags & 16) != 0;
        let prop_air_dash = (s.flags & 64) != 0;
        let airborne = (s.flags & 2) != 0;
        let ducking = (s.flags & 8) != 0;
        if ducking != prev_ducking {
            duck_change_tick = t;
            prev_ducking = ducking;
        }

        let z_eff = s.origin[2] - if airborne && ducking { 20.0 } else { 0.0 };
        let true_vz = if s.is_pov() {
            s.vel[2]
        } else {
            let mut vz = 0.0f32;
            let n = z_hist_len;
            if n > 0 {
                let dt_t = t - z_hist_t[0];
                if dt_t >= 2 && dt_t <= 12 {
                    vz = (z_eff - z_hist_z[0]) * inv_dt_lut[dt_t as usize];
                }
            }
            if n < Z_HIST {
                z_hist_t[n] = t;
                z_hist_z[n] = z_eff;
                z_hist_len = n + 1;
            } else {
                for k in 0..Z_HIST - 1 {
                    z_hist_t[k] = z_hist_t[k + 1];
                    z_hist_z[k] = z_hist_z[k + 1];
                }
                z_hist_t[Z_HIST - 1] = t;
                z_hist_z[Z_HIST - 1] = z_eff;
            }
            vz
        };

        if saw_jump_ev {
            in_jump = true;
            jump_start_tick = jump_ev_t;
        } else if prop_jumping && !prev_prop_jumping {
            if !in_jump || t - jump_start_tick > 8 {
                extra_events.push(PlayerAnimEvent {
                    tick: t,
                    data: 0,
                    entity_id: eid as u8,
                    kind_u8: PlayerAnimEventKind::Jump as u8,
                });
            }
            in_jump = true;
            jump_start_tick = t;
        } else if airborne && prop_jumping && !in_jump && !in_airwalk {
            in_jump = true;
            jump_start_tick = t - 40;
        }

        if saw_djump_ev || (prop_air_dash && !prev_air_dash) {
            if !saw_djump_ev {
                extra_events.push(PlayerAnimEvent {
                    tick: t,
                    data: 0,
                    entity_id: eid as u8,
                    kind_u8: PlayerAnimEventKind::DoubleJump as u8,
                });
            }
            if !in_jump {
                in_jump = true;
                jump_start_tick = if saw_djump_ev { djump_ev_t } else { t };
            }
            in_airwalk = false;
            high_vz_streak = 0;
        }

        prev_prop_jumping = prop_jumping;
        prev_air_dash = prop_air_dash;

        let heavy_aiming = s.class_id == 6 && s.is_aiming();
        if heavy_aiming {
            in_jump = false;
            in_airwalk = false;
            high_vz_streak = 0;
        } else {
            let trigger_airwalk = if s.is_pov() {
                airborne && true_vz > 300.0
            } else {
                if airborne && !ducking && (t - duck_change_tick) > 3 && true_vz > 325.0 {
                    high_vz_streak = high_vz_streak.saturating_add(1);
                } else {
                    high_vz_streak = 0;
                }
                high_vz_streak >= 3
            };
            if !ducking && (trigger_airwalk || in_airwalk) {
                if !airborne && in_airwalk {
                    in_airwalk = false;
                    in_jump = false;
                    extra_events.push(PlayerAnimEvent {
                        tick: t,
                        data: 0,
                        entity_id: eid as u8,
                        kind_u8: PlayerAnimEventKind::JumpLand as u8,
                    });
                } else if airborne {
                    in_airwalk = true;
                }
            } else {
                if !airborne && in_airwalk {
                    in_airwalk = false;
                    extra_events.push(PlayerAnimEvent {
                        tick: t,
                        data: 0,
                        entity_id: eid as u8,
                        kind_u8: PlayerAnimEventKind::JumpLand as u8,
                    });
                }
                if in_jump {
                    let elapsed = (t - jump_start_tick) as f32 * tick_interval;
                    if !airborne && (elapsed > 0.20 || (!prop_jumping && elapsed > 0.10)) {
                        in_jump = false;
                        extra_events.push(PlayerAnimEvent {
                            tick: t,
                            data: 0,
                            entity_id: eid as u8,
                            kind_u8: PlayerAnimEventKind::JumpLand as u8,
                        });
                    }
                }
            }
        }

        s.flags &= !(16 | 32);
        if in_jump {
            s.flags |= 16;
        }
        if in_airwalk && !ducking {
            s.flags |= 32;
        }
    }
}

/// In-place parallel per-entity PCHIP trajectory smoothing + TF2 `HandleJumping` finalization.
/// Zero count pass, zero gather allocation, zero scatter pass!
fn smooth_and_finalize_player_tracks(
    player_tracks: &mut [PlayerTrack],
    track_sim_ticks: &[Vec<i32>],
    demo_srv_ticks: &[(i32, i32)],
    anim_events: &mut Vec<PlayerAnimEvent>,
    tick_interval: f32,
) {
    if player_tracks.is_empty() {
        return;
    }

    anim_events.sort_by_key(|e| (e.tick, e.entity_id));
    let mut jump_ev_ticks: [Vec<i32>; 128] = std::array::from_fn(|_| Vec::new());
    let mut djump_ev_ticks: [Vec<i32>; 128] = std::array::from_fn(|_| Vec::new());
    for ev in anim_events.iter() {
        let eid = ev.entity_id as usize;
        if eid >= 1 && eid < 128 {
            match ev.kind() {
                PlayerAnimEventKind::Jump => jump_ev_ticks[eid].push(ev.tick),
                PlayerAnimEventKind::DoubleJump => djump_ev_ticks[eid].push(ev.tick),
                _ => {}
            }
        }
    }

    let total_samples: usize = player_tracks.iter().map(|t| t.samples.len()).sum();
    let max_threads = crate::sched::worker_threads_live().min(16);
    let p3_threads = if total_samples >= 4096 && player_tracks.len() >= 2 && max_threads >= 2 {
        max_threads.min(player_tracks.len())
    } else {
        1
    };

    let mut all_extra_events: Vec<PlayerAnimEvent> = Vec::new();
    if p3_threads <= 1 {
        let mut scratch = SmoothScratch::default();
        for (tr, sims) in player_tracks.iter_mut().zip(track_sim_ticks.iter()) {
            let eid = tr.entity_id as usize;
            let n = tr.samples.len();
            tr.sim_lead.make_mut().resize(n, 0);
            smooth_entity_track(
                &tr.ticks,
                tr.samples.make_mut(),
                sims,
                demo_srv_ticks,
                tr.sim_lead.make_mut(),
                tick_interval,
                &mut scratch,
            );
            finalize_entity_track_jumps(
                eid,
                &tr.ticks,
                tr.samples.make_mut(),
                &jump_ev_ticks[eid],
                &djump_ev_ticks[eid],
                tick_interval,
                &mut all_extra_events,
            );
            tr.burn_runs = compute_burn_runs(&tr.ticks, &tr.samples, tr.max_tick).into();
        }
    } else {
        let _smooth_guard = crate::sched::restrict_worker_live();
        // Dispatch longest tracks first to eliminate parallel tail stragglers
        let mut order: Vec<usize> = (0..player_tracks.len()).collect();
        order.sort_unstable_by(|&a, &b| {
            player_tracks[b].samples.len().cmp(&player_tracks[a].samples.len())
        });
        let next_idx = AtomicUsize::new(0);
        let locked: Vec<std::sync::Mutex<&mut PlayerTrack>> = player_tracks
            .iter_mut()
            .map(std::sync::Mutex::new)
            .collect();
        let extra_out: Vec<std::sync::Mutex<Vec<PlayerAnimEvent>>> = (0..p3_threads)
            .map(|_| std::sync::Mutex::new(Vec::new()))
            .collect();
        std::thread::scope(|s| {
            let next_idx = &next_idx;
            let order = &order;
            let locked = &locked;
            let jump_ref = &jump_ev_ticks;
            let djump_ref = &djump_ev_ticks;
            let extra_ref = &extra_out;
            for tid in 0..p3_threads {
                s.spawn(move || {
                    let mut scratch = SmoothScratch::default();
                    let mut local_ev: Vec<PlayerAnimEvent> = Vec::with_capacity(64);
                    loop {
                        let slot = next_idx.fetch_add(1, Ordering::Relaxed);
                        if slot >= order.len() {
                            break;
                        }
                        let idx = order[slot];
                        let mut tr = locked[idx].lock().unwrap();
                        let eid = tr.entity_id as usize;
                        let tr_ref: &mut PlayerTrack = &mut tr;
                        let n = tr_ref.samples.len();
                        tr_ref.sim_lead.make_mut().resize(n, 0);
                        smooth_entity_track(
                            &tr_ref.ticks,
                            tr_ref.samples.make_mut(),
                            &track_sim_ticks[idx],
                            demo_srv_ticks,
                            tr_ref.sim_lead.make_mut(),
                            tick_interval,
                            &mut scratch,
                        );
                        finalize_entity_track_jumps(
                            eid,
                            &tr_ref.ticks,
                            tr_ref.samples.make_mut(),
                            &jump_ref[eid],
                            &djump_ref[eid],
                            tick_interval,
                            &mut local_ev,
                        );
                        tr_ref.burn_runs =
                            compute_burn_runs(&tr_ref.ticks, &tr_ref.samples, tr_ref.max_tick)
                                .into();
                    }
                    *extra_ref[tid].lock().unwrap() = local_ev;
                });
            }
        });
        for mtx in extra_out {
            all_extra_events.extend(mtx.into_inner().unwrap());
        }
    }

    if !all_extra_events.is_empty() {
        anim_events.extend(all_extra_events);
        anim_events.sort_by_key(|e| (e.tick, e.entity_id));
    }
}

#[inline]
fn lerp3(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    ]
}

#[inline(always)]
fn shortest_angle_delta(from: f32, to: f32) -> f32 {
    let mut d = to - from;
    if d > 180.0 || d < -180.0 {
        if d > 180.0 && d <= 540.0 {
            d -= 360.0;
        } else if d < -180.0 && d >= -540.0 {
            d += 360.0;
        } else {
            d -= (d * (1.0 / 360.0)).round() * 360.0;
        }
    }
    d
}

#[inline(always)]
fn lerp_angle(a: f32, b: f32, t: f32) -> f32 {
    a + shortest_angle_delta(a, b) * t
}

#[inline(always)]
fn lerp_cycle_01(a: f32, b: f32, t: f32) -> f32 {
    let d = b - a;
    if d < -0.5 {
        let mut v = a + (d + 1.0) * t;
        if v >= 1.0 {
            v -= 1.0;
        } else if v < 0.0 {
            v += 1.0;
        }
        v.clamp(0.0, 1.0)
    } else if d > 0.5 {
        let mut v = a + (d - 1.0) * t;
        if v < 0.0 {
            v += 1.0;
        } else if v >= 1.0 {
            v -= 1.0;
        }
        v.clamp(0.0, 1.0)
    } else {
        (a + d * t).clamp(0.0, 1.0)
    }
}

#[inline(always)]
fn dist3_sq(a: [f32; 3], b: [f32; 3]) -> f32 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    dx * dx + dy * dy + dz * dz
}

#[derive(Default)]
struct SmoothScratch {
    shifts: Vec<i32>,
    seg_shifts: Vec<i32>,
    kf_t: Vec<f64>,
    kf_x: Vec<f64>,
    kf_y: Vec<f64>,
    kf_z: Vec<f64>,
    kf_yaw: Vec<f64>,
    kf_pitch: Vec<f64>,
    m_x: Vec<f64>,
    m_y: Vec<f64>,
    m_z: Vec<f64>,
    m_yaw: Vec<f64>,
    m_pitch: Vec<f64>,
}

fn smooth_entity_track(
    ticks: &[i32],
    samples: &mut [PlayerSnapshot],
    sim_ticks: &[i32],
    demo_srv_ticks: &[(i32, i32)],
    sim_lead_out: &mut [i8],
    tick_interval: f32,
    sc: &mut SmoothScratch,
) {
    let n = samples.len().min(ticks.len()).min(sim_ticks.len());
    let mut i = 0usize;
    while i < n {
        let p_start = samples[i];
        if !p_start.is_alive() {
            i += 1;
            continue;
        }
        let seg_is_pov = p_start.is_pov();
        let mut j = i + 1;
        while j < n {
            let prev_s = samples[j - 1];
            let cur_s = samples[j];
            if !cur_s.is_alive()
                || cur_s.is_pov() != seg_is_pov
                || cur_s.team != prev_s.team
                || cur_s.class_id != prev_s.class_id
            {
                break;
            }
            let dt = ticks[j] - ticks[j - 1];
            if dt <= 0 || dt > 16 {
                break;
            }
            if dist3_sq(prev_s.origin, cur_s.origin) > 192.0 * 192.0 {
                break;
            }
            j += 1;
        }

        let seg_t = &ticks[i..j];
        let seg_s = &mut samples[i..j];
        let seg_sim = &sim_ticks[i..j];
        let seg_lead = if sim_lead_out.len() >= j {
            &mut sim_lead_out[i..j]
        } else {
            &mut []
        };
        if seg_is_pov {
            if seg_s.len() >= 2 && seg_s.iter().all(|s| s.vel == [0.0; 3]) {
                recompute_segment_velocities(seg_t, seg_s, tick_interval);
            }
        } else if seg_s.len() == 1 {
            seg_s[0].vel = [0.0; 3];
        } else {
            smooth_non_pov_segment(seg_t, seg_s, seg_sim, demo_srv_ticks, seg_lead, tick_interval, sc);
        }
        i = j;
    }
}

fn smooth_non_pov_segment(
    seg_t: &[i32],
    seg: &mut [PlayerSnapshot],
    seg_sim: &[i32],
    demo_srv_ticks: &[(i32, i32)],
    seg_lead: &mut [i8],
    tick_interval: f32,
    sc: &mut SmoothScratch,
) {
    let n = seg.len();
    // 1. Estimate the steady-state offset `sim_tick - demo_tick` from fresh simulation advances
    sc.shifts.clear();
    for k in 1..n {
        let s0 = seg_sim[k - 1];
        let s1 = seg_sim[k];
        if s0 != i32::MIN && s1 != i32::MIN && s1 > s0 {
            sc.shifts.push(s1 - seg_t[k]);
        }
    }
    let seg_shift = if !sc.shifts.is_empty() {
        let mid = sc.shifts.len() / 2;
        sc.shifts.select_nth_unstable(mid);
        Some(sc.shifts[mid])
    } else if seg_sim[0] != i32::MIN {
        Some(seg_sim[0] - seg_t[0])
    } else {
        None
    };

    // 2. Extract genuine simulation keyframes (skipping stalled duplicate ticks)
    sc.kf_t.clear();
    sc.kf_x.clear();
    sc.kf_y.clear();
    sc.kf_z.clear();
    sc.kf_yaw.clear();
    sc.kf_pitch.clear();

    let s0 = seg[0];
    let sim0 = seg_sim[0];
    let dt0 = seg_t[0];
    let mut cur_shift = seg_shift.unwrap_or(0);
    sc.seg_shifts.clear();
    sc.seg_shifts.resize(n, cur_shift);
    let t0 = if seg_shift.is_some() && sim0 != i32::MIN {
        ((sim0 - cur_shift) as f64).clamp(dt0 as f64 - 8.0, dt0 as f64 + 8.0)
    } else {
        dt0 as f64
    };
    sc.kf_t.push(t0);
    sc.kf_x.push(s0.origin[0] as f64);
    sc.kf_y.push(s0.origin[1] as f64);
    sc.kf_z.push(s0.origin[2] as f64);
    sc.kf_yaw.push(s0.yaw as f64);
    sc.kf_pitch.push(s0.pitch as f64);

    let mut last_sim = sim0;
    let mut last_orig = s0.origin;
    let mut last_yaw = s0.yaw;
    let mut last_pitch = s0.pitch;
    let mut unwrapped_yaw = s0.yaw as f64;

    for k in 1..n {
        let s = seg[k];
        let demo_tick = seg_t[k];
        let sim_tick = seg_sim[k];
        let sim_valid = sim_tick != i32::MIN;
        let sim_advanced = sim_valid
            && (last_sim == i32::MIN || (sim_tick > last_sim && (sim_tick - last_sim) <= 16));
        let state_changed = s.origin != last_orig || s.yaw != last_yaw || s.pitch != last_pitch;
        if !sim_advanced && !state_changed {
            sc.seg_shifts[k] = cur_shift;
            continue;
        }

        let prev_t = *sc.kf_t.last().unwrap();
        let t_new = if sim_valid
            && last_sim != i32::MIN
            && sim_tick > last_sim
            && (sim_tick - last_sim) <= 16
        {
            let dsim = (sim_tick - last_sim) as f64;
            let mut cand = (sim_tick - cur_shift) as f64;
            if (cand - demo_tick as f64).abs() > 6.0 {
                cur_shift = sim_tick - demo_tick;
                cand = demo_tick as f64;
            }
            if cand <= prev_t + 0.01 {
                cand = (demo_tick as f64).max(prev_t + 0.25);
            }
            if cand - prev_t > dsim + 4.0 {
                let hold_t = (cand - dsim).max(prev_t + 0.5);
                if hold_t < cand - 0.1 {
                    sc.kf_t.push(hold_t);
                    sc.kf_x.push(last_orig[0] as f64);
                    sc.kf_y.push(last_orig[1] as f64);
                    sc.kf_z.push(last_orig[2] as f64);
                    sc.kf_yaw.push(unwrapped_yaw);
                    sc.kf_pitch.push(last_pitch as f64);
                }
            }
            cand
        } else if state_changed {
            let cand = demo_tick as f64;
            if cand <= prev_t + 0.01 {
                let last_idx = sc.kf_t.len() - 1;
                unwrapped_yaw += shortest_angle_delta(last_yaw, s.yaw) as f64;
                sc.kf_x[last_idx] = s.origin[0] as f64;
                sc.kf_y[last_idx] = s.origin[1] as f64;
                sc.kf_z[last_idx] = s.origin[2] as f64;
                sc.kf_yaw[last_idx] = unwrapped_yaw;
                sc.kf_pitch[last_idx] = s.pitch as f64;
                if sim_valid {
                    last_sim = sim_tick;
                }
                last_orig = s.origin;
                last_yaw = s.yaw;
                last_pitch = s.pitch;
                sc.seg_shifts[k] = cur_shift;
                continue;
            }
            cand
        } else {
            if sim_valid {
                last_sim = sim_tick;
                cur_shift = sim_tick - demo_tick;
            }
            sc.seg_shifts[k] = cur_shift;
            continue;
        };

        sc.seg_shifts[k] = cur_shift;
        unwrapped_yaw += shortest_angle_delta(last_yaw, s.yaw) as f64;
        sc.kf_t.push(t_new);
        sc.kf_x.push(s.origin[0] as f64);
        sc.kf_y.push(s.origin[1] as f64);
        sc.kf_z.push(s.origin[2] as f64);
        sc.kf_yaw.push(unwrapped_yaw);
        sc.kf_pitch.push(s.pitch as f64);

        if sim_valid {
            last_sim = sim_tick;
        }
        last_orig = s.origin;
        last_yaw = s.yaw;
        last_pitch = s.pitch;
    }

    // Record exact per-sample lead `(demo_tick + cur_shift) - server_tick` so `sample_into_with_interp`
    // matches Valve `C_BaseEntity::Interpolate` keyed by `m_flSimulationTime`!
    if seg_shift.is_some() && !demo_srv_ticks.is_empty() && seg_lead.len() == n {
        let mut sc_idx = demo_srv_ticks
            .partition_point(|&(dt, _)| dt < seg_t[0])
            .min(demo_srv_ticks.len().saturating_sub(1));
        for k in 0..n {
            let dt = seg_t[k];
            while sc_idx + 1 < demo_srv_ticks.len() && demo_srv_ticks[sc_idx + 1].0 <= dt {
                sc_idx += 1;
            }
            let (sdt, srv) = demo_srv_ticks[sc_idx];
            if srv > 0 && (sdt - dt).abs() <= 4 {
                seg_lead[k] = (dt + sc.seg_shifts[k] - srv).clamp(-16, 24) as i8;
            }
        }
    }

    // 3. Resample every tick in the segment along the C¹ monotonic PCHIP curve
    if sc.kf_t.len() >= 2 {
        compute_pchip_tangents_5ch(
            &sc.kf_t,
            &sc.kf_x,
            &sc.kf_y,
            &sc.kf_z,
            &sc.kf_yaw,
            &sc.kf_pitch,
            &mut sc.m_x,
            &mut sc.m_y,
            &mut sc.m_z,
            &mut sc.m_yaw,
            &mut sc.m_pitch,
        );

        let last_kf = sc.kf_t.len() - 1;
        let mut cur_span = 0usize;
        let mut span_t0 = sc.kf_t[0];
        let mut span_h = sc.kf_t[1] - span_t0;
        let mut span_inv_h = 1.0 / span_h;
        for (&demo_tick, s) in seg_t.iter().zip(seg.iter_mut()) {
            let t = demo_tick as f64;
            let (ox, oy, oz, yaw_u, pitch) = if t <= sc.kf_t[0] {
                (sc.kf_x[0], sc.kf_y[0], sc.kf_z[0], sc.kf_yaw[0], sc.kf_pitch[0])
            } else if t >= sc.kf_t[last_kf] {
                (
                    sc.kf_x[last_kf],
                    sc.kf_y[last_kf],
                    sc.kf_z[last_kf],
                    sc.kf_yaw[last_kf],
                    sc.kf_pitch[last_kf],
                )
            } else {
                if cur_span + 1 < last_kf && sc.kf_t[cur_span + 1] < t {
                    while cur_span + 1 < last_kf && sc.kf_t[cur_span + 1] < t {
                        cur_span += 1;
                    }
                    span_t0 = sc.kf_t[cur_span];
                    span_h = sc.kf_t[cur_span + 1] - span_t0;
                    span_inv_h = 1.0 / span_h;
                }
                let h = span_h;
                let u = ((t - span_t0) * span_inv_h).clamp(0.0, 1.0);
                let u2 = u * u;
                let u3 = u2 * u;
                let h00 = 2.0 * u3 - 3.0 * u2 + 1.0;
                let h10 = (u3 - 2.0 * u2 + u) * h;
                let h01 = -2.0 * u3 + 3.0 * u2;
                let h11 = (u3 - u2) * h;
                let eval = |vals: &[f64], m: &[f64]| -> f64 {
                    h00 * vals[cur_span]
                        + h10 * m[cur_span]
                        + h01 * vals[cur_span + 1]
                        + h11 * m[cur_span + 1]
                };
                (
                    eval(&sc.kf_x, &sc.m_x),
                    eval(&sc.kf_y, &sc.m_y),
                    eval(&sc.kf_z, &sc.m_z),
                    eval(&sc.kf_yaw, &sc.m_yaw),
                    eval(&sc.kf_pitch, &sc.m_pitch),
                )
            };
            s.origin = [ox as f32, oy as f32, oz as f32];
            s.yaw = wrap_angle_360(yaw_u as f32);
            s.pitch = (pitch as f32).clamp(-89.0, 89.0);
        }
    }

    // 4. Derive smooth central-difference velocity (~90ms window, matching C_BaseEntity::EstimateAbsVelocity)
    recompute_segment_velocities(seg_t, seg, tick_interval);
}

fn recompute_segment_velocities(seg_t: &[i32], seg: &mut [PlayerSnapshot], tick_interval: f32) {
    let n = seg.len();
    if n < 2 || tick_interval <= 0.0 {
        for s in seg {
            s.vel = [0.0; 3];
        }
        return;
    }
    const HALF_WIN: usize = 3; // ±3 ticks (~90 ms span at 66.67 Hz)
    let mut inv_dt_lut = [0.0f32; 17];
    let inv_tick = 1.0 / tick_interval;
    for dt in 1..inv_dt_lut.len() {
        inv_dt_lut[dt] = inv_tick / (dt as f32);
    }
    for k in 0..n {
        let lo = k.saturating_sub(HALF_WIN);
        let hi = (k + HALF_WIN).min(n - 1);
        let dt_ticks = seg_t[hi] - seg_t[lo];
        if dt_ticks <= 0 {
            seg[k].vel = [0.0; 3];
            continue;
        }
        let dtu = dt_ticks as usize;
        let inv_dt = if dtu < inv_dt_lut.len() {
            inv_dt_lut[dtu]
        } else {
            inv_tick / (dt_ticks as f32)
        };
        let p_lo = seg[lo].origin;
        let p_hi = seg[hi].origin;
        let mut vx = (p_hi[0] - p_lo[0]) * inv_dt;
        let mut vy = (p_hi[1] - p_lo[1]) * inv_dt;
        let mut vz = (p_hi[2] - p_lo[2]) * inv_dt;
        if vx * vx + vy * vy < 4.0 * 4.0 {
            vx = 0.0;
            vy = 0.0;
        }
        if vz.abs() < 4.0 {
            vz = 0.0;
        }
        seg[k].vel = [vx, vy, vz];
    }
}

#[inline(always)]
fn wrap_angle_360(a: f32) -> f32 {
    if a >= 0.0 && a < 360.0 {
        a
    } else if a >= -360.0 && a < 0.0 {
        a + 360.0
    } else if a >= 360.0 && a < 720.0 {
        a - 360.0
    } else {
        let q = a * (1.0 / 360.0);
        let w = a - q.floor() * 360.0;
        if w >= 360.0 { 0.0 } else { w }
    }
}

/// Fused 5-channel Fritsch-Butland (1984) PCHIP tangents: computes knot spans (`h_prev`, `h_next`,
/// `inv_h`, weights `w1`, `w2`) ONCE per knot, carries secants `d_prev = d_next`, uses single-div
/// algebraic harmonic mean `(wsum * d_prev * d_next) / (w1 * d_next + w2 * d_prev)`, and avoids
/// zero-fill `memset`s across all 5 output vectors.
#[allow(clippy::too_many_arguments)]
fn compute_pchip_tangents_5ch(
    t: &[f64],
    yx: &[f64],
    yy: &[f64],
    yz: &[f64],
    yyaw: &[f64],
    yp: &[f64],
    mx: &mut Vec<f64>,
    my: &mut Vec<f64>,
    mz: &mut Vec<f64>,
    myaw: &mut Vec<f64>,
    mp: &mut Vec<f64>,
) {
    let n = t.len();
    for out in [&mut *mx, &mut *my, &mut *mz, &mut *myaw, &mut *mp] {
        out.clear();
        if out.capacity() < n {
            out.reserve(n - out.capacity());
        }
    }
    if n < 2 {
        return;
    }
    if n == 2 {
        let inv_h = 1.0 / (t[1] - t[0]);
        let set2 = |y: &[f64], m: &mut Vec<f64>| {
            let d = (y[1] - y[0]) * inv_h;
            m.push(d);
            m.push(d);
        };
        set2(yx, mx);
        set2(yy, my);
        set2(yz, mz);
        set2(yyaw, myaw);
        set2(yp, mp);
        return;
    }

    #[inline(always)]
    fn endpoint(d0: f64, d1: f64, c0: f64, c1: f64) -> f64 {
        let mut m = c0 * d0 - c1 * d1;
        if m * d0 <= 0.0 {
            m = 0.0;
        } else if m.abs() > 3.0 * d0.abs() {
            m = 3.0 * d0;
        }
        m
    }

    #[inline(always)]
    fn interior_secant(d_prev: f64, d_next: f64, w1: f64, w2: f64, wsum: f64) -> f64 {
        let prod = d_prev * d_next;
        if prod <= 0.0 {
            0.0
        } else {
            (wsum * prod) / (w1 * d_next + w2 * d_prev)
        }
    }

    let mut h_prev = t[1] - t[0];
    let inv_h0 = 1.0 / h_prev;
    let mut dpx = (yx[1] - yx[0]) * inv_h0;
    let mut dpy = (yy[1] - yy[0]) * inv_h0;
    let mut dpz = (yz[1] - yz[0]) * inv_h0;
    let mut dpyaw = (yyaw[1] - yyaw[0]) * inv_h0;
    let mut dpp = (yp[1] - yp[0]) * inv_h0;

    let h1 = t[2] - t[1];
    let inv_h1 = 1.0 / h1;
    let d1x = (yx[2] - yx[1]) * inv_h1;
    let d1y = (yy[2] - yy[1]) * inv_h1;
    let d1z = (yz[2] - yz[1]) * inv_h1;
    let d1yaw = (yyaw[2] - yyaw[1]) * inv_h1;
    let d1p = (yp[2] - yp[1]) * inv_h1;

    // Left endpoint (`i = 0`)
    {
        let inv_sum = 1.0 / (h_prev + h1);
        let c0 = (2.0 * h_prev + h1) * inv_sum;
        let c1 = h_prev * inv_sum;
        mx.push(endpoint(dpx, d1x, c0, c1));
        my.push(endpoint(dpy, d1y, c0, c1));
        mz.push(endpoint(dpz, d1z, c0, c1));
        myaw.push(endpoint(dpyaw, d1yaw, c0, c1));
        mp.push(endpoint(dpp, d1p, c0, c1));
    }

    // Interior knots (`i = 1..n-1`), carrying secants forward (`d_prev <- d_next`)
    let mut prev_h_for_end = h_prev;
    let mut prev_dpx = dpx;
    let mut prev_dpy = dpy;
    let mut prev_dpz = dpz;
    let mut prev_dpyaw = dpyaw;
    let mut prev_dpp = dpp;
    for i in 1..n - 1 {
        let (h_next, dnx, dny, dnz, dnyaw, dnp) = if i == 1 {
            (h1, d1x, d1y, d1z, d1yaw, d1p)
        } else {
            let hn = t[i + 1] - t[i];
            let inv_hn = 1.0 / hn;
            (
                hn,
                (yx[i + 1] - yx[i]) * inv_hn,
                (yy[i + 1] - yy[i]) * inv_hn,
                (yz[i + 1] - yz[i]) * inv_hn,
                (yyaw[i + 1] - yyaw[i]) * inv_hn,
                (yp[i + 1] - yp[i]) * inv_hn,
            )
        };
        let w1 = 2.0 * h_next + h_prev;
        let w2 = h_next + 2.0 * h_prev;
        let wsum = w1 + w2;
        mx.push(interior_secant(dpx, dnx, w1, w2, wsum));
        my.push(interior_secant(dpy, dny, w1, w2, wsum));
        mz.push(interior_secant(dpz, dnz, w1, w2, wsum));
        myaw.push(interior_secant(dpyaw, dnyaw, w1, w2, wsum));
        mp.push(interior_secant(dpp, dnp, w1, w2, wsum));
        prev_h_for_end = h_prev;
        prev_dpx = dpx;
        prev_dpy = dpy;
        prev_dpz = dpz;
        prev_dpyaw = dpyaw;
        prev_dpp = dpp;
        h_prev = h_next;
        dpx = dnx;
        dpy = dny;
        dpz = dnz;
        dpyaw = dnyaw;
        dpp = dnp;
    }

    // Right endpoint (`i = n - 1`), reusing final two carried secants (`dpx` = last, `prev_dpx` = prev)
    {
        let inv_sum = 1.0 / (h_prev + prev_h_for_end);
        let c0 = (2.0 * h_prev + prev_h_for_end) * inv_sum;
        let c1 = h_prev * inv_sum;
        mx.push(endpoint(dpx, prev_dpx, c0, c1));
        my.push(endpoint(dpy, prev_dpy, c0, c1));
        mz.push(endpoint(dpz, prev_dpz, c0, c1));
        myaw.push(endpoint(dpyaw, prev_dpyaw, c0, c1));
        mp.push(endpoint(dpp, prev_dpp, c0, c1));
    }
}

/// Exact Valve TF2 per-class standing & ducking eye heights (`tf_shareddefs.cpp`
/// `g_aPlayerClassData` `m_vecViewOffset` / `VEC_DUCK_VIEW`).
#[inline]
pub(crate) fn tf2_class_view_offset_z(class_id: u8, ducking: bool) -> f32 {
    if ducking {
        return 45.0;
    }
    match class_id {
        1 => 65.0,             // Scout
        2 | 5 | 6 | 8 => 75.0, // Sniper, Medic, Heavy, Spy
        _ => 68.0,             // Soldier, Demoman, Pyro, Engineer
    }
}

/// Re-bind `OBS_MODE_IN_EYE` (4) and `OBS_MODE_CHASE` (5) spectator POV camera poses onto the
/// C¹ monotonic Fritsch-Butland PCHIP-smoothed `player_tracks` of `pov_obs_target`, using exact
/// server-synced spectator eye height (`obs_pov_vz`) / TF2 class standing & ducking eye height.
/// Eliminates both raw remote-entity 2-5 tick position/angle freezes and stale low `tp.view_offset_z`!
fn finalize_spectator_pov_camera(
    ticks: &mut [TimelineTick],
    player_tracks: &[PlayerTrack],
    obs_pov_vz: &[f32],
    tick_interval: f32,
) {
    if ticks.is_empty() || player_tracks.is_empty() {
        return;
    }
    let mut track_by_eid = [u16::MAX; 128];
    for (ti, tr) in player_tracks.iter().enumerate() {
        if (tr.entity_id as usize) < 128 {
            track_by_eid[tr.entity_id as usize] = ti as u16;
        }
    }
    let mut cursors = vec![0usize; player_tracks.len()];
    let mut prev_mode = 0u8;
    let mut prev_tgt = 0u8;
    let mut prev_tick = i32::MIN / 2;
    let mut cur_vz = 68.0f32;
    let max_vz_rate = 160.0f32; // Smooth ~0.15s duck/stand transition (HU/s)

    for (i, ts) in ticks.iter_mut().enumerate() {
        let mode = ts.pov_obs_mode;
        let tgt = ts.pov_obs_target;
        if !matches!(mode, 4 | 5) || tgt == 0 || (tgt as usize) >= 128 {
            prev_mode = mode;
            prev_tgt = tgt;
            prev_tick = ts.tick;
            continue;
        }
        let ti = track_by_eid[tgt as usize];
        if ti == u16::MAX {
            prev_mode = mode;
            prev_tgt = tgt;
            prev_tick = ts.tick;
            continue;
        }
        let tr = &player_tracks[ti as usize];
        if ts.tick < tr.min_tick || ts.tick > tr.max_tick || tr.ticks.is_empty() {
            prev_mode = mode;
            prev_tgt = tgt;
            prev_tick = ts.tick;
            continue;
        }

        // O(1) advancing cursor lookup in `tr.ticks`
        let n = tr.ticks.len();
        let mut c = cursors[ti as usize].min(n - 1);
        while c + 1 < n && tr.ticks[c + 1] <= ts.tick {
            c += 1;
        }
        if tr.ticks[c] > ts.tick {
            c = tr.ticks.partition_point(|&t| t <= ts.tick).saturating_sub(1);
        }
        cursors[ti as usize] = c;

        let sampled = if tr.ticks[c] == ts.tick {
            Some(tr.samples[c])
        } else if c + 1 < n && tr.ticks[c] < ts.tick && ts.tick < tr.ticks[c + 1] {
            let gap = tr.ticks[c + 1] - tr.ticks[c];
            if gap > 0 && gap <= 16 {
                let sa = tr.samples[c];
                let sb = tr.samples[c + 1];
                if dist3_sq(sa.origin, sb.origin) < 256.0 * 256.0 {
                    let u = (ts.tick - tr.ticks[c]) as f32 / gap as f32;
                    let mut s = sa;
                    s.origin = lerp3(sa.origin, sb.origin, u);
                    s.pitch = lerp_angle(sa.pitch, sb.pitch, u);
                    s.yaw = lerp_angle(sa.yaw, sb.yaw, u);
                    Some(s)
                } else {
                    Some(sa)
                }
            } else {
                None
            }
        } else {
            None
        };

        let Some(tp) = sampled else {
            prev_mode = mode;
            prev_tgt = tgt;
            prev_tick = ts.tick;
            continue;
        };

        let desired_vz = if tp.is_alive() {
            if mode == 5 {
                // Exact Valve `C_BasePlayer::GetChaseCamViewOffset` (`c_baseplayer.cpp:1429`):
                // `VEC_VIEW` (72 HU) standing / `VEC_DUCK_VIEW` (45 HU) ducking!
                if tp.is_ducking() { 45.0 } else { 72.0 }
            } else {
                let stand = tf2_class_view_offset_z(tp.class_id, false);
                let raw_vz = obs_pov_vz.get(i).copied().unwrap_or(0.0);
                if raw_vz >= 38.0 && raw_vz <= stand + 4.0 {
                    raw_vz.min(stand)
                } else {
                    tf2_class_view_offset_z(tp.class_id, tp.is_ducking())
                }
            }
        } else {
            14.0
        };

        let continuous = mode == prev_mode && tgt == prev_tgt && (ts.tick - prev_tick) <= 12;
        if continuous {
            let dt = ((ts.tick - prev_tick).max(1) as f32) * tick_interval.max(0.005);
            let max_step = max_vz_rate * dt;
            let diff = desired_vz - cur_vz;
            cur_vz += diff.clamp(-max_step, max_step);
        } else {
            cur_vz = desired_vz;
        }

        ts.pov_obs_vz = cur_vz;
        ts.pov_origin = [tp.origin[0], tp.origin[1], tp.origin[2] + cur_vz];
        // Valve `CalcInEyeCamView` (`c_baseplayer.cpp:1728`) uses `target->EyeAngles() + GetPunchAngle()`;
        // `cmd_info.view_angles` can stall for 6-10 ticks during remote target turns!
        // `OBS_MODE_CHASE` (5) keeps the spectator's own orbit angles from `cmd_info`.
        if mode == 4 && tp.is_alive() {
            ts.pov_angles = [
                (tp.pitch + ts.pov_punch[0]).clamp(-89.0, 89.0),
                wrap_angle_360(tp.yaw + ts.pov_punch[1]),
                ts.pov_punch[2],
            ];
        }

        prev_mode = mode;
        prev_tgt = tgt;
        prev_tick = ts.tick;
    }
}

/// Align server-confirmed POV Sniper scope-in transitions (`!is_zoomed -> is_zoomed`) back to
/// the local player's recorded `dem_usercmd` `IN_ATTACK2` press tick (`t_cmd`), matching live TF2's
/// immediate client-side zoom prediction (`CL_RunPrediction`) instead of waiting for online RTT.
fn finalize_pov_predicted_zoom(
    ticks: &mut [TimelineTick],
    pov_hud_states: &mut Vec<PovHudSnapshot>,
    player_tracks: &mut [PlayerTrack],
    pov_entity_id: Option<u16>,
    pov_in_attack2_edges: &[i32],
    tick_interval: f32,
) {
    let Some(pov_eid) = pov_entity_id else {
        return;
    };
    if ticks.is_empty() || pov_in_attack2_edges.is_empty() {
        return;
    }
    let Some(tr) = player_tracks
        .iter_mut()
        .find(|t| t.entity_id as u16 == pov_eid)
    else {
        return;
    };
    if tr.ticks.len() < 2 {
        return;
    }
    let tick_dt = tick_interval.max(0.005);
    let max_rtt_ticks = (0.18 / tick_dt).round() as i32; // up to ~180 ms online RTT
    let zoom_dur = 0.10f32; // Valve TF_WEAPON_SNIPERRIFLE_ZOOM_TIME
    let zoom_spline_ticks = (zoom_dur / tick_dt).ceil() as i32 + 2;

    for i in 1..tr.samples.len() {
        let prev = tr.samples[i - 1];
        let cur = tr.samples[i];
        if prev.is_zoomed() || !cur.is_zoomed() || !cur.is_alive() || cur.class_id != 2 {
            continue;
        }
        let t_srv = tr.ticks[i];
        let pos = pov_in_attack2_edges.partition_point(|&t| t < t_srv);
        if pos == 0 {
            continue;
        }
        let t_cmd = pov_in_attack2_edges[pos - 1];
        let rtt = t_srv - t_cmd;
        if rtt <= 0 || rtt > max_rtt_ticks {
            continue;
        }
        let start_p = tr.ticks.partition_point(|&t| t < t_cmd);
        if start_p >= i || tr.ticks[start_p] > t_cmd + 1 {
            continue;
        }
        let valid_span = (start_p..i).all(|k| {
            let s = tr.samples[k];
            s.is_alive() && s.class_id == 2 && !s.is_zoomed()
        });
        if !valid_span {
            continue;
        }
        let ti_cmd = ticks.partition_point(|ts| ts.tick < t_cmd);
        let ti_srv = ticks.partition_point(|ts| ts.tick < t_srv);
        if ti_cmd >= ticks.len() || ti_srv >= ticks.len() {
            continue;
        }
        if (ti_cmd..=ti_srv).any(|k| ticks[k].pov_obs_mode != 0) {
            continue;
        }
        {
            let sm = tr.samples.make_mut();
            for k in start_p..i {
                sm[k].cond |= 1 << 1;
            }
        }
        let max_end_tick = t_srv + zoom_spline_ticks;
        let mut p_cursor = start_p;
        for ts in &mut ticks[ti_cmd..] {
            if ts.tick > max_end_tick || ts.pov_obs_mode != 0 {
                break;
            }
            while p_cursor + 1 < tr.ticks.len() && tr.ticks[p_cursor + 1] <= ts.tick {
                p_cursor += 1;
            }
            if !tr.samples[p_cursor].is_zoomed() {
                break;
            }
            let elapsed = ((ts.tick - t_cmd) as f32) * tick_dt;
            let new_fov = if elapsed < zoom_dur {
                let u = (elapsed / zoom_dur).clamp(0.0, 1.0);
                let s = u * u * (3.0 - 2.0 * u);
                90.0 + (20.0 - 90.0) * s
            } else {
                20.0
            };
            let mut hud = pov_hud_states
                .get(ts.pov_hud_idx as usize)
                .copied()
                .unwrap_or_default();
            if hud.active_fov_43 != new_fov {
                hud.active_fov_43 = new_fov;
                if pov_hud_states.last() == Some(&hud) {
                    ts.pov_hud_idx = (pov_hud_states.len() - 1) as u32;
                } else {
                    ts.pov_hud_idx = pov_hud_states.len() as u32;
                    pov_hud_states.push(hud);
                }
            }
        }
    }
}

const PMETA_STRAIGHT: u8 = 1 << 0;
const PMETA_HAS_EXACT_IV: u8 = 1 << 1;

#[inline]
fn source_angles_forward_local(pitch_deg: f32, yaw_deg: f32) -> [f32; 3] {
    let (sp, cp) = pitch_deg.to_radians().sin_cos();
    let (sy, cy) = yaw_deg.to_radians().sin_cos();
    [cp * cy, cp * sy, -sp]
}

/// Compute a projectile's intrinsic unit forward direction from its 12-bit `m_vInitialVelocity`
/// (valid when undeflected) and 6-bit `m_angRotation` (updated on airblast deflection).
/// Returns `(unit_dir, has_exact_iv)`.
#[inline]
fn compute_projectile_intrinsic_dir(pr: &ProjectileState) -> ([f32; 3], bool) {
    let ang_valid = pr.angles != [0.0; 3];
    let ang_fwd = if ang_valid {
        source_angles_forward_local(pr.angles[0], pr.angles[1])
    } else {
        [1.0, 0.0, 0.0]
    };
    if pr.deflected == 0 {
        let iv = pr.initial_vel;
        let lsq = iv[0] * iv[0] + iv[1] * iv[1] + iv[2] * iv[2];
        if lsq > 1.0 {
            let inv = 1.0 / lsq.sqrt();
            let iv_dir = [iv[0] * inv, iv[1] * inv, iv[2] * inv];
            if !ang_valid {
                return (iv_dir, true);
            }
            let dot = iv_dir[0] * ang_fwd[0] + iv_dir[1] * ang_fwd[1] + iv_dir[2] * ang_fwd[2];
            if dot > 0.90 {
                return (iv_dir, true);
            }
            return (ang_fwd, false);
        }
    }
    (ang_fwd, false)
}

struct ActiveProjLeg {
    entity_id: u16,
    serial: u16,
    team: u8,
    deflected: u8,
    is_straight: bool,
    has_exact_iv: bool,
    last_tick: i32,
    last_origin: [f32; 3],
    indices: Vec<u32>,
}

fn flush_proj_leg(leg: &ActiveProjLeg, projs: &mut [ProjectileSnapshot]) {
    let m = leg.indices.len();
    if m <= 1 {
        // Single-tick projectile already retains its intrinsic `m_vInitialVelocity`/`m_angRotation` dir.
        return;
    }

    if leg.is_straight {
        let first = projs[leg.indices[0] as usize];
        let last = projs[leg.indices[m - 1] as usize];
        let td = [
            last.origin[0] - first.origin[0],
            last.origin[1] - first.origin[1],
            last.origin[2] - first.origin[2],
        ];
        let tlen_sq = td[0] * td[0] + td[1] * td[1] + td[2] * td[2];
        let candidate = if leg.has_exact_iv {
            Some(first.dir)
        } else if tlen_sq >= 16.0 {
            let inv = 1.0 / tlen_sq.sqrt();
            Some([td[0] * inv, td[1] * inv, td[2] * inv])
        } else {
            None
        };
        if let Some(cdir) = candidate {
            // Confirm straight-line flight (guards against custom-server homing rockets).
            let mut is_linear = true;
            if tlen_sq >= 16.0 {
                let inv = 1.0 / tlen_sq.sqrt();
                let tdir = [td[0] * inv, td[1] * inv, td[2] * inv];
                if tdir[0] * cdir[0] + tdir[1] * cdir[1] + tdir[2] * cdir[2] < 0.90 {
                    is_linear = false;
                }
            }
            if is_linear {
                for k in 0..m - 1 {
                    let a = projs[leg.indices[k] as usize].origin;
                    let b = projs[leg.indices[k + 1] as usize].origin;
                    let sd = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
                    let slsq = sd[0] * sd[0] + sd[1] * sd[1] + sd[2] * sd[2];
                    if slsq > 144.0 {
                        let dot = (sd[0] * cdir[0] + sd[1] * cdir[1] + sd[2] * cdir[2])
                            / slsq.sqrt();
                        if dot < 0.80 {
                            is_linear = false;
                            break;
                        }
                    }
                }
            }
            if is_linear {
                for &fi in &leg.indices {
                    projs[fi as usize].dir = cdir;
                }
                return;
            }
        }
    }

    // Curved / ballistic projectiles (flares, arrows, pipes, stickies, homing rockets):
    // compute forward tangent along moving steps, carrying forward the last valid flight
    // direction onto stationary ticks and the final tick before detonation.
    let mut last_valid_dir: Option<[f32; 3]> = None;
    for k in 0..m {
        let fi = leg.indices[k] as usize;
        if k + 1 < m {
            let a = projs[fi].origin;
            let b = projs[leg.indices[k + 1] as usize].origin;
            let sd = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
            let slsq = sd[0] * sd[0] + sd[1] * sd[1] + sd[2] * sd[2];
            if slsq > 1.0 {
                let inv = 1.0 / slsq.sqrt();
                let d = [sd[0] * inv, sd[1] * inv, sd[2] * inv];
                projs[fi].dir = d;
                last_valid_dir = Some(d);
            } else if let Some(prev_d) = last_valid_dir {
                projs[fi].dir = prev_d;
            }
        } else if let Some(prev_d) = last_valid_dir {
            projs[fi].dir = prev_d;
        }
    }
}

/// Populate exact, non-snapping `ProjectileSnapshot::dir` vectors for every live projectile tick
/// (including final ticks before detonation, steep vertical rocket jumps, stationary stickies/arrows,
/// and Pyro airblast deflection legs) in O(N) time.
fn finalize_projectile_directions(
    ticks: &[TimelineTick],
    projs: &mut [ProjectileSnapshot],
    proj_meta: &[u8],
) {
    if ticks.is_empty() || projs.is_empty() {
        return;
    }
    let mut slot_leg = vec![u16::MAX; 2048];
    let mut seen_stamp = vec![0u32; 2048];
    let mut legs: Vec<ActiveProjLeg> = Vec::with_capacity(32);
    let mut free_legs: Vec<u16> = Vec::with_capacity(32);
    let mut active_eids: Vec<u16> = Vec::with_capacity(32);

    for (ti, tk) in ticks.iter().enumerate() {
        let stamp = (ti as u32) + 1;
        let start = tk.proj_start as usize;
        let end = start + tk.proj_len as usize;
        for flat_idx in start..end {
            let p = projs[flat_idx];
            let eid = p.entity_id as usize;
            if eid >= 2048 {
                continue;
            }
            seen_stamp[eid] = stamp;
            let meta = proj_meta.get(flat_idx).copied().unwrap_or(0);
            let is_straight = (meta & PMETA_STRAIGHT) != 0;
            let has_exact_iv = (meta & PMETA_HAS_EXACT_IV) != 0;
            let deflected = meta >> 4;

            let cur_li = slot_leg[eid];
            if cur_li != u16::MAX {
                let leg = &mut legs[cur_li as usize];
                let continuous = leg.serial == p.serial
                    && leg.team == p.team
                    && leg.deflected == deflected
                    && tk.tick - leg.last_tick <= 4
                    && dist3_sq(leg.last_origin, p.origin) < 256.0 * 256.0;
                if continuous {
                    leg.last_tick = tk.tick;
                    leg.last_origin = p.origin;
                    leg.indices.push(flat_idx as u32);
                } else {
                    flush_proj_leg(leg, projs);
                    leg.serial = p.serial;
                    leg.team = p.team;
                    leg.deflected = deflected;
                    leg.is_straight = is_straight;
                    leg.has_exact_iv = has_exact_iv;
                    leg.last_tick = tk.tick;
                    leg.last_origin = p.origin;
                    leg.indices.clear();
                    leg.indices.push(flat_idx as u32);
                }
            } else {
                let li = if let Some(recycled) = free_legs.pop() {
                    let leg = &mut legs[recycled as usize];
                    leg.entity_id = p.entity_id;
                    leg.serial = p.serial;
                    leg.team = p.team;
                    leg.deflected = deflected;
                    leg.is_straight = is_straight;
                    leg.has_exact_iv = has_exact_iv;
                    leg.last_tick = tk.tick;
                    leg.last_origin = p.origin;
                    leg.indices.clear();
                    leg.indices.push(flat_idx as u32);
                    recycled
                } else {
                    let idx = legs.len() as u16;
                    let mut indices = Vec::with_capacity(16);
                    indices.push(flat_idx as u32);
                    legs.push(ActiveProjLeg {
                        entity_id: p.entity_id,
                        serial: p.serial,
                        team: p.team,
                        deflected,
                        is_straight,
                        has_exact_iv,
                        last_tick: tk.tick,
                        last_origin: p.origin,
                        indices,
                    });
                    idx
                };
                slot_leg[eid] = li;
                active_eids.push(p.entity_id);
            }
        }

        // Flush any projectile leg absent from this tick (detonated / left PVS).
        let mut i = 0;
        while i < active_eids.len() {
            let eid = active_eids[i] as usize;
            if seen_stamp[eid] != stamp {
                let li = slot_leg[eid];
                slot_leg[eid] = u16::MAX;
                if li != u16::MAX {
                    flush_proj_leg(&legs[li as usize], projs);
                    free_legs.push(li);
                }
                active_eids.swap_remove(i);
            } else {
                i += 1;
            }
        }
    }

    for &eid_u16 in &active_eids {
        let li = slot_leg[eid_u16 as usize];
        if li != u16::MAX {
            flush_proj_leg(&legs[li as usize], projs);
        }
    }
}

/// Map a networked `CTEPlayerAnimEvent` (`PlayerAnimEvent_t`, `m_nData`) pair into a
/// canonical `PlayerAnimEventKind` (`multiplayer_animstate.h` + `tf_weapon_knife.cpp:510`).
#[inline]
pub(crate) fn classify_player_anim_event(event: u8, ev_data: u16) -> Option<PlayerAnimEventKind> {
    match event {
        0 | 2 => Some(PlayerAnimEventKind::AttackPrimary),
        1 => Some(PlayerAnimEventKind::AttackSecondary),
        3 => Some(PlayerAnimEventKind::Reload),
        4 => Some(PlayerAnimEventKind::ReloadLoop),
        5 => Some(PlayerAnimEventKind::ReloadEnd),
        6 => Some(PlayerAnimEventKind::Jump),
        9..=14 => Some(PlayerAnimEventKind::Flinch),
        15 => Some(PlayerAnimEventKind::DoubleJump),
        // Valve `CTFKnife::SendPlayerAnimEvent` (`tf_weapon_knife.cpp:510`):
        // backstabs emit `PLAYERANIMEVENT_CUSTOM_GESTURE` (20) with
        // `ACT_MP_ATTACK_STAND_SECONDARYFIRE` (1088) -> `Melee_Overhand_Swing`.
        20 if matches!(ev_data, 1088 | 1092 | 1095 | 1258) => {
            Some(PlayerAnimEventKind::AttackSecondary)
        }
        23 => Some(PlayerAnimEventKind::AttackPre),
        24 => Some(PlayerAnimEventKind::AttackPost),
        39 | 40 => Some(PlayerAnimEventKind::AttackPrimarySuper),
        _ => None,
    }
}

// =============================================================================
// BINARY DISK CACHE (`tl_<fp>.dftl`) FOR INSTANT DEMO TIMELINE RELOAD
// =============================================================================

const TIMELINE_CACHE_MAGIC: &[u8; 8] = b"DFTL0001";

impl DemoTimeline {
    fn filter_highlights_pov(
        all_highlights: &[Highlight],
        pov_userids: &[u16],
    ) -> (Vec<Highlight>, Vec<ClipWindow>) {
        let cfg = AnalyzerConfig::default();
        let filtered: Vec<Highlight> = all_highlights
            .iter()
            .filter(|h| pov_userids.binary_search(&h.attacker_userid).is_ok())
            .cloned()
            .collect();
        let clips = crate::analyzer::build_clip_windows(
            &filtered,
            cfg.clip_pad_before,
            cfg.clip_pad_after,
        );
        (filtered, clips)
    }

    fn cache_key(path: &Path) -> Option<(std::path::PathBuf, u64)> {
        if !crate::cache::enabled() {
            return None;
        }
        let fp = crate::cache::file_fingerprint(path)?;
        let cpath = crate::cache::cache_path("tl", fp, "dftl")?;
        Some((cpath, fp))
    }

    pub(crate) fn save_cached(&self, path: &Path, fp: u64) {
        let _ = crate::cache::save_atomic(
            path,
            TIMELINE_CACHE_MAGIC,
            crate::cache::CACHE_ABI_VERSION,
            fp,
            |w| self.write_binary(w),
        );
    }

    pub(crate) fn load_cached(path: &Path, fp: u64, pov_only_highlights: bool) -> Option<Self> {
        let mut r = crate::cache::BinReader::open(
            path,
            TIMELINE_CACHE_MAGIC,
            crate::cache::CACHE_ABI_VERSION,
            fp,
        )?;
        let tl = Self::read_binary(&mut r, pov_only_highlights)?;
        if !r.is_eof() {
            return None;
        }
        Some(tl)
    }

    fn write_binary<W: std::io::Write>(
        &self,
        w: &mut crate::cache::BinWriter<W>,
    ) -> std::io::Result<()> {
        // Header
        w.write_i32(self.header.demo_protocol)?;
        w.write_i32(self.header.network_protocol)?;
        w.write_str(&self.header.server_name)?;
        w.write_str(&self.header.client_name)?;
        w.write_str(&self.header.map_name)?;
        w.write_str(&self.header.game_directory)?;
        w.write_f32(self.header.playback_time)?;
        w.write_i32(self.header.playback_ticks)?;
        w.write_i32(self.header.playback_frames)?;
        w.write_i32(self.header.signon_length)?;

        w.write_f32(self.tick_interval)?;
        w.write_bool(self.is_stv)?;
        w.write_opt(self.pov_entity_id.as_ref(), |w, &v| w.write_u16(v))?;
        w.write_pod_slice(&self.pov_userids)?;

        w.write_vec(&self.player_names, |w, s| w.write_str(s))?;
        w.write_vec(&self.model_precache, |w, s| w.write_str(s))?;
        w.write_vec(&self.dynamic_models, |w, s| w.write_str(s))?;
        w.write_vec(&self.materials, |w, s| w.write_str(s))?;
        w.write_vec(&self.sound_precache, |w, s| w.write_str(s))?;

        // Zero-copy POD bulk streams
        w.write_pod_slice(&self.sounds)?;
        w.write_pod_slice(&self.ticks)?;
        w.write_pod_slice(&self.pov_hud_states)?;
        w.write_pod_slice(&self.pov_bob_keys)?;

        // Player tracks (100% zero-copy POD!)
        w.write_vec(&self.player_tracks, |w, tr| {
            w.write_u8(tr.entity_id)?;
            w.write_i32(tr.min_tick)?;
            w.write_i32(tr.max_tick)?;
            w.write_pod_slice(&tr.ticks)?;
            w.write_pod_slice(&tr.samples)?;
            w.write_pod_slice(&tr.sim_lead)?;
            w.write_pod_slice(&tr.burn_runs)
        })?;
        w.write_pod(&self.player_track_by_eid)?;

        // Projectiles (zero-copy POD!)
        w.write_pod_slice(&self.projectiles_flat)?;

        // Dynamic prop tracks (zero-copy POD!)
        w.write_vec(&self.prop_tracks, |w, tr| {
            w.write_u16(tr.entity_id)?;
            w.write_i32(tr.min_tick)?;
            w.write_i32(tr.max_tick)?;
            w.write_pod_slice(&tr.ticks)?;
            w.write_pod_slice(&tr.states)
        })?;

        w.write_pod_slice(&self.observed_prop_seeds)?;

        // Objective resource
        w.write_pod_slice(&self.objective_ticks)?;
        w.write_vec(&self.objective_states, |w, o| {
            w.write_bool(o.valid)?;
            w.write_u8(o.num_control_points)?;
            w.write_pod(&o.owner)?;
            w.write_pod(&o.capping_team)?;
            w.write_u8(o.cp_locked)?;
            w.write_u8(o.cp_visible)?;
            w.write_u8(o.cp_in_mini_round)?;
            w.write_pod(&o.path_distance)?;
            w.write_pod(&o.lazy_cap_perc)?;
            w.write_u8(o.cp_blocked)?;
            w.write_pod(&o.num_team_members)?;
            w.write_pod(&o.team_icons)?;
            w.write_pod(&o.team_overlays)?;
            w.write_pod(&o.unlock_times)?;
            w.write_pod(&o.cp_timer_times)?;
            w.write_pod(&o.cap_layout)?;
            w.write_u8(o.cap_layout_len)?;
            w.write_f32(o.custom_pos_x)?;
            w.write_f32(o.custom_pos_y)?;
            w.write_pod(&o.team_can_cap)?;
            w.write_bool(o.team_can_cap_valid)?;
            w.write_pod(&o.prev_points)
        })?;

        // Match HUD
        w.write_pod_slice(&self.match_hud_ticks)?;
        let write_rt = |w: &mut crate::cache::BinWriter<W>,
                        t: &crate::entity::RoundTimerState|
         -> std::io::Result<()> {
            w.write_bool(t.active)?;
            w.write_f32(t.end_time)?;
            w.write_f32(t.time_remaining)?;
            w.write_i16(t.max_length)?;
            w.write_bool(t.paused)?;
            w.write_bool(t.is_disabled)?;
            w.write_bool(t.in_setup)?;
            w.write_bool(t.show_in_hud)?;
            w.write_u8(t.state)
        };
        let write_tw = |w: &mut crate::cache::BinWriter<W>,
                        t: &crate::entity::TrainWatcherState|
         -> std::io::Result<()> {
            w.write_bool(t.active)?;
            w.write_f32(t.progress)?;
            w.write_i8(t.speed_level)?;
            w.write_u8(t.num_cappers)?;
            w.write_f32(t.recede_time)?;
            w.write_u16(t.glow_ent)?;
            w.write_u8(t.team)
        };
        w.write_vec(&self.match_hud_states, |w, m| {
            w.write_bool(m.valid)?;
            w.write_bool(m.is_koth)?;
            w.write_bool(m.in_setup)?;
            w.write_bool(m.in_overtime)?;
            w.write_u8(m.round_state)?;
            w.write_i8(m.match_group_type)?;
            w.write_i32(m.server_tick_offset)?;
            write_rt(w, &m.main_timer)?;
            write_rt(w, &m.red_koth_timer)?;
            write_rt(w, &m.blu_koth_timer)?;
            write_tw(w, &m.escort)?;
            write_tw(w, &m.escort_red)?;
            w.write_i16(m.red_score)?;
            w.write_i16(m.blu_score)?;
            for fl in &m.flags {
                w.write_bool(fl.active)?;
                w.write_u8(fl.team)?;
                w.write_u8(fl.status)?;
                w.write_u8(fl.owner_entity)?;
                w.write_f32x3(fl.origin)?;
            }
            w.write_u64(m.pr_connected_mask)?;
            w.write_pod(&m.pr_team)?;
            w.write_pod(&m.pr_class)?;
            w.write_u64(m.pr_alive_mask)?;
            w.write_pod(&m.pr_health)?;
            w.write_pod(&m.pr_max_health)?;
            w.write_pod(&m.pr_respawn_time)?;
            w.write_pod(&m.pr_score)?;
            w.write_pod(&m.pr_streaks)?;
            w.write_f32(m.map_reset_time)?;
            w.write_i16(m.mp_timelimit_mins)?;
            w.write_u8(m.mp_winlimit)?;
            w.write_bool(m.is_attack_defend_map)
        })?;

        // Flat zero-copy POD combat & event streams!
        w.write_pod_slice(&self.wearables_flat)?;
        w.write_pod_slice(&self.medibeams_flat)?;
        w.write_pod_slice(&self.explosions)?;
        w.write_pod_slice(&self.blood_events)?;
        w.write_pod_slice(&self.ragdolls)?;
        w.write_pod_slice(&self.damage_numbers)?;
        w.write_pod_slice(&self.airblasts)?;
        w.write_pod_slice(&self.muzzle_flashes)?;
        w.write_pod_slice(&self.tracers)?;
        w.write_pod_slice(&self.sniper_rails)?;
        w.write_pod_slice(&self.damage_indicators)?;
        w.write_pod_slice(&self.weapon_cosmetics)?;
        w.write_pod_slice(&self.pov_cp_touch)?;
        w.write_pod_slice(&self.anim_events)?;

        // Compact deduplicated string table for kills & HUD feed events
        let mut str_pool: Vec<&str> = Vec::with_capacity(64);
        let mut str_map: FxHashMap<&str, u32> = FxHashMap::default();
        fn intern_str<'a>(
            s: &'a str,
            pool: &mut Vec<&'a str>,
            map: &mut FxHashMap<&'a str, u32>,
        ) -> u32 {
            if let Some(&id) = map.get(s) {
                id
            } else {
                let id = pool.len() as u32;
                pool.push(s);
                map.insert(s, id);
                id
            }
        }
        let kill_str_ids: Vec<[u32; 4]> = self
            .kills
            .iter()
            .map(|k| {
                [
                    intern_str(&k.attacker, &mut str_pool, &mut str_map),
                    intern_str(&k.assister, &mut str_pool, &mut str_map),
                    intern_str(&k.victim, &mut str_pool, &mut str_map),
                    intern_str(&k.weapon, &mut str_pool, &mut str_map),
                ]
            })
            .collect();
        let feed_str_ids: Vec<[u32; 4]> = self
            .feed_events
            .iter()
            .map(|f| {
                [
                    intern_str(&f.killer_name, &mut str_pool, &mut str_map),
                    intern_str(&f.assister_name, &mut str_pool, &mut str_map),
                    intern_str(&f.victim_name, &mut str_pool, &mut str_map),
                    intern_str(&f.weapon_or_info, &mut str_pool, &mut str_map),
                ]
            })
            .collect();
        w.write_vec(&str_pool, |w, s| w.write_str(s))?;
        w.write_u32(self.kills.len() as u32)?;
        for (k, ids) in self.kills.iter().zip(kill_str_ids.iter()) {
            w.write_i32(k.tick)?;
            w.write_u32(ids[0])?;
            w.write_u32(ids[1])?;
            w.write_u32(ids[2])?;
            w.write_u32(ids[3])?;
            w.write_u8(k.attacker_entity)?;
            w.write_u8(k.assister_entity)?;
            w.write_u8(k.victim_entity)?;
            w.write_u8(k.attacker_team)?;
            w.write_u8(k.assister_team)?;
            w.write_u8(k.victim_team)?;
            w.write_i32(k.custom_kill)?;
            w.write_i32(k.damage_bits)?;
            w.write_i32(k.death_flags)?;
            w.write_i32(k.crit_type)?;
            w.write_u16(k.kill_streak_wep)?;
            w.write_u16(k.kill_streak_total)?;
            w.write_u16(k.kill_streak_victim)?;
            w.write_u8(k.penetrate_count)?;
            w.write_bool(k.silent_kill)?;
        }
        w.write_u32(self.feed_events.len() as u32)?;
        for (f, ids) in self.feed_events.iter().zip(feed_str_ids.iter()) {
            w.write_i32(f.tick)?;
            w.write_u8(f.kind as u8)?;
            w.write_u32(ids[0])?;
            w.write_u32(ids[1])?;
            w.write_u32(ids[2])?;
            w.write_u32(ids[3])?;
            w.write_u8(f.killer_entity)?;
            w.write_u8(f.assister_entity)?;
            w.write_u8(f.victim_entity)?;
            w.write_u8(f.killer_team)?;
            w.write_u8(f.assister_team)?;
            w.write_u8(f.victim_team)?;
            w.write_bool(f.local_involved)?;
            w.write_i32(f.custom_kill)?;
            w.write_i32(f.damage_bits)?;
            w.write_i32(f.death_flags)?;
            w.write_i32(f.crit_type)?;
            w.write_u16(f.streak_count)?;
            w.write_u8(f.penetrate_count)?;
            w.write_bool(f.silent_kill)?;
            w.write_i32(f.extra_int)?;
        }

        // Persist full unfiltered `all_highlights` so POV and All modes share one cache file!
        w.write_vec(&self.all_highlights, |w, h| {
            let kind_u8: u8 = match h.kind {
                crate::analyzer::HighlightKind::MultiKill => 0,
                crate::analyzer::HighlightKind::Airshot => 1,
                crate::analyzer::HighlightKind::AirHeadshot => 2,
                crate::analyzer::HighlightKind::UberDrop => 3,
                crate::analyzer::HighlightKind::FlickHeadshot => 4,
                crate::analyzer::HighlightKind::LongRangeDirect => 5,
                crate::analyzer::HighlightKind::MarketGarden => 6,
            };
            w.write_u8(kind_u8)?;
            w.write_u32(h.score)?;
            w.write_i32(h.start_tick)?;
            w.write_i32(h.peak_tick)?;
            w.write_i32(h.end_tick)?;
            w.write_str(&h.attacker)?;
            w.write_u16(h.attacker_userid)?;
            w.write_str(&h.victim)?;
            w.write_str(&h.weapon)?;
            w.write_str(&h.detail)?;
            w.write_opt(h.attacker_pos.as_ref(), |w, &v| w.write_f32x3(v))?;
            w.write_opt(h.victim_pos.as_ref(), |w, &v| w.write_f32x3(v))?;
            w.write_opt(h.distance_hu.as_ref(), |w, &v| w.write_f32(v))?;
            w.write_opt(h.airtime_ticks.as_ref(), |w, &v| w.write_u32(v))?;
            w.write_opt(h.air_height_hu.as_ref(), |w, &v| w.write_f32(v))?;
            w.write_opt(h.flick_deg.as_ref(), |w, &v| w.write_f32(v))?;
            w.write_opt(h.uber_pct.as_ref(), |w, &v| w.write_f32(v))
        })?;

        // UsedDemoModels
        w.write_pod_slice(&self.used_models.weapons)?;
        w.write_pod_slice(&self.used_models.wearables)?;
        w.write_vec(&self.used_models.projs, |w, &(mi, sk)| {
            w.write_u16(mi)?;
            w.write_i32(sk)
        })?;
        w.write_vec(&self.used_models.props, |w, &(mi, sk)| {
            w.write_u16(mi)?;
            w.write_i32(sk)
        })?;
        w.write_vec(&self.used_models.vm_seqs_by_arm_mi, |w, (mi, seqs)| {
            w.write_u16(*mi)?;
            w.write_pod_slice(seqs)
        })?;
        w.write_vec(
            &self.used_models.weapon_cosmetics,
            |w, &(cid, mi, team, spec)| {
                w.write_u16(cid)?;
                w.write_u16(mi)?;
                w.write_u8(team)?;
                w.write_pod(&spec)
            },
        )?;
        for &b in &self.used_models.pov_classes {
            w.write_bool(b)?;
        }
        Ok(())
    }

    fn read_binary(r: &mut crate::cache::BinReader, pov_only_highlights: bool) -> Option<Self> {
        let header = DemoHeader {
            demo_protocol: r.read_i32()?,
            network_protocol: r.read_i32()?,
            server_name: r.read_string()?,
            client_name: r.read_string()?,
            map_name: r.read_string()?,
            game_directory: r.read_string()?,
            playback_time: r.read_f32()?,
            playback_ticks: r.read_i32()?,
            playback_frames: r.read_i32()?,
            signon_length: r.read_i32()?,
        };
        let tick_interval = r.read_f32()?;
        let is_stv = r.read_bool()?;
        let pov_entity_id = r.read_opt(|r| r.read_u16())?;
        let pov_userids: Vec<u16> = r.read_pod_vec()?;
        let player_names = r.read_vec(|r| r.read_string())?;
        let model_precache = r.read_vec(|r| r.read_string())?;
        let dynamic_models = r.read_vec(|r| r.read_string())?;
        let materials = r.read_vec(|r| r.read_string())?;
        let sound_precache = r.read_vec(|r| r.read_string())?;

        // Zero-copy mmap PodBufs (0 heap alloc, 0 memcpy, 0 unpack!)
        let sounds: crate::cache::PodBuf<DemoSoundEvent> = r.read_pod_buf()?;
        let ticks: crate::cache::PodBuf<TimelineTick> = r.read_pod_buf()?;
        let pov_hud_states: crate::cache::PodBuf<PackedPovHud> = r.read_pod_buf()?;
        let pov_bob_keys: crate::cache::PodBuf<PovBobKey> = r.read_pod_buf()?;

        let player_tracks = r.read_vec(|r| {
            let entity_id = r.read_u8()?;
            let min_tick = r.read_i32()?;
            let max_tick = r.read_i32()?;
            let ticks: crate::cache::PodBuf<i32> = r.read_pod_buf()?;
            let samples: crate::cache::PodBuf<PlayerSnapshot> = r.read_pod_buf()?;
            let sim_lead: crate::cache::PodBuf<i8> = r.read_pod_buf()?;
            let burn_runs: crate::cache::PodBuf<[i32; 2]> = r.read_pod_buf()?;
            if ticks.len() != samples.len() {
                return None;
            }
            Some(PlayerTrack {
                entity_id,
                min_tick,
                max_tick,
                ticks,
                samples,
                sim_lead,
                burn_runs,
            })
        })?;
        let player_track_by_eid: [u16; 128] = r.read_pod()?;

        let projectiles_flat: crate::cache::PodBuf<PackedProjectile> = r.read_pod_buf()?;

        let prop_tracks = r.read_vec(|r| {
            let entity_id = r.read_u16()?;
            let min_tick = r.read_i32()?;
            let max_tick = r.read_i32()?;
            let ticks: crate::cache::PodBuf<i32> = r.read_pod_buf()?;
            let states: crate::cache::PodBuf<PackedPropState> = r.read_pod_buf()?;
            if ticks.len() != states.len() {
                return None;
            }
            Some(DynamicPropTrack {
                entity_id,
                min_tick,
                max_tick,
                ticks,
                states,
            })
        })?;

        let observed_prop_seeds: crate::cache::PodBuf<ObservedPropSeed> = r.read_pod_buf()?;

        let objective_ticks: Vec<i32> = r.read_pod_vec()?;
        let objective_states = r.read_vec(|r| {
            Some(ObjectiveResourceState {
                valid: r.read_bool()?,
                num_control_points: r.read_u8()?,
                owner: r.read_pod()?,
                capping_team: r.read_pod()?,
                cp_locked: r.read_u8()?,
                cp_visible: r.read_u8()?,
                cp_in_mini_round: r.read_u8()?,
                path_distance: r.read_pod()?,
                lazy_cap_perc: r.read_pod()?,
                cp_blocked: r.read_u8()?,
                num_team_members: r.read_pod()?,
                team_icons: r.read_pod()?,
                team_overlays: r.read_pod()?,
                unlock_times: r.read_pod()?,
                cp_timer_times: r.read_pod()?,
                cap_layout: r.read_pod()?,
                cap_layout_len: r.read_u8()?,
                custom_pos_x: r.read_f32()?,
                custom_pos_y: r.read_f32()?,
                team_can_cap: r.read_pod()?,
                team_can_cap_valid: r.read_bool()?,
                prev_points: r.read_pod()?,
            })
        })?;

        let match_hud_ticks: Vec<i32> = r.read_pod_vec()?;
        let read_rt = |r: &mut crate::cache::BinReader| -> Option<crate::entity::RoundTimerState> {
            Some(crate::entity::RoundTimerState {
                active: r.read_bool()?,
                end_time: r.read_f32()?,
                time_remaining: r.read_f32()?,
                max_length: r.read_i16()?,
                paused: r.read_bool()?,
                is_disabled: r.read_bool()?,
                in_setup: r.read_bool()?,
                show_in_hud: r.read_bool()?,
                state: r.read_u8()?,
            })
        };
        let read_tw =
            |r: &mut crate::cache::BinReader| -> Option<crate::entity::TrainWatcherState> {
                Some(crate::entity::TrainWatcherState {
                    active: r.read_bool()?,
                    progress: r.read_f32()?,
                    speed_level: r.read_i8()?,
                    num_cappers: r.read_u8()?,
                    recede_time: r.read_f32()?,
                    glow_ent: r.read_u16()?,
                    team: r.read_u8()?,
                })
            };
        let match_hud_states = r.read_vec(|r| {
            let valid = r.read_bool()?;
            let is_koth = r.read_bool()?;
            let in_setup = r.read_bool()?;
            let in_overtime = r.read_bool()?;
            let round_state = r.read_u8()?;
            let match_group_type = r.read_i8()?;
            let server_tick_offset = r.read_i32()?;
            let main_timer = read_rt(r)?;
            let red_koth_timer = read_rt(r)?;
            let blu_koth_timer = read_rt(r)?;
            let escort = read_tw(r)?;
            let escort_red = read_tw(r)?;
            let red_score = r.read_i16()?;
            let blu_score = r.read_i16()?;
            let mut flags = [crate::entity::CaptureFlagState::default(); 2];
            for fl in &mut flags {
                *fl = crate::entity::CaptureFlagState {
                    active: r.read_bool()?,
                    team: r.read_u8()?,
                    status: r.read_u8()?,
                    owner_entity: r.read_u8()?,
                    origin: r.read_f32x3()?,
                };
            }
            Some(MatchHudState {
                valid,
                is_koth,
                in_setup,
                in_overtime,
                round_state,
                match_group_type,
                server_tick_offset,
                main_timer,
                red_koth_timer,
                blu_koth_timer,
                escort,
                escort_red,
                red_score,
                blu_score,
                flags,
                pr_connected_mask: r.read_u64()?,
                pr_team: r.read_pod()?,
                pr_class: r.read_pod()?,
                pr_alive_mask: r.read_u64()?,
                pr_health: r.read_pod()?,
                pr_max_health: r.read_pod()?,
                pr_respawn_time: r.read_pod()?,
                pr_score: r.read_pod()?,
                pr_streaks: r.read_pod()?,
                map_reset_time: r.read_f32()?,
                mp_timelimit_mins: r.read_i16()?,
                mp_winlimit: r.read_u8()?,
                is_attack_defend_map: r.read_bool()?,
            })
        })?;

        // Flat zero-copy mmap POD combat & event streams!
        let wearables_flat: crate::cache::PodBuf<WearableSnapshot> = r.read_pod_buf()?;
        let medibeams_flat: crate::cache::PodBuf<MediBeamSnapshot> = r.read_pod_buf()?;
        let explosions: crate::cache::PodBuf<ExplosionEvent> = r.read_pod_buf()?;
        let blood_events: crate::cache::PodBuf<BloodEvent> = r.read_pod_buf()?;
        let ragdolls: crate::cache::PodBuf<RagdollEvent> = r.read_pod_buf()?;
        let damage_numbers: crate::cache::PodBuf<DamageNumberEvent> = r.read_pod_buf()?;
        let airblasts: crate::cache::PodBuf<AirblastEvent> = r.read_pod_buf()?;
        let muzzle_flashes: crate::cache::PodBuf<MuzzleFlashEvent> = r.read_pod_buf()?;
        let tracers: crate::cache::PodBuf<BulletShotEvent> = r.read_pod_buf()?;
        let sniper_rails: crate::cache::PodBuf<SniperRailEvent> = r.read_pod_buf()?;
        let damage_indicators: crate::cache::PodBuf<DamageIndicatorEvent> = r.read_pod_buf()?;
        let weapon_cosmetics: crate::cache::PodBuf<WeaponCosmeticSpec> = r.read_pod_buf()?;
        let pov_cp_touch: crate::cache::PodBuf<PovCpTouch> = r.read_pod_buf()?;
        let anim_events: crate::cache::PodBuf<PlayerAnimEvent> = r.read_pod_buf()?;

        // Deduplicated string table for kills & HUD feed events
        let str_pool = r.read_vec(|r| r.read_string())?;
        let get_str = |idx: u32| -> Option<String> { str_pool.get(idx as usize).cloned() };

        let n_kills = r.read_u32()? as usize;
        if n_kills > 2_000_000 {
            return None;
        }
        let mut kills = Vec::with_capacity(n_kills);
        for _ in 0..n_kills {
            let tick = r.read_i32()?;
            let attacker = get_str(r.read_u32()?)?;
            let assister = get_str(r.read_u32()?)?;
            let victim = get_str(r.read_u32()?)?;
            let weapon = get_str(r.read_u32()?)?;
            kills.push(KillMarker {
                tick,
                attacker,
                assister,
                victim,
                weapon,
                attacker_entity: r.read_u8()?,
                assister_entity: r.read_u8()?,
                victim_entity: r.read_u8()?,
                attacker_team: r.read_u8()?,
                assister_team: r.read_u8()?,
                victim_team: r.read_u8()?,
                custom_kill: r.read_i32()?,
                damage_bits: r.read_i32()?,
                death_flags: r.read_i32()?,
                crit_type: r.read_i32()?,
                kill_streak_wep: r.read_u16()?,
                kill_streak_total: r.read_u16()?,
                kill_streak_victim: r.read_u16()?,
                penetrate_count: r.read_u8()?,
                silent_kill: r.read_bool()?,
            });
        }

        let n_feed = r.read_u32()? as usize;
        if n_feed > 2_000_000 {
            return None;
        }
        let mut feed_events = Vec::with_capacity(n_feed);
        for _ in 0..n_feed {
            let tick = r.read_i32()?;
            let kind = match r.read_u8()? {
                0 => HudFeedKind::Kill,
                1 => HudFeedKind::ObjectDestroyed,
                2 => HudFeedKind::PointCaptured,
                3 => HudFeedKind::CaptureBlocked,
                4 => HudFeedKind::FlagEvent,
                5 => HudFeedKind::Domination,
                6 => HudFeedKind::Revenge,
                7 => HudFeedKind::StreakBanner,
                8 => HudFeedKind::StreakEndedBanner,
                _ => return None,
            };
            let killer_name = get_str(r.read_u32()?)?;
            let assister_name = get_str(r.read_u32()?)?;
            let victim_name = get_str(r.read_u32()?)?;
            let weapon_or_info = get_str(r.read_u32()?)?;
            feed_events.push(HudFeedEvent {
                tick,
                kind,
                killer_name,
                assister_name,
                victim_name,
                weapon_or_info,
                killer_entity: r.read_u8()?,
                assister_entity: r.read_u8()?,
                victim_entity: r.read_u8()?,
                killer_team: r.read_u8()?,
                assister_team: r.read_u8()?,
                victim_team: r.read_u8()?,
                local_involved: r.read_bool()?,
                custom_kill: r.read_i32()?,
                damage_bits: r.read_i32()?,
                death_flags: r.read_i32()?,
                crit_type: r.read_i32()?,
                streak_count: r.read_u16()?,
                penetrate_count: r.read_u8()?,
                silent_kill: r.read_bool()?,
                extra_int: r.read_i32()?,
            });
        }

        let all_highlights = r.read_vec(|r| {
            let kind = match r.read_u8()? {
                0 => crate::analyzer::HighlightKind::MultiKill,
                1 => crate::analyzer::HighlightKind::Airshot,
                2 => crate::analyzer::HighlightKind::AirHeadshot,
                3 => crate::analyzer::HighlightKind::UberDrop,
                4 => crate::analyzer::HighlightKind::FlickHeadshot,
                5 => crate::analyzer::HighlightKind::LongRangeDirect,
                6 => crate::analyzer::HighlightKind::MarketGarden,
                _ => return None,
            };
            Some(Highlight {
                kind,
                score: r.read_u32()?,
                start_tick: r.read_i32()?,
                peak_tick: r.read_i32()?,
                end_tick: r.read_i32()?,
                attacker: r.read_string()?,
                attacker_userid: r.read_u16()?,
                victim: r.read_string()?,
                weapon: r.read_string()?,
                detail: r.read_string()?,
                attacker_pos: r.read_opt(|r| r.read_f32x3())?,
                victim_pos: r.read_opt(|r| r.read_f32x3())?,
                distance_hu: r.read_opt(|r| r.read_f32())?,
                airtime_ticks: r.read_opt(|r| r.read_u32())?,
                air_height_hu: r.read_opt(|r| r.read_f32())?,
                flick_deg: r.read_opt(|r| r.read_f32())?,
                uber_pct: r.read_opt(|r| r.read_f32())?,
            })
        })?;
        let (highlights, clips) = if pov_only_highlights && pov_entity_id.is_some() {
            Self::filter_highlights_pov(&all_highlights, &pov_userids)
        } else {
            let cfg = AnalyzerConfig::default();
            let clips = crate::analyzer::build_clip_windows(
                &all_highlights,
                cfg.clip_pad_before,
                cfg.clip_pad_after,
            );
            (all_highlights.clone(), clips)
        };

        let used_weapons: Vec<u16> = r.read_pod_vec()?;
        let used_wearables: Vec<u16> = r.read_pod_vec()?;
        let used_projs = r.read_vec(|r| Some((r.read_u16()?, r.read_i32()?)))?;
        let used_props = r.read_vec(|r| Some((r.read_u16()?, r.read_i32()?)))?;
        let vm_seqs_by_arm_mi = r.read_vec(|r| Some((r.read_u16()?, r.read_pod_vec()?)))?;
        let used_wc = r.read_vec(|r| {
            Some((r.read_u16()?, r.read_u16()?, r.read_u8()?, r.read_pod()?))
        })?;
        let mut pov_classes = [false; 10];
        for b in &mut pov_classes {
            *b = r.read_bool()?;
        }
        let used_models = UsedDemoModels {
            weapons: used_weapons,
            wearables: used_wearables,
            projs: used_projs,
            props: used_props,
            vm_seqs_by_arm_mi,
            weapon_cosmetics: used_wc,
            pov_classes,
        };

        Some(Self {
            header,
            tick_interval,
            is_stv,
            pov_entity_id,
            pov_userids,
            player_names,
            model_precache,
            dynamic_models,
            materials,
            sound_precache,
            sounds,
            ticks,
            pov_hud_states,
            pov_bob_keys,
            player_tracks,
            player_track_by_eid,
            projectiles_flat,
            prop_tracks,
            observed_prop_seeds,
            objective_ticks,
            objective_states,
            match_hud_ticks,
            match_hud_states,
            wearables_flat,
            medibeams_flat,
            explosions,
            blood_events,
            ragdolls,
            damage_numbers,
            airblasts,
            muzzle_flashes,
            tracers,
            sniper_rails,
            kills,
            feed_events,
            damage_indicators,
            weapon_cosmetics,
            pov_cp_touch,
            anim_events,
            all_highlights,
            highlights,
            clips,
            used_models,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_snap(eid: u8, origin: [f32; 3], vel: [f32; 3], pitch: f32, yaw: f32) -> PlayerSnapshot {
        PlayerSnapshot {
            entity_id: eid,
            team: 2,
            class_id: 3,
            flags: 1, // alive, non-POV
            health: 200,
            uber_pct: 0,
            invis_pct: 0,
            weapon_model_index: 0,
            weapon_cosmetic_id: 0,
            body: 0,
            clip1: 4,
            cond: 0,
            origin,
            vel,
            pitch,
            yaw,
            _pad: [0; 3],
        }
    }

    fn mk_tick(tick: i32) -> TimelineTick {
        TimelineTick {
            tick,
            pov_origin: [0.0; 3],
            pov_angles: [0.0; 3],
            pov_punch: [0.0; 3],
            pov_obs_vz: 0.0,
            proj_start: 0,
            proj_len: 0,
            wearable_start: 0,
            wearable_len: 0,
            beam_start: 0,
            beam_len: 0,
            pov_obs_mode: 0,
            pov_obs_target: 0,
            pov_hud_idx: 0,
            vm: PovViewModelSnapshot::default(),
        }
    }

    fn mk_track(eid: u8, ticks: Vec<i32>, samples: Vec<PlayerSnapshot>) -> PlayerTrack {
        let min_tick = ticks.first().copied().unwrap_or(i32::MAX);
        let max_tick = ticks.last().copied().unwrap_or(i32::MIN);
        let burn_runs = compute_burn_runs(&ticks, &samples, max_tick).into();
        PlayerTrack {
            entity_id: eid,
            min_tick,
            max_tick,
            ticks: ticks.into(),
            samples: samples.into(),
            sim_lead: crate::cache::PodBuf::new(),
            burn_runs,
        }
    }

    #[test]
    fn smooth_eliminates_five_tick_choke_stalls_and_stale_vel() {
        // Reproduces eid=15 in swift.dem: updates once every 5 ticks at 300 HU/s (4.5 HU/tick),
        // with a frozen bogus velocity (-500, 0, 0) from DT_LocalPlayerExclusive.
        let mut tick_nums = Vec::new();
        let mut players = Vec::new();
        let mut sims = Vec::new();
        let speed_per_tick = 4.5f32;
        let stale_vel = [-500.0, 200.0, -100.0];

        let mut cur_x = 0.0f32;
        let mut cur_yaw = 350.0f32;
        let mut cur_sim = 1000i32;
        for t in 0..=25 {
            if t % 5 == 0 {
                cur_x = t as f32 * speed_per_tick;
                cur_yaw = (350.0 + t as f32 * 1.2) % 360.0; // crosses 360->0 wrap
                cur_sim = 1000 + t;
            }
            tick_nums.push(100 + t);
            players.push(mk_snap(15, [cur_x, 0.0, 0.0], stale_vel, 0.0, cur_yaw));
            sims.push(cur_sim);
        }

        let mut sc = SmoothScratch::default();
        let mut lead = vec![0i8; players.len()];
        smooth_entity_track(&tick_nums, &mut players, &sims, &[], &mut lead, 0.015, &mut sc);

        // Every single tick should move smoothly at ~4.5 HU/tick with zero stalls and +300 HU/s vel!
        for t in 1..=25 {
            let dx = players[t].origin[0] - players[t - 1].origin[0];
            assert!(
                (dx - speed_per_tick).abs() < 0.05,
                "tick {t}: expected smooth step ~4.5, got {dx}"
            );
            let dyaw = shortest_angle_delta(players[t - 1].yaw, players[t].yaw);
            assert!(
                (dyaw - 1.2).abs() < 0.05,
                "tick {t}: expected smooth yaw step ~1.2 across 360 wrap, got {dyaw}"
            );
            assert!(
                (players[t].vel[0] - 300.0).abs() < 5.0 && players[t].vel[1].abs() < 1.0,
                "tick {t}: expected vel ~300 HU/s, got {:?}",
                players[t].vel
            );
        }
    }

    #[test]
    fn pchip_has_zero_overshoot_at_hard_stop() {
        // Player moves smoothly for 10 ticks then stops dead at x = 45.0 for 10 ticks
        let mut tick_nums = Vec::new();
        let mut players = Vec::new();
        let mut sims = Vec::new();
        for t in 0..=20 {
            let x = if t <= 10 { t as f32 * 4.5 } else { 45.0 };
            tick_nums.push(t);
            players.push(mk_snap(3, [x, 0.0, 0.0], [0.0; 3], 0.0, 0.0));
            sims.push(500 + t);
        }
        let mut sc = SmoothScratch::default();
        let mut lead = vec![0i8; players.len()];
        smooth_entity_track(&tick_nums, &mut players, &sims, &[], &mut lead, 0.015, &mut sc);
        for t in 0..=20 {
            assert!(
                players[t].origin[0] <= 45.001,
                "tick {t}: overshot stop at x={}",
                players[t].origin[0]
            );
        }
        assert_eq!(players[18].vel, [0.0; 3]);
    }

    #[test]
    fn finalize_jump_distinguishes_crouch_jump_from_blast_airwalk() {
        let dt = 0.015f32;

        // 1. Non-POV normal crouch-jump with +20 HU mid-air FinishDuck tuck:
        //    must remain `is_jumping() && !is_airwalk()` and emit `JumpLand` on landing.
        let mut tick_nums = Vec::new();
        let mut players = Vec::new();
        let mut extra = Vec::new();
        let mut z = 0.0f32;
        let mut vz = 0.0f32;
        for t in 100..=165 {
            let airborne = t >= 105 && t < 152;
            let ducking = t >= 110 && t < 150;
            if t == 105 {
                vz = 277.0;
            }
            if airborne {
                z = (z + vz * dt).max(0.0);
                vz -= 800.0 * dt;
            } else {
                z = 0.0;
                vz = 0.0;
            }
            // Add TF2's +20 HU instantaneous origin lift when mid-air crouch-tucking
            let raw_z = z + if airborne && ducking { 20.0 } else { 0.0 };
            let mut ps = mk_snap(4, [0.0, 0.0, raw_z], [0.0, 0.0, 0.0], 0.0, 0.0);
            if airborne {
                ps.flags |= 2 | 16; // airborne + m_bJumping
            }
            if ducking {
                ps.flags |= 8; // FL_DUCKING
            }
            tick_nums.push(t);
            players.push(ps);
        }
        finalize_entity_track_jumps(4, &tick_nums, &mut players, &[105], &[], dt, &mut extra);

        // Zero false airwalks across the entire crouch-jump, and jumping stays active until landing
        assert!(players.iter().all(|p| !p.is_airwalk()));
        assert!(players[10].is_jumping()); // tick 110 (mid-air crouch-tuck)
        assert!(players[40].is_jumping()); // tick 140 (descending)
        assert!(!players[55].is_jumping()); // tick 155 (landed)
        assert!(
            extra.iter().any(|e| e.entity_id == 4 && e.kind() == PlayerAnimEventKind::JumpLand),
            "expected JumpLand event after crouch-jump landing"
        );

        // 2. Non-POV blast/rocket jump (600 HU/s uncrouched upward launch):
        //    must enter `is_airwalk()` and emit `JumpLand` on landing.
        let mut r_ticks = Vec::new();
        let mut r_players = Vec::new();
        let mut r_events = Vec::new();
        let mut rz = 0.0f32;
        let mut rvz = 0.0f32;
        for t in 200..=310 {
            let airborne = t >= 205 && t < 305;
            if t == 205 {
                rvz = 600.0;
            }
            if airborne {
                rz = (rz + rvz * dt).max(0.0);
                rvz -= 800.0 * dt;
            } else {
                rz = 0.0;
                rvz = 0.0;
            }
            let mut ps = mk_snap(7, [0.0, 0.0, rz], [0.0, 0.0, rvz], 0.0, 0.0);
            if airborne {
                ps.flags |= 2; // airborne, uncrouched
            }
            r_ticks.push(t);
            r_players.push(ps);
        }
        finalize_entity_track_jumps(7, &r_ticks, &mut r_players, &[], &[], dt, &mut r_events);
        assert!(
            r_players.iter().any(|p| p.is_airwalk()),
            "expected blast-jump to activate airwalk"
        );
        assert!(
            r_events.iter().any(|e| e.entity_id == 7 && e.kind() == PlayerAnimEventKind::JumpLand),
            "expected JumpLand event after blast-jump landing"
        );

        // 3. POV Scout jump + double-jump synthesizes Jump, DoubleJump, and JumpLand events
        let mut p_ticks = Vec::new();
        let mut p_players = Vec::new();
        let mut p_events = Vec::new();
        for t in 300..=360 {
            let airborne = t >= 305 && t < 350;
            let air_dash = t >= 325 && t < 350;
            let mut ps = mk_snap(1, [0.0, 0.0, 0.0], [0.0, 0.0, if airborne { 200.0 } else { 0.0 }], 0.0, 0.0);
            ps.class_id = 1; // Scout
            ps.flags |= 4; // POV
            if airborne {
                ps.flags |= 2 | 16; // airborne + m_bJumping
            }
            if air_dash {
                ps.flags |= 64; // m_iAirDash > 0
            }
            p_ticks.push(t);
            p_players.push(ps);
        }
        finalize_entity_track_jumps(1, &p_ticks, &mut p_players, &[], &[], dt, &mut p_events);
        assert!(p_events.iter().any(|e| e.kind() == PlayerAnimEventKind::Jump));
        assert!(p_events.iter().any(|e| e.kind() == PlayerAnimEventKind::DoubleJump));
        assert!(p_events.iter().any(|e| e.kind() == PlayerAnimEventKind::JumpLand));
    }

    #[test]
    fn fused_parallel_smooth_and_jumps_matches_reference() {
        let dt = 0.015f32;
        let n_ticks = 2400i32;
        let n_ents = 8u8;
        let mut tracks_a = Vec::with_capacity(n_ents as usize);
        let mut sims_all = Vec::with_capacity(n_ents as usize);
        for e in 1..=n_ents {
            let mut tks = Vec::with_capacity(n_ticks as usize);
            let mut snaps = Vec::with_capacity(n_ticks as usize);
            let mut sims = Vec::with_capacity(n_ticks as usize);
            for t in 0..n_ticks {
                let phase = (t as f32 * 0.05) + e as f32;
                let air = ((t + e as i32 * 17) % 120) < 35;
                let z = if air { 40.0 * ((t % 35) as f32 / 35.0) } else { 0.0 };
                let mut ps = mk_snap(
                    e,
                    [t as f32 * 2.0 + e as f32 * 50.0, phase.sin() * 120.0, z],
                    [0.0, 0.0, if air { 380.0 } else { 0.0 }],
                    (phase * 10.0).sin() * 25.0,
                    (t as f32 * 3.0 + e as f32 * 40.0) % 360.0,
                );
                if e == 1 {
                    ps.flags |= 4; // POV
                }
                if air {
                    ps.flags |= 2;
                    if e % 2 == 0 {
                        ps.flags |= 16;
                    }
                }
                tks.push(t);
                snaps.push(ps);
                sims.push(if t % 3 == 0 { t - 1 } else { (t / 3) * 3 - 1 });
            }
            tracks_a.push(mk_track(e, tks, snaps));
            sims_all.push(sims);
        }

        let mut tracks_b: Vec<PlayerTrack> = tracks_a
            .iter()
            .map(|tr| mk_track(tr.entity_id, tr.ticks.to_vec(), tr.samples.to_vec()))
            .collect();
        let mut ev_a = vec![PlayerAnimEvent {
            tick: 120,
            data: 0,
            entity_id: 3,
            kind_u8: PlayerAnimEventKind::Jump as u8,
        }];
        let mut ev_b = ev_a.clone();

        // Sequential single-threaded reference
        let mut sc = SmoothScratch::default();
        let mut extra_a = Vec::new();
        for (tr, sims) in tracks_a.iter_mut().zip(sims_all.iter()) {
            let eid = tr.entity_id as usize;
            let jump_ticks: Vec<i32> = ev_a
                .iter()
                .filter(|ev| ev.entity_id as usize == eid && ev.kind() == PlayerAnimEventKind::Jump)
                .map(|ev| ev.tick)
                .collect();
            let mut lead = vec![0i8; tr.samples.len()];
            smooth_entity_track(&tr.ticks, tr.samples.make_mut(), sims, &[], &mut lead, dt, &mut sc);
            finalize_entity_track_jumps(eid, &tr.ticks, tr.samples.make_mut(), &jump_ticks, &[], dt, &mut extra_a);
        }
        ev_a.extend(extra_a);
        ev_a.sort_by_key(|e| (e.tick, e.entity_id));

        // Parallel production path
        smooth_and_finalize_player_tracks(&mut tracks_b, &sims_all, &[], &mut ev_b, dt);

        assert_eq!(tracks_a.len(), tracks_b.len());
        for (ta, tb) in tracks_a.iter().zip(tracks_b.iter()) {
            assert_eq!(ta.samples.len(), tb.samples.len());
            for (i, (a, b)) in ta.samples.iter().zip(tb.samples.iter()).enumerate() {
                assert_eq!(a.flags, b.flags, "eid {} flags mismatch at {i}", ta.entity_id);
                for k in 0..3 {
                    assert!((a.origin[k] - b.origin[k]).abs() < 1e-4, "origin mismatch at {i}");
                    assert!((a.vel[k] - b.vel[k]).abs() < 1e-3, "vel mismatch at {i}");
                }
                assert!((a.pitch - b.pitch).abs() < 1e-4, "pitch mismatch at {i}");
                assert!((a.yaw - b.yaw).abs() < 1e-4, "yaw mismatch at {i}");
            }
        }
        assert_eq!(ev_a.len(), ev_b.len());
        for (a, b) in ev_a.iter().zip(ev_b.iter()) {
            assert_eq!((a.tick, a.entity_id, a.kind(), a.data), (b.tick, b.entity_id, b.kind(), b.data));
        }
    }

    #[test]
    fn sparse_prop_and_player_track_sampling_interpolates_exact() {
        let mk_prop = |eid: u16, x: f32, yaw: f32| DynamicPropSnapshot {
            entity_id: eid,
            model_index: 42,
            skin: 0,
            body: 0,
            team: 2,
            obj_kind: 0,
            health: 0,
            max_health: 0,
            upgrade_level: 1,
            obj_mode: 0,
            builder_entity: 0,
            item_def_index: 0,
            sequence: 0,
            seq_start_tick: 0,
            playback_rate: 1.0,
            cycle: 0.0,
            client_side_anim: true,
            pose_loop_mask: 0,
            scale: 1.0,
            origin: [x, 0.0, 0.0],
            angles: [0.0, yaw, 0.0],
            pose_params: [0.0; 4],
            overlays: [PropAnimOverlay::INACTIVE; 4],
        };
        let tl = DemoTimeline {
            header: DemoHeader {
                demo_protocol: 3,
                network_protocol: 24,
                server_name: String::new(),
                client_name: String::new(),
                map_name: String::new(),
                game_directory: String::new(),
                playback_time: 1.0,
                playback_ticks: 10,
                playback_frames: 10,
                signon_length: 0,
            },
            tick_interval: 0.015,
            is_stv: false,
            pov_entity_id: Some(1),
            pov_userids: Vec::new(),
            player_names: Vec::new(),
            model_precache: Vec::new(),
            dynamic_models: Vec::new(),
            materials: Vec::new(),
            sound_precache: Vec::new(),
            sounds: crate::cache::PodBuf::new(),
            ticks: vec![mk_tick(10), mk_tick(11), mk_tick(12), mk_tick(13)].into(),
            pov_hud_states: crate::cache::PodBuf::new(),
            pov_bob_keys: crate::cache::PodBuf::new(),
            player_tracks: vec![mk_track(
                2,
                vec![10, 11, 13],
                vec![
                    mk_snap(2, [0.0, 0.0, 0.0], [10.0, 0.0, 0.0], 0.0, 350.0),
                    mk_snap(2, [10.0, 0.0, 0.0], [10.0, 0.0, 0.0], 0.0, 10.0),
                    mk_snap(2, [30.0, 0.0, 0.0], [10.0, 0.0, 0.0], 0.0, 30.0),
                ],
            )],
            player_track_by_eid: [u16::MAX; 128],
            projectiles_flat: crate::cache::PodBuf::new(),
            prop_tracks: vec![
                // Static prop present for entire demo
                DynamicPropTrack {
                    entity_id: 100,
                    min_tick: 10,
                    max_tick: i32::MAX,
                    ticks: vec![10].into(),
                    states: vec![PackedPropState::from_opt(Some(mk_prop(100, 50.0, 90.0)))].into(),
                },
                // Moving prop that disappears at tick 12
                DynamicPropTrack {
                    entity_id: 101,
                    min_tick: 10,
                    max_tick: 11,
                    ticks: vec![10, 11, 12].into(),
                    states: vec![
                        PackedPropState::from_opt(Some(mk_prop(101, 0.0, 350.0))),
                        PackedPropState::from_opt(Some(mk_prop(101, 20.0, 10.0))),
                        PackedPropState::NONE,
                    ]
                    .into(),
                },
            ],
            observed_prop_seeds: crate::cache::PodBuf::new(),
            objective_ticks: Vec::new(),
            objective_states: Vec::new(),
            match_hud_ticks: Vec::new(),
            match_hud_states: Vec::new(),
            wearables_flat: crate::cache::PodBuf::new(),
            medibeams_flat: crate::cache::PodBuf::new(),
            explosions: crate::cache::PodBuf::new(),
            blood_events: crate::cache::PodBuf::new(),
            ragdolls: crate::cache::PodBuf::new(),
            damage_numbers: crate::cache::PodBuf::new(),
            airblasts: crate::cache::PodBuf::new(),
            muzzle_flashes: crate::cache::PodBuf::new(),
            tracers: crate::cache::PodBuf::new(),
            sniper_rails: crate::cache::PodBuf::new(),
            kills: Vec::new(),
            feed_events: Vec::new(),
            damage_indicators: crate::cache::PodBuf::new(),
            weapon_cosmetics: crate::cache::PodBuf::new(),
            pov_cp_touch: crate::cache::PodBuf::new(),
            anim_events: crate::cache::PodBuf::new(),
            all_highlights: Vec::new(),
            highlights: Vec::new(),
            clips: Vec::new(),
            used_models: UsedDemoModels::default(),
        };

        let mut out = SampledFrame::default();
        // Midpoint between tick 10 and 11
        tl.sample_into(10.5, &mut out);
        assert_eq!(out.players.len(), 1);
        assert!((out.players[0].origin[0] - 5.0).abs() < 1e-4);
        assert!((shortest_angle_delta(out.players[0].yaw, 0.0)).abs() < 1e-3);
        assert_eq!(out.dynamic_props.len(), 2);
        assert_eq!(out.dynamic_props[0].origin[0], 50.0);
        assert!((out.dynamic_props[1].origin[0] - 10.0).abs() < 1e-4);
        assert!((shortest_angle_delta(out.dynamic_props[1].angles[1], 0.0)).abs() < 1e-3);

        // At tick 11.5: player 2 bridges smoothly across the 2-tick PVS blink (11 -> 13, x: 10 -> 30);
        // prop 101 vanishes at tick 12 so holds tick 11 pos.
        tl.sample_into(11.5, &mut out);
        assert_eq!(out.players.len(), 1);
        assert!((out.players[0].origin[0] - 15.0).abs() < 1e-3);
        assert_eq!(out.dynamic_props.len(), 2);
        assert_eq!(out.dynamic_props[1].origin[0], 20.0);

        // At tick 12.5: player 2 continues smooth bridge across blink (75% of 10 -> 30 = 25);
        // prop 101 vanished; static prop 100 remains.
        tl.sample_into(12.5, &mut out);
        assert_eq!(out.players.len(), 1);
        assert!((out.players[0].origin[0] - 25.0).abs() < 1e-3);
        assert_eq!(out.dynamic_props.len(), 1);
        assert_eq!(out.dynamic_props[0].entity_id, 100);
    }

    #[test]
    fn eval_tf2_burn_level_matches_cproxyburnlevel_curve() {
        assert!((eval_tf2_burn_level(0.0) - 0.0).abs() < 1e-5);
        assert!((eval_tf2_burn_level(0.15) - 0.5).abs() < 1e-4);
        assert!((eval_tf2_burn_level(0.30) - 1.0).abs() < 1e-4);
        // Halfway between 0.3s and 10.0s -> 5.15s -> 0.5
        assert!((eval_tf2_burn_level(5.15) - 0.5).abs() < 1e-3);
        assert!((eval_tf2_burn_level(10.0) - 0.0).abs() < 1e-5);
        assert!((eval_tf2_burn_level(12.0) - 0.0).abs() < 1e-5);
    }

    #[test]
    fn eval_tf2_viewmodel_bob_matches_valve_cpp_waveform() {
        // Literal transcription of Valve `CalcViewModelBobHelper` (`tf_weaponbase.cpp:4766-4800`)
        let valve_ref = |bob_time: f32, speed: f32| -> (f32, f32) {
            let fl_bobup = 0.5f32;
            let fl_bobcycle = 0.8f32;
            let pi = std::f32::consts::PI;

            let mut cycle = bob_time - ((bob_time / fl_bobcycle) as i32) as f32 * fl_bobcycle;
            cycle /= fl_bobcycle;
            cycle = if cycle < fl_bobup {
                pi * cycle / fl_bobup
            } else {
                pi + pi * (cycle - fl_bobup) / (1.0 - fl_bobup)
            };
            let mut vb = speed * 0.005;
            vb = (vb * 0.3 + vb * 0.7 * cycle.sin()).clamp(-7.0, 4.0);

            // Valve's literal C++ precedence: `(int)(bobTime / flBobCycle * 2) * flBobCycle * 2`
            let mut lcycle =
                bob_time - ((bob_time / fl_bobcycle * 2.0) as i32) as f32 * fl_bobcycle * 2.0;
            lcycle /= fl_bobcycle * 2.0;
            lcycle = if lcycle < fl_bobup {
                pi * lcycle / fl_bobup
            } else {
                pi + pi * (lcycle - fl_bobup) / (1.0 - fl_bobup)
            };
            let mut lb = speed * 0.005;
            lb = (lb * 0.3 + lb * 0.7 * lcycle.sin()).clamp(-7.0, 4.0);
            (vb, lb)
        };

        for step in 0..=500 {
            let t = step as f32 * 0.037;
            let spd = 240.0f32;
            let (rv, rl) = valve_ref(t, spd);
            let got = eval_tf2_viewmodel_bob(t as f64, spd);
            assert!(
                (got.vertical - rv).abs() < 1e-4 && (got.lateral - rl).abs() < 1e-4,
                "mismatch at t={t}: got={got:?}, ref=({rv}, {rl})"
            );
        }

        // Exact key phase points at 320 HU/s (`base = 1.6`, range `[-0.64, +1.60]`)
        let b0 = eval_tf2_viewmodel_bob(0.0, 320.0);
        assert!((b0.vertical - 0.48).abs() < 1e-5);
        assert!((b0.lateral - 0.48).abs() < 1e-5);
        let b_vpeak = eval_tf2_viewmodel_bob(0.2, 320.0);
        assert!((b_vpeak.vertical - 1.60).abs() < 1e-5);
        let b_vtrough = eval_tf2_viewmodel_bob(0.6, 320.0);
        assert!((b_vtrough.vertical - (-0.64)).abs() < 1e-5);
        let b_lpeak = eval_tf2_viewmodel_bob(0.4, 320.0);
        assert!((b_lpeak.lateral - 1.60).abs() < 1e-5);
        let b_ltrough = eval_tf2_viewmodel_bob(1.2, 320.0);
        assert!((b_ltrough.lateral - (-0.64)).abs() < 1e-5);
    }

    #[test]
    fn add_tf2_viewmodel_bob_applies_exact_6dof_origin_and_angles() {
        let bob = PovViewModelBob {
            vertical: 1.6,
            lateral: -0.64,
        };
        // Looking along +X (pitch=0, yaw=0, roll=0): forward=[1,0,0], right=[0,-1,0]
        let mut orig = [10.0, 20.0, 30.0];
        let mut ang = [0.0, 0.0, 0.0];
        add_tf2_viewmodel_bob(&mut orig, &mut ang, bob);
        assert!((orig[0] - (10.0 + 1.6 * 0.4)).abs() < 1e-5);
        assert!((orig[1] - (20.0 - (-0.64) * 0.2)).abs() < 1e-5);
        assert!((orig[2] - (30.0 + 1.6 * 0.1)).abs() < 1e-5);
        assert!((ang[0] - (-1.6 * 0.4)).abs() < 1e-5); // PITCH -= vertical * 0.4
        assert!((ang[1] - (-(-0.64) * 0.3)).abs() < 1e-5); // YAW -= lateral * 0.3
        assert!((ang[2] - (1.6 * 0.5)).abs() < 1e-5); // ROLL += vertical * 0.5

        // Looking down 30 deg along +Y (pitch=30, yaw=90): forward=[0, cos30, -sin30], right=[1, 0, 0]
        let mut orig2 = [0.0, 0.0, 0.0];
        let mut ang2 = [30.0, 90.0, 0.0];
        add_tf2_viewmodel_bob(&mut orig2, &mut ang2, bob);
        let c30 = 30.0f32.to_radians().cos();
        let s30 = 30.0f32.to_radians().sin();
        assert!((orig2[0] - (-0.64 * 0.2)).abs() < 1e-5);
        assert!((orig2[1] - (1.6 * 0.4 * c30)).abs() < 1e-5);
        assert!((orig2[2] - (-1.6 * 0.4 * s30 + 1.6 * 0.1)).abs() < 1e-5);
    }

    #[test]
    fn pov_viewmodel_bob_track_ramps_smoothly_continues_airborne_and_is_subtick_continuous() {
        let tick_interval = 0.015f32;
        let mut ticks = Vec::new();
        let mut p_ticks = Vec::new();
        let mut p_snaps = Vec::new();

        // 0..10: standing still
        // 10..120: running at Scout speed 400 HU/s (clamped to 320); airborne during 70..100;
        //          also skip tick 85 (span = 2) to test dropped demo packet ticks!
        // 120..220: sudden hard stop to 0 HU/s (must decay smoothly over 1.0s at 320 HU/s^2)
        for t in 0..=220 {
            if t == 85 {
                continue;
            }
            ticks.push(mk_tick(t));
            let running = t >= 10 && t < 120;
            let airborne = t >= 70 && t < 100;
            let mut snap = mk_snap(
                1,
                [t as f32 * 4.0, 0.0, if airborne { 40.0 } else { 0.0 }],
                if running {
                    [400.0, 0.0, if airborne { 180.0 } else { 0.0 }]
                } else {
                    [0.0, 0.0, 0.0]
                },
                0.0,
                0.0,
            );
            snap.flags |= 4; // is_pov
            if airborne {
                snap.flags |= 2; // is_airborne
            }
            p_ticks.push(t);
            p_snaps.push(snap);
        }

        let player_tracks = vec![mk_track(1, p_ticks, p_snaps)];
        let pov_bob_keys =
            compute_pov_viewmodel_bob_track(&ticks, &player_tracks, Some(1), tick_interval);
        assert_eq!(pov_bob_keys.len(), ticks.len());

        let tl = DemoTimeline {
            header: DemoHeader {
                demo_protocol: 3,
                network_protocol: 24,
                server_name: String::new(),
                client_name: String::new(),
                map_name: String::new(),
                game_directory: String::new(),
                playback_time: 3.3,
                playback_ticks: 220,
                playback_frames: 220,
                signon_length: 0,
            },
            tick_interval,
            is_stv: false,
            pov_entity_id: Some(1),
            pov_userids: Vec::new(),
            player_names: Vec::new(),
            model_precache: Vec::new(),
            dynamic_models: Vec::new(),
            materials: Vec::new(),
            sound_precache: Vec::new(),
            sounds: crate::cache::PodBuf::new(),
            ticks: ticks.into(),
            pov_hud_states: crate::cache::PodBuf::new(),
            pov_bob_keys: crate::cache::PodBuf::Vec(pov_bob_keys),
            player_tracks,
            player_track_by_eid: [u16::MAX; 128],
            projectiles_flat: crate::cache::PodBuf::new(),
            prop_tracks: Vec::new(),
            observed_prop_seeds: crate::cache::PodBuf::new(),
            objective_ticks: Vec::new(),
            objective_states: Vec::new(),
            match_hud_ticks: Vec::new(),
            match_hud_states: Vec::new(),
            wearables_flat: crate::cache::PodBuf::new(),
            medibeams_flat: crate::cache::PodBuf::new(),
            explosions: crate::cache::PodBuf::new(),
            blood_events: crate::cache::PodBuf::new(),
            ragdolls: crate::cache::PodBuf::new(),
            damage_numbers: crate::cache::PodBuf::new(),
            airblasts: crate::cache::PodBuf::new(),
            muzzle_flashes: crate::cache::PodBuf::new(),
            tracers: crate::cache::PodBuf::new(),
            sniper_rails: crate::cache::PodBuf::new(),
            kills: Vec::new(),
            feed_events: Vec::new(),
            damage_indicators: crate::cache::PodBuf::new(),
            weapon_cosmetics: crate::cache::PodBuf::new(),
            pov_cp_touch: crate::cache::PodBuf::new(),
            anim_events: crate::cache::PodBuf::new(),
            all_highlights: Vec::new(),
            highlights: Vec::new(),
            clips: Vec::new(),
            used_models: UsedDemoModels::default(),
        };

        let mut out = SampledFrame::default();
        // Standing still: zero bob
        tl.sample_into(5.0, &mut out);
        assert_eq!(out.pov_bob, PovViewModelBob { vertical: 0.0, lateral: 0.0 });

        // Still active and non-zero mid-air (NO snapping to zero on jump!)
        tl.sample_into(80.0, &mut out);
        assert!(
            out.pov_bob.vertical.abs() > 0.05 || out.pov_bob.lateral.abs() > 0.05,
            "bob must continue smoothly while airborne: {:?}",
            out.pov_bob
        );

        // Decays smoothly to zero after hard stop at tick 120 (takes ~1.0s = 67 ticks)
        tl.sample_into(125.0, &mut out);
        assert!(
            out.pov_bob.vertical.abs() > 0.1 || out.pov_bob.lateral.abs() > 0.1,
            "bob must damp smoothly instead of snapping immediately on stop"
        );
        tl.sample_into(200.0, &mut out);
        assert_eq!(out.pov_bob, PovViewModelBob { vertical: 0.0, lateral: 0.0 });

        // High-refresh (360Hz-equivalent, 0.2-tick step) continuity across every tick boundary,
        // airborne transition, skipped tick 85, and 1.6s bob_time wraparound!
        let mut prev_bob: Option<PovViewModelBob> = None;
        for step in 0..=1100 {
            let tf = step as f64 * 0.2;
            tl.sample_into(tf, &mut out);
            if let Some(pb) = prev_bob {
                let dv = (out.pov_bob.vertical - pb.vertical).abs();
                let dl = (out.pov_bob.lateral - pb.lateral).abs();
                // Max theoretical derivative at 320 HU/s: 1.6 * 0.7 * 2*pi / 0.8 = 8.80 / s ->
                // per 0.2 tick (0.003s): <= 0.027; generous bound 0.04 catches any snap immediately.
                assert!(
                    dv < 0.04 && dl < 0.04,
                    "discontinuity at tick {tf:.2}: prev={pb:?} cur={:?} (dv={dv:.4}, dl={dl:.4})",
                    out.pov_bob
                );
            }
            prev_bob = Some(out.pov_bob);
        }

        // Exact determinism when scrubbing backwards to an earlier fractional tick
        tl.sample_into(84.6, &mut out);
        let fwd = out.pov_bob;
        tl.sample_into(150.0, &mut out);
        tl.sample_into(84.6, &mut out);
        assert_eq!(out.pov_bob, fwd);
    }

    #[test]
    fn rocket_direction_holds_steady_on_final_tick_vertical_jump_and_airblast() {
        let dot3 = |a: [f32; 3], b: [f32; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

        // 1. Steep downward rocket jump (integer-quantized coords would wobble yaw wildly)
        //    followed by detonation at tick 14 (rocket disappears at tick 14) AND immediate
        //    edict reuse by a brand-new rocket with a different serial at tick 14!
        let rkt_iv = [33.0f32, -119.4, -1093.8];
        let rkt_iv_len = (rkt_iv[0] * rkt_iv[0] + rkt_iv[1] * rkt_iv[1] + rkt_iv[2] * rkt_iv[2]).sqrt();
        let rkt_true_dir = [rkt_iv[0] / rkt_iv_len, rkt_iv[1] / rkt_iv_len, rkt_iv[2] / rkt_iv_len];

        let mut pr_state = ProjectileState {
            active: true,
            team: 2,
            angles: [85.7, 285.7, 0.0],
            initial_vel: rkt_iv,
            ..ProjectileState::default()
        };
        let (init_dir, has_exact_iv) = compute_projectile_intrinsic_dir(&pr_state);
        assert!(has_exact_iv);
        assert!(dot3(init_dir, rkt_true_dir) > 0.9999);

        // 2. Airblasted rocket (eid=200, serial=7): flies -X on ticks 10..12, deflected to +X on 13..15
        let pre_iv = [-1020.0f32, -410.0, 0.0];
        let pre_len = (pre_iv[0] * pre_iv[0] + pre_iv[1] * pre_iv[1]).sqrt();
        let pre_true_dir = [pre_iv[0] / pre_len, pre_iv[1] / pre_len, 0.0];
        pr_state.angles = [0.0, 200.0, 0.0];
        pr_state.initial_vel = pre_iv;
        let (air_pre_dir, air_pre_iv) = compute_projectile_intrinsic_dir(&pr_state);
        assert!(air_pre_iv);
        pr_state.deflected = 1;
        pr_state.angles = [0.0, 17.1, 0.0];
        let (air_post_init_dir, air_post_iv) = compute_projectile_intrinsic_dir(&pr_state);
        assert!(!air_post_iv, "deflected rocket must ignore stale m_vInitialVelocity");

        // 3. Curved ballistic flare (eid=300, serial=9) that arcs and disappears at tick 14
        let flare_init_dir = [0.0, 0.98, 0.2];

        let mut ticks = Vec::new();
        let mut projs = Vec::new();
        let mut meta = Vec::new();

        let rkt_positions = [
            [559.0, 1007.0, -899.0],
            [559.0, 1005.0, -916.0],
            [560.0, 1003.0, -932.0],
            [560.0, 1001.0, -948.0],
        ];
        let air_positions = [
            (2u8, 0u8, [1160.0, 883.0, -921.0], [0.0, 200.0, 0.0], air_pre_dir, PMETA_STRAIGHT | PMETA_HAS_EXACT_IV),
            (2, 0, [1145.0, 877.0, -922.0], [0.0, 200.0, 0.0], air_pre_dir, PMETA_STRAIGHT | PMETA_HAS_EXACT_IV),
            (2, 0, [1129.0, 871.0, -923.0], [0.0, 200.0, 0.0], air_pre_dir, PMETA_STRAIGHT | PMETA_HAS_EXACT_IV),
            (3, 1, [1145.0, 876.0, -925.0], [0.0, 17.1, 0.0], air_post_init_dir, PMETA_STRAIGHT | (1 << 4)),
            (3, 1, [1160.0, 882.0, -926.0], [0.0, 17.1, 0.0], air_post_init_dir, PMETA_STRAIGHT | (1 << 4)),
            (3, 1, [1176.0, 887.0, -927.0], [0.0, 17.1, 0.0], air_post_init_dir, PMETA_STRAIGHT | (1 << 4)),
        ];
        let flare_positions = [
            [0.0, 0.0, 100.0],
            [0.0, 20.0, 104.0],
            [0.0, 40.0, 104.0],
            [0.0, 60.0, 100.0],
        ];

        for t_off in 0..6usize {
            let start = projs.len() as u32;
            if t_off < 4 {
                projs.push(ProjectileSnapshot {
                    entity_id: 100,
                    serial: 11,
                    model_index: 1,
                    team: 2,
                    critical: false,
                    flags: 0,
                    sim_lead: 0,
                    origin: rkt_positions[t_off],
                    dir: init_dir,
                    angles: [85.7, 285.7, 0.0],
                });
                meta.push(PMETA_STRAIGHT | PMETA_HAS_EXACT_IV);
            } else if t_off == 4 {
                // New rocket reuses eid=100 immediately with serial=12 nearby (<256 HU)
                projs.push(ProjectileSnapshot {
                    entity_id: 100,
                    serial: 12,
                    model_index: 1,
                    team: 3,
                    critical: false,
                    flags: 0,
                    sim_lead: 0,
                    origin: [500.0, 1000.0, -900.0],
                    dir: [0.0, 1.0, 0.0],
                    angles: [0.0, 90.0, 0.0],
                });
                meta.push(PMETA_STRAIGHT | PMETA_HAS_EXACT_IV);
            }
            let (at, _ad, apos, aang, adir, ameta) = air_positions[t_off];
            projs.push(ProjectileSnapshot {
                entity_id: 200,
                serial: 7,
                model_index: 1,
                team: at,
                critical: false,
                flags: 0,
                sim_lead: 0,
                origin: apos,
                dir: adir,
                angles: aang,
            });
            meta.push(ameta);
            if t_off < 4 {
                projs.push(ProjectileSnapshot {
                    entity_id: 300,
                    serial: 9,
                    model_index: 2,
                    team: 2,
                    critical: false,
                    flags: 0,
                    sim_lead: 0,
                    origin: flare_positions[t_off],
                    dir: flare_init_dir,
                    angles: [0.0, 90.0, 0.0],
                });
                meta.push(0);
            }
            let mut tk = mk_tick(10 + t_off as i32);
            tk.proj_start = start;
            tk.proj_len = (projs.len() as u32 - start) as u16;
            ticks.push(tk);
        }
        // Final empty tick 16 so tick 15 is the airblasted rocket's final tick before detonation
        ticks.push(mk_tick(16));

        finalize_projectile_directions(&ticks, &mut projs, &meta);

        let tl = DemoTimeline {
            header: DemoHeader {
                demo_protocol: 3,
                network_protocol: 24,
                server_name: String::new(),
                client_name: String::new(),
                map_name: String::new(),
                game_directory: String::new(),
                playback_time: 1.0,
                playback_ticks: 16,
                playback_frames: 16,
                signon_length: 0,
            },
            tick_interval: 0.015,
            is_stv: false,
            pov_entity_id: None,
            pov_userids: Vec::new(),
            player_names: Vec::new(),
            model_precache: Vec::new(),
            dynamic_models: Vec::new(),
            materials: Vec::new(),
            sound_precache: Vec::new(),
            sounds: crate::cache::PodBuf::new(),
            ticks: ticks.into(),
            pov_hud_states: crate::cache::PodBuf::new(),
            pov_bob_keys: crate::cache::PodBuf::new(),
            player_tracks: Vec::new(),
            player_track_by_eid: [u16::MAX; 128],
            projectiles_flat: projs
                .into_iter()
                .map(PackedProjectile::from_snap)
                .collect::<Vec<_>>()
                .into(),
            prop_tracks: Vec::new(),
            observed_prop_seeds: crate::cache::PodBuf::new(),
            objective_ticks: Vec::new(),
            objective_states: Vec::new(),
            match_hud_ticks: Vec::new(),
            match_hud_states: Vec::new(),
            wearables_flat: crate::cache::PodBuf::new(),
            medibeams_flat: crate::cache::PodBuf::new(),
            explosions: crate::cache::PodBuf::new(),
            blood_events: crate::cache::PodBuf::new(),
            ragdolls: crate::cache::PodBuf::new(),
            damage_numbers: crate::cache::PodBuf::new(),
            airblasts: crate::cache::PodBuf::new(),
            muzzle_flashes: crate::cache::PodBuf::new(),
            tracers: crate::cache::PodBuf::new(),
            sniper_rails: crate::cache::PodBuf::new(),
            kills: Vec::new(),
            feed_events: Vec::new(),
            damage_indicators: crate::cache::PodBuf::new(),
            weapon_cosmetics: crate::cache::PodBuf::new(),
            pov_cp_touch: crate::cache::PodBuf::new(),
            anim_events: crate::cache::PodBuf::new(),
            all_highlights: Vec::new(),
            highlights: Vec::new(),
            clips: Vec::new(),
            used_models: UsedDemoModels::default(),
        };

        let mut out = SampledFrame::default();
        // Steep downward rocket on its FINAL tick (13.5, just before detonation + eid reuse at 14):
        // must hold exact flight direction & origin (NO snap to [1,0,0] and NO interpolation to serial=12!).
        tl.sample_into(13.5, &mut out);
        let rkt = out
            .projectiles
            .iter()
            .find(|p| p.entity_id == 100 && p.serial == 11)
            .expect("rocket present on final alive tick 13.5");
        assert!(
            dot3(rkt.dir, rkt_true_dir) > 0.9999,
            "rocket snapped direction on final tick: got {:?}, expected {:?}",
            rkt.dir,
            rkt_true_dir
        );
        assert_eq!(
            rkt.origin, rkt_positions[3],
            "must not interpolate across serial boundary when eid=100 is reused"
        );

        // Airblasted rocket: pre-deflection at 11.5 matches pre_true_dir; post-deflection final tick
        // 15.5 matches reflected +X flight direction (NOT stale -X m_vInitialVelocity or [1,0,0]!).
        tl.sample_into(11.5, &mut out);
        let air_pre = out.projectiles.iter().find(|p| p.entity_id == 200).unwrap();
        assert!(dot3(air_pre.dir, pre_true_dir) > 0.9999);

        tl.sample_into(15.5, &mut out);
        let air_post = out.projectiles.iter().find(|p| p.entity_id == 200).unwrap();
        let expected_post = [31.0f32, 11.0, -2.0];
        let ep_len = (expected_post[0].powi(2) + expected_post[1].powi(2) + expected_post[2].powi(2)).sqrt();
        let expected_post_dir = [expected_post[0] / ep_len, expected_post[1] / ep_len, expected_post[2] / ep_len];
        assert!(
            dot3(air_post.dir, expected_post_dir) > 0.999,
            "airblasted rocket snapped on final tick: got {:?}, expected {:?}",
            air_post.dir,
            expected_post_dir
        );

        // Curved flare on final tick 13.5 carries forward downward arc tangent (0, 20, -4) instead of [1, 0, 0]
        tl.sample_into(13.5, &mut out);
        let fl = out.projectiles.iter().find(|p| p.entity_id == 300).unwrap();
        let fl_exp = [0.0f32, 20.0 / 416.0f32.sqrt(), -4.0 / 416.0f32.sqrt()];
        assert!(
            dot3(fl.dir, fl_exp) > 0.999,
            "curved flare snapped on final tick: got {:?}, expected {:?}",
            fl.dir,
            fl_exp
        );
    }

    #[test]
    fn spy_backstab_custom_gesture_and_carrying_object_flag() {
        // Spy backstab emits `PLAYERANIMEVENT_CUSTOM_GESTURE` (20) + `ACT_MP_ATTACK_STAND_SECONDARYFIRE` (1088)
        assert_eq!(
            classify_player_anim_event(20, 1088),
            Some(PlayerAnimEventKind::AttackSecondary)
        );
        assert_eq!(
            classify_player_anim_event(20, 1092),
            Some(PlayerAnimEventKind::AttackSecondary)
        );
        // Unrelated custom gestures (Halloween kart / grappling hook) must not trigger secondary attacks
        assert_eq!(classify_player_anim_event(20, 1860), None);
        assert_eq!(classify_player_anim_event(20, 1872), None);
        assert_eq!(
            classify_player_anim_event(40, 0),
            Some(PlayerAnimEventKind::AttackPrimarySuper)
        );

        // `PlayerSnapshot` stays comfortably within a single 64-byte cache line (56 B)
        assert_eq!(std::mem::size_of::<PlayerSnapshot>(), 56);
        let mut s = mk_snap(9, [0.0; 3], [0.0; 3], 0.0, 0.0);
        assert!(!s.is_carrying_object());
        s.flags |= 256;
        assert!(s.is_carrying_object());
        assert!(s.is_alive());
    }

    #[test]
    fn phlogistinator_flags_dynamic_models_and_rage_crit_buff() {
        use crate::entity::PlayerEntityState;
        use crate::stringtable::DYNAMIC_MODEL_INDEX_BASE;

        assert_eq!(std::mem::size_of::<PlayerSnapshot>(), 56);
        let mut s = mk_snap(7, [0.0; 3], [0.0; 3], 0.0, 0.0);
        assert!(!s.is_phlogistinator());
        assert!(!s.is_flamethrower_crit());
        s.flags |= 128 | 512 | 1024;
        assert!(s.is_flamethrowing());
        assert!(s.is_flamethrower_crit());
        assert!(s.is_phlogistinator());

        let mut st = StringTableStore::default();
        st.model_precache
            .push("models/weapons/c_models/c_flamethrower/c_flamethrower.mdl".into());
        st.model_is_flamethrower.push(true);
        st.model_is_phlogistinator.push(false);
        st.dynamic_models.push(
            "models/workshop/weapons/c_models/c_drg_phlogistinator/c_drg_phlogistinator.mdl".into(),
        );
        st.dynamic_model_is_flamethrower.push(true);
        st.dynamic_model_is_phlogistinator.push(true);

        assert!(st.is_flamethrower_model(0));
        assert!(!st.is_phlogistinator_model(0));
        assert!(st.is_flamethrower_model(DYNAMIC_MODEL_INDEX_BASE));
        assert!(st.is_phlogistinator_model(DYNAMIC_MODEL_INDEX_BASE));

        let mut pe = PlayerEntityState::default();
        // `TF_COND_CRITBOOSTED_RAGE_BUFF` (44 -> `m_nPlayerCondEx` bit 12): Phlogistinator Mmmph!
        pe.player_cond_ex = 1 << (44 - 32);
        assert!(pe.has_rage_crit_buff());
        assert_eq!(pe.effective_cond() & (1 << 11), 0);
        // `TF_COND_CRITBOOSTED_USER_BUFF` (34 -> bit 2) folds directly into bit 11
        pe.player_cond_ex = 1 << (34 - 32);
        assert_ne!(pe.effective_cond() & (1 << 11), 0);

        // Verify `sample_player_flame_history` matches compact `player_tracks` by `entity_id`,
        // not by vector index (prevents silent empty/wrong-player flame warm-sim!).
        let mut s_fire = mk_snap(19, [100.0, 200.0, 50.0], [0.0; 3], 5.0, 90.0);
        s_fire.flags |= 128 | 1024;
        let tl = DemoTimeline {
            header: DemoHeader {
                demo_protocol: 4,
                network_protocol: 24,
                server_name: String::new(),
                client_name: String::new(),
                map_name: String::new(),
                game_directory: String::new(),
                playback_time: 1.0,
                playback_ticks: 66,
                playback_frames: 66,
                signon_length: 0,
            },
            tick_interval: 0.015,
            is_stv: false,
            pov_entity_id: None,
            pov_userids: Vec::new(),
            player_names: Vec::new(),
            model_precache: Vec::new(),
            dynamic_models: Vec::new(),
            materials: Vec::new(),
            sound_precache: Vec::new(),
            sounds: crate::cache::PodBuf::new(),
            ticks: crate::cache::PodBuf::new(),
            pov_hud_states: crate::cache::PodBuf::new(),
            pov_bob_keys: crate::cache::PodBuf::new(),
            player_tracks: vec![mk_track(19, vec![100, 105, 110], vec![s_fire, s_fire, s_fire])],
            player_track_by_eid: [u16::MAX; 128],
            projectiles_flat: crate::cache::PodBuf::new(),
            prop_tracks: Vec::new(),
            observed_prop_seeds: crate::cache::PodBuf::new(),
            objective_ticks: Vec::new(),
            objective_states: Vec::new(),
            match_hud_ticks: Vec::new(),
            match_hud_states: Vec::new(),
            wearables_flat: crate::cache::PodBuf::new(),
            medibeams_flat: crate::cache::PodBuf::new(),
            explosions: crate::cache::PodBuf::new(),
            blood_events: crate::cache::PodBuf::new(),
            ragdolls: crate::cache::PodBuf::new(),
            damage_numbers: crate::cache::PodBuf::new(),
            airblasts: crate::cache::PodBuf::new(),
            muzzle_flashes: crate::cache::PodBuf::new(),
            tracers: crate::cache::PodBuf::new(),
            sniper_rails: crate::cache::PodBuf::new(),
            kills: Vec::new(),
            feed_events: Vec::new(),
            damage_indicators: crate::cache::PodBuf::new(),
            weapon_cosmetics: crate::cache::PodBuf::new(),
            pov_cp_touch: crate::cache::PodBuf::new(),
            anim_events: crate::cache::PodBuf::new(),
            all_highlights: Vec::new(),
            highlights: Vec::new(),
            clips: Vec::new(),
            used_models: UsedDemoModels::default(),
        };
        let mut hist = Vec::new();
        tl.sample_player_flame_history(19, 110.0, 0.68, false, &mut hist);
        assert_eq!(hist.len(), 3);
        assert!(hist.iter().all(|h| h.5));
        let mut tl_indexed = tl;
        tl_indexed.player_track_by_eid[19] = 0;
        tl_indexed.sample_player_flame_history(19, 110.0, 0.68, false, &mut hist);
        assert_eq!(hist.len(), 3);
        assert!(hist.iter().all(|h| h.5));
    }

    #[test]
    fn pvs_blink_bridge_handles_short_gaps_and_rejects_long_or_teleport_gaps() {
        let mut ticks = Vec::new();
        for t in 0..=100 {
            ticks.push(mk_tick(t));
        }
        // eid 2: short 20-tick (0.3s) blink moving 100 HU -> bridged smoothly!
        let p_short = mk_track(
            2,
            vec![10, 30],
            vec![
                mk_snap(2, [0.0, 0.0, 0.0], [300.0, 0.0, 0.0], 0.0, 0.0),
                mk_snap(2, [100.0, 0.0, 0.0], [300.0, 0.0, 0.0], 0.0, 40.0),
            ],
        );
        // eid 3: long 80-tick (1.2s > 0.55s cap) PVS absence -> NOT bridged!
        let p_long = mk_track(
            3,
            vec![10, 90],
            vec![
                mk_snap(3, [0.0, 50.0, 0.0], [0.0; 3], 0.0, 0.0),
                mk_snap(3, [10.0, 50.0, 0.0], [0.0; 3], 0.0, 0.0),
            ],
        );
        // eid 4: short 20-tick gap with teleporter jump (2000 HU) -> NOT bridged!
        let p_tele = mk_track(
            4,
            vec![10, 30],
            vec![
                mk_snap(4, [0.0, 100.0, 0.0], [0.0; 3], 0.0, 0.0),
                mk_snap(4, [2000.0, 100.0, 0.0], [0.0; 3], 0.0, 0.0),
            ],
        );

        let tl = DemoTimeline {
            header: DemoHeader {
                demo_protocol: 3,
                network_protocol: 24,
                server_name: String::new(),
                client_name: String::new(),
                map_name: String::new(),
                game_directory: String::new(),
                playback_time: 1.5,
                playback_ticks: 100,
                playback_frames: 100,
                signon_length: 0,
            },
            tick_interval: 0.015,
            is_stv: false,
            pov_entity_id: Some(1),
            pov_userids: Vec::new(),
            player_names: Vec::new(),
            model_precache: Vec::new(),
            dynamic_models: Vec::new(),
            materials: Vec::new(),
            sound_precache: Vec::new(),
            sounds: crate::cache::PodBuf::new(),
            ticks: ticks.into(),
            pov_hud_states: crate::cache::PodBuf::new(),
            pov_bob_keys: crate::cache::PodBuf::new(),
            player_tracks: vec![p_short, p_long, p_tele],
            player_track_by_eid: [u16::MAX; 128],
            projectiles_flat: crate::cache::PodBuf::new(),
            prop_tracks: Vec::new(),
            observed_prop_seeds: crate::cache::PodBuf::new(),
            objective_ticks: vec![5, 25],
            objective_states: vec![
                ObjectiveResourceState {
                    valid: true,
                    num_control_points: 5,
                    owner: [3, 3, 0, 2, 2, 0, 0, 0],
                    capping_team: [0; 8],
                    cp_locked: 0,
                    cp_visible: 0x1F,
                    cp_in_mini_round: 0x1F,
                    path_distance: [0.0; 8],
                    ..ObjectiveResourceState::default()
                },
                ObjectiveResourceState {
                    valid: true,
                    num_control_points: 5,
                    owner: [3, 3, 2, 2, 2, 0, 0, 0],
                    capping_team: [0; 8],
                    cp_locked: 0,
                    cp_visible: 0x1F,
                    cp_in_mini_round: 0x1F,
                    path_distance: [0.0; 8],
                    ..ObjectiveResourceState::default()
                },
            ],
            match_hud_ticks: Vec::new(),
            match_hud_states: Vec::new(),
            wearables_flat: crate::cache::PodBuf::new(),
            medibeams_flat: crate::cache::PodBuf::new(),
            explosions: crate::cache::PodBuf::new(),
            blood_events: crate::cache::PodBuf::new(),
            ragdolls: crate::cache::PodBuf::new(),
            damage_numbers: crate::cache::PodBuf::new(),
            airblasts: crate::cache::PodBuf::new(),
            muzzle_flashes: crate::cache::PodBuf::new(),
            tracers: crate::cache::PodBuf::new(),
            sniper_rails: crate::cache::PodBuf::new(),
            kills: Vec::new(),
            feed_events: Vec::new(),
            damage_indicators: crate::cache::PodBuf::new(),
            weapon_cosmetics: crate::cache::PodBuf::new(),
            pov_cp_touch: crate::cache::PodBuf::new(),
            anim_events: crate::cache::PodBuf::new(),
            all_highlights: Vec::new(),
            highlights: Vec::new(),
            clips: Vec::new(),
            used_models: UsedDemoModels::default(),
        };

        let mut out = SampledFrame::default();
        tl.sample_into(20.0, &mut out);
        // Only eid 2 should be bridged at midpoint tick 20 (x=50, yaw=20)
        assert_eq!(out.players.len(), 1);
        assert_eq!(out.players[0].entity_id, 2);
        assert!((out.players[0].origin[0] - 50.0).abs() < 1e-3);
        assert!((out.players[0].yaw - 20.0).abs() < 1e-3);
        assert_eq!(out.objective.unwrap().owner[2], 0);

        tl.sample_into(26.0, &mut out);
        assert_eq!(out.objective.unwrap().owner[2], 2);
    }

    #[test]
    fn real_tf2_pov_demos_persist_props_and_track_objective_resource() {
        let tf_dir = std::path::PathBuf::from(std::env::var("HOME").unwrap_or_default())
            .join(".local/share/Steam/steamapps/common/Team Fortress 2/tf");
        for demo_name in ["suijin.dem", "swift.dem"] {
            let demo_path = tf_dir.join(demo_name);
            if !demo_path.exists() {
                continue;
            }
            let tl = DemoTimeline::load(&demo_path, true).expect("load real POV demo");
            assert!(
                !tl.objective_states.is_empty(),
                "{demo_name}: expected CTFObjectiveResource states"
            );
            assert!(
                tl.objective_states
                    .iter()
                    .any(|o| o.valid && o.num_control_points > 0),
                "{demo_name}: expected non-zero m_iNumControlPoints"
            );
            assert!(
                !tl.observed_prop_seeds.is_empty(),
                "{demo_name}: expected observed dynamic prop seeds"
            );
            let mid_tick = (tl.min_tick() + tl.max_tick()) as f64 * 0.5;
            let mut out = SampledFrame::default();
            tl.sample_into(mid_tick, &mut out);
            assert!(
                out.dynamic_props.len() >= 10,
                "{demo_name}: expected persisted dynamic props at mid-demo, got {}",
                out.dynamic_props.len()
            );
            eprintln!(
                "[verify {demo_name}] map={} ticks={} prop_tracks={} observed_seeds={} mid_props={} obj_changes={} last_obj={:?}",
                tl.header.map_name,
                tl.ticks.len(),
                tl.prop_tracks.len(),
                tl.observed_prop_seeds.len(),
                out.dynamic_props.len(),
                tl.objective_states.len(),
                tl.objective_states.last(),
            );
            if demo_name == "swift.dem" {
                let mut sentry_pose_changes = 0usize;
                let mut sentry_build_seq2 = 0usize;
                let mut sentry_active_overlays = 0usize;
                for tr in &tl.prop_tracks {
                    let mut prev_yaw: Option<f32> = None;
                    for st in tr.states.iter().filter_map(|p| p.to_opt()) {
                        let mpath = tl
                            .model_precache
                            .get(st.model_index as usize)
                            .map(|s| s.as_str())
                            .unwrap_or("");
                        if mpath.contains("buildables/sentry") && !mpath.contains("gibs/") {
                            assert_eq!(st.pose_loop_mask, 1 << 1, "sentry aim_yaw must loop ({mpath})");
                            assert!(!st.client_side_anim, "sentry must be server-side animated ({mpath})");
                            if let Some(py) = prev_yaw {
                                if (st.pose_params[1] - py).abs() > 1e-3 {
                                    sentry_pose_changes += 1;
                                }
                            }
                            prev_yaw = Some(st.pose_params[1]);
                            if mpath.ends_with("sentry1_heavy.mdl") && st.sequence == 2 && st.cycle > 0.05 {
                                sentry_build_seq2 += 1;
                            }
                            if st.overlays.iter().any(|o| o.is_active()) {
                                sentry_active_overlays += 1;
                            }
                        }
                    }
                }
                eprintln!(
                    "[verify swift.dem sentries] pose_changes={sentry_pose_changes} build_seq2={sentry_build_seq2} active_overlays={sentry_active_overlays}"
                );
                assert!(sentry_pose_changes > 50, "expected live sentry aim_yaw changes");
                assert!(sentry_build_seq2 > 20, "expected sentry1_heavy build seq=2 animation progress");
                assert!(sentry_active_overlays > 10, "expected active sentry firing overlays");
            }
        }
    }

    #[test]
    fn sparse_prop_animation_interpolates_looping_yaw_linear_pitch_and_overlays() {
        let mk_sentry = |cycle: f32, pitch: f32, yaw: f32, ov_cycle: f32, ov_weight: f32| {
            let mut overlays = [PropAnimOverlay::INACTIVE; 4];
            if ov_weight > 0.0 {
                overlays[0] = PropAnimOverlay {
                    sequence: 1,
                    order: 0,
                    cycle: ov_cycle,
                    weight: ov_weight,
                };
            }
            DynamicPropSnapshot {
                entity_id: 200,
                model_index: 55,
                skin: 0,
                body: 0,
                team: 2,
                obj_kind: 0,
                health: 0,
                max_health: 0,
                upgrade_level: 1,
                obj_mode: 0,
                builder_entity: 0,
                item_def_index: 0,
                sequence: 0,
                seq_start_tick: 10,
                playback_rate: 1.0,
                cycle,
                client_side_anim: false,
                pose_loop_mask: 1 << 1, // bit 1 = aim_yaw loops; bit 0 = aim_pitch linear
                scale: 1.0,
                origin: [100.0, 200.0, 0.0],
                angles: [0.0, 0.0, 0.0],
                pose_params: [pitch, yaw, 0.0, 0.0],
                overlays,
            }
        };
        let tl = DemoTimeline {
            header: DemoHeader {
                demo_protocol: 3,
                network_protocol: 24,
                server_name: String::new(),
                client_name: String::new(),
                map_name: String::new(),
                game_directory: String::new(),
                playback_time: 1.0,
                playback_ticks: 10,
                playback_frames: 10,
                signon_length: 0,
            },
            tick_interval: 0.015,
            is_stv: false,
            pov_entity_id: Some(1),
            pov_userids: Vec::new(),
            player_names: Vec::new(),
            model_precache: Vec::new(),
            dynamic_models: Vec::new(),
            materials: Vec::new(),
            sound_precache: Vec::new(),
            sounds: crate::cache::PodBuf::new(),
            ticks: (10..=14).map(mk_tick).collect::<Vec<_>>().into(),
            pov_hud_states: crate::cache::PodBuf::new(),
            pov_bob_keys: crate::cache::PodBuf::new(),
            player_tracks: Vec::new(),
            player_track_by_eid: [u16::MAX; 128],
            projectiles_flat: crate::cache::PodBuf::new(),
            prop_tracks: vec![DynamicPropTrack {
                entity_id: 200,
                min_tick: 10,
                max_tick: i32::MAX,
                // Sparse 4-tick SentryThink interval: 10 -> 14
                // Pitch sweeps 0.1 -> 0.9 (must stay linear at 0.5, NOT wrap!)
                // Yaw wraps 0.96 -> 0.04 (must take shortest path across 0.0!)
                // Overlay fire cycle wraps 0.90 -> 0.10 while weight fades 1.0 -> 0.5
                ticks: vec![10, 14].into(),
                states: vec![
                    PackedPropState::from_opt(Some(mk_sentry(0.90, 0.10, 0.96, 0.90, 1.0))),
                    PackedPropState::from_opt(Some(mk_sentry(0.10, 0.90, 0.04, 0.10, 0.5))),
                ]
                .into(),
            }],
            observed_prop_seeds: crate::cache::PodBuf::new(),
            objective_ticks: Vec::new(),
            objective_states: Vec::new(),
            match_hud_ticks: Vec::new(),
            match_hud_states: Vec::new(),
            wearables_flat: crate::cache::PodBuf::new(),
            medibeams_flat: crate::cache::PodBuf::new(),
            explosions: crate::cache::PodBuf::new(),
            blood_events: crate::cache::PodBuf::new(),
            ragdolls: crate::cache::PodBuf::new(),
            damage_numbers: crate::cache::PodBuf::new(),
            airblasts: crate::cache::PodBuf::new(),
            muzzle_flashes: crate::cache::PodBuf::new(),
            tracers: crate::cache::PodBuf::new(),
            sniper_rails: crate::cache::PodBuf::new(),
            kills: Vec::new(),
            feed_events: Vec::new(),
            damage_indicators: crate::cache::PodBuf::new(),
            weapon_cosmetics: crate::cache::PodBuf::new(),
            pov_cp_touch: crate::cache::PodBuf::new(),
            anim_events: crate::cache::PodBuf::new(),
            all_highlights: Vec::new(),
            highlights: Vec::new(),
            clips: Vec::new(),
            used_models: UsedDemoModels::default(),
        };

        let mut out = SampledFrame::default();
        // Midpoint tick 12.0 is strictly inside the sparse [10, 14] span!
        tl.sample_into(12.0, &mut out);
        assert_eq!(out.dynamic_props.len(), 1);
        let s = out.dynamic_props[0];
        assert!(
            s.cycle.abs() < 1e-3 || (s.cycle - 1.0).abs() < 1e-3,
            "server cycle must wrap smoothly across 0.9->0.1 at midpoint: {}",
            s.cycle
        );
        assert!(
            (s.pose_params[0] - 0.5).abs() < 1e-3,
            "non-looping aim_pitch must linearly interpolate 0.1->0.9 to 0.5, got {}",
            s.pose_params[0]
        );
        assert!(
            s.pose_params[1].abs() < 1e-3 || (s.pose_params[1] - 1.0).abs() < 1e-3,
            "looping aim_yaw must wrap shortest path 0.96->0.04 through 0.0, got {}",
            s.pose_params[1]
        );
        assert!(
            s.overlays[0].cycle.abs() < 1e-3 || (s.overlays[0].cycle - 1.0).abs() < 1e-3,
            "overlay cycle must wrap smoothly 0.9->0.1 through 0.0, got {}",
            s.overlays[0].cycle
        );
        assert!(
            (s.overlays[0].weight - 0.75).abs() < 1e-3,
            "overlay weight must interpolate 1.0->0.5 to 0.75, got {}",
            s.overlays[0].weight
        );
    }

    #[test]
    fn sample_into_subtick_interpolates_active_fov_smoothly() {
        let mut t0 = mk_tick(405);
        t0.pov_hud_idx = 0;
        let mut t1 = mk_tick(406);
        t1.pov_hud_idx = 1;
        let mut t2 = mk_tick(407);
        t2.pov_hud_idx = 2;
        let pov_hud_states = vec![
            PovHudSnapshot {
                active_fov_43: 90.0,
                ..Default::default()
            },
            PovHudSnapshot {
                active_fov_43: 80.0,
                ..Default::default()
            },
            PovHudSnapshot {
                active_fov_43: 0.0, // default FOV sentinel (= 90.0)
                ..Default::default()
            },
        ];
        let tl = DemoTimeline {
            header: DemoHeader {
                demo_protocol: 3,
                network_protocol: 24,
                server_name: String::new(),
                client_name: String::new(),
                map_name: String::new(),
                game_directory: String::new(),
                playback_time: 1.0,
                playback_ticks: 10,
                playback_frames: 10,
                signon_length: 0,
            },
            tick_interval: 0.015,
            is_stv: false,
            pov_entity_id: Some(1),
            pov_userids: Vec::new(),
            player_names: vec![String::new(); 4],
            model_precache: Vec::new(),
            dynamic_models: Vec::new(),
            materials: Vec::new(),
            sound_precache: Vec::new(),
            sounds: crate::cache::PodBuf::new(),
            ticks: vec![t0, t1, t2].into(),
            pov_hud_states: pov_hud_states
                .into_iter()
                .map(PackedPovHud::from_snap)
                .collect::<Vec<_>>()
                .into(),
            pov_bob_keys: crate::cache::PodBuf::new(),
            player_tracks: Vec::new(),
            player_track_by_eid: [u16::MAX; 128],
            projectiles_flat: crate::cache::PodBuf::new(),
            prop_tracks: Vec::new(),
            observed_prop_seeds: crate::cache::PodBuf::new(),
            objective_ticks: Vec::new(),
            objective_states: Vec::new(),
            match_hud_ticks: Vec::new(),
            match_hud_states: Vec::new(),
            wearables_flat: crate::cache::PodBuf::new(),
            medibeams_flat: crate::cache::PodBuf::new(),
            explosions: crate::cache::PodBuf::new(),
            blood_events: crate::cache::PodBuf::new(),
            ragdolls: crate::cache::PodBuf::new(),
            damage_numbers: crate::cache::PodBuf::new(),
            airblasts: crate::cache::PodBuf::new(),
            muzzle_flashes: crate::cache::PodBuf::new(),
            tracers: crate::cache::PodBuf::new(),
            sniper_rails: crate::cache::PodBuf::new(),
            kills: Vec::new(),
            feed_events: Vec::new(),
            damage_indicators: crate::cache::PodBuf::new(),
            weapon_cosmetics: crate::cache::PodBuf::new(),
            pov_cp_touch: crate::cache::PodBuf::new(),
            anim_events: crate::cache::PodBuf::new(),
            all_highlights: Vec::new(),
            highlights: Vec::new(),
            clips: Vec::new(),
            used_models: UsedDemoModels::default(),
        };
        let mut out = SampledFrame::default();
        tl.sample_into(405.5, &mut out);
        assert!(
            (out.pov_hud.active_fov_43 - 85.0).abs() < 0.01,
            "expected smooth 85.0° midpoint, got {}",
            out.pov_hud.active_fov_43
        );
        tl.sample_into(406.5, &mut out);
        assert!(
            (out.pov_hud.active_fov_43 - 85.0).abs() < 0.01,
            "expected smooth 80->90 sentinel midpoint 85.0°, got {}",
            out.pov_hud.active_fov_43
        );
    }

    #[test]
    fn finalize_spectator_pov_camera_uses_smoothed_track_and_class_eye_height() {
        let mut ticks = Vec::new();
        let mut samples = Vec::new();
        let mut track_ticks = Vec::new();
        let mut obs_vz = Vec::new();
        for i in 0..6 {
            let t = 100 + i;
            let mut ts = mk_tick(t);
            ts.pov_obs_mode = if i < 2 { 5 } else { 4 }; // Chase -> In-Eye
            ts.pov_obs_target = 13;
            ts.pov_origin = [0.0, 0.0, 45.0]; // stale raw position
            ts.pov_angles = [0.0, 10.0, 0.0]; // chase orbit angles
            ticks.push(ts);
            // Local spectator `m_vecViewOffset[2]` stays 75 in Chase, syncs to 68 (Soldier) in In-Eye
            obs_vz.push(if i < 2 { 75.0 } else { 68.0 });
            track_ticks.push(t);
            let mut s = mk_snap(13, [i as f32 * 5.0, 20.0, 128.0], [0.0; 3], -2.5, 86.0 + i as f32);
            s.class_id = 3; // standing Soldier (eye height = 68.0 HU)
            samples.push(s);
        }
        let tracks = vec![mk_track(13, track_ticks, samples)];
        finalize_spectator_pov_camera(&mut ticks, &tracks, &obs_vz, 0.015);
        // Chase mode: exact Valve `GetChaseCamViewOffset` (`VEC_VIEW = 72 HU` -> `128 + 72 = 200`),
        // keeps spectator orbit angles (`c_baseplayer.cpp:1429`).
        assert!((ticks[0].pov_origin[2] - 200.0).abs() < 0.01);
        assert!((ticks[0].pov_angles[1] - 10.0).abs() < 0.01);
        // In-Eye mode: exact Soldier standing height (`128 + 68 = 196`), synced PCHIP target origin & eye angles
        assert!((ticks[4].pov_origin[0] - 20.0).abs() < 0.01);
        assert!((ticks[4].pov_origin[2] - 196.0).abs() < 0.01);
        assert!((ticks[4].pov_angles[0] - (-2.5)).abs() < 0.01);
        assert!((ticks[4].pov_angles[1] - 90.0).abs() < 0.01);
    }
}

#[inline]
fn contains_ascii_ci(haystack: &str, needle_lower: &[u8]) -> bool {
    let hb = haystack.as_bytes();
    let n = needle_lower.len();
    if n == 0 || hb.len() < n {
        return false;
    }
    let first = needle_lower[0];
    for i in 0..=hb.len() - n {
        if hb[i].to_ascii_lowercase() == first
            && hb[i + 1..i + n]
                .iter()
                .zip(&needle_lower[1..])
                .all(|(&a, &b)| a.to_ascii_lowercase() == b)
        {
            return true;
        }
    }
    false
}

#[inline]
fn ends_with_ascii_ci(haystack: &str, suffix_lower: &[u8]) -> bool {
    let hb = haystack.as_bytes();
    let n = suffix_lower.len();
    if hb.len() < n {
        return false;
    }
    hb[hb.len() - n..]
        .iter()
        .zip(suffix_lower)
        .all(|(&a, &b)| a.to_ascii_lowercase() == b)
}

fn compute_burn_runs(ticks: &[i32], samples: &[PlayerSnapshot], max_tick: i32) -> Vec<[i32; 2]> {
    let mut runs = Vec::new();
    let n = ticks.len();
    let mut i = 0;
    while i < n {
        let s = samples[i];
        if !s.is_alive() || !s.is_burning() {
            i += 1;
            continue;
        }
        let start_tick = ticks[i];
        let mut end_i = i;
        while end_i + 1 < n {
            let next_s = samples[end_i + 1];
            let dt = ticks[end_i + 1] - ticks[end_i];
            if !next_s.is_alive() || !next_s.is_burning() || dt > 32 {
                break;
            }
            end_i += 1;
        }
        let valid_end = if end_i + 1 < n {
            ticks[end_i + 1] - 1
        } else {
            max_tick
        };
        runs.push([start_tick, valid_end]);
        i = end_i + 1;
    }
    runs
}

/// Exact Valve `CProxyBurnLevel::OnBind` (`c_tf_player.cpp:1870-1884`):
/// fades `0 -> 1` in `0.3s`, then fades `1 -> 0` over the remaining `9.7s` of `TF_BURNING_FLAME_LIFE = 10.0s`.
#[inline]
pub fn eval_tf2_burn_level(elapsed_secs: f32) -> f32 {
    const PEAK: f32 = 0.3;
    const LIFE: f32 = 10.0;
    if elapsed_secs <= 0.0 {
        0.0
    } else if elapsed_secs < PEAK {
        (elapsed_secs / PEAK).clamp(0.0, 1.0)
    } else {
        (1.0 - (elapsed_secs - PEAK) / (LIFE - PEAK)).clamp(0.0, 1.0)
    }
}

/// Exact Valve TF2 viewmodel bob constants (`game/shared/tf/tf_weaponbase.cpp:4714-4800`).
pub const TF2_CL_BOBCYCLE: f32 = 0.8;
pub const TF2_CL_BOBUP: f32 = 0.5;
const TF2_BOB_MAX_SPEED: f32 = 320.0;
const TF2_BOB_SPEED_SCALE: f32 = 0.005;
const TF2_BOB_MIN: f32 = -7.0;
const TF2_BOB_MAX: f32 = 4.0;
const TF2_BOB_PERIOD_LATERAL: f64 = (TF2_CL_BOBCYCLE as f64) * 2.0;

/// Advance Valve `BobState_t` (`m_flBobTime`, `m_flLastSpeed`) by `dt` seconds toward
/// `target_speed` (`player->GetLocalVelocity().Length2D()`, `tf_weaponbase.cpp:4748-4765`).
#[inline]
fn step_tf2_viewmodel_bob(
    prev_bob_time: f64,
    prev_speed: f32,
    target_speed: f32,
    dt: f32,
) -> (f64, f32) {
    if dt <= 0.0 {
        return (prev_bob_time, prev_speed);
    }
    let max_speed_delta = (dt * TF2_BOB_MAX_SPEED).max(0.0);
    let speed = target_speed
        .clamp(prev_speed - max_speed_delta, prev_speed + max_speed_delta)
        .clamp(-TF2_BOB_MAX_SPEED, TF2_BOB_MAX_SPEED);
    // Continuous-time (high-FPS) limit of `m_flBobTime += dt * RemapVal(speed, 0, 320, 0, 1)`:
    // identical to Valve's per-frame Euler step at constant speed, and C¹-continuous across tick
    // boundaries during 320 HU/s² acceleration/deceleration ramps.
    let avg_speed = 0.5 * (prev_speed + speed);
    let bob_offset = avg_speed / TF2_BOB_MAX_SPEED;
    let bob_time = prev_bob_time + (dt as f64) * (bob_offset as f64);
    (bob_time, speed)
}

/// Precompute deterministic per-tick Valve `BobState_t` checkpoints for the recording POV player
/// so playback, slow-mo, pause, reverse scrubbing, and instant seeks all reproduce exact TF2 bob.
fn compute_pov_viewmodel_bob_track(
    ticks: &[TimelineTick],
    player_tracks: &[PlayerTrack],
    pov_entity_id: Option<u16>,
    tick_interval: f32,
) -> Vec<PovBobKey> {
    let Some(pov_eid) = pov_entity_id else {
        return Vec::new();
    };
    if ticks.is_empty() || tick_interval <= 0.0 {
        return Vec::new();
    }
    let Some(track) = player_tracks
        .iter()
        .find(|t| t.entity_id as u16 == pov_eid)
    else {
        return Vec::new();
    };

    let mut keys = Vec::with_capacity(ticks.len());
    let mut pi = 0usize;
    let mut bob_time = 0.0f64;
    let mut last_speed = 0.0f32;
    let mut prev_tick = ticks[0].tick;

    for (i, rec) in ticks.iter().enumerate() {
        let t = rec.tick;
        while pi < track.ticks.len() && track.ticks[pi] < t {
            pi += 1;
        }
        let target_speed = if pi < track.ticks.len() && track.ticks[pi] == t {
            let s = track.samples[pi];
            // Valve NOTENOTE (`tf_weaponbase.cpp:4740`): intentionally continues in midair
            // using `GetLocalVelocity().Length2D()` so bob never snaps on jump/landing.
            if s.is_alive() {
                (s.vel[0] * s.vel[0] + s.vel[1] * s.vel[1]).sqrt()
            } else {
                0.0
            }
        } else {
            0.0
        };

        if i > 0 {
            let dt_ticks = t - prev_tick;
            if dt_ticks > 0 && dt_ticks <= 16 {
                let dt = dt_ticks as f32 * tick_interval;
                (bob_time, last_speed) =
                    step_tf2_viewmodel_bob(bob_time, last_speed, target_speed, dt);
                bob_time = bob_time.rem_euclid(TF2_BOB_PERIOD_LATERAL);
            } else if dt_ticks > 16 {
                // Multi-tick recording gap: settle speed toward current target without spinning phase.
                let max_d = (dt_ticks as f32 * tick_interval).min(2.0) * TF2_BOB_MAX_SPEED;
                last_speed = target_speed
                    .clamp(last_speed - max_d, last_speed + max_d)
                    .clamp(-TF2_BOB_MAX_SPEED, TF2_BOB_MAX_SPEED);
            }
        }
        prev_tick = t;
        keys.push(PovBobKey {
            bob_time: bob_time as f32,
            last_speed,
        });
    }
    keys
}

/// Exact Valve `CalcViewModelBobHelper` waveform evaluation (`tf_weaponbase.cpp:4766-4800`).
#[inline]
pub fn eval_tf2_viewmodel_bob(bob_time: f64, speed: f32) -> PovViewModelBob {
    const INV_BOB_CYCLE: f64 = 1.0 / (TF2_CL_BOBCYCLE as f64);
    const INV_LATERAL: f64 = 1.0 / TF2_BOB_PERIOD_LATERAL;
    const FL_BOB_UP: f64 = TF2_CL_BOBUP as f64;
    const INV_BOB_UP: f64 = 1.0 / FL_BOB_UP;
    const INV_ONE_MINUS_UP: f64 = 1.0 / (1.0 - FL_BOB_UP);
    #[inline(always)]
    fn phase_to_rad(t: f64, inv_period: f64) -> f64 {
        let q = t * inv_period;
        let mut cycle = q - q.floor();
        if cycle >= 1.0 {
            cycle = 0.0;
        }
        if cycle < FL_BOB_UP {
            std::f64::consts::PI * cycle * INV_BOB_UP
        } else {
            std::f64::consts::PI + std::f64::consts::PI * (cycle - FL_BOB_UP) * INV_ONE_MINUS_UP
        }
    }

    let base = speed * TF2_BOB_SPEED_SCALE;

    // Vertical bob (period = cl_bobcycle = 0.8s at 320 HU/s)
    let v_rad = phase_to_rad(bob_time, INV_BOB_CYCLE);
    let vertical = (base * 0.3 + base * 0.7 * (v_rad.sin() as f32)).clamp(TF2_BOB_MIN, TF2_BOB_MAX);

    // Lateral bob (period = 2 * cl_bobcycle = 1.6s at 320 HU/s;
    // matches Valve's `flBobCycle*2` waveform identically for `cl_bobup = 0.5`)
    let l_rad = phase_to_rad(bob_time, INV_LATERAL);
    let lateral = (base * 0.3 + base * 0.7 * (l_rad.sin() as f32)).clamp(TF2_BOB_MIN, TF2_BOB_MAX);

    PovViewModelBob { vertical, lateral }
}

/// Exact Valve `AddViewModelBobHelper` (`game/shared/tf/tf_weaponbase.cpp:4808-4829`).
/// Modifies viewmodel `origin` and `angles_deg` (`[pitch, yaw, roll]`) in-place using exact
/// Source Engine `AngleVectors` basis vectors (`mathlib_base.cpp:919-959`).
#[inline]
pub fn add_tf2_viewmodel_bob(
    origin: &mut [f32; 3],
    angles_deg: &mut [f32; 3],
    bob: PovViewModelBob,
) {
    let (sp, cp) = angles_deg[0].to_radians().sin_cos();
    let (sy, cy) = angles_deg[1].to_radians().sin_cos();
    let (sr, cr) = angles_deg[2].to_radians().sin_cos();

    let forward = [cp * cy, cp * sy, -sp];
    let right = [
        -sr * sp * cy + cr * sy,
        -sr * sp * sy - cr * cy,
        -sr * cp,
    ];

    // Apply vertical bob along forward (scaled to 40%)
    origin[0] += forward[0] * (bob.vertical * 0.4);
    origin[1] += forward[1] * (bob.vertical * 0.4);
    origin[2] += forward[2] * (bob.vertical * 0.4);

    // Subtle world-Z bob (`origin[2] += m_flVerticalBob * 0.1f`)
    origin[2] += bob.vertical * 0.1;

    // Rotational bob (`ROLL`, `PITCH`, `YAW` in degrees)
    angles_deg[2] += bob.vertical * 0.5;
    angles_deg[0] -= bob.vertical * 0.4;
    angles_deg[1] -= bob.lateral * 0.3;

    // Lateral translation along original `right`
    origin[0] += right[0] * (bob.lateral * 0.2);
    origin[1] += right[1] * (bob.lateral * 0.2);
    origin[2] += right[2] * (bob.lateral * 0.2);
}

/// Exact Valve `CTFPlayerShared::UpdateInvisibility()` (`tf_player_shared.cpp:7645-7695`):
/// 1.0 s cloak-in fade, 2.0 s uncloak fade, and `0.85` (`TF_SPY_STEALTH_BLINKSCALE`) when bumped
/// (`TF_COND_STEALTHED_BLINK`, bit 9) or coated in Jarate (`TF_COND_URINE`, bit 24).
#[inline]
pub fn eval_tf2_spy_invis(cond: u32, invis_change_complete_time: f32, server_time: f32) -> f32 {
    let stealthed = (cond & (1 << 4)) != 0;
    let blink = (cond & ((1 << 9) | (1 << 24))) != 0;
    let rem = invis_change_complete_time - server_time;
    let mut invis = if rem > 0.0 && rem <= 3.0 {
        if stealthed {
            1.0 - rem
        } else {
            rem * 0.5
        }
    } else if stealthed {
        1.0
    } else {
        0.0
    };
    if blink {
        invis *= 0.85;
    }
    invis.clamp(0.0, 1.0)
}

#[cfg(test)]
mod cloak_tests {
    use super::eval_tf2_spy_invis;

    #[test]
    fn spy_invis_fade_in_out_and_blink_match_valve_tf2() {
        let stealthed = 1u32 << 4;
        let blink = 1u32 << 9;
        let jarate = 1u32 << 24;

        // 1.0 s cloak-in fade (0.4 s remaining -> 0.60 cloaked)
        assert!((eval_tf2_spy_invis(stealthed, 100.4, 100.0) - 0.60).abs() < 1e-4);
        // Fully cloaked after complete time
        assert!((eval_tf2_spy_invis(stealthed, 100.0, 100.5) - 1.00).abs() < 1e-4);
        // Bumped / Jarate cloaked Spy scales by TF_SPY_STEALTH_BLINKSCALE = 0.85
        assert!((eval_tf2_spy_invis(stealthed | blink, 100.0, 100.5) - 0.85).abs() < 1e-4);
        assert!((eval_tf2_spy_invis(stealthed | jarate, 100.0, 100.5) - 0.85).abs() < 1e-4);
        // 2.0 s uncloak fade (1.2 s remaining -> 0.60 cloaked)
        assert!((eval_tf2_spy_invis(0, 101.2, 100.0) - 0.60).abs() < 1e-4);
        // Fully visible when unstealthed past complete time
        assert_eq!(eval_tf2_spy_invis(0, 100.0, 100.5), 0.0);
    }

    #[test]
    fn sample_into_with_interp_splits_pov_and_remote_clocks() {
        use super::*;
        use crate::demo::DemoHeader;

        let make_player = |eid: u8, x: f32, pov: bool| PlayerSnapshot {
            entity_id: eid,
            team: if pov { 2 } else { 3 },
            class_id: 3,
            flags: 1 | if pov { 4 } else { 0 },
            health: 200,
            uber_pct: 0,
            invis_pct: 0,
            weapon_model_index: 0,
            weapon_cosmetic_id: 0,
            body: 0,
            clip1: 4,
            cond: 0,
            origin: [x, 0.0, 0.0],
            vel: [0.0; 3],
            pitch: 0.0,
            yaw: 0.0,
            _pad: [0; 3],
        };
        let make_proj = |x: f32| ProjectileSnapshot {
            entity_id: 50,
            serial: 1,
            model_index: 10,
            team: 3,
            critical: false,
            flags: 0,
            sim_lead: 0,
            origin: [x, 0.0, 0.0],
            dir: [1.0, 0.0, 0.0],
            angles: [0.0; 3],
        };
        let make_tick = |t: i32, px: f32, p_idx: u32| TimelineTick {
            tick: t,
            pov_origin: [px, 0.0, 68.0],
            pov_angles: [0.0, 0.0, 0.0],
            pov_punch: [0.0; 3],
            pov_obs_vz: 0.0,
            pov_obs_mode: 0,
            pov_obs_target: 0,
            pov_hud_idx: 0,
            vm: PovViewModelSnapshot::default(),
            proj_start: p_idx,
            proj_len: 1,
            wearable_start: 0,
            wearable_len: 0,
            beam_start: 0,
            beam_len: 0,
        };

        let mut tl = DemoTimeline {
            header: DemoHeader {
                demo_protocol: 3,
                network_protocol: 24,
                server_name: String::new(),
                client_name: String::new(),
                map_name: "test".into(),
                game_directory: "tf".into(),
                playback_time: 1.0,
                playback_ticks: 10,
                playback_frames: 10,
                signon_length: 0,
            },
            tick_interval: 0.015,
            is_stv: false,
            pov_entity_id: Some(1),
            pov_userids: Vec::new(),
            player_names: vec![String::new(); 128],
            model_precache: Vec::new(),
            dynamic_models: Vec::new(),
            materials: Vec::new(),
            sound_precache: Vec::new(),
            sounds: crate::cache::PodBuf::new(),
            ticks: (100..=110)
                .enumerate()
                .map(|(i, t)| make_tick(t, (t - 100) as f32 * 10.0, i as u32))
                .collect::<Vec<_>>()
                .into(),
            pov_hud_states: crate::cache::PodBuf::new(),
            pov_bob_keys: crate::cache::PodBuf::new(),
            player_tracks: vec![
                PlayerTrack {
                    entity_id: 1,
                    min_tick: 100,
                    max_tick: 110,
                    ticks: (100..=110).collect::<Vec<_>>().into(),
                    samples: (100..=110)
                        .map(|t| make_player(1, (t - 100) as f32 * 10.0, true))
                        .collect::<Vec<_>>()
                        .into(),
                    sim_lead: vec![0; 11].into(),
                    burn_runs: crate::cache::PodBuf::new(),
                },
                PlayerTrack {
                    entity_id: 2,
                    min_tick: 100,
                    max_tick: 110,
                    ticks: (100..=110).collect::<Vec<_>>().into(),
                    samples: (100..=110)
                        .map(|t| make_player(2, 500.0 + (t - 100) as f32 * 10.0, false))
                        .collect::<Vec<_>>()
                        .into(),
                    // Simulates online player whose m_flSimulationTime sits +4 ticks ahead of server_tick
                    sim_lead: vec![4; 11].into(),
                    burn_runs: crate::cache::PodBuf::new(),
                },
            ],
            player_track_by_eid: [u16::MAX; 128],
            projectiles_flat: (100..=110)
                .map(|t| PackedProjectile::from_snap(make_proj(1000.0 + (t - 100) as f32 * 20.0)))
                .collect::<Vec<_>>()
                .into(),
            prop_tracks: Vec::new(),
            observed_prop_seeds: crate::cache::PodBuf::new(),
            objective_ticks: Vec::new(),
            objective_states: Vec::new(),
            match_hud_ticks: Vec::new(),
            match_hud_states: Vec::new(),
            wearables_flat: crate::cache::PodBuf::new(),
            medibeams_flat: crate::cache::PodBuf::new(),
            explosions: crate::cache::PodBuf::new(),
            blood_events: crate::cache::PodBuf::new(),
            ragdolls: crate::cache::PodBuf::new(),
            damage_numbers: crate::cache::PodBuf::new(),
            airblasts: crate::cache::PodBuf::new(),
            muzzle_flashes: crate::cache::PodBuf::new(),
            tracers: crate::cache::PodBuf::new(),
            sniper_rails: crate::cache::PodBuf::new(),
            kills: Vec::new(),
            feed_events: Vec::new(),
            damage_indicators: crate::cache::PodBuf::new(),
            weapon_cosmetics: crate::cache::PodBuf::new(),
            pov_cp_touch: crate::cache::PodBuf::new(),
            anim_events: crate::cache::PodBuf::new(),
            all_highlights: Vec::new(),
            highlights: Vec::new(),
            clips: Vec::new(),
            used_models: UsedDemoModels::default(),
        };
        tl.player_track_by_eid[1] = 0;
        tl.player_track_by_eid[2] = 1;

        let mut f = SampledFrame::default();
        // cl_interp = 0.015152s -> TIME_TO_TICKS = 1, + serverTickMultiple(1) = 2 ticks base;
        // remote player eid=2 has sim_lead=+4 -> total 6 ticks behind (109 - 6 = 103).
        tl.sample_into_with_interp(109.0, 0.015152, &mut f);
        assert!((f.tick_f - 109.0).abs() < 1e-6);
        assert!((f.entity_tick_f - 107.0).abs() < 1e-6);
        assert!((f.pov_origin[0] - 90.0).abs() < 1e-3);
        let pov = f.players.iter().find(|p| p.entity_id == 1).unwrap();
        let rem = f.players.iter().find(|p| p.entity_id == 2).unwrap();
        assert!((pov.origin[0] - 90.0).abs() < 1e-3, "POV stays at tick 109");
        assert!(
            (rem.origin[0] - 530.0).abs() < 1e-3,
            "Remote lags by base(2) + sim_lead(4) = 6 ticks to tick 103, got {}",
            rem.origin[0]
        );
        assert!(
            (f.projectiles[0].origin[0] - 1140.0).abs() < 1e-3,
            "Projectile lags by base(2) ticks to tick 107, got {}",
            f.projectiles[0].origin[0]
        );

        // OBS_MODE_IN_EYE right after switching from OBS_MODE_CHASE (mode 5 -> 4 at tick 106):
        // camera must still anchor to remote target eid=2 at tick 103 (base 2 + sim_lead 4)!
        for t in 100..=110 {
            let ti = (t - 100) as usize;
            tl.ticks.make_mut()[ti].pov_obs_mode = if t >= 106 { 4 } else { 5 };
            tl.ticks.make_mut()[ti].pov_obs_target = 2;
            tl.player_tracks[1].samples.make_mut()[ti].yaw = 100.0 + (t - 100) as f32 * 5.0;
        }
        tl.sample_into_with_interp(109.0, 0.015152, &mut f);
        assert!(
            (f.pov_origin[0] - 530.0).abs() < 1e-3,
            "OBS_MODE_IN_EYE camera anchors to target at tick 103, got {}",
            f.pov_origin[0]
        );
        assert!(
            (f.pov_angles[1] - 115.0).abs() < 1e-3,
            "OBS_MODE_IN_EYE yaw uses target yaw at tick 103 (115 deg), got {}",
            f.pov_angles[1]
        );

        // `DT_Local::m_vecPunchAngle` applies 1.0x in `OBS_MODE_IN_EYE` (`c_baseplayer.cpp:1759`).
        tl.ticks.make_mut()[9].pov_punch = [-2.5, 1.25, 0.5];
        tl.sample_into_with_interp(109.0, 0.015152, &mut f);
        assert!((f.pov_angles[0] - (-2.5)).abs() < 1e-3);
        assert!((f.pov_angles[1] - 116.25).abs() < 1e-3);
        assert!((f.pov_angles[2] - 0.5).abs() < 1e-3);

        // `OBS_MODE_CHASE` uses exact `GetChaseCamViewOffset`: 72 HU standing / 45 HU ducking.
        // (`PlayerSnapshot::flags`: bit0=alive, bit1=airborne, bit2=pov, bit3=ducking.)
        tl.ticks.make_mut()[9].pov_obs_mode = 5;
        tl.player_tracks[1].samples.make_mut()[3].flags = 1; // alive, standing
        tl.sample_into_with_interp(109.0, 0.015152, &mut f);
        assert!((f.pov_origin[2] - 72.0).abs() < 1e-3, "standing chase eye_z=72, got {}", f.pov_origin[2]);
        tl.player_tracks[1].samples.make_mut()[3].flags = 1 | 8; // alive + ducking
        tl.sample_into_with_interp(109.0, 0.015152, &mut f);
        assert!((f.pov_origin[2] - 45.0).abs() < 1e-3, "ducking chase eye_z=45, got {}", f.pov_origin[2]);

        // Projectile per-entity `sim_lead`: +3 ticks on top of base(2) -> 109 - 5 = 104 (`1080.0`).
        for pr in tl.projectiles_flat.make_mut() {
            pr.sim_lead = 3;
        }
        tl.sample_into_with_interp(109.0, 0.015152, &mut f);
        assert!(
            (f.projectiles[0].origin[0] - 1080.0).abs() < 1e-3,
            "Projectile with sim_lead=3 lags by base(2)+3=5 ticks to tick 104 (1080.0), got {}",
            f.projectiles[0].origin[0]
        );

        // Mid-air crouch-jump bone Z smoothing (`C_TFPlayer::BuildTransformations`, `m_bDuckJumpInterp`):
        // ticks 100..=104 alive+airborne standing (flags=1|2), ticks 105..=110 alive+airborne ducking (flags=1|2|8).
        for (i, s) in tl.player_tracks[1].samples.make_mut().iter_mut().enumerate() {
            s.flags = if i < 5 { 1 | 2 } else { 1 | 2 | 8 };
        }
        // At exact duck edge (t=105.0, dt=0.0s): counter-shift is -20.0 HU.
        assert!((tl.duck_jump_z_offset(2, 105.0, true, true) - (-20.0)).abs() < 0.01);
        // Halfway through 0.15s (t=110.0, dt=5*0.015=0.075s): counter-shift is -10.0 HU.
        assert!((tl.duck_jump_z_offset(2, 110.0, true, true) - (-10.0)).abs() < 0.05);
        // Grounded player always returns 0.0 HU.
        assert_eq!(tl.duck_jump_z_offset(2, 105.0, false, true), 0.0);
        // Mid-air unduck (ducking -> standing at t=105): counter-shift is +20.0 HU -> +10.0 HU.
        for (i, s) in tl.player_tracks[1].samples.make_mut().iter_mut().enumerate() {
            s.flags = if i < 5 { 1 | 2 | 8 } else { 1 | 2 };
        }
        assert!((tl.duck_jump_z_offset(2, 105.0, true, false) - 20.0).abs() < 0.01);
        assert!((tl.duck_jump_z_offset(2, 110.0, true, false) - 10.0).abs() < 0.05);
    }

    #[test]
    fn finalize_pov_predicted_zoom_anchors_to_usercmd_in_attack2() {
        use super::*;

        let mut pov_hud_states = vec![
            PovHudSnapshot {
                active_fov_43: 0.0,
                ..Default::default()
            },
            PovHudSnapshot {
                active_fov_43: 20.0,
                ..Default::default()
            },
        ];
        let mut ticks: Vec<TimelineTick> = (95..=115)
            .map(|t| TimelineTick {
                tick: t,
                pov_origin: [0.0; 3],
                pov_angles: [0.0; 3],
                pov_punch: [0.0; 3],
                pov_obs_vz: 0.0,
                pov_obs_mode: 0,
                pov_obs_target: 0,
                pov_hud_idx: if t >= 104 { 1 } else { 0 },
                vm: PovViewModelSnapshot::default(),
                proj_start: 0,
                proj_len: 0,
                wearable_start: 0,
                wearable_len: 0,
                beam_start: 0,
                beam_len: 0,
            })
            .collect();
        let mut tracks = vec![PlayerTrack {
            entity_id: 5,
            min_tick: 95,
            max_tick: 115,
            ticks: (95..=115).collect::<Vec<_>>().into(),
            samples: (95..=115)
                .map(|t| PlayerSnapshot {
                    entity_id: 5,
                    team: 2,
                    class_id: 2, // Sniper
                    flags: 1 | 4,
                    health: 125,
                    uber_pct: 0,
                    invis_pct: 0,
                    weapon_model_index: 0,
                    weapon_cosmetic_id: 0,
                    body: 0,
                    clip1: 25,
                    cond: if t >= 104 { 1 << 1 } else { 0 },
                    origin: [0.0; 3],
                    vel: [0.0; 3],
                    pitch: 0.0,
                    yaw: 0.0,
                    _pad: [0; 3],
                })
                .collect::<Vec<_>>()
                .into(),
            sim_lead: crate::cache::PodBuf::new(),
            burn_runs: crate::cache::PodBuf::new(),
        }];

        // False RMB press at tick 96 (no server zoom), real RMB press at tick 99 (server confirms at 104)
        finalize_pov_predicted_zoom(
            &mut ticks,
            &mut pov_hud_states,
            &mut tracks,
            Some(5),
            &[96, 99],
            0.015,
        );

        let fov_at = |t: usize| pov_hud_states[ticks[t - 95].pov_hud_idx as usize].active_fov_43;
        assert!(!tracks[0].samples[96 - 95].is_zoomed(), "unconfirmed RMB must not zoom");
        assert!(tracks[0].samples[99 - 95].is_zoomed(), "confirmed zoom starts at t_cmd=99");
        assert!(tracks[0].samples[103 - 95].is_zoomed());
        assert!((fov_at(99) - 90.0).abs() < 0.01);
        assert!(
            fov_at(102) > 55.0 && fov_at(102) < 65.0,
            "mid-spline at t=102 (0.045s) expected ~60.25, got {}",
            fov_at(102)
        );
        assert!((fov_at(106) - 20.0).abs() < 0.01);
    }

    #[test]
    fn decode_svc_sounds_real_tf2_demos() {
        use super::*;
        let tf_dir = Path::new("/home/naxeron/.local/share/Steam/steamapps/common/Team Fortress 2/tf");
        let demos = [
            tf_dir.join("suijin.dem"),
            tf_dir.join("swift.dem"),
            tf_dir.join("demos/naxeron2026-12-13_20-15-12.dem"),
        ];
        for path in &demos {
            if !path.is_file() {
                continue;
            }
            let tl = DemoTimeline::load(path, false).expect("timeline parse failed");
            let mut pov_weapon_snd = 0usize;
            let mut remote_weapon_snd = 0usize;
            let mut stop_snd = 0usize;
            let mut ambient_snd = 0usize;
            let mut resolved = 0usize;
            let mut mp3_hits = 0usize;
            let mut wav_hits = 0usize;
            for s in &tl.sounds {
                if (s.flags & SND_STOP) != 0 {
                    stop_snd += 1;
                }
                if (s.meta & DEMO_SOUND_AMBIENT) != 0 {
                    ambient_snd += 1;
                }
                if let Some(name) = tl.sound_precache.get(s.sound_index as usize) {
                    if !name.is_empty() {
                        resolved += 1;
                        if name.to_ascii_lowercase().ends_with(".mp3") {
                            mp3_hits += 1;
                        } else if name.to_ascii_lowercase().ends_with(".wav") {
                            wav_hits += 1;
                        }
                    }
                }
                if s.channel == CHAN_WEAPON {
                    if tl.pov_entity_id == Some(s.entity_index) {
                        pov_weapon_snd += 1;
                    } else {
                        remote_weapon_snd += 1;
                    }
                }
            }
            let pov_mf = tl
                .muzzle_flashes
                .iter()
                .filter(|m| tl.pov_entity_id == Some(m.entity_id as u16))
                .count();
            eprintln!(
                "[SOUND TEST] {}: is_stv={} pov={:?} precache={} sounds={} (resolved={} wav={} mp3={} stop={} amb={} pov_wpn={} remote_wpn={} pov_mf={} explosions={} dmg_ev={})",
                path.file_name().unwrap().to_string_lossy(),
                tl.is_stv,
                tl.pov_entity_id,
                tl.sound_precache.len(),
                tl.sounds.len(),
                resolved,
                wav_hits,
                mp3_hits,
                stop_snd,
                ambient_snd,
                pov_weapon_snd,
                remote_weapon_snd,
                pov_mf,
                tl.explosions.len(),
                tl.damage_numbers.len(),
            );
            let mut sample_names: Vec<&str> = tl
                .sounds
                .iter()
                .filter_map(|s| tl.sound_precache.get(s.sound_index as usize).map(|x| x.as_str()))
                .filter(|s| !s.is_empty())
                .take(12)
                .collect();
            sample_names.dedup();
            eprintln!("  sample sounds: {:?}", sample_names);
            assert!(
                tl.sound_precache.len() > 20,
                "expected populated soundprecache in {}",
                path.display()
            );
            assert!(
                tl.sounds.len() > 50,
                "expected decoded svc_Sounds in {}",
                path.display()
            );
            assert!(
                resolved * 100 >= tl.sounds.len() * 80,
                "expected >=80% sound_index resolution in {} ({resolved}/{})",
                path.display(),
                tl.sounds.len()
            );
        }
    }

    #[test]
    fn timeline_cache_zero_copy_pod_roundtrip_and_shared_pov_filter() {
        use super::*;
        use crate::analyzer::{Highlight, HighlightKind};
        use crate::cache::PodBuf;

        let t0 = TimelineTick {
            tick: 100,
            pov_origin: [1.0, 2.0, 3.0],
            pov_angles: [4.0, 5.0, 6.0],
            pov_punch: [-1.0, 0.5, 0.0],
            pov_obs_vz: 68.0,
            proj_start: 0,
            wearable_start: 0,
            beam_start: 0,
            pov_hud_idx: 0,
            vm: PovViewModelSnapshot {
                seq_start_tick: 95,
                seq_change_tick: 90,
                playback_rate: 1.25,
                arms_model_index: 12,
                weapon_model_index: 34,
                weapon_cosmetic_id: 1,
                sequence: 3,
                skin: 1,
                visible: 1,
                _pad: [0; 2],
            },
            proj_len: 0,
            wearable_len: 0,
            beam_len: 0,
            pov_obs_mode: 0,
            pov_obs_target: 0,
        };
        let mut t1 = t0;
        t1.tick = 101;
        t1.vm.visible = 0;

        let all_highlights = vec![
            Highlight {
                kind: HighlightKind::Airshot,
                score: 120,
                start_tick: 100,
                peak_tick: 100,
                end_tick: 100,
                attacker: "PovPlayer".into(),
                attacker_userid: 42,
                victim: "EnemyA".into(),
                weapon: "tf_projectile_rocket".into(),
                detail: "Airshot on EnemyA".into(),
                attacker_pos: Some([10.0, 20.0, 30.0]),
                victim_pos: Some([100.0, 200.0, 300.0]),
                distance_hu: Some(320.0),
                airtime_ticks: Some(28),
                air_height_hu: Some(140.0),
                flick_deg: None,
                uber_pct: None,
            },
            Highlight {
                kind: HighlightKind::UberDrop,
                score: 100,
                start_tick: 500,
                peak_tick: 500,
                end_tick: 500,
                attacker: "OtherPlayer".into(),
                attacker_userid: 99,
                victim: "MedicB".into(),
                weapon: "sniperrifle".into(),
                detail: "Dropped MedicB".into(),
                attacker_pos: None,
                victim_pos: None,
                distance_hu: None,
                airtime_ticks: None,
                air_height_hu: None,
                flick_deg: Some(18.5),
                uber_pct: Some(100.0),
            },
        ];

        let tl = DemoTimeline {
            header: DemoHeader {
                demo_protocol: 3,
                network_protocol: 24,
                server_name: "srv".into(),
                client_name: "PovPlayer".into(),
                map_name: "pl_barnblitz".into(),
                game_directory: "tf".into(),
                playback_time: 2.0,
                playback_ticks: 200,
                playback_frames: 200,
                signon_length: 0,
            },
            tick_interval: 0.015,
            is_stv: false,
            pov_entity_id: Some(1),
            pov_userids: vec![42],
            player_names: vec![String::new(), "PovPlayer".into()],
            model_precache: vec![String::new(), "models/weapons/c_models/c_rocketlauncher/c_rocketlauncher.mdl".into()],
            dynamic_models: Vec::new(),
            materials: Vec::new(),
            sound_precache: vec!["weapons/rocket_shoot.wav".into()],
            sounds: vec![DemoSoundEvent {
                tick: 100,
                delay_secs: 0.0,
                entity_index: 1,
                sound_index: 0,
                flags: 0,
                soundlevel: 75,
                channel: CHAN_WEAPON,
                pitch: 100,
                volume: 255,
                meta: 0,
                origin: [1.0, 2.0, 3.0],
            }]
            .into(),
            ticks: vec![t0, t1].into(),
            pov_hud_states: vec![PackedPovHud::from_snap(PovHudSnapshot::default())].into(),
            pov_bob_keys: vec![PovBobKey { bob_time: 0.5, last_speed: 240.0 }].into(),
            player_tracks: vec![PlayerTrack {
                entity_id: 1,
                min_tick: 100,
                max_tick: 101,
                ticks: vec![100, 101].into(),
                samples: vec![
                    PlayerSnapshot {
                        origin: [1.0, 2.0, 3.0],
                        vel: [0.0; 3],
                        pitch: 0.0,
                        yaw: 90.0,
                        cond: 1 << 22,
                        flags: 1 | 4,
                        health: 200,
                        weapon_model_index: 1,
                        weapon_cosmetic_id: 1,
                        body: 0,
                        clip1: 4,
                        entity_id: 1,
                        team: 2,
                        class_id: 3,
                        uber_pct: 0,
                        invis_pct: 0,
                        _pad: [0; 3],
                    },
                    PlayerSnapshot {
                        origin: [2.0, 2.0, 3.0],
                        vel: [0.0; 3],
                        pitch: 0.0,
                        yaw: 90.0,
                        cond: 1 << 22,
                        flags: 1 | 4,
                        health: 190,
                        weapon_model_index: 1,
                        weapon_cosmetic_id: 1,
                        body: 0,
                        clip1: 3,
                        entity_id: 1,
                        team: 2,
                        class_id: 3,
                        uber_pct: 0,
                        invis_pct: 0,
                        _pad: [0; 3],
                    },
                ]
                .into(),
                sim_lead: vec![0, 0].into(),
                burn_runs: vec![[100, 101]].into(),
            }],
            player_track_by_eid: [u16::MAX; 128],
            projectiles_flat: PodBuf::new(),
            prop_tracks: Vec::new(),
            observed_prop_seeds: vec![ObservedPropSeed {
                origin: [10.0, 20.0, 30.0],
                first_tick: 100,
                model_index: 7,
                _pad: [0; 2],
            }]
            .into(),
            objective_ticks: Vec::new(),
            objective_states: Vec::new(),
            match_hud_ticks: Vec::new(),
            match_hud_states: Vec::new(),
            wearables_flat: PodBuf::new(),
            medibeams_flat: PodBuf::new(),
            explosions: vec![ExplosionEvent {
                tick: 100,
                pos: [10.0, 20.0, 30.0],
                normal: [0.0, 0.0, 1.0],
                radius_scale: 1.0,
                weapon_id: 22,
                item_def_index: 18,
                team: 2,
                is_crit_u8: 1,
                kind_u8: ExplosionKind::Wall as u8,
                sound_type: 11,
            }]
            .into(),
            blood_events: vec![BloodEvent {
                tick: 100,
                pos: [5.0, 6.0, 7.0],
                normal: [1.0, 0.0, 0.0],
                entity_id: 2,
                _pad: [0; 2],
            }]
            .into(),
            ragdolls: vec![RagdollEvent {
                tick: 100,
                origin: [1.0, 2.0, 3.0],
                force: [100.0, 0.0, 50.0],
                vel: [10.0, 20.0, 30.0],
                yaw: 45.0,
                head_scale: 1.0,
                hand_scale: 1.0,
                force_bone: 2,
                player_id: 2,
                class_id: 1,
                team: 3,
                damage_custom: 0,
                flags: 1,
                _pad: 0,
            }]
            .into(),
            damage_numbers: vec![DamageNumberEvent {
                tick: 100,
                victim_origin: [1.0, 2.0, 3.0],
                victim_center: [1.0, 2.0, 44.0],
                victim_scale: 1.0,
                victim_entity: 2,
                damage: 112,
                attacker_entity: 1,
                flags: DamageNumberEvent::flags_from_bools(true, true, false, true),
                kind_u8: CombatTextKind::Damage as u8,
                _pad: 0,
            }]
            .into(),
            airblasts: vec![AirblastEvent {
                tick: 101,
                origin: [1.0, 2.0, 3.0],
                angles: [0.0, 90.0, 0.0],
                entity_id: 3,
                _pad: [0; 3],
            }]
            .into(),
            muzzle_flashes: vec![MuzzleFlashEvent {
                tick: 100,
                entity_id: 1,
                style_u8: MuzzleFlashStyle::Scattergun as u8,
                _pad: [0; 2],
            }]
            .into(),
            tracers: vec![BulletShotEvent {
                tick: 100,
                origin: [1.0, 2.0, 68.0],
                pitch: -5.0,
                yaw: 120.0,
                spread: 0.0675,
                shot_seq: 7,
                entity_id: 1,
                team: 2,
                style_u8: BulletTracerStyle::Scattergun as u8,
                seed: 33,
                flags: BULLET_FLAG_CRIT | BULLET_FLAG_FROM_TE,
                _pad: [0; 3],
            }]
            .into(),
            sniper_rails: vec![SniperRailEvent {
                tick: 101,
                start_pos: [0.0, 0.0, 68.0],
                end_pos: [1000.0, 0.0, 68.0],
                team: 3,
                is_classic_u8: 1,
                _pad: [0; 2],
            }]
            .into(),
            kills: vec![
                KillMarker {
                    tick: 100,
                    attacker: "PovPlayer".into(),
                    assister: String::new(),
                    victim: "EnemyA".into(),
                    weapon: "tf_projectile_rocket".into(),
                    attacker_entity: 1,
                    assister_entity: 0,
                    victim_entity: 2,
                    attacker_team: 2,
                    assister_team: 0,
                    victim_team: 3,
                    custom_kill: 0,
                    damage_bits: 64,
                    death_flags: 0,
                    crit_type: 2,
                    kill_streak_wep: 1,
                    kill_streak_total: 1,
                    kill_streak_victim: 0,
                    penetrate_count: 0,
                    silent_kill: false,
                },
                KillMarker {
                    tick: 101,
                    attacker: "PovPlayer".into(),
                    assister: String::new(),
                    victim: "EnemyA".into(),
                    weapon: "tf_projectile_rocket".into(),
                    attacker_entity: 1,
                    assister_entity: 0,
                    victim_entity: 2,
                    attacker_team: 2,
                    assister_team: 0,
                    victim_team: 3,
                    custom_kill: 0,
                    damage_bits: 64,
                    death_flags: 0,
                    crit_type: 0,
                    kill_streak_wep: 2,
                    kill_streak_total: 2,
                    kill_streak_victim: 0,
                    penetrate_count: 0,
                    silent_kill: false,
                },
            ],
            feed_events: vec![HudFeedEvent {
                tick: 100,
                kind: HudFeedKind::Kill,
                killer_name: "PovPlayer".into(),
                assister_name: String::new(),
                victim_name: "EnemyA".into(),
                weapon_or_info: "tf_projectile_rocket".into(),
                killer_entity: 1,
                assister_entity: 0,
                victim_entity: 2,
                killer_team: 2,
                assister_team: 0,
                victim_team: 3,
                local_involved: true,
                custom_kill: 0,
                damage_bits: 64,
                death_flags: 0,
                crit_type: 2,
                streak_count: 1,
                penetrate_count: 0,
                silent_kill: false,
                extra_int: 0,
            }],
            damage_indicators: vec![DamageIndicatorEvent {
                tick: 101,
                dir: [0.0, 1.0, 0.0],
                damage: 45,
                _pad: [0; 2],
            }]
            .into(),
            weapon_cosmetics: vec![
                WeaponCosmeticSpec::default(),
                WeaponCosmeticSpec {
                    paintkit_seed: 0xDEAD_BEEF_1234_5678,
                    item_def_index: 205,
                    paintkit_id: 214,
                    paintkit_wear: 1,
                    item_style: 0,
                    flags: 3,
                    _pad: 0,
                },
            ]
            .into(),
            pov_cp_touch: vec![PovCpTouch { tick: 100, cp: 2, _pad: [0; 3] }].into(),
            anim_events: vec![PlayerAnimEvent {
                tick: 100,
                data: 1088,
                entity_id: 1,
                kind_u8: PlayerAnimEventKind::AttackSecondary as u8,
            }]
            .into(),
            highlights: all_highlights.clone(),
            all_highlights,
            clips: Vec::new(),
            used_models: UsedDemoModels::default(),
        };

        let tmp = std::env::temp_dir().join(format!(
            "demforge_tl_pod_test_{}.dftl",
            std::process::id()
        ));
        let fp = 0x1122_3344_5566_7788u64;
        tl.save_cached(&tmp, fp);

        // 1. Load ALL highlights from shared cache & prove EVERY PodBuf is zero-copy Mmap!
        let all = DemoTimeline::load_cached(&tmp, fp, false).expect("load_cached all");
        assert!(matches!(all.ticks, PodBuf::Mmap { .. }));
        assert!(matches!(all.sounds, PodBuf::Mmap { .. }));
        assert!(matches!(all.explosions, PodBuf::Mmap { .. }));
        assert!(matches!(all.blood_events, PodBuf::Mmap { .. }));
        assert!(matches!(all.ragdolls, PodBuf::Mmap { .. }));
        assert!(matches!(all.damage_numbers, PodBuf::Mmap { .. }));
        assert!(matches!(all.airblasts, PodBuf::Mmap { .. }));
        assert!(matches!(all.muzzle_flashes, PodBuf::Mmap { .. }));
        assert!(matches!(all.tracers, PodBuf::Mmap { .. }));
        assert!(matches!(all.sniper_rails, PodBuf::Mmap { .. }));
        assert!(matches!(all.damage_indicators, PodBuf::Mmap { .. }));
        assert!(matches!(all.weapon_cosmetics, PodBuf::Mmap { .. }));
        assert!(matches!(all.pov_cp_touch, PodBuf::Mmap { .. }));
        assert!(matches!(all.anim_events, PodBuf::Mmap { .. }));
        assert!(matches!(all.observed_prop_seeds, PodBuf::Mmap { .. }));
        assert!(matches!(all.player_tracks[0].burn_runs, PodBuf::Mmap { .. }));

        assert_eq!(all.ticks.len(), 2);
        assert!(all.ticks[0].vm.is_visible());
        assert!(!all.ticks[1].vm.is_visible());
        assert!(all.explosions[0].is_crit());
        assert_eq!(all.explosions[0].kind(), ExplosionKind::Wall);
        assert!(all.damage_numbers[0].is_large());
        assert!(all.damage_numbers[0].is_crit());
        assert!(!all.damage_numbers[0].is_minicrit());
        assert!(all.damage_numbers[0].victim_stealthed());
        assert_eq!(all.damage_numbers[0].kind(), CombatTextKind::Damage);
        assert_eq!(all.muzzle_flashes[0].style(), MuzzleFlashStyle::Scattergun);
        assert_eq!(all.tracers[0].style(), BulletTracerStyle::Scattergun);
        assert!(all.tracers[0].is_crit());
        assert!(all.tracers[0].from_te());
        assert!(all.sniper_rails[0].is_classic());
        assert_eq!(all.anim_events[0].kind(), PlayerAnimEventKind::AttackSecondary);
        assert_eq!(all.pov_cp_touch[0].cp, 2);
        assert_eq!(all.observed_prop_seeds[0].model_index, 7);
        assert_eq!(all.player_tracks[0].burn_runs[0], [100, 101]);
        assert_eq!(all.weapon_cosmetics[1].paintkit_seed, 0xDEAD_BEEF_1234_5678);
        assert_eq!(all.kills.len(), 2);
        assert_eq!(all.kills[1].attacker, "PovPlayer");
        assert_eq!(all.feed_events[0].weapon_or_info, "tf_projectile_rocket");
        assert_eq!(all.highlights.len(), 2);
        assert_eq!(all.clips.len(), 2);

        // 2. Load POV-only from the EXACT SAME cache file!
        let pov = DemoTimeline::load_cached(&tmp, fp, true).expect("load_cached pov");
        assert_eq!(pov.all_highlights.len(), 2);
        assert_eq!(pov.highlights.len(), 1);
        assert_eq!(pov.highlights[0].attacker_userid, 42);
        assert_eq!(pov.clips.len(), 1);
        assert_eq!(pov.clips[0].attacker_userid, 42);

        let _ = std::fs::remove_file(&tmp);
    }
}
