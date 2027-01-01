//! Selective `svc_PacketEntities` delta decoder and lightweight entity state tracker.
//!
//! Decodes every entity update bit-exact against the compiled SendTables, while
//! skipping the ~98% of properties we don't track with zero heap allocations.

use crate::bitreader::BitReader;
use crate::datatable::{
    BulletTracerStyle, ClassKind, CompiledClass, DataTables, DecodedValue, FloatDecoder,
    HotDecoder, MuzzleFlashStyle, TrackSlot,
};
use crate::demo::DemoError;
use crate::stringtable::{encode_model_index, StringTableStore};

pub const MAX_EDICTS: usize = 2048;
/// Power-of-two ring size matching Valve's `CClientFrameManager` (`MAX_CLIENT_FRAMES = 64`, with 2x loss headroom).
const FRAME_TRANSMIT_RING_LEN: usize = 128;
pub const FL_ONGROUND: i32 = 1 << 0;
pub const FL_DUCKING: i32 = 1 << 1;
pub const FL_INWATER: i32 = 1 << 10;

/// Compact 2-level bitset over `0..2048` edicts (260 bytes, L1-resident).
/// `iter_ones()` yields active entity IDs in exact ascending order in O(popcount) time!
#[derive(Debug, Clone, Copy)]
pub struct BitSet2048 {
    summary: u32,
    words: [u64; MAX_EDICTS / 64],
}

impl Default for BitSet2048 {
    fn default() -> Self {
        Self {
            summary: 0,
            words: [0u64; MAX_EDICTS / 64],
        }
    }
}

impl BitSet2048 {
    #[inline(always)]
    pub fn insert(&mut self, idx: usize) {
        let wi = idx >> 6;
        self.words[wi] |= 1u64 << (idx & 63);
        self.summary |= 1u32 << wi;
    }

    #[inline(always)]
    pub fn remove(&mut self, idx: usize) {
        let wi = idx >> 6;
        let w = &mut self.words[wi];
        *w &= !(1u64 << (idx & 63));
        if *w == 0 {
            self.summary &= !(1u32 << wi);
        }
    }

    #[inline(always)]
    pub fn contains(&self, idx: usize) -> bool {
        let wi = idx >> 6;
        (self.words[wi] & (1u64 << (idx & 63))) != 0
    }

    #[inline(always)]
    pub fn clear(&mut self) {
        let mut s = self.summary;
        while s != 0 {
            let wi = s.trailing_zeros() as usize;
            s &= s - 1;
            self.words[wi] = 0;
        }
        self.summary = 0;
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.summary == 0
    }

    #[inline(always)]
    pub fn iter_ones(&self) -> BitSet2048Iter<'_> {
        BitSet2048Iter {
            summary: self.summary,
            cur_word: 0,
            cur_base: 0,
            words: &self.words,
        }
    }

    #[inline(always)]
    pub fn for_each_union<F: FnMut(usize)>(&self, other: &BitSet2048, mut f: F) {
        let mut s = self.summary | other.summary;
        while s != 0 {
            let wi = s.trailing_zeros() as usize;
            s &= s - 1;
            let mut bits = self.words[wi] | other.words[wi];
            let base = wi << 6;
            while bits != 0 {
                let tz = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                f(base + tz);
            }
        }
    }
}

pub struct BitSet2048Iter<'a> {
    summary: u32,
    cur_word: u64,
    cur_base: usize,
    words: &'a [u64; MAX_EDICTS / 64],
}

impl Iterator for BitSet2048Iter<'_> {
    type Item = usize;

    #[inline(always)]
    fn next(&mut self) -> Option<usize> {
        if self.cur_word == 0 {
            if self.summary == 0 {
                return None;
            }
            let wi = self.summary.trailing_zeros() as usize;
            self.summary &= self.summary - 1;
            self.cur_word = self.words[wi];
            self.cur_base = wi << 6;
        }
        let bit = self.cur_word.trailing_zeros() as usize;
        self.cur_word &= self.cur_word - 1;
        Some(self.cur_base | bit)
    }
}

/// Iterator over set bits of a `u128` mask (ascending player entity IDs `0..128`).
#[inline(always)]
pub fn iter_u128_ones(mut mask: u128) -> impl Iterator<Item = usize> {
    std::iter::from_fn(move || {
        if mask == 0 {
            return None;
        }
        let bit = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        Some(bit)
    })
}

/// Live spatial/combat state tracked for each player entity (`1..=127`).
#[derive(Debug, Clone, Copy)]
pub struct PlayerEntityState {
    pub in_pvs: bool,
    pub has_flags: bool,
    pub origin: [f32; 3],
    pub velocity: [f32; 3],
    pub eye_pitch: f32,
    pub eye_yaw: f32,
    /// `DT_BasePlayer::m_vecViewOffset[2]`.
    pub view_offset_z: f32,
    /// `DT_Local::m_vecPunchAngle` (recoil / damage view punch added to POV & In-Eye camera angles).
    pub punch_angle: [f32; 3],
    pub flags: i32,
    pub health: i32,
    pub life_state: i32,
    pub team: i32,
    pub class_id: i32,
    pub active_weapon_ehandle: u32,
    pub body: u16,
    pub player_cond: u32,
    pub player_cond_ex: u32,
    pub player_cond_ex2: u32,
    pub player_cond_ex3: u32,
    pub glow_enabled: bool,
    pub condition_bits: u32,
    /// Spy disguise telemetry (`DT_TFPlayerShared`).
    pub disguise_team: u8,
    pub disguise_class: u8,
    pub disguise_target: u8,
    pub disguise_health: i16,
    /// `DT_TFPlayerShared::m_bJumping` — true while player is in an active jump arc.
    pub jumping: bool,
    /// `DT_TFPlayerShared::m_iAirDash` — Scout double-jump counter (>0 while air-dashing).
    pub air_dash: u8,
    /// `DT_TFPlayerShared::m_bCarryingObject` — true while Engineer is hauling a picked-up building.
    pub carrying_object: bool,
    /// Continuous count of ticks this player has been airborne (`!(flags & FL_ONGROUND)`).
    pub airborne_ticks: u32,
    /// Z height when the player last left the ground (or entered PVS).
    pub launch_z: f32,
    /// Peak Z height reached during the current continuous airborne arc.
    pub peak_z: f32,
    /// Last tick we saw an update for this player.
    pub last_update_tick: i32,
    /// Unwrapped server simulation tick (`m_flSimulationTime` via `RecvProxy_SimulationTime`).
    pub sim_tick: i32,
    /// Whether `sim_tick` has been decoded from a live entity delta (not class `instancebaseline`).
    pub has_sim_tick: bool,
    /// `m_flModelScale` (default 1.0; >1.0 for MvM giant robots / bosses, scales combat text height!).
    pub model_scale: f32,
    /// `DT_BasePlayer::m_iObserverMode` (0=None, 1=DeathCam, 2=FreezeCam, 3=Fixed, 4=InEye, 5=Chase, 6=Roaming).
    pub observer_mode: u8,
    /// Entity index extracted from `DT_BasePlayer::m_hObserverTarget` (`0` = none).
    pub observer_target: u16,
    /// `DT_LocalPlayerExclusive::m_iAmmo[0..6]` (1=primary reserve, 2=secondary reserve, 3=metal).
    pub ammo: [i16; 6],
    /// `DT_TFPlayerShared::m_flCloakMeter` (0..100).
    pub cloak_meter: f32,
    /// `DT_TFPlayerShared::m_flInvisChangeCompleteTime` (server curtime when cloak/uncloak completes).
    pub invis_change_complete_time: f32,
    /// `DT_TFPlayerShared::m_flChargeMeter` (Demoman shield 0..100).
    pub charge_meter: f32,
    /// `DT_TFPlayerShared::m_flEnergyDrinkMeter` / `m_flHypeMeter` (0..100).
    pub energy_drink_meter: f32,
    /// `DT_TFPlayerShared::m_flRageMeter` (Banner / Phlog / Focus 0..100).
    pub rage_meter: f32,
    /// `DT_BasePlayer::m_iFOV` / `m_iFOVStart` / `m_flFOVTime` / `m_flFOVRate`.
    pub fov: u8,
    pub fov_start: u8,
    pub fov_time: f32,
    pub fov_rate: f32,
    /// `DT_TFPlayerShared::m_nStreaks[0]` (`kTFStreak_Kills`).
    pub killstreak: u16,
}

impl Default for PlayerEntityState {
    fn default() -> Self {
        Self {
            in_pvs: false,
            has_flags: false,
            origin: [0.0; 3],
            velocity: [0.0; 3],
            eye_pitch: 0.0,
            eye_yaw: 0.0,
            view_offset_z: 68.0,
            punch_angle: [0.0; 3],
            // Assume grounded until `m_fFlags` is actually received
            flags: FL_ONGROUND,
            health: 0,
            life_state: 0,
            team: 0,
            class_id: 0,
            active_weapon_ehandle: 0,
            body: 0,
            player_cond: 0,
            player_cond_ex: 0,
            player_cond_ex2: 0,
            player_cond_ex3: 0,
            glow_enabled: false,
            condition_bits: 0,
            disguise_team: 0,
            disguise_class: 0,
            disguise_target: 0,
            disguise_health: 0,
            jumping: false,
            air_dash: 0,
            carrying_object: false,
            airborne_ticks: 0,
            launch_z: 0.0,
            peak_z: 0.0,
            last_update_tick: 0,
            sim_tick: 0,
            has_sim_tick: false,
            model_scale: 1.0,
            observer_mode: 0,
            observer_target: 0,
            ammo: [-1; 6],
            cloak_meter: 100.0,
            invis_change_complete_time: 0.0,
            charge_meter: 100.0,
            energy_drink_meter: 0.0,
            rage_meter: 0.0,
            fov: 0,
            fov_start: 0,
            fov_time: 0.0,
            fov_rate: 0.0,
            killstreak: 0,
        }
    }
}

impl PlayerEntityState {
    #[inline]
    pub fn effective_cond(&self) -> u32 {
        let mut c = self.player_cond | self.condition_bits;
        // Fold extended invulnerability conditions (`TF_COND_INVULNERABLE_USER_BUFF` = 52 -> bit 20,
        // `TF_COND_INVULNERABLE_CARD_EFFECT` = 57 -> bit 25) into `TF_COND_INVULNERABLE` (bit 5),
        // matching Valve `CTFPlayerShared::IsInvulnerable()` (`tf_player_shared.cpp:8099-8106`).
        if (self.player_cond_ex & ((1 << (52 - 32)) | (1 << (57 - 32)))) != 0 {
            c |= 1 << 5;
        }
        // Fold all-weapon extended crit-boost conditions (`tf_player_shared.cpp:8058-8068`)
        // into `TF_COND_CRITBOOSTED` (bit 11): PUMPKIN(33), USER_BUFF(34), FIRST_BLOOD(37),
        // BONUS_TIME(38), CTF_CAPTURE(39), ON_KILL(40), CARD_EFFECT(56).
        const ALL_WEAPON_CRIT_EX: u32 = (1 << (33 - 32))
            | (1 << (34 - 32))
            | (1 << (37 - 32))
            | (1 << (38 - 32))
            | (1 << (39 - 32))
            | (1 << (40 - 32))
            | (1 << (56 - 32));
        if (self.player_cond_ex & ALL_WEAPON_CRIT_EX) != 0 {
            c |= 1 << 11;
        }
        c
    }

    /// `TF_COND_CRITBOOSTED_RAGE_BUFF` (`44` -> `m_nPlayerCondEx` bit 12): Phlogistinator Mmmph crits!
    #[inline]
    pub fn has_rage_crit_buff(&self) -> bool {
        (self.player_cond_ex & (1 << (44 - 32))) != 0
    }

    #[inline]
    pub fn is_airborne(&self) -> bool {
        self.has_flags && (self.flags & FL_ONGROUND) == 0 && (self.flags & FL_INWATER) == 0
    }

    #[inline]
    pub fn is_ducking(&self) -> bool {
        (self.flags & FL_DUCKING) != 0
    }

    /// Vertical rise above launch Z (peak of current airborne arc).
    #[inline]
    pub fn arc_rise(&self) -> f32 {
        (self.peak_z - self.launch_z).max(0.0)
    }

    /// Net vertical displacement from launch Z (negative if falling off high ground).
    #[inline]
    pub fn delta_z(&self) -> f32 {
        self.origin[2] - self.launch_z
    }
}

/// Tracked medigun state (links back to owner player entity via EHandle).
#[derive(Debug, Clone, Copy, Default)]
pub struct MedigunState {
    pub owner_entity: u16,
    pub healing_target: u16,
    pub charge_level: f32,
    pub charge_release: bool,
    pub healing: bool,
    pub holstered: bool,
    pub item_def_index: u16,
}

/// Tracked live weapon world-model index, clip, weapon state, muzzle flash, & cosmetic attributes.
#[derive(Debug, Clone, Copy)]
pub struct WeaponState {
    pub active: bool,
    pub world_model_index: u16,
    pub model_index: u16,
    pub owner_entity: u16,
    pub item_def_index: u16,
    pub item_id_low: u32,
    pub item_id_high: u32,
    pub clip1: i16,
    /// `DT_LocalWeaponData::m_iPrimaryAmmoType` (1=primary, 2=secondary, 3=metal, -1=none).
    pub primary_ammo_type: i8,
    /// Precomputed `WEAPON_HUD_*` class flags.
    pub weapon_hud_flags: u8,
    /// `CTFPipebombLauncher::m_iPipebombCount` (active stickies).
    pub pipebomb_count: u8,
    /// `CTFPipebombLauncher` / `CTFCompoundBow::m_flChargeBeginTime`.
    pub charge_begin_time: f32,
    /// `CTFSniperRifle::m_flChargedDamage` (0..150).
    pub sniper_charged_dmg: f32,
    /// `CTFWeaponFlameThrower::m_iWeaponState` / `CTFMinigun::m_iWeaponState` (2=firing, 3=airblast/spun).
    pub weapon_state: u8,
    /// `CTFFlameThrower::m_bCritFire` (live crit flame state for normal & Phlogistinator flamethrowers).
    pub crit_fire: bool,
    pub muzzle_style: MuzzleFlashStyle,
    pub tracer_style: BulletTracerStyle,
    pub muzzle_parity: u8,
    pub last_muzzle_tick: i32,
    /// True if `m_AttributeList` / `m_NetworkedDynamicAttributesForDemos` contains `killstreak_tier` (attr 2025) with non-zero tier value.
    pub has_killstreak_tier: bool,
    /// True if weapon carries `is_festivized` (attr 2053).
    pub is_festivized: bool,
    /// True if weapon carries `is_australium_item` (attr 2027).
    pub is_australium: bool,
    /// `item_style_override` (attr 542).
    pub item_style: u8,
    /// War Paint `paintkit_proto_def_index` (attr 834), or `0` if none.
    pub paintkit_id: u16,
    /// War Paint wear tier `1..=5` (`set_item_texture_wear` attr 725), or `0` if unset.
    pub paintkit_wear: u8,
    /// Custom War Paint seed (`custom_paintkit_seed_lo` 866 / `hi` 867) when explicitly set.
    pub has_custom_seed: bool,
    pub custom_seed_lo: u32,
    pub custom_seed_hi: u32,
    /// Per-list (`0=m_AttributeList`, `1=m_NetworkedDynamicAttributesForDemos`) slot tracking
    /// for the 8 tracked attributes `[542, 725, 834, 866, 867, 2025, 2027, 2053]`.
    pub attr_slot: [[u8; 8]; 2],
    pub attr_val: [[u32; 8]; 2],
    /// Monotonic generation bumped whenever any cosmetic-relevant field changes on this weapon
    /// (`item_def_index`, `item_id_*`, or tracked attributes) so `DemoTimeline` caches `cosmetic_id` in O(1).
    pub cosmetic_gen: u32,
}

impl WeaponState {
    /// Resolve the effective 64-bit War Paint RNG seed (`custom_paintkit_seed` if set, else `ItemID`).
    #[inline]
    pub fn paintkit_seed(&self) -> u64 {
        if self.has_custom_seed {
            ((self.custom_seed_hi as u64) << 32) | (self.custom_seed_lo as u64)
        } else {
            ((self.item_id_high as u64) << 32) | (self.item_id_low as u64)
        }
    }
}

impl Default for WeaponState {
    fn default() -> Self {
        Self {
            active: false,
            world_model_index: 0,
            model_index: 0,
            owner_entity: 0,
            item_def_index: 0,
            item_id_low: 0,
            item_id_high: 0,
            clip1: -1,
            primary_ammo_type: -1,
            weapon_hud_flags: 0,
            pipebomb_count: 0,
            charge_begin_time: 0.0,
            sniper_charged_dmg: 0.0,
            weapon_state: 0,
            crit_fire: false,
            muzzle_style: MuzzleFlashStyle::None,
            tracer_style: BulletTracerStyle::None,
            muzzle_parity: 0,
            last_muzzle_tick: i32::MIN / 2,
            has_killstreak_tier: false,
            is_festivized: false,
            is_australium: false,
            item_style: 0,
            paintkit_id: 0,
            paintkit_wear: 0,
            has_custom_seed: false,
            custom_seed_lo: 0,
            custom_seed_hi: 0,
            attr_slot: [[u8::MAX; 8]; 2],
            attr_val: [[0; 8]; 2],
            cosmetic_gen: 0,
        }
    }
}

/// Decoded `CTFRagdoll` (`DT_TFRagdoll`) spawn state captured on `EnterPVS`.
#[derive(Debug, Clone, Copy)]
pub struct RagdollState {
    pub origin: [f32; 3],
    pub force: [f32; 3],
    pub vel: [f32; 3],
    pub player_index: u8,
    pub team: u8,
    pub class_id: u8,
    pub force_bone: i16,
    pub damage_custom: u8,
    pub head_scale: f32,
    pub hand_scale: f32,
    pub on_ground: bool,
    pub gib: bool,
    pub burning: bool,
    pub gold: bool,
    pub ice: bool,
    pub cloaked: bool,
    pub become_ash: bool,
}

impl Default for RagdollState {
    fn default() -> Self {
        Self {
            origin: [0.0; 3],
            force: [0.0; 3],
            vel: [0.0; 3],
            player_index: 0,
            team: 0,
            class_id: 0,
            force_bone: -1,
            damage_custom: 0,
            head_scale: 1.0,
            hand_scale: 1.0,
            on_ground: false,
            gib: false,
            burning: false,
            gold: false,
            ice: false,
            cloaked: false,
            become_ash: false,
        }
    }
}

/// Tracked Jungle Inferno+ `CTFFlameManager` entity (links back to firing Pyro via `m_hAttacker`).
#[derive(Debug, Clone, Copy, Default)]
pub struct FlameManagerState {
    pub active: bool,
    pub attacker_entity: u16,
    pub weapon_entity: u16,
    pub is_firing: bool,
}

/// Source Engine `CBaseAnimatingOverlay::MAX_OVERLAYS` sentinel meaning an unused overlay slot.
pub const PROP_OVERLAY_INACTIVE: u8 = 15;

/// One server-driven `DT_BaseAnimatingOverlay` (`m_AnimOverlay`) gesture/firing layer on a
/// dynamic prop (e.g. Sentry Level 1-3 `fire` barrel spin/recoil, `fire_empty`, Level 3 `fire_rocket`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PropAnimOverlay {
    pub sequence: u16,
    /// Valve `m_nOrder` (`0..14` = active blend order, `15` = inactive).
    pub order: u8,
    pub cycle: f32,
    pub weight: f32,
}

impl PropAnimOverlay {
    pub const INACTIVE: Self = Self {
        sequence: 0,
        order: PROP_OVERLAY_INACTIVE,
        cycle: 0.0,
        weight: 0.0,
    };

    #[inline]
    pub fn is_active(self) -> bool {
        self.order < PROP_OVERLAY_INACTIVE && self.weight > 1e-4
    }
}

impl Default for PropAnimOverlay {
    fn default() -> Self {
        Self::INACTIVE
    }
}

/// Tracked live dynamic map/gameplay entity (payload cart, sentries, dispensers, doors, ammo/health).
///
/// `active` means the entity exists on the server (persists across `LEAVE_PVS` until an explicit
/// `FHDR_DELETE` / `SV_WriteDeletions` removal or round/full-update transient reset);
/// `in_pvs` tracks whether it is currently inside the POV player's server transmit set.
#[derive(Debug, Clone, Copy)]
pub struct DynamicPropState {
    pub active: bool,
    pub in_pvs: bool,
    pub carried: bool,
    pub is_transient: bool,
    pub is_building: bool,
    /// `0` = generic prop, `1` = Sentry, `2` = Dispenser, `3` = Teleporter, `4` = Sapper, `5` = CaptureFlag, `6` = DroppedWeapon.
    pub obj_kind: u8,
    pub item_def_index: u16,
    pub health: i16,
    pub max_health: i16,
    pub constructed: f32,
    pub upgrade_level: u8,
    pub ammo_shells: u16,
    pub ammo_rockets: u8,
    pub kills: u16,
    pub has_sapper: bool,
    pub building_active: bool,
    pub obj_mode: u8,
    pub builder_entity: u16,
    pub tele_recharge_time: f32,
    pub tele_times_used: u16,
    pub disp_metal: u16,
    pub flag_status: u8,
    pub owner_entity: u16,
    pub model_index: u16,
    /// `DT_BaseEntity::m_nModelIndexOverrides[VISION_MODE_NONE]` (`c_baseentity.cpp:2524`):
    /// when non-zero, overrides `model_index` (e.g. TF2 Birthday `medkit_medium_bday.mdl`).
    pub model_index_override0: u16,
    pub origin: [f32; 3],
    pub angles: [f32; 3],
    pub skin: i8,
    pub body: u16,
    pub scale: f32,
    pub render_mode: u8,
    pub effects: u16,
    pub move_parent: u16, // 0 = none, else 1..2047
    pub team: u8,
    pub sequence: u16,
    pub new_seq_parity: u8,
    pub client_side_anim: bool,
    pub playback_rate: f32,
    pub cycle: f32,
    pub seq_start_tick: i32,
    /// Normalized `[0.0, 1.0]` `DT_BaseAnimating::m_flPoseParameter[0..4]`
    /// (e.g. Sentry `[0] = aim_pitch`, `[1] = aim_yaw`; Teleporter `[0] = direction`).
    pub pose_params: [f32; 4],
    /// Bitmask of looping pose parameters (bit `i` = wraps mod 1.0 across `0.0 <-> 1.0`).
    pub pose_loop_mask: u8,
    /// Active server `m_AnimOverlay` vector length (`_LPT_m_AnimOverlay_15::lengthprop15`).
    pub overlay_len: u8,
    /// Server-driven animation overlay slots `0..4` (`DT_Animationlayer`).
    pub overlays: [PropAnimOverlay; 4],
}

impl DynamicPropState {
    /// Exact Valve `C_BaseEntity::ValidateModelIndex` (`c_baseentity.cpp:2524`):
    /// `m_nModelIndexOverrides[VISION_MODE_NONE]` overrides `m_nModelIndex` when `> 0`.
    #[inline]
    pub fn effective_model_index(&self) -> u16 {
        if self.model_index_override0 != 0 {
            self.model_index_override0
        } else {
            self.model_index
        }
    }

    /// Canonicalized active server overlay slots (`>= overlay_len` or inactive zeroed to `INACTIVE`).
    #[inline]
    pub fn active_overlays(&self) -> [PropAnimOverlay; 4] {
        let mut out = [PropAnimOverlay::INACTIVE; 4];
        let n = (self.overlay_len as usize).min(4);
        for i in 0..n {
            let ov = self.overlays[i];
            if ov.is_active() {
                out[i] = ov;
            }
        }
        out
    }
}

impl Default for DynamicPropState {
    fn default() -> Self {
        Self {
            active: false,
            in_pvs: false,
            carried: false,
            is_transient: false,
            is_building: false,
            obj_kind: 0,
            item_def_index: 0,
            health: 0,
            max_health: 0,
            constructed: 1.0,
            upgrade_level: 1,
            ammo_shells: 0,
            ammo_rockets: 0,
            kills: 0,
            has_sapper: false,
            building_active: false,
            obj_mode: 0,
            builder_entity: 0,
            tele_recharge_time: 0.0,
            tele_times_used: 0,
            disp_metal: 0,
            flag_status: 0,
            owner_entity: 0,
            model_index: 0,
            model_index_override0: 0,
            origin: [0.0; 3],
            angles: [0.0; 3],
            skin: 0,
            body: 0,
            scale: 1.0,
            render_mode: 0,
            effects: 0,
            move_parent: 0,
            team: 0,
            sequence: 0,
            new_seq_parity: 0,
            client_side_anim: false,
            playback_rate: 1.0,
            cycle: 0.0,
            seq_start_tick: 0,
            pose_params: [0.0; 4],
            pose_loop_mask: 0,
            overlay_len: 0,
            overlays: [PropAnimOverlay::INACTIVE; 4],
        }
    }
}

/// Globally transmitted (`FL_EDICT_ALWAYS`) `CTFObjectiveResource` control point state.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ObjectiveResourceState {
    pub valid: bool,
    pub num_control_points: u8,
    /// `m_iOwner[0..8]` (0 = neutral/unassigned, 2 = RED, 3 = BLU).
    pub owner: [u8; 8],
    /// `m_iCappingTeam[0..8]` (0 = none, 2 = RED, 3 = BLU).
    pub capping_team: [u8; 8],
    /// Bitmask of `m_bCPLocked[0..8]`.
    pub cp_locked: u8,
    /// Bitmask of `m_bCPIsVisible[0..8]` (1 = visible).
    pub cp_visible: u8,
    /// Bitmask of `m_bInMiniRound[0..8]` (1 = active in current mini-round).
    pub cp_in_mini_round: u8,
    /// `m_flPathDistance[0..8]` (`0.0..=1.0` normalized Payload track position).
    pub path_distance: [f32; 8],
    /// `m_flLazyCapPerc[0..8]` (`0.0..=1.0` live capture progress).
    pub lazy_cap_perc: [f32; 8],
    /// Bitmask of `m_bBlocked[0..8]` (contested/blocked control points).
    pub cp_blocked: u8,
    /// `m_iNumTeamMembers[cp + team*8]` (`[0]` = RED team 2, `[1]` = BLU team 3).
    pub num_team_members: [[u8; 8]; 2],
    /// `m_iTeamIcons[cp + team*8]` (`[0]` = neutral, `[1]` = RED, `[2]` = BLU; index into `"Materials"` stringtable).
    pub team_icons: [[u16; 8]; 3],
    /// `m_iTeamOverlays[cp + team*8]` (`[0]` = neutral, `[1]` = RED, `[2]` = BLU; index into `"Materials"` stringtable).
    pub team_overlays: [[u16; 8]; 3],
    /// `m_flUnlockTimes[0..8]` (server curtime when locked CP unlocks).
    pub unlock_times: [f32; 8],
    /// `m_flCPTimerTimes[0..8]` (CP-specific countdown timer).
    pub cp_timer_times: [f32; 8],
    /// `m_pszCapLayoutInHUD` (e.g. `"3,0 1 2"` for multi-row pyramid maps like `cp_hadal`).
    pub cap_layout: [u8; 32],
    pub cap_layout_len: u8,
    /// `m_flCustomPositionX` / `m_flCustomPositionY` (`-1.0` when unset).
    pub custom_pos_x: f32,
    pub custom_pos_y: f32,
    /// Bitmask of `m_bTeamCanCap[cp + team*8]` for RED (`[0]`) and BLU (`[1]`).
    pub team_can_cap: [u8; 2],
    /// Whether `m_bTeamCanCap` has been populated from the wire.
    pub team_can_cap_valid: bool,
    /// `m_iPreviousPoints[k + cp*3 + team*24]` for RED (`[0]`) and BLU (`[1]`), `-1` = none.
    pub prev_points: [[[i8; 3]; 8]; 2],
}

impl Default for ObjectiveResourceState {
    fn default() -> Self {
        Self {
            valid: false,
            num_control_points: 0,
            owner: [0; 8],
            capping_team: [0; 8],
            cp_locked: 0,
            cp_visible: 0,
            cp_in_mini_round: 0,
            path_distance: [0.0; 8],
            lazy_cap_perc: [0.0; 8],
            cp_blocked: 0,
            num_team_members: [[0; 8]; 2],
            team_icons: [[0; 8]; 3],
            team_overlays: [[0; 8]; 3],
            unlock_times: [0.0; 8],
            cp_timer_times: [-1.0; 8],
            cap_layout: [0; 32],
            cap_layout_len: 0,
            custom_pos_x: -1.0,
            custom_pos_y: -1.0,
            team_can_cap: [0xFF, 0xFF],
            team_can_cap_valid: false,
            prev_points: [[[-1; 3]; 8]; 2],
        }
    }
}

impl ObjectiveResourceState {
    #[inline]
    pub fn cap_layout_str(&self) -> &str {
        let len = (self.cap_layout_len as usize).min(self.cap_layout.len());
        std::str::from_utf8(&self.cap_layout[..len]).unwrap_or("")
    }

    #[inline]
    pub fn cappers_for_team(&self, cp: usize, team: u8) -> u8 {
        if cp >= 8 {
            return 0;
        }
        match team {
            2 => self.num_team_members[0][cp],
            3 => self.num_team_members[1][cp],
            _ => 0,
        }
    }

    #[inline]
    pub fn icon_index(&self, cp: usize, team: u8) -> u16 {
        if cp >= 8 {
            return 0;
        }
        let slot = match team {
            2 => 1,
            3 => 2,
            _ => 0,
        };
        self.team_icons[slot][cp]
    }

    #[inline]
    pub fn overlay_index(&self, cp: usize, team: u8) -> u16 {
        if cp >= 8 {
            return 0;
        }
        let slot = match team {
            2 => 1,
            3 => 2,
            _ => 0,
        };
        self.team_overlays[slot][cp]
    }
    /// Exact Valve `CControlPointIcon::IsPointLocked()` (`hud_controlpointicons.cpp:410-429`) +
    /// `CTFGameRules::TeamMayCapturePoint()` (`tf_gamerules.cpp:16142-16185`)!
    pub fn is_point_locked(&self, cp: usize) -> bool {
        let num_cp = (self.num_control_points as usize).min(8);
        if cp >= num_cp {
            return false;
        }
        if (self.cp_locked & (1u8 << cp)) != 0 {
            return true;
        }
        if !self.team_can_cap_valid {
            return false;
        }
        let mut any_team_can_cap = false;
        for (ti, team_num) in [(0usize, 2u8), (1usize, 3u8)] {
            if self.owner[cp] == team_num {
                continue;
            }
            if (self.team_can_cap[ti] & (1u8 << cp)) == 0 {
                continue;
            }
            let first_prev = self.prev_points[ti][cp][0];
            if first_prev == cp as i8 {
                // Points set to require themselves are always cappable!
                any_team_can_cap = true;
                break;
            }
            if first_prev == -1 {
                // No custom previous point -> Valve linear 5CP rule (`tf_gamerules.cpp:16182-16183`):
                // `abs(GetFarthestOwnedControlPoint(team) - cp) <= 1`
                let farthest: i32 = if team_num == 3 {
                    // BLU advances 0 -> num_cp-1
                    (0..num_cp)
                        .rev()
                        .find(|&i| self.owner[i] == 3)
                        .map(|i| i as i32)
                        .unwrap_or(-1)
                } else {
                    // RED advances num_cp-1 -> 0
                    (0..num_cp)
                        .find(|&i| self.owner[i] == 2)
                        .map(|i| i as i32)
                        .unwrap_or(num_cp as i32)
                };
                if (farthest - cp as i32).abs() <= 1 {
                    any_team_can_cap = true;
                    break;
                }
            } else {
                // Explicit `m_iPreviousPoints`: all valid prerequisite points must be owned by `team_num`
                let mut prereqs_met = true;
                for &prev in &self.prev_points[ti][cp] {
                    if prev >= 0 && (prev as usize) < num_cp && (prev as usize) != cp {
                        if self.owner[prev as usize] != team_num {
                            prereqs_met = false;
                            break;
                        }
                    }
                }
                if prereqs_met {
                    any_team_can_cap = true;
                    break;
                }
            }
        }
        !any_team_can_cap
    }
}

/// Live `CTeamRoundTimer` state for round & KOTH clocks.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct RoundTimerState {
    pub active: bool,
    pub end_time: f32,
    pub time_remaining: f32,
    pub max_length: i16,
    pub paused: bool,
    pub is_disabled: bool,
    pub in_setup: bool,
    pub show_in_hud: bool,
    pub state: u8,
}

/// Live `CTeamTrainWatcher` state for Payload cart progress HUD (`ObjectiveStatusEscort`).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct TrainWatcherState {
    pub active: bool,
    pub progress: f32,
    pub speed_level: i8,
    pub num_cappers: u8,
    pub recede_time: f32,
    pub glow_ent: u16,
    pub team: u8,
}

/// Live `CCaptureFlag` intelligence briefcase state for CTF `HudObjectiveFlagPanel`.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct CaptureFlagState {
    pub active: bool,
    pub team: u8,         // 2 = RED intel, 3 = BLU intel
    pub status: u8,       // 0 = Home, 1 = Stolen/Carried, 2 = Dropped
    pub owner_entity: u8, // carrier entity index when stolen
    pub origin: [f32; 3],
}

/// Compact `CTFPlayerResource` + Round/KOTH/Payload/CTF snapshot for VGUI2 HUD elements.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MatchHudState {
    pub valid: bool,
    pub is_koth: bool,
    pub in_setup: bool,
    pub in_overtime: bool,
    pub round_state: u8,
    /// `CTFGameRulesProxy::m_nMatchGroupType` (`-1` = invalid/community classic HUD; `> 0` = Casual/Comp match HUD).
    pub match_group_type: i8,
    /// `server_tick - demo_tick` so `gpGlobals->curtime = (cur_tick + server_tick_offset) * tick_interval`!
    pub server_tick_offset: i32,
    pub main_timer: RoundTimerState,
    pub red_koth_timer: RoundTimerState,
    pub blu_koth_timer: RoundTimerState,
    pub escort: TrainWatcherState,
    /// Second Payload Race cart watcher (when playing `plr_*` maps!).
    pub escort_red: TrainWatcherState,
    /// `CTFTeam::m_iScore` for RED and BLU teams.
    pub red_score: i16,
    pub blu_score: i16,
    /// Live CTF flags (`[0]` = RED intel, `[1]` = BLU intel).
    pub flags: [CaptureFlagState; 2],
    /// `CTFPlayerResource` per player slot `1..=33`.
    pub pr_connected_mask: u64,
    pub pr_team: [u8; 34],
    pub pr_class: [u8; 34],
    pub pr_alive_mask: u64,
    pub pr_health: [i16; 34],
    pub pr_max_health: [i16; 34],
    pub pr_respawn_time: [f32; 34],
    pub pr_score: [i16; 34],
    pub pr_streaks: [u16; 34],
    /// `CTFGameRulesProxy::m_flMapResetTime` (`gpGlobals->curtime` when map reset).
    pub map_reset_time: f32,
    /// Server `mp_timelimit` (in minutes, from `net_SetConVar`).
    pub mp_timelimit_mins: i16,
    /// Server `mp_winlimit` (from `net_SetConVar`, `0` = unlimited / no round dots).
    pub mp_winlimit: u8,
    /// Server `tf_attack_defend_map` (from `net_SetConVar`, hides round dots on Payload/A-D).
    pub is_attack_defend_map: bool,
}

impl Default for MatchHudState {
    fn default() -> Self {
        Self {
            valid: false,
            is_koth: false,
            in_setup: false,
            in_overtime: false,
            round_state: 0,
            match_group_type: -1,
            server_tick_offset: 0,
            main_timer: RoundTimerState::default(),
            red_koth_timer: RoundTimerState::default(),
            blu_koth_timer: RoundTimerState::default(),
            escort: TrainWatcherState::default(),
            escort_red: TrainWatcherState::default(),
            red_score: 0,
            blu_score: 0,
            flags: [CaptureFlagState::default(); 2],
            pr_connected_mask: 0,
            pr_team: [0; 34],
            pr_class: [0; 34],
            pr_alive_mask: 0,
            pr_health: [0; 34],
            pr_max_health: [0; 34],
            pr_respawn_time: [0.0; 34],
            pr_score: [0; 34],
            pr_streaks: [0; 34],
            map_reset_time: 0.0,
            mp_timelimit_mins: 0,
            mp_winlimit: 0,
            is_attack_defend_map: false,
        }
    }
}

/// Live Engineer building HUD telemetry (`[0]=Sentry, [1]=Dispenser, [2]=TeleEntrance, [3]=TeleExit`).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct BuildingHudSlot {
    pub active: bool,
    pub health: i16,
    pub max_health: i16,
    pub constructed: f32,
    pub upgrade_level: u8,
    pub ammo_shells: u16,
    pub ammo_rockets: u8,
    pub kills: u16,
    pub has_sapper: bool,
    pub is_building: bool,
    pub tele_recharge_time: f32,
    pub tele_times_used: u16,
    pub disp_metal: u16,
}

/// Per-tick compact POV HUD telemetry (ammo reserve, metal, cloak/charge/rage meters, stickies, max HP, disguise, buildings).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct PovHudSnapshot {
    pub reserve_ammo: i16,
    pub metal: u16,
    pub active_ammo_type: i8,
    pub weapon_hud_flags: u8,
    pub item_def_index: u16,
    pub active_pipes: u8,
    pub cloak_pct: u8,
    pub effect_meter_pct: u8,
    pub charge_pct: u8,
    pub medigun_target: u8,
    pub max_health: i16,
    pub disguise_team: u8,
    pub disguise_class: u8,
    pub disguise_target: u8,
    pub disguise_health: i16,
    pub has_pipebomb_launcher: bool,
    pub has_demoman_shield: bool,
    pub has_active_charge: bool,
    pub killstreak_count: u16,
    pub has_killstreak_weapon: bool,
    pub healer_entity: u8,
    pub healer_uber_pct: u8,
    pub healer_medigun_def: u16,
    /// Live interpolated 4:3 FOV (`m_iFOV` + `m_flFOVRate` spline), or `0.0` for default `fov_desired`.
    pub active_fov_43: f32,
    pub buildings: [BuildingHudSlot; 4],
}

/// Tracked live projectile state (rockets, pipes, stickies, arrows, flares, etc.).
#[derive(Debug, Clone, Copy, Default)]
pub struct ProjectileState {
    pub active: bool,
    pub class_id: u16,
    pub model_index: u16,
    pub owner_entity: u16,
    pub team: u8,
    pub deflected: u8,
    pub render_mode: u8,
    pub effects: u16,
    pub spawn_tick: i32,
    pub spawn_origin: [f32; 3],
    pub origin: [f32; 3],
    pub angles: [f32; 3],
    pub initial_vel: [f32; 3],
    pub critical: bool,
    /// Unwrapped server simulation tick (`m_flSimulationTime` via `RecvProxy_SimulationTime`).
    pub sim_tick: i32,
    /// Whether `sim_tick` has been decoded from a live entity delta (not class `instancebaseline`).
    pub has_sim_tick: bool,
}

/// Tracked player cosmetic / hat / shield / backpack (`CTFWearable` with bone-merge).
/// `active` persists across `LEAVE_PVS` until explicit `delete` so cosmetics never flicker across PVS seams.
#[derive(Debug, Clone, Copy)]
pub struct WearableState {
    pub active: bool,
    pub in_pvs: bool,
    pub owner_entity: u16,
    pub move_parent: u16,
    pub weapon_assoc: u16,
    pub model_index: u16,
    pub item_def_index: u16,
    pub body: u16,
    pub skin: i8,
    pub team: u8,
    pub effects: u16,
    pub item_style: u8,
    pub disguise_wearable: bool,
    /// TF2 `set item tint RGB` (attr 142, `0x00RRGGBB`, `1` = old Team Spirit, `0` = unpainted).
    pub paint_rgb: u32,
    /// TF2 `set item tint RGB 2` (attr 261, BLU team paint `0x00RRGGBB`, `0` = none).
    pub paint_rgb2: u32,
    /// Per-list (`0=m_AttributeList`, `1=m_NetworkedDynamicAttributesForDemos`) active slot tracking
    /// for attrs 142 (`paint_rgb`), 261 (`paint_rgb2`), and 542 (`item_style`), preventing
    /// `CTFWearable` `instancebaseline` paint/style values from leaking onto unpainted hats when
    /// delta packets shrink `m_Attributes.lengthprop20` or overwrite baseline slots!
    pub paint1_slot: [u8; 2],
    pub paint1_val: [u32; 2],
    pub paint2_slot: [u8; 2],
    pub paint2_val: [u32; 2],
    pub style_slot: [u8; 2],
    pub style_val: [u8; 2],
}

impl Default for WearableState {
    fn default() -> Self {
        Self {
            active: false,
            in_pvs: false,
            owner_entity: 0,
            move_parent: 0,
            weapon_assoc: 0,
            model_index: 0,
            item_def_index: 0,
            body: 0,
            skin: 0,
            team: 0,
            effects: 0,
            item_style: 0,
            disguise_wearable: false,
            paint_rgb: 0,
            paint_rgb2: 0,
            paint1_slot: [u8::MAX; 2],
            paint1_val: [0; 2],
            paint2_slot: [u8::MAX; 2],
            paint2_val: [0; 2],
            style_slot: [u8::MAX; 2],
            style_val: [0; 2],
        }
    }
}

/// Tracked first-person POV viewmodel (`CTFViewModel` — arms + active animation sequence).
#[derive(Debug, Clone, Copy)]
pub struct ViewModelState {
    pub active: bool,
    pub owner_entity: u16,
    pub weapon_ehandle: u32,
    pub model_index: u16,
    pub skin: i8,
    pub vm_index: u8,
    pub sequence: u16,
    pub playback_rate: f32,
    pub new_seq_parity: u8,
    pub anim_parity: u8,
    pub seq_start_tick: i32,
    /// Tick when `m_nSequence` itself changed (unaffected by `m_nAnimationParity` bumps so
    /// looping viewmodel clips like Heavy `m_spool_idle` / `m_fire` advance continuously).
    pub seq_change_tick: i32,
    pub muzzle_parity: u8,
    pub last_muzzle_tick: i32,
    pub effects: u16,
}

impl Default for ViewModelState {
    fn default() -> Self {
        Self {
            active: false,
            owner_entity: 0,
            weapon_ehandle: 0,
            model_index: 0,
            skin: 0,
            vm_index: 0,
            sequence: 0,
            playback_rate: 1.0,
            new_seq_parity: 0,
            anim_parity: 0,
            seq_start_tick: 0,
            seq_change_tick: 0,
            muzzle_parity: 0,
            last_muzzle_tick: i32::MIN / 2,
            effects: 0,
        }
    }
}

/// Tracked first-person viewmodel weapon attachment (`CTFWearableVM` bone-merged onto `CTFViewModel`).
#[derive(Debug, Clone, Copy, Default)]
pub struct WearableVmState {
    pub active: bool,
    pub owner_entity: u16,
    pub move_parent: u16,
    pub model_index: u16,
    pub skin: i8,
    pub effects: u16,
}

#[derive(Debug, Clone, Copy, Default)]
struct EntitySlot {
    active: bool,
    class_id: u16,
    serial: u16,
    kind: ClassKind,
}

#[derive(Debug, Clone, Copy)]
struct PlayerBaseline {
    class_id: u16,
    state: PlayerEntityState,
}

#[derive(Debug, Clone, Copy)]
enum OtherBaselinePayload {
    Medigun(MedigunState, WeaponState),
    Weapon(WeaponState),
    Projectile(ProjectileState),
    DynamicProp(DynamicPropState),
    Wearable(WearableState),
    ViewModel(ViewModelState),
    WearableVm(WearableVmState),
    FlameManager(FlameManagerState),
    ObjectiveResource(ObjectiveResourceState),
    Ragdoll(RagdollState),
}

#[derive(Debug, Clone, Copy)]
struct OtherBaseline {
    class_id: u16,
    payload: OtherBaselinePayload,
}

impl Default for ClassKind {
    fn default() -> Self {
        ClassKind::Other
    }
}

/// Lightweight world state updated tick-by-tick from `svc_PacketEntities`.
pub struct EntityWorld {
    slots: Vec<EntitySlot>,
    /// Player states indexed by 1-based entity index (`0..=127`).
    pub players: Vec<PlayerEntityState>,
    /// Active mediguns indexed by entity index (`0..MAX_EDICTS`).
    pub mediguns: Vec<Option<MedigunState>>,
    /// Active weapons indexed by entity index (`0..MAX_EDICTS`).
    pub weapons: Vec<WeaponState>,
    /// Active projectiles indexed by entity index (`0..MAX_EDICTS`).
    pub projectiles: Vec<ProjectileState>,
    /// Active dynamic props / buildings / doors / payload carts (`0..MAX_EDICTS`).
    pub dynamic_props: Vec<DynamicPropState>,
    /// Active player cosmetics & wearables (`0..MAX_EDICTS`).
    pub wearables: Vec<WearableState>,
    /// Active first-person viewmodels (`0..MAX_EDICTS`).
    pub viewmodels: Vec<ViewModelState>,
    /// Active first-person viewmodel weapon attachments (`CTFWearableVM`, `0..MAX_EDICTS`).
    pub wearable_vms: Vec<WearableVmState>,
    /// Active Jungle Inferno+ `CTFFlameManager` entities (`0..MAX_EDICTS`).
    pub flame_managers: Vec<FlameManagerState>,
    /// Globally transmitted (`FL_EDICT_ALWAYS`) `CTFObjectiveResource` control point owners.
    pub objective_resource: ObjectiveResourceState,
    pub objective_dirty: bool,
    /// Global match HUD state (`CTFPlayerResource`, `CTeamRoundTimer`, `CTeamTrainWatcher`, `CTFGameRulesProxy`).
    pub match_hud: MatchHudState,
    pub match_hud_dirty: bool,
    round_timers: Vec<(u16, RoundTimerState)>,
    red_koth_timer_eid: u16,
    blu_koth_timer_eid: u16,
    train_watcher_eid: u16,
    train_watcher_red_eid: u16,
    team_entities: Vec<(u16, u8, i16)>,
    /// Compact active-entity bitsets so per-tick snapshotting runs in O(active) instead of O(2048)!
    active_slots: BitSet2048,
    pub active_players: u128,
    pub active_mediguns: BitSet2048,
    pub active_weapons: BitSet2048,
    pub active_projectiles: BitSet2048,
    pub active_dynamic_props: BitSet2048,
    pub active_buildings: BitSet2048,
    pub active_wearables: BitSet2048,
    pub active_shields: BitSet2048,
    pub active_viewmodels: BitSet2048,
    pub active_wearable_vms: BitSet2048,
    pub active_flame_managers: BitSet2048,
    /// Per-entity dirty bitset for `DynamicProp` updates since last timeline snapshot (O(changed)!)
    pub dirty_props: BitSet2048,
    /// Active `DynamicProp` entities that currently have a non-zero `move_parent` (usually 0..3).
    pub parented_props: BitSet2048,
    /// Active `DynamicProp` entities whose `move_parent` is a player (`1..128`) or another moving prop.
    pub player_parented_props: BitSet2048,
    /// Dirty flags set whenever any `DynamicProp` or `Wearable` entity changes in `apply_packet_entities`,
    /// allowing `DemoTimeline::load` to reuse unchanged snapshot slices in O(1) without duplicating data!
    pub props_dirty: bool,
    pub wearables_dirty: bool,
    /// Bitmask of players (`1..128`) who currently own at least one active wearable with `weapon_assoc != 0`.
    pub players_with_weapon_wearable: u128,
    /// Set whenever a player's `life_state`/`team` changes or a weapon-wearable owner switches weapons.
    pub wearable_player_dirty: bool,
    /// Double-buffered Source Engine per-entity static baselines (`baseline` 0|1, `update_baseline`).
    /// Dirty-tracked per slot so `CopyEntityBaseline(bl_idx -> upd_idx)` syncs ONLY the 0..10 entities
    /// modified since the previous `update_baseline` instead of copying hundreds of unchanged slots!
    player_baselines: [Vec<Option<PlayerBaseline>>; 2],
    player_bl_dirty_mask: [u128; 2],
    other_baselines: [Vec<Option<OtherBaseline>>; 2],
    other_bl_dirty: [Vec<u16>; 2],
    other_bl_dirty_bits: [BitSet2048; 2],
    /// Tiny baseline vec used by `EntityWorld::new_analyzer()` (only 0..4 Mediguns) to avoid
    /// allocating 655 KB of `other_baselines` per demo in CLI batch scans!
    medigun_baselines: [Vec<(u16, u16, MedigunState)>; 2],
    pub entities_decoded: u64,
    pub props_decoded: u64,
    /// Latest `net_Tick` server tick count (used to unwrap `m_flSimulationTime` and key `frame_transmits`).
    pub server_tick: i32,
    /// Anchored FOV transition start time so client-predicted `m_flFOVTime` (~2-6 ticks ahead of
    /// `net_tick`) begins its `SimpleSpline` smoothly on the exact tick `m_iFOV` changes with zero snap-back.
    pov_last_fov_time: f32,
    pov_eff_fov_time: f32,
    /// Recent `(server_tick, transmit_entity)` snapshots split SoA so ring probes only scan
    /// 512 bytes of `i32` ticks in L1D instead of copying 264-byte `BitSet2048` on every probe!
    frame_transmit_ticks: [i32; FRAME_TRANSMIT_RING_LEN],
    frame_transmit_bits: Vec<BitSet2048>,
    frame_transmit_head: usize,
    cur_transmit: BitSet2048,
    /// Weapon entities whose `m_nMuzzleFlashParity` changed during this packet (`(weapon_eid, style)`).
    pub fired_weapons: Vec<(u16, MuzzleFlashStyle)>,
    /// Active `CTFRagdoll` edicts (`(eid, state)`).
    ragdolls: Vec<(u16, RagdollState)>,
    /// Newly entered non-gib `CTFRagdoll` spawns during this packet.
    pub spawned_ragdolls: Vec<RagdollState>,
    /// Monotonic counter assigned to `WeaponState::cosmetic_gen` on every weapon spawn/baseline/cosmetic update.
    weapon_cosmetic_gen: u32,
}

impl Default for EntityWorld {
    fn default() -> Self {
        Self::new()
    }
}

impl EntityWorld {
    /// Zero-allocation placeholder `EntityWorld` for `--fast` event-only scanning
    /// (where `apply_packet_entities` is never called).
    pub fn new_empty() -> Self {
        Self {
            slots: Vec::new(),
            players: Vec::new(),
            mediguns: Vec::new(),
            weapons: Vec::new(),
            projectiles: Vec::new(),
            dynamic_props: Vec::new(),
            wearables: Vec::new(),
            viewmodels: Vec::new(),
            wearable_vms: Vec::new(),
            flame_managers: Vec::new(),
            objective_resource: ObjectiveResourceState::default(),
            objective_dirty: false,
            match_hud: MatchHudState::default(),
            match_hud_dirty: false,
            round_timers: Vec::new(),
            red_koth_timer_eid: 0,
            blu_koth_timer_eid: 0,
            train_watcher_eid: 0,
            train_watcher_red_eid: 0,
            team_entities: Vec::new(),
            active_slots: BitSet2048::default(),
            active_players: 0,
            active_mediguns: BitSet2048::default(),
            active_weapons: BitSet2048::default(),
            active_projectiles: BitSet2048::default(),
            active_dynamic_props: BitSet2048::default(),
            active_buildings: BitSet2048::default(),
            active_wearables: BitSet2048::default(),
            active_shields: BitSet2048::default(),
            active_viewmodels: BitSet2048::default(),
            active_wearable_vms: BitSet2048::default(),
            active_flame_managers: BitSet2048::default(),
            dirty_props: BitSet2048::default(),
            parented_props: BitSet2048::default(),
            player_parented_props: BitSet2048::default(),
            props_dirty: false,
            wearables_dirty: false,
            players_with_weapon_wearable: 0,
            wearable_player_dirty: false,
            player_baselines: [Vec::new(), Vec::new()],
            player_bl_dirty_mask: [0u128; 2],
            other_baselines: [Vec::new(), Vec::new()],
            other_bl_dirty: [Vec::new(), Vec::new()],
            other_bl_dirty_bits: [BitSet2048::default(), BitSet2048::default()],
            medigun_baselines: [Vec::new(), Vec::new()],
            entities_decoded: 0,
            props_decoded: 0,
            server_tick: 0,
            pov_last_fov_time: 0.0,
            pov_eff_fov_time: 0.0,
            frame_transmit_ticks: [i32::MIN; FRAME_TRANSMIT_RING_LEN],
            frame_transmit_bits: Vec::new(),
            frame_transmit_head: 0,
            cur_transmit: BitSet2048::default(),
            fired_weapons: Vec::new(),
            ragdolls: Vec::new(),
            spawned_ragdolls: Vec::new(),
            weapon_cosmetic_gen: 1,
        }
    }

    /// Lean `EntityWorld` for `DataTables::parse` (`track_scene = false`): allocates only
    /// `slots`, `players`, `mediguns`, `player_baselines`, and `frame_transmit_bits` (~160 KB
    /// instead of ~1.6 MB per demo!).
    pub fn new_analyzer() -> Self {
        Self {
            slots: vec![EntitySlot::default(); MAX_EDICTS],
            players: vec![PlayerEntityState::default(); 128],
            mediguns: vec![None; MAX_EDICTS],
            player_baselines: [vec![None; 128], vec![None; 128]],
            frame_transmit_bits: vec![BitSet2048::default(); FRAME_TRANSMIT_RING_LEN],
            ..Self::new_empty()
        }
    }

    pub fn new() -> Self {
        Self {
            slots: vec![EntitySlot::default(); MAX_EDICTS],
            players: vec![PlayerEntityState::default(); 128],
            mediguns: vec![None; MAX_EDICTS],
            weapons: vec![WeaponState::default(); MAX_EDICTS],
            projectiles: vec![ProjectileState::default(); MAX_EDICTS],
            dynamic_props: vec![DynamicPropState::default(); MAX_EDICTS],
            wearables: vec![WearableState::default(); MAX_EDICTS],
            viewmodels: vec![ViewModelState::default(); MAX_EDICTS],
            wearable_vms: vec![WearableVmState::default(); MAX_EDICTS],
            flame_managers: vec![FlameManagerState::default(); MAX_EDICTS],
            objective_resource: ObjectiveResourceState::default(),
            objective_dirty: false,
            match_hud: MatchHudState::default(),
            match_hud_dirty: false,
            round_timers: Vec::with_capacity(4),
            red_koth_timer_eid: 0,
            blu_koth_timer_eid: 0,
            train_watcher_eid: 0,
            train_watcher_red_eid: 0,
            team_entities: Vec::with_capacity(4),
            active_slots: BitSet2048::default(),
            active_players: 0,
            active_mediguns: BitSet2048::default(),
            active_weapons: BitSet2048::default(),
            active_projectiles: BitSet2048::default(),
            active_dynamic_props: BitSet2048::default(),
            active_buildings: BitSet2048::default(),
            active_wearables: BitSet2048::default(),
            active_shields: BitSet2048::default(),
            active_viewmodels: BitSet2048::default(),
            active_wearable_vms: BitSet2048::default(),
            active_flame_managers: BitSet2048::default(),
            dirty_props: BitSet2048::default(),
            parented_props: BitSet2048::default(),
            player_parented_props: BitSet2048::default(),
            props_dirty: true,
            wearables_dirty: true,
            players_with_weapon_wearable: 0,
            wearable_player_dirty: true,
            player_baselines: [vec![None; 128], vec![None; 128]],
            player_bl_dirty_mask: [0u128; 2],
            other_baselines: [vec![None; MAX_EDICTS], vec![None; MAX_EDICTS]],
            other_bl_dirty: [Vec::with_capacity(64), Vec::with_capacity(64)],
            other_bl_dirty_bits: [BitSet2048::default(), BitSet2048::default()],
            medigun_baselines: [Vec::new(), Vec::new()],
            entities_decoded: 0,
            props_decoded: 0,
            server_tick: 0,
            pov_last_fov_time: 0.0,
            pov_eff_fov_time: 0.0,
            frame_transmit_ticks: [i32::MIN; FRAME_TRANSMIT_RING_LEN],
            frame_transmit_bits: vec![BitSet2048::default(); FRAME_TRANSMIT_RING_LEN],
            frame_transmit_head: 0,
            cur_transmit: BitSet2048::default(),
            fired_weapons: Vec::with_capacity(8),
            ragdolls: Vec::with_capacity(16),
            spawned_ragdolls: Vec::with_capacity(4),
            weapon_cosmetic_gen: 1,
        }
    }

    /// Record the latest `net_Tick` server tick count for `m_flSimulationTime` unwrapping
    /// and `CClientFrame::transmit_entity` delta lookup.
    #[inline]
    pub fn set_server_tick(&mut self, server_tick: i32) {
        self.server_tick = server_tick;
    }

    /// Current 10-bit Source entity serial number for `eid` (distinguishes reused edict slots).
    #[inline]
    pub fn entity_serial(&self, eid: usize) -> u16 {
        self.slots.get(eid).map_or(0, |s| s.serial)
    }

    /// Resolve a player's active weapon `modelprecache` index (prefers `m_iWorldModelIndex`).
    pub fn player_weapon_model_index(&self, player_entity: usize) -> u16 {
        let Some(p) = self.players.get(player_entity) else {
            return 0;
        };
        if p.active_weapon_ehandle == 0 || p.active_weapon_ehandle == 0x1F_FFFF {
            return 0;
        }
        let weid = (p.active_weapon_ehandle & 0x7FF) as usize;
        if let Some(w) = self.weapons.get(weid) {
            if w.world_model_index != 0 {
                return w.world_model_index;
            }
            if w.model_index != 0 {
                return w.model_index;
            }
        }
        0
    }

    /// Resolve a player's active weapon `m_iWeaponState` (Flamethrower: 1=start, 2=firing, 3=airblast).
    #[inline(always)]
    pub fn player_weapon_state(&self, active_weapon_ehandle: u32) -> u8 {
        if active_weapon_ehandle == 0 || active_weapon_ehandle == 0x1F_FFFF {
            return 0;
        }
        let weid = (active_weapon_ehandle & 0x7FF) as usize;
        self.weapons
            .get(weid)
            .filter(|w| w.active)
            .map(|w| w.weapon_state)
            .unwrap_or(0)
    }

    /// Return bitmask (`u128`) of all player entity IDs currently firing a `CTFFlameManager`.
    #[inline]
    pub fn active_flamethrower_mask(&self) -> u128 {
        let mut mask = 0u128;
        for eid in self.active_flame_managers.iter_ones() {
            let fm = self.flame_managers[eid];
            if fm.active && fm.is_firing && fm.attacker_entity >= 1 && fm.attacker_entity < 128 {
                mask |= 1u128 << fm.attacker_entity;
            }
        }
        mask
    }

    /// Return `(firing_mask, phlog_mask, crit_mask)` bitmasks (`u128`) of all player entity IDs
    /// currently firing a `CTFFlameManager`, resolving Phlogistinator (`item_def_index == 594` or
    /// model path) and `m_bCritFire` directly from `CTFFlameManager::m_hWeapon`.
    #[inline]
    pub fn active_flamethrower_masks(&self, st: &StringTableStore) -> (u128, u128, u128) {
        let mut firing_mask = 0u128;
        let mut phlog_mask = 0u128;
        let mut crit_mask = 0u128;
        for eid in self.active_flame_managers.iter_ones() {
            let fm = self.flame_managers[eid];
            if fm.active && fm.is_firing && fm.attacker_entity >= 1 && fm.attacker_entity < 128 {
                let bit = 1u128 << fm.attacker_entity;
                firing_mask |= bit;
                if let Some(w) = self.weapons.get(fm.weapon_entity as usize) {
                    let mi = if w.world_model_index != 0 {
                        w.world_model_index
                    } else {
                        w.model_index
                    };
                    if w.item_def_index == 594 || st.is_phlogistinator_model(mi) {
                        phlog_mask |= bit;
                    }
                    if w.crit_fire {
                        crit_mask |= bit;
                    }
                }
            }
        }
        (firing_mask, phlog_mask, crit_mask)
    }

    /// Resolve the active weapon's `MuzzleFlashStyle` from a weapon EHandle (`m_hActiveWeapon` or `CTFViewModel::m_hWeapon`).
    #[inline(always)]
    pub fn weapon_muzzle_style_from_ehandle(&self, weapon_ehandle: u32) -> MuzzleFlashStyle {
        if weapon_ehandle == 0 || weapon_ehandle == 0x1F_FFFF {
            return MuzzleFlashStyle::None;
        }
        let weid = (weapon_ehandle & 0x7FF) as usize;
        self.weapons
            .get(weid)
            .map(|w| w.muzzle_style)
            .unwrap_or(MuzzleFlashStyle::None)
    }

    /// Resolve the active weapon's `BulletTracerStyle` from a weapon EHandle (`m_hActiveWeapon` or `CTFViewModel::m_hWeapon`).
    #[inline(always)]
    pub fn weapon_tracer_style_from_ehandle(&self, weapon_ehandle: u32) -> BulletTracerStyle {
        if weapon_ehandle == 0 || weapon_ehandle == 0x1F_FFFF {
            return BulletTracerStyle::None;
        }
        let weid = (weapon_ehandle & 0x7FF) as usize;
        self.weapons
            .get(weid)
            .map(|w| w.tracer_style)
            .unwrap_or(BulletTracerStyle::None)
    }

    /// Resolve a player's active weapon `(model_index, clip1, weapon_state, muzzle_style)` in ONE lookup.
    #[inline(always)]
    pub fn player_weapon_info(
        &self,
        active_weapon_ehandle: u32,
    ) -> (u16, i16, u8, MuzzleFlashStyle) {
        let (mi, clip, ws, ms, _, _) = self.player_weapon_info_ex(active_weapon_ehandle);
        (mi, clip, ws, ms)
    }

    /// Resolve a player's active weapon `(model_index, clip1, weapon_state, muzzle_style, item_def_index, crit_fire)` in ONE lookup.
    #[inline(always)]
    pub fn player_weapon_info_ex(
        &self,
        active_weapon_ehandle: u32,
    ) -> (u16, i16, u8, MuzzleFlashStyle, u16, bool) {
        if active_weapon_ehandle == 0 || active_weapon_ehandle == 0x1F_FFFF {
            return (0, -1, 0, MuzzleFlashStyle::None, 0, false);
        }
        let weid = (active_weapon_ehandle & 0x7FF) as usize;
        if let Some(w) = self.weapons.get(weid) {
            let mi = if w.world_model_index != 0 {
                w.world_model_index
            } else {
                w.model_index
            };
            if w.active {
                (mi, w.clip1, w.weapon_state, w.muzzle_style, w.item_def_index, w.crit_fire)
            } else {
                (mi, -1, 0, w.muzzle_style, w.item_def_index, false)
            }
        } else {
            (0, -1, 0, MuzzleFlashStyle::None, 0, false)
        }
    }

    /// Resolve both a player's active weapon `modelprecache` index and `m_iClip1` in ONE lookup.
    #[inline(always)]
    pub fn player_weapon_model_and_clip(&self, active_weapon_ehandle: u32) -> (u16, i16) {
        if active_weapon_ehandle == 0 || active_weapon_ehandle == 0x1F_FFFF {
            return (0, -1);
        }
        let weid = (active_weapon_ehandle & 0x7FF) as usize;
        if let Some(w) = self.weapons.get(weid) {
            let mi = if w.world_model_index != 0 {
                w.world_model_index
            } else {
                w.model_index
            };
            let clip = if w.active { w.clip1 } else { -1 };
            (mi, clip)
        } else {
            (0, -1)
        }
    }

    /// Resolve world-space `(origin, angles_deg)` for a dynamic prop, walking `moveparent` chains
    /// (e.g., TF2 Payload Bomb Cart `CDynamicProp` parented to `CFuncTrackTrain`).
    #[inline(always)]
    pub fn resolve_dynamic_prop_world(&self, eid: usize) -> Option<([f32; 3], [f32; 3])> {
        self.resolve_dynamic_prop_world_ex(eid).map(|(o, a, _)| (o, a))
    }

    /// Resolve world-space `(origin, angles_deg, had_player_parent)` in a single pass with an
    /// inlined zero-trig fast path for unparented props and zero/yaw-only parent angles!
    #[inline(always)]
    pub fn resolve_dynamic_prop_world_ex(&self, eid: usize) -> Option<([f32; 3], [f32; 3], bool)> {
        let dp = self.dynamic_props.get(eid)?;
        if !dp.active {
            return None;
        }
        if dp.move_parent == 0 {
            return Some((dp.origin, dp.angles, false));
        }
        self.resolve_dynamic_prop_world_parented(dp)
    }

    #[inline(never)]
    fn resolve_dynamic_prop_world_parented(
        &self,
        dp: &DynamicPropState,
    ) -> Option<([f32; 3], [f32; 3], bool)> {
        let mut origin = dp.origin;
        let mut angles = dp.angles;
        let mut parent = dp.move_parent as usize;
        let mut had_player_parent = false;
        let mut depth = 0;
        while parent > 0 && parent < MAX_EDICTS && depth < 4 {
            depth += 1;
            // Check active non-player parents FIRST! On 24/32-player TF2 servers, entity slots
            // `34..127` (`< self.players.len()`) hold regular map entities like `CFuncTrackTrain`
            // (e.g. `pl_frontier_final` Lil' Chew-Chew `minecart_tracktrain` at eid=56!).
            let (p_orig, p_ang, next_parent) = if self.dynamic_props[parent].active {
                let pd = &self.dynamic_props[parent];
                (pd.origin, pd.angles, pd.move_parent as usize)
            } else if parent < self.players.len()
                && (self.slots[parent].kind == ClassKind::Player
                    || (!self.slots[parent].active && parent <= 33))
            {
                had_player_parent = true;
                if self.players[parent].in_pvs {
                    let pl = &self.players[parent];
                    (pl.origin, [0.0, pl.eye_yaw, 0.0], 0)
                } else {
                    // Parent player left PVS: hide player-attached prop instead of detaching at local origin!
                    return None;
                }
            } else {
                break;
            };
            if origin == [0.0; 3] || p_ang == [0.0; 3] {
                origin = [
                    p_orig[0] + origin[0],
                    p_orig[1] + origin[1],
                    p_orig[2] + origin[2],
                ];
            } else if p_ang[0] == 0.0 && p_ang[2] == 0.0 {
                let (sy, cy) = p_ang[1].to_radians().sin_cos();
                origin = [
                    p_orig[0] + cy * origin[0] - sy * origin[1],
                    p_orig[1] + sy * origin[0] + cy * origin[1],
                    p_orig[2] + origin[2],
                ];
            } else {
                let rot = entity_angle_matrix(p_ang);
                origin = [
                    p_orig[0] + rot[0][0] * origin[0] + rot[0][1] * origin[1] + rot[0][2] * origin[2],
                    p_orig[1] + rot[1][0] * origin[0] + rot[1][1] * origin[1] + rot[1][2] * origin[2],
                    p_orig[2] + rot[2][0] * origin[0] + rot[2][1] * origin[1] + rot[2][2] * origin[2],
                ];
            }
            angles = [
                angles[0] + p_ang[0],
                angles[1] + p_ang[1],
                angles[2] + p_ang[2],
            ];
            parent = next_parent;
        }
        Some((origin, angles, had_player_parent))
    }

    /// Resolve a `WeaponState` directly from a player or viewmodel weapon EHandle.
    #[inline(always)]
    pub fn weapon_state_from_ehandle(&self, ehandle: u32) -> Option<&WeaponState> {
        if ehandle == 0 || ehandle == 0x1F_FFFF {
            return None;
        }
        let weid = (ehandle & 0x7FF) as usize;
        self.weapons.get(weid)
    }

    /// Resolve the active primary first-person viewmodel (`vm_index == 0`), its attached
    /// `CTFWearableVM` (or active weapon) model index, AND the underlying weapon edict index
    /// for `pov_entity` (or `obs_target` when spectating in `OBS_MODE_IN_EYE`).
    pub fn resolve_pov_viewmodel_ex(
        &self,
        pov_entity: u16,
        obs_target: Option<u16>,
    ) -> Option<(usize, &ViewModelState, u16, usize)> {
        const EF_NODRAW: u16 = 0x0020;
        let preferred_owner = obs_target.unwrap_or(pov_entity);
        let mut best: Option<(usize, &ViewModelState)> = None;
        for eid in self.active_viewmodels.iter_ones() {
            let vm = &self.viewmodels[eid];
            if !vm.active || vm.vm_index != 0 || (vm.effects & EF_NODRAW) != 0 {
                continue;
            }
            if vm.owner_entity == preferred_owner {
                best = Some((eid, vm));
                break;
            }
            // When spectating in `OBS_MODE_IN_EYE` (`obs_target.is_some()`), NEVER fall back to
            // the dead POV player's stale holstered viewmodel!
            if obs_target.is_none() && best.is_none() && vm.model_index != 0 {
                best = Some((eid, vm));
            }
        }
        let (vm_eid, vm) = best?;

        let mut weapon_eid = 0usize;
        if vm.weapon_ehandle != 0 && vm.weapon_ehandle != 0x1F_FFFF {
            let weid = (vm.weapon_ehandle & 0x7FF) as usize;
            if weid < self.weapons.len() {
                weapon_eid = weid;
            }
        }
        if weapon_eid == 0 {
            if let Some(p) = self.players.get(preferred_owner as usize) {
                if p.active_weapon_ehandle != 0 && p.active_weapon_ehandle != 0x1F_FFFF {
                    let weid = (p.active_weapon_ehandle & 0x7FF) as usize;
                    if weid < self.weapons.len() {
                        weapon_eid = weid;
                    }
                }
            }
        }

        // 1. Prefer live `CTFWearableVM` parented directly to this `CTFViewModel` (exact c_model weapon!)
        let mut weapon_mi = 0u16;
        for eid in self.active_wearable_vms.iter_ones() {
            let wvm = &self.wearable_vms[eid];
            if !wvm.active || wvm.model_index == 0 || (wvm.effects & EF_NODRAW) != 0 {
                continue;
            }
            if wvm.move_parent as usize == vm_eid
                || (wvm.owner_entity == preferred_owner && wvm.move_parent == 0)
            {
                weapon_mi = wvm.model_index;
                break;
            }
        }
        // 2. Fallback: look up weapon entity from `weapon_eid` or player's `active_weapon_ehandle`
        if weapon_mi == 0 && weapon_eid != 0 {
            if let Some(w) = self.weapons.get(weapon_eid) {
                weapon_mi = if w.world_model_index != 0 {
                    w.world_model_index
                } else {
                    w.model_index
                };
            }
        }
        if weapon_mi == 0 {
            weapon_mi = self.player_weapon_model_index(preferred_owner as usize);
        }
        Some((vm_eid, vm, weapon_mi, weapon_eid))
    }

    /// Resolve the active primary first-person viewmodel (`vm_index == 0`) and its attached
    /// `CTFWearableVM` (or active weapon) model index for `pov_entity` (or `obs_target` when
    /// spectating in `OBS_MODE_IN_EYE`).
    pub fn resolve_pov_viewmodel(
        &self,
        pov_entity: u16,
        obs_target: Option<u16>,
    ) -> Option<(usize, &ViewModelState, u16)> {
        self.resolve_pov_viewmodel_ex(pov_entity, obs_target)
            .map(|(eid, vm, wmi, _)| (eid, vm, wmi))
    }

    /// Look up the live clip ammo (`m_iClip1`, `-1` if melee/infinite/unknown) for a player's active weapon.
    pub fn player_weapon_clip(&self, player_eid: usize) -> i16 {
        let Some(p) = self.players.get(player_eid) else {
            return -1;
        };
        if p.active_weapon_ehandle == 0 || p.active_weapon_ehandle == 0x1F_FFFF {
            return -1;
        }
        let weid = (p.active_weapon_ehandle & 0x7FF) as usize;
        self.weapons
            .get(weid)
            .filter(|w| w.active)
            .map(|w| w.clip1)
            .unwrap_or(-1)
    }

    /// Look up the highest medigun charge owned by a given player entity index.
    #[inline]
    pub fn player_uber_charge(&self, player_entity: u16) -> f32 {
        let mut best = 0.0f32;
        for eid in self.active_mediguns.iter_ones() {
            if let Some(m) = self.mediguns[eid] {
                if m.owner_entity == player_entity && m.charge_level > best {
                    best = m.charge_level;
                }
            }
        }
        best
    }

    /// Immediately clear a destroyed Engineer building when `object_destroyed` fires globally,
    /// backing up `SV_WriteDeletions` even across packet-loss or full-snapshot boundaries.
    pub fn on_object_destroyed(&mut self, eid: usize) {
        if eid < MAX_EDICTS
            && self.slots[eid].kind == ClassKind::DynamicProp
            && self.dynamic_props[eid].is_building
        {
            self.leave_or_delete(eid, true);
        }
    }

    /// Clear transient out-of-PVS entities (buildings, dropped weapons/ammo, physics props)
    /// on a full round restart so stale round-1 props never leak into round 2.
    pub fn on_round_reset(&mut self) {
        let snap = self.active_dynamic_props;
        for eid in snap.iter_ones() {
            let dp = self.dynamic_props[eid];
            if dp.is_transient && !dp.in_pvs {
                self.leave_or_delete(eid, true);
            }
        }
    }

    /// Decode a `svc_PacketEntities` payload and update tracked player/medigun/projectile states.
    #[allow(clippy::too_many_arguments)]
    pub fn apply_packet_entities(
        &mut self,
        tick: i32,
        is_delta: bool,
        delta_from: i32,
        baseline: u8,
        update_baseline: bool,
        updated_entries: u16,
        dt: &DataTables,
        st: &StringTableStore,
        r: &mut BitReader<'_>,
    ) -> Result<(), DemoError> {
        let bl_idx = (baseline & 1) as usize;
        let upd_idx = 1 - bl_idx;

        // Exact Valve `CBaseClientState::CopyEntityBaseline(m_nBaseline, nUpdateBaseline)`:
        // Sync ONLY the entities that diverged between slot 0 and slot 1 since the last copy
        // (100% equivalent to copying all active baselines, ~100x fewer copies!).
        if update_baseline {
            let pmask = self.player_bl_dirty_mask[0] | self.player_bl_dirty_mask[1];
            if pmask != 0 {
                for eid in iter_u128_ones(pmask) {
                    self.player_baselines[upd_idx][eid] = self.player_baselines[bl_idx][eid];
                }
                self.player_bl_dirty_mask = [0u128; 2];
            }
            if !self.other_bl_dirty[0].is_empty() || !self.other_bl_dirty[1].is_empty() {
                for slot_i in 0..2 {
                    for &eid in &self.other_bl_dirty[slot_i] {
                        let e = eid as usize;
                        self.other_baselines[upd_idx][e] = self.other_baselines[bl_idx][e];
                    }
                    self.other_bl_dirty[slot_i].clear();
                    self.other_bl_dirty_bits[slot_i].clear();
                }
            }
            if !self.medigun_baselines[bl_idx].is_empty() || !self.medigun_baselines[upd_idx].is_empty() {
                let (src, dst) = if bl_idx == 0 {
                    let (a, b) = self.medigun_baselines.split_at_mut(1);
                    (&a[0], &mut b[0])
                } else {
                    let (a, b) = self.medigun_baselines.split_at_mut(1);
                    (&b[0], &mut a[0])
                };
                dst.clone_from(src);
            }
        }

        // Exact Valve `CL_ProcessPacketEntities` (`cl_ents_parse.cpp:589-672`):
        // Start `new_transmit` from the historical `CClientFrame` at `delta_from` (typically 1-6 ticks back),
        // or empty on a non-delta full snapshot. Entities present in `cur_transmit` but absent from
        // `new_transmit` after decoding this delta have left PVS (e.g., short-lived rockets that
        // spawned after `delta_from` and already detonated before this tick!).
        let mut has_delta_base = false;
        let mut new_transmit = if is_delta {
            let mut found_idx = None;
            let mut idx = self.frame_transmit_head;
            for _ in 0..FRAME_TRANSMIT_RING_LEN {
                idx = (idx + FRAME_TRANSMIT_RING_LEN - 1) & (FRAME_TRANSMIT_RING_LEN - 1);
                let st_tick = self.frame_transmit_ticks[idx];
                if st_tick == i32::MIN {
                    break;
                }
                if st_tick == delta_from {
                    found_idx = Some(idx);
                    has_delta_base = true;
                    break;
                }
            }
            match found_idx {
                Some(i) => self.frame_transmit_bits[i],
                None => self.cur_transmit,
            }
        } else {
            self.frame_transmit_ticks.fill(i32::MIN);
            self.frame_transmit_head = 0;
            // Non-delta full snapshot: entities omitted from this packet are no longer in PVS.
            // Since full snapshots do not carry `SV_WriteDeletions`, also clear transient
            // dynamic props (buildings, dropped weapons/ammo, physics props) while keeping
            // permanent map props (`CDynamicProp`, doors, pickups, CP holograms) loaded.
            let snap_slots = self.active_slots;
            for eid in snap_slots.iter_ones() {
                if self.slots[eid].active {
                    let drop_transient = self.slots[eid].kind == ClassKind::DynamicProp
                        && self.dynamic_props[eid].is_transient;
                    self.leave_or_delete(eid, drop_transient);
                }
            }
            BitSet2048::default()
        };

        let mut entity_id: i32 = -1;

        for _ in 0..updated_entries {
            let (delta, leave_pvs, second_bit) = r.read_entity_header()?;
            entity_id += 1 + delta as i32;
            if entity_id < 0 || (entity_id as usize) >= MAX_EDICTS {
                return Err(DemoError::Protocol(format!(
                    "entity_id {entity_id} out of range at tick {tick} (delta={delta})"
                )));
            }
            let eid = entity_id as usize;

            // 2-bit update header: bit0 = leave_pvs, bit1 = enter_pvs (or delete if leave_pvs)
            if !leave_pvs {
                new_transmit.insert(eid);
                if second_bit {
                    self.handle_enter_pvs(
                        eid,
                        tick,
                        bl_idx,
                        upd_idx,
                        update_baseline,
                        dt,
                        st,
                        r,
                    )?;
                } else {
                    // Delta update on existing entity
                    let slot = self.slots[eid];
                    if !slot.active {
                        return Err(DemoError::Protocol(format!(
                            "delta update for inactive entity {eid} at tick {tick}"
                        )));
                    }
                    let class = dt.get_class(slot.class_id).ok_or_else(|| {
                        DemoError::Protocol(format!("missing class {}", slot.class_id))
                    })?;
                    match slot.kind {
                        ClassKind::Other => {
                            self.skip_prop_list(class, tick, r)?;
                        }
                        ClassKind::Player => {
                            if eid < self.players.len() {
                                self.players[eid].in_pvs = true;
                                self.active_players |= 1u128 << eid;
                            }
                            self.decode_player_prop_list(eid, class, tick, r)?;
                        }
                        ClassKind::Weapon => {
                            if !self.weapons[eid].active {
                                self.weapons[eid].active = true;
                                self.active_weapons.insert(eid);
                            }
                            self.decode_weapon_prop_list(eid, class, tick, true, r)?;
                        }
                        ClassKind::DynamicProp => {
                            let dp = &mut self.dynamic_props[eid];
                            dp.in_pvs = true;
                            if !dp.active {
                                dp.active = true;
                                dp.is_transient = class.prop_is_transient;
                                dp.is_building = class.prop_is_building;
                                dp.obj_kind = class.prop_obj_kind;
                                self.active_dynamic_props.insert(eid);
                                if dp.is_building {
                                    self.active_buildings.insert(eid);
                                }
                                self.props_dirty = true;
                                self.dirty_props.insert(eid);
                                if dp.move_parent != 0 {
                                    self.parented_props.insert(eid);
                                    if (dp.move_parent as usize) < self.players.len() {
                                        self.player_parented_props.insert(eid);
                                    }
                                }
                            }
                            self.decode_dynprop_prop_list(eid, class, tick, r)?;
                        }
                        ClassKind::Wearable => {
                            self.wearables[eid].in_pvs = true;
                            if !self.wearables[eid].active {
                                self.wearables[eid].active = true;
                                self.active_wearables.insert(eid);
                                if is_demoman_shield_def(self.wearables[eid].item_def_index) {
                                    self.active_shields.insert(eid);
                                }
                                self.wearables_dirty = true;
                            }
                            self.decode_wearable_prop_list(eid, class, tick, r)?;
                        }
                        ClassKind::Projectile => {
                            if !self.projectiles[eid].active {
                                self.projectiles[eid].active = true;
                                self.active_projectiles.insert(eid);
                            }
                            self.decode_projectile_prop_list(eid, class, tick, r)?;
                        }
                        ClassKind::Ragdoll => {
                            let eid16 = eid as u16;
                            let prev_orig = self
                                .ragdolls
                                .iter()
                                .find(|(id, _)| *id == eid16)
                                .map(|(_, rs)| rs.origin)
                                .unwrap_or([0.0; 3]);
                            self.decode_prop_list(eid, class, tick, true, r)?;
                            if let Some((_, rs)) = self.ragdolls.iter().find(|(id, _)| *id == eid16) {
                                let d2 = (rs.origin[0] - prev_orig[0]).powi(2)
                                    + (rs.origin[1] - prev_orig[1]).powi(2)
                                    + (rs.origin[2] - prev_orig[2]).powi(2);
                                if d2 > 4.0
                                    && !rs.cloaked
                                    && (1..=9).contains(&rs.class_id)
                                    && (rs.team == 2 || rs.team == 3)
                                {
                                    self.spawned_ragdolls.push(*rs);
                                }
                            }
                        }
                        other_kind => {
                            self.mark_in_pvs(eid, other_kind);
                            self.decode_prop_list(eid, class, tick, true, r)?;
                        }
                    }
                    self.entities_decoded += 1;
                }
            } else {
                new_transmit.remove(eid);
                self.leave_or_delete(eid, second_bit);
            }
        }

        if is_delta {
            while r.read_bit()? {
                let del_id = r.read_u32(11)? as usize;
                if del_id < MAX_EDICTS {
                    new_transmit.remove(del_id);
                    self.leave_or_delete(del_id, true);
                }
            }
        }

        if r.bits_left() >= 8 {
            return Err(DemoError::Protocol(format!(
                "PacketEntities trailing {} unconsumed bits at tick {tick}",
                r.bits_left()
            )));
        }

        // Exact Valve `CL_MarkEntitiesOutOfPVS(&newFrame->transmit_entity)` (`cl_ents_parse.cpp:512-541`):
        // Reconcile per-entity PVS membership against the true `delta_from`-based `new_transmit` set.
        if is_delta && has_delta_base {
            let mut summary = self.cur_transmit.summary | new_transmit.summary;
            while summary != 0 {
                let wi = summary.trailing_zeros() as usize;
                summary &= summary - 1;
                let old_w = self.cur_transmit.words[wi];
                let new_w = new_transmit.words[wi];
                if old_w == new_w {
                    continue;
                }
                let base = wi << 6;
                let mut left = old_w & !new_w;
                while left != 0 {
                    let eid = base + left.trailing_zeros() as usize;
                    left &= left - 1;
                    let slot = self.slots[eid];
                    if slot.active && self.is_entity_in_pvs(eid, slot.kind) {
                        self.leave_or_delete(eid, false);
                    }
                }
                let mut entered = new_w & !old_w;
                while entered != 0 {
                    let eid = base + entered.trailing_zeros() as usize;
                    entered &= entered - 1;
                    let slot = self.slots[eid];
                    if slot.active && !self.is_entity_in_pvs(eid, slot.kind) {
                        self.mark_in_pvs(eid, slot.kind);
                    }
                }
            }
        }
        self.cur_transmit = new_transmit;
        if self.server_tick != i32::MIN {
            let h = self.frame_transmit_head;
            self.frame_transmit_ticks[h] = self.server_tick;
            self.frame_transmit_bits[h] = new_transmit;
            self.frame_transmit_head = (h + 1) & (FRAME_TRANSMIT_RING_LEN - 1);
        }

        // Update continuous airborne tick counters for active players in PVS
        for eid in iter_u128_ones(self.active_players) {
            let p = &mut self.players[eid];
            if p.has_flags && p.life_state == 0 {
                if p.is_airborne() {
                    if p.airborne_ticks == 0 {
                        p.launch_z = p.origin[2];
                        p.peak_z = p.origin[2];
                    } else if p.origin[2] > p.peak_z {
                        p.peak_z = p.origin[2];
                    }
                    p.airborne_ticks = p.airborne_ticks.saturating_add(1);
                } else {
                    p.airborne_ticks = 0;
                    p.launch_z = p.origin[2];
                    p.peak_z = p.origin[2];
                }
            } else {
                p.airborne_ticks = 0;
            }
        }

        Ok(())
    }

    /// Outlined EnterPVS handler (`#[cold] #[inline(never)]`) so `apply_packet_entities`'s
    /// 90-95% common delta-update loop stays tiny in L1I with minimal stack frame.
    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn handle_enter_pvs(
        &mut self,
        eid: usize,
        tick: i32,
        bl_idx: usize,
        upd_idx: usize,
        update_baseline: bool,
        dt: &DataTables,
        st: &StringTableStore,
        r: &mut BitReader<'_>,
    ) -> Result<(), DemoError> {
        let class_id = r.read_u32(dt.class_bits)? as u16;
        let serial = r.read_u32(10)? as u16;
        let class = dt.get_class(class_id).ok_or_else(|| {
            DemoError::Protocol(format!("unknown class_id {class_id} at tick {tick}"))
        })?;

        let prev_slot = self.slots[eid];
        let was_in_pvs = prev_slot.active && self.is_entity_in_pvs(eid, prev_slot.kind);
        let prev_player_air = if class.kind == ClassKind::Player && eid < self.players.len() {
            let p = &self.players[eid];
            Some((p.airborne_ticks, p.launch_z, p.peak_z))
        } else {
            None
        };
        let prev_vm_timing = if class.kind == ClassKind::ViewModel {
            let vm = self.viewmodels[eid];
            Some((
                vm.sequence,
                vm.new_seq_parity,
                vm.anim_parity,
                vm.seq_start_tick,
                vm.seq_change_tick,
                vm.muzzle_parity,
                vm.last_muzzle_tick,
            ))
        } else {
            None
        };
        let prev_weapon_mf = if class.kind == ClassKind::Weapon
            && was_in_pvs
            && prev_slot.class_id == class_id
            && prev_slot.serial == serial
        {
            let w = self.weapons[eid];
            Some((w.muzzle_parity, w.last_muzzle_tick))
        } else {
            None
        };
        let prev_proj_spawn = if class.kind == ClassKind::Projectile
            && prev_slot.active
            && prev_slot.class_id == class_id
            && prev_slot.serial == serial
        {
            let pr = self.projectiles[eid];
            Some((pr.spawn_tick, pr.spawn_origin))
        } else {
            None
        };
        let prev_dp_anim = if class.kind == ClassKind::DynamicProp
            && prev_slot.active
            && prev_slot.class_id == class_id
            && prev_slot.serial == serial
        {
            let dp = self.dynamic_props[eid];
            Some((dp.sequence, dp.new_seq_parity, dp.seq_start_tick))
        } else {
            None
        };
        let prev_ragdoll = if class.kind == ClassKind::Ragdoll
            && prev_slot.active
            && prev_slot.class_id == class_id
            && prev_slot.serial == serial
        {
            let eid16 = eid as u16;
            self.ragdolls
                .iter()
                .find(|(id, _)| *id == eid16)
                .map(|(_, rs)| *rs)
        } else {
            None
        };

        if prev_slot.active && prev_slot.kind != class.kind {
            self.clear_kind_state(eid, prev_slot.kind);
        }
        self.slots[eid] = EntitySlot {
            active: true,
            class_id,
            serial,
            kind: class.kind,
        };
        self.active_slots.insert(eid);

        if class.kind == ClassKind::DynamicProp {
            self.props_dirty = true;
            self.dirty_props.insert(eid);
        } else if class.kind == ClassKind::Wearable {
            self.wearables_dirty = true;
        }

        if class.kind != ClassKind::Other {
            if !self.restore_static_baseline(bl_idx, eid, class_id, class.kind, tick) {
                self.init_tracked_entity(eid, class_id, class.kind, tick);
                if let Some(base_buf) = st.get_instance_baseline(class_id) {
                    let mut br = base_buf.bit_reader();
                    self.decode_entity_props(eid, class, tick, &mut br)?;
                }
                if class.kind == ClassKind::Player && eid < self.players.len() {
                    self.players[eid].sim_tick = 0;
                    self.players[eid].has_sim_tick = false;
                } else if class.kind == ClassKind::Projectile {
                    self.projectiles[eid].sim_tick = 0;
                    self.projectiles[eid].has_sim_tick = false;
                }
            }
            self.decode_entity_props(eid, class, tick, r)?;
            if class.kind == ClassKind::Wearable
                && self.wearables[eid].item_def_index == 0
                && class.class_name == "CTFWearableRobotArm"
            {
                self.wearables[eid].item_def_index = 142;
            }
        } else {
            self.skip_prop_list(class, tick, r)?;
        }

        if class.kind == ClassKind::Player && eid < self.players.len() {
            let p = &mut self.players[eid];
            p.in_pvs = true;
            self.active_players |= 1u128 << eid;
            self.wearable_player_dirty = true;
            if was_in_pvs {
                if let Some((air_t, lz, pz)) = prev_player_air {
                    p.airborne_ticks = air_t;
                    p.launch_z = lz;
                    p.peak_z = pz;
                }
            } else {
                p.airborne_ticks = 0;
                p.launch_z = p.origin[2];
                p.peak_z = p.origin[2];
            }
        } else if class.kind == ClassKind::DynamicProp {
            let dp = &mut self.dynamic_props[eid];
            dp.in_pvs = true;
            dp.active = true;
            dp.is_transient = class.prop_is_transient;
            dp.is_building = class.prop_is_building;
            dp.obj_kind = class.prop_obj_kind;
            dp.pose_loop_mask = class.prop_pose_loop_mask;
            if dp.is_building {
                self.active_buildings.insert(eid);
            } else {
                self.active_buildings.remove(eid);
            }
            if let Some((prev_seq, prev_nsp, prev_start)) = prev_dp_anim {
                if dp.sequence == prev_seq && dp.new_seq_parity == prev_nsp {
                    dp.seq_start_tick = prev_start;
                } else {
                    dp.seq_start_tick = tick;
                }
            } else {
                dp.seq_start_tick = tick;
            }
            if dp.move_parent != 0 {
                self.parented_props.insert(eid);
                if (dp.move_parent as usize) < self.players.len() {
                    self.player_parented_props.insert(eid);
                } else {
                    self.player_parented_props.remove(eid);
                }
            } else {
                self.parented_props.remove(eid);
                self.player_parented_props.remove(eid);
            }
        } else if class.kind == ClassKind::Wearable {
            self.wearables[eid].in_pvs = true;
            self.wearables[eid].active = true;
            if is_demoman_shield_def(self.wearables[eid].item_def_index) {
                self.active_shields.insert(eid);
            } else {
                self.active_shields.remove(eid);
            }
        } else if class.kind == ClassKind::ObjectiveResource {
            self.objective_resource.valid = true;
            self.objective_dirty = true;
        } else if class.kind == ClassKind::Ragdoll {
            let eid16 = eid as u16;
            if let Some((_, rs)) = self.ragdolls.iter().find(|(id, _)| *id == eid16) {
                let is_dup = prev_ragdoll.is_some_and(|pr| {
                    let dx = rs.origin[0] - pr.origin[0];
                    let dy = rs.origin[1] - pr.origin[1];
                    let dz = rs.origin[2] - pr.origin[2];
                    pr.player_index == rs.player_index
                        && pr.class_id == rs.class_id
                        && pr.team == rs.team
                        && dx * dx + dy * dy + dz * dz <= 4.0
                });
                if !is_dup
                    && !rs.cloaked
                    && (1..=9).contains(&rs.class_id)
                    && (rs.team == 2 || rs.team == 3)
                    && (rs.origin[0] != 0.0 || rs.origin[1] != 0.0 || rs.origin[2] != 0.0)
                {
                    self.spawned_ragdolls.push(*rs);
                }
            }
        } else if class.kind == ClassKind::Weapon {
            let w = &mut self.weapons[eid];
            w.active = true;
            self.active_weapons.insert(eid);
            w.muzzle_style = class.muzzle_style;
            w.tracer_style = class.tracer_style;
            w.weapon_hud_flags = class.weapon_hud_flags;
            if let Some((prev_p, prev_t)) = prev_weapon_mf {
                if w.muzzle_parity != prev_p {
                    w.last_muzzle_tick = tick;
                    if class.muzzle_style != MuzzleFlashStyle::None {
                        self.fired_weapons.push((eid as u16, class.muzzle_style));
                    }
                } else {
                    w.last_muzzle_tick = prev_t;
                }
            } else {
                w.last_muzzle_tick = i32::MIN / 2;
            }
        } else if class.kind == ClassKind::ViewModel {
            let vm = &mut self.viewmodels[eid];
            let same_vm_entity = was_in_pvs
                || (prev_slot.active
                    && prev_slot.class_id == class_id
                    && prev_slot.serial == serial);
            if same_vm_entity {
                if let Some((seq, nsp, ap, start_t, change_t, prev_mfp, prev_mft)) = prev_vm_timing
                {
                    if vm.sequence == seq {
                        vm.seq_change_tick = change_t;
                        if vm.new_seq_parity == nsp && vm.anim_parity == ap {
                            vm.seq_start_tick = start_t;
                        }
                    }
                    if was_in_pvs && vm.muzzle_parity != prev_mfp {
                        vm.last_muzzle_tick = tick;
                    } else {
                        vm.last_muzzle_tick = prev_mft;
                    }
                }
            } else {
                // Brand-new ViewModel entering PVS (`DATA_UPDATE_CREATED`): start its sequence
                // at `tick` (matching `C_BaseAnimating::PostDataUpdate`), while suppressing any
                // stale `m_nMuzzleFlashParity` from before PVS entry.
                vm.last_muzzle_tick = i32::MIN / 2;
            }
        } else if class.kind == ClassKind::Projectile {
            if let Some((st_t, st_orig)) = prev_proj_spawn {
                self.projectiles[eid].spawn_tick = st_t;
                if st_orig != [0.0; 3] {
                    self.projectiles[eid].spawn_origin = st_orig;
                }
            }
        }

        if update_baseline && class.kind != ClassKind::Other {
            self.save_static_baseline(upd_idx, eid, class_id, class.kind);
        }
        self.entities_decoded += 1;
        Ok(())
    }

    #[inline]
    fn is_entity_in_pvs(&self, eid: usize, kind: ClassKind) -> bool {
        match kind {
            ClassKind::Player => eid < self.players.len() && self.players[eid].in_pvs,
            ClassKind::Medigun => {
                if !self.weapons.is_empty() {
                    self.weapons[eid].active
                } else {
                    self.mediguns[eid].is_some()
                }
            }
            ClassKind::Weapon => self.weapons[eid].active,
            ClassKind::Projectile => self.projectiles[eid].active,
            ClassKind::DynamicProp => self.dynamic_props[eid].in_pvs,
            ClassKind::Wearable => self.wearables[eid].in_pvs,
            ClassKind::ViewModel => self.viewmodels[eid].active,
            ClassKind::WearableVm => self.wearable_vms[eid].active,
            ClassKind::FlameManager => self.flame_managers[eid].active,
            ClassKind::Ragdoll => self.ragdolls.iter().any(|(id, _)| *id == eid as u16),
            ClassKind::ObjectiveResource => self.objective_resource.valid,
            ClassKind::PlayerResource
            | ClassKind::RoundTimer
            | ClassKind::TrainWatcher
            | ClassKind::GameRules
            | ClassKind::Team => self.match_hud.valid,
            _ => false,
        }
    }

    #[inline]
    fn clear_kind_state(&mut self, eid: usize, kind: ClassKind) {
        match kind {
            ClassKind::Player => {
                if eid < self.players.len() {
                    self.players[eid].in_pvs = false;
                    self.players[eid].airborne_ticks = 0;
                    self.active_players &= !(1u128 << eid);
                }
            }
            ClassKind::Medigun => {
                self.mediguns[eid] = None;
                self.active_mediguns.remove(eid);
                if !self.weapons.is_empty() {
                    self.weapons[eid].active = false;
                    self.active_weapons.remove(eid);
                }
            }
            ClassKind::Weapon => {
                self.weapons[eid].active = false;
                self.active_weapons.remove(eid);
            }
            ClassKind::Projectile => {
                self.projectiles[eid].active = false;
                self.active_projectiles.remove(eid);
            }
            ClassKind::DynamicProp => {
                self.dynamic_props[eid].in_pvs = false;
                if self.dynamic_props[eid].active {
                    self.dynamic_props[eid].active = false;
                    self.active_dynamic_props.remove(eid);
                    self.active_buildings.remove(eid);
                    self.parented_props.remove(eid);
                    self.player_parented_props.remove(eid);
                    self.dirty_props.insert(eid);
                    self.props_dirty = true;
                }
            }
            ClassKind::Wearable => {
                self.wearables[eid].in_pvs = false;
                if self.wearables[eid].active {
                    self.wearables[eid].active = false;
                    self.active_wearables.remove(eid);
                    self.active_shields.remove(eid);
                    self.wearables_dirty = true;
                }
            }
            ClassKind::ViewModel => {
                self.viewmodels[eid].active = false;
                self.active_viewmodels.remove(eid);
            }
            ClassKind::WearableVm => {
                self.wearable_vms[eid].active = false;
                self.active_wearable_vms.remove(eid);
            }
            ClassKind::RoundTimer => {
                let eid16 = eid as u16;
                if let Some(pos) = self.round_timers.iter().position(|(id, _)| *id == eid16) {
                    self.round_timers.remove(pos);
                    self.sync_round_timers_into_match_hud();
                }
            }
            ClassKind::TrainWatcher => {
                if self.train_watcher_eid == eid as u16 {
                    self.train_watcher_eid = 0;
                    self.match_hud.escort.active = false;
                    self.match_hud_dirty = true;
                } else if self.train_watcher_red_eid == eid as u16 {
                    self.train_watcher_red_eid = 0;
                    self.match_hud.escort_red.active = false;
                    self.match_hud_dirty = true;
                }
            }
            ClassKind::FlameManager => {
                self.flame_managers[eid].active = false;
                self.active_flame_managers.remove(eid);
            }
            ClassKind::Ragdoll => {
                let eid16 = eid as u16;
                if let Some(pos) = self.ragdolls.iter().position(|(id, _)| *id == eid16) {
                    self.ragdolls.swap_remove(pos);
                }
            }
            _ => {}
        }
    }

    #[inline]
    fn mark_in_pvs(&mut self, eid: usize, kind: ClassKind) {
        match kind {
            ClassKind::Player => {
                if eid < self.players.len() {
                    self.players[eid].in_pvs = true;
                    self.active_players |= 1u128 << eid;
                }
            }
            ClassKind::Medigun => {
                self.mediguns[eid].get_or_insert_with(MedigunState::default);
                self.active_mediguns.insert(eid);
                if !self.weapons.is_empty() {
                    self.weapons[eid].active = true;
                    self.active_weapons.insert(eid);
                    self.weapons[eid].weapon_hud_flags = crate::datatable::WEAPON_HUD_MEDIGUN;
                }
            }
            ClassKind::Weapon => {
                self.weapons[eid].active = true;
                self.active_weapons.insert(eid);
            }
            ClassKind::Projectile => {
                self.projectiles[eid].active = true;
                self.active_projectiles.insert(eid);
            }
            ClassKind::DynamicProp => {
                self.dynamic_props[eid].in_pvs = true;
                if !self.dynamic_props[eid].active {
                    self.dynamic_props[eid].active = true;
                    self.active_dynamic_props.insert(eid);
                    if self.dynamic_props[eid].is_building {
                        self.active_buildings.insert(eid);
                    }
                    self.dirty_props.insert(eid);
                    self.props_dirty = true;
                    let mp = self.dynamic_props[eid].move_parent;
                    if mp != 0 {
                        self.parented_props.insert(eid);
                        if (mp as usize) < self.players.len() {
                            self.player_parented_props.insert(eid);
                        }
                    }
                }
            }
            ClassKind::Wearable => {
                self.wearables[eid].in_pvs = true;
                if !self.wearables[eid].active {
                    self.wearables[eid].active = true;
                    self.active_wearables.insert(eid);
                    if is_demoman_shield_def(self.wearables[eid].item_def_index) {
                        self.active_shields.insert(eid);
                    }
                    self.wearables_dirty = true;
                }
            }
            ClassKind::ObjectiveResource => {
                self.objective_resource.valid = true;
            }
            ClassKind::ViewModel => {
                self.viewmodels[eid].active = true;
                self.active_viewmodels.insert(eid);
            }
            ClassKind::WearableVm => {
                self.wearable_vms[eid].active = true;
                self.active_wearable_vms.insert(eid);
            }
            ClassKind::FlameManager => {
                self.flame_managers[eid].active = true;
                self.active_flame_managers.insert(eid);
            }
            _ => {}
        }
    }

    #[inline]
    fn restore_static_baseline(
        &mut self,
        bl_idx: usize,
        eid: usize,
        class_id: u16,
        kind: ClassKind,
        tick: i32,
    ) -> bool {
        if kind == ClassKind::Player {
            if eid < self.players.len() {
                if let Some(bl) = self.player_baselines[bl_idx][eid] {
                    if bl.class_id == class_id {
                        let mut st = bl.state;
                        st.in_pvs = true;
                        st.last_update_tick = tick;
                        self.players[eid] = st;
                        self.active_players |= 1u128 << eid;
                        return true;
                    }
                }
            }
            return false;
        }
        if self.other_baselines[bl_idx].is_empty() {
            if kind == ClassKind::Medigun {
                if let Some(&(_, _, m)) = self.medigun_baselines[bl_idx]
                    .iter()
                    .find(|&&(e, cid, _)| e as usize == eid && cid == class_id)
                {
                    self.mediguns[eid] = Some(m);
                    self.active_mediguns.insert(eid);
                    return true;
                }
            }
            return false;
        }
        let Some(bl) = self.other_baselines[bl_idx][eid] else {
            return false;
        };
        if bl.class_id != class_id {
            return false;
        }
        match (kind, bl.payload) {
            (ClassKind::Medigun, OtherBaselinePayload::Medigun(m, mut w)) => {
                w.active = true;
                self.weapon_cosmetic_gen = self.weapon_cosmetic_gen.wrapping_add(1).max(1);
                w.cosmetic_gen = self.weapon_cosmetic_gen;
                self.mediguns[eid] = Some(m);
                self.active_mediguns.insert(eid);
                self.weapons[eid] = w;
                self.active_weapons.insert(eid);
                true
            }
            (ClassKind::Weapon, OtherBaselinePayload::Weapon(mut w)) => {
                w.active = true;
                self.weapon_cosmetic_gen = self.weapon_cosmetic_gen.wrapping_add(1).max(1);
                w.cosmetic_gen = self.weapon_cosmetic_gen;
                self.weapons[eid] = w;
                self.active_weapons.insert(eid);
                true
            }
            (ClassKind::Projectile, OtherBaselinePayload::Projectile(mut pr)) => {
                pr.active = true;
                pr.spawn_tick = tick;
                pr.spawn_origin = [0.0; 3];
                self.projectiles[eid] = pr;
                self.active_projectiles.insert(eid);
                true
            }
            (ClassKind::DynamicProp, OtherBaselinePayload::DynamicProp(mut dp)) => {
                dp.active = true;
                dp.in_pvs = true;
                if dp.move_parent != 0 {
                    self.parented_props.insert(eid);
                    if (dp.move_parent as usize) < self.players.len() {
                        self.player_parented_props.insert(eid);
                    } else {
                        self.player_parented_props.remove(eid);
                    }
                } else {
                    self.parented_props.remove(eid);
                    self.player_parented_props.remove(eid);
                }
                if dp.is_building {
                    self.active_buildings.insert(eid);
                } else {
                    self.active_buildings.remove(eid);
                }
                self.dynamic_props[eid] = dp;
                self.active_dynamic_props.insert(eid);
                self.dirty_props.insert(eid);
                true
            }
            (ClassKind::Wearable, OtherBaselinePayload::Wearable(mut wr)) => {
                wr.active = true;
                wr.in_pvs = true;
                if is_demoman_shield_def(wr.item_def_index) {
                    self.active_shields.insert(eid);
                } else {
                    self.active_shields.remove(eid);
                }
                self.wearables[eid] = wr;
                self.active_wearables.insert(eid);
                true
            }
            (ClassKind::ObjectiveResource, OtherBaselinePayload::ObjectiveResource(mut obj)) => {
                obj.valid = true;
                self.objective_resource = obj;
                self.objective_dirty = true;
                true
            }
            (ClassKind::ViewModel, OtherBaselinePayload::ViewModel(mut vm)) => {
                vm.active = true;
                vm.seq_start_tick = tick;
                vm.seq_change_tick = tick;
                self.viewmodels[eid] = vm;
                self.active_viewmodels.insert(eid);
                true
            }
            (ClassKind::WearableVm, OtherBaselinePayload::WearableVm(mut wvm)) => {
                wvm.active = true;
                self.wearable_vms[eid] = wvm;
                self.active_wearable_vms.insert(eid);
                true
            }
            (ClassKind::FlameManager, OtherBaselinePayload::FlameManager(mut fm)) => {
                fm.active = true;
                self.flame_managers[eid] = fm;
                self.active_flame_managers.insert(eid);
                true
            }
            (ClassKind::Ragdoll, OtherBaselinePayload::Ragdoll(rs)) => {
                let eid16 = eid as u16;
                if let Some((_, slot)) = self.ragdolls.iter_mut().find(|(id, _)| *id == eid16) {
                    *slot = rs;
                } else {
                    self.ragdolls.push((eid16, rs));
                }
                true
            }
            _ => false,
        }
    }

    #[inline]
    fn save_static_baseline(&mut self, upd_idx: usize, eid: usize, class_id: u16, kind: ClassKind) {
        if kind == ClassKind::Player {
            if eid < self.players.len() {
                self.player_baselines[upd_idx][eid] = Some(PlayerBaseline {
                    class_id,
                    state: self.players[eid],
                });
                self.player_bl_dirty_mask[upd_idx] |= 1u128 << eid;
            }
            return;
        }
        if self.other_baselines[upd_idx].is_empty() {
            if kind == ClassKind::Medigun {
                let m = self.mediguns[eid].unwrap_or_default();
                let eid16 = eid as u16;
                if let Some(slot) = self.medigun_baselines[upd_idx]
                    .iter_mut()
                    .find(|(e, _, _)| *e == eid16)
                {
                    *slot = (eid16, class_id, m);
                } else {
                    self.medigun_baselines[upd_idx].push((eid16, class_id, m));
                }
            }
            return;
        }
        let payload = match kind {
            ClassKind::Medigun => OtherBaselinePayload::Medigun(
                self.mediguns[eid].unwrap_or_default(),
                self.weapons[eid],
            ),
            ClassKind::Weapon => OtherBaselinePayload::Weapon(self.weapons[eid]),
            ClassKind::Projectile => OtherBaselinePayload::Projectile(self.projectiles[eid]),
            ClassKind::DynamicProp => OtherBaselinePayload::DynamicProp(self.dynamic_props[eid]),
            ClassKind::Wearable => OtherBaselinePayload::Wearable(self.wearables[eid]),
            ClassKind::ViewModel => OtherBaselinePayload::ViewModel(self.viewmodels[eid]),
            ClassKind::WearableVm => OtherBaselinePayload::WearableVm(self.wearable_vms[eid]),
            ClassKind::FlameManager => OtherBaselinePayload::FlameManager(self.flame_managers[eid]),
            ClassKind::ObjectiveResource => {
                OtherBaselinePayload::ObjectiveResource(self.objective_resource)
            }
            ClassKind::Ragdoll => {
                let eid16 = eid as u16;
                let rs = self
                    .ragdolls
                    .iter()
                    .find(|(id, _)| *id == eid16)
                    .map(|(_, r)| *r)
                    .unwrap_or_default();
                OtherBaselinePayload::Ragdoll(rs)
            }
            _ => return,
        };
        self.other_baselines[upd_idx][eid] = Some(OtherBaseline { class_id, payload });
        if !self.other_bl_dirty_bits[upd_idx].contains(eid) {
            self.other_bl_dirty_bits[upd_idx].insert(eid);
            self.other_bl_dirty[upd_idx].push(eid as u16);
        }
    }

    fn init_tracked_entity(&mut self, eid: usize, class_id: u16, kind: ClassKind, tick: i32) {
        match kind {
            ClassKind::Player => {
                if eid < self.players.len() {
                    self.players[eid] = PlayerEntityState {
                        in_pvs: true,
                        last_update_tick: tick,
                        ..PlayerEntityState::default()
                    };
                    self.active_players |= 1u128 << eid;
                }
            }
            ClassKind::Medigun => {
                self.mediguns[eid] = Some(MedigunState::default());
                self.active_mediguns.insert(eid);
                if !self.weapons.is_empty() {
                    self.weapon_cosmetic_gen = self.weapon_cosmetic_gen.wrapping_add(1).max(1);
                    self.weapons[eid] = WeaponState {
                        active: true,
                        cosmetic_gen: self.weapon_cosmetic_gen,
                        ..WeaponState::default()
                    };
                    self.active_weapons.insert(eid);
                }
            }
            ClassKind::Weapon => {
                self.weapon_cosmetic_gen = self.weapon_cosmetic_gen.wrapping_add(1).max(1);
                self.weapons[eid] = WeaponState {
                    active: true,
                    cosmetic_gen: self.weapon_cosmetic_gen,
                    ..WeaponState::default()
                };
                self.active_weapons.insert(eid);
            }
            ClassKind::Projectile => {
                self.projectiles[eid] = ProjectileState {
                    active: true,
                    class_id,
                    model_index: 0,
                    owner_entity: 0,
                    team: 0,
                    deflected: 0,
                    render_mode: 0,
                    effects: 0,
                    spawn_tick: tick,
                    spawn_origin: [0.0; 3],
                    origin: [0.0; 3],
                    angles: [0.0; 3],
                    initial_vel: [0.0; 3],
                    critical: false,
                    sim_tick: 0,
                    has_sim_tick: false,
                };
                self.active_projectiles.insert(eid);
            }
            ClassKind::DynamicProp => {
                self.dynamic_props[eid] = DynamicPropState {
                    active: true,
                    in_pvs: true,
                    ..DynamicPropState::default()
                };
                self.active_dynamic_props.insert(eid);
                self.active_buildings.remove(eid);
                self.parented_props.remove(eid);
                self.player_parented_props.remove(eid);
                self.dirty_props.insert(eid);
            }
            ClassKind::Wearable => {
                self.wearables[eid] = WearableState {
                    active: true,
                    in_pvs: true,
                    ..WearableState::default()
                };
                self.active_wearables.insert(eid);
                self.active_shields.remove(eid);
            }
            ClassKind::ObjectiveResource => {
                self.objective_resource = ObjectiveResourceState {
                    valid: true,
                    ..ObjectiveResourceState::default()
                };
                self.objective_dirty = true;
            }
            ClassKind::ViewModel => {
                self.viewmodels[eid] = ViewModelState {
                    active: true,
                    seq_start_tick: tick,
                    seq_change_tick: tick,
                    ..ViewModelState::default()
                };
                self.active_viewmodels.insert(eid);
            }
            ClassKind::WearableVm => {
                self.wearable_vms[eid] = WearableVmState {
                    active: true,
                    ..WearableVmState::default()
                };
                self.active_wearable_vms.insert(eid);
            }
            ClassKind::FlameManager => {
                self.flame_managers[eid] = FlameManagerState {
                    active: true,
                    ..FlameManagerState::default()
                };
                self.active_flame_managers.insert(eid);
            }
            ClassKind::Ragdoll => {
                let eid16 = eid as u16;
                if let Some((_, slot)) = self.ragdolls.iter_mut().find(|(id, _)| *id == eid16) {
                    *slot = RagdollState::default();
                } else {
                    self.ragdolls.push((eid16, RagdollState::default()));
                }
            }
            _ => {}
        }
    }

    fn leave_or_delete(&mut self, eid: usize, delete: bool) {
        let kind = self.slots[eid].kind;
        if delete {
            self.slots[eid].active = false;
            self.active_slots.remove(eid);
        }
        match kind {
            ClassKind::Player => {
                if eid < self.players.len() {
                    self.players[eid].in_pvs = false;
                    self.players[eid].airborne_ticks = 0;
                    self.active_players &= !(1u128 << eid);
                }
            }
            ClassKind::Medigun => {
                if delete {
                    self.mediguns[eid] = None;
                    self.active_mediguns.remove(eid);
                    if !self.weapons.is_empty() {
                        self.weapons[eid].active = false;
                        self.active_weapons.remove(eid);
                    }
                }
            }
            ClassKind::Weapon => {
                if delete {
                    self.weapons[eid].active = false;
                    self.active_weapons.remove(eid);
                }
            }
            ClassKind::Projectile => {
                self.projectiles[eid].active = false;
                self.active_projectiles.remove(eid);
            }
            ClassKind::DynamicProp => {
                self.dynamic_props[eid].in_pvs = false;
                if delete {
                    if self.dynamic_props[eid].active {
                        self.dynamic_props[eid].active = false;
                        self.active_dynamic_props.remove(eid);
                        self.active_buildings.remove(eid);
                        self.parented_props.remove(eid);
                        self.player_parented_props.remove(eid);
                        self.dirty_props.insert(eid);
                        self.props_dirty = true;
                    }
                } else if self.dynamic_props[eid].move_parent > 0
                    && (self.dynamic_props[eid].move_parent as usize) < self.players.len()
                {
                    // Player-parented dynamic prop: re-evaluate visibility when parent leaves PVS
                    self.dirty_props.insert(eid);
                    self.props_dirty = true;
                }
            }
            ClassKind::Wearable => {
                self.wearables[eid].in_pvs = false;
                if delete {
                    self.wearables[eid].active = false;
                    self.active_wearables.remove(eid);
                    self.active_shields.remove(eid);
                    self.wearables_dirty = true;
                }
            }
            ClassKind::ObjectiveResource => {
                if delete {
                    self.objective_resource.valid = false;
                }
            }
            ClassKind::ViewModel => {
                if delete {
                    self.viewmodels[eid].active = false;
                    self.active_viewmodels.remove(eid);
                }
            }
            ClassKind::WearableVm => {
                self.wearable_vms[eid].active = false;
                self.active_wearable_vms.remove(eid);
            }
            ClassKind::RoundTimer => {
                let eid16 = eid as u16;
                if let Some(pos) = self.round_timers.iter().position(|(id, _)| *id == eid16) {
                    self.round_timers.remove(pos);
                    self.sync_round_timers_into_match_hud();
                }
            }
            ClassKind::TrainWatcher => {
                if self.train_watcher_eid == eid as u16 {
                    self.train_watcher_eid = 0;
                    self.match_hud.escort.active = false;
                    self.match_hud_dirty = true;
                } else if self.train_watcher_red_eid == eid as u16 {
                    self.train_watcher_red_eid = 0;
                    self.match_hud.escort_red.active = false;
                    self.match_hud_dirty = true;
                }
            }
            ClassKind::FlameManager => {
                self.flame_managers[eid].active = false;
                self.active_flame_managers.remove(eid);
            }
            ClassKind::Ragdoll => {
                let eid16 = eid as u16;
                if let Some(pos) = self.ragdolls.iter().position(|(id, _)| *id == eid16) {
                    self.ragdolls.swap_remove(pos);
                }
            }
            _ => {}
        }
    }

    #[inline(always)]
    fn decode_entity_props(
        &mut self,
        eid: usize,
        class: &CompiledClass,
        tick: i32,
        r: &mut BitReader<'_>,
    ) -> Result<(), DemoError> {
        match class.kind {
            ClassKind::Player => self.decode_player_prop_list(eid, class, tick, r),
            ClassKind::Weapon => self.decode_weapon_prop_list(eid, class, tick, false, r),
            ClassKind::DynamicProp => self.decode_dynprop_prop_list(eid, class, tick, r),
            ClassKind::Projectile => self.decode_projectile_prop_list(eid, class, tick, r),
            ClassKind::Wearable => self.decode_wearable_prop_list(eid, class, tick, r),
            _ => self.decode_prop_list(eid, class, tick, false, r),
        }
    }

    /// Ultra-tight skip-only prop list loop for untracked `ClassKind::Other` entities.
    /// Copies `BitReader` into local registers so `bit_pos` / `end_bit` never spill to memory.
    #[inline]
    fn skip_prop_list(
        &mut self,
        class: &CompiledClass,
        tick: i32,
        r: &mut BitReader<'_>,
    ) -> Result<(), DemoError> {
        let mut br = *r;
        let mut prop_idx: i32 = -1;
        let fast = &class.fast_props;
        let cold = &class.props;
        let mut count = 0u64;

        while let Some(diff) = br.read_prop_index_delta()? {
            prop_idx += 1 + diff as i32;
            let idx = prop_idx as usize;
            if idx >= fast.len() {
                *r = br;
                return Err(Self::prop_oob_err(prop_idx, class, tick));
            }
            count += 1;
            fast[idx].skip_only(&mut br, cold)?;
        }
        *r = br;
        self.props_decoded += count;
        Ok(())
    }

    #[cold]
    #[inline(never)]
    fn prop_oob_err(prop_idx: i32, class: &CompiledClass, tick: i32) -> DemoError {
        DemoError::Protocol(format!(
            "prop index {prop_idx} out of bounds for {} ({} props) at tick {tick}",
            class.class_name,
            class.fast_props.len()
        ))
    }

    /// Ultra-compact L1I & uOp-cache-resident property decoder for `CTFPlayer`.
    /// Single-instantiated int/float/vec decoders keep the entire loop tiny (~2 KB) so
    /// `BitReader`, `fast`, `prop_idx`, and `count` stay in GPRs with minimal stack spills!
    #[inline(never)]
    fn decode_player_prop_list(
        &mut self,
        eid: usize,
        class: &CompiledClass,
        tick: i32,
        r: &mut BitReader<'_>,
    ) -> Result<(), DemoError> {
        if eid >= self.players.len() {
            return self.skip_prop_list(class, tick, r);
        }
        let mut br = *r;
        let mut prop_idx: i32 = -1;
        let fast = &class.fast_props;
        let tracked = &class.tracked_props;
        let cold = &class.props;
        let server_tick = self.server_tick;
        let weap_wr_mask = self.players_with_weapon_wearable;
        let p = &mut self.players[eid];
        let mut count = 0u64;
        let mut any_tracked = false;
        let mut wr_player_dirty = false;

        while let Some(diff) = br.read_prop_index_delta()? {
            prop_idx += 1 + diff as i32;
            let idx = prop_idx as usize;
            if idx >= fast.len() {
                *r = br;
                return Err(Self::prop_oob_err(prop_idx, class, tick));
            }
            let fp = fast[idx];
            count += 1;

            if fp.skip_or_need_decode(&mut br, cold)? {
                continue;
            }

            any_tracked = true;
            let hp = tracked[fp.payload()];
            match hp.decoder {
                HotDecoder::IntU(_)
                | HotDecoder::IntS(_)
                | HotDecoder::IntVarU
                | HotDecoder::IntVarS => {
                    let v = match hp.decoder {
                        HotDecoder::IntU(bits) => br.read_u32(bits as usize)? as i32,
                        HotDecoder::IntS(bits) => br.read_i32(bits as usize)?,
                        HotDecoder::IntVarU => br.read_varint32()? as i32,
                        HotDecoder::IntVarS => br.read_svarint32()?,
                        _ => unreachable!(),
                    };
                    apply_player_i32(p, hp.track, v, server_tick, eid, weap_wr_mask, &mut wr_player_dirty);
                }
                HotDecoder::Float(fd) => {
                    let v = fd.decode(&mut br)?;
                    apply_player_f32(p, hp.track, v);
                }
                HotDecoder::VectorXy { elem } => {
                    let x = elem.decode(&mut br)?;
                    let y = elem.decode(&mut br)?;
                    if matches!(hp.track, TrackSlot::OriginXY) {
                        p.origin[0] = x;
                        p.origin[1] = y;
                    }
                }
                HotDecoder::Vector { elem, is_normal } => {
                    let (v, next) = decode_vec3_cold(br, elem, is_normal)?;
                    br = next;
                    match hp.track {
                        TrackSlot::OriginVec3 => p.origin = v,
                        TrackSlot::PunchAngle => p.punch_angle = v,
                        _ => {}
                    }
                }
                HotDecoder::FallbackCold(ci) => {
                    let (_, next) = HotDecoder::decode_fallback_cold(ci, br, cold)?;
                    br = next;
                }
            }
        }
        *r = br;
        if any_tracked {
            p.last_update_tick = tick;
        }
        if wr_player_dirty {
            self.wearable_player_dirty = true;
        }
        self.props_decoded += count;
        Ok(())
    }

    /// Tiny uOp-cache-resident decoder-first property loop for `ClassKind::Weapon`.
    #[inline(never)]
    fn decode_weapon_prop_list(
        &mut self,
        eid: usize,
        class: &CompiledClass,
        tick: i32,
        record_muzzle: bool,
        r: &mut BitReader<'_>,
    ) -> Result<(), DemoError> {
        let mut br = *r;
        let mut prop_idx: i32 = -1;
        let fast = &class.fast_props;
        let tracked = &class.tracked_props;
        let cold = &class.props;
        let w = &mut self.weapons[eid];
        let mut count = 0u64;
        let mut muzzle_fired = false;
        let mut cosmetic_dirty = false;

        while let Some(diff) = br.read_prop_index_delta()? {
            prop_idx += 1 + diff as i32;
            let idx = prop_idx as usize;
            if idx >= fast.len() {
                *r = br;
                return Err(Self::prop_oob_err(prop_idx, class, tick));
            }
            let fp = fast[idx];
            count += 1;
            if fp.skip_or_need_decode(&mut br, cold)? {
                continue;
            }
            let hp = tracked[fp.payload()];
            match hp.decoder {
                HotDecoder::IntU(_)
                | HotDecoder::IntS(_)
                | HotDecoder::IntVarU
                | HotDecoder::IntVarS => {
                    let v = match hp.decoder {
                        HotDecoder::IntU(bits) => br.read_u32(bits as usize)? as i32,
                        HotDecoder::IntS(bits) => br.read_i32(bits as usize)?,
                        HotDecoder::IntVarU => br.read_varint32()? as i32,
                        HotDecoder::IntVarS => br.read_svarint32()?,
                        _ => unreachable!(),
                    };
                    apply_weapon_i32(
                        w,
                        hp.track,
                        v,
                        tick,
                        record_muzzle,
                        class.muzzle_style,
                        &mut muzzle_fired,
                        &mut cosmetic_dirty,
                    );
                }
                HotDecoder::Float(fd) => {
                    let v = fd.decode(&mut br)?;
                    match hp.track {
                        TrackSlot::ChargeBeginTime => w.charge_begin_time = v,
                        TrackSlot::SniperChargedDmg => w.sniper_charged_dmg = v.clamp(0.0, 200.0),
                        _ => {}
                    }
                }
                other => {
                    other.skip(&mut br, cold)?;
                }
            }
        }
        if cosmetic_dirty {
            self.weapon_cosmetic_gen = self.weapon_cosmetic_gen.wrapping_add(1).max(1);
            self.weapons[eid].cosmetic_gen = self.weapon_cosmetic_gen;
        }
        *r = br;
        self.props_decoded += count;
        if muzzle_fired {
            self.fired_weapons.push((eid as u16, class.muzzle_style));
        }
        Ok(())
    }

    /// Compact decoder-first property decoder for `ClassKind::DynamicProp` with per-entity dirty & parent tracking.
    #[inline(never)]
    fn decode_dynprop_prop_list(
        &mut self,
        eid: usize,
        class: &CompiledClass,
        tick: i32,
        r: &mut BitReader<'_>,
    ) -> Result<(), DemoError> {
        let mut br = *r;
        let mut prop_idx: i32 = -1;
        let fast = &class.fast_props;
        let tracked = &class.tracked_props;
        let cold = &class.props;
        let dp = &mut self.dynamic_props[eid];
        let mut count = 0u64;
        let mut changed = false;
        let mut parent_changed = false;

        while let Some(diff) = br.read_prop_index_delta()? {
            prop_idx += 1 + diff as i32;
            let idx = prop_idx as usize;
            if idx >= fast.len() {
                *r = br;
                return Err(Self::prop_oob_err(prop_idx, class, tick));
            }
            let fp = fast[idx];
            count += 1;
            if fp.skip_or_need_decode(&mut br, cold)? {
                continue;
            }
            let hp = tracked[fp.payload()];
            match hp.decoder {
                HotDecoder::IntU(_)
                | HotDecoder::IntS(_)
                | HotDecoder::IntVarU
                | HotDecoder::IntVarS => {
                    let v = match hp.decoder {
                        HotDecoder::IntU(bits) => br.read_u32(bits as usize)? as i32,
                        HotDecoder::IntS(bits) => br.read_i32(bits as usize)?,
                        HotDecoder::IntVarU => br.read_varint32()? as i32,
                        HotDecoder::IntVarS => br.read_svarint32()?,
                        _ => unreachable!(),
                    };
                    apply_dynprop_i32(dp, hp.track, v, tick, &mut changed, &mut parent_changed);
                }
                HotDecoder::Float(fd) => {
                    let v = fd.decode(&mut br)?;
                    apply_dynprop_f32(dp, hp.track, v, &mut changed);
                }
                HotDecoder::VectorXy { elem } => {
                    let x = elem.decode(&mut br)?;
                    let y = elem.decode(&mut br)?;
                    if matches!(hp.track, TrackSlot::OriginXY)
                        && (dp.origin[0] != x || dp.origin[1] != y)
                    {
                        dp.origin[0] = x;
                        dp.origin[1] = y;
                        changed = true;
                    }
                }
                HotDecoder::Vector { elem, is_normal } => {
                    let (v, next) = decode_vec3_cold(br, elem, is_normal)?;
                    br = next;
                    match hp.track {
                        TrackSlot::OriginVec3 => {
                            if dp.origin != v {
                                dp.origin = v;
                                changed = true;
                            }
                        }
                        TrackSlot::Angles => {
                            if dp.angles != v {
                                dp.angles = v;
                                changed = true;
                            }
                        }
                        _ => {}
                    }
                }
                HotDecoder::FallbackCold(ci) => {
                    let (_, next) = HotDecoder::decode_fallback_cold(ci, br, cold)?;
                    br = next;
                }
            }
        }
        *r = br;
        let is_parented = dp.active && dp.move_parent != 0;
        let mp = dp.move_parent as usize;
        if changed {
            self.props_dirty = true;
            self.dirty_props.insert(eid);
        }
        if parent_changed {
            if is_parented {
                self.parented_props.insert(eid);
                if mp < self.players.len() {
                    self.player_parented_props.insert(eid);
                } else {
                    self.player_parented_props.remove(eid);
                }
            } else {
                self.parented_props.remove(eid);
                self.player_parented_props.remove(eid);
            }
        }
        if self.dynamic_props[eid].obj_kind == 5 {
            self.sync_capture_flag_into_match_hud(eid);
        }
        self.props_decoded += count;
        Ok(())
    }

    /// Compact decoder-first property decoder for `ClassKind::Projectile`.
    #[inline(never)]
    fn decode_projectile_prop_list(
        &mut self,
        eid: usize,
        class: &CompiledClass,
        tick: i32,
        r: &mut BitReader<'_>,
    ) -> Result<(), DemoError> {
        let mut br = *r;
        let mut prop_idx: i32 = -1;
        let fast = &class.fast_props;
        let tracked = &class.tracked_props;
        let cold = &class.props;
        let server_tick = self.server_tick;
        let pr = &mut self.projectiles[eid];
        let mut count = 0u64;

        while let Some(diff) = br.read_prop_index_delta()? {
            prop_idx += 1 + diff as i32;
            let idx = prop_idx as usize;
            if idx >= fast.len() {
                *r = br;
                return Err(Self::prop_oob_err(prop_idx, class, tick));
            }
            let fp = fast[idx];
            count += 1;
            if fp.skip_or_need_decode(&mut br, cold)? {
                continue;
            }
            let hp = tracked[fp.payload()];
            match hp.decoder {
                HotDecoder::IntU(_)
                | HotDecoder::IntS(_)
                | HotDecoder::IntVarU
                | HotDecoder::IntVarS => {
                    let v = match hp.decoder {
                        HotDecoder::IntU(bits) => br.read_u32(bits as usize)? as i32,
                        HotDecoder::IntS(bits) => br.read_i32(bits as usize)?,
                        HotDecoder::IntVarU => br.read_varint32()? as i32,
                        HotDecoder::IntVarS => br.read_svarint32()?,
                        _ => unreachable!(),
                    };
                    apply_proj_i32(pr, hp.track, v, server_tick, eid);
                }
                HotDecoder::Float(fd) => {
                    let v = fd.decode(&mut br)?;
                    if matches!(hp.track, TrackSlot::OriginZ) {
                        pr.origin[2] = v;
                    }
                }
                HotDecoder::VectorXy { elem } => {
                    let x = elem.decode(&mut br)?;
                    let y = elem.decode(&mut br)?;
                    if matches!(hp.track, TrackSlot::OriginXY) {
                        pr.origin[0] = x;
                        pr.origin[1] = y;
                    }
                }
                HotDecoder::Vector { elem, is_normal } => {
                    let (v, next) = decode_vec3_cold(br, elem, is_normal)?;
                    br = next;
                    match hp.track {
                        TrackSlot::OriginVec3 => {
                            if pr.spawn_origin == [0.0; 3] {
                                pr.spawn_origin = v;
                            }
                            pr.origin = v;
                        }
                        TrackSlot::InitialVel => pr.initial_vel = v,
                        TrackSlot::Angles => pr.angles = v,
                        _ => {}
                    }
                }
                HotDecoder::FallbackCold(ci) => {
                    let (_, next) = HotDecoder::decode_fallback_cold(ci, br, cold)?;
                    br = next;
                }
            }
        }
        *r = br;
        self.props_decoded += count;
        Ok(())
    }

    /// Compact decoder-first property decoder for `ClassKind::Wearable`.
    #[inline(never)]
    fn decode_wearable_prop_list(
        &mut self,
        eid: usize,
        class: &CompiledClass,
        tick: i32,
        r: &mut BitReader<'_>,
    ) -> Result<(), DemoError> {
        let mut br = *r;
        let mut prop_idx: i32 = -1;
        let fast = &class.fast_props;
        let tracked = &class.tracked_props;
        let cold = &class.props;
        let wr = &mut self.wearables[eid];
        let mut count = 0u64;
        let mut changed = false;
        let mut item_def_changed = false;

        while let Some(diff) = br.read_prop_index_delta()? {
            prop_idx += 1 + diff as i32;
            let idx = prop_idx as usize;
            if idx >= fast.len() {
                *r = br;
                return Err(Self::prop_oob_err(prop_idx, class, tick));
            }
            let fp = fast[idx];
            count += 1;
            if fp.skip_or_need_decode(&mut br, cold)? {
                continue;
            }
            let hp = tracked[fp.payload()];
            match hp.decoder {
                HotDecoder::IntU(_)
                | HotDecoder::IntS(_)
                | HotDecoder::IntVarU
                | HotDecoder::IntVarS => {
                    let v = match hp.decoder {
                        HotDecoder::IntU(bits) => br.read_u32(bits as usize)? as i32,
                        HotDecoder::IntS(bits) => br.read_i32(bits as usize)?,
                        HotDecoder::IntVarU => br.read_varint32()? as i32,
                        HotDecoder::IntVarS => br.read_svarint32()?,
                        _ => unreachable!(),
                    };
                    apply_wearable_i32(wr, hp.track, v, &mut changed, &mut item_def_changed);
                }
                other => {
                    other.skip(&mut br, cold)?;
                }
            }
        }
        *r = br;
        if item_def_changed {
            if self.wearables[eid].active && is_demoman_shield_def(self.wearables[eid].item_def_index) {
                self.active_shields.insert(eid);
            } else {
                self.active_shields.remove(eid);
            }
        }
        if changed {
            self.wearables_dirty = true;
        }
        self.props_decoded += count;
        Ok(())
    }

    /// Decode a Source 1 entity property delta list (`ReadFieldIndex` loop) for remaining tracked
    /// classes (`Medigun`, `Projectile`, `Wearable`, `ViewModel`, `WearableVm`).
    #[inline(never)]
    fn decode_prop_list(
        &mut self,
        eid: usize,
        class: &CompiledClass,
        tick: i32,
        record_muzzle: bool,
        r: &mut BitReader<'_>,
    ) -> Result<(), DemoError> {
        let mut br = *r;
        let mut prop_idx: i32 = -1;
        let fast = &class.fast_props;
        let tracked = &class.tracked_props;
        let cold = &class.props;
        let mut count = 0u64;

        while let Some(diff) = br.read_prop_index_delta()? {
            prop_idx += 1 + diff as i32;
            let idx = prop_idx as usize;
            if idx >= fast.len() {
                *r = br;
                return Err(Self::prop_oob_err(prop_idx, class, tick));
            }
            let fp = fast[idx];
            count += 1;

            if fp.skip_or_need_decode(&mut br, cold)? {
                continue;
            }

            let hp = tracked[fp.payload()];
            let val = hp.decoder.decode(&mut br, cold)?;
            self.apply_tracked_value(eid, class.kind, hp.track, prop_idx, tick, record_muzzle, val);
        }
        *r = br;
        self.props_decoded += count;
        Ok(())
    }

    #[inline]
    fn apply_tracked_value(
        &mut self,
        eid: usize,
        kind: ClassKind,
        slot: TrackSlot,
        _prop_idx: i32,
        tick: i32,
        record_muzzle: bool,
        val: DecodedValue,
    ) {
        match kind {
            ClassKind::Player if eid < self.players.len() => {
                let p = &mut self.players[eid];
                p.last_update_tick = tick;
                match (slot, val) {
                    (TrackSlot::OriginXY, DecodedValue::Vec2([x, y])) => {
                        p.origin[0] = x;
                        p.origin[1] = y;
                    }
                    (TrackSlot::OriginZ, DecodedValue::Float(z)) => p.origin[2] = z,
                    (TrackSlot::OriginVec3, DecodedValue::Vec3(v)) => p.origin = v,
                    (TrackSlot::VelX, DecodedValue::Float(v)) => p.velocity[0] = v,
                    (TrackSlot::VelY, DecodedValue::Float(v)) => p.velocity[1] = v,
                    (TrackSlot::VelZ, DecodedValue::Float(v)) => p.velocity[2] = v,
                    (TrackSlot::Flags, DecodedValue::Int(f)) => {
                        let was_on_ground = !p.has_flags || (p.flags & FL_ONGROUND) != 0;
                        let now_on_ground = (f & FL_ONGROUND) != 0;
                        p.has_flags = true;
                        if was_on_ground && !now_on_ground {
                            p.launch_z = p.origin[2];
                            p.peak_z = p.origin[2];
                        }
                        p.flags = f;
                    }
                    (TrackSlot::Health, DecodedValue::Int(h)) => p.health = h,
                    (TrackSlot::LifeState, DecodedValue::Int(ls)) => p.life_state = ls,
                    (TrackSlot::TeamNum, DecodedValue::Int(t)) => p.team = t,
                    (TrackSlot::PlayerClass, DecodedValue::Int(c)) => p.class_id = c,
                    (TrackSlot::EyePitch, DecodedValue::Float(a)) => p.eye_pitch = a,
                    (TrackSlot::EyeYaw, DecodedValue::Float(a)) => p.eye_yaw = a,
                    (TrackSlot::ViewOffsetZ, DecodedValue::Float(z)) => {
                        if z > 8.0 && z < 128.0 {
                            p.view_offset_z = z;
                        }
                    }
                    (TrackSlot::PunchAngle, DecodedValue::Vec3(pa)) => {
                        p.punch_angle = pa;
                    }
                    (TrackSlot::ActiveWeapon, DecodedValue::Int(h)) => {
                        p.active_weapon_ehandle = h as u32;
                    }
                    (TrackSlot::Body, DecodedValue::Int(b)) => {
                        p.body = (b.max(0) as u32 & 0xFFFF) as u16;
                    }
                    (TrackSlot::PlayerCond, DecodedValue::Int(c)) => {
                        p.player_cond = c as u32;
                    }
                    (TrackSlot::PlayerCondEx, DecodedValue::Int(c)) => {
                        p.player_cond_ex = c as u32;
                    }
                    (TrackSlot::PlayerCondEx2, DecodedValue::Int(c)) => {
                        p.player_cond_ex2 = c as u32;
                    }
                    (TrackSlot::PlayerCondEx3, DecodedValue::Int(c)) => {
                        p.player_cond_ex3 = c as u32;
                    }
                    (TrackSlot::GlowEnabled, DecodedValue::Int(v)) => {
                        p.glow_enabled = v != 0;
                    }
                    (TrackSlot::ConditionBits, DecodedValue::Int(c)) => {
                        p.condition_bits = c as u32;
                    }
                    (TrackSlot::DisguiseTeam, DecodedValue::Int(v)) => {
                        p.disguise_team = v.clamp(0, 255) as u8;
                    }
                    (TrackSlot::DisguiseClass, DecodedValue::Int(v)) => {
                        p.disguise_class = v.clamp(0, 255) as u8;
                    }
                    (TrackSlot::DisguiseTargetIndex, DecodedValue::Int(v)) => {
                        p.disguise_target = v.clamp(0, 255) as u8;
                    }
                    (TrackSlot::DisguiseHealth, DecodedValue::Int(v)) => {
                        p.disguise_health = v.clamp(0, 32767) as i16;
                    }
                    (TrackSlot::SimTime, DecodedValue::Int(addt)) => {
                        if self.server_tick > 0 {
                            p.sim_tick = decode_simulation_tick(self.server_tick, eid, addt);
                            p.has_sim_tick = true;
                        }
                    }
                    (TrackSlot::Jumping, DecodedValue::Int(j)) => {
                        p.jumping = j != 0;
                    }
                    (TrackSlot::AirDash, DecodedValue::Int(ad)) => {
                        p.air_dash = ad.clamp(0, 255) as u8;
                    }
                    (TrackSlot::CarryingObject, DecodedValue::Int(co)) => {
                        p.carrying_object = co != 0;
                    }
                    (TrackSlot::ObserverMode, DecodedValue::Int(m)) => {
                        p.observer_mode = m.clamp(0, 255) as u8;
                    }
                    (TrackSlot::ObserverTarget, DecodedValue::Int(h)) => {
                        let hu = h as u32;
                        p.observer_target = if hu == 0 || hu == 0x1F_FFFF {
                            0
                        } else {
                            (hu & 0x7FF) as u16
                        };
                    }
                    (TrackSlot::ModelScale, DecodedValue::Float(s)) => {
                        if s > 0.05 && s < 20.0 {
                            p.model_scale = s;
                        }
                    }
                    (TrackSlot::PlayerAmmo(slot), DecodedValue::Int(a)) => {
                        if (slot as usize) < p.ammo.len() {
                            p.ammo[slot as usize] = a.clamp(-1, 9999) as i16;
                        }
                    }
                    (TrackSlot::CloakMeter, DecodedValue::Float(v)) => {
                        p.cloak_meter = v.clamp(0.0, 100.0);
                    }
                    (TrackSlot::InvisChangeCompleteTime, DecodedValue::Float(v)) => {
                        p.invis_change_complete_time = v;
                    }
                    (TrackSlot::ChargeMeter, DecodedValue::Float(v)) => {
                        p.charge_meter = v.clamp(0.0, 100.0);
                    }
                    (TrackSlot::EnergyDrinkMeter, DecodedValue::Float(v)) => {
                        p.energy_drink_meter = v.clamp(0.0, 100.0);
                    }
                    (TrackSlot::RageMeter, DecodedValue::Float(v)) => {
                        p.rage_meter = v.clamp(0.0, 100.0);
                    }
                    (TrackSlot::Fov, DecodedValue::Int(v)) => {
                        p.fov = v.clamp(0, 180) as u8;
                    }
                    (TrackSlot::FovStart, DecodedValue::Int(v)) => {
                        p.fov_start = v.clamp(0, 180) as u8;
                    }
                    (TrackSlot::FovTime, DecodedValue::Float(v)) => {
                        p.fov_time = v;
                    }
                    (TrackSlot::FovRate, DecodedValue::Float(v)) => {
                        p.fov_rate = v;
                    }
                    (TrackSlot::KillStreak, DecodedValue::Int(v)) => {
                        p.killstreak = v.clamp(0, 9999) as u16;
                    }
                    _ => {}
                }
            }
            ClassKind::Medigun => {
                if self.mediguns[eid].is_none() {
                    self.active_mediguns.insert(eid);
                }
                let m = self.mediguns[eid].get_or_insert_with(MedigunState::default);
                match (slot, val) {
                    (TrackSlot::ChargeLevel, DecodedValue::Float(c)) => m.charge_level = c,
                    (TrackSlot::ChargeRelease, DecodedValue::Int(b)) => m.charge_release = b != 0,
                    (TrackSlot::MedigunHealing, DecodedValue::Int(b)) => m.healing = b != 0,
                    (TrackSlot::MedigunHolstered, DecodedValue::Int(b)) => m.holstered = b != 0,
                    (TrackSlot::ItemDefIndex, DecodedValue::Int(id)) => {
                        let d = id.clamp(0, u16::MAX as i32) as u16;
                        m.item_def_index = d;
                        if let Some(w) = self.weapons.get_mut(eid) {
                            w.item_def_index = d;
                            self.weapon_cosmetic_gen = self.weapon_cosmetic_gen.wrapping_add(1).max(1);
                            w.cosmetic_gen = self.weapon_cosmetic_gen;
                        }
                    }
                    (TrackSlot::ItemIdLow, DecodedValue::Int(v)) => {
                        if let Some(w) = self.weapons.get_mut(eid) {
                            w.item_id_low = v as u32;
                            self.weapon_cosmetic_gen = self.weapon_cosmetic_gen.wrapping_add(1).max(1);
                            w.cosmetic_gen = self.weapon_cosmetic_gen;
                        }
                    }
                    (TrackSlot::ItemIdHigh, DecodedValue::Int(v)) => {
                        if let Some(w) = self.weapons.get_mut(eid) {
                            w.item_id_high = v as u32;
                            self.weapon_cosmetic_gen = self.weapon_cosmetic_gen.wrapping_add(1).max(1);
                            w.cosmetic_gen = self.weapon_cosmetic_gen;
                        }
                    }
                    (TrackSlot::OwnerEntity, DecodedValue::Int(h)) => {
                        let own = (h as u32 & 0x7FF) as u16;
                        m.owner_entity = own;
                        if let Some(w) = self.weapons.get_mut(eid) {
                            w.owner_entity = own;
                        }
                    }
                    (TrackSlot::HealingTarget, DecodedValue::Int(h)) => {
                        m.healing_target = (h as u32 & 0x7FF) as u16;
                    }
                    (TrackSlot::WorldModelIndex, DecodedValue::Int(mi)) => {
                        if let Some(w) = self.weapons.get_mut(eid) {
                            w.world_model_index = encode_model_index(mi);
                        }
                    }
                    (TrackSlot::ModelIndex, DecodedValue::Int(mi)) => {
                        if let Some(w) = self.weapons.get_mut(eid) {
                            w.model_index = encode_model_index(mi);
                        }
                    }
                    (TrackSlot::WeaponClip1, DecodedValue::Int(c)) => {
                        if let Some(w) = self.weapons.get_mut(eid) {
                            w.clip1 = (c - 1).clamp(-1, 999) as i16;
                        }
                    }
                    (TrackSlot::AttrLen(list), DecodedValue::Int(len)) => {
                        if let Some(w) = self.weapons.get_mut(eid) {
                            apply_weapon_attr_len(w, list, len);
                            self.weapon_cosmetic_gen = self.weapon_cosmetic_gen.wrapping_add(1).max(1);
                            w.cosmetic_gen = self.weapon_cosmetic_gen;
                        }
                    }
                    (TrackSlot::AttrDefIndex(packed), DecodedValue::Int(def_id)) => {
                        if let Some(w) = self.weapons.get_mut(eid) {
                            apply_weapon_attr_def(w, packed, def_id);
                            self.weapon_cosmetic_gen = self.weapon_cosmetic_gen.wrapping_add(1).max(1);
                            w.cosmetic_gen = self.weapon_cosmetic_gen;
                        }
                    }
                    (TrackSlot::AttrRawVal(packed), DecodedValue::Int(raw_i)) => {
                        if let Some(w) = self.weapons.get_mut(eid) {
                            apply_weapon_attr_val(w, packed, raw_i as u32);
                            self.weapon_cosmetic_gen = self.weapon_cosmetic_gen.wrapping_add(1).max(1);
                            w.cosmetic_gen = self.weapon_cosmetic_gen;
                        }
                    }
                    _ => {}
                }
            }
            ClassKind::Weapon => {
                let w = &mut self.weapons[eid];
                match (slot, val) {
                    (TrackSlot::WorldModelIndex, DecodedValue::Int(mi)) => {
                        w.world_model_index = encode_model_index(mi);
                    }
                    (TrackSlot::ModelIndex, DecodedValue::Int(mi)) => {
                        w.model_index = encode_model_index(mi);
                    }
                    (TrackSlot::ItemDefIndex, DecodedValue::Int(id)) => {
                        w.item_def_index = id.clamp(0, u16::MAX as i32) as u16;
                        self.weapon_cosmetic_gen = self.weapon_cosmetic_gen.wrapping_add(1).max(1);
                        w.cosmetic_gen = self.weapon_cosmetic_gen;
                    }
                    (TrackSlot::ItemIdLow, DecodedValue::Int(v)) => {
                        w.item_id_low = v as u32;
                        self.weapon_cosmetic_gen = self.weapon_cosmetic_gen.wrapping_add(1).max(1);
                        w.cosmetic_gen = self.weapon_cosmetic_gen;
                    }
                    (TrackSlot::ItemIdHigh, DecodedValue::Int(v)) => {
                        w.item_id_high = v as u32;
                        self.weapon_cosmetic_gen = self.weapon_cosmetic_gen.wrapping_add(1).max(1);
                        w.cosmetic_gen = self.weapon_cosmetic_gen;
                    }
                    (TrackSlot::WeaponClip1, DecodedValue::Int(c)) => {
                        w.clip1 = (c - 1).clamp(-1, 999) as i16;
                    }
                    (TrackSlot::PrimaryAmmoType, DecodedValue::Int(a)) => {
                        w.primary_ammo_type = a.clamp(-1, 32) as i8;
                    }
                    (TrackSlot::PipebombCount, DecodedValue::Int(c)) => {
                        w.pipebomb_count = c.clamp(0, 255) as u8;
                    }
                    (TrackSlot::ChargeBeginTime, DecodedValue::Float(t)) => {
                        w.charge_begin_time = t;
                    }
                    (TrackSlot::SniperChargedDmg, DecodedValue::Float(d)) => {
                        w.sniper_charged_dmg = d.clamp(0.0, 200.0);
                    }
                    (TrackSlot::WeaponState, DecodedValue::Int(ws)) => {
                        w.weapon_state = ws.clamp(0, 255) as u8;
                    }
                    (TrackSlot::WeaponCritFire, DecodedValue::Int(cf)) => {
                        w.crit_fire = cf != 0;
                    }
                    (TrackSlot::AttrLen(list), DecodedValue::Int(len)) => {
                        apply_weapon_attr_len(w, list, len);
                        self.weapon_cosmetic_gen = self.weapon_cosmetic_gen.wrapping_add(1).max(1);
                        w.cosmetic_gen = self.weapon_cosmetic_gen;
                    }
                    (TrackSlot::AttrDefIndex(packed), DecodedValue::Int(def_id)) => {
                        apply_weapon_attr_def(w, packed, def_id);
                        self.weapon_cosmetic_gen = self.weapon_cosmetic_gen.wrapping_add(1).max(1);
                        w.cosmetic_gen = self.weapon_cosmetic_gen;
                    }
                    (TrackSlot::AttrRawVal(packed), DecodedValue::Int(raw_i)) => {
                        apply_weapon_attr_val(w, packed, raw_i as u32);
                        self.weapon_cosmetic_gen = self.weapon_cosmetic_gen.wrapping_add(1).max(1);
                        w.cosmetic_gen = self.weapon_cosmetic_gen;
                    }
                    _ => {}
                }
            }
            ClassKind::FlameManager => {
                let fm = &mut self.flame_managers[eid];
                match (slot, val) {
                    (TrackSlot::FlameIsFiring, DecodedValue::Int(v)) => {
                        fm.is_firing = v != 0;
                    }
                    (TrackSlot::FlameAttacker, DecodedValue::Int(h)) => {
                        let u = h as u32;
                        fm.attacker_entity = if u == 0 || u == 0x1F_FFFF || (u & 0x7FF) == 0x7FF {
                            0
                        } else {
                            (u & 0x7FF) as u16
                        };
                    }
                    (TrackSlot::FlameWeapon, DecodedValue::Int(h)) => {
                        let u = h as u32;
                        fm.weapon_entity = if u == 0 || u == 0x1F_FFFF || (u & 0x7FF) == 0x7FF {
                            0
                        } else {
                            (u & 0x7FF) as u16
                        };
                    }
                    _ => {}
                }
            }
            ClassKind::Ragdoll => {
                let eid16 = eid as u16;
                let idx = if let Some(p) = self.ragdolls.iter().position(|(id, _)| *id == eid16) {
                    p
                } else {
                    self.ragdolls.push((eid16, RagdollState::default()));
                    self.ragdolls.len() - 1
                };
                let rs = &mut self.ragdolls[idx].1;
                match (slot, val) {
                    (TrackSlot::RagdollOrigin, DecodedValue::Vec3(v)) => rs.origin = v,
                    (TrackSlot::RagdollForce, DecodedValue::Vec3(v)) => rs.force = v,
                    (TrackSlot::RagdollVel, DecodedValue::Vec3(v)) => rs.vel = v,
                    (TrackSlot::RagdollPlayer, DecodedValue::Int(v)) => {
                        rs.player_index = v.clamp(0, 127) as u8;
                    }
                    (TrackSlot::RagdollPlayerHandle, DecodedValue::Int(v)) => {
                        let ent = (v as u32) & 0x7FF;
                        if ent < 128 {
                            rs.player_index = ent as u8;
                        }
                    }
                    (TrackSlot::RagdollForceBone, DecodedValue::Int(v)) => {
                        rs.force_bone = v.clamp(-1, 255) as i16;
                    }
                    (TrackSlot::RagdollOnGround, DecodedValue::Int(v)) => rs.on_ground = v != 0,
                    (TrackSlot::RagdollDamageCustom, DecodedValue::Int(v)) => {
                        rs.damage_custom = v.clamp(0, 255) as u8;
                    }
                    (TrackSlot::RagdollHeadScale, DecodedValue::Float(v)) => {
                        if v.is_finite() && v > 0.05 && v < 8.0 {
                            rs.head_scale = v;
                        }
                    }
                    (TrackSlot::RagdollHandScale, DecodedValue::Float(v)) => {
                        if v.is_finite() && v > 0.05 && v < 8.0 {
                            rs.hand_scale = v;
                        }
                    }
                    (TrackSlot::TeamNum, DecodedValue::Int(v)) => {
                        rs.team = v.clamp(0, 15) as u8;
                    }
                    (TrackSlot::PlayerClass, DecodedValue::Int(v)) => {
                        rs.class_id = v.clamp(0, 15) as u8;
                    }
                    (TrackSlot::RagdollGib, DecodedValue::Int(v)) => rs.gib = v != 0,
                    (TrackSlot::RagdollBurning, DecodedValue::Int(v)) => rs.burning = v != 0,
                    (TrackSlot::RagdollGold, DecodedValue::Int(v)) => rs.gold = v != 0,
                    (TrackSlot::RagdollIce, DecodedValue::Int(v)) => rs.ice = v != 0,
                    (TrackSlot::RagdollCloaked, DecodedValue::Int(v)) => rs.cloaked = v != 0,
                    (TrackSlot::RagdollBecomeAsh, DecodedValue::Int(v)) => rs.become_ash = v != 0,
                    _ => {}
                }
            }
            ClassKind::Projectile => {
                let pr = &mut self.projectiles[eid];
                match (slot, val) {
                    (TrackSlot::OriginVec3, DecodedValue::Vec3(v)) => {
                        if pr.spawn_origin == [0.0; 3] {
                            pr.spawn_origin = v;
                        }
                        pr.origin = v;
                    }
                    (TrackSlot::OriginXY, DecodedValue::Vec2([x, y])) => {
                        pr.origin[0] = x;
                        pr.origin[1] = y;
                    }
                    (TrackSlot::OriginZ, DecodedValue::Float(z)) => {
                        pr.origin[2] = z;
                    }
                    (TrackSlot::InitialVel, DecodedValue::Vec3(v)) => pr.initial_vel = v,
                    (TrackSlot::OwnerEntity, DecodedValue::Int(h)) => {
                        pr.owner_entity = (h as u32 & 0x7FF) as u16;
                    }
                    (TrackSlot::Critical, DecodedValue::Int(c)) => pr.critical = c != 0,
                    (TrackSlot::Deflected, DecodedValue::Int(d)) => {
                        pr.deflected = d.clamp(0, 255) as u8;
                    }
                    (TrackSlot::RenderMode, DecodedValue::Int(rm)) => {
                        pr.render_mode = rm.clamp(0, 255) as u8;
                    }
                    (TrackSlot::Effects, DecodedValue::Int(ef)) => {
                        pr.effects = (ef as u32 & 0xFFFF) as u16;
                    }
                    (TrackSlot::ModelIndex, DecodedValue::Int(mi)) => {
                        pr.model_index = encode_model_index(mi);
                    }
                    (TrackSlot::Angles, DecodedValue::Vec3(a)) => pr.angles = a,
                    (TrackSlot::TeamNum, DecodedValue::Int(t)) => pr.team = t.clamp(0, 255) as u8,
                    (TrackSlot::SimTime, DecodedValue::Int(addt)) => {
                        if self.server_tick > 0 {
                            pr.sim_tick = decode_simulation_tick(self.server_tick, eid, addt);
                            pr.has_sim_tick = true;
                        }
                    }
                    _ => {}
                }
            }
            ClassKind::DynamicProp => {
                let dp = &mut self.dynamic_props[eid];
                let mut changed = false;
                match (slot, val) {
                    (TrackSlot::OriginVec3, DecodedValue::Vec3(v)) => {
                        if dp.origin != v {
                            dp.origin = v;
                            changed = true;
                        }
                    }
                    (TrackSlot::OriginXY, DecodedValue::Vec2([x, y])) => {
                        if dp.origin[0] != x || dp.origin[1] != y {
                            dp.origin[0] = x;
                            dp.origin[1] = y;
                            changed = true;
                        }
                    }
                    (TrackSlot::OriginZ, DecodedValue::Float(z)) => {
                        if dp.origin[2] != z {
                            dp.origin[2] = z;
                            changed = true;
                        }
                    }
                    (TrackSlot::Angles, DecodedValue::Vec3(a)) => {
                        if dp.angles != a {
                            dp.angles = a;
                            changed = true;
                        }
                    }
                    (TrackSlot::ModelIndex, DecodedValue::Int(mi)) => {
                        let v = encode_model_index(mi);
                        if dp.model_index != v {
                            dp.model_index = v;
                            changed = true;
                        }
                    }
                    (TrackSlot::ModelIndexOverride0, DecodedValue::Int(mi)) => {
                        let v = if mi > 0 { encode_model_index(mi) } else { 0 };
                        if dp.model_index_override0 != v {
                            dp.model_index_override0 = v;
                            changed = true;
                        }
                    }
                    (TrackSlot::Skin, DecodedValue::Int(s)) => {
                        let v = s.clamp(-128, 127) as i8;
                        if dp.skin != v {
                            dp.skin = v;
                            changed = true;
                        }
                    }
                    (TrackSlot::Body, DecodedValue::Int(b)) => {
                        let v = (b.max(0) as u32 & 0xFFFF) as u16;
                        if dp.body != v {
                            dp.body = v;
                            changed = true;
                        }
                    }
                    (TrackSlot::ModelScale, DecodedValue::Float(sc)) => {
                        if sc.is_finite() && sc > 0.05 && sc < 20.0 && dp.scale != sc {
                            dp.scale = sc;
                            changed = true;
                        }
                    }
                    (TrackSlot::RenderMode, DecodedValue::Int(rm)) => {
                        let v = rm.clamp(0, 255) as u8;
                        if dp.render_mode != v {
                            dp.render_mode = v;
                            changed = true;
                        }
                    }
                    (TrackSlot::Effects, DecodedValue::Int(ef)) => {
                        let v = (ef as u32 & 0xFFFF) as u16;
                        if dp.effects != v {
                            dp.effects = v;
                            changed = true;
                        }
                    }
                    (TrackSlot::MoveParent, DecodedValue::Int(h)) => {
                        let u = h as u32;
                        let v = if u == 0 || u == 0x1F_FFFF || (u & 0x7FF) == 0x7FF {
                            0
                        } else {
                            (u & 0x7FF) as u16
                        };
                        if dp.move_parent != v {
                            dp.move_parent = v;
                            changed = true;
                        }
                    }
                    (TrackSlot::Carried, DecodedValue::Int(b)) => {
                        let v = b != 0;
                        if dp.carried != v {
                            dp.carried = v;
                            changed = true;
                        }
                    }
                    (TrackSlot::TeamNum, DecodedValue::Int(t)) => {
                        let v = t.clamp(0, 255) as u8;
                        if dp.team != v {
                            dp.team = v;
                            changed = true;
                        }
                    }
                    (TrackSlot::Sequence, DecodedValue::Int(seq)) => {
                        let v = seq.clamp(0, 65535) as u16;
                        if dp.sequence != v {
                            dp.sequence = v;
                            dp.seq_start_tick = tick;
                            changed = true;
                        }
                    }
                    (TrackSlot::NewSeqParity, DecodedValue::Int(p)) => {
                        let v = (p as u32 & 0xFF) as u8;
                        if dp.new_seq_parity != v {
                            dp.new_seq_parity = v;
                            dp.seq_start_tick = tick;
                            changed = true;
                        }
                    }
                    (TrackSlot::PlaybackRate, DecodedValue::Float(r)) => {
                        if r.is_finite() && r.abs() <= 16.0 && dp.playback_rate != r {
                            dp.playback_rate = r;
                            changed = true;
                        }
                    }
                    (TrackSlot::ClientSideAnim, DecodedValue::Int(b)) => {
                        let v = b != 0;
                        if dp.client_side_anim != v {
                            dp.client_side_anim = v;
                            changed = true;
                        }
                    }
                    (TrackSlot::ServerCycle, DecodedValue::Float(c)) => {
                        if c.is_finite() {
                            let c = c.clamp(0.0, 1.0);
                            if (dp.cycle - c).abs() > 1e-4 {
                                dp.cycle = c;
                                changed = true;
                            }
                        }
                    }
                    (TrackSlot::PoseParam(idx), DecodedValue::Float(v)) => {
                        let i = idx as usize;
                        if i < 4 && v.is_finite() {
                            let c = v.clamp(0.0, 1.0);
                            if (dp.pose_params[i] - c).abs() > 1e-4 {
                                dp.pose_params[i] = c;
                                changed = true;
                            }
                        }
                    }
                    (TrackSlot::OverlayLen, DecodedValue::Int(n)) => {
                        let v = n.clamp(0, 15) as u8;
                        if dp.overlay_len != v {
                            dp.overlay_len = v;
                            changed = true;
                        }
                    }
                    (TrackSlot::OverlaySeq(idx), DecodedValue::Int(seq)) => {
                        let i = idx as usize;
                        if i < 4 {
                            let v = seq.clamp(0, 65535) as u16;
                            if dp.overlays[i].sequence != v {
                                dp.overlays[i].sequence = v;
                                changed = true;
                            }
                        }
                    }
                    (TrackSlot::OverlayCycle(idx), DecodedValue::Float(c)) => {
                        let i = idx as usize;
                        if i < 4 && c.is_finite() {
                            let c = c.clamp(0.0, 1.0);
                            if (dp.overlays[i].cycle - c).abs() > 1e-4 {
                                dp.overlays[i].cycle = c;
                                changed = true;
                            }
                        }
                    }
                    (TrackSlot::OverlayWeight(idx), DecodedValue::Float(w)) => {
                        let i = idx as usize;
                        if i < 4 && w.is_finite() {
                            let w = w.clamp(0.0, 1.0);
                            if (dp.overlays[i].weight - w).abs() > 1e-4 {
                                dp.overlays[i].weight = w;
                                changed = true;
                            }
                        }
                    }
                    (TrackSlot::OverlayOrder(idx), DecodedValue::Int(ord)) => {
                        let i = idx as usize;
                        if i < 4 {
                            let v = ord.clamp(0, PROP_OVERLAY_INACTIVE as i32) as u8;
                            if dp.overlays[i].order != v {
                                dp.overlays[i].order = v;
                                changed = true;
                            }
                        }
                    }
                    (TrackSlot::Health, DecodedValue::Int(v)) => {
                        dp.health = v.clamp(0, 32767) as i16;
                    }
                    (TrackSlot::MaxHealth, DecodedValue::Int(v)) => {
                        dp.max_health = v.clamp(0, 32767) as i16;
                    }
                    (TrackSlot::ObjConstructed, DecodedValue::Float(c)) if c.is_finite() => {
                        dp.constructed = c.clamp(0.0, 1.0);
                    }
                    (TrackSlot::ObjUpgradeLevel, DecodedValue::Int(v)) => {
                        dp.upgrade_level = v.clamp(1, 3) as u8;
                    }
                    (TrackSlot::ObjAmmoShells, DecodedValue::Int(v)) => {
                        dp.ammo_shells = v.clamp(0, 65535) as u16;
                    }
                    (TrackSlot::ObjAmmoRockets, DecodedValue::Int(v)) => {
                        dp.ammo_rockets = v.clamp(0, 255) as u8;
                    }
                    (TrackSlot::ObjKills, DecodedValue::Int(v)) => {
                        dp.kills = v.clamp(0, 65535) as u16;
                    }
                    (TrackSlot::ObjHasSapper, DecodedValue::Int(v)) => {
                        dp.has_sapper = v != 0;
                    }
                    (TrackSlot::ObjIsBuilding, DecodedValue::Int(v)) => {
                        dp.building_active = v != 0;
                    }
                    (TrackSlot::ObjMode, DecodedValue::Int(v)) => {
                        dp.obj_mode = v.clamp(0, 255) as u8;
                    }
                    (TrackSlot::ObjBuilder, DecodedValue::Int(h)) => {
                        let u = h as u32;
                        dp.builder_entity = if u == 0 || u == 0x1F_FFFF || (u & 0x7FF) == 0x7FF {
                            0
                        } else {
                            (u & 0x7FF) as u16
                        };
                    }
                    (TrackSlot::ObjTeleCharge, DecodedValue::Float(t)) if t.is_finite() => {
                        dp.tele_recharge_time = t;
                    }
                    (TrackSlot::ObjTeleTimesUsed, DecodedValue::Int(v)) => {
                        dp.tele_times_used = v.clamp(0, 65535) as u16;
                    }
                    (TrackSlot::ObjDispMetal, DecodedValue::Int(v)) => {
                        dp.disp_metal = v.clamp(0, 65535) as u16;
                    }
                    (TrackSlot::FlagStatus, DecodedValue::Int(v)) => {
                        dp.flag_status = v.clamp(0, 255) as u8;
                        changed = true;
                    }
                    (TrackSlot::ItemDefIndex, DecodedValue::Int(v)) => {
                        dp.item_def_index = v.clamp(0, 65535) as u16;
                    }
                    (TrackSlot::OwnerEntity, DecodedValue::Int(h)) => {
                        let u = h as u32;
                        dp.owner_entity = if u == 0 || u == 0x1F_FFFF || (u & 0x7FF) == 0x7FF {
                            0
                        } else {
                            (u & 0x7FF) as u16
                        };
                    }
                    _ => {}
                }
                if changed {
                    self.props_dirty = true;
                    self.dirty_props.insert(eid);
                    if dp.move_parent != 0 {
                        self.parented_props.insert(eid);
                    } else {
                        self.parented_props.remove(eid);
                    }
                }
                if self.dynamic_props[eid].obj_kind == 5 {
                    self.sync_capture_flag_into_match_hud(eid);
                }
            }
            ClassKind::Wearable => {
                let wr = &mut self.wearables[eid];
                let mut changed = false;
                match (slot, val) {
                    (TrackSlot::ModelIndex, DecodedValue::Int(mi)) => {
                        let v = encode_model_index(mi);
                        if wr.model_index != v {
                            wr.model_index = v;
                            changed = true;
                        }
                    }
                    (TrackSlot::Body, DecodedValue::Int(b)) => {
                        let v = b.clamp(0, u16::MAX as i32) as u16;
                        if wr.body != v {
                            wr.body = v;
                            changed = true;
                        }
                    }
                    (TrackSlot::ItemDefIndex, DecodedValue::Int(id)) => {
                        let v = id.clamp(0, u16::MAX as i32) as u16;
                        if wr.item_def_index != v {
                            wr.item_def_index = v;
                            changed = true;
                        }
                    }
                    (TrackSlot::Skin, DecodedValue::Int(s)) => {
                        let v = s.clamp(-128, 127) as i8;
                        if wr.skin != v {
                            wr.skin = v;
                            changed = true;
                        }
                    }
                    (TrackSlot::Effects, DecodedValue::Int(ef)) => {
                        let v = (ef as u32 & 0xFFFF) as u16;
                        if wr.effects != v {
                            wr.effects = v;
                            changed = true;
                        }
                    }
                    (TrackSlot::OwnerEntity, DecodedValue::Int(h)) => {
                        let u = h as u32;
                        let v = if u == 0 || u == 0x1F_FFFF || (u & 0x7FF) == 0x7FF {
                            0
                        } else {
                            (u & 0x7FF) as u16
                        };
                        if wr.owner_entity != v {
                            wr.owner_entity = v;
                            changed = true;
                        }
                    }
                    (TrackSlot::MoveParent, DecodedValue::Int(h)) => {
                        let u = h as u32;
                        let v = if u == 0 || u == 0x1F_FFFF || (u & 0x7FF) == 0x7FF {
                            0
                        } else {
                            (u & 0x7FF) as u16
                        };
                        if wr.move_parent != v {
                            wr.move_parent = v;
                            changed = true;
                        }
                    }
                    (TrackSlot::TeamNum, DecodedValue::Int(t)) => {
                        let v = t.clamp(0, 255) as u8;
                        if wr.team != v {
                            wr.team = v;
                            changed = true;
                        }
                    }
                    (TrackSlot::DisguiseWearable, DecodedValue::Int(d)) => {
                        let v = d != 0;
                        if wr.disguise_wearable != v {
                            wr.disguise_wearable = v;
                            changed = true;
                        }
                    }
                    (TrackSlot::AttrLen(list), DecodedValue::Int(len)) => {
                        apply_wearable_attr_len(wr, list, len, &mut changed);
                    }
                    (TrackSlot::AttrDefIndex(packed), DecodedValue::Int(def_id)) => {
                        apply_wearable_attr_def(wr, packed, def_id, &mut changed);
                    }
                    (TrackSlot::AttrRawVal(packed), DecodedValue::Int(raw_i)) => {
                        apply_wearable_attr_val(wr, packed, raw_i as u32, &mut changed);
                    }
                    _ => {}
                }
                if changed {
                    self.wearables_dirty = true;
                }
            }
            ClassKind::ViewModel => {
                let vm = &mut self.viewmodels[eid];
                match (slot, val) {
                    (TrackSlot::ModelIndex, DecodedValue::Int(mi)) => {
                        vm.model_index = encode_model_index(mi);
                    }
                    (TrackSlot::Skin, DecodedValue::Int(s)) => {
                        vm.skin = s.clamp(-128, 127) as i8;
                    }
                    (TrackSlot::Sequence, DecodedValue::Int(seq)) => {
                        let s = seq.clamp(0, 65535) as u16;
                        if s != vm.sequence {
                            vm.sequence = s;
                            vm.seq_start_tick = tick;
                            vm.seq_change_tick = tick;
                        }
                    }
                    (TrackSlot::PlaybackRate, DecodedValue::Float(r)) => {
                        if r.is_finite() && r > 0.01 && r < 8.0 {
                            vm.playback_rate = r;
                        }
                    }
                    (TrackSlot::Effects, DecodedValue::Int(ef)) => {
                        vm.effects = (ef as u32 & 0xFFFF) as u16;
                    }
                    (TrackSlot::NewSeqParity, DecodedValue::Int(p)) => {
                        let pv = (p as u32 & 0xFF) as u8;
                        if pv != vm.new_seq_parity {
                            vm.new_seq_parity = pv;
                            vm.seq_start_tick = tick;
                        }
                    }
                    (TrackSlot::AnimParity, DecodedValue::Int(p)) => {
                        let pv = (p as u32 & 0xFF) as u8;
                        if pv != vm.anim_parity {
                            vm.anim_parity = pv;
                            vm.seq_start_tick = tick;
                        }
                    }
                    (TrackSlot::MuzzleFlashParity, DecodedValue::Int(p)) => {
                        let pv = (p as u32 & 0xFF) as u8;
                        if pv != vm.muzzle_parity {
                            vm.muzzle_parity = pv;
                            if record_muzzle {
                                vm.last_muzzle_tick = tick;
                            }
                        }
                    }
                    (TrackSlot::ViewModelIndex, DecodedValue::Int(idx)) => {
                        vm.vm_index = idx.clamp(0, 255) as u8;
                    }
                    (TrackSlot::ViewModelWeapon, DecodedValue::Int(h)) => {
                        vm.weapon_ehandle = h as u32;
                    }
                    (TrackSlot::OwnerEntity, DecodedValue::Int(h)) => {
                        let u = h as u32;
                        vm.owner_entity = if u == 0 || u == 0x1F_FFFF || (u & 0x7FF) == 0x7FF {
                            0
                        } else {
                            (u & 0x7FF) as u16
                        };
                    }
                    _ => {}
                }
            }
            ClassKind::WearableVm => {
                let wvm = &mut self.wearable_vms[eid];
                match (slot, val) {
                    (TrackSlot::ModelIndex, DecodedValue::Int(mi)) => {
                        wvm.model_index = encode_model_index(mi);
                    }
                    (TrackSlot::Skin, DecodedValue::Int(s)) => {
                        wvm.skin = s.clamp(-128, 127) as i8;
                    }
                    (TrackSlot::Effects, DecodedValue::Int(ef)) => {
                        wvm.effects = (ef as u32 & 0xFFFF) as u16;
                    }
                    (TrackSlot::OwnerEntity, DecodedValue::Int(h)) => {
                        let u = h as u32;
                        wvm.owner_entity = if u == 0 || u == 0x1F_FFFF || (u & 0x7FF) == 0x7FF {
                            0
                        } else {
                            (u & 0x7FF) as u16
                        };
                    }
                    (TrackSlot::MoveParent, DecodedValue::Int(h)) => {
                        let u = h as u32;
                        wvm.move_parent = if u == 0 || u == 0x1F_FFFF || (u & 0x7FF) == 0x7FF {
                            0
                        } else {
                            (u & 0x7FF) as u16
                        };
                    }
                    _ => {}
                }
            }
            ClassKind::ObjectiveResource => {
                let obj = &mut self.objective_resource;
                obj.valid = true;
                match (slot, val) {
                    (TrackSlot::ObjNumControlPoints, DecodedValue::Int(n)) => {
                        let v = n.clamp(0, 8) as u8;
                        if obj.num_control_points != v {
                            obj.num_control_points = v;
                            self.objective_dirty = true;
                        }
                    }
                    (TrackSlot::ObjCpOwner(cp_idx), DecodedValue::Int(team)) => {
                        let idx = cp_idx as usize;
                        let v = team.clamp(0, 255) as u8;
                        if idx < 8 && obj.owner[idx] != v {
                            obj.owner[idx] = v;
                            self.objective_dirty = true;
                        }
                    }
                    (TrackSlot::ObjCpCappingTeam(cp_idx), DecodedValue::Int(team)) => {
                        let idx = cp_idx as usize;
                        let v = team.clamp(0, 255) as u8;
                        if idx < 8 && obj.capping_team[idx] != v {
                            obj.capping_team[idx] = v;
                            self.objective_dirty = true;
                        }
                    }
                    (TrackSlot::ObjCpLocked(cp_idx), DecodedValue::Int(locked)) => {
                        if cp_idx < 8 {
                            let mask = 1u8 << cp_idx;
                            let next = if locked != 0 {
                                obj.cp_locked | mask
                            } else {
                                obj.cp_locked & !mask
                            };
                            if obj.cp_locked != next {
                                obj.cp_locked = next;
                                self.objective_dirty = true;
                            }
                        }
                    }
                    (TrackSlot::ObjCpVisible(cp_idx), DecodedValue::Int(vis)) => {
                        if cp_idx < 8 {
                            let mask = 1u8 << cp_idx;
                            let next = if vis != 0 {
                                obj.cp_visible | mask
                            } else {
                                obj.cp_visible & !mask
                            };
                            if obj.cp_visible != next {
                                obj.cp_visible = next;
                                self.objective_dirty = true;
                            }
                        }
                    }
                    (TrackSlot::ObjCpInMiniRound(cp_idx), DecodedValue::Int(in_mr)) => {
                        if cp_idx < 8 {
                            let mask = 1u8 << cp_idx;
                            let next = if in_mr != 0 {
                                obj.cp_in_mini_round | mask
                            } else {
                                obj.cp_in_mini_round & !mask
                            };
                            if obj.cp_in_mini_round != next {
                                obj.cp_in_mini_round = next;
                                self.objective_dirty = true;
                            }
                        }
                    }
                    (TrackSlot::ObjCpPathDistance(cp_idx), DecodedValue::Float(dist)) => {
                        let idx = cp_idx as usize;
                        if idx < 8 && (obj.path_distance[idx] - dist).abs() > 1e-4 {
                            obj.path_distance[idx] = dist;
                            self.objective_dirty = true;
                        }
                    }
                    (TrackSlot::ObjCpLazyCapPerc(cp_idx), DecodedValue::Float(perc)) => {
                        let idx = cp_idx as usize;
                        let clamped = perc.clamp(0.0, 1.0);
                        if idx < 8 && (obj.lazy_cap_perc[idx] - clamped).abs() > 1e-3 {
                            obj.lazy_cap_perc[idx] = clamped;
                            self.objective_dirty = true;
                        }
                    }
                    (TrackSlot::ObjCpBlocked(cp_idx), DecodedValue::Int(blk)) => {
                        if cp_idx < 8 {
                            let mask = 1u8 << cp_idx;
                            let next = if blk != 0 {
                                obj.cp_blocked | mask
                            } else {
                                obj.cp_blocked & !mask
                            };
                            if obj.cp_blocked != next {
                                obj.cp_blocked = next;
                                self.objective_dirty = true;
                            }
                        }
                    }
                    (TrackSlot::ObjCpTeamMembers(flat_idx), DecodedValue::Int(cnt)) => {
                        let team_idx = ((flat_idx - 16) / 8) as usize;
                        let cp_idx = ((flat_idx - 16) % 8) as usize;
                        if team_idx < 2 && cp_idx < 8 {
                            let v = cnt.clamp(0, 255) as u8;
                            if obj.num_team_members[team_idx][cp_idx] != v {
                                obj.num_team_members[team_idx][cp_idx] = v;
                                self.objective_dirty = true;
                            }
                        }
                    }
                    (TrackSlot::ObjCpTeamIcon(flat_idx), DecodedValue::Int(icon_i)) => {
                        let (team_slot, cp_idx) = if flat_idx < 8 {
                            (0usize, flat_idx as usize)
                        } else if flat_idx < 24 {
                            (1usize, (flat_idx - 16) as usize)
                        } else {
                            (2usize, (flat_idx - 24) as usize)
                        };
                        if cp_idx < 8 {
                            let v = icon_i.clamp(0, 65535) as u16;
                            if obj.team_icons[team_slot][cp_idx] != v {
                                obj.team_icons[team_slot][cp_idx] = v;
                                self.objective_dirty = true;
                            }
                        }
                    }
                    (TrackSlot::ObjCpTeamOverlay(flat_idx), DecodedValue::Int(ov_i)) => {
                        let (team_slot, cp_idx) = if flat_idx < 8 {
                            (0usize, flat_idx as usize)
                        } else if flat_idx < 24 {
                            (1usize, (flat_idx - 16) as usize)
                        } else {
                            (2usize, (flat_idx - 24) as usize)
                        };
                        if cp_idx < 8 {
                            let v = ov_i.clamp(0, 65535) as u16;
                            if obj.team_overlays[team_slot][cp_idx] != v {
                                obj.team_overlays[team_slot][cp_idx] = v;
                                self.objective_dirty = true;
                            }
                        }
                    }
                    (TrackSlot::ObjCpUnlockTime(cp_idx), DecodedValue::Float(t)) => {
                        let idx = cp_idx as usize;
                        if idx < 8 && (obj.unlock_times[idx] - t).abs() > 0.05 {
                            obj.unlock_times[idx] = t;
                            self.objective_dirty = true;
                        }
                    }
                    (TrackSlot::ObjCpTimerTime(cp_idx), DecodedValue::Float(t)) => {
                        let idx = cp_idx as usize;
                        if idx < 8 && (obj.cp_timer_times[idx] - t).abs() > 0.05 {
                            obj.cp_timer_times[idx] = t;
                            self.objective_dirty = true;
                        }
                    }
                    (TrackSlot::ObjCapLayoutInHud, DecodedValue::Str(buf, len)) => {
                        if obj.cap_layout != buf || obj.cap_layout_len != len {
                            obj.cap_layout = buf;
                            obj.cap_layout_len = len;
                            self.objective_dirty = true;
                        }
                    }
                    (TrackSlot::ObjCustomPosX, DecodedValue::Float(x)) => {
                        if (obj.custom_pos_x - x).abs() > 1e-4 {
                            obj.custom_pos_x = x;
                            self.objective_dirty = true;
                        }
                    }
                    (TrackSlot::ObjCustomPosY, DecodedValue::Float(y)) => {
                        if (obj.custom_pos_y - y).abs() > 1e-4 {
                            obj.custom_pos_y = y;
                            self.objective_dirty = true;
                        }
                    }
                    (TrackSlot::ObjTeamCanCap(flat_idx), DecodedValue::Int(can_cap)) => {
                        let team_idx = ((flat_idx - 16) / 8) as usize;
                        let cp_idx = (flat_idx - 16) % 8;
                        if team_idx < 2 && cp_idx < 8 {
                            if !obj.team_can_cap_valid {
                                obj.team_can_cap = [0, 0];
                                obj.team_can_cap_valid = true;
                            }
                            let mask = 1u8 << cp_idx;
                            let next = if can_cap != 0 {
                                obj.team_can_cap[team_idx] | mask
                            } else {
                                obj.team_can_cap[team_idx] & !mask
                            };
                            if obj.team_can_cap[team_idx] != next {
                                obj.team_can_cap[team_idx] = next;
                                self.objective_dirty = true;
                            }
                        }
                    }
                    (TrackSlot::ObjPrevPoint(flat_idx), DecodedValue::Int(prev)) => {
                        let rel = (flat_idx - 48) as usize;
                        let team_idx = rel / 24;
                        let rem = rel % 24;
                        let cp_idx = rem / 3;
                        let k = rem % 3;
                        if team_idx < 2 && cp_idx < 8 && k < 3 {
                            let v = prev.clamp(-1, 7) as i8;
                            if obj.prev_points[team_idx][cp_idx][k] != v {
                                obj.prev_points[team_idx][cp_idx][k] = v;
                                self.objective_dirty = true;
                            }
                        }
                    }
                    _ => {}
                }
            }
            ClassKind::PlayerResource => {
                let mh = &mut self.match_hud;
                mh.valid = true;
                match (slot, val) {
                    (TrackSlot::PrConnected(idx), DecodedValue::Int(c)) if idx < 64 => {
                        let bit = 1u64 << idx;
                        let next = if c != 0 {
                            mh.pr_connected_mask | bit
                        } else {
                            mh.pr_connected_mask & !bit
                        };
                        if mh.pr_connected_mask != next {
                            mh.pr_connected_mask = next;
                            self.match_hud_dirty = true;
                        }
                    }
                    (TrackSlot::PrTeam(idx), DecodedValue::Int(t)) if (idx as usize) < 34 => {
                        let v = t.clamp(0, 255) as u8;
                        if mh.pr_team[idx as usize] != v {
                            mh.pr_team[idx as usize] = v;
                            self.match_hud_dirty = true;
                        }
                    }
                    (TrackSlot::PrAlive(idx), DecodedValue::Int(a)) if idx < 64 => {
                        let bit = 1u64 << idx;
                        let next = if a != 0 {
                            mh.pr_alive_mask | bit
                        } else {
                            mh.pr_alive_mask & !bit
                        };
                        if mh.pr_alive_mask != next {
                            mh.pr_alive_mask = next;
                            self.match_hud_dirty = true;
                        }
                    }
                    (TrackSlot::PrClass(idx), DecodedValue::Int(c)) if (idx as usize) < 34 => {
                        let v = c.clamp(0, 255) as u8;
                        if mh.pr_class[idx as usize] != v {
                            mh.pr_class[idx as usize] = v;
                            self.match_hud_dirty = true;
                        }
                    }
                    (TrackSlot::PrHealth(idx), DecodedValue::Int(h)) if (idx as usize) < 34 => {
                        let v = h.clamp(0, 32767) as i16;
                        if mh.pr_health[idx as usize] != v {
                            mh.pr_health[idx as usize] = v;
                            self.match_hud_dirty = true;
                        }
                    }
                    (TrackSlot::PrMaxHealth(idx), DecodedValue::Int(h)) if (idx as usize) < 34 => {
                        let v = h.clamp(0, 32767) as i16;
                        if mh.pr_max_health[idx as usize] != v {
                            mh.pr_max_health[idx as usize] = v;
                            self.match_hud_dirty = true;
                        }
                    }
                    (TrackSlot::PrRespawnTime(idx), DecodedValue::Float(rt))
                        if (idx as usize) < 34 =>
                    {
                        if (mh.pr_respawn_time[idx as usize] - rt).abs() > 0.2 {
                            mh.pr_respawn_time[idx as usize] = rt;
                            self.match_hud_dirty = true;
                        }
                    }
                    (TrackSlot::PrScore(idx), DecodedValue::Int(s)) if (idx as usize) < 34 => {
                        let v = s.clamp(-32768, 32767) as i16;
                        if mh.pr_score[idx as usize] != v {
                            mh.pr_score[idx as usize] = v;
                            self.match_hud_dirty = true;
                        }
                    }
                    (TrackSlot::PrStreaks(idx), DecodedValue::Int(s)) if (idx as usize) < 34 => {
                        let v = s.clamp(0, 9999) as u16;
                        if mh.pr_streaks[idx as usize] != v {
                            mh.pr_streaks[idx as usize] = v;
                            self.match_hud_dirty = true;
                        }
                    }
                    _ => {}
                }
            }
            ClassKind::RoundTimer => {
                let eid16 = eid as u16;
                let rt = if let Some((_, existing)) =
                    self.round_timers.iter_mut().find(|(id, _)| *id == eid16)
                {
                    existing
                } else {
                    self.round_timers.push((
                        eid16,
                        RoundTimerState {
                            active: true,
                            ..Default::default()
                        },
                    ));
                    &mut self.round_timers.last_mut().unwrap().1
                };
                rt.active = true;
                match (slot, val) {
                    (TrackSlot::TimerEndTime, DecodedValue::Float(v)) => rt.end_time = v,
                    (TrackSlot::TimerRemaining, DecodedValue::Float(v)) => rt.time_remaining = v,
                    (TrackSlot::TimerMaxLength, DecodedValue::Int(v)) => {
                        rt.max_length = v.clamp(0, 32767) as i16;
                    }
                    (TrackSlot::TimerPaused, DecodedValue::Int(v)) => rt.paused = v != 0,
                    (TrackSlot::TimerIsDisabled, DecodedValue::Int(v)) => rt.is_disabled = v != 0,
                    (TrackSlot::TimerInSetup, DecodedValue::Int(v)) => rt.in_setup = v != 0,
                    (TrackSlot::TimerShowInHud, DecodedValue::Int(v)) => rt.show_in_hud = v != 0,
                    (TrackSlot::TimerState, DecodedValue::Int(v)) => {
                        rt.state = v.clamp(0, 255) as u8;
                        // `RT_STATE_SETUP == 0` in `teamplay_round_timer.h`!
                        rt.in_setup = rt.state == 0;
                    }
                    _ => {}
                }
                self.sync_round_timers_into_match_hud();
            }
            ClassKind::TrainWatcher => {
                // Multi-stage payload maps can have multiple `CTeamTrainWatcher` entities;
                // switch active watcher if a different watcher reports live progress or cappers!
                let switch_to_this = self.train_watcher_eid == 0
                    || self.train_watcher_eid == eid as u16
                    || matches!(
                        (slot, &val),
                        (TrackSlot::TrainProgress, DecodedValue::Float(p)) if *p > 0.001
                    )
                    || matches!(
                        (slot, &val),
                        (TrackSlot::TrainNumCappers, DecodedValue::Int(n)) if *n > 0
                    );
                if switch_to_this {
                    self.train_watcher_eid = eid as u16;
                    let esc = &mut self.match_hud.escort;
                    esc.active = true;
                    self.match_hud.valid = true;
                    match (slot, val) {
                        (TrackSlot::TrainProgress, DecodedValue::Float(p)) => {
                            esc.progress = p.clamp(0.0, 1.0);
                        }
                        (TrackSlot::TrainSpeedLevel, DecodedValue::Int(s)) => {
                            esc.speed_level = s.clamp(-128, 127) as i8;
                        }
                        (TrackSlot::TrainNumCappers, DecodedValue::Int(n)) => {
                            esc.num_cappers = n.clamp(0, 255) as u8;
                        }
                        (TrackSlot::TrainRecedeTime, DecodedValue::Float(t)) => {
                            esc.recede_time = t;
                        }
                        (TrackSlot::TrainGlowEnt, DecodedValue::Int(h)) => {
                            let u = h as u32;
                            esc.glow_ent = if u == 0 || u == 0x1F_FFFF || (u & 0x7FF) == 0x7FF {
                                0
                            } else {
                                (u & 0x7FF) as u16
                            };
                        }
                        (TrackSlot::TeamNum, DecodedValue::Int(t)) => {
                            esc.team = t.clamp(0, 255) as u8;
                        }
                        _ => {}
                    }
                    self.match_hud_dirty = true;
                }
            }
            ClassKind::Team => {
                let eid16 = eid as u16;
                let entry = if let Some(e) = self.team_entities.iter_mut().find(|e| e.0 == eid16) {
                    e
                } else {
                    self.team_entities.push((eid16, 0, 0));
                    self.team_entities.last_mut().unwrap()
                };
                match (slot, val) {
                    (TrackSlot::TeamNum, DecodedValue::Int(t)) => {
                        entry.1 = t.clamp(0, 255) as u8;
                    }
                    (TrackSlot::TeamScore, DecodedValue::Int(s)) => {
                        entry.2 = s.clamp(-32768, 32767) as i16;
                    }
                    _ => {}
                }
                let (tnum, sc) = (entry.1, entry.2);
                if tnum == 2 && self.match_hud.red_score != sc {
                    self.match_hud.red_score = sc;
                    self.match_hud.valid = true;
                    self.match_hud_dirty = true;
                } else if tnum == 3 && self.match_hud.blu_score != sc {
                    self.match_hud.blu_score = sc;
                    self.match_hud.valid = true;
                    self.match_hud_dirty = true;
                }
            }
            ClassKind::GameRules => {
                self.match_hud.valid = true;
                match (slot, val) {
                    (TrackSlot::GrPlayingKoth, DecodedValue::Int(v)) => {
                        self.match_hud.is_koth = v != 0;
                    }
                    (TrackSlot::GrRedKothTimer, DecodedValue::Int(h)) => {
                        let u = h as u32;
                        self.red_koth_timer_eid =
                            if u == 0 || u == 0x1F_FFFF || (u & 0x7FF) == 0x7FF {
                                0
                            } else {
                                (u & 0x7FF) as u16
                            };
                    }
                    (TrackSlot::GrBlueKothTimer, DecodedValue::Int(h)) => {
                        let u = h as u32;
                        self.blu_koth_timer_eid =
                            if u == 0 || u == 0x1F_FFFF || (u & 0x7FF) == 0x7FF {
                                0
                            } else {
                                (u & 0x7FF) as u16
                            };
                    }
                    (TrackSlot::GrInSetup, DecodedValue::Int(v)) => {
                        self.match_hud.in_setup = v != 0;
                    }
                    (TrackSlot::GrInOvertime, DecodedValue::Int(v)) => {
                        self.match_hud.in_overtime = v != 0;
                    }
                    (TrackSlot::GrRoundState, DecodedValue::Int(v)) => {
                        self.match_hud.round_state = v.clamp(0, 255) as u8;
                    }
                    (TrackSlot::GrMatchGroupType, DecodedValue::Int(v)) => {
                        self.match_hud.match_group_type = v.clamp(-128, 127) as i8;
                    }
                    (TrackSlot::GrMapResetTime, DecodedValue::Float(t)) => {
                        self.match_hud.map_reset_time = t;
                    }
                    _ => {}
                }
                self.sync_round_timers_into_match_hud();
            }
            _ => {}
        }
    }

    fn sync_round_timers_into_match_hud(&mut self) {
        self.match_hud.valid = true;
        if self.red_koth_timer_eid != 0 {
            if let Some((_, rt)) = self
                .round_timers
                .iter()
                .find(|(id, _)| *id == self.red_koth_timer_eid)
            {
                self.match_hud.red_koth_timer = *rt;
            }
        }
        if self.blu_koth_timer_eid != 0 {
            if let Some((_, rt)) = self
                .round_timers
                .iter()
                .find(|(id, _)| *id == self.blu_koth_timer_eid)
            {
                self.match_hud.blu_koth_timer = *rt;
            }
        }
        if let Some((_, rt)) = self
            .round_timers
            .iter()
            .find(|(id, t)| {
                t.active
                    && !t.is_disabled
                    && t.show_in_hud
                    && *id != self.red_koth_timer_eid
                    && *id != self.blu_koth_timer_eid
            })
            .or_else(|| {
                self.round_timers.iter().find(|(id, t)| {
                    t.active
                        && !t.is_disabled
                        && *id != self.red_koth_timer_eid
                        && *id != self.blu_koth_timer_eid
                })
            })
            .or_else(|| {
                self.round_timers.iter().find(|(id, t)| {
                    t.active && *id != self.red_koth_timer_eid && *id != self.blu_koth_timer_eid
                })
            })
        {
            self.match_hud.main_timer = *rt;
        }
        self.match_hud_dirty = true;
    }

    /// Snapshot live POV HUD telemetry (reserve ammo, metal, meters, stickies, max HP).
    pub fn snapshot_pov_hud(&mut self, pov_eid: usize, tick: i32, tick_interval: f32) -> PovHudSnapshot {
        let mut out = PovHudSnapshot {
            reserve_ammo: -1,
            active_ammo_type: -1,
            ..Default::default()
        };
        if pov_eid == 0 || pov_eid >= self.players.len() {
            return out;
        }
        let p = &self.players[pov_eid];
        out.metal = p.ammo[3].max(0) as u16;
        out.cloak_pct = p.cloak_meter.round().clamp(0.0, 100.0) as u8;
        let max_eff = p.charge_meter.max(p.energy_drink_meter).max(p.rage_meter);
        out.effect_meter_pct = max_eff.round().clamp(0.0, 100.0) as u8;
        if pov_eid < self.match_hud.pr_max_health.len() && self.match_hud.pr_max_health[pov_eid] > 0 {
            out.max_health = self.match_hud.pr_max_health[pov_eid];
        }
        out.disguise_team = p.disguise_team;
        out.disguise_class = p.disguise_class;
        out.disguise_target = p.disguise_target;
        out.disguise_health = p.disguise_health;

        // Snapshot POV Engineer buildings (`[0]=Sentry, [1]=Dispenser, [2]=TeleEntrance, [3]=TeleExit`)!
        if p.class_id == 9 {
            for beid in self.active_buildings.iter_ones() {
                let dp = &self.dynamic_props[beid];
                if !dp.active || !dp.is_building {
                    continue;
                }
                if dp.builder_entity as usize != pov_eid {
                    continue;
                }
                let slot = match dp.obj_kind {
                    1 => 0, // Sentry
                    2 => 1, // Dispenser
                    3 => {
                        if dp.obj_mode == 1 { 3 } else { 2 } // Tele Entrance / Exit
                    }
                    _ => continue,
                };
                out.buildings[slot] = BuildingHudSlot {
                    active: true,
                    health: dp.health,
                    max_health: dp.max_health.max(1),
                    constructed: dp.constructed,
                    upgrade_level: dp.upgrade_level.clamp(1, 3),
                    ammo_shells: dp.ammo_shells,
                    ammo_rockets: dp.ammo_rockets,
                    kills: dp.kills,
                    has_sapper: dp.has_sapper,
                    is_building: dp.building_active,
                    tele_recharge_time: dp.tele_recharge_time,
                    tele_times_used: dp.tele_times_used,
                    disp_metal: dp.disp_metal,
                };
            }
        }

        // Exact Valve `C_BasePlayer::GetFOV()` (`c_baseplayer.cpp:2405-2432`):
        // `m_flFOVTime` is stamped in server `gpGlobals->curtime` at the local player's predicted
        // `m_nTickBase` (~2-6 ticks ahead of `net_tick` on online POV demos). Anchoring a fresh
        // future-predicted `m_flFOVTime` to `server_time` matches `GetFinalPredictedTime() - m_flFOVTime`
        // so Sniper scope zoom/unzoom begins smoothly on the exact tick `m_iFOV` changes with ZERO
        // snap-to-target-and-bounce-back jitter, while preserving instant zoom on mid-match demos!
        let cur_srv_tick = if self.server_tick > 0 {
            self.server_tick
        } else {
            tick
        };
        let server_time = cur_srv_tick as f32 * tick_interval;
        if p.fov_time > 0.0 && (p.fov_time - self.pov_last_fov_time).abs() > 1e-4 {
            self.pov_last_fov_time = p.fov_time;
            self.pov_eff_fov_time =
                if p.fov_time > server_time && (p.fov_time - server_time) <= 0.5 {
                    server_time
                } else {
                    p.fov_time
                };
        }
        let fov_t0 = if self.pov_eff_fov_time > 0.0 {
            self.pov_eff_fov_time
        } else {
            p.fov_time
        };
        if p.fov > 0 {
            let mut f_fov = p.fov as f32;
            if p.fov_start > 0 && p.fov_start != p.fov && p.fov_rate > 0.001 && fov_t0 > 0.0 {
                let elapsed = server_time - fov_t0;
                // Guard against >0.5s clock mismatch while allowing Valve's `SimpleSplineRemapValClamped`
                // to hold smoothly at `fov_start` for any slight negative prediction lead (`[-0.5s, fov_rate)`).
                if elapsed >= -0.5 && elapsed < p.fov_rate {
                    let t = (elapsed / p.fov_rate).clamp(0.0, 1.0);
                    let s = t * t * (3.0 - 2.0 * t); // SimpleSpline
                    f_fov = p.fov_start as f32 + (f_fov - p.fov_start as f32) * s;
                }
            }
            out.active_fov_43 = f_fov;
        } else if p.fov_start > 0 && p.fov_rate > 0.001 && fov_t0 > 0.0 {
            // Smooth unzoom transition when `m_iFOV` resets to `0` (`flDefaultFOV`)
            let elapsed = server_time - fov_t0;
            if elapsed >= -0.5 && elapsed < p.fov_rate {
                let t = (elapsed / p.fov_rate).clamp(0.0, 1.0);
                let s = t * t * (3.0 - 2.0 * t);
                out.active_fov_43 = p.fov_start as f32 + (90.0 - p.fov_start as f32) * s;
            }
        }
        out.killstreak_count = p.killstreak.max(
            self.match_hud
                .pr_streaks
                .get(pov_eid)
                .copied()
                .unwrap_or(0),
        );

        let wh = p.active_weapon_ehandle;
        let weid = if wh == 0 || wh == 0x1F_FFFF || (wh & 0x7FF) == 0x7FF {
            0
        } else {
            (wh & 0x7FF) as usize
        };
        if weid > 0 && weid < self.weapons.len() && self.weapons[weid].active {
            let w = &self.weapons[weid];
            out.active_ammo_type = w.primary_ammo_type;
            out.weapon_hud_flags = w.weapon_hud_flags;
            out.item_def_index = w.item_def_index;
            if w.item_def_index == 998 {
                out.weapon_hud_flags |= crate::datatable::WEAPON_HUD_VACCINATOR;
            }
            if w.primary_ammo_type >= 0 && (w.primary_ammo_type as usize) < p.ammo.len() {
                out.reserve_ammo = p.ammo[w.primary_ammo_type as usize];
            }
            if (w.weapon_hud_flags & crate::datatable::WEAPON_HUD_SNIPER_RIFLE) != 0 {
                out.charge_pct = ((w.sniper_charged_dmg / 150.0) * 100.0)
                    .round()
                    .clamp(0.0, 100.0) as u8;
            } else if w.charge_begin_time > 0.0 {
                let max_charge = if (w.weapon_hud_flags & crate::datatable::WEAPON_HUD_BOW) != 0 {
                    1.0
                } else {
                    4.0
                };
                let frac = ((server_time - w.charge_begin_time) / max_charge).clamp(0.0, 1.0);
                out.charge_pct = (frac * 100.0).round() as u8;
                out.has_active_charge = true;
            }
        }

        // O(active_weapons) scan (~20-40 slots instead of all 2,048 WeaponState = 72 KB/tick!)
        let is_demo = p.class_id == 4;
        let is_medic = p.class_id == 5;
        for eid in self.active_weapons.iter_ones() {
            let w = &self.weapons[eid];
            if w.owner_entity as usize == pov_eid {
                if w.has_killstreak_tier {
                    out.has_killstreak_weapon = true;
                }
                if is_demo && (w.weapon_hud_flags & crate::datatable::WEAPON_HUD_PIPEBOMB) != 0 {
                    out.has_pipebomb_launcher = true;
                    out.active_pipes = w.pipebomb_count;
                }
                if is_medic {
                    if let Some(m) = self.mediguns[eid] {
                        if m.healing_target > 0 && m.healing_target < 128 {
                            out.medigun_target = m.healing_target as u8;
                        }
                        if m.item_def_index == 998 {
                            out.weapon_hud_flags |= crate::datatable::WEAPON_HUD_VACCINATOR;
                        }
                    }
                }
            }
        }
        // Check if Demoman has a shield wearable equipped (O(active_shields) = 0..2 iterations!)
        if is_demo {
            for weid in self.active_shields.iter_ones() {
                let wr = &self.wearables[weid];
                if wr.active && wr.owner_entity as usize == pov_eid {
                    out.has_demoman_shield = true;
                    break;
                }
            }
        }
        // Check if any Medic is actively healing the POV player (`CSecondaryTargetID`)!
        for meid in self.active_mediguns.iter_ones() {
            if let Some(m) = self.mediguns[meid] {
                if !m.holstered && m.healing_target as usize == pov_eid && m.owner_entity > 0 && m.owner_entity < 128 {
                    out.healer_entity = m.owner_entity as u8;
                    out.healer_uber_pct = (m.charge_level * 100.0).round().clamp(0.0, 100.0) as u8;
                    out.healer_medigun_def = m.item_def_index;
                    break;
                }
            }
        }
        out
    }

    #[inline]
    fn sync_capture_flag_into_match_hud(&mut self, eid: usize) {
        let dp = &self.dynamic_props[eid];
        let slot = match dp.team {
            2 => 0usize,
            3 => 1usize,
            _ => return,
        };
        let next = CaptureFlagState {
            active: dp.active,
            team: dp.team,
            status: dp.flag_status,
            owner_entity: dp.owner_entity.min(127) as u8,
            origin: dp.origin,
        };
        if self.match_hud.flags[slot] != next {
            self.match_hud.flags[slot] = next;
            self.match_hud.valid = true;
            self.match_hud_dirty = true;
        }
    }
}

#[inline]
fn entity_angle_matrix(angles_deg: [f32; 3]) -> [[f32; 3]; 3] {
    let (sp, cp) = angles_deg[0].to_radians().sin_cos();
    let (sy, cy) = angles_deg[1].to_radians().sin_cos();
    let (sr, cr) = angles_deg[2].to_radians().sin_cos();
    let crcy = cr * cy;
    let crsy = cr * sy;
    let srcy = sr * cy;
    let srsy = sr * sy;
    [
        [cp * cy, sp * srcy - crsy, sp * crcy + srsy],
        [cp * sy, sp * srsy + crcy, sp * crsy - srcy],
        [-sp, sr * cp, cr * cp],
    ]
}

#[inline(always)]
fn is_demoman_shield_def(item_def_index: u16) -> bool {
    matches!(item_def_index, 131 | 406 | 1099 | 1144)
}

#[inline(never)]
fn decode_vec3_cold<'a>(
    mut r: BitReader<'a>,
    elem: FloatDecoder,
    is_normal: bool,
) -> Result<([f32; 3], BitReader<'a>), DemoError> {
    let x = elem.decode(&mut r)?;
    let y = elem.decode(&mut r)?;
    let z = if is_normal {
        let sign = r.read_bit()?;
        let sq = x * x + y * y;
        let z = if sq < 1.0 { (1.0 - sq).sqrt() } else { 0.0 };
        if sign { -z } else { z }
    } else {
        elem.decode(&mut r)?
    };
    Ok(([x, y, z], r))
}

#[inline]
fn apply_player_i32(
    p: &mut PlayerEntityState,
    track: TrackSlot,
    v: i32,
    server_tick: i32,
    eid: usize,
    weap_wr_mask: u128,
    wr_player_dirty: &mut bool,
) {
    match track {
        TrackSlot::Flags => {
            let was_on_ground = !p.has_flags || (p.flags & FL_ONGROUND) != 0;
            let now_on_ground = (v & FL_ONGROUND) != 0;
            p.has_flags = true;
            if was_on_ground && !now_on_ground {
                p.launch_z = p.origin[2];
                p.peak_z = p.origin[2];
            }
            p.flags = v;
        }
        TrackSlot::Health => p.health = v,
        TrackSlot::LifeState => {
            if p.life_state != v {
                p.life_state = v;
                *wr_player_dirty = true;
            }
        }
        TrackSlot::TeamNum => {
            if p.team != v {
                p.team = v;
                *wr_player_dirty = true;
            }
        }
        TrackSlot::PlayerClass => p.class_id = v,
        TrackSlot::ActiveWeapon => {
            let u = v as u32;
            if p.active_weapon_ehandle != u {
                p.active_weapon_ehandle = u;
                if weap_wr_mask != 0 && ((weap_wr_mask >> eid) & 1) != 0 {
                    *wr_player_dirty = true;
                }
            }
        }
        TrackSlot::Body => p.body = (v.max(0) as u32 & 0xFFFF) as u16,
        TrackSlot::PlayerCond => p.player_cond = v as u32,
        TrackSlot::PlayerCondEx => p.player_cond_ex = v as u32,
        TrackSlot::PlayerCondEx2 => p.player_cond_ex2 = v as u32,
        TrackSlot::PlayerCondEx3 => p.player_cond_ex3 = v as u32,
        TrackSlot::GlowEnabled => p.glow_enabled = v != 0,
        TrackSlot::ConditionBits => p.condition_bits = v as u32,
        TrackSlot::DisguiseTeam => p.disguise_team = v.clamp(0, 255) as u8,
        TrackSlot::DisguiseClass => p.disguise_class = v.clamp(0, 255) as u8,
        TrackSlot::DisguiseTargetIndex => p.disguise_target = v.clamp(0, 255) as u8,
        TrackSlot::DisguiseHealth => p.disguise_health = v.clamp(0, 32767) as i16,
        TrackSlot::SimTime => {
            if server_tick > 0 {
                p.sim_tick = decode_simulation_tick(server_tick, eid, v);
                p.has_sim_tick = true;
            }
        }
        TrackSlot::Jumping => p.jumping = v != 0,
        TrackSlot::AirDash => p.air_dash = v.clamp(0, 255) as u8,
        TrackSlot::CarryingObject => p.carrying_object = v != 0,
        TrackSlot::ObserverMode => p.observer_mode = v.clamp(0, 255) as u8,
        TrackSlot::ObserverTarget => {
            let h = v as u32;
            p.observer_target = if h == 0 || h == 0x1F_FFFF {
                0
            } else {
                (h & 0x7FF) as u16
            };
        }
        TrackSlot::PlayerAmmo(slot) => {
            let a = v.clamp(-1, 9999) as i16;
            if (slot as usize) < p.ammo.len() {
                p.ammo[slot as usize] = a;
            }
        }
        TrackSlot::Fov => p.fov = v.clamp(0, 180) as u8,
        TrackSlot::FovStart => p.fov_start = v.clamp(0, 180) as u8,
        TrackSlot::KillStreak => p.killstreak = v.clamp(0, 9999) as u16,
        _ => {}
    }
}

#[inline]
fn apply_player_f32(p: &mut PlayerEntityState, track: TrackSlot, v: f32) {
    match track {
        TrackSlot::OriginZ => p.origin[2] = v,
        TrackSlot::VelX => p.velocity[0] = v,
        TrackSlot::VelY => p.velocity[1] = v,
        TrackSlot::VelZ => p.velocity[2] = v,
        TrackSlot::EyePitch => p.eye_pitch = v,
        TrackSlot::EyeYaw => p.eye_yaw = v,
        TrackSlot::ViewOffsetZ => {
            if v > 8.0 && v < 128.0 {
                p.view_offset_z = v;
            }
        }
        TrackSlot::ModelScale => {
            if v > 0.05 && v < 20.0 {
                p.model_scale = v;
            }
        }
        TrackSlot::CloakMeter => p.cloak_meter = v.clamp(0.0, 100.0),
        TrackSlot::InvisChangeCompleteTime => p.invis_change_complete_time = v,
        TrackSlot::ChargeMeter => p.charge_meter = v.clamp(0.0, 100.0),
        TrackSlot::EnergyDrinkMeter => p.energy_drink_meter = v.clamp(0.0, 100.0),
        TrackSlot::RageMeter => p.rage_meter = v.clamp(0.0, 100.0),
        TrackSlot::FovTime => p.fov_time = v,
        TrackSlot::FovRate => p.fov_rate = v,
        _ => {}
    }
}

// Indices into `WeaponState::attr_slot` / `attr_val`:
// 0=542(style), 1=725(wear), 2=834(paintkit), 3=866(seed_lo), 4=867(seed_hi),
// 5=2025(killstreak), 6=2027(australium), 7=2053(festivized)
#[inline]
fn weapon_attr_idx(def_id: i32) -> Option<usize> {
    match def_id {
        542 => Some(0),
        725 => Some(1),
        834 => Some(2),
        866 => Some(3),
        867 => Some(4),
        2025 => Some(5),
        2027 => Some(6),
        2053 => Some(7),
        _ => None,
    }
}

#[inline]
fn decode_attr_u32_or_f32(raw: u32) -> u32 {
    if raw == 0 {
        return 0;
    }
    // TF2 `stored_as_integer` attributes store plain small integers (`< 0x0100_0000`),
    // while float attributes store IEEE-754 f32 bits (`>= 0x3800_0000`).
    if raw < 0x0100_0000 {
        raw
    } else {
        let f = f32::from_bits(raw);
        if f.is_finite() && f >= 0.0 && f <= 1_000_000.0 {
            f.round() as u32
        } else {
            raw
        }
    }
}

#[inline]
fn recompute_weapon_attrs(w: &mut WeaponState) {
    let pick = |ai: usize| -> Option<u32> {
        if w.attr_slot[1][ai] != u8::MAX {
            Some(w.attr_val[1][ai])
        } else if w.attr_slot[0][ai] != u8::MAX {
            Some(w.attr_val[0][ai])
        } else {
            None
        }
    };
    w.item_style = pick(0)
        .map(|r| decode_attr_u32_or_f32(r).min(63) as u8)
        .unwrap_or(0);
    w.paintkit_wear = pick(1)
        .map(|r| {
            let f = f32::from_bits(r);
            if f.is_finite() && f > 0.0 && f <= 1.05 {
                // Exact Valve `EconWear_ToIntCategory`: 0.2 FN(1), 0.4 MW(2), 0.6 FT(3), 0.8 WW(4), 1.0 BS(5)
                if f < 0.3 {
                    1
                } else if f < 0.5 {
                    2
                } else if f < 0.7 {
                    3
                } else if f < 0.9 {
                    4
                } else {
                    5
                }
            } else {
                0
            }
        })
        .unwrap_or(0);
    w.paintkit_id = pick(2)
        .map(|r| decode_attr_u32_or_f32(r).min(u16::MAX as u32) as u16)
        .unwrap_or(0);
    let slo = pick(3);
    let shi = pick(4);
    w.has_custom_seed = slo.is_some() && shi.is_some();
    w.custom_seed_lo = slo.unwrap_or(0);
    w.custom_seed_hi = shi.unwrap_or(0);
    w.has_killstreak_tier = [0usize, 1].iter().any(|&li| {
        if w.attr_slot[li][5] == u8::MAX {
            return false;
        }
        let raw = w.attr_val[li][5];
        let f = f32::from_bits(raw);
        (f.is_finite() && (0.5..=10.0).contains(&f)) || (1..=3).contains(&raw)
    });
    w.is_australium = [0usize, 1].iter().any(|&li| {
        w.attr_slot[li][6] != u8::MAX && decode_attr_u32_or_f32(w.attr_val[li][6]) > 0
    });
    w.is_festivized = [0usize, 1].iter().any(|&li| {
        w.attr_slot[li][7] != u8::MAX && decode_attr_u32_or_f32(w.attr_val[li][7]) > 0
    });
}

#[inline]
fn apply_weapon_attr_len(w: &mut WeaponState, list: u8, len: i32) {
    let li = (list as usize).min(1);
    let n = len.clamp(0, 255) as u8;
    let mut dirty = false;
    for ai in 0..8 {
        if w.attr_slot[li][ai] != u8::MAX && w.attr_slot[li][ai] >= n {
            w.attr_slot[li][ai] = u8::MAX;
            w.attr_val[li][ai] = 0;
            dirty = true;
        }
    }
    if dirty {
        recompute_weapon_attrs(w);
    }
}

#[inline]
fn apply_weapon_attr_def(w: &mut WeaponState, packed: u8, def_id: i32) {
    let li = ((packed >> 5) as usize).min(1);
    let slot = packed & 31;
    let mut dirty = false;
    let target = weapon_attr_idx(def_id);
    for ai in 0..8 {
        if w.attr_slot[li][ai] == slot && target != Some(ai) {
            w.attr_slot[li][ai] = u8::MAX;
            w.attr_val[li][ai] = 0;
            dirty = true;
        }
    }
    if let Some(ai) = target {
        if w.attr_slot[li][ai] != slot {
            w.attr_slot[li][ai] = slot;
            // Default to `1` for presence-flag attrs (`2025`, `2027`, `2053`) in case `m_iRawValue32`
            // wasn't re-transmitted on a delta matching the baseline value.
            if matches!(ai, 5 | 6 | 7) && w.attr_val[li][ai] == 0 {
                w.attr_val[li][ai] = 1;
            }
            dirty = true;
        }
    }
    if dirty {
        recompute_weapon_attrs(w);
    }
}

#[inline]
fn apply_weapon_attr_val(w: &mut WeaponState, packed: u8, raw: u32) {
    let li = ((packed >> 5) as usize).min(1);
    let slot = packed & 31;
    let mut dirty = false;
    for ai in 0..8 {
        if w.attr_slot[li][ai] == slot {
            w.attr_val[li][ai] = raw;
            dirty = true;
        }
    }
    if dirty {
        recompute_weapon_attrs(w);
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn apply_weapon_i32(
    w: &mut WeaponState,
    track: TrackSlot,
    v: i32,
    tick: i32,
    record_muzzle: bool,
    muzzle_style: MuzzleFlashStyle,
    muzzle_fired: &mut bool,
    cosmetic_dirty: &mut bool,
) {
    match track {
        TrackSlot::WorldModelIndex => w.world_model_index = encode_model_index(v),
        TrackSlot::ModelIndex => w.model_index = encode_model_index(v),
        TrackSlot::ItemDefIndex => {
            w.item_def_index = v.clamp(0, u16::MAX as i32) as u16;
            *cosmetic_dirty = true;
        }
        TrackSlot::ItemIdLow => {
            w.item_id_low = v as u32;
            *cosmetic_dirty = true;
        }
        TrackSlot::ItemIdHigh => {
            w.item_id_high = v as u32;
            *cosmetic_dirty = true;
        }
        TrackSlot::OwnerEntity => {
            let h = v as u32;
            w.owner_entity = if h == 0 || h == 0x1F_FFFF || (h & 0x7FF) == 0x7FF {
                0
            } else {
                (h & 0x7FF) as u16
            };
        }
        TrackSlot::WeaponClip1 => w.clip1 = (v - 1).clamp(-1, 999) as i16,
        TrackSlot::PrimaryAmmoType => w.primary_ammo_type = v.clamp(-1, 32) as i8,
        TrackSlot::PipebombCount => w.pipebomb_count = v.clamp(0, 255) as u8,
        TrackSlot::WeaponState => w.weapon_state = v.clamp(0, 255) as u8,
        TrackSlot::WeaponCritFire => w.crit_fire = v != 0,
        TrackSlot::MuzzleFlashParity => {
            let pv = (v as u32 & 0xFF) as u8;
            if pv != w.muzzle_parity {
                w.muzzle_parity = pv;
                if record_muzzle && muzzle_style != MuzzleFlashStyle::None {
                    w.last_muzzle_tick = tick;
                    *muzzle_fired = true;
                }
            }
        }
        TrackSlot::AttrLen(list) => {
            apply_weapon_attr_len(w, list, v);
            *cosmetic_dirty = true;
        }
        TrackSlot::AttrDefIndex(packed) => {
            apply_weapon_attr_def(w, packed, v);
            *cosmetic_dirty = true;
        }
        TrackSlot::AttrRawVal(packed) => {
            apply_weapon_attr_val(w, packed, v as u32);
            *cosmetic_dirty = true;
        }
        _ => {}
    }
}

#[inline]
fn apply_dynprop_i32(
    dp: &mut DynamicPropState,
    track: TrackSlot,
    v: i32,
    tick: i32,
    changed: &mut bool,
    parent_changed: &mut bool,
) {
    match track {
        TrackSlot::ModelIndex => {
            let m = encode_model_index(v);
            if dp.model_index != m {
                dp.model_index = m;
                *changed = true;
            }
        }
        TrackSlot::ModelIndexOverride0 => {
            let m = if v > 0 { encode_model_index(v) } else { 0 };
            if dp.model_index_override0 != m {
                dp.model_index_override0 = m;
                *changed = true;
            }
        }
        TrackSlot::Skin => {
            let s = v.clamp(-128, 127) as i8;
            if dp.skin != s {
                dp.skin = s;
                *changed = true;
            }
        }
        TrackSlot::Body => {
            let b = (v.max(0) as u32 & 0xFFFF) as u16;
            if dp.body != b {
                dp.body = b;
                *changed = true;
            }
        }
        TrackSlot::RenderMode => {
            let r = v.clamp(0, 255) as u8;
            if dp.render_mode != r {
                dp.render_mode = r;
                *changed = true;
            }
        }
        TrackSlot::Effects => {
            let e = (v as u32 & 0xFFFF) as u16;
            if dp.effects != e {
                dp.effects = e;
                *changed = true;
            }
        }
        TrackSlot::MoveParent => {
            let u = v as u32;
            let mp = if u == 0 || u == 0x1F_FFFF || (u & 0x7FF) == 0x7FF {
                0
            } else {
                (u & 0x7FF) as u16
            };
            if dp.move_parent != mp {
                dp.move_parent = mp;
                *changed = true;
                *parent_changed = true;
            }
        }
        TrackSlot::Carried => {
            let c = v != 0;
            if dp.carried != c {
                dp.carried = c;
                *changed = true;
            }
        }
        TrackSlot::TeamNum => {
            let t = v.clamp(0, 255) as u8;
            if dp.team != t {
                dp.team = t;
                *changed = true;
            }
        }
        TrackSlot::Sequence => {
            let s = v.clamp(0, 65535) as u16;
            if dp.sequence != s {
                dp.sequence = s;
                dp.seq_start_tick = tick;
                *changed = true;
            }
        }
        TrackSlot::NewSeqParity => {
            let p = (v as u32 & 0xFF) as u8;
            if dp.new_seq_parity != p {
                dp.new_seq_parity = p;
                dp.seq_start_tick = tick;
                *changed = true;
            }
        }
        TrackSlot::ClientSideAnim => {
            let c = v != 0;
            if dp.client_side_anim != c {
                dp.client_side_anim = c;
                *changed = true;
            }
        }
        TrackSlot::OverlayLen => {
            let l = v.clamp(0, 15) as u8;
            if dp.overlay_len != l {
                dp.overlay_len = l;
                *changed = true;
            }
        }
        TrackSlot::OverlaySeq(sidx) => {
            let s = v.clamp(0, 65535) as u16;
            let i = sidx as usize;
            if i < 4 && dp.overlays[i].sequence != s {
                dp.overlays[i].sequence = s;
                *changed = true;
            }
        }
        TrackSlot::OverlayOrder(sidx) => {
            let o = v.clamp(0, PROP_OVERLAY_INACTIVE as i32) as u8;
            let i = sidx as usize;
            if i < 4 && dp.overlays[i].order != o {
                dp.overlays[i].order = o;
                *changed = true;
            }
        }
        TrackSlot::Health => dp.health = v.clamp(0, 32767) as i16,
        TrackSlot::MaxHealth => dp.max_health = v.clamp(0, 32767) as i16,
        TrackSlot::ObjUpgradeLevel => dp.upgrade_level = v.clamp(1, 3) as u8,
        TrackSlot::ObjAmmoShells => dp.ammo_shells = v.clamp(0, 65535) as u16,
        TrackSlot::ObjAmmoRockets => dp.ammo_rockets = v.clamp(0, 255) as u8,
        TrackSlot::ObjKills => dp.kills = v.clamp(0, 65535) as u16,
        TrackSlot::ObjHasSapper => dp.has_sapper = v != 0,
        TrackSlot::ObjIsBuilding => dp.building_active = v != 0,
        TrackSlot::ObjMode => dp.obj_mode = v.clamp(0, 255) as u8,
        TrackSlot::ObjBuilder => {
            let h = v as u32;
            dp.builder_entity = if h == 0 || h == 0x1F_FFFF || (h & 0x7FF) == 0x7FF {
                0
            } else {
                (h & 0x7FF) as u16
            };
        }
        TrackSlot::ObjTeleTimesUsed => dp.tele_times_used = v.clamp(0, 65535) as u16,
        TrackSlot::ObjDispMetal => dp.disp_metal = v.clamp(0, 65535) as u16,
        TrackSlot::FlagStatus => {
            dp.flag_status = v.clamp(0, 255) as u8;
            *changed = true;
        }
        TrackSlot::ItemDefIndex => dp.item_def_index = v.clamp(0, 65535) as u16,
        TrackSlot::OwnerEntity => {
            let h = v as u32;
            dp.owner_entity = if h == 0 || h == 0x1F_FFFF || (h & 0x7FF) == 0x7FF {
                0
            } else {
                (h & 0x7FF) as u16
            };
        }
        _ => {}
    }
}

#[inline]
fn apply_dynprop_f32(dp: &mut DynamicPropState, track: TrackSlot, v: f32, changed: &mut bool) {
    match track {
        TrackSlot::OriginZ => {
            if dp.origin[2] != v {
                dp.origin[2] = v;
                *changed = true;
            }
        }
        TrackSlot::ModelScale => {
            if v.is_finite() && v > 0.05 && v < 20.0 && dp.scale != v {
                dp.scale = v;
                *changed = true;
            }
        }
        TrackSlot::PlaybackRate => {
            if v.is_finite() && v.abs() <= 16.0 && dp.playback_rate != v {
                dp.playback_rate = v;
                *changed = true;
            }
        }
        TrackSlot::ServerCycle => {
            if v.is_finite() {
                let c = v.clamp(0.0, 1.0);
                if (dp.cycle - c).abs() > 1e-4 {
                    dp.cycle = c;
                    *changed = true;
                }
            }
        }
        TrackSlot::PoseParam(pidx) => {
            let i = pidx as usize;
            if i < 4 && v.is_finite() {
                let c = v.clamp(0.0, 1.0);
                if (dp.pose_params[i] - c).abs() > 1e-4 {
                    dp.pose_params[i] = c;
                    *changed = true;
                }
            }
        }
        TrackSlot::OverlayCycle(sidx) => {
            let i = sidx as usize;
            if i < 4 && v.is_finite() {
                let c = v.clamp(0.0, 1.0);
                if (dp.overlays[i].cycle - c).abs() > 1e-4 {
                    dp.overlays[i].cycle = c;
                    *changed = true;
                }
            }
        }
        TrackSlot::OverlayWeight(sidx) => {
            let i = sidx as usize;
            if i < 4 && v.is_finite() {
                let w = v.clamp(0.0, 1.0);
                if (dp.overlays[i].weight - w).abs() > 1e-4 {
                    dp.overlays[i].weight = w;
                    *changed = true;
                }
            }
        }
        TrackSlot::ObjConstructed => {
            if v.is_finite() {
                dp.constructed = v.clamp(0.0, 1.0);
            }
        }
        TrackSlot::ObjTeleCharge => {
            if v.is_finite() {
                dp.tele_recharge_time = v;
            }
        }
        _ => {}
    }
}

#[inline]
fn apply_proj_i32(pr: &mut ProjectileState, track: TrackSlot, v: i32, server_tick: i32, eid: usize) {
    match track {
        TrackSlot::OwnerEntity => pr.owner_entity = (v as u32 & 0x7FF) as u16,
        TrackSlot::Critical => pr.critical = v != 0,
        TrackSlot::Deflected => pr.deflected = v.clamp(0, 255) as u8,
        TrackSlot::RenderMode => pr.render_mode = v.clamp(0, 255) as u8,
        TrackSlot::Effects => pr.effects = (v as u32 & 0xFFFF) as u16,
        TrackSlot::ModelIndex => pr.model_index = encode_model_index(v),
        TrackSlot::TeamNum => pr.team = v.clamp(0, 255) as u8,
        TrackSlot::SimTime => {
            if server_tick > 0 {
                pr.sim_tick = decode_simulation_tick(server_tick, eid, v);
                pr.has_sim_tick = true;
            }
        }
        _ => {}
    }
}

#[inline]
fn sync_wearable_attrs(wr: &mut WearableState, changed: &mut bool) {
    let p1 = if wr.paint1_val[0] != 0 {
        wr.paint1_val[0]
    } else {
        wr.paint1_val[1]
    };
    let p2 = if wr.paint2_val[0] != 0 {
        wr.paint2_val[0]
    } else {
        wr.paint2_val[1]
    };
    let st = if wr.style_val[0] != 0 {
        wr.style_val[0]
    } else {
        wr.style_val[1]
    };
    if wr.paint_rgb != p1 {
        wr.paint_rgb = p1;
        *changed = true;
    }
    if wr.paint_rgb2 != p2 {
        wr.paint_rgb2 = p2;
        *changed = true;
    }
    if wr.item_style != st {
        wr.item_style = st;
        *changed = true;
    }
}

#[inline]
fn apply_wearable_attr_len(wr: &mut WearableState, list: u8, len: i32, changed: &mut bool) {
    let li = (list as usize).min(1);
    let n = len.clamp(0, 255) as u8;
    let mut dirty = false;
    if wr.paint1_slot[li] != u8::MAX && wr.paint1_slot[li] >= n {
        wr.paint1_slot[li] = u8::MAX;
        wr.paint1_val[li] = 0;
        dirty = true;
    }
    if wr.paint2_slot[li] != u8::MAX && wr.paint2_slot[li] >= n {
        wr.paint2_slot[li] = u8::MAX;
        wr.paint2_val[li] = 0;
        dirty = true;
    }
    if wr.style_slot[li] != u8::MAX && wr.style_slot[li] >= n {
        wr.style_slot[li] = u8::MAX;
        wr.style_val[li] = 0;
        dirty = true;
    }
    if dirty {
        sync_wearable_attrs(wr, changed);
    }
}

#[inline]
fn apply_wearable_attr_def(wr: &mut WearableState, packed: u8, def_id: i32, changed: &mut bool) {
    let li = ((packed >> 5) as usize).min(1);
    let slot = packed & 31;
    let mut dirty = false;
    if wr.paint1_slot[li] == slot && def_id != 142 {
        wr.paint1_slot[li] = u8::MAX;
        wr.paint1_val[li] = 0;
        dirty = true;
    }
    if wr.paint2_slot[li] == slot && def_id != 261 {
        wr.paint2_slot[li] = u8::MAX;
        wr.paint2_val[li] = 0;
        dirty = true;
    }
    if wr.style_slot[li] == slot && def_id != 542 {
        wr.style_slot[li] = u8::MAX;
        wr.style_val[li] = 0;
        dirty = true;
    }
    match def_id {
        142 => wr.paint1_slot[li] = slot,
        261 => wr.paint2_slot[li] = slot,
        542 => wr.style_slot[li] = slot,
        _ => {}
    }
    if dirty {
        sync_wearable_attrs(wr, changed);
    }
}

#[inline]
fn apply_wearable_attr_val(wr: &mut WearableState, packed: u8, raw: u32, changed: &mut bool) {
    let li = ((packed >> 5) as usize).min(1);
    let slot = packed & 31;
    let f = f32::from_bits(raw);
    if !f.is_finite() || f < 0.0 {
        return;
    }
    let mut dirty = false;
    if wr.paint1_slot[li] == slot {
        wr.paint1_val[li] = (f as u32) & 0x00FF_FFFF;
        dirty = true;
    }
    if wr.paint2_slot[li] == slot {
        wr.paint2_val[li] = (f as u32) & 0x00FF_FFFF;
        dirty = true;
    }
    if wr.style_slot[li] == slot {
        wr.style_val[li] = (f as u32).min(255) as u8;
        dirty = true;
    }
    if dirty {
        sync_wearable_attrs(wr, changed);
    }
}

#[inline]
fn apply_wearable_i32(
    wr: &mut WearableState,
    track: TrackSlot,
    v: i32,
    changed: &mut bool,
    item_def_changed: &mut bool,
) {
    match track {
        TrackSlot::ModelIndex => {
            let m = encode_model_index(v);
            if wr.model_index != m {
                wr.model_index = m;
                *changed = true;
            }
        }
        TrackSlot::Skin => {
            let s = v.clamp(-128, 127) as i8;
            if wr.skin != s {
                wr.skin = s;
                *changed = true;
            }
        }
        TrackSlot::Body => {
            let b = v.clamp(0, u16::MAX as i32) as u16;
            if wr.body != b {
                wr.body = b;
                *changed = true;
            }
        }
        TrackSlot::Effects => {
            let e = (v as u32 & 0xFFFF) as u16;
            if wr.effects != e {
                wr.effects = e;
                *changed = true;
            }
        }
        TrackSlot::OwnerEntity => {
            let u = v as u32;
            let oe = if u == 0 || u == 0x1F_FFFF || (u & 0x7FF) == 0x7FF {
                0
            } else {
                (u & 0x7FF) as u16
            };
            if wr.owner_entity != oe {
                wr.owner_entity = oe;
                *changed = true;
            }
        }
        TrackSlot::MoveParent => {
            let u = v as u32;
            let mp = if u == 0 || u == 0x1F_FFFF || (u & 0x7FF) == 0x7FF {
                0
            } else {
                (u & 0x7FF) as u16
            };
            if wr.move_parent != mp {
                wr.move_parent = mp;
                *changed = true;
            }
        }
        TrackSlot::WeaponAssociatedWith => {
            let u = v as u32;
            let wa = if u == 0 || u == 0x1F_FFFF || (u & 0x7FF) == 0x7FF {
                0
            } else {
                (u & 0x7FF) as u16
            };
            if wr.weapon_assoc != wa {
                wr.weapon_assoc = wa;
                *changed = true;
            }
        }
        TrackSlot::ItemDefIndex => {
            let id = v.clamp(0, u16::MAX as i32) as u16;
            if wr.item_def_index != id {
                wr.item_def_index = id;
                *changed = true;
                *item_def_changed = true;
            }
        }
        TrackSlot::AttrLen(list) => apply_wearable_attr_len(wr, list, v, changed),
        TrackSlot::AttrDefIndex(packed) => apply_wearable_attr_def(wr, packed, v, changed),
        TrackSlot::AttrRawVal(packed) => apply_wearable_attr_val(wr, packed, v as u32, changed),
        TrackSlot::TeamNum => {
            let t = v.clamp(0, 255) as u8;
            if wr.team != t {
                wr.team = t;
                *changed = true;
            }
        }
        TrackSlot::DisguiseWearable => {
            let d = v != 0;
            if wr.disguise_wearable != d {
                wr.disguise_wearable = d;
                *changed = true;
            }
        }
        _ => {}
    }
}

/// Exact Valve `RecvProxy_SimulationTime` + `GetNetworkBase(tick, entity)`.
/// Unwraps the 8-bit `m_flSimulationTime` offset (`addt`) around `server_tick`.
#[inline(never)]
pub fn decode_simulation_tick(server_tick: i32, eid: usize, addt: i32) -> i32 {
    let ent_mod = (eid as i32) & 31;
    let tick_base = 100 * ((server_tick - ent_mod) / 100);
    let mut st = tick_base + (addt & 0xFF);
    if st < server_tick - 127 {
        st += 256;
    } else if st > server_tick + 127 {
        st -= 256;
    }
    st
}

/// Decoded player animation, bullet-fire, explosion, or particle event from `svc_TempEntities`.
#[derive(Debug, Clone, Copy)]
pub enum DecodedTempEvent {
    /// `CTEPlayerAnimEvent` (`DT_TEPlayerAnimEvent`): exact `PlayerAnimEvent_t` from server.
    PlayerAnimEvent {
        entity_id: u8,
        event: u8,
        data: u16,
        delay_cs: i8,
    },
    /// `CTEFireBullets` (`DT_TEFireBullets`): full hitscan shot (`m_iPlayer + 1`, origin, aim angles, weapon, seed, spread, crit).
    FireBullets {
        entity_id: u8,
        weapon_id: u16,
        mode: u8,
        origin: [f32; 3],
        pitch: f32,
        yaw: f32,
        seed: u8,
        spread: f32,
        is_crit: bool,
        delay_cs: i8,
    },
    /// `CTETFExplosion` (`DT_TETFExplosion`): authentic TF2 rocket/pipe/sticky/flare detonation with surface normal!
    TfExplosion {
        origin: [f32; 3],
        normal: [f32; 3],
        weapon_id: u16,
        ent_index: u16,
        custom_particle_idx: i32,
        def_id: i16,
        sound_type: u8,
        delay_cs: i8,
    },
    /// `CTETFParticleEffect` (`DT_TETFParticleEffect`): explicit server particle burst (building explosions, flares, Machina/Classic sniper rails).
    TfParticleEffect {
        origin: [f32; 3],
        start: [f32; 3],
        cp1: Option<[f32; 3]>,
        angles: [f32; 3],
        particle_idx: u16,
        ent_index: u16,
        attach_type: u8,
        delay_cs: i8,
    },
    /// `CTETFBlood` (`DT_TETFBlood`): server-emitted blood spray origin & normal for world blood decals!
    TfBlood {
        origin: [f32; 3],
        normal: [f32; 3],
        ent_index: u16,
        delay_cs: i8,
    },
}

/// Decode a `svc_TempEntities` bitstream matching Valve's `CClientState::ProcessTempEntities`
/// (`servermsghandler.cpp:883-990`), extracting `CTEPlayerAnimEvent` and `CTEFireBullets`
/// while skipping all other temp-entity classes at L1 `FastProp` speed.
pub fn decode_temp_entities(
    num_entries: u8,
    dt: &DataTables,
    r: &mut BitReader<'_>,
    out: &mut Vec<DecodedTempEvent>,
) -> Result<(), DemoError> {
    if dt.classes.is_empty() {
        return Ok(());
    }
    let count = if num_entries == 0 {
        1usize
    } else {
        num_entries as usize
    };

    let mut cur_cid: Option<u16> = None;
    let mut anim_ehandle: u32 = 0;
    let mut anim_event: u8 = 0;
    let mut anim_data: u16 = 0;
    let mut fb_player: i32 = -1;
    let mut fb_weapon_id: u16 = 0;
    let mut fb_mode: u8 = 0;
    let mut fb_origin = [0.0f32; 3];
    let mut fb_pitch: f32 = 0.0;
    let mut fb_yaw: f32 = 0.0;
    let mut fb_seed: u8 = 0;
    let mut fb_spread: f32 = 0.0;
    let mut fb_crit: bool = false;
    let mut te_origin = [0.0f32; 3];
    let mut te_start = [0.0f32; 3];
    let mut te_cp1_flag: bool = false;
    let mut te_cp1 = [0.0f32; 3];
    let mut te_normal = [0.0f32; 3];
    let mut te_angles = [0.0f32; 3];
    let mut te_weapon_id: u16 = 0;
    let mut te_ent_index: u16 = 0;
    let mut te_custom_particle: i32 = -1;
    let mut te_def_id: i16 = -1;
    let mut te_sound_type: u8 = 0;
    let mut te_particle_idx: u16 = 0;
    let mut te_attach_type: u8 = 0;

    for _ in 0..count {
        let delay_cs = if r.read_bit()? {
            r.read_i32(8)?.clamp(-128, 127) as i8
        } else {
            0i8
        };

        let full_update = r.read_bit()?;
        if full_update {
            let raw_cid = r.read_u32(dt.class_bits)? as u16;
            if raw_cid == 0 {
                return Err(DemoError::Protocol(
                    "TempEntities entry has invalid class_id 0".into(),
                ));
            }
            cur_cid = Some(raw_cid - 1);
            anim_ehandle = 0;
            anim_event = 0;
            anim_data = 0;
            fb_player = -1;
            fb_weapon_id = 0;
            fb_mode = 0;
            fb_origin = [0.0; 3];
            fb_pitch = 0.0;
            fb_yaw = 0.0;
            fb_seed = 0;
            fb_spread = 0.0;
            fb_crit = false;
            te_origin = [0.0; 3];
            te_start = [0.0; 3];
            te_cp1_flag = false;
            te_cp1 = [0.0; 3];
            te_normal = [0.0; 3];
            te_angles = [0.0; 3];
            te_weapon_id = 0;
            te_ent_index = 0;
            te_custom_particle = -1;
            te_def_id = -1;
            te_sound_type = 0;
            te_particle_idx = 0;
            te_attach_type = 0;
        }

        let Some(class) = cur_cid.and_then(|c| dt.get_class(c)) else {
            return Err(DemoError::Protocol(format!(
                "TempEntities missing/unknown server class {:?}",
                cur_cid
            )));
        };

        let fast = &class.fast_props;
        let tracked = &class.tracked_props;
        let cold = &class.props;
        let mut prop_idx: i32 = -1;

        match class.kind {
            ClassKind::TempAnimEvent => {
                while let Some(diff) = r.read_prop_index_delta()? {
                    prop_idx += 1 + diff as i32;
                    let fp = *fast.get(prop_idx as usize).ok_or_else(|| {
                        DemoError::Protocol(format!(
                            "TempEntities prop {prop_idx} out of bounds for {}",
                            class.class_name
                        ))
                    })?;
                    if fp.skip_or_need_decode(r, cold)? {
                        continue;
                    }
                    let hp = tracked[fp.payload()];
                    let val = hp.decoder.decode(r, cold)?;
                    if let DecodedValue::Int(v) = val {
                        match hp.track {
                            TrackSlot::TePlayer => anim_ehandle = v as u32,
                            TrackSlot::TeEvent => anim_event = v.clamp(0, 255) as u8,
                            TrackSlot::TeData => anim_data = v.clamp(0, 65535) as u16,
                            _ => {}
                        }
                    }
                }
                let eid = (anim_ehandle & 0x7FF) as usize;
                if eid >= 1 && eid < 128 && anim_ehandle != 0x1F_FFFF {
                    out.push(DecodedTempEvent::PlayerAnimEvent {
                        entity_id: eid as u8,
                        event: anim_event,
                        data: anim_data,
                        delay_cs,
                    });
                }
            }
            ClassKind::TempFireBullets => {
                while let Some(diff) = r.read_prop_index_delta()? {
                    prop_idx += 1 + diff as i32;
                    let fp = *fast.get(prop_idx as usize).ok_or_else(|| {
                        DemoError::Protocol(format!(
                            "TempEntities prop {prop_idx} out of bounds for {}",
                            class.class_name
                        ))
                    })?;
                    if fp.skip_or_need_decode(r, cold)? {
                        continue;
                    }
                    let hp = tracked[fp.payload()];
                    let val = hp.decoder.decode(r, cold)?;
                    match (hp.track, val) {
                        (TrackSlot::TeOriginVec, DecodedValue::Vec3(v)) => fb_origin = v,
                        (TrackSlot::TeAnglePitch, DecodedValue::Float(v)) => fb_pitch = v,
                        (TrackSlot::TeAngleYaw, DecodedValue::Float(v)) => fb_yaw = v,
                        (TrackSlot::TePlayer, DecodedValue::Int(v)) => fb_player = v,
                        (TrackSlot::TeWeaponId, DecodedValue::Int(v)) => {
                            fb_weapon_id = v.clamp(0, 65535) as u16;
                        }
                        (TrackSlot::TeMode, DecodedValue::Int(v)) => {
                            fb_mode = v.clamp(0, 255) as u8;
                        }
                        (TrackSlot::TeSeed, DecodedValue::Int(v)) => {
                            fb_seed = (v as u32 & 0xFF) as u8;
                        }
                        (TrackSlot::TeSpread, DecodedValue::Float(v)) => fb_spread = v,
                        (TrackSlot::TeCritical, DecodedValue::Int(v)) => fb_crit = v != 0,
                        _ => {}
                    }
                }
                if fb_player >= 0 && fb_player < 127 {
                    out.push(DecodedTempEvent::FireBullets {
                        entity_id: (fb_player + 1) as u8,
                        weapon_id: fb_weapon_id,
                        mode: fb_mode,
                        origin: fb_origin,
                        pitch: fb_pitch,
                        yaw: fb_yaw,
                        seed: fb_seed,
                        spread: fb_spread,
                        is_crit: fb_crit,
                        delay_cs,
                    });
                }
            }
            ClassKind::TempExplosion => {
                while let Some(diff) = r.read_prop_index_delta()? {
                    prop_idx += 1 + diff as i32;
                    let fp = *fast.get(prop_idx as usize).ok_or_else(|| {
                        DemoError::Protocol(format!(
                            "TempEntities prop {prop_idx} out of bounds for {}",
                            class.class_name
                        ))
                    })?;
                    if fp.skip_or_need_decode(r, cold)? {
                        continue;
                    }
                    let hp = tracked[fp.payload()];
                    let val = hp.decoder.decode(r, cold)?;
                    match (hp.track, val) {
                        (TrackSlot::TeOriginX, DecodedValue::Float(v)) => te_origin[0] = v,
                        (TrackSlot::TeOriginY, DecodedValue::Float(v)) => te_origin[1] = v,
                        (TrackSlot::TeOriginZ, DecodedValue::Float(v)) => te_origin[2] = v,
                        (TrackSlot::TeNormal, DecodedValue::Vec3(v)) => te_normal = v,
                        (TrackSlot::TeWeaponId, DecodedValue::Int(v)) => {
                            te_weapon_id = v.clamp(0, 65535) as u16;
                        }
                        (TrackSlot::TeEntIndex, DecodedValue::Int(v)) => {
                            te_ent_index = v.clamp(0, 65535) as u16;
                        }
                        (TrackSlot::TeCustomParticle, DecodedValue::Int(v)) => {
                            te_custom_particle = v;
                        }
                        (TrackSlot::TeDefId, DecodedValue::Int(v)) => {
                            te_def_id = v.clamp(-1, i16::MAX as i32) as i16;
                        }
                        (TrackSlot::TeSound, DecodedValue::Int(v)) => {
                            te_sound_type = v.clamp(0, 255) as u8;
                        }
                        _ => {}
                    }
                }
                out.push(DecodedTempEvent::TfExplosion {
                    origin: te_origin,
                    normal: te_normal,
                    weapon_id: te_weapon_id,
                    ent_index: te_ent_index,
                    custom_particle_idx: te_custom_particle,
                    def_id: te_def_id,
                    sound_type: te_sound_type,
                    delay_cs,
                });
            }
            ClassKind::TempParticleEffect => {
                while let Some(diff) = r.read_prop_index_delta()? {
                    prop_idx += 1 + diff as i32;
                    let fp = *fast.get(prop_idx as usize).ok_or_else(|| {
                        DemoError::Protocol(format!(
                            "TempEntities prop {prop_idx} out of bounds for {}",
                            class.class_name
                        ))
                    })?;
                    if fp.skip_or_need_decode(r, cold)? {
                        continue;
                    }
                    let hp = tracked[fp.payload()];
                    let val = hp.decoder.decode(r, cold)?;
                    match (hp.track, val) {
                        (TrackSlot::TeOriginX, DecodedValue::Float(v)) => te_origin[0] = v,
                        (TrackSlot::TeOriginY, DecodedValue::Float(v)) => te_origin[1] = v,
                        (TrackSlot::TeOriginZ, DecodedValue::Float(v)) => te_origin[2] = v,
                        (TrackSlot::TeStartX, DecodedValue::Float(v)) => te_start[0] = v,
                        (TrackSlot::TeStartY, DecodedValue::Float(v)) => te_start[1] = v,
                        (TrackSlot::TeStartZ, DecodedValue::Float(v)) => te_start[2] = v,
                        (TrackSlot::TeAngles, DecodedValue::Vec3(v)) => te_angles = v,
                        (TrackSlot::TeParticleIndex, DecodedValue::Int(v)) => {
                            te_particle_idx = v.clamp(0, 65535) as u16;
                        }
                        (TrackSlot::TeEntIndex, DecodedValue::Int(v)) => {
                            te_ent_index = v.clamp(0, 65535) as u16;
                        }
                        (TrackSlot::TeAttachType, DecodedValue::Int(v)) => {
                            te_attach_type = v.clamp(0, 255) as u8;
                        }
                        (TrackSlot::TeCp1Flag, DecodedValue::Int(v)) => te_cp1_flag = v != 0,
                        (TrackSlot::TeCp1X, DecodedValue::Float(v)) => te_cp1[0] = v,
                        (TrackSlot::TeCp1Y, DecodedValue::Float(v)) => te_cp1[1] = v,
                        (TrackSlot::TeCp1Z, DecodedValue::Float(v)) => te_cp1[2] = v,
                        _ => {}
                    }
                }
                out.push(DecodedTempEvent::TfParticleEffect {
                    origin: te_origin,
                    start: te_start,
                    cp1: if te_cp1_flag { Some(te_cp1) } else { None },
                    angles: te_angles,
                    particle_idx: te_particle_idx,
                    ent_index: te_ent_index,
                    attach_type: te_attach_type,
                    delay_cs,
                });
            }
            ClassKind::TempBlood => {
                while let Some(diff) = r.read_prop_index_delta()? {
                    prop_idx += 1 + diff as i32;
                    let fp = *fast.get(prop_idx as usize).ok_or_else(|| {
                        DemoError::Protocol(format!(
                            "TempEntities prop {prop_idx} out of bounds for {}",
                            class.class_name
                        ))
                    })?;
                    if fp.skip_or_need_decode(r, cold)? {
                        continue;
                    }
                    let hp = tracked[fp.payload()];
                    let val = hp.decoder.decode(r, cold)?;
                    match (hp.track, val) {
                        (TrackSlot::TeOriginX, DecodedValue::Float(v)) => te_origin[0] = v,
                        (TrackSlot::TeOriginY, DecodedValue::Float(v)) => te_origin[1] = v,
                        (TrackSlot::TeOriginZ, DecodedValue::Float(v)) => te_origin[2] = v,
                        (TrackSlot::TeNormal, DecodedValue::Vec3(v)) => te_normal = v,
                        (TrackSlot::TeEntIndex, DecodedValue::Int(v)) => {
                            te_ent_index = v.clamp(0, 65535) as u16;
                        }
                        _ => {}
                    }
                }
                out.push(DecodedTempEvent::TfBlood {
                    origin: te_origin,
                    normal: te_normal,
                    ent_index: te_ent_index,
                    delay_cs,
                });
            }
            _ => {
                while let Some(diff) = r.read_prop_index_delta()? {
                    prop_idx += 1 + diff as i32;
                    let fp = *fast.get(prop_idx as usize).ok_or_else(|| {
                        DemoError::Protocol(format!(
                            "TempEntities prop {prop_idx} out of bounds for {}",
                            class.class_name
                        ))
                    })?;
                    if !fp.skip_or_need_decode(r, cold)? {
                        tracked[fp.payload()].decoder.skip(r, cold)?;
                    }
                }
            }
        }
    }

    Ok(())
}

/// Extract `CUserCmd::buttons` (`IN_ATTACK = 1`, `IN_JUMP = 2`, `IN_ATTACK2 = 2048`) from a
/// `dem_usercmd` frame payload (`ReadUsercmd` against a zeroed `nullcmd`).
#[inline]
pub fn read_usercmd_buttons(r: &mut BitReader<'_>) -> Result<u32, DemoError> {
    if r.read_bit()? {
        r.skip_bits_small(32)?; // command_number
    }
    if r.read_bit()? {
        r.skip_bits_small(32)?; // tick_count
    }
    if r.read_bit()? {
        r.skip_bits_small(32)?; // viewangles[0]
    }
    if r.read_bit()? {
        r.skip_bits_small(32)?; // viewangles[1]
    }
    if r.read_bit()? {
        r.skip_bits_small(32)?; // viewangles[2]
    }
    if r.read_bit()? {
        r.skip_bits_small(32)?; // forwardmove
    }
    if r.read_bit()? {
        r.skip_bits_small(32)?; // sidemove
    }
    if r.read_bit()? {
        r.skip_bits_small(32)?; // upmove
    }
    if r.read_bit()? {
        Ok(r.read_u32(32)?)
    } else {
        Ok(0)
    }
}

#[cfg(test)]
mod tests {
    use super::{
        decode_simulation_tick, decode_temp_entities, read_usercmd_buttons, DecodedTempEvent,
        EntityWorld,
    };
    use crate::bitreader::PaddedBuf;
    use crate::datatable::{
        BulletTracerStyle, ClassKind, CompiledClass, CompiledProp, DataTables, MuzzleFlashStyle,
        PropDecoder, TrackSlot,
    };
    use crate::stringtable::StringTableStore;

    struct BitWriter {
        bytes: Vec<u8>,
        bit_pos: usize,
    }

    impl BitWriter {
        fn new() -> Self {
            Self {
                bytes: Vec::new(),
                bit_pos: 0,
            }
        }
        fn write_bits(&mut self, val: u32, count: usize) {
            for i in 0..count {
                let b = ((val >> i) & 1) as u8;
                let byte_idx = self.bit_pos >> 3;
                let bit_off = self.bit_pos & 7;
                if byte_idx >= self.bytes.len() {
                    self.bytes.push(0);
                }
                self.bytes[byte_idx] |= b << bit_off;
                self.bit_pos += 1;
            }
        }
        fn write_prop_delta(&mut self, delta: u32) {
            self.write_bits(1, 1); // has_more = true
            self.write_bits(0, 2); // UBitVar encoding 0 => 4-bit payload
            self.write_bits(delta, 4);
        }
        fn write_prop_end(&mut self) {
            self.write_bits(0, 1);
        }
        fn write_entity_header(&mut self, delta: u32, leave_pvs: bool, second: bool) {
            if delta < 16 {
                self.write_bits(0, 2);
                self.write_bits(delta, 4);
            } else if delta < 256 {
                self.write_bits(1, 2);
                self.write_bits(delta, 8);
            } else {
                self.write_bits(2, 2);
                self.write_bits(delta, 12);
            }
            self.write_bits(leave_pvs as u32, 1);
            self.write_bits(second as u32, 1);
        }
        fn finish(self) -> PaddedBuf {
            PaddedBuf::from_vec(self.bytes)
        }
    }

    fn make_te_datatables() -> DataTables {
        let mk_int_prop = |_name: &str, bits: u8, unsigned: bool, track: TrackSlot| CompiledProp {
            decoder: PropDecoder::Int {
                bits,
                unsigned,
                varint: false,
            },
            track,
        };

        let anim_props = vec![
            mk_int_prop("m_hPlayer", 21, true, TrackSlot::TePlayer),
            mk_int_prop("m_iEvent", 6, true, TrackSlot::TeEvent),
            mk_int_prop("m_nData", 16, true, TrackSlot::TeData),
        ];
        let (anim_fast, anim_tracked) = CompiledClass::build_fast_tables(&anim_props, true);

        let fb_props = vec![
            mk_int_prop("m_iPlayer", 8, false, TrackSlot::TePlayer),
            mk_int_prop("m_iWeaponID", 8, true, TrackSlot::TeWeaponId),
            mk_int_prop("m_iMode", 2, true, TrackSlot::TeMode),
        ];
        let (fb_fast, fb_tracked) = CompiledClass::build_fast_tables(&fb_props, true);

        DataTables {
            classes: vec![
                CompiledClass {
                    class_id: 0,
                    class_name: "CTEPlayerAnimEvent".into(),
                    dt_name: "DT_TEPlayerAnimEvent".into(),
                    kind: ClassKind::TempAnimEvent,
                    muzzle_style: MuzzleFlashStyle::None,
                    tracer_style: BulletTracerStyle::None,
                    is_straight_proj: false,
                    is_fireball_proj: false,
                    is_no_model_proj: false,
                    prop_is_transient: false,
                    prop_is_building: false,
                    prop_obj_kind: 0,
                    prop_pose_loop_mask: 0,
                    weapon_hud_flags: 0,
                    fast_props: anim_fast,
                    tracked_props: anim_tracked,
                    props: anim_props,
                },
                CompiledClass {
                    class_id: 1,
                    class_name: "CTEFireBullets".into(),
                    dt_name: "DT_TEFireBullets".into(),
                    kind: ClassKind::TempFireBullets,
                    muzzle_style: MuzzleFlashStyle::None,
                    tracer_style: BulletTracerStyle::None,
                    is_straight_proj: false,
                    is_fireball_proj: false,
                    is_no_model_proj: false,
                    prop_is_transient: false,
                    prop_is_building: false,
                    prop_obj_kind: 0,
                    prop_pose_loop_mask: 0,
                    weapon_hud_flags: 0,
                    fast_props: fb_fast,
                    tracked_props: fb_tracked,
                    props: fb_props,
                },
            ],
            class_bits: 2,
        }
    }

    #[test]
    fn decode_temp_entities_parses_reliable_delta_and_fire_bullets() {
        let dt = make_te_datatables();

        // 1. Reliable single entry (`num_entries == 0` => 1 entry, 1-based classID = 1 => class_id 0)
        let mut w = BitWriter::new();
        w.write_bits(0, 1); // no delay
        w.write_bits(1, 1); // full_update
        w.write_bits(1, 2); // raw_cid = 1 => class_id 0 (CTEPlayerAnimEvent)
        w.write_prop_delta(0); // prop 0: m_hPlayer = EHandle(eid=9, serial=3)
        w.write_bits((3 << 11) | 9, 21);
        w.write_prop_delta(0); // prop 1: m_iEvent = 7 (Jump)
        w.write_bits(7, 6);
        w.write_prop_end();
        let buf = w.finish();
        let mut r = buf.bit_reader();
        let mut out = Vec::new();
        decode_temp_entities(0, &dt, &mut r, &mut out).unwrap();
        assert_eq!(out.len(), 1);
        match out[0] {
            DecodedTempEvent::PlayerAnimEvent {
                entity_id,
                event,
                data,
                delay_cs,
            } => {
                assert_eq!(entity_id, 9);
                assert_eq!(event, 7);
                assert_eq!(data, 0);
                assert_eq!(delay_cs, 0);
            }
            _ => panic!("expected PlayerAnimEvent"),
        }

        // 2. Multi-entry batch: full CTEPlayerAnimEvent -> delta CTEPlayerAnimEvent -> full CTEFireBullets
        let mut w2 = BitWriter::new();
        // Entry 0: full CTEPlayerAnimEvent (eid=5, event=0, data=42)
        w2.write_bits(0, 1); // no delay
        w2.write_bits(1, 1); // full_update
        w2.write_bits(1, 2); // class_id 0
        w2.write_prop_delta(0); // prop 0: m_hPlayer = 5
        w2.write_bits(5, 21);
        w2.write_prop_delta(0); // prop 1: m_iEvent = 0
        w2.write_bits(0, 6);
        w2.write_prop_delta(0); // prop 2: m_nData = 42
        w2.write_bits(42, 16);
        w2.write_prop_end();

        // Entry 1: delta CTEPlayerAnimEvent (inherits eid=5 & data=42, updates m_iEvent=1)
        w2.write_bits(1, 1); // has delay
        w2.write_bits(2, 8); // delay_cs = 2
        w2.write_bits(0, 1); // delta (reuse cur_cid & fields)
        w2.write_prop_delta(1); // prop 1: m_iEvent = 1 (AttackSecondary)
        w2.write_bits(1, 6);
        w2.write_prop_end();

        // Entry 2: full CTEFireBullets (m_iPlayer=6 => entity_id=7, weapon_id=15, mode=0)
        w2.write_bits(0, 1); // no delay
        w2.write_bits(1, 1); // full_update
        w2.write_bits(2, 2); // raw_cid = 2 => class_id 1 (CTEFireBullets)
        w2.write_prop_delta(0); // prop 0: m_iPlayer = 6
        w2.write_bits(6, 8);
        w2.write_prop_delta(0); // prop 1: m_iWeaponID = 15
        w2.write_bits(15, 8);
        w2.write_prop_delta(0); // prop 2: m_iMode = 0
        w2.write_bits(0, 2);
        w2.write_prop_end();

        let buf2 = w2.finish();
        let mut r2 = buf2.bit_reader();
        out.clear();
        decode_temp_entities(3, &dt, &mut r2, &mut out).unwrap();
        assert_eq!(out.len(), 3);
        match out[1] {
            DecodedTempEvent::PlayerAnimEvent {
                entity_id,
                event,
                data,
                delay_cs,
            } => {
                assert_eq!(entity_id, 5);
                assert_eq!(event, 1);
                assert_eq!(data, 42);
                assert_eq!(delay_cs, 2);
            }
            _ => panic!("expected delta PlayerAnimEvent"),
        }
        match out[2] {
            DecodedTempEvent::FireBullets {
                entity_id,
                weapon_id,
                mode,
                ..
            } => {
                assert_eq!(entity_id, 7);
                assert_eq!(weapon_id, 15);
                assert_eq!(mode, 0);
            }
            _ => panic!("expected FireBullets"),
        }
    }

    #[test]
    fn read_usercmd_buttons_extracts_attack_and_jump_bits() {
        let mut w = BitWriter::new();
        w.write_bits(1, 1);
        w.write_bits(1234, 32); // command_number
        w.write_bits(0, 1); // tick_count omitted
        w.write_bits(0, 3); // viewangles omitted
        w.write_bits(1, 1);
        w.write_bits(450f32.to_bits(), 32); // forwardmove
        w.write_bits(0, 2); // sidemove, upmove omitted
        w.write_bits(1, 1);
        w.write_bits(0x0803, 32); // IN_ATTACK | IN_JUMP | IN_ATTACK2
        let buf = w.finish();
        let mut r = buf.bit_reader();
        assert_eq!(read_usercmd_buttons(&mut r).unwrap(), 0x0803);
    }

    #[test]
    fn simulation_tick_unwraps_mod256_and_network_base() {
        // Replicates server SendProxy_SimulationTime:
        //   net_base = 100 * ((server_tick - (eid % 32)) / 100)
        //   encoded  = (sim_tick - net_base) & 0xFF
        for eid in [1usize, 7, 15, 24, 31] {
            for srv in [200i32, 299, 300, 301, 315, 316, 3630, 12345] {
                for lag in 0..=12 {
                    let true_sim = srv - lag;
                    let base = 100 * ((srv - (eid as i32 % 32)) / 100);
                    let encoded = (true_sim - base) & 0xFF;
                    assert_eq!(
                        decode_simulation_tick(srv, eid, encoded),
                        true_sim,
                        "eid={eid} srv={srv} lag={lag} encoded={encoded}"
                    );
                }
            }
        }
    }

    #[test]
    fn packet_entities_evicts_short_lived_projectile_on_rtt_delta_from() {
        // Reproduces exact Valve RTT networking when a rocket spawns and detonates within 1 RTT:
        //   srv=100 (full):  no rocket
        //   srv=101 (d=100): no rocket
        //   srv=102 (d=100): ENTER_PVS eid=789 (rocket spawns)
        //   srv=103 (d=101): rocket already detonated on server; absent in both 101 and 103 so
        //                    packet omits eid=789 entirely -> CL_MarkEntitiesOutOfPVS must evict it!
        //   srv=104 (d=102): server finally sends LEAVE_PVS delete=true for eid=789.
        let rkt_props = vec![CompiledProp {
            decoder: PropDecoder::Int {
                bits: 6,
                unsigned: false,
                varint: false,
            },
            track: TrackSlot::TeamNum,
        }];
        let (rkt_fast, rkt_tracked) = CompiledClass::build_fast_tables(&rkt_props, true);
        let dt = DataTables {
            classes: vec![CompiledClass {
                class_id: 0,
                class_name: "CTFProjectile_Rocket".into(),
                dt_name: "DT_TFProjectile_Rocket".into(),
                kind: ClassKind::Projectile,
                muzzle_style: MuzzleFlashStyle::None,
                tracer_style: BulletTracerStyle::None,
                is_straight_proj: true,
                is_fireball_proj: false,
                is_no_model_proj: false,
                prop_is_transient: false,
                prop_is_building: false,
                prop_obj_kind: 0,
                prop_pose_loop_mask: 0,
                weapon_hud_flags: 0,
                fast_props: rkt_fast,
                tracked_props: rkt_tracked,
                props: rkt_props,
            }],
            class_bits: 1,
        };
        let st = StringTableStore::default();
        let mut world = EntityWorld::new();

        // srv=100: full empty snapshot
        world.set_server_tick(100);
        let buf0 = BitWriter::new().finish();
        let mut r0 = buf0.bit_reader();
        world
            .apply_packet_entities(10, false, -1, 0, false, 0, &dt, &st, &mut r0)
            .unwrap();
        assert!(!world.active_projectiles.contains(789));

        // srv=101: delta from 100, still empty (explicit-delete terminator bit = 0)
        world.set_server_tick(101);
        let mut w1 = BitWriter::new();
        w1.write_bits(0, 1);
        let buf1 = w1.finish();
        let mut r1 = buf1.bit_reader();
        world
            .apply_packet_entities(11, true, 100, 0, false, 0, &dt, &st, &mut r1)
            .unwrap();
        assert!(!world.active_projectiles.contains(789));

        // srv=102: delta from 100, ENTER_PVS eid=789 (class 0, serial 42, team=3)
        world.set_server_tick(102);
        let mut w2 = BitWriter::new();
        w2.write_entity_header(789, false, true); // delta=789 => eid=789, EnterPVS
        w2.write_bits(0, 1); // class_id = 0
        w2.write_bits(42, 10); // serial = 42
        w2.write_prop_delta(0);
        w2.write_bits(3, 6); // m_iTeamNum = 3
        w2.write_prop_end();
        w2.write_bits(0, 1); // no explicit deletes
        let buf2 = w2.finish();
        let mut r2 = buf2.bit_reader();
        world
            .apply_packet_entities(12, true, 100, 0, false, 1, &dt, &st, &mut r2)
            .unwrap();
        assert!(world.active_projectiles.contains(789));
        assert_eq!(world.entity_serial(789), 42);
        assert_eq!(world.projectiles[789].team, 3);

        // srv=103: delta from 101 (where eid=789 did NOT exist!), rocket exploded -> 0 updated entries!
        world.set_server_tick(103);
        let mut w3 = BitWriter::new();
        w3.write_bits(0, 1); // no explicit deletes
        let buf3 = w3.finish();
        let mut r3 = buf3.bit_reader();
        world
            .apply_packet_entities(13, true, 101, 0, false, 0, &dt, &st, &mut r3)
            .unwrap();
        assert!(
            !world.active_projectiles.contains(789) && !world.projectiles[789].active,
            "short-lived rocket must leave PVS immediately on explosion tick instead of lingering as a ghost"
        );

        // srv=104: delta from 102 (where eid=789 DID exist), server sends delayed LEAVE_PVS delete=true
        world.set_server_tick(104);
        let mut w4 = BitWriter::new();
        w4.write_entity_header(789, true, true); // LeavePVS + delete
        w4.write_bits(0, 1); // no explicit deletes
        let buf4 = w4.finish();
        let mut r4 = buf4.bit_reader();
        world
            .apply_packet_entities(14, true, 102, 0, false, 1, &dt, &st, &mut r4)
            .unwrap();
        assert!(!world.active_projectiles.contains(789));
    }

    #[test]
    fn weapon_clip_applies_int_sub_one_and_player_decodes_observer_state() {
        // Class 0: Weapon with `m_iClip1` (SendPropIntWithMinusOneFlag: wire = clip + 1)
        let wep_props = vec![CompiledProp {
            decoder: PropDecoder::Int {
                bits: 8,
                unsigned: true,
                varint: false,
            },
            track: TrackSlot::WeaponClip1,
        }];
        let (wep_fast, wep_tracked) = CompiledClass::build_fast_tables(&wep_props, true);

        // Class 1: Player with `m_iObserverMode` and `m_hObserverTarget`
        let ply_props = vec![
            CompiledProp {
                decoder: PropDecoder::Int {
                    bits: 3,
                    unsigned: true,
                    varint: false,
                },
                track: TrackSlot::ObserverMode,
            },
            CompiledProp {
                decoder: PropDecoder::Int {
                    bits: 21,
                    unsigned: true,
                    varint: false,
                },
                track: TrackSlot::ObserverTarget,
            },
            CompiledProp {
                decoder: PropDecoder::Int {
                    bits: 1,
                    unsigned: true,
                    varint: false,
                },
                track: TrackSlot::CarryingObject,
            },
        ];
        let (ply_fast, ply_tracked) = CompiledClass::build_fast_tables(&ply_props, true);

        let dt = DataTables {
            classes: vec![
                CompiledClass {
                    class_id: 0,
                    class_name: "CTFRocketLauncher".into(),
                    dt_name: "DT_WeaponRocketLauncher".into(),
                    kind: ClassKind::Weapon,
                    muzzle_style: MuzzleFlashStyle::None,
                    tracer_style: BulletTracerStyle::None,
                    is_straight_proj: false,
                    is_fireball_proj: false,
                    is_no_model_proj: false,
                    prop_is_transient: false,
                    prop_is_building: false,
                    prop_obj_kind: 0,
                    prop_pose_loop_mask: 0,
                    weapon_hud_flags: 0,
                    fast_props: wep_fast,
                    tracked_props: wep_tracked,
                    props: wep_props,
                },
                CompiledClass {
                    class_id: 1,
                    class_name: "CTFPlayer".into(),
                    dt_name: "DT_TFPlayer".into(),
                    kind: ClassKind::Player,
                    muzzle_style: MuzzleFlashStyle::None,
                    tracer_style: BulletTracerStyle::None,
                    is_straight_proj: false,
                    is_fireball_proj: false,
                    is_no_model_proj: false,
                    prop_is_transient: false,
                    prop_is_building: false,
                    prop_obj_kind: 0,
                    prop_pose_loop_mask: 0,
                    weapon_hud_flags: 0,
                    fast_props: ply_fast,
                    tracked_props: ply_tracked,
                    props: ply_props,
                },
            ],
            class_bits: 1,
        };
        let st = StringTableStore::default();
        let mut world = EntityWorld::new();
        world.set_server_tick(100);

        let mut w = BitWriter::new();
        // eid=5: Player observing eid=18 in OBS_MODE_IN_EYE (4)
        w.write_entity_header(5, false, true);
        w.write_bits(1, 1); // class 1 (Player)
        w.write_bits(1, 10);
        w.write_prop_delta(0);
        w.write_bits(4, 3); // m_iObserverMode = 4
        w.write_prop_delta(0);
        w.write_bits((1 << 11) | 18, 21); // m_hObserverTarget = eid 18
        w.write_prop_delta(0);
        w.write_bits(1, 1); // m_bCarryingObject = true
        w.write_prop_end();
        // eid=200: Rocket launcher with wire m_iClip1 = 5 -> true clip = 4
        w.write_entity_header(194, false, true);
        w.write_bits(0, 1); // class 0 (Weapon)
        w.write_bits(2, 10);
        w.write_prop_delta(0);
        w.write_bits(5, 8);
        w.write_prop_end();
        // eid=201: Melee weapon with wire m_iClip1 = 0 -> true clip = -1 (no clip)
        w.write_entity_header(0, false, true);
        w.write_bits(0, 1); // class 0 (Weapon)
        w.write_bits(3, 10);
        w.write_prop_delta(0);
        w.write_bits(0, 8);
        w.write_prop_end();
        let buf = w.finish();
        let mut r = buf.bit_reader();
        world
            .apply_packet_entities(10, false, -1, 0, false, 3, &dt, &st, &mut r)
            .unwrap();

        assert_eq!(world.players[5].observer_mode, 4);
        assert_eq!(world.players[5].observer_target, 18);
        assert!(world.players[5].carrying_object);
        assert_eq!(world.weapons[200].clip1, 4);
        assert_eq!(world.weapons[201].clip1, -1);
    }

    #[test]
    fn dynamic_prop_persists_across_leave_pvs_and_evicts_on_explicit_delete() {
        let dp_props = vec![
            CompiledProp {
                decoder: PropDecoder::Int {
                    bits: 11,
                    unsigned: true,
                    varint: false,
                },
                track: TrackSlot::ModelIndex,
            },
            CompiledProp {
                decoder: PropDecoder::Int {
                    bits: 1,
                    unsigned: true,
                    varint: false,
                },
                track: TrackSlot::Carried,
            },
        ];
        let (dp_fast, dp_tracked) = CompiledClass::build_fast_tables(&dp_props, true);
        let obj_props = vec![
            CompiledProp {
                decoder: PropDecoder::Int {
                    bits: 4,
                    unsigned: true,
                    varint: false,
                },
                track: TrackSlot::ObjNumControlPoints,
            },
            CompiledProp {
                decoder: PropDecoder::Int {
                    bits: 4,
                    unsigned: true,
                    varint: false,
                },
                track: TrackSlot::ObjCpOwner(2),
            },
        ];
        let (obj_fast, obj_tracked) = CompiledClass::build_fast_tables(&obj_props, true);

        let dt = DataTables {
            classes: vec![
                CompiledClass {
                    class_id: 0,
                    class_name: "CDynamicProp".into(),
                    dt_name: "DT_DynamicProp".into(),
                    kind: ClassKind::DynamicProp,
                    muzzle_style: MuzzleFlashStyle::None,
                    tracer_style: BulletTracerStyle::None,
                    is_straight_proj: false,
                    is_fireball_proj: false,
                    is_no_model_proj: false,
                    prop_is_transient: false,
                    prop_is_building: false,
                    prop_obj_kind: 0,
                    prop_pose_loop_mask: 0,
                    weapon_hud_flags: 0,
                    fast_props: dp_fast.clone(),
                    tracked_props: dp_tracked.clone(),
                    props: dp_props.clone(),
                },
                CompiledClass {
                    class_id: 1,
                    class_name: "CObjectSentrygun".into(),
                    dt_name: "DT_ObjectSentrygun".into(),
                    kind: ClassKind::DynamicProp,
                    muzzle_style: MuzzleFlashStyle::None,
                    tracer_style: BulletTracerStyle::None,
                    is_straight_proj: false,
                    is_fireball_proj: false,
                    is_no_model_proj: false,
                    prop_is_transient: true,
                    prop_is_building: true,
                    prop_obj_kind: 1,
                    prop_pose_loop_mask: 1 << 1,
                    weapon_hud_flags: 0,
                    fast_props: dp_fast,
                    tracked_props: dp_tracked,
                    props: dp_props,
                },
                CompiledClass {
                    class_id: 2,
                    class_name: "CTFObjectiveResource".into(),
                    dt_name: "DT_TFObjectiveResource".into(),
                    kind: ClassKind::ObjectiveResource,
                    muzzle_style: MuzzleFlashStyle::None,
                    tracer_style: BulletTracerStyle::None,
                    is_straight_proj: false,
                    is_fireball_proj: false,
                    is_no_model_proj: false,
                    prop_is_transient: false,
                    prop_is_building: false,
                    prop_obj_kind: 0,
                    prop_pose_loop_mask: 0,
                    weapon_hud_flags: 0,
                    fast_props: obj_fast,
                    tracked_props: obj_tracked,
                    props: obj_props,
                },
            ],
            class_bits: 2,
        };
        let st = StringTableStore::default();
        let mut world = EntityWorld::new();

        // srv=100: EnterPVS for map prop (eid=150), sentry (eid=151), objective resource (eid=152)
        world.set_server_tick(100);
        let mut w0 = BitWriter::new();
        w0.write_entity_header(150, false, true);
        w0.write_bits(0, 2); // CDynamicProp
        w0.write_bits(1, 10);
        w0.write_prop_delta(0);
        w0.write_bits(42, 11);
        w0.write_prop_end();
        w0.write_entity_header(0, false, true);
        w0.write_bits(1, 2); // CObjectSentrygun
        w0.write_bits(2, 10);
        w0.write_prop_delta(0);
        w0.write_bits(55, 11);
        w0.write_prop_end();
        w0.write_entity_header(0, false, true);
        w0.write_bits(2, 2); // CTFObjectiveResource
        w0.write_bits(3, 10);
        w0.write_prop_delta(0);
        w0.write_bits(5, 4); // 5 control points
        w0.write_prop_delta(0);
        w0.write_bits(3, 4); // point 2 owned by BLU (3)
        w0.write_prop_end();
        let b0 = w0.finish();
        let mut r0 = b0.bit_reader();
        world
            .apply_packet_entities(10, false, -1, 0, false, 3, &dt, &st, &mut r0)
            .unwrap();
        assert!(world.dynamic_props[150].active && world.dynamic_props[150].in_pvs);
        assert!(world.dynamic_props[151].active && world.dynamic_props[151].in_pvs);
        assert!(world.objective_resource.valid);
        assert_eq!(world.objective_resource.num_control_points, 5);
        assert_eq!(world.objective_resource.owner[2], 3);

        // srv=101: LEAVE_PVS (delete=false) for both 150 and 151 -> BOTH persist!
        world.set_server_tick(101);
        let mut w1 = BitWriter::new();
        w1.write_entity_header(150, true, false); // LEAVE_PVS only
        w1.write_entity_header(0, true, false); // LEAVE_PVS only
        w1.write_bits(0, 1); // no explicit deletes
        let b1 = w1.finish();
        let mut r1 = b1.bit_reader();
        world
            .apply_packet_entities(11, true, 100, 0, false, 2, &dt, &st, &mut r1)
            .unwrap();
        assert!(world.dynamic_props[150].active && !world.dynamic_props[150].in_pvs);
        assert!(world.dynamic_props[151].active && !world.dynamic_props[151].in_pvs);

        // srv=102: Out-of-PVS explicit delete (`SV_WriteDeletions`) for sentry 151 -> evicted!
        world.set_server_tick(102);
        let mut w2 = BitWriter::new();
        w2.write_bits(1, 1); // has deletion
        w2.write_bits(151, 11); // del_id = 151
        w2.write_bits(0, 1); // end deletions
        let b2 = w2.finish();
        let mut r2 = b2.bit_reader();
        world
            .apply_packet_entities(12, true, 101, 0, false, 0, &dt, &st, &mut r2)
            .unwrap();
        assert!(world.dynamic_props[150].active, "permanent map prop must stay loaded");
        assert!(!world.dynamic_props[151].active, "deleted sentry must be evicted even out-of-PVS");
    }

    #[test]
    fn resolve_pov_viewmodel_prefers_obs_target_and_never_falls_back_to_dead_pov() {
        let mut world = EntityWorld::new();
        // Dead POV player (eid=24) still has a stale active non-EF_NODRAW holstered viewmodel
        world.viewmodels[80] = super::ViewModelState {
            active: true,
            model_index: 101,
            owner_entity: 24,
            weapon_ehandle: 90,
            vm_index: 0,
            ..Default::default()
        };
        world.active_viewmodels.insert(80);
        // Spectated target (eid=20) has their live first-person viewmodel & attached weapon
        world.viewmodels[81] = super::ViewModelState {
            active: true,
            model_index: 202,
            owner_entity: 20,
            weapon_ehandle: 91,
            vm_index: 0,
            ..Default::default()
        };
        world.active_viewmodels.insert(81);
        world.wearable_vms[82] = super::WearableVmState {
            active: true,
            model_index: 303,
            owner_entity: 20,
            ..Default::default()
        };
        world.active_wearable_vms.insert(82);

        // Alive POV: returns POV's own viewmodel (80)
        let (eid, vm, wvm) = world.resolve_pov_viewmodel(24, None).unwrap();
        assert_eq!(eid, 80);
        assert_eq!(vm.model_index, 101);
        assert_eq!(wvm, 0);

        // OBS_MODE_IN_EYE spectating target 20: MUST return target 20's VM (81) + wearable (303)
        let (eid, vm, wvm) = world.resolve_pov_viewmodel(24, Some(20)).unwrap();
        assert_eq!(eid, 81);
        assert_eq!(vm.model_index, 202);
        assert_eq!(wvm, 303);

        // OBS_MODE_IN_EYE spectating target 15 (who has no VM): MUST return None, NOT dead POV's stale VM!
        assert!(world.resolve_pov_viewmodel(24, Some(15)).is_none());
    }

    #[test]
    fn resolve_dynamic_prop_parented_to_low_eid_map_entity_resolves_world_transform() {
        let mut world = EntityWorld::new();
        // Simulate `pl_frontier_final` Lil' Chew-Chew: `minecart_tracktrain` at eid=56 (< 128!)
        // and `minecart_prop` at eid=53 parented to eid=56.
        world.dynamic_props[56] = super::DynamicPropState {
            active: true,
            in_pvs: true,
            model_index: 6,
            render_mode: 10,
            origin: [2294.0, 384.0, 236.0],
            angles: [0.0, 180.0, 0.0],
            ..Default::default()
        };
        world.dynamic_props[53] = super::DynamicPropState {
            active: true,
            in_pvs: true,
            model_index: 1141,
            move_parent: 56,
            origin: [92.0, -1.0, -8.0],
            angles: [0.0, 0.0, 0.0],
            ..Default::default()
        };
        let (orig, ang, had_player) = world
            .resolve_dynamic_prop_world_ex(53)
            .expect("prop parented to eid=56 CFuncTrackTrain must resolve");
        assert!(!had_player);
        assert!((orig[0] - (2294.0 - 92.0)).abs() < 1e-2, "orig={orig:?}");
        assert!((orig[1] - (384.0 + 1.0)).abs() < 1e-2, "orig={orig:?}");
        assert!((orig[2] - (236.0 - 8.0)).abs() < 1e-2, "orig={orig:?}");
        assert!((ang[1] - 180.0).abs() < 1e-2);

        // Meanwhile a prop attached to an out-of-PVS player (eid=7) still hides cleanly!
        world.dynamic_props[200] = super::DynamicPropState {
            active: true,
            in_pvs: true,
            model_index: 500,
            move_parent: 7,
            origin: [0.0, 0.0, 10.0],
            ..Default::default()
        };
        assert!(world.resolve_dynamic_prop_world_ex(200).is_none());
    }

    #[test]
    fn sniper_scope_fov_zoom_uses_world_server_tick_on_midmatch_demos() {
        let mut world = EntityWorld::new();
        // Mid-match Casual server: demo tick 900, server_tick 20_000 (curtime = 300.0s!)
        world.set_server_tick(20_000);
        world.players[5].in_pvs = true;
        world.players[5].fov = 20;
        world.players[5].fov_start = 90;
        world.players[5].fov_rate = 0.1;
        // Zoom started 0.5s ago in server time (`299.5s` -> finished -> MUST be 20.0°, NEVER frozen at 90°!)
        world.players[5].fov_time = 299.5;
        let snap_done = world.snapshot_pov_hud(5, 900, 0.015);
        assert!(
            (snap_done.active_fov_43 - 20.0).abs() < 0.01,
            "expected zoomed 20.0°, got {}",
            snap_done.active_fov_43
        );
        // Halfway through 0.1s zoom (`299.95s` -> dt = 0.5 -> SimpleSpline(0.5) = 0.5 -> 55.0°!)
        world.players[5].fov_time = 299.95;
        let snap_mid = world.snapshot_pov_hud(5, 900, 0.015);
        assert!(
            (snap_mid.active_fov_43 - 55.0).abs() < 1.0,
            "expected mid-zoom ~55.0°, got {}",
            snap_mid.active_fov_43
        );
    }

    #[test]
    fn sniper_scope_future_predicted_fov_time_splines_monotonically_without_snapback() {
        let mut world = EntityWorld::new();
        // Online POV demo: `m_flFOVTime` is stamped 4 ticks (+0.060s) ahead of `net_tick`!
        let base_srv = 31_574;
        world.players[5].in_pvs = true;
        world.players[5].fov = 20;
        world.players[5].fov_start = 90;
        world.players[5].fov_rate = 0.1;
        world.players[5].fov_time = (base_srv + 4) as f32 * 0.015;

        let mut prev = 90.0f32;
        for step in 0..=8 {
            world.set_server_tick(base_srv + step);
            let f = world.snapshot_pov_hud(5, 405 + step, 0.015).active_fov_43;
            assert!(
                f <= prev + 1e-4 && f >= 20.0 - 1e-4,
                "FOV must decrease monotonically during zoom-in without snapping to 20° then back to 90°: step={step} prev={prev} cur={f}"
            );
            prev = f;
        }
        assert!((prev - 20.0).abs() < 0.01, "must end at 20.0°, got {prev}");

        // Now unzoom with +0.060s predicted lead (`m_iFOV = 0`, `m_iFOVStart = 20`)!
        let unzoom_srv = 31_632;
        world.players[5].fov = 0;
        world.players[5].fov_start = 20;
        world.players[5].fov_rate = 0.1;
        world.players[5].fov_time = (unzoom_srv + 4) as f32 * 0.015;
        let mut prev_u = 20.0f32;
        for step in 0..=8 {
            world.set_server_tick(unzoom_srv + step);
            let f = world.snapshot_pov_hud(5, 463 + step, 0.015).active_fov_43;
            let eff = if f < 10.0 { 90.0 } else { f };
            assert!(
                eff >= prev_u - 1e-4 && eff <= 90.0 + 1e-4,
                "FOV must increase monotonically during unzoom without snapping to 90° then back to 20°: step={step} prev={prev_u} cur={eff}"
            );
            prev_u = eff;
        }
        assert!((prev_u - 90.0).abs() < 0.01, "must end at 90.0°, got {prev_u}");
    }

    #[test]
    fn wearable_attr_len_and_def_overwrite_clear_leaked_baseline_paint() {
        use super::{
            apply_wearable_attr_def, apply_wearable_attr_len, apply_wearable_attr_val,
            WearableState,
        };
        let mut wr = WearableState::default();
        let mut changed = false;
        let salmon_bits = (0xE9967Au32 as f32).to_bits();
        // Dynamic list 1, slot 0 (`packed = (1 << 5) | 0 = 32`) carries baseline paint 142 (salmon).
        apply_wearable_attr_def(&mut wr, 32, 142, &mut changed);
        apply_wearable_attr_val(&mut wr, 32, salmon_bits, &mut changed);
        assert_eq!(wr.paint_rgb, 0xE9967A);

        // New entity reusing the same class baseline sends `lengthprop20 = 0` for list 1:
        // stale baseline paint MUST be cleared back to unpainted (`0`).
        changed = false;
        apply_wearable_attr_len(&mut wr, 1, 0, &mut changed);
        assert!(changed);
        assert_eq!(wr.paint_rgb, 0);

        // Overwriting slot 0 in list 0 from paint (`142`) to an unrelated attribute (`500`)
        // must also clear `paint_rgb` immediately.
        apply_wearable_attr_def(&mut wr, 0, 142, &mut changed);
        apply_wearable_attr_val(&mut wr, 0, salmon_bits, &mut changed);
        assert_eq!(wr.paint_rgb, 0xE9967A);
        changed = false;
        apply_wearable_attr_def(&mut wr, 0, 500, &mut changed);
        assert!(changed);
        assert_eq!(wr.paint_rgb, 0);
    }

    #[test]
    fn dynprop_model_index_override0_takes_precedence_and_clears_on_zero() {
        use super::{apply_dynprop_i32, DynamicPropState};
        use crate::datatable::TrackSlot;

        let mut dp = DynamicPropState::default();
        let mut changed = false;
        let mut parent_changed = false;

        apply_dynprop_i32(&mut dp, TrackSlot::ModelIndex, 913, 100, &mut changed, &mut parent_changed);
        assert!(changed);
        assert_eq!(dp.effective_model_index(), 913);

        // Valve `C_BaseEntity::ValidateModelIndex` (`c_baseentity.cpp:2524`):
        // `m_nModelIndexOverrides[VISION_MODE_NONE]` > 0 overrides `m_nModelIndex` (e.g. bday medkit 914).
        changed = false;
        apply_dynprop_i32(&mut dp, TrackSlot::ModelIndexOverride0, 914, 100, &mut changed, &mut parent_changed);
        assert!(changed);
        assert_eq!(dp.effective_model_index(), 914);

        // Clearing override back to 0 restores base `m_nModelIndex`.
        changed = false;
        apply_dynprop_i32(&mut dp, TrackSlot::ModelIndexOverride0, 0, 101, &mut changed, &mut parent_changed);
        assert!(changed);
        assert_eq!(dp.effective_model_index(), 913);
    }

    #[test]
    fn weapon_attr_tracks_festivizer_australium_paintkit_wear_seed_and_clears_on_truncate() {
        use super::{apply_weapon_attr_def, apply_weapon_attr_len, apply_weapon_attr_val, WeaponState};

        let mut w = WeaponState {
            active: true,
            item_def_index: 1151,
            item_id_low: 0x5743_E149,
            item_id_high: 0x0000_0002,
            ..Default::default()
        };
        assert_eq!(w.paintkit_seed(), 0x0000_0002_5743_E149);

        // Static list 0 slots 0..3: paintkit (834)=253, wear (725)=0.6 (Field-Tested=3),
        // festivized (2053)=1, australium (2027)=1
        apply_weapon_attr_def(&mut w, 0, 834);
        apply_weapon_attr_val(&mut w, 0, (253.0f32).to_bits());
        apply_weapon_attr_def(&mut w, 1, 725);
        apply_weapon_attr_val(&mut w, 1, (0.6f32).to_bits());
        apply_weapon_attr_def(&mut w, 2, 2053);
        apply_weapon_attr_val(&mut w, 2, (1.0f32).to_bits());
        apply_weapon_attr_def(&mut w, 3, 2027);
        apply_weapon_attr_val(&mut w, 3, (1.0f32).to_bits());

        assert_eq!(w.paintkit_id, 253);
        assert_eq!(w.paintkit_wear, 3);
        assert!(w.is_festivized);
        assert!(w.is_australium);

        // Dynamic list 1 slots 0..1 (`packed = 32, 33`): custom texture seed (866 / 867) overrides ItemID!
        apply_weapon_attr_def(&mut w, 32, 866);
        apply_weapon_attr_val(&mut w, 32, 0x1122_3344);
        apply_weapon_attr_def(&mut w, 33, 867);
        apply_weapon_attr_val(&mut w, 33, 0x0000_00AA);
        assert_eq!(w.paintkit_seed(), 0x0000_00AA_1122_3344);

        // Truncating list 1 back to 0 restores ItemID seed; truncating list 0 clears paintkit/festivizer/aussie
        apply_weapon_attr_len(&mut w, 1, 0);
        assert_eq!(w.paintkit_seed(), 0x0000_0002_5743_E149);
        apply_weapon_attr_len(&mut w, 0, 0);
        assert_eq!(w.paintkit_id, 0);
        assert_eq!(w.paintkit_wear, 0);
        assert!(!w.is_festivized);
        assert!(!w.is_australium);
    }
}
