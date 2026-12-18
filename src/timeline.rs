//! Compact, flat-array random-access TF2 demo timeline for instant (<1 ms)
//! forward/backward scrubbing and smooth high-refresh (360Hz+) sub-tick interpolation.

use crate::analyzer::{AnalyzerConfig, ClipWindow, Highlight, HighlightTracker, ScanMode};
use crate::bitreader::PaddedBuf;
use crate::datatable::{ClassKind, DataTables};
use crate::demo::{parse_header, DemoError, DemoFrame, DemoHeader, FrameIter};
use crate::entity::{
    decode_temp_entities, iter_u128_ones, read_usercmd_buttons, DecodedTempEvent, EntityWorld,
};
use crate::gameevent::{parse_player_death, parse_player_hurt, GameEventSchema, KnownEventKind};
use crate::netmsg::{read_net_message_fast, NetMessage};
use crate::stringtable::StringTableStore;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};

const EF_BONEMERGE: u16 = 0x0001;
const EF_NODRAW: u16 = 0x0020;

/// Compact per-player snapshot stored contiguously in a single flat buffer.
#[derive(Debug, Clone, Copy)]
pub struct PlayerSnapshot {
    pub entity_id: u8,
    pub team: u8,     // 2 = RED, 3 = BLU
    pub class_id: u8, // 1..=9
    pub flags: u8,    // bit0=alive, bit1=airborne, bit2=is_pov, bit3=ducking, bit4=jumping, bit5=airwalk, bit6=air_dashing
    pub health: i16,
    pub uber_pct: u8,
    pub weapon_model_index: u16,
    pub body: u16,
    pub clip1: i16,
    pub cond: u32,    // TF_COND_* bitmask (bits 0..31)
    pub origin: [f32; 3],
    pub vel: [f32; 3],
    pub pitch: f32,
    pub yaw: f32,
}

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
    pub fn is_invulnerable(self) -> bool {
        (self.cond & ((1 << 5) | (1 << 8))) != 0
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
    pub model_index: u16,
    pub team: u8,
    pub critical: bool,
    pub origin: [f32; 3],
    pub dir: [f32; 3],
    pub angles: [f32; 3],
}

/// Compact live dynamic entity snapshot (payload cart, sentries, dispensers, moving doors, ammo/health).
#[derive(Debug, Clone, Copy)]
pub struct DynamicPropSnapshot {
    pub entity_id: u16,
    pub model_index: u16,
    pub skin: i8,
    pub body: u16,
    pub team: u8,
    pub scale: f32,
    pub origin: [f32; 3],
    pub angles: [f32; 3],
}

/// Compact player cosmetic / hat / shield / backpack snapshot (`CTFWearable` bone-merged onto player).
#[derive(Debug, Clone, Copy)]
pub struct WearableSnapshot {
    pub owner_entity: u8,
    pub team: u8,
    pub skin: i8,
    pub model_index: u16,
}

/// Active Medigun healing beam connecting a Medic to their healing target.
#[derive(Debug, Clone, Copy)]
pub struct MediBeamSnapshot {
    pub healer_entity: u8,
    pub target_entity: u8,
    pub team: u8,
    pub uber_pct: u8,
}

/// First-person POV viewmodel state captured directly from `CTFViewModel` + `CTFWearableVM`.
#[derive(Debug, Clone, Copy, Default)]
pub struct PovViewModelSnapshot {
    pub arms_model_index: u16,
    pub weapon_model_index: u16,
    pub sequence: u16,
    pub skin: i8,
    pub visible: bool,
    pub seq_start_tick: i32,
    pub playback_rate: f32,
}

/// Recorded projectile detonation for deterministic explosion fireball/smoke FX.
#[derive(Debug, Clone, Copy)]
pub struct ExplosionEvent {
    pub tick: i32,
    pub pos: [f32; 3],
    pub team: u8,
    pub is_crit: bool,
    pub radius_scale: f32,
}

/// Recorded damage/kill shot for deterministic bullet tracer & hit-spark FX.
#[derive(Debug, Clone, Copy)]
pub struct TracerEvent {
    pub tick: i32,
    pub attacker_entity: u8,
    pub victim_entity: u8,
    pub start_pos: [f32; 3],
    pub end_pos: [f32; 3],
    pub team: u8,
    pub is_crit: bool,
    pub damage: i16,
}

/// Kill event indexed along the timeline for killfeed / marker rendering.
#[derive(Debug, Clone)]
pub struct KillMarker {
    pub tick: i32,
    pub attacker: String,
    pub victim: String,
    pub weapon: String,
    pub attacker_entity: u8,
    pub victim_entity: u8,
    pub attacker_team: u8,
    pub victim_team: u8,
}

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

/// Compact 8-byte timeline-indexed player animation event (sorted by `tick`).
#[derive(Debug, Clone, Copy)]
pub struct PlayerAnimEvent {
    pub tick: i32,
    pub entity_id: u8,
    pub kind: PlayerAnimEventKind,
    pub data: u16,
}

#[derive(Debug, Clone, Copy)]
pub struct TimelineTick {
    pub tick: i32,
    pub pov_origin: [f32; 3],
    pub pov_angles: [f32; 3],
    pub player_start: u32,
    pub player_len: u16,
    pub proj_start: u32,
    pub proj_len: u16,
    pub prop_start: u32,
    pub prop_len: u16,
    pub wearable_start: u32,
    pub wearable_len: u16,
    pub beam_start: u32,
    pub beam_len: u16,
    pub vm: PovViewModelSnapshot,
}

/// Interpolated scene state sampled at an arbitrary continuous demo tick `f64`.
#[derive(Debug, Clone, Default)]
pub struct SampledFrame {
    pub tick_f: f64,
    pub tick: i32,
    pub pov_origin: [f32; 3],
    pub pov_angles: [f32; 3],
    pub pov_viewmodel: PovViewModelSnapshot,
    pub players: Vec<PlayerSnapshot>,
    pub projectiles: Vec<ProjectileSnapshot>,
    pub dynamic_props: Vec<DynamicPropSnapshot>,
    pub wearables: Vec<WearableSnapshot>,
    pub medibeams: Vec<MediBeamSnapshot>,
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
    pub pov_classes: [bool; 10],
}

pub struct DemoTimeline {
    pub header: DemoHeader,
    pub tick_interval: f32,
    pub is_stv: bool,
    pub pov_entity_id: Option<u16>,
    pub player_names: Vec<String>,   // indexed by entity_id (0..128)
    pub model_precache: Vec<String>, // indexed by m_nModelIndex
    pub ticks: Vec<TimelineTick>,
    pub players_flat: Vec<PlayerSnapshot>,
    pub projectiles_flat: Vec<ProjectileSnapshot>,
    pub props_flat: Vec<DynamicPropSnapshot>,
    pub wearables_flat: Vec<WearableSnapshot>,
    pub medibeams_flat: Vec<MediBeamSnapshot>,
    pub explosions: Vec<ExplosionEvent>,
    pub tracers: Vec<TracerEvent>,
    pub kills: Vec<KillMarker>,
    pub anim_events: Vec<PlayerAnimEvent>,
    pub highlights: Vec<Highlight>,
    pub clips: Vec<ClipWindow>,
    pub used_models: UsedDemoModels,
}

#[inline(always)]
fn bit4096_test_and_set(bits: &mut [u64; 64], idx: u16) -> bool {
    let i = idx as usize;
    if i >= 4096 {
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
        Self::load_with_models_hook(path, pov_only_highlights, |_, _| {})
    }

    /// Same as `DemoTimeline::load`, but invokes `on_models_ready(model_precache, used_models)`
    /// immediately after the frame loop finishes — BEFORE highlight finalization and trajectory
    /// smoothing — so callers can kick off `ClassModelPack::load_for_used_models` in parallel!
    pub fn load_with_models_hook<F>(
        path: &Path,
        pov_only_highlights: bool,
        on_models_ready: F,
    ) -> Result<Self, DemoError>
    where
        F: FnOnce(Vec<String>, UsedDemoModels),
    {
        let buf = PaddedBuf::from_file(path)?;
        let header = parse_header(&buf)?;

        let mut cfg = AnalyzerConfig::default();
        cfg.mode = ScanMode::FullSpatial;
        cfg.pov_only = pov_only_highlights;
        let mut tracker = HighlightTracker::new(cfg);

        let mut iter = FrameIter::new(&buf);
        let mut schema = GameEventSchema::default();
        let mut st = StringTableStore::default();
        let mut dt = DataTables::default();
        let mut world = EntityWorld::new();

        let mut tick_interval = 0.015f32;
        let mut is_stv = false;
        let mut pov_entity_id: Option<u16> = None;

        let est_ticks = (header.playback_ticks.max(1024) as usize).min(200_000);
        let mut ticks: Vec<TimelineTick> = Vec::with_capacity(est_ticks);
        let mut players_flat: Vec<PlayerSnapshot> = Vec::with_capacity(est_ticks * 16);
        let mut player_sim_ticks: Vec<i32> = Vec::with_capacity(est_ticks * 16);
        let mut projectiles_flat: Vec<ProjectileSnapshot> = Vec::with_capacity(est_ticks * 2);
        let mut props_flat: Vec<DynamicPropSnapshot> = Vec::with_capacity((est_ticks * 2).min(512_000));
        let mut wearables_flat: Vec<WearableSnapshot> = Vec::with_capacity((est_ticks / 4).max(4096).min(256_000));
        let mut medibeams_flat: Vec<MediBeamSnapshot> = Vec::with_capacity(est_ticks);
        let mut explosions: Vec<ExplosionEvent> = Vec::with_capacity(256);
        let mut tracers: Vec<TracerEvent> = Vec::with_capacity(1024);
        let mut prev_projs: Vec<(u16, [f32; 3], u8, bool, u16)> = Vec::with_capacity(16);
        let mut vanished_scratch: Vec<(u16, [f32; 3], u8, bool, u16)> = Vec::with_capacity(16);
        let mut kills: Vec<KillMarker> = Vec::with_capacity(256);
        let mut anim_events: Vec<PlayerAnimEvent> = Vec::with_capacity(2048);
        let mut te_scratch: Vec<DecodedTempEvent> = Vec::with_capacity(16);
        // Per-entity dedup tick for AttackPrimary/Secondary so CTEPlayerAnimEvent + CTEFireBullets
        // firing on the exact same tick for the same shot never emit duplicate events.
        let mut last_atk1_tick = [i32::MIN / 2; 128];
        let mut last_atk2_tick = [i32::MIN / 2; 128];
        // POV-demo synthesis state (`TE_PlayerAnimEvent` & `TE_FireBullets` exclude the local POV client!)
        let mut pov_last_in_attack_tick = i32::MIN / 2;
        let mut pov_last_in_attack2_tick = i32::MIN / 2;
        let mut pov_prev_weapon_ehandle = 0u32;
        let mut pov_weapon_switch_tick = i32::MIN / 2;
        let mut pov_prev_clip = -1i16;
        let mut pov_last_vm_seq_start = i32::MIN / 2;
        let mut seen_pov_proj_spawn = vec![i32::MIN; 2048];

        // O(1) L1-resident deduplication of used model indices during snapshotting
        let mut used_models = UsedDemoModels::default();
        let mut weapon_seen = [0u64; 64];
        let mut wearable_seen = [0u64; 64];
        let mut proj_seen_s0 = [0u64; 64];
        let mut proj_seen_s1 = [0u64; 64];
        let mut prop_seen_s0 = [0u64; 64];
        let mut prop_seen_s1 = [0u64; 64];
        let mut prop_other_skins: Vec<(u16, i32)> = Vec::new();
        let mut uber_by_owner = [0u8; 128];
        let mut last_prop_slice: (u32, u16) = (0, 0);
        let mut last_props_had_player_parent = false;
        let mut last_wearable_slice: (u32, u16) = (0, 0);
        let mut last_wearable_player_sig: (u128, u128, u128) = (0, 0, 0);
        let mut has_wearable_slice = false;
        let mut has_prop_slice = false;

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
                            NetMessage::ServerInfo(info) => {
                                if info.tick_interval > 0.0 {
                                    tick_interval = info.tick_interval;
                                }
                                is_stv = info.is_hltv || info.is_replay;
                                if !is_stv {
                                    pov_entity_id = Some(info.player_slot as u16 + 1);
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
                                                    let kind = match event {
                                                        0 | 2 => Some(PlayerAnimEventKind::AttackPrimary),
                                                        1 => Some(PlayerAnimEventKind::AttackSecondary),
                                                        3 => Some(PlayerAnimEventKind::Reload),
                                                        4 => Some(PlayerAnimEventKind::ReloadLoop),
                                                        5 => Some(PlayerAnimEventKind::ReloadEnd),
                                                        6 => Some(PlayerAnimEventKind::Jump),
                                                        9..=14 => Some(PlayerAnimEventKind::Flinch),
                                                        15 => Some(PlayerAnimEventKind::DoubleJump),
                                                        23 => Some(PlayerAnimEventKind::AttackPre),
                                                        24 => Some(PlayerAnimEventKind::AttackPost),
                                                        39 => Some(PlayerAnimEventKind::AttackPrimarySuper),
                                                        _ => None,
                                                    };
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
                                                            entity_id,
                                                            kind: k,
                                                            data: ev_data,
                                                        });
                                                    }
                                                }
                                                DecodedTempEvent::FireBullets {
                                                    entity_id,
                                                    weapon_id,
                                                    mode,
                                                    delay_cs,
                                                } => {
                                                    // Exact Valve `tf_fx_shared.cpp:196`: skip Minigun (18),
                                                    // which drives its firing gesture via CTEPlayerAnimEvent.
                                                    if weapon_id == 18 {
                                                        continue;
                                                    }
                                                    let delay_t = if delay_cs != 0 && tick_interval > 0.0 {
                                                        ((delay_cs as f32 * 0.01) / tick_interval).round() as i32
                                                    } else {
                                                        0
                                                    };
                                                    let ev_tick = (tick + delay_t).max(0);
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
                                                        entity_id,
                                                        kind: k,
                                                        data: weapon_id,
                                                    });
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            NetMessage::GameEvent { mut data } => {
                                if let Some((desc, vals)) = schema.decode_event(&mut data, false)? {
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
                                                    if let (Some(ap), Some(vp)) = (
                                                        world.players.get(aeid),
                                                        world.players.get(veid),
                                                    ) {
                                                        if ap.in_pvs
                                                            && vp.in_pvs
                                                            && ap.origin != [0.0; 3]
                                                            && vp.origin != [0.0; 3]
                                                        {
                                                            let s_pos = [
                                                                ap.origin[0],
                                                                ap.origin[1],
                                                                ap.origin[2] + ap.view_offset_z.clamp(32.0, 74.0) - 4.0,
                                                            ];
                                                            let e_pos = [
                                                                vp.origin[0],
                                                                vp.origin[1],
                                                                vp.origin[2] + 44.0,
                                                            ];
                                                            let dsq = dist3_sq(s_pos, e_pos);
                                                            if dsq > 24.0 * 24.0 && dsq < 4200.0 * 4200.0 {
                                                                tracers.push(TracerEvent {
                                                                    tick,
                                                                    attacker_entity: aeid as u8,
                                                                    victim_entity: veid as u8,
                                                                    start_pos: s_pos,
                                                                    end_pos: e_pos,
                                                                    team: ap.team as u8,
                                                                    is_crit: ev.crit || ev.minicrit,
                                                                    damage: ev.damage,
                                                                });
                                                            }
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
                                            if (ev.death_flags & 32) == 0 {
                                                let atk_info = st.players_by_userid.get(&ev.attacker);
                                                let vic_info = st.players_by_userid.get(&ev.userid);
                                                let atk_eid = atk_info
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
                                                let vic_team = world
                                                    .players
                                                    .get(vic_eid as usize)
                                                    .map(|p| p.team as u8)
                                                    .unwrap_or(0);
                                                kills.push(KillMarker {
                                                    tick,
                                                    attacker: atk_info
                                                        .map(|p| p.name.clone())
                                                        .unwrap_or_default(),
                                                    victim: vic_info
                                                        .map(|p| p.name.clone())
                                                        .unwrap_or_default(),
                                                    weapon: ev.weapon,
                                                    attacker_entity: atk_eid,
                                                    victim_entity: vic_eid,
                                                    attacker_team: atk_team,
                                                    victim_team: vic_team,
                                                });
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
                                        _ => {}
                                    }
                                }
                            }
                            _ => {}
                        }
                    }

                    if !is_signon && saw_entities && tick >= 0 {
                        let mut pov_origin = cmd_info.active_origin();
                        let pov_angles = cmd_info.active_view_angles();
                        if let Some(pov_eid) = pov_entity_id {
                            if let Some(p) = world.players.get(pov_eid as usize) {
                                if p.in_pvs && p.life_state == 0 && pov_origin != [0.0; 3] {
                                    pov_origin[2] += p.view_offset_z;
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
                                    let t = m.healing_target as usize;
                                    if h >= 1
                                        && h < world.players.len()
                                        && t >= 1
                                        && t < world.players.len()
                                        && h != t
                                        && world.players[h].in_pvs
                                        && world.players[h].life_state == 0
                                        && world.players[t].in_pvs
                                        && world.players[t].life_state == 0
                                    {
                                        medibeams_flat.push(MediBeamSnapshot {
                                            healer_entity: h as u8,
                                            target_entity: t as u8,
                                            team: world.players[h].team as u8,
                                            uber_pct: pct,
                                        });
                                    }
                                }
                            }
                        }
                        let beam_len = (medibeams_flat.len() as u32 - beam_start) as u16;

                        let player_start = players_flat.len() as u32;
                        let mut cur_alive_mask = 0u128;
                        let mut cur_team_lo = 0u128;
                        let mut cur_team_hi = 0u128;
                        for eid in iter_u128_ones(world.active_players & !1u128) {
                            let p = &world.players[eid];
                            if p.in_pvs && p.life_state == 0 {
                                let bit = 1u128 << eid;
                                cur_alive_mask |= bit;
                                if (p.team & 1) != 0 {
                                    cur_team_lo |= bit;
                                }
                                if (p.team & 2) != 0 {
                                    cur_team_hi |= bit;
                                }
                            }
                            if p.origin == [0.0; 3] {
                                continue;
                            }
                            let is_pov = pov_entity_id == Some(eid as u16);
                            let mut flags = 0u8;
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
                            let (pitch, yaw) = if is_pov {
                                (pov_angles[0], pov_angles[1])
                            } else {
                                (p.eye_pitch, p.eye_yaw)
                            };
                            let uber = if has_mediguns { uber_by_owner[eid] } else { 0 };
                            let weapon_model_index = world.player_weapon_model_index(eid);
                            if weapon_model_index != 0
                                && bit4096_test_and_set(&mut weapon_seen, weapon_model_index)
                            {
                                used_models.weapons.push(weapon_model_index);
                            }
                            if is_pov && p.class_id >= 1 && p.class_id <= 9 {
                                used_models.pov_classes[p.class_id as usize] = true;
                            }
                            let clip1 = world.player_weapon_clip(eid);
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
                                            entity_id: eid as u8,
                                            kind: PlayerAnimEventKind::AttackPrimary,
                                            data: 0,
                                        });
                                    }
                                    pov_prev_clip = clip1;
                                } else {
                                    pov_prev_clip = clip1;
                                }
                            }
                            players_flat.push(PlayerSnapshot {
                                entity_id: eid as u8,
                                team: p.team as u8,
                                class_id: p.class_id as u8,
                                flags,
                                health: p.health.clamp(-32768, 32767) as i16,
                                uber_pct: uber,
                                weapon_model_index,
                                body: p.body,
                                clip1,
                                cond: p.player_cond,
                                origin: p.origin,
                                vel: p.velocity,
                                pitch,
                                yaw,
                            });
                            player_sim_ticks.push(if p.has_sim_tick {
                                p.sim_tick
                            } else {
                                i32::MIN
                            });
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
                        let player_len = (players_flat.len() as u32 - player_start) as u16;

                        let proj_start = projectiles_flat.len() as u32;
                        for eid in world.active_projectiles.iter_ones() {
                            let pr = &world.projectiles[eid];
                            if !pr.active || pr.origin == [0.0; 3] {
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
                                            entity_id: pe as u8,
                                            kind: PlayerAnimEventKind::AttackPrimary,
                                            data: 0,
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
                                if bit4096_test_and_set(&mut proj_seen_s0, pr.model_index) {
                                    used_models.projs.push((pr.model_index, 0));
                                }
                                if owner_team == 3
                                    && bit4096_test_and_set(&mut proj_seen_s1, pr.model_index)
                                {
                                    used_models.projs.push((pr.model_index, 1));
                                }
                            }
                            projectiles_flat.push(ProjectileSnapshot {
                                entity_id: eid as u16,
                                model_index: pr.model_index,
                                team: owner_team,
                                critical: pr.critical,
                                origin: pr.origin,
                                dir: [1.0, 0.0, 0.0],
                                angles: pr.angles,
                            });
                        }
                        let proj_len = (projectiles_flat.len() as u32 - proj_start) as u16;

                        let (prop_start, prop_len) =
                            if has_prop_slice && !world.props_dirty && !last_props_had_player_parent {
                                last_prop_slice
                            } else {
                                let ps = props_flat.len() as u32;
                                let mut had_player_parent = false;
                                for eid in world.active_dynamic_props.iter_ones() {
                                    let dp = &world.dynamic_props[eid];
                                    if !dp.active
                                        || dp.model_index == 0
                                        || (dp.effects & (EF_NODRAW | EF_BONEMERGE)) != 0
                                    {
                                        continue;
                                    }
                                    // Check if move_parent chain touches any player slot (< 128)
                                    let mut par = dp.move_parent as usize;
                                    let mut d = 0;
                                    while par > 0 && par < 2048 && d < 4 {
                                        d += 1;
                                        if par < world.players.len() {
                                            had_player_parent = true;
                                            break;
                                        }
                                        if world.dynamic_props[par].active {
                                            par = world.dynamic_props[par].move_parent as usize;
                                        } else {
                                            break;
                                        }
                                    }
                                    let Some((w_orig, w_ang)) =
                                        world.resolve_dynamic_prop_world(eid)
                                    else {
                                        continue;
                                    };
                                    if w_orig == [0.0; 3] {
                                        continue;
                                    }
                                    let mi = dp.model_index;
                                    let sk = dp.skin as i32;
                                    if sk == 0 {
                                        if bit4096_test_and_set(&mut prop_seen_s0, mi) {
                                            used_models.props.push((mi, 0));
                                        }
                                    } else if sk == 1 {
                                        if bit4096_test_and_set(&mut prop_seen_s1, mi) {
                                            used_models.props.push((mi, 1));
                                        }
                                    } else if !prop_other_skins.contains(&(mi, sk)) {
                                        prop_other_skins.push((mi, sk));
                                        used_models.props.push((mi, sk));
                                    }
                                    props_flat.push(DynamicPropSnapshot {
                                        entity_id: eid as u16,
                                        model_index: mi,
                                        skin: dp.skin,
                                        body: dp.body,
                                        team: dp.team,
                                        scale: dp.scale,
                                        origin: w_orig,
                                        angles: w_ang,
                                    });
                                }
                                let pl = (props_flat.len() as u32 - ps) as u16;
                                world.props_dirty = false;
                                last_props_had_player_parent = had_player_parent;
                                last_prop_slice = (ps, pl);
                                has_prop_slice = true;
                                (ps, pl)
                            };

                        // Snapshot active player cosmetics & hats (`CTFWearable`) — O(1) reuse when unchanged!
                        let cur_wearable_sig = (cur_alive_mask, cur_team_lo, cur_team_hi);
                        let (wearable_start, wearable_len) = if has_wearable_slice
                            && !world.wearables_dirty
                            && cur_wearable_sig == last_wearable_player_sig
                        {
                            last_wearable_slice
                        } else {
                            let ws = wearables_flat.len() as u32;
                            for eid in world.active_wearables.iter_ones() {
                                let wr = &world.wearables[eid];
                                if !wr.active
                                    || wr.model_index == 0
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
                                let pl = &world.players[owner];
                                if !pl.in_pvs || pl.life_state != 0 {
                                    continue;
                                }
                                let team = if wr.team != 0 { wr.team } else { pl.team as u8 };
                                if bit4096_test_and_set(&mut wearable_seen, wr.model_index) {
                                    used_models.wearables.push(wr.model_index);
                                }
                                wearables_flat.push(WearableSnapshot {
                                    owner_entity: owner as u8,
                                    team,
                                    skin: wr.skin,
                                    model_index: wr.model_index,
                                });
                            }
                            let wl = (wearables_flat.len() as u32 - ws) as u16;
                            world.wearables_dirty = false;
                            last_wearable_player_sig = cur_wearable_sig;
                            last_wearable_slice = (ws, wl);
                            has_wearable_slice = true;
                            (ws, wl)
                        };

                        // Detect projectile detonations (explosive projectile vanished from active set)
                        if !prev_projs.is_empty() || proj_len > 0 {
                            let cur_slice = &projectiles_flat
                                [proj_start as usize..proj_start as usize + proj_len as usize];
                            vanished_scratch.clear();
                            for &(peid, ppos, pteam, pcrit, pmi) in &prev_projs {
                                if !cur_slice.iter().any(|p| p.entity_id == peid) {
                                    vanished_scratch.push((peid, ppos, pteam, pcrit, pmi));
                                }
                            }
                            // Guard against round-restart mass entity cleanup
                            if !vanished_scratch.is_empty() && vanished_scratch.len() <= 4 {
                                for &(_, ppos, pteam, pcrit, pmi) in &vanished_scratch {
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
                                        let r_scale = if mpath.contains("flare") { 0.45 } else { 1.0 };
                                        explosions.push(ExplosionEvent {
                                            tick,
                                            pos: ppos,
                                            team: pteam,
                                            is_crit: pcrit,
                                            radius_scale: r_scale,
                                        });
                                    }
                                }
                            }
                            prev_projs.clear();
                            for pr in cur_slice {
                                prev_projs.push((
                                    pr.entity_id,
                                    pr.origin,
                                    pr.team,
                                    pr.critical,
                                    pr.model_index,
                                ));
                            }
                        }

                        // Snapshot POV first-person viewmodel state
                        let mut vm_snap = PovViewModelSnapshot::default();
                        if let Some(pov_eid) = pov_entity_id {
                            let pov_alive = world
                                .players
                                .get(pov_eid as usize)
                                .map(|p| p.in_pvs && p.life_state == 0)
                                .unwrap_or(false);
                            if pov_alive {
                                if let Some((_, vm, wmi)) = world.resolve_pov_viewmodel(pov_eid) {
                                    vm_snap = PovViewModelSnapshot {
                                        arms_model_index: vm.model_index,
                                        weapon_model_index: wmi,
                                        sequence: vm.sequence,
                                        skin: vm.skin,
                                        visible: true,
                                        seq_start_tick: vm.seq_start_tick,
                                        playback_rate: vm.playback_rate,
                                    };
                                } else {
                                    let wmi = world.player_weapon_model_index(pov_eid as usize);
                                    if wmi != 0 {
                                        vm_snap = PovViewModelSnapshot {
                                            arms_model_index: 0,
                                            weapon_model_index: wmi,
                                            sequence: 0,
                                            skin: 0,
                                            visible: true,
                                            seq_start_tick: tick,
                                            playback_rate: 1.0,
                                        };
                                    }
                                }
                            }
                        }
                        if vm_snap.visible {
                            if let Some(pov_eid) = pov_entity_id {
                                if !is_stv {
                                    let pe = (pov_eid as usize).min(127);
                                    if vm_snap.seq_start_tick != pov_last_vm_seq_start
                                        && vm_snap.seq_start_tick >= tick - 2
                                    {
                                        pov_last_vm_seq_start = vm_snap.seq_start_tick;
                                        if tick - pov_weapon_switch_tick > 12 {
                                            if tick - pov_last_in_attack_tick <= 6
                                                && tick - last_atk1_tick[pe] >= 4
                                            {
                                                last_atk1_tick[pe] = tick;
                                                anim_events.push(PlayerAnimEvent {
                                                    tick,
                                                    entity_id: pe as u8,
                                                    kind: PlayerAnimEventKind::AttackPrimary,
                                                    data: 0,
                                                });
                                            } else if tick - pov_last_in_attack2_tick <= 6
                                                && tick - last_atk2_tick[pe] >= 4
                                            {
                                                last_atk2_tick[pe] = tick;
                                                anim_events.push(PlayerAnimEvent {
                                                    tick,
                                                    entity_id: pe as u8,
                                                    kind: PlayerAnimEventKind::AttackSecondary,
                                                    data: 0,
                                                });
                                            }
                                        }
                                    } else if tick - pov_last_in_attack_tick <= 2
                                        && tick - pov_weapon_switch_tick > 12
                                        && tick - last_atk1_tick[pe] >= 12
                                    {
                                        // Continuous POV fire (Heavy Minigun / Pyro Flamethrower looping VM)
                                        let pov_cls = world
                                            .players
                                            .get(pe)
                                            .map(|p| p.class_id)
                                            .unwrap_or(0);
                                        if pov_cls == 6 || pov_cls == 7 {
                                            last_atk1_tick[pe] = tick;
                                            anim_events.push(PlayerAnimEvent {
                                                tick,
                                                entity_id: pe as u8,
                                                kind: PlayerAnimEventKind::AttackPrimary,
                                                data: 0,
                                            });
                                        }
                                    }
                                }
                            }
                            if vm_snap.weapon_model_index != 0
                                && bit4096_test_and_set(&mut weapon_seen, vm_snap.weapon_model_index)
                            {
                                used_models.weapons.push(vm_snap.weapon_model_index);
                            }
                            if vm_snap.arms_model_index != 0 {
                                if let Some((_, seqs)) = used_models
                                    .vm_seqs_by_arm_mi
                                    .iter_mut()
                                    .find(|(mi, _)| *mi == vm_snap.arms_model_index)
                                {
                                    if !seqs.contains(&vm_snap.sequence) {
                                        seqs.push(vm_snap.sequence);
                                    }
                                } else {
                                    used_models
                                        .vm_seqs_by_arm_mi
                                        .push((vm_snap.arms_model_index, vec![vm_snap.sequence]));
                                }
                            }
                        }

                        if let Some(last) = ticks.last_mut() {
                            if last.tick == tick {
                                *last = TimelineTick {
                                    tick,
                                    pov_origin,
                                    pov_angles,
                                    player_start,
                                    player_len,
                                    proj_start,
                                    proj_len,
                                    prop_start,
                                    prop_len,
                                    wearable_start,
                                    wearable_len,
                                    beam_start,
                                    beam_len,
                                    vm: vm_snap,
                                };
                                continue;
                            }
                        }

                        ticks.push(TimelineTick {
                            tick,
                            pov_origin,
                            pov_angles,
                            player_start,
                            player_len,
                            proj_start,
                            proj_len,
                            prop_start,
                            prop_len,
                            wearable_start,
                            wearable_len,
                            beam_start,
                            beam_len,
                            vm: vm_snap,
                        });
                    }
                }
                _ => {}
            }
        }

        // Notify callers of all referenced models right now so `ClassModelPack` can load in parallel
        // with highlight finalization + `smooth_player_trajectories` (saving ~50 ms on large demos!).
        on_models_ready(st.model_precache.clone(), used_models.clone());

        let (_total_kills, _player_stats, highlights, clips) = tracker.finish(pov_entity_id, &st);

        let mut player_names = vec![String::new(); 128];
        for (eid, info) in &st.players_by_entity {
            if (*eid as usize) < player_names.len() {
                player_names[*eid as usize] = info.name.clone();
            }
        }

        // Back-fill any unknown killfeed team colors (for players killed outside POV PVS)
        // using teams observed anywhere in the demo timeline!
        let mut known_team = [0u8; 128];
        for ps in &players_flat {
            if (ps.entity_id as usize) < known_team.len() && ps.team != 0 {
                known_team[ps.entity_id as usize] = ps.team;
            }
        }
        for k in &mut kills {
            if k.attacker_team == 0 && (k.attacker_entity as usize) < known_team.len() {
                k.attacker_team = known_team[k.attacker_entity as usize];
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
        let _ = ClassKind::Other;

        // Resample non-POV player trajectories across genuine simulation-tick keyframes
        // (eliminating client-choke/updaterate stall-lurch jitter) and compute clean velocities
        // (replacing stale frozen `DT_LocalPlayerExclusive::m_vecVelocity`).
        smooth_player_trajectories(&ticks, &mut players_flat, &player_sim_ticks, tick_interval);

        // Compute authentic TF2 `HandleJumping` flags (`jumping` vs `airwalk`) across smoothed
        // velocities and synthesize deterministic `Jump`/`DoubleJump`/`JumpLand` timeline events.
        finalize_player_jump_and_anim_events(&ticks, &mut players_flat, &mut anim_events, tick_interval);

        Ok(Self {
            header,
            tick_interval,
            is_stv,
            pov_entity_id,
            player_names,
            model_precache: st.model_precache,
            ticks,
            players_flat,
            projectiles_flat,
            props_flat,
            wearables_flat,
            medibeams_flat,
            explosions,
            tracers,
            kills,
            anim_events,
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

    /// Instant O(log N) lookup + smooth sub-tick linear/angular interpolation into `out`.
    pub fn sample_into(&self, tick_f: f64, out: &mut SampledFrame) {
        out.players.clear();
        out.projectiles.clear();
        out.dynamic_props.clear();
        out.wearables.clear();
        out.medibeams.clear();
        out.pov_viewmodel = PovViewModelSnapshot::default();
        if self.ticks.is_empty() {
            return;
        }
        let clamped = tick_f.clamp(self.min_tick() as f64, self.max_tick() as f64);
        out.tick_f = clamped;
        let target = clamped.floor() as i32;
        out.tick = target;

        let idx = match self.ticks.binary_search_by_key(&target, |t| t.tick) {
            Ok(i) => i,
            Err(i) => i.saturating_sub(1),
        };
        let a = &self.ticks[idx];
        let b = self.ticks.get(idx + 1).unwrap_or(a);

        let span = (b.tick - a.tick) as f64;
        let alpha = if span > 0.0 && span <= 16.0 {
            ((clamped - a.tick as f64) / span).clamp(0.0, 1.0) as f32
        } else {
            0.0
        };

        // Guard against camera teleport interpolation
        if dist3_sq(a.pov_origin, b.pov_origin) < 256.0 * 256.0 {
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

        let pa = &self.players_flat[a.player_start as usize..a.player_start as usize + a.player_len as usize];
        let pb = &self.players_flat[b.player_start as usize..b.player_start as usize + b.player_len as usize];

        for &sa in pa {
            let mut snap = sa;
            if let Some(&sb) = pb.iter().find(|x| x.entity_id == sa.entity_id) {
                let dsq = dist3_sq(sa.origin, sb.origin);
                if dsq < 192.0 * 192.0 {
                    if alpha > 0.0 {
                        snap.origin = lerp3(sa.origin, sb.origin, alpha);
                        snap.vel = lerp3(sa.vel, sb.vel, alpha);
                        snap.pitch = lerp_angle(sa.pitch, sb.pitch, alpha);
                        snap.yaw = lerp_angle(sa.yaw, sb.yaw, alpha);
                    }
                }
            }
            out.players.push(snap);
        }

        let pra = &self.projectiles_flat[a.proj_start as usize..a.proj_start as usize + a.proj_len as usize];
        let prb = &self.projectiles_flat[b.proj_start as usize..b.proj_start as usize + b.proj_len as usize];
        for &sa in pra {
            let mut snap = sa;
            if let Some(&sb) = prb.iter().find(|x| x.entity_id == sa.entity_id) {
                let dsq = dist3_sq(sa.origin, sb.origin);
                if dsq < 256.0 * 256.0 {
                    if alpha > 0.0 {
                        snap.origin = lerp3(sa.origin, sb.origin, alpha);
                        snap.angles = [
                            lerp_angle(sa.angles[0], sb.angles[0], alpha),
                            lerp_angle(sa.angles[1], sb.angles[1], alpha),
                            lerp_angle(sa.angles[2], sb.angles[2], alpha),
                        ];
                    }
                    if dsq > 1e-4 {
                        let inv = 1.0 / dsq.sqrt();
                        snap.dir = [
                            (sb.origin[0] - sa.origin[0]) * inv,
                            (sb.origin[1] - sa.origin[1]) * inv,
                            (sb.origin[2] - sa.origin[2]) * inv,
                        ];
                    }
                }
            }
            out.projectiles.push(snap);
        }

        let dpa = &self.props_flat[a.prop_start as usize..a.prop_start as usize + a.prop_len as usize];
        let dpb = &self.props_flat[b.prop_start as usize..b.prop_start as usize + b.prop_len as usize];
        for &sa in dpa {
            let mut snap = sa;
            if alpha > 0.0 {
                if let Some(&sb) = dpb.iter().find(|x| x.entity_id == sa.entity_id) {
                    if dist3_sq(sa.origin, sb.origin) < 256.0 * 256.0 {
                        snap.origin = lerp3(sa.origin, sb.origin, alpha);
                        snap.angles = [
                            lerp_angle(sa.angles[0], sb.angles[0], alpha),
                            lerp_angle(sa.angles[1], sb.angles[1], alpha),
                            lerp_angle(sa.angles[2], sb.angles[2], alpha),
                        ];
                    }
                }
            }
            out.dynamic_props.push(snap);
        }

        out.pov_viewmodel = a.vm;
        let wa = &self.wearables_flat
            [a.wearable_start as usize..a.wearable_start as usize + a.wearable_len as usize];
        out.wearables.extend_from_slice(wa);

        let ba = &self.medibeams_flat
            [a.beam_start as usize..a.beam_start as usize + a.beam_len as usize];
        out.medibeams.extend_from_slice(ba);
    }

    /// Sample up to `max_pts` recent historical positions for a live projectile (head -> tail),
    /// enabling deterministic curling rocket smoke/flare trails during forward, backward, or paused playback!
    pub fn sample_projectile_trail(
        &self,
        entity_id: u16,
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
            if let Some(p) = pr_slice.iter().find(|x| x.entity_id == entity_id) {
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
        let end = self.anim_events.partition_point(|e| e.tick <= max_tick);
        if start < end {
            &self.anim_events[start..end]
        } else {
            &[]
        }
    }
}

/// Finalize per-player TF2 jump/airwalk flags (using smoothed vertical velocities) and synthesize
/// deterministic `Jump`, `DoubleJump`, and `JumpLand` timeline events matching Valve's
/// `CTFPlayerAnimState::HandleJumping` (`tf_playeranimstate.cpp:1427-1538`).
fn finalize_player_jump_and_anim_events(
    ticks: &[TimelineTick],
    players_flat: &mut [PlayerSnapshot],
    anim_events: &mut Vec<PlayerAnimEvent>,
    tick_interval: f32,
) {
    if ticks.is_empty() || players_flat.is_empty() {
        return;
    }

    anim_events.sort_by_key(|e| (e.tick, e.entity_id));

    let mut jump_ev_ticks: [Vec<i32>; 128] = std::array::from_fn(|_| Vec::new());
    let mut djump_ev_ticks: [Vec<i32>; 128] = std::array::from_fn(|_| Vec::new());
    for ev in anim_events.iter() {
        let eid = ev.entity_id as usize;
        if eid >= 1 && eid < 128 {
            match ev.kind {
                PlayerAnimEventKind::Jump => jump_ev_ticks[eid].push(ev.tick),
                PlayerAnimEventKind::DoubleJump => djump_ev_ticks[eid].push(ev.tick),
                _ => {}
            }
        }
    }

    let mut last_seen_tick = [i32::MIN / 2; 128];
    let mut in_jump = [false; 128];
    let mut jump_start_tick = [0i32; 128];
    let mut in_airwalk = [false; 128];
    let mut prev_prop_jumping = [false; 128];
    let mut prev_air_dash = [false; 128];
    let mut jump_cursor = [0usize; 128];
    let mut djump_cursor = [0usize; 128];
    // Per-entity ring buffer of `(tick, crouch_compensated_z)` for non-POV `true_vz` estimation.
    // Subtracting TF2's +20 HU mid-air crouch-tuck (`FinishDuck`) prevents normal crouch-jumps
    // from producing a fake +400 HU/s spike that would falsely trigger `airwalk`.
    const Z_HIST: usize = 4;
    let mut z_hist_t = [[i32::MIN / 2; Z_HIST]; 128];
    let mut z_hist_z = [[0.0f32; Z_HIST]; 128];
    let mut z_hist_len = [0usize; 128];
    let mut prev_ducking = [false; 128];
    let mut duck_change_tick = [i32::MIN / 2; 128];
    let mut high_vz_streak = [0u8; 128];
    let mut extra_events: Vec<PlayerAnimEvent> = Vec::with_capacity(512);

    for tk in ticks {
        let t = tk.tick;
        let start = tk.player_start as usize;
        let end = start + tk.player_len as usize;
        if end > players_flat.len() {
            continue;
        }
        for ps in &mut players_flat[start..end] {
            let eid = ps.entity_id as usize;
            if eid == 0 || eid >= 128 {
                continue;
            }
            let alive = ps.is_alive();
            let gap = t - last_seen_tick[eid];
            if !alive || gap > 16 || gap < 0 {
                in_jump[eid] = false;
                in_airwalk[eid] = false;
                prev_prop_jumping[eid] = false;
                prev_air_dash[eid] = false;
                prev_ducking[eid] = false;
                duck_change_tick[eid] = i32::MIN / 2;
                high_vz_streak[eid] = 0;
                z_hist_len[eid] = 0;
                while jump_cursor[eid] < jump_ev_ticks[eid].len()
                    && jump_ev_ticks[eid][jump_cursor[eid]] < t
                {
                    jump_cursor[eid] += 1;
                }
                while djump_cursor[eid] < djump_ev_ticks[eid].len()
                    && djump_ev_ticks[eid][djump_cursor[eid]] < t
                {
                    djump_cursor[eid] += 1;
                }
                if !alive {
                    ps.flags &= !(16 | 32);
                    last_seen_tick[eid] = t;
                    continue;
                }
            }
            last_seen_tick[eid] = t;

            // Consume any CTEPlayerAnimEvent Jump/DoubleJump occurring up to tick `t`
            let mut saw_jump_ev = false;
            let mut jump_ev_t = t;
            while jump_cursor[eid] < jump_ev_ticks[eid].len()
                && jump_ev_ticks[eid][jump_cursor[eid]] <= t
            {
                saw_jump_ev = true;
                jump_ev_t = jump_ev_ticks[eid][jump_cursor[eid]];
                jump_cursor[eid] += 1;
            }

            let mut saw_djump_ev = false;
            let mut djump_ev_t = t;
            while djump_cursor[eid] < djump_ev_ticks[eid].len()
                && djump_ev_ticks[eid][djump_cursor[eid]] <= t
            {
                saw_djump_ev = true;
                djump_ev_t = djump_ev_ticks[eid][djump_cursor[eid]];
                djump_cursor[eid] += 1;
            }

            let prop_jumping = (ps.flags & 16) != 0;
            let prop_air_dash = (ps.flags & 64) != 0;
            let airborne = ps.is_airborne();
            let ducking = ps.is_ducking();
            if ducking != prev_ducking[eid] {
                duck_change_tick[eid] = t;
                prev_ducking[eid] = ducking;
            }

            // Estimate crouch-tuck-free vertical velocity for non-POV players (POV has exact m_vecVelocity.z)
            let z_eff = ps.origin[2] - if airborne && ducking { 20.0 } else { 0.0 };
            let true_vz = if ps.is_pov() {
                ps.vel[2]
            } else {
                let mut vz = 0.0f32;
                let n = z_hist_len[eid];
                if n > 0 {
                    let dt_t = t - z_hist_t[eid][0];
                    if dt_t >= 2 && dt_t <= 12 {
                        vz = (z_eff - z_hist_z[eid][0]) / (dt_t as f32 * tick_interval);
                    }
                }
                if n < Z_HIST {
                    z_hist_t[eid][n] = t;
                    z_hist_z[eid][n] = z_eff;
                    z_hist_len[eid] = n + 1;
                } else {
                    for k in 0..Z_HIST - 1 {
                        z_hist_t[eid][k] = z_hist_t[eid][k + 1];
                        z_hist_z[eid][k] = z_hist_z[eid][k + 1];
                    }
                    z_hist_t[eid][Z_HIST - 1] = t;
                    z_hist_z[eid][Z_HIST - 1] = z_eff;
                }
                vz
            };

            // 1. Trigger Jump (`PLAYERANIMEVENT_JUMP` or `m_bJumping` rising edge for POV/missed TE)
            if saw_jump_ev {
                in_jump[eid] = true;
                jump_start_tick[eid] = jump_ev_t;
            } else if prop_jumping && !prev_prop_jumping[eid] {
                if !in_jump[eid] || t - jump_start_tick[eid] > 8 {
                    extra_events.push(PlayerAnimEvent {
                        tick: t,
                        entity_id: eid as u8,
                        kind: PlayerAnimEventKind::Jump,
                        data: 0,
                    });
                }
                in_jump[eid] = true;
                jump_start_tick[eid] = t;
            } else if airborne && prop_jumping && !in_jump[eid] && !in_airwalk[eid] {
                // Entered PVS already mid-jump: enter jump_float directly without replaying jump_start
                in_jump[eid] = true;
                jump_start_tick[eid] = t - 40;
            }

            // 2. Trigger DoubleJump (`PLAYERANIMEVENT_DOUBLEJUMP` or `m_iAirDash` rising edge)
            if saw_djump_ev || (prop_air_dash && !prev_air_dash[eid]) {
                if !saw_djump_ev {
                    extra_events.push(PlayerAnimEvent {
                        tick: t,
                        entity_id: eid as u8,
                        kind: PlayerAnimEventKind::DoubleJump,
                        data: 0,
                    });
                }
                if !in_jump[eid] {
                    in_jump[eid] = true;
                    jump_start_tick[eid] = if saw_djump_ev { djump_ev_t } else { t };
                }
                in_airwalk[eid] = false;
                high_vz_streak[eid] = 0;
            }

            prev_prop_jumping[eid] = prop_jumping;
            prev_air_dash[eid] = prop_air_dash;

            // 3. Valve `CTFPlayerAnimState::HandleJumping` (tf_playeranimstate.cpp:1439-1536)
            let heavy_aiming = ps.class_id == 6 && ps.is_aiming();
            if heavy_aiming {
                in_jump[eid] = false;
                in_airwalk[eid] = false;
                high_vz_streak[eid] = 0;
            } else {
                // Normal TF2 jump impulse is ~283-289 HU/s; Valve enters airwalk strictly above 300 HU/s.
                // For non-POV smoothed origins, require 3 ticks of sustained >320 HU/s outside duck
                // transitions so stair steps / crouch-tuck interpolation never falsely trigger airwalk.
                let trigger_airwalk = if ps.is_pov() {
                    airborne && true_vz > 300.0
                } else {
                    if airborne && !ducking && (t - duck_change_tick[eid]) > 3 && true_vz > 325.0 {
                        high_vz_streak[eid] = high_vz_streak[eid].saturating_add(1);
                    } else {
                        high_vz_streak[eid] = 0;
                    }
                    high_vz_streak[eid] >= 3
                };
                if !ducking && (trigger_airwalk || in_airwalk[eid]) {
                    if !airborne && in_airwalk[eid] {
                        in_airwalk[eid] = false;
                        in_jump[eid] = false;
                        extra_events.push(PlayerAnimEvent {
                            tick: t,
                            entity_id: eid as u8,
                            kind: PlayerAnimEventKind::JumpLand,
                            data: 0,
                        });
                    } else if airborne {
                        in_airwalk[eid] = true;
                    }
                } else {
                    if !airborne && in_airwalk[eid] {
                        in_airwalk[eid] = false;
                        extra_events.push(PlayerAnimEvent {
                            tick: t,
                            entity_id: eid as u8,
                            kind: PlayerAnimEventKind::JumpLand,
                            data: 0,
                        });
                    }
                    if in_jump[eid] {
                        let elapsed = (t - jump_start_tick[eid]) as f32 * tick_interval;
                        if !airborne && (elapsed > 0.20 || (!prop_jumping && elapsed > 0.10)) {
                            in_jump[eid] = false;
                            extra_events.push(PlayerAnimEvent {
                                tick: t,
                                entity_id: eid as u8,
                                kind: PlayerAnimEventKind::JumpLand,
                                data: 0,
                            });
                        }
                    }
                }
            }

            // Store finalized TF2 jump vs airwalk flags in `ps.flags` (bit 4 = jump, bit 5 = airwalk)
            ps.flags &= !(16 | 32);
            if in_jump[eid] {
                ps.flags |= 16;
            }
            if in_airwalk[eid] && !ducking {
                ps.flags |= 32;
            }
        }
    }

    if !extra_events.is_empty() {
        anim_events.extend(extra_events);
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

#[inline]
fn lerp_angle(a: f32, b: f32, t: f32) -> f32 {
    let mut d = (b - a) % 360.0;
    if d > 180.0 {
        d -= 360.0;
    } else if d < -180.0 {
        d += 360.0;
    }
    a + d * t
}

#[inline]
fn dist3_sq(a: [f32; 3], b: [f32; 3]) -> f32 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    dx * dx + dy * dy + dz * dz
}

#[inline]
fn shortest_angle_delta(from: f32, to: f32) -> f32 {
    let mut d = (to - from) % 360.0;
    if d > 180.0 {
        d -= 360.0;
    } else if d < -180.0 {
        d += 360.0;
    }
    d
}

#[derive(Clone, Copy)]
struct EntSample {
    flat_idx: u32,
    demo_tick: i32,
    sim_tick: i32, // i32::MIN when unknown
    flags: u8,
    team: u8,
    class_id: u8,
    origin: [f32; 3],
    vel: [f32; 3],
    pitch: f32,
    yaw: f32,
}

impl EntSample {
    #[inline(always)]
    fn is_alive(self) -> bool {
        (self.flags & 1) != 0
    }
    #[inline(always)]
    fn is_pov(self) -> bool {
        (self.flags & 4) != 0
    }
}

/// Resample non-POV player trajectories across genuine simulation-tick keyframes using
/// shape-preserving monotonic cubic Hermite (Fritsch-Butland PCHIP) interpolation, then
/// recompute smooth central-difference velocities. Gathers per-entity contiguous slices
/// and smooths all entities in parallel across CPU cores!
fn smooth_player_trajectories(
    ticks: &[TimelineTick],
    players_flat: &mut [PlayerSnapshot],
    player_sim_ticks: &[i32],
    tick_interval: f32,
) {
    if ticks.is_empty() || players_flat.is_empty() {
        return;
    }

    // Pass 1: count samples per player entity so every Vec allocates once with exact capacity
    let mut counts = [0usize; 128];
    for tk in ticks {
        let start = tk.player_start as usize;
        let end = start + tk.player_len as usize;
        if end > players_flat.len() || end > player_sim_ticks.len() {
            continue;
        }
        for ps in &players_flat[start..end] {
            let eid = ps.entity_id as usize;
            if eid >= 1 && eid < 128 {
                counts[eid] += 1;
            }
        }
    }

    let mut per_ent: Vec<Vec<EntSample>> = (0..128)
        .map(|eid| {
            if counts[eid] > 0 {
                Vec::with_capacity(counts[eid])
            } else {
                Vec::new()
            }
        })
        .collect();

    // Pass 2: gather into L1/L2-contiguous per-entity buffers
    for tk in ticks {
        let start = tk.player_start as usize;
        let end = start + tk.player_len as usize;
        if end > players_flat.len() || end > player_sim_ticks.len() {
            continue;
        }
        let demo_tick = tk.tick;
        for idx in start..end {
            let ps = players_flat[idx];
            let eid = ps.entity_id as usize;
            if eid >= 1 && eid < 128 {
                per_ent[eid].push(EntSample {
                    flat_idx: idx as u32,
                    demo_tick,
                    sim_tick: player_sim_ticks[idx],
                    flags: ps.flags,
                    team: ps.team,
                    class_id: ps.class_id,
                    origin: ps.origin,
                    vel: ps.vel,
                    pitch: ps.pitch,
                    yaw: ps.yaw,
                });
            }
        }
    }

    // Collect non-empty entity buffers for parallel smoothing
    let mut active_ents: Vec<Vec<EntSample>> = per_ent
        .into_iter()
        .skip(1)
        .filter(|v| !v.is_empty())
        .collect();

    let total_samples: usize = active_ents.iter().map(|v| v.len()).sum();
    let threads = if total_samples >= 4096 && active_ents.len() >= 2 {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .min(active_ents.len())
            .min(16)
    } else {
        1
    };

    if threads <= 1 {
        let mut scratch = SmoothScratch::default();
        for samples in &mut active_ents {
            smooth_entity_samples(samples, tick_interval, &mut scratch);
        }
    } else {
        let next_idx = AtomicUsize::new(0);
        let ptrs: Vec<std::sync::Mutex<Vec<EntSample>>> =
            active_ents.into_iter().map(std::sync::Mutex::new).collect();
        std::thread::scope(|s| {
            for _ in 0..threads {
                let next_idx = &next_idx;
                let ptrs = &ptrs;
                s.spawn(move || {
                    let mut scratch = SmoothScratch::default();
                    loop {
                        let i = next_idx.fetch_add(1, Ordering::Relaxed);
                        if i >= ptrs.len() {
                            break;
                        }
                        let mut guard = ptrs[i].lock().unwrap();
                        smooth_entity_samples(&mut guard, tick_interval, &mut scratch);
                    }
                });
            }
        });
        active_ents = ptrs
            .into_iter()
            .map(|m| m.into_inner().unwrap())
            .collect();
    }

    // Pass 4: scatter smoothed (origin, vel, pitch, yaw) back into `players_flat`
    for samples in &active_ents {
        for s in samples {
            let ps = &mut players_flat[s.flat_idx as usize];
            ps.origin = s.origin;
            ps.vel = s.vel;
            ps.pitch = s.pitch;
            ps.yaw = s.yaw;
        }
    }
}

#[derive(Default)]
struct SmoothScratch {
    shifts: Vec<i32>,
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

fn smooth_entity_samples(
    samples: &mut [EntSample],
    tick_interval: f32,
    sc: &mut SmoothScratch,
) {
    let mut i = 0usize;
    while i < samples.len() {
        let p_start = samples[i];
        if !p_start.is_alive() {
            i += 1;
            continue;
        }
        let seg_is_pov = p_start.is_pov();
        let mut j = i + 1;
        while j < samples.len() {
            let prev_s = samples[j - 1];
            let cur_s = samples[j];
            if !cur_s.is_alive()
                || cur_s.is_pov() != seg_is_pov
                || cur_s.team != prev_s.team
                || cur_s.class_id != prev_s.class_id
            {
                break;
            }
            let dt = cur_s.demo_tick - prev_s.demo_tick;
            if dt <= 0 || dt > 16 {
                break;
            }
            if dist3_sq(prev_s.origin, cur_s.origin) > 192.0 * 192.0 {
                break;
            }
            j += 1;
        }

        let seg = &mut samples[i..j];
        if seg_is_pov {
            if seg.len() >= 2 && seg.iter().all(|s| s.vel == [0.0; 3]) {
                recompute_segment_velocities(seg, tick_interval);
            }
        } else if seg.len() == 1 {
            seg[0].vel = [0.0; 3];
        } else {
            smooth_non_pov_segment(seg, tick_interval, sc);
        }
        i = j;
    }
}

fn smooth_non_pov_segment(
    seg: &mut [EntSample],
    tick_interval: f32,
    sc: &mut SmoothScratch,
) {
    // 1. Estimate the steady-state offset `sim_tick - demo_tick` from fresh simulation advances
    sc.shifts.clear();
    for w in seg.windows(2) {
        if w[0].sim_tick != i32::MIN && w[1].sim_tick != i32::MIN && w[1].sim_tick > w[0].sim_tick {
            sc.shifts.push(w[1].sim_tick - w[1].demo_tick);
        }
    }
    let seg_shift = if !sc.shifts.is_empty() {
        let mid = sc.shifts.len() / 2;
        sc.shifts.select_nth_unstable(mid);
        Some(sc.shifts[mid])
    } else if seg[0].sim_tick != i32::MIN {
        Some(seg[0].sim_tick - seg[0].demo_tick)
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
    let mut cur_shift = seg_shift.unwrap_or(0);
    let t0 = if seg_shift.is_some() && s0.sim_tick != i32::MIN {
        ((s0.sim_tick - cur_shift) as f64).clamp(s0.demo_tick as f64 - 8.0, s0.demo_tick as f64 + 8.0)
    } else {
        s0.demo_tick as f64
    };
    sc.kf_t.push(t0);
    sc.kf_x.push(s0.origin[0] as f64);
    sc.kf_y.push(s0.origin[1] as f64);
    sc.kf_z.push(s0.origin[2] as f64);
    sc.kf_yaw.push(s0.yaw as f64);
    sc.kf_pitch.push(s0.pitch as f64);

    let mut last_sim = s0.sim_tick;
    let mut last_orig = s0.origin;
    let mut last_yaw = s0.yaw;
    let mut last_pitch = s0.pitch;
    let mut unwrapped_yaw = s0.yaw as f64;

    for s in &seg[1..] {
        let sim_valid = s.sim_tick != i32::MIN;
        let sim_advanced = sim_valid
            && (last_sim == i32::MIN || (s.sim_tick > last_sim && (s.sim_tick - last_sim) <= 16));
        let state_changed = s.origin != last_orig || s.yaw != last_yaw || s.pitch != last_pitch;
        if !sim_advanced && !state_changed {
            continue;
        }

        let prev_t = *sc.kf_t.last().unwrap();
        let t_new = if sim_valid && last_sim != i32::MIN && s.sim_tick > last_sim && (s.sim_tick - last_sim) <= 16 {
            let dsim = (s.sim_tick - last_sim) as f64;
            let mut cand = (s.sim_tick - cur_shift) as f64;
            if (cand - s.demo_tick as f64).abs() > 6.0 {
                cur_shift = s.sim_tick - s.demo_tick;
                cand = s.demo_tick as f64;
            }
            if cand <= prev_t + 0.01 {
                cand = (s.demo_tick as f64).max(prev_t + 0.25);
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
            let cand = s.demo_tick as f64;
            if cand <= prev_t + 0.01 {
                let last_idx = sc.kf_t.len() - 1;
                unwrapped_yaw += shortest_angle_delta(last_yaw, s.yaw) as f64;
                sc.kf_x[last_idx] = s.origin[0] as f64;
                sc.kf_y[last_idx] = s.origin[1] as f64;
                sc.kf_z[last_idx] = s.origin[2] as f64;
                sc.kf_yaw[last_idx] = unwrapped_yaw;
                sc.kf_pitch[last_idx] = s.pitch as f64;
                if sim_valid {
                    last_sim = s.sim_tick;
                }
                last_orig = s.origin;
                last_yaw = s.yaw;
                last_pitch = s.pitch;
                continue;
            }
            cand
        } else {
            if sim_valid {
                last_sim = s.sim_tick;
                cur_shift = s.sim_tick - s.demo_tick;
            }
            continue;
        };

        unwrapped_yaw += shortest_angle_delta(last_yaw, s.yaw) as f64;
        sc.kf_t.push(t_new);
        sc.kf_x.push(s.origin[0] as f64);
        sc.kf_y.push(s.origin[1] as f64);
        sc.kf_z.push(s.origin[2] as f64);
        sc.kf_yaw.push(unwrapped_yaw);
        sc.kf_pitch.push(s.pitch as f64);

        if sim_valid {
            last_sim = s.sim_tick;
        }
        last_orig = s.origin;
        last_yaw = s.yaw;
        last_pitch = s.pitch;
    }

    // 3. Resample every tick in the segment along the C¹ monotonic PCHIP curve
    if sc.kf_t.len() >= 2 {
        compute_pchip_tangents(&sc.kf_t, &sc.kf_x, &mut sc.m_x);
        compute_pchip_tangents(&sc.kf_t, &sc.kf_y, &mut sc.m_y);
        compute_pchip_tangents(&sc.kf_t, &sc.kf_z, &mut sc.m_z);
        compute_pchip_tangents(&sc.kf_t, &sc.kf_yaw, &mut sc.m_yaw);
        compute_pchip_tangents(&sc.kf_t, &sc.kf_pitch, &mut sc.m_pitch);

        let last_kf = sc.kf_t.len() - 1;
        let mut cur_span = 0usize;
        for s in seg.iter_mut() {
            let t = s.demo_tick as f64;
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
                while cur_span + 1 < last_kf && sc.kf_t[cur_span + 1] < t {
                    cur_span += 1;
                }
                let h = sc.kf_t[cur_span + 1] - sc.kf_t[cur_span];
                let u = ((t - sc.kf_t[cur_span]) / h).clamp(0.0, 1.0);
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
            s.yaw = (yaw_u as f32).rem_euclid(360.0);
            s.pitch = (pitch as f32).clamp(-89.0, 89.0);
        }
    }

    // 4. Derive smooth central-difference velocity (~90ms window, matching C_BaseEntity::EstimateAbsVelocity)
    recompute_segment_velocities(seg, tick_interval);
}

fn recompute_segment_velocities(seg: &mut [EntSample], tick_interval: f32) {
    let n = seg.len();
    if n < 2 || tick_interval <= 0.0 {
        for s in seg {
            s.vel = [0.0; 3];
        }
        return;
    }
    const HALF_WIN: usize = 3; // ±3 ticks (~90 ms span at 66.67 Hz)
    for k in 0..n {
        let lo = k.saturating_sub(HALF_WIN);
        let hi = (k + HALF_WIN).min(n - 1);
        let dt_ticks = seg[hi].demo_tick - seg[lo].demo_tick;
        if dt_ticks <= 0 {
            seg[k].vel = [0.0; 3];
            continue;
        }
        let inv_dt = 1.0 / (dt_ticks as f32 * tick_interval);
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

/// Fritsch-Butland (1984) shape-preserving monotonic cubic Hermite (PCHIP) tangents
/// for non-uniform knots `t[0..n]`. Guarantees C¹ continuity with zero overshoot at
/// stops, walls, direction reversals, and jump apexes.
fn compute_pchip_tangents(t: &[f64], y: &[f64], out_m: &mut Vec<f64>) {
    let n = t.len();
    out_m.clear();
    out_m.resize(n, 0.0);
    if n < 2 {
        return;
    }
    if n == 2 {
        let d0 = (y[1] - y[0]) / (t[1] - t[0]);
        out_m[0] = d0;
        out_m[1] = d0;
        return;
    }
    for i in 1..n - 1 {
        let h_prev = t[i] - t[i - 1];
        let h_next = t[i + 1] - t[i];
        let d_prev = (y[i] - y[i - 1]) / h_prev;
        let d_next = (y[i + 1] - y[i]) / h_next;
        if d_prev * d_next <= 0.0 {
            out_m[i] = 0.0;
        } else {
            let w1 = 2.0 * h_next + h_prev;
            let w2 = h_next + 2.0 * h_prev;
            out_m[i] = (w1 + w2) / (w1 / d_prev + w2 / d_next);
        }
    }
    // Left endpoint (clamped shape-preserving one-sided difference)
    {
        let h0 = t[1] - t[0];
        let h1 = t[2] - t[1];
        let d0 = (y[1] - y[0]) / h0;
        let d1 = (y[2] - y[1]) / h1;
        let mut m0 = ((2.0 * h0 + h1) * d0 - h0 * d1) / (h0 + h1);
        if m0 * d0 <= 0.0 {
            m0 = 0.0;
        } else if m0.abs() > 3.0 * d0.abs() {
            m0 = 3.0 * d0;
        }
        out_m[0] = m0;
    }
    // Right endpoint
    {
        let h_last = t[n - 1] - t[n - 2];
        let h_prev = t[n - 2] - t[n - 3];
        let d_last = (y[n - 1] - y[n - 2]) / h_last;
        let d_prev = (y[n - 2] - y[n - 3]) / h_prev;
        let mut mn = ((2.0 * h_last + h_prev) * d_last - h_last * d_prev) / (h_last + h_prev);
        if mn * d_last <= 0.0 {
            mn = 0.0;
        } else if mn.abs() > 3.0 * d_last.abs() {
            mn = 3.0 * d_last;
        }
        out_m[n - 1] = mn;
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
            weapon_model_index: 0,
            body: 0,
            clip1: 4,
            cond: 0,
            origin,
            vel,
            pitch,
            yaw,
        }
    }

    fn mk_tick(tick: i32, player_start: u32, player_len: u16) -> TimelineTick {
        TimelineTick {
            tick,
            pov_origin: [0.0; 3],
            pov_angles: [0.0; 3],
            player_start,
            player_len,
            proj_start: 0,
            proj_len: 0,
            prop_start: 0,
            prop_len: 0,
            wearable_start: 0,
            wearable_len: 0,
            beam_start: 0,
            beam_len: 0,
            vm: PovViewModelSnapshot::default(),
        }
    }

    #[test]
    fn smooth_eliminates_five_tick_choke_stalls_and_stale_vel() {
        // Reproduces eid=15 in swift.dem: updates once every 5 ticks at 300 HU/s (4.5 HU/tick),
        // with a frozen bogus velocity (-500, 0, 0) from DT_LocalPlayerExclusive.
        let mut ticks = Vec::new();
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
            ticks.push(mk_tick(100 + t, players.len() as u32, 1));
            players.push(mk_snap(15, [cur_x, 0.0, 0.0], stale_vel, 0.0, cur_yaw));
            sims.push(cur_sim);
        }

        smooth_player_trajectories(&ticks, &mut players, &sims, 0.015);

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
        let mut ticks = Vec::new();
        let mut players = Vec::new();
        let mut sims = Vec::new();
        for t in 0..=20 {
            let x = if t <= 10 { t as f32 * 4.5 } else { 45.0 };
            ticks.push(mk_tick(t, players.len() as u32, 1));
            players.push(mk_snap(3, [x, 0.0, 0.0], [0.0; 3], 0.0, 0.0));
            sims.push(500 + t);
        }
        smooth_player_trajectories(&ticks, &mut players, &sims, 0.015);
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
        let mut ticks = Vec::new();
        let mut players = Vec::new();
        let mut events = vec![PlayerAnimEvent {
            tick: 105,
            entity_id: 4,
            kind: PlayerAnimEventKind::Jump,
            data: 0,
        }];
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
            ticks.push(mk_tick(t, players.len() as u32, 1));
            players.push(ps);
        }
        finalize_player_jump_and_anim_events(&ticks, &mut players, &mut events, dt);

        // Zero false airwalks across the entire crouch-jump, and jumping stays active until landing
        assert!(players.iter().all(|p| !p.is_airwalk()));
        assert!(players[10].is_jumping()); // tick 110 (mid-air crouch-tuck)
        assert!(players[40].is_jumping()); // tick 140 (descending)
        assert!(!players[55].is_jumping()); // tick 155 (landed)
        assert!(
            events.iter().any(|e| e.entity_id == 4 && e.kind == PlayerAnimEventKind::JumpLand),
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
            r_ticks.push(mk_tick(t, r_players.len() as u32, 1));
            r_players.push(ps);
        }
        finalize_player_jump_and_anim_events(&r_ticks, &mut r_players, &mut r_events, dt);
        assert!(
            r_players.iter().any(|p| p.is_airwalk()),
            "expected blast-jump to activate airwalk"
        );
        assert!(
            r_events.iter().any(|e| e.entity_id == 7 && e.kind == PlayerAnimEventKind::JumpLand),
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
            p_ticks.push(mk_tick(t, p_players.len() as u32, 1));
            p_players.push(ps);
        }
        finalize_player_jump_and_anim_events(&p_ticks, &mut p_players, &mut p_events, dt);
        assert!(p_events.iter().any(|e| e.kind == PlayerAnimEventKind::Jump));
        assert!(p_events.iter().any(|e| e.kind == PlayerAnimEventKind::DoubleJump));
        assert!(p_events.iter().any(|e| e.kind == PlayerAnimEventKind::JumpLand));
    }
}
