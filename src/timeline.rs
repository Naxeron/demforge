//! Compact, flat-array random-access TF2 demo timeline for instant (<1 ms)
//! forward/backward scrubbing and smooth high-refresh (360Hz+) sub-tick interpolation.

use crate::analyzer::{analyze_buffer, AnalyzerConfig, ClipWindow, Highlight, ScanMode};
use crate::bitreader::PaddedBuf;
use crate::datatable::{ClassKind, DataTables};
use crate::demo::{parse_header, DemoError, DemoFrame, DemoHeader, FrameIter};
use crate::entity::EntityWorld;
use crate::gameevent::{parse_player_death, parse_player_hurt, GameEventSchema, KnownEventKind};
use crate::netmsg::{read_net_message_fast, NetMessage};
use crate::stringtable::StringTableStore;
use std::path::Path;

const EF_BONEMERGE: u16 = 0x0001;
const EF_NODRAW: u16 = 0x0020;

/// Compact per-player snapshot stored contiguously in a single flat buffer.
#[derive(Debug, Clone, Copy)]
pub struct PlayerSnapshot {
    pub entity_id: u8,
    pub team: u8,     // 2 = RED, 3 = BLU
    pub class_id: u8, // 1..=9
    pub flags: u8,    // bit0 = alive, bit1 = airborne, bit2 = is_pov, bit3 = ducking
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
    pub highlights: Vec<Highlight>,
    pub clips: Vec<ClipWindow>,
}

impl DemoTimeline {
    /// Load and index a `.dem` file into a random-access in-memory timeline.
    pub fn load(path: &Path, pov_only_highlights: bool) -> Result<Self, DemoError> {
        let buf = PaddedBuf::from_file(path)?;
        let header = parse_header(&buf)?;

        // Run highlight analyzer first on the same in-memory buffer (fast!)
        let mut cfg = AnalyzerConfig::default();
        cfg.mode = ScanMode::FullSpatial;
        cfg.pov_only = pov_only_highlights;
        let report = analyze_buffer(path, &buf, &cfg)?;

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
        let mut projectiles_flat: Vec<ProjectileSnapshot> = Vec::with_capacity(est_ticks * 2);
        let mut props_flat: Vec<DynamicPropSnapshot> = Vec::with_capacity(est_ticks * 8);
        let mut wearables_flat: Vec<WearableSnapshot> = Vec::with_capacity(est_ticks * 16);
        let mut medibeams_flat: Vec<MediBeamSnapshot> = Vec::with_capacity(est_ticks);
        let mut explosions: Vec<ExplosionEvent> = Vec::with_capacity(256);
        let mut tracers: Vec<TracerEvent> = Vec::with_capacity(1024);
        let mut prev_projs: Vec<(u16, [f32; 3], u8, bool, u16)> = Vec::with_capacity(16);
        let mut kills: Vec<KillMarker> = Vec::with_capacity(report.total_kills as usize);

        while let Some(frame) = iter.next_frame()? {
            match frame {
                DemoFrame::DataTables { mut payload, .. } => {
                    dt = DataTables::parse_with_scene(&mut payload, true)?;
                }
                DemoFrame::StringTables { mut payload, .. } => {
                    st.parse_demo_stringtables(&mut payload)?;
                }
                DemoFrame::Packet {
                    is_signon,
                    tick,
                    cmd_info,
                    mut payload,
                    ..
                } => {
                    let mut saw_entities = false;
                    while let Some(msg) = read_net_message_fast(&mut payload)? {
                        match msg {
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
                                    saw_entities = true;
                                }
                            }
                            NetMessage::GameEvent { mut data } => {
                                if let Some((desc, vals)) = schema.decode_event(&mut data, false)? {
                                    if desc.kind == KnownEventKind::PlayerHurt {
                                        let ev = parse_player_hurt(tick, desc, &vals);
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
                                    } else if desc.kind == KnownEventKind::PlayerDeath {
                                        let ev = parse_player_death(tick, desc, &vals);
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

                        let player_start = players_flat.len() as u32;
                        for (eid, p) in world.players.iter().enumerate().skip(1) {
                            if !p.in_pvs || p.origin == [0.0; 3] {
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
                            let (pitch, yaw) = if is_pov {
                                (pov_angles[0], pov_angles[1])
                            } else {
                                (p.eye_pitch, p.eye_yaw)
                            };
                            let uber = (world.player_uber_charge(eid as u16) * 100.0)
                                .clamp(0.0, 100.0) as u8;
                            let weapon_model_index = world.player_weapon_model_index(eid);
                            let clip1 = world.player_weapon_clip(eid);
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
                        }
                        let player_len = (players_flat.len() as u32 - player_start) as u16;

                        let proj_start = projectiles_flat.len() as u32;
                        for (eid, pr) in world.projectiles.iter().enumerate() {
                            if !pr.active || pr.origin == [0.0; 3] {
                                continue;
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

                        let prop_start = props_flat.len() as u32;
                        for (eid, dp) in world.dynamic_props.iter().enumerate() {
                            if !dp.active
                                || dp.model_index == 0
                                || (dp.effects & (EF_NODRAW | EF_BONEMERGE)) != 0
                            {
                                continue;
                            }
                            let Some((w_orig, w_ang)) = world.resolve_dynamic_prop_world(eid) else {
                                continue;
                            };
                            if w_orig == [0.0; 3] {
                                continue;
                            }
                            props_flat.push(DynamicPropSnapshot {
                                entity_id: eid as u16,
                                model_index: dp.model_index,
                                skin: dp.skin,
                                body: dp.body,
                                team: dp.team,
                                scale: dp.scale,
                                origin: w_orig,
                                angles: w_ang,
                            });
                        }
                        let prop_len = (props_flat.len() as u32 - prop_start) as u16;

                        // Snapshot active player cosmetics & hats (`CTFWearable`)
                        let wearable_start = wearables_flat.len() as u32;
                        for wr in &world.wearables {
                            if !wr.active
                                || wr.model_index == 0
                                || wr.disguise_wearable
                                || (wr.effects & EF_NODRAW) != 0
                            {
                                continue;
                            }
                            let owner = if wr.owner_entity >= 1 && (wr.owner_entity as usize) < world.players.len() {
                                wr.owner_entity as usize
                            } else if wr.move_parent >= 1 && (wr.move_parent as usize) < world.players.len() {
                                wr.move_parent as usize
                            } else {
                                continue;
                            };
                            let pl = &world.players[owner];
                            if !pl.in_pvs || pl.life_state != 0 {
                                continue;
                            }
                            let team = if wr.team != 0 { wr.team } else { pl.team as u8 };
                            wearables_flat.push(WearableSnapshot {
                                owner_entity: owner as u8,
                                team,
                                skin: wr.skin,
                                model_index: wr.model_index,
                            });
                        }
                        let wearable_len = (wearables_flat.len() as u32 - wearable_start) as u16;

                        // Snapshot active Medigun healing beams (`CWeaponMedigun::m_hHealingTarget`)
                        let beam_start = medibeams_flat.len() as u32;
                        for m in world.mediguns.iter().flatten() {
                            let h = m.owner_entity as usize;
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
                                    uber_pct: (m.charge_level * 100.0).clamp(0.0, 100.0) as u8,
                                });
                            }
                        }
                        let beam_len = (medibeams_flat.len() as u32 - beam_start) as u16;

                        // Detect projectile detonations (explosive projectile vanished from active set)
                        {
                            let cur_slice = &projectiles_flat
                                [proj_start as usize..proj_start as usize + proj_len as usize];
                            let mut vanished: Vec<(u16, [f32; 3], u8, bool, u16)> = Vec::new();
                            for &(peid, ppos, pteam, pcrit, pmi) in &prev_projs {
                                if !cur_slice.iter().any(|p| p.entity_id == peid) {
                                    vanished.push((peid, ppos, pteam, pcrit, pmi));
                                }
                            }
                            // Guard against round-restart mass entity cleanup
                            if !vanished.is_empty() && vanished.len() <= 4 {
                                for (_, ppos, pteam, pcrit, pmi) in vanished {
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
            highlights: report.highlights,
            clips: report.clips,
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
                    // For non-local players in POV demos, m_vecVelocity isn't always networked;
                    // derive velocity smoothly from consecutive tick position delta!
                    if snap.vel == [0.0; 3] && span > 0.0 && self.tick_interval > 0.0 {
                        let inv_dt = 1.0 / (span as f32 * self.tick_interval);
                        snap.vel = [
                            (sb.origin[0] - sa.origin[0]) * inv_dt,
                            (sb.origin[1] - sa.origin[1]) * inv_dt,
                            (sb.origin[2] - sa.origin[2]) * inv_dt,
                        ];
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
