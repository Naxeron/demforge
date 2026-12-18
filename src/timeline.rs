//! Compact, flat-array random-access TF2 demo timeline for instant (<1 ms)
//! forward/backward scrubbing and smooth high-refresh (360Hz+) sub-tick interpolation.

use crate::analyzer::{analyze_buffer, AnalyzerConfig, ClipWindow, Highlight, ScanMode};
use crate::bitreader::PaddedBuf;
use crate::datatable::{ClassKind, DataTables};
use crate::demo::{parse_header, DemoError, DemoFrame, DemoHeader, FrameIter};
use crate::entity::EntityWorld;
use crate::gameevent::{parse_player_death, GameEventSchema, KnownEventKind};
use crate::netmsg::{read_net_message_fast, NetMessage};
use crate::stringtable::StringTableStore;
use std::path::Path;

/// Compact per-player snapshot stored contiguously in a single flat buffer.
#[derive(Debug, Clone, Copy)]
pub struct PlayerSnapshot {
    pub entity_id: u8,
    pub team: u8,     // 2 = RED, 3 = BLU
    pub class_id: u8, // 1..=9
    pub flags: u8,    // bit0 = alive, bit1 = airborne, bit2 = is_pov
    pub health: i16,
    pub uber_pct: u8,
    pub origin: [f32; 3],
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
}

/// Compact per-projectile snapshot stored contiguously in a single flat buffer.
#[derive(Debug, Clone, Copy)]
pub struct ProjectileSnapshot {
    pub entity_id: u16,
    pub team: u8,
    pub critical: bool,
    pub origin: [f32; 3],
    pub dir: [f32; 3],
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
}

/// Interpolated scene state sampled at an arbitrary continuous demo tick `f64`.
#[derive(Debug, Clone, Default)]
pub struct SampledFrame {
    pub tick_f: f64,
    pub tick: i32,
    pub pov_origin: [f32; 3],
    pub pov_angles: [f32; 3],
    pub players: Vec<PlayerSnapshot>,
    pub projectiles: Vec<ProjectileSnapshot>,
}

pub struct DemoTimeline {
    pub header: DemoHeader,
    pub tick_interval: f32,
    pub is_stv: bool,
    pub pov_entity_id: Option<u16>,
    pub player_names: Vec<String>, // indexed by entity_id (0..128)
    pub ticks: Vec<TimelineTick>,
    pub players_flat: Vec<PlayerSnapshot>,
    pub projectiles_flat: Vec<ProjectileSnapshot>,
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
        let mut kills: Vec<KillMarker> = Vec::with_capacity(report.total_kills as usize);

        while let Some(frame) = iter.next_frame()? {
            match frame {
                DemoFrame::DataTables { mut payload, .. } => {
                    dt = DataTables::parse(&mut payload)?;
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
                                updated_entries,
                                mut data,
                                ..
                            } => {
                                if !dt.classes.is_empty() {
                                    world.apply_packet_entities(
                                        tick,
                                        is_delta,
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
                                    if desc.kind == KnownEventKind::PlayerDeath {
                                        let ev = parse_player_death(tick, desc, &vals);
                                        if (ev.death_flags & 32) == 0 {
                                            let atk_info = st.players_by_userid.get(&ev.attacker);
                                            let vic_info = st.players_by_userid.get(&ev.userid);
                                            kills.push(KillMarker {
                                                tick,
                                                attacker: atk_info
                                                    .map(|p| p.name.clone())
                                                    .unwrap_or_default(),
                                                victim: vic_info
                                                    .map(|p| p.name.clone())
                                                    .unwrap_or_default(),
                                                weapon: ev.weapon,
                                                attacker_entity: atk_info
                                                    .map(|p| p.entity_id as u8)
                                                    .unwrap_or(0),
                                                victim_entity: vic_info
                                                    .map(|p| p.entity_id as u8)
                                                    .unwrap_or(0),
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
                        // `DemoCmdInfo::viewOrigin` is player feet origin in TF2 POV demos;
                        // add exact `m_vecViewOffset[2]` (~68 HU standing, ~45 HU crouched) for eye pos!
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
                            let (pitch, yaw) = if is_pov {
                                (pov_angles[0], pov_angles[1])
                            } else {
                                (p.eye_pitch, p.eye_yaw)
                            };
                            let uber = (world.player_uber_charge(eid as u16) * 100.0)
                                .clamp(0.0, 100.0) as u8;
                            players_flat.push(PlayerSnapshot {
                                entity_id: eid as u8,
                                team: p.team as u8,
                                class_id: p.class_id as u8,
                                flags,
                                health: p.health.clamp(-32768, 32767) as i16,
                                uber_pct: uber,
                                origin: p.origin,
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
                            let owner_team = world
                                .players
                                .get(pr.owner_entity as usize)
                                .map(|p| p.team as u8)
                                .unwrap_or(0);
                            projectiles_flat.push(ProjectileSnapshot {
                                entity_id: eid as u16,
                                team: owner_team,
                                critical: pr.critical,
                                origin: pr.origin,
                                dir: [1.0, 0.0, 0.0],
                            });
                        }
                        let proj_len = (projectiles_flat.len() as u32 - proj_start) as u16;

                        // Avoid duplicate tick records by replacing if same tick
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
        let _ = ClassKind::Other;

        Ok(Self {
            header,
            tick_interval,
            is_stv,
            pov_entity_id,
            player_names,
            ticks,
            players_flat,
            projectiles_flat,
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
            if alpha > 0.0 {
                if let Some(&sb) = pb.iter().find(|x| x.entity_id == sa.entity_id) {
                    if dist3_sq(sa.origin, sb.origin) < 192.0 * 192.0 {
                        snap.origin = lerp3(sa.origin, sb.origin, alpha);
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
