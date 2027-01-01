//! High-level TF2 demo analyzer supporting both ultra-fast event-only scanning
//! and selective spatial/entity analysis (airshots, uber drops, flicks, killstreaks).

use crate::bitreader::PaddedBuf;
use crate::datatable::DataTables;
use crate::demo::{parse_header, DemoError, DemoFrame, DemoHeader, FrameIter};
use crate::entity::{iter_u128_ones, EntityWorld};
use crate::fxhash::FxHashMap;
use crate::gameevent::{
    parse_player_death, parse_player_hurt, EventDescriptor, EventValue, GameEventSchema,
    KnownEventKind, PlayerDeathEvent, EVENT_MASK_ANALYZER,
};
use crate::netmsg::{read_net_message_fast, NetMessage, ServerInfo};
use crate::stringtable::StringTableStore;
use std::path::{Path, PathBuf};

// Official TF2 `TF_DMG_CUSTOM_*` values from `source-sdk-2013/src/game/shared/tf/tf_shareddefs.h`
pub const TF_DMG_CUSTOM_HEADSHOT: i32 = 1;
pub const TF_DMG_CUSTOM_BACKSTAB: i32 = 2;
pub const TF_DMG_CUSTOM_TELEFRAG: i32 = 16;
pub const TF_DMG_CUSTOM_DECAPITATION: i32 = 20;
pub const TF_DMG_CUSTOM_ROCKET_DIRECTHIT: i32 = 28;
pub const TF_DMG_CUSTOM_BOOTS_STOMP: i32 = 45;
pub const TF_DMG_CUSTOM_HEADSHOT_DECAPITATION: i32 = 51;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScanMode {
    /// Skips `svc_PacketEntities` in O(1); extracts metadata, players, kills, killstreaks.
    FastEvents,
    /// Decodes tracked props on `CTFPlayer`, `CWeaponMedigun`, `CTFProjectile_*` + POV angles.
    FullSpatial,
}

#[derive(Debug, Clone)]
pub struct AnalyzerConfig {
    pub mode: ScanMode,
    /// Only emit highlights for attackers matching this substring (case-insensitive).
    pub player_filter: Option<String>,
    /// In POV demos, only emit highlights where the attacker is the recording player.
    pub pov_only: bool,
    /// Minimum kills within `streak_window_secs` to qualify as a MultiKill highlight.
    pub min_streak: usize,
    pub streak_window_secs: f32,
    /// Minimum airborne ticks (~15 ms/tick at 66.7 Hz) for an airshot.
    pub airshot_min_ticks: u32,
    /// Minimum height above launch Z (Hammer units) for an airshot.
    pub airshot_min_height: f32,
    /// Minimum angular flick delta (degrees within ~150 ms) to tag a flick shot.
    pub flick_min_deg: f32,
    /// Lead-in and tail-out padding around highlights when building clips (in ticks).
    pub clip_pad_before: i32,
    pub clip_pad_after: i32,
}

impl Default for AnalyzerConfig {
    fn default() -> Self {
        Self {
            mode: ScanMode::FullSpatial,
            player_filter: None,
            pov_only: false,
            min_streak: 3,
            streak_window_secs: 6.0,
            airshot_min_ticks: 16,
            airshot_min_height: 40.0,
            flick_min_deg: 18.0,
            clip_pad_before: 200,
            clip_pad_after: 132,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HighlightKind {
    MultiKill,
    Airshot,
    AirHeadshot,
    UberDrop,
    FlickHeadshot,
    LongRangeDirect,
    MarketGarden,
}

impl HighlightKind {
    pub fn as_str(self) -> &'static str {
        match self {
            HighlightKind::MultiKill => "multikill",
            HighlightKind::Airshot => "airshot",
            HighlightKind::AirHeadshot => "air_headshot",
            HighlightKind::UberDrop => "uber_drop",
            HighlightKind::FlickHeadshot => "flick_headshot",
            HighlightKind::LongRangeDirect => "long_range_direct",
            HighlightKind::MarketGarden => "market_garden",
        }
    }
}

#[derive(Debug, Clone)]
pub struct Highlight {
    pub kind: HighlightKind,
    pub score: u32,
    pub start_tick: i32,
    pub peak_tick: i32,
    pub end_tick: i32,
    pub attacker: String,
    pub attacker_userid: u16,
    pub victim: String,
    pub weapon: String,
    pub detail: String,
    pub attacker_pos: Option<[f32; 3]>,
    pub victim_pos: Option<[f32; 3]>,
    pub distance_hu: Option<f32>,
    pub airtime_ticks: Option<u32>,
    pub air_height_hu: Option<f32>,
    pub flick_deg: Option<f32>,
    pub uber_pct: Option<f32>,
}

/// Merged timeline clip ready for `.vdm` jump scripts or downstream video timelines.
#[derive(Debug, Clone)]
pub struct ClipWindow {
    pub start_tick: i32,
    pub peak_tick: i32,
    pub end_tick: i32,
    pub max_score: u32,
    pub attacker: String,
    pub attacker_userid: u16,
    pub labels: Vec<String>,
}

#[derive(Debug, Clone, Default)]
pub struct PlayerStats {
    pub name: String,
    pub steam_id: String,
    pub user_id: u16,
    pub entity_id: u16,
    pub kills: u32,
    pub deaths: u32,
    pub assists: u32,
    pub headshots: u32,
    pub backstabs: u32,
    pub airshots: u32,
    pub uber_drops: u32,
    pub damage: u64,
}

#[derive(Debug, Clone)]
pub struct DemoReport {
    pub path: PathBuf,
    pub file_bytes: usize,
    pub header: DemoHeader,
    pub is_stv: bool,
    pub tick_interval: f32,
    pub pov_entity_id: Option<u16>,
    pub pov_player_name: Option<String>,
    pub total_net_msgs: u64,
    pub total_kills: u32,
    pub entities_decoded: u64,
    pub props_decoded: u64,
    pub players: Vec<PlayerStats>,
    pub highlights: Vec<Highlight>,
    pub clips: Vec<ClipWindow>,
}

#[derive(Debug, Clone, Copy, Default)]
struct AimSample {
    tick: i32,
    pitch: f32,
    yaw: f32,
}

#[derive(Debug, Clone, Copy)]
struct AimRing {
    buf: [AimSample; 16],
    write_idx: u8,
    len: u8,
}

impl Default for AimRing {
    fn default() -> Self {
        Self {
            buf: [AimSample::default(); 16],
            write_idx: 0,
            len: 0,
        }
    }
}

impl AimRing {
    #[inline(always)]
    fn push(&mut self, tick: i32, pitch: f32, yaw: f32) {
        self.buf[self.write_idx as usize] = AimSample { tick, pitch, yaw };
        self.write_idx = (self.write_idx + 1) & 15;
        if self.len < 16 {
            self.len += 1;
        }
    }

    #[inline(always)]
    fn latest(&self) -> Option<AimSample> {
        if self.len == 0 {
            None
        } else {
            Some(self.buf[((self.write_idx + 15) & 15) as usize])
        }
    }
}

struct PendingStreak {
    kills: Vec<(i32, String, String)>, // (tick, victim_name, weapon)
}

/// Stateful single-pass highlight detector shared by `analyze_buffer` and `DemoTimeline::load`.
pub(crate) struct HighlightTracker {
    cfg: AnalyzerConfig,
    filter_lower: Option<String>,
    total_kills: u32,
    stats_by_uid: FxHashMap<u16, PlayerStats>,
    highlights: Vec<Highlight>,
    active_streaks: FxHashMap<u16, PendingStreak>,
    aim_history: Vec<AimRing>,
}

impl HighlightTracker {
    pub(crate) fn new(cfg: AnalyzerConfig) -> Self {
        let filter_lower = cfg.player_filter.as_ref().map(|s| s.to_lowercase());
        let aim_history = if cfg.mode == ScanMode::FullSpatial {
            vec![AimRing::default(); 128]
        } else {
            Vec::new()
        };
        Self {
            cfg,
            filter_lower,
            total_kills: 0,
            stats_by_uid: FxHashMap::default(),
            highlights: Vec::new(),
            active_streaks: FxHashMap::default(),
            aim_history,
        }
    }

    #[inline(always)]
    pub(crate) fn record_pov_aim(&mut self, pov_eid: u16, tick: i32, pitch: f32, yaw: f32) {
        let idx = pov_eid as usize;
        if idx < self.aim_history.len() {
            self.aim_history[idx].push(tick, pitch, yaw);
        }
    }

    #[inline(always)]
    pub(crate) fn record_updated_players_aim(
        &mut self,
        tick: i32,
        pov_entity_id: Option<u16>,
        world: &EntityWorld,
    ) {
        if self.cfg.pov_only && pov_entity_id.is_some() {
            return;
        }
        for eid in iter_u128_ones(world.active_players & !1u128) {
            let p = &world.players[eid];
            if p.last_update_tick == tick && Some(eid as u16) != pov_entity_id {
                self.aim_history[eid].push(tick, p.eye_pitch, p.eye_yaw);
            }
        }
    }

    #[inline]
    pub(crate) fn on_player_death(
        &mut self,
        ev: &PlayerDeathEvent,
        tick_interval: f32,
        pov_entity_id: Option<u16>,
        st: &StringTableStore,
        world: &EntityWorld,
    ) {
        self.total_kills += 1;
        process_death(
            ev,
            tick_interval,
            pov_entity_id,
            &self.filter_lower,
            &self.cfg,
            st,
            world,
            &*self.aim_history,
            &mut self.stats_by_uid,
            &mut self.active_streaks,
            &mut self.highlights,
        );
    }

    #[inline]
    pub(crate) fn on_player_hurt(
        &mut self,
        attacker: u16,
        userid: u16,
        damage: i16,
        st: &StringTableStore,
    ) {
        if attacker != 0 && attacker != userid && damage > 0 {
            let entry = ensure_player_stat(&mut self.stats_by_uid, st, attacker);
            entry.damage += damage as u64;
        }
    }

    #[inline]
    pub(crate) fn on_medic_death(
        &mut self,
        tick: i32,
        desc: &EventDescriptor,
        vals: &[EventValue],
        pov_entity_id: Option<u16>,
        st: &StringTableStore,
        world: &EntityWorld,
    ) {
        process_medic_death_event(
            tick,
            desc,
            vals,
            pov_entity_id,
            &self.filter_lower,
            &self.cfg,
            st,
            world,
            &mut self.stats_by_uid,
            &mut self.highlights,
        );
    }

    pub(crate) fn finish(
        mut self,
        pov_entity_id: Option<u16>,
        st: &StringTableStore,
    ) -> (u32, Vec<PlayerStats>, Vec<Highlight>, Vec<ClipWindow>) {
        for (attacker_uid, streak) in self.active_streaks {
            flush_streak(
                attacker_uid,
                &streak,
                pov_entity_id,
                &self.filter_lower,
                &self.cfg,
                st,
                &mut self.highlights,
            );
        }
        self.highlights
            .sort_by_key(|h| (h.peak_tick, std::cmp::Reverse(h.score)));
        let clips = build_clip_windows(
            &self.highlights,
            self.cfg.clip_pad_before,
            self.cfg.clip_pad_after,
        );
        let mut players: Vec<PlayerStats> = self.stats_by_uid.into_values().collect();
        players.sort_by(|a, b| b.kills.cmp(&a.kills).then_with(|| a.deaths.cmp(&b.deaths)));
        (self.total_kills, players, self.highlights, clips)
    }
}

/// Analyze a single `.dem` file end-to-end.
pub fn analyze_file(path: &Path, cfg: &AnalyzerConfig) -> Result<DemoReport, DemoError> {
    let buf = PaddedBuf::from_file(path)?;
    analyze_buffer(path, &buf, cfg)
}

/// Analyze an already-loaded padded demo buffer.
pub fn analyze_buffer(
    path: &Path,
    buf: &PaddedBuf,
    cfg: &AnalyzerConfig,
) -> Result<DemoReport, DemoError> {
    if cfg.mode == ScanMode::FullSpatial {
        analyze_buffer_impl::<true>(path, buf, cfg)
    } else {
        analyze_buffer_impl::<false>(path, buf, cfg)
    }
}

fn analyze_buffer_impl<const FULL_SPATIAL: bool>(
    path: &Path,
    buf: &PaddedBuf,
    cfg: &AnalyzerConfig,
) -> Result<DemoReport, DemoError> {
    let header = parse_header(buf)?;
    let mut iter = FrameIter::new(buf);

    let mut schema = GameEventSchema::default();
    let mut st = if FULL_SPATIAL {
        StringTableStore::for_analyzer()
    } else {
        StringTableStore::for_fast_events()
    };
    let mut dt = DataTables::default();
    let mut world = if FULL_SPATIAL {
        EntityWorld::new_analyzer()
    } else {
        EntityWorld::new_empty()
    };

    let mut server_info: Option<ServerInfo> = None;
    let mut tick_interval = 0.015f32;
    let mut is_stv = false;
    let mut pov_entity_id: Option<u16> = None;

    let mut total_net_msgs = 0u64;
    let mut tracker = HighlightTracker::new(cfg.clone());
    let mut ev_vals: Vec<EventValue> = Vec::with_capacity(24);

    while let Some(frame) = iter.next_frame()? {
        match frame {
            DemoFrame::DataTables { mut payload, .. } => {
                if FULL_SPATIAL {
                    dt = DataTables::parse(&mut payload)?;
                }
            }
            DemoFrame::StringTables { mut payload, .. } => {
                st.parse_demo_stringtables(&mut payload)?;
            }
            DemoFrame::Packet {
                tick,
                cmd_info,
                mut payload,
                ..
            } => {
                // Record exact POV view angles from `DemoCmdInfo` for local player
                if FULL_SPATIAL {
                    if let Some(pov_eid) = pov_entity_id {
                        let ang = cmd_info.active_view_angles();
                        tracker.record_pov_aim(pov_eid, tick, ang[0], ang[1]);
                    }
                }

                while let Some(msg) = read_net_message_fast(&mut payload)? {
                    total_net_msgs += 1;
                    match msg {
                        NetMessage::Tick { tick: srv_tick, .. } => {
                            if FULL_SPATIAL {
                                world.set_server_tick(srv_tick);
                            }
                        }
                        NetMessage::ServerInfo(info) => {
                            if info.tick_interval > 0.0 {
                                tick_interval = info.tick_interval;
                            }
                            is_stv = info.is_hltv || info.is_replay;
                            if !is_stv {
                                pov_entity_id = Some(info.player_slot as u16 + 1);
                            }
                            server_info = Some(*info);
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
                        } if FULL_SPATIAL => {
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
                            }
                        }
                        NetMessage::GameEvent { mut data } => {
                            if let Some(desc) =
                                schema.decode_event_into(&mut data, EVENT_MASK_ANALYZER, &mut ev_vals)?
                            {
                                match desc.kind {
                                    KnownEventKind::PlayerDeath => {
                                        let ev = parse_player_death(tick, desc, &ev_vals);
                                        tracker.on_player_death(
                                            &ev,
                                            tick_interval,
                                            pov_entity_id,
                                            &st,
                                            &world,
                                        );
                                    }
                                    KnownEventKind::PlayerHurt => {
                                        let ev = parse_player_hurt(tick, desc, &ev_vals);
                                        tracker.on_player_hurt(
                                            ev.attacker,
                                            ev.userid,
                                            ev.damage,
                                            &st,
                                        );
                                    }
                                    KnownEventKind::MedicDeath => {
                                        tracker.on_medic_death(
                                            tick,
                                            desc,
                                            &ev_vals,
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
            }
            _ => {}
        }
    }

    let (total_kills, players, highlights, clips) = tracker.finish(pov_entity_id, &st);

    let pov_player_name = pov_entity_id
        .and_then(|eid| st.players_by_entity.get(&eid))
        .map(|p| p.name.clone())
        .or_else(|| {
            if !header.client_name.is_empty() && !is_stv {
                Some(header.client_name.clone())
            } else {
                None
            }
        });
    let _ = server_info;

    Ok(DemoReport {
        path: path.to_path_buf(),
        file_bytes: buf.len(),
        header,
        is_stv,
        tick_interval,
        pov_entity_id,
        pov_player_name,
        total_net_msgs,
        total_kills,
        entities_decoded: world.entities_decoded,
        props_decoded: world.props_decoded,
        players,
        highlights,
        clips,
    })
}

fn ensure_player_stat<'a>(
    stats: &'a mut FxHashMap<u16, PlayerStats>,
    st: &StringTableStore,
    uid: u16,
) -> &'a mut PlayerStats {
    stats.entry(uid).or_insert_with(|| {
        if let Some(info) = st.players_by_userid.get(&uid) {
            PlayerStats {
                name: info.name.clone(),
                steam_id: info.steam_id.clone(),
                user_id: uid,
                entity_id: info.entity_id,
                ..Default::default()
            }
        } else {
            PlayerStats {
                name: format!("uid#{uid}"),
                user_id: uid,
                ..Default::default()
            }
        }
    })
}

fn matches_attacker_filter(
    attacker_uid: u16,
    attacker_entity: Option<u16>,
    attacker_name: &str,
    pov_entity_id: Option<u16>,
    filter_lower: &Option<String>,
    cfg: &AnalyzerConfig,
) -> bool {
    if attacker_uid == 0 {
        return false;
    }
    if cfg.pov_only {
        if let Some(pov_eid) = pov_entity_id {
            if attacker_entity != Some(pov_eid) {
                return false;
            }
        }
    }
    if let Some(needle) = filter_lower {
        if !attacker_name.to_lowercase().contains(needle.as_str()) {
            return false;
        }
    }
    true
}

#[allow(clippy::too_many_arguments)]
fn process_death(
    ev: &PlayerDeathEvent,
    tick_interval: f32,
    pov_entity_id: Option<u16>,
    filter_lower: &Option<String>,
    cfg: &AnalyzerConfig,
    st: &StringTableStore,
    world: &EntityWorld,
    aim_history: &[AimRing],
    stats: &mut FxHashMap<u16, PlayerStats>,
    active_streaks: &mut FxHashMap<u16, PendingStreak>,
    highlights: &mut Vec<Highlight>,
) {
    // Update victim deaths & flush victim's streak if dead (ignore Dead Ringer feign = death_flags & 32)
    let is_feign = (ev.death_flags & 32) != 0;
    if is_feign {
        return;
    }

    if ev.userid != 0 {
        ensure_player_stat(stats, st, ev.userid).deaths += 1;
        if let Some(old) = active_streaks.remove(&ev.userid) {
            flush_streak(
                ev.userid,
                &old,
                pov_entity_id,
                filter_lower,
                cfg,
                st,
                highlights,
            );
        }
    }

    if ev.assister != 0 && ev.assister != ev.userid {
        ensure_player_stat(stats, st, ev.assister).assists += 1;
    }

    // Ignore suicides / world kills for attacker highlights
    if ev.attacker == 0 || ev.attacker == ev.userid {
        return;
    }

    let is_headshot = ev.custom_kill == TF_DMG_CUSTOM_HEADSHOT
        || ev.custom_kill == TF_DMG_CUSTOM_HEADSHOT_DECAPITATION;
    let is_backstab = ev.custom_kill == TF_DMG_CUSTOM_BACKSTAB;

    {
        let a_stat = ensure_player_stat(stats, st, ev.attacker);
        a_stat.kills += 1;
        if is_headshot {
            a_stat.headshots += 1;
        }
        if is_backstab {
            a_stat.backstabs += 1;
        }
    }

    let atk_info = st.players_by_userid.get(&ev.attacker);
    let vic_info = st.players_by_userid.get(&ev.userid);
    let atk_name = atk_info
        .map(|p| p.name.clone())
        .unwrap_or_else(|| format!("uid#{}", ev.attacker));
    let vic_name = vic_info
        .map(|p| p.name.clone())
        .unwrap_or_else(|| format!("uid#{}", ev.userid));
    let atk_eid = atk_info.map(|p| p.entity_id);
    let vic_eid = vic_info.map(|p| p.entity_id);

    // Track sliding-window killstreak
    let streak_ticks = (cfg.streak_window_secs / tick_interval).round() as i32;
    let entry = active_streaks.entry(ev.attacker).or_insert_with(|| PendingStreak {
        kills: Vec::new(),
    });
    if let Some(&(last_t, _, _)) = entry.kills.last() {
        if ev.tick - last_t > streak_ticks {
            let old = std::mem::replace(&mut entry.kills, Vec::new());
            flush_streak(
                ev.attacker,
                &PendingStreak { kills: old },
                pov_entity_id,
                filter_lower,
                cfg,
                st,
                highlights,
            );
        }
    }
    entry
        .kills
        .push((ev.tick, vic_name.clone(), ev.weapon.clone()));

    if !matches_attacker_filter(
        ev.attacker,
        atk_eid,
        &atk_name,
        pov_entity_id,
        filter_lower,
        cfg,
    ) {
        return;
    }

    // Spatial / entity-driven detections (only when FullSpatial is active)
    if cfg.mode != ScanMode::FullSpatial {
        return;
    }

    let atk_state = atk_eid.and_then(|id| world.players.get(id as usize));
    let vic_state = vic_eid.and_then(|id| world.players.get(id as usize));

    let atk_pos = atk_state
        .filter(|p| p.in_pvs && p.origin != [0.0; 3])
        .map(|p| p.origin);
    let vic_pos = vic_state
        .filter(|p| p.in_pvs && p.origin != [0.0; 3])
        .map(|p| p.origin);
    let distance_hu = match (atk_pos, vic_pos) {
        (Some(a), Some(v)) => Some(dist3(a, v)),
        _ => None,
    };

    // 1. Market Garden detection (crit shovel while rocket jumping / airborne)
    if ev.weapon == "market_gardener" && ev.crit_type >= 2 {
        highlights.push(Highlight {
            kind: HighlightKind::MarketGarden,
            score: 85,
            start_tick: ev.tick,
            peak_tick: ev.tick,
            end_tick: ev.tick,
            attacker: atk_name.clone(),
            attacker_userid: ev.attacker,
            victim: vic_name.clone(),
            weapon: ev.weapon.clone(),
            detail: format!("Market Garden on {vic_name}"),
            attacker_pos: atk_pos,
            victim_pos: vic_pos,
            distance_hu,
            airtime_ticks: atk_state.map(|p| p.airborne_ticks),
            air_height_hu: None,
            flick_deg: None,
            uber_pct: None,
        });
    }

    // 2. True Airshot / Air Headshot detection
    if let Some(vs) = vic_state {
        let fresh = (ev.tick - vs.last_update_tick) <= 6;
        let arc_rise = vs.arc_rise();
        let abs_dz = vs.delta_z().abs();
        let vertical_air = (vs.airborne_ticks >= cfg.airshot_min_ticks
            && arc_rise >= cfg.airshot_min_height)
            || (vs.airborne_ticks >= 28 && (arc_rise >= 24.0 || abs_dz >= 56.0));
        let airborne_long_enough = vs.in_pvs
            && fresh
            && vs.is_airborne()
            && vs.airborne_ticks <= 240
            && vertical_air;
        if airborne_long_enough {
            let h = arc_rise.max(abs_dz);
            if is_projectile_weapon(&ev.weapon, ev.custom_kill) {
                ensure_player_stat(stats, st, ev.attacker).airshots += 1;
                highlights.push(Highlight {
                    kind: HighlightKind::Airshot,
                    score: 95 + (vs.airborne_ticks.min(60) / 3),
                    start_tick: ev.tick,
                    peak_tick: ev.tick,
                    end_tick: ev.tick,
                    attacker: atk_name.clone(),
                    attacker_userid: ev.attacker,
                    victim: vic_name.clone(),
                    weapon: ev.weapon.clone(),
                    detail: format!(
                        "Airshot on {vic_name} ({} ticks airborne, {:.0} HU arc{})",
                        vs.airborne_ticks,
                        h,
                        distance_hu
                            .map(|d| format!(", {d:.0} HU dist"))
                            .unwrap_or_default()
                    ),
                    attacker_pos: atk_pos,
                    victim_pos: vic_pos,
                    distance_hu,
                    airtime_ticks: Some(vs.airborne_ticks),
                    air_height_hu: Some(h),
                    flick_deg: None,
                    uber_pct: None,
                });
            } else if is_headshot {
                ensure_player_stat(stats, st, ev.attacker).airshots += 1;
                highlights.push(Highlight {
                    kind: HighlightKind::AirHeadshot,
                    score: 92,
                    start_tick: ev.tick,
                    peak_tick: ev.tick,
                    end_tick: ev.tick,
                    attacker: atk_name.clone(),
                    attacker_userid: ev.attacker,
                    victim: vic_name.clone(),
                    weapon: ev.weapon.clone(),
                    detail: format!(
                        "Mid-air headshot on {vic_name} ({} ticks airborne, {:.0} HU arc)",
                        vs.airborne_ticks,
                        h
                    ),
                    attacker_pos: atk_pos,
                    victim_pos: vic_pos,
                    distance_hu,
                    airtime_ticks: Some(vs.airborne_ticks),
                    air_height_hu: Some(h),
                    flick_deg: None,
                    uber_pct: None,
                });
            }
        }
    }

    // 3. Long-range projectile direct kill (> 1200 HU)
    if let Some(d) = distance_hu {
        if d >= 1200.0 && is_projectile_weapon(&ev.weapon, ev.custom_kill) {
            highlights.push(Highlight {
                kind: HighlightKind::LongRangeDirect,
                score: 75 + ((d - 1200.0) / 100.0).min(25.0) as u32,
                start_tick: ev.tick,
                peak_tick: ev.tick,
                end_tick: ev.tick,
                attacker: atk_name.clone(),
                attacker_userid: ev.attacker,
                victim: vic_name.clone(),
                weapon: ev.weapon.clone(),
                detail: format!("Long-range {} on {vic_name} ({d:.0} HU)", ev.weapon),
                attacker_pos: atk_pos,
                victim_pos: vic_pos,
                distance_hu: Some(d),
                airtime_ticks: None,
                air_height_hu: None,
                flick_deg: None,
                uber_pct: None,
            });
        }
    }

    // 4. Flick headshot detection from attacker's aim ring buffer (~150ms window)
    if is_headshot {
        if let Some(aeid) = atk_eid {
            if let Some(hist) = aim_history.get(aeid as usize) {
                if let Some(flick_deg) = compute_flick_degrees(hist, ev.tick, 10) {
                    if flick_deg >= cfg.flick_min_deg {
                        highlights.push(Highlight {
                            kind: HighlightKind::FlickHeadshot,
                            score: 82 + (flick_deg.min(90.0) as u32 / 3),
                            start_tick: ev.tick,
                            peak_tick: ev.tick,
                            end_tick: ev.tick,
                            attacker: atk_name.clone(),
                            attacker_userid: ev.attacker,
                            victim: vic_name.clone(),
                            weapon: ev.weapon.clone(),
                            detail: format!("Flick headshot on {vic_name} ({flick_deg:.1}° in <=150ms)"),
                            attacker_pos: atk_pos,
                            victim_pos: vic_pos,
                            distance_hu,
                            airtime_ticks: None,
                            air_height_hu: None,
                            flick_deg: Some(flick_deg),
                            uber_pct: None,
                        });
                    }
                }
            }
        }
    }

    // 5. Entity-verified Uber Drop (catches >=90% near-drops even if <100%!)
    if let Some(veid) = vic_eid {
        let charge = world.player_uber_charge(veid);
        if charge >= 0.90 {
            ensure_player_stat(stats, st, ev.attacker).uber_drops += 1;
            highlights.push(Highlight {
                kind: HighlightKind::UberDrop,
                score: 98,
                start_tick: ev.tick,
                peak_tick: ev.tick,
                end_tick: ev.tick,
                attacker: atk_name,
                attacker_userid: ev.attacker,
                victim: vic_name.clone(),
                weapon: ev.weapon.clone(),
                detail: format!("Dropped {vic_name} at {:.0}% uber", charge * 100.0),
                attacker_pos: atk_pos,
                victim_pos: vic_pos,
                distance_hu,
                airtime_ticks: None,
                air_height_hu: None,
                flick_deg: None,
                uber_pct: Some(charge * 100.0),
            });
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn process_medic_death_event(
    tick: i32,
    desc: &EventDescriptor,
    values: &[EventValue],
    pov_entity_id: Option<u16>,
    filter_lower: &Option<String>,
    cfg: &AnalyzerConfig,
    st: &StringTableStore,
    world: &EntityWorld,
    stats: &mut FxHashMap<u16, PlayerStats>,
    highlights: &mut Vec<Highlight>,
) {
    let mut userid = 0u16;
    let mut attacker = 0u16;
    let mut charged = false;
    for (f, v) in desc.fields.iter().zip(values.iter()) {
        match f.name.as_str() {
            "userid" => userid = v.as_i32().unwrap_or(0) as u16,
            "attacker" => attacker = v.as_i32().unwrap_or(0) as u16,
            "charged" => charged = v.as_bool().unwrap_or(false),
            _ => {}
        }
    }
    if !charged || attacker == 0 || attacker == userid {
        return;
    }
    // Avoid duplicating an entity-verified drop already emitted on this exact tick
    if highlights
        .iter()
        .any(|h| h.kind == HighlightKind::UberDrop && h.peak_tick == tick && h.attacker_userid == attacker)
    {
        return;
    }
    let atk_info = st.players_by_userid.get(&attacker);
    let vic_info = st.players_by_userid.get(&userid);
    let atk_name = atk_info
        .map(|p| p.name.clone())
        .unwrap_or_else(|| format!("uid#{attacker}"));
    let vic_name = vic_info
        .map(|p| p.name.clone())
        .unwrap_or_else(|| format!("uid#{userid}"));
    let atk_eid = atk_info.map(|p| p.entity_id);
    if !matches_attacker_filter(attacker, atk_eid, &atk_name, pov_entity_id, filter_lower, cfg) {
        return;
    }
    ensure_player_stat(stats, st, attacker).uber_drops += 1;
    let vic_pos = vic_info
        .and_then(|p| world.players.get(p.entity_id as usize))
        .filter(|p| p.in_pvs && p.origin != [0.0; 3])
        .map(|p| p.origin);
    let atk_pos = atk_eid
        .and_then(|id| world.players.get(id as usize))
        .filter(|p| p.in_pvs && p.origin != [0.0; 3])
        .map(|p| p.origin);
    highlights.push(Highlight {
        kind: HighlightKind::UberDrop,
        score: 100,
        start_tick: tick,
        peak_tick: tick,
        end_tick: tick,
        attacker: atk_name,
        attacker_userid: attacker,
        victim: vic_name.clone(),
        weapon: "uber_drop".into(),
        detail: format!("Dropped {vic_name} with full uber (100%)"),
        attacker_pos: atk_pos,
        victim_pos: vic_pos,
        distance_hu: match (atk_pos, vic_pos) {
            (Some(a), Some(v)) => Some(dist3(a, v)),
            _ => None,
        },
        airtime_ticks: None,
        air_height_hu: None,
        flick_deg: None,
        uber_pct: Some(100.0),
    });
}

fn flush_streak(
    attacker_uid: u16,
    streak: &PendingStreak,
    pov_entity_id: Option<u16>,
    filter_lower: &Option<String>,
    cfg: &AnalyzerConfig,
    st: &StringTableStore,
    highlights: &mut Vec<Highlight>,
) {
    if streak.kills.len() < cfg.min_streak {
        return;
    }
    let atk_info = st.players_by_userid.get(&attacker_uid);
    let atk_name = atk_info
        .map(|p| p.name.clone())
        .unwrap_or_else(|| format!("uid#{attacker_uid}"));
    let atk_eid = atk_info.map(|p| p.entity_id);
    if !matches_attacker_filter(
        attacker_uid,
        atk_eid,
        &atk_name,
        pov_entity_id,
        filter_lower,
        cfg,
    ) {
        return;
    }
    let first_tick = streak.kills.first().unwrap().0;
    let last_tick = streak.kills.last().unwrap().0;
    let count = streak.kills.len();
    let weapons: Vec<&str> = streak.kills.iter().map(|(_, _, w)| w.as_str()).collect();
    let primary_weapon = weapons[0].to_string();
    highlights.push(Highlight {
        kind: HighlightKind::MultiKill,
        score: 70 + (count as u32 * 12),
        start_tick: first_tick,
        peak_tick: last_tick,
        end_tick: last_tick,
        attacker: atk_name,
        attacker_userid: attacker_uid,
        victim: format!("{count} players"),
        weapon: primary_weapon,
        detail: format!("{count}k in {:.1}s", (last_tick - first_tick) as f32 * 0.015),
        attacker_pos: None,
        victim_pos: None,
        distance_hu: None,
        airtime_ticks: None,
        air_height_hu: None,
        flick_deg: None,
        uber_pct: None,
    });
}

pub(crate) fn build_clip_windows(highlights: &[Highlight], pad_before: i32, pad_after: i32) -> Vec<ClipWindow> {
    let mut clips: Vec<ClipWindow> = Vec::new();
    for h in highlights {
        let start = (h.start_tick - pad_before).max(0);
        let end = h.end_tick + pad_after;
        if let Some(last) = clips.last_mut() {
            if start <= last.end_tick && last.attacker_userid == h.attacker_userid {
                last.end_tick = last.end_tick.max(end);
                if h.score > last.max_score {
                    last.max_score = h.score;
                    last.peak_tick = h.peak_tick;
                }
                last.labels.push(h.detail.clone());
                continue;
            }
        }
        clips.push(ClipWindow {
            start_tick: start,
            peak_tick: h.peak_tick,
            end_tick: end,
            max_score: h.score,
            attacker: h.attacker.clone(),
            attacker_userid: h.attacker_userid,
            labels: vec![h.detail.clone()],
        });
    }
    clips
}

/// Compute maximum angular snap (in degrees) inside `[kill_tick - max_age_ticks ..= kill_tick]`.
fn compute_flick_degrees(hist: &AimRing, kill_tick: i32, max_age_ticks: i32) -> Option<f32> {
    let latest = hist.latest()?;
    if (kill_tick - latest.tick).abs() > 4 {
        return None;
    }
    let mut max_delta = 0.0f32;
    let n = hist.len as usize;
    for i in 0..n {
        let s = hist.buf[i];
        let age = latest.tick - s.tick;
        if age >= 1 && age <= max_age_ticks {
            let dp = angle_diff(latest.pitch, s.pitch);
            let dy = angle_diff(latest.yaw, s.yaw);
            let deg = (dp * dp + dy * dy).sqrt();
            if deg > max_delta {
                max_delta = deg;
            }
        }
    }
    Some(max_delta)
}

#[inline]
fn angle_diff(a: f32, b: f32) -> f32 {
    let mut d = (a - b) % 360.0;
    if d > 180.0 {
        d -= 360.0;
    } else if d < -180.0 {
        d += 360.0;
    }
    d
}

#[inline]
fn dist3(a: [f32; 3], b: [f32; 3]) -> f32 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    (dx * dx + dy * dy + dz * dz).sqrt()
}

fn is_projectile_weapon(weapon: &str, custom_kill: i32) -> bool {
    if custom_kill == TF_DMG_CUSTOM_ROCKET_DIRECTHIT {
        return true;
    }
    matches!(
        weapon,
        "tf_projectile_rocket"
            | "quake_rl"
            | "rocketlauncher_directhit"
            | "blackbox"
            | "liberty_launcher"
            | "dumpster_device"
            | "airstrike"
            | "cow_mangler"
            | "tf_projectile_pipe"
            | "tf_projectile_pipe_remote"
            | "loch_n_load"
            | "iron_bomber"
            | "loose_cannon"
            | "loose_cannon_impact"
            | "tf_projectile_arrow"
            | "huntsman"
            | "compound_bow"
            | "crusaders_crossbow"
            | "flaregun"
            | "detonator"
            | "scorch_shot"
            | "manmelter"
            | "deflect_rocket"
            | "deflect_promode"
            | "deflect_arrow"
            | "deflect_flare"
            | "rescue_ranger"
            | "guillotine"
            | "sandman"
            | "wrap_assassin"
    )
}
