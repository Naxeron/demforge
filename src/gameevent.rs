//! Source Engine `svc_GameEventList` and `svc_GameEvent` parser.
//!
//! Decodes the self-describing event schema once from `svc_GameEventList`,
//! then resolves each `svc_GameEvent` directly by integer event ID—avoiding
//! string hashing and allocating only for events the analyzer actually cares about.

use crate::bitreader::BitReader;
use crate::demo::DemoError;

/// Field types from Source Engine's `IGameEventManager2`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EventFieldType {
    Local = 0,
    String = 1,
    Float = 2,
    Long = 3,
    Short = 4,
    Byte = 5,
    Bool = 6,
}

impl EventFieldType {
    #[inline]
    fn from_u8(v: u8) -> Result<Self, DemoError> {
        match v {
            0 => Ok(Self::Local),
            1 => Ok(Self::String),
            2 => Ok(Self::Float),
            3 => Ok(Self::Long),
            4 => Ok(Self::Short),
            5 => Ok(Self::Byte),
            6 => Ok(Self::Bool),
            _ => Err(DemoError::Protocol(format!("invalid game event field type {v}"))),
        }
    }
}

#[derive(Debug, Clone)]
pub struct EventFieldDef {
    pub name: String,
    pub ty: EventFieldType,
}

#[derive(Debug, Clone)]
pub struct EventDescriptor {
    pub id: u16,
    pub name: String,
    pub fields: Vec<EventFieldDef>,
    pub kind: KnownEventKind,
}

/// Fast enum tag assigned at schema-load time so per-event dispatch is a single
/// integer switch rather than string comparison.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum KnownEventKind {
    Other = 0,
    PlayerDeath = 1,
    PlayerHurt = 2,
    PlayerSpawn = 3,
    PlayerTeam = 4,
    PlayerChangeClass = 5,
    PlayerChangeName = 6,
    PlayerDisconnect = 7,
    PlayerChargeDeployed = 8,
    MedicDeath = 9,
    RoundStart = 10,
    RoundWin = 11,
    ObjectDestroyed = 12,
    NpcHurt = 13,
    PlayerHealed = 14,
    BuildingHealed = 15,
    TeamplayPointCaptured = 16,
    TeamplayCaptureBlocked = 17,
    TeamplayFlagEvent = 18,
    ControlPointStartTouch = 19,
    ControlPointEndTouch = 20,
}

impl KnownEventKind {
    #[inline(always)]
    pub const fn bit(self) -> u32 {
        1u32 << (self as u8)
    }
}

/// Event kind mask for `analyzer.rs` (`--fast` and `--full` CLI scans).
pub const EVENT_MASK_ANALYZER: u32 = KnownEventKind::PlayerDeath.bit()
    | KnownEventKind::PlayerHurt.bit()
    | KnownEventKind::MedicDeath.bit();

/// Event kind mask for `timeline.rs` (`demforge-view` full scene/HUD reconstruction).
pub const EVENT_MASK_TIMELINE: u32 = KnownEventKind::PlayerHurt.bit()
    | KnownEventKind::NpcHurt.bit()
    | KnownEventKind::PlayerHealed.bit()
    | KnownEventKind::BuildingHealed.bit()
    | KnownEventKind::PlayerDeath.bit()
    | KnownEventKind::MedicDeath.bit()
    | KnownEventKind::ObjectDestroyed.bit()
    | KnownEventKind::TeamplayPointCaptured.bit()
    | KnownEventKind::TeamplayCaptureBlocked.bit()
    | KnownEventKind::TeamplayFlagEvent.bit()
    | KnownEventKind::ControlPointStartTouch.bit()
    | KnownEventKind::ControlPointEndTouch.bit()
    | KnownEventKind::RoundStart.bit();

#[derive(Debug, Clone)]
pub enum EventValue {
    String(String),
    Float(f32),
    Int(i32),
    Bool(bool),
}

impl EventValue {
    #[inline]
    pub fn as_i32(&self) -> Option<i32> {
        match self {
            EventValue::Int(v) => Some(*v),
            EventValue::Bool(b) => Some(*b as i32),
            _ => None,
        }
    }

    #[inline]
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            EventValue::Bool(b) => Some(*b),
            EventValue::Int(v) => Some(*v != 0),
            _ => None,
        }
    }

    #[inline]
    pub fn as_str(&self) -> Option<&str> {
        match self {
            EventValue::String(s) => Some(s.as_str()),
            _ => None,
        }
    }
}

/// Decoded `player_death` event with zero hash lookups.
#[derive(Debug, Clone)]
pub struct PlayerDeathEvent {
    pub tick: i32,
    pub userid: u16,
    pub attacker: u16,
    pub assister: u16,
    pub weapon: String,
    pub weapon_def_index: i32,
    pub custom_kill: i32,
    pub crit_type: i32,
    pub damage_bits: i32,
    pub death_flags: i32,
    pub kill_streak_total: u16,
    pub kill_streak_wep: u16,
    pub kill_streak_assist: u16,
    pub kill_streak_victim: u16,
    pub penetrate_count: u8,
    pub silent_kill: bool,
    pub rocket_jump: bool,
}

/// Decoded `object_destroyed` event (for both entity cleanup AND killfeed row!).
#[derive(Debug, Clone)]
pub struct ObjectDestroyedEvent {
    pub tick: i32,
    pub userid: u16,
    pub attacker: u16,
    pub assister: u16,
    pub weapon: String,
    pub object_type: i32,
    pub index: u16,
    pub was_building: bool,
    pub damage_bits: i32,
}

/// Decoded `teamplay_point_captured` event (`cappers` = raw 1-based entity index bytes).
#[derive(Debug, Clone)]
pub struct PointCapturedEvent {
    pub tick: i32,
    pub cp: i32,
    pub cp_name: String,
    pub team: u8,
    pub capper_entities: Vec<u8>,
}

/// Decoded `teamplay_capture_blocked` event.
#[derive(Debug, Clone)]
pub struct CaptureBlockedEvent {
    pub tick: i32,
    pub cp: i32,
    pub cp_name: String,
    pub blocker_entity: u8,
}

/// Decoded `teamplay_flag_event` event.
#[derive(Debug, Clone, Copy)]
pub struct FlagEvent {
    pub tick: i32,
    pub player_entity: u8,
    pub event_type: i32, // 1=pickup, 2=capture, 3=defend, 4=dropped, 5=returned
    pub team: u8,
}

/// Decoded `controlpoint_starttouch` / `controlpoint_endtouch` event.
#[derive(Debug, Clone, Copy)]
pub struct ControlPointTouchEvent {
    pub tick: i32,
    pub player_entity: u8,
    pub area: i8,
}

/// Decoded `player_hurt` event.
#[derive(Debug, Clone, Copy)]
pub struct PlayerHurtEvent {
    pub tick: i32,
    pub userid: u16,
    pub attacker: u16,
    pub health: i16,
    pub damage: i16,
    pub crit: bool,
    pub minicrit: bool,
    pub weapon_id: i16,
    pub bonus_effect: i8,
}

/// Decoded `npc_hurt` event (buildings, MvM tanks, bosses).
#[derive(Debug, Clone, Copy)]
pub struct NpcHurtEvent {
    pub tick: i32,
    pub entindex: u16,
    pub attacker_player: u16,
    pub health: i32,
    pub damage: i16,
    pub crit: bool,
}

/// Decoded `player_healed` event.
#[derive(Debug, Clone, Copy)]
pub struct PlayerHealedEvent {
    pub tick: i32,
    pub patient: u16,
    pub healer: u16,
    pub amount: i16,
}

/// Decoded `building_healed` event.
#[derive(Debug, Clone, Copy)]
pub struct BuildingHealedEvent {
    pub tick: i32,
    pub building: u16,
    pub healer: u16,
    pub amount: i16,
}

/// Registry built from `svc_GameEventList`. Indexed directly by 9-bit `event_id`.
#[derive(Debug, Default)]
pub struct GameEventSchema {
    by_id: Vec<Option<EventDescriptor>>,
}

impl GameEventSchema {
    pub fn parse_event_list(
        &mut self,
        num_events: u16,
        r: &mut BitReader<'_>,
    ) -> Result<(), DemoError> {
        self.by_id.clear();
        self.by_id.resize(512, None);

        for _ in 0..num_events {
            let id = r.read_u32(9)? as u16;
            let name = r.read_cstring()?;
            let mut fields = Vec::new();
            loop {
                let raw_ty = r.read_u32(3)? as u8;
                if raw_ty == 0 {
                    break;
                }
                let ty = EventFieldType::from_u8(raw_ty)?;
                let field_name = r.read_cstring()?;
                fields.push(EventFieldDef {
                    name: field_name,
                    ty,
                });
            }
            let kind = match name.as_str() {
                "player_death" => KnownEventKind::PlayerDeath,
                "player_hurt" => KnownEventKind::PlayerHurt,
                "player_spawn" => KnownEventKind::PlayerSpawn,
                "player_team" => KnownEventKind::PlayerTeam,
                "player_changeclass" => KnownEventKind::PlayerChangeClass,
                "player_changename" => KnownEventKind::PlayerChangeName,
                "player_disconnect" => KnownEventKind::PlayerDisconnect,
                "player_chargedeployed" => KnownEventKind::PlayerChargeDeployed,
                "medic_death" => KnownEventKind::MedicDeath,
                "teamplay_round_start" => KnownEventKind::RoundStart,
                "teamplay_round_win" => KnownEventKind::RoundWin,
                "object_destroyed" => KnownEventKind::ObjectDestroyed,
                "npc_hurt" => KnownEventKind::NpcHurt,
                "player_healed" => KnownEventKind::PlayerHealed,
                "building_healed" => KnownEventKind::BuildingHealed,
                "teamplay_point_captured" => KnownEventKind::TeamplayPointCaptured,
                "teamplay_capture_blocked" => KnownEventKind::TeamplayCaptureBlocked,
                "teamplay_flag_event" => KnownEventKind::TeamplayFlagEvent,
                "controlpoint_starttouch" => KnownEventKind::ControlPointStartTouch,
                "controlpoint_endtouch" => KnownEventKind::ControlPointEndTouch,
                _ => KnownEventKind::Other,
            };
            if (id as usize) < self.by_id.len() {
                self.by_id[id as usize] = Some(EventDescriptor {
                    id,
                    name,
                    fields,
                    kind,
                });
            }
        }
        Ok(())
    }

    #[inline]
    pub fn get(&self, id: u16) -> Option<&EventDescriptor> {
        self.by_id.get(id as usize).and_then(|o| o.as_ref())
    }

    pub fn count(&self) -> usize {
        self.by_id.iter().filter(|o| o.is_some()).count()
    }

    /// Decode a `svc_GameEvent` sub-stream into a caller-owned reusable `Vec<EventValue>`,
    /// skipping any event whose `KnownEventKind` bit is not set in `allowed_mask` in O(1)
    /// without decoding fields or allocating.
    #[inline]
    pub fn decode_event_into<'a>(
        &'a self,
        r: &mut BitReader<'_>,
        allowed_mask: u32,
        out: &mut Vec<EventValue>,
    ) -> Result<Option<&'a EventDescriptor>, DemoError> {
        let id = r.read_u32(9)? as u16;
        let Some(desc) = self.get(id) else {
            return Ok(None);
        };
        if (allowed_mask & desc.kind.bit()) == 0 {
            return Ok(None);
        }
        out.clear();
        for f in &desc.fields {
            let val = match f.ty {
                EventFieldType::Local => EventValue::Int(0),
                EventFieldType::String => EventValue::String(r.read_cstring()?),
                EventFieldType::Float => EventValue::Float(r.read_f32()?),
                EventFieldType::Long => EventValue::Int(r.read_i32(32)?),
                EventFieldType::Short => EventValue::Int(r.read_i32(16)?),
                EventFieldType::Byte => EventValue::Int(r.read_u8()? as i32),
                EventFieldType::Bool => EventValue::Bool(r.read_bit()?),
            };
            out.push(val);
        }
        Ok(Some(desc))
    }

    /// Decode a `svc_GameEvent` sub-stream. Returns `(descriptor, values)` only
    /// for tracked events; skips untracked events without allocating.
    pub fn decode_event(
        &self,
        r: &mut BitReader<'_>,
        decode_all: bool,
    ) -> Result<Option<(&EventDescriptor, Vec<EventValue>)>, DemoError> {
        let mask = if decode_all {
            u32::MAX
        } else {
            !KnownEventKind::Other.bit()
        };
        let mut values = Vec::new();
        match self.decode_event_into(r, mask, &mut values)? {
            Some(desc) => Ok(Some((desc, values))),
            None => Ok(None),
        }
    }
}

/// Extract a strongly-typed `PlayerDeathEvent` from a decoded descriptor+values pair.
pub fn parse_player_death(
    tick: i32,
    desc: &EventDescriptor,
    values: &[EventValue],
) -> PlayerDeathEvent {
    let mut ev = PlayerDeathEvent {
        tick,
        userid: 0,
        attacker: 0,
        assister: 0,
        weapon: String::new(),
        weapon_def_index: -1,
        custom_kill: 0,
        crit_type: 0,
        damage_bits: 0,
        death_flags: 0,
        kill_streak_total: 0,
        kill_streak_wep: 0,
        kill_streak_assist: 0,
        kill_streak_victim: 0,
        penetrate_count: 0,
        silent_kill: false,
        rocket_jump: false,
    };
    for (f, v) in desc.fields.iter().zip(values.iter()) {
        match f.name.as_str() {
            "userid" => ev.userid = v.as_i32().unwrap_or(0) as u16,
            "attacker" => ev.attacker = v.as_i32().unwrap_or(0) as u16,
            "assister" => ev.assister = v.as_i32().unwrap_or(0) as u16,
            "weapon" => {
                if let Some(s) = v.as_str() {
                    ev.weapon.push_str(s);
                }
            }
            "weapon_def_index" => ev.weapon_def_index = v.as_i32().unwrap_or(-1),
            "customkill" => ev.custom_kill = v.as_i32().unwrap_or(0),
            "crit_type" => ev.crit_type = v.as_i32().unwrap_or(0),
            "damagebits" => ev.damage_bits = v.as_i32().unwrap_or(0),
            "death_flags" => ev.death_flags = v.as_i32().unwrap_or(0),
            "kill_streak_total" => ev.kill_streak_total = v.as_i32().unwrap_or(0).clamp(0, 65535) as u16,
            "kill_streak_wep" => ev.kill_streak_wep = v.as_i32().unwrap_or(0).clamp(0, 65535) as u16,
            "kill_streak_assist" => ev.kill_streak_assist = v.as_i32().unwrap_or(0).clamp(0, 65535) as u16,
            "kill_streak_victim" => ev.kill_streak_victim = v.as_i32().unwrap_or(0).clamp(0, 65535) as u16,
            "playerpenetratecount" => ev.penetrate_count = v.as_i32().unwrap_or(0).clamp(0, 255) as u8,
            "silent_kill" => ev.silent_kill = v.as_bool().unwrap_or(false),
            "rocket_jump" => ev.rocket_jump = v.as_bool().unwrap_or(false),
            _ => {}
        }
    }
    ev
}

/// Extract a strongly-typed `PlayerHurtEvent`.
pub fn parse_player_hurt(
    tick: i32,
    desc: &EventDescriptor,
    values: &[EventValue],
) -> PlayerHurtEvent {
    let mut ev = PlayerHurtEvent {
        tick,
        userid: 0,
        attacker: 0,
        health: 0,
        damage: 0,
        crit: false,
        minicrit: false,
        weapon_id: 0,
        bonus_effect: 4, // kBonusEffect_None
    };
    for (f, v) in desc.fields.iter().zip(values.iter()) {
        match f.name.as_str() {
            "userid" => ev.userid = v.as_i32().unwrap_or(0) as u16,
            "attacker" => ev.attacker = v.as_i32().unwrap_or(0) as u16,
            "health" => ev.health = v.as_i32().unwrap_or(0) as i16,
            "damageamount" => ev.damage = v.as_i32().unwrap_or(0) as i16,
            "crit" => ev.crit = v.as_bool().unwrap_or(false),
            "minicrit" => ev.minicrit = v.as_bool().unwrap_or(false),
            "weaponid" => ev.weapon_id = v.as_i32().unwrap_or(0) as i16,
            "bonuseffect" => ev.bonus_effect = v.as_i32().unwrap_or(4).clamp(-128, 127) as i8,
            _ => {}
        }
    }
    ev
}

/// Extract a strongly-typed `NpcHurtEvent` (sentries, dispensers, teleporters, tanks, bosses).
pub fn parse_npc_hurt(
    tick: i32,
    desc: &EventDescriptor,
    values: &[EventValue],
) -> NpcHurtEvent {
    let mut ev = NpcHurtEvent {
        tick,
        entindex: 0,
        attacker_player: 0,
        health: 0,
        damage: 0,
        crit: false,
    };
    for (f, v) in desc.fields.iter().zip(values.iter()) {
        match f.name.as_str() {
            "entindex" => ev.entindex = v.as_i32().unwrap_or(0).max(0) as u16,
            "attacker_player" => ev.attacker_player = v.as_i32().unwrap_or(0).max(0) as u16,
            "health" => ev.health = v.as_i32().unwrap_or(0),
            "damageamount" => ev.damage = v.as_i32().unwrap_or(0) as i16,
            "crit" => ev.crit = v.as_bool().unwrap_or(false),
            _ => {}
        }
    }
    ev
}

/// Extract a strongly-typed `PlayerHealedEvent`.
pub fn parse_player_healed(
    tick: i32,
    desc: &EventDescriptor,
    values: &[EventValue],
) -> PlayerHealedEvent {
    let mut ev = PlayerHealedEvent {
        tick,
        patient: 0,
        healer: 0,
        amount: 0,
    };
    for (f, v) in desc.fields.iter().zip(values.iter()) {
        match f.name.as_str() {
            "patient" => ev.patient = v.as_i32().unwrap_or(0).max(0) as u16,
            "healer" => ev.healer = v.as_i32().unwrap_or(0).max(0) as u16,
            "amount" => ev.amount = v.as_i32().unwrap_or(0) as i16,
            _ => {}
        }
    }
    ev
}

/// Extract a strongly-typed `BuildingHealedEvent`.
pub fn parse_building_healed(
    tick: i32,
    desc: &EventDescriptor,
    values: &[EventValue],
) -> BuildingHealedEvent {
    let mut ev = BuildingHealedEvent {
        tick,
        building: 0,
        healer: 0,
        amount: 0,
    };
    for (f, v) in desc.fields.iter().zip(values.iter()) {
        match f.name.as_str() {
            "building" => ev.building = v.as_i32().unwrap_or(0).max(0) as u16,
            "healer" => ev.healer = v.as_i32().unwrap_or(0).max(0) as u16,
            "amount" => ev.amount = v.as_i32().unwrap_or(0) as i16,
            _ => {}
        }
    }
    ev
}

/// Extract the destroyed building entity index (`index`) from an `object_destroyed` event.
pub fn parse_object_destroyed_index(
    desc: &EventDescriptor,
    values: &[EventValue],
) -> Option<u16> {
    for (f, v) in desc.fields.iter().zip(values.iter()) {
        if f.name == "index" {
            let idx = v.as_i32().unwrap_or(0);
            if idx > 0 && idx < 2048 {
                return Some(idx as u16);
            }
        }
    }
    None
}

/// Extract `full_reset` flag from a `teamplay_round_start` event (defaults true when absent).
pub fn parse_round_start_full_reset(
    desc: &EventDescriptor,
    values: &[EventValue],
) -> bool {
    for (f, v) in desc.fields.iter().zip(values.iter()) {
        if f.name == "full_reset" {
            return v.as_bool().unwrap_or(true);
        }
    }
    true
}

/// Extract full `object_destroyed` event details (for killfeed + entity deletion).
pub fn parse_object_destroyed(
    tick: i32,
    desc: &EventDescriptor,
    values: &[EventValue],
) -> ObjectDestroyedEvent {
    let mut ev = ObjectDestroyedEvent {
        tick,
        userid: 0,
        attacker: 0,
        assister: 0,
        weapon: String::new(),
        object_type: -1,
        index: 0,
        was_building: false,
        damage_bits: 0,
    };
    for (f, v) in desc.fields.iter().zip(values.iter()) {
        match f.name.as_str() {
            "userid" => ev.userid = v.as_i32().unwrap_or(0).max(0) as u16,
            "attacker" => ev.attacker = v.as_i32().unwrap_or(0).max(0) as u16,
            "assister" => ev.assister = v.as_i32().unwrap_or(0).max(0) as u16,
            "weapon" => {
                if let Some(s) = v.as_str() {
                    ev.weapon.push_str(s);
                }
            }
            "objecttype" => ev.object_type = v.as_i32().unwrap_or(-1),
            "index" => {
                let idx = v.as_i32().unwrap_or(0);
                if idx > 0 && idx < 2048 {
                    ev.index = idx as u16;
                }
            }
            "was_building" => ev.was_building = v.as_bool().unwrap_or(false),
            "damagebits" => ev.damage_bits = v.as_i32().unwrap_or(0),
            _ => {}
        }
    }
    ev
}

pub fn parse_point_captured(
    tick: i32,
    desc: &EventDescriptor,
    values: &[EventValue],
) -> PointCapturedEvent {
    let mut ev = PointCapturedEvent {
        tick,
        cp: -1,
        cp_name: String::new(),
        team: 0,
        capper_entities: Vec::new(),
    };
    for (f, v) in desc.fields.iter().zip(values.iter()) {
        match f.name.as_str() {
            "cp" => ev.cp = v.as_i32().unwrap_or(-1),
            "cpname" => {
                if let Some(s) = v.as_str() {
                    ev.cp_name.push_str(s);
                }
            }
            "team" => ev.team = v.as_i32().unwrap_or(0).clamp(0, 255) as u8,
            "cappers" => {
                if let Some(s) = v.as_str() {
                    // Source encodes `cappers` as a byte string of 1-based entity indices!
                    for b in s.as_bytes() {
                        if *b > 0 && *b < 128 {
                            ev.capper_entities.push(*b);
                        }
                    }
                }
            }
            _ => {}
        }
    }
    ev
}

pub fn parse_capture_blocked(
    tick: i32,
    desc: &EventDescriptor,
    values: &[EventValue],
) -> CaptureBlockedEvent {
    let mut ev = CaptureBlockedEvent {
        tick,
        cp: -1,
        cp_name: String::new(),
        blocker_entity: 0,
    };
    for (f, v) in desc.fields.iter().zip(values.iter()) {
        match f.name.as_str() {
            "cp" => ev.cp = v.as_i32().unwrap_or(-1),
            "cpname" => {
                if let Some(s) = v.as_str() {
                    ev.cp_name.push_str(s);
                }
            }
            "blocker" => ev.blocker_entity = v.as_i32().unwrap_or(0).clamp(0, 255) as u8,
            _ => {}
        }
    }
    ev
}

pub fn parse_flag_event(
    tick: i32,
    desc: &EventDescriptor,
    values: &[EventValue],
) -> FlagEvent {
    let mut ev = FlagEvent {
        tick,
        player_entity: 0,
        event_type: 0,
        team: 0,
    };
    for (f, v) in desc.fields.iter().zip(values.iter()) {
        match f.name.as_str() {
            "player" => ev.player_entity = v.as_i32().unwrap_or(0).clamp(0, 255) as u8,
            "eventtype" => ev.event_type = v.as_i32().unwrap_or(0),
            "team" => ev.team = v.as_i32().unwrap_or(0).clamp(0, 255) as u8,
            _ => {}
        }
    }
    ev
}

pub fn parse_cp_touch(
    tick: i32,
    desc: &EventDescriptor,
    values: &[EventValue],
) -> ControlPointTouchEvent {
    let mut ev = ControlPointTouchEvent {
        tick,
        player_entity: 0,
        area: -1,
    };
    for (f, v) in desc.fields.iter().zip(values.iter()) {
        match f.name.as_str() {
            "player" => ev.player_entity = v.as_i32().unwrap_or(0).clamp(0, 255) as u8,
            "area" => ev.area = v.as_i32().unwrap_or(-1).clamp(-1, 127) as i8,
            _ => {}
        }
    }
    ev
}
