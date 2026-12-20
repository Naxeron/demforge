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
pub enum KnownEventKind {
    Other,
    PlayerDeath,
    PlayerHurt,
    PlayerSpawn,
    PlayerTeam,
    PlayerChangeClass,
    PlayerChangeName,
    PlayerDisconnect,
    PlayerChargeDeployed,
    MedicDeath,
    RoundStart,
    RoundWin,
    ObjectDestroyed,
    NpcHurt,
    PlayerHealed,
    BuildingHealed,
}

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
    pub death_flags: i32,
    pub rocket_jump: bool,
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

    /// Decode a `svc_GameEvent` sub-stream. Returns `(descriptor, values)` only
    /// for tracked events; skips untracked events without allocating.
    pub fn decode_event(
        &self,
        r: &mut BitReader<'_>,
        decode_all: bool,
    ) -> Result<Option<(&EventDescriptor, Vec<EventValue>)>, DemoError> {
        let id = r.read_u32(9)? as u16;
        let Some(desc) = self.get(id) else {
            return Ok(None);
        };
        if !decode_all && desc.kind == KnownEventKind::Other {
            return Ok(None);
        }
        let mut values = Vec::with_capacity(desc.fields.len());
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
            values.push(val);
        }
        Ok(Some((desc, values)))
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
        death_flags: 0,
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
            "death_flags" => ev.death_flags = v.as_i32().unwrap_or(0),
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
