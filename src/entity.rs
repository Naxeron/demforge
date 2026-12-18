//! Selective `svc_PacketEntities` delta decoder and lightweight entity state tracker.
//!
//! Decodes every entity update bit-exact against the compiled SendTables, while
//! skipping the ~98% of properties we don't track with zero heap allocations.

use crate::bitreader::BitReader;
use crate::datatable::{ClassKind, CompiledClass, DataTables, DecodedValue, TrackSlot};
use crate::demo::DemoError;
use crate::stringtable::StringTableStore;

pub const MAX_EDICTS: usize = 2048;
pub const FL_ONGROUND: i32 = 1 << 0;
pub const FL_DUCKING: i32 = 1 << 1;
pub const FL_INWATER: i32 = 1 << 10;

/// Live spatial/combat state tracked for each player entity (`1..=127`).
#[derive(Debug, Clone, Copy)]
pub struct PlayerEntityState {
    pub in_pvs: bool,
    pub has_flags: bool,
    pub origin: [f32; 3],
    pub velocity: [f32; 3],
    pub eye_pitch: f32,
    pub eye_yaw: f32,
    pub view_offset_z: f32,
    pub flags: i32,
    pub health: i32,
    pub life_state: i32,
    pub team: i32,
    pub class_id: i32,
    pub active_weapon_ehandle: u32,
    /// Continuous count of ticks this player has been airborne (`!(flags & FL_ONGROUND)`).
    pub airborne_ticks: u32,
    /// Z height when the player last left the ground (or entered PVS).
    pub launch_z: f32,
    /// Peak Z height reached during the current continuous airborne arc.
    pub peak_z: f32,
    /// Last tick we saw an update for this player.
    pub last_update_tick: i32,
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
            // Assume grounded until `m_fFlags` is actually received
            flags: FL_ONGROUND,
            health: 0,
            life_state: 0,
            team: 0,
            class_id: 0,
            active_weapon_ehandle: 0,
            airborne_ticks: 0,
            launch_z: 0.0,
            peak_z: 0.0,
            last_update_tick: 0,
        }
    }
}

impl PlayerEntityState {
    #[inline]
    pub fn is_airborne(&self) -> bool {
        self.has_flags && (self.flags & FL_ONGROUND) == 0 && (self.flags & FL_INWATER) == 0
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
}

/// Tracked live projectile state (rockets, pipes, arrows, flares, etc.).
#[derive(Debug, Clone, Copy, Default)]
pub struct ProjectileState {
    pub active: bool,
    pub class_id: u16,
    pub owner_entity: u16,
    pub spawn_tick: i32,
    pub spawn_origin: [f32; 3],
    pub origin: [f32; 3],
    pub initial_vel: [f32; 3],
    pub critical: bool,
}

#[derive(Debug, Clone, Copy, Default)]
struct EntitySlot {
    active: bool,
    class_id: u16,
    kind: ClassKind,
}

impl Default for ClassKind {
    fn default() -> Self {
        ClassKind::Other
    }
}

/// Lightweight world state updated tick-by-tick from `svc_PacketEntities`.
pub struct EntityWorld {
    slots: Vec<EntitySlot>,
    /// Player states indexed by 1-based entity index (`0..=128`).
    pub players: Vec<PlayerEntityState>,
    /// Active mediguns indexed by entity index (`0..MAX_EDICTS`).
    pub mediguns: Vec<Option<MedigunState>>,
    /// Active projectiles indexed by entity index (`0..MAX_EDICTS`).
    pub projectiles: Vec<ProjectileState>,
    /// Static baselines per `(baseline_slot 0|1, entity_id)` for `update_baseline`.
    pub entities_decoded: u64,
    pub props_decoded: u64,
}

impl Default for EntityWorld {
    fn default() -> Self {
        Self::new()
    }
}

impl EntityWorld {
    pub fn new() -> Self {
        Self {
            slots: vec![EntitySlot::default(); MAX_EDICTS],
            players: vec![PlayerEntityState::default(); 128],
            mediguns: vec![None; MAX_EDICTS],
            projectiles: vec![ProjectileState::default(); MAX_EDICTS],
            entities_decoded: 0,
            props_decoded: 0,
        }
    }

    /// Look up the highest medigun charge owned by a given player entity index.
    pub fn player_uber_charge(&self, player_entity: u16) -> f32 {
        let mut best = 0.0f32;
        for m in self.mediguns.iter().flatten() {
            if m.owner_entity == player_entity && m.charge_level > best {
                best = m.charge_level;
            }
        }
        best
    }

    /// Decode a `svc_PacketEntities` payload and update tracked player/medigun/projectile states.
    pub fn apply_packet_entities(
        &mut self,
        tick: i32,
        is_delta: bool,
        updated_entries: u16,
        dt: &DataTables,
        st: &StringTableStore,
        r: &mut BitReader<'_>,
    ) -> Result<(), DemoError> {
        let mut entity_id: i32 = -1;

        for _ in 0..updated_entries {
            let delta = r.read_ubitvar()?;
            entity_id += 1 + delta as i32;
            if entity_id < 0 || (entity_id as usize) >= MAX_EDICTS {
                return Err(DemoError::Protocol(format!(
                    "entity_id {entity_id} out of range at tick {tick} (delta={delta})"
                )));
            }
            let eid = entity_id as usize;

            // 2-bit update header: bit0 = leave_pvs, bit1 = enter_pvs (or delete if leave_pvs)
            let leave_pvs = r.read_bit()?;
            if !leave_pvs {
                let enter_pvs = r.read_bit()?;
                if enter_pvs {
                    let class_id = r.read_u32(dt.class_bits)? as u16;
                    let _serial = r.read_u32(10)?;
                    let class = dt.get_class(class_id).ok_or_else(|| {
                        DemoError::Protocol(format!("unknown class_id {class_id} at tick {tick}"))
                    })?;

                    self.slots[eid] = EntitySlot {
                        active: true,
                        class_id,
                        kind: class.kind,
                    };

                    // Initialize entity from `instancebaseline` if tracked!
                    if class.kind != ClassKind::Other {
                        self.init_tracked_entity(eid, class_id, class.kind, tick);
                        if let Some(base_buf) = st.instance_baselines.get(&class_id) {
                            let mut br = base_buf.bit_reader();
                            self.decode_prop_list(eid, class, tick, &mut br)?;
                        }
                    }

                    // Decode delta props on top of baseline
                    self.decode_prop_list(eid, class, tick, r)?;
                    // Reset airborne baseline cleanly after EnterPVS so re-entering on
                    // high ground never looks like a +600 HU jump from an old launch_z!
                    if class.kind == ClassKind::Player && eid < self.players.len() {
                        let p = &mut self.players[eid];
                        p.airborne_ticks = 0;
                        p.launch_z = p.origin[2];
                        p.peak_z = p.origin[2];
                    }
                    self.entities_decoded += 1;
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
                    self.decode_prop_list(eid, class, tick, r)?;
                    self.entities_decoded += 1;
                }
            } else {
                let delete = r.read_bit()?;
                self.leave_or_delete(eid, delete);
            }
        }

        if is_delta {
            while r.read_bit()? {
                let del_id = r.read_u32(11)? as usize;
                if del_id < MAX_EDICTS {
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

        // Update continuous airborne tick counters for active players in PVS
        for p in &mut self.players {
            if p.in_pvs && p.has_flags && p.life_state == 0 {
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

    fn init_tracked_entity(&mut self, eid: usize, class_id: u16, kind: ClassKind, tick: i32) {
        match kind {
            ClassKind::Player => {
                if eid < self.players.len() {
                    self.players[eid].in_pvs = true;
                    self.players[eid].last_update_tick = tick;
                }
            }
            ClassKind::Medigun => {
                self.mediguns[eid] = Some(MedigunState::default());
            }
            ClassKind::Projectile => {
                self.projectiles[eid] = ProjectileState {
                    active: true,
                    class_id,
                    owner_entity: 0,
                    spawn_tick: tick,
                    spawn_origin: [0.0; 3],
                    origin: [0.0; 3],
                    initial_vel: [0.0; 3],
                    critical: false,
                };
            }
            _ => {}
        }
    }

    fn leave_or_delete(&mut self, eid: usize, delete: bool) {
        let kind = self.slots[eid].kind;
        if delete {
            self.slots[eid].active = false;
        }
        match kind {
            ClassKind::Player => {
                if eid < self.players.len() {
                    self.players[eid].in_pvs = false;
                    if delete {
                        self.players[eid].airborne_ticks = 0;
                    }
                }
            }
            ClassKind::Medigun => {
                if delete {
                    self.mediguns[eid] = None;
                }
            }
            ClassKind::Projectile => {
                self.projectiles[eid].active = false;
            }
            _ => {}
        }
    }

    /// Decode a Source 1 entity property delta list (`ReadFieldIndex` loop)
    /// using the compact L1-friendly `fast_props` table.
    #[inline]
    fn decode_prop_list(
        &mut self,
        eid: usize,
        class: &CompiledClass,
        tick: i32,
        r: &mut BitReader<'_>,
    ) -> Result<(), DemoError> {
        let mut prop_idx: i32 = -1;
        let fast = &class.fast_props;
        let cold = &class.props;

        while let Some(next_idx) = read_prop_index(r, prop_idx)? {
            prop_idx = next_idx;
            let fp = *fast.get(prop_idx as usize).ok_or_else(|| {
                DemoError::Protocol(format!(
                    "prop index {prop_idx} out of bounds for {} ({} props) at tick {tick}",
                    class.class_name,
                    fast.len()
                ))
            })?;
            self.props_decoded += 1;

            if fp.skip_or_need_decode(r, cold)? {
                continue;
            }

            let prop = &cold[fp.payload()];
            let val = prop.decoder.decode(r)?;
            self.apply_tracked_value(eid, class.kind, prop.track, tick, val);
        }
        Ok(())
    }

    #[inline]
    fn apply_tracked_value(
        &mut self,
        eid: usize,
        kind: ClassKind,
        slot: TrackSlot,
        tick: i32,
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
                    (TrackSlot::ActiveWeapon, DecodedValue::Int(h)) => {
                        p.active_weapon_ehandle = h as u32;
                    }
                    _ => {}
                }
            }
            ClassKind::Medigun => {
                let m = self.mediguns[eid].get_or_insert_with(MedigunState::default);
                match (slot, val) {
                    (TrackSlot::ChargeLevel, DecodedValue::Float(c)) => m.charge_level = c,
                    (TrackSlot::OwnerEntity, DecodedValue::Int(h)) => {
                        m.owner_entity = (h as u32 & 0x7FF) as u16;
                    }
                    (TrackSlot::HealingTarget, DecodedValue::Int(h)) => {
                        m.healing_target = (h as u32 & 0x7FF) as u16;
                    }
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
                    (TrackSlot::InitialVel, DecodedValue::Vec3(v)) => pr.initial_vel = v,
                    (TrackSlot::OwnerEntity, DecodedValue::Int(h)) => {
                        pr.owner_entity = (h as u32 & 0x7FF) as u16;
                    }
                    (TrackSlot::Critical, DecodedValue::Int(c)) => pr.critical = c != 0,
                    _ => {}
                }
            }
            _ => {}
        }
    }
}

/// Source Engine TF2 protocol 24 `CDeltaBitsReader::ReadNextPropIndex`:
/// `0` = end of prop list, `1` + `ReadUBitVar()` = delta to next prop index.
#[inline(always)]
fn read_prop_index(r: &mut BitReader<'_>, last: i32) -> Result<Option<i32>, DemoError> {
    if !r.read_bit()? {
        return Ok(None);
    }
    let diff = r.read_ubitvar()?;
    Ok(Some(last + 1 + diff as i32))
}
