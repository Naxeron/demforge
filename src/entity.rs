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
    pub body: u16,
    pub player_cond: u32,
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
            body: 0,
            player_cond: 0,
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
}

/// Tracked live weapon world-model index & clip (links from player `m_hActiveWeapon`).
#[derive(Debug, Clone, Copy)]
pub struct WeaponState {
    pub active: bool,
    pub world_model_index: u16,
    pub model_index: u16,
    pub clip1: i16,
}

impl Default for WeaponState {
    fn default() -> Self {
        Self {
            active: false,
            world_model_index: 0,
            model_index: 0,
            clip1: -1,
        }
    }
}

/// Tracked live dynamic map/gameplay entity (payload cart, sentries, dispensers, doors, ammo/health).
#[derive(Debug, Clone, Copy)]
pub struct DynamicPropState {
    pub active: bool,
    pub model_index: u16,
    pub origin: [f32; 3],
    pub angles: [f32; 3],
    pub skin: i8,
    pub body: u16,
    pub scale: f32,
    pub effects: u16,
    pub move_parent: u16, // 0 = none, else 1..2047
    pub team: u8,
}

impl Default for DynamicPropState {
    fn default() -> Self {
        Self {
            active: false,
            model_index: 0,
            origin: [0.0; 3],
            angles: [0.0; 3],
            skin: 0,
            body: 0,
            scale: 1.0,
            effects: 0,
            move_parent: 0,
            team: 0,
        }
    }
}

/// Tracked live projectile state (rockets, pipes, stickies, arrows, flares, etc.).
#[derive(Debug, Clone, Copy, Default)]
pub struct ProjectileState {
    pub active: bool,
    pub class_id: u16,
    pub model_index: u16,
    pub owner_entity: u16,
    pub team: u8,
    pub spawn_tick: i32,
    pub spawn_origin: [f32; 3],
    pub origin: [f32; 3],
    pub angles: [f32; 3],
    pub initial_vel: [f32; 3],
    pub critical: bool,
}

/// Tracked player cosmetic / hat / shield / backpack (`CTFWearable` with bone-merge).
#[derive(Debug, Clone, Copy, Default)]
pub struct WearableState {
    pub active: bool,
    pub owner_entity: u16,
    pub move_parent: u16,
    pub model_index: u16,
    pub skin: i8,
    pub team: u8,
    pub effects: u16,
    pub disguise_wearable: bool,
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
            weapons: vec![WeaponState::default(); MAX_EDICTS],
            projectiles: vec![ProjectileState::default(); MAX_EDICTS],
            dynamic_props: vec![DynamicPropState::default(); MAX_EDICTS],
            wearables: vec![WearableState::default(); MAX_EDICTS],
            viewmodels: vec![ViewModelState::default(); MAX_EDICTS],
            wearable_vms: vec![WearableVmState::default(); MAX_EDICTS],
            entities_decoded: 0,
            props_decoded: 0,
        }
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

    /// Resolve world-space `(origin, angles_deg)` for a dynamic prop, walking `moveparent` chains
    /// (e.g., TF2 Payload Bomb Cart `CDynamicProp` parented to `CFuncTrackTrain`).
    pub fn resolve_dynamic_prop_world(&self, eid: usize) -> Option<([f32; 3], [f32; 3])> {
        let dp = self.dynamic_props.get(eid)?;
        if !dp.active {
            return None;
        }
        let mut origin = dp.origin;
        let mut angles = dp.angles;
        let mut parent = dp.move_parent as usize;
        let mut depth = 0;
        while parent > 0 && parent < MAX_EDICTS && depth < 4 {
            depth += 1;
            let (p_orig, p_ang, next_parent) = if parent < self.players.len() && self.players[parent].in_pvs {
                let pl = &self.players[parent];
                (pl.origin, [0.0, pl.eye_yaw, 0.0], 0)
            } else if self.dynamic_props[parent].active {
                let pd = &self.dynamic_props[parent];
                (pd.origin, pd.angles, pd.move_parent as usize)
            } else {
                break;
            };
            let rot = entity_angle_matrix(p_ang);
            origin = [
                p_orig[0] + rot[0][0] * origin[0] + rot[0][1] * origin[1] + rot[0][2] * origin[2],
                p_orig[1] + rot[1][0] * origin[0] + rot[1][1] * origin[1] + rot[1][2] * origin[2],
                p_orig[2] + rot[2][0] * origin[0] + rot[2][1] * origin[1] + rot[2][2] * origin[2],
            ];
            angles = [
                angles[0] + p_ang[0],
                angles[1] + p_ang[1],
                angles[2] + p_ang[2],
            ];
            parent = next_parent;
        }
        Some((origin, angles))
    }

    /// Resolve the active primary first-person viewmodel (`vm_index == 0`) and its attached
    /// `CTFWearableVM` (or active weapon) model index for `pov_entity`.
    pub fn resolve_pov_viewmodel(
        &self,
        pov_entity: u16,
    ) -> Option<(usize, &ViewModelState, u16)> {
        const EF_NODRAW: u16 = 0x0020;
        let mut best: Option<(usize, &ViewModelState)> = None;
        for (eid, vm) in self.viewmodels.iter().enumerate() {
            if !vm.active || vm.vm_index != 0 || (vm.effects & EF_NODRAW) != 0 {
                continue;
            }
            if vm.owner_entity == pov_entity {
                best = Some((eid, vm));
                break;
            }
            if best.is_none() && vm.model_index != 0 {
                best = Some((eid, vm));
            }
        }
        let (vm_eid, vm) = best?;

        // 1. Prefer live `CTFWearableVM` parented directly to this `CTFViewModel` (exact c_model weapon!)
        let mut weapon_mi = 0u16;
        for wvm in &self.wearable_vms {
            if !wvm.active || wvm.model_index == 0 || (wvm.effects & EF_NODRAW) != 0 {
                continue;
            }
            if wvm.move_parent as usize == vm_eid
                || (wvm.owner_entity == pov_entity && wvm.move_parent == 0)
            {
                weapon_mi = wvm.model_index;
                break;
            }
        }
        // 2. Fallback: look up weapon entity from `vm.weapon_ehandle` or player's `active_weapon_ehandle`
        if weapon_mi == 0 && vm.weapon_ehandle != 0 && vm.weapon_ehandle != 0x1F_FFFF {
            let weid = (vm.weapon_ehandle & 0x7FF) as usize;
            if let Some(w) = self.weapons.get(weid) {
                weapon_mi = if w.world_model_index != 0 {
                    w.world_model_index
                } else {
                    w.model_index
                };
            }
        }
        if weapon_mi == 0 {
            weapon_mi = self.player_weapon_model_index(pov_entity as usize);
        }
        Some((vm_eid, vm, weapon_mi))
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
                self.weapons[eid] = WeaponState {
                    active: true,
                    world_model_index: 0,
                    model_index: 0,
                    clip1: -1,
                };
            }
            ClassKind::Weapon => {
                self.weapons[eid] = WeaponState {
                    active: true,
                    world_model_index: 0,
                    model_index: 0,
                    clip1: -1,
                };
            }
            ClassKind::Projectile => {
                self.projectiles[eid] = ProjectileState {
                    active: true,
                    class_id,
                    model_index: 0,
                    owner_entity: 0,
                    team: 0,
                    spawn_tick: tick,
                    spawn_origin: [0.0; 3],
                    origin: [0.0; 3],
                    angles: [0.0; 3],
                    initial_vel: [0.0; 3],
                    critical: false,
                };
            }
            ClassKind::DynamicProp => {
                self.dynamic_props[eid] = DynamicPropState {
                    active: true,
                    ..DynamicPropState::default()
                };
            }
            ClassKind::Wearable => {
                self.wearables[eid] = WearableState {
                    active: true,
                    ..WearableState::default()
                };
            }
            ClassKind::ViewModel => {
                self.viewmodels[eid] = ViewModelState {
                    active: true,
                    seq_start_tick: tick,
                    ..ViewModelState::default()
                };
            }
            ClassKind::WearableVm => {
                self.wearable_vms[eid] = WearableVmState {
                    active: true,
                    ..WearableVmState::default()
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
                    self.weapons[eid].active = false;
                }
            }
            ClassKind::Weapon => {
                if delete {
                    self.weapons[eid].active = false;
                }
            }
            ClassKind::Projectile => {
                self.projectiles[eid].active = false;
            }
            ClassKind::DynamicProp => {
                self.dynamic_props[eid].active = false;
            }
            ClassKind::Wearable => {
                self.wearables[eid].active = false;
            }
            ClassKind::ViewModel => {
                if delete {
                    self.viewmodels[eid].active = false;
                }
            }
            ClassKind::WearableVm => {
                self.wearable_vms[eid].active = false;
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
                    (TrackSlot::Body, DecodedValue::Int(b)) => {
                        p.body = (b.max(0) as u32 & 0xFFFF) as u16;
                    }
                    (TrackSlot::PlayerCond, DecodedValue::Int(c)) => {
                        p.player_cond = c as u32;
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
                    (TrackSlot::WorldModelIndex, DecodedValue::Int(mi)) => {
                        if mi > 0 {
                            self.weapons[eid].world_model_index = mi as u16;
                        }
                    }
                    (TrackSlot::ModelIndex, DecodedValue::Int(mi)) => {
                        if mi > 0 {
                            self.weapons[eid].model_index = mi as u16;
                        }
                    }
                    (TrackSlot::WeaponClip1, DecodedValue::Int(c)) => {
                        self.weapons[eid].clip1 = c.clamp(-1, 999) as i16;
                    }
                    _ => {}
                }
            }
            ClassKind::Weapon => {
                let w = &mut self.weapons[eid];
                match (slot, val) {
                    (TrackSlot::WorldModelIndex, DecodedValue::Int(mi)) => {
                        if mi > 0 {
                            w.world_model_index = mi as u16;
                        }
                    }
                    (TrackSlot::ModelIndex, DecodedValue::Int(mi)) => {
                        if mi > 0 {
                            w.model_index = mi as u16;
                        }
                    }
                    (TrackSlot::WeaponClip1, DecodedValue::Int(c)) => {
                        w.clip1 = c.clamp(-1, 999) as i16;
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
                    (TrackSlot::ModelIndex, DecodedValue::Int(mi)) => {
                        if mi > 0 {
                            pr.model_index = mi as u16;
                        }
                    }
                    (TrackSlot::Angles, DecodedValue::Vec3(a)) => pr.angles = a,
                    (TrackSlot::TeamNum, DecodedValue::Int(t)) => pr.team = t.clamp(0, 255) as u8,
                    _ => {}
                }
            }
            ClassKind::DynamicProp => {
                let dp = &mut self.dynamic_props[eid];
                match (slot, val) {
                    (TrackSlot::OriginVec3, DecodedValue::Vec3(v)) => dp.origin = v,
                    (TrackSlot::OriginXY, DecodedValue::Vec2([x, y])) => {
                        dp.origin[0] = x;
                        dp.origin[1] = y;
                    }
                    (TrackSlot::OriginZ, DecodedValue::Float(z)) => dp.origin[2] = z,
                    (TrackSlot::Angles, DecodedValue::Vec3(a)) => dp.angles = a,
                    (TrackSlot::ModelIndex, DecodedValue::Int(mi)) => {
                        if mi >= 0 {
                            dp.model_index = mi as u16;
                        }
                    }
                    (TrackSlot::Skin, DecodedValue::Int(s)) => {
                        dp.skin = s.clamp(-128, 127) as i8;
                    }
                    (TrackSlot::Body, DecodedValue::Int(b)) => {
                        dp.body = (b.max(0) as u32 & 0xFFFF) as u16;
                    }
                    (TrackSlot::ModelScale, DecodedValue::Float(sc)) => {
                        if sc.is_finite() && sc > 0.05 && sc < 20.0 {
                            dp.scale = sc;
                        }
                    }
                    (TrackSlot::Effects, DecodedValue::Int(ef)) => {
                        dp.effects = (ef as u32 & 0xFFFF) as u16;
                    }
                    (TrackSlot::MoveParent, DecodedValue::Int(h)) => {
                        let u = h as u32;
                        dp.move_parent = if u == 0 || u == 0x1F_FFFF || (u & 0x7FF) == 0x7FF {
                            0
                        } else {
                            (u & 0x7FF) as u16
                        };
                    }
                    (TrackSlot::TeamNum, DecodedValue::Int(t)) => dp.team = t.clamp(0, 255) as u8,
                    _ => {}
                }
            }
            ClassKind::Wearable => {
                let wr = &mut self.wearables[eid];
                match (slot, val) {
                    (TrackSlot::ModelIndex, DecodedValue::Int(mi)) => {
                        if mi >= 0 {
                            wr.model_index = mi as u16;
                        }
                    }
                    (TrackSlot::Skin, DecodedValue::Int(s)) => {
                        wr.skin = s.clamp(-128, 127) as i8;
                    }
                    (TrackSlot::Effects, DecodedValue::Int(ef)) => {
                        wr.effects = (ef as u32 & 0xFFFF) as u16;
                    }
                    (TrackSlot::OwnerEntity, DecodedValue::Int(h)) => {
                        let u = h as u32;
                        wr.owner_entity = if u == 0 || u == 0x1F_FFFF || (u & 0x7FF) == 0x7FF {
                            0
                        } else {
                            (u & 0x7FF) as u16
                        };
                    }
                    (TrackSlot::MoveParent, DecodedValue::Int(h)) => {
                        let u = h as u32;
                        wr.move_parent = if u == 0 || u == 0x1F_FFFF || (u & 0x7FF) == 0x7FF {
                            0
                        } else {
                            (u & 0x7FF) as u16
                        };
                    }
                    (TrackSlot::TeamNum, DecodedValue::Int(t)) => wr.team = t.clamp(0, 255) as u8,
                    (TrackSlot::DisguiseWearable, DecodedValue::Int(d)) => {
                        wr.disguise_wearable = d != 0;
                    }
                    _ => {}
                }
            }
            ClassKind::ViewModel => {
                let vm = &mut self.viewmodels[eid];
                match (slot, val) {
                    (TrackSlot::ModelIndex, DecodedValue::Int(mi)) => {
                        if mi >= 0 {
                            vm.model_index = mi as u16;
                        }
                    }
                    (TrackSlot::Skin, DecodedValue::Int(s)) => {
                        vm.skin = s.clamp(-128, 127) as i8;
                    }
                    (TrackSlot::Sequence, DecodedValue::Int(seq)) => {
                        let s = seq.clamp(0, 65535) as u16;
                        if s != vm.sequence {
                            vm.sequence = s;
                            vm.seq_start_tick = tick;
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
                        if mi >= 0 {
                            wvm.model_index = mi as u16;
                        }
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
            _ => {}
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
