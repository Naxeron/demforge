//! `dem_datatables` parser, Valve-exact SendTable flattener, and compiled
//! property decoders with zero-allocation selective field tagging.

use crate::bitreader::BitReader;
use crate::demo::DemoError;
use crate::fxhash::{FxHashMap, FxHashSet};

// SendProp flags from `source-sdk-2013/src/public/dt_common.h`
pub const SPROP_UNSIGNED: u32 = 1 << 0;
pub const SPROP_COORD: u32 = 1 << 1;
pub const SPROP_NOSCALE: u32 = 1 << 2;
pub const SPROP_ROUNDDOWN: u32 = 1 << 3;
pub const SPROP_ROUNDUP: u32 = 1 << 4;
pub const SPROP_NORMAL: u32 = 1 << 5; // Also SPROP_VARINT on DPT_Int
pub const SPROP_EXCLUDE: u32 = 1 << 6;
pub const SPROP_XYZE: u32 = 1 << 7;
pub const SPROP_INSIDEARRAY: u32 = 1 << 8;
pub const SPROP_PROXY_ALWAYS_YES: u32 = 1 << 9;
pub const SPROP_CHANGES_OFTEN: u32 = 1 << 10;
pub const SPROP_IS_A_VECTOR_ELEM: u32 = 1 << 11;
pub const SPROP_COLLAPSIBLE: u32 = 1 << 12;
pub const SPROP_COORD_MP: u32 = 1 << 13;
pub const SPROP_COORD_MP_LOWPRECISION: u32 = 1 << 14;
pub const SPROP_COORD_MP_INTEGRAL: u32 = 1 << 15;
pub const SPROP_VARINT: u32 = SPROP_NORMAL;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SendPropType {
    Int = 0,
    Float = 1,
    Vector = 2,
    VectorXy = 3,
    String = 4,
    Array = 5,
    DataTable = 6,
}

impl SendPropType {
    fn from_u32(v: u32) -> Result<Self, DemoError> {
        match v {
            0 => Ok(Self::Int),
            1 => Ok(Self::Float),
            2 => Ok(Self::Vector),
            3 => Ok(Self::VectorXy),
            4 => Ok(Self::String),
            5 => Ok(Self::Array),
            6 => Ok(Self::DataTable),
            _ => Err(DemoError::Protocol(format!("invalid SendPropType {v}"))),
        }
    }
}

#[derive(Debug, Clone)]
pub struct RawSendProp {
    pub ty: SendPropType,
    pub name: String,
    pub flags: u32,
    pub exclude_or_dt_name: String,
    pub num_elements: u32,
    pub low_value: f32,
    pub high_value: f32,
    pub num_bits: u8,
}

#[derive(Debug, Clone)]
pub struct RawSendTable {
    pub needs_decoder: bool,
    pub name: String,
    pub props: Vec<RawSendProp>,
}

#[derive(Debug, Clone)]
pub struct ServerClassInfo {
    pub class_id: u16,
    pub class_name: String,
    pub dt_name: String,
}

/// High-level semantic category of a server class for fast entity dispatch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClassKind {
    Other,
    Player,
    Medigun,
    Projectile,
    PlayerResource,
    ObjectiveResource,
    RoundTimer,
    TrainWatcher,
    GameRules,
    Team,
    Weapon,
    DynamicProp,
    Wearable,
    ViewModel,
    WearableVm,
    FlameManager,
    TempAnimEvent,
    TempFireBullets,
    TempExplosion,
    TempParticleEffect,
    TempBlood,
    Ragdoll,
}

/// Authentic Valve TF2 per-weapon muzzle flash particle style (`scripts/tf_weapon_*.ctx` +
/// `particles/muzzle_flash.pcf`). Weapons without a front muzzle flash in stock TF2
/// (Rocket Launchers, Flamethrower, Medigun, Huntsman, Crossbow, Rescue Ranger, Jarate,
/// melee, PDAs, etc.) map strictly to `None`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum MuzzleFlashStyle {
    #[default]
    None = 0,
    Scattergun = 1,
    Shotgun = 2,
    Pistol = 3,
    Smg = 4,
    SniperRifle = 5,
    Revolver = 6,
    Syringe = 7,
    GrenadeLauncher = 8,
    PipeLauncher = 9,
    FlareGun = 10,
    Minigun = 11,
}

impl MuzzleFlashStyle {
    #[inline]
    pub fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Scattergun,
            2 => Self::Shotgun,
            3 => Self::Pistol,
            4 => Self::Smg,
            5 => Self::SniperRifle,
            6 => Self::Revolver,
            7 => Self::Syringe,
            8 => Self::GrenadeLauncher,
            9 => Self::PipeLauncher,
            10 => Self::FlareGun,
            11 => Self::Minigun,
            _ => Self::None,
        }
    }

    /// Classify a TF2 weapon ServerClass name (`CTFScatterGun`, `CTFPistol_Scout`, etc.)
    /// into its exact Valve `MuzzleFlashParticleEffect` style.
    pub fn from_class_name(name: &str) -> Self {
        match name {
            "CTFScatterGun" | "CTFSodaPopper" | "CTFPEPBrawlerBlaster" => Self::Scattergun,
            "CTFShotgun"
            | "CTFShotgun_Soldier"
            | "CTFShotgun_HWG"
            | "CTFShotgun_Pyro"
            | "CTFSentryRevenge"
            | "CTFShotgun_Revenge" => Self::Shotgun,
            "CTFPistol"
            | "CTFPistol_Scout"
            | "CTFPistol_ScoutPrimary"
            | "CTFPistol_ScoutSecondary"
            | "CTFHandgunScoutPrimary"
            | "CTFHandgunScoutSecondary" => Self::Pistol,
            "CTFSMG" | "CTFChargedSMG" => Self::Smg,
            "CTFSniperRifle" | "CTFSniperRifleClassic" | "CTFSniperRifleDecap" => Self::SniperRifle,
            "CTFRevolver" => Self::Revolver,
            "CTFSyringeGun" => Self::Syringe,
            "CTFGrenadeLauncher" | "CTFCannon" => Self::GrenadeLauncher,
            "CTFPipebombLauncher" => Self::PipeLauncher,
            "CTFFlareGun" => Self::FlareGun,
            "CTFMinigun" => Self::Minigun,
            _ => Self::None,
        }
    }

    /// Classify a TF2 `ETFWeaponType` numeric ID (`CTEFireBullets::m_iWeaponID`,
    /// `tf_shareddefs.h:405-524`) into its exact muzzle flash style.
    #[inline]
    pub fn from_tf_weapon_id(weapon_id: u16) -> Self {
        match weapon_id {
            12..=15 | 69 => Self::Shotgun,
            16 | 76 | 85 => Self::Scattergun,
            17 | 77 | 99 => Self::SniperRifle,
            18 => Self::Minigun,
            19 | 103 => Self::Smg,
            20 => Self::Syringe,
            23 | 91 => Self::GrenadeLauncher,
            24 => Self::PipeLauncher,
            41 | 42 | 71 | 75 => Self::Pistol,
            43 => Self::Revolver,
            58 => Self::FlareGun,
            _ => Self::None,
        }
    }

    /// Valve `.pcf` particle system name in `particles/muzzle_flash.pcf`.
    #[inline]
    pub fn pcf_system_name(self) -> Option<&'static str> {
        match self {
            Self::None => None,
            Self::Scattergun => Some("muzzle_scattergun"),
            Self::Shotgun | Self::FlareGun => Some("muzzle_shotgun"),
            Self::Pistol => Some("muzzle_pistol"),
            Self::Smg => Some("muzzle_smg"),
            Self::SniperRifle => Some("muzzle_sniperrifle"),
            Self::Revolver => Some("muzzle_revolver"),
            Self::Syringe => Some("muzzle_syringe"),
            Self::GrenadeLauncher => Some("muzzle_grenadelauncher"),
            Self::PipeLauncher => Some("muzzle_pipelauncher"),
            Self::Minigun => Some("muzzle_minigun_constant"),
        }
    }

    /// Approximate total active lifetime (seconds) for burst particle retention (flash + sparks + wispy smoke).
    #[inline]
    pub fn max_burst_age_secs(self) -> f32 {
        match self {
            Self::None | Self::Minigun => 0.0,
            Self::Syringe => 0.16,
            Self::Pistol | Self::Revolver | Self::Smg | Self::SniperRifle => 1.35,
            Self::Scattergun | Self::Shotgun | Self::FlareGun => 1.35,
            Self::GrenadeLauncher | Self::PipeLauncher => 1.35,
        }
    }

    /// Brief dynamic light peak intensity & decay window (seconds) for crisp shot illumination.
    #[inline]
    pub fn dlight_params(self) -> Option<(f32, f32, f32)> {
        // (duration_secs, radius_hu, intensity_scale)
        match self {
            Self::None => None,
            Self::Syringe => Some((0.045, 110.0, 0.35)),
            Self::Pistol | Self::Smg | Self::Revolver => Some((0.055, 150.0, 0.72)),
            Self::SniperRifle => Some((0.065, 175.0, 0.90)),
            Self::Scattergun | Self::Shotgun | Self::FlareGun => Some((0.070, 185.0, 0.95)),
            Self::GrenadeLauncher | Self::PipeLauncher => Some((0.065, 150.0, 0.65)),
            Self::Minigun => Some((0.080, 195.0, 0.85)),
        }
    }
}

/// Exact Valve TF2 bullet tracer style from `scripts/tf_weapon_*.ctx` `TracerEffect`,
/// `CTFWeaponBase::GetTracerType()` (`tf_weaponbase.cpp:2856`), and `particles/bullet_tracers.pcf`.
/// Note: Stock Sniper Rifles, Rocket/Grenade/Sticky Launchers, Flamethrower, Medigun, Crossbow,
/// Huntsman, Rescue Ranger, Syringe Gun, Flare Guns, and Melee return `None` (no bullet tracers in TF2;
/// Machina/Shooting Star/Classic sniper rails are dispatched separately via `CTETFParticleEffect`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum BulletTracerStyle {
    #[default]
    None = 0,
    Minigun = 1,     // `bullet_tracer01_red/blue[_crit]`, 4 pellets, spread 0.08, freq 4
    Scattergun = 2,  // `bullet_scattergun_tracer01_red/blue[_crit]`, 10 pellets, spread 0.0675, freq 2
    Shotgun = 3,     // `bullet_shotgun_tracer01_red/blue[_crit]`, 10 pellets, spread 0.0675, freq 2
    Pistol = 4,      // `bullet_pistol_tracer01_red/blue[_crit]`, 1 bullet, spread 0.04, freq 2
    Shortstop = 5,   // `bullet_pistol_tracer01_red/blue[_crit]`, 4 pellets, spread 0.04, freq 2
    SmgRevolver = 6, // `bullet_pistol_tracer01_red/blue[_crit]`, 1 bullet, spread 0.025, freq 2
}

impl BulletTracerStyle {
    #[inline]
    pub fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Minigun,
            2 => Self::Scattergun,
            3 => Self::Shotgun,
            4 => Self::Pistol,
            5 => Self::Shortstop,
            6 => Self::SmgRevolver,
            _ => Self::None,
        }
    }

    /// Classify a TF2 weapon ServerClass name (`CTFScatterGun`, `CTFPistol_Scout`, etc.)
    /// into its exact Valve `TracerEffect` bullet tracer style.
    pub fn from_class_name(name: &str) -> Self {
        match name {
            "CTFMinigun" => Self::Minigun,
            "CTFScatterGun" | "CTFSodaPopper" | "CTFPEPBrawlerBlaster" => Self::Scattergun,
            "CTFShotgun"
            | "CTFShotgun_Soldier"
            | "CTFShotgun_HWG"
            | "CTFShotgun_Pyro"
            | "CTFSentryRevenge"
            | "CTFShotgun_Revenge" => Self::Shotgun,
            "CTFHandgunScoutPrimary" | "CTFPistol_ScoutPrimary" => Self::Shortstop,
            "CTFPistol"
            | "CTFPistol_Scout"
            | "CTFPistol_ScoutSecondary"
            | "CTFHandgunScoutSecondary" => Self::Pistol,
            "CTFSMG" | "CTFChargedSMG" | "CTFRevolver" => Self::SmgRevolver,
            _ => Self::None,
        }
    }

    /// Classify a TF2 `ETFWeaponType` numeric ID (`CTEFireBullets::m_iWeaponID`,
    /// `tf_shareddefs.h:405-524`) into its exact bullet tracer style.
    #[inline]
    pub fn from_tf_weapon_id(weapon_id: u16) -> Self {
        match weapon_id {
            12..=15 | 69 => Self::Shotgun,
            16 | 76 | 85 => Self::Scattergun,
            18 | 54 => Self::Minigun, // Minigun + Sentry bullet
            19 | 43 | 103 => Self::SmgRevolver,
            41 | 42 | 75 => Self::Pistol,
            71 => Self::Shortstop,
            _ => Self::None,
        }
    }

    /// Exact Valve `(bullets_per_shot, default_spread, tracer_freq)` from `tf_weapon_*.ctx`
    /// and `tf_fx_shared.cpp:283-286` (`m_iTracerFreq = 4` for Minigun, `2` for all other hitscan).
    #[inline]
    pub fn firing_params(self) -> (u8, f32, u8) {
        match self {
            Self::None => (0, 0.0, 0),
            Self::Minigun => (4, 0.08, 4),
            Self::Scattergun | Self::Shotgun => (10, 0.0675, 2),
            Self::Shortstop => (4, 0.04, 2),
            Self::Pistol => (1, 0.04, 2),
            Self::SmgRevolver => (1, 0.025, 2),
        }
    }

    /// Exact Valve `.pcf` particle system name in `particles/bullet_tracers.pcf`.
    #[inline]
    pub fn pcf_system_name(self, team: u8, is_crit: bool) -> Option<&'static str> {
        let blu = team == 3;
        match (self, blu, is_crit) {
            (Self::None, _, _) => None,
            (Self::Minigun, false, false) => Some("bullet_tracer01_red"),
            (Self::Minigun, true, false) => Some("bullet_tracer01_blue"),
            (Self::Minigun, false, true) => Some("bullet_tracer01_red_crit"),
            (Self::Minigun, true, true) => Some("bullet_tracer01_blue_crit"),
            (Self::Scattergun, false, false) => Some("bullet_scattergun_tracer01_red"),
            (Self::Scattergun, true, false) => Some("bullet_scattergun_tracer01_blue"),
            (Self::Scattergun, false, true) => Some("bullet_scattergun_tracer01_red_crit"),
            (Self::Scattergun, true, true) => Some("bullet_scattergun_tracer01_blue_crit"),
            (Self::Shotgun, false, false) => Some("bullet_shotgun_tracer01_red"),
            (Self::Shotgun, true, false) => Some("bullet_shotgun_tracer01_blue"),
            (Self::Shotgun, false, true) => Some("bullet_shotgun_tracer01_red_crit"),
            (Self::Shotgun, true, true) => Some("bullet_shotgun_tracer01_blue_crit"),
            (Self::Pistol | Self::Shortstop | Self::SmgRevolver, false, false) => {
                Some("bullet_pistol_tracer01_red")
            }
            (Self::Pistol | Self::Shortstop | Self::SmgRevolver, true, false) => {
                Some("bullet_pistol_tracer01_blue")
            }
            (Self::Pistol | Self::Shortstop | Self::SmgRevolver, false, true) => {
                Some("bullet_pistol_tracer01_red_crit")
            }
            (Self::Pistol | Self::Shortstop | Self::SmgRevolver, true, true) => {
                Some("bullet_pistol_tracer01_blue_crit")
            }
        }
    }
}

/// Selective field tag assigned at SendTable compile time.
/// Props tagged `None` take the skip-only fast path during entity decoding!
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrackSlot {
    None,
    // Player fields
    OriginXY,        // DT_TFLocalPlayerExclusive / DT_TFNonLocalPlayerExclusive m_vecOrigin (VectorXY)
    OriginZ,         // m_vecOrigin[2] (Float)
    OriginVec3,      // Generic m_vecOrigin (Vector) for projectiles / dynamic props
    VelX,            // m_vecVelocity[0]
    VelY,            // m_vecVelocity[1]
    VelZ,            // m_vecVelocity[2]
    Flags,           // m_fFlags (FL_ONGROUND = bit 0, FL_DUCKING = bit 1)
    Health,          // m_iHealth
    LifeState,       // m_lifeState (0 = alive)
    TeamNum,         // m_iTeamNum
    PlayerClass,     // m_iClass
    EyePitch,        // m_angEyeAngles[0]
    EyeYaw,          // m_angEyeAngles[1]
    ViewOffsetZ,     // m_vecViewOffset[2]
    PunchAngle,      // DT_Local::m_vecPunchAngle (recoil/damage camera & viewmodel kick)
    ActiveWeapon,    // m_hActiveWeapon
    Body,            // m_nBody (player/prop bodygroup bitmask, scene-tracked only)
    PlayerCond,      // m_nPlayerCond (TF_COND_* bitmask 0..31, scene-tracked only)
    PlayerCondEx,    // m_nPlayerCondEx (TF_COND_* bitmask 32..63, scene-tracked only)
    PlayerCondEx2,   // m_nPlayerCondEx2 (TF_COND_* bitmask 64..95, scene-tracked only)
    PlayerCondEx3,   // m_nPlayerCondEx3 (TF_COND_* bitmask 96..127, bit 18 = TF_COND_TEAM_GLOWS)
    GlowEnabled,     // CTFPlayer::m_bGlowEnabled
    ConditionBits,   // m_ConditionList._condition_bits (TF_COND_* 0..31, OR'd per CTFPlayerShared::InCond)
    DisguiseTeam,    // DT_TFPlayerShared::m_nDisguiseTeam
    DisguiseClass,   // DT_TFPlayerShared::m_nDisguiseClass
    DisguiseTargetIndex, // DT_TFPlayerShared::m_iDisguiseTargetIndex
    DisguiseHealth,  // DT_TFPlayerShared::m_iDisguiseHealth
    SimTime,         // m_flSimulationTime (8-bit tick offset from server tickbase, scene-tracked only)
    Jumping,         // DT_TFPlayerShared::m_bJumping (true during jump arc, scene-tracked only)
    AirDash,         // DT_TFPlayerShared::m_iAirDash (Scout double-jump counter, scene-tracked only)
    CarryingObject,  // DT_TFPlayerShared::m_bCarryingObject (Engineer hauling building, scene-tracked only)
    ObserverMode,    // DT_BasePlayer::m_iObserverMode (0..6 OBS_MODE_*, scene-tracked only)
    ObserverTarget,  // DT_BasePlayer::m_hObserverTarget (EHandle, scene-tracked only)
    Fov,             // DT_BasePlayer::m_iFOV
    FovStart,        // DT_BasePlayer::m_iFOVStart
    FovTime,         // DT_BasePlayer::m_flFOVTime
    FovRate,         // DT_Local::m_flFOVRate
    KillStreak,      // DT_TFPlayerShared::m_nStreaks[0] (kTFStreak_Kills)
    PlayerAmmo(u8),  // DT_LocalPlayerExclusive::m_iAmmo[0..6] (primary/secondary/metal/grenades)
    CloakMeter,              // DT_TFPlayerShared::m_flCloakMeter (Spy cloak 0..100)
    InvisChangeCompleteTime, // DT_TFPlayerShared::m_flInvisChangeCompleteTime (Spy cloak/uncloak fade time)
    ChargeMeter,     // DT_TFPlayerShared::m_flChargeMeter (Demoman shield 0..100)
    EnergyDrinkMeter,// DT_TFPlayerShared::m_flEnergyDrinkMeter / m_flHypeMeter (0..100)
    RageMeter,       // DT_TFPlayerShared::m_flRageMeter (Banner / Phlog / Focus 0..100)
    // Medigun & weapon fields
    ChargeLevel,      // m_flChargeLevel
    ChargeRelease,    // CWeaponMedigun::m_bChargeRelease (active Uber/Kritz/QF/Vacc pop)
    MedigunHealing,   // CWeaponMedigun::m_bHealing (true while actively healing a target)
    MedigunHolstered, // CWeaponMedigun::m_bHolstered (false when Medigun is active)
    ItemDefIndex,     // CEconEntity::m_iItemDefinitionIndex (35=Kritz, 411=Quick-Fix, 998=Vaccinator)
    OwnerEntity,      // m_hOwnerEntity / m_hOwner / m_hThrower
    HealingTarget,    // m_hHealingTarget
    WorldModelIndex, // m_iWorldModelIndex (weapons)
    WeaponClip1,     // m_iClip1 (live magazine clip for POV HUD, scene-tracked only)
    PrimaryAmmoType, // DT_LocalWeaponData::m_iPrimaryAmmoType (1=primary, 2=secondary, 3=metal, -1=none)
    PipebombCount,   // CTFPipebombLauncher::m_iPipebombCount (active stickies out)
    ChargeBeginTime, // CTFPipebombLauncher / CTFCompoundBow::m_flChargeBeginTime
    SniperChargedDmg,// CTFSniperRifle::m_flChargedDamage (0..150)
    WeaponState,     // m_iWeaponState (Flamethrower firing=2 / airblast=3, scene-tracked only)
    WeaponCritFire,  // CTFFlameThrower::m_bCritFire (live crit flame state, scene-tracked only)
    FlameIsFiring,   // CTFFlameManager::m_bIsFiring (Jungle Inferno+ flamethrower firing state)
    FlameAttacker,   // CTFFlameManager::m_hAttacker (EHandle)
    FlameWeapon,     // CTFFlameManager::m_hWeapon (EHandle -> owning CTFFlameThrower)
    // Projectile & dynamic prop fields
    InitialVel,      // m_vInitialVelocity / m_vecInitialVelocity
    Critical,        // m_bCritical
    Deflected,       // m_iDeflected (Pyro airblast deflection counter)
    RenderMode,      // m_nRenderMode (kRenderNone = 10 for BallOfFire / EnergyRing)
    ModelIndex,      // m_nModelIndex
    ModelIndexOverride0, // DT_BaseEntity::m_nModelIndexOverrides["000"] (`VISION_MODE_NONE`)
    Angles,          // m_angRotation (Vector / QAngle)
    Skin,            // m_nSkin
    ModelScale,      // m_flModelScale
    Effects,          // m_fEffects (EF_NODRAW = 0x20, EF_BONEMERGE = 0x01)
    MoveParent,       // moveparent (EHandle)
    Carried,          // DT_BaseObject::m_bCarried (Engineer hauling building)
    MaxHealth,        // DT_BaseObject::m_iMaxHealth
    ObjConstructed,   // DT_BaseObject::m_flPercentageConstructed
    ObjUpgradeLevel,  // DT_BaseObject::m_iUpgradeLevel
    ObjAmmoShells,    // DT_ObjectSentrygun::m_iAmmoShells
    ObjAmmoRockets,   // DT_ObjectSentrygun::m_iAmmoRockets
    ObjKills,         // DT_ObjectSentrygun::m_iKills
    ObjHasSapper,     // DT_BaseObject::m_bHasSapper
    ObjIsBuilding,    // DT_BaseObject::m_bBuilding
    ObjMode,          // DT_BaseObject::m_iObjectMode (0=entrance, 1=exit)
    ObjBuilder,       // DT_BaseObject::m_hBuilder (EHandle)
    ObjTeleCharge,    // DT_ObjectTeleporter::m_flRechargeTime
    ObjTeleTimesUsed, // DT_ObjectTeleporter::m_iTimesUsed
    ObjDispMetal,     // DT_ObjectDispenser::m_iAmmoMetal
    FlagStatus,       // DT_CaptureFlag::m_nFlagStatus (0=home, 1=stolen, 2=dropped)
    TeamScore,        // DT_Team::m_iScore
    // CTFObjectiveResource (`FL_EDICT_ALWAYS` global control point owners)
    ObjNumControlPoints, // m_iNumControlPoints
    ObjCpOwner(u8),      // m_iOwner["000".."007"]
    ObjCpCappingTeam(u8),// m_iCappingTeam["000".."007"]
    ObjCpLocked(u8),     // m_bCPLocked["000".."007"]
    ObjCpVisible(u8),    // m_bCPIsVisible["000".."007"]
    ObjCpInMiniRound(u8),// m_bInMiniRound["000".."007"]
    ObjCpPathDistance(u8), // m_flPathDistance["000".."007"]
    ObjCpLazyCapPerc(u8),  // m_flLazyCapPerc["000".."007"]
    ObjCpBlocked(u8),      // m_bBlocked["000".."007"]
    ObjCpTeamMembers(u8),  // m_iNumTeamMembers[cp + team*8] (team 2=16..23, team 3=24..31)
    ObjCpTeamIcon(u8),     // m_iTeamIcons[cp + team*8] (neutral=0..7, RED=16..23, BLU=24..31)
    ObjCpTeamOverlay(u8),  // m_iTeamOverlays[cp + team*8] (neutral=0..7, RED=16..23, BLU=24..31)
    ObjCpUnlockTime(u8),   // m_flUnlockTimes["000".."007"]
    ObjCpTimerTime(u8),    // m_flCPTimerTimes["000".."007"]
    ObjCapLayoutInHud,     // m_pszCapLayoutInHUD (e.g. "3,0 1 2")
    ObjCustomPosX,         // m_flCustomPositionX
    ObjCustomPosY,         // m_flCustomPositionY
    ObjTeamCanCap(u8),   // m_bTeamCanCap[cp + team*8] (team 2=16..23, team 3=24..31)
    ObjPrevPoint(u8),    // m_iPreviousPoints[k + cp*3 + team*24] (team 2=48..71, team 3=72..95)
    // CTFPlayerResource (`FL_EDICT_ALWAYS` roster for top MatchStatus bar & max HP)
    PrConnected(u8),     // m_bConnected["000".."033"]
    PrTeam(u8),          // m_iTeam["000".."033"]
    PrAlive(u8),         // m_bAlive["000".."033"]
    PrClass(u8),         // m_iPlayerClass["000".."033"]
    PrHealth(u8),        // m_iHealth["000".."033"]
    PrMaxHealth(u8),     // m_iMaxHealth["000".."033"]
    PrRespawnTime(u8),   // m_flNextRespawnTime["000".."033"]
    PrScore(u8),         // m_iTotalScore["000".."033"]
    PrStreaks(u8),       // m_iStreaks[player*4 + 0] (kTFStreak_Kills)
    // CTeamRoundTimer
    TimerEndTime,        // m_flTimerEndTime
    TimerRemaining,      // m_flTimeRemaining
    TimerMaxLength,      // m_nTimerMaxLength
    TimerPaused,         // m_bTimerPaused
    TimerIsDisabled,     // m_bIsDisabled
    TimerInSetup,        // m_bInSetup
    TimerShowInHud,      // m_bShowInHUD
    TimerState,          // m_nState
    // CTeamTrainWatcher (Payload cart HUD)
    TrainProgress,       // m_flTotalProgress
    TrainSpeedLevel,     // m_iTrainSpeedLevel
    TrainNumCappers,     // m_nNumCappers
    TrainRecedeTime,     // m_flRecedeTime
    TrainGlowEnt,        // m_hGlowEnt (EHandle of glowing payload cart prop)
    // CTFGameRulesProxy (KOTH timers & round state)
    GrPlayingKoth,       // m_bPlayingKoth
    GrRedKothTimer,      // m_hRedKothTimer
    GrBlueKothTimer,     // m_hBlueKothTimer
    GrInSetup,           // m_bInSetup
    GrInOvertime,        // m_bInOvertime
    GrRoundState,        // m_iRoundState
    GrMatchGroupType,    // m_nMatchGroupType
    GrMapResetTime,      // m_flMapResetTime (used with mp_timelimit for ServerTimeLimitLabel)
    // Viewmodel & wearable fields
    Sequence,         // m_nSequence
    PlaybackRate,     // m_flPlaybackRate
    NewSeqParity,     // m_nNewSequenceParity
    AnimParity,       // m_nAnimationParity
    ClientSideAnim,   // DT_BaseAnimating::m_bClientSideAnimation
    ServerCycle,      // DT_ServerAnimationData::m_flCycle
    PoseParam(u8),    // DT_BaseAnimating::m_flPoseParameter["000".."003"]
    OverlayLen,       // _LPT_m_AnimOverlay_15::lengthprop15
    OverlaySeq(u8),   // DT_Animationlayer["000".."003"]::m_nSequence
    OverlayCycle(u8), // DT_Animationlayer["000".."003"]::m_flCycle
    OverlayWeight(u8),// DT_Animationlayer["000".."003"]::m_flWeight
    OverlayOrder(u8), // DT_Animationlayer["000".."003"]::m_nOrder
    MuzzleFlashParity,// m_nMuzzleFlashParity (DT_BaseAnimating / DT_BaseViewModel)
    ViewModelIndex,       // m_nViewModelIndex
    ViewModelWeapon,      // m_hWeapon
    DisguiseWearable,     // m_bDisguiseWearable
    WeaponAssociatedWith, // CTFWearable::m_hWeaponAssociatedWith (EHandle)
    AttrLen(u8),          // _LPT_m_Attributes_20::lengthprop20 (list 0=m_AttributeList, 1=m_NetworkedDynamicAttributesForDemos)
    AttrDefIndex(u8),     // DT_ScriptCreatedAttribute::m_iAttributeDefinitionIndex (packed: (list << 5) | slot)
    AttrRawVal(u8),       // DT_ScriptCreatedAttribute::m_iRawValue32 (packed: (list << 5) | slot)
    ItemIdLow,            // DT_ScriptCreatedItem::m_iItemIDLow (War Paint seed low 32 bits)
    ItemIdHigh,           // DT_ScriptCreatedItem::m_iItemIDHigh (War Paint seed high 32 bits)
    // TempEntity fields (`CTEPlayerAnimEvent` / `CTEFireBullets` / `CTETFExplosion` / `CTETFParticleEffect`)
    TePlayer,         // m_hPlayer (EHandle) or m_iPlayer (0-based slot)
    TeEvent,          // m_iEvent (`PlayerAnimEvent_t`)
    TeData,           // m_nData
    TeWeaponId,       // m_iWeaponID (`ETFWeaponType`)
    TeMode,           // m_iMode (0 = primary, 1 = secondary)
    TeOriginX,        // m_vecOrigin[0]
    TeOriginY,        // m_vecOrigin[1]
    TeOriginZ,        // m_vecOrigin[2]
    TeNormal,         // m_vecNormal (Vector)
    TeEntIndex,       // entindex
    TeCustomParticle, // m_iCustomParticleIndex
    TeDefId,          // CTETFExplosion::m_nDefID (weapon item_def_index)
    TeSound,          // CTETFExplosion::m_nSound (WeaponSound_t)
    TeParticleIndex,  // m_iParticleSystemIndex
    TeAngles,         // m_vecAngles (QAngle/Vector)
    TeAttachType,     // m_iAttachType
    TeStartX,         // m_vecStart[0]
    TeStartY,         // m_vecStart[1]
    TeStartZ,         // m_vecStart[2]
    TeOriginVec,      // CTEFireBullets::m_vecOrigin (Vector)
    TeAnglePitch,     // CTEFireBullets::m_vecAngles[0]
    TeAngleYaw,       // CTEFireBullets::m_vecAngles[1]
    TeSeed,           // CTEFireBullets::m_iSeed
    TeSpread,         // CTEFireBullets::m_flSpread
    TeCritical,       // CTEFireBullets::m_bCritical
    TeCp1Flag,        // CTETFParticleEffect::m_bControlPoint1
    TeCp1X,           // CTETFParticleEffect::m_ControlPoint1.m_vecOffset[0]
    TeCp1Y,           // CTETFParticleEffect::m_ControlPoint1.m_vecOffset[1]
    TeCp1Z,           // CTETFParticleEffect::m_ControlPoint1.m_vecOffset[2]
    // Ragdoll fields (`CTFRagdoll` / `DT_TFRagdoll`)
    RagdollOrigin,       // m_vecRagdollOrigin (Vector)
    RagdollForce,        // m_vecForce (Vector)
    RagdollVel,          // m_vecRagdollVelocity (Vector)
    RagdollPlayer,       // m_iPlayerIndex (legacy)
    RagdollPlayerHandle, // m_hPlayer (EHandle -> low 11 bits)
    RagdollForceBone,    // m_nForceBone
    RagdollOnGround,     // m_bOnGround
    RagdollDamageCustom, // m_iDamageCustom
    RagdollHeadScale,    // m_flHeadScale
    RagdollHandScale,    // m_flHandScale
    RagdollGib,          // m_bGib
    RagdollBurning,      // m_bBurning
    RagdollGold,         // m_bGoldRagdoll
    RagdollIce,          // m_bIceRagdoll
    RagdollCloaked,      // m_bCloaked
    RagdollBecomeAsh,    // m_bBecomeAsh
}

/// Pre-decoded float encoding strategy (3 separate `CoordMp*` variants avoid runtime bool branches).
#[derive(Debug, Clone, Copy)]
pub enum FloatDecoder {
    Coord,
    CoordMp,
    CoordMpLow,
    CoordMpInt,
    NoScale,
    Normal,
    Scaled { bits: u8, low: f32, scale: f32 },
}

impl FloatDecoder {
    fn from_prop(p: &RawSendProp) -> Self {
        let f = p.flags;
        if (f & SPROP_COORD) != 0 {
            FloatDecoder::Coord
        } else if (f & SPROP_COORD_MP) != 0 {
            FloatDecoder::CoordMp
        } else if (f & SPROP_COORD_MP_LOWPRECISION) != 0 {
            FloatDecoder::CoordMpLow
        } else if (f & SPROP_COORD_MP_INTEGRAL) != 0 {
            FloatDecoder::CoordMpInt
        } else if (f & SPROP_NOSCALE) != 0 {
            FloatDecoder::NoScale
        } else if (f & SPROP_NORMAL) != 0 {
            FloatDecoder::Normal
        } else {
            let bits = p.num_bits;
            let denom = if bits >= 32 {
                u32::MAX as f64
            } else {
                ((1u64 << bits) - 1) as f64
            };
            let scale = if denom > 0.0 {
                ((p.high_value as f64 - p.low_value as f64) / denom) as f32
            } else {
                0.0
            };
            FloatDecoder::Scaled {
                bits,
                low: p.low_value,
                scale,
            }
        }
    }

    #[inline(always)]
    pub fn decode(self, r: &mut BitReader<'_>) -> Result<f32, DemoError> {
        Ok(match self {
            FloatDecoder::Coord => r.read_bit_coord()?,
            FloatDecoder::CoordMp => r.read_bit_coord_mp(false, false)?,
            FloatDecoder::CoordMpLow => r.read_bit_coord_mp(false, true)?,
            FloatDecoder::CoordMpInt => r.read_bit_coord_mp(true, false)?,
            FloatDecoder::NoScale => r.read_f32()?,
            FloatDecoder::Normal => r.read_bit_normal()?,
            FloatDecoder::Scaled { bits, low, scale } => {
                let raw = r.read_u32(bits as usize)?;
                low + (raw as f32) * scale
            }
        })
    }

    #[inline(always)]
    pub fn skip(self, r: &mut BitReader<'_>) -> Result<(), DemoError> {
        match self {
            FloatDecoder::NoScale => r.skip_bits(32)?,
            FloatDecoder::Normal => r.skip_bits(12)?,
            FloatDecoder::Scaled { bits, .. } => r.skip_bits(bits as usize)?,
            FloatDecoder::Coord => r.skip_bit_coord()?,
            FloatDecoder::CoordMp => r.skip_bit_coord_mp(false, false)?,
            FloatDecoder::CoordMpLow => r.skip_bit_coord_mp(false, true)?,
            FloatDecoder::CoordMpInt => r.skip_bit_coord_mp(true, false)?,
        }
        Ok(())
    }
}

/// Precompiled per-property decoder stored contiguously per ServerClass.
#[derive(Debug, Clone)]
pub enum PropDecoder {
    Int {
        bits: u8,
        unsigned: bool,
        varint: bool,
    },
    Float(FloatDecoder),
    Vector {
        elem: FloatDecoder,
        is_normal: bool,
    },
    VectorXy {
        elem: FloatDecoder,
    },
    String,
    Array {
        len_bits: u8,
        elem: Box<PropDecoder>,
    },
}

#[derive(Debug, Clone)]
pub enum DecodedValue {
    Int(i32),
    Float(f32),
    Vec2([f32; 2]),
    Vec3([f32; 3]),
    /// Compact fixed-capacity inline string (`[0..len]`), zero heap allocation!
    Str([u8; 32], u8),
    Skipped,
}

impl PropDecoder {
    fn from_raw(p: &RawSendProp, array_elem: Option<&RawSendProp>) -> Result<Self, DemoError> {
        Ok(match p.ty {
            SendPropType::Int => PropDecoder::Int {
                bits: p.num_bits,
                unsigned: (p.flags & SPROP_UNSIGNED) != 0,
                varint: (p.flags & SPROP_VARINT) != 0,
            },
            SendPropType::Float => PropDecoder::Float(FloatDecoder::from_prop(p)),
            SendPropType::Vector => PropDecoder::Vector {
                elem: FloatDecoder::from_prop(p),
                is_normal: (p.flags & SPROP_NORMAL) != 0,
            },
            SendPropType::VectorXy => PropDecoder::VectorXy {
                elem: FloatDecoder::from_prop(p),
            },
            SendPropType::String => PropDecoder::String,
            SendPropType::Array => {
                let elem_raw = array_elem.ok_or_else(|| {
                    DemoError::Protocol(format!("array prop '{}' missing element prop", p.name))
                })?;
                let len_bits = if p.num_elements == 0 {
                    1
                } else {
                    (32 - p.num_elements.leading_zeros()) as u8
                };
                PropDecoder::Array {
                    len_bits,
                    elem: Box::new(PropDecoder::from_raw(elem_raw, None)?),
                }
            }
            SendPropType::DataTable => {
                return Err(DemoError::Protocol(format!(
                    "unexpected unflattened DataTable prop '{}'",
                    p.name
                )));
            }
        })
    }

    /// Skip the encoded value in the bitstream with zero allocations and minimal math.
    #[inline(always)]
    pub fn skip(&self, r: &mut BitReader<'_>) -> Result<(), DemoError> {
        match self {
            PropDecoder::Int { bits, varint, .. } => {
                if *varint {
                    let _ = r.read_varint32()?;
                } else {
                    r.skip_bits(*bits as usize)?;
                }
            }
            PropDecoder::Float(fd) => fd.skip(r)?,
            PropDecoder::Vector { elem, is_normal } => {
                elem.skip(r)?;
                elem.skip(r)?;
                if *is_normal {
                    r.skip_bits(1)?;
                } else {
                    elem.skip(r)?;
                }
            }
            PropDecoder::VectorXy { elem } => {
                elem.skip(r)?;
                elem.skip(r)?;
            }
            PropDecoder::String => {
                let len = r.read_u32(9)? as usize;
                r.skip_bits(len * 8)?;
            }
            PropDecoder::Array { len_bits, elem } => {
                let count = r.read_u32(*len_bits as usize)? as usize;
                for _ in 0..count {
                    elem.skip(r)?;
                }
            }
        }
        Ok(())
    }

    /// Decode a tracked property into a lightweight stack value.
    #[inline]
    pub fn decode(&self, r: &mut BitReader<'_>) -> Result<DecodedValue, DemoError> {
        Ok(match self {
            PropDecoder::Int {
                bits,
                unsigned,
                varint,
            } => {
                let v = if *varint {
                    if *unsigned {
                        r.read_varint32()? as i32
                    } else {
                        r.read_svarint32()?
                    }
                } else if *unsigned {
                    r.read_u32(*bits as usize)? as i32
                } else {
                    r.read_i32(*bits as usize)?
                };
                DecodedValue::Int(v)
            }
            PropDecoder::Float(fd) => DecodedValue::Float(fd.decode(r)?),
            PropDecoder::Vector { elem, is_normal } => {
                let x = elem.decode(r)?;
                let y = elem.decode(r)?;
                let z = if *is_normal {
                    let sign = r.read_bit()?;
                    let sq = x * x + y * y;
                    let z = if sq < 1.0 { (1.0 - sq).sqrt() } else { 0.0 };
                    if sign { -z } else { z }
                } else {
                    elem.decode(r)?
                };
                DecodedValue::Vec3([x, y, z])
            }
            PropDecoder::VectorXy { elem } => {
                let x = elem.decode(r)?;
                let y = elem.decode(r)?;
                DecodedValue::Vec2([x, y])
            }
            PropDecoder::String => {
                let len = r.read_u32(9)? as usize;
                let mut buf = [0u8; 32];
                let copy_n = len.min(buf.len());
                if copy_n > 0 {
                    r.read_bytes_into(&mut buf[..copy_n])?;
                }
                if len > copy_n {
                    r.skip_bits((len - copy_n) * 8)?;
                }
                // Trim at first NUL byte if any
                let actual = buf[..copy_n]
                    .iter()
                    .position(|&b| b == 0)
                    .unwrap_or(copy_n);
                DecodedValue::Str(buf, actual as u8)
            }
            PropDecoder::Array { .. } => {
                self.skip(r)?;
                DecodedValue::Skipped
            }
        })
    }
}

/// Compact `Copy` L1-hot decoder for tracked properties (zero `String`s, zero `Box`es).
/// Stored densely in `CompiledClass::tracked_props` so `decode_prop_list` never touches
/// the cold 85 KiB `CompiledClass::props` array during hot demo playback!
/// Flattened integer variants (`IntU`, `IntS`, `IntVarU`, `IntVarS`) allow single-site
/// decoder-first dispatch without code-size explosion or cold varint call spills.
#[derive(Debug, Clone, Copy)]
pub enum HotDecoder {
    IntU(u8),
    IntS(u8),
    IntVarU,
    IntVarS,
    Float(FloatDecoder),
    Vector {
        elem: FloatDecoder,
        is_normal: bool,
    },
    VectorXy {
        elem: FloatDecoder,
    },
    FallbackCold(u32),
}

impl HotDecoder {
    /// Zero-enum typed `i32` decode (handles both fixed-width and varint inline!).
    #[inline(always)]
    pub fn decode_i32(self, r: &mut BitReader<'_>, cold: &[CompiledProp]) -> Result<i32, DemoError> {
        match self {
            HotDecoder::IntU(bits) => Ok(r.read_u32(bits as usize)? as i32),
            HotDecoder::IntS(bits) => Ok(r.read_i32(bits as usize)?),
            HotDecoder::IntVarU => Ok(r.read_varint32()? as i32),
            HotDecoder::IntVarS => Ok(r.read_svarint32()?),
            other => {
                let (v, next) = other.decode_i32_cold(*r, cold)?;
                *r = next;
                Ok(v)
            }
        }
    }

    #[cold]
    #[inline(never)]
    fn decode_i32_cold<'a>(
        self,
        mut br: BitReader<'a>,
        cold: &[CompiledProp],
    ) -> Result<(i32, BitReader<'a>), DemoError> {
        let v = match self.decode(&mut br, cold)? {
            DecodedValue::Int(v) => v,
            _ => 0,
        };
        Ok((v, br))
    }

    /// Zero-enum typed `f32` decode.
    #[inline(always)]
    pub fn decode_f32(self, r: &mut BitReader<'_>, cold: &[CompiledProp]) -> Result<f32, DemoError> {
        if let HotDecoder::Float(fd) = self {
            return fd.decode(r);
        }
        let (v, next) = self.decode_f32_cold(*r, cold)?;
        *r = next;
        Ok(v)
    }

    #[cold]
    #[inline(never)]
    fn decode_f32_cold<'a>(
        self,
        mut br: BitReader<'a>,
        cold: &[CompiledProp],
    ) -> Result<(f32, BitReader<'a>), DemoError> {
        let v = match self.decode(&mut br, cold)? {
            DecodedValue::Float(v) => v,
            _ => 0.0,
        };
        Ok((v, br))
    }

    /// Zero-enum typed `[f32; 2]` decode.
    #[inline(always)]
    pub fn decode_vec2(self, r: &mut BitReader<'_>, cold: &[CompiledProp]) -> Result<[f32; 2], DemoError> {
        if let HotDecoder::VectorXy { elem } = self {
            return Ok([elem.decode(r)?, elem.decode(r)?]);
        }
        let (v, next) = self.decode_vec2_cold(*r, cold)?;
        *r = next;
        Ok(v)
    }

    #[cold]
    #[inline(never)]
    fn decode_vec2_cold<'a>(
        self,
        mut br: BitReader<'a>,
        cold: &[CompiledProp],
    ) -> Result<([f32; 2], BitReader<'a>), DemoError> {
        let v = match self.decode(&mut br, cold)? {
            DecodedValue::Vec2(v) => v,
            _ => [0.0; 2],
        };
        Ok((v, br))
    }

    /// Zero-enum typed `[f32; 3]` decode.
    #[inline(always)]
    pub fn decode_vec3(self, r: &mut BitReader<'_>, cold: &[CompiledProp]) -> Result<[f32; 3], DemoError> {
        if let HotDecoder::Vector { elem, is_normal } = self {
            let x = elem.decode(r)?;
            let y = elem.decode(r)?;
            let z = if is_normal {
                let sign = r.read_bit()?;
                let sq = x * x + y * y;
                let z = if sq < 1.0 { (1.0 - sq).sqrt() } else { 0.0 };
                if sign { -z } else { z }
            } else {
                elem.decode(r)?
            };
            return Ok([x, y, z]);
        }
        let (v, next) = self.decode_vec3_cold(*r, cold)?;
        *r = next;
        Ok(v)
    }

    #[cold]
    #[inline(never)]
    fn decode_vec3_cold<'a>(
        self,
        mut br: BitReader<'a>,
        cold: &[CompiledProp],
    ) -> Result<([f32; 3], BitReader<'a>), DemoError> {
        let v = match self.decode(&mut br, cold)? {
            DecodedValue::Vec3(v) => v,
            _ => [0.0; 3],
        };
        Ok((v, br))
    }

    #[cold]
    #[inline(never)]
    pub fn decode_fallback_cold<'a>(
        idx: u32,
        mut br: BitReader<'a>,
        cold: &[CompiledProp],
    ) -> Result<(DecodedValue, BitReader<'a>), DemoError> {
        let v = cold[idx as usize].decoder.decode(&mut br)?;
        Ok((v, br))
    }

    #[inline(always)]
    pub fn decode(self, r: &mut BitReader<'_>, cold: &[CompiledProp]) -> Result<DecodedValue, DemoError> {
        Ok(match self {
            HotDecoder::IntU(bits) => DecodedValue::Int(r.read_u32(bits as usize)? as i32),
            HotDecoder::IntS(bits) => DecodedValue::Int(r.read_i32(bits as usize)?),
            HotDecoder::IntVarU => DecodedValue::Int(r.read_varint32()? as i32),
            HotDecoder::IntVarS => DecodedValue::Int(r.read_svarint32()?),
            HotDecoder::Float(fd) => DecodedValue::Float(fd.decode(r)?),
            HotDecoder::Vector { elem, is_normal } => {
                let x = elem.decode(r)?;
                let y = elem.decode(r)?;
                let z = if is_normal {
                    let sign = r.read_bit()?;
                    let sq = x * x + y * y;
                    let z = if sq < 1.0 { (1.0 - sq).sqrt() } else { 0.0 };
                    if sign { -z } else { z }
                } else {
                    elem.decode(r)?
                };
                DecodedValue::Vec3([x, y, z])
            }
            HotDecoder::VectorXy { elem } => {
                let x = elem.decode(r)?;
                let y = elem.decode(r)?;
                DecodedValue::Vec2([x, y])
            }
            HotDecoder::FallbackCold(idx) => {
                let (v, next) = Self::decode_fallback_cold(idx, *r, cold)?;
                *r = next;
                v
            }
        })
    }

    #[inline(always)]
    pub fn skip(self, r: &mut BitReader<'_>, cold: &[CompiledProp]) -> Result<(), DemoError> {
        match self {
            HotDecoder::IntU(bits) | HotDecoder::IntS(bits) => r.skip_bits(bits as usize)?,
            HotDecoder::IntVarU | HotDecoder::IntVarS => r.skip_varint32()?,
            HotDecoder::Float(fd) => fd.skip(r)?,
            HotDecoder::Vector { elem, is_normal } => {
                elem.skip(r)?;
                elem.skip(r)?;
                if is_normal {
                    r.skip_bits(1)?;
                } else {
                    elem.skip(r)?;
                }
            }
            HotDecoder::VectorXy { elem } => {
                elem.skip(r)?;
                elem.skip(r)?;
            }
            HotDecoder::FallbackCold(idx) => {
                *r = Self::skip_fallback_cold(idx, *r, cold)?;
            }
        }
        Ok(())
    }

    #[cold]
    #[inline(never)]
    fn skip_fallback_cold<'a>(
        idx: u32,
        mut br: BitReader<'a>,
        cold: &[CompiledProp],
    ) -> Result<BitReader<'a>, DemoError> {
        cold[idx as usize].decoder.skip(&mut br)?;
        Ok(br)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct HotTrackedProp {
    pub decoder: HotDecoder,
    pub track: TrackSlot,
}

/// Compact 4-byte hot-path descriptor for every flattened property in a `CompiledClass`.
///
/// Packing the hot loop into 4 bytes/prop shrinks `CTFPlayer`'s 885-prop table from
/// ~78 KB down to ~3.5 KB (fits comfortably in L1d cache) and collapses all fixed-width
/// `Int` / `Float` / `Vector` / `VectorXY` untracked skips into a single `bit_pos += n`.
#[derive(Debug, Clone, Copy)]
pub struct FastProp(u32);

impl FastProp {
    const KIND_SHIFT: u32 = 24;
    const PAYLOAD_MASK: u32 = 0x00FF_FFFF;

    const K_FIXED_BITS: u32 = 0;
    const K_TRACKED: u32 = 1;       // payload = index into `CompiledClass::tracked_props`
    const K_VARINT: u32 = 2;
    const K_STRING: u32 = 3;
    const K_COORD: u32 = 4;
    const K_COORD_MP: u32 = 5;
    const K_COORD_MP_LOW: u32 = 6;
    const K_COORD_MP_INT: u32 = 7;
    const K_VEC_COORD: u32 = 8;
    const K_VEC_COORD_MP: u32 = 9;
    const K_VEC_COORD_MP_LOW: u32 = 10;
    const K_VEC_COORD_MP_INT: u32 = 11;
    const K_VECXY_COORD: u32 = 12;
    const K_VECXY_COORD_MP: u32 = 13;
    const K_VECXY_COORD_MP_LOW: u32 = 14;
    const K_VECXY_COORD_MP_INT: u32 = 15;
    const K_COMPLEX_SKIP: u32 = 16; // payload = index into `CompiledClass::props`

    #[inline(always)]
    const fn pack(kind: u32, payload: u32) -> Self {
        Self((kind << Self::KIND_SHIFT) | (payload & Self::PAYLOAD_MASK))
    }

    pub fn from_compiled(
        idx: usize,
        prop: &CompiledProp,
        tracked_idx: Option<usize>,
    ) -> Self {
        if let Some(ti) = tracked_idx {
            return Self::pack(Self::K_TRACKED, ti as u32);
        }
        match &prop.decoder {
            PropDecoder::Int { bits, varint, .. } => {
                if *varint {
                    Self::pack(Self::K_VARINT, 0)
                } else {
                    Self::pack(Self::K_FIXED_BITS, *bits as u32)
                }
            }
            PropDecoder::Float(fd) => match fd {
                FloatDecoder::NoScale => Self::pack(Self::K_FIXED_BITS, 32),
                FloatDecoder::Normal => Self::pack(Self::K_FIXED_BITS, 12),
                FloatDecoder::Scaled { bits, .. } => Self::pack(Self::K_FIXED_BITS, *bits as u32),
                FloatDecoder::Coord => Self::pack(Self::K_COORD, 0),
                FloatDecoder::CoordMpInt => Self::pack(Self::K_COORD_MP_INT, 0),
                FloatDecoder::CoordMpLow => Self::pack(Self::K_COORD_MP_LOW, 0),
                FloatDecoder::CoordMp => Self::pack(Self::K_COORD_MP, 0),
            },
            PropDecoder::Vector { elem, is_normal } => match elem {
                FloatDecoder::NoScale => {
                    Self::pack(Self::K_FIXED_BITS, if *is_normal { 65 } else { 96 })
                }
                FloatDecoder::Normal => {
                    Self::pack(Self::K_FIXED_BITS, if *is_normal { 25 } else { 36 })
                }
                FloatDecoder::Scaled { bits, .. } => {
                    let b = *bits as u32;
                    Self::pack(Self::K_FIXED_BITS, if *is_normal { b * 2 + 1 } else { b * 3 })
                }
                FloatDecoder::Coord if !*is_normal => Self::pack(Self::K_VEC_COORD, 0),
                FloatDecoder::CoordMpInt if !*is_normal => Self::pack(Self::K_VEC_COORD_MP_INT, 0),
                FloatDecoder::CoordMpLow if !*is_normal => Self::pack(Self::K_VEC_COORD_MP_LOW, 0),
                FloatDecoder::CoordMp if !*is_normal => Self::pack(Self::K_VEC_COORD_MP, 0),
                _ => Self::pack(Self::K_COMPLEX_SKIP, idx as u32),
            },
            PropDecoder::VectorXy { elem } => match elem {
                FloatDecoder::NoScale => Self::pack(Self::K_FIXED_BITS, 64),
                FloatDecoder::Normal => Self::pack(Self::K_FIXED_BITS, 24),
                FloatDecoder::Scaled { bits, .. } => Self::pack(Self::K_FIXED_BITS, (*bits as u32) * 2),
                FloatDecoder::Coord => Self::pack(Self::K_VECXY_COORD, 0),
                FloatDecoder::CoordMpInt => Self::pack(Self::K_VECXY_COORD_MP_INT, 0),
                FloatDecoder::CoordMpLow => Self::pack(Self::K_VECXY_COORD_MP_LOW, 0),
                FloatDecoder::CoordMp => Self::pack(Self::K_VECXY_COORD_MP, 0),
            },
            PropDecoder::String => Self::pack(Self::K_STRING, 0),
            PropDecoder::Array { .. } => Self::pack(Self::K_COMPLEX_SKIP, idx as u32),
        }
    }

    #[inline(always)]
    pub fn is_tracked(self) -> bool {
        (self.0 >> Self::KIND_SHIFT) == Self::K_TRACKED
    }

    #[inline(always)]
    pub fn payload(self) -> usize {
        (self.0 & Self::PAYLOAD_MASK) as usize
    }

    /// Execute the fast skip inline; returns `Ok(true)` if skipped, `Ok(false)` if this
    /// prop is tracked and needs decoding from `CompiledClass::tracked_props[self.payload()]`.
    #[inline(always)]
    pub fn skip_or_need_decode(
        self,
        r: &mut BitReader<'_>,
        cold_props: &[CompiledProp],
    ) -> Result<bool, DemoError> {
        let raw = self.0;
        if raw < (1 << Self::KIND_SHIFT) {
            r.skip_bits_small(raw as usize)?;
            return Ok(true);
        }
        if raw < (2 << Self::KIND_SHIFT) {
            return Ok(false);
        }
        let kind = raw >> Self::KIND_SHIFT;
        match kind {
            Self::K_COORD_MP => r.skip_bit_coord_mp(false, false)?,
            Self::K_COORD_MP_LOW => r.skip_bit_coord_mp(false, true)?,
            Self::K_COORD_MP_INT => r.skip_bit_coord_mp(true, false)?,
            Self::K_COORD => r.skip_bit_coord()?,
            Self::K_VARINT => r.skip_varint32()?,
            Self::K_VEC_COORD_MP => {
                r.skip_bit_coord_mp(false, false)?;
                r.skip_bit_coord_mp(false, false)?;
                r.skip_bit_coord_mp(false, false)?;
            }
            Self::K_VECXY_COORD_MP => {
                r.skip_bit_coord_mp(false, false)?;
                r.skip_bit_coord_mp(false, false)?;
            }
            _ => {
                *r = self.skip_variable_cold(kind, *r, cold_props)?;
            }
        }
        Ok(true)
    }

    /// Dedicated skip-only fast path for `ClassKind::Other` (no `K_TRACKED` check or bool return).
    #[inline(always)]
    pub fn skip_only(
        self,
        r: &mut BitReader<'_>,
        cold_props: &[CompiledProp],
    ) -> Result<(), DemoError> {
        let raw = self.0;
        if raw < (1 << Self::KIND_SHIFT) {
            r.skip_bits_small(raw as usize)?;
            return Ok(());
        }
        let kind = raw >> Self::KIND_SHIFT;
        match kind {
            Self::K_COORD_MP => r.skip_bit_coord_mp(false, false)?,
            Self::K_COORD_MP_LOW => r.skip_bit_coord_mp(false, true)?,
            Self::K_COORD_MP_INT => r.skip_bit_coord_mp(true, false)?,
            Self::K_COORD => r.skip_bit_coord()?,
            Self::K_VARINT => r.skip_varint32()?,
            Self::K_VEC_COORD_MP => {
                r.skip_bit_coord_mp(false, false)?;
                r.skip_bit_coord_mp(false, false)?;
                r.skip_bit_coord_mp(false, false)?;
            }
            Self::K_VECXY_COORD_MP => {
                r.skip_bit_coord_mp(false, false)?;
                r.skip_bit_coord_mp(false, false)?;
            }
            _ => {
                *r = self.skip_variable_cold(kind, *r, cold_props)?;
            }
        }
        Ok(())
    }

    #[cold]
    #[inline(never)]
    fn skip_variable_cold<'a>(
        self,
        kind: u32,
        mut r: BitReader<'a>,
        cold_props: &[CompiledProp],
    ) -> Result<BitReader<'a>, DemoError> {
        match kind {
            Self::K_STRING => {
                let len = r.read_u32(9)? as usize;
                r.skip_bits(len * 8)?;
            }
            Self::K_VEC_COORD => {
                r.skip_bit_coord()?;
                r.skip_bit_coord()?;
                r.skip_bit_coord()?;
            }
            Self::K_VEC_COORD_MP_LOW => {
                r.skip_bit_coord_mp(false, true)?;
                r.skip_bit_coord_mp(false, true)?;
                r.skip_bit_coord_mp(false, true)?;
            }
            Self::K_VEC_COORD_MP_INT => {
                r.skip_bit_coord_mp(true, false)?;
                r.skip_bit_coord_mp(true, false)?;
                r.skip_bit_coord_mp(true, false)?;
            }
            Self::K_VECXY_COORD => {
                r.skip_bit_coord()?;
                r.skip_bit_coord()?;
            }
            Self::K_VECXY_COORD_MP_LOW => {
                r.skip_bit_coord_mp(false, true)?;
                r.skip_bit_coord_mp(false, true)?;
            }
            Self::K_VECXY_COORD_MP_INT => {
                r.skip_bit_coord_mp(true, false)?;
                r.skip_bit_coord_mp(true, false)?;
            }
            _ => {
                cold_props[(self.0 & Self::PAYLOAD_MASK) as usize]
                    .decoder
                    .skip(&mut r)?;
            }
        }
        Ok(r)
    }
}

#[derive(Debug, Clone)]
pub struct CompiledProp {
    pub decoder: PropDecoder,
    pub track: TrackSlot,
}

#[derive(Debug, Clone)]
pub struct CompiledClass {
    pub class_id: u16,
    pub class_name: String,
    pub dt_name: String,
    pub kind: ClassKind,
    pub muzzle_style: MuzzleFlashStyle,
    pub tracer_style: BulletTracerStyle,
    /// Precomputed projectile classification flags (avoids repeated string compares per tick).
    pub is_straight_proj: bool,
    pub is_fireball_proj: bool,
    pub is_no_model_proj: bool,
    /// DynamicProp persistence classification: transient entities (buildings, dropped weapons,
    /// dropped ammo packs, physics props, sappers) are cleared on mid-demo non-delta full
    /// snapshots or round resets when out of PVS; map-permanent props persist.
    pub prop_is_transient: bool,
    /// True for Engineer buildings (`CObjectSentrygun`/`CObjectDispenser`/`CObjectTeleporter`/`CBaseObject`).
    pub prop_is_building: bool,
    /// Precomputed `DynamicPropState::obj_kind` (1=Sentry, 2=Dispenser, 3=Teleporter, 4=Sapper, 5=Flag, 6=DroppedWeapon).
    pub prop_obj_kind: u8,
    /// Bitmask of looping pose parameters (`bit i` = `PoseParam[i].loop != 0.0`) for smooth
    /// shortest-path mod-1.0 interpolation across sparse server updates:
    /// - `CObjectSentrygun`: bit 1 (`aim_yaw`, 360° loop; bit 0 `aim_pitch` does NOT loop)
    /// - `CObjectTeleporter`: bit 0 (`direction`, 360° loop)
    pub prop_pose_loop_mask: u8,
    /// Precomputed TF2 HUD weapon class flags:
    /// bit0=is_medigun, bit1=is_sniper_rifle, bit2=is_pipebomb_launcher, bit3=is_bow, bit4=is_melee.
    pub weapon_hud_flags: u8,
    /// Hot 4-byte-per-prop skip/dispatch table (L1d-friendly).
    pub fast_props: Vec<FastProp>,
    /// Compact `Copy` L1d-hot decoders for tracked properties only (indexed by `K_TRACKED` payload).
    pub tracked_props: Vec<HotTrackedProp>,
    /// Cold metadata + full decoders for complex array skips / inspection.
    pub props: Vec<CompiledProp>,
}

impl CompiledClass {
    /// Returns `true` for zero-gravity, straight-line TF2 projectiles (rockets, sentry rockets,
    /// Cow Mangler energy balls, Bison/Pomson rings, Dragon's Fury fireballs, Short Circuit orbs)
    /// whose velocity remains constant along a straight line until deflected or detonated.
    #[inline]
    pub fn is_straight_projectile(&self) -> bool {
        self.is_straight_proj
    }

    /// Build compact L1-friendly `(fast_props, tracked_props)` tables from flattened `CompiledProp`s.
    pub fn build_fast_tables(
        flat: &[CompiledProp],
        tracked_class: bool,
    ) -> (Vec<FastProp>, Vec<HotTrackedProp>) {
        let mut fast_props = Vec::with_capacity(flat.len());
        let mut tracked_props = Vec::new();
        for (i, p) in flat.iter().enumerate() {
            let ti = if tracked_class && p.track != TrackSlot::None {
                let id = tracked_props.len();
                let dec = match &p.decoder {
                    PropDecoder::Int {
                        bits,
                        unsigned,
                        varint,
                    } => {
                        if *varint {
                            if *unsigned {
                                HotDecoder::IntVarU
                            } else {
                                HotDecoder::IntVarS
                            }
                        } else if *unsigned {
                            HotDecoder::IntU(*bits)
                        } else {
                            HotDecoder::IntS(*bits)
                        }
                    }
                    PropDecoder::Float(fd) => HotDecoder::Float(*fd),
                    PropDecoder::Vector { elem, is_normal } => HotDecoder::Vector {
                        elem: *elem,
                        is_normal: *is_normal,
                    },
                    PropDecoder::VectorXy { elem } => HotDecoder::VectorXy { elem: *elem },
                    PropDecoder::String | PropDecoder::Array { .. } => {
                        HotDecoder::FallbackCold(i as u32)
                    }
                };
                tracked_props.push(HotTrackedProp {
                    decoder: dec,
                    track: p.track,
                });
                Some(id)
            } else {
                None
            };
            fast_props.push(FastProp::from_compiled(i, p, ti));
        }
        (fast_props, tracked_props)
    }
}

#[derive(Debug, Default)]
pub struct DataTables {
    pub classes: Vec<CompiledClass>,
    pub class_bits: usize,
}

impl DataTables {
    /// Parse a `dem_datatables` frame and flatten/compile all server classes (analyzer fast path).
    pub fn parse(r: &mut BitReader<'_>) -> Result<Self, DemoError> {
        Self::parse_with_scene(r, false)
    }

    /// Parse a `dem_datatables` frame; when `track_scene` is true, also track dynamic map props,
    /// Engineer buildings, moving doors/payload carts, and player active weapon world models.
    pub fn parse_with_scene(r: &mut BitReader<'_>, track_scene: bool) -> Result<Self, DemoError> {
        let mut raw_tables: FxHashMap<String, RawSendTable> =
            FxHashMap::with_capacity_and_hasher(256, Default::default());

        while r.read_bit()? {
            let needs_decoder = r.read_bit()?;
            let name = r.read_cstring()?;
            let num_props = r.read_u32(10)? as usize;
            let mut props = Vec::with_capacity(num_props);

            for _ in 0..num_props {
                let ty = SendPropType::from_u32(r.read_u32(5)?)?;
                let prop_name = r.read_cstring()?;
                let flags = r.read_u32(16)?;
                let mut exclude_or_dt_name = String::new();
                let mut num_elements = 0u32;
                let mut low_value = 0.0f32;
                let mut high_value = 0.0f32;
                let mut num_bits = 0u8;

                if ty == SendPropType::DataTable || (flags & SPROP_EXCLUDE) != 0 {
                    exclude_or_dt_name = r.read_cstring()?;
                } else if ty == SendPropType::Array {
                    num_elements = r.read_u32(10)?;
                } else {
                    low_value = r.read_f32()?;
                    high_value = r.read_f32()?;
                    num_bits = r.read_u32(7)? as u8;
                }

                props.push(RawSendProp {
                    ty,
                    name: prop_name,
                    flags,
                    exclude_or_dt_name,
                    num_elements,
                    low_value,
                    high_value,
                    num_bits,
                });
            }

            raw_tables.insert(
                name.clone(),
                RawSendTable {
                    needs_decoder,
                    name,
                    props,
                },
            );
        }

        let num_classes = r.read_u16()? as usize;
        let mut class_infos = Vec::with_capacity(num_classes);
        let mut max_id = 0u16;
        for _ in 0..num_classes {
            let class_id = r.read_u16()?;
            let class_name = r.read_cstring()?;
            let dt_name = r.read_cstring()?;
            if class_id > max_id {
                max_id = class_id;
            }
            class_infos.push(ServerClassInfo {
                class_id,
                class_name,
                dt_name,
            });
        }

        // Number of bits needed to encode server class IDs in `svc_PacketEntities`
        let class_bits = if num_classes <= 1 {
            1
        } else {
            (32 - ((num_classes as u32) - 1).leading_zeros()) as usize
        };

        let mut classes = vec![
            CompiledClass {
                class_id: 0,
                class_name: String::new(),
                dt_name: String::new(),
                kind: ClassKind::Other,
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
                fast_props: Vec::new(),
                tracked_props: Vec::new(),
                props: Vec::new(),
            };
            (max_id as usize) + 1
        ];

        let mut excludes: FxHashSet<(&str, &str)> =
            FxHashSet::with_capacity_and_hasher(64, Default::default());
        let mut flat_scratch: Vec<(u32, CompiledProp)> = Vec::with_capacity(256);

        for info in class_infos {
            let kind = classify_server_class(&info.class_name, &raw_tables, &info.dt_name, track_scene);
            let muzzle_style = if kind == ClassKind::Weapon {
                MuzzleFlashStyle::from_class_name(&info.class_name)
            } else {
                MuzzleFlashStyle::None
            };
            let tracer_style = if kind == ClassKind::Weapon {
                BulletTracerStyle::from_class_name(&info.class_name)
            } else {
                BulletTracerStyle::None
            };
            let flat = flatten_send_table(
                &raw_tables,
                &info.dt_name,
                kind,
                track_scene,
                &mut excludes,
                &mut flat_scratch,
            )?;
            let tracked_class = kind != ClassKind::Other;
            let (fast_props, tracked_props) = CompiledClass::build_fast_tables(&flat, tracked_class);
            let is_straight_proj = matches!(
                info.class_name.as_str(),
                "CTFProjectile_Rocket"
                    | "CTFProjectile_SentryRocket"
                    | "CTFProjectile_EnergyBall"
                    | "CTFProjectile_EnergyRing"
                    | "CTFProjectile_BallOfFire"
                    | "CTFProjectile_MechanicalArmOrb"
            );
            let is_fireball_proj = info.class_name == "CTFProjectile_BallOfFire";
            let is_no_model_proj =
                is_fireball_proj || info.class_name == "CTFProjectile_EnergyRing";
            let prop_is_building = matches!(
                info.class_name.as_str(),
                "CObjectSentrygun" | "CObjectDispenser" | "CObjectTeleporter" | "CBaseObject"
            );
            let prop_is_transient = prop_is_building
                || matches!(
                    info.class_name.as_str(),
                    "CObjectSapper"
                        | "CTFDroppedWeapon"
                        | "CTFAmmoPack"
                        | "CPhysicsProp"
                        | "CPhysicsPropMultiplayer"
                );
            let prop_obj_kind = match info.class_name.as_str() {
                "CObjectSentrygun" => 1,
                "CObjectDispenser" | "CObjectCartDispenser" => 2,
                "CObjectTeleporter" => 3,
                "CObjectSapper" => 4,
                "CCaptureFlag" | "CTFCaptureFlag" => 5,
                "CTFDroppedWeapon" => 6,
                _ => 0,
            };
            let prop_pose_loop_mask = match info.class_name.as_str() {
                "CObjectSentrygun" => 1 << 1,  // aim_yaw (index 1) wraps 360°
                "CObjectTeleporter" => 1 << 0, // direction (index 0) wraps 360°
                _ => 0,
            };
            let weapon_hud_flags = classify_weapon_hud_flags(&info.class_name);
            classes[info.class_id as usize] = CompiledClass {
                class_id: info.class_id,
                class_name: info.class_name,
                dt_name: info.dt_name,
                kind,
                muzzle_style,
                tracer_style,
                is_straight_proj,
                is_fireball_proj,
                is_no_model_proj,
                prop_is_transient,
                prop_is_building,
                prop_obj_kind,
                prop_pose_loop_mask,
                weapon_hud_flags,
                fast_props,
                tracked_props,
                props: flat,
            };
        }

        Ok(Self {
            classes,
            class_bits,
        })
    }

    #[inline]
    pub fn get_class(&self, class_id: u16) -> Option<&CompiledClass> {
        self.classes.get(class_id as usize)
    }
}

/// Precomputed TF2 HUD weapon class bitflags.
pub const WEAPON_HUD_MEDIGUN: u8 = 1 << 0;
pub const WEAPON_HUD_SNIPER_RIFLE: u8 = 1 << 1;
pub const WEAPON_HUD_PIPEBOMB: u8 = 1 << 2;
pub const WEAPON_HUD_BOW: u8 = 1 << 3;
pub const WEAPON_HUD_MELEE: u8 = 1 << 4;
pub const WEAPON_HUD_VACCINATOR: u8 = 1 << 5;
/// Stock TF2 weapon default crosshair (`sprites/crosshairs.vtf`):
/// Circle crosshair (Rocket/Grenade/Sticky/Scattergun/Shotgun/Flamethrower/Minigun).
pub const WEAPON_HUD_XHAIR_CIRCLE: u8 = 1 << 6;
/// Plus crosshair (Sniper Rifle/Pistol/SMG/Revolver/Syringe/Medigun/Crossbow).
pub const WEAPON_HUD_XHAIR_PLUS: u8 = 1 << 7;

fn classify_weapon_hud_flags(class_name: &str) -> u8 {
    let mut flags = match class_name {
        "CWeaponMedigun" => WEAPON_HUD_MEDIGUN,
        "CTFSniperRifle" | "CTFSniperRifleDecap" | "CTFSniperRifleClassic" => {
            WEAPON_HUD_SNIPER_RIFLE
        }
        "CTFPipebombLauncher" => WEAPON_HUD_PIPEBOMB,
        "CTFCompoundBow" => WEAPON_HUD_BOW,
        "CTFBat"
        | "CTFBat_Wood"
        | "CTFBat_Fish"
        | "CTFBat_Giftwrap"
        | "CTFShovel"
        | "CTFBottle"
        | "CTFSword"
        | "CTFKatana"
        | "CTFStickBomb"
        | "CTFFireAxe"
        | "CTFSlap"
        | "CTFFists"
        | "CTFWrench"
        | "CTFRobotArm"
        | "CTFBonesaw"
        | "CTFClub"
        | "CTFKnife"
        | "CTFWeaponPDA"
        | "CTFWeaponPDA_Engineer_Build"
        | "CTFWeaponPDA_Engineer_Destroy"
        | "CTFWeaponPDA_Spy"
        | "CTFWeaponBuilder"
        | "CTFWeaponSapper"
        | "CTFBuffItem"
        | "CTFParachute" => WEAPON_HUD_MELEE,
        _ => 0,
    };
    // Exact stock TF2 `sprites/crosshairs.vtf` weapon crosshair group:
    if matches!(
        class_name,
        "CTFRocketLauncher"
            | "CTFRocketLauncher_DirectHit"
            | "CTFRocketLauncher_AirStrike"
            | "CTFRocketLauncher_Mortar"
            | "CTFParticleCannon"
            | "CTFGrenadeLauncher"
            | "CTFCannon"
            | "CTFPipebombLauncher"
            | "CTFScatterGun"
            | "CTFSodaPopper"
            | "CTFPEPBrawlerBlaster"
            | "CTFShotgun"
            | "CTFShotgun_Soldier"
            | "CTFShotgun_HWG"
            | "CTFShotgun_Pyro"
            | "CTFSentryRevenge"
            | "CTFShotgun_Revenge"
            | "CTFShotgunBuildingRescue"
            | "CTFMinigun"
            | "CTFFlameThrower"
            | "CTFWeaponFlameBall"
    ) {
        flags |= WEAPON_HUD_XHAIR_CIRCLE;
    } else if matches!(
        class_name,
        "CTFSniperRifle"
            | "CTFSniperRifleDecap"
            | "CTFSniperRifleClassic"
            | "CTFPistol"
            | "CTFPistol_Scout"
            | "CTFPistol_ScoutPrimary"
            | "CTFPistol_ScoutSecondary"
            | "CTFHandgunScoutPrimary"
            | "CTFHandgunScoutSecondary"
            | "CTFSMG"
            | "CTFChargedSMG"
            | "CTFRevolver"
            | "CTFSyringeGun"
            | "CTFCrossbow"
            | "CTFFlareGun"
            | "CTFFlareGun_Revenge"
            | "CTFRaygun"
            | "CTFDRGPomson"
            | "CTFCompoundBow"
    ) {
        flags |= WEAPON_HUD_XHAIR_PLUS;
    }
    flags
}

fn send_table_inherits(
    tables: &FxHashMap<String, RawSendTable>,
    dt_name: &str,
    target_dt: &str,
    depth: usize,
) -> bool {
    if depth > 16 {
        return false;
    }
    if dt_name == target_dt {
        return true;
    }
    let Some(t) = tables.get(dt_name) else {
        return false;
    };
    for p in &t.props {
        if p.ty == SendPropType::DataTable
            && send_table_inherits(tables, &p.exclude_or_dt_name, target_dt, depth + 1)
        {
            return true;
        }
    }
    false
}

fn classify_server_class(
    name: &str,
    tables: &FxHashMap<String, RawSendTable>,
    dt_name: &str,
    track_scene: bool,
) -> ClassKind {
    match name {
        "CTFPlayer" => ClassKind::Player,
        "CWeaponMedigun" => ClassKind::Medigun,
        _ if track_scene => {
            if name == "CTFPlayerResource" {
                ClassKind::PlayerResource
            } else if name.starts_with("CTFProjectile_") || name == "CTFGrenadePipebombProjectile" {
                ClassKind::Projectile
            } else if name == "CTFObjectiveResource" || name == "CBaseTeamObjectiveResource" {
                ClassKind::ObjectiveResource
            } else if name == "CTeamRoundTimer" {
                ClassKind::RoundTimer
            } else if name == "CTeamTrainWatcher" {
                ClassKind::TrainWatcher
            } else if name == "CTFGameRulesProxy" {
                ClassKind::GameRules
            } else if name == "CTFTeam" || name == "CTeam" {
                ClassKind::Team
            } else if name == "CTEPlayerAnimEvent" {
                ClassKind::TempAnimEvent
            } else if name == "CTEFireBullets" {
                ClassKind::TempFireBullets
            } else if name == "CTETFExplosion" {
                ClassKind::TempExplosion
            } else if name == "CTETFParticleEffect" {
                ClassKind::TempParticleEffect
            } else if name == "CTETFBlood" {
                ClassKind::TempBlood
            } else if name == "CTFRagdoll" {
                ClassKind::Ragdoll
            } else if name == "CTFFlameManager" {
                ClassKind::FlameManager
            } else if name == "CTFViewModel" || name == "CBaseViewModel" {
                ClassKind::ViewModel
            } else if name == "CTFWearableVM" {
                ClassKind::WearableVm
            } else if name.starts_with("CTFWearable")
                || name == "CEconWearable"
                || send_table_inherits(tables, dt_name, "DT_WearableItem", 0)
            {
                ClassKind::Wearable
            } else if send_table_inherits(tables, dt_name, "DT_BaseCombatWeapon", 0) {
                ClassKind::Weapon
            } else if matches!(
                name,
                "CDynamicProp"
                    | "CBaseAnimating"
                    | "CBasePropDoor"
                    | "CBreakableProp"
                    | "CObjectSentrygun"
                    | "CObjectDispenser"
                    | "CObjectCartDispenser"
                    | "CObjectTeleporter"
                    | "CObjectSapper"
                    | "CBaseObject"
                    | "CFuncTrackTrain"
                    | "CFuncConveyor"
                    | "CFuncDoor"
                    | "CFuncDoorRotating"
                    | "CBaseDoor"
                    | "CFuncMoveLinear"
                    | "CFuncRotating"
                    | "CTFAmmoPack"
                    | "CItem"
                    | "CHealthKit"
                    | "CTFCaptureFlag"
                    | "CPhysicsProp"
                    | "CPhysicsPropMultiplayer"
                    | "CTFDroppedWeapon"
                    | "CCaptureFlag"
            ) {
                ClassKind::DynamicProp
            } else {
                ClassKind::Other
            }
        }
        _ => ClassKind::Other,
    }
}

fn classify_track_slot(
    kind: ClassKind,
    parent_prop: &str,
    table: &str,
    prop: &str,
    ty: SendPropType,
    attr_list_id: u8,
    track_scene: bool,
) -> TrackSlot {
    let pack_attr_slot = || -> Option<u8> {
        let slot = parent_prop.parse::<u8>().ok()?;
        if slot < 20 {
            Some((attr_list_id << 5) | slot)
        } else {
            None
        }
    };
    let is_attr_len =
        table.starts_with("_LPT_m_Attributes_") && prop.starts_with("lengthprop");
    match kind {
        ClassKind::Player => match (table, prop, ty) {
            (_, "m_vecOrigin", SendPropType::VectorXy) => TrackSlot::OriginXY,
            (_, "m_vecOrigin", SendPropType::Vector) => TrackSlot::OriginVec3,
            (_, "m_vecOrigin[2]", SendPropType::Float) => TrackSlot::OriginZ,
            (_, "m_vecVelocity[0]", SendPropType::Float) => TrackSlot::VelX,
            (_, "m_vecVelocity[1]", SendPropType::Float) => TrackSlot::VelY,
            (_, "m_vecVelocity[2]", SendPropType::Float) => TrackSlot::VelZ,
            (_, "m_fFlags", _) => TrackSlot::Flags,
            (_, "m_iHealth", _) => TrackSlot::Health,
            (_, "m_lifeState", _) => TrackSlot::LifeState,
            (_, "m_iTeamNum", _) => TrackSlot::TeamNum,
            (_, "m_iClass", _) => TrackSlot::PlayerClass,
            (_, "m_angEyeAngles[0]", _) => TrackSlot::EyePitch,
            (_, "m_angEyeAngles[1]", _) => TrackSlot::EyeYaw,
            (_, "m_vecViewOffset[2]", _) => TrackSlot::ViewOffsetZ,
            (_, "m_vecPunchAngle", SendPropType::Vector) if track_scene => TrackSlot::PunchAngle,
            (_, "m_hActiveWeapon", _) => TrackSlot::ActiveWeapon,
            (_, "m_nBody", _) if track_scene => TrackSlot::Body,
            (_, "m_nPlayerCond", _) if track_scene => TrackSlot::PlayerCond,
            (_, "m_nPlayerCondEx", _) if track_scene => TrackSlot::PlayerCondEx,
            (_, "m_nPlayerCondEx2", _) if track_scene => TrackSlot::PlayerCondEx2,
            (_, "m_nPlayerCondEx3", _) if track_scene => TrackSlot::PlayerCondEx3,
            (_, "m_bGlowEnabled", _) if track_scene => TrackSlot::GlowEnabled,
            (_, "_condition_bits", _) if track_scene => TrackSlot::ConditionBits,
            (_, "m_nDisguiseTeam", _) if track_scene => TrackSlot::DisguiseTeam,
            (_, "m_nDisguiseClass", _) if track_scene => TrackSlot::DisguiseClass,
            (_, "m_iDisguiseTargetIndex", _) if track_scene => TrackSlot::DisguiseTargetIndex,
            (_, "m_iDisguiseHealth", _) if track_scene => TrackSlot::DisguiseHealth,
            (_, "m_flSimulationTime", _) if track_scene => TrackSlot::SimTime,
            (_, "m_bJumping", _) if track_scene => TrackSlot::Jumping,
            (_, "m_iAirDash", _) if track_scene => TrackSlot::AirDash,
            (_, "m_bCarryingObject", _) if track_scene => TrackSlot::CarryingObject,
            (_, "m_iObserverMode", _) if track_scene => TrackSlot::ObserverMode,
            (_, "m_hObserverTarget", _) if track_scene => TrackSlot::ObserverTarget,
            (_, "m_iFOV", _) if track_scene => TrackSlot::Fov,
            (_, "m_iFOVStart", _) if track_scene => TrackSlot::FovStart,
            (_, "m_flFOVTime", _) if track_scene => TrackSlot::FovTime,
            (_, "m_flFOVRate", _) if track_scene => TrackSlot::FovRate,
            ("m_nStreaks", "000", _) if track_scene => TrackSlot::KillStreak,
            (_, "m_flModelScale", _) if track_scene => TrackSlot::ModelScale,
            ("m_iAmmo", p, _) if track_scene => match p.parse::<u8>() {
                Ok(i) if i < 6 => TrackSlot::PlayerAmmo(i),
                _ => TrackSlot::None,
            },
            (_, "m_flCloakMeter", _) if track_scene => TrackSlot::CloakMeter,
            (_, "m_flInvisChangeCompleteTime", _) if track_scene => {
                TrackSlot::InvisChangeCompleteTime
            }
            (_, "m_flChargeMeter", _) if track_scene => TrackSlot::ChargeMeter,
            (_, "m_flEnergyDrinkMeter" | "m_flHypeMeter", _) if track_scene => {
                TrackSlot::EnergyDrinkMeter
            }
            (_, "m_flRageMeter", _) if track_scene => TrackSlot::RageMeter,
            _ => TrackSlot::None,
        },
        ClassKind::Medigun => match prop {
            _ if track_scene && is_attr_len => TrackSlot::AttrLen(attr_list_id),
            "m_flChargeLevel" => TrackSlot::ChargeLevel,
            "m_bChargeRelease" if track_scene => TrackSlot::ChargeRelease,
            "m_bHealing" if track_scene => TrackSlot::MedigunHealing,
            "m_bHolstered" if track_scene => TrackSlot::MedigunHolstered,
            "m_iItemDefinitionIndex" if track_scene => TrackSlot::ItemDefIndex,
            "m_iItemIDLow" if track_scene => TrackSlot::ItemIdLow,
            "m_iItemIDHigh" if track_scene => TrackSlot::ItemIdHigh,
            "m_hOwnerEntity" | "m_hOwner" => TrackSlot::OwnerEntity,
            "m_hHealingTarget" if track_scene => TrackSlot::HealingTarget,
            "m_iWorldModelIndex" if track_scene => TrackSlot::WorldModelIndex,
            "m_nModelIndex" if track_scene => TrackSlot::ModelIndex,
            "m_iClip1" if track_scene => TrackSlot::WeaponClip1,
            "m_iAttributeDefinitionIndex" if track_scene => {
                pack_attr_slot().map_or(TrackSlot::None, TrackSlot::AttrDefIndex)
            }
            "m_iRawValue32" if track_scene => {
                pack_attr_slot().map_or(TrackSlot::None, TrackSlot::AttrRawVal)
            }
            _ => TrackSlot::None,
        },
        ClassKind::Weapon => match prop {
            _ if track_scene && is_attr_len => TrackSlot::AttrLen(attr_list_id),
            "m_iWorldModelIndex" => TrackSlot::WorldModelIndex,
            "m_nModelIndex" => TrackSlot::ModelIndex,
            "m_hOwnerEntity" | "m_hOwner" => TrackSlot::OwnerEntity,
            "m_iItemDefinitionIndex" if track_scene => TrackSlot::ItemDefIndex,
            "m_iItemIDLow" if track_scene => TrackSlot::ItemIdLow,
            "m_iItemIDHigh" if track_scene => TrackSlot::ItemIdHigh,
            "m_iClip1" if track_scene => TrackSlot::WeaponClip1,
            "m_iPrimaryAmmoType" if track_scene => TrackSlot::PrimaryAmmoType,
            "m_iPipebombCount" if track_scene => TrackSlot::PipebombCount,
            "m_flChargeBeginTime" if track_scene => TrackSlot::ChargeBeginTime,
            "m_flChargedDamage" if track_scene => TrackSlot::SniperChargedDmg,
            "m_iWeaponState" if track_scene => TrackSlot::WeaponState,
            "m_bCritFire" if track_scene => TrackSlot::WeaponCritFire,
            "m_nMuzzleFlashParity" if track_scene => TrackSlot::MuzzleFlashParity,
            "m_iAttributeDefinitionIndex" if track_scene => {
                pack_attr_slot().map_or(TrackSlot::None, TrackSlot::AttrDefIndex)
            }
            "m_iRawValue32" if track_scene => {
                pack_attr_slot().map_or(TrackSlot::None, TrackSlot::AttrRawVal)
            }
            _ => TrackSlot::None,
        },
        ClassKind::FlameManager => match prop {
            "m_bIsFiring" => TrackSlot::FlameIsFiring,
            "m_hAttacker" => TrackSlot::FlameAttacker,
            "m_hWeapon" => TrackSlot::FlameWeapon,
            _ => TrackSlot::None,
        },
        ClassKind::Projectile => match (prop, ty) {
            ("m_vecOrigin", SendPropType::Vector) => TrackSlot::OriginVec3,
            ("m_vecOrigin", SendPropType::VectorXy) => TrackSlot::OriginXY,
            ("m_vecOrigin[2]", SendPropType::Float) => TrackSlot::OriginZ,
            ("m_vInitialVelocity" | "m_vecInitialVelocity", SendPropType::Vector) => {
                TrackSlot::InitialVel
            }
            ("m_hOwnerEntity" | "m_hThrower" | "m_hLauncher", _) => TrackSlot::OwnerEntity,
            ("m_bCritical", _) => TrackSlot::Critical,
            ("m_iDeflected", _) => TrackSlot::Deflected,
            ("m_nRenderMode", _) => TrackSlot::RenderMode,
            ("m_fEffects", _) => TrackSlot::Effects,
            ("m_nModelIndex", _) => TrackSlot::ModelIndex,
            ("m_angRotation", SendPropType::Vector) => TrackSlot::Angles,
            ("m_iTeamNum", _) => TrackSlot::TeamNum,
            ("m_flSimulationTime", _) if track_scene => TrackSlot::SimTime,
            _ => TrackSlot::None,
        },
        ClassKind::DynamicProp => match (table, prop, ty) {
            (_, "m_vecOrigin", SendPropType::Vector) => TrackSlot::OriginVec3,
            (_, "m_vecOrigin", SendPropType::VectorXy) => TrackSlot::OriginXY,
            (_, "m_vecOrigin[2]", SendPropType::Float) => TrackSlot::OriginZ,
            (_, "m_angRotation", SendPropType::Vector) => TrackSlot::Angles,
            (_, "m_nModelIndex", _) => TrackSlot::ModelIndex,
            ("m_nModelIndexOverrides", "000", _) => TrackSlot::ModelIndexOverride0,
            (_, "m_nSkin", _) => TrackSlot::Skin,
            (_, "m_nBody", _) => TrackSlot::Body,
            (_, "m_flModelScale", _) => TrackSlot::ModelScale,
            (_, "m_nRenderMode", _) => TrackSlot::RenderMode,
            (_, "m_fEffects", _) => TrackSlot::Effects,
            (_, "moveparent", _) => TrackSlot::MoveParent,
            (_, "m_bCarried", _) => TrackSlot::Carried,
            (_, "m_iTeamNum", _) => TrackSlot::TeamNum,
            (_, "m_iHealth", _) => TrackSlot::Health,
            (_, "m_iMaxHealth", _) => TrackSlot::MaxHealth,
            (_, "m_flPercentageConstructed", _) => TrackSlot::ObjConstructed,
            (_, "m_iUpgradeLevel", _) => TrackSlot::ObjUpgradeLevel,
            (_, "m_iAmmoShells", _) => TrackSlot::ObjAmmoShells,
            (_, "m_iAmmoRockets", _) => TrackSlot::ObjAmmoRockets,
            (_, "m_iKills", _) => TrackSlot::ObjKills,
            (_, "m_bHasSapper", _) => TrackSlot::ObjHasSapper,
            (_, "m_bBuilding", _) => TrackSlot::ObjIsBuilding,
            (_, "m_iObjectMode", _) => TrackSlot::ObjMode,
            (_, "m_hBuilder", _) => TrackSlot::ObjBuilder,
            (_, "m_flRechargeTime", _) => TrackSlot::ObjTeleCharge,
            (_, "m_iTimesUsed", _) => TrackSlot::ObjTeleTimesUsed,
            (_, "m_iAmmoMetal", _) => TrackSlot::ObjDispMetal,
            (_, "m_nFlagStatus", _) => TrackSlot::FlagStatus,
            (_, "m_iItemDefinitionIndex", _) => TrackSlot::ItemDefIndex,
            (_, "m_hOwnerEntity" | "m_hOwner", _) => TrackSlot::OwnerEntity,
            ("DT_BaseAnimating", "m_nSequence", _) => TrackSlot::Sequence,
            ("DT_BaseAnimating", "m_flPlaybackRate", _) => TrackSlot::PlaybackRate,
            ("DT_BaseAnimating", "m_bClientSideAnimation", _) => TrackSlot::ClientSideAnim,
            ("DT_BaseAnimating", "m_nNewSequenceParity", _) => TrackSlot::NewSeqParity,
            ("DT_ServerAnimationData", "m_flCycle", _) => TrackSlot::ServerCycle,
            ("m_flPoseParameter", p, SendPropType::Float) => match p.parse::<u8>() {
                Ok(i) if i < 4 => TrackSlot::PoseParam(i),
                _ => TrackSlot::None,
            },
            ("_LPT_m_AnimOverlay_15", "lengthprop15", _) => TrackSlot::OverlayLen,
            ("DT_Animationlayer", p, _) => match parent_prop.parse::<u8>() {
                Ok(slot) if slot < 4 => match p {
                    "m_nSequence" => TrackSlot::OverlaySeq(slot),
                    "m_flCycle" => TrackSlot::OverlayCycle(slot),
                    "m_flWeight" => TrackSlot::OverlayWeight(slot),
                    "m_nOrder" => TrackSlot::OverlayOrder(slot),
                    _ => TrackSlot::None,
                },
                _ => TrackSlot::None,
            },
            _ => TrackSlot::None,
        },
        ClassKind::ObjectiveResource => match (table, prop) {
            (_, "m_iNumControlPoints") => TrackSlot::ObjNumControlPoints,
            ("m_iOwner", p) => match p.parse::<u8>() {
                Ok(i) if i < 8 => TrackSlot::ObjCpOwner(i),
                _ => TrackSlot::None,
            },
            ("m_iCappingTeam", p) => match p.parse::<u8>() {
                Ok(i) if i < 8 => TrackSlot::ObjCpCappingTeam(i),
                _ => TrackSlot::None,
            },
            ("m_bCPLocked", p) => match p.parse::<u8>() {
                Ok(i) if i < 8 => TrackSlot::ObjCpLocked(i),
                _ => TrackSlot::None,
            },
            ("m_bCPIsVisible", p) => match p.parse::<u8>() {
                Ok(i) if i < 8 => TrackSlot::ObjCpVisible(i),
                _ => TrackSlot::None,
            },
            ("m_bInMiniRound", p) => match p.parse::<u8>() {
                Ok(i) if i < 8 => TrackSlot::ObjCpInMiniRound(i),
                _ => TrackSlot::None,
            },
            ("m_flPathDistance", p) => match p.parse::<u8>() {
                Ok(i) if i < 8 => TrackSlot::ObjCpPathDistance(i),
                _ => TrackSlot::None,
            },
            ("m_flLazyCapPerc", p) => match p.parse::<u8>() {
                Ok(i) if i < 8 => TrackSlot::ObjCpLazyCapPerc(i),
                _ => TrackSlot::None,
            },
            ("m_bBlocked", p) => match p.parse::<u8>() {
                Ok(i) if i < 8 => TrackSlot::ObjCpBlocked(i),
                _ => TrackSlot::None,
            },
            ("m_iNumTeamMembers", p) => match p.parse::<u16>() {
                Ok(i) if (16..32).contains(&i) => TrackSlot::ObjCpTeamMembers(i as u8),
                _ => TrackSlot::None,
            },
            ("m_iTeamIcons", p) => match p.parse::<u16>() {
                Ok(i) if i < 8 || (16..32).contains(&i) => TrackSlot::ObjCpTeamIcon(i as u8),
                _ => TrackSlot::None,
            },
            ("m_iTeamOverlays", p) => match p.parse::<u16>() {
                Ok(i) if i < 8 || (16..32).contains(&i) => TrackSlot::ObjCpTeamOverlay(i as u8),
                _ => TrackSlot::None,
            },
            ("m_flUnlockTimes", p) => match p.parse::<u8>() {
                Ok(i) if i < 8 => TrackSlot::ObjCpUnlockTime(i),
                _ => TrackSlot::None,
            },
            ("m_flCPTimerTimes", p) => match p.parse::<u8>() {
                Ok(i) if i < 8 => TrackSlot::ObjCpTimerTime(i),
                _ => TrackSlot::None,
            },
            (_, "m_pszCapLayoutInHUD") => TrackSlot::ObjCapLayoutInHud,
            (_, "m_flCustomPositionX") => TrackSlot::ObjCustomPosX,
            (_, "m_flCustomPositionY") => TrackSlot::ObjCustomPosY,
            ("m_bTeamCanCap", p) => match p.parse::<u16>() {
                Ok(i) if (16..32).contains(&i) => TrackSlot::ObjTeamCanCap(i as u8),
                _ => TrackSlot::None,
            },
            ("m_iPreviousPoints", p) => match p.parse::<u16>() {
                Ok(i) if (48..96).contains(&i) => TrackSlot::ObjPrevPoint(i as u8),
                _ => TrackSlot::None,
            },
            _ => TrackSlot::None,
        },
        ClassKind::PlayerResource if track_scene => match (table, prop) {
            ("m_bConnected", p) => match p.parse::<u8>() {
                Ok(i) if i < 34 => TrackSlot::PrConnected(i),
                _ => TrackSlot::None,
            },
            ("m_iTeam", p) => match p.parse::<u8>() {
                Ok(i) if i < 34 => TrackSlot::PrTeam(i),
                _ => TrackSlot::None,
            },
            ("m_bAlive", p) => match p.parse::<u8>() {
                Ok(i) if i < 34 => TrackSlot::PrAlive(i),
                _ => TrackSlot::None,
            },
            ("m_iPlayerClass", p) => match p.parse::<u8>() {
                Ok(i) if i < 34 => TrackSlot::PrClass(i),
                _ => TrackSlot::None,
            },
            ("m_iHealth", p) => match p.parse::<u8>() {
                Ok(i) if i < 34 => TrackSlot::PrHealth(i),
                _ => TrackSlot::None,
            },
            ("m_iMaxHealth", p) => match p.parse::<u8>() {
                Ok(i) if i < 34 => TrackSlot::PrMaxHealth(i),
                _ => TrackSlot::None,
            },
            ("m_flNextRespawnTime", p) => match p.parse::<u8>() {
                Ok(i) if i < 34 => TrackSlot::PrRespawnTime(i),
                _ => TrackSlot::None,
            },
            ("m_iTotalScore", p) => match p.parse::<u8>() {
                Ok(i) if i < 34 => TrackSlot::PrScore(i),
                _ => TrackSlot::None,
            },
            ("m_iStreaks", p) => match p.parse::<u16>() {
                Ok(i) if i % 4 == 0 && (i / 4) < 34 => TrackSlot::PrStreaks((i / 4) as u8),
                _ => TrackSlot::None,
            },
            _ => TrackSlot::None,
        },
        ClassKind::Team => match prop {
            "m_iTeamNum" => TrackSlot::TeamNum,
            "m_iScore" => TrackSlot::TeamScore,
            _ => TrackSlot::None,
        },
        ClassKind::RoundTimer => match prop {
            "m_flTimerEndTime" => TrackSlot::TimerEndTime,
            "m_flTimeRemaining" => TrackSlot::TimerRemaining,
            "m_nTimerMaxLength" => TrackSlot::TimerMaxLength,
            "m_bTimerPaused" => TrackSlot::TimerPaused,
            "m_bIsDisabled" => TrackSlot::TimerIsDisabled,
            "m_bInSetup" => TrackSlot::TimerInSetup,
            "m_bShowInHUD" => TrackSlot::TimerShowInHud,
            "m_nState" => TrackSlot::TimerState,
            _ => TrackSlot::None,
        },
        ClassKind::TrainWatcher => match prop {
            "m_flTotalProgress" => TrackSlot::TrainProgress,
            "m_iTrainSpeedLevel" => TrackSlot::TrainSpeedLevel,
            "m_nNumCappers" => TrackSlot::TrainNumCappers,
            "m_flRecedeTime" => TrackSlot::TrainRecedeTime,
            "m_hGlowEnt" => TrackSlot::TrainGlowEnt,
            "m_iTeamNum" => TrackSlot::TeamNum,
            _ => TrackSlot::None,
        },
        ClassKind::GameRules => match prop {
            "m_bPlayingKoth" => TrackSlot::GrPlayingKoth,
            "m_hRedKothTimer" => TrackSlot::GrRedKothTimer,
            "m_hBlueKothTimer" => TrackSlot::GrBlueKothTimer,
            "m_bInSetup" => TrackSlot::GrInSetup,
            "m_bInOvertime" => TrackSlot::GrInOvertime,
            "m_iRoundState" => TrackSlot::GrRoundState,
            "m_nMatchGroupType" => TrackSlot::GrMatchGroupType,
            "m_flMapResetTime" => TrackSlot::GrMapResetTime,
            _ => TrackSlot::None,
        },
        ClassKind::Wearable => match prop {
            _ if is_attr_len => TrackSlot::AttrLen(attr_list_id),
            "m_nModelIndex" => TrackSlot::ModelIndex,
            "m_nSkin" => TrackSlot::Skin,
            "m_nBody" => TrackSlot::Body,
            "m_fEffects" => TrackSlot::Effects,
            "m_hOwnerEntity" | "m_hOwner" => TrackSlot::OwnerEntity,
            "moveparent" => TrackSlot::MoveParent,
            "m_iTeamNum" => TrackSlot::TeamNum,
            "m_bDisguiseWearable" => TrackSlot::DisguiseWearable,
            "m_hWeaponAssociatedWith" => TrackSlot::WeaponAssociatedWith,
            "m_iItemDefinitionIndex" => TrackSlot::ItemDefIndex,
            "m_iAttributeDefinitionIndex" => {
                pack_attr_slot().map_or(TrackSlot::None, TrackSlot::AttrDefIndex)
            }
            "m_iRawValue32" => pack_attr_slot().map_or(TrackSlot::None, TrackSlot::AttrRawVal),
            _ => TrackSlot::None,
        },
        ClassKind::ViewModel => match prop {
            "m_nModelIndex" => TrackSlot::ModelIndex,
            "m_nSkin" => TrackSlot::Skin,
            "m_nSequence" => TrackSlot::Sequence,
            "m_flPlaybackRate" => TrackSlot::PlaybackRate,
            "m_fEffects" => TrackSlot::Effects,
            "m_nNewSequenceParity" => TrackSlot::NewSeqParity,
            "m_nAnimationParity" => TrackSlot::AnimParity,
            "m_nMuzzleFlashParity" => TrackSlot::MuzzleFlashParity,
            "m_nViewModelIndex" => TrackSlot::ViewModelIndex,
            "m_hWeapon" => TrackSlot::ViewModelWeapon,
            "m_hOwner" | "m_hOwnerEntity" => TrackSlot::OwnerEntity,
            _ => TrackSlot::None,
        },
        ClassKind::WearableVm => match prop {
            "m_nModelIndex" => TrackSlot::ModelIndex,
            "m_nSkin" => TrackSlot::Skin,
            "m_fEffects" => TrackSlot::Effects,
            "m_hOwnerEntity" | "m_hOwner" => TrackSlot::OwnerEntity,
            "moveparent" => TrackSlot::MoveParent,
            _ => TrackSlot::None,
        },
        ClassKind::TempAnimEvent => match prop {
            "m_hPlayer" => TrackSlot::TePlayer,
            "m_iEvent" => TrackSlot::TeEvent,
            "m_nData" => TrackSlot::TeData,
            _ => TrackSlot::None,
        },
        ClassKind::TempFireBullets => match prop {
            "m_vecOrigin" => TrackSlot::TeOriginVec,
            "m_vecAngles[0]" => TrackSlot::TeAnglePitch,
            "m_vecAngles[1]" => TrackSlot::TeAngleYaw,
            "m_iPlayer" => TrackSlot::TePlayer,
            "m_iWeaponID" => TrackSlot::TeWeaponId,
            "m_iMode" => TrackSlot::TeMode,
            "m_iSeed" => TrackSlot::TeSeed,
            "m_flSpread" => TrackSlot::TeSpread,
            "m_bCritical" => TrackSlot::TeCritical,
            _ => TrackSlot::None,
        },
        ClassKind::TempExplosion => match prop {
            "m_vecOrigin[0]" => TrackSlot::TeOriginX,
            "m_vecOrigin[1]" => TrackSlot::TeOriginY,
            "m_vecOrigin[2]" => TrackSlot::TeOriginZ,
            "m_vecNormal" => TrackSlot::TeNormal,
            "m_iWeaponID" => TrackSlot::TeWeaponId,
            "entindex" => TrackSlot::TeEntIndex,
            "m_iCustomParticleIndex" => TrackSlot::TeCustomParticle,
            "m_nDefID" => TrackSlot::TeDefId,
            "m_nSound" => TrackSlot::TeSound,
            _ => TrackSlot::None,
        },
        ClassKind::TempBlood => match prop {
            "m_vecOrigin[0]" => TrackSlot::TeOriginX,
            "m_vecOrigin[1]" => TrackSlot::TeOriginY,
            "m_vecOrigin[2]" => TrackSlot::TeOriginZ,
            "m_vecNormal" => TrackSlot::TeNormal,
            "entindex" => TrackSlot::TeEntIndex,
            _ => TrackSlot::None,
        },
        ClassKind::Ragdoll => match prop {
            "m_vecRagdollOrigin" => TrackSlot::RagdollOrigin,
            "m_vecForce" => TrackSlot::RagdollForce,
            "m_vecRagdollVelocity" => TrackSlot::RagdollVel,
            "m_iPlayerIndex" => TrackSlot::RagdollPlayer,
            "m_hPlayer" => TrackSlot::RagdollPlayerHandle,
            "m_nForceBone" => TrackSlot::RagdollForceBone,
            "m_bOnGround" => TrackSlot::RagdollOnGround,
            "m_iDamageCustom" => TrackSlot::RagdollDamageCustom,
            "m_flHeadScale" => TrackSlot::RagdollHeadScale,
            "m_flHandScale" => TrackSlot::RagdollHandScale,
            "m_iTeam" => TrackSlot::TeamNum,
            "m_iClass" => TrackSlot::PlayerClass,
            "m_bGib" => TrackSlot::RagdollGib,
            "m_bBurning" => TrackSlot::RagdollBurning,
            "m_bGoldRagdoll" => TrackSlot::RagdollGold,
            "m_bIceRagdoll" => TrackSlot::RagdollIce,
            "m_bCloaked" => TrackSlot::RagdollCloaked,
            "m_bBecomeAsh" => TrackSlot::RagdollBecomeAsh,
            _ => TrackSlot::None,
        },
        ClassKind::TempParticleEffect => match prop {
            "m_vecOrigin[0]" => TrackSlot::TeOriginX,
            "m_vecOrigin[1]" => TrackSlot::TeOriginY,
            "m_vecOrigin[2]" => TrackSlot::TeOriginZ,
            "m_vecStart[0]" => TrackSlot::TeStartX,
            "m_vecStart[1]" => TrackSlot::TeStartY,
            "m_vecStart[2]" => TrackSlot::TeStartZ,
            "m_vecAngles" => TrackSlot::TeAngles,
            "m_iParticleSystemIndex" => TrackSlot::TeParticleIndex,
            "entindex" => TrackSlot::TeEntIndex,
            "m_iAttachType" => TrackSlot::TeAttachType,
            "m_bControlPoint1" => TrackSlot::TeCp1Flag,
            "m_ControlPoint1.m_vecOffset[0]" => TrackSlot::TeCp1X,
            "m_ControlPoint1.m_vecOffset[1]" => TrackSlot::TeCp1Y,
            "m_ControlPoint1.m_vecOffset[2]" => TrackSlot::TeCp1Z,
            _ => TrackSlot::None,
        },
        _ => TrackSlot::None,
    }
}

/// Exact replication of Valve's `CSendTablePrecalc::BuildHierarchy` +
/// `SendTable_SortByChangesOften` in-place swap sort.
/// Zero-allocation exclude probing (`FxHashSet<(&str, &str)>` borrowing `tables`) and
/// reusable `flat` scratch buffer.
fn flatten_send_table<'a>(
    tables: &'a FxHashMap<String, RawSendTable>,
    root_dt: &str,
    kind: ClassKind,
    track_scene: bool,
    excludes: &mut FxHashSet<(&'a str, &'a str)>,
    flat: &mut Vec<(u32, CompiledProp)>,
) -> Result<Vec<CompiledProp>, DemoError> {
    excludes.clear();
    collect_excludes(tables, root_dt, excludes);

    flat.clear();
    gather_props(tables, root_dt, "", excludes, kind, 0, track_scene, flat)?;

    // Exact Valve `SendTable_SortByChangesOften`:
    // Moves `SPROP_CHANGES_OFTEN` props to front using pairwise swaps (NOT stable sort!).
    let mut start = 0usize;
    for i in 0..flat.len() {
        if (flat[i].0 & SPROP_CHANGES_OFTEN) != 0 {
            if i != start {
                flat.swap(i, start);
            }
            start += 1;
        }
    }

    Ok(flat.drain(..).map(|(_, p)| p).collect())
}

fn collect_excludes<'a>(
    tables: &'a FxHashMap<String, RawSendTable>,
    dt_name: &str,
    excludes: &mut FxHashSet<(&'a str, &'a str)>,
) {
    let Some(table) = tables.get(dt_name) else {
        return;
    };
    for prop in &table.props {
        if (prop.flags & SPROP_EXCLUDE) != 0 {
            excludes.insert((prop.exclude_or_dt_name.as_str(), prop.name.as_str()));
        } else if prop.ty == SendPropType::DataTable {
            collect_excludes(tables, &prop.exclude_or_dt_name, excludes);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn gather_props<'a>(
    tables: &'a FxHashMap<String, RawSendTable>,
    dt_name: &str,
    parent_prop: &str,
    excludes: &FxHashSet<(&'a str, &'a str)>,
    kind: ClassKind,
    attr_list_id: u8,
    track_scene: bool,
    out: &mut Vec<(u32, CompiledProp)>,
) -> Result<(), DemoError> {
    let mut tmp = Vec::new();
    gather_props_iterate(
        tables,
        dt_name,
        parent_prop,
        excludes,
        kind,
        attr_list_id,
        track_scene,
        &mut tmp,
        out,
    )?;
    out.extend(tmp);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn gather_props_iterate<'a>(
    tables: &'a FxHashMap<String, RawSendTable>,
    dt_name: &str,
    parent_prop: &str,
    excludes: &FxHashSet<(&'a str, &'a str)>,
    kind: ClassKind,
    attr_list_id: u8,
    track_scene: bool,
    tmp: &mut Vec<(u32, CompiledProp)>,
    out: &mut Vec<(u32, CompiledProp)>,
) -> Result<(), DemoError> {
    let Some(table) = tables.get(dt_name) else {
        return Ok(());
    };
    let table_name = table.name.as_str();
    for (idx, prop) in table.props.iter().enumerate() {
        if (prop.flags & (SPROP_INSIDEARRAY | SPROP_EXCLUDE)) != 0 {
            continue;
        }
        if !excludes.is_empty() && excludes.contains(&(table_name, prop.name.as_str())) {
            continue;
        }
        if prop.ty == SendPropType::DataTable {
            let child_attr_list = if prop.name == "m_NetworkedDynamicAttributesForDemos" {
                1
            } else {
                attr_list_id
            };
            if (prop.flags & SPROP_COLLAPSIBLE) != 0 {
                gather_props_iterate(
                    tables,
                    &prop.exclude_or_dt_name,
                    parent_prop,
                    excludes,
                    kind,
                    child_attr_list,
                    track_scene,
                    tmp,
                    out,
                )?;
            } else {
                gather_props(
                    tables,
                    &prop.exclude_or_dt_name,
                    &prop.name,
                    excludes,
                    kind,
                    child_attr_list,
                    track_scene,
                    out,
                )?;
            }
        } else {
            let arr_elem = if prop.ty == SendPropType::Array && idx > 0 {
                Some(&table.props[idx - 1])
            } else {
                None
            };
            let decoder = PropDecoder::from_raw(prop, arr_elem)?;
            let track = classify_track_slot(
                kind,
                parent_prop,
                table_name,
                &prop.name,
                prop.ty,
                attr_list_id,
                track_scene,
            );
            tmp.push((prop.flags, CompiledProp { decoder, track }));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::MuzzleFlashStyle;

    #[test]
    fn muzzle_style_classification_matches_tf2_weapons() {
        // Hitscan & explosive launchers with real front muzzle flashes
        assert_eq!(MuzzleFlashStyle::from_class_name("CTFScatterGun"), MuzzleFlashStyle::Scattergun);
        assert_eq!(MuzzleFlashStyle::from_class_name("CTFShotgun_Soldier"), MuzzleFlashStyle::Shotgun);
        assert_eq!(MuzzleFlashStyle::from_class_name("CTFPistol_Scout"), MuzzleFlashStyle::Pistol);
        assert_eq!(MuzzleFlashStyle::from_class_name("CTFSMG"), MuzzleFlashStyle::Smg);
        assert_eq!(MuzzleFlashStyle::from_class_name("CTFSniperRifle"), MuzzleFlashStyle::SniperRifle);
        assert_eq!(MuzzleFlashStyle::from_class_name("CTFRevolver"), MuzzleFlashStyle::Revolver);
        assert_eq!(MuzzleFlashStyle::from_class_name("CTFMinigun"), MuzzleFlashStyle::Minigun);
        assert_eq!(MuzzleFlashStyle::from_class_name("CTFGrenadeLauncher"), MuzzleFlashStyle::GrenadeLauncher);
        assert_eq!(MuzzleFlashStyle::from_class_name("CTFPipebombLauncher"), MuzzleFlashStyle::PipeLauncher);
        assert_eq!(MuzzleFlashStyle::from_class_name("CTFFlareGun"), MuzzleFlashStyle::FlareGun);

        // Weapons that NEVER produce a front muzzle flash in TF2
        for cls in [
            "CTFRocketLauncher",
            "CTFRocketLauncher_DirectHit",
            "CTFRocketLauncher_AirStrike",
            "CTFFlameThrower",
            "CWeaponMedigun",
            "CTFCompoundBow",
            "CTFCrossbow",
            "CTFShotgun_Building_Rescue",
            "CTFJar",
            "CTFJarMilk",
            "CTFBat",
            "CTFKukri",
            "CTFKnife",
        ] {
            assert_eq!(
                MuzzleFlashStyle::from_class_name(cls),
                MuzzleFlashStyle::None,
                "{cls} must not produce a muzzle flash"
            );
        }

        // TF_WEAPON_* IDs from CTEFireBullets (`tf_shareddefs.h`)
        assert_eq!(MuzzleFlashStyle::from_tf_weapon_id(15), MuzzleFlashStyle::Shotgun);
        assert_eq!(MuzzleFlashStyle::from_tf_weapon_id(16), MuzzleFlashStyle::Scattergun);
        assert_eq!(MuzzleFlashStyle::from_tf_weapon_id(17), MuzzleFlashStyle::SniperRifle);
        assert_eq!(MuzzleFlashStyle::from_tf_weapon_id(18), MuzzleFlashStyle::Minigun);
        assert_eq!(MuzzleFlashStyle::from_tf_weapon_id(22), MuzzleFlashStyle::None); // RocketLauncher
    }

    #[test]
    fn bullet_tracer_style_matches_tf2_ctx_scripts() {
        use super::BulletTracerStyle;

        assert_eq!(BulletTracerStyle::from_class_name("CTFScatterGun"), BulletTracerStyle::Scattergun);
        assert_eq!(BulletTracerStyle::from_class_name("CTFShotgun_Soldier"), BulletTracerStyle::Shotgun);
        assert_eq!(BulletTracerStyle::from_class_name("CTFHandgunScoutPrimary"), BulletTracerStyle::Shortstop);
        assert_eq!(BulletTracerStyle::from_class_name("CTFPistol_Scout"), BulletTracerStyle::Pistol);
        assert_eq!(BulletTracerStyle::from_class_name("CTFSMG"), BulletTracerStyle::SmgRevolver);
        assert_eq!(BulletTracerStyle::from_class_name("CTFRevolver"), BulletTracerStyle::SmgRevolver);
        assert_eq!(BulletTracerStyle::from_class_name("CTFMinigun"), BulletTracerStyle::Minigun);

        // Stock Sniper Rifles & projectiles have NO standard bullet tracer in live TF2!
        for cls in [
            "CTFSniperRifle",
            "CTFSniperRifleDecap",
            "CTFSniperRifleClassic",
            "CTFRocketLauncher",
            "CTFGrenadeLauncher",
            "CTFPipebombLauncher",
            "CTFFlameThrower",
            "CTFFlareGun",
            "CTFSyringeGun",
            "CWeaponMedigun",
            "CTFCompoundBow",
            "CTFCrossbow",
            "CTFKnife",
        ] {
            assert_eq!(BulletTracerStyle::from_class_name(cls), BulletTracerStyle::None, "{cls}");
        }

        // Valve firing params `(bullets_per_shot, spread, tracer_freq)`
        assert_eq!(BulletTracerStyle::Minigun.firing_params(), (4, 0.08, 4));
        assert_eq!(BulletTracerStyle::Scattergun.firing_params(), (10, 0.0675, 2));
        assert_eq!(BulletTracerStyle::Shortstop.firing_params(), (4, 0.04, 2));
        assert_eq!(BulletTracerStyle::Pistol.firing_params(), (1, 0.04, 2));

        assert_eq!(
            BulletTracerStyle::Scattergun.pcf_system_name(3, true),
            Some("bullet_scattergun_tracer01_blue_crit")
        );
        assert_eq!(
            BulletTracerStyle::Minigun.pcf_system_name(2, false),
            Some("bullet_tracer01_red")
        );
        assert_eq!(BulletTracerStyle::from_tf_weapon_id(17), BulletTracerStyle::None); // Sniper
        assert_eq!(BulletTracerStyle::from_tf_weapon_id(71), BulletTracerStyle::Shortstop);
    }
}
