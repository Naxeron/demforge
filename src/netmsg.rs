//! Source Engine Protocol 24 (TF2) net-message framing inside `dem_signon` and `dem_packet`.
//!
//! Every variable-length message returns a zero-copy `BitReader<'a>` sub-view
//! while immediately advancing the outer packet reader past the payload. That
//! gives us O(1) skipping of `svc_PacketEntities` / `svc_Sounds` / `svc_TempEntities`
//! in fast-scan mode AND guarantees packet alignment never drifts.

use crate::bitreader::{BitError, BitReader};
use crate::demo::DemoError;

pub const NET_MESSAGE_BITS: usize = 6;
pub const MAX_EDICT_BITS: usize = 11;

#[derive(Debug, Clone)]
pub struct ServerInfo {
    pub protocol: u16,
    pub server_count: i32,
    pub is_hltv: bool,
    pub is_dedicated: bool,
    pub client_crc: i32,
    pub max_classes: u16,
    pub map_md5: [u8; 16],
    pub player_slot: u8,
    pub max_clients: u8,
    pub tick_interval: f32,
    pub os: u8,
    pub game_dir: String,
    pub map_name: String,
    pub sky_name: String,
    pub host_name: String,
    pub is_replay: bool,
}

pub enum NetMessage<'a> {
    Nop,
    Disconnect(String),
    File {
        transfer_id: u32,
        filename: String,
        is_request: bool,
    },
    Tick {
        tick: i32,
        host_frame_time: u16,
        host_frame_time_std_dev: u16,
    },
    StringCmd(String),
    SetConVar(Vec<(String, String)>),
    SignonState {
        state: u8,
        spawn_count: i32,
    },
    Print(String),
    ServerInfo(Box<ServerInfo>),
    SendTable {
        needs_decoder: bool,
        data: BitReader<'a>,
    },
    ClassInfo {
        num_classes: u16,
        create_on_client: bool,
    },
    SetPause(bool),
    CreateStringTable {
        name: String,
        max_entries: u16,
        num_entries: u32,
        user_data_fixed_size: bool,
        user_data_size: u16,
        user_data_size_bits: u8,
        is_compressed: bool,
        data: BitReader<'a>,
    },
    UpdateStringTable {
        table_id: u8,
        changed_entries: u16,
        data: BitReader<'a>,
    },
    VoiceInit {
        codec: String,
        quality: u8,
        sample_rate: Option<u32>,
    },
    VoiceData {
        client: u8,
        proximity: u8,
        data: BitReader<'a>,
    },
    Sounds {
        reliable: bool,
        num_sounds: u8,
        data: BitReader<'a>,
    },
    SetView {
        entity_index: u16,
    },
    FixAngle {
        relative: bool,
        angles: [u16; 3],
    },
    CrosshairAngle {
        angles: [u16; 3],
    },
    BspDecal {
        pos: [f32; 3],
        decal_texture_index: u16,
        entity_index: Option<u16>,
        model_index: Option<u16>,
        low_priority: bool,
    },
    UserMessage {
        msg_type: u8,
        data: BitReader<'a>,
    },
    EntityMessage {
        entity_index: u16,
        class_id: u16,
        data: BitReader<'a>,
    },
    GameEvent {
        data: BitReader<'a>,
    },
    PacketEntities {
        max_entries: u16,
        is_delta: bool,
        delta_from: i32,
        baseline: u8,
        updated_entries: u16,
        update_baseline: bool,
        data: BitReader<'a>,
    },
    TempEntities {
        num_entries: u8,
        data: BitReader<'a>,
    },
    Prefetch {
        sound_index: u16,
    },
    Menu {
        menu_type: u16,
        data: BitReader<'a>,
    },
    GameEventList {
        num_events: u16,
        data: BitReader<'a>,
    },
    GetCvarValue {
        cookie: i32,
        cvar_name: String,
    },
    CmdKeyValues {
        data: BitReader<'a>,
    },
    SetPauseTimed {
        paused: bool,
        expire_time: f32,
    },
}

/// Bit count needed to represent `0..=max_entries` (matches Valve's `Q_log2(n) + 1`).
#[inline]
pub fn log2_plus_1(n: u32) -> usize {
    if n == 0 {
        1
    } else {
        (32 - n.leading_zeros()) as usize
    }
}

/// Parse the next net message from a `dem_signon` or `dem_packet` bitstream.
/// Returns `Ok(None)` when fewer than `NET_MESSAGE_BITS` trailing padding bits remain.
pub fn read_net_message<'a>(
    r: &mut BitReader<'a>,
    parse_strings: bool,
) -> Result<Option<NetMessage<'a>>, DemoError> {
    if r.bits_left() < NET_MESSAGE_BITS {
        return Ok(None);
    }
    let msg_id = r.read_u32(NET_MESSAGE_BITS)?;
    let msg = match msg_id {
        0 => NetMessage::Nop,
        1 => {
            let text = if parse_strings {
                r.read_cstring()?
            } else {
                r.skip_cstring()?;
                String::new()
            };
            NetMessage::Disconnect(text)
        }
        2 => {
            let transfer_id = r.read_u32(32)?;
            let filename = if parse_strings {
                r.read_cstring()?
            } else {
                r.skip_cstring()?;
                String::new()
            };
            let is_request = r.read_bit()?;
            NetMessage::File {
                transfer_id,
                filename,
                is_request,
            }
        }
        3 => {
            let tick = r.read_i32(32)?;
            let host_frame_time = r.read_u16()?;
            let host_frame_time_std_dev = r.read_u16()?;
            NetMessage::Tick {
                tick,
                host_frame_time,
                host_frame_time_std_dev,
            }
        }
        4 => {
            let cmd = if parse_strings {
                r.read_cstring()?
            } else {
                r.skip_cstring()?;
                String::new()
            };
            NetMessage::StringCmd(cmd)
        }
        5 => {
            let count = r.read_u8()? as usize;
            let mut vars = Vec::with_capacity(if parse_strings { count } else { 0 });
            for _ in 0..count {
                let k = r.read_cstring()?;
                if parse_strings
                    || k == "mp_timelimit"
                    || k == "mp_tournament"
                    || k == "mp_winlimit"
                    || k == "tf_attack_defend_map"
                {
                    let v = r.read_cstring()?;
                    vars.push((k, v));
                } else {
                    r.skip_cstring()?;
                }
            }
            NetMessage::SetConVar(vars)
        }
        6 => {
            let state = r.read_u8()?;
            let spawn_count = r.read_i32(32)?;
            NetMessage::SignonState { state, spawn_count }
        }
        7 => {
            let text = if parse_strings {
                r.read_cstring()?
            } else {
                r.skip_cstring()?;
                String::new()
            };
            NetMessage::Print(text)
        }
        8 => {
            let protocol = r.read_u16()?;
            let server_count = r.read_i32(32)?;
            let is_hltv = r.read_bit()?;
            let is_dedicated = r.read_bit()?;
            let client_crc = r.read_i32(32)?;
            let max_classes = r.read_u16()?;
            let mut map_md5 = [0u8; 16];
            if protocol >= 18 {
                r.read_bytes_into(&mut map_md5)?;
            } else {
                r.read_bytes_into(&mut map_md5[..4])?;
            }
            let player_slot = r.read_u8()?;
            let max_clients = r.read_u8()?;
            let tick_interval = r.read_f32()?;
            let os = r.read_u8()?;
            let game_dir = r.read_cstring()?;
            let map_name = r.read_cstring()?;
            let sky_name = r.read_cstring()?;
            let host_name = r.read_cstring()?;
            let is_replay = if protocol >= 16 { r.read_bit()? } else { false };
            NetMessage::ServerInfo(Box::new(ServerInfo {
                protocol,
                server_count,
                is_hltv,
                is_dedicated,
                client_crc,
                max_classes,
                map_md5,
                player_slot,
                max_clients,
                tick_interval,
                os,
                game_dir,
                map_name,
                sky_name,
                host_name,
                is_replay,
            }))
        }
        9 => {
            let needs_decoder = r.read_bit()?;
            let len_bits = r.read_u16()? as usize;
            let data = r.sub_reader(len_bits)?;
            NetMessage::SendTable {
                needs_decoder,
                data,
            }
        }
        10 => {
            let num_classes = r.read_u16()?;
            let create_on_client = r.read_bit()?;
            if !create_on_client {
                let class_bits = log2_plus_1(num_classes as u32);
                for _ in 0..num_classes {
                    let _class_id = r.read_u32(class_bits)?;
                    r.skip_cstring()?;
                    r.skip_cstring()?;
                }
            }
            NetMessage::ClassInfo {
                num_classes,
                create_on_client,
            }
        }
        11 => NetMessage::SetPause(r.read_bit()?),
        12 => {
            let name = r.read_cstring()?;
            let max_entries = r.read_u16()?;
            let entry_bits = log2_plus_1(max_entries as u32);
            let num_entries = r.read_u32(entry_bits)?;
            let length_bits = r.read_varint32()? as usize;
            let user_data_fixed_size = r.read_bit()?;
            let (user_data_size, user_data_size_bits) = if user_data_fixed_size {
                (r.read_u32(12)? as u16, r.read_u32(4)? as u8)
            } else {
                (0, 0)
            };
            let is_compressed = r.read_bit()?;
            let data = r.sub_reader(length_bits)?;
            NetMessage::CreateStringTable {
                name,
                max_entries,
                num_entries,
                user_data_fixed_size,
                user_data_size,
                user_data_size_bits,
                is_compressed,
                data,
            }
        }
        13 => {
            let table_id = r.read_u32(5)? as u8;
            let changed_entries = if r.read_bit()? { r.read_u16()? } else { 1 };
            let length_bits = r.read_u32(20)? as usize;
            let data = r.sub_reader(length_bits)?;
            NetMessage::UpdateStringTable {
                table_id,
                changed_entries,
                data,
            }
        }
        14 => {
            let codec = r.read_cstring()?;
            let quality = r.read_u8()?;
            let sample_rate = if quality == 255 {
                Some(r.read_u16()? as u32)
            } else {
                None
            };
            NetMessage::VoiceInit {
                codec,
                quality,
                sample_rate,
            }
        }
        15 => {
            let client = r.read_u8()?;
            let proximity = r.read_u8()?;
            let length_bits = r.read_u16()? as usize;
            let data = r.sub_reader(length_bits)?;
            NetMessage::VoiceData {
                client,
                proximity,
                data,
            }
        }
        17 => {
            let reliable = r.read_bit()?;
            let (num_sounds, length_bits) = if reliable {
                (1u8, r.read_u8()? as usize)
            } else {
                (r.read_u8()?, r.read_u16()? as usize)
            };
            let data = r.sub_reader(length_bits)?;
            NetMessage::Sounds {
                reliable,
                num_sounds,
                data,
            }
        }
        18 => NetMessage::SetView {
            entity_index: r.read_u32(MAX_EDICT_BITS)? as u16,
        },
        19 => {
            let relative = r.read_bit()?;
            let angles = [r.read_u16()?, r.read_u16()?, r.read_u16()?];
            NetMessage::FixAngle { relative, angles }
        }
        20 => NetMessage::CrosshairAngle {
            angles: [r.read_u16()?, r.read_u16()?, r.read_u16()?],
        },
        21 => {
            let pos = r.read_bit_vec3_coord()?;
            let decal_texture_index = r.read_u32(9)? as u16;
            let (entity_index, model_index) = if r.read_bit()? {
                (
                    Some(r.read_u32(MAX_EDICT_BITS)? as u16),
                    Some(r.read_u32(13)? as u16),
                )
            } else {
                (None, None)
            };
            let low_priority = r.read_bit()?;
            NetMessage::BspDecal {
                pos,
                decal_texture_index,
                entity_index,
                model_index,
                low_priority,
            }
        }
        23 => {
            let msg_type = r.read_u8()?;
            let length_bits = r.read_u32(11)? as usize;
            let data = r.sub_reader(length_bits)?;
            NetMessage::UserMessage { msg_type, data }
        }
        24 => {
            let entity_index = r.read_u32(MAX_EDICT_BITS)? as u16;
            let class_id = r.read_u32(9)? as u16;
            let length_bits = r.read_u32(11)? as usize;
            let data = r.sub_reader(length_bits)?;
            NetMessage::EntityMessage {
                entity_index,
                class_id,
                data,
            }
        }
        25 => {
            let length_bits = r.read_u32(11)? as usize;
            let data = r.sub_reader(length_bits)?;
            NetMessage::GameEvent { data }
        }
        26 => {
            let max_entries = r.read_u32(MAX_EDICT_BITS)? as u16;
            let is_delta = r.read_bit()?;
            let delta_from = if is_delta { r.read_i32(32)? } else { -1 };
            let baseline = r.read_u32(1)? as u8;
            let updated_entries = r.read_u32(MAX_EDICT_BITS)? as u16;
            let length_bits = r.read_u32(20)? as usize;
            let update_baseline = r.read_bit()?;
            let data = r.sub_reader(length_bits)?;
            NetMessage::PacketEntities {
                max_entries,
                is_delta,
                delta_from,
                baseline,
                updated_entries,
                update_baseline,
                data,
            }
        }
        27 => {
            let num_entries = r.read_u8()?;
            let length_bits = r.read_varint32()? as usize;
            let data = r.sub_reader(length_bits)?;
            NetMessage::TempEntities { num_entries, data }
        }
        28 => NetMessage::Prefetch {
            sound_index: r.read_u32(14)? as u16,
        },
        29 => {
            let menu_type = r.read_u16()?;
            let length_bytes = r.read_u16()? as usize;
            let data = r.sub_reader(length_bytes * 8)?;
            NetMessage::Menu { menu_type, data }
        }
        30 => {
            let num_events = r.read_u32(9)? as u16;
            let length_bits = r.read_u32(20)? as usize;
            let data = r.sub_reader(length_bits)?;
            NetMessage::GameEventList { num_events, data }
        }
        31 => {
            let cookie = r.read_i32(32)?;
            let cvar_name = if parse_strings {
                r.read_cstring()?
            } else {
                r.skip_cstring()?;
                String::new()
            };
            NetMessage::GetCvarValue { cookie, cvar_name }
        }
        32 => {
            let length_bytes = r.read_u32(32)? as usize;
            let data = r.sub_reader(length_bytes * 8)?;
            NetMessage::CmdKeyValues { data }
        }
        33 => {
            let paused = r.read_bit()?;
            let expire_time = r.read_f32()?;
            NetMessage::SetPauseTimed {
                paused,
                expire_time,
            }
        }
        other => {
            return Err(DemoError::Protocol(format!(
                "unknown net message id {other} at bit {} ({} bits left)",
                r.bit_pos() - NET_MESSAGE_BITS,
                r.bits_left()
            )));
        }
    };
    Ok(Some(msg))
}

/// Skip the next net message in ultra-fast mode (avoiding string allocations on
/// irrelevant messages while still returning `GameEvent`, `GameEventList`,
/// `CreateStringTable`, `UpdateStringTable`, `ServerInfo`, and optionally `PacketEntities`).
#[inline]
pub fn read_net_message_fast<'a>(r: &mut BitReader<'a>) -> Result<Option<NetMessage<'a>>, DemoError> {
    read_net_message(r, false)
}

#[allow(dead_code)]
fn _assert_bit_error_conversion(e: BitError) -> DemoError {
    DemoError::from(e)
}
