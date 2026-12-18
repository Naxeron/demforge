//! Zero-copy `HL2DEMO` container parser (TF2 demo protocol 3 / network protocol 24).

use crate::bitreader::{BitError, BitReader, PaddedBuf};
use std::fmt;

pub const DEMO_HEADER_LEN: usize = 1072;
pub const DEMO_MAGIC: &[u8; 8] = b"HL2DEMO\0";

#[derive(Debug, Clone)]
pub struct DemoHeader {
    pub demo_protocol: i32,
    pub network_protocol: i32,
    pub server_name: String,
    pub client_name: String,
    pub map_name: String,
    pub game_directory: String,
    pub playback_time: f32,
    pub playback_ticks: i32,
    pub playback_frames: i32,
    pub signon_length: i32,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct DemoCmdInfo {
    pub flags: i32,
    pub view_origin: [f32; 3],
    pub view_angles: [f32; 3],
    pub local_view_angles: [f32; 3],
    pub view_origin2: [f32; 3],
    pub view_angles2: [f32; 3],
    pub local_view_angles2: [f32; 3],
}

impl DemoCmdInfo {
    #[inline]
    pub fn active_origin(&self) -> [f32; 3] {
        if (self.flags & 1) != 0 {
            self.view_origin2
        } else {
            self.view_origin
        }
    }

    #[inline]
    pub fn active_view_angles(&self) -> [f32; 3] {
        if (self.flags & 2) != 0 {
            self.view_angles2
        } else {
            self.view_angles
        }
    }
}

/// Top-level demo frame yielded zero-copy from the container stream.
pub enum DemoFrame<'a> {
    /// Startup (`dem_signon = 1`) or normal (`dem_packet = 2`) network packet.
    Packet {
        is_signon: bool,
        tick: i32,
        cmd_info: DemoCmdInfo,
        in_seq: i32,
        out_seq: i32,
        payload: BitReader<'a>,
    },
    /// `dem_synctick = 3`
    SyncTick { tick: i32 },
    /// `dem_consolecmd = 4`
    ConsoleCmd { tick: i32, cmd: &'a [u8] },
    /// `dem_usercmd = 5`
    UserCmd {
        tick: i32,
        outgoing_seq: i32,
        payload: BitReader<'a>,
    },
    /// `dem_datatables = 6`
    DataTables { tick: i32, payload: BitReader<'a> },
    /// `dem_stop = 7`
    Stop { tick: i32 },
    /// `dem_stringtables = 8`
    StringTables { tick: i32, payload: BitReader<'a> },
}

#[derive(Debug)]
pub enum DemoError {
    Io(std::io::Error),
    Bit(BitError),
    TooShort(usize),
    InvalidMagic([u8; 8]),
    UnsupportedDemoProtocol(i32),
    UnknownFrameKind { kind: u8, offset: usize },
    TruncatedFrame { kind: u8, need: usize, left: usize },
    Protocol(String),
}

impl fmt::Display for DemoError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DemoError::Io(e) => write!(f, "I/O error: {e}"),
            DemoError::Bit(e) => write!(f, "bitstream error: {e}"),
            DemoError::TooShort(n) => write!(f, "demo too short ({n} bytes < {DEMO_HEADER_LEN})"),
            DemoError::InvalidMagic(m) => write!(f, "invalid demo magic: {m:?}"),
            DemoError::UnsupportedDemoProtocol(p) => write!(f, "unsupported demo protocol {p}"),
            DemoError::UnknownFrameKind { kind, offset } => {
                write!(f, "unknown demo frame type {kind} at byte offset {offset}")
            }
            DemoError::TruncatedFrame { kind, need, left } => {
                write!(f, "truncated demo frame {kind}: needed {need} bytes, {left} left")
            }
            DemoError::Protocol(msg) => write!(f, "protocol error: {msg}"),
        }
    }
}

impl std::error::Error for DemoError {}

impl From<std::io::Error> for DemoError {
    fn from(e: std::io::Error) -> Self {
        DemoError::Io(e)
    }
}

impl From<BitError> for DemoError {
    fn from(e: BitError) -> Self {
        DemoError::Bit(e)
    }
}

#[inline]
fn read_le_i32(bytes: &[u8], off: usize) -> i32 {
    i32::from_le_bytes(bytes[off..off + 4].try_into().unwrap())
}

#[inline]
fn read_le_f32(bytes: &[u8], off: usize) -> f32 {
    f32::from_le_bytes(bytes[off..off + 4].try_into().unwrap())
}

#[inline]
fn read_fixed_cstr(bytes: &[u8]) -> String {
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    String::from_utf8_lossy(&bytes[..end]).into_owned()
}

/// Parse the 1072-byte `HL2DEMO` header from a raw byte slice.
pub fn parse_header_bytes(b: &[u8]) -> Result<DemoHeader, DemoError> {
    if b.len() < DEMO_HEADER_LEN {
        return Err(DemoError::TooShort(b.len()));
    }
    let magic: [u8; 8] = b[0..8].try_into().unwrap();
    if &magic != DEMO_MAGIC {
        return Err(DemoError::InvalidMagic(magic));
    }
    let demo_protocol = read_le_i32(b, 8);
    if demo_protocol != 3 {
        return Err(DemoError::UnsupportedDemoProtocol(demo_protocol));
    }
    Ok(DemoHeader {
        demo_protocol,
        network_protocol: read_le_i32(b, 12),
        server_name: read_fixed_cstr(&b[16..276]),
        client_name: read_fixed_cstr(&b[276..536]),
        map_name: read_fixed_cstr(&b[536..796]),
        game_directory: read_fixed_cstr(&b[796..1056]),
        playback_time: read_le_f32(b, 1056),
        playback_ticks: read_le_i32(b, 1060),
        playback_frames: read_le_i32(b, 1064),
        signon_length: read_le_i32(b, 1068),
    })
}

/// Parse the 1072-byte `HL2DEMO` header.
pub fn parse_header(buf: &PaddedBuf) -> Result<DemoHeader, DemoError> {
    parse_header_bytes(buf.as_bytes())
}

/// Ultra-fast header peek reading only the first 1072 bytes of a `.dem` file.
pub fn peek_header_file(path: &std::path::Path) -> Result<DemoHeader, DemoError> {
    use std::io::Read;
    let mut f = std::fs::File::open(path)?;
    let mut raw = [0u8; DEMO_HEADER_LEN];
    f.read_exact(&mut raw)?;
    parse_header_bytes(&raw)
}

/// Zero-copy streaming iterator over outer `HL2DEMO` frames.
pub struct FrameIter<'a> {
    buf: &'a PaddedBuf,
    pos: usize,
    done: bool,
}

impl<'a> FrameIter<'a> {
    pub fn new(buf: &'a PaddedBuf) -> Self {
        Self {
            buf,
            pos: DEMO_HEADER_LEN,
            done: false,
        }
    }

    #[inline]
    pub fn byte_offset(&self) -> usize {
        self.pos
    }

    #[inline]
    fn ensure(&self, kind: u8, need: usize) -> Result<(), DemoError> {
        let left = self.buf.len().saturating_sub(self.pos);
        if left < need {
            return Err(DemoError::TruncatedFrame { kind, need, left });
        }
        Ok(())
    }

    /// Advance to the next outer frame in the demo container.
    pub fn next_frame(&mut self) -> Result<Option<DemoFrame<'a>>, DemoError> {
        if self.done || self.pos >= self.buf.len() {
            return Ok(None);
        }
        let b = self.buf.as_bytes();
        let frame_start = self.pos;
        let kind = b[self.pos];
        self.pos += 1;

        if kind == 7 {
            // dem_stop: some demos have a 4-byte tick after dem_stop, others end right here.
            let tick = if self.buf.len() - self.pos >= 4 {
                let t = read_le_i32(b, self.pos);
                self.pos += 4;
                t
            } else {
                0
            };
            self.done = true;
            return Ok(Some(DemoFrame::Stop { tick }));
        }

        self.ensure(kind, 4)?;
        let tick = read_le_i32(b, self.pos);
        self.pos += 4;

        match kind {
            1 | 2 => {
                // dem_signon (1) / dem_packet (2):
                // 76 bytes democmdinfo_t + 8 bytes seq (in/out) + 4 bytes length = 88 bytes
                self.ensure(kind, 88)?;
                let c = self.pos;
                let cmd_info = DemoCmdInfo {
                    flags: read_le_i32(b, c),
                    view_origin: [read_le_f32(b, c + 4), read_le_f32(b, c + 8), read_le_f32(b, c + 12)],
                    view_angles: [read_le_f32(b, c + 16), read_le_f32(b, c + 20), read_le_f32(b, c + 24)],
                    local_view_angles: [read_le_f32(b, c + 28), read_le_f32(b, c + 32), read_le_f32(b, c + 36)],
                    view_origin2: [read_le_f32(b, c + 40), read_le_f32(b, c + 44), read_le_f32(b, c + 48)],
                    view_angles2: [read_le_f32(b, c + 52), read_le_f32(b, c + 56), read_le_f32(b, c + 60)],
                    local_view_angles2: [read_le_f32(b, c + 64), read_le_f32(b, c + 68), read_le_f32(b, c + 72)],
                };
                let in_seq = read_le_i32(b, c + 76);
                let out_seq = read_le_i32(b, c + 80);
                let len = read_le_i32(b, c + 84) as usize;
                self.pos += 88;
                self.ensure(kind, len)?;
                let payload = self.buf.bit_reader_range(self.pos, len)?;
                self.pos += len;
                Ok(Some(DemoFrame::Packet {
                    is_signon: kind == 1,
                    tick,
                    cmd_info,
                    in_seq,
                    out_seq,
                    payload,
                }))
            }
            3 => Ok(Some(DemoFrame::SyncTick { tick })),
            4 => {
                // dem_consolecmd
                self.ensure(kind, 4)?;
                let len = read_le_i32(b, self.pos) as usize;
                self.pos += 4;
                self.ensure(kind, len)?;
                let cmd = &b[self.pos..self.pos + len];
                self.pos += len;
                Ok(Some(DemoFrame::ConsoleCmd { tick, cmd }))
            }
            5 => {
                // dem_usercmd
                self.ensure(kind, 8)?;
                let outgoing_seq = read_le_i32(b, self.pos);
                let len = read_le_i32(b, self.pos + 4) as usize;
                self.pos += 8;
                self.ensure(kind, len)?;
                let payload = self.buf.bit_reader_range(self.pos, len)?;
                self.pos += len;
                Ok(Some(DemoFrame::UserCmd {
                    tick,
                    outgoing_seq,
                    payload,
                }))
            }
            6 => {
                // dem_datatables
                self.ensure(kind, 4)?;
                let len = read_le_i32(b, self.pos) as usize;
                self.pos += 4;
                self.ensure(kind, len)?;
                let payload = self.buf.bit_reader_range(self.pos, len)?;
                self.pos += len;
                Ok(Some(DemoFrame::DataTables { tick, payload }))
            }
            8 => {
                // dem_stringtables
                self.ensure(kind, 4)?;
                let len = read_le_i32(b, self.pos) as usize;
                self.pos += 4;
                self.ensure(kind, len)?;
                let payload = self.buf.bit_reader_range(self.pos, len)?;
                self.pos += len;
                Ok(Some(DemoFrame::StringTables { tick, payload }))
            }
            other => Err(DemoError::UnknownFrameKind {
                kind: other,
                offset: frame_start,
            }),
        }
    }
}
