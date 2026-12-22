//! Zero-copy arbitrary-bit-offset reader with guaranteed tail padding.
//!
//! All TF2/Source demo bitstreams are little-endian LSB-first. By guaranteeing
//! at least 16 zero-padded bytes past the logical end of every backing buffer,
//! any read of 1..=56 bits at any bit offset compiles down to a single
//! unaligned `u64` load + shift + mask, and arbitrary bit-offset sub-readers
//! require zero copies and zero allocations.

use std::fmt;
use std::marker::PhantomData;

/// Trailing padding bytes appended to every `PaddedBuf` so `u64` unaligned
/// loads at any `bit_pos <= end_bit` are always strictly in bounds.
const TAIL_PADDING: usize = 16;

/// Error returned when reading beyond a bitstream boundary or encountering
/// malformed wire data.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BitError {
    UnexpectedEof {
        requested_bits: usize,
        remaining_bits: usize,
    },
    InvalidVarInt,
    InvalidUtf8,
    StringTooLong,
}

impl fmt::Display for BitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            BitError::UnexpectedEof {
                requested_bits,
                remaining_bits,
            } => write!(
                f,
                "bitstream EOF: requested {requested_bits} bits, only {remaining_bits} remaining"
            ),
            BitError::InvalidVarInt => write!(f, "varint exceeded 5 bytes"),
            BitError::InvalidUtf8 => write!(f, "invalid UTF-8 in bitstream string"),
            BitError::StringTooLong => write!(f, "null-terminated string exceeded safety limit"),
        }
    }
}

impl std::error::Error for BitError {}

#[derive(Debug, Clone)]
enum PaddedBacking {
    Vec(Vec<u8>),
    Mmap(std::sync::Arc<crate::mmap::MappedFile>),
}

/// Owned byte buffer guaranteed to carry [`TAIL_PADDING`] zero bytes past its
/// logical length (`len()`).
#[derive(Debug, Clone)]
pub struct PaddedBuf {
    backing: PaddedBacking,
    len: usize,
}

impl PaddedBuf {
    /// Construct from an existing `Vec<u8>`, appending tail padding in place.
    pub fn from_vec(mut raw: Vec<u8>) -> Self {
        let len = raw.len();
        raw.resize(len + TAIL_PADDING, 0);
        Self {
            backing: PaddedBacking::Vec(raw),
            len,
        }
    }

    /// Copy from a byte slice and append tail padding.
    pub fn from_slice(src: &[u8]) -> Self {
        let len = src.len();
        let mut raw = Vec::with_capacity(len + TAIL_PADDING);
        raw.extend_from_slice(src);
        raw.resize(len + TAIL_PADDING, 0);
        Self {
            backing: PaddedBacking::Vec(raw),
            len,
        }
    }

    /// Zero-copy read-only `mmap` of a file with guaranteed trailing zero padding
    /// (falls back to heap read on non-Unix or special files like pipes).
    pub fn from_file(path: &std::path::Path) -> std::io::Result<Self> {
        if let Ok(mapped) = crate::mmap::MappedFile::open_padded(path, TAIL_PADDING) {
            let len = mapped.len();
            return Ok(Self {
                backing: PaddedBacking::Mmap(std::sync::Arc::new(mapped)),
                len,
            });
        }
        use std::io::Read;
        let mut file = std::fs::File::open(path)?;
        let meta_len = file.metadata().map(|m| m.len() as usize).unwrap_or(0);
        let mut raw = Vec::with_capacity(meta_len + TAIL_PADDING);
        file.read_to_end(&mut raw)?;
        Ok(Self::from_vec(raw))
    }

    #[inline(always)]
    fn as_ptr(&self) -> *const u8 {
        match &self.backing {
            PaddedBacking::Vec(v) => v.as_ptr(),
            PaddedBacking::Mmap(m) => m.as_ptr(),
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        match &self.backing {
            PaddedBacking::Vec(v) => &v[..self.len],
            PaddedBacking::Mmap(m) => m.as_slice(),
        }
    }

    /// Create a zero-copy `BitReader` over the entire logical buffer.
    #[inline]
    pub fn bit_reader(&self) -> BitReader<'_> {
        BitReader {
            base: self.as_ptr(),
            bit_pos: 0,
            end_bit: self.len * 8,
            _marker: PhantomData,
        }
    }

    /// Create a zero-copy `BitReader` over a byte sub-range `[start..end]`.
    #[inline]
    pub fn bit_reader_range(&self, start_byte: usize, byte_len: usize) -> Result<BitReader<'_>, BitError> {
        let end_byte = start_byte
            .checked_add(byte_len)
            .ok_or(BitError::UnexpectedEof {
                requested_bits: usize::MAX,
                remaining_bits: self.len.saturating_sub(start_byte) * 8,
            })?;
        if end_byte > self.len {
            return Err(BitError::UnexpectedEof {
                requested_bits: byte_len * 8,
                remaining_bits: self.len.saturating_sub(start_byte) * 8,
            });
        }
        Ok(BitReader {
            base: self.as_ptr(),
            bit_pos: start_byte * 8,
            end_bit: end_byte * 8,
            _marker: PhantomData,
        })
    }
}

/// Zero-copy, arbitrary-bit-offset LSB-first reader into a [`PaddedBuf`].
#[derive(Clone, Copy)]
pub struct BitReader<'a> {
    base: *const u8,
    bit_pos: usize,
    end_bit: usize,
    _marker: PhantomData<&'a [u8]>,
}

// SAFETY: `BitReader` only holds an immutable shared pointer to `PaddedBuf` data.
unsafe impl Send for BitReader<'_> {}
unsafe impl Sync for BitReader<'_> {}

impl<'a> BitReader<'a> {
    #[inline(always)]
    pub fn bit_pos(&self) -> usize {
        self.bit_pos
    }

    #[inline(always)]
    pub fn end_bit(&self) -> usize {
        self.end_bit
    }

    #[inline(always)]
    pub fn bits_left(&self) -> usize {
        self.end_bit.saturating_sub(self.bit_pos)
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.bit_pos >= self.end_bit
    }

    #[cold]
    #[inline(never)]
    fn eof_err(requested_bits: usize, remaining_bits: usize) -> BitError {
        BitError::UnexpectedEof {
            requested_bits,
            remaining_bits,
        }
    }

    #[inline(always)]
    pub fn skip_bits(&mut self, n: usize) -> Result<(), BitError> {
        let next = self.bit_pos.checked_add(n).ok_or_else(|| {
            Self::eof_err(n, self.bits_left())
        })?;
        if next > self.end_bit {
            return Err(Self::eof_err(n, self.bits_left()));
        }
        self.bit_pos = next;
        Ok(())
    }

    /// Fast unchecked-addition skip for small bounded bit counts (`n <= 256`).
    #[inline(always)]
    pub fn skip_bits_small(&mut self, n: usize) -> Result<(), BitError> {
        let next = self.bit_pos + n;
        if next > self.end_bit {
            return Err(Self::eof_err(n, self.bits_left()));
        }
        self.bit_pos = next;
        Ok(())
    }

    /// Carve out a zero-copy sub-reader covering the next `n` bits, advancing
    /// `self` past those `n` bits immediately.
    #[inline(always)]
    pub fn sub_reader(&mut self, n: usize) -> Result<BitReader<'a>, BitError> {
        let start = self.bit_pos;
        self.skip_bits(n)?;
        Ok(BitReader {
            base: self.base,
            bit_pos: start,
            end_bit: start + n,
            _marker: PhantomData,
        })
    }

    /// Read `n` bits (0..=56) as an unsigned `u64` in LSB-first order.
    #[inline(always)]
    pub fn read_bits_u64(&mut self, n: usize) -> Result<u64, BitError> {
        debug_assert!(n <= 56);
        if n == 0 {
            return Ok(0);
        }
        let next = self.bit_pos + n;
        if next > self.end_bit {
            return Err(Self::eof_err(n, self.bits_left()));
        }
        let byte_idx = self.bit_pos >> 3;
        let bit_off = self.bit_pos & 7;
        // SAFETY: `self.base` points into a `PaddedBuf` with 16 trailing zero bytes
        // past the logical end, and `self.bit_pos < self.end_bit <= logical_len * 8`,
        // so `byte_idx + 8 <= logical_len + 7 < raw.len()`.
        let word = unsafe { (self.base.add(byte_idx) as *const u64).read_unaligned().to_le() };
        self.bit_pos = next;
        Ok((word >> bit_off) & ((1u64 << n) - 1))
    }

    /// Read `n` bits (0..=32) as an unsigned `u32`.
    #[inline(always)]
    pub fn read_u32(&mut self, n: usize) -> Result<u32, BitError> {
        debug_assert!(n <= 32);
        Ok(self.read_bits_u64(n)? as u32)
    }

    /// Read `n` bits (1..=32) as a two's-complement signed `i32`.
    #[inline(always)]
    pub fn read_i32(&mut self, n: usize) -> Result<i32, BitError> {
        debug_assert!(n >= 1 && n <= 32);
        let raw = self.read_bits_u64(n)? as u32;
        let shift = 32 - n;
        Ok(((raw << shift) as i32) >> shift)
    }

    #[inline(always)]
    pub fn read_bit(&mut self) -> Result<bool, BitError> {
        Ok(self.read_bits_u64(1)? != 0)
    }

    #[inline(always)]
    pub fn read_u8(&mut self) -> Result<u8, BitError> {
        Ok(self.read_bits_u64(8)? as u8)
    }

    #[inline(always)]
    pub fn read_u16(&mut self) -> Result<u16, BitError> {
        Ok(self.read_bits_u64(16)? as u16)
    }

    #[inline(always)]
    pub fn read_f32(&mut self) -> Result<f32, BitError> {
        Ok(f32::from_bits(self.read_u32(32)?))
    }

    /// Source Engine `bf_read::ReadUBitVar`:
    /// Low 2 bits select width: 0->4 bits, 1->8 bits, 2->12 bits, 3->32 bits.
    #[inline(always)]
    pub fn read_ubitvar(&mut self) -> Result<u32, BitError> {
        if self.bit_pos >= self.end_bit {
            return Err(Self::eof_err(6, 0));
        }
        let byte_idx = self.bit_pos >> 3;
        let bit_off = self.bit_pos & 7;
        // SAFETY: `bit_pos < end_bit <= logical_len * 8`, 16-byte tail padding holds >= 8 bytes.
        let word =
            unsafe { (self.base.add(byte_idx) as *const u64).read_unaligned().to_le() } >> bit_off;
        let enc = (word & 3) as u32;
        let w = (0x200C_0804u32 >> (enc << 3)) & 0xFF;
        let consumed = 2 + w as usize;
        let next = self.bit_pos + consumed;
        if next > self.end_bit {
            return Err(Self::eof_err(consumed, self.end_bit - self.bit_pos));
        }
        let mask = (1u64 << w) - 1;
        self.bit_pos = next;
        Ok(((word >> 2) & mask) as u32)
    }

    /// Combined Source Engine `svc_PacketEntities` per-entity header:
    /// Reads `UBitVar` entity delta + 2-bit `(leave_pvs, enter_or_delete)` from a single
    /// unaligned `u64` load (max 36 <= 57 valid bits, zero fallback path).
    #[inline(always)]
    pub fn read_entity_header(&mut self) -> Result<(u32, bool, bool), BitError> {
        if self.bit_pos >= self.end_bit {
            return Err(Self::eof_err(8, 0));
        }
        let byte_idx = self.bit_pos >> 3;
        let bit_off = self.bit_pos & 7;
        // SAFETY: `bit_pos < end_bit <= logical_len * 8`, 16-byte tail padding holds >= 8 bytes.
        let word =
            unsafe { (self.base.add(byte_idx) as *const u64).read_unaligned().to_le() } >> bit_off;
        let enc = (word & 3) as u32;
        let w = (0x200C_0804u32 >> (enc << 3)) & 0xFF;
        let consumed = 4 + w as usize;
        let next = self.bit_pos + consumed;
        if next > self.end_bit {
            return Err(Self::eof_err(consumed, self.end_bit - self.bit_pos));
        }
        let mask = (1u64 << w) - 1;
        let delta = ((word >> 2) & mask) as u32;
        let flags = (word >> (2 + w)) & 3;
        self.bit_pos = next;
        Ok((delta, (flags & 1) != 0, (flags & 2) != 0))
    }

    /// Combined Source Engine `CDeltaBitsReader::ReadNextPropIndex`:
    /// Reads 1-bit `has_more` + `UBitVar` delta from a single unaligned `u64` load
    /// (max 35 <= 57 valid bits, zero fallback path, branchless width lookup).
    #[inline(always)]
    pub fn read_prop_index_delta(&mut self) -> Result<Option<u32>, BitError> {
        if self.bit_pos >= self.end_bit {
            return Err(Self::eof_err(1, 0));
        }
        let byte_idx = self.bit_pos >> 3;
        let bit_off = self.bit_pos & 7;
        // SAFETY: `bit_pos < end_bit <= logical_len * 8`, 16-byte tail padding holds >= 8 bytes.
        let word =
            unsafe { (self.base.add(byte_idx) as *const u64).read_unaligned().to_le() } >> bit_off;
        if (word & 1) == 0 {
            self.bit_pos += 1;
            return Ok(None);
        }
        let enc = ((word >> 1) & 3) as u32;
        let w = (0x200C_0804u32 >> (enc << 3)) & 0xFF;
        let consumed = 3 + w as usize;
        let next = self.bit_pos + consumed;
        if next > self.end_bit {
            return Err(Self::eof_err(consumed, self.end_bit - self.bit_pos));
        }
        let mask = (1u64 << w) - 1;
        self.bit_pos = next;
        Ok(Some(((word >> 3) & mask) as u32))
    }

    #[cold]
    #[inline(never)]
    fn skip_varint32_cold(mut r: BitReader<'a>) -> Result<BitReader<'a>, BitError> {
        let (_, next) = Self::read_varint32_cold(r)?;
        r = next;
        Ok(r)
    }

    /// 3-instruction branchless skip for LEB128 `VarInt32` (up to 5 bytes).
    /// Cold fallback takes `BitReader` by value so callers never spill `BitReader` to stack.
    #[inline(always)]
    pub fn skip_varint32(&mut self) -> Result<(), BitError> {
        if self.bit_pos + 40 <= self.end_bit {
            let byte_idx = self.bit_pos >> 3;
            let bit_off = self.bit_pos & 7;
            let word =
                unsafe { (self.base.add(byte_idx) as *const u64).read_unaligned().to_le() }
                    >> bit_off;
            let term = (!word) & 0x0000_0080_8080_8080u64;
            if term == 0 {
                return Err(BitError::InvalidVarInt);
            }
            self.bit_pos += (term.trailing_zeros() + 1) as usize;
            return Ok(());
        }
        *self = Self::skip_varint32_cold(*self)?;
        Ok(())
    }

    #[cold]
    #[inline(never)]
    fn read_varint32_cold(mut r: BitReader<'a>) -> Result<(u32, BitReader<'a>), BitError> {
        let mut result: u32 = 0;
        for shift in (0..35).step_by(7) {
            let b = r.read_u8()? as u32;
            result |= (b & 0x7F) << shift;
            if (b & 0x80) == 0 {
                return Ok((result, r));
            }
        }
        Err(BitError::InvalidVarInt)
    }

    /// Source Engine `bf_read::ReadVarInt32` (unsigned LEB128, up to 5 bytes).
    /// Fast inline 1-2 byte path (covers >99% of Source varints, including `TempEntities` lengths);
    /// 3-5 byte and near-EOF cases take `BitReader` by value so `BitReader` stays in registers!
    #[inline(always)]
    pub fn read_varint32(&mut self) -> Result<u32, BitError> {
        if self.bit_pos + 16 <= self.end_bit {
            let byte_idx = self.bit_pos >> 3;
            let bit_off = self.bit_pos & 7;
            let word =
                unsafe { (self.base.add(byte_idx) as *const u32).read_unaligned().to_le() }
                    >> bit_off;
            let b0 = word & 0xFF;
            if b0 < 0x80 {
                self.bit_pos += 8;
                return Ok(b0);
            }
            let b1 = (word >> 8) & 0xFF;
            if b1 < 0x80 {
                self.bit_pos += 16;
                return Ok((b0 & 0x7F) | (b1 << 7));
            }
        }
        let (v, next) = Self::read_varint32_cold(*self)?;
        *self = next;
        Ok(v)
    }

    /// Source Engine `bf_read::ReadSignedVarInt32` (ZigZag-encoded VarInt32).
    #[inline(always)]
    pub fn read_svarint32(&mut self) -> Result<i32, BitError> {
        let v = self.read_varint32()?;
        Ok(((v >> 1) as i32) ^ (-((v & 1) as i32)))
    }

    /// Source Engine `bf_read::ReadBitCoord` (from `src/tier1/bitbuf.cpp`).
    /// Single unaligned `u64` load (max 22 <= 57 valid bits, zero fallback path).
    #[inline(always)]
    pub fn read_bit_coord(&mut self) -> Result<f32, BitError> {
        const COORD_INTEGER_BITS: usize = 14;
        const COORD_FRACTIONAL_BITS: usize = 5;
        const COORD_RESOLUTION: f32 = 1.0 / (1u32 << COORD_FRACTIONAL_BITS) as f32;

        if self.bit_pos >= self.end_bit {
            return Err(Self::eof_err(2, 0));
        }
        let byte_idx = self.bit_pos >> 3;
        let bit_off = self.bit_pos & 7;
        // SAFETY: `bit_pos < end_bit <= logical_len * 8`, 16-byte tail padding holds >= 8 bytes.
        let word =
            unsafe { (self.base.add(byte_idx) as *const u64).read_unaligned().to_le() } >> bit_off;
        let flags = word & 3;
        if flags == 0 {
            let next = self.bit_pos + 2;
            if next > self.end_bit {
                return Err(Self::eof_err(2, self.end_bit - self.bit_pos));
            }
            self.bit_pos = next;
            return Ok(0.0);
        }
        let sign = ((word >> 2) & 1) != 0;
        let mut cur = word >> 3;
        let mut consumed = 3usize;
        let int_val = if (flags & 1) != 0 {
            let v = ((cur & 0x3FFF) as u32) + 1;
            cur >>= COORD_INTEGER_BITS;
            consumed += COORD_INTEGER_BITS;
            v
        } else {
            0
        };
        let frac_val = if (flags & 2) != 0 {
            consumed += COORD_FRACTIONAL_BITS;
            (cur & 0x1F) as u32
        } else {
            0
        };
        let next = self.bit_pos + consumed;
        if next > self.end_bit {
            return Err(Self::eof_err(consumed, self.end_bit - self.bit_pos));
        }
        self.bit_pos = next;
        let val = int_val as f32 + frac_val as f32 * COORD_RESOLUTION;
        Ok(if sign { -val } else { val })
    }

    /// Fast skip for `ReadBitCoord` with zero float math, zero `.rodata` loads, and zero fallback.
    #[inline(always)]
    pub fn skip_bit_coord(&mut self) -> Result<(), BitError> {
        if self.bit_pos >= self.end_bit {
            return Err(Self::eof_err(2, 0));
        }
        let byte_idx = self.bit_pos >> 3;
        let bit_off = self.bit_pos & 7;
        let w = unsafe { (self.base.add(byte_idx) as *const u16).read_unaligned().to_le() };
        let flags = ((w >> bit_off) & 3) as u32;
        // Packed [2, 17, 8, 22] in immediate u32 (0x16, 0x08, 0x11, 0x02)
        let consumed = ((0x1608_1102u32 >> (flags << 3)) & 0xFF) as usize;
        let next = self.bit_pos + consumed;
        if next > self.end_bit {
            return Err(Self::eof_err(consumed, self.end_bit - self.bit_pos));
        }
        self.bit_pos = next;
        Ok(())
    }

    /// Fast skip for `ReadBitCoordMP` with zero float math, zero `.rodata` loads, and zero fallback.
    #[inline(always)]
    pub fn skip_bit_coord_mp(&mut self, integral: bool, low_precision: bool) -> Result<(), BitError> {
        if self.bit_pos >= self.end_bit {
            return Err(Self::eof_err(2, 0));
        }
        let byte_idx = self.bit_pos >> 3;
        let bit_off = self.bit_pos & 7;
        let w = unsafe { (self.base.add(byte_idx) as *const u16).read_unaligned().to_le() };
        let flags = ((w >> bit_off) & 3) as u32;
        // flags bit0 = in_bounds, bit1 = has_int
        // integral: [2, 2, 17, 14] | low_prec: [6, 6, 20, 17] | regular: [8, 8, 22, 19]
        let packed = if integral {
            0x0E11_0202u32
        } else if low_precision {
            0x1114_0606u32
        } else {
            0x1316_0808u32
        };
        let consumed = ((packed >> (flags << 3)) & 0xFF) as usize;
        let next = self.bit_pos + consumed;
        if next > self.end_bit {
            return Err(Self::eof_err(consumed, self.end_bit - self.bit_pos));
        }
        self.bit_pos = next;
        Ok(())
    }

    /// Source Engine `bf_read::ReadBitCoordMP` (from `src/tier1/bitbuf.cpp`).
    /// Single unaligned `u64` load (max 22 <= 57 valid bits, zero fallback path).
    #[inline(always)]
    pub fn read_bit_coord_mp(&mut self, integral: bool, low_precision: bool) -> Result<f32, BitError> {
        const COORD_INTEGER_BITS: usize = 14;
        const COORD_INTEGER_BITS_MP: usize = 11;
        const COORD_FRACTIONAL_BITS: usize = 5;
        const COORD_FRACTIONAL_BITS_MP_LOW: usize = 3;

        if self.bit_pos >= self.end_bit {
            return Err(Self::eof_err(2, 0));
        }
        let byte_idx = self.bit_pos >> 3;
        let bit_off = self.bit_pos & 7;
        let word =
            unsafe { (self.base.add(byte_idx) as *const u64).read_unaligned().to_le() } >> bit_off;
        let in_bounds = (word & 1) != 0;
        let has_int = (word & 2) != 0;

        if integral {
            if !has_int {
                let next = self.bit_pos + 2;
                if next > self.end_bit {
                    return Err(Self::eof_err(2, self.end_bit - self.bit_pos));
                }
                self.bit_pos = next;
                return Ok(0.0);
            }
            let sign = ((word >> 2) & 1) != 0;
            let (int_bits, mask) = if in_bounds {
                (COORD_INTEGER_BITS_MP, 0x7FFu64)
            } else {
                (COORD_INTEGER_BITS, 0x3FFFu64)
            };
            let consumed = 3 + int_bits;
            let next = self.bit_pos + consumed;
            if next > self.end_bit {
                return Err(Self::eof_err(consumed, self.end_bit - self.bit_pos));
            }
            let int_val = (((word >> 3) & mask) as u32 + 1) as f32;
            self.bit_pos = next;
            return Ok(if sign { -int_val } else { int_val });
        }

        let sign = ((word >> 2) & 1) != 0;
        let (int_bits, int_val) = if has_int {
            if in_bounds {
                (COORD_INTEGER_BITS_MP, (((word >> 3) & 0x7FF) as u32) + 1)
            } else {
                (COORD_INTEGER_BITS, (((word >> 3) & 0x3FFF) as u32) + 1)
            }
        } else {
            (0, 0)
        };
        let (frac_bits, frac_mask, res) = if low_precision {
            (COORD_FRACTIONAL_BITS_MP_LOW, 0x7u64, 0.125f32)
        } else {
            (COORD_FRACTIONAL_BITS, 0x1Fu64, 0.03125f32)
        };
        let consumed = 3 + int_bits + frac_bits;
        let next = self.bit_pos + consumed;
        if next > self.end_bit {
            return Err(Self::eof_err(consumed, self.end_bit - self.bit_pos));
        }
        let frac_val = ((word >> (3 + int_bits)) & frac_mask) as u32;
        self.bit_pos = next;
        let val = int_val as f32 + frac_val as f32 * res;
        Ok(if sign { -val } else { val })
    }

    /// Source Engine `bf_read::ReadBitNormal` (12 bits: 1 sign + 11 frac).
    #[inline]
    pub fn read_bit_normal(&mut self) -> Result<f32, BitError> {
        const NORMAL_FRACTIONAL_BITS: usize = 11;
        const NORMAL_RESOLUTION: f32 = 1.0 / ((1u32 << NORMAL_FRACTIONAL_BITS) - 1) as f32;

        let raw = self.read_u32(1 + NORMAL_FRACTIONAL_BITS)?;
        let sign = (raw & 1) != 0;
        let frac = raw >> 1;
        let val = frac as f32 * NORMAL_RESOLUTION;
        Ok(if sign { -val } else { val })
    }

    /// Source Engine `bf_read::ReadBitVec3Coord`.
    #[inline]
    pub fn read_bit_vec3_coord(&mut self) -> Result<[f32; 3], BitError> {
        let flags = self.read_u32(3)?;
        let x = if (flags & 1) != 0 { self.read_bit_coord()? } else { 0.0 };
        let y = if (flags & 2) != 0 { self.read_bit_coord()? } else { 0.0 };
        let z = if (flags & 4) != 0 { self.read_bit_coord()? } else { 0.0 };
        Ok([x, y, z])
    }

    /// Read `n` raw bytes (works whether byte-aligned or not).
    pub fn read_bytes_into(&mut self, out: &mut [u8]) -> Result<(), BitError> {
        let total_bits = out.len() * 8;
        if self.bits_left() < total_bits {
            return Err(BitError::UnexpectedEof {
                requested_bits: total_bits,
                remaining_bits: self.bits_left(),
            });
        }
        if (self.bit_pos & 7) == 0 {
            let byte_idx = self.bit_pos >> 3;
            // SAFETY: checked `bits_left() >= out.len() * 8`, byte-aligned.
            let src = unsafe { std::slice::from_raw_parts(self.base.add(byte_idx), out.len()) };
            out.copy_from_slice(src);
            self.bit_pos += total_bits;
            return Ok(());
        }
        // Unaligned fast path: 4 bytes at a time via u32 loads
        let mut chunks = out.chunks_exact_mut(4);
        for chunk in &mut chunks {
            let w = self.read_u32(32)?;
            chunk.copy_from_slice(&w.to_le_bytes());
        }
        for b in chunks.into_remainder() {
            *b = self.read_u8()?;
        }
        Ok(())
    }

    /// Read a null-terminated byte string into a reusable `String` buffer (`out` is cleared),
    /// returning lossy UTF-8. Zero heap allocation when `out` has sufficient capacity; uses
    /// `memchr`-vectorized aligned scan and 7-byte SWAR unaligned extraction with stack buffer.
    #[inline]
    pub fn read_cstring_into(&mut self, out: &mut String) -> Result<(), BitError> {
        const MAX_STR: usize = 65536;
        out.clear();
        if (self.bit_pos & 7) == 0 {
            let start = self.bit_pos >> 3;
            let max_bytes = (self.end_bit - self.bit_pos) >> 3;
            let limit = max_bytes.min(MAX_STR + 1);
            let slice = unsafe { std::slice::from_raw_parts(self.base.add(start), limit) };
            if let Some(pos) = slice.iter().position(|&b| b == 0) {
                self.bit_pos += (pos + 1) * 8;
                let s = &slice[..pos];
                if s.is_ascii() {
                    // SAFETY: ASCII is valid UTF-8.
                    out.push_str(unsafe { std::str::from_utf8_unchecked(s) });
                } else {
                    out.push_str(&String::from_utf8_lossy(s));
                }
                return Ok(());
            }
            if max_bytes > MAX_STR {
                return Err(BitError::StringTooLong);
            }
            return Err(Self::eof_err(8, 0));
        }

        let mut stack = [0u8; 256];
        let mut len = 0usize;
        let mut spilled: Vec<u8> = Vec::new();
        let mut is_spilled = false;

        // 7-byte SWAR unaligned extraction loop
        while self.bit_pos + 56 <= self.end_bit {
            let byte_idx = self.bit_pos >> 3;
            let bit_off = self.bit_pos & 7;
            let word =
                unsafe { (self.base.add(byte_idx) as *const u64).read_unaligned().to_le() }
                    >> bit_off;
            let w = word | 0xFF00_0000_0000_0000u64;
            let has_zero =
                w.wrapping_sub(0x0101_0101_0101_0101u64) & !w & 0x8080_8080_8080_8080u64;
            let chunk_bytes = word.to_le_bytes();
            if has_zero != 0 {
                let z = (has_zero.trailing_zeros() >> 3) as usize;
                let cur_len = if is_spilled { spilled.len() } else { len };
                if cur_len + z > MAX_STR {
                    return Err(BitError::StringTooLong);
                }
                self.bit_pos += (z + 1) * 8;
                let s: &[u8] = if is_spilled {
                    spilled.extend_from_slice(&chunk_bytes[..z]);
                    &spilled
                } else if len + z <= stack.len() {
                    stack[len..len + z].copy_from_slice(&chunk_bytes[..z]);
                    &stack[..len + z]
                } else {
                    spilled.reserve(len + z);
                    spilled.extend_from_slice(&stack[..len]);
                    spilled.extend_from_slice(&chunk_bytes[..z]);
                    &spilled
                };
                if s.is_ascii() {
                    out.push_str(unsafe { std::str::from_utf8_unchecked(s) });
                } else {
                    out.push_str(&String::from_utf8_lossy(s));
                }
                return Ok(());
            }
            self.bit_pos += 56;
            if is_spilled {
                if spilled.len() + 7 > MAX_STR {
                    return Err(BitError::StringTooLong);
                }
                spilled.extend_from_slice(&chunk_bytes[..7]);
            } else if len + 7 <= stack.len() {
                stack[len..len + 7].copy_from_slice(&chunk_bytes[..7]);
                len += 7;
            } else {
                spilled.reserve(len + 64);
                spilled.extend_from_slice(&stack[..len]);
                spilled.extend_from_slice(&chunk_bytes[..7]);
                is_spilled = true;
            }
        }

        loop {
            let b = self.read_u8()?;
            if b == 0 {
                break;
            }
            if is_spilled {
                if spilled.len() >= MAX_STR {
                    return Err(BitError::StringTooLong);
                }
                spilled.push(b);
            } else if len < stack.len() {
                stack[len] = b;
                len += 1;
            } else {
                spilled.reserve(len + 64);
                spilled.extend_from_slice(&stack[..len]);
                spilled.push(b);
                is_spilled = true;
            }
        }
        let s: &[u8] = if is_spilled { &spilled } else { &stack[..len] };
        if s.is_ascii() {
            out.push_str(unsafe { std::str::from_utf8_unchecked(s) });
        } else {
            out.push_str(&String::from_utf8_lossy(s));
        }
        Ok(())
    }

    /// Read a null-terminated byte string, returning lossy UTF-8.
    /// Zero wasted heap allocations on the aligned path; 7-byte SWAR + stack buffer when unaligned.
    #[inline]
    pub fn read_cstring(&mut self) -> Result<String, BitError> {
        let mut s = String::new();
        self.read_cstring_into(&mut s)?;
        Ok(s)
    }

    /// Skip a null-terminated string without allocating (vectorized aligned + 7-byte SWAR unaligned).
    #[inline]
    pub fn skip_cstring(&mut self) -> Result<(), BitError> {
        const MAX_STR: usize = 65536;
        if (self.bit_pos & 7) == 0 {
            let start = self.bit_pos >> 3;
            let max_bytes = (self.end_bit - self.bit_pos) >> 3;
            let slice = unsafe { std::slice::from_raw_parts(self.base.add(start), max_bytes) };
            if let Some(pos) = slice.iter().position(|&b| b == 0) {
                self.bit_pos += (pos + 1) * 8;
                return Ok(());
            }
            return Err(Self::eof_err(8, 0));
        }
        let mut total = 0usize;
        while self.bit_pos + 56 <= self.end_bit {
            let byte_idx = self.bit_pos >> 3;
            let bit_off = self.bit_pos & 7;
            let word =
                unsafe { (self.base.add(byte_idx) as *const u64).read_unaligned().to_le() }
                    >> bit_off;
            let w = word | 0xFF00_0000_0000_0000u64;
            let has_zero =
                w.wrapping_sub(0x0101_0101_0101_0101u64) & !w & 0x8080_8080_8080_8080u64;
            if has_zero != 0 {
                let z = (has_zero.trailing_zeros() >> 3) as usize;
                if total + z >= MAX_STR {
                    return Err(BitError::StringTooLong);
                }
                self.bit_pos += (z + 1) * 8;
                return Ok(());
            }
            self.bit_pos += 56;
            total += 7;
            if total >= MAX_STR {
                return Err(BitError::StringTooLong);
            }
        }
        while total < MAX_STR {
            if self.read_u8()? == 0 {
                return Ok(());
            }
            total += 1;
        }
        Err(BitError::StringTooLong)
    }

    /// Read a fixed-length byte string (up to `len` bytes) into a `String`,
    /// stopping at the first null byte if present.
    pub fn read_fixed_string(&mut self, len: usize) -> Result<String, BitError> {
        let mut buf = vec![0u8; len];
        self.read_bytes_into(&mut buf)?;
        let end = buf.iter().position(|&b| b == 0).unwrap_or(len);
        Ok(String::from_utf8_lossy(&buf[..end]).into_owned())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bit_reads_across_byte_boundaries() {
        let buf = PaddedBuf::from_slice(&[0b1011_0101, 0b1100_1010, 0xFF, 0x01]);
        let mut r = buf.bit_reader();
        assert_eq!(r.read_u32(3).unwrap(), 0b101);
        assert_eq!(r.read_u32(5).unwrap(), 0b10110);
        assert_eq!(r.read_u32(4).unwrap(), 0b1010);
        assert_eq!(r.read_u32(12).unwrap(), 0b1111_1111_1100);
        assert_eq!(r.read_u32(8).unwrap(), 0x01);
        assert!(r.is_empty());
    }

    #[test]
    fn sub_reader_isolates_unaligned_slice() {
        let buf = PaddedBuf::from_slice(&[0b1110_0101, 0b0011_1100, 0xAB]);
        let mut r = buf.bit_reader();
        assert_eq!(r.read_u32(2).unwrap(), 0b01);
        let mut sub = r.sub_reader(10).unwrap();
        assert_eq!(sub.read_u32(6).unwrap(), 0b111001);
        assert_eq!(sub.bits_left(), 4);
        // Even without consuming sub fully, parent moved cleanly by 10 bits (now at bit 12)
        assert_eq!(r.bit_pos(), 12);
        assert_eq!(r.read_u32(4).unwrap(), 0b0011);
        assert_eq!(r.read_u8().unwrap(), 0xAB);
    }

    #[test]
    fn signed_bit_extension() {
        // LSB-first 5-bit signed values:
        // bits 0..5  = 0b11111 (-1)
        // bits 5..10 = 0b10000 (-16)  -> byte0[5..8]=000, byte1[0..2]=10
        // bits 10..15= 0b01111 (+15)  -> byte1[2..7]=01111
        let buf = PaddedBuf::from_slice(&[0b0001_1111, 0b0011_1110]);
        let mut r = buf.bit_reader();
        assert_eq!(r.read_i32(5).unwrap(), -1);
        assert_eq!(r.read_i32(5).unwrap(), -16);
        assert_eq!(r.read_i32(5).unwrap(), 15);
    }

    #[test]
    fn ubitvar_all_four_widths() {
        // Build an LSB bitstream containing 4 UBitVar values:
        // 1) enc=00 (4-bit)  val=9     -> 6 bits:  (9 << 2) | 0 = 0b1001_00
        // 2) enc=01 (8-bit)  val=200   -> 10 bits: (200 << 2) | 1
        // 3) enc=10 (12-bit) val=3000  -> 14 bits: (3000 << 2) | 2
        // 4) enc=11 (32-bit) val=0x1234_5678 -> 34 bits: (val << 2) | 3
        let mut bits: u128 = 0;
        let mut shift = 0u32;
        let mut push = |val: u64, n: u32| {
            bits |= (val as u128) << shift;
            shift += n;
        };
        push((9 << 2) | 0, 6);
        push((200 << 2) | 1, 10);
        push((3000 << 2) | 2, 14);
        push((0x1234_5678u64 << 2) | 3, 34);

        let bytes = bits.to_le_bytes();
        let buf = PaddedBuf::from_slice(&bytes);
        let mut r = buf.bit_reader();
        assert_eq!(r.read_ubitvar().unwrap(), 9);
        assert_eq!(r.read_ubitvar().unwrap(), 200);
        assert_eq!(r.read_ubitvar().unwrap(), 3000);
        assert_eq!(r.read_ubitvar().unwrap(), 0x1234_5678);
        assert_eq!(r.bit_pos(), 64);
    }

    #[test]
    fn varint_and_zigzag() {
        let buf = PaddedBuf::from_slice(&[0xAC, 0x02, 0x03]); // 300, then zigzag(3) = -2
        let mut r = buf.bit_reader();
        assert_eq!(r.read_varint32().unwrap(), 300);
        assert_eq!(r.read_svarint32().unwrap(), -2);
    }

    #[test]
    fn bit_coord_roundtrip() {
        // Zero: flags=00 (2 bits)
        // -10.5: has_int=1, has_frac=1, sign=1, int_raw=9 (14 bits), frac=16 (5 bits) -> 22 bits
        let mut bits: u64 = 0;
        let mut shift = 0u32;
        let mut push = |val: u64, n: u32| {
            bits |= val << shift;
            shift += n;
        };
        push(0b00, 2); // 0.0
        push(0b11, 2); // int + frac
        push(1, 1);    // negative
        push(9, 14);   // 9 + 1 = 10
        push(16, 5);   // 16 / 32 = 0.5
        let buf = PaddedBuf::from_slice(&bits.to_le_bytes());
        let mut r = buf.bit_reader();
        assert_eq!(r.read_bit_coord().unwrap(), 0.0);
        assert_eq!(r.read_bit_coord().unwrap(), -10.5);

        let mut r2 = buf.bit_reader();
        r2.skip_bit_coord().unwrap();
        r2.skip_bit_coord().unwrap();
        assert_eq!(r2.bit_pos(), r.bit_pos());
    }

    #[test]
    fn bit_coord_mp_fast_and_skip_parity() {
        let mut bits: u128 = 0;
        let mut shift = 0u32;
        let mut push = |val: u64, n: u32| {
            bits |= (val as u128) << shift;
            shift += n;
        };
        // 1) CoordMP normal: in_bounds=1, has_int=1, sign=1, int=41 (11b -> 42), frac=8 (5b -> 0.25) => -42.25
        push(0b11, 2);
        push(1, 1);
        push(41, 11);
        push(8, 5);
        // 2) CoordMP low_precision: in_bounds=0, has_int=1, sign=0, int=99 (14b -> 100), frac=5 (3b -> 0.625) => +100.625
        push(0b10, 2);
        push(0, 1);
        push(99, 14);
        push(5, 3);
        // 3) CoordMP frac-only: in_bounds=0, has_int=0, sign=1, frac=16 (5b -> 0.5) => -0.5
        push(0b00, 2);
        push(1, 1);
        push(16, 5);
        // 4) CoordMP integral zero: in_bounds=1, has_int=0 => 0.0
        push(0b01, 2);
        // 5) CoordMP integral non-zero: in_bounds=1, has_int=1, sign=1, int=5 (11b -> 6) => -6.0
        push(0b11, 2);
        push(1, 1);
        push(5, 11);

        let bytes = bits.to_le_bytes();
        let buf = PaddedBuf::from_slice(&bytes);
        let mut r = buf.bit_reader();
        assert_eq!(r.read_bit_coord_mp(false, false).unwrap(), -42.25);
        assert_eq!(r.read_bit_coord_mp(false, true).unwrap(), 100.625);
        assert_eq!(r.read_bit_coord_mp(false, false).unwrap(), -0.5);
        assert_eq!(r.read_bit_coord_mp(true, false).unwrap(), 0.0);
        assert_eq!(r.read_bit_coord_mp(true, false).unwrap(), -6.0);

        let mut rs = buf.bit_reader();
        rs.skip_bit_coord_mp(false, false).unwrap();
        rs.skip_bit_coord_mp(false, true).unwrap();
        rs.skip_bit_coord_mp(false, false).unwrap();
        rs.skip_bit_coord_mp(true, false).unwrap();
        rs.skip_bit_coord_mp(true, false).unwrap();
        assert_eq!(rs.bit_pos(), r.bit_pos());
    }
}
