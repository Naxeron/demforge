//! Valve VGUI2 localized string table (`resource/tf_english.txt` + custom HUD overrides)
//! and `%variable%` dialog-variable interpolation.

use crate::fxhash::FxHashMap;
use crate::vgui2::fs::VguiFs;
use crate::vgui2::kv::{load_kv_file, KvValue};
use std::borrow::Cow;
use std::collections::HashMap;

#[derive(Debug, Default, Clone)]
pub struct LocalizeTable {
    /// Lowercased token name (without leading `#`) -> UTF-8 localized text.
    tokens: FxHashMap<String, String>,
}

impl LocalizeTable {
    pub fn load(fs: &VguiFs) -> Self {
        let mut table = Self {
            tokens: FxHashMap::with_capacity_and_hasher(24_000, Default::default()),
        };
        // Load base Valve localization first, then custom overrides
        for path in [
            "resource/tf_english.txt",
            "resource/chat_english.txt",
            "resource/valve_english.txt",
        ] {
            if let Some(loaded) = fs.read_file(path) {
                if !parse_localize_streaming(&loaded.bytes, &mut table.tokens) {
                    // Fallback to full KV parser if `#base`/`#include` or exotic structure is present
                    if let Some(root) = load_kv_file(fs, path) {
                        if let Some(toks) = root.find("Tokens") {
                            table.tokens.reserve(toks.children().len());
                            for child in toks.children() {
                                if let KvValue::String(ref v) = child.value {
                                    table
                                        .tokens
                                        .insert(child.key.to_ascii_lowercase(), v.clone());
                                }
                            }
                        }
                    }
                }
            }
        }
        table
    }

    pub fn insert(&mut self, key: &str, val: impl Into<String>) {
        let k = key.strip_prefix('#').unwrap_or(key).to_ascii_lowercase();
        self.tokens.insert(k, val.into());
    }

    /// Resolve `#TokenName` (returning original string if not found or not `#`-prefixed).
    /// Zero-allocation fast path for ASCII token names up to 128 bytes.
    pub fn lookup<'a>(&'a self, text: &'a str) -> &'a str {
        if let Some(key) = text.strip_prefix('#') {
            let mut stack_buf = [0u8; 128];
            if key.len() <= stack_buf.len() && key.is_ascii() {
                for (dst, &b) in stack_buf[..key.len()].iter_mut().zip(key.as_bytes()) {
                    *dst = b.to_ascii_lowercase();
                }
                // SAFETY: ASCII lowercasing preserves valid UTF-8
                let k = unsafe { std::str::from_utf8_unchecked(&stack_buf[..key.len()]) };
                if let Some(val) = self.tokens.get(k) {
                    return val.as_str();
                }
            } else {
                let key_l = key.to_ascii_lowercase();
                if let Some(val) = self.tokens.get(&key_l) {
                    return val.as_str();
                }
            }
        }
        text
    }

    /// Resolve `#TokenName` AND substitute `%var%` dialog variables (case-insensitive) plus
    /// `%%` -> `%` escapes (exact Valve `EditablePanel` / `ILocalize::ConstructString` behavior,
    /// e.g. `#TF_Ubercharge` = `"ÜBERCHARGE: %charge%%"` -> `"ÜBERCHARGE: 100%"`!).
    pub fn resolve_text<'a>(&'a self, raw: &'a str, vars: &HashMap<String, String>) -> Cow<'a, str> {
        let base = self.lookup(raw);
        if !base.contains('%') {
            return Cow::Borrowed(base);
        }
        let mut out = String::with_capacity(base.len() + 16);
        let bytes = base.as_bytes();
        let mut i = 0;
        let mut var_buf = [0u8; 64];
        while i < bytes.len() {
            if bytes[i] == b'%' {
                if let Some(rel_end) = base[i + 1..].find('%') {
                    let var_name = &base[i + 1..i + 1 + rel_end];
                    if var_name.is_empty() {
                        out.push('%');
                        i += 2;
                        continue;
                    }
                    let found_val = if var_name.len() <= var_buf.len() && var_name.is_ascii() {
                        for (dst, &b) in var_buf[..var_name.len()]
                            .iter_mut()
                            .zip(var_name.as_bytes())
                        {
                            *dst = b.to_ascii_lowercase();
                        }
                        let k = unsafe { std::str::from_utf8_unchecked(&var_buf[..var_name.len()]) };
                        vars.get(k)
                    } else {
                        let var_l = var_name.to_ascii_lowercase();
                        vars.get(&var_l)
                    };
                    if let Some(val) = found_val {
                        out.push_str(val);
                        i += rel_end + 2;
                        continue;
                    }
                    if var_name
                        .bytes()
                        .all(|b| b.is_ascii_alphanumeric() || b == b'_')
                    {
                        i += rel_end + 2;
                        continue;
                    }
                }
                out.push('%');
                i += 1;
            } else {
                let ch = base[i..].chars().next().unwrap();
                out.push(ch);
                i += ch.len_utf8();
            }
        }
        Cow::Owned(out)
    }
}

/// Ultra-fast single-pass streaming parser for Valve localization files (`tf_english.txt`,
/// `chat_english.txt`, `valve_english.txt`) operating directly on UTF-16LE or UTF-8 bytes
/// without building an intermediate 40k-node `KvNode` AST or allocating a 3 MB `Vec<u16>`.
/// Returns `false` if `#base`/`#include` directives or conditional `[...]` tags are encountered
/// so the caller seamlessly falls back to `load_kv_file`.
fn parse_localize_streaming(bytes: &[u8], out: &mut FxHashMap<String, String>) -> bool {
    if bytes.len() >= 2 && bytes[0] == 0xFF && bytes[1] == 0xFE {
        parse_localize_utf16le(&bytes[2..], out)
    } else if bytes.len() >= 2 && bytes[0] == 0xFE && bytes[1] == 0xFF {
        false
    } else {
        let slice = if bytes.len() >= 3 && bytes[0] == 0xEF && bytes[1] == 0xBB && bytes[2] == 0xBF
        {
            &bytes[3..]
        } else {
            bytes
        };
        let Ok(s) = std::str::from_utf8(slice) else {
            return false;
        };
        parse_localize_utf8(s.as_bytes(), out)
    }
}

#[inline]
fn read_u16_le(bytes: &[u8], idx: usize) -> u16 {
    u16::from_le_bytes([bytes[idx * 2], bytes[idx * 2 + 1]])
}

fn parse_localize_utf16le(bytes: &[u8], out: &mut FxHashMap<String, String>) -> bool {
    let n = bytes.len() / 2;
    let mut pos = 0usize;

    let skip_ws_comments = |pos: &mut usize| -> bool {
        while *pos < n {
            let u = read_u16_le(bytes, *pos);
            if u <= 32 {
                *pos += 1;
                continue;
            }
            if u == b'/' as u16 && *pos + 1 < n {
                let nxt = read_u16_le(bytes, *pos + 1);
                if nxt == b'/' as u16 {
                    *pos += 2;
                    while *pos < n && read_u16_le(bytes, *pos) != b'\n' as u16 {
                        *pos += 1;
                    }
                    continue;
                }
                if nxt == b'*' as u16 {
                    *pos += 2;
                    while *pos + 1 < n {
                        if read_u16_le(bytes, *pos) == b'*' as u16
                            && read_u16_le(bytes, *pos + 1) == b'/' as u16
                        {
                            *pos += 2;
                            break;
                        }
                        *pos += 1;
                    }
                    continue;
                }
            }
            if u == b'#' as u16 || u == b'[' as u16 {
                return false;
            }
            break;
        }
        true
    };

    let read_token_utf16 = |pos: &mut usize, lowercase: bool, buf: &mut String| -> Option<bool> {
        buf.clear();
        if !skip_ws_comments(pos) {
            return None;
        }
        if *pos >= n {
            return Some(false);
        }
        let first = read_u16_le(bytes, *pos);
        if first == b'{' as u16 || first == b'}' as u16 {
            buf.push(first as u8 as char);
            *pos += 1;
            return Some(true);
        }
        if first == b'"' as u16 {
            *pos += 1;
            while *pos < n {
                let u = read_u16_le(bytes, *pos);
                if u == b'"' as u16 {
                    *pos += 1;
                    break;
                }
                if u == b'\\' as u16 && *pos + 1 < n {
                    let nxt = read_u16_le(bytes, *pos + 1);
                    let esc = match nxt {
                        0x22 => Some('"'),
                        0x6E => Some('\n'),
                        0x74 => Some('\t'),
                        0x5C => Some('\\'),
                        _ => None,
                    };
                    if let Some(ec) = esc {
                        buf.push(ec);
                        *pos += 2;
                        continue;
                    }
                }
                if u < 0x80 {
                    let b = if lowercase {
                        (u as u8).to_ascii_lowercase()
                    } else {
                        u as u8
                    };
                    buf.push(b as char);
                    *pos += 1;
                } else if (0xD800..=0xDBFF).contains(&u) && *pos + 1 < n {
                    let lo = read_u16_le(bytes, *pos + 1);
                    if (0xDC00..=0xDFFF).contains(&lo) {
                        let cp = 0x10000 + (((u as u32 - 0xD800) << 10) | (lo as u32 - 0xDC00));
                        buf.push(char::from_u32(cp).unwrap_or(char::REPLACEMENT_CHARACTER));
                        *pos += 2;
                    } else {
                        buf.push(char::REPLACEMENT_CHARACTER);
                        *pos += 1;
                    }
                } else {
                    buf.push(char::from_u32(u as u32).unwrap_or(char::REPLACEMENT_CHARACTER));
                    *pos += 1;
                }
            }
            return Some(true);
        }
        // Unquoted token
        while *pos < n {
            let u = read_u16_le(bytes, *pos);
            if u <= 32 || u == b'{' as u16 || u == b'}' as u16 || u == b'"' as u16 {
                break;
            }
            if u == b'/' as u16 && *pos + 1 < n {
                let nxt = read_u16_le(bytes, *pos + 1);
                if nxt == b'/' as u16 || nxt == b'*' as u16 {
                    break;
                }
            }
            if u < 0x80 {
                let b = if lowercase {
                    (u as u8).to_ascii_lowercase()
                } else {
                    u as u8
                };
                buf.push(b as char);
            } else {
                buf.push(char::from_u32(u as u32).unwrap_or(char::REPLACEMENT_CHARACTER));
            }
            *pos += 1;
        }
        Some(true)
    };

    // Walk top-level until we enter `"Tokens" { ... }`
    let mut kbuf = String::with_capacity(64);
    let mut vbuf = String::with_capacity(128);
    let mut depth = 0i32;
    let mut in_tokens = false;
    let mut tokens_depth = 0i32;
    let mut found_tokens = false;

    loop {
        match read_token_utf16(&mut pos, true, &mut kbuf) {
            None => return false,
            Some(false) => break,
            Some(true) => {}
        }
        if kbuf == "{" {
            depth += 1;
            continue;
        }
        if kbuf == "}" {
            if in_tokens && depth == tokens_depth {
                in_tokens = false;
            }
            depth -= 1;
            continue;
        }
        if !in_tokens {
            if kbuf == "tokens" {
                match read_token_utf16(&mut pos, false, &mut vbuf) {
                    None => return false,
                    Some(true) if vbuf == "{" => {
                        depth += 1;
                        in_tokens = true;
                        tokens_depth = depth;
                        found_tokens = true;
                    }
                    _ => return false,
                }
            } else {
                match read_token_utf16(&mut pos, false, &mut vbuf) {
                    None => return false,
                    Some(false) => break,
                    Some(true) => {
                        if vbuf == "{" {
                            depth += 1;
                        }
                    }
                }
            }
        } else {
            match read_token_utf16(&mut pos, false, &mut vbuf) {
                None => return false,
                Some(false) => break,
                Some(true) => {
                    if vbuf == "{" {
                        // Unexpected nested section inside Tokens -> fall back
                        return false;
                    }
                    out.insert(kbuf.clone(), vbuf.clone());
                }
            }
        }
    }
    found_tokens
}

fn parse_localize_utf8(bytes: &[u8], out: &mut FxHashMap<String, String>) -> bool {
    let n = bytes.len();
    let mut pos = 0usize;

    let skip_ws_comments = |pos: &mut usize| -> bool {
        while *pos < n {
            let b = bytes[*pos];
            if b <= 32 {
                *pos += 1;
                continue;
            }
            if b == b'/' && *pos + 1 < n {
                let nxt = bytes[*pos + 1];
                if nxt == b'/' {
                    *pos += 2;
                    while *pos < n && bytes[*pos] != b'\n' {
                        *pos += 1;
                    }
                    continue;
                }
                if nxt == b'*' {
                    *pos += 2;
                    while *pos + 1 < n {
                        if bytes[*pos] == b'*' && bytes[*pos + 1] == b'/' {
                            *pos += 2;
                            break;
                        }
                        *pos += 1;
                    }
                    continue;
                }
            }
            if b == b'#' || b == b'[' {
                return false;
            }
            break;
        }
        true
    };

    let read_token_utf8 = |pos: &mut usize, lowercase: bool, buf: &mut String| -> Option<bool> {
        buf.clear();
        if !skip_ws_comments(pos) {
            return None;
        }
        if *pos >= n {
            return Some(false);
        }
        let first = bytes[*pos];
        if first == b'{' || first == b'}' {
            buf.push(first as char);
            *pos += 1;
            return Some(true);
        }
        if first == b'"' {
            *pos += 1;
            let mut chunk_start = *pos;
            while *pos < n {
                let ch = bytes[*pos];
                if ch == b'"' {
                    let s = unsafe { std::str::from_utf8_unchecked(&bytes[chunk_start..*pos]) };
                    if lowercase {
                        if s.is_ascii() {
                            buf.extend(s.bytes().map(|c| c.to_ascii_lowercase() as char));
                        } else {
                            buf.push_str(&s.to_ascii_lowercase());
                        }
                    } else {
                        buf.push_str(s);
                    }
                    *pos += 1;
                    return Some(true);
                }
                if ch == b'\\' && *pos + 1 < n {
                    let esc = match bytes[*pos + 1] {
                        b'"' => Some('"'),
                        b'n' => Some('\n'),
                        b't' => Some('\t'),
                        b'\\' => Some('\\'),
                        _ => None,
                    };
                    if let Some(ec) = esc {
                        let s = unsafe { std::str::from_utf8_unchecked(&bytes[chunk_start..*pos]) };
                        if lowercase {
                            if s.is_ascii() {
                                buf.extend(s.bytes().map(|c| c.to_ascii_lowercase() as char));
                            } else {
                                buf.push_str(&s.to_ascii_lowercase());
                            }
                        } else {
                            buf.push_str(s);
                        }
                        buf.push(ec);
                        *pos += 2;
                        chunk_start = *pos;
                        continue;
                    }
                }
                *pos += 1;
            }
            if chunk_start < *pos {
                let s = unsafe { std::str::from_utf8_unchecked(&bytes[chunk_start..*pos]) };
                if lowercase {
                    if s.is_ascii() {
                        buf.extend(s.bytes().map(|c| c.to_ascii_lowercase() as char));
                    } else {
                        buf.push_str(&s.to_ascii_lowercase());
                    }
                } else {
                    buf.push_str(s);
                }
            }
            return Some(true);
        }
        let start = *pos;
        while *pos < n {
            let b = bytes[*pos];
            if b <= 32 || b == b'{' || b == b'}' || b == b'"' {
                break;
            }
            if b == b'/' && *pos + 1 < n && (bytes[*pos + 1] == b'/' || bytes[*pos + 1] == b'*') {
                break;
            }
            *pos += 1;
        }
        let s = unsafe { std::str::from_utf8_unchecked(&bytes[start..*pos]) };
        if lowercase {
            if s.is_ascii() {
                buf.extend(s.bytes().map(|c| c.to_ascii_lowercase() as char));
            } else {
                buf.push_str(&s.to_ascii_lowercase());
            }
        } else {
            buf.push_str(s);
        }
        Some(true)
    };

    let mut kbuf = String::with_capacity(64);
    let mut vbuf = String::with_capacity(128);
    let mut depth = 0i32;
    let mut in_tokens = false;
    let mut tokens_depth = 0i32;
    let mut found_tokens = false;

    loop {
        match read_token_utf8(&mut pos, true, &mut kbuf) {
            None => return false,
            Some(false) => break,
            Some(true) => {}
        }
        if kbuf == "{" {
            depth += 1;
            continue;
        }
        if kbuf == "}" {
            if in_tokens && depth == tokens_depth {
                in_tokens = false;
            }
            depth -= 1;
            continue;
        }
        if !in_tokens {
            if kbuf == "tokens" {
                match read_token_utf8(&mut pos, false, &mut vbuf) {
                    None => return false,
                    Some(true) if vbuf == "{" => {
                        depth += 1;
                        in_tokens = true;
                        tokens_depth = depth;
                        found_tokens = true;
                    }
                    _ => return false,
                }
            } else {
                match read_token_utf8(&mut pos, false, &mut vbuf) {
                    None => return false,
                    Some(false) => break,
                    Some(true) => {
                        if vbuf == "{" {
                            depth += 1;
                        }
                    }
                }
            }
        } else {
            match read_token_utf8(&mut pos, false, &mut vbuf) {
                None => return false,
                Some(false) => break,
                Some(true) => {
                    if vbuf == "{" {
                        return false;
                    }
                    out.insert(kbuf.clone(), vbuf.clone());
                }
            }
        }
    }
    found_tokens
}
