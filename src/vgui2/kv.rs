//! Valve Source Engine `KeyValues` parser faithfully reproducing `tf2_src/tier1/KeyValues.cpp`:
//! - `#base` and `#include` recursive file loading & exact `RecursiveMergeKeyValues` precedence
//! - Platform conditionals (`[$WIN32]`, `[$LINUX]`, `[$POSIX]`, `[$OSX]`, `[$X360]`, `[!$X360]`,
//!   plus compound `||` and `&&` expressions)
//! - Exact ASCII case-insensitive lookups while preserving original key order & duplicate keys
//! - `ProcessResolutionKeys` / conditional block merging (`_minmode`, `_lodef`, `_hidef`,
//!   `if_match`, `if_mvm`, `if_multiple_trains`, `if_single_with_hills`, `if_wider`, etc.)

use crate::vgui2::fs::{decode_source_text, LoadedFile, VguiFs};

const MAX_INCLUDE_DEPTH: usize = 16;

/// A single KeyValues node: either a leaf string value or a section of ordered child nodes.
#[derive(Debug, Clone)]
pub struct KvNode {
    pub key: String,
    pub value: KvValue,
}

#[derive(Debug, Clone)]
pub enum KvValue {
    String(String),
    Section(Vec<KvNode>),
}

impl KvNode {
    pub fn new_section(key: impl Into<String>) -> Self {
        Self {
            key: key.into(),
            value: KvValue::Section(Vec::new()),
        }
    }

    pub fn new_string(key: impl Into<String>, val: impl Into<String>) -> Self {
        Self {
            key: key.into(),
            value: KvValue::String(val.into()),
        }
    }

    #[inline]
    pub fn is_section(&self) -> bool {
        matches!(self.value, KvValue::Section(_))
    }

    #[inline]
    pub fn as_str(&self) -> Option<&str> {
        match &self.value {
            KvValue::String(s) => Some(s.as_str()),
            KvValue::Section(_) => None,
        }
    }

    #[inline]
    pub fn children(&self) -> &[KvNode] {
        match &self.value {
            KvValue::Section(v) => v.as_slice(),
            KvValue::String(_) => &[],
        }
    }

    #[inline]
    pub fn children_mut(&mut self) -> Option<&mut Vec<KvNode>> {
        match &mut self.value {
            KvValue::Section(v) => Some(v),
            KvValue::String(_) => None,
        }
    }

    /// Find the first child whose key matches `name` (ASCII case-insensitive).
    pub fn find(&self, name: &str) -> Option<&KvNode> {
        self.children()
            .iter()
            .find(|c| c.key.eq_ignore_ascii_case(name))
    }

    pub fn find_mut(&mut self, name: &str) -> Option<&mut KvNode> {
        self.children_mut()?
            .iter_mut()
            .find(|c| c.key.eq_ignore_ascii_case(name))
    }

    /// Return the string value of child `name` (case-insensitive).
    pub fn get_str(&self, name: &str) -> Option<&str> {
        self.find(name).and_then(|n| n.as_str())
    }

    pub fn get_i32(&self, name: &str, default: i32) -> i32 {
        self.get_str(name)
            .and_then(|s| parse_c_atoi(s))
            .unwrap_or(default)
    }

    pub fn get_f32(&self, name: &str, default: f32) -> f32 {
        self.get_str(name)
            .and_then(|s| parse_c_atof(s))
            .unwrap_or(default)
    }

    pub fn get_bool(&self, name: &str, default: bool) -> bool {
        self.get_str(name)
            .and_then(|s| parse_c_atoi(s).map(|v| v != 0))
            .unwrap_or(default)
    }

    /// Set or overwrite a direct string child key (case-insensitive).
    pub fn set_str(&mut self, name: &str, val: impl Into<String>) {
        let val = val.into();
        if let Some(children) = self.children_mut() {
            if let Some(existing) = children.iter_mut().find(|c| c.key.eq_ignore_ascii_case(name)) {
                existing.value = KvValue::String(val);
            } else {
                children.push(KvNode::new_string(name, val));
            }
        }
    }

    /// Exact Valve `KeyValues::RecursiveMergeKeyValues` (`KeyValues.cpp:2150-2177`):
    /// `self` is the overriding file; `base` supplies fallback keys/sections that `self` lacks.
    pub fn merge_from_base(&mut self, base: &KvNode) {
        let (KvValue::Section(self_children), KvValue::Section(base_children)) =
            (&mut self.value, &base.value)
        else {
            return;
        };

        // Avoid O(N*M) scans when merging large sections (e.g. localization files with #base).
        if self_children.len() > 64 && base_children.len() > 64 {
            let mut index: std::collections::HashMap<String, usize> =
                std::collections::HashMap::with_capacity(self_children.len() + base_children.len());
            for (i, c) in self_children.iter().enumerate() {
                index.entry(c.key.to_ascii_lowercase()).or_insert(i);
            }
            for base_child in base_children {
                let key_l = base_child.key.to_ascii_lowercase();
                if let Some(&idx) = index.get(&key_l) {
                    if self_children[idx].is_section() && base_child.is_section() {
                        self_children[idx].merge_from_base(base_child);
                    }
                } else {
                    let idx = self_children.len();
                    self_children.push(base_child.clone());
                    index.insert(key_l, idx);
                }
            }
            return;
        }

        for base_child in base_children {
            // Match Valve's `Q_strcmp` / case-insensitive merge of matching keys:
            // if a section with the same name exists in `self`, merge recursively;
            // if a leaf with the same name already exists in `self`, keep `self`'s value!
            if let Some(existing) = self_children
                .iter_mut()
                .find(|c| c.key.eq_ignore_ascii_case(&base_child.key))
            {
                if existing.is_section() && base_child.is_section() {
                    existing.merge_from_base(base_child);
                }
            } else {
                self_children.push(base_child.clone());
            }
        }
    }

    /// Exact Valve `KeyValues::AppendIncludedKeys`: appends children from an `#include` file.
    pub fn append_from_include(&mut self, inc: &KvNode) {
        let (KvValue::Section(self_children), KvValue::Section(inc_children)) =
            (&mut self.value, &inc.value)
        else {
            return;
        };
        for child in inc_children {
            self_children.push(child.clone());
        }
    }

    /// Exact Valve `KeyValues::ProcessResolutionKeys(suffix)` (`BuildGroup.cpp:952`):
    /// For any child key ending with `suffix` (e.g. `"_minmode"`), overwrites the base key
    /// (stripping `suffix`) in place, recursively across all descendant sections!
    pub fn process_suffix_keys(&mut self, suffix: &str) {
        let Some(children) = self.children_mut() else {
            return;
        };
        let mut overrides: Vec<(String, KvValue)> = Vec::new();
        for child in children.iter_mut() {
            child.process_suffix_keys(suffix);
            if child.key.len() > suffix.len()
                && child.key[child.key.len() - suffix.len()..].eq_ignore_ascii_case(suffix)
            {
                let base_name = child.key[..child.key.len() - suffix.len()].to_owned();
                overrides.push((base_name, child.value.clone()));
            }
        }
        for (base_name, val) in overrides {
            if let Some(existing) = children
                .iter_mut()
                .find(|c| c.key.eq_ignore_ascii_case(&base_name))
            {
                existing.value = val;
            } else {
                children.push(KvNode {
                    key: base_name,
                    value: val,
                });
            }
        }
    }

    /// Apply TF2 VGUI conditional sub-blocks (e.g. `if_match { ... }`, `if_multiple_trains { ... }`,
    /// `if_wider { ... }`): when a child section's key is in `active_conditions`, its children
    /// override keys on the parent section (recursively).
    pub fn apply_condition_blocks(&mut self, active_conditions: &[&str]) {
        let Some(children) = self.children_mut() else {
            return;
        };
        // First recurse into normal sub-sections
        for child in children.iter_mut() {
            let is_cond = child.key.len() > 3
                && child.key[..3].eq_ignore_ascii_case("if_")
                && child.is_section();
            if !is_cond {
                child.apply_condition_blocks(active_conditions);
            }
        }
        // Collect active `if_*` block overrides in order
        let mut overrides: Vec<KvNode> = Vec::new();
        for child in children.iter() {
            if child.is_section()
                && active_conditions
                    .iter()
                    .any(|&cond| child.key.eq_ignore_ascii_case(cond))
            {
                overrides.extend(child.children().iter().cloned());
            }
        }
        for ov in overrides {
            if let Some(existing) = children
                .iter_mut()
                .find(|c| c.key.eq_ignore_ascii_case(&ov.key))
            {
                if existing.is_section() && ov.is_section() {
                    // `ov` overrides `existing`!
                    let mut merged = ov;
                    merged.merge_from_base(existing);
                    *existing = merged;
                } else {
                    existing.value = ov.value;
                }
            } else {
                children.push(ov);
            }
        }
    }
}

/// Load a KeyValues `.res` / `.txt` file from `VguiFs`, resolving `#base` and `#include`
/// directives recursively with exact Valve precedence.
pub fn load_kv_file(fs: &VguiFs, path: &str) -> Option<KvNode> {
    let loaded = fs.read_file(path)?;
    load_kv_from_loaded(fs, &loaded, 0)
}

fn load_kv_from_loaded(fs: &VguiFs, file: &LoadedFile, depth: usize) -> Option<KvNode> {
    let text = decode_source_text(&file.bytes);
    parse_kv_with_includes(&text, Some((fs, file)), depth)
}

/// Parse KeyValues directly from a string (no `#base`/`#include` resolution; great for unit tests).
pub fn parse_kv_str(text: &str) -> Option<KvNode> {
    parse_kv_with_includes(text, None, 0)
}

fn parse_kv_with_includes(
    text: &str,
    ctx: Option<(&VguiFs, &LoadedFile)>,
    depth: usize,
) -> Option<KvNode> {
    let mut tok = KvTokenizer::new(text);
    let mut include_paths: Vec<String> = Vec::new();
    let mut base_paths: Vec<String> = Vec::new();
    let mut roots: Vec<KvNode> = Vec::new();

    while let Some(t) = tok.next_token() {
        if !t.quoted && t.text.eq_ignore_ascii_case("#include") {
            if let Some(inc) = tok.next_token() {
                if !inc.text.is_empty() {
                    include_paths.push(inc.text);
                }
            }
            continue;
        }
        if !t.quoted && t.text.eq_ignore_ascii_case("#base") {
            if let Some(base) = tok.next_token() {
                if !base.text.is_empty() {
                    base_paths.push(base.text);
                }
            }
            continue;
        }
        if !t.quoted && (t.text == "}" || t.text == "{") {
            continue;
        }

        let key = t.text;
        let mut accepted = true;
        let mut next = tok.next_token()?;
        if next.is_conditional {
            accepted = evaluate_conditional(&next.text);
            next = tok.next_token()?;
        }
        if !next.quoted && next.text == "{" {
            let children = parse_section_body(&mut tok);
            if accepted {
                roots.push(KvNode {
                    key,
                    value: KvValue::Section(children),
                });
            }
        }
    }

    // Files that ONLY contain `#base "..."` (like `technohud/resource/clientscheme.res` or
    // `technohud/scripts/hudlayout.res`!) have an empty `roots` vec initially!
    let mut root = if roots.is_empty() {
        KvNode::new_section("")
    } else if roots.len() == 1 {
        roots.into_iter().next().unwrap()
    } else {
        // Valve merges multiple top-level sections or keeps first; combine same-name top sections
        let mut it = roots.into_iter();
        let mut first = it.next().unwrap();
        for extra in it {
            first.merge_from_base(&extra);
        }
        first
    };

    if let Some((fs, parent_file)) = ctx {
        if depth < MAX_INCLUDE_DEPTH {
            for inc_path in &include_paths {
                if let Some(inc_file) = fs.read_included_file(parent_file, inc_path) {
                    if let Some(inc_kv) = load_kv_from_loaded(fs, &inc_file, depth + 1) {
                        if root.key.is_empty() && !inc_kv.key.is_empty() {
                            root.key = inc_kv.key.clone();
                        }
                        root.append_from_include(&inc_kv);
                    }
                }
            }
            for base_path in &base_paths {
                if let Some(base_file) = fs.read_included_file(parent_file, base_path) {
                    if let Some(base_kv) = load_kv_from_loaded(fs, &base_file, depth + 1) {
                        if root.key.is_empty() && !base_kv.key.is_empty() {
                            root.key = base_kv.key.clone();
                        }
                        root.merge_from_base(&base_kv);
                    }
                }
            }
        }
    }

    Some(root)
}

fn parse_section_body(tok: &mut KvTokenizer<'_>) -> Vec<KvNode> {
    let mut out = Vec::new();
    while let Some(key_tok) = tok.next_token() {
        if !key_tok.quoted && key_tok.text == "}" {
            break;
        }
        if !key_tok.quoted && key_tok.text == "{" {
            // Stray nested block without key; consume cleanly
            let _ = parse_section_body(tok);
            continue;
        }
        let key = key_tok.text;
        let mut accepted = true;

        let Some(mut val_tok) = tok.next_token() else {
            break;
        };
        if val_tok.is_conditional {
            accepted = evaluate_conditional(&val_tok.text);
            let Some(real_val) = tok.next_token() else {
                break;
            };
            val_tok = real_val;
        }

        if !val_tok.quoted && val_tok.text == "}" {
            break;
        }

        if !val_tok.quoted && val_tok.text == "{" {
            let children = parse_section_body(tok);
            if accepted {
                out.push(KvNode {
                    key,
                    value: KvValue::Section(children),
                });
            }
        } else {
            // Leaf string value; check for optional trailing `[conditional]` on the SAME line!
            if let Some(cond_tok) = tok.peek_same_line_conditional() {
                accepted = accepted && evaluate_conditional(&cond_tok);
            }
            if accepted {
                out.push(KvNode::new_string(key, val_tok.text));
            }
        }
    }
    out
}

/// Evaluate Valve KeyValues conditionals (`KeyValues.cpp:2186-2216`):
/// On Linux desktop PC: `$WIN32` (IsPC!), `$LINUX`, `$POSIX` are TRUE;
/// `$X360`, `$OSX`, `$WINDOWS`, `$PS3`, `$GAMECONSOLE`, `$DECK` are FALSE.
pub fn evaluate_conditional(raw: &str) -> bool {
    let s = raw.trim().trim_start_matches('[').trim_end_matches(']').trim();
    if s.is_empty() {
        return true;
    }
    // Support compound `||` and `&&`
    if s.contains("||") {
        return s.split("||").any(evaluate_conditional);
    }
    if s.contains("&&") {
        return s.split("&&").all(evaluate_conditional);
    }
    let (neg, sym) = if let Some(rest) = s.strip_prefix('!') {
        (true, rest.trim())
    } else {
        (false, s)
    };
    let val = if sym.eq_ignore_ascii_case("$WIN32")
        || sym.eq_ignore_ascii_case("$LINUX")
        || sym.eq_ignore_ascii_case("$POSIX")
        || sym.eq_ignore_ascii_case("$ENGLISH")
    {
        true
    } else if sym.eq_ignore_ascii_case("$X360")
        || sym.eq_ignore_ascii_case("$OSX")
        || sym.eq_ignore_ascii_case("$WINDOWS")
        || sym.eq_ignore_ascii_case("$PS3")
        || sym.eq_ignore_ascii_case("$GAMECONSOLE")
        || sym.eq_ignore_ascii_case("$STEAMDECK")
        || sym.eq_ignore_ascii_case("$DECK")
        || sym.eq_ignore_ascii_case("$NO_STEAM")
    {
        false
    } else {
        false
    };
    val ^ neg
}

struct Token {
    text: String,
    quoted: bool,
    is_conditional: bool,
}

struct KvTokenizer<'a> {
    src: &'a str,
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> KvTokenizer<'a> {
    fn new(src: &'a str) -> Self {
        Self {
            src,
            bytes: src.as_bytes(),
            pos: 0,
        }
    }

    fn skip_ws_and_comments(&mut self) {
        let b = self.bytes;
        while self.pos < b.len() {
            let c = b[self.pos];
            if c.is_ascii_whitespace() {
                self.pos += 1;
                continue;
            }
            if c == b'/' && self.pos + 1 < b.len() && b[self.pos + 1] == b'/' {
                self.pos += 2;
                while self.pos < b.len() && b[self.pos] != b'\n' {
                    self.pos += 1;
                }
                continue;
            }
            if c == b'/' && self.pos + 1 < b.len() && b[self.pos + 1] == b'*' {
                self.pos += 2;
                while self.pos + 1 < b.len() && !(b[self.pos] == b'*' && b[self.pos + 1] == b'/') {
                    self.pos += 1;
                }
                self.pos = (self.pos + 2).min(b.len());
                continue;
            }
            break;
        }
    }

    /// Peek if the next token on the SAME line (before `\n`) is an unquoted `[...]` conditional.
    fn peek_same_line_conditional(&mut self) -> Option<String> {
        let save = self.pos;
        let b = self.bytes;
        while self.pos < b.len() {
            let c = b[self.pos];
            if c == b' ' || c == b'\t' || c == b'\r' {
                self.pos += 1;
                continue;
            }
            if c == b'[' {
                let start = self.pos;
                self.pos += 1;
                while self.pos < b.len() && b[self.pos] != b']' && b[self.pos] != b'\n' {
                    self.pos += 1;
                }
                if self.pos < b.len() && b[self.pos] == b']' {
                    self.pos += 1;
                    return Some(self.src[start..self.pos].to_owned());
                }
            }
            break;
        }
        self.pos = save;
        None
    }

    fn next_token(&mut self) -> Option<Token> {
        self.skip_ws_and_comments();
        let b = self.bytes;
        if self.pos >= b.len() {
            return None;
        }
        let c = b[self.pos];
        if c == b'{' || c == b'}' {
            self.pos += 1;
            return Some(Token {
                text: (c as char).to_string(),
                quoted: false,
                is_conditional: false,
            });
        }
        if c == b'"' {
            self.pos += 1;
            let start = self.pos;
            // Fast path: scan directly until `"` or `\` (both ASCII < 0x80, so every stop
            // position is guaranteed to be a valid UTF-8 char boundary in `self.src`!).
            while self.pos < b.len() {
                let ch = b[self.pos];
                if ch == b'"' || ch == b'\\' {
                    break;
                }
                self.pos += 1;
            }
            if self.pos < b.len() && b[self.pos] == b'"' {
                let text = self.src[start..self.pos].to_owned();
                self.pos += 1;
                return Some(Token {
                    text,
                    quoted: true,
                    is_conditional: false,
                });
            }
            if self.pos >= b.len() {
                return Some(Token {
                    text: self.src[start..self.pos].to_owned(),
                    quoted: true,
                    is_conditional: false,
                });
            }
            // Escaped-string path: still strictly O(N), slicing valid UTF-8 chunks directly.
            let mut out = String::from(&self.src[start..self.pos]);
            let mut chunk_start = self.pos;
            while self.pos < b.len() {
                let ch = b[self.pos];
                if ch == b'"' {
                    out.push_str(&self.src[chunk_start..self.pos]);
                    self.pos += 1;
                    chunk_start = self.pos;
                    break;
                }
                if ch == b'\\' && self.pos + 1 < b.len() {
                    let esc = match b[self.pos + 1] {
                        b'"' => Some('"'),
                        b'n' => Some('\n'),
                        b't' => Some('\t'),
                        b'\\' => Some('\\'),
                        _ => None,
                    };
                    if let Some(ec) = esc {
                        out.push_str(&self.src[chunk_start..self.pos]);
                        out.push(ec);
                        self.pos += 2;
                        chunk_start = self.pos;
                        continue;
                    }
                }
                self.pos += 1;
            }
            if chunk_start < self.pos && self.pos >= b.len() {
                out.push_str(&self.src[chunk_start..self.pos]);
            }
            return Some(Token {
                text: out,
                quoted: true,
                is_conditional: false,
            });
        }
        if c == b'[' {
            let start = self.pos;
            self.pos += 1;
            while self.pos < b.len() && b[self.pos] != b']' && b[self.pos] != b'\n' {
                self.pos += 1;
            }
            if self.pos < b.len() && b[self.pos] == b']' {
                self.pos += 1;
            }
            return Some(Token {
                text: self.src[start..self.pos].to_owned(),
                quoted: false,
                is_conditional: true,
            });
        }
        // Unquoted token
        let start = self.pos;
        while self.pos < b.len() {
            let ch = b[self.pos];
            if ch.is_ascii_whitespace() || ch == b'{' || ch == b'}' || ch == b'"' {
                break;
            }
            if ch == b'/' && self.pos + 1 < b.len() && (b[self.pos + 1] == b'/' || b[self.pos + 1] == b'*') {
                break;
            }
            self.pos += 1;
        }
        Some(Token {
            text: self.src[start..self.pos].to_owned(),
            quoted: false,
            is_conditional: false,
        })
    }
}

/// C-style `atoi` prefix parse (matches Valve `KeyValues::GetInt` / `Panel::ComputePos`).
pub fn parse_c_atoi(s: &str) -> Option<i32> {
    let s = s.trim_start();
    let mut chars = s.chars().peekable();
    let mut neg = false;
    if let Some(&c) = chars.peek() {
        if c == '-' {
            neg = true;
            chars.next();
        } else if c == '+' {
            chars.next();
        }
    }
    let mut val: i64 = 0;
    let mut any = false;
    while let Some(&c) = chars.peek() {
        if let Some(d) = c.to_digit(10) {
            any = true;
            val = val.saturating_mul(10).saturating_add(d as i64);
            chars.next();
        } else {
            break;
        }
    }
    if !any {
        return None;
    }
    let signed = if neg { -val } else { val };
    Some(signed.clamp(i32::MIN as i64, i32::MAX as i64) as i32)
}

/// C-style `atof` prefix parse (matches Valve `KeyValues::GetFloat` / `Panel::ComputePos`).
pub fn parse_c_atof(s: &str) -> Option<f32> {
    let s = s.trim_start();
    let bytes = s.as_bytes();
    let mut i = 0;
    if i < bytes.len() && (bytes[i] == b'-' || bytes[i] == b'+') {
        i += 1;
    }
    let mut digits = 0;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        i += 1;
        digits += 1;
    }
    if i < bytes.len() && bytes[i] == b'.' {
        i += 1;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
            digits += 1;
        }
    }
    if digits == 0 {
        return None;
    }
    s[..i].parse::<f32>().ok()
}
