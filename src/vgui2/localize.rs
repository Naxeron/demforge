//! Valve VGUI2 localized string table (`resource/tf_english.txt` + custom HUD overrides)
//! and `%variable%` dialog-variable interpolation.

use crate::vgui2::fs::VguiFs;
use crate::vgui2::kv::{load_kv_file, KvValue};
use std::collections::HashMap;

#[derive(Debug, Default, Clone)]
pub struct LocalizeTable {
    /// Lowercased token name (without leading `#`) -> UTF-8 localized text.
    tokens: HashMap<String, String>,
}

impl LocalizeTable {
    pub fn load(fs: &VguiFs) -> Self {
        let mut table = Self::default();
        // Load base Valve localization first, then custom overrides
        for path in [
            "resource/tf_english.txt",
            "resource/chat_english.txt",
            "resource/valve_english.txt",
        ] {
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
        table
    }

    pub fn insert(&mut self, key: &str, val: impl Into<String>) {
        let k = key.strip_prefix('#').unwrap_or(key).to_ascii_lowercase();
        self.tokens.insert(k, val.into());
    }

    /// Resolve `#TokenName` (returning original string if not found or not `#`-prefixed).
    pub fn lookup<'a>(&'a self, text: &'a str) -> &'a str {
        if let Some(key) = text.strip_prefix('#') {
            let key_l = key.to_ascii_lowercase();
            if let Some(val) = self.tokens.get(&key_l) {
                return val.as_str();
            }
        }
        text
    }

    /// Resolve `#TokenName` AND substitute `%var%` dialog variables (case-insensitive) plus
    /// `%%` -> `%` escapes (exact Valve `EditablePanel` / `ILocalize::ConstructString` behavior,
    /// e.g. `#TF_Ubercharge` = `"ÜBERCHARGE: %charge%%"` -> `"ÜBERCHARGE: 100%"`!).
    pub fn resolve_text(&self, raw: &str, vars: &HashMap<String, String>) -> String {
        let base = self.lookup(raw);
        if !base.contains('%') {
            return base.to_owned();
        }
        let mut out = String::with_capacity(base.len() + 16);
        let bytes = base.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            if bytes[i] == b'%' {
                // Find closing `%`
                if let Some(rel_end) = base[i + 1..].find('%') {
                    let var_name = &base[i + 1..i + 1 + rel_end];
                    if var_name.is_empty() {
                        out.push('%');
                        i += 2;
                        continue;
                    }
                    let var_l = var_name.to_ascii_lowercase();
                    if let Some(val) = vars.get(&var_l) {
                        out.push_str(val);
                        i += rel_end + 2;
                        continue;
                    }
                    // Handle TF2's `%charge%%` where the text after the closing `%` is a literal `%`
                    // (Wait: `%charge%` matched above, and the trailing `%` is emitted as literal!).
                    // If unknown dialog variable (e.g. `%killername%` when not set), emit empty string
                    // just like Valve's `EditablePanel::SetDialogVariable` / `Label::PerformLayout`!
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
        out
    }
}
