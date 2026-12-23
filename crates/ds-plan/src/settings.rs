//! The settings file: one text file for both roles.
//!
//! `[section]` lines and `key = value` lines; `#` starts a comment at the start of a line or after a blank.
//! Strict: an unknown section or key, a key or section given twice, a value of the wrong type or out of range are
//! errors with the line number. Every key has a default ([`KEYS`], and [`SWITCHES`] for `[switches]`).
//! Environment variables are not read.

use crate::switches::SWITCHES;
use std::collections::BTreeMap;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Ty {
    /// Any one-line text; may be empty.
    Text,
    /// true or false
    Bool,
    /// Decimal digits, within the bounds.
    UInt(u64, u64),
    /// A decimal number within the bounds.
    Num(f64, f64),
}

#[derive(Clone, Copy, Debug)]
pub struct Key {
    pub section: &'static str,
    pub name: &'static str,
    pub ty: Ty,
    pub default: &'static str,
    pub help: &'static str,
}

/// Up to 2^40 MiB, so that bytes never overflow.
const MIBS: Ty = Ty::UInt(0, 1 << 40);

macro_rules! keys {
    ($($s:literal $n:literal $t:expr, $d:literal, $h:literal;)*) => {
        &[$(Key { section: $s, name: $n, ty: $t, default: $d, help: $h }),*]
    };
}

pub const KEYS: &[Key] = keys![
    "model" "dir" Ty::Text, "", "Folder of the model files.";
    "model" "drafter" Ty::Text, "", "Drafter file; empty = the one found in the folder.";
    "model" "mmproj" Ty::Text, "", "Picture encoder file; empty = the one found in the folder.";
    "model" "use_counts" Ty::Text, "", "Use-count file for the first resident set; empty = even.";
    "model" "context" Ty::UInt(1, 1 << 32), "1048576", "Longest conversation in positions.";
    "model" "seats" Ty::UInt(1, 64), "2", "Conversations whose KV is in VRAM at once.";
    "model" "cut" Ty::UInt(0, 1024), "20", "Layers below this number run on the main PC.";
    "model" "worker_split" Ty::UInt(0, 1024), "30", "Worker layers below this number run on its first GPU.";
    "main" "desktop_reserve_mib" MIBS, "3000", "VRAM left to the desktop and other programs.";
    "main" "context_mib" MIBS, "900", "VRAM of the CUDA context and graphs.";
    "main" "scratch_mib" MIBS, "150", "VRAM of the decode scratch buffers.";
    "main" "margin_mib" MIBS, "1500", "VRAM that stays free.";
    "main" "ring_slots" Ty::UInt(0, 4096), "48", "Experts the landing ring holds; 0 = no ring.";
    "main" "ram_other_mib" MIBS, "10490", "RAM of the operating system, other programs and the engine itself.";
    "main" "staging_mib" MIBS, "1240", "Page-locked staging, link and ring buffers.";
    "main" "pin_max_mib" MIBS, "65536", "Most RAM to page-lock (64 GiB was tested).";
    "main" "pin_piece_mib" MIBS, "4096", "Size of one page-locked allocation.";
    "worker" "context_mib" MIBS, "1500", "VRAM of the CUDA context and graphs, per GPU.";
    "worker" "scratch_mib" MIBS, "120", "VRAM of scratch and speculative side buffers, per GPU.";
    "worker" "margin_mib" MIBS, "590", "VRAM that stays free, per GPU.";
    "worker" "link_rows_mib" MIBS, "100", "VRAM of the rows going out over the link (last GPU).";
    "worker" "ram_other_mib" MIBS, "10967", "RAM of the operating system, other programs and the engine itself.";
    "worker" "ram_free_mib" MIBS, "8192", "RAM that stays unpinned and free.";
    "worker" "pin_piece_mib" MIBS, "16384", "Size of one page-locked allocation (22 GiB worked, 24 GiB failed).";
    "link" "listen" Ty::Text, "", "Address the worker listens on.";
    "link" "peer" Ty::Text, "", "Addresses of the worker as the main PC reaches it, comma separated.";
    "link" "key_file" Ty::Text, "", "File with this PC's link key.";
    "serve" "listen" Ty::Text, "", "Address of the HTTP API.";
    "serve" "model_name" Ty::Text, "deepseek-v4.1-flash", "Model name the API reports.";
];

pub const SECTIONS: &[&str] = &["model", "main", "worker", "link", "serve", "switches"];

fn lookup(section: &str, name: &str) -> Option<(Ty, &'static str)> {
    if section == "switches" {
        return SWITCHES.iter().find(|s| s.name == name).map(|s| (s.ty, s.default));
    }
    KEYS.iter().find(|k| k.section == section && k.name == name).map(|k| (k.ty, k.default))
}

/// The value as it is compared and written, or why it is not one.
fn canonical(ty: Ty, v: &str) -> Result<String, String> {
    match ty {
        Ty::Text => {
            if v.contains(['\n', '\r']) || v != v.trim() || v.starts_with('#') || v.contains(" #") || v.contains("\t#") {
                Err("text may not span lines, start or end with blanks, or hold a comment mark after a blank".into())
            } else {
                Ok(v.to_string())
            }
        }
        Ty::Bool => match v {
            "true" | "false" => Ok(v.to_string()),
            _ => Err(format!("'{v}' is not true or false")),
        },
        Ty::UInt(lo, hi) => {
            if v.is_empty() || !v.bytes().all(|b| b.is_ascii_digit()) {
                return Err(format!("'{v}' is not a whole number"));
            }
            match v.parse::<u64>() {
                Ok(x) if (lo..=hi).contains(&x) => Ok(x.to_string()),
                _ => Err(format!("{v} is outside {lo} to {hi}")),
            }
        }
        Ty::Num(lo, hi) => {
            let x: f64 = v.parse().map_err(|_| format!("'{v}' is not a number"))?;
            if !(lo..=hi).contains(&x) {
                return Err(format!("{v} is outside {lo} to {hi}"));
            }
            // -0 and 0 are one value
            Ok(format!("{}", x + 0.0))
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Error {
    pub line: usize,
    pub msg: String,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "line {}: {}", self.line, self.msg)
    }
}

impl std::error::Error for Error {}

/// All settings; what a file does not give has its default.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Settings {
    /// Only the values that differ from the default, in canonical form.
    changed: BTreeMap<(String, String), String>,
}

impl Settings {
    pub fn parse(text: &str) -> Result<Settings, Error> {
        let mut out = Settings::default();
        let mut section: Option<&str> = None;
        let mut sections = Vec::new();
        let mut seen = std::collections::HashSet::new();
        // PowerShell writes a byte order mark
        for (i, raw) in text.trim_start_matches('\u{feff}').split('\n').enumerate() {
            let fail = |msg: String| Err(Error { line: i + 1, msg });
            let mut line = raw.trim();
            let comment = line.char_indices().find(|&(at, c)| c == '#' && (at == 0 || line[..at].ends_with([' ', '\t'])));
            if let Some((at, _)) = comment {
                line = line[..at].trim_end();
            }
            if line.is_empty() {
                continue;
            }
            if let Some(rest) = line.strip_prefix('[') {
                let Some(name) = rest.strip_suffix(']') else { return fail("a section line is `[name]`".into()) };
                if !SECTIONS.contains(&name) {
                    return fail(format!("unknown section [{name}]"));
                }
                if sections.contains(&name) {
                    return fail(format!("section [{name}] is given twice"));
                }
                sections.push(name);
                section = Some(name);
                continue;
            }
            let Some((key, value)) = line.split_once('=') else { return fail("expected `key = value`".into()) };
            let (key, value) = (key.trim(), value.trim());
            let Some(section) = section else { return fail(format!("'{key}' stands before the first [section]")) };
            if lookup(section, key).is_none() {
                return fail(format!("unknown key '{key}' in [{section}]"));
            }
            if !seen.insert((section, key)) {
                return fail(format!("'{key}' is given twice"));
            }
            if let Err(msg) = out.set(section, key, value) {
                return fail(msg);
            }
        }
        Ok(out)
    }

    pub fn set(&mut self, section: &str, key: &str, value: &str) -> Result<(), String> {
        let (ty, default) = lookup(section, key).ok_or_else(|| format!("unknown key '{key}' in [{section}]"))?;
        let v = canonical(ty, value).map_err(|why| format!("{key}: {why}"))?;
        let id = (section.to_string(), key.to_string());
        if canonical(ty, default).as_ref() == Ok(&v) {
            self.changed.remove(&id);
        } else {
            self.changed.insert(id, v);
        }
        Ok(())
    }

    /// The value in canonical form. A key that does not exist is a bug in the caller.
    pub fn canonical(&self, section: &str, key: &str) -> String {
        if let Some(v) = self.changed.get(&(section.to_string(), key.to_string())) {
            return v.clone();
        }
        let (ty, default) = lookup(section, key).unwrap_or_else(|| panic!("no setting [{section}] {key}"));
        canonical(ty, default).unwrap_or_else(|why| panic!("default of [{section}] {key}: {why}"))
    }

    pub fn text(&self, section: &str, key: &str) -> String {
        self.canonical(section, key)
    }

    pub fn uint(&self, section: &str, key: &str) -> u64 {
        self.canonical(section, key).parse().unwrap_or_else(|_| panic!("[{section}] {key} is not a whole number"))
    }

    pub fn num(&self, section: &str, key: &str) -> f64 {
        self.canonical(section, key).parse().unwrap_or_else(|_| panic!("[{section}] {key} is not a number"))
    }

    pub fn flag(&self, section: &str, key: &str) -> bool {
        self.canonical(section, key) == "true"
    }

    /// A file that parses back to these settings, with every key and its sentence.
    pub fn to_text(&self) -> String {
        let mut out = String::new();
        for &section in SECTIONS {
            out.push_str(&format!("[{section}]\n"));
            let keys: Vec<(&str, &str)> = if section == "switches" {
                SWITCHES.iter().map(|s| (s.name, s.help)).collect()
            } else {
                KEYS.iter().filter(|k| k.section == section).map(|k| (k.name, k.help)).collect()
            };
            for (name, help) in keys {
                out.push_str(&format!("# {help}\n{name} = {}\n", self.canonical(section, name)));
            }
            out.push('\n');
        }
        out
    }
}
