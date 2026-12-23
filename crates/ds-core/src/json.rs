//! JSON values. Objects keep the order of their keys, integers keep every digit, and [`Json::dump`] writes the
//! same text as Python's `json.dumps(value, ensure_ascii=False)` (chat templates put such text into prompts).

use std::collections::HashMap;
use std::fmt;

/// Deepest nesting the reader accepts.
pub const MAX_DEPTH: usize = 200;

#[derive(Clone, Debug, PartialEq)]
pub enum Json {
    Null,
    Bool(bool),
    /// An integer in its shortest decimal form, any size.
    Int(String),
    Float(f64),
    Str(String),
    Arr(Vec<Json>),
    Obj(Vec<(String, Json)>),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JsonError {
    /// Byte offset in the text.
    pub at: usize,
    pub what: &'static str,
}

impl fmt::Display for JsonError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} at byte {}", self.what, self.at)
    }
}

impl std::error::Error for JsonError {}

/// Spacing of the written text.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Style {
    /// `{"a":1,"b":[2,3]}`
    Compact,
    /// `{"a": 1, "b": [2, 3]}`, the default of Python's `json.dumps`.
    Python,
}

impl Json {
    pub fn parse(text: &str) -> Result<Json, JsonError> {
        let mut p = Parser { s: text.as_bytes(), text, i: 0 };
        p.space();
        let v = p.value(0)?;
        p.space();
        if p.i != p.s.len() {
            return p.err("extra text after the value");
        }
        Ok(v)
    }

    pub fn str(s: impl Into<String>) -> Json {
        Json::Str(s.into())
    }

    pub fn int(v: impl Into<i64>) -> Json {
        Json::Int(v.into().to_string())
    }

    pub fn uint(v: u64) -> Json {
        Json::Int(v.to_string())
    }

    pub fn obj<K: Into<String>>(items: impl IntoIterator<Item = (K, Json)>) -> Json {
        Json::Obj(items.into_iter().map(|(k, v)| (k.into(), v)).collect())
    }

    pub fn arr(items: impl IntoIterator<Item = Json>) -> Json {
        Json::Arr(items.into_iter().collect())
    }

    /// The value under `key` of an object; `None` for a missing key and for anything that is not an object.
    pub fn get(&self, key: &str) -> Option<&Json> {
        match self {
            Json::Obj(o) => o.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    /// Like [`Json::get`], with `null` taken as missing.
    pub fn given(&self, key: &str) -> Option<&Json> {
        self.get(key).filter(|v| !v.is_null())
    }

    /// Sets a key of an object (a new key goes to the end). Does nothing for other values.
    pub fn set(&mut self, key: &str, value: Json) {
        if let Json::Obj(o) = self {
            match o.iter_mut().find(|(k, _)| k == key) {
                Some(e) => e.1 = value,
                None => o.push((key.to_string(), value)),
            }
        }
    }

    pub fn is_null(&self) -> bool {
        matches!(self, Json::Null)
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Json::Bool(b) => Some(*b),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Json::Str(s) => Some(s),
            _ => None,
        }
    }

    pub fn as_arr(&self) -> Option<&[Json]> {
        match self {
            Json::Arr(a) => Some(a),
            _ => None,
        }
    }

    pub fn as_obj(&self) -> Option<&[(String, Json)]> {
        match self {
            Json::Obj(o) => Some(o),
            _ => None,
        }
    }

    /// An integer that fits; a float with a whole value counts (`1.0`).
    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Json::Int(t) => t.parse().ok(),
            Json::Float(f) if f.fract() == 0.0 && f.abs() < 9.0e15 => Some(*f as i64),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Json::Int(t) => t.parse().ok(),
            Json::Float(f) => Some(*f),
            _ => None,
        }
    }

    pub fn dump(&self, style: Style) -> String {
        let mut out = String::new();
        self.write(style, &mut out);
        out
    }

    pub fn write(&self, style: Style, out: &mut String) {
        let (comma, colon) = match style {
            Style::Compact => (",", ":"),
            Style::Python => (", ", ": "),
        };
        match self {
            Json::Null => out.push_str("null"),
            Json::Bool(true) => out.push_str("true"),
            Json::Bool(false) => out.push_str("false"),
            Json::Int(t) => out.push_str(t),
            Json::Float(f) => out.push_str(&float_text(*f)),
            Json::Str(s) => write_str(s, out),
            Json::Arr(a) => {
                out.push('[');
                for (i, v) in a.iter().enumerate() {
                    if i > 0 {
                        out.push_str(comma);
                    }
                    v.write(style, out);
                }
                out.push(']');
            }
            Json::Obj(o) => {
                out.push('{');
                for (i, (k, v)) in o.iter().enumerate() {
                    if i > 0 {
                        out.push_str(comma);
                    }
                    write_str(k, out);
                    out.push_str(colon);
                    v.write(style, out);
                }
                out.push('}');
            }
        }
    }
}

impl fmt::Display for Json {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.dump(Style::Compact))
    }
}

/// Writes a string literal; characters outside ASCII stay as they are.
pub fn write_str(s: &str, out: &mut String) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
}

/// The text of a float as Python's `repr` writes it: the shortest digits that read back to the same value,
/// with an exponent below 1e-4 and from 1e16 on.
pub fn float_text(x: f64) -> String {
    if x.is_nan() {
        return "NaN".into();
    }
    if x.is_infinite() {
        return if x > 0.0 { "Infinity".into() } else { "-Infinity".into() };
    }
    let e = format!("{x:e}");
    let (mant, exp) = e.split_once('e').expect("exponent form");
    let exp: i32 = exp.parse().expect("exponent");
    let (sign, mant) = match mant.strip_prefix('-') {
        Some(m) => ("-", m),
        None => ("", mant),
    };
    let digits: String = mant.chars().filter(|c| *c != '.').collect();
    let n = digits.len() as i32;
    let body = if (-4..16).contains(&exp) {
        if exp < 0 {
            format!("0.{}{}", "0".repeat((-exp - 1) as usize), digits)
        } else if n <= exp + 1 {
            format!("{}{}.0", digits, "0".repeat((exp + 1 - n) as usize))
        } else {
            let (a, b) = digits.split_at((exp + 1) as usize);
            format!("{a}.{b}")
        }
    } else {
        let point = if n > 1 { format!("{}.{}", &digits[..1], &digits[1..]) } else { digits.clone() };
        format!("{point}e{}{:02}", if exp < 0 { '-' } else { '+' }, exp.abs())
    };
    format!("{sign}{body}")
}

struct Parser<'a> {
    s: &'a [u8],
    text: &'a str,
    i: usize,
}

impl Parser<'_> {
    fn err<T>(&self, what: &'static str) -> Result<T, JsonError> {
        Err(JsonError { at: self.i, what })
    }

    fn space(&mut self) {
        while matches!(self.s.get(self.i), Some(b' ' | b'\t' | b'\n' | b'\r')) {
            self.i += 1;
        }
    }

    fn word(&mut self, w: &str, v: Json) -> Result<Json, JsonError> {
        if self.s[self.i..].starts_with(w.as_bytes()) {
            self.i += w.len();
            Ok(v)
        } else {
            self.err("not a JSON value")
        }
    }

    fn value(&mut self, depth: usize) -> Result<Json, JsonError> {
        if depth > MAX_DEPTH {
            return self.err("nested too deep");
        }
        match self.s.get(self.i) {
            None => self.err("the text ends where a value should be"),
            Some(b'{') => self.object(depth),
            Some(b'[') => self.array(depth),
            Some(b'"') => Ok(Json::Str(self.string()?)),
            Some(b't') => self.word("true", Json::Bool(true)),
            Some(b'f') => self.word("false", Json::Bool(false)),
            Some(b'n') => self.word("null", Json::Null),
            Some(b'-' | b'0'..=b'9') => self.number(),
            Some(_) => self.err("not a JSON value"),
        }
    }

    fn object(&mut self, depth: usize) -> Result<Json, JsonError> {
        self.i += 1;
        let mut o: Vec<(String, Json)> = Vec::new();
        // Keys seen so far, once the object is big enough for a search to cost more than the map.
        let mut seen: HashMap<String, usize> = HashMap::new();
        self.space();
        if self.s.get(self.i) == Some(&b'}') {
            self.i += 1;
            return Ok(Json::Obj(o));
        }
        loop {
            self.space();
            if self.s.get(self.i) != Some(&b'"') {
                return self.err("a key in double quotes is missing");
            }
            let k = self.string()?;
            self.space();
            if self.s.get(self.i) != Some(&b':') {
                return self.err("':' is missing after a key");
            }
            self.i += 1;
            self.space();
            let v = self.value(depth + 1)?;
            // As in Python: the last value of a repeated key wins and keeps the key's first place.
            if o.len() == 16 && seen.is_empty() {
                seen = o.iter().enumerate().map(|(i, (k, _))| (k.clone(), i)).collect();
            }
            let old = if o.len() < 16 { o.iter().position(|(q, _)| *q == k) } else { seen.get(&k).copied() };
            match old {
                Some(i) => o[i].1 = v,
                None => {
                    if o.len() >= 16 {
                        seen.insert(k.clone(), o.len());
                    }
                    o.push((k, v));
                }
            }
            self.space();
            match self.s.get(self.i) {
                Some(b',') => self.i += 1,
                Some(b'}') => {
                    self.i += 1;
                    return Ok(Json::Obj(o));
                }
                _ => return self.err("',' or '}' is missing"),
            }
        }
    }

    fn array(&mut self, depth: usize) -> Result<Json, JsonError> {
        self.i += 1;
        let mut a = Vec::new();
        self.space();
        if self.s.get(self.i) == Some(&b']') {
            self.i += 1;
            return Ok(Json::Arr(a));
        }
        loop {
            self.space();
            a.push(self.value(depth + 1)?);
            self.space();
            match self.s.get(self.i) {
                Some(b',') => self.i += 1,
                Some(b']') => {
                    self.i += 1;
                    return Ok(Json::Arr(a));
                }
                _ => return self.err("',' or ']' is missing"),
            }
        }
    }

    fn digits(&mut self) -> usize {
        let from = self.i;
        while matches!(self.s.get(self.i), Some(b'0'..=b'9')) {
            self.i += 1;
        }
        self.i - from
    }

    fn number(&mut self) -> Result<Json, JsonError> {
        let from = self.i;
        if self.s[self.i] == b'-' {
            self.i += 1;
        }
        let lead = self.i;
        if self.digits() == 0 {
            return self.err("a digit is missing");
        }
        if self.s[lead] == b'0' && self.i - lead > 1 {
            self.i = lead;
            return self.err("a number starts with 0");
        }
        let mut float = false;
        if self.s.get(self.i) == Some(&b'.') {
            float = true;
            self.i += 1;
            if self.digits() == 0 {
                return self.err("a digit is missing after '.'");
            }
        }
        if matches!(self.s.get(self.i), Some(b'e' | b'E')) {
            float = true;
            self.i += 1;
            if matches!(self.s.get(self.i), Some(b'+' | b'-')) {
                self.i += 1;
            }
            if self.digits() == 0 {
                return self.err("a digit is missing in the exponent");
            }
        }
        let t = &self.text[from..self.i];
        if float {
            Ok(Json::Float(t.parse().map_err(|_| JsonError { at: from, what: "not a number" })?))
        } else {
            Ok(Json::Int(if t == "-0" { "0".into() } else { t.into() }))
        }
    }

    fn hex4(&mut self) -> Result<u32, JsonError> {
        let Some(h) = self.s.get(self.i..self.i + 4) else {
            return self.err("\\u needs four hex digits");
        };
        let mut v = 0;
        for &c in h {
            let Some(d) = (c as char).to_digit(16) else {
                return self.err("\\u needs four hex digits");
            };
            v = v * 16 + d;
        }
        self.i += 4;
        Ok(v)
    }

    fn string(&mut self) -> Result<String, JsonError> {
        self.i += 1;
        let mut out = String::new();
        loop {
            let from = self.i;
            while !matches!(self.s.get(self.i), None | Some(b'"' | b'\\' | 0..=0x1f)) {
                self.i += 1;
            }
            // Cuts are at ASCII bytes, so the slice is whole characters.
            out.push_str(&self.text[from..self.i]);
            match self.s.get(self.i) {
                None => return self.err("a string has no end"),
                Some(b'"') => {
                    self.i += 1;
                    return Ok(out);
                }
                Some(b'\\') => {
                    self.i += 1;
                    let c = self.s.get(self.i).copied();
                    self.i += 1;
                    match c {
                        Some(b'"') => out.push('"'),
                        Some(b'\\') => out.push('\\'),
                        Some(b'/') => out.push('/'),
                        Some(b'b') => out.push('\u{8}'),
                        Some(b'f') => out.push('\u{c}'),
                        Some(b'n') => out.push('\n'),
                        Some(b'r') => out.push('\r'),
                        Some(b't') => out.push('\t'),
                        Some(b'u') => {
                            let mut v = self.hex4()?;
                            // A pair of surrogates is one character; half a pair becomes U+FFFD.
                            if (0xd800..0xdc00).contains(&v) && self.s[self.i..].starts_with(b"\\u") {
                                let back = self.i;
                                self.i += 2;
                                let low = self.hex4()?;
                                if (0xdc00..0xe000).contains(&low) {
                                    v = 0x10000 + ((v - 0xd800) << 10) + (low - 0xdc00);
                                } else {
                                    self.i = back;
                                }
                            }
                            out.push(char::from_u32(v).unwrap_or('\u{fffd}'));
                        }
                        _ => {
                            self.i -= 1;
                            return self.err("unknown escape");
                        }
                    }
                }
                Some(_) => return self.err("a control character inside a string"),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn py(t: &str) -> String {
        Json::parse(t).unwrap().dump(Style::Python)
    }

    #[test]
    fn reads_and_writes_like_python() {
        assert_eq!(py(r#" {"b":1,"a":[true,null,-0,1.0,"x\u00e9\n"]} "#), "{\"b\": 1, \"a\": [true, null, 0, 1.0, \"x\u{e9}\\n\"]}");
        assert_eq!(py(r#"{"a":1,"b":2,"a":3}"#), r#"{"a": 3, "b": 2}"#);
        assert_eq!(py(r#""\ud83d\ude00\ud800x\u001f\u007f/\/""#), "\"\u{1f600}\u{fffd}x\\u001f\u{7f}//\"");
        assert_eq!(py("123456789012345678901234567890"), "123456789012345678901234567890");
        assert_eq!(Json::parse("[1,{}, []]").unwrap().to_string(), "[1,{},[]]");
        let big = format!("{{{}}}", (0..40).map(|i| format!("\"k{}\":{i}", i % 30)).collect::<Vec<_>>().join(","));
        let v = Json::parse(&big).unwrap();
        assert_eq!((v.as_obj().unwrap().len(), v.get("k3").unwrap().as_i64(), v.get("k29").unwrap().as_i64()), (30, Some(33), Some(29)));
    }

    #[test]
    fn floats_look_like_python() {
        for (t, want) in [
            ("1e5", "100000.0"), ("1E-7", "1e-07"), ("0.0001", "0.0001"), ("0.00001234", "1.234e-05"), ("1e16", "1e+16"),
            ("1234567890123456.0", "1234567890123456.0"), ("12345678901234567.0", "1.2345678901234568e+16"), ("-0.0", "-0.0"),
            ("0.1", "0.1"), ("123.456", "123.456"), ("5e-324", "5e-324"), ("1.7976931348623157e308", "1.7976931348623157e+308"), ("1e22", "1e+22"),
        ] {
            assert_eq!(py(t), want, "{t}");
        }
    }

    #[test]
    fn rejects_what_is_not_json() {
        for t in ["", "{", "[1,]", "{\"a\":1,}", "01", "1.", ".5", "+1", "1e", "nul", "\"a", "\"\\x\"", "\"\t\"", "1 2", "{a:1}", "NaN", "\"\\u12\"", "-"] {
            assert!(Json::parse(t).is_err(), "{t}");
        }
        assert!(Json::parse(&"[".repeat(100_000)).is_err());
        assert!(Json::parse(&format!("{}{}", "[".repeat(MAX_DEPTH), "]".repeat(MAX_DEPTH))).is_ok());
    }

    #[test]
    fn helpers() {
        let mut v = Json::obj([("a", Json::int(1)), ("n", Json::Null)]);
        v.set("a", Json::str("x"));
        v.set("z", Json::uint(u64::MAX));
        assert_eq!(v.to_string(), r#"{"a":"x","n":null,"z":18446744073709551615}"#);
        assert!(v.given("n").is_none() && v.get("n").is_some() && v.get("q").is_none());
        assert_eq!((Json::Float(2.0).as_i64(), Json::Float(2.5).as_i64(), Json::int(7).as_f64()), (Some(2), None, Some(7.0)));
    }
}
