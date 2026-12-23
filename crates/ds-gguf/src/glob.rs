//! Tiny name matcher used by `GgufSet::find`.

/// Match `name` against `pattern`.
///
/// `*` matches any run of characters (also dots), `?` exactly one character,
/// `#` one or more ASCII digits (so `blk.#.ffn_up_exps.weight` is "every layer's up experts").
/// Everything else matches itself.
pub fn glob_match(pattern: &str, name: &str) -> bool {
    m(pattern.as_bytes(), name.as_bytes())
}

fn m(p: &[u8], s: &[u8]) -> bool {
    match p.first() {
        None => s.is_empty(),
        Some(b'*') => {
            // collapse runs of '*'
            let mut rest = &p[1..];
            while rest.first() == Some(&b'*') {
                rest = &rest[1..];
            }
            if rest.is_empty() {
                return true;
            }
            (0..=s.len()).any(|i| m(rest, &s[i..]))
        }
        Some(b'?') => !s.is_empty() && m(&p[1..], &s[1..]),
        Some(b'#') => {
            let d = s.iter().take_while(|c| c.is_ascii_digit()).count();
            (1..=d).rev().any(|k| m(&p[1..], &s[k..]))
        }
        Some(&c) => s.first() == Some(&c) && m(&p[1..], &s[1..]),
    }
}

/// Group key of a tensor name: every all-digit dot component becomes `N`
/// (`blk.12.ffn_up_exps.weight` -> `blk.N.ffn_up_exps.weight`), like the dump tool's family table.
pub fn family_key(name: &str) -> String {
    name.split('.')
        .map(|c| if !c.is_empty() && c.bytes().all(|b| b.is_ascii_digit()) { "N" } else { c })
        .collect::<Vec<_>>()
        .join(".")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matching() {
        assert!(glob_match("blk.#.ffn_up_exps.weight", "blk.0.ffn_up_exps.weight"));
        assert!(glob_match("blk.#.ffn_up_exps.weight", "blk.39.ffn_up_exps.weight"));
        assert!(!glob_match("blk.#.ffn_up_exps.weight", "blk..ffn_up_exps.weight"));
        assert!(!glob_match("blk.#.ffn_up_exps.weight", "blk.x.ffn_up_exps.weight"));
        assert!(glob_match("blk.*.ffn_*_exps.weight", "blk.7.ffn_gate_exps.weight"));
        assert!(glob_match("*", ""));
        assert!(glob_match("a?c", "abc"));
        assert!(!glob_match("a?c", "ac"));
        assert!(!glob_match("blk.#.x", "blk.1.xy"));
        assert!(glob_match("token_embd.weight", "token_embd.weight"));
    }

    #[test]
    fn families() {
        assert_eq!(family_key("blk.12.ffn_up_exps.weight"), "blk.N.ffn_up_exps.weight");
        assert_eq!(family_key("output.weight"), "output.weight");
        assert_eq!(family_key("v.blk.3.attn_out.bias"), "v.blk.N.attn_out.bias");
    }
}
