use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

use crate::error::TokError;
use crate::pretok::{self, PreTokenizer};
use crate::util::{FxBuild, StrMap};

/// GGUF token type: normal token.
pub const TYPE_NORMAL: i32 = 1;
/// GGUF token type: control token (matched in text only when `parse_special` is true).
pub const TYPE_CONTROL: i32 = 3;
/// GGUF token type: user-defined token (matched in text always, e.g. `<think>`).
pub const TYPE_USER_DEFINED: i32 = 4;
/// GGUF token type: unused (a `[PADn]` filler; decodes to its own text, never matched).
pub const TYPE_UNUSED: i32 = 5;

// ------------------------------------------------------------------------------------- byte <-> char

/// The GPT-2 byte alphabet: bytes 0x21..=0x7E, 0xA1..=0xAC and 0xAE..=0xFF stand for themselves, the other 68
/// bytes (in increasing byte order) become U+0100, U+0101, ...
const fn build_byte_chars() -> [u16; 256] {
    let mut t = [0u16; 256];
    let mut n = 0u16;
    let mut b = 0usize;
    while b < 256 {
        let direct = (b >= 0x21 && b <= 0x7E) || (b >= 0xA1 && b <= 0xAC) || b >= 0xAE;
        if direct {
            t[b] = b as u16;
        } else {
            t[b] = 256 + n;
            n += 1;
        }
        b += 1;
    }
    t
}

const BYTE_CHARS: [u16; 256] = build_byte_chars();

const fn build_char_bytes() -> [i16; 0x144] {
    let mut t = [-1i16; 0x144];
    let mut b = 0usize;
    while b < 256 {
        t[BYTE_CHARS[b] as usize] = b as i16;
        b += 1;
    }
    t
}

const CHAR_BYTES: [i16; 0x144] = build_char_bytes();

/// The character the GPT-2 byte alphabet uses for byte `b` (for example `0x20` is `'Ġ'`, `0x0A` is `'Ċ'`).
pub fn byte_to_char(b: u8) -> char {
    char::from_u32(BYTE_CHARS[b as usize] as u32).expect("table holds scalar values")
}

/// The byte a character of the GPT-2 byte alphabet stands for, or `None` for any other character.
pub fn char_to_byte(c: char) -> Option<u8> {
    let cp = c as usize;
    if cp < CHAR_BYTES.len() && CHAR_BYTES[cp] >= 0 {
        Some(CHAR_BYTES[cp] as u8)
    } else {
        None
    }
}

// --------------------------------------------------------------------------------------------- config

/// Plain-data settings of a tokenizer (the GGUF `tokenizer.ggml.*` scalar keys).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TokenizerConfig {
    /// `tokenizer.ggml.pre`: `joyai-llm` / `deepseek3` (DeepSeek) or `qwen35` / `qwen4` (Qwen).
    pub pre: String,
    /// `tokenizer.ggml.bos_token_id`, when the model has one.
    pub bos_id: Option<u32>,
    /// `tokenizer.ggml.eos_token_id`.
    pub eos_id: Option<u32>,
    /// `tokenizer.ggml.padding_token_id`.
    pub pad_id: Option<u32>,
    /// `tokenizer.ggml.add_bos_token`: [`Tokenizer::encode`] puts the bos id in front. All three vocabularies: false.
    pub add_bos: bool,
    /// `tokenizer.ggml.add_eos_token`: [`Tokenizer::encode`] appends the eos id. All three vocabularies: false.
    pub add_eos: bool,
    /// When `Some`, overrides the default of the pre-tokenizer name (true only for `qwen4`): a whole pre-token
    /// piece that is itself a vocabulary entry becomes that one token without running merges.
    pub ignore_merges: Option<bool>,
}

impl TokenizerConfig {
    /// A configuration with the given pre-tokenizer name and no special ids or flags.
    pub fn new(pre: &str) -> TokenizerConfig {
        TokenizerConfig {
            pre: pre.to_string(),
            bos_id: None,
            eos_id: None,
            pad_id: None,
            add_bos: false,
            add_eos: false,
            ignore_merges: None,
        }
    }
}

// ----------------------------------------------------------------------------------- special tokens

struct TrieNode {
    children: Vec<(u8, u32)>, // sorted by byte
    terminal: Option<(u32, bool)>, // (token id, matched even without parse_special)
}

struct SpecialTrie {
    nodes: Vec<TrieNode>,
    first: [bool; 256],
    has_any: bool,
    has_always: bool,
}

impl SpecialTrie {
    fn new() -> SpecialTrie {
        SpecialTrie {
            nodes: vec![TrieNode { children: Vec::new(), terminal: None }],
            first: [false; 256],
            has_any: false,
            has_always: false,
        }
    }

    fn insert(&mut self, text: &[u8], id: u32, always: bool) {
        let mut n = 0usize;
        for &b in text {
            n = match self.nodes[n].children.binary_search_by_key(&b, |c| c.0) {
                Ok(i) => self.nodes[n].children[i].1 as usize,
                Err(i) => {
                    let new = self.nodes.len() as u32;
                    self.nodes.push(TrieNode { children: Vec::new(), terminal: None });
                    self.nodes[n].children.insert(i, (b, new));
                    new as usize
                }
            };
        }
        self.nodes[n].terminal = Some((id, always));
        self.first[text[0] as usize] = true;
        self.has_any = true;
        self.has_always |= always;
    }

    /// Longest literal at the start of `b` that is allowed under `parse_special`: (length, id).
    fn longest(&self, b: &[u8], parse_special: bool) -> Option<(usize, u32)> {
        let mut n = 0usize;
        let mut best = None;
        for (i, &c) in b.iter().enumerate() {
            match self.nodes[n].children.binary_search_by_key(&c, |x| x.0) {
                Ok(k) => n = self.nodes[n].children[k].1 as usize,
                Err(_) => break,
            }
            if let Some((id, always)) = self.nodes[n].terminal {
                if always || parse_special {
                    best = Some((i + 1, id));
                }
            }
        }
        best
    }
}

// ------------------------------------------------------------------------------------------ tokenizer

/// A byte-level BPE tokenizer.
///
/// Encoding follows the reference (`strata_tokenizer.py`): special-token literals are cut out of the raw text,
/// the rest is cut into pieces by the pre-tokenizer rule, every piece is turned into bytes and merged by
/// lowest rank first (ties: leftmost pair). Nothing is normalised.
pub struct Tokenizer {
    raw: Vec<u8>,
    raw_off: Vec<u32>,
    dec: Vec<u8>,
    dec_off: Vec<u32>,
    types: Vec<i32>,
    vocab: StrMap,
    max_raw_len: usize,
    merges: HashMap<u64, (u32, u32), FxBuild>,
    n_merges: usize,
    byte_ids: [u32; 256],
    rule: PreTokenizer,
    ignore_merges: bool,
    trie: SpecialTrie,
    cfg: TokenizerConfig,
}

#[inline]
fn pair_key(l: u32, r: u32) -> u64 {
    ((l as u64) << 32) | r as u64
}

/// Pieces up to this many bytes are merged by a plain scan; longer ones use a heap (O(n log n)).
const SCAN_MAX: usize = 48;

impl Tokenizer {
    /// Build a tokenizer from the GGUF arrays.
    ///
    /// * `tokens`: the vocabulary exactly as stored (UTF-8 text in the GPT-2 byte alphabet; control and
    ///   user-defined tokens hold their literal text).
    /// * `token_types`: `tokenizer.ggml.token_type` (1 normal, 3 control, 4 user-defined, 5 unused), or empty
    ///   (all normal, no special literals).
    /// * `merges`: `tokenizer.ggml.merges`, each `"left right"`; the line index is the rank.
    ///
    /// Errors (never panics): unknown pre-tokenizer, duplicate or non-UTF-8 tokens, a missing single-byte
    /// token, a merge that is not a pair / names a token outside the vocabulary / produces a token that is
    /// not in the vocabulary, special ids out of range.
    pub fn new<T: AsRef<[u8]>, M: AsRef<str>>(
        tokens: &[T],
        token_types: &[i32],
        merges: &[M],
        cfg: &TokenizerConfig,
    ) -> Result<Tokenizer, TokError> {
        let mut tk = Tokenizer::skeleton(tokens, token_types, cfg)?;
        let mut cat: Vec<u8> = Vec::new();
        for (index, m) in merges.iter().enumerate() {
            let m = m.as_ref();
            let mut parts = m.split(' ');
            let (a, b, extra) = (parts.next(), parts.next(), parts.next());
            let (a, b) = match (a, b, extra) {
                (Some(a), Some(b), None) => (a, b),
                _ => return Err(TokError::BadMerge { index }),
            };
            let l = tk.lookup(a.as_bytes()).ok_or(TokError::MergeOutsideVocab { index })?;
            let r = tk.lookup(b.as_bytes()).ok_or(TokError::MergeOutsideVocab { index })?;
            tk.add_merge(index, l, r, &mut cat)?;
        }
        tk.n_merges = merges.len();
        Ok(tk)
    }

    /// Like [`Tokenizer::new`] with the merges given as pairs of token ids (rank = index). A pair of ids is the
    /// same merge as the line `"text(left) text(right)"`.
    pub fn from_merge_ids<T: AsRef<[u8]>>(
        tokens: &[T],
        token_types: &[i32],
        merges: &[(u32, u32)],
        cfg: &TokenizerConfig,
    ) -> Result<Tokenizer, TokError> {
        let mut tk = Tokenizer::skeleton(tokens, token_types, cfg)?;
        let n = tk.types.len() as u32;
        let mut cat: Vec<u8> = Vec::new();
        for (index, &(l, r)) in merges.iter().enumerate() {
            if l >= n || r >= n {
                return Err(TokError::MergeIdOutOfRange { index });
            }
            tk.add_merge(index, l, r, &mut cat)?;
        }
        tk.n_merges = merges.len();
        Ok(tk)
    }

    fn add_merge(&mut self, index: usize, l: u32, r: u32, cat: &mut Vec<u8>) -> Result<(), TokError> {
        cat.clear();
        cat.extend_from_slice(self.raw_of(l));
        cat.extend_from_slice(self.raw_of(r));
        let merged = self.lookup(cat).ok_or(TokError::MergeResultMissing { index })?;
        // a pair listed twice keeps its last rank, like the reference's dict
        self.merges.insert(pair_key(l, r), (index as u32, merged));
        Ok(())
    }

    fn skeleton<T: AsRef<[u8]>>(
        tokens: &[T],
        token_types: &[i32],
        cfg: &TokenizerConfig,
    ) -> Result<Tokenizer, TokError> {
        let rule = PreTokenizer::from_name(&cfg.pre).ok_or_else(|| TokError::UnknownPreTokenizer(cfg.pre.clone()))?;
        let n = tokens.len();
        if n > u32::MAX as usize - 1 {
            return Err(TokError::VocabTooLarge);
        }
        if !token_types.is_empty() && token_types.len() != n {
            return Err(TokError::TypesLengthMismatch { tokens: n, types: token_types.len() });
        }
        for id in [cfg.bos_id, cfg.eos_id, cfg.pad_id].into_iter().flatten() {
            if id as usize >= n {
                return Err(TokError::SpecialIdOutOfRange { id });
            }
        }
        let types: Vec<i32> = if token_types.is_empty() { vec![TYPE_NORMAL; n] } else { token_types.to_vec() };

        let total: usize = tokens.iter().map(|t| t.as_ref().len()).sum();
        let mut raw = Vec::with_capacity(total);
        let mut raw_off = Vec::with_capacity(n + 1);
        raw_off.push(0u32);
        for t in tokens {
            raw.extend_from_slice(t.as_ref());
            raw_off.push(u32::try_from(raw.len()).map_err(|_| TokError::VocabTooLarge)?);
        }
        let mut tk = Tokenizer {
            raw,
            raw_off,
            dec: Vec::new(),
            dec_off: Vec::with_capacity(n + 1),
            types,
            vocab: StrMap::with_capacity(n),
            max_raw_len: 0,
            merges: HashMap::with_capacity_and_hasher(0, FxBuild::default()),
            n_merges: 0,
            byte_ids: [0; 256],
            rule,
            ignore_merges: cfg.ignore_merges.unwrap_or(cfg.pre == "qwen4"),
            trie: SpecialTrie::new(),
            cfg: cfg.clone(),
        };

        // vocabulary map (duplicates are an error) and decode bytes
        tk.dec_off.push(0);
        for id in 0..n as u32 {
            let text = &tk.raw[tk.raw_off[id as usize] as usize..tk.raw_off[id as usize + 1] as usize];
            let s = std::str::from_utf8(text).map_err(|_| TokError::TokenNotUtf8 { id })?;
            tk.max_raw_len = tk.max_raw_len.max(text.len());
            let (raw_ref, off_ref) = (&tk.raw, &tk.raw_off);
            let text_of = |i: u32| &raw_ref[off_ref[i as usize] as usize..off_ref[i as usize + 1] as usize];
            if let Some(first) = tk.vocab.insert(text, id, text_of) {
                return Err(TokError::DuplicateToken { first, second: id });
            }
            // decode bytes: control / user-defined tokens are literal text, every other token goes back through
            // the byte alphabet (a token with a character outside it falls back to its literal text)
            let ty = tk.types[id as usize];
            let mut bytes: Vec<u8> = Vec::new();
            if ty == TYPE_CONTROL || ty == TYPE_USER_DEFINED {
                bytes.extend_from_slice(text);
            } else {
                let mut ok = true;
                for c in s.chars() {
                    match char_to_byte(c) {
                        Some(b) => bytes.push(b),
                        None => {
                            ok = false;
                            break;
                        }
                    }
                }
                if !ok {
                    bytes.clear();
                    bytes.extend_from_slice(text);
                }
            }
            tk.dec.extend_from_slice(&bytes);
            tk.dec_off.push(u32::try_from(tk.dec.len()).map_err(|_| TokError::VocabTooLarge)?);
            if (ty == TYPE_CONTROL || ty == TYPE_USER_DEFINED) && !text.is_empty() {
                tk.trie.insert(text, id, ty == TYPE_USER_DEFINED);
            }
        }
        for b in 0..=255u8 {
            let mut buf = [0u8; 4];
            let s = byte_to_char(b).encode_utf8(&mut buf);
            tk.byte_ids[b as usize] = tk.lookup(s.as_bytes()).ok_or(TokError::MissingByteToken(b))?;
        }
        Ok(tk)
    }

    #[inline]
    fn raw_of(&self, id: u32) -> &[u8] {
        &self.raw[self.raw_off[id as usize] as usize..self.raw_off[id as usize + 1] as usize]
    }

    #[inline]
    fn lookup(&self, text: &[u8]) -> Option<u32> {
        let (raw, off) = (&self.raw, &self.raw_off);
        self.vocab.get(text, |i| &raw[off[i as usize] as usize..off[i as usize + 1] as usize])
    }

    // ------------------------------------------------------------------------------------ accessors

    /// Number of tokens.
    pub fn vocab_size(&self) -> usize {
        self.types.len()
    }

    /// Number of merge rules given at construction.
    pub fn merge_count(&self) -> usize {
        self.n_merges
    }

    /// The id of the token whose stored text (GGUF form) is `text`.
    pub fn token_id(&self, text: &str) -> Option<u32> {
        self.lookup(text.as_bytes())
    }

    /// The GGUF type of a token.
    pub fn token_type(&self, id: u32) -> Option<i32> {
        self.types.get(id as usize).copied()
    }

    /// The bytes a token stands for (a multi-byte character can be split across tokens).
    pub fn token_bytes(&self, id: u32) -> Option<&[u8]> {
        let i = id as usize;
        if i < self.types.len() {
            Some(&self.dec[self.dec_off[i] as usize..self.dec_off[i + 1] as usize])
        } else {
            None
        }
    }

    /// The configuration the tokenizer was built with.
    pub fn config(&self) -> &TokenizerConfig {
        &self.cfg
    }

    /// The beginning-of-sequence id, if the model has one.
    pub fn bos_id(&self) -> Option<u32> {
        self.cfg.bos_id
    }

    /// The end-of-sequence id, if the model has one.
    pub fn eos_id(&self) -> Option<u32> {
        self.cfg.eos_id
    }

    /// The splitting rule in use.
    pub fn pre_tokenizer(&self) -> PreTokenizer {
        self.rule
    }

    /// Whether whole-piece vocabulary matches skip the merges (`qwen4`).
    pub fn ignore_merges(&self) -> bool {
        self.ignore_merges
    }

    /// The pre-tokenizer pieces of `text` (no special-token handling, no BPE).
    pub fn pre_tokenize<'a>(&self, text: &'a str) -> Vec<&'a str> {
        pretok::pieces(self.rule, text)
    }

    // -------------------------------------------------------------------------------------- encode

    /// Tokenize `text`.
    ///
    /// With `parse_special` false only user-defined tokens (type 4: `<think>`, `｜DSML｜`, ...) are matched in
    /// the text; with true the control tokens (type 3: `<|im_start|>`, `<｜User｜>`, ...) too. The longest
    /// literal at the leftmost position wins. The bos / eos ids are added when the configuration says so.
    /// Use [`Tokenizer::encode_into`] to build prompts from segments without bos / eos.
    ///
    /// Limit: a single pre-token piece of 4 GiB or more is not supported (the merge heap indexes with `u32`).
    pub fn encode(&self, text: &str, parse_special: bool) -> Vec<u32> {
        let mut out = Vec::with_capacity(text.len() / 3 + 4);
        if self.cfg.add_bos {
            out.extend(self.cfg.bos_id);
        }
        self.encode_into(text, parse_special, &mut out);
        if self.cfg.add_eos {
            out.extend(self.cfg.eos_id);
        }
        out
    }

    /// Append the ids of `text` to `out` (no bos / eos). Byte-pair merging never crosses the end of `text`, so
    /// encoding data and protocol text as separate segments gives the same ids as a segment-wise reference.
    pub fn encode_into(&self, text: &str, parse_special: bool, out: &mut Vec<u32>) {
        let usable = if parse_special { self.trie.has_any } else { self.trie.has_always };
        if !usable {
            self.encode_plain(text, out);
            return;
        }
        let b = text.as_bytes();
        let mut pos = 0;
        let mut seg = 0;
        while pos < b.len() {
            if self.trie.first[b[pos] as usize] {
                if let Some((len, id)) = self.trie.longest(&b[pos..], parse_special) {
                    if seg < pos {
                        self.encode_plain(&text[seg..pos], out);
                    }
                    out.push(id);
                    pos += len;
                    seg = pos;
                    continue;
                }
            }
            pos += 1;
        }
        if seg < b.len() {
            self.encode_plain(&text[seg..], out);
        }
    }

    fn encode_plain(&self, text: &str, out: &mut Vec<u32>) {
        let mut scratch: Vec<u32> = Vec::new();
        let mut mapped: Vec<u8> = Vec::new();
        self.rule.split(text, &mut |piece| self.encode_piece(piece, &mut scratch, &mut mapped, out));
    }

    fn encode_piece(&self, piece: &str, scratch: &mut Vec<u32>, mapped: &mut Vec<u8>, out: &mut Vec<u32>) {
        let bytes = piece.as_bytes();
        if self.ignore_merges && bytes.len() <= self.max_raw_len {
            mapped.clear();
            let mut buf = [0u8; 4];
            for &b in bytes {
                mapped.extend_from_slice(byte_to_char(b).encode_utf8(&mut buf).as_bytes());
            }
            if let Some(id) = self.lookup(mapped) {
                out.push(id);
                return;
            }
        }
        scratch.clear();
        scratch.extend(bytes.iter().map(|&b| self.byte_ids[b as usize]));
        if scratch.len() > 1 {
            if scratch.len() <= SCAN_MAX {
                self.bpe_scan(scratch);
            } else {
                self.bpe_heap(scratch);
            }
        }
        out.extend_from_slice(scratch);
    }

    /// Merge by lowest rank first, leftmost on ties, rescanning after every merge.
    fn bpe_scan(&self, syms: &mut Vec<u32>) {
        loop {
            let mut best: Option<(u32, usize, u32)> = None; // (rank, index, merged)
            for i in 0..syms.len() - 1 {
                if let Some(&(rank, merged)) = self.merges.get(&pair_key(syms[i], syms[i + 1])) {
                    if best.map_or(true, |(r, _, _)| rank < r) {
                        best = Some((rank, i, merged));
                    }
                }
            }
            match best {
                Some((_, i, merged)) => {
                    syms[i] = merged;
                    syms.remove(i + 1);
                    if syms.len() < 2 {
                        return;
                    }
                }
                None => return,
            }
        }
    }

    /// The same merges in the same order as `bpe_scan`, in O(n log n): symbols in a linked list, candidate
    /// pairs in a min-heap keyed (rank, left position).
    fn bpe_heap(&self, syms: &mut Vec<u32>) {
        const NONE: u32 = u32::MAX;
        let n = syms.len();
        let mut next: Vec<u32> = (1..=n as u32).collect();
        next[n - 1] = NONE;
        let mut prev: Vec<u32> = (0..n as u32).map(|i| i.wrapping_sub(1)).collect();
        prev[0] = NONE;
        // heap entries: (rank, left, right, left id, right id)
        let mut heap: BinaryHeap<Reverse<(u32, u32, u32, u32, u32)>> = BinaryHeap::with_capacity(n);
        let push = |heap: &mut BinaryHeap<Reverse<(u32, u32, u32, u32, u32)>>, syms: &[u32], l: u32, r: u32| {
            if let Some(&(rank, _)) = self.merges.get(&pair_key(syms[l as usize], syms[r as usize])) {
                heap.push(Reverse((rank, l, r, syms[l as usize], syms[r as usize])));
            }
        };
        for i in 0..n as u32 - 1 {
            push(&mut heap, syms, i, i + 1);
        }
        while let Some(Reverse((_, l, r, lid, rid))) = heap.pop() {
            if syms[l as usize] != lid || syms[r as usize] != rid || next[l as usize] != r {
                continue; // stale: one of the two symbols has been merged away since
            }
            let merged = match self.merges.get(&pair_key(lid, rid)) {
                Some(&(_, m)) => m,
                None => continue,
            };
            syms[l as usize] = merged;
            syms[r as usize] = NONE; // dead
            let nr = next[r as usize];
            next[l as usize] = nr;
            if nr != NONE {
                prev[nr as usize] = l;
                push(&mut heap, syms, l, nr);
            }
            let pl = prev[l as usize];
            if pl != NONE {
                push(&mut heap, syms, pl, l);
            }
        }
        let mut res = Vec::with_capacity(n);
        let mut i = 0u32;
        while i != NONE {
            res.push(syms[i as usize]);
            i = next[i as usize];
        }
        *syms = res;
    }

    // -------------------------------------------------------------------------------------- decode

    /// The bytes of `ids` joined. A multi-byte character may be cut at either end of a partial sequence, so the
    /// result is not always valid UTF-8; use [`Tokenizer::decode_lossy`] or [`StreamDecoder`] for text.
    pub fn decode(&self, ids: &[u32]) -> Result<Vec<u8>, TokError> {
        let mut out = Vec::with_capacity(ids.len() * 4);
        for &id in ids {
            out.extend_from_slice(self.token_bytes(id).ok_or(TokError::BadTokenId(id))?);
        }
        Ok(out)
    }

    /// `decode` as text: invalid bytes become U+FFFD.
    pub fn decode_lossy(&self, ids: &[u32]) -> Result<String, TokError> {
        Ok(String::from_utf8_lossy(&self.decode(ids)?).into_owned())
    }

    /// A streaming decoder over this vocabulary.
    pub fn stream_decoder(&self) -> StreamDecoder<'_> {
        StreamDecoder { tok: self, pending: Vec::new() }
    }
}

/// Turns a stream of token ids into text. A character that is split across tokens (an emoji, a rare Han
/// character) is held back until its last byte arrives, so every returned `String` is whole characters.
/// Bytes that can never become valid UTF-8 are emitted as U+FFFD at once; a sequence still incomplete at
/// [`StreamDecoder::finish`] becomes one U+FFFD (the same as `bytes.decode("utf-8", "replace")`).
pub struct StreamDecoder<'a> {
    tok: &'a Tokenizer,
    pending: Vec<u8>,
}

impl StreamDecoder<'_> {
    /// Add one token; returns the text that became complete (possibly empty).
    pub fn push(&mut self, id: u32) -> Result<String, TokError> {
        let b = self.tok.token_bytes(id).ok_or(TokError::BadTokenId(id))?;
        self.pending.extend_from_slice(b);
        let mut out = String::new();
        let mut start = 0;
        loop {
            match std::str::from_utf8(&self.pending[start..]) {
                Ok(s) => {
                    out.push_str(s);
                    start = self.pending.len();
                    break;
                }
                Err(e) => {
                    let good = e.valid_up_to();
                    out.push_str(std::str::from_utf8(&self.pending[start..start + good]).expect("valid prefix"));
                    start += good;
                    match e.error_len() {
                        Some(n) => {
                            out.push('\u{FFFD}');
                            start += n;
                        }
                        None => break, // incomplete at the end: hold it back
                    }
                }
            }
        }
        self.pending.drain(..start);
        Ok(out)
    }

    /// End of stream: an incomplete character left over becomes U+FFFD.
    pub fn finish(&mut self) -> String {
        let s = if self.pending.is_empty() { String::new() } else { "\u{FFFD}".to_string() };
        self.pending.clear();
        s
    }

    /// Number of bytes held back.
    pub fn pending_bytes(&self) -> usize {
        self.pending.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A toy byte-level vocabulary: the 256 byte tokens, then merges for "ab", "abc", "Ġa", "ĠabĠ"-style tests.
    pub(crate) fn toy(pre: &str) -> Tokenizer {
        let mut tokens: Vec<String> = (0..=255u8).map(|b| byte_to_char(b).to_string()).collect();
        let mut merges: Vec<String> = Vec::new();
        for (l, r) in [("a", "b"), ("ab", "c"), ("Ġ", "a"), ("b", "c"), ("Ġa", "b")] {
            tokens.push(format!("{l}{r}"));
            merges.push(format!("{l} {r}"));
        }
        let mut types = vec![TYPE_NORMAL; tokens.len()];
        for t in ["<|im_end|>", "<think>", "<｜User｜>"] {
            tokens.push(t.to_string());
            types.push(if t == "<think>" { TYPE_USER_DEFINED } else { TYPE_CONTROL });
        }
        let mut cfg = TokenizerConfig::new(pre);
        cfg.eos_id = Some(tokens.len() as u32 - 3);
        Tokenizer::new(&tokens, &types, &merges, &cfg).expect("toy vocabulary is valid")
    }

    #[test]
    fn byte_alphabet() {
        assert_eq!(byte_to_char(b'a'), 'a');
        assert_eq!(byte_to_char(0x00), '\u{100}');
        assert_eq!(byte_to_char(0x0A), 'Ċ');
        assert_eq!(byte_to_char(0x20), 'Ġ');
        assert_eq!(byte_to_char(0x7F), 'ġ');
        assert_eq!(byte_to_char(0xA0), 'ł');
        assert_eq!(byte_to_char(0xAD), 'Ń');
        for b in 0..=255u8 {
            assert_eq!(char_to_byte(byte_to_char(b)), Some(b));
        }
        assert_eq!(char_to_byte('你'), None);
    }

    #[test]
    fn merges_by_rank_not_by_position() {
        let t = toy("qwen35");
        let id = |s: &str| t.token_id(s).unwrap();
        // "abc": ab (rank 0) first, then abc (rank 1)
        assert_eq!(t.encode("abc", false), [id("abc")]);
        // " ab": ab (rank 0) merges before Ġa (rank 2), so Ġab (rank 4: Ġa+b) can never form
        assert_eq!(t.encode(" ab", false), [id("Ġ"), id("ab")]);
        // "bc" alone: b+c (rank 3)
        assert_eq!(t.encode("bc", false), [id("bc")]);
        assert_eq!(t.decode(&t.encode("abc ab bc", false)).unwrap(), b"abc ab bc");
    }

    #[test]
    fn heap_and_scan_agree() {
        let t = toy("qwen35");
        let mut s = String::new();
        let mut x: u32 = 12345;
        for _ in 0..4000 {
            x = x.wrapping_mul(1664525).wrapping_add(1013904223);
            s.push(['a', 'b', 'c', 'a', 'b'][(x >> 24) as usize % 5]);
        }
        let syms: Vec<u32> = s.bytes().map(|b| t.byte_ids[b as usize]).collect();
        let mut a = syms.clone();
        let mut b = syms.clone();
        t.bpe_scan(&mut a);
        t.bpe_heap(&mut b);
        assert_eq!(a, b);
        assert!(a.len() < syms.len());
        // the scan path used in the heap's size range as well
        for len in [2usize, 3, 10, 47, 48, 49, 100] {
            let mut a = syms[..len].to_vec();
            let mut b = syms[..len].to_vec();
            t.bpe_scan(&mut a);
            t.bpe_heap(&mut b);
            assert_eq!(a, b, "len {len}");
        }
    }

    #[test]
    fn special_tokens() {
        let t = toy("qwen35");
        let im_end = t.token_id("<|im_end|>").unwrap();
        let think = t.token_id("<think>").unwrap();
        let user = t.token_id("<｜User｜>").unwrap();
        assert_eq!(t.encode("a<|im_end|>b", true)[1], im_end);
        // control token is plain text when parse_special is off, user-defined is always matched
        assert!(!t.encode("a<|im_end|>b", false).contains(&im_end));
        assert_eq!(t.encode("<think>", false), [think]);
        assert_eq!(t.encode("x<｜User｜>y", true).len(), 3);
        assert!(t.encode("x<｜User｜>y", true).contains(&user));
        // near miss stays text
        assert!(!t.encode("<|im_en", true).contains(&im_end));
        assert_eq!(t.decode(&t.encode("<|im_en", true)).unwrap(), b"<|im_en");
        assert_eq!(t.decode(&[im_end]).unwrap(), b"<|im_end|>");
    }

    #[test]
    fn empty_and_roundtrip() {
        let t = toy("joyai-llm");
        assert!(t.encode("", true).is_empty());
        let s = "héllo 你好 😀 \r\n\t x12345 <|im_end|>!";
        assert_eq!(t.decode(&t.encode(s, true)).unwrap(), s.as_bytes());
        assert_eq!(t.decode_lossy(&t.encode(s, false)).unwrap(), s);
    }

    #[test]
    fn eos_flag() {
        let tokens: Vec<String> = (0..=255u8).map(|b| byte_to_char(b).to_string()).collect();
        let mut cfg = TokenizerConfig::new("qwen35");
        cfg.bos_id = Some(65);
        cfg.eos_id = Some(66);
        cfg.add_bos = true;
        cfg.add_eos = true;
        let t = Tokenizer::new::<_, &str>(&tokens, &[], &[], &cfg).unwrap();
        let ids = t.encode("x", false);
        assert_eq!(ids.first(), Some(&65));
        assert_eq!(ids.last(), Some(&66));
        let mut v = Vec::new();
        t.encode_into("x", false, &mut v);
        assert_eq!(v.len(), 1);
    }

    #[test]
    fn stream_decoder_holds_back_split_characters() {
        let t = toy("qwen35");
        // 😀 = F0 9F 98 80 : one byte token each
        let ids: Vec<u32> = "a😀b".bytes().map(|b| t.byte_ids[b as usize]).collect();
        let mut d = t.stream_decoder();
        let mut got = Vec::new();
        for &id in &ids {
            got.push(d.push(id).unwrap());
        }
        assert_eq!(got, ["a", "", "", "", "😀", "b"]);
        assert_eq!(d.finish(), "");
        // truncated at the end
        let mut d = t.stream_decoder();
        assert_eq!(d.push(t.byte_ids[0xE4]).unwrap(), "");
        assert_eq!(d.pending_bytes(), 1);
        assert_eq!(d.finish(), "\u{FFFD}");
        // bytes that can never be valid are replaced at once
        let mut d = t.stream_decoder();
        assert_eq!(d.push(t.byte_ids[0xFF]).unwrap(), "\u{FFFD}");
        assert_eq!(d.pending_bytes(), 0);
        // an invalid lead followed by ASCII: replacement then the ASCII
        let mut d = t.stream_decoder();
        assert_eq!(d.push(t.byte_ids[0xE4]).unwrap(), "");
        assert_eq!(d.push(t.byte_ids[b'x' as usize]).unwrap(), "\u{FFFD}x");
    }

    #[test]
    fn stream_equals_lossy_on_random_bytes() {
        let t = toy("qwen35");
        let mut x: u32 = 7;
        for _ in 0..200 {
            let mut ids = Vec::new();
            for _ in 0..40 {
                x = x.wrapping_mul(1664525).wrapping_add(1013904223);
                let b = match (x >> 28) % 4 {
                    0 => 0x80 + ((x >> 8) & 0x7F) as u8,
                    1 => 0xC0 + ((x >> 8) & 0x3F) as u8,
                    _ => b'a' + ((x >> 8) % 26) as u8,
                };
                ids.push(t.byte_ids[b as usize]);
            }
            let mut d = t.stream_decoder();
            let mut s = String::new();
            for &id in &ids {
                s.push_str(&d.push(id).unwrap());
            }
            s.push_str(&d.finish());
            assert_eq!(s, t.decode_lossy(&ids).unwrap());
        }
    }

    #[test]
    fn malformed_input_is_an_error() {
        let tokens: Vec<String> = (0..=255u8).map(|b| byte_to_char(b).to_string()).collect();
        let cfg = TokenizerConfig::new("qwen35");
        let none: [&str; 0] = [];
        // unknown pre-tokenizer
        assert_eq!(
            Tokenizer::new(&tokens, &[], &none, &TokenizerConfig::new("gpt2")).err(),
            Some(TokError::UnknownPreTokenizer("gpt2".into()))
        );
        // bad merge line
        assert_eq!(Tokenizer::new(&tokens, &[], &["a"], &cfg).err(), Some(TokError::BadMerge { index: 0 }));
        assert_eq!(Tokenizer::new(&tokens, &[], &["a b c"], &cfg).err(), Some(TokError::BadMerge { index: 0 }));
        // merge names unknown token
        assert_eq!(
            Tokenizer::new(&tokens, &[], &["a zz"], &cfg).err(),
            Some(TokError::MergeOutsideVocab { index: 0 })
        );
        // merge result missing from the vocabulary
        assert_eq!(
            Tokenizer::new(&tokens, &[], &["a b"], &cfg).err(),
            Some(TokError::MergeResultMissing { index: 0 })
        );
        // id merges out of range
        assert_eq!(
            Tokenizer::from_merge_ids(&tokens, &[], &[(0, 999)], &cfg).err(),
            Some(TokError::MergeIdOutOfRange { index: 0 })
        );
        // duplicate token
        let mut dup = tokens.clone();
        dup.push("a".to_string());
        assert_eq!(
            Tokenizer::new(&dup, &[], &none, &cfg).err(),
            Some(TokError::DuplicateToken { first: b'a' as u32, second: 256 })
        );
        // missing byte token
        assert_eq!(Tokenizer::new(&tokens[..255], &[], &none, &cfg).err(), Some(TokError::MissingByteToken(255)));
        // types length
        assert_eq!(
            Tokenizer::new(&tokens, &[1, 1], &none, &cfg).err(),
            Some(TokError::TypesLengthMismatch { tokens: 256, types: 2 })
        );
        // not UTF-8
        let mut bad: Vec<Vec<u8>> = tokens.iter().map(|s| s.as_bytes().to_vec()).collect();
        bad.push(vec![0xFF, 0xFE]);
        assert_eq!(Tokenizer::new(&bad, &[], &none, &cfg).err(), Some(TokError::TokenNotUtf8 { id: 256 }));
        // special id out of range
        let mut c2 = cfg.clone();
        c2.eos_id = Some(300);
        assert_eq!(Tokenizer::new(&tokens, &[], &none, &c2).err(), Some(TokError::SpecialIdOutOfRange { id: 300 }));
        // bad id in decode
        let t = Tokenizer::new(&tokens, &[], &none, &cfg).unwrap();
        assert_eq!(t.decode(&[0, 256]).err(), Some(TokError::BadTokenId(256)));
        assert_eq!(t.token_bytes(256), None);
        // errors print
        assert!(TokError::BadTokenId(3).to_string().contains('3'));
    }

    #[test]
    fn ignore_merges_whole_piece() {
        // "abc" is a vocab entry, but make the merges unable to reach it: with ignore_merges it is one token
        let mut tokens: Vec<String> = (0..=255u8).map(|b| byte_to_char(b).to_string()).collect();
        tokens.push("abc".to_string());
        let mut cfg = TokenizerConfig::new("qwen4");
        let none: [&str; 0] = [];
        let t = Tokenizer::new(&tokens, &[], &none, &cfg).unwrap();
        assert!(t.ignore_merges());
        assert_eq!(t.encode("abc", false), [256]);
        assert_eq!(t.encode("abcd", false).len(), 4);
        cfg.ignore_merges = Some(false);
        let t = Tokenizer::new(&tokens, &[], &none, &cfg).unwrap();
        assert_eq!(t.encode("abc", false).len(), 3);
    }
}

#[cfg(test)]
mod review_tests {
    use super::tests::toy;
    use super::*;

    /// Longest literal wins; an allowed shorter literal is used when the longer one is a control token and
    /// `parse_special` is off; adjacent and repeated literals; truncated literal at the end.
    #[test]
    fn special_literals_longest_match_and_adjacency() {
        let mut tokens: Vec<String> = (0..=255u8).map(|b| byte_to_char(b).to_string()).collect();
        let mut types = vec![TYPE_NORMAL; 256];
        for (t, ty) in [("<a>", TYPE_USER_DEFINED), ("<a>b", TYPE_CONTROL), ("<a>bc", TYPE_CONTROL), ("世", TYPE_CONTROL)] {
            tokens.push(t.to_string());
            types.push(ty);
        }
        let none: [&str; 0] = [];
        let t = Tokenizer::new(&tokens, &types, &none, &TokenizerConfig::new("qwen35")).unwrap();
        let (a, ab, abc, e) = (256, 257, 258, 259);
        assert_eq!(t.encode("<a>bc", true), [abc]);
        assert_eq!(t.encode("<a>b", true), [ab]);
        // without parse_special only the user-defined "<a>" is cut out; "bc" stays text
        assert_eq!(t.encode("<a>bc", false), [a, t.byte_ids[b'b' as usize], t.byte_ids[b'c' as usize]]);
        assert_eq!(t.encode("<a><a>世<a>", true), [a, a, e, a]);
        assert_eq!(t.encode("世", false).len(), 3, "control token is plain text without parse_special");
        assert_eq!(t.decode(&t.encode("<a", true)).unwrap(), b"<a");
        assert_eq!(t.decode(&t.encode("<a世>", true)).unwrap(), "<a世>".as_bytes());
    }

    /// A control token with empty text must not hang or panic the trie.
    #[test]
    fn empty_special_text_is_ignored() {
        let mut tokens: Vec<String> = (0..=255u8).map(|b| byte_to_char(b).to_string()).collect();
        tokens.push(String::new());
        let mut types = vec![TYPE_NORMAL; 256];
        types.push(TYPE_CONTROL);
        let none: [&str; 0] = [];
        let t = Tokenizer::new(&tokens, &types, &none, &TokenizerConfig::new("joyai-llm")).unwrap();
        assert_eq!(t.encode("hi", true).len(), 2);
    }

    /// Merging never crosses a special literal, and `encode_into` appends to existing ids.
    #[test]
    fn segments_do_not_merge_across_a_literal_and_encode_into_appends() {
        let t = toy("qwen35");
        let im = t.token_id("<|im_end|>").unwrap();
        let (a, b) = (t.encode("a", false), t.encode("b", false));
        assert_eq!(t.encode("a<|im_end|>b", true), [a, vec![im], b].concat());
        let mut v = vec![7u32];
        t.encode_into("ab", false, &mut v);
        assert_eq!(v, [7, t.token_id("ab").unwrap()]);
    }

    /// A pair listed twice keeps its last rank (documented behaviour).
    #[test]
    fn duplicate_merge_pair_keeps_last_rank() {
        let mut tokens: Vec<String> = (0..=255u8).map(|b| byte_to_char(b).to_string()).collect();
        tokens.push("ab".into());
        let t = Tokenizer::new(&tokens, &[], &["a b", "a b"], &TokenizerConfig::new("qwen35")).unwrap();
        assert_eq!(t.merge_count(), 2);
        assert_eq!(t.encode("ab", false), [256]);
    }

    /// Ids merges and text merges give the same tokenizer.
    #[test]
    fn id_merges_equal_text_merges() {
        let mut tokens: Vec<String> = (0..=255u8).map(|b| byte_to_char(b).to_string()).collect();
        tokens.push("ab".into());
        tokens.push("abc".into());
        let cfg = TokenizerConfig::new("joyai-llm");
        let t1 = Tokenizer::new(&tokens, &[], &["a b", "ab c"], &cfg).unwrap();
        let t2 = Tokenizer::from_merge_ids(&tokens, &[], &[(b'a' as u32, b'b' as u32), (256, b'c' as u32)], &cfg).unwrap();
        for s in ["abc", "ababc", "cab", ""] {
            assert_eq!(t1.encode(s, false), t2.encode(s, false));
        }
    }

    /// An empty vocabulary is an error, not a panic.
    #[test]
    fn empty_vocabulary_is_an_error() {
        let none: [&str; 0] = [];
        let r = Tokenizer::new(&none, &[], &none, &TokenizerConfig::new("qwen35"));
        assert_eq!(r.err(), Some(TokError::MissingByteToken(0)));
    }
}
