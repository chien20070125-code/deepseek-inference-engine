//! Hostile and broken files are refused with an error, never a panic.

use ds_st::{Dtype, StSet, MAX_HEADER};
use std::path::PathBuf;

/// A fresh folder under the target directory.
fn folder(name: &str) -> PathBuf {
    let d = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(name);
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// A file with this header length field, header and data.
fn raw(dir: &std::path::Path, name: &str, len: u64, header: &[u8], data: usize) -> PathBuf {
    let mut b = len.to_le_bytes().to_vec();
    b.extend_from_slice(header);
    b.extend(std::iter::repeat(7u8).take(data));
    let p = dir.join(name);
    std::fs::write(&p, b).unwrap();
    p
}

fn file(dir: &std::path::Path, name: &str, header: &str, data: usize) -> PathBuf {
    raw(dir, name, header.len() as u64, header.as_bytes(), data)
}

fn entry(name: &str, dtype: &str, shape: &str, a: u64, b: u64) -> String {
    format!(r#""{name}":{{"dtype":"{dtype}","shape":{shape},"data_offsets":[{a},{b}]}}"#)
}

fn refused(paths: &[PathBuf], what: &str) {
    match StSet::open_files(paths) {
        Ok(_) => panic!("accepted: {what}"),
        Err(e) => assert!(e.0.contains(what), "wanted '{what}', got '{e}'"),
    }
}

#[test]
fn a_good_file_is_read() {
    let d = folder("good");
    // Data order differs from the order in the header; a scalar and an empty tensor are fine.
    let h = format!(
        r#"{{"__metadata__":{{"format":"pt"}},{},{},{}}}   "#,
        entry("b", "F32", "[]", 6, 10),
        entry("a", "BF16", "[3,1]", 0, 6),
        entry("z", "U8", "[0,4]", 10, 10)
    );
    let s = StSet::open_files(&[file(&d, "m.safetensors", &h, 10)]).unwrap();
    assert_eq!(s.tensors().len(), 3);
    let a = s.require("a").unwrap();
    assert_eq!((a.dtype, a.shape.clone(), a.len, a.elements()), (Dtype::BF16, vec![3, 1], 6, 3));
    assert_eq!(s.read(a).unwrap(), vec![7u8; 6]);
    let mut two = [0u8; 2];
    s.read_range(a, 4, &mut two).unwrap();
    assert!(s.read_range(a, 5, &mut two).is_err());
    assert!(s.read_range(a, u64::MAX, &mut two).is_err());
    assert!(s.get("c").is_none() && s.require("c").is_err());
}

#[test]
fn header_lengths_past_the_end_or_too_large() {
    let d = folder("lengths");
    refused(&[raw(&d, "a", 1000, b"{}", 0)], "header length");
    refused(&[raw(&d, "b", u64::MAX, b"{}", 0)], "header length");
    // A 100 MB header that is really there.
    let n = 100u64 << 20;
    assert!(n > MAX_HEADER);
    let p = d.join("c");
    std::fs::write(&p, n.to_le_bytes()).unwrap();
    std::fs::OpenOptions::new().write(true).open(&p).unwrap().set_len(8 + n).unwrap();
    refused(&[p.clone()], "header length");
    std::fs::remove_file(p).unwrap();
    let p = d.join("short");
    std::fs::write(&p, [1, 2, 3]).unwrap();
    assert!(StSet::open_files(&[p]).is_err());
}

#[test]
fn bad_ranges_sizes_and_names() {
    let d = folder("ranges");
    let cases: Vec<(String, usize, &str)> = vec![
        (format!("{{{}}}", entry("a", "U8", "[8]", 0, 8)), 4, "outside the file"),
        (format!("{{{}}}", entry("a", "U8", "[8]", 8, 0)), 8, "outside the file"),
        (format!("{{{}}}", entry("a", "U8", "[8]", u64::MAX - 7, u64::MAX)), 8, "outside the file"),
        (format!("{{{},{}}}", entry("a", "U8", "[8]", 0, 8), entry("b", "U8", "[8]", 4, 12)), 12, "overlaps"),
        (format!("{{{},{}}}", entry("a", "U8", "[8]", 0, 8), entry("b", "U8", "[8]", 0, 8)), 8, "overlaps"),
        (format!("{{{},{}}}", entry("a", "U8", "[4]", 0, 4), entry("b", "U8", "[4]", 8, 12)), 12, "hole"),
        (format!("{{{}}}", entry("a", "U8", "[4]", 0, 4)), 8, "cover 4 of 8"),
        (format!("{{{}}}", entry("a", "F32", "[3]", 0, 8)), 8, "does not match"),
        (format!("{{{}}}", entry("a", "F32", "[4294967296,4294967296]", 0, 8)), 8, "does not match"),
        (format!("{{{}}}", entry("a", "U8", "[1,1,1,1,1,1,1,1,1]", 0, 1)), 1, "bad shape"),
        (format!("{{{}}}", entry("a", "U8", "[-1]", 0, 1)), 1, "not a size"),
        (format!("{{{}}}", entry("a", "U8", "[1.5]", 0, 1)), 1, "not a size"),
        (format!("{{{}}}", entry("a", "U9", "[1]", 0, 1)), 1, "unknown dtype"),
        (r#"{"a":{"dtype":"U8","shape":[1]}}"#.into(), 1, "field is missing"),
        (r#"{"a":{"dtype":"U8","shape":[1],"data_offsets":[0]}}"#.into(), 1, "not a pair"),
        (r#"{"a":{"dtype":"U8","shape":[1],"data_offsets":[0,1],"x":1}}"#.into(), 1, "unknown field"),
        (r#"{"a":{"dtype":"U8","dtype":"U8","shape":[1],"data_offsets":[0,1]}}"#.into(), 1, "name twice"),
        (format!("{{{},{}}}", entry("a", "U8", "[1]", 0, 1), entry("a", "U8", "[1]", 1, 2)), 2, "name twice: a"),
        // The same name written with an escape.
        (format!("{{{},{}}}", entry("a", "U8", "[1]", 0, 1), entry("\\u0061", "U8", "[1]", 1, 2)), 2, "name twice: a"),
        (r#"{"a":5}"#.into(), 0, "not a JSON object"),
        ("[]".into(), 0, "not a JSON object"),
        ("{".into(), 0, "key is missing"),
        (r#"{"a"#.into(), 0, "no end"),
        (r#"{"a\"#.into(), 0, "no end"),
        (r#"{"a":[1}"#.into(), 0, "no end"),
        (r#"{"a":]}"#.into(), 0, "tensor a"),
        (r#"{"__metadata__":[}]}"#.into(), 0, "bad JSON"),
        ("{} x".into(), 0, "extra text"),
        (format!(r#"{{"a":{}}}"#, "[".repeat(200_000)), 0, "no end"),
        (format!(r#"{{"__metadata__":{}{}}}"#, "[".repeat(200_000), "]".repeat(200_000)), 0, "bad JSON"),
    ];
    for (i, (header, data, what)) in cases.iter().enumerate() {
        refused(&[file(&d, &format!("{i}"), header, *data)], what);
    }
    refused(&[raw(&d, "utf", 3, &[b'{', 0xff, b'}'], 0)], "UTF-8");
    let one = format!("{{{}}}", entry("a", "U8", "[1]", 0, 1));
    refused(&[file(&d, "x", &one, 1), file(&d, "y", &one, 1)], "name twice: a");
}

#[test]
fn the_index_and_the_files_must_agree() {
    let d = folder("index");
    file(&d, "m.safetensors", &format!("{{{}}}", entry("a", "U8", "[1]", 0, 1)), 1);
    let index = d.join("model.safetensors.index.json");
    let open = |map: &str| {
        std::fs::write(&index, format!(r#"{{"metadata":{{}},"weight_map":{{{map}}}}}"#)).unwrap();
        StSet::open_dir(&d).map(|s| s.tensors().len()).map_err(|e| e.0)
    };
    assert_eq!(open(r#""a":"m.safetensors""#), Ok(1));
    for (map, what) in [
        (r#""a":"m.safetensors","a":"m.safetensors""#, "name twice"),
        (r#""a":"m.safetensors","b":"m.safetensors""#, "b is not in"),
        (r#""b":"m.safetensors""#, "b is not in"),
        (r#""a":"../index/m.safetensors""#, "bad file name"),
        (r#""a":"C:m.safetensors""#, "bad file name"),
        (r#""a":"gone.safetensors""#, "gone.safetensors"),
        (r#""a":1"#, "no file name"),
        ("", "names no tensor"),
    ] {
        let e = open(map).unwrap_err();
        assert!(e.contains(what), "{map}: {e}");
    }
}

#[test]
fn a_tensor_the_index_omits_or_puts_in_the_wrong_file() {
    let d = folder("index2");
    let two = format!("{{{},{}}}", entry("a", "U8", "[1]", 0, 1), entry("b", "U8", "[1]", 1, 2));
    file(&d, "m.safetensors", &two, 2);
    file(&d, "n.safetensors", &format!("{{{}}}", entry("c", "U8", "[1]", 0, 1)), 1);
    let open = |map: &str| {
        std::fs::write(d.join("model.safetensors.index.json"), format!(r#"{{"weight_map":{{{map}}}}}"#)).unwrap();
        StSet::open_dir(&d).map(|s| s.tensors().len()).map_err(|e| e.0)
    };
    assert_eq!(open(r#""a":"m.safetensors","b":"m.safetensors","c":"n.safetensors""#), Ok(3));
    let e = open(r#""a":"m.safetensors","c":"n.safetensors""#).unwrap_err();
    assert!(e.contains("the index names 2"), "{e}");
    let e = open(r#""a":"m.safetensors","b":"n.safetensors","c":"n.safetensors""#).unwrap_err();
    assert!(e.contains("b is not in n.safetensors"), "{e}");
}
