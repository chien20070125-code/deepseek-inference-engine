//! The settings reader: round trip, 50 wrong files, and what the fingerprint follows.

use ds_plan::settings::{Ty, KEYS, SECTIONS};
use ds_plan::switches::{Kind, SWITCHES};
use ds_plan::{Fingerprint, Params, Settings};

/// (file, the line of the error, a part of its message)
const WRONG: [(&str, usize, &str); 50] = [
    ("seats = 2", 1, "before the first"),
    ("[modle]", 1, "unknown section"),
    ("[model", 1, "section line"),
    ("[model] x", 1, "section line"),
    ("[]", 1, "unknown section"),
    ("[Model]", 1, "unknown section"),
    ("[ model ]", 1, "unknown section"),
    ("[model]\n[model]", 2, "twice"),
    ("[model]\n[main]\n[model]", 3, "twice"),
    ("[model]\nseats", 2, "key = value"),
    ("[model]\nseats: 2", 2, "key = value"),
    ("[model]\n = 2", 2, "unknown key"),
    ("[model]\nseat = 2", 2, "unknown key"),
    ("[model]\nSeats = 2", 2, "unknown key"),
    ("[model]\nmargin_mib = 2", 2, "unknown key"),
    ("[main]\nseats = 2", 2, "unknown key"),
    ("[switches]\nroute_subb = 0", 2, "unknown key"),
    ("[model]\n\n# c\nnope = 1", 4, "unknown key"),
    ("\r\n[model]\r\nnope = 1\r\n", 3, "unknown key"),
    ("[model]\nseats = 2\nseats = 2", 3, "twice"),
    ("[model]\nseats = 2\n[main]\nmargin_mib = 1\nmargin_mib = 2", 5, "twice"),
    ("[model]\nseats =", 2, "whole number"),
    ("[model]\nseats = two", 2, "whole number"),
    ("[model]\nseats = 2.5", 2, "whole number"),
    ("[model]\nseats = -1", 2, "whole number"),
    ("[model]\nseats = +1", 2, "whole number"),
    ("[model]\nseats = 0x2", 2, "whole number"),
    ("[model]\nseats = 1_000", 2, "whole number"),
    ("[model]\nseats = 2 3", 2, "whole number"),
    ("[model]\nseats = 2#no blank", 2, "whole number"),
    ("[model]\nseats = 0", 2, "outside"),
    ("[model]\nseats = 65", 2, "outside"),
    ("[model]\ncontext = 0", 2, "outside"),
    ("[model]\ncontext = 99999999999999999999", 2, "outside"),
    ("[model]\ncut = 1025", 2, "outside"),
    ("[main]\nmargin_mib = 1099511627777", 2, "outside"),
    ("[worker]\nmargin_mib = 590 MiB", 2, "whole number"),
    ("[switches]\nlink_bf16 = 1", 2, "true or false"),
    ("[switches]\nlink_bf16 = TRUE", 2, "true or false"),
    ("[switches]\nlink_bf16 = on", 2, "true or false"),
    ("[switches]\nlink_bf16 =", 2, "true or false"),
    ("[switches]\nroute_sub = high", 2, "not a number"),
    ("[switches]\nroute_sub = 1.5", 2, "outside"),
    ("[switches]\nroute_sub = -0.1", 2, "outside"),
    ("[switches]\nroute_sub = nan", 2, "outside"),
    ("[switches]\nroute_sub = inf", 2, "outside"),
    ("[switches]\nmiss_skip_w = 0,16", 2, "not a number"),
    ("[switches]\nspec_depth = 4", 2, "outside"),
    ("[serve]\nmodel_name = a\rb", 2, "text"),
    ("[link]\npeer = a\n\n[link]", 4, "twice"),
];

#[test]
fn fifty_wrong_files() {
    for (text, line, part) in WRONG {
        let e = Settings::parse(text).expect_err(text);
        assert!(e.line == line && e.msg.contains(part), "{text:?}: {e}");
    }
}

#[test]
fn every_default_is_valid() {
    let s = Settings::default();
    for k in KEYS {
        assert!(SECTIONS.contains(&k.section) && !k.help.is_empty());
        let mut t = s.clone();
        t.set(k.section, k.name, k.default).unwrap();
        assert_eq!(t, s);
    }
    for w in SWITCHES {
        s.canonical("switches", w.name);
    }
    assert_eq!(Settings::parse("").unwrap(), s);
    assert_eq!(Settings::parse(&s.to_text()).unwrap(), s);
    let p = Params::default();
    assert_eq!((p.cut, p.split, p.seats, p.context, p.main_margin), (20, 30, 2, 1 << 20, 1500 << 20));
}

#[test]
fn comments_marks_and_blanks() {
    let s = Settings::parse("\u{feff}# c\r\n  [model]  # c\r\n  dir = D:\\a b\\#1 \t# c\r\nseats=3\r\n\r\n[switches]\nroute_sub = 0.90\n").unwrap();
    assert_eq!((s.text("model", "dir"), s.uint("model", "seats"), s.num("switches", "route_sub")), ("D:\\a b\\#1".into(), 3, 0.9));
    let mut t = Settings::default();
    for bad in [" x", "x ", "a #b", "#b", "a\nb"] {
        assert!(t.set("model", "dir", bad).is_err(), "{bad:?}");
    }
}

#[test]
fn round_trip_of_random_settings() {
    let mut x = 5u64;
    let mut next = move || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x
    };
    const TEXT: [&str; 7] = ["", "a", "D:\\x y\\z", "a#b", "192.0.2.1:1, 192.0.2.2:2", "k = v", "[model]"];
    let keys: Vec<(&str, &str, Ty)> =
        KEYS.iter().map(|k| (k.section, k.name, k.ty)).chain(SWITCHES.iter().map(|w| ("switches", w.name, w.ty))).collect();
    for _ in 0..2000 {
        let mut s = Settings::default();
        for &(section, name, ty) in &keys {
            if next() % 3 == 0 {
                continue;
            }
            let v = match ty {
                Ty::Text => TEXT[next() as usize % TEXT.len()].to_string(),
                Ty::Bool => (next() % 2 == 0).to_string(),
                Ty::UInt(lo, hi) => (lo + next() % (hi - lo + 1).min(1 << 41)).min(hi).to_string(),
                Ty::Num(lo, hi) => (lo + (hi - lo) * (next() % 1001) as f64 / 1000.0).to_string(),
            };
            s.set(section, name, &v).unwrap();
        }
        let text = s.to_text();
        assert_eq!(Settings::parse(&text).unwrap(), s, "{text}");
    }
}

#[test]
fn fingerprint_follows_the_model_and_answer_switches_only() {
    let base = Fingerprint::new([1; 32], &Settings::default());
    assert_ne!(base, Fingerprint::new([2; 32], &Settings::default()));
    for w in SWITCHES {
        let other = match w.ty {
            Ty::Bool => (w.default != "true").to_string(),
            Ty::UInt(..) => "3".to_string(),
            Ty::Num(..) => "0.5".to_string(),
            Ty::Text => "x".to_string(),
        };
        let mut s = Settings::default();
        s.set("switches", w.name, &other).unwrap();
        let got = Fingerprint::new([1; 32], &s);
        assert_eq!(got.answers != base.answers, w.kind == Kind::Answer, "{}", w.name);
    }
    // other settings leave it alone; one value written two ways is one value
    let parse = |t: &str| Fingerprint::new([1; 32], &Settings::parse(t).unwrap());
    assert_eq!(parse("[model]\nseats = 4\n[switches]\nroute_sub = 0.0"), base);
    assert_eq!(parse("[switches]\nroute_sub = -0"), base);
    assert_eq!(parse("[switches]\nroute_sub = .9"), parse("[switches]\nroute_sub = 0.90"));
    assert_ne!(base.link_model_id(20, 30), base.link_model_id(22, 30));
}
