//! What the standard library does not have.

/// The local time, `2026-12-23 08:30:05`.
pub fn now() -> String {
    let t = local();
    format!("{:04}-{:02}-{:02} {:02}:{:02}:{:02}", t[0], t[1], t[2], t[3], t[4], t[5])
}

/// Year, month, day, hour, minute, second.
#[cfg(windows)]
fn local() -> [u16; 6] {
    extern "system" {
        fn GetLocalTime(t: *mut [u16; 8]);
    }
    let mut t = [0u16; 8];
    // SAFETY: SYSTEMTIME is eight 16-bit numbers: year, month, day of the week, day, hour, minute, second, millisecond.
    unsafe { GetLocalTime(&mut t) };
    [t[0], t[1], t[3], t[4], t[5], t[6]]
}

/// UTC: the standard library knows no time zones.
#[cfg(not(windows))]
fn local() -> [u16; 6] {
    let s = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs());
    let (mut days, day) = (s / 86400, s % 86400);
    let leap = |y: u64| y % 4 == 0 && (y % 100 != 0 || y % 400 == 0);
    let mut year = 1970;
    while days >= 365 + leap(year) as u64 {
        days -= 365 + leap(year) as u64;
        year += 1;
    }
    let mut month = 0;
    let long = [31, 28 + leap(year) as u64, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31];
    while days >= long[month] {
        days -= long[month];
        month += 1;
    }
    [year as u16, month as u16 + 1, days as u16 + 1, (day / 3600) as u16, (day / 60 % 60) as u16, (day % 60) as u16]
}

/// End this process at once: nothing is waited for or tidied up, as when it is killed. For one that hangs in a driver.
pub fn end_now(code: u32) -> ! {
    #[cfg(windows)]
    {
        extern "system" {
            fn GetCurrentProcess() -> *mut std::ffi::c_void;
            fn TerminateProcess(process: *mut std::ffi::c_void, code: u32) -> i32;
        }
        // SAFETY: the pseudo handle of this process is always good.
        unsafe { TerminateProcess(GetCurrentProcess(), code) };
    }
    std::process::exit(code as i32)
}

#[cfg(test)]
mod tests {
    #[test]
    fn looks_like_a_time() {
        let t = super::now();
        let form: String = t.chars().map(|c| if c.is_ascii_digit() { '0' } else { c }).collect();
        assert_eq!(form, "0000-00-00 00:00:00", "{t}");
        assert!(t.as_str() > "2026-12-23" && t.as_str() < "2100");
        assert!(t[5..7] <= *"12" && t[8..10] <= *"31" && t[11..13] < *"24" && t[14..16] < *"60" && t[17..] <= *"60", "{t}");
    }
}
