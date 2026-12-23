//! Small helpers: OS randomness, key files, socket buffer sizes, summaries.

use std::io;
use std::path::Path;
use std::time::Duration;

/// A pre-shared key. Never printed: `Debug` hides the bytes.
#[derive(Clone)]
pub struct Key(pub(crate) Vec<u8>);

impl std::fmt::Debug for Key {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Key(<{} bytes hidden>)", self.0.len())
    }
}

impl Key {
    pub fn from_bytes(b: &[u8]) -> io::Result<Key> {
        if b.len() < 16 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "key shorter than 16 bytes"));
        }
        Ok(Key(b.to_vec()))
    }
}

#[cfg(windows)]
pub fn os_random(buf: &mut [u8]) -> io::Result<()> {
    #[link(name = "bcrypt")]
    extern "system" {
        fn BCryptGenRandom(h: *mut core::ffi::c_void, b: *mut u8, n: u32, flags: u32) -> i32;
    }
    // BCRYPT_USE_SYSTEM_PREFERRED_RNG = 2
    let st = unsafe { BCryptGenRandom(core::ptr::null_mut(), buf.as_mut_ptr(), buf.len() as u32, 2) };
    if st == 0 {
        Ok(())
    } else {
        Err(io::Error::new(io::ErrorKind::Other, format!("BCryptGenRandom status {st:#x}")))
    }
}

#[cfg(not(windows))]
pub fn os_random(buf: &mut [u8]) -> io::Result<()> {
    use std::io::Read;
    std::fs::File::open("/dev/urandom")?.read_exact(buf)
}

pub fn hex_encode(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

fn hex_decode(s: &str) -> Option<Vec<u8>> {
    if s.len() % 2 != 0 {
        return None;
    }
    (0..s.len() / 2).map(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).ok()).collect()
}

/// Read a key file: 64 (or more, even count) hex characters are decoded,
/// anything else is used as raw bytes (after trimming white space at both ends).
/// At least 16 bytes are required.
pub fn load_key(path: &Path) -> io::Result<Key> {
    let raw = std::fs::read(path)?;
    let t = raw.trim_ascii();
    if let Ok(s) = std::str::from_utf8(t) {
        if s.len() >= 32 && s.bytes().all(|c| c.is_ascii_hexdigit()) {
            if let Some(b) = hex_decode(s) {
                return Key::from_bytes(&b);
            }
        }
    }
    Key::from_bytes(t)
}

/// Create a new random 32-byte key file (hex). Fails if the file exists.
/// The key is never printed. On Windows the caller must keep the folder private
/// (no ACL change is made here).
pub fn create_key_file(path: &Path) -> io::Result<()> {
    use std::io::Write;
    let mut k = [0u8; 32];
    os_random(&mut k)?;
    let mut f = std::fs::OpenOptions::new().write(true).create_new(true).open(path)?;
    f.write_all(hex_encode(&k).as_bytes())?;
    f.write_all(b"\n")?;
    Ok(())
}

pub fn random_u64() -> u64 {
    let mut b = [0u8; 8];
    os_random(&mut b).expect("os random");
    u64::from_le_bytes(b)
}

/// Set SO_SNDBUF and SO_RCVBUF (best effort; the OS may clamp).
pub fn set_socket_buffers(s: &std::net::TcpStream, bytes: usize) {
    #[cfg(windows)]
    {
        use std::os::windows::io::AsRawSocket;
        #[link(name = "ws2_32")]
        extern "system" {
            fn setsockopt(s: usize, level: i32, name: i32, val: *const u8, len: i32) -> i32;
        }
        let v = bytes as i32;
        let sock = s.as_raw_socket() as usize;
        unsafe {
            setsockopt(sock, 0xffff, 0x1001, &v as *const i32 as *const u8, 4);
            setsockopt(sock, 0xffff, 0x1002, &v as *const i32 as *const u8, 4);
        }
    }
    #[cfg(target_os = "linux")]
    {
        use std::os::fd::AsRawFd;
        extern "C" {
            fn setsockopt(fd: i32, level: i32, name: i32, val: *const core::ffi::c_void, len: u32) -> i32;
        }
        let v = bytes as i32;
        let fd = s.as_raw_fd();
        unsafe {
            setsockopt(fd, 1, 7, &v as *const i32 as *const core::ffi::c_void, 4);
            setsockopt(fd, 1, 8, &v as *const i32 as *const core::ffi::c_void, 4);
        }
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        let _ = (s, bytes);
    }
}

/// Distribution summary of a set of durations.
#[derive(Clone, Debug)]
pub struct Summary {
    pub n: usize,
    pub min: Duration,
    pub p50: Duration,
    pub p90: Duration,
    pub p99: Duration,
    pub max: Duration,
    pub mean: Duration,
}

impl Summary {
    pub fn of(samples: &[Duration]) -> Option<Summary> {
        if samples.is_empty() {
            return None;
        }
        let mut v = samples.to_vec();
        v.sort();
        let q = |p: f64| v[(((v.len() - 1) as f64) * p).round() as usize];
        let total: Duration = v.iter().sum();
        Some(Summary {
            n: v.len(),
            min: v[0],
            p50: q(0.5),
            p90: q(0.9),
            p99: q(0.99),
            max: v[v.len() - 1],
            mean: total / v.len() as u32,
        })
    }
}
