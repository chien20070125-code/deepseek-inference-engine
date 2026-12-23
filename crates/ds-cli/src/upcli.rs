//! `dsrs up`: the service on both PCs. It starts the worker over SSH, the server here, and a tunnel if one is set up; it starts again
//! what ends or hangs, and ends all of them when it ends itself, however that happens: the programs here are in a job object, and the worker
//! ends with its input (`dsrs worker --with-stdin`).

use ds_core::{os::now, Json};
use std::fs::{File, OpenOptions};
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::os::windows::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

const USAGE: &str = "dsrs up <folder> | dsrs down <folder>
  up    run the service that <folder>\\service.json describes until `dsrs down`, or a file `stop` in the folder
  service.json: {
    \"parts\":      {\"worker\": [program, argument, ..], \"server\": [..], \"tunnel\": [..]}   (any names; `dsrs` = this program)
    \"health\":     \"127.0.0.1:8095\"        where the part `server` answers GET /health
    \"not_beside\": [\"other-engine.exe\"]    programs beside which it does not start
  }";

/// A part that ran for so long was all right: it is started again at once.
const SETTLED: Duration = Duration::from_secs(120);
/// The server is asked for its health so often, and is taken for hung after so many times without an answer.
const ASK: Duration = Duration::from_secs(10);
const SILENT: u32 = 6;
/// A log file is put aside when it is larger.
const LOG_BYTES: u64 = 20 << 20;

pub fn run(args: &[String]) {
    let r = match args {
        [dir] => up(Path::new(dir)),
        _ => Err(USAGE.into()),
    };
    if let Err(e) = r {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

pub fn down(args: &[String]) {
    let [dir] = args else {
        eprintln!("error: {USAGE}");
        std::process::exit(1);
    };
    let dir = Path::new(dir);
    let end = Instant::now() + Duration::from_secs(60);
    if lock(dir).is_ok() {
        return println!("not running");
    }
    if let Err(e) = std::fs::write(dir.join("stop"), "") {
        eprintln!("error: {}: {e}", dir.join("stop").display());
        std::process::exit(1);
    }
    while lock(dir).is_err() {
        if Instant::now() > end {
            eprintln!("error: it is still running after a minute");
            std::process::exit(1);
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    println!("ended");
}

struct Service {
    parts: Vec<(String, Vec<String>)>,
    health: SocketAddr,
    not_beside: Vec<String>,
}

impl Service {
    fn read(file: &Path) -> Result<Service, String> {
        let text = std::fs::read_to_string(file).map_err(|e| format!("{}: {e}", file.display()))?;
        let j = Json::parse(text.trim_start_matches('\u{feff}')).map_err(|e| format!("{}: {e}", file.display()))?;
        let bad = |what: &str| format!("{}: {what}", file.display());
        let list = |j: &Json| -> Option<Vec<String>> { j.as_arr()?.iter().map(|v| v.as_str().map(str::to_string)).collect() };
        let Some(Json::Obj(parts)) = j.get("parts") else { return Err(bad("parts is missing")) };
        let parts: Vec<_> = parts.iter().map(|(k, v)| Some((k.clone(), list(v).filter(|v| !v.is_empty())?))).collect::<Option<_>>().ok_or_else(|| bad("a part is a list: program, arguments"))?;
        if !parts.iter().any(|p| p.0 == "server") {
            return Err(bad("no part `server`"));
        }
        let health = j.get("health").and_then(Json::as_str).and_then(|a| a.parse().ok()).ok_or_else(|| bad("health is an address and a port"))?;
        let not_beside = j.get("not_beside").map_or(Some(Vec::new()), list).ok_or_else(|| bad("not_beside is a list of programs"))?;
        Ok(Service { parts, health, not_beside })
    }
}

/// Held while the service runs: nobody else can open the file.
fn lock(dir: &Path) -> std::io::Result<File> {
    OpenOptions::new().create(true).truncate(false).write(true).share_mode(0).open(dir.join("running"))
}

struct Log(PathBuf);

impl Log {
    fn say(&self, what: &str) {
        let line = format!("{} {what}\n", now());
        eprint!("{line}");
        if let Ok(mut f) = append(&self.0.join("service.log")) {
            let _ = f.write_all(line.as_bytes());
        }
    }
}

fn append(path: &Path) -> std::io::Result<File> {
    if std::fs::metadata(path).is_ok_and(|m| m.len() > LOG_BYTES) {
        let _ = std::fs::rename(path, path.with_extension("prev.log"));
    }
    OpenOptions::new().create(true).append(true).open(path)
}

struct Part {
    name: String,
    command: Vec<String>,
    child: Option<Child>,
    began: Instant,
    /// Times that it ended soon after its start, one after the other, and when it is started again.
    fails: u32,
    next: Instant,
}

impl Part {
    fn new(name: String, command: Vec<String>) -> Part {
        Part { name, command, child: None, began: Instant::now(), fails: 0, next: Instant::now() }
    }

    /// Start it if it is time to; notice its end. True: it has just been started.
    fn tend(&mut self, log: &Log) -> bool {
        if let Some(c) = &mut self.child {
            let Ok(Some(status)) = c.try_wait() else { return false };
            self.child = None;
            self.fails = if self.began.elapsed() > SETTLED { 0 } else { self.fails + 1 };
            let wait = if self.fails == 0 { 1 } else { (1u64 << self.fails.min(6)).min(60) };
            self.next = Instant::now() + Duration::from_secs(wait);
            let said = last_line(&log.0.join(format!("{}.log", self.name)));
            log.say(&format!("{} ended after {:.0} s ({status}); again in {wait} s; its last words: {said}", self.name, self.began.elapsed().as_secs_f64()));
        }
        if Instant::now() < self.next {
            return false;
        }
        self.began = Instant::now();
        match self.start(log) {
            Ok(c) => {
                log.say(&format!("{} started, process {}", self.name, c.id()));
                self.child = Some(c);
                true
            }
            Err(e) => {
                log.say(&format!("{} does not start: {e}", self.name));
                self.next = Instant::now() + Duration::from_secs(60);
                false
            }
        }
    }

    fn start(&self, log: &Log) -> std::io::Result<Child> {
        let mut out = append(&log.0.join(format!("{}.log", self.name)))?;
        writeln!(out, "---- {} {}", now(), self.name)?;
        let program = if self.command[0] == "dsrs" { std::env::current_exe()? } else { PathBuf::from(&self.command[0]) };
        // the input stays open as long as this process lives; nothing is ever written to it
        Command::new(program).args(&self.command[1..]).stdin(Stdio::piped()).stdout(out.try_clone()?).stderr(out).spawn()
    }

    fn kill(&mut self) {
        if let Some(c) = &mut self.child {
            let _ = c.kill();
        }
    }
}

fn last_line(path: &Path) -> String {
    let text = std::fs::read(path).unwrap_or_default();
    let tail = String::from_utf8_lossy(&text[text.len().saturating_sub(2000)..]).into_owned();
    tail.lines().rev().map(str::trim).find(|l| !l.is_empty()).unwrap_or("-").chars().take(300).collect()
}

/// Is the server there, and has it loaded the model?
fn health(at: &SocketAddr) -> Option<bool> {
    let wait = Duration::from_secs(5);
    let mut s = TcpStream::connect_timeout(at, wait).ok()?;
    s.set_read_timeout(Some(wait)).ok()?;
    s.write_all(format!("GET /health HTTP/1.1\r\nHost: {at}\r\nConnection: close\r\n\r\n").as_bytes()).ok()?;
    let mut b = [0u8; 12];
    s.read_exact(&mut b).ok()?;
    Some(&b[9..] == b"200")
}

/// Which of `names` runs on this PC.
fn running(names: &[String]) -> Result<Option<String>, String> {
    if names.is_empty() {
        return Ok(None);
    }
    let o = Command::new("tasklist").args(["/FO", "CSV", "/NH"]).output().map_err(|e| format!("tasklist: {e}"))?;
    let list = String::from_utf8_lossy(&o.stdout).to_lowercase();
    Ok(names.iter().find(|n| list.contains(&format!("\"{}\"", n.to_lowercase()))).cloned())
}

fn up(dir: &Path) -> Result<(), String> {
    let service = Service::read(&dir.join("service.json"))?;
    let _lock = lock(dir).map_err(|_| format!("the service of {} is running already", dir.display()))?;
    if let Some(n) = running(&service.not_beside)? {
        return Err(format!("{n} is running: end it first"));
    }
    let stop = dir.join("stop");
    if stop.exists() {
        std::fs::remove_file(&stop).map_err(|e| format!("{}: {e}", stop.display()))?;
    }
    end_together()?;
    let log = Log(dir.join("logs"));
    std::fs::create_dir_all(&log.0).map_err(|e| format!("{}: {e}", log.0.display()))?;
    log.say("---- the service begins");
    let mut parts: Vec<Part> = service.parts.into_iter().map(|(n, c)| Part::new(n, c)).collect();
    // the server: is it known to be ready, since when it is asked, how often it has not answered
    let (mut ready, mut asked, mut silent) = (false, Instant::now(), 0);
    while !stop.exists() {
        for p in &mut parts {
            let server = p.name == "server";
            let had = p.child.is_some();
            let new = p.tend(&log);
            if server && (new || had != p.child.is_some()) {
                (ready, silent) = (false, 0);
            }
            let often = if ready { ASK } else { Duration::from_secs(1) };
            if server && p.child.is_some() && asked.elapsed() >= often {
                let now = health(&service.health);
                asked = Instant::now();
                if now == Some(true) && !ready {
                    ready = true;
                    log.say(&format!("ready after {:.0} s", p.began.elapsed().as_secs_f64()));
                }
                // while it loads it may be busy; its own watch ends it if it hangs then
                silent = if now.is_none() && ready { silent + 1 } else { 0 };
                if silent >= SILENT {
                    log.say("the server does not answer any more: it is ended");
                    p.kill();
                    silent = 0;
                }
            }
        }
        std::thread::sleep(Duration::from_millis(200));
    }
    log.say("told to stop");
    for p in &mut parts {
        p.kill();
        if let Some(c) = &mut p.child {
            let _ = c.wait();
        }
    }
    let _ = std::fs::remove_file(&stop);
    log.say("---- the service has ended");
    Ok(())
}

/// Put this process into a job object that kills what is in it when its last handle is gone: with this process everything ends that it has
/// started.
fn end_together() -> Result<(), String> {
    use std::ffi::c_void;
    #[repr(C)]
    #[derive(Default)]
    struct Limits {
        times: [i64; 2],
        flags: u32,
        sizes: [usize; 2],
        active: u32,
        affinity: usize,
        priority: u32,
        class: u32,
        io: [u64; 6],
        memory: [usize; 4],
    }
    extern "system" {
        fn CreateJobObjectW(security: *const c_void, name: *const u16) -> *mut c_void;
        fn SetInformationJobObject(job: *mut c_void, class: i32, info: *const c_void, bytes: u32) -> i32;
        fn AssignProcessToJobObject(job: *mut c_void, process: *mut c_void) -> i32;
        fn GetCurrentProcess() -> *mut c_void;
    }
    const EXTENDED_LIMITS: i32 = 9;
    const KILL_ON_CLOSE: u32 = 0x2000;
    let l = Limits { flags: KILL_ON_CLOSE, ..Limits::default() };
    // SAFETY: `Limits` is JOBOBJECT_EXTENDED_LIMIT_INFORMATION; the job's handle is meant to stay open until the process ends.
    let ok = unsafe {
        let job = CreateJobObjectW(std::ptr::null(), std::ptr::null());
        !job.is_null()
            && SetInformationJobObject(job, EXTENDED_LIMITS, &l as *const Limits as *const c_void, std::mem::size_of::<Limits>() as u32) != 0
            && AssignProcessToJobObject(job, GetCurrentProcess()) != 0
    };
    if ok { Ok(()) } else { Err(format!("job object: {}", std::io::Error::last_os_error())) }
}
