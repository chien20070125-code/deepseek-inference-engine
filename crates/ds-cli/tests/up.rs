//! `dsrs up` with stand-ins for the worker and the server: this test program itself, told by the environment what to do ([`stand_in`]).

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

const DSRS: &str = env!("CARGO_BIN_EXE_dsrs");

struct Trial {
    dir: PathBuf,
    port: u16,
    up: Child,
}

impl Trial {
    fn new(name: &str) -> Trial {
        let dir = std::env::temp_dir().join(format!("dsrs-up-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let port = TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
        let me = std::env::current_exe().unwrap();
        let part = |role: &str| format!("[{:?}, \"stand_in\", \"--exact\", \"--ignored\", \"--nocapture\", \"--skip\", {role:?}]", me.to_str().unwrap());
        let text = format!(
            "{{\"parts\": {{\"worker\": {}, \"server\": {}}}, \"health\": \"127.0.0.1:{port}\", \"not_beside\": [\"no-such-program.exe\"]}}",
            part("role:worker"),
            part("role:server")
        );
        std::fs::write(dir.join("service.json"), text).unwrap();
        let up = start(&dir, port);
        Trial { dir, port, up }
    }

    fn log(&self) -> String {
        std::fs::read_to_string(self.dir.join("logs/service.log")).unwrap_or_default()
    }

    /// Wait until `n` lines of the log have `what` in them.
    fn wait(&self, what: &str, n: usize) {
        let t = Instant::now();
        while self.log().lines().filter(|l| l.contains(what)).count() < n {
            assert!(t.elapsed() < Duration::from_secs(150), "{n} times {what:?}:\n{}", self.log());
            std::thread::sleep(Duration::from_millis(50));
        }
    }

    /// The process number of a part, from the last line about its start.
    fn process(&self, part: &str) -> u32 {
        let log = self.log();
        let line = log.lines().rev().find(|l| l.contains(&format!("{part} started, process "))).unwrap();
        line.rsplit(' ').next().unwrap().parse().unwrap()
    }

    fn end(&mut self) {
        assert!(Command::new(DSRS).arg("down").arg(&self.dir).status().unwrap().success());
        assert!(self.up.wait().unwrap().success());
    }
}

fn start(dir: &Path, port: u16) -> Child {
    Command::new(DSRS).arg("up").arg(dir).env("UP_TEST_DIR", dir).env("UP_TEST_PORT", port.to_string()).stdin(Stdio::null()).stderr(Stdio::null()).spawn().unwrap()
}

fn alive(process: u32) -> bool {
    let o = Command::new("tasklist").args(["/FO", "CSV", "/NH", "/FI", &format!("PID eq {process}")]).output().unwrap();
    String::from_utf8_lossy(&o.stdout).contains(&format!("\"{process}\""))
}

fn kill(process: u32) {
    assert!(Command::new("taskkill").args(["/F", "/PID", &process.to_string()]).stdout(Stdio::null()).status().unwrap().success());
}

fn gone(process: u32) {
    let t = Instant::now();
    while alive(process) {
        assert!(t.elapsed() < Duration::from_secs(10), "process {process} is still there");
        std::thread::sleep(Duration::from_millis(50));
    }
}

/// Not a test: a part of the service. The server answers GET /health until the file `mute` is there; both run until they are killed.
#[test]
#[ignore = "started by the tests below"]
fn stand_in() {
    let Some(dir) = std::env::var_os("UP_TEST_DIR").map(PathBuf::from) else { return };
    println!("a word of a part");
    if !std::env::args().any(|a| a == "role:server") {
        // the worker ends with its input
        let _ = std::io::stdin().read(&mut [0]);
        return;
    }
    let addr: SocketAddr = format!("127.0.0.1:{}", std::env::var("UP_TEST_PORT").unwrap()).parse().unwrap();
    let l = TcpListener::bind(addr).unwrap();
    for s in l.incoming() {
        let mut s = s.unwrap();
        let _ = s.read(&mut [0; 1000]);
        if dir.join("mute").exists() {
            std::thread::sleep(Duration::from_secs(1000));
        }
        let _ = s.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n{}");
    }
}

#[test]
fn what_ends_is_started_again_and_all_ends_together() {
    let mut t = Trial::new("again");
    t.wait("ready after", 1);
    let (worker, server) = (t.process("worker"), t.process("server"));
    // a second one of the same service, and the same with a program that must not run beside it
    let o = Command::new(DSRS).arg("up").arg(&t.dir).output().unwrap();
    assert!(!o.status.success() && String::from_utf8_lossy(&o.stderr).contains("running already"));

    kill(server);
    t.wait("server started", 2);
    t.wait("ready after", 2);
    assert!(t.log().contains("its last words: a word of a part"), "{}", t.log());
    assert!(t.process("server") != server && t.process("worker") == worker && alive(worker), "only the server was started again");
    kill(worker);
    t.wait("worker started", 2);
    let (worker, server) = (t.process("worker"), t.process("server"));

    t.end();
    assert!(!alive(worker) && !alive(server));
    assert!(t.log().trim_end().ends_with("the service has ended"));
    let o = Command::new(DSRS).arg("down").arg(&t.dir).output().unwrap();
    assert!(String::from_utf8_lossy(&o.stdout).contains("not running"));

    // the service is killed: nothing it has started stays
    t.up = start(&t.dir, t.port);
    t.wait("ready after", 3);
    let (worker, server) = (t.process("worker"), t.process("server"));
    assert!(alive(worker) && alive(server));
    t.up.kill().unwrap();
    t.up.wait().unwrap();
    gone(worker);
    gone(server);
}

#[test]
fn a_server_that_does_not_answer_is_started_again() {
    let mut t = Trial::new("hangs");
    t.wait("ready after", 1);
    let server = t.process("server");
    std::fs::write(t.dir.join("mute"), "").unwrap();
    // six times five seconds without an answer, ten seconds apart
    t.wait("does not answer any more", 1);
    std::fs::rename(t.dir.join("mute"), t.dir.join("heard")).unwrap();
    t.wait("ready after", 2);
    assert!(t.process("server") != server && !alive(server));
    t.end();
}

#[test]
fn a_program_that_must_not_run_beside_it() {
    let dir = std::env::temp_dir().join(format!("dsrs-up-beside-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let me = std::env::current_exe().unwrap().file_name().unwrap().to_str().unwrap().to_uppercase();
    let up = |text: &str| {
        std::fs::write(dir.join("service.json"), text).unwrap();
        let o = Command::new(DSRS).arg("up").arg(&dir).output().unwrap();
        assert!(!o.status.success());
        String::from_utf8_lossy(&o.stderr).into_owned()
    };
    let e = up(&format!("{{\"parts\": {{\"server\": [\"dsrs\"]}}, \"health\": \"127.0.0.1:1\", \"not_beside\": [{me:?}]}}"));
    assert!(e.contains("is running: end it first"), "{e}");
    assert!(up("{\"parts\": {\"worker\": [\"a\"]}, \"health\": \"127.0.0.1:1\"}").contains("no part `server`"));
    assert!(up("{\"parts\": {\"server\": []}, \"health\": \"127.0.0.1:1\"}").contains("a part is a list"));
    assert!(up("{\"parts\": {\"server\": [\"a\"]}, \"health\": \"here\"}").contains("health is an address"));
    assert!(up("{").contains("service.json"));
    assert!(!dir.join("logs").exists(), "nothing was begun");
}
