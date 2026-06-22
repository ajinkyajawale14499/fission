//! In-sandbox exec agent.
//!
//! A tiny agent that listens on a Unix-domain socket, runs an exec request, and returns the exit
//! code + stdout. The Unix-socket transport gives identical semantics to a microVM vsock backend
//! (a drop-in swap on Linux microVMs) while running on any host.
//!
//! Wire protocol (one exec per connection):
//!   request : `<program> <arg>...\n`
//!   response: `EXIT <code>\n` followed by raw stdout bytes; the agent then closes the connection.

use std::io::{self, BufRead, BufReader, Read, Write};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::Path;
use std::process::Command;

/// Handle exactly one exec request on `listener`.
pub fn serve_once(listener: &UnixListener) -> io::Result<()> {
    let (mut stream, _) = listener.accept()?;

    let mut line = String::new();
    BufReader::new(stream.try_clone()?).read_line(&mut line)?;
    let tokens: Vec<&str> = line.split_whitespace().collect();

    let (code, stdout): (i32, Vec<u8>) = match tokens.split_first() {
        None => (1, b"empty command\n".to_vec()),
        Some((prog, args)) => match Command::new(prog).args(args).output() {
            Ok(o) => (o.status.code().unwrap_or(-1), o.stdout),
            Err(e) => (127, e.to_string().into_bytes()),
        },
    };

    writeln!(stream, "EXIT {code}")?;
    stream.write_all(&stdout)?;
    stream.flush()
}

/// Client: connect to a guest agent and run `command_line`; returns `(exit_code, stdout)`.
pub fn exec(socket: &Path, command_line: &str) -> io::Result<(i32, String)> {
    let mut stream = UnixStream::connect(socket)?;
    writeln!(stream, "{command_line}")?;
    stream.flush()?;

    let mut resp = String::new();
    stream.read_to_string(&mut resp)?;
    let (first, rest) = resp.split_once('\n').unwrap_or((resp.as_str(), ""));
    let code = first
        .strip_prefix("EXIT ")
        .and_then(|c| c.trim().parse().ok())
        .unwrap_or(-1);
    Ok((code, rest.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::thread;

    fn sock(tag: &str) -> std::path::PathBuf {
        std::env::temp_dir().join(format!("fission-guest-{}-{tag}.sock", std::process::id()))
    }

    fn serve_in_thread(path: std::path::PathBuf) -> thread::JoinHandle<()> {
        let listener = UnixListener::bind(&path).unwrap();
        thread::spawn(move || {
            serve_once(&listener).unwrap();
        })
    }

    #[test]
    fn exec_runs_command_and_returns_stdout() {
        let s = sock("ok");
        let _ = std::fs::remove_file(&s);
        let h = serve_in_thread(s.clone());
        let (code, out) = exec(&s, "echo hello-guest").unwrap();
        assert_eq!(code, 0);
        assert!(out.contains("hello-guest"), "stdout: {out:?}");
        h.join().unwrap();
        let _ = std::fs::remove_file(&s);
    }

    #[test]
    fn exec_reports_nonzero_exit() {
        let s = sock("fail");
        let _ = std::fs::remove_file(&s);
        let h = serve_in_thread(s.clone());
        let (code, _) = exec(&s, "false").unwrap();
        assert_ne!(code, 0);
        h.join().unwrap();
        let _ = std::fs::remove_file(&s);
    }
}
