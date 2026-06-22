//! `fission-guest-agent` — serve exec requests on a Unix socket until killed.

use std::os::unix::net::UnixListener;

fn main() -> std::io::Result<()> {
    let sock = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "/tmp/fission-guest.sock".to_string());
    let _ = std::fs::remove_file(&sock);
    let listener = UnixListener::bind(&sock)?;
    eprintln!("fission-guest-agent listening on {sock}");
    loop {
        if let Err(e) = fission_guest::serve_once(&listener) {
            eprintln!("serve error: {e}");
        }
    }
}
