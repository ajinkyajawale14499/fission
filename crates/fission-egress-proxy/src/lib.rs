//! Host-side egress proxy: default-deny + allowlist + credential injection.
//!
//! A forward proxy for the workload's plain-HTTP egress. The destination is checked against the
//! grant's allowlist (default-deny); on allow, the real credential — held only in the broker —
//! is injected as an `Authorization` header host-side, so it never enters the workload. The
//! reference project ships this path as a `501` stub; here it actually forwards and injects.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::time::Duration;

use fission_secret_broker::Broker;

/// The proxy's decision for one request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Decision {
    /// Forward, optionally injecting this `Authorization` header value.
    Allow { authorization: Option<String> },
    /// Block (host not on the grant's allowlist, or grant inactive).
    Deny,
}

/// Decide whether `host` is reachable under `grant_id`, and what credential to inject.
pub fn decide(broker: &Broker, grant_id: u64, host: &str) -> Decision {
    if !broker.allows(grant_id, host) {
        return Decision::Deny;
    }
    Decision::Allow {
        authorization: broker
            .credential_for(grant_id)
            .map(|c| format!("Bearer {c}")),
    }
}

/// Parse a forward-proxy absolute URL `http://host[:port]/path` → (host, port, path).
pub fn parse_absolute_url(url: &str) -> Option<(String, u16, String)> {
    let rest = url.strip_prefix("http://")?;
    let (authority, path) = match rest.find('/') {
        Some(i) => (&rest[..i], &rest[i..]),
        None => (rest, "/"),
    };
    let (host, port) = match authority.rsplit_once(':') {
        Some((h, p)) => (h.to_string(), p.parse().ok()?),
        None => (authority.to_string(), 80),
    };
    Some((host, port, path.to_string()))
}

fn write_status(w: &mut TcpStream, status: &str) -> std::io::Result<()> {
    write!(
        w,
        "HTTP/1.1 {status}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
    )?;
    w.flush()
}

/// Handle one plain-HTTP forward-proxy request: enforce the allowlist, inject the brokered
/// credential, forward to the upstream, and relay the response.
pub fn handle_conn(client: TcpStream, broker: &Broker, grant_id: u64) -> std::io::Result<()> {
    client.set_read_timeout(Some(Duration::from_secs(5)))?;
    let mut writer = client.try_clone()?;
    let mut reader = BufReader::new(client);

    let mut request_line = String::new();
    reader.read_line(&mut request_line)?;
    let parts: Vec<&str> = request_line.split_whitespace().collect();
    if parts.len() < 3 {
        return write_status(&mut writer, "400 Bad Request");
    }
    let (method, url) = (parts[0], parts[1]);

    let mut headers = Vec::new();
    loop {
        let mut line = String::new();
        let n = reader.read_line(&mut line)?;
        if n == 0 || line == "\r\n" || line == "\n" {
            break;
        }
        headers.push(line.trim_end_matches(['\r', '\n']).to_string());
    }

    let Some((host, port, path)) = parse_absolute_url(url) else {
        return write_status(&mut writer, "400 Bad Request");
    };

    match decide(broker, grant_id, &format!("{host}:{port}")) {
        Decision::Deny => write_status(&mut writer, "403 Forbidden"),
        Decision::Allow { authorization } => {
            let addr = (host.as_str(), port)
                .to_socket_addrs()?
                .next()
                .ok_or_else(|| std::io::Error::other("no upstream addr"))?;
            let mut up = TcpStream::connect(addr)?;
            up.set_read_timeout(Some(Duration::from_secs(5)))?;
            write!(up, "{method} {path} HTTP/1.1\r\n")?;
            for h in &headers {
                if h.to_ascii_lowercase().starts_with("authorization:") {
                    continue; // strip any client-supplied credential
                }
                write!(up, "{h}\r\n")?;
            }
            if let Some(auth) = authorization {
                write!(up, "Authorization: {auth}\r\n")?; // host-side injection
            }
            write!(up, "\r\n")?;
            up.flush()?;

            let mut resp = Vec::new();
            up.read_to_end(&mut resp)?;
            writer.write_all(&resp)?;
            writer.flush()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fission_secret_broker::{MapResolver, SecretMode};
    use std::net::TcpListener;
    use std::thread;

    fn broker_allowing(host: &str) -> (Broker, u64) {
        let mut b = Broker::new(MapResolver::default().with("vault://up", "tok"));
        let id = b.grant("up", "vault://up", &[host], SecretMode::BrokeredProxy);
        (b, id)
    }

    #[test]
    fn decide_allow_deny_and_no_credential() {
        let (b, id) = broker_allowing("api.openai.com");
        assert_eq!(
            decide(&b, id, "api.openai.com"),
            Decision::Allow {
                authorization: Some("Bearer tok".into())
            }
        );
        assert_eq!(decide(&b, id, "evil.com"), Decision::Deny);

        let mut b2 = Broker::new(MapResolver::default()); // ref won't resolve
        let id2 = b2.grant(
            "x",
            "vault://missing",
            &["x.com"],
            SecretMode::BrokeredProxy,
        );
        assert_eq!(
            decide(&b2, id2, "x.com"),
            Decision::Allow {
                authorization: None
            }
        );
    }

    #[test]
    fn parses_absolute_urls() {
        assert_eq!(
            parse_absolute_url("http://api.openai.com:8443/v1/x"),
            Some(("api.openai.com".into(), 8443, "/v1/x".into()))
        );
        assert_eq!(
            parse_absolute_url("http://host.local"),
            Some(("host.local".into(), 80, "/".into()))
        );
        assert_eq!(parse_absolute_url("https://x/"), None);
    }

    /// Spawn a one-shot upstream that reports whether it saw the injected credential.
    fn spawn_upstream() -> (std::net::SocketAddr, thread::JoinHandle<()>) {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = l.local_addr().unwrap();
        let h = thread::spawn(move || {
            let (mut s, _) = l.accept().unwrap();
            let mut r = BufReader::new(s.try_clone().unwrap());
            let mut saw = false;
            loop {
                let mut line = String::new();
                r.read_line(&mut line).unwrap();
                if line == "\r\n" || line.is_empty() {
                    break;
                }
                if line
                    .to_ascii_lowercase()
                    .starts_with("authorization: bearer tok")
                {
                    saw = true;
                }
            }
            let body = if saw { "auth=yes" } else { "auth=no" };
            write!(
                s,
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            )
            .unwrap();
            s.flush().unwrap();
        });
        (addr, h)
    }

    #[test]
    fn proxy_injects_credential_for_allowed_host() {
        let (up_addr, up_thread) = spawn_upstream();
        let (b, gid) = broker_allowing("127.0.0.1");

        let proxy = TcpListener::bind("127.0.0.1:0").unwrap();
        let proxy_addr = proxy.local_addr().unwrap();
        let proxy_thread = thread::spawn(move || {
            let (client, _) = proxy.accept().unwrap();
            handle_conn(client, &b, gid).unwrap();
        });

        let mut c = TcpStream::connect(proxy_addr).unwrap();
        write!(c, "GET http://{up_addr}/ HTTP/1.1\r\nHost: {up_addr}\r\nAuthorization: Bearer client-leaked\r\n\r\n").unwrap();
        c.flush().unwrap();
        let mut resp = String::new();
        c.read_to_string(&mut resp).unwrap();

        assert!(
            resp.contains("auth=yes"),
            "proxy should inject the brokered credential:\n{resp}"
        );
        up_thread.join().unwrap();
        proxy_thread.join().unwrap();
    }

    #[test]
    fn proxy_denies_host_not_on_allowlist() {
        let (b, gid) = broker_allowing("example.com"); // 127.0.0.1 NOT allowed
        let proxy = TcpListener::bind("127.0.0.1:0").unwrap();
        let proxy_addr = proxy.local_addr().unwrap();
        let proxy_thread = thread::spawn(move || {
            let (client, _) = proxy.accept().unwrap();
            handle_conn(client, &b, gid).unwrap();
        });

        let mut c = TcpStream::connect(proxy_addr).unwrap();
        write!(c, "GET http://127.0.0.1:9/ HTTP/1.1\r\nHost: x\r\n\r\n").unwrap();
        c.flush().unwrap();
        let mut resp = String::new();
        c.read_to_string(&mut resp).unwrap();

        assert!(
            resp.contains("403"),
            "disallowed host should be blocked:\n{resp}"
        );
        proxy_thread.join().unwrap();
    }
}
