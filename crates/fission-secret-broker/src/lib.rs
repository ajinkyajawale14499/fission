//! Host-side secret broker.
//!
//! Credentials live here, on the host — never injected into the workload. A workspace gets a
//! *grant* (a handle + an egress allowlist); the real credential is resolved host-side at use
//! time. On fork, [`Broker::reseal`] revokes and re-issues every grant with fresh ids so a
//! restored snapshot can't reuse a parent's grant. (The reference project ships this as a stub.)

use std::collections::HashMap;

/// How a credential reaches its destination.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SecretMode {
    /// Credential is injected host-side by the egress proxy; the workload never holds it.
    BrokeredProxy,
    /// A short-lived token handed to the workload (still resolved host-side here).
    EphemeralEnv,
}

/// A live grant: a provider + the hosts it may reach + how the secret is delivered.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Grant {
    pub id: u64,
    pub provider: String,
    pub vault_ref: String,
    pub allowed_hosts: Vec<String>,
    pub mode: SecretMode,
    pub active: bool,
}

/// Resolves a `vault_ref` to a live credential value. Implementations live host-side only.
pub trait SecretResolver: Send + Sync {
    fn resolve(&self, vault_ref: &str) -> Option<String>;
}

/// Resolves `vault://foo/bar` from env var `FISSION_SECRET_FOO_BAR` (MVP, like the reference).
pub struct EnvSecretResolver;

impl SecretResolver for EnvSecretResolver {
    fn resolve(&self, vault_ref: &str) -> Option<String> {
        let key = format!(
            "FISSION_SECRET_{}",
            vault_ref
                .replace("vault://", "")
                .replace(['/', '-'], "_")
                .to_uppercase()
        );
        std::env::var(key).ok()
    }
}

/// In-memory resolver (tests / embedding).
#[derive(Default)]
pub struct MapResolver(pub HashMap<String, String>);

impl MapResolver {
    pub fn with(mut self, vault_ref: &str, value: &str) -> Self {
        self.0.insert(vault_ref.to_string(), value.to_string());
        self
    }
}

impl SecretResolver for MapResolver {
    fn resolve(&self, vault_ref: &str) -> Option<String> {
        self.0.get(vault_ref).cloned()
    }
}

/// True if `host` matches `pattern` — exact, or `*.suffix` (and the bare suffix). Port is stripped.
fn host_matches(pattern: &str, host: &str) -> bool {
    let host = host.split(':').next().unwrap_or(host);
    match pattern.strip_prefix("*.") {
        Some(suffix) => host == suffix || host.ends_with(&format!(".{suffix}")),
        None => host == pattern,
    }
}

/// Issues, revokes, and reseals credential grants; resolves credentials host-side.
pub struct Broker {
    next_id: u64,
    grants: Vec<Grant>,
    resolver: Box<dyn SecretResolver>,
}

impl Broker {
    pub fn new(resolver: impl SecretResolver + 'static) -> Self {
        Self {
            next_id: 1,
            grants: Vec::new(),
            resolver: Box::new(resolver),
        }
    }

    /// Issue a grant; returns its id.
    pub fn grant(
        &mut self,
        provider: &str,
        vault_ref: &str,
        allowed_hosts: &[&str],
        mode: SecretMode,
    ) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        self.grants.push(Grant {
            id,
            provider: provider.to_string(),
            vault_ref: vault_ref.to_string(),
            allowed_hosts: allowed_hosts.iter().map(|s| s.to_string()).collect(),
            mode,
            active: true,
        });
        id
    }

    pub fn revoke(&mut self, id: u64) {
        if let Some(g) = self.grants.iter_mut().find(|g| g.id == id) {
            g.active = false;
        }
    }

    pub fn revoke_all(&mut self) {
        for g in &mut self.grants {
            g.active = false;
        }
    }

    pub fn active_grants(&self) -> Vec<&Grant> {
        self.grants.iter().filter(|g| g.active).collect()
    }

    fn active(&self, id: u64) -> Option<&Grant> {
        self.grants.iter().find(|g| g.id == id && g.active)
    }

    /// Resolve the live credential for an active grant — host-side only.
    pub fn credential_for(&self, id: u64) -> Option<String> {
        let g = self.active(id)?;
        self.resolver.resolve(&g.vault_ref)
    }

    /// Whether an active grant permits egress to `host`.
    pub fn allows(&self, id: u64, host: &str) -> bool {
        self.active(id)
            .map(|g| g.allowed_hosts.iter().any(|p| host_matches(p, host)))
            .unwrap_or(false)
    }

    /// Reseal: revoke every active grant and re-issue it with a fresh id. Returns the new ids,
    /// in the order the old grants were issued. This is the post-fork hook that stops a restored
    /// snapshot from reusing the parent's grants.
    pub fn reseal(&mut self) -> Vec<u64> {
        let live: Vec<Grant> = self.grants.iter().filter(|g| g.active).cloned().collect();
        self.revoke_all();
        live.into_iter()
            .map(|g| {
                let hosts: Vec<&str> = g.allowed_hosts.iter().map(String::as_str).collect();
                self.grant(&g.provider, &g.vault_ref, &hosts, g.mode)
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn broker() -> Broker {
        Broker::new(MapResolver::default().with("vault://openai", "sk-test-123"))
    }

    #[test]
    fn grant_then_resolve_credential_host_side() {
        let mut b = broker();
        let id = b.grant(
            "openai",
            "vault://openai",
            &["api.openai.com"],
            SecretMode::BrokeredProxy,
        );
        assert_eq!(b.credential_for(id).as_deref(), Some("sk-test-123"));
    }

    #[test]
    fn revoke_deactivates_grant() {
        let mut b = broker();
        let id = b.grant(
            "openai",
            "vault://openai",
            &["api.openai.com"],
            SecretMode::BrokeredProxy,
        );
        b.revoke(id);
        assert!(b.active_grants().is_empty());
        assert_eq!(b.credential_for(id), None);
        assert!(!b.allows(id, "api.openai.com"));
    }

    #[test]
    fn unresolvable_ref_yields_no_credential() {
        let mut b = Broker::new(MapResolver::default());
        let id = b.grant(
            "x",
            "vault://missing",
            &["x.com"],
            SecretMode::BrokeredProxy,
        );
        assert_eq!(b.credential_for(id), None);
    }

    #[test]
    fn allowlist_exact_wildcard_and_port_strip() {
        let mut b = broker();
        let exact = b.grant(
            "o",
            "vault://openai",
            &["api.openai.com"],
            SecretMode::BrokeredProxy,
        );
        assert!(b.allows(exact, "api.openai.com"));
        assert!(b.allows(exact, "api.openai.com:443")); // port stripped
        assert!(!b.allows(exact, "evil.com"));

        let wild = b.grant(
            "o",
            "vault://openai",
            &["*.openai.com"],
            SecretMode::BrokeredProxy,
        );
        assert!(b.allows(wild, "api.openai.com"));
        assert!(b.allows(wild, "openai.com"));
        assert!(!b.allows(wild, "openai.evil.com"));
    }

    #[test]
    fn reseal_rotates_grant_ids() {
        let mut b = broker();
        let old = b.grant(
            "openai",
            "vault://openai",
            &["api.openai.com"],
            SecretMode::BrokeredProxy,
        );
        let new_ids = b.reseal();
        assert_eq!(new_ids.len(), 1);
        assert_ne!(new_ids[0], old, "reseal must issue a fresh id");
        assert_eq!(
            b.credential_for(old),
            None,
            "old grant is dead after reseal"
        );
        assert_eq!(b.credential_for(new_ids[0]).as_deref(), Some("sk-test-123"));
        assert!(b.allows(new_ids[0], "api.openai.com"));
    }
}
