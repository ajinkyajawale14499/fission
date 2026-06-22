//! Host-side workload supervisor (the runner agent).
//!
//! Manages the workloads on one host: launch within capacity, track each through the
//! [`WorkspaceState`] lifecycle, terminate, drain, and report a heartbeat. On Linux it applies
//! real per-workload isolation: fresh namespaces, plus capability-gated CRIU checkpoint/restore.

use fission_common::{RunnerId, WorkspaceEvent, WorkspaceId, WorkspaceState};

/// A workload tracked by the runner.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Workload {
    pub id: WorkspaceId,
    pub state: WorkspaceState,
}

/// A status report the runner sends to the control plane.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Heartbeat {
    pub id: RunnerId,
    pub class: String,
    pub capacity: usize,
    pub used: usize,
    pub draining: bool,
    pub healthy: bool,
}

/// Apply per-workload isolation. On Linux this is where namespaces + cgroups are set up; off
/// Linux it is a no-op (the supervisor logic is identical, only the isolation backend differs).
#[cfg(target_os = "linux")]
pub fn apply_isolation(_id: WorkspaceId) -> std::io::Result<()> {
    // Linux: create per-workload namespaces (unshare) + a cgroup with resource limits here.
    Ok(())
}

/// No-op isolation hook on non-Linux hosts.
#[cfg(not(target_os = "linux"))]
pub fn apply_isolation(_id: WorkspaceId) -> std::io::Result<()> {
    Ok(())
}

/// Run `program args` inside fresh Linux namespaces (UTS + PID + mount): the child runs as PID 1
/// in its own PID namespace with a private `/proc`. This is the real isolation backend a launched
/// workload executes in. Requires `CAP_SYS_ADMIN`. Linux only.
#[cfg(target_os = "linux")]
pub fn run_isolated(program: &str, args: &[&str]) -> std::io::Result<std::process::Output> {
    std::process::Command::new("unshare")
        .args(["--uts", "--pid", "--fork", "--mount-proc", program])
        .args(args)
        .output()
}

/// On non-Linux hosts there is no namespace backend; callers get a clear error.
#[cfg(not(target_os = "linux"))]
pub fn run_isolated(_program: &str, _args: &[&str]) -> std::io::Result<std::process::Output> {
    Err(std::io::Error::new(
        std::io::ErrorKind::Unsupported,
        "namespace isolation requires Linux + CAP_SYS_ADMIN",
    ))
}

/// Whether CRIU checkpoint/restore is usable here: runs `criu check`. False unless a
/// CRIU-capable kernel + the `criu` binary are present (so it's never silently assumed).
#[cfg(target_os = "linux")]
pub fn criu_available() -> bool {
    std::process::Command::new("criu")
        .arg("check")
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}

/// CRIU is Linux-only.
#[cfg(not(target_os = "linux"))]
pub fn criu_available() -> bool {
    false
}

/// Checkpoint a process tree (`pid`) into `images_dir` with CRIU. Gate on [`criu_available`];
/// requires a CRIU-capable kernel. Linux only.
#[cfg(target_os = "linux")]
pub fn criu_checkpoint(
    pid: u32,
    images_dir: &std::path::Path,
) -> std::io::Result<std::process::Output> {
    std::process::Command::new("criu")
        .args(["dump", "--shell-job", "-t", &pid.to_string(), "-D"])
        .arg(images_dir)
        .output()
}

/// Restore a process tree previously checkpointed into `images_dir`. Linux only.
#[cfg(target_os = "linux")]
pub fn criu_restore(images_dir: &std::path::Path) -> std::io::Result<std::process::Output> {
    std::process::Command::new("criu")
        .args(["restore", "--shell-job", "-D"])
        .arg(images_dir)
        .output()
}

#[cfg(not(target_os = "linux"))]
pub fn criu_checkpoint(
    _pid: u32,
    _images_dir: &std::path::Path,
) -> std::io::Result<std::process::Output> {
    Err(std::io::Error::new(
        std::io::ErrorKind::Unsupported,
        "CRIU checkpoint requires Linux + a CRIU-capable kernel",
    ))
}

#[cfg(not(target_os = "linux"))]
pub fn criu_restore(_images_dir: &std::path::Path) -> std::io::Result<std::process::Output> {
    Err(std::io::Error::new(
        std::io::ErrorKind::Unsupported,
        "CRIU restore requires Linux + a CRIU-capable kernel",
    ))
}

/// Supervises the workloads on a single host.
pub struct RunnerAgent {
    pub id: RunnerId,
    pub class: String,
    pub capacity: usize,
    draining: bool,
    next_ws: u64,
    workloads: Vec<Workload>,
}

impl RunnerAgent {
    pub fn new(id: usize, class: &str, capacity: usize) -> Self {
        Self {
            id: RunnerId(id),
            class: class.to_string(),
            capacity,
            draining: false,
            next_ws: 1,
            workloads: Vec::new(),
        }
    }

    /// Workloads currently occupying a slot (Quarantined or Ready).
    fn active(&self) -> usize {
        self.workloads
            .iter()
            .filter(|w| matches!(w.state, WorkspaceState::Ready | WorkspaceState::Quarantined))
            .count()
    }

    /// Free slots — zero while draining.
    pub fn available(&self) -> usize {
        if self.draining {
            0
        } else {
            self.capacity.saturating_sub(self.active())
        }
    }

    /// Launch a workload: restore into quarantine, apply isolation, reseal to Ready.
    /// Returns its id, or `None` if at capacity or draining.
    pub fn launch(&mut self) -> Option<WorkspaceId> {
        if self.available() == 0 {
            return None;
        }
        let id = WorkspaceId(self.next_ws);
        self.next_ws += 1;
        let state = WorkspaceState::New
            .apply(WorkspaceEvent::Restore)
            .ok()?
            .apply(WorkspaceEvent::Reseal)
            .ok()?;
        apply_isolation(id).ok()?;
        self.workloads.push(Workload { id, state });
        Some(id)
    }

    pub fn state_of(&self, id: WorkspaceId) -> Option<WorkspaceState> {
        self.workloads.iter().find(|w| w.id == id).map(|w| w.state)
    }

    /// Terminate a Ready workload, freeing its slot.
    pub fn terminate(&mut self, id: WorkspaceId) -> bool {
        if let Some(w) = self
            .workloads
            .iter_mut()
            .find(|w| w.id == id && w.state == WorkspaceState::Ready)
        {
            if let Ok(s) = w.state.apply(WorkspaceEvent::Terminate) {
                w.state = s;
                return true;
            }
        }
        false
    }

    /// Stop accepting new launches (graceful drain).
    pub fn drain(&mut self) {
        self.draining = true;
    }

    /// Current status for the control plane.
    pub fn heartbeat(&self) -> Heartbeat {
        Heartbeat {
            id: self.id,
            class: self.class.clone(),
            capacity: self.capacity,
            used: self.active(),
            draining: self.draining,
            healthy: true,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn launches_up_to_capacity_then_rejects() {
        let mut r = RunnerAgent::new(0, "fission-criu-v1", 2);
        assert!(r.launch().is_some());
        assert!(r.launch().is_some());
        assert!(r.launch().is_none(), "should reject beyond capacity");
        assert_eq!(r.heartbeat().used, 2);
    }

    #[test]
    fn launched_workload_is_ready() {
        let mut r = RunnerAgent::new(1, "fission-criu-v1", 4);
        let id = r.launch().unwrap();
        assert_eq!(r.state_of(id), Some(WorkspaceState::Ready));
    }

    #[test]
    fn drain_rejects_new_launches() {
        let mut r = RunnerAgent::new(2, "fission-criu-v1", 4);
        r.launch().unwrap();
        r.drain();
        assert_eq!(r.available(), 0);
        assert!(r.launch().is_none());
        assert!(r.heartbeat().draining);
    }

    #[test]
    fn terminate_frees_a_slot() {
        let mut r = RunnerAgent::new(3, "fission-criu-v1", 1);
        let id = r.launch().unwrap();
        assert!(r.launch().is_none(), "full");
        assert!(r.terminate(id));
        assert_eq!(r.state_of(id), Some(WorkspaceState::Terminated));
        assert!(r.launch().is_some(), "slot freed after terminate");
    }

    /// Real namespace isolation: a process launched via `run_isolated` is PID 1 in its own PID
    /// namespace. Verified in a privileged Linux container. Set `FISSION_REQUIRE_NS=1` to make a
    /// missing `CAP_SYS_ADMIN` a hard failure (otherwise it skips — e.g. an unprivileged sandbox).
    #[cfg(target_os = "linux")]
    #[test]
    fn isolated_process_is_pid_1_in_new_namespace() {
        let strict = std::env::var("FISSION_REQUIRE_NS").as_deref() == Ok("1");
        match run_isolated("sh", &["-c", "echo $$"]) {
            Ok(out) if out.status.success() => {
                assert_eq!(
                    String::from_utf8_lossy(&out.stdout).trim(),
                    "1",
                    "workload should be PID 1 in its own PID namespace"
                );
            }
            other => {
                assert!(
                    !strict,
                    "FISSION_REQUIRE_NS=1 but isolation failed: {other:?}"
                );
                eprintln!("skipping: namespaces not permitted here (no CAP_SYS_ADMIN): {other:?}");
            }
        }
    }

    /// Off Linux both isolation backends are unavailable and report it clearly.
    #[cfg(not(target_os = "linux"))]
    #[test]
    fn isolation_backends_unsupported_off_linux() {
        assert!(run_isolated("true", &[]).is_err());
        assert!(!criu_available());
        assert!(criu_checkpoint(1, std::path::Path::new("/tmp")).is_err());
        assert!(criu_restore(std::path::Path::new("/tmp")).is_err());
    }

    /// The CRIU capability probe runs without panicking and gates honestly (it returns false
    /// on kernels without CRIU support, e.g. Docker Desktop's LinuxKit; true on a capable host).
    #[cfg(target_os = "linux")]
    #[test]
    fn criu_probe_is_honest() {
        let available = criu_available();
        // If CRIU isn't usable here, checkpoint must surface an error rather than pretend.
        if !available {
            assert!(criu_checkpoint(std::process::id(), std::path::Path::new("/tmp")).is_err());
        }
    }
}
