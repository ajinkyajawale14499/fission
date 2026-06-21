//! Orchestrate a group of real OS worker processes.
//!
//! Each worker is a separate process that *restores a checkpoint* — deterministically
//! reconstructed from `(seed, warmup)` — then optionally reseals (reseeds) before producing
//! its rollout. This mirrors snapshot → restore → (reseal) at the process level, and is the
//! step toward wrapping the spawn in Linux namespaces/cgroups + CRIU.

use std::io;
use std::path::Path;
use std::process::Command;

/// How children relate to the restored checkpoint.
#[derive(Debug, Clone, Copy)]
pub enum ForkMode {
    /// Every child restores the identical checkpoint state (correlated).
    Naive,
    /// Each child reseeds from a distinct fresh seed `base_fresh + index` (independent).
    Reseal { base_fresh: u64 },
}

/// Spawn `n` worker processes, each restoring checkpoint `(seed, warmup)` and emitting a
/// `k`-length rollout. Returns each worker's draw sequence, parsed from its stdout.
pub fn spawn_group(
    worker_bin: &Path,
    seed: u64,
    warmup: usize,
    k: usize,
    mode: ForkMode,
    n: usize,
) -> io::Result<Vec<Vec<f64>>> {
    let mut groups = Vec::with_capacity(n);
    for i in 0..n {
        let mut cmd = Command::new(worker_bin);
        cmd.arg("--seed")
            .arg(seed.to_string())
            .arg("--warmup")
            .arg(warmup.to_string())
            .arg("--k")
            .arg(k.to_string());
        if let ForkMode::Reseal { base_fresh } = mode {
            cmd.arg("--reseed").arg((base_fresh + i as u64).to_string());
        }

        let output = cmd.output()?;
        if !output.status.success() {
            return Err(io::Error::other(format!(
                "worker {i} exited with {}: {}",
                output.status,
                String::from_utf8_lossy(&output.stderr)
            )));
        }

        let draws = String::from_utf8_lossy(&output.stdout)
            .lines()
            .filter(|l| !l.trim().is_empty())
            .map(|l| {
                l.trim()
                    .parse::<f64>()
                    .map_err(|e| io::Error::other(format!("bad worker draw {l:?}: {e}")))
            })
            .collect::<io::Result<Vec<f64>>>()?;
        groups.push(draws);
    }
    Ok(groups)
}
