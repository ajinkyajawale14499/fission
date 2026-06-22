//! Capstone orchestrator: compose the whole stack in one run.
//!
//! scheduler (place forks across runners) → real worker processes (naive vs resealed) →
//! measure ESS + GRPO degeneracy → trace the resealed group to JSONL.

use std::fs;
use std::path::PathBuf;

use fission_common::{WorkspaceEvent, WorkspaceState};
use fission_fork::{effective_sample_size, mean_pairwise_correlation, population_std, toy_reward};
use fission_proc::{spawn_group, ForkMode};
use fission_sched::Scheduler;
use fission_trace::{GroupTrace, RolloutRecord};

const N: usize = 8;
const SEED: u64 = 42;
const WARMUP: usize = 100;
const K: usize = 256;
const BASE_FRESH: u64 = 9000;

fn worker_path() -> PathBuf {
    let mut p = std::env::current_exe().expect("current_exe");
    p.pop(); // strip the fission-run filename
    p.push("fission-worker");
    p
}

fn ess(rollouts: &[Vec<f64>]) -> f64 {
    effective_sample_size(rollouts.len(), mean_pairwise_correlation(rollouts))
}

fn is_degenerate(rollouts: &[Vec<f64>]) -> bool {
    let rewards: Vec<f64> = rollouts.iter().map(|r| toy_reward(r)).collect();
    population_std(&rewards) < 1e-12
}

fn main() -> std::io::Result<()> {
    // 1. Control plane: place N forks across a runner pool.
    let mut sched = Scheduler::new(&[4, 4]);
    let placed = sched.place(N).into_iter().flatten().count();
    println!(
        "scheduler: placed {placed}/{N} forks  (runner0={}, runner1={})",
        sched.used(0),
        sched.used(1)
    );

    // 2. Real OS-process workers: naive vs resealed groups.
    let worker = worker_path();
    let naive = spawn_group(&worker, SEED, WARMUP, K, ForkMode::Naive, N)?;
    let reseal = spawn_group(
        &worker,
        SEED,
        WARMUP,
        K,
        ForkMode::Reseal {
            base_fresh: BASE_FRESH,
        },
        N,
    )?;

    // 3. Measure the consequence.
    println!(
        "naive : ESS={:.2}  degenerate={}",
        ess(&naive),
        is_degenerate(&naive)
    );
    println!(
        "reseal: ESS={:.2}  degenerate={}",
        ess(&reseal),
        is_degenerate(&reseal)
    );

    // 4. Trace the resealed group → JSONL artifact.
    let records: Vec<RolloutRecord> = reseal
        .iter()
        .enumerate()
        .map(|(i, r)| RolloutRecord {
            fork_id: i,
            reseed_seed: Some(BASE_FRESH + i as u64),
            k: K,
            reward: toy_reward(r),
        })
        .collect();
    let trace = GroupTrace {
        checkpoint_seed: SEED,
        warmup: WARMUP,
        records,
    };
    fs::create_dir_all("results")?;
    fs::write("results/trace.jsonl", trace.to_jsonl())?;
    println!(
        "wrote results/trace.jsonl ({} records)",
        trace.records.len()
    );

    // 5. Workspace lifecycle: each fork goes New → Quarantined (restore) → Ready (reseal).
    let ready = (0..reseal.len())
        .filter(|_| {
            WorkspaceState::New
                .apply(WorkspaceEvent::Restore)
                .and_then(|s| s.apply(WorkspaceEvent::Reseal))
                == Ok(WorkspaceState::Ready)
        })
        .count();
    println!(
        "workspaces: {ready}/{} ready (New\u{2192}Quarantined\u{2192}Ready)",
        reseal.len()
    );
    Ok(())
}
