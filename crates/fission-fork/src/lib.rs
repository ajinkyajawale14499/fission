//! Branch-safe forking of stochastic rollout workers.
//!
//! When you fork N rollout environments from one checkpoint to form a GRPO/PPO
//! group, the naive path copies the worker's in-memory PRNG state verbatim — so
//! every "independent" rollout draws the *same* randomness, the group collapses
//! toward identical trajectories, and N samples carry the statistical weight of
//! one. That biases the group-relative advantage estimate.
//!
//! This module models that core: fork workers from a checkpoint, optionally
//! **reseal** each fork (inject fresh entropy), and *measure* the resulting
//! statistical independence (mean pairwise correlation → effective sample size).

use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

/// A rollout worker whose stochastic behavior is driven by an in-memory PRNG.
/// Checkpointing the worker captures this PRNG state — exactly the thing that
/// correlates naive forks.
#[derive(Clone)]
pub struct Worker {
    rng: ChaCha8Rng,
}

impl Worker {
    /// Start a worker from a fixed seed and advance its PRNG by `warmup` draws,
    /// so a checkpoint taken now carries non-trivial in-flight state (mirrors a
    /// long-lived rollout process snapshotted mid-run).
    pub fn started(seed: u64, warmup: usize) -> Self {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        for _ in 0..warmup {
            let _: u64 = rng.gen();
        }
        Self { rng }
    }

    /// One rollout: draw `k` samples in [0, 1). These stand in for the random
    /// choices a stochastic policy makes while acting.
    pub fn rollout(&mut self, k: usize) -> Vec<f64> {
        (0..k).map(|_| self.rng.gen::<f64>()).collect()
    }

    pub fn reseed(&mut self, fresh_seed: u64) {
        self.rng = ChaCha8Rng::seed_from_u64(fresh_seed);
    }
}

/// Fork N children from one checkpoint WITHOUT reseeding — the naive path.
/// Every child inherits identical PRNG state, so their rollouts correlate.
pub fn fork_naive(checkpoint: &Worker, n: usize) -> Vec<Worker> {
    (0..n).map(|_| checkpoint.clone()).collect()
}

/// Fork children and reseal each from fresh entropy — branch-safe.
/// `fresh_seeds.len()` children are produced.
pub fn fork_reseed(checkpoint: &Worker, fresh_seeds: &[u64]) -> Vec<Worker> {
    fresh_seeds
        .iter()
        .map(|&s| {
            let mut child = checkpoint.clone();
            child.reseed(s);
            child
        })
        .collect()
}

/// Mean Pearson correlation over all pairs of rollout sequences.
/// Identical sequences → 1.0; independent → ~0.0. Fewer than 2 rollouts → 0.0.
pub fn mean_pairwise_correlation(rollouts: &[Vec<f64>]) -> f64 {
    let n = rollouts.len();
    if n < 2 {
        return 0.0;
    }
    let mut total = 0.0;
    let mut pairs = 0u64;
    for i in 0..n {
        for j in (i + 1)..n {
            total += pearson(&rollouts[i], &rollouts[j]);
            pairs += 1;
        }
    }
    total / pairs as f64
}

fn pearson(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len() as f64;
    if n == 0.0 {
        return 0.0;
    }
    let ma = a.iter().sum::<f64>() / n;
    let mb = b.iter().sum::<f64>() / n;
    let (mut cov, mut va, mut vb) = (0.0, 0.0, 0.0);
    for (x, y) in a.iter().zip(b) {
        cov += (x - ma) * (y - mb);
        va += (x - ma).powi(2);
        vb += (y - mb).powi(2);
    }
    if va == 0.0 || vb == 0.0 {
        // Degenerate variance: count exactly-equal sequences as fully correlated.
        return if a == b { 1.0 } else { 0.0 };
    }
    cov / (va.sqrt() * vb.sqrt())
}

/// Effective sample size of a group of `n` rollouts with mean pairwise
/// correlation `rho`: `ESS = n / (1 + (n - 1) * rho)`.
///
/// Naive fork (rho = 1) → 1; perfectly independent (rho = 0) → n.
pub fn effective_sample_size(n: usize, rho: f64) -> f64 {
    let n = n as f64;
    n / (1.0 + (n - 1.0) * rho.clamp(0.0, 1.0))
}

/// One row of an ESS sweep: effective sample size under naive vs resealed
/// forking for a group of `n` rollouts, averaged over `trials`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SweepRow {
    pub n: usize,
    pub naive_ess: f64,
    pub reseed_ess: f64,
    /// Fraction of trials whose naive-forked GRPO group was degenerate
    /// (≈zero reward variance → undefined/zero advantage → no gradient).
    pub naive_degenerate_frac: f64,
    /// Same, for resealed groups (expected ≈ 0).
    pub reseed_degenerate_frac: f64,
}

/// For each group size, average naive-vs-reseal ESS over `trials` independent
/// checkpoints. `k` = rollout length. Fully deterministic in `base_seed`.
pub fn ess_sweep(group_sizes: &[usize], trials: usize, k: usize, base_seed: u64) -> Vec<SweepRow> {
    let denom = trials.max(1) as f64;
    group_sizes
        .iter()
        .map(|&n| {
            let mut naive_acc = 0.0;
            let mut reseed_acc = 0.0;
            let mut naive_degen = 0.0;
            let mut reseed_degen = 0.0;
            for t in 0..trials as u64 {
                let checkpoint = Worker::started(base_seed.wrapping_add(t), 100);

                let naive: Vec<_> = fork_naive(&checkpoint, n)
                    .into_iter()
                    .map(|mut w| w.rollout(k))
                    .collect();
                naive_acc += effective_sample_size(n, mean_pairwise_correlation(&naive));

                let seeds: Vec<u64> = (0..n as u64)
                    .map(|i| base_seed.wrapping_mul(1_000_003).wrapping_add(t * 1024 + i))
                    .collect();
                let reseed: Vec<_> = fork_reseed(&checkpoint, &seeds)
                    .into_iter()
                    .map(|mut w| w.rollout(k))
                    .collect();
                reseed_acc += effective_sample_size(n, mean_pairwise_correlation(&reseed));
                if group_is_degenerate(&naive) {
                    naive_degen += 1.0;
                }
                if group_is_degenerate(&reseed) {
                    reseed_degen += 1.0;
                }
            }
            SweepRow {
                n,
                naive_ess: naive_acc / denom,
                reseed_ess: reseed_acc / denom,
                naive_degenerate_frac: naive_degen / denom,
                reseed_degenerate_frac: reseed_degen / denom,
            }
        })
        .collect()
}

/// Population standard deviation.
pub fn population_std(xs: &[f64]) -> f64 {
    let n = xs.len() as f64;
    if n == 0.0 {
        return 0.0;
    }
    let mean = xs.iter().sum::<f64>() / n;
    (xs.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / n).sqrt()
}

/// A toy scalar reward for a rollout: the mean of its draws — a continuous
/// stand-in for a stochastic policy's return on a verifiable task.
pub fn toy_reward(rollout: &[f64]) -> f64 {
    if rollout.is_empty() {
        return 0.0;
    }
    rollout.iter().sum::<f64>() / rollout.len() as f64
}

/// GRPO group-relative advantages: `A_i = (r_i - mean) / (std + eps)`.
/// When the group's rewards are identical (naive forks), `std = 0` and every
/// advantage collapses to ~0 — the group contributes no gradient.
pub fn grpo_advantages(rewards: &[f64]) -> Vec<f64> {
    let n = rewards.len() as f64;
    if n == 0.0 {
        return vec![];
    }
    let mean = rewards.iter().sum::<f64>() / n;
    let std = population_std(rewards);
    rewards.iter().map(|r| (r - mean) / (std + 1e-8)).collect()
}

/// A GRPO group is degenerate when its rollouts' rewards have ~zero variance:
/// the group-relative advantage is then undefined/zero (no gradient signal).
fn group_is_degenerate(rollouts: &[Vec<f64>]) -> bool {
    let rewards: Vec<f64> = rollouts.iter().map(|r| toy_reward(r)).collect();
    population_std(&rewards) < 1e-12
}

#[cfg(test)]
mod tests {
    use super::*;

    fn checkpoint() -> Worker {
        Worker::started(42, 100)
    }

    #[test]
    fn naive_forks_draw_identical_sequences() {
        let rollouts: Vec<_> = fork_naive(&checkpoint(), 8)
            .into_iter()
            .map(|mut w| w.rollout(64))
            .collect();
        for r in &rollouts[1..] {
            assert_eq!(*r, rollouts[0], "naive forks must share PRNG state");
        }
    }

    #[test]
    fn naive_fork_collapses_to_one_effective_sample() {
        let rollouts: Vec<_> = fork_naive(&checkpoint(), 8)
            .into_iter()
            .map(|mut w| w.rollout(64))
            .collect();
        let rho = mean_pairwise_correlation(&rollouts);
        let ess = effective_sample_size(8, rho);
        assert!((rho - 1.0).abs() < 1e-9, "rho should be 1.0, got {rho}");
        assert!((ess - 1.0).abs() < 1e-9, "ESS should be 1.0, got {ess}");
    }

    #[test]
    fn reseed_forks_draw_different_sequences() {
        let seeds: Vec<u64> = (0..8).map(|i| 1000 + i).collect();
        let rollouts: Vec<_> = fork_reseed(&checkpoint(), &seeds)
            .into_iter()
            .map(|mut w| w.rollout(64))
            .collect();
        assert_ne!(rollouts[0], rollouts[1], "reseeded forks must diverge");
    }

    #[test]
    fn reseed_fork_recovers_independent_samples() {
        let seeds: Vec<u64> = (0..8).map(|i| 1000 + i).collect();
        let rollouts: Vec<_> = fork_reseed(&checkpoint(), &seeds)
            .into_iter()
            .map(|mut w| w.rollout(512))
            .collect();
        let rho = mean_pairwise_correlation(&rollouts);
        let ess = effective_sample_size(8, rho);
        assert!(
            rho.abs() < 0.15,
            "independent rollouts → low corr, got {rho}"
        );
        assert!(ess > 6.0, "ESS should approach N=8, got {ess}");
    }

    #[test]
    fn reseed_actually_changes_the_stream() {
        let mut a = checkpoint();
        let mut b = checkpoint();
        b.reseed(777);
        assert_ne!(a.rollout(32), b.rollout(32));
    }

    #[test]
    fn sweep_separates_naive_from_resealed() {
        let rows = ess_sweep(&[2, 4, 8, 16], 5, 256, 7);
        assert_eq!(rows.len(), 4);
        for row in rows {
            assert!(
                (row.naive_ess - 1.0).abs() < 1e-6,
                "naive ESS≈1, got {row:?}"
            );
            assert!(
                row.reseed_ess > row.n as f64 * 0.7,
                "reseal ESS≈N, got {row:?}"
            );
        }
    }

    #[test]
    fn advantages_degenerate_when_rewards_identical() {
        let adv = grpo_advantages(&[0.5; 8]);
        assert!(
            adv.iter().all(|a| a.abs() < 1e-6),
            "identical rewards → ~zero advantages: {adv:?}"
        );
    }

    #[test]
    fn advantages_are_standardized_when_rewards_vary() {
        let adv = grpo_advantages(&[0.1, 0.3, 0.5, 0.7, 0.9]);
        let mean = adv.iter().sum::<f64>() / adv.len() as f64;
        assert!(
            mean.abs() < 1e-9,
            "advantages should have mean ~0, got {mean}"
        );
        assert!(
            (population_std(&adv) - 1.0).abs() < 1e-6,
            "advantages should have std ~1"
        );
    }

    #[test]
    fn sweep_shows_grpo_advantage_degeneracy() {
        let rows = ess_sweep(&[2, 4, 8, 16], 5, 256, 7);
        for r in rows {
            assert!(
                (r.naive_degenerate_frac - 1.0).abs() < 1e-9,
                "naive groups degenerate (no gradient), got {r:?}"
            );
            assert!(
                r.reseed_degenerate_frac < 1e-9,
                "resealed groups non-degenerate, got {r:?}"
            );
        }
    }
}
