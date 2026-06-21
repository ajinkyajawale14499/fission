//! Per-rollout trajectory tracing + deterministic replay.
//!
//! Each fork's rollout is recorded with enough state — `(checkpoint_seed, warmup, reseed_seed, k)`
//! — to reconstruct it exactly later. Traces serialize to JSONL (dependency-free) and replay
//! reproduces the original rollout bit-for-bit.

use fission_fork::{toy_reward, Worker};

/// One rollout's trace within a forked group.
#[derive(Debug, Clone, PartialEq)]
pub struct RolloutRecord {
    pub fork_id: usize,
    /// `Some(seed)` if this fork was resealed; `None` for a naive fork.
    pub reseed_seed: Option<u64>,
    pub k: usize,
    pub reward: f64,
}

/// A group of rollouts forked from one checkpoint, with the state needed to replay.
#[derive(Debug, Clone, PartialEq)]
pub struct GroupTrace {
    pub checkpoint_seed: u64,
    pub warmup: usize,
    pub records: Vec<RolloutRecord>,
}

impl GroupTrace {
    /// Reconstruct the worker for `record` and re-run its rollout, deterministically.
    pub fn replay(&self, record: &RolloutRecord) -> Vec<f64> {
        let mut w = Worker::started(self.checkpoint_seed, self.warmup);
        if let Some(seed) = record.reseed_seed {
            w.reseed(seed);
        }
        w.rollout(record.k)
    }

    /// Serialize the trace to JSONL — one JSON object per record, no dependencies.
    pub fn to_jsonl(&self) -> String {
        self.records
            .iter()
            .map(|r| {
                let reseed = match r.reseed_seed {
                    Some(s) => s.to_string(),
                    None => "null".to_string(),
                };
                format!(
                    r#"{{"checkpoint_seed":{},"warmup":{},"fork_id":{},"reseed_seed":{},"k":{},"reward":{}}}"#,
                    self.checkpoint_seed, self.warmup, r.fork_id, reseed, r.k, r.reward
                )
            })
            .collect::<Vec<_>>()
            .join("\n")
    }
}

/// Trace a forked group: run each fork's rollout and record its reward.
/// `reseed_seeds = None` → naive group; `Some(seeds)` → resealed (one seed per fork).
pub fn trace_group(
    checkpoint_seed: u64,
    warmup: usize,
    n: usize,
    k: usize,
    reseed_seeds: Option<&[u64]>,
) -> GroupTrace {
    let records = (0..n)
        .map(|fork_id| {
            let reseed_seed = reseed_seeds.map(|s| s[fork_id]);
            let mut w = Worker::started(checkpoint_seed, warmup);
            if let Some(seed) = reseed_seed {
                w.reseed(seed);
            }
            let reward = toy_reward(&w.rollout(k));
            RolloutRecord {
                fork_id,
                reseed_seed,
                k,
                reward,
            }
        })
        .collect();
    GroupTrace {
        checkpoint_seed,
        warmup,
        records,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn replay_reproduces_each_rollout_reward() {
        let seeds: Vec<u64> = (0..6).map(|i| 5000 + i).collect();
        let trace = trace_group(42, 100, 6, 128, Some(&seeds));
        for rec in &trace.records {
            assert_eq!(
                toy_reward(&trace.replay(rec)),
                rec.reward,
                "replay must reproduce the recorded reward exactly"
            );
        }
    }

    #[test]
    fn naive_group_rewards_are_identical() {
        let trace = trace_group(42, 100, 8, 256, None);
        for rec in &trace.records[1..] {
            assert_eq!(rec.reward, trace.records[0].reward);
            assert_eq!(rec.reseed_seed, None);
        }
    }

    #[test]
    fn resealed_group_rewards_vary() {
        let seeds: Vec<u64> = (0..8).map(|i| 5000 + i).collect();
        let trace = trace_group(42, 100, 8, 256, Some(&seeds));
        assert_ne!(trace.records[0].reward, trace.records[1].reward);
        assert_eq!(trace.records[0].reseed_seed, Some(5000));
    }

    #[test]
    fn jsonl_has_one_line_per_record() {
        let trace = trace_group(7, 50, 4, 64, None);
        let jsonl = trace.to_jsonl();
        assert_eq!(jsonl.lines().count(), 4);
        assert!(jsonl.contains("\"reward\":"));
        assert!(jsonl.contains("\"reseed_seed\":null"));
    }
}
