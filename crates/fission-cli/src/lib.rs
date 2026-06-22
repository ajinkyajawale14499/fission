//! Report logic for the `fission` CLI (kept in a lib so it's unit-testable).
//!
//! Parses the JSONL traces emitted by `fission-trace` and renders the
//! `bench` / `replay` / `diff` / `export` reports.

use fission_fork::{ess_sweep, toy_reward};
use fission_trace::{GroupTrace, RolloutRecord};

/// Extract the raw token for `"key":<token>` from one flat JSON line.
fn field<'a>(line: &'a str, key: &str) -> Option<&'a str> {
    let pat = format!("\"{key}\":");
    let start = line.find(&pat)? + pat.len();
    let rest = &line[start..];
    let end = rest.find([',', '}']).unwrap_or(rest.len());
    Some(rest[..end].trim())
}

/// Parse a `fission-trace` JSONL document back into a [`GroupTrace`].
pub fn parse_trace(jsonl: &str) -> Option<GroupTrace> {
    let mut checkpoint_seed = None;
    let mut warmup = None;
    let mut records = Vec::new();
    for line in jsonl.lines().filter(|l| !l.trim().is_empty()) {
        checkpoint_seed = Some(field(line, "checkpoint_seed")?.parse().ok()?);
        warmup = Some(field(line, "warmup")?.parse().ok()?);
        let reseed_raw = field(line, "reseed_seed")?;
        let reseed_seed = if reseed_raw == "null" {
            None
        } else {
            Some(reseed_raw.parse().ok()?)
        };
        records.push(RolloutRecord {
            fork_id: field(line, "fork_id")?.parse().ok()?,
            reseed_seed,
            k: field(line, "k")?.parse().ok()?,
            reward: field(line, "reward")?.parse().ok()?,
        });
    }
    Some(GroupTrace {
        checkpoint_seed: checkpoint_seed?,
        warmup: warmup?,
        records,
    })
}

/// Replay one fork's rollout and confirm it reproduces the recorded reward.
pub fn replay_report(trace: &GroupTrace, fork_id: usize) -> Option<String> {
    let rec = trace.records.iter().find(|r| r.fork_id == fork_id)?;
    let draws = trace.replay(rec);
    let head: Vec<String> = draws.iter().take(5).map(|d| format!("{d:.4}")).collect();
    Some(format!(
        "fork {fork_id}: reseed_seed={:?} k={} reward={:.6} (recorded {:.6})\nfirst draws: [{}]",
        rec.reseed_seed,
        rec.k,
        toy_reward(&draws),
        rec.reward,
        head.join(", ")
    ))
}

/// Summarize reward divergence across the group (degenerate = ≤1 distinct reward).
pub fn diff_report(trace: &GroupTrace) -> String {
    let rewards: Vec<f64> = trace.records.iter().map(|r| r.reward).collect();
    let mut distinct = rewards.clone();
    distinct.sort_by(|a, b| a.partial_cmp(b).unwrap());
    distinct.dedup();
    format!(
        "forks={} distinct_rewards={} degenerate={} rewards={:?}",
        trace.records.len(),
        distinct.len(),
        distinct.len() <= 1,
        rewards
    )
}

/// Pretty-print a trace as a table.
pub fn export_report(trace: &GroupTrace) -> String {
    let mut s = format!(
        "checkpoint_seed={} warmup={}\nfork_id  reseed_seed  k     reward\n",
        trace.checkpoint_seed, trace.warmup
    );
    for r in &trace.records {
        let reseed = r
            .reseed_seed
            .map(|x| x.to_string())
            .unwrap_or_else(|| "null".into());
        s.push_str(&format!(
            "{:>7}  {:>11}  {:>4}  {:.6}\n",
            r.fork_id, reseed, r.k, r.reward
        ));
    }
    s
}

/// Run the ESS / GRPO-degeneracy benchmark sweep and render a table.
pub fn bench_report(trials: usize, k: usize) -> String {
    let rows = ess_sweep(&[2, 4, 8, 16], trials, k, 1234);
    let mut s = String::from("N   naive_ess  reseal_ess  naive_degen%  reseal_degen%\n");
    for r in &rows {
        s.push_str(&format!(
            "{:>2}  {:>9.3}  {:>10.3}  {:>11.0}  {:>12.0}\n",
            r.n,
            r.naive_ess,
            r.reseed_ess,
            r.naive_degenerate_frac * 100.0,
            r.reseed_degenerate_frac * 100.0
        ));
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use fission_trace::trace_group;

    #[test]
    fn parse_roundtrips_a_trace() {
        let seeds: Vec<u64> = (0..4).map(|i| 100 + i).collect();
        let t = trace_group(42, 100, 4, 64, Some(&seeds));
        let parsed = parse_trace(&t.to_jsonl()).unwrap();
        assert_eq!(parsed.checkpoint_seed, 42);
        assert_eq!(parsed.warmup, 100);
        assert_eq!(parsed.records.len(), 4);
        assert_eq!(parsed.records[0].reseed_seed, Some(100));
        assert_eq!(parsed.records, t.records);
    }

    #[test]
    fn replay_finds_fork_and_reports_reward() {
        let seeds: Vec<u64> = (0..4).map(|i| 100 + i).collect();
        let t = trace_group(42, 100, 4, 128, Some(&seeds));
        assert!(replay_report(&t, 2).unwrap().contains("fork 2"));
        assert!(replay_report(&t, 99).is_none());
    }

    #[test]
    fn diff_flags_degenerate_naive_vs_reseal() {
        let naive = trace_group(42, 100, 8, 128, None);
        assert!(diff_report(&naive).contains("degenerate=true"));
        let seeds: Vec<u64> = (0..8).map(|i| 100 + i).collect();
        let reseal = trace_group(42, 100, 8, 128, Some(&seeds));
        assert!(diff_report(&reseal).contains("degenerate=false"));
    }

    #[test]
    fn bench_report_renders_rows() {
        let s = bench_report(3, 64);
        assert!(s.contains("naive_ess"));
        assert!(s.lines().count() >= 5);
    }
}
