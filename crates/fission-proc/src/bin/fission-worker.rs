//! Rollout worker process.
//!
//! Restores a checkpoint deterministically from `(--seed, --warmup)`, optionally reseals via
//! `--reseed <fresh>`, then emits a `--k`-length rollout — one round-trippable f64 per line on
//! stdout. The parent (`fission-proc::spawn_group`) collects these and measures independence.

use std::io::{BufWriter, Write};

use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

fn flag(name: &str) -> Option<String> {
    let args: Vec<String> = std::env::args().collect();
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1).cloned())
}

fn main() {
    let seed: u64 = flag("--seed")
        .and_then(|s| s.parse().ok())
        .expect("--seed <u64>");
    let warmup: usize = flag("--warmup").and_then(|s| s.parse().ok()).unwrap_or(0);
    let k: usize = flag("--k")
        .and_then(|s| s.parse().ok())
        .expect("--k <usize>");
    let reseed: Option<u64> = flag("--reseed").and_then(|s| s.parse().ok());

    // Restore the checkpoint: deterministic from (seed, warmup) — same state every worker.
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    for _ in 0..warmup {
        let _: u64 = rng.gen();
    }

    // Reseal: replace the restored PRNG with one seeded from fresh entropy.
    if let Some(fresh) = reseed {
        rng = ChaCha8Rng::seed_from_u64(fresh);
    }

    let stdout = std::io::stdout();
    let mut w = BufWriter::new(stdout.lock());
    for _ in 0..k {
        let v: f64 = rng.gen();
        writeln!(w, "{v}").expect("write draw");
    }
}
