//! Integration tests: spawn real worker processes and verify the branch-safe-fork
//! result reproduces across genuine OS processes (not just in-memory clones).

use std::path::Path;

use fission_fork::{effective_sample_size, mean_pairwise_correlation};
use fission_proc::{spawn_group, ForkMode};

fn worker_bin() -> &'static str {
    // Cargo sets this for integration tests of the package that defines the binary.
    env!("CARGO_BIN_EXE_fission-worker")
}

#[test]
fn naive_forked_processes_collapse_to_one() {
    let rollouts = spawn_group(Path::new(worker_bin()), 42, 100, 64, ForkMode::Naive, 8).unwrap();
    assert_eq!(rollouts.len(), 8);
    for r in &rollouts[1..] {
        assert_eq!(
            *r, rollouts[0],
            "naive workers restore identical checkpoint state"
        );
    }
    let rho = mean_pairwise_correlation(&rollouts);
    let ess = effective_sample_size(8, rho);
    assert!(
        (ess - 1.0).abs() < 1e-9,
        "naive ESS should be 1.0, got {ess}"
    );
}

#[test]
fn resealed_forked_processes_are_independent() {
    let rollouts = spawn_group(
        Path::new(worker_bin()),
        42,
        100,
        256,
        ForkMode::Reseal { base_fresh: 1000 },
        8,
    )
    .unwrap();
    assert_ne!(rollouts[0], rollouts[1], "resealed workers must diverge");
    let rho = mean_pairwise_correlation(&rollouts);
    let ess = effective_sample_size(8, rho);
    assert!(
        ess > 6.0,
        "resealed ESS should approach N=8, got {ess} (rho={rho})"
    );
}
