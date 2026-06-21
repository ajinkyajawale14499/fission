//! BDD (Gherkin) scenarios for branch-safe forking, run via `cucumber`.
//! Feature file: tests/features/fork.feature.

use cucumber::{given, then, when, World};
use fission_fork::{
    effective_sample_size, fork_naive, fork_reseed, mean_pairwise_correlation, population_std,
    toy_reward, Worker,
};

#[derive(cucumber::World, Debug, Default)]
struct ForkWorld {
    seed: u64,
    warmup: usize,
    rollouts: Vec<Vec<f64>>,
}

#[given(expr = "a checkpoint seeded at {int} warmed up {int} steps")]
fn a_checkpoint(world: &mut ForkWorld, seed: u64, warmup: usize) {
    world.seed = seed;
    world.warmup = warmup;
}

#[when(expr = "I fork {int} children naively and roll out {int} draws")]
fn fork_naively(world: &mut ForkWorld, n: usize, k: usize) {
    let checkpoint = Worker::started(world.seed, world.warmup);
    world.rollouts = fork_naive(&checkpoint, n)
        .into_iter()
        .map(|mut c| c.rollout(k))
        .collect();
}

#[when(expr = "I fork {int} children with reseal and roll out {int} draws")]
fn fork_with_reseal(world: &mut ForkWorld, n: usize, k: usize) {
    let checkpoint = Worker::started(world.seed, world.warmup);
    let seeds: Vec<u64> = (0..n as u64).map(|i| 9000 + i).collect();
    world.rollouts = fork_reseed(&checkpoint, &seeds)
        .into_iter()
        .map(|mut c| c.rollout(k))
        .collect();
}

#[then("the rollouts are identical")]
fn rollouts_identical(world: &mut ForkWorld) {
    for r in &world.rollouts[1..] {
        assert_eq!(*r, world.rollouts[0], "naive rollouts should be identical");
    }
}

#[then("the rollouts differ")]
fn rollouts_differ(world: &mut ForkWorld) {
    assert_ne!(
        world.rollouts[0], world.rollouts[1],
        "resealed rollouts should differ"
    );
}

#[then(expr = "the effective sample size is {int}")]
fn ess_is(world: &mut ForkWorld, expected: usize) {
    let ess = effective_sample_size(
        world.rollouts.len(),
        mean_pairwise_correlation(&world.rollouts),
    );
    assert!(
        (ess - expected as f64).abs() < 1e-9,
        "ESS should be {expected}, got {ess}"
    );
}

#[then(expr = "the effective sample size is at least {int}")]
fn ess_at_least(world: &mut ForkWorld, lo: usize) {
    let ess = effective_sample_size(
        world.rollouts.len(),
        mean_pairwise_correlation(&world.rollouts),
    );
    assert!(ess >= lo as f64, "ESS should be >= {lo}, got {ess}");
}

#[then("the GRPO group is degenerate")]
fn group_degenerate(world: &mut ForkWorld) {
    let rewards: Vec<f64> = world.rollouts.iter().map(|r| toy_reward(r)).collect();
    assert!(
        population_std(&rewards) < 1e-12,
        "reward variance should be ~0 (degenerate)"
    );
}

#[then("the GRPO group is not degenerate")]
fn group_not_degenerate(world: &mut ForkWorld) {
    let rewards: Vec<f64> = world.rollouts.iter().map(|r| toy_reward(r)).collect();
    assert!(
        population_std(&rewards) > 1e-12,
        "reward variance should be > 0 (usable signal)"
    );
}

#[tokio::main]
async fn main() {
    ForkWorld::cucumber()
        .run_and_exit("tests/features/fork.feature")
        .await;
}
