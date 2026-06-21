# fission

**Branch-safe forking for agentic RL rollouts — implemented and measured.**

To run a GRPO/PPO group you fork *N* rollout environments from one checkpoint. The naive path
copies the worker's in-memory PRNG state verbatim, so all *N* "independent" rollouts draw the
**same** randomness, collapse toward identical trajectories, and the group of *N* carries the
statistical weight of **one** sample. Worse: identical rollouts → identical rewards → the GRPO
group-relative advantage `A_i = (r_i − mean)/std` has `std = 0` → **undefined / zero advantage →
no gradient.**

`fission` treats statistical independence as a first-class guarantee: every fork is **resealed**
(fresh entropy injected) before it goes live — and the effect is **measured**, not asserted.

## The result

![Effective sample size: naive vs reseal forking](results/ess_sweep.svg)

| N  | naive ESS | reseal ESS | naive degenerate % | reseal degenerate % |
|----|-----------|------------|--------------------|---------------------|
| 2  | 1.00      | 1.96       | 100%               | 0%                  |
| 4  | 1.00      | 3.93       | 100%               | 0%                  |
| 8  | 1.00      | 7.73       | 100%               | 0%                  |
| 16 | 1.00      | 15.47      | 100%               | 0%                  |

- **Naive forks:** effective sample size = **1 regardless of N** (a group of 16 is statistically a
  group of 1), and **100% of GRPO groups are degenerate** — zero reward variance, no gradient.
- **Resealed forks:** ESS ≈ **N**, and **0%** of groups are degenerate — every fork is a usable,
  independent training signal.

Reproduce it: `cargo run -p fission-study` (writes `results/ess_sweep.csv` + `.svg`).

## How it works
- **Checkpoint** = a worker's PRNG state (here, deterministically `(seed, warmup)`).
- **Fork (naive)** = restore that state into N children → identical streams.
- **Reseal** = on fork, reseed each child from fresh entropy → independent streams.
- **Measure** = mean pairwise Pearson correlation → effective sample size `ESS = N/(1+(N−1)ρ)`;
  and GRPO group degeneracy = whether the group's reward variance is ~0.

## Crates
| Crate | Role |
|-------|------|
| `fission-fork` | The core: `Worker`, `fork_naive`/`fork_reseed`, correlation → ESS, `grpo_advantages`, `ess_sweep`. |
| `fission-proc` | Real OS-process isolation: `spawn_group` launches N `fission-worker` processes that restore a checkpoint (+ optional reseal) and stream their rollout back. |
| `fission-study` | Runs the sweep; prints the table + ASCII bars; writes the CSV + SVG chart. |

## Build & test
```bash
cargo test                 # unit + BDD (Gherkin) + integration + E2E
cargo run -p fission-study # regenerate the headline result + chart
```

**Coverage:** unit tests (fork-core math), **BDD** scenarios via cucumber
(`crates/fission-fork/tests/features/fork.feature`), **integration** tests over real spawned
worker processes, and an **E2E** test that runs the shipped binary and validates its artifacts.

## Roadmap
- Real Linux isolation: wrap workers in namespaces/cgroups + CRIU checkpoint/restore.
- Per-rollout trajectory tracing (reward / cost / wall-time / steps).
- A scheduler + multi-runner control plane.

## Prior art
Agentic-sandbox systems (E2B, Modal, Daytona) and the RL post-training frameworks that sit above
this layer (verl, OpenRLHF, TRL). `fission` is an independent, from-scratch implementation centered
on the branch-safe-fork correctness guarantee and its measurement.
