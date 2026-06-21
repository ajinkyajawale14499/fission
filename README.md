# fission

**Branch-safe forking for agentic RL rollouts.**

To run a GRPO/PPO group you fork N rollout environments from one checkpoint. The naive path copies
the worker's in-memory PRNG state verbatim, so all N "independent" rollouts draw the *same*
randomness, collapse toward identical trajectories, and the group of N carries the statistical
weight of **one** sample — silently biasing the group-relative advantage estimate.

`fission` treats statistical independence as a first-class guarantee: every fork is **resealed**
(fresh entropy injected) before it goes live, and the effect is **measured**, not asserted.

## Headline result (M0 — runs on CPU, no GPU)
| Fork mode | mean pairwise corr | effective sample size (N=8) |
|-----------|--------------------|------------------------------|
| **naive** (shared PRNG state) | ≈ 1.0 | **≈ 1** — a group of 8 is really a group of 1 |
| **reseal** (fresh entropy per fork) | ≈ 0.0 | **≈ 8** |

## Layout
- `crates/fission-fork` — fork + reseal core and the correctness measurement (Pearson correlation → ESS). `cargo test` to verify.
- *(planned)* real process/container isolation (Linux namespaces + CRIU), a control plane, and per-rollout trajectory tracing.

## Build
```bash
cargo test            # verify the branch-safe-fork guarantee
```

## Prior art
Agentic-sandbox systems (E2B, Modal, Daytona) and the RL post-training frameworks that sit above
this layer (verl, OpenRLHF, TRL). `fission` is an independent, from-scratch implementation centered
on the correctness guarantee and its measurement.
