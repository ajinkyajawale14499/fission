# fission

**A sandbox for agentic RL rollouts that keeps forked rollouts statistically independent — and proves it.**

![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)
![Rust](https://img.shields.io/badge/rust-stable-orange.svg)

`fission` forks rollout environments from a checkpoint, **reseals** each fork with fresh entropy so
the copies stay independent, traces every rollout, and runs them under a small control plane — and
it **measures** the independence guarantee instead of asserting it.

---

## The problem

To train an agent with GRPO/PPO you take one checkpoint, run a **group of N rollouts** from it, and
compare them to decide which behaviour was better.

If you create those N rollouts by cloning a running process, every copy inherits the **same
random-number state**. So all N make the **same random choices**, get the **same reward**, and your
"group of N" is really worth **one** sample. With no spread in the rewards there is nothing to
compare — the group-relative advantage `A_i = (r_i − mean)/std` has `std = 0`, so the training
signal for that group is **zero**.

## What fission does

When it forks a rollout it **reseals** the copy first — injecting fresh randomness so each fork is
genuinely independent. N forks become a real group of N again. And `fission` **measures** this, so
you can see it works instead of taking it on trust.

## Results

The same measurement, two views — effective sample size (ESS) of a forked group, naive vs resealed:

![Grouped bars: independent rollouts per group size, naive vs reseal](results/ess_sweep.svg)

![Line: effective sample size vs group size](results/ess_line.svg)

| N  | naive ESS | reseal ESS | naive degenerate % | reseal degenerate % |
|----|-----------|------------|--------------------|---------------------|
| 2  | 1.00      | 1.96       | 100%               | 0%                  |
| 4  | 1.00      | 3.93       | 100%               | 0%                  |
| 8  | 1.00      | 7.73       | 100%               | 0%                  |
| 16 | 1.00      | 15.47      | 100%               | 0%                  |

- **Naive forks** collapse to **1 effective sample regardless of N** — and **100% of groups are
  degenerate** (zero reward variance → no gradient).
- **Resealed forks** recover **ESS ≈ N**, with **0% degenerate** — every fork is a usable signal.

Reproduce both charts + the CSV:

```bash
cargo run -p fission-study   # writes results/ess_sweep.csv, ess_sweep.svg, ess_line.svg
```

## How it works

- **Checkpoint** — a worker's PRNG state (here, deterministic from `(seed, warmup)`).
- **Naive fork** — restore that state into N children → identical streams.
- **Reseal** — on fork, reseed each child from fresh entropy → independent streams.
- **Measure** — mean pairwise Pearson correlation → `ESS = N / (1 + (N−1)ρ)`; a group is
  *degenerate* when its rewards have ~zero variance.

## Architecture

Small Rust crates, each with one responsibility:

| Crate | Responsibility |
|-------|----------------|
| `fission-common` | Shared id types + the workspace lifecycle state machine (New → Quarantined → Ready). |
| `fission-fork` | The core: `Worker`, `fork_naive`/`fork_reseed`, correlation → ESS, `grpo_advantages`, `ess_sweep`. |
| `fission-proc` | Real OS-process workers: `spawn_group` launches `fission-worker` processes that restore a checkpoint (+ optional reseal) and stream rollouts back. Hosts `fission-run` (the capstone). |
| `fission-trace` | Per-rollout trajectory records + JSONL + deterministic replay. |
| `fission-sched` | Control-plane scheduler: least-loaded placement across a runner pool + drain. |
| `fission-runner` | Host workload supervisor: launch within capacity, lifecycle, drain, heartbeat (Linux isolation backend). |
| `fission-guest` | In-sandbox exec agent over a Unix socket. |
| `fission-snapshot` | Content-addressed checkpoint store with sha256 sealing (tamper-detected). |
| `fission-secret-broker` | Host-side credential grants that never enter the workload; reseal rotates them. |
| `fission-egress-proxy` | Default-deny allowlist + host-side credential injection (real forward proxy). |
| `fission-api` | axum HTTP control plane: `/health`, `/metrics`, `/v1/schedule`, `/v1/bench`. |
| `fission-cli` | Unified `fission` CLI: `bench` / `replay` / `diff` / `export`. |
| `fission-study` | Runs the sweep; prints the table; writes the CSV + both SVG charts. |

## Quickstart

```bash
git clone https://github.com/ajinkyajawale14499/fission && cd fission
cargo test                    # full suite: unit + BDD + integration + E2E
cargo run -p fission-study    # regenerate the result (CSV + both charts)
cargo run --bin fission-run   # capstone: schedule → spawn → measure → trace
```

## CLI

```bash
cargo run -p fission-cli -- bench --trials 50 --k 256   # ESS / degeneracy sweep
cargo run -p fission-cli -- replay results/trace.jsonl 3 # replay one fork's rollout
cargo run -p fission-cli -- diff   results/trace.jsonl   # reward divergence across a group
cargo run -p fission-cli -- export results/trace.jsonl   # pretty-print a trace
```

## Testing

Unit tests (fork-core math), **BDD** scenarios via cucumber
(`crates/fission-fork/tests/features/fork.feature`), **integration** tests over real spawned
worker processes, and **end-to-end** tests that run the shipped binaries and validate their
artifacts — all green in CI (`fmt` + `clippy -D warnings` + `test`).

## Isolation backend (Linux)

`fission-runner` ships a real Linux isolation backend:

- **Namespaces** — `run_isolated` launches a workload in fresh UTS + PID + mount namespaces (the
  child is PID 1 with a private `/proc`). Verified on real Linux (`isolated_process_is_pid_1_in_new_namespace`).
- **CRIU** — `criu_checkpoint`/`criu_restore` are real `criu` shell-outs, gated by `criu_available()`
  (which runs `criu check`). Full dump/restore needs a CRIU-capable kernel.

Off Linux these report `Unsupported`; the portable substrates (deterministic checkpoint via
`fission-snapshot`, process workers, Unix-socket guest agent) run on any host, macOS included.

## Project layout

```
crates/
  fission-common  fission-fork   fission-proc    fission-trace   fission-sched
  fission-runner  fission-guest  fission-snapshot
  fission-secret-broker  fission-egress-proxy  fission-api  fission-cli  fission-study
results/          # generated: ess_sweep.csv, ess_sweep.svg, ess_line.svg, trace.jsonl
.github/workflows/ci.yml
```

## Status

Built from scratch and fully tested (unit + behaviour + integration + end-to-end), CI green. Early,
but working. Next: wire the namespace launch into the runner's hot path; validate CRIU
dump/restore on a CRIU-capable host.

## References

Agentic-sandbox systems (E2B, Modal, Daytona) and the RL post-training frameworks that sit above
this layer (verl, OpenRLHF, TRL). `fission` is an independent, from-scratch implementation centred
on the branch-safe-fork correctness guarantee and its measurement.

## License

MIT — see [`LICENSE`](LICENSE).
