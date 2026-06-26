# fission

**A sandbox for agentic RL rollouts that keeps forked rollouts independent — and proves it.**

## The problem

To train an agent with GRPO/PPO you take one checkpoint, run a **group of N rollouts** from it, and
compare them to decide which behaviour was better.

If you create those N rollouts by cloning a running process, every copy inherits the **same
random-number state**. So all N make the **same random choices**, get the **same reward**, and your
"group of N" is really worth **one** sample. With no spread in the rewards there's nothing to
compare — the training signal for that group is zero.

## What fission does

When it forks a rollout, it **reseals** the copy first — it injects fresh randomness so each fork is
genuinely independent. N forks become a real group of N again. And `fission` **measures** this, so
you can see it works instead of taking it on trust.

## The result

![naive vs resealed forking](results/ess_sweep.svg)

| group size N | naive forks | resealed forks |
|--------------|-------------|----------------|
| 8            | act like **1** rollout | act like **~8** rollouts |
| 16           | act like **1** rollout | act like **~16** rollouts |

Naive forks always collapse to a single effective sample (no signal); resealed forks give back the
full group. Reproduce it yourself:

```bash
cargo run -p fission-study   # prints the table and writes the chart
cargo test                   # full test suite (unit + behaviour + end-to-end)
```

## How it's built

Small Rust crates, each with one job:

- **Core** — `fission-fork` (fork + reseal + the measurement) and `fission-common` (shared types and
  the workspace state machine).
- **Running rollouts** — `fission-proc` (real worker processes), `fission-guest` (run a command
  inside a sandbox), `fission-snapshot` (save/restore a checkpoint).
- **Control plane** — `fission-sched` (place work across hosts), `fission-runner` (supervise one
  host's workloads), `fission-api` (HTTP API).
- **Safety** — `fission-secret-broker` and `fission-egress-proxy`: credentials stay on the host and
  never enter the workload, and outbound traffic is allow-listed.
- **Tooling** — `fission-trace` (record & replay every rollout), `fission-cli`, `fission-study`.

On Linux, `fission-runner` isolates each workload with real namespaces (verified in tests) and can
checkpoint/restore it with CRIU. Everything else runs on any machine, macOS included.

## Status

Built from scratch and fully tested (unit + behaviour + end-to-end), with CI green. Early, but
working.
