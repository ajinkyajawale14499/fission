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

## Architecture

**What this is:** the execution substrate that sits *underneath* an RL post-training loop. The
trainer owns the policy and the gradient; `fission` owns *where and how the rollout environments
run* — it turns "run N rollouts of this agent from one checkpoint" into N **isolated,
statistically-independent, traced** rollouts and hands them back as an unbiased GRPO/PPO group.

```mermaid
flowchart TB
    Trainer["RL trainer (GRPO / PPO)"]

    subgraph CP["control plane"]
        API["fission-api — REST: /schedule /bench /metrics"]
        Sched["fission-sched — least-loaded placement + drain"]
        Common["fission-common — workspace state machine<br/>New → Quarantined → Ready"]
        API --> Sched
        Sched -.->|uses| Common
    end

    subgraph HostPool["runner pool (per host)"]
        Runner["fission-runner — supervise · capacity · drain · heartbeat<br/>Linux isolation: namespaces + CRIU"]
        subgraph WL["each forked workload (isolated)"]
            Fork["fission-fork — branch-safe fork + RESEAL<br/>(fresh entropy per fork)"]
            Guest["fission-guest — exec agent (uds / vsock)"]
            Snap["fission-snapshot — checkpoint restore (sha256-sealed)"]
        end
        Runner --> WL
    end

    subgraph HC["host-mediated controls"]
        Broker["fission-secret-broker — grants<br/>(credential never enters the workload)"]
        Egress["fission-egress-proxy — default-deny allowlist + inject"]
    end

    Trace["fission-trace — per-step trajectory + replay (JSONL)"]
    Upstream["upstream APIs"]

    Trainer -->|fork N rollouts from one checkpoint| API
    Sched -->|place forks| Runner
    Guest -->|outbound call| Egress
    Egress --> Broker
    Egress -->|allowlisted host| Upstream
    WL -->|per-step trace| Trace
    Trace -->|N independent rollouts = unbiased advantages| Trainer
```

**Request flow:** the trainer asks the **API** to fork *N* rollouts from a checkpoint → the
**scheduler** places them across the **runner pool** → each **runner** restores the checkpoint
(**snapshot**) into a workload and **reseals** it (`fission-fork` injects fresh entropy, so the fork
is now statistically independent) → the **guest agent** runs the rollout, and any outbound call
passes through the **egress proxy** (default-deny), which injects a brokered credential the workload
never sees → every step is **traced** → the *N independent* trajectories return to the trainer as an
**unbiased** GRPO/PPO group. `fission-cli` and `fission-study` sit on top for measurement and trace
inspection; `fission-run` drives this whole flow end-to-end on one host.

## Crates
| Crate | Role |
|-------|------|
| `fission-common` | Shared ids + the workspace lifecycle state machine (New→Quarantined→Ready). |
| `fission-fork` | The core: `Worker`, `fork_naive`/`fork_reseed`, correlation → ESS, `grpo_advantages`, `ess_sweep`. |
| `fission-proc` | Real OS-process workers: `spawn_group` launches N `fission-worker` processes that restore a checkpoint (+ optional reseal) and stream their rollout back. Hosts `fission-run` (the capstone). |
| `fission-trace` | Per-rollout trajectory records + JSONL + deterministic replay. |
| `fission-sched` | Control-plane scheduler: least-loaded placement across a runner pool + drain. |
| `fission-runner` | Host workload supervisor: launch within capacity, lifecycle, drain, heartbeat (namespaces/cgroups = `cfg(linux)` hook). |
| `fission-guest` | In-sandbox exec agent over a Unix socket (portable analogue of vsock). |
| `fission-snapshot` | Content-addressed checkpoint store with sha256 sealing (tamper-detected). |
| `fission-secret-broker` | Host-side credential grants that never enter the workload; reseal rotates them. |
| `fission-egress-proxy` | Default-deny allowlist + host-side credential injection (real forward proxy). |
| `fission-api` | axum HTTP control plane: `/health`, `/metrics`, `/v1/schedule`, `/v1/bench`. |
| `fission-cli` | Unified `fission` CLI: `bench` / `replay` / `diff` / `export`. |
| `fission-study` | Runs the sweep; prints the table + ASCII bars; writes the CSV + SVG chart. |

## Build & test
```bash
cargo test                 # unit + BDD (Gherkin) + integration + E2E
cargo run -p fission-study # regenerate the headline result + chart
```

**Coverage:** unit tests (fork-core math), **BDD** scenarios via cucumber
(`crates/fission-fork/tests/features/fork.feature`), **integration** tests over real spawned
worker processes, and an **E2E** test that runs the shipped binary and validates its artifacts.

## Isolation backend (Linux)
`fission-runner` ships a real Linux isolation backend:
- **Namespaces** — `run_isolated` launches a workload in fresh UTS+PID+mount namespaces (child is
  PID 1 with a private `/proc`). Verified on real Linux (`isolated_process_is_pid_1_in_new_namespace`).
- **CRIU** — `criu_checkpoint`/`criu_restore` are real `criu` shell-outs, gated by `criu_available()`
  (runs `criu check`). Never faked: callers gate on the probe. Full dump/restore needs a
  CRIU-capable kernel (a real Linux host/VM — not Docker Desktop's LinuxKit).

Off Linux these report `Unsupported`; the portable substrates (deterministic checkpoint via
`fission-snapshot`, process workers, UDS guest agent) run on any host.

## Prior art
Agentic-sandbox systems (E2B, Modal, Daytona) and the RL post-training frameworks that sit above
this layer (verl, OpenRLHF, TRL). `fission` is an independent, from-scratch implementation centered
on the branch-safe-fork correctness guarantee and its measurement.
