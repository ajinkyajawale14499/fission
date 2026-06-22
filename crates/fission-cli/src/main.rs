//! `fission` — unified CLI over the sandbox crates.

use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Parser, Subcommand};
use fission_cli::{bench_report, diff_report, export_report, parse_trace, replay_report};

#[derive(Parser)]
#[command(name = "fission", about = "Branch-safe RL rollout sandbox")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Run the ESS / GRPO-degeneracy benchmark sweep.
    Bench {
        #[arg(long, default_value_t = 50)]
        trials: usize,
        #[arg(long, default_value_t = 256)]
        k: usize,
    },
    /// Replay one fork's rollout from a trace file.
    Replay { file: PathBuf, fork_id: usize },
    /// Summarize reward divergence across a trace's forks.
    Diff { file: PathBuf },
    /// Pretty-print a trace file.
    Export { file: PathBuf },
}

fn load(file: &PathBuf) -> Result<fission_trace::GroupTrace, String> {
    let text =
        std::fs::read_to_string(file).map_err(|e| format!("read {}: {e}", file.display()))?;
    parse_trace(&text).ok_or_else(|| "could not parse trace file".to_string())
}

fn main() -> ExitCode {
    let result = match Cli::parse().cmd {
        Cmd::Bench { trials, k } => Ok(bench_report(trials, k)),
        Cmd::Replay { file, fork_id } => load(&file)
            .and_then(|t| replay_report(&t, fork_id).ok_or_else(|| format!("no fork {fork_id}"))),
        Cmd::Diff { file } => load(&file).map(|t| diff_report(&t)),
        Cmd::Export { file } => load(&file).map(|t| export_report(&t)),
    };
    match result {
        Ok(out) => {
            println!("{out}");
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}
