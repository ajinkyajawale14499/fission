//! Runs the branch-safe-fork ESS sweep and emits the headline result:
//! effective sample size under naive vs resealed forking, across group sizes.

use std::fs;
use std::io::Write;

use fission_fork::{ess_sweep, SweepRow};

mod chart;

const TRIALS: usize = 50;
const ROLLOUT_LEN: usize = 256;
const BASE_SEED: u64 = 1234;

fn bar(value: f64, scale: f64) -> String {
    "█".repeat((value * scale).round() as usize)
}

fn main() -> std::io::Result<()> {
    let group_sizes = [2usize, 4, 8, 16];
    let rows: Vec<SweepRow> = ess_sweep(&group_sizes, TRIALS, ROLLOUT_LEN, BASE_SEED);

    println!(
        "\nBranch-safe fork — effective sample size  ({TRIALS} trials, rollout len {ROLLOUT_LEN})\n"
    );
    println!(
        "{:>4}  {:>10}  {:>11}  {:>12}  {:>13}",
        "N", "naive ESS", "reseal ESS", "naive degen%", "reseal degen%"
    );
    println!("{}", "-".repeat(62));
    for r in &rows {
        println!(
            "{:>4}  {:>10.3}  {:>11.3}  {:>11.0}%  {:>12.0}%",
            r.n,
            r.naive_ess,
            r.reseed_ess,
            r.naive_degenerate_frac * 100.0,
            r.reseed_degenerate_frac * 100.0
        );
    }
    println!(
        "\nGRPO advantage: naive groups are degenerate (zero reward variance \u{2192} no gradient);\nresealing makes every group a usable, independent training signal."
    );

    println!("\nbar ~ effective independent rollouts:");
    for r in &rows {
        println!(
            "  N={:>2}  naive [{:<32}] {:.2}",
            r.n,
            bar(r.naive_ess, 2.0),
            r.naive_ess
        );
        println!(
            "        resl [{:<32}] {:.2}",
            bar(r.reseed_ess, 2.0),
            r.reseed_ess
        );
    }

    fs::create_dir_all("results")?;
    let mut csv = fs::File::create("results/ess_sweep.csv")?;
    writeln!(
        csv,
        "n,naive_ess,reseal_ess,naive_degenerate_frac,reseal_degenerate_frac"
    )?;
    for r in &rows {
        writeln!(
            csv,
            "{},{:.6},{:.6},{:.6},{:.6}",
            r.n, r.naive_ess, r.reseed_ess, r.naive_degenerate_frac, r.reseed_degenerate_frac
        )?;
    }
    println!("\nwrote results/ess_sweep.csv");

    fs::write("results/ess_sweep.svg", chart::ess_svg(&rows))?;
    fs::write("results/ess_line.svg", chart::ess_line_svg(&rows))?;
    println!("wrote results/ess_sweep.svg + results/ess_line.svg");
    Ok(())
}
