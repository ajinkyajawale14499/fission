//! End-to-end: run the shipped `fission-study` binary and assert on its real
//! stdout + the artifacts it writes (CSV + SVG). Exercises the full pipeline.

use std::path::Path;
use std::process::Command;

fn parse_csv(path: &Path) -> Vec<(usize, f64, f64, f64, f64)> {
    let text = std::fs::read_to_string(path).expect("results/ess_sweep.csv should exist");
    text.lines()
        .skip(1) // header
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            let f: Vec<&str> = l.split(',').collect();
            assert_eq!(f.len(), 5, "expected 5 CSV columns, got {l:?}");
            (
                f[0].parse().unwrap(),
                f[1].parse().unwrap(),
                f[2].parse().unwrap(),
                f[3].parse().unwrap(),
                f[4].parse().unwrap(),
            )
        })
        .collect()
}

#[test]
fn study_binary_produces_headline_artifacts() {
    let tmp = env!("CARGO_TARGET_TMPDIR"); // per-test scratch dir, cleaned by cargo
    let bin = env!("CARGO_BIN_EXE_fission-study");

    let out = Command::new(bin)
        .current_dir(tmp)
        .output()
        .expect("should run fission-study");
    assert!(
        out.status.success(),
        "study exited with {}: {}",
        out.status,
        String::from_utf8_lossy(&out.stderr)
    );

    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout.contains("effective sample size"),
        "missing table header"
    );
    assert!(stdout.contains("GRPO advantage"), "missing GRPO headline");

    // CSV artifact + numeric guarantees
    let rows = parse_csv(&Path::new(tmp).join("results/ess_sweep.csv"));
    assert!(!rows.is_empty(), "CSV had no data rows");
    for (n, naive_ess, reseal_ess, naive_degen, reseal_degen) in rows {
        assert!(
            (naive_ess - 1.0).abs() < 1e-6,
            "N={n}: naive ESS should be 1, got {naive_ess}"
        );
        assert!(
            reseal_ess > n as f64 * 0.7,
            "N={n}: reseal ESS should approach N, got {reseal_ess}"
        );
        assert!(
            (naive_degen - 1.0).abs() < 1e-9,
            "N={n}: naive groups should be 100% degenerate"
        );
        assert!(
            reseal_degen < 1e-9,
            "N={n}: reseal groups should be 0% degenerate"
        );
    }

    // SVG artifact is well-formed
    let svg = std::fs::read_to_string(Path::new(tmp).join("results/ess_sweep.svg"))
        .expect("results/ess_sweep.svg should exist");
    assert!(svg.starts_with("<svg"), "SVG should start with <svg");
    assert!(svg.trim_end().ends_with("</svg>"), "SVG should be closed");
}
