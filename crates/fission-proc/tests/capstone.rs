//! E2E: run the capstone `fission-run` orchestrator and assert it composes the
//! whole stack — scheduling, real processes, measurement, and the trace artifact.

use std::path::Path;
use std::process::Command;

#[test]
fn capstone_runs_end_to_end() {
    let tmp = env!("CARGO_TARGET_TMPDIR");
    let bin = env!("CARGO_BIN_EXE_fission-run");

    let out = Command::new(bin)
        .current_dir(tmp)
        .output()
        .expect("should run fission-run");
    assert!(
        out.status.success(),
        "fission-run failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );

    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout.contains("placed 8/8"),
        "scheduler should place all 8:\n{stdout}"
    );
    assert!(
        stdout.contains("naive : ESS=1.00"),
        "naive ESS should be 1:\n{stdout}"
    );
    assert!(
        stdout.contains("degenerate=true"),
        "naive group should be degenerate:\n{stdout}"
    );
    assert!(
        stdout.contains("reseal: ESS="),
        "missing reseal line:\n{stdout}"
    );

    let jsonl = std::fs::read_to_string(Path::new(tmp).join("results/trace.jsonl"))
        .expect("results/trace.jsonl should exist");
    assert_eq!(jsonl.lines().count(), 8, "one trace record per fork");
}
