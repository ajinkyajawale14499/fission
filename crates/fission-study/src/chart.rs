//! Minimal, dependency-free grouped-bar SVG for the ESS sweep.
//!
//! For each group size N, two bars: naive (sits at ~1) vs reseal (rises to ~N). The contrast is
//! the whole point — a naive group of N is worth one rollout; reseal recovers all N.

use fission_fork::SweepRow;
use std::fmt::Write as _;

/// Render the naive-vs-reseal result as a labelled grouped bar chart (SVG string).
pub fn ess_svg(rows: &[SweepRow]) -> String {
    let (w, h) = (760.0_f64, 480.0_f64);
    let (ml, mr, mt, mb) = (70.0_f64, 170.0_f64, 78.0_f64, 56.0_f64);
    let pw = w - ml - mr;
    let ph = h - mt - mb;
    let ymax = rows.iter().map(|r| r.n).max().unwrap_or(16) as f64;
    let base_y = mt + ph;
    let y_of = |v: f64| mt + ph - (v / ymax) * ph;

    // Colours kept in variables so no literal `#` ever appears inside a raw string.
    let naive = "#d1495b";
    let reseal = "#2e75b6";
    let grid = "#ececec";
    let axis = "#333333";
    let muted = "#666666";
    let sub = "#555555";
    let ylab = "#444444";

    let mut s = String::new();
    let _ = write!(
        s,
        r#"<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" font-family="sans-serif">"#
    );
    let _ = write!(s, r#"<rect width="{w}" height="{h}" fill="white"/>"#);
    let _ = write!(
        s,
        r#"<text x="{ml}" y="32" font-size="19" font-weight="bold">How many forks in a group of N are actually independent?</text>"#
    );
    let _ = write!(
        s,
        r#"<text x="{ml}" y="54" font-size="13" fill="{sub}">naive forking collapses the group to 1 — reseal recovers the full N</text>"#
    );

    // y gridlines + labels
    for k in 0..=4 {
        let t = ymax * k as f64 / 4.0;
        let y = y_of(t);
        let _ = write!(
            s,
            r#"<line x1="{ml}" y1="{y:.1}" x2="{:.1}" y2="{y:.1}" stroke="{grid}"/>"#,
            ml + pw
        );
        let _ = write!(
            s,
            r#"<text x="{:.1}" y="{:.1}" font-size="11" fill="{muted}" text-anchor="end">{t:.0}</text>"#,
            ml - 8.0,
            y + 4.0
        );
    }
    let _ = write!(
        s,
        r#"<line x1="{ml}" y1="{base_y:.1}" x2="{:.1}" y2="{base_y:.1}" stroke="{axis}"/>"#,
        ml + pw
    );
    let cy = mt + ph / 2.0;
    let _ = write!(
        s,
        r#"<text x="18" y="{cy:.1}" font-size="12" fill="{ylab}" text-anchor="middle" transform="rotate(-90 18 {cy:.1})">independent rollouts</text>"#
    );

    // grouped bars
    let n_groups = rows.len().max(1) as f64;
    let gw = pw / n_groups;
    let bw = gw * 0.30;
    for (i, r) in rows.iter().enumerate() {
        let center = ml + (i as f64 + 0.5) * gw;

        let nx = center - bw - 3.0;
        let ny = y_of(r.naive_ess);
        let _ = write!(
            s,
            r#"<rect x="{nx:.1}" y="{ny:.1}" width="{bw:.1}" height="{:.1}" fill="{naive}"/>"#,
            base_y - ny
        );
        let _ = write!(
            s,
            r#"<text x="{:.1}" y="{:.1}" font-size="11" fill="{naive}" text-anchor="middle">{:.0}</text>"#,
            nx + bw / 2.0,
            ny - 6.0,
            r.naive_ess
        );

        let rx = center + 3.0;
        let ry = y_of(r.reseed_ess);
        let _ = write!(
            s,
            r#"<rect x="{rx:.1}" y="{ry:.1}" width="{bw:.1}" height="{:.1}" fill="{reseal}"/>"#,
            base_y - ry
        );
        let _ = write!(
            s,
            r#"<text x="{:.1}" y="{:.1}" font-size="11" fill="{reseal}" text-anchor="middle">{:.0}</text>"#,
            rx + bw / 2.0,
            ry - 6.0,
            r.reseed_ess
        );

        let _ = write!(
            s,
            r#"<text x="{center:.1}" y="{:.1}" font-size="12" fill="{axis}" text-anchor="middle">N = {}</text>"#,
            base_y + 18.0,
            r.n
        );
    }

    // legend
    let lx = ml + pw + 22.0;
    let mut ly = mt + 4.0;
    for (color, label) in [(reseal, "reseal (ours)"), (naive, "naive")] {
        let _ = write!(
            s,
            r#"<rect x="{lx:.1}" y="{ly:.1}" width="14" height="14" fill="{color}"/>"#
        );
        let _ = write!(
            s,
            r#"<text x="{:.1}" y="{:.1}" font-size="12" fill="{axis}">{label}</text>"#,
            lx + 20.0,
            ly + 12.0
        );
        ly += 24.0;
    }

    s.push_str("</svg>");
    s
}
