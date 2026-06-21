//! Minimal, dependency-free SVG chart for the ESS sweep.

use fission_fork::SweepRow;
use std::fmt::Write as _;

struct Layout {
    ml: f64,
    mt: f64,
    pw: f64,
    ph: f64,
    xmax: f64,
    ymax: f64,
}

impl Layout {
    /// Map data coordinates to pixel coordinates (y inverted).
    fn at(&self, x: f64, y: f64) -> (f64, f64) {
        (
            self.ml + x / self.xmax * self.pw,
            self.mt + self.ph - y / self.ymax * self.ph,
        )
    }
}

/// Render the naive-vs-reseal ESS sweep as a standalone SVG string.
pub fn ess_svg(rows: &[SweepRow]) -> String {
    let (w, h) = (720.0_f64, 460.0_f64);
    let (ml, mr, mt, mb) = (70.0_f64, 170.0_f64, 50.0_f64, 50.0_f64);
    let xmax = rows.iter().map(|r| r.n).max().unwrap_or(16) as f64;
    let lay = Layout {
        ml,
        mt,
        pw: w - ml - mr,
        ph: h - mt - mb,
        xmax,
        ymax: xmax,
    };

    let mut s = String::new();
    let _ = write!(
        s,
        r#"<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" font-family="sans-serif">"#
    );
    let _ = write!(s, r#"<rect width="{w}" height="{h}" fill="white"/>"#);
    let _ = write!(
        s,
        r#"<text x="{ml}" y="28" font-size="17" font-weight="bold">Branch-safe fork: effective sample size vs group size</text>"#
    );

    // axes
    let (ox, oy) = lay.at(0.0, 0.0);
    let (xx, _) = lay.at(xmax, 0.0);
    let (_, yy) = lay.at(0.0, lay.ymax);
    let _ = write!(
        s,
        r#"<line x1="{ox}" y1="{oy}" x2="{xx}" y2="{oy}" stroke="black"/>"#
    );
    let _ = write!(
        s,
        r#"<line x1="{ox}" y1="{oy}" x2="{ox}" y2="{yy}" stroke="black"/>"#
    );

    // ticks + labels at each N
    for r in rows {
        let (tx, _) = lay.at(r.n as f64, 0.0);
        let _ = write!(
            s,
            r#"<text x="{tx}" y="{}" font-size="11" text-anchor="middle">{}</text>"#,
            oy + 16.0,
            r.n
        );
        let (_, ty) = lay.at(0.0, r.n as f64);
        let _ = write!(
            s,
            r#"<text x="{}" y="{}" font-size="11" text-anchor="end">{}</text>"#,
            ox - 6.0,
            ty + 4.0,
            r.n
        );
    }

    // axis titles
    let _ = write!(
        s,
        r#"<text x="{}" y="{}" font-size="13" text-anchor="middle">group size N</text>"#,
        ox + lay.pw / 2.0,
        h - 12.0
    );
    let cy = mt + lay.ph / 2.0;
    let _ = write!(
        s,
        r#"<text x="18" y="{cy}" font-size="13" text-anchor="middle" transform="rotate(-90 18 {cy})">effective sample size</text>"#
    );

    // ideal y = x
    let (ix0, iy0) = lay.at(0.0, 0.0);
    let (ix1, iy1) = lay.at(xmax, lay.ymax);
    let _ = write!(
        s,
        r#"<line x1="{ix0}" y1="{iy0}" x2="{ix1}" y2="{iy1}" stroke="gray" stroke-dasharray="5 4"/>"#
    );

    // data series: reseal (blue), naive (red)
    for (color, reseal) in [("steelblue", true), ("crimson", false)] {
        let mut pts = String::new();
        for r in rows {
            let v = if reseal { r.reseed_ess } else { r.naive_ess };
            let (x, y) = lay.at(r.n as f64, v);
            let _ = write!(pts, "{x:.1},{y:.1} ");
        }
        let _ = write!(
            s,
            r#"<polyline fill="none" stroke="{color}" stroke-width="2" points="{pts}"/>"#
        );
        for r in rows {
            let v = if reseal { r.reseed_ess } else { r.naive_ess };
            let (x, y) = lay.at(r.n as f64, v);
            let _ = write!(
                s,
                r#"<circle cx="{x:.1}" cy="{y:.1}" r="3.5" fill="{color}"/>"#
            );
        }
    }

    // legend
    let lx = ml + lay.pw + 24.0;
    let mut ly = mt + 8.0;
    for (color, dash, label) in [
        ("steelblue", "", "reseal (ours) \u{2248} N"),
        ("crimson", "", "naive \u{2248} 1"),
        ("gray", r#" stroke-dasharray="5 4""#, "ideal  y = x"),
    ] {
        let _ = write!(
            s,
            r#"<line x1="{lx}" y1="{ly}" x2="{}" y2="{ly}" stroke="{color}" stroke-width="2"{dash}/>"#,
            lx + 26.0
        );
        let _ = write!(
            s,
            r#"<text x="{}" y="{}" font-size="12">{label}</text>"#,
            lx + 34.0,
            ly + 4.0
        );
        ly += 22.0;
    }

    s.push_str("</svg>");
    s
}
