//! Static SVG. Only validated names and held-out aggregates reach the chart.
use super::Archive;
use std::io::{Result, Write};

const COLORS: [&str; 3] = ["#ffbf69", "#9baac9", "#48dbbd"];

fn point(axis: usize, count: usize, radius: f64) -> (f64, f64) {
    let angle = std::f64::consts::TAU * axis as f64 / count as f64;
    (232.0 + radius * angle.sin(), 270.0 - radius * angle.cos())
}

fn polygon(values: &[f64]) -> String {
    values
        .iter()
        .enumerate()
        .map(|(i, v)| {
            let (x, y) = point(i, values.len(), 1.64 * v);
            format!("{x:.1},{y:.1} ")
        })
        .collect()
}

pub(super) fn write(archive: &Archive, out: &mut impl Write) -> Result<()> {
    let pages = archive
        .candidates
        .iter()
        .map(|c| c.held_out.len().div_ceil(8))
        .sum::<usize>();
    writeln!(
        out,
        r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1100 {}" font-family="system-ui,sans-serif" font-size="15" fill="#e7edf8"><title>Exploratory held-out results</title><rect width="100%" height="100%" fill="#0e1420"/>"##,
        pages * 500
    )?;
    let mut page = 0;
    for candidate in &archive.candidates {
        let axes: Vec<_> = candidate.held_out.iter().collect();
        let size = axes.len().div_ceil(axes.len().div_ceil(8));
        for chunk in axes.chunks(size) {
            let n = chunk.len();
            writeln!(
                out,
                r##"<g transform="translate(0 {})"><path d="M32 0H1068" stroke="#35405b"/><text x="32" y="30" fill="#99aaca" font-size="13">EXPLORATORY · HELD OUT · PAGE {} / {pages}</text><text x="32" y="63" font-size="21" font-weight="600">{}</text>"##,
                page * 500,
                page + 1,
                candidate.name
            )?;
            page += 1;
            for (x, label, color) in [
                (478, "Dimension", "#c1cce0"),
                (828, "Pairs", "#c1cce0"),
                (894, "Base", COLORS[1]),
                (973, "Current", COLORS[2]),
                (1054, "Goal", COLORS[0]),
            ] {
                let anchor = if x == 478 { "start" } else { "end" };
                writeln!(
                    out,
                    r#"<text x="{x}" y="107" text-anchor="{anchor}" fill="{color}">{label}</text>"#
                )?;
            }
            let data: Vec<_> = chunk
                .iter()
                .map(|(_, m)| {
                    [
                        m.target_pct,
                        100.0 * m.baseline.rate,
                        100.0 * m.candidate.rate,
                    ]
                })
                .collect();
            if n >= 3 {
                for ring in 1..=5 {
                    let points = polygon(&vec![20. * ring as f64; n]);
                    writeln!(
                        out,
                        r##"<polygon points="{points}" fill="none" stroke="#344159"/>"##
                    )?;
                }
                for i in 0..n {
                    let (x, y) = point(i, n, 164.);
                    let (a, b) = point(i, n, 186.);
                    writeln!(
                        out,
                        r##"<path d="M232 270L{x:.1} {y:.1}" stroke="#344159"/><text x="{a:.1}" y="{b:.1}" dy="5" text-anchor="middle">{}</text>"##,
                        i + 1
                    )?;
                }
                for (s, color) in COLORS.iter().enumerate() {
                    let points = polygon(&data.iter().map(|v| v[s]).collect::<Vec<_>>());
                    let dash = if s == 0 { "6 4" } else { "none" };
                    writeln!(
                        out,
                        r#"<polygon points="{points}" stroke="{color}" stroke-dasharray="{dash}" stroke-width="2.5" fill="{color}" fill-opacity="0.09"/>"#
                    )?;
                }
            }
            for (i, (name, m)) in chunk.iter().enumerate() {
                let y = 146 + i * 39;
                let [goal, base, current] = data[i];
                let length = if name.len() > 30 {
                    r#" textLength="275" lengthAdjust="spacingAndGlyphs""#
                } else {
                    ""
                };
                writeln!(
                    out,
                    r##"<text x="478" y="{y}"{length}>{}. {name}</text><g text-anchor="end"><text x="828" y="{y}">{}</text><text x="894" y="{y}" fill="{}">{base:.1}</text><text x="973" y="{y}" fill="{}">{current:.1}</text><text x="1054" y="{y}" fill="{}">{goal:.1}</text></g>"##,
                    i + 1,
                    m.candidate.total,
                    COLORS[1],
                    COLORS[2],
                    COLORS[0]
                )?;
                if n < 3 {
                    for (j, color) in COLORS.iter().enumerate() {
                        writeln!(
                            out,
                            r#"<rect x="50" y="{}" width="{:.1}" height="12" fill="{color}"/>"#,
                            125 + i * 110 + j * 20,
                            data[i][j] * 3.6
                        )?;
                    }
                    writeln!(
                        out,
                        r#"<text x="28" y="{}">{}</text>"#,
                        158 + i * 110,
                        i + 1
                    )?;
                }
            }
            writeln!(
                out,
                r##"<text x="478" y="463" fill="#aabbd2">Percent correct · 0–100% · Paired items only</text></g>"##
            )?;
        }
    }
    writeln!(out, "</svg>")
}
