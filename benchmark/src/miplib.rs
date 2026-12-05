use std::collections::{BTreeSet, HashMap};
use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::process::Command;

use anyhow::{Context, Result, bail};
use flate2::read::MultiGzDecoder;

use crate::fetch;

pub fn fetch(problem: Option<&str>) -> Result<()> {
    fetch::write_collection(
        "miplib",
        problem,
        include_str!("../miplib.sha256"),
        |source, work, out| {
            let member = format!("{source}.gz");
            let compressed = if problem.is_some() {
                fetch::download(&format!("https://miplib.zib.de/WebData/instances/{member}"))?
            } else {
                let archive = work.join("benchmark.zip");
                if !archive.exists() {
                    fs::write(
                        &archive,
                        fetch::download("https://miplib.zib.de/downloads/benchmark.zip")?,
                    )?;
                }
                fetch::run(Command::new("unzip").arg("-p").arg(archive).arg(member))?
            };
            relax(BufReader::new(MultiGzDecoder::new(&compressed[..])), out)
        },
    )
}

fn relax(mut input: impl BufRead, out: &mut dyn Write) -> Result<()> {
    let mut rows = HashMap::new();
    let mut columns = HashMap::new();
    let mut implicit_binary = BTreeSet::<String>::new();
    let mut integer = false;
    let mut section = String::new();
    let mut line = Vec::new();

    loop {
        line.clear();
        if input.read_until(b'\n', &mut line)? == 0 {
            bail!("missing MPS ENDATA");
        }
        if line.starts_with(b"*") {
            continue;
        }
        let line = std::str::from_utf8(&line)?.trim_end_matches(['\r', '\n']);
        let mut fields = line.split_ascii_whitespace();
        let Some(first) = fields.next() else { continue };
        if !line.starts_with(char::is_whitespace) {
            if first == "ENDATA" {
                if !implicit_binary.is_empty() && section != "BOUNDS" {
                    writeln!(out, "BOUNDS")?;
                }
                // Marker-only integer columns default to [0, 1]. MPS continuous columns default to [0, +∞).
                for column in implicit_binary {
                    bound(out, "UP", &column, "1")?;
                }
                writeln!(out, "ENDATA")?;
                return Ok(());
            }
            section.clear();
            section.push_str(first);
            writeln!(out, "{line}")?;
            continue;
        }
        let second = fields.next().context("missing MPS field")?;
        match section.as_str() {
            "ROWS" => {
                let row = format!("R{}", rows.len());
                writeln!(out, " {first} {row}")?;
                rows.insert(second.to_owned(), row);
            }
            "COLUMNS" if second == "'MARKER'" => {
                integer = match fields.next() {
                    Some("'INTORG'") => true,
                    Some("'INTEND'") => false,
                    marker => bail!("unexpected MPS integer marker {marker:?}"),
                };
            }
            "COLUMNS" | "RHS" | "RANGES" => {
                let column = if section == "COLUMNS" {
                    if !columns.contains_key(first) {
                        let column = format!("X{}", columns.len());
                        if integer {
                            implicit_binary.insert(column.clone());
                        }
                        columns.insert(first.to_owned(), column);
                    }
                    &columns[first]
                } else {
                    &section
                };
                let mut pairs = std::iter::once(second).chain(fields);
                while let Some(row) = pairs.next() {
                    let row = rows
                        .get(row)
                        .with_context(|| format!("unknown MPS row {row}"))?;
                    let value = pairs.next().context("missing MPS coefficient")?;
                    writeln!(out, "    {column:<10}{row:<30}{value}")?;
                }
            }
            "BOUNDS" => {
                let name = fields.next().context("missing bound column")?;
                let column = columns
                    .get(name)
                    .with_context(|| format!("unknown MPS column {name}"))?;
                implicit_binary.remove(column);
                let value = fields.next().unwrap_or("");
                match first {
                    "BV" => {
                        bound(out, "LO", column, "0")?;
                        bound(out, "UP", column, "1")?;
                    }
                    "LI" => bound(out, "LO", column, value)?,
                    "UI" => bound(out, "UP", column, value)?,
                    "LO" | "UP" | "FX" | "FR" | "MI" | "PL" => bound(out, first, column, value)?,
                    _ => bail!("unsupported MPS bound {first}"),
                }
            }
            _ => bail!("unexpected data in MPS section {section}"),
        }
    }
}

fn bound(out: &mut dyn Write, kind: &str, column: &str, value: &str) -> std::io::Result<()> {
    writeln!(out, " {kind} BND       {column:<30}{value}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keeps_explicit_bounds_and_materializes_implicit_binary_bounds() -> Result<()> {
        let columns = "NAME example
ROWS
 N obj
COLUMNS
    m1 'MARKER' 'INTORG'
    x obj 1
    y obj 2
    m2 'MARKER' 'INTEND'
    z obj 3
";
        for (bounds, expected) in [
            ("", "UP BND X0 1 UP BND X1 1"),
            (
                "BOUNDS\n LI b y 2\n BV b z\n",
                "LO BND X1 2 LO BND X2 0 UP BND X2 1 UP BND X0 1",
            ),
        ] {
            let source = format!("{columns}{bounds}ENDATA\n");
            let mut out = Vec::new();
            relax(source.as_bytes(), &mut out)?;
            let mps = std::str::from_utf8(&out)?;
            assert!(!mps.contains("MARKER"));
            let (_, tail) = mps.split_once("BOUNDS\n").unwrap();
            let bounds = tail.strip_suffix("ENDATA\n").unwrap();
            assert!(
                bounds
                    .split_ascii_whitespace()
                    .eq(expected.split_ascii_whitespace())
            );
        }
        Ok(())
    }
}
