//! Read continuous linear and second-order cone problems in Conic Benchmark Format.
//!
//! Both variable and constraint domains may be free, zero, nonnegative,
//! nonpositive, quadratic, or rotated quadratic. Maximization objectives are
//! negated and objective constants are omitted, as in the MPS reader.

use std::collections::HashSet;
use std::f64::consts::FRAC_1_SQRT_2;
use std::io::{self, BufRead};
use std::path::Path;

use crate::{Cone, CscMatrix, Problem};

/// Read a plain or gzip-compressed CBF file.
pub fn read(path: impl AsRef<Path>) -> io::Result<Problem> {
    let path = path.as_ref();
    super::open(path)
        .and_then(from_reader)
        .map_err(|err| io::Error::new(err.kind(), format!("{}: {err}", path.display())))
}

/// Read uncompressed CBF records from a buffered stream.
pub fn from_reader(reader: impl BufRead) -> io::Result<Problem> {
    let mut lines = Lines {
        reader,
        text: String::new(),
        number: 0,
    };
    parse(&mut lines)
        .map_err(|err| io::Error::new(err.kind(), format!("CBF line {}: {err}", lines.number)))
}

fn parse(lines: &mut Lines<impl BufRead>) -> io::Result<Problem> {
    let mut model = Model::default();
    let mut constraints = Vec::new();
    let mut seen = HashSet::new();
    let mut data_started = false;
    let mut maximize = false;

    while let Some(keyword) = lines.next()? {
        let keyword = keyword.to_owned();
        if seen.is_empty() && keyword != "VER" {
            return Err(invalid("expected VER as the first block"));
        }
        if !seen.insert(keyword.clone()) {
            return Err(invalid(format!("duplicate {keyword} block")));
        }
        let data = keyword.ends_with("COORD");
        if data_started && !data {
            return Err(invalid(format!("unexpected {keyword} after problem data")));
        }
        data_started |= data;

        match keyword.as_str() {
            "VER" => {
                if !(1..=4).contains(&lines.count()?) {
                    return Err(invalid("unsupported CBF version"));
                }
            }
            "OBJSENSE" => {
                maximize = match lines.record()? {
                    ["MIN"] => false,
                    ["MAX"] => true,
                    _ => return Err(invalid("expected MIN or MAX")),
                };
            }
            "VAR" => {
                if seen.contains("CON") {
                    return Err(invalid("VAR must precede CON"));
                }
                let variables = model.domains(lines)?;
                model.c.resize(variables.len(), 0.0);
                // A variable domain is the constraint x ∈ K.
                for (column, row) in variables.into_iter().enumerate() {
                    model.coefficient(row, column, 1.0);
                }
            }
            "CON" => constraints = model.domains(lines)?,
            "OBJACOORD" => {
                for _ in 0..lines.count()? {
                    let [col, value] = lines.record()?;
                    let col = index(col, model.c.len())?;
                    model.c[col] += real(value)?;
                }
            }
            "OBJBCOORD" => {
                let [value] = lines.record()?;
                real(value)?;
            }
            "ACOORD" => {
                for _ in 0..lines.count()? {
                    let [row, col, value] = lines.record()?;
                    let row = constraints[index(row, constraints.len())?];
                    model.coefficient(row, index(col, model.c.len())?, real(value)?);
                }
            }
            "BCOORD" => {
                for _ in 0..lines.count()? {
                    let [row, value] = lines.record()?;
                    let row = constraints[index(row, constraints.len())?];
                    row.apply(real(value)?, |i, v| model.b[i] += v);
                }
            }
            "INT" | "PSDVAR" | "PSDCON" | "OBJFCOORD" | "FCOORD" | "HCOORD" | "DCOORD" => {
                if lines.count()? != 0 {
                    return Err(invalid(format!("unsupported nonempty {keyword} block")));
                }
            }
            _ => return Err(invalid(format!("unsupported CBF block {keyword}"))),
        }
    }
    if !seen.contains("VER") || !seen.contains("OBJSENSE") {
        return Err(invalid("expected VER and OBJSENSE blocks"));
    }
    if maximize {
        for c in &mut model.c {
            *c = -*c;
        }
    }
    let a = CscMatrix::from_triplets(
        model.b.len(),
        model.c.len(),
        model.rows,
        model.columns,
        model.values,
    )
    .map_err(|err| invalid(err.to_string()))?;
    Problem::new(None, model.c, a, model.b, model.cones).map_err(|err| invalid(err.to_string()))
}

#[derive(Default)]
struct Model {
    cones: Vec<Cone>,
    c: Vec<f64>,
    b: Vec<f64>,
    rows: Vec<usize>,
    columns: Vec<usize>,
    values: Vec<f64>,
}

impl Model {
    // Return the mapping from each source coordinate to its cpo3 slack rows.
    fn domains(&mut self, lines: &mut Lines<impl BufRead>) -> io::Result<Vec<Row>> {
        let [dim, blocks] = lines.record()?;
        let dim = integer(dim)?;
        let blocks = integer(blocks)?;
        let mut rows = Vec::new();
        for _ in 0..blocks {
            let [kind, size] = lines.record()?;
            let size = integer(size)?;
            if size == 0 || size > dim - rows.len() {
                return Err(invalid("invalid cone dimensions"));
            }
            let start = self.b.len();
            let cone = match kind {
                "F" => None,
                "L=" => Some(Cone::Zero(size)),
                "L+" | "L-" => Some(Cone::Nonnegative(size)),
                "Q" if size >= 2 => Some(Cone::SecondOrder(size)),
                "QR" if size >= 3 => Some(Cone::SecondOrder(size)),
                "Q" | "QR" => return Err(invalid(format!("invalid {kind} dimension {size}"))),
                _ => return Err(invalid(format!("unsupported CBF cone {kind}"))),
            };
            rows.try_reserve(size)
                .map_err(|_| invalid("cone dimension too large"))?;
            if let Some(cone) = cone {
                self.b
                    .try_reserve(size)
                    .map_err(|_| invalid("too many constraint rows"))?;
                self.b.resize(start + size, 0.0);
                self.cones.push(cone);
            }
            rows.extend((0..size).map(|i| match (kind, i) {
                ("F", _) => Row::Free,
                ("L-", _) => Row::Single(start + i, -1.0),
                ("QR", 0) => Row::Rotated(start, 1.0),
                ("QR", 1) => Row::Rotated(start, -1.0),
                _ => Row::Single(start + i, 1.0),
            }));
        }
        if rows.len() != dim {
            return Err(invalid("cone dimensions do not sum to the declared total"));
        }
        Ok(rows)
    }

    fn coefficient(&mut self, row: Row, col: usize, value: f64) {
        // A_cbf x + b ∈ K becomes -A_cbf x + s = b.
        row.apply(-value, |i, v| {
            self.rows.push(i);
            self.columns.push(col);
            self.values.push(v);
        });
    }
}

#[derive(Clone, Copy)]
enum Row {
    Free,
    Single(usize, f64),
    Rotated(usize, f64),
}

impl Row {
    fn apply(self, value: f64, mut add: impl FnMut(usize, f64)) {
        match self {
            Self::Free => {}
            Self::Single(i, sign) => add(i, sign * value),
            // Map (u, v, w) ∈ QR to ((u+v)/√2, (u−v)/√2, w) ∈ Q.
            Self::Rotated(first, sign) => {
                let scaled = FRAC_1_SQRT_2 * value;
                add(first, scaled);
                add(first + 1, sign * scaled);
            }
        }
    }
}

struct Lines<R> {
    reader: R,
    text: String,
    number: usize,
}

impl<R: BufRead> Lines<R> {
    fn next(&mut self) -> io::Result<Option<&str>> {
        loop {
            self.text.clear();
            if self.reader.read_line(&mut self.text)? == 0 {
                return Ok(None);
            }
            self.number += 1;
            let text = self.text.trim();
            if !text.is_empty() && !text.starts_with('#') {
                return Ok(Some(self.text.trim()));
            }
        }
    }

    fn record<const N: usize>(&mut self) -> io::Result<[&str; N]> {
        let mut fields = self
            .next()?
            .ok_or_else(|| invalid("unexpected end of file"))?
            .split_ascii_whitespace();
        let record = std::array::from_fn(|_| fields.next().unwrap_or(""));
        if record.contains(&"") || fields.next().is_some() {
            return Err(invalid(format!("expected {N} fields")));
        }
        Ok(record)
    }

    fn count(&mut self) -> io::Result<usize> {
        let [n] = self.record()?;
        integer(n)
    }
}

fn integer(s: &str) -> io::Result<usize> {
    s.parse()
        .map_err(|_| invalid(format!("expected a nonnegative integer, got {s}")))
}

fn index(s: &str, len: usize) -> io::Result<usize> {
    let i = integer(s)?;
    if i >= len {
        return Err(invalid(format!("index {i} outside 0..{len}")));
    }
    Ok(i)
}

fn real(s: &str) -> io::Result<f64> {
    s.parse::<f64>()
        .ok()
        .filter(|v| v.is_finite())
        .ok_or_else(|| invalid(format!("expected a finite coefficient, got {s}")))
}

fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps_variable_and_constraint_domains_to_slack_rows() {
        let source = b"VER\n3\nOBJSENSE\nMAX\nVAR\n4 2\nQR 3\nF 1\n\
            CON\n5 3\nF 1\nQR 3\nL- 1\nBCOORD\n3\n1 2\n2 4\n4 5\n\
            ACOORD\n5\n0 0 99\n1 3 2\n2 3 4\n3 0 7\n4 1 3\n\
            OBJACOORD\n1\n3 5\nOBJBCOORD\n42\n";
        let p = from_reader(&source[..]).unwrap();
        assert_eq!(p.c(), [0., 0., 0., -5.]);
        assert_eq!(
            p.cones(),
            [
                Cone::SecondOrder(3),
                Cone::SecondOrder(3),
                Cone::Nonnegative(1)
            ]
        );
        let k = FRAC_1_SQRT_2;
        let expected = [
            [-k, -k, 0., 0.],
            [-k, k, 0., 0.],
            [0., 0., -1., 0.],
            [0., 0., 0., -6. * k],
            [0., 0., 0., 2. * k],
            [-7., 0., 0., 0.],
            [0., 3., 0., 0.],
        ];
        for (row, entries) in expected.into_iter().enumerate() {
            for (col, value) in entries.into_iter().enumerate() {
                assert_eq!(p.a().get(row, col).unwrap_or(0.0), value);
            }
        }
        assert_eq!(p.b(), [0., 0., 0., 6. * k, -2. * k, 0., -5.]);
    }

    #[test]
    fn rejects_unsupported_and_malformed_records() {
        for (data, expected) in [
            ("INT\n1\n0", "INT"),
            ("CON\n3 1\nEXP 3", "EXP"),
            ("PSDVAR\n1\n2", "PSDVAR"),
            ("CON\n3 1\nQ 2", "dimensions"),
            ("OBJACOORD\n1\n2 1", "index 2"),
            ("OBJACOORD\n1\n0 NaN", "finite"),
            ("ACOORD\n1", "end of file"),
        ] {
            let source = format!("VER\n2\nOBJSENSE\nMIN\nVAR\n1 1\nF 1\n{data}\n");
            let error = from_reader(source.as_bytes()).unwrap_err();
            assert_eq!(error.kind(), io::ErrorKind::InvalidData);
            assert!(error.to_string().contains(expected), "{error}");
        }
    }
}
