//! Read continuous linear, second-order and semidefinite programs in Conic Benchmark Format.
//!
//! Scalar variables keep their CBF indices. The packed entries of each `PSDVAR`
//! matrix follow in declaration order, using cpo3's upper triangle by columns
//! with off-diagonals scaled by `√2`. Maximization objectives are negated and
//! objective constants are omitted, as in the MPS reader.

use std::collections::HashSet;
use std::f64::consts::{FRAC_1_SQRT_2, SQRT_2};
use std::io::{self, BufRead};
use std::ops::Range;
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
    let mut psd_variable_orders = Vec::new();
    let mut psd_constraint_orders = Vec::new();
    let mut seen = HashSet::new();
    let mut maximize = false;

    let mut keyword = lines.keyword(&mut seen)?;
    while let Some(key) = keyword.as_deref() {
        if key.ends_with("COORD") {
            break;
        }
        match key {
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
            "PSDVAR" => psd_variable_orders = lines.psd_orders()?,
            "PSDCON" => psd_constraint_orders = lines.psd_orders()?,
            "INT" => {
                if lines.count()? != 0 {
                    return Err(invalid("unsupported nonempty INT block"));
                }
            }
            _ => return Err(invalid(format!("unsupported CBF block {key}"))),
        }
        keyword = lines.keyword(&mut seen)?;
    }
    if !seen.contains("VER") || !seen.contains("OBJSENSE") {
        return Err(invalid("expected VER and OBJSENSE blocks"));
    }

    let scalar_count = model.c.len();
    let mut psd_variables = Vec::new();
    for order in psd_variable_orders {
        let rows = model.psd_rows(order)?;
        let columns = append_zeros(&mut model.c, rows.len())?;
        psd_variables.push(PsdBlock {
            start: columns.start,
            order,
        });
        // The slack in these rows is svec(X) itself.
        for (row, col) in rows.zip(columns) {
            model.coefficient(Row::Single(row, 1.0), col, 1.0);
        }
    }
    let mut psd_constraints = Vec::new();
    for order in psd_constraint_orders {
        psd_constraints.push(PsdBlock {
            start: model.psd_rows(order)?.start,
            order,
        });
    }

    while let Some(key) = keyword {
        let mut positions = HashSet::new();
        match key.as_str() {
            "OBJFCOORD" => {
                for _ in 0..lines.count()? {
                    let (col, value) =
                        matrix_entry(&psd_variables, lines.record()?, 0, &mut positions)?;
                    model.c[col] = value;
                }
            }
            "FCOORD" => {
                for _ in 0..lines.count()? {
                    let [row, block, i, j, v] = lines.record()?;
                    let row = index(row, constraints.len())?;
                    let (col, value) =
                        matrix_entry(&psd_variables, [block, i, j, v], row, &mut positions)?;
                    model.coefficient(constraints[row], col, value);
                }
            }
            "HCOORD" => {
                for _ in 0..lines.count()? {
                    let [block, col, i, j, v] = lines.record()?;
                    let col = index(col, scalar_count)?;
                    let (row, value) =
                        matrix_entry(&psd_constraints, [block, i, j, v], col, &mut positions)?;
                    model.coefficient(Row::Single(row, 1.0), col, value);
                }
            }
            "DCOORD" => {
                for _ in 0..lines.count()? {
                    let (row, value) =
                        matrix_entry(&psd_constraints, lines.record()?, 0, &mut positions)?;
                    model.b[row] = value;
                }
            }
            "OBJACOORD" => {
                for _ in 0..lines.count()? {
                    let [col, value] = lines.record()?;
                    let col = index(col, scalar_count)?;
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
                    model.coefficient(row, index(col, scalar_count)?, real(value)?);
                }
            }
            "BCOORD" => {
                for _ in 0..lines.count()? {
                    let [row, value] = lines.record()?;
                    let row = constraints[index(row, constraints.len())?];
                    row.apply(real(value)?, |i, v| model.b[i] += v);
                }
            }
            _ => return Err(invalid(format!("unexpected {key} in problem data"))),
        }
        keyword = lines.keyword(&mut seen)?;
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
            rows.try_reserve(size)
                .map_err(|_| invalid("cone dimension too large"))?;
            if kind == "SVECPSD" {
                // For size = n(n+1)/2, the discriminant 8·size+1 is (2n+1)².
                let discriminant = 8 * size as u128 + 1;
                let root = discriminant.isqrt();
                if root * root != discriminant {
                    return Err(invalid("SVECPSD dimension must be triangular"));
                }
                let order = (root / 2) as usize;
                let start = self.psd_rows(order)?.start;
                // CBF has already scaled the off-diagonals, in lower-triangular column order.
                for j in 0..order {
                    rows.extend((j..order).map(|i| Row::Single(start + packed_index(i, j), 1.0)));
                }
                continue;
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
            if let Some(cone) = cone {
                append_zeros(&mut self.b, size)?;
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

    fn psd_rows(&mut self, order: usize) -> io::Result<Range<usize>> {
        let dim = order
            .checked_add(1)
            .and_then(|next| order.checked_mul(next))
            .ok_or_else(|| invalid("PSD order too large"))?
            / 2;
        let rows = append_zeros(&mut self.b, dim)?;
        self.cones.push(Cone::PositiveSemidefinite(order));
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

fn append_zeros(values: &mut Vec<f64>, count: usize) -> io::Result<Range<usize>> {
    let start = values.len();
    values
        .try_reserve(count)
        .map_err(|_| invalid("cone dimension too large"))?;
    values.resize(start + count, 0.0);
    Ok(start..values.len())
}

struct PsdBlock {
    start: usize,
    order: usize,
}

// Index in cpo3's packed upper triangle. The larger index selects the column.
fn packed_index(i: usize, j: usize) -> usize {
    let col = i.max(j);
    col * (col + 1) / 2 + i.min(j)
}

fn matrix_entry(
    blocks: &[PsdBlock],
    [block, i, j, value]: [&str; 4],
    scalar: usize,
    positions: &mut HashSet<(usize, usize)>,
) -> io::Result<(usize, f64)> {
    let block = &blocks[index(block, blocks.len())?];
    let (i, j) = (index(i, block.order)?, index(j, block.order)?);
    let packed = block.start + packed_index(i, j);
    if !positions.insert((scalar, packed)) {
        return Err(invalid("duplicate symmetric matrix coordinate"));
    }
    // svec(F)ᵀ svec(X) = tr(FX). The same packing gives the slack svec(Hx + D).
    let value = real(value)?;
    Ok((packed, if i == j { value } else { SQRT_2 * value }))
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

    fn keyword(&mut self, seen: &mut HashSet<String>) -> io::Result<Option<String>> {
        let Some(key) = self.next()? else {
            return Ok(None);
        };
        if seen.is_empty() && key != "VER" {
            return Err(invalid("expected VER as the first block"));
        }
        if !seen.insert(key.to_owned()) {
            return Err(invalid(format!("duplicate {key} block")));
        }
        Ok(Some(key.to_owned()))
    }

    fn psd_orders(&mut self) -> io::Result<Vec<usize>> {
        (0..self.count()?)
            .map(|_| {
                let order = self.count()?;
                if order == 0 {
                    return Err(invalid("PSD order must be positive"));
                }
                Ok(order)
            })
            .collect()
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
    fn maps_matrix_coefficients_to_their_own_blocks() {
        let cbf = b"VER\n3\nOBJSENSE\nMAX\nVAR\n1 1\nF 1\nPSDVAR\n2\n1\n3\n\
            CON\n1 1\nL- 1\nPSDCON\n2\n2\n3\nOBJFCOORD\n1\n1 0 2 3\n\
            FCOORD\n1\n0 1 2 0 5\nHCOORD\n1\n1 0 2 1 -6\nDCOORD\n1\n1 1 2 7\n";
        let p = from_reader(&cbf[..]).unwrap();
        // Scalar column 0, order-one matrix column 1, order-three matrix columns 2..8.
        assert_eq!(p.c(), &[0., 0., 0., 0., 0., -3. * SQRT_2, 0., 0.]);
        assert_eq!(p.a().get(0, 5), Some(5. * SQRT_2));
        assert_eq!(p.a().get(5, 5), Some(-1.0));
        // The second PSD constraint starts at row 11, and (1, 2) is packed entry 4.
        assert_eq!(p.a().get(15, 0), Some(6. * SQRT_2));
        assert_eq!(p.b()[15], 7. * SQRT_2);
    }

    #[test]
    fn svecpsd_reorders_lower_triangle_columns_without_rescaling() {
        let cbf = b"VER\n4\nOBJSENSE\nMIN\nVAR\n6 1\nSVECPSD 6\n\
            CON\n6 1\nSVECPSD 6\nBCOORD\n2\n2 7\n3 9\nACOORD\n1\n2 1 3\n";
        let p = from_reader(&cbf[..]).unwrap();
        assert_eq!(
            p.cones(),
            [Cone::PositiveSemidefinite(3), Cone::PositiveSemidefinite(3)]
        );
        for (col, row) in [0, 1, 3, 2, 4, 5].into_iter().enumerate() {
            assert_eq!(p.a().get(row, col), Some(-1.0));
        }
        assert_eq!(&p.b()[6..], [0., 0., 9., 7., 0., 0.]);
        assert_eq!(p.a().get(9, 1), Some(-3.0));
    }

    #[test]
    fn rejects_unsupported_and_malformed_records() {
        let oversized = format!("PSDVAR\n1\n{}", usize::MAX);
        for (data, expected) in [
            ("INT\n1\n0", "INT"),
            ("CON\n3 1\nEXP 3", "EXP"),
            ("PSDVAR\n1\n0", "PSD order"),
            (oversized.as_str(), "PSD order too large"),
            ("CON\n5 1\nSVECPSD 5", "triangular"),
            ("PSDVAR\n1\n2\nOBJFCOORD\n1\n0 2 0 1", "index 2"),
            ("PSDVAR\n1\n2\nOBJACOORD\n1\n1 1", "index 1"),
            (
                "PSDCON\n1\n2\nDCOORD\n2\n0 0 1 0\n0 1 0 2",
                "duplicate symmetric",
            ),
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
