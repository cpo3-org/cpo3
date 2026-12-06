//! Read [sparse SDPA](http://euler.nmt.edu/~brian/sdplib/FORMAT) problems (`.dat-s`).
//!
//! SDPA minimizes cᵀx with slack Σᵢ Fᵢ xᵢ − F₀. Thus column i of A is
//! −svec(Fᵢ) and b is −svec(F₀). Negative block sizes denote diagonal
//! matrices, represented by nonnegative cones in the original block order.

use std::collections::HashSet;
use std::f64::consts::SQRT_2;
use std::io::{self, BufRead};
use std::path::Path;

use super::conic::{Lines, Model, append_zeros, fields, integer, invalid, packed_index, real};
use crate::{Cone, Problem};

/// Read a plain or gzip-compressed sparse SDPA file.
pub fn read(path: impl AsRef<Path>) -> io::Result<Problem> {
    let path = path.as_ref();
    super::open(path)
        .and_then(from_reader)
        .map_err(|err| io::Error::new(err.kind(), format!("{}: {err}", path.display())))
}

/// Read uncompressed sparse SDPA records from a buffered stream.
pub fn from_reader(reader: impl BufRead) -> io::Result<Problem> {
    let mut lines = Lines::new(reader, &['*', '"']);
    parse(&mut lines)
        .map_err(|err| io::Error::new(err.kind(), format!("SDPA line {}: {err}", lines.number)))
}

fn parse(lines: &mut Lines<impl BufRead>) -> io::Result<Problem> {
    let variables = count(lines)?;
    let blocks = count(lines)?;
    let mut model = Model::default();
    let mut starts = Vec::new();
    for size in vector(lines, blocks)? {
        let size = size
            .parse::<isize>()
            .map_err(|_| invalid("invalid block size"))?;
        starts.push(model.b.len());
        match size {
            0 => return Err(invalid("block size cannot be zero")),
            1.. => {
                model.psd_rows(size as usize)?;
            }
            _ => {
                let dim = size.unsigned_abs();
                append_zeros(&mut model.b, dim)?;
                model.cones.push(Cone::Nonnegative(dim));
            }
        }
    }
    model.c = vector(lines, variables)?
        .into_iter()
        .map(real)
        .collect::<io::Result<_>>()?;

    let mut seen = HashSet::new();
    while let Some(line) = lines.next()? {
        let [matrix, block, i, j, value] = fields(line)?;
        let matrix = integer(matrix)?;
        if matrix > variables {
            return Err(invalid("matrix index exceeds the variable count"));
        }
        let block = index(block, blocks)?;
        let cone = &model.cones[block];
        let i = index(i, cone.parameter())?;
        let j = index(j, cone.parameter())?;
        let offset = match cone {
            Cone::PositiveSemidefinite(_) if i <= j => packed_index(i, j),
            Cone::PositiveSemidefinite(_) => return Err(invalid("expected upper triangle")),
            _ if i == j => i,
            _ => return Err(invalid("off-diagonal entry in a diagonal block")),
        };
        let row = starts[block] + offset;
        if !seen.insert((matrix, row)) {
            return Err(invalid("duplicate matrix coordinate"));
        }
        let value = -real(value)?;
        let value = if i == j { value } else { value * SQRT_2 };
        if matrix == 0 {
            model.b[row] = value;
        } else {
            model.rows.push(row);
            model.columns.push(matrix - 1);
            model.values.push(value);
        }
    }
    model.finish()
}

// The two counts may be followed by descriptive text, e.g. "2 = mDIM".
fn count(lines: &mut Lines<impl BufRead>) -> io::Result<usize> {
    let text = lines.next()?.ok_or_else(|| invalid("missing count"))?;
    let n = integer(
        text.split(|c: char| c.is_ascii_whitespace() || c == '=')
            .next()
            .unwrap(),
    )?;
    if n == 0 {
        return Err(invalid("expected a positive count"));
    }
    Ok(n)
}

fn vector<R: BufRead>(lines: &mut Lines<R>, len: usize) -> io::Result<Vec<&str>> {
    let text = lines.next()?.ok_or_else(|| invalid("missing vector"))?;
    let entries: Vec<_> = text
        .split('=')
        .next()
        .unwrap()
        .split(|c: char| c.is_ascii_whitespace() || ",{}()".contains(c))
        .filter(|s| !s.is_empty())
        .collect();
    if entries.len() != len {
        return Err(invalid(format!(
            "expected {len} vector entries, got {}",
            entries.len()
        )));
    }
    Ok(entries)
}

fn index(s: &str, len: usize) -> io::Result<usize> {
    let i = integer(s)?;
    if !(1..=len).contains(&i) {
        return Err(invalid(format!("index {i} outside 1..={len}")));
    }
    Ok(i - 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packs_psd_and_diagonal_blocks_in_input_order() {
        let data = b"* mixed blocks\n\" sparse SDPA\n2 = mDIM\n3 = nBLOCK\n{2,-2,1}\n(+3,-4)\n\
            0 1 1 2 2\n0 2 2 2 -5\n1 3 1 1 -7\n2 1 1 2 1e-1\n1 2 1 1 6\n";
        let p = from_reader(&data[..]).unwrap();
        assert_eq!(
            p.cones(),
            [
                Cone::PositiveSemidefinite(2),
                Cone::Nonnegative(2),
                Cone::PositiveSemidefinite(1)
            ]
        );
        assert_eq!(p.c(), [3., -4.]);
        assert_eq!(p.b(), [0., -2. * SQRT_2, 0., 0., 5., 0.]);
        assert_eq!(p.a().get(1, 1), Some(-0.1 * SQRT_2));
        assert_eq!(p.a().get(3, 0), Some(-6.));
        assert_eq!(p.a().get(5, 0), Some(7.));
    }

    #[test]
    fn rejects_invalid_dimensions_and_coordinates() {
        for data in [
            "1\n1\n0\n1",
            "1\n2\n2\n1",
            "2\n1\n1\n1",
            "1\n1\n2\n1\n1 0 1 1 1",
            "1\n1\n2\n1\n2 1 1 1 1",
            "1\n1\n2\n1\n1 1 1 3 1",
            "1\n1\n-2\n1\n1 1 1 2 1",
            "1\n1\n2\n1\n0 1 2 1 1",
            "1\n1\n2\n1\n0 1 1 2 1\n0 1 1 2 2",
            "1\n1\n2\n1\n1 1 1 1 NaN",
        ] {
            let err = from_reader(data.as_bytes()).unwrap_err();
            assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        }
    }
}
