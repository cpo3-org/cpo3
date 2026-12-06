//! Shared input handling for the CBF and sparse SDPA readers.

use std::io::{self, BufRead};
use std::ops::Range;

use crate::{Cone, CscMatrix, Problem};

#[derive(Default)]
pub(super) struct Model {
    pub(super) cones: Vec<Cone>,
    pub(super) c: Vec<f64>,
    pub(super) b: Vec<f64>,
    pub(super) rows: Vec<usize>,
    pub(super) columns: Vec<usize>,
    pub(super) values: Vec<f64>,
}

impl Model {
    pub(super) fn psd_rows(&mut self, order: usize) -> io::Result<Range<usize>> {
        let dim = order
            .checked_add(1)
            .and_then(|next| order.checked_mul(next))
            .ok_or_else(|| invalid("PSD order too large"))?
            / 2;
        let rows = append_zeros(&mut self.b, dim)?;
        self.cones.push(Cone::PositiveSemidefinite(order));
        Ok(rows)
    }

    pub(super) fn finish(self) -> io::Result<Problem> {
        let a = CscMatrix::from_triplets(
            self.b.len(),
            self.c.len(),
            self.rows,
            self.columns,
            self.values,
        )
        .map_err(|err| invalid(err.to_string()))?;
        Problem::new(None, self.c, a, self.b, self.cones).map_err(|err| invalid(err.to_string()))
    }
}

pub(super) fn append_zeros(values: &mut Vec<f64>, count: usize) -> io::Result<Range<usize>> {
    let start = values.len();
    values
        .try_reserve(count)
        .map_err(|_| invalid("cone dimension too large"))?;
    values.resize(start + count, 0.0);
    Ok(start..values.len())
}

// Index in cpo3's packed upper triangle. The larger index selects the column.
pub(super) fn packed_index(i: usize, j: usize) -> usize {
    let col = i.max(j);
    col * (col + 1) / 2 + i.min(j)
}

pub(super) struct Lines<R> {
    comments: &'static [char],
    reader: R,
    text: String,
    pub(super) number: usize,
}

impl<R: BufRead> Lines<R> {
    pub(super) fn new(reader: R, comments: &'static [char]) -> Self {
        Self {
            reader,
            comments,
            text: String::new(),
            number: 0,
        }
    }

    pub(super) fn next(&mut self) -> io::Result<Option<&str>> {
        loop {
            self.text.clear();
            if self.reader.read_line(&mut self.text)? == 0 {
                return Ok(None);
            }
            self.number += 1;
            let text = self.text.trim();
            if !text.is_empty() && !text.starts_with(self.comments) {
                return Ok(Some(self.text.trim()));
            }
        }
    }
}

pub(super) fn fields<const N: usize>(line: &str) -> io::Result<[&str; N]> {
    let mut fields = line.split_ascii_whitespace();
    let record = std::array::from_fn(|_| fields.next().unwrap_or(""));
    if record.contains(&"") || fields.next().is_some() {
        return Err(invalid(format!("expected {N} fields")));
    }
    Ok(record)
}

pub(super) fn integer(s: &str) -> io::Result<usize> {
    s.parse()
        .map_err(|_| invalid(format!("expected a nonnegative integer, got {s}")))
}

pub(super) fn real(s: &str) -> io::Result<f64> {
    s.parse::<f64>()
        .ok()
        .filter(|v| v.is_finite())
        .ok_or_else(|| invalid(format!("expected a finite coefficient, got {s}")))
}

pub(super) fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}
