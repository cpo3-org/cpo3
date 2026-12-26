//! Split sparse primal slacks and complete partially specified dual matrices.

use super::{Block, Decomposition, index, packed};
use crate::{Point, cone::CompositeConeError};
use faer::{Mat, Side};
use std::f64::consts::SQRT_2;

impl Decomposition {
    pub fn warm_start(&self, point: &Point) -> Result<Point, CompositeConeError> {
        let y = self.rows.iter().map(|&i| point.y[i]).collect();
        let mut s: Vec<_> = self.rows.iter().map(|&i| point.s[i]).collect();
        let mut remaining = point.s.clone();
        for block in &self.blocks {
            block.split(&mut remaining, &mut s)?;
        }
        let mut x = point.x.clone();
        x.extend(self.copies.iter().map(|&i| s[i]));
        Ok(Point { x, y, s })
    }

    /// Entries outside the extension have zero A rows, b and primal slack.
    /// Leave those dual entries unspecified until the caller needs them.
    pub fn recover(&self, x: &mut Vec<f64>, y: &mut Vec<f64>, s: &mut Vec<f64>) {
        x.truncate(self.problem.variable_count() - self.copies.len());
        let mut slack = vec![0.; self.owner.len()];
        for (&i, &v) in self.rows.iter().zip(s.iter()) {
            slack[i] += v;
        }
        let mut dual: Vec<_> = self.owner.iter().map(|r| r.map_or(0., |i| y[i])).collect();
        for block in &self.blocks {
            block.reconcile(y, &mut dual[block.start..]);
        }
        *y = dual;
        *s = slack;
    }

    pub fn complete_dual(&self, y: &mut [f64]) -> Result<(), CompositeConeError> {
        for block in &self.blocks {
            block.complete(&mut y[block.start..])?;
        }
        Ok(())
    }
}

impl Block {
    /// Eliminate residual vertices from leaves to roots. Assign each leaf
    /// the minimal separator contribution S_JR S_RR† S_RJ, leaving the
    /// Schur complement for its ancestors.
    fn split(&self, remaining: &mut [f64], out: &mut [f64]) -> Result<(), CompositeConeError> {
        let v = &mut remaining[self.start..];
        let mut end = self.first
            + self
                .cliques
                .iter()
                .map(|c| packed(c.order()))
                .sum::<usize>();
        for c in self.cliques.iter().rev() {
            end -= packed(c.order());
            let r = c.residual.len();
            let share = if c.separator.is_empty() {
                Mat::zeros(0, 0)
            } else {
                product(v, &c.separator, &c.residual, &c.separator)?
            };
            for (j, b) in c.vertices().enumerate() {
                for (i, a) in c.vertices().take(j + 1).enumerate() {
                    let value = &mut v[index(a, b)];
                    out[end + index(i, j)] = if i < r {
                        *value
                    } else {
                        let z = share[(i - r, j - r)] * scale(i, j);
                        *value -= z;
                        z
                    };
                }
            }
        }
        Ok(())
    }

    /// At an iterate, duplicate dual entries can disagree by the dual
    /// residual. Retain the owner's values and bound each separator error
    /// by a diagonal matrix of absolute row sums. This gives PSD clique
    /// matrices with exactly matching separators. At consensus the shift is zero.
    fn reconcile(&self, local: &[f64], y: &mut [f64]) {
        let n = self.cliques.iter().map(|c| c.residual.len()).sum();
        let mut shift = vec![0.0_f64; n];
        let mut first = self.first;
        for c in &self.cliques {
            let r = c.residual.len();
            for (i, &u) in c.separator.iter().enumerate() {
                let error = c
                    .separator
                    .iter()
                    .enumerate()
                    .map(|(j, &v)| {
                        (local[first + index(i + r, j + r)] - y[index(u, v)]).abs() / scale(i, j)
                    })
                    .sum::<f64>();
                shift[u] = shift[u].max(error);
            }
            first += packed(c.order());
        }
        for (i, d) in shift.into_iter().enumerate() {
            y[index(i, i)] += d;
        }
    }

    fn complete(&self, y: &mut [f64]) -> Result<(), CompositeConeError> {
        // In tree order only the cross term between the new vertices
        // and earlier vertices outside the separator is unspecified.
        let mut previous = Vec::new();
        for c in &self.cliques {
            if !c.separator.is_empty() {
                let outside: Vec<_> = previous
                    .iter()
                    .copied()
                    .filter(|v| !c.separator.contains(v))
                    .collect();
                let cross = product(y, &c.residual, &c.separator, &outside)?;
                for (i, &u) in c.residual.iter().enumerate() {
                    for (j, &v) in outside.iter().enumerate() {
                        y[index(u, v)] = SQRT_2 * cross[(i, j)];
                    }
                }
            }
            previous.extend_from_slice(&c.residual);
        }
        Ok(())
    }
}

fn scale(i: usize, j: usize) -> f64 {
    if i == j { 1. } else { SQRT_2 }
}

/// X_LJ X_JJ† X_JR in matrix coordinates. Boundary points and certificates
/// may have singular principal blocks. Whiten both factors on the range.
fn product(
    x: &[f64],
    left: &[usize],
    middle: &[usize],
    right: &[usize],
) -> Result<Mat<f64>, CompositeConeError> {
    let submatrix = |a: &[usize], b: &[usize]| {
        Mat::from_fn(a.len(), b.len(), |i, j| {
            x[index(a[i], b[j])] / scale(a[i], b[j])
        })
    };
    let a = submatrix(middle, middle);
    let eig = a
        .self_adjoint_eigen(Side::Lower)
        .map_err(|_| CompositeConeError::PsdGeometry("chordal eigendecomposition failed"))?;
    let d = eig.S().column_vector();
    let n = middle.len();
    let cutoff = n as f64 * f64::EPSILON * d[n - 1];
    let mut q = eig.U().to_owned();
    for j in 0..n {
        let f = if d[j] > cutoff.max(0.) {
            d[j].sqrt().recip()
        } else {
            0.
        };
        for i in 0..n {
            q[(i, j)] *= f;
        }
    }
    let l = submatrix(left, middle) * &q;
    let result = if left == right {
        &l * l.transpose()
    } else {
        l * (submatrix(right, middle) * q).transpose()
    };
    if !result.is_all_finite() {
        return Err(CompositeConeError::PsdGeometry(
            "nonfinite chordal recovery",
        ));
    }
    Ok(result)
}
