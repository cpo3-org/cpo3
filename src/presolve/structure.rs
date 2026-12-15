//! Determine the reduction using only A, P, and the cone layout.

use super::{Constant, Pivot, Reduction};
use crate::{Cone, CscMatrix, Problem, linear_algebra::visit_entries};

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Equality,
    Bound,
    Coupled,
    Pivot,
}

struct Row {
    kind: Kind,
    count: usize,
    // XOR lets us recover the last column when the count drops to one,
    // without storing a second, row-oriented copy of A.
    column: usize,
}

impl Reduction {
    pub(crate) fn new(original: &Problem) -> Option<Self> {
        let (m, n) = original.dims();
        let mut pattern = Vec::with_capacity(m);
        for cone in original.cones() {
            let kind = match cone {
                Cone::Zero(_) => Kind::Equality,
                Cone::Nonnegative(_) => Kind::Bound,
                Cone::SecondOrder(_) => Kind::Coupled,
                // Let the normal cone validation report unsupported cones.
                Cone::PositiveSemidefinite(_) => return None,
            };
            pattern.resize_with(pattern.len() + cone.vector_dim(), || Row {
                kind,
                count: 0,
                column: 0,
            });
        }
        let mut scale = vec![0.0_f64; n];
        visit_entries(original.a(), |i, j, a| {
            pattern[i].count += 1;
            pattern[i].column ^= j;
            scale[j] = scale[j].max(a.abs());
        });
        let pivots = eliminate_equalities(original.a(), &mut pattern, &scale);
        let mut fixed = vec![false; n];
        for pivot in &pivots {
            fixed[pivot.column] = true;
        }

        // A scalar problem is independent if it has only its own bounds
        // and no remaining off-diagonal quadratic terms.
        let mut independent: Vec<_> = fixed.iter().map(|&v| !v).collect();
        if let Some(p) = original.p() {
            visit_entries(p, |i, j, v| {
                if i != j && !fixed[i] && !fixed[j] {
                    independent[i] = false;
                    independent[j] = false;
                } else if i == j && v < 0.0 {
                    independent[j] = false;
                }
            });
        }
        for (j, candidate) in independent.iter_mut().enumerate() {
            if *candidate {
                *candidate = original.a().column(j).all(|(i, a)| {
                    pattern[i].kind == Kind::Bound && pattern[i].count == 1 && safe(a, scale[j])
                });
            }
        }

        let mut rows = Vec::new();
        let mut cones = Vec::new();
        let mut constants = Vec::new();
        let mut start = 0;
        for cone in original.cones() {
            let end = start + cone.vector_dim();
            let before = rows.len();
            match cone {
                Cone::Zero(_) | Cone::Nonnegative(_) => {
                    for (i, row) in pattern.iter().enumerate().take(end).skip(start) {
                        if row.kind == Kind::Pivot {
                            continue;
                        }
                        if row.count == 0 {
                            constants.push(if row.kind == Kind::Equality {
                                Constant::Equality(i)
                            } else {
                                Constant::Bound(i)
                            });
                        } else if row.count != 1 || !independent[row.column] {
                            rows.push(i);
                        }
                    }
                    let count = rows.len() - before;
                    if count > 0 {
                        cones.push(if matches!(cone, Cone::Zero(_)) {
                            Cone::Zero(count)
                        } else {
                            Cone::Nonnegative(count)
                        });
                    }
                }
                _ => {
                    if pattern[start..end].iter().any(|row| row.count > 0) {
                        rows.extend(start..end);
                        cones.push(cone.clone());
                    } else {
                        constants.push(Constant::Soc(start..end));
                    }
                }
            }
            start = end;
        }
        let columns: Vec<_> = (0..n).filter(|&j| !fixed[j] && !independent[j]).collect();
        if columns.len() == n && rows.len() == m {
            return None;
        }
        Some(Self {
            p: original.p().map(|p| select(p, &columns, &columns)),
            a: select(original.a(), &rows, &columns),
            cones,
            rows,
            columns,
            pivots,
            constants,
            independent: (0..n).filter(|&j| independent[j]).collect(),
        })
    }
}

// Limit amplification when substituting a singleton into the other rows
// of its column. A uniform rescaling of the column leaves this test unchanged.
fn safe(a: f64, scale: f64) -> bool {
    a != 0.0 && a.abs() >= f64::EPSILON.sqrt() * scale
}

fn eliminate_equalities(a: &CscMatrix, rows: &mut [Row], scale: &[f64]) -> Vec<Pivot> {
    let mut queue: Vec<_> = (0..rows.len())
        .filter(|&i| rows[i].kind == Kind::Equality && rows[i].count == 1)
        .collect();
    let mut pivots = Vec::new();
    while let Some(i) = queue.pop() {
        if rows[i].count == 0 {
            continue;
        }
        let j = rows[i].column;
        let value = a.get(i, j).expect("singleton entry");
        if !safe(value, scale[j]) {
            continue;
        }
        rows[i].kind = Kind::Pivot;
        pivots.push(Pivot {
            row: i,
            column: j,
            value,
        });
        for (k, _) in a.column(j) {
            let row = &mut rows[k];
            row.count -= 1;
            row.column ^= j;
            if row.kind == Kind::Equality && row.count == 1 {
                queue.push(k);
            }
        }
    }
    pivots
}

/// Keep sorted subsets of rows and columns, including explicitly stored zeros.
fn select(a: &CscMatrix, rows: &[usize], columns: &[usize]) -> CscMatrix {
    if a.rows() == rows.len() && a.columns() == columns.len() {
        return a.clone();
    }
    let mut index = vec![usize::MAX; a.rows()];
    for (i, &row) in rows.iter().enumerate() {
        index[row] = i;
    }
    let mut pointers = Vec::with_capacity(columns.len() + 1);
    let mut indices = Vec::new();
    let mut values = Vec::new();
    pointers.push(0);
    for &j in columns {
        for (i, v) in a.column(j) {
            if index[i] != usize::MAX {
                indices.push(index[i]);
                values.push(v);
            }
        }
        pointers.push(indices.len());
    }
    CscMatrix::from_parts(rows.len(), columns.len(), pointers, indices, values)
}
