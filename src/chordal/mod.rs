//! Compact conversion of sparse PSD constraints, before equilibration.
//!
//! S = b − Ax is the sum of embedded clique slacks. For an entry shared
//! between cliques, place its affine expression in the first clique and
//! subtract one free variable per copy. Each other clique receives that
//! variable as its slack. This also enforces zero sums on fill edges.

mod graph;
mod recovery;

use crate::{Cone, CscMatrix, Problem, ProblemError};
use graph::Clique;

fn packed(n: usize) -> usize {
    n * (n + 1) / 2
}

fn index(i: usize, j: usize) -> usize {
    packed(i.max(j)) + i.min(j)
}

struct Block {
    start: usize,
    first: usize,
    cliques: Vec<Clique>,
}

pub(crate) struct Decomposition {
    pub problem: Problem,
    blocks: Vec<Block>,
    /// For each transformed coordinate, the original svec coordinate.
    rows: Vec<usize>,
    /// For each original coordinate, its first copy, or None outside the extension.
    owner: Vec<Option<usize>>,
    copies: Vec<usize>,
    /// Permutation of the original A values into the transformed CSC pattern.
    permutation: Vec<usize>,
}

impl Decomposition {
    pub fn new(input: &Problem) -> Option<Self> {
        if !input
            .cones()
            .iter()
            .any(|c| matches!(c, Cone::PositiveSemidefinite(n) if *n > 1))
        {
            return None;
        }
        // A stored zero can change on update, even when the current RHS is zero.
        let mut support: Vec<_> = input.b().iter().map(|&b| b != 0.).collect();
        for &row in input.a().row_indices() {
            support[row] = true;
        }
        let mut blocks = Vec::new();
        let mut rows = Vec::new();
        let mut cones = Vec::new();
        let mut start = 0;
        for cone in input.cones() {
            let end = start + cone.vector_dim();
            if let Cone::PositiveSemidefinite(n) = cone
                && let Some(cliques) = graph::decompose(*n, &support[start..end])
            {
                let first = rows.len();
                for c in &cliques {
                    cones.push(Cone::PositiveSemidefinite(c.order()));
                    for (j, v) in c.vertices().enumerate() {
                        rows.extend(c.vertices().take(j + 1).map(|u| start + index(u, v)));
                    }
                }
                blocks.push(Block {
                    start,
                    first,
                    cliques,
                });
            } else {
                rows.extend(start..end);
                cones.push(cone.clone());
            }
            start = end;
        }
        if blocks.is_empty() {
            return None;
        }

        let mut owner = vec![None; input.constraint_count()];
        let mut copies = Vec::new();
        for (i, &r) in rows.iter().enumerate() {
            if owner[r].is_some() {
                copies.push(i);
            } else {
                owner[r] = Some(i);
            }
        }

        // Sort the remapped original columns once. Each new column has
        // exactly two entries, +1 at its owner and −1 at the copy.
        let a = input.a();
        let mut permutation: Vec<_> = (0..a.values().len()).collect();
        let dest = |k: usize| owner[a.row_indices()[k]].unwrap();
        for range in a.column_pointers().windows(2) {
            permutation[range[0]..range[1]].sort_unstable_by_key(|&k| dest(k));
        }
        let mut indices: Vec<_> = permutation.iter().copied().map(dest).collect();
        let mut values: Vec<_> = permutation.iter().map(|&k| a.values()[k]).collect();
        let mut ptr = a.column_pointers().to_vec();
        for &copy in &copies {
            indices.extend([owner[rows[copy]].unwrap(), copy]);
            values.extend([1., -1.]);
            ptr.push(indices.len());
        }
        let n = input.variable_count() + copies.len();
        let a = CscMatrix::from_parts(rows.len(), n, ptr, indices, values);
        let p = input.p().map(|p| {
            let mut ptr = p.column_pointers().to_vec();
            ptr.resize(n + 1, p.values().len());
            CscMatrix::from_parts(n, n, ptr, p.row_indices().to_vec(), p.values().to_vec())
        });
        let b = rhs(&owner, input.b(), rows.len()).expect("initial support is covered");
        let mut c = input.c().to_vec();
        c.resize(n, 0.);
        let problem = Problem::from_validated(p, c, a, b, cones);
        Some(Self {
            problem,
            blocks,
            rows,
            owner,
            copies,
            permutation,
        })
    }

    /// Reuse both CSC patterns. The caller commits the staged data only
    /// after the new equilibration succeeds.
    pub fn updated(
        &self,
        input: &Problem,
        matrices_changed: bool,
    ) -> Result<Problem, ProblemError> {
        let b = rhs(&self.owner, input.b(), self.rows.len())?;
        let mut c = input.c().to_vec();
        c.resize(self.problem.variable_count(), 0.);
        let mut a = self.problem.a().clone();
        let mut p = self.problem.p().cloned();
        if matrices_changed {
            for (out, &k) in a.values_mut().iter_mut().zip(&self.permutation) {
                *out = input.a().values()[k];
            }
            if let (Some(out), Some(src)) = (&mut p, input.p()) {
                out.values_mut().copy_from_slice(src.values());
            }
        }
        Ok(Problem::from_validated(
            p,
            c,
            a,
            b,
            self.problem.cones().to_vec(),
        ))
    }
}

fn rhs(owner: &[Option<usize>], b: &[f64], rows: usize) -> Result<Vec<f64>, ProblemError> {
    let mut result = vec![0.; rows];
    for (&row, &value) in owner.iter().zip(b) {
        if let Some(i) = row {
            result[i] = value;
        } else if value != 0. {
            return Err(ProblemError::IncompatibleChordalUpdate);
        }
    }
    Ok(result)
}

#[cfg(test)]
mod tests;
