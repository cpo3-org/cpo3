use faer::sparse::{SparseColMatRef, SymbolicSparseColMat};
use std::sync::Arc;

/// Errors validating sparse matrix dimensions, indices and coefficients.
#[derive(Clone, Debug, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum MatrixError {
    #[error("matrix dimensions overflow addressable memory")]
    DimensionOverflow,
    #[error("matrix values must all be finite")]
    NonFiniteValue,
    #[error("CSC column pointers must have length ncols + 1")]
    InvalidColumnPointerCount,
    #[error("CSC column pointers must begin at zero and be nondecreasing")]
    InvalidColumnPointers,
    #[error("CSC index and value arrays must have equal lengths")]
    MismatchedSparseArrays,
    #[error("CSC row index {row} is out of bounds for a matrix with {rows} rows")]
    RowIndexOutOfBounds { row: usize, rows: usize },
    #[error("CSC row indices must be strictly increasing within each column")]
    UnsortedRowIndices,
    #[error("triplet row, column, and value arrays must have equal lengths")]
    MismatchedTripletArrays,
    #[error("triplet column index {column} is out of bounds for {columns} columns")]
    ColumnIndexOutOfBounds { column: usize, columns: usize },
}

fn check_dims(rows: usize, columns: usize) -> Result<(), MatrixError> {
    if rows > isize::MAX as usize || columns >= isize::MAX as usize / size_of::<usize>() {
        return Err(MatrixError::DimensionOverflow);
    }
    Ok(())
}

/// Clones share the immutable CSC pattern and copy values only on mutation.
#[derive(Clone, Debug)]
pub struct CscMatrix {
    pattern: Arc<SymbolicSparseColMat<usize>>,
    values: Arc<Vec<f64>>,
}

impl PartialEq for CscMatrix {
    fn eq(&self, other: &Self) -> bool {
        self.matches_pattern(other) && self.values() == other.values()
    }
}

impl CscMatrix {
    /// Adopt internally constructed or already validated CSC buffers.
    pub(crate) fn from_parts(
        rows: usize,
        columns: usize,
        pointers: Vec<usize>,
        indices: Vec<usize>,
        values: Vec<f64>,
    ) -> Self {
        let symbolic = SymbolicSparseColMat::new_checked(rows, columns, pointers, None, indices);
        assert_eq!(symbolic.row_idx().len(), values.len());
        Self {
            pattern: Arc::new(symbolic),
            values: Arc::new(values),
        }
    }

    /// Validate and adopt zero-based CSC buffers with sorted, unique rows per column.
    pub fn new(
        rows: usize,
        columns: usize,
        pointers: Vec<usize>,
        indices: Vec<usize>,
        values: Vec<f64>,
    ) -> Result<Self, MatrixError> {
        check_dims(rows, columns)?;
        if pointers.len() != columns + 1 {
            return Err(MatrixError::InvalidColumnPointerCount);
        }
        if indices.len() != values.len() {
            return Err(MatrixError::MismatchedSparseArrays);
        }
        if pointers[0] != 0 || pointers[columns] != values.len() || !pointers.is_sorted() {
            return Err(MatrixError::InvalidColumnPointers);
        }
        if !values.iter().all(|v| v.is_finite()) {
            return Err(MatrixError::NonFiniteValue);
        }
        for range in pointers.windows(2) {
            let column = &indices[range[0]..range[1]];
            if let Some(&row) = column.iter().find(|&&i| i >= rows) {
                return Err(MatrixError::RowIndexOutOfBounds { row, rows });
            }
            if !column.is_sorted_by(|i, j| i < j) {
                return Err(MatrixError::UnsortedRowIndices);
            }
        }
        Ok(Self::from_parts(rows, columns, pointers, indices, values))
    }

    /// Sum duplicate entries and discard exact zeros. Use new to preserve stored zeros.
    pub fn from_triplets(
        rows: usize,
        columns: usize,
        row_indices: Vec<usize>,
        column_indices: Vec<usize>,
        values: Vec<f64>,
    ) -> Result<Self, MatrixError> {
        check_dims(rows, columns)?;
        if row_indices.len() != values.len() || column_indices.len() != values.len() {
            return Err(MatrixError::MismatchedTripletArrays);
        }
        let mut entries: Vec<_> = column_indices
            .into_iter()
            .zip(row_indices)
            .zip(values)
            .collect();
        entries.sort_unstable_by_key(|&(pos, _)| pos);
        let mut pointers = vec![0; columns + 1];
        let mut indices = Vec::with_capacity(entries.len());
        let mut values = Vec::with_capacity(entries.len());
        for group in entries.chunk_by(|a, b| a.0 == b.0) {
            let (column, row) = group[0].0;
            if row >= rows {
                return Err(MatrixError::RowIndexOutOfBounds { row, rows });
            }
            if column >= columns {
                return Err(MatrixError::ColumnIndexOutOfBounds { column, columns });
            }
            let value: f64 = group.iter().map(|e| e.1).sum();
            if !value.is_finite() {
                return Err(MatrixError::NonFiniteValue);
            }
            if value != 0. {
                pointers[column + 1] += 1;
                indices.push(row);
                values.push(value);
            }
        }
        for j in 0..columns {
            pointers[j + 1] += pointers[j];
        }
        Ok(Self::from_parts(rows, columns, pointers, indices, values))
    }

    pub fn identity(size: usize) -> Result<Self, MatrixError> {
        check_dims(size, size)?;
        Ok(Self::from_parts(
            size,
            size,
            (0..=size).collect(),
            (0..size).collect(),
            vec![1.; size],
        ))
    }

    pub fn zeros(rows: usize, columns: usize) -> Result<Self, MatrixError> {
        check_dims(rows, columns)?;
        Ok(Self::from_parts(
            rows,
            columns,
            vec![0; columns + 1],
            vec![],
            vec![],
        ))
    }

    pub(crate) fn matches_pattern(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.pattern, &other.pattern)
            || (self.rows() == other.rows()
                && self.columns() == other.columns()
                && self.column_pointers() == other.column_pointers()
                && self.row_indices() == other.row_indices())
    }

    pub fn rows(&self) -> usize {
        self.pattern.nrows()
    }
    pub fn columns(&self) -> usize {
        self.pattern.ncols()
    }
    pub fn column_pointers(&self) -> &[usize] {
        self.pattern.col_ptr()
    }
    pub fn row_indices(&self) -> &[usize] {
        self.pattern.row_idx()
    }
    pub fn values(&self) -> &[f64] {
        &self.values
    }
    pub fn values_mut(&mut self) -> &mut [f64] {
        Arc::make_mut(&mut self.values).as_mut_slice()
    }
    pub fn get(&self, row: usize, column: usize) -> Option<f64> {
        if column >= self.columns() {
            return None;
        }
        let start = self.column_pointers()[column];
        let end = self.column_pointers()[column + 1];
        let at = self.row_indices()[start..end].binary_search(&row).ok()?;
        Some(self.values[start + at])
    }

    pub(crate) fn column(&self, j: usize) -> impl Iterator<Item = (usize, f64)> + '_ {
        let range = self.column_pointers()[j]..self.column_pointers()[j + 1];
        self.row_indices()[range.clone()]
            .iter()
            .copied()
            .zip(self.values[range].iter().copied())
    }

    /// Compare each column to the matching row in a single scan of sorted indices.
    pub fn is_symmetric(&self) -> bool {
        if self.rows() != self.columns() {
            return false;
        }
        let mut cursor = self.column_pointers()[..self.columns()].to_vec();
        for j in 0..self.columns() {
            for (i, v) in self.column(j) {
                let k = &mut cursor[i];
                let end = self.column_pointers()[i + 1];
                while *k < end && self.row_indices()[*k] < j {
                    *k += 1;
                }
                let w = if *k < end && self.row_indices()[*k] == j {
                    self.values[*k]
                } else {
                    0.
                };
                if (v - w).abs() > 1e-12 * (1. + v.abs().max(w.abs())) {
                    return false;
                }
            }
        }
        true
    }

    pub fn into_parts(self) -> (Vec<usize>, Vec<usize>, Vec<f64>) {
        let symbolic = Arc::unwrap_or_clone(self.pattern);
        let (_, _, pointers, _, indices) = symbolic.into_parts();
        (pointers, indices, Arc::unwrap_or_clone(self.values))
    }

    pub(crate) fn as_faer(&self) -> SparseColMatRef<'_, usize, f64> {
        SparseColMatRef::new(self.pattern.as_ref().as_ref(), &self.values)
    }

    /// Replace values without duplicating validated column pointers and indices.
    /// Panics if the value count changes; callers handle numerical validation.
    pub(crate) fn with_values(&self, values: Vec<f64>) -> Self {
        assert_eq!(values.len(), self.values.len());
        Self {
            pattern: Arc::clone(&self.pattern),
            values: Arc::new(values),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cloned_values_are_shared_until_mutation() {
        let a = CscMatrix::identity(2).unwrap();
        let mut b = a.clone();
        assert_eq!(a.values().as_ptr(), b.values().as_ptr());
        b.values_mut()[0] = 2.0;
        assert_eq!(a.values(), &[1.0, 1.0]);
        assert_eq!(b.values(), &[2.0, 1.0]);
        assert_eq!(a.row_indices().as_ptr(), b.row_indices().as_ptr());
    }

    #[test]
    fn triplets_merge_duplicates_and_drop_cancellations() {
        let a = CscMatrix::from_triplets(
            3,
            4,
            vec![1, 0, 2, 0, 1],
            vec![2, 0, 2, 0, 2],
            vec![1., 2., 3., -2., 4.],
        )
        .unwrap();
        assert_eq!(a.column_pointers(), &[0, 0, 0, 2, 2]);
        assert_eq!(a.row_indices(), &[1, 2]);
        assert_eq!(a.values(), &[5., 3.]);
        assert_eq!(
            CscMatrix::from_triplets(1, 1, vec![0, 0], vec![0, 0], vec![f64::MAX; 2],),
            Err(MatrixError::NonFiniteValue)
        );
    }

    #[test]
    fn validate_csc_before_constructing_the_symbolic_matrix() {
        let matrix = |p, i, v| CscMatrix::new(2, 1, p, i, v);
        assert_eq!(
            matrix(vec![1, 1], vec![0], vec![2.]),
            Err(MatrixError::InvalidColumnPointers)
        );
        assert_eq!(
            matrix(vec![0, 2], vec![0], vec![1.]),
            Err(MatrixError::InvalidColumnPointers)
        );
        assert_eq!(
            matrix(vec![0, 2], vec![1, 1], vec![1., 2.]),
            Err(MatrixError::UnsortedRowIndices)
        );
        assert_eq!(
            matrix(vec![0, 1], vec![2], vec![1.]),
            Err(MatrixError::RowIndexOutOfBounds { row: 2, rows: 2 })
        );
        assert_eq!(
            matrix(vec![0, 1], vec![0], vec![f64::NAN]),
            Err(MatrixError::NonFiniteValue)
        );
        let a = matrix(vec![0, 1], vec![0], vec![0.]).unwrap();
        assert_eq!(a.get(0, 0), Some(0.0));
        assert_eq!(a.get(1, 0), None);
    }
}
