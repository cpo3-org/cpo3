use faer::sparse::{SparseColMatRef, SymbolicSparseColMat};
use presolve::matrix::{CscMatrix as NativeMatrix, CscMatrixRef, MatrixError};
use std::sync::Arc;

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
    /// Adopt CSC buffers, checking the pattern once before faer uses it.
    pub fn from_parts(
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

    pub fn new(
        rows: usize,
        columns: usize,
        pointers: Vec<usize>,
        indices: Vec<usize>,
        values: Vec<f64>,
    ) -> Result<Self, MatrixError> {
        check_dims(rows, columns)?;
        NativeMatrix::new(rows, columns, pointers, indices, values).map(Self::from_native)
    }

    pub fn from_triplets(
        rows: usize,
        columns: usize,
        row_indices: Vec<usize>,
        column_indices: Vec<usize>,
        values: Vec<f64>,
    ) -> Result<Self, MatrixError> {
        check_dims(rows, columns)?;
        NativeMatrix::from_triplets(rows, columns, row_indices, column_indices, values)
            .map(Self::from_native)
    }

    pub fn identity(size: usize) -> Result<Self, MatrixError> {
        check_dims(size, size)?;
        NativeMatrix::identity(size).map(Self::from_native)
    }

    pub fn zeros(rows: usize, columns: usize) -> Result<Self, MatrixError> {
        check_dims(rows, columns)?;
        NativeMatrix::zeros(rows, columns).map(Self::from_native)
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
        self.as_ref().get(row, column)
    }

    pub fn as_ref(&self) -> CscMatrixRef<'_> {
        CscMatrixRef::from_parts(
            self.rows(),
            self.columns(),
            self.column_pointers(),
            self.row_indices(),
            self.values(),
        )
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

    pub(crate) fn from_native(matrix: NativeMatrix) -> Self {
        let (rows, columns) = (matrix.rows(), matrix.columns());
        let (pointers, indices, values) = matrix.into_parts();
        Self::from_parts(rows, columns, pointers, indices, values)
    }

    pub(crate) fn into_native(self) -> NativeMatrix {
        let (rows, columns) = (self.rows(), self.columns());
        let (pointers, indices, values) = self.into_parts();
        NativeMatrix::from_parts(rows, columns, pointers, indices, values)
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
