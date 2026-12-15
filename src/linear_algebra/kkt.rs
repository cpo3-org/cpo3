//! Matrix-free KKT operators, sparse assembly, and a regularized LDL preconditioner.

use crate::{
    CscMatrix, MatrixError, Problem,
    cone::ConeScaling,
    linear_solvers::{LinearAlgebraStats, LinearSystemError},
};
use faer::{
    Conj, MatMut, MatRef, Par, Side,
    dyn_stack::{MemBuffer, MemStack, StackReq},
    linalg::cholesky::ldlt::factor::LdltRegularization,
    matrix_free::{BiLinOp, BiPrecond, LinOp, Precond},
    reborrow::ReborrowMut,
    sparse::linalg::cholesky as sparse_cholesky,
};

use std::{
    ops::Range,
    sync::atomic::{AtomicUsize, Ordering},
};

/// Matrix-free K = [P + shift I, Aᵀ; A, -(H + shift I)], independent of its
/// factorization.
#[derive(Debug)]
pub(crate) struct KktOperator<'a> {
    problem: &'a Problem,
    shift: f64,
    dual: Option<DualBlock<'a>>,
}

/// The (2,2) block `-(H + shift I)`: `d = D + shift` on diagonal cone blocks
/// and the scaling itself on coupled ones.
#[derive(Debug)]
struct DualBlock<'a> {
    d: &'a [f64],
    scaling: &'a ConeScaling<'a>,
}

impl<'a> KktOperator<'a> {
    /// The unshifted operator [P, Aᵀ; A, 0].
    pub(crate) fn new(problem: &'a Problem) -> Self {
        Self {
            problem,
            shift: 0.0,
            dual: None,
        }
    }

    /// The shifted operator, with `d = D + shift` for the stored diagonal `D`
    /// of `scaling`.
    pub(crate) fn shifted(
        problem: &'a Problem,
        scaling: &'a ConeScaling<'a>,
        shift: f64,
        d: &'a [f64],
    ) -> Self {
        Self {
            problem,
            shift,
            dual: Some(DualBlock { d, scaling }),
        }
    }

    /// Subtract K * (x, y) from an existing accumulator.
    pub(crate) fn subtract(&self, point: (&[f64], &[f64]), out: &mut [f64]) {
        let (out_x, out_y) = out.split_at_mut(self.problem.variable_count());
        self.accumulate(point, [out_x], [out_y], |value, _| [-value]);
    }

    /// Overwrite out with rhs - K * point.
    pub(crate) fn residual(&self, rhs: &[f64], point: &[f64], out: &mut [f64]) {
        out.copy_from_slice(rhs);
        self.subtract(point.split_at(self.problem.variable_count()), out);
    }

    /// Compute the residual and its componentwise error denominator in one sparse pass.
    pub(crate) fn residual_and_denominator(
        &self,
        rhs: &[f64],
        point: &[f64],
        residual: &mut [f64],
        denominator: &mut [f64],
    ) {
        residual.copy_from_slice(rhs);
        for (out, rhs) in denominator.iter_mut().zip(rhs) {
            *out = rhs.abs();
        }
        let n = self.problem.variable_count();
        let (residual_x, residual_y) = residual.split_at_mut(n);
        let (denominator_x, denominator_y) = denominator.split_at_mut(n);
        self.accumulate(
            point.split_at(n),
            [residual_x, denominator_x],
            [residual_y, denominator_y],
            |value, magnitude| [-value, magnitude],
        );
    }

    fn product(&self, point: &[f64], out: &mut [f64]) {
        out.fill(0.0);
        let n = self.problem.variable_count();
        let (out_x, out_y) = out.split_at_mut(n);
        self.accumulate(point.split_at(n), [out_x], [out_y], |value, _| [value]);
    }

    /// Accumulate signed products, optionally collecting absolute products in
    /// the same pass. `map` receives each term and its normalization.
    /// The second output, when present, collects the row scales.
    fn accumulate<const N: usize>(
        &self,
        (x, y): (&[f64], &[f64]),
        mut out_x: [&mut [f64]; N],
        mut out_y: [&mut [f64]; N],
        map: impl Fn(f64, f64) -> [f64; N] + Copy,
    ) {
        let scalar = |value: f64| map(value, value.abs());
        if let Some(p) = self.problem.p() {
            super::symmetric_accumulate(p, x, out_x.each_mut().map(|out| &mut **out), scalar);
        }
        if self.shift != 0.0 {
            for (i, &x) in x.iter().enumerate() {
                for (out, value) in out_x.iter_mut().zip(scalar(self.shift * x)) {
                    out[i] += value;
                }
            }
        }
        super::constraint_accumulate(
            self.problem.a(),
            x,
            y,
            out_x,
            out_y.each_mut().map(|out| &mut **out),
            scalar,
        );
        if let Some(dual) = &self.dual {
            dual.scaling.visit_shifted_product(
                self.shift,
                dual.d,
                y,
                N == 2,
                |i, value, magnitude| {
                    for (out, value) in out_y.iter_mut().zip(map(value, magnitude)) {
                        out[i] += value;
                    }
                },
            );
        }
    }
}

impl LinOp<f64> for KktOperator<'_> {
    fn apply_scratch(&self, _: usize, _: Par) -> StackReq {
        StackReq::new::<f64>(2 * self.nrows())
    }

    fn nrows(&self) -> usize {
        self.problem.variable_count() + self.problem.constraint_count()
    }

    fn ncols(&self) -> usize {
        self.nrows()
    }

    fn apply(&self, mut out: MatMut<'_, f64>, rhs: MatRef<'_, f64>, _: Par, stack: &mut MemStack) {
        if let (Some(rhs), Some(mut out)) =
            (rhs.try_as_col_major(), out.rb_mut().try_as_col_major_mut())
        {
            for column in 0..rhs.ncols() {
                let output = out.rb_mut().col_mut(column).as_slice_mut();
                self.product(rhs.col(column).as_slice(), output);
            }
            return;
        }

        // Strided views require contiguous scratch for the sparse kernels.
        let size = self.nrows();
        let (mut input, stack) = stack.make_with::<f64>(size, |_| 0.0);
        let (mut product, _) = stack.make_with::<f64>(size, |_| 0.0);
        for column in 0..rhs.ncols() {
            for i in 0..size {
                input[i] = rhs[(i, column)];
            }
            self.product(&input, &mut product);
            for i in 0..size {
                out[(i, column)] = product[i];
            }
        }
    }

    fn conj_apply(
        &self,
        out: MatMut<'_, f64>,
        rhs: MatRef<'_, f64>,
        par: Par,
        stack: &mut MemStack,
    ) {
        self.apply(out, rhs, par, stack);
    }
}

impl BiLinOp<f64> for KktOperator<'_> {
    fn transpose_apply_scratch(&self, columns: usize, par: Par) -> StackReq {
        self.apply_scratch(columns, par)
    }

    fn transpose_apply(
        &self,
        out: MatMut<'_, f64>,
        rhs: MatRef<'_, f64>,
        par: Par,
        stack: &mut MemStack,
    ) {
        self.apply(out, rhs, par, stack);
    }

    fn adjoint_apply(
        &self,
        out: MatMut<'_, f64>,
        rhs: MatRef<'_, f64>,
        par: Par,
        stack: &mut MemStack,
    ) {
        self.apply(out, rhs, par, stack);
    }
}

/// Constraint rows whose (2,2) block stores entries off its diagonal.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum DualCoupling {
    /// Every pair of rows in the range, stored as the strict upper triangle
    /// of the block, column by column.
    Dense(Range<usize>),
    /// `rank` columns appended to the matrix, each holding an entry for
    /// every row in the range followed by its own diagonal.
    Expanded { rows: Range<usize>, rank: usize },
}

impl DualCoupling {
    fn expansion(&self) -> usize {
        match self {
            Self::Dense(_) => 0,
            Self::Expanded { rank, .. } => *rank,
        }
    }
}

/// Metadata shared by full and reduced KKT assembly for the entries that
/// change between factorizations.
pub(crate) struct KktLayout {
    /// Position in the matrix's value storage of every entry that changes
    /// between factorizations: each diagonal entry in column order, then the
    /// off-diagonal entries of each [`DualCoupling`] in its storage order.
    pub(crate) variable_positions: Vec<usize>,
    /// CSC slot of each A coefficient, or usize::MAX for an eliminated row.
    a_positions: Vec<usize>,
    /// Original diagonal of P, before shifts or Schur-complement updates.
    pub(crate) p_diagonal: Vec<f64>,
    /// Number of expansion rows appended after the constraint rows.
    pub(crate) expansion: usize,
}

impl KktLayout {
    /// Refresh P and A in the same storage order as `assemble_kkt_pattern`.
    pub(crate) fn refresh_coefficients(
        &mut self,
        problem: &Problem,
        mut write: impl FnMut(usize, f64),
    ) {
        if let Some(p) = problem.p() {
            // Each primal column contains the strict upper triangle of P,
            // followed by its (possibly inserted) diagonal.
            let mut slot = 0;
            for col in 0..problem.variable_count() {
                for at in p.column_pointers()[col]..p.column_pointers()[col + 1] {
                    if p.row_indices()[at] == col {
                        self.p_diagonal[col] = p.values()[at];
                    } else {
                        write(slot, p.values()[at]);
                        slot += 1;
                    }
                }
                debug_assert_eq!(slot, self.variable_positions[col]);
                slot += 1;
            }
        }
        for (&slot, &value) in self.a_positions.iter().zip(problem.a().values()) {
            if slot != usize::MAX {
                write(slot, value);
            }
        }
    }
}

/// Assemble [P, Aᵀ; A, 0] with every constraint row retained.
fn assemble_unshifted_kkt(problem: &Problem) -> Result<CscMatrix, MatrixError> {
    let kept_rows: Vec<_> = (0..problem.constraint_count()).collect();
    let (mut matrix, layout) = assemble_kkt_pattern(problem, &kept_rows, &[])?;
    for (column, value) in layout.p_diagonal.iter().enumerate() {
        matrix.values_mut()[layout.variable_positions[column]] = *value;
    }
    Ok(matrix)
}

/// Assemble fixed off-diagonal entries and zero-valued slots for the entries
/// listed in [`KktLayout::variable_positions`]. Constraint rows appear in
/// `kept_rows` order; indices must be distinct and in bounds. The rows of
/// every coupling must be kept, in increasing order.
pub(crate) fn assemble_kkt_pattern(
    problem: &Problem,
    kept_rows: &[usize],
    couplings: &[DualCoupling],
) -> Result<(CscMatrix, KktLayout), MatrixError> {
    let n = problem.variable_count();
    let m = kept_rows.len();
    let expansion = couplings.iter().map(DualCoupling::expansion).sum::<usize>();
    let dim = n
        .checked_add(m)
        .and_then(|dim| dim.checked_add(expansion))
        .ok_or(MatrixError::DimensionOverflow)?;
    // Every column has a diagonal. Count the remaining upper-triangle entries
    // before allocating CSC buffers, avoiding triplets and sorting temporaries.
    let mut pointers = vec![1usize; dim + 1];
    pointers[0] = 0;
    if let Some(p) = problem.p() {
        for column in 0..n {
            for at in p.column_pointers()[column]..p.column_pointers()[column + 1] {
                if p.row_indices()[at] != column {
                    pointers[column + 1] += 1;
                }
            }
        }
    }
    let mut reduced_rows = vec![usize::MAX; problem.constraint_count()];
    for (row, &source) in kept_rows.iter().enumerate() {
        reduced_rows[source] = n + row;
    }
    crate::linear_algebra::visit_entries(problem.a(), |source, _, _| {
        let column = reduced_rows[source];
        if column != usize::MAX {
            pointers[column + 1] += 1;
        }
    });
    let mut expansion_column = n + m;
    for coupling in couplings {
        match coupling {
            DualCoupling::Dense(block) => {
                debug_assert!(block.clone().all(|row| reduced_rows[row] != usize::MAX));
                debug_assert!(block.clone().is_sorted_by_key(|row| reduced_rows[row]));
                for (j, source) in block.clone().enumerate() {
                    pointers[reduced_rows[source] + 1] += j;
                }
            }
            DualCoupling::Expanded { rows: block, rank } => {
                debug_assert!(block.clone().all(|row| reduced_rows[row] != usize::MAX));
                for _ in 0..*rank {
                    pointers[expansion_column + 1] += block.len();
                    expansion_column += 1;
                }
            }
        }
    }
    for column in 0..dim {
        pointers[column + 1] = pointers[column + 1]
            .checked_add(pointers[column])
            .ok_or(MatrixError::DimensionOverflow)?;
    }
    let mut rows = vec![0; pointers[dim]];
    let mut values = vec![0.0; pointers[dim]];
    let mut next = pointers[..dim].to_vec();
    let mut variable_positions = vec![0; dim];
    let mut p_diagonal = vec![0.0; n];
    for column in 0..n {
        if let Some(p) = problem.p() {
            for at in p.column_pointers()[column]..p.column_pointers()[column + 1] {
                let row = p.row_indices()[at];
                let value = p.values()[at];
                if row == column {
                    p_diagonal[column] = value;
                } else {
                    rows[next[column]] = row;
                    values[next[column]] = value;
                    next[column] += 1;
                }
            }
        }
        rows[next[column]] = column;
        variable_positions[column] = next[column];
    }
    let mut a_positions = Vec::with_capacity(problem.a().values().len());
    // A is visited in primal-column order, so each column of A^T is sorted.
    crate::linear_algebra::visit_entries(problem.a(), |source, row, value| {
        let column = reduced_rows[source];
        if column != usize::MAX {
            a_positions.push(next[column]);
            rows[next[column]] = row;
            values[next[column]] = value;
            next[column] += 1;
        } else {
            a_positions.push(usize::MAX);
        }
    });
    // Coupling entries follow A^T (rows < n) and precede each diagonal.
    let mut push = |row: usize, column: usize, positions: &mut Vec<usize>| {
        rows[next[column]] = row;
        positions.push(next[column]);
        next[column] += 1;
    };
    let mut expansion_column = n + m;
    for coupling in couplings {
        match coupling {
            DualCoupling::Dense(block) => {
                for j in block.clone() {
                    for i in block.start..j {
                        push(reduced_rows[i], reduced_rows[j], &mut variable_positions);
                    }
                }
            }
            DualCoupling::Expanded { rows: block, rank } => {
                for _ in 0..*rank {
                    for i in block.clone() {
                        push(reduced_rows[i], expansion_column, &mut variable_positions);
                    }
                    expansion_column += 1;
                }
            }
        }
    }
    for column in n..dim {
        rows[next[column]] = column;
        variable_positions[column] = next[column];
    }
    let matrix = CscMatrix::new(dim, dim, pointers, rows, values)?;
    Ok((
        matrix,
        KktLayout {
            variable_positions,
            a_positions,
            p_diagonal,
            expansion,
        },
    ))
}

/// Symbolic LDL analysis and workspace for one equality KKT pattern.
pub(crate) struct KktAnalysis {
    symbolic: sparse_cholesky::SymbolicCholesky<usize>,
    signs: Vec<i8>,
    scratch: MemBuffer,
    parallelism: Par,
    numeric: Option<NumericFactors>,
}

struct NumericFactors {
    values: Vec<f64>,
}

impl KktAnalysis {
    /// Assemble the equality KKT matrix only when a numeric factorization is needed.
    pub(crate) fn prepare<'a>(
        slot: &'a mut Option<Self>,
        problem: &Problem,
        threads: usize,
        stats: &mut LinearAlgebraStats,
    ) -> Result<KktPreconditioner<'a>, LinearSystemError> {
        if let Some(Self {
            symbolic,
            numeric: Some(numeric),
            parallelism,
            ..
        }) = slot
        {
            return Ok(KktPreconditioner::new(symbolic, numeric, *parallelism));
        }
        let matrix = assemble_unshifted_kkt(problem)
            .map_err(|e| LinearSystemError::Factorization(e.to_string()))?;
        let analysis = match slot {
            Some(analysis) => analysis,
            None => {
                stats.symbolic_factorizations += 1;
                slot.insert(Self::analyze(&matrix, problem.variable_count(), threads)?)
            }
        };
        stats.factorizations += 1;
        analysis.factor(&matrix)
    }

    fn analyze(
        matrix: &CscMatrix,
        primal_size: usize,
        threads: usize,
    ) -> Result<Self, LinearSystemError> {
        let symbolic = sparse_cholesky::factorize_symbolic_cholesky(
            matrix.as_faer().symbolic(),
            Side::Upper,
            sparse_cholesky::SymmetricOrdering::Amd,
            Default::default(),
        )
        .map_err(|e| LinearSystemError::Factorization(format!("Faer LDL symbolic: {e:?}")))?;
        let parallelism = match symbolic.raw() {
            sparse_cholesky::SymbolicCholeskyRaw::Simplicial(_) => Par::Seq,
            sparse_cholesky::SymbolicCholeskyRaw::Supernodal(_) if threads == 1 => Par::Seq,
            sparse_cholesky::SymbolicCholeskyRaw::Supernodal(_) => Par::rayon(threads),
        };
        let signs: Vec<i8> = (0..matrix.rows())
            .map(|i| if i < primal_size { 1 } else { -1 })
            .collect();
        let scratch = MemBuffer::try_new(
            symbolic.factorize_numeric_ldlt_scratch::<f64>(parallelism, Default::default()),
        )
        .map_err(|_| {
            LinearSystemError::Factorization("Faer LDL workspace allocation failed".into())
        })?;
        Ok(Self {
            symbolic,
            signs,
            scratch,
            parallelism,
            numeric: None,
        })
    }

    pub(crate) fn invalidate(&mut self) {
        self.numeric = None;
    }

    fn factor(&mut self, matrix: &CscMatrix) -> Result<KktPreconditioner<'_>, LinearSystemError> {
        let mut values = vec![0.0; self.symbolic.len_val()];
        self.symbolic
            .factorize_numeric_ldlt(
                &mut values,
                matrix.as_faer(),
                Side::Upper,
                LdltRegularization {
                    dynamic_regularization_signs: Some(&self.signs),
                    dynamic_regularization_epsilon: 1e-12,
                    dynamic_regularization_delta: 1e-8,
                },
                self.parallelism,
                MemStack::new(&mut self.scratch),
                Default::default(),
            )
            .map_err(|e| LinearSystemError::Factorization(format!("Faer LDL numeric: {e:?}")))?;
        let numeric = self.numeric.insert(NumericFactors { values });
        Ok(KktPreconditioner::new(
            &self.symbolic,
            numeric,
            self.parallelism,
        ))
    }
}

/// Borrow a successfully factored symmetric system for one solve.
#[derive(Debug)]
pub(crate) struct KktPreconditioner<'a> {
    ldlt: sparse_cholesky::LdltRef<'a, usize, f64>,
    parallelism: Par,
    applications: AtomicUsize,
}

impl<'a> KktPreconditioner<'a> {
    fn new(
        symbolic: &'a sparse_cholesky::SymbolicCholesky<usize>,
        numeric: &'a NumericFactors,
        parallelism: Par,
    ) -> Self {
        Self {
            ldlt: sparse_cholesky::LdltRef::new(symbolic, &numeric.values),
            parallelism,
            applications: AtomicUsize::new(0),
        }
    }

    /// Apply the fixed inverse to a single right-hand side using caller-owned scratch.
    pub(crate) fn solve_in_place(&self, values: &mut [f64], stack: &mut MemStack) {
        let size = values.len();
        self.apply_in_place(
            MatMut::from_column_major_slice_mut(values, size, 1),
            self.parallelism,
            stack,
        );
    }

    pub(crate) fn parallelism(&self) -> Par {
        self.parallelism
    }

    /// Number of right-hand sides solved, including refinement and LSMR applications.
    pub(crate) fn applications(&self) -> usize {
        self.applications.load(Ordering::Relaxed)
    }
}

impl LinOp<f64> for KktPreconditioner<'_> {
    fn apply_scratch(&self, columns: usize, par: Par) -> StackReq {
        self.ldlt.solve_in_place_scratch::<f64>(columns, par)
    }

    fn nrows(&self) -> usize {
        self.ldlt.nrows()
    }

    fn ncols(&self) -> usize {
        self.nrows()
    }

    fn apply(
        &self,
        mut out: MatMut<'_, f64>,
        rhs: MatRef<'_, f64>,
        par: Par,
        stack: &mut MemStack,
    ) {
        out.copy_from(rhs);
        self.apply_in_place(out, par, stack);
    }

    fn conj_apply(
        &self,
        out: MatMut<'_, f64>,
        rhs: MatRef<'_, f64>,
        par: Par,
        stack: &mut MemStack,
    ) {
        self.apply(out, rhs, par, stack);
    }
}

impl BiLinOp<f64> for KktPreconditioner<'_> {
    fn transpose_apply_scratch(&self, columns: usize, par: Par) -> StackReq {
        self.apply_scratch(columns, par)
    }

    fn transpose_apply(
        &self,
        out: MatMut<'_, f64>,
        rhs: MatRef<'_, f64>,
        par: Par,
        stack: &mut MemStack,
    ) {
        self.apply(out, rhs, par, stack);
    }

    fn adjoint_apply(
        &self,
        out: MatMut<'_, f64>,
        rhs: MatRef<'_, f64>,
        par: Par,
        stack: &mut MemStack,
    ) {
        self.apply(out, rhs, par, stack);
    }
}

impl Precond<f64> for KktPreconditioner<'_> {
    fn apply_in_place_scratch(&self, columns: usize, par: Par) -> StackReq {
        self.apply_scratch(columns, par)
    }

    fn apply_in_place(&self, rhs: MatMut<'_, f64>, par: Par, stack: &mut MemStack) {
        self.applications.fetch_add(rhs.ncols(), Ordering::Relaxed);
        self.ldlt
            .solve_in_place_with_conj(Conj::No, rhs, par, stack);
    }

    fn conj_apply_in_place(&self, rhs: MatMut<'_, f64>, par: Par, stack: &mut MemStack) {
        self.apply_in_place(rhs, par, stack);
    }
}

impl BiPrecond<f64> for KktPreconditioner<'_> {
    fn transpose_apply_in_place_scratch(&self, columns: usize, par: Par) -> StackReq {
        self.apply_scratch(columns, par)
    }

    fn transpose_apply_in_place(&self, rhs: MatMut<'_, f64>, par: Par, stack: &mut MemStack) {
        self.apply_in_place(rhs, par, stack);
    }

    fn adjoint_apply_in_place(&self, rhs: MatMut<'_, f64>, par: Par, stack: &mut MemStack) {
        self.apply_in_place(rhs, par, stack);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Cone;
    use faer::Mat;

    #[test]
    fn failed_factorization_retains_only_symbolic_analysis() {
        let problem = |a| {
            Problem::new(
                Some(CscMatrix::identity(1).unwrap()),
                vec![0.0],
                crate::linear_algebra::test_matrix(1, 1, vec![a]).unwrap(),
                vec![2.0],
                vec![Cone::Zero(1)],
            )
            .unwrap()
        };
        let mut slot = None;
        let mut stats = LinearAlgebraStats::default();
        // The second LDL pivot overflows for this finite coefficient.
        assert!(KktAnalysis::prepare(&mut slot, &problem(1e200), 1, &mut stats).is_err());
        assert!(slot.as_ref().unwrap().numeric.is_none());

        let valid = problem(2.0);
        KktAnalysis::prepare(&mut slot, &valid, 1, &mut stats).unwrap();
        KktAnalysis::prepare(&mut slot, &valid, 1, &mut stats).unwrap();
        assert_eq!(stats.symbolic_factorizations, 1);
        assert_eq!(stats.factorizations, 2);
    }

    #[test]
    fn assembly_retains_selected_rows_and_diagonal_slots() {
        let p = CscMatrix::from_triplets(2, 2, vec![0, 0], vec![0, 1], vec![2.0, 1.0]).unwrap();
        let a =
            crate::linear_algebra::test_matrix(3, 2, vec![1.0, 2.0, 3.0, 0.0, 4.0, -1.0]).unwrap();
        let problem = Problem::from_upper_triangle(
            Some(p),
            vec![0.0; 2],
            a,
            vec![0.0; 3],
            vec![Cone::Zero(3)],
        )
        .unwrap();
        let (matrix, layout) = assemble_kkt_pattern(&problem, &[2, 0], &[]).unwrap();
        let expected = [
            [0.0, 1.0, 4.0, 1.0],
            [0.0, 0.0, -1.0, 2.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ];
        assert_eq!(layout.p_diagonal, [2.0, 0.0]);
        assert_eq!(matrix.rows(), 4);
        assert_eq!(layout.variable_positions.len(), 4);
        assert_eq!(layout.expansion, 0);
        for (column, &position) in layout.variable_positions.iter().enumerate() {
            assert!(
                (matrix.column_pointers()[column]..matrix.column_pointers()[column + 1])
                    .contains(&position)
            );
            assert_eq!(matrix.row_indices()[position], column);
            assert_eq!(matrix.values()[position], 0.0);
        }
        for (i, row) in expected.iter().enumerate() {
            for (j, &value) in row.iter().enumerate() {
                assert_eq!(matrix.get(i, j).unwrap_or(0.0), value);
            }
        }
    }

    #[test]
    fn shifted_products_and_residuals_match_dense_system() {
        for quadratic in [false, true] {
            let p = quadratic.then(|| {
                CscMatrix::from_triplets(2, 2, vec![0, 0, 1], vec![0, 1, 1], vec![2.0, -0.5, 3.0])
                    .unwrap()
            });
            let a =
                CscMatrix::from_triplets(1, 2, vec![0, 0], vec![0, 1], vec![1.0, -2.0]).unwrap();
            let problem =
                Problem::from_upper_triangle(p, vec![0.0; 2], a, vec![0.0], vec![Cone::Zero(1)])
                    .unwrap();
            let cone = crate::cone::CompositeCone::new(&problem).unwrap();
            let scaling = cone.identity_scaling();
            for shift in [0.0, 2.0] {
                for d in [0.0, 3.0] {
                    let diagonal = [d];
                    let operator = KktOperator::shifted(&problem, &scaling, shift, &diagonal);
                    let q = f64::from(quadratic);
                    let matrix = [
                        [2.0 * q + shift, -0.5 * q, 1.0],
                        [-0.5 * q, 3.0 * q + shift, -2.0],
                        [1.0, -2.0, -d],
                    ];
                    let point = [2.0, -3.0, 4.0];
                    let rhs = [-1.0, 5.0, 2.0];
                    let mut product = [f64::NAN; 3];
                    operator.apply(
                        MatMut::from_column_major_slice_mut(&mut product, 3, 1),
                        MatRef::from_column_major_slice(&point, 3, 1),
                        Par::Seq,
                        MemStack::new(&mut []),
                    );
                    let mut residual = [f64::NAN; 3];
                    operator.residual(&rhs, &point, &mut residual);
                    let mut fused = [f64::NAN; 3];
                    let mut denominator = [f64::NAN; 3];
                    operator.residual_and_denominator(&rhs, &point, &mut fused, &mut denominator);
                    for i in 0..3 {
                        let terms: [f64; 3] = std::array::from_fn(|j| matrix[i][j] * point[j]);
                        assert_eq!(product[i], terms.iter().sum::<f64>());
                        assert_eq!(residual[i], rhs[i] - product[i]);
                        assert_eq!(fused[i], residual[i]);
                        assert_eq!(
                            denominator[i],
                            rhs[i].abs() + terms.iter().map(|v| v.abs()).sum::<f64>()
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn mixed_cone_rows_use_the_magnitude_of_the_scaling_product() {
        let problem = Problem::new(
            None,
            vec![0.0],
            CscMatrix::from_triplets(4, 1, vec![], vec![], vec![]).unwrap(),
            vec![0.0; 4],
            vec![Cone::Zero(1), Cone::Nonnegative(1), Cone::SecondOrder(2)],
        )
        .unwrap();
        let cone = crate::cone::CompositeCone::new(&problem).unwrap();
        let s = [0.0, 3.0, 2.0, 0.0];
        let y = [1.0, 2.0, 2.0, 1.0];
        let scaling = cone.scaling(&s, &y).unwrap();
        let shift = 0.25;
        let d = scaling
            .kkt_diagonal()
            .iter()
            .map(|v| v + shift)
            .collect::<Vec<_>>();
        let operator = KktOperator::shifted(&problem, &scaling, shift, &d);
        let mut r = [0.0; 5];
        let mut scale = [0.0; 5];
        // H y = s, including a cancelling SOC tail. A termwise absolute
        // product would inflate the last denominator despite that cancellation.
        operator.residual_and_denominator(
            &[0.0; 5],
            &[0.0, 1.0, 2.0, 2.0, 1.0],
            &mut r,
            &mut scale,
        );
        for i in 0..4 {
            let expected = s[i] + shift * y[i];
            approx::assert_abs_diff_eq!(r[i + 1], expected, epsilon = 1e-14);
            approx::assert_abs_diff_eq!(scale[i + 1], expected, epsilon = 1e-14);
        }

        // With no shift the last row cancels exactly: -4/3 + 4/3.
        // Its scale retains a roundoff allowance, unlike the zero cone.
        let operator = KktOperator::shifted(&problem, &scaling, 0.0, scaling.kkt_diagonal());
        operator.residual_and_denominator(
            &[0.0; 5],
            &[0.0, 1.0, 2.0, 2.0, 1.0],
            &mut r,
            &mut scale,
        );
        assert_eq!(scale[1], 0.0);
        approx::assert_abs_diff_eq!(scale[4], f64::EPSILON.sqrt() * 8.0 / 3.0, epsilon = 1e-20);
    }

    #[test]
    fn assembled_triangle_and_matrix_free_products_match_kkt() {
        let p = CscMatrix::from_triplets(
            2,
            2,
            vec![0, 1, 0, 1],
            vec![0, 0, 1, 1],
            vec![2.0, 0.5, 0.5, 3.0],
        )
        .unwrap();
        let a = CscMatrix::from_triplets(
            2,
            2,
            vec![0, 1, 0, 1],
            vec![0, 0, 1, 1],
            vec![1.0, -3.0, -2.0, 4.0],
        )
        .unwrap();
        let problem =
            Problem::new(Some(p), vec![0.0; 2], a, vec![0.0; 2], vec![Cone::Zero(2)]).unwrap();
        let expected = [
            [2.0, 0.5, 1.0, -3.0],
            [0.5, 3.0, -2.0, 4.0],
            [1.0, -2.0, 0.0, 0.0],
            [-3.0, 4.0, 0.0, 0.0],
        ];
        let triangle = assemble_unshifted_kkt(&problem).unwrap();
        for (i, row) in expected.iter().enumerate() {
            for (j, value) in row.iter().enumerate().skip(i) {
                assert_eq!(triangle.get(i, j).unwrap_or(0.0), *value);
            }
        }
        let operator = KktOperator::new(&problem);
        // Exercise contiguous and strided inputs/outputs, including transpose application.
        let rhs = Mat::from_fn(4, 2, |i, j| (1 + i + 4 * j) as f64);
        let rhs_transposed = rhs.transpose().to_owned();
        for strided_input in [false, true] {
            for strided_output in [false, true] {
                for transpose in [false, true] {
                    let input = if strided_input {
                        rhs_transposed.as_ref().transpose()
                    } else {
                        rhs.as_ref()
                    };
                    let mut storage = if strided_output {
                        Mat::full(2, 4, f64::NAN)
                    } else {
                        Mat::full(4, 2, f64::NAN)
                    };
                    let mut output = if strided_output {
                        storage.as_mut().transpose_mut()
                    } else {
                        storage.as_mut()
                    };
                    // The contiguous path must not need any scratch storage.
                    let scratch = if strided_input || strided_output {
                        operator.apply_scratch(2, Par::Seq)
                    } else {
                        StackReq::EMPTY
                    };
                    let mut buffer = MemBuffer::new(scratch);
                    if transpose {
                        operator.transpose_apply(
                            output.rb_mut(),
                            input,
                            Par::Seq,
                            MemStack::new(&mut buffer),
                        );
                    } else {
                        operator.apply(
                            output.rb_mut(),
                            input,
                            Par::Seq,
                            MemStack::new(&mut buffer),
                        );
                    }
                    for i in 0..4 {
                        for j in 0..2 {
                            let value: f64 = (0..4).map(|k| expected[i][k] * rhs[(k, j)]).sum();
                            assert!((output[(i, j)] - value).abs() < 1e-12);
                        }
                    }
                }
            }
        }
        let point = [1.0, 2.0, 3.0, 4.0];
        let rhs = [5.0, 6.0, 7.0, 8.0];
        let mut residual = [f64::NAN; 4];
        operator.residual(&rhs, &point, &mut residual);
        for i in 0..4 {
            let value = rhs[i] - (0..4).map(|j| expected[i][j] * point[j]).sum::<f64>();
            assert_eq!(residual[i], value);
        }
    }
}
