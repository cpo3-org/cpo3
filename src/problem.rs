use crate::{Cone, CscMatrix};
use thiserror::Error;

/// Errors detected while validating problem data.
#[derive(Clone, Debug, Error, PartialEq)]
#[non_exhaustive]
pub enum ProblemError {
    #[error("P must be square with one row and column per element of c")]
    InvalidQuadraticShape,
    #[error("A must have one column per element of c")]
    InvalidConstraintColumnCount,
    #[error("A must have one row per element of b")]
    InvalidConstraintRowCount,
    #[error("problem matrices must contain only finite values")]
    NonFiniteMatrix,
    #[error("problem vectors must contain only finite values")]
    NonFiniteVector,
    #[error("P must be symmetric")]
    NonsymmetricQuadraticMatrix,
    #[error("cone dimensions must be strictly positive")]
    EmptyCone,
    #[error("a second-order cone must have dimension at least two")]
    InvalidSecondOrderCone,
    #[error("a rotated second-order cone must have dimension at least three")]
    InvalidRotatedSecondOrderCone,
    #[error("cone dimensions sum to {actual}, but A and b have {expected} rows")]
    ConeDimensionMismatch { expected: usize, actual: usize },
    #[error("{0} must have the same length as the original vector")]
    LengthMismatch(&'static str),
    /// Updating this matrix would require a new solver.
    #[error("{0} must have the same sparsity pattern as the original matrix")]
    PatternMismatch(&'static str),
    #[error(
        "b is incompatible with the existing chordal decomposition. Construct a new Solver to change the PSD sparsity pattern"
    )]
    IncompatibleChordalUpdate,
}

/// Replacement data in original coordinates. Omitted fields stay unchanged.
/// Matrices must retain their CSC pattern, including explicitly stored zeros.
/// Supply the full symmetric quadratic matrix as in [`Problem::new`].
#[derive(Default, Debug)]
pub struct Update {
    pub p: Option<CscMatrix>,
    pub c: Option<Vec<f64>>,
    pub a: Option<CscMatrix>,
    pub b: Option<Vec<f64>>,
}

/// Validated, Rust-owned conic quadratic problem data.
#[derive(Clone, Debug)]
pub struct Problem {
    p: Option<CscMatrix>,
    c: Vec<f64>,
    a: CscMatrix,
    b: Vec<f64>,
    cones: Vec<Cone>,
}

impl Problem {
    /// Construct from validated data with upper-triangular P, without rechecking it.
    pub(crate) fn from_validated(
        p: Option<CscMatrix>,
        c: Vec<f64>,
        a: CscMatrix,
        b: Vec<f64>,
        cones: Vec<Cone>,
    ) -> Self {
        Self { p, c, a, b, cones }
    }

    /// Construct from a full symmetric `P`, retaining only its upper triangle.
    pub fn new(
        p: Option<CscMatrix>,
        c: Vec<f64>,
        a: CscMatrix,
        b: Vec<f64>,
        cones: Vec<Cone>,
    ) -> Result<Self, ProblemError> {
        let mut problem = Self { p, c, a, b, cones };
        problem.validate()?;
        if let Some(p) = &problem.p {
            validate_symmetry(p)?;
        }
        problem.p = problem.p.map(crate::linear_algebra::take_upper_triangle);
        Ok(problem)
    }

    /// Construct from upper-triangular P, validating data without a symmetry check.
    #[cfg(any(feature = "io", test))]
    pub(crate) fn from_upper_triangle(
        p: Option<CscMatrix>,
        c: Vec<f64>,
        a: CscMatrix,
        b: Vec<f64>,
        cones: Vec<Cone>,
    ) -> Result<Self, ProblemError> {
        let problem = Self { p, c, a, b, cones };
        problem.validate()?;
        Ok(problem)
    }

    fn validate(&self) -> Result<(), ProblemError> {
        let variable_count = self.c.len();
        if let Some(p) = &self.p
            && (p.rows() != variable_count || p.columns() != variable_count)
        {
            return Err(ProblemError::InvalidQuadraticShape);
        }
        if self.a.columns() != variable_count {
            return Err(ProblemError::InvalidConstraintColumnCount);
        }
        if self.a.rows() != self.b.len() {
            return Err(ProblemError::InvalidConstraintRowCount);
        }
        if self.a.values().iter().any(|value| !value.is_finite())
            || self
                .p
                .as_ref()
                .is_some_and(|p| p.values().iter().any(|value| !value.is_finite()))
        {
            return Err(ProblemError::NonFiniteMatrix);
        }
        if !self.c.iter().chain(&self.b).all(|value| value.is_finite()) {
            return Err(ProblemError::NonFiniteVector);
        }
        let mut cone_dim = 0usize;
        for cone in &self.cones {
            let dim = cone.vector_dim();
            if dim == 0 {
                return Err(ProblemError::EmptyCone);
            }
            if matches!(cone, Cone::SecondOrder(1)) {
                return Err(ProblemError::InvalidSecondOrderCone);
            }
            if matches!(cone, Cone::RotatedSecondOrder(1 | 2)) {
                return Err(ProblemError::InvalidRotatedSecondOrderCone);
            }
            cone_dim = cone_dim.strict_add(dim);
        }
        if cone_dim != self.b.len() {
            return Err(ProblemError::ConeDimensionMismatch {
                expected: self.b.len(),
                actual: cone_dim,
            });
        }

        Ok(())
    }

    /// Stage validated changes without copying the unchanged sparse matrices.
    pub(crate) fn updated(&self, mut update: Update) -> Result<Self, ProblemError> {
        for (name, new, old) in [("b", &update.b, &self.b), ("c", &update.c, &self.c)] {
            let Some(values) = new else { continue };
            if values.len() != old.len() {
                return Err(ProblemError::LengthMismatch(name));
            }
            if !values.iter().all(|v| v.is_finite()) {
                return Err(ProblemError::NonFiniteVector);
            }
        }
        if let Some(p) = update.p.take() {
            if p.rows() != self.c.len() || p.columns() != self.c.len() {
                return Err(ProblemError::InvalidQuadraticShape);
            }
            if !p.values().iter().all(|v| v.is_finite()) {
                return Err(ProblemError::NonFiniteMatrix);
            }
            validate_symmetry(&p)?;
            let upper = crate::linear_algebra::take_upper_triangle(p);
            if !self
                .p
                .as_ref()
                .is_some_and(|old| upper.matches_pattern(old))
            {
                return Err(ProblemError::PatternMismatch("P"));
            }
            update.p = Some(upper);
        }
        if let Some(a) = &update.a {
            if a.columns() != self.c.len() {
                return Err(ProblemError::InvalidConstraintColumnCount);
            }
            if a.rows() != self.b.len() {
                return Err(ProblemError::InvalidConstraintRowCount);
            }
            if !a.values().iter().all(|v| v.is_finite()) {
                return Err(ProblemError::NonFiniteMatrix);
            }
            if !a.matches_pattern(&self.a) {
                return Err(ProblemError::PatternMismatch("A"));
            }
        }
        Ok(Self {
            p: update.p.or_else(|| self.p.clone()),
            c: update.c.unwrap_or_else(|| self.c.clone()),
            a: update.a.unwrap_or_else(|| self.a.clone()),
            b: update.b.unwrap_or_else(|| self.b.clone()),
            cones: self.cones.clone(),
        })
    }

    /// Upper triangle of the symmetric quadratic matrix, including its diagonal.
    pub fn p(&self) -> Option<&CscMatrix> {
        self.p.as_ref()
    }

    pub fn c(&self) -> &[f64] {
        &self.c
    }

    pub fn a(&self) -> &CscMatrix {
        &self.a
    }

    pub fn b(&self) -> &[f64] {
        &self.b
    }

    pub fn cones(&self) -> &[Cone] {
        &self.cones
    }

    pub fn variable_count(&self) -> usize {
        self.c.len()
    }

    pub fn constraint_count(&self) -> usize {
        self.b.len()
    }

    pub fn dims(&self) -> (usize, usize) {
        (self.b.len(), self.c.len())
    }
}

fn validate_symmetry(matrix: &CscMatrix) -> Result<(), ProblemError> {
    let view = matrix.as_ref();
    if view.is_symmetric() {
        Ok(())
    } else {
        Err(ProblemError::NonsymmetricQuadraticMatrix)
    }
}

impl Problem {
    /// Multiply the quadratic matrix, returning None for a linear program.
    pub(crate) fn p_mul_opt(&self, vector: &[f64]) -> Option<Vec<f64>> {
        self.p().map(|p| {
            let mut product = Vec::new();
            crate::linear_algebra::symmetric_mul_into(p, vector, &mut product);
            product
        })
    }

    pub(crate) fn p_mul(&self, vector: &[f64]) -> Vec<f64> {
        self.p_mul_opt(vector)
            .unwrap_or_else(|| vec![0.0; self.variable_count()])
    }
}

impl From<Problem> for ::presolve::Problem {
    fn from(p: Problem) -> Self {
        let (rows, cones) = crate::presolve::domains(&p.b, &p.cones);
        ::presolve::Problem {
            p: p.p.map(CscMatrix::into_native),
            c: p.c,
            c0: 0.,
            a: p.a.into_native(),
            rows,
            variable_bounds: vec![],
            cones,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_same_shape_sparsity_changes_report_pattern_mismatch() {
        let problem = Problem::new(
            None,
            vec![1.0],
            CscMatrix::identity(1).unwrap(),
            vec![1.0],
            vec![Cone::Nonnegative(1)],
        )
        .unwrap();
        let replace_a = |a| {
            problem.updated(Update {
                a: Some(a),
                ..Update::default()
            })
        };
        assert_eq!(
            replace_a(CscMatrix::zeros(1, 2).unwrap()).unwrap_err(),
            ProblemError::InvalidConstraintColumnCount
        );
        assert!(matches!(
            replace_a(CscMatrix::zeros(1, 1).unwrap()),
            Err(ProblemError::PatternMismatch("A"))
        ));
    }

    #[test]
    fn owned_conversion_moves_cpo3_matrix_and_vector_buffers() {
        let p =
            CscMatrix::new(2, 2, vec![0, 2, 4], vec![0, 1, 0, 1], vec![2., 1., 1., 3.]).unwrap();
        let problem = Problem::new(
            Some(p),
            vec![1., 2.],
            CscMatrix::identity(2).unwrap(),
            vec![3., 4.],
            vec![Cone::Nonnegative(2)],
        )
        .unwrap();
        let a = problem.a().values().as_ptr();
        let c = problem.c().as_ptr();
        let p = problem.p().unwrap().values().as_ptr();
        let native: ::presolve::Problem = problem.into();
        assert_eq!(native.a.values().as_ptr(), a);
        assert_eq!(native.c.as_ptr(), c);
        assert_eq!(native.p.as_ref().unwrap().values().as_ptr(), p);
        assert_eq!(native.p.unwrap().values(), [2., 1., 3.]);
    }
}
