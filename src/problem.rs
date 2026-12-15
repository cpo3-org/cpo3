use crate::{Cone, CscMatrix};
use thiserror::Error;

/// Errors detected while validating problem data.
#[derive(Clone, Debug, Error, PartialEq)]
#[non_exhaustive]
pub enum ProblemError {
    #[error("{field} must be {expected}, got {actual}")]
    DimensionMismatch {
        field: &'static str,
        expected: usize,
        actual: usize,
    },
    #[error("{0} must contain only finite values")]
    NonFinite(&'static str),
    #[error("P must be symmetric")]
    NonsymmetricQuadraticMatrix,
    /// The index is the zero-based position in the list of cones.
    #[error("invalid cone at index {index}: {reason}")]
    InvalidCone { index: usize, reason: &'static str },
    /// Updating this matrix would require a new solver.
    #[error("{0} must have the same sparsity pattern as the original matrix")]
    PatternMismatch(&'static str),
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
        if let Some(p) = &self.p {
            validate_p(p, self.c.len())?;
        }
        validate_a(&self.a, self.b.len(), self.c.len())?;
        validate_finite("c", &self.c)?;
        validate_finite("b", &self.b)?;
        let mut cone_dim = 0usize;
        for (index, cone) in self.cones.iter().enumerate() {
            let dim = cone.vector_dim();
            if dim == 0 {
                return Err(ProblemError::InvalidCone {
                    index,
                    reason: "cone dimensions must be strictly positive",
                });
            }
            if matches!(cone, Cone::SecondOrder(1)) {
                return Err(ProblemError::InvalidCone {
                    index,
                    reason: "a second-order cone must have dimension at least two",
                });
            }
            cone_dim = cone_dim.strict_add(dim);
        }
        validate_dimension("sum of cone dimensions", self.b.len(), cone_dim)
    }

    /// Stage validated changes without copying the unchanged sparse matrices.
    pub(crate) fn updated(&self, mut update: Update) -> Result<Self, ProblemError> {
        if let Some(b) = &update.b {
            validate_dimension("length of b", self.b.len(), b.len())?;
            validate_finite("b", b)?;
        }
        if let Some(c) = &update.c {
            validate_dimension("length of c", self.c.len(), c.len())?;
            validate_finite("c", c)?;
        }
        if let Some(p) = update.p.take() {
            validate_p(&p, self.c.len())?;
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
            validate_a(a, self.b.len(), self.c.len())?;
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

fn validate_dimension(
    field: &'static str,
    expected: usize,
    actual: usize,
) -> Result<(), ProblemError> {
    if actual != expected {
        return Err(ProblemError::DimensionMismatch {
            field,
            expected,
            actual,
        });
    }
    Ok(())
}

fn validate_finite(name: &'static str, values: &[f64]) -> Result<(), ProblemError> {
    if !values.iter().all(|x| x.is_finite()) {
        return Err(ProblemError::NonFinite(name));
    }
    Ok(())
}

fn validate_p(p: &CscMatrix, n: usize) -> Result<(), ProblemError> {
    validate_dimension("number of rows in P", n, p.rows())?;
    validate_dimension("number of columns in P", n, p.columns())?;
    validate_finite("P", p.values())
}

fn validate_a(a: &CscMatrix, m: usize, n: usize) -> Result<(), ProblemError> {
    validate_dimension("number of columns in A", n, a.columns())?;
    validate_dimension("number of rows in A", m, a.rows())?;
    validate_finite("A", a.values())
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
    fn invalid_cone_identifies_the_block() {
        for cone in [Cone::Zero(0), Cone::SecondOrder(1)] {
            let result = Problem::new(
                None,
                vec![1.0],
                CscMatrix::identity(1).unwrap(),
                vec![1.0],
                vec![Cone::Nonnegative(1), cone],
            );
            assert!(matches!(
                result,
                Err(ProblemError::InvalidCone { index: 1, .. })
            ));
        }
    }

    #[test]
    fn quadratic_validation_distinguishes_nonfinite_and_asymmetric_data() {
        let problem = |p| {
            Problem::new(
                Some(p),
                vec![1.0; 2],
                CscMatrix::identity(2).unwrap(),
                vec![1.0; 2],
                vec![Cone::Nonnegative(2)],
            )
        };
        let mut p = CscMatrix::new(2, 2, vec![0, 0, 1], vec![0], vec![1.0]).unwrap();
        assert_eq!(
            problem(p.clone()).unwrap_err(),
            ProblemError::NonsymmetricQuadraticMatrix
        );
        p.values_mut()[0] = f64::NAN;
        assert_eq!(problem(p).unwrap_err(), ProblemError::NonFinite("P"));
    }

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
            ProblemError::DimensionMismatch {
                field: "number of columns in A",
                expected: 1,
                actual: 2,
            }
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
