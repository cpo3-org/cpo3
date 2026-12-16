//! Symbolic analysis, sparse value updates, and numeric dispatch.

#[cfg(all(feature = "accelerate", target_os = "macos"))]
use super::accelerate::AccelerateFactorization;
#[cfg(feature = "cholmod")]
use super::cholmod::CholmodFactorization;
use super::faer::FaerFactorization;
#[cfg(feature = "pardiso")]
use super::pardiso::PardisoFactorization;
use super::{
    KktSettings, LinearAlgebraStats, LinearSolver, LinearSystemError, RefinementWorkspace,
    backend::{LinearSolverBackend, RefinementAction},
    validate_rhs, validate_solution,
};
use crate::CscMatrix;

/// A reusable symmetric factorization workspace. Numerical factors are valid
/// only after a successful factorization attempt. The backend owns matrix
/// storage; the wrapper retains the values of the entries that change
/// between factorizations for subsequent KKT updates.
pub(crate) struct Factorization {
    /// Values of the variable entries, in the order of their positions.
    entries: Vec<f64>,
    inner: FactorizationInner,
    refactor_requested: bool,
    settings: KktSettings,
    stats: LinearAlgebraStats,
}

enum FactorizationInner {
    Faer(Box<FaerFactorization>),
    #[cfg(all(feature = "accelerate", target_os = "macos"))]
    Accelerate(Box<AccelerateFactorization>),
    #[cfg(feature = "cholmod")]
    Cholmod(Box<CholmodFactorization>),
    #[cfg(feature = "pardiso")]
    Pardiso(Box<PardisoFactorization>),
}

impl Factorization {
    /// Prepare and retain backend storage before attempting numeric
    /// factorization. `variable_positions` lists the positions in the
    /// matrix's value storage of the entries that later updates rewrite.
    pub(crate) fn prepare(
        matrix: CscMatrix,
        variable_positions: &[usize],
        signs: &[i8],
        settings: &KktSettings,
    ) -> Result<Self, LinearSystemError> {
        validate_matrix(&matrix)?;
        if variable_positions
            .iter()
            .any(|&position| position >= matrix.values().len())
        {
            return Err(LinearSystemError::Factorization(
                "variable KKT entry lies outside the matrix storage".into(),
            ));
        }
        let entries = variable_positions
            .iter()
            .map(|&position| matrix.values()[position])
            .collect();
        let inner = match settings.linear_solver {
            LinearSolver::Faer => FactorizationInner::Faer(Box::new(FaerFactorization::analyze(
                matrix,
                variable_positions,
                signs,
                settings.threads,
            )?)),
            #[cfg(all(feature = "accelerate", target_os = "macos"))]
            LinearSolver::Accelerate => {
                FactorizationInner::Accelerate(Box::new(AccelerateFactorization::analyze(
                    matrix,
                    variable_positions,
                    signs,
                    settings.threads,
                )?))
            }
            #[cfg(feature = "cholmod")]
            LinearSolver::Cholmod => FactorizationInner::Cholmod(Box::new(
                CholmodFactorization::analyze(matrix, variable_positions, signs, settings.threads)?,
            )),
            #[cfg(feature = "pardiso")]
            LinearSolver::Pardiso => FactorizationInner::Pardiso(Box::new(
                PardisoFactorization::analyze(matrix, variable_positions, signs, settings.threads)?,
            )),
            #[cfg(not(all(feature = "accelerate", target_os = "macos")))]
            LinearSolver::Accelerate => {
                return Err(LinearSystemError::Unavailable(
                    "Accelerate requires macOS and a cpo3 installation with Accelerate support"
                        .into(),
                ));
            }
            #[cfg(not(feature = "pardiso"))]
            LinearSolver::Pardiso => {
                return Err(LinearSystemError::Unavailable(
                    "This cpo3 installation does not include PARDISO support".into(),
                ));
            }
            #[cfg(not(feature = "cholmod"))]
            LinearSolver::Cholmod => {
                return Err(LinearSystemError::Unavailable(
                    "This cpo3 installation does not include CHOLMOD support".into(),
                ));
            }
        };
        Ok(Self {
            entries,
            inner,
            refactor_requested: false,
            settings: *settings,
            stats: LinearAlgebraStats {
                symbolic_factorizations: 1,
                ..Default::default()
            },
        })
    }

    pub(crate) fn begin_solve(&mut self) {
        self.stats = LinearAlgebraStats::default();
        self.refactor_requested = false;
        match &mut self.inner {
            FactorizationInner::Faer(factor) => factor.reset_regularization(),
            #[cfg(all(feature = "accelerate", target_os = "macos"))]
            FactorizationInner::Accelerate(factor) => factor.reset_regularization(),
            #[cfg(feature = "cholmod")]
            FactorizationInner::Cholmod(factor) => factor.reset_regularization(),
            #[cfg(feature = "pardiso")]
            FactorizationInner::Pardiso(factor) => factor.reset_regularization(),
        }
    }

    pub(crate) fn stats(&self) -> LinearAlgebraStats {
        self.stats
    }

    pub(crate) fn stats_mut(&mut self) -> &mut LinearAlgebraStats {
        &mut self.stats
    }

    pub(crate) fn set_strict_refinement(&mut self, strict: bool) {
        self.settings.strict_refinement = strict;
    }

    pub(crate) fn settings(&self) -> KktSettings {
        self.settings
    }

    /// Solve without refinement into a reusable buffer.
    pub(crate) fn solve_unrefined_into(
        &mut self,
        rhs: &[f64],
        out: &mut Vec<f64>,
    ) -> Result<(), LinearSystemError> {
        out.clear();
        out.extend_from_slice(rhs);
        self.inner.solve_in_place(out, 1)
    }

    /// Solve a caller-owned RHS in place.
    pub(crate) fn solve_unrefined_in_place(
        &mut self,
        rhs: &mut [f64],
    ) -> Result<(), LinearSystemError> {
        self.inner.solve_in_place(rhs, 1)
    }

    /// Apply the factors to two column-major right-hand sides together.
    pub(crate) fn solve_pair_in_place(&mut self, rhs: &mut [f64]) -> Result<(), LinearSystemError> {
        self.inner.solve_in_place(rhs, 2)
    }

    /// Write fixed P and A entries directly into the retained backend triangle.
    pub(crate) fn matrix_writer(&mut self) -> impl FnMut(usize, f64) + '_ {
        let (source, values) = match &mut self.inner {
            FactorizationInner::Faer(f) => (&f.source, &mut f.values),
            #[cfg(all(feature = "accelerate", target_os = "macos"))]
            FactorizationInner::Accelerate(f) => (&f.source, &mut f.values),
            #[cfg(feature = "cholmod")]
            FactorizationInner::Cholmod(f) => (&f.source, &mut f.values),
            #[cfg(feature = "pardiso")]
            FactorizationInner::Pardiso(f) => (&f.source, &mut f.values),
        };
        move |position, value| {
            let slot = source
                .slots
                .as_ref()
                .map_or(position, |slots| slots[position]);
            values[slot] = value;
        }
    }

    /// Update the compact variable entries in the order of their positions.
    /// Each backend scatters them into its own matrix; no second KKT matrix
    /// is retained here.
    pub(crate) fn update_and_refactor(
        &mut self,
        update: impl FnOnce(&mut [f64]),
    ) -> Result<(), LinearSystemError> {
        update(&mut self.entries);
        self.factor()
    }

    /// Reuse the symbolic analysis for the initial factorization and all retries.
    pub(crate) fn factor(&mut self) -> Result<(), LinearSystemError> {
        match &mut self.inner {
            FactorizationInner::Faer(factor) => {
                factor.refactor_entries(&self.entries, &mut self.stats.factorizations)
            }
            #[cfg(all(feature = "accelerate", target_os = "macos"))]
            FactorizationInner::Accelerate(factor) => {
                factor.refactor_entries(&self.entries, &mut self.stats.factorizations)
            }
            #[cfg(feature = "cholmod")]
            FactorizationInner::Cholmod(factor) => {
                factor.refactor_entries(&self.entries, &mut self.stats.factorizations)
            }
            #[cfg(feature = "pardiso")]
            FactorizationInner::Pardiso(factor) => {
                factor.refactor_entries(&self.entries, &mut self.stats.factorizations)
            }
        }
    }

    /// Collect feedback per RHS, keeping the factors fixed throughout a paired solve.
    pub(crate) fn observe_refinement(&mut self, workspace: &RefinementWorkspace) {
        let Some(report) = &workspace.report else {
            return;
        };
        let action = match &mut self.inner {
            FactorizationInner::Faer(factor) => factor.observe_refinement(report),
            #[cfg(all(feature = "accelerate", target_os = "macos"))]
            FactorizationInner::Accelerate(factor) => factor.observe_refinement(report),
            #[cfg(feature = "cholmod")]
            FactorizationInner::Cholmod(factor) => factor.observe_refinement(report),
            #[cfg(feature = "pardiso")]
            FactorizationInner::Pardiso(factor) => factor.observe_refinement(report),
        };
        self.refactor_requested |= action == RefinementAction::Refactor;
    }

    /// Retry the whole batch at most once, with the same matrix and original seeds.
    pub(crate) fn with_refactor<T>(
        &mut self,
        mut solve: impl FnMut(&mut Self) -> Result<T, LinearSystemError>,
    ) -> Result<T, LinearSystemError> {
        let result = solve(self);
        // A nonfinite primary solve can fail before refinement has a report.
        #[cfg(all(feature = "accelerate", target_os = "macos"))]
        if !self.refactor_requested
            && matches!(result, Err(LinearSystemError::Singular))
            && let FactorizationInner::Accelerate(factor) = &mut self.inner
        {
            self.refactor_requested = factor.retry_singular();
        }
        if !std::mem::take(&mut self.refactor_requested) {
            return result;
        }
        drop(result);
        self.factor()?;
        let result = solve(self);
        self.refactor_requested = false;
        result
    }
}

impl FactorizationInner {
    fn dim(&self) -> usize {
        match self {
            Self::Faer(factorization) => factorization.dim(),
            #[cfg(all(feature = "accelerate", target_os = "macos"))]
            Self::Accelerate(factorization) => factorization.dim(),
            #[cfg(feature = "cholmod")]
            Self::Cholmod(factorization) => factorization.dim(),
            #[cfg(feature = "pardiso")]
            Self::Pardiso(factorization) => factorization.dim(),
        }
    }

    fn solve_in_place(&mut self, rhs: &mut [f64], columns: usize) -> Result<(), LinearSystemError> {
        validate_rhs(self.dim() * columns, rhs)?;
        match self {
            Self::Faer(factorization) => factorization.solve_in_place(rhs, columns),
            #[cfg(all(feature = "accelerate", target_os = "macos"))]
            Self::Accelerate(factorization) => factorization.solve_in_place(rhs, columns),
            #[cfg(feature = "cholmod")]
            Self::Cholmod(factorization) => factorization.solve_in_place(rhs, columns),
            #[cfg(feature = "pardiso")]
            Self::Pardiso(factorization) => factorization.solve_in_place(rhs, columns),
        }?;
        validate_solution(rhs)
    }
}

/// Backend slots for the original CSC triangle and its per-iteration updates.
#[derive(Default)]
pub(super) struct TriangleSource {
    /// Faer and PARDISO reorder the input. The other backends use CSC directly.
    slots: Option<Vec<usize>>,
    pub(super) entries: Vec<usize>,
}

impl TriangleSource {
    pub(super) fn new(variable_positions: &[usize], slots: Option<Vec<usize>>) -> Self {
        let entries = variable_positions
            .iter()
            .map(|&i| slots.as_ref().map_or(i, |slots| slots[i]))
            .collect();
        Self { slots, entries }
    }

    pub(super) fn gather(&self, entries: &[f64], out: &mut [f64]) {
        for (&slot, &value) in self.entries.iter().zip(entries) {
            out[slot] = value;
        }
    }
}

/// Positions of the diagonal entries of an upper CSC matrix, in column order.
#[cfg(test)]
pub(super) fn diagonal_positions(matrix: &CscMatrix) -> Vec<usize> {
    (0..matrix.columns())
        .map(|column| {
            let end = matrix.column_pointers()[column + 1];
            assert_eq!(matrix.row_indices()[end - 1], column);
            end - 1
        })
        .collect()
}

/// Check the factorization contract once before selecting a backend.
fn validate_matrix(matrix: &CscMatrix) -> Result<(), LinearSystemError> {
    let (rows, columns) = (matrix.rows(), matrix.columns());
    if rows != columns {
        return Err(LinearSystemError::NotSquare { rows, columns });
    }
    if rows == 0 {
        return Err(LinearSystemError::Empty);
    }
    // Sorted CSC rows make the upper-triangle check O(n).
    for column in 0..columns {
        let end = matrix.column_pointers()[column + 1];
        if end > matrix.column_pointers()[column] && matrix.row_indices()[end - 1] > column {
            return Err(LinearSystemError::NotUpperTriangle);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Settings;

    fn sparse_system(values: Vec<f64>) -> CscMatrix {
        CscMatrix::from_triplets(3, 3, vec![0, 0, 1, 1, 2], vec![0, 1, 1, 2, 2], values).unwrap()
    }

    #[test]
    fn factorization_validation_is_shared_by_backends() {
        for solver in [
            LinearSolver::Faer,
            LinearSolver::Accelerate,
            LinearSolver::Cholmod,
            LinearSolver::Pardiso,
        ]
        .into_iter()
        .filter(|solver| solver.is_available())
        {
            let settings = KktSettings::from(&Settings {
                linear_solver: solver,
                ..Settings::default()
            });
            for (matrix, error) in [
                (
                    CscMatrix::zeros(1, 2).unwrap(),
                    LinearSystemError::NotSquare {
                        rows: 1,
                        columns: 2,
                    },
                ),
                (CscMatrix::zeros(0, 0).unwrap(), LinearSystemError::Empty),
                (
                    CscMatrix::from_triplets(2, 2, vec![1], vec![0], vec![1.0]).unwrap(),
                    LinearSystemError::NotUpperTriangle,
                ),
            ] {
                assert_eq!(
                    Factorization::prepare(matrix, &[], &[], &settings).err(),
                    Some(error)
                );
            }
            let mut factor =
                Factorization::prepare(CscMatrix::identity(1).unwrap(), &[0], &[1], &settings)
                    .unwrap();
            factor.factor().unwrap();
            assert_eq!(
                factor.solve_unrefined_in_place(&mut []),
                Err(LinearSystemError::InvalidRightHandSide {
                    expected: 1,
                    actual: 0
                })
            );
            assert_eq!(
                factor.solve_unrefined_into(&[f64::NAN], &mut Vec::new()),
                Err(LinearSystemError::NonFiniteRightHandSide)
            );
        }
    }

    #[test]
    fn refactor_retries_once_and_clears_the_request() {
        let mut factor = Factorization::prepare(
            CscMatrix::identity(1).unwrap(),
            &[0],
            &[1],
            &KktSettings::new(LinearSolver::Faer),
        )
        .unwrap();
        factor.factor().unwrap();
        let mut attempts = 0;
        let result = factor.with_refactor(|factor| {
            attempts += 1;
            factor.refactor_requested = true;
            if attempts == 1 {
                return Err(LinearSystemError::Singular);
            }
            let mut rhs = [1.0, 2.0];
            factor.solve_pair_in_place(&mut rhs)?;
            Ok(rhs)
        });
        assert_eq!(result, Ok([1.0, 2.0]));
        assert_eq!(attempts, 2);
        factor.with_refactor(|_| Ok(())).unwrap();
        assert_eq!(factor.stats().factorizations, 2);
    }

    #[cfg(all(feature = "accelerate", target_os = "macos"))]
    #[test]
    fn accelerate_retries_a_failed_primary_solve_before_refinement() {
        if !LinearSolver::Accelerate.is_available() {
            return;
        }
        let mut factor = Factorization::prepare(
            CscMatrix::new(2, 2, vec![0, 1, 3], vec![0, 0, 1], vec![1e-12, 1.0, -1e-12]).unwrap(),
            &[0, 2],
            &[1, -1],
            &KktSettings::new(LinearSolver::Accelerate),
        )
        .unwrap();
        factor.factor().unwrap();
        let mut first = true;
        let result = factor
            .with_refactor(|factor| {
                if std::mem::take(&mut first) {
                    return Err(LinearSystemError::Singular);
                }
                let d = f64::EPSILON.sqrt();
                let mut rhs = [d, 1.0, 1.0, -d];
                factor.solve_pair_in_place(&mut rhs)?;
                Ok(rhs)
            })
            .unwrap();
        approx::assert_abs_diff_eq!(result[..], [1.0, 0.0, 0.0, 1.0][..], epsilon = 1e-14);
        assert_eq!(factor.stats().factorizations, 2);
    }

    #[test]
    fn diagonal_updates_preserve_off_diagonals_across_refactors() {
        for solver in [
            LinearSolver::Faer,
            LinearSolver::Accelerate,
            LinearSolver::Cholmod,
            LinearSolver::Pardiso,
        ]
        .into_iter()
        .filter(|solver| solver.is_available())
        {
            let settings = KktSettings::from(&Settings {
                linear_solver: solver,
                ..Settings::default()
            });
            let matrix = sparse_system(vec![4.0, 1.0, -3.0, 1.0, 2.0]);
            let positions = diagonal_positions(&matrix);
            let mut factorization =
                Factorization::prepare(matrix, &positions, &[1, -1, 1], &settings).unwrap();
            factorization.factor().unwrap();
            let mut solution = Vec::new();
            for diagonal in [[4.0, -3.0, 2.0], [5.0, -4.0, 3.0], [7.0, -2.0, 6.0]] {
                factorization
                    .update_and_refactor(|values| values.copy_from_slice(&diagonal))
                    .unwrap();
                let rhs = [
                    diagonal[0] + 2.0,
                    4.0 + 2.0 * diagonal[1],
                    2.0 + 3.0 * diagonal[2],
                ];
                factorization
                    .solve_unrefined_into(&rhs, &mut solution)
                    .unwrap();
                for (&actual, expected) in solution.iter().zip([1.0, 2.0, 3.0]) {
                    assert!((actual - expected).abs() < 1e-9);
                }
            }
            assert_eq!(factorization.stats().factorizations, 4);
        }
    }

    #[test]
    fn off_diagonal_updates_are_scattered_on_every_backend() {
        for solver in [
            LinearSolver::Faer,
            LinearSolver::Accelerate,
            LinearSolver::Cholmod,
            LinearSolver::Pardiso,
        ]
        .into_iter()
        .filter(|solver| solver.is_available())
        {
            let settings = KktSettings::from(&Settings {
                linear_solver: solver,
                ..Settings::default()
            });
            // Storage order (0,0), (0,1), (1,1), (1,2), (2,2); every entry varies,
            // listed diagonal first as in a KKT layout.
            let matrix = sparse_system(vec![4.0, 1.0, -3.0, 1.0, 2.0]);
            let mut factorization =
                Factorization::prepare(matrix, &[0, 2, 4, 1, 3], &[1, -1, 1], &settings).unwrap();
            factorization.factor().unwrap();
            let mut solution = Vec::new();
            for [a, b, c, ab, bc] in [
                [4.0, -3.0, 2.0, 1.0, 1.0],
                [5.0, -4.0, 3.0, -2.0, 0.5],
                [6.0, -2.0, 5.0, 0.0, -1.5],
            ] {
                factorization
                    .update_and_refactor(|values| values.copy_from_slice(&[a, b, c, ab, bc]))
                    .unwrap();
                // K * (1, 2, 3) for K = [a, ab, 0; ab, b, bc; 0, bc, c].
                let rhs = [a + 2.0 * ab, ab + 2.0 * b + 3.0 * bc, 2.0 * bc + 3.0 * c];
                factorization
                    .solve_unrefined_into(&rhs, &mut solution)
                    .unwrap();
                for (&actual, expected) in solution.iter().zip([1.0, 2.0, 3.0]) {
                    assert!((actual - expected).abs() < 1e-9, "{solver}: {solution:?}");
                }
            }
            assert_eq!(factorization.stats().factorizations, 4);
        }
    }
}
