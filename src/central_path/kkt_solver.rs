//! Numerical realization of the paper's quasi-definite system (`eq:qd_system`).
//!
//! Singleton elimination implements the Schur complement in "Reduction of KKT
//! system". Refinement evaluates the full shifted system, including recovered
//! duals. Shared by initialization and the resolvent.

use crate::{
    CscMatrix, MatrixError, Problem,
    cone::{CompositeCone, ConeScaling, ScalingShape},
    linear_algebra::{KktLayout, KktOperator, assemble_kkt_pattern},
    linear_solvers::{
        Factorization, KktSettings, LinearAlgebraStats, LinearSystemError, RefinementWorkspace,
        refine_with, validate_rhs,
    },
};
use thiserror::Error;

/// The backward error that refinement must reach on rows of coupled cone
/// blocks, when `refine_tol` is looser.
///
/// The slack of a step comes from linearized complementarity, so the KKT
/// residual of a cone row enters the primal residual of the next iterate
/// directly. Near the boundary of a second-order cone the factorization of
/// its block loses accuracy like the condition of `H`, whose largest
/// eigenvalue grows like `1 / mu`. A residual allowed at `refine_tol` then
/// stalls the primal residual near `refine_tol`, which grows as `mu` falls.
/// Rounding in the residual itself is about `eps` relative to the row's
/// normalizer, so this target stays attainable.
const COUPLED_REFINE_TOL: f64 = 1e-13;

/// Failures while assembling or solving a shifted KKT system.
#[derive(Clone, Debug, Error, PartialEq)]
pub(crate) enum KktError {
    #[error(transparent)]
    LinearSystem(#[from] LinearSystemError),
    #[error(transparent)]
    Matrix(#[from] MatrixError),
    #[error("invalid KKT shift, regularization, or diagonal dimension")]
    InvalidParameters,
    #[error("the KKT diagonal must be finite and strictly positive")]
    InvalidDiagonal,
    #[error("the coupled KKT entries of the cone scaling must be finite")]
    InvalidCoupling,
}

impl KktError {
    pub(crate) fn is_numerical(&self) -> bool {
        match self {
            Self::LinearSystem(error) => error.is_numerical(),
            Self::InvalidDiagonal | Self::InvalidCoupling => true,
            Self::Matrix(_) | Self::InvalidParameters => false,
        }
    }
}

/// Per-solve cache: the KKT sparsity pattern and a reusable factorization.
///
/// Only the diagonal and the coupled cone blocks of the KKT matrix change
/// between iterations, so the layout and symbolic analysis are retained
/// before the first numeric attempt and reused on retries, including after
/// numeric factorization failures.
#[derive(Default)]
pub(crate) struct KktCache {
    // Layout and backend storage survive failed numeric factorization attempts.
    pattern: Option<KktPattern>,
    workspace: KktWorkspace,
    factorization: Option<Factorization>,
    /// The constant `(-c, b)` right-hand side, built on first use.
    constant_rhs: Vec<f64>,
    /// Its latest solution, retained across outer iterations of this solve.
    direction: Vec<f64>,
    /// Numeric dispatches, including failed initial factorizations.
    factorizations: usize,
}

/// The reduced KKT matrix pattern: bound rows are eliminated by Schur
/// complement and coupled cone blocks may append expansion rows, so the
/// matrix has `n + kept + expansion` rows.
struct KktPattern {
    variable_count: usize,
    layout: KktLayout,
    bound_rows: BoundRows,
}

/// Mutable buffers reused across factorizations and right-hand sides.
#[derive(Default)]
struct KktWorkspace {
    /// Reduced right-hand side and solution when bound rows are eliminated.
    reduced: Vec<f64>,
    /// Full-system residual used for the first correction of a warm start.
    initial_residual: Vec<f64>,
    refinement: RefinementWorkspace,
    /// Coupled KKT entries of the latest scaling, refreshed by each `prepare`.
    coupling: Coupling,
}

/// The KKT entries of coupled cone blocks beyond their stored diagonals.
#[derive(Default)]
struct Coupling {
    off_diagonal: Vec<f64>,
    expansion_diagonal: Vec<f64>,
}

impl Coupling {
    fn is_finite(&self) -> bool {
        self.off_diagonal
            .iter()
            .chain(&self.expansion_diagonal)
            .all(|value| value.is_finite())
    }
}

/// Nonnegative singleton rows of `A`, eliminated from the factorized system.
///
/// For such a row `i` with entry `a` in column `j`, the block row
/// `a x_j - d_i y_i = r_i` gives `y_i = (a x_j - r_i) / d_i`, which adds
/// `a^2 / d_i` to the `(j, j)` diagonal and `a r_i / d_i` to the `x_j`
/// right-hand side.
#[derive(Clone, Debug, Default, PartialEq)]
struct BoundRows {
    /// `(row, column, coefficient)` of each eliminated row.
    eliminated: Vec<(usize, usize, f64)>,
    /// Original row index of each kept row.
    kept: Vec<usize>,
}

impl BoundRows {
    fn keep_all(rows: usize) -> Self {
        Self {
            eliminated: Vec::new(),
            kept: (0..rows).collect(),
        }
    }

    fn detect(problem: &Problem, geometry: &CompositeCone) -> Self {
        let m = problem.constraint_count();
        let mut singleton = vec![None; m];
        let mut counts = vec![0usize; m];
        crate::linear_algebra::visit_entries(problem.a(), |row, column, value| {
            if value != 0.0 {
                counts[row] += 1;
                singleton[row] = Some((column, value));
            }
        });
        // Only rows with a strictly positive diagonal scaling can be
        // eliminated by dividing through by it.
        for (range, shape) in geometry.scaling_layout() {
            if shape != ScalingShape::Diagonal {
                counts[range].fill(0);
            }
        }
        let mut eliminated = Vec::new();
        let mut kept = Vec::new();
        for row in 0..m {
            match singleton[row] {
                Some((column, coefficient)) if counts[row] == 1 => {
                    eliminated.push((row, column, coefficient));
                }
                _ => {
                    kept.push(row);
                }
            }
        }
        Self { eliminated, kept }
    }
}

impl KktCache {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Factorize the preconditioner `[P + shift I, A^T; A, -(H + ...)]`
    /// whose stored `(2,2)` diagonal is `-factor_diagonal` and whose coupled
    /// entries come from `scaling`, reusing the cached pattern and symbolic
    /// analysis when present.
    pub(crate) fn prepare(
        &mut self,
        problem: &Problem,
        scaling: &ConeScaling<'_>,
        shift: f64,
        factor_diagonal: &[f64],
        kkt: &KktSettings,
    ) -> Result<(), KktError> {
        let coupling = &mut self.workspace.coupling;
        scaling.write_kkt_coupling(&mut coupling.off_diagonal, &mut coupling.expansion_diagonal);
        if !coupling.is_finite() {
            return Err(KktError::InvalidCoupling);
        }
        match (self.factorization.as_mut(), self.pattern.as_ref()) {
            (Some(factorization), Some(pattern)) => {
                factorization.set_strict_refinement(kkt.strict_refinement);
                factorization.update_and_refactor(&mut self.factorizations, |values| {
                    pattern.write_values(values, |index| index, shift, factor_diagonal, coupling)
                })?;
            }
            _ => {
                let (k, pattern) = assemble_preconditioner(
                    problem,
                    scaling.geometry(),
                    shift,
                    factor_diagonal,
                    coupling,
                    kkt.eliminate_bound_rows,
                )?;
                let factorization = Factorization::prepare(
                    k,
                    &pattern.layout.variable_positions,
                    &pattern.pivot_signs(coupling),
                    kkt,
                )?;
                self.pattern = Some(pattern);
                self.factorization = Some(factorization);
                self.factorization
                    .as_mut()
                    .expect("the factorization workspace was just stored")
                    .factor(&mut self.factorizations)?;
            }
        }
        Ok(())
    }

    /// Refine a right-hand side after `prepare` succeeds for this system.
    pub(crate) fn solve(
        &mut self,
        problem: &Problem,
        scaling: &ConeScaling<'_>,
        shift: f64,
        d_diagonal: &[f64],
        d_factor: &[f64],
        rhs: &[f64],
    ) -> Result<Vec<f64>, LinearSystemError> {
        let pattern = self
            .pattern
            .as_ref()
            .expect("prepare stores the KKT layout");
        self.factorization
            .as_mut()
            .expect("prepare stores the KKT factors")
            .with_refactor(&mut self.factorizations, |factorization| {
                self.workspace.solve(
                    pattern,
                    problem,
                    factorization,
                    scaling,
                    shift,
                    d_diagonal,
                    d_factor,
                    rhs,
                    None,
                )
            })
    }

    /// Refresh the constant column and solve the predictor together, using
    /// the previous constant column as a seed.
    pub(crate) fn prepare_direction(
        &mut self,
        problem: &Problem,
        scaling: &ConeScaling<'_>,
        shift: f64,
        d_diagonal: &[f64],
        predictor_rhs: &[f64],
    ) -> Result<Vec<f64>, LinearSystemError> {
        let n = problem.variable_count();
        if self.constant_rhs.is_empty() {
            self.constant_rhs.reserve(n + problem.constraint_count());
            self.constant_rhs
                .extend(problem.c().iter().map(|value| -value));
            self.constant_rhs.extend_from_slice(problem.b());
        }
        let initial = (!self.direction.is_empty()).then(|| self.direction.split_at(n));
        let pattern = self
            .pattern
            .as_ref()
            .expect("prepare stores the KKT layout");
        let factorization = self
            .factorization
            .as_mut()
            .expect("prepare stores the KKT factors");
        let (next, predictor) =
            factorization.with_refactor(&mut self.factorizations, |factorization| {
                self.workspace.solve_pair(
                    pattern,
                    problem,
                    factorization,
                    scaling,
                    shift,
                    d_diagonal,
                    &self.constant_rhs,
                    initial,
                    predictor_rhs,
                )
            })?;
        self.direction = next;
        Ok(predictor)
    }

    pub(crate) fn direction(&self) -> &[f64] {
        &self.direction
    }

    pub(crate) fn stats(&self) -> LinearAlgebraStats {
        let mut stats = self
            .factorization
            .as_ref()
            .map_or_else(LinearAlgebraStats::default, Factorization::stats);
        stats.factorizations = self.factorizations;
        stats
    }
}

/// Solve `[P + shift I, A^T; A, -(H + shift I)] z = rhs` for each stacked
/// right-hand side on one factorization. The factor adds `regularization`
/// to both diagonals so that a zero (1,1) block or zero rows of `H` stay
/// quasi-definite; refinement targets the unregularized shifted system.
/// The factorization stays cached for later resolvents to update in place.
#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_shifted_systems(
    problem: &Problem,
    scaling: &ConeScaling<'_>,
    shift: f64,
    regularization: f64,
    kkt: &KktSettings,
    cache: &mut KktCache,
    right_hand_sides: &[Vec<f64>],
) -> Result<Vec<Vec<f64>>, KktError> {
    if !shift.is_finite()
        || shift < 0.0
        || !regularization.is_finite()
        || regularization <= 0.0
        || scaling.kkt_diagonal().len() != problem.constraint_count()
    {
        return Err(KktError::InvalidParameters);
    }
    let h_diagonal = scaling.kkt_diagonal();
    let d_diagonal = h_diagonal
        .iter()
        .map(|entry| entry + shift)
        .collect::<Vec<_>>();
    let d_factor = d_diagonal
        .iter()
        .map(|entry| entry + regularization)
        .collect::<Vec<_>>();
    cache.prepare(problem, scaling, shift + regularization, &d_factor, kkt)?;
    right_hand_sides
        .iter()
        .map(|rhs| Ok(cache.solve(problem, scaling, shift, &d_diagonal, &d_factor, rhs)?))
        .collect()
}

/// Assemble the preconditioner and its fixed layout, folding singleton
/// bound rows into the primal block when requested.
/// Subsequent factorization updates use `KktPattern::write_values` directly.
fn assemble_preconditioner(
    problem: &Problem,
    geometry: &CompositeCone,
    shift: f64,
    d_diagonal: &[f64],
    coupling: &Coupling,
    eliminate_bound_rows: bool,
) -> Result<(CscMatrix, KktPattern), KktError> {
    if d_diagonal.len() != problem.constraint_count()
        || !d_diagonal
            .iter()
            .all(|value| value.is_finite() && *value > 0.0)
    {
        return Err(KktError::InvalidDiagonal);
    }
    // Assembly owns the only full CSC matrix; the cache retains just the
    // metadata needed for diagonal updates and bound-row reconstruction.
    // Numeric retries retain this layout and the prepared backend storage.
    let bound_rows = if eliminate_bound_rows {
        BoundRows::detect(problem, geometry)
    } else {
        BoundRows::keep_all(problem.constraint_count())
    };
    let (mut matrix, layout) =
        assemble_kkt_pattern(problem, &bound_rows.kept, &geometry.kkt_couplings())?;
    let pattern = KktPattern {
        variable_count: problem.variable_count(),
        layout,
        bound_rows,
    };
    let values = matrix.values_mut();
    pattern.write_values(
        values,
        |index| pattern.layout.variable_positions[index],
        shift,
        d_diagonal,
        coupling,
    );
    Ok((matrix, pattern))
}

impl KktPattern {
    /// Signs in assembled order, after bound elimination and before backend ordering.
    fn pivot_signs(&self, coupling: &Coupling) -> Vec<i8> {
        let kept = self.variable_count + self.bound_rows.kept.len();
        let mut signs = Vec::with_capacity(kept + self.layout.expansion);
        signs.resize(self.variable_count, 1);
        signs.resize(kept, -1);
        signs.extend(
            coupling
                .expansion_diagonal
                .iter()
                .map(|&d| if d > 0.0 { 1 } else { -1 }),
        );
        signs
    }

    /// Write the variable entries in [`KktLayout::variable_positions`] order.
    fn write_values(
        &self,
        values: &mut [f64],
        position: impl Fn(usize) -> usize,
        shift: f64,
        d_diagonal: &[f64],
        coupling: &Coupling,
    ) {
        let n = self.variable_count;
        let constraint_end = n + self.bound_rows.kept.len();
        let dim = constraint_end + self.layout.expansion;
        debug_assert_eq!(coupling.expansion_diagonal.len(), self.layout.expansion);
        debug_assert_eq!(
            dim + coupling.off_diagonal.len(),
            self.layout.variable_positions.len()
        );
        for index in 0..dim {
            values[position(index)] = if index < n {
                self.layout.p_diagonal[index] + shift
            } else if index < constraint_end {
                -d_diagonal[self.bound_rows.kept[index - n]]
            } else {
                coupling.expansion_diagonal[index - constraint_end]
            };
        }
        for (offset, &value) in coupling.off_diagonal.iter().enumerate() {
            values[position(dim + offset)] = value;
        }
        for &(row, column, coefficient) in &self.bound_rows.eliminated {
            values[position(column)] += coefficient * coefficient / d_diagonal[row];
        }
    }

    /// One reduced solve: fold the bound-row right-hand sides into `x`, solve
    /// `n + kept + expansion` rows, and recover the eliminated duals.
    fn solve_preconditioner(
        &self,
        factorization: &mut Factorization,
        d_diagonal: &[f64],
        rhs: &[f64],
        reduced: &mut Vec<f64>,
    ) -> Result<Vec<f64>, LinearSystemError> {
        let mut out = Vec::new();
        self.solve_preconditioner_into(factorization, d_diagonal, rhs, &mut out, reduced)?;
        Ok(out)
    }

    fn solve_preconditioner_into(
        &self,
        factorization: &mut Factorization,
        d_diagonal: &[f64],
        rhs: &[f64],
        full: &mut Vec<f64>,
        reduced: &mut Vec<f64>,
    ) -> Result<(), LinearSystemError> {
        if self.bound_rows.eliminated.is_empty() && self.layout.expansion == 0 {
            return factorization.solve_unrefined_into(rhs, full);
        }
        reduced.clear();
        self.append_reduced_rhs(d_diagonal, rhs, reduced);
        factorization.solve_unrefined_in_place(reduced)?;
        self.expand_reduced_solution(d_diagonal, rhs, reduced, full);
        Ok(())
    }

    fn append_reduced_rhs(&self, d_diagonal: &[f64], rhs: &[f64], reduced: &mut Vec<f64>) {
        let n = self.variable_count;
        let start = reduced.len();
        reduced.extend_from_slice(&rhs[..n]);
        for &(row, column, coefficient) in &self.bound_rows.eliminated {
            reduced[start + column] += coefficient * rhs[n + row] / d_diagonal[row];
        }
        reduced.extend(self.bound_rows.kept.iter().map(|&row| rhs[n + row]));
        // Expansion rows carry no right-hand side; eliminating them restores
        // the true coupled block.
        reduced.resize(reduced.len() + self.layout.expansion, 0.0);
    }

    fn expand_reduced_solution(
        &self,
        d_diagonal: &[f64],
        rhs: &[f64],
        reduced: &[f64],
        full: &mut Vec<f64>,
    ) {
        let n = self.variable_count;
        full.resize(rhs.len(), 0.0);
        full[..n].copy_from_slice(&reduced[..n]);
        for (index, &row) in self.bound_rows.kept.iter().enumerate() {
            full[n + row] = reduced[n + index];
        }
        for &(row, column, coefficient) in &self.bound_rows.eliminated {
            full[n + row] = (coefficient * reduced[column] - rhs[n + row]) / d_diagonal[row];
        }
    }

    fn solve_preconditioner_pair(
        &self,
        factorization: &mut Factorization,
        d_diagonal: &[f64],
        first: &[f64],
        second: &[f64],
        reduced: &mut Vec<f64>,
    ) -> Result<(Vec<f64>, Vec<f64>), LinearSystemError> {
        reduced.clear();
        self.append_reduced_rhs(d_diagonal, first, reduced);
        self.append_reduced_rhs(d_diagonal, second, reduced);
        factorization.solve_pair_in_place(reduced)?;
        let (a, b) = reduced.split_at(reduced.len() / 2);
        let (mut first_solution, mut second_solution) = (Vec::new(), Vec::new());
        self.expand_reduced_solution(d_diagonal, first, a, &mut first_solution);
        self.expand_reduced_solution(d_diagonal, second, b, &mut second_solution);
        Ok((first_solution, second_solution))
    }
}

impl KktWorkspace {
    /// Refine against the full shifted system, including eliminated rows.
    #[allow(clippy::too_many_arguments)]
    fn solve(
        &mut self,
        pattern: &KktPattern,
        problem: &Problem,
        factorization: &mut Factorization,
        scaling: &ConeScaling<'_>,
        shift: f64,
        d_diagonal: &[f64],
        d_factor: &[f64],
        rhs: &[f64],
        initial: Option<(&[f64], &[f64])>,
    ) -> Result<Vec<f64>, LinearSystemError> {
        validate_rhs(problem.variable_count() + problem.constraint_count(), rhs)?;
        factorization.stats_mut().primary_solves += 1;
        let reduced = &mut self.reduced;
        let initial = match initial {
            Some((x, y)) => {
                debug_assert_eq!(x.len(), problem.variable_count());
                debug_assert_eq!(y.len(), problem.constraint_count());
                self.initial_residual.clear();
                self.initial_residual.extend_from_slice(rhs);
                KktOperator::shifted(problem, scaling, shift, d_diagonal)
                    .subtract((x, y), &mut self.initial_residual);
                // Warm start with z <- z + M^-1 (rhs - K z).
                let mut solution = pattern.solve_preconditioner(
                    factorization,
                    d_factor,
                    &self.initial_residual,
                    reduced,
                )?;
                let (solution_x, solution_y) = solution.split_at_mut(x.len());
                crate::linear_algebra::add_assign(solution_x, x);
                crate::linear_algebra::add_assign(solution_y, y);
                solution
            }
            None => pattern.solve_preconditioner(factorization, d_factor, rhs, reduced)?,
        };
        self.refine(
            pattern,
            problem,
            factorization,
            scaling,
            shift,
            d_diagonal,
            d_factor,
            rhs,
            initial,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn solve_pair(
        &mut self,
        pattern: &KktPattern,
        problem: &Problem,
        factorization: &mut Factorization,
        scaling: &ConeScaling<'_>,
        shift: f64,
        d_diagonal: &[f64],
        first_rhs: &[f64],
        first_seed: Option<(&[f64], &[f64])>,
        second_rhs: &[f64],
    ) -> Result<(Vec<f64>, Vec<f64>), LinearSystemError> {
        let dim = problem.variable_count() + problem.constraint_count();
        validate_rhs(dim, first_rhs)?;
        validate_rhs(dim, second_rhs)?;
        factorization.stats_mut().primary_solves += 2;
        let first_correction = if let Some(seed) = first_seed {
            self.initial_residual.clear();
            self.initial_residual.extend_from_slice(first_rhs);
            KktOperator::shifted(problem, scaling, shift, d_diagonal)
                .subtract(seed, &mut self.initial_residual);
            self.initial_residual.as_slice()
        } else {
            first_rhs
        };
        let (mut first, second) = pattern.solve_preconditioner_pair(
            factorization,
            d_diagonal,
            first_correction,
            second_rhs,
            &mut self.reduced,
        )?;
        if let Some((x, y)) = first_seed {
            let (first_x, first_y) = first.split_at_mut(x.len());
            crate::linear_algebra::add_assign(first_x, x);
            crate::linear_algebra::add_assign(first_y, y);
        }
        let first = self.refine(
            pattern,
            problem,
            factorization,
            scaling,
            shift,
            d_diagonal,
            d_diagonal,
            first_rhs,
            first,
        )?;
        let second = self.refine(
            pattern,
            problem,
            factorization,
            scaling,
            shift,
            d_diagonal,
            d_diagonal,
            second_rhs,
            second,
        )?;
        Ok((first, second))
    }

    #[allow(clippy::too_many_arguments)]
    fn refine(
        &mut self,
        pattern: &KktPattern,
        problem: &Problem,
        factorization: &mut Factorization,
        scaling: &ConeScaling<'_>,
        shift: f64,
        d_diagonal: &[f64],
        d_factor: &[f64],
        rhs: &[f64],
        initial: Vec<f64>,
    ) -> Result<Vec<f64>, LinearSystemError> {
        let reduced = &mut self.reduced;
        let mut stats = LinearAlgebraStats::default();
        let workspace = &mut self.refinement;
        let operator = KktOperator::shifted(problem, scaling, shift, d_diagonal);
        // Scaling a row's normalizer by this factor makes it meet
        // COUPLED_REFINE_TOL whenever refine_tol does.
        let coupled_factor = (COUPLED_REFINE_TOL / factorization.settings().refine_tol).min(1.0);
        let n = pattern.variable_count;
        let result = refine_with(
            rhs,
            initial,
            &factorization.settings(),
            workspace,
            |solution, rhs, out| operator.residual(rhs, solution, out),
            |solution, rhs, residual, denominator| {
                operator.residual_and_denominator(rhs, solution, residual, denominator);
                scaling.scale_coupled_rows(&mut denominator[n..], coupled_factor);
            },
            |residual, out| {
                pattern.solve_preconditioner_into(factorization, d_factor, residual, out, reduced)
            },
            &mut stats,
        );
        factorization.stats_mut().absorb(stats);
        factorization.observe_refinement(workspace);
        result
    }
}

#[cfg(test)]
mod cache_tests {
    use super::*;
    use crate::{Cone, LinearSolver};
    use approx::assert_relative_eq;

    #[test]
    fn pivot_signs_follow_eliminated_bounds_and_expanded_cones() {
        let problem = Problem::new(
            None,
            vec![1.0],
            CscMatrix::from_triplets(7, 1, vec![1], vec![0], vec![1.0]).unwrap(),
            vec![1.0; 7],
            vec![Cone::Zero(1), Cone::Nonnegative(1), Cone::SecondOrder(5)],
        )
        .unwrap();
        let geometry = CompositeCone::new(&problem).unwrap();
        let scaling = geometry.identity_scaling();
        let mut cache = KktCache::new();
        let settings = KktSettings {
            eliminate_bound_rows: true,
            ..KktSettings::new(LinearSolver::Faer)
        };
        cache
            .prepare(&problem, &scaling, 1.0, &[2.0; 7], &settings)
            .unwrap();
        let signs = cache
            .pattern
            .as_ref()
            .unwrap()
            .pivot_signs(&cache.workspace.coupling);
        // Primal, equality, five SOC rows, and the two expansion rows.
        assert_eq!(signs, [1, -1, -1, -1, -1, -1, -1, -1, 1]);
    }

    #[test]
    fn cached_diagonal_updates_preserve_full_and_reduced_solves() {
        let problem = Problem::from_upper_triangle(
            Some(CscMatrix::from_triplets(2, 2, vec![0, 0], vec![0, 1], vec![2.0, 1.0]).unwrap()),
            vec![0.0; 2],
            crate::linear_algebra::test_matrix(3, 2, vec![1.0, 2.0, -3.0, 0.0, 4.0, -1.0]).unwrap(),
            vec![0.0; 3],
            vec![Cone::Zero(1), Cone::Nonnegative(2)],
        )
        .unwrap();
        let geometry = CompositeCone::new(&problem).unwrap();
        let scaling = geometry.identity_scaling();
        for solver in [
            LinearSolver::Faer,
            LinearSolver::Accelerate,
            LinearSolver::Cholmod,
            LinearSolver::Pardiso,
        ]
        .into_iter()
        .filter(|solver| solver.is_available())
        {
            for eliminate_bound_rows in [false, true] {
                let settings = KktSettings {
                    eliminate_bound_rows,
                    ..KktSettings::new(solver)
                };
                let mut cache = KktCache::new();
                for shift in [1.0, 3.0] {
                    let diagonal = [shift, shift + 1.0, shift + 2.0];
                    // K * (1, -2, 3, -1, 2), including the missing P[1, 1] entry.
                    let rhs = [
                        14.0 + shift,
                        5.0 - 2.0 * shift,
                        -3.0 - 3.0 * shift,
                        shift - 2.0,
                        2.0 - 2.0 * shift,
                    ];
                    cache
                        .prepare(&problem, &scaling, shift, &diagonal, &settings)
                        .unwrap();
                    let solution = cache
                        .solve(&problem, &scaling, shift, &diagonal, &diagonal, &rhs)
                        .unwrap();
                    for (actual, expected) in solution.iter().zip([1.0, -2.0, 3.0, -1.0, 2.0]) {
                        assert!((actual - expected).abs() < 1e-12);
                    }
                }
                assert_eq!(cache.stats().factorizations, 2);
            }
        }
    }

    #[test]
    fn failed_factorization_retains_workspace_and_can_be_retried() {
        let problem = Problem::new(
            None,
            vec![-2.0],
            CscMatrix::zeros(1, 1).unwrap(),
            vec![1.0],
            vec![Cone::Zero(1)],
        )
        .unwrap();
        let geometry = CompositeCone::new(&problem).unwrap();
        let scaling = geometry.identity_scaling();
        // Faer rejects zero pivots here; PARDISO may perturb them and succeed.
        let settings = KktSettings::new(LinearSolver::Faer);
        let mut cache = KktCache::new();
        for attempts in 1..=2 {
            cache
                .prepare(&problem, &scaling, 0.0, &[1.0], &settings)
                .unwrap_err();
            // Keep the prepared workspace even when numeric retries fail.
            assert!(cache.pattern.is_some());
            assert!(cache.factorization.is_some());
            assert_eq!(cache.stats().factorizations, attempts);
        }
        cache
            .prepare(&problem, &scaling, 1.0, &[1.0], &settings)
            .unwrap();
        let result = cache
            .solve(&problem, &scaling, 1.0, &[1.0], &[1.0], &[2.0, 1.0])
            .unwrap();
        assert_eq!(result, vec![2.0, -1.0]);
        assert_eq!(cache.stats().factorizations, 3);
    }

    #[test]
    fn batched_direction_and_predictor_match_separate_warm_solves() {
        let matrix = crate::linear_algebra::test_matrix;
        let problem = Problem::new(
            Some(matrix(2, 2, vec![2.0, 0.5, 0.5, 3.0]).unwrap()),
            vec![-1.0, 2.0],
            matrix(3, 2, vec![1.0, 1.0, -2.0, 0.0, 0.0, 3.0]).unwrap(),
            vec![1.0, 0.0, 2.0],
            vec![Cone::Zero(1), Cone::Nonnegative(2)],
        )
        .unwrap();
        let geometry = CompositeCone::new(&problem).unwrap();
        let scaling = geometry.identity_scaling();
        let rhs = [1.0, -2.0, 3.0, -4.0, 5.0];
        for solver in [
            LinearSolver::Faer,
            LinearSolver::Accelerate,
            LinearSolver::Cholmod,
            LinearSolver::Pardiso,
        ]
        .into_iter()
        .filter(|solver| solver.is_available())
        {
            for eliminate_bound_rows in [false, true] {
                let settings = KktSettings {
                    eliminate_bound_rows,
                    ..KktSettings::new(solver)
                };
                let (mut separate, mut paired) = (KktCache::new(), KktCache::new());
                for shift in [0.3_f64, 0.1] {
                    let target = [shift, shift + 0.2, shift + 0.4];
                    for cache in [&mut separate, &mut paired] {
                        cache
                            .prepare(&problem, &scaling, shift, &target, &settings)
                            .unwrap();
                    }
                    let data_rhs = [1.0, -2.0, 1.0, 0.0, 2.0];
                    let seed = (!separate.direction.is_empty())
                        .then(|| separate.direction.split_at(problem.variable_count()));
                    let next = separate
                        .workspace
                        .solve(
                            separate.pattern.as_ref().unwrap(),
                            &problem,
                            separate.factorization.as_mut().unwrap(),
                            &scaling,
                            shift,
                            &target,
                            &target,
                            &data_rhs,
                            seed,
                        )
                        .unwrap();
                    separate.direction = next;
                    let expected = separate
                        .solve(&problem, &scaling, shift, &target, &target, &rhs)
                        .unwrap();
                    let actual = paired
                        .prepare_direction(&problem, &scaling, shift, &target, &rhs)
                        .unwrap();
                    assert_relative_eq!(actual, expected, max_relative = 1e-12);
                    assert_relative_eq!(
                        paired.direction(),
                        separate.direction(),
                        max_relative = 1e-12
                    );
                    assert_eq!(paired.stats(), separate.stats());
                }
            }
        }
    }

    #[test]
    fn tiny_shift_is_preserved_on_initial_and_cached_factorizations() {
        let problem = Problem::new(
            None,
            vec![0.0],
            CscMatrix::zeros(1, 1).unwrap(),
            vec![0.0],
            vec![Cone::Zero(1)],
        )
        .unwrap();
        let geometry = CompositeCone::new(&problem).unwrap();
        let scaling = geometry.identity_scaling();
        let settings = KktSettings::new(LinearSolver::Faer);
        let mut cache = KktCache::new();
        for shift in [f64::EPSILON, 2.0 * f64::EPSILON] {
            let diagonal = [shift];
            cache
                .prepare(&problem, &scaling, shift, &diagonal, &settings)
                .unwrap();
            let solution = cache
                .solve(
                    &problem,
                    &scaling,
                    shift,
                    &diagonal,
                    &diagonal,
                    &[shift, shift],
                )
                .unwrap();
            assert_eq!(solution, [1.0, -1.0]);
            assert_eq!(cache.stats().refinement_solves, 0);
        }
    }
}
