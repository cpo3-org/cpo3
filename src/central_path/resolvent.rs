//! Closed-form trial point for the Josephy--Newton step (Proposition 5.1).
//!
//! Write z_k = (x_k, y_k) for the current iterate. For a fixed trial right-hand
//! side, Proposition 5.1 gives z(τ) = z′ + τ z″. Evaluating the trial equations
//! at the current τ_k gives z(τ_k), so d = z(τ_k) − z_k is the step in (x, y)
//! we would take if τ stayed at τ_k.
//!
//! With Δτ = τ − τ_k, subtracting the two evaluations gives
//!
//! ```text
//! z(τ) − z(τ_k) = (z′ + τ z″) − (z′ + τ_k z″) = Δτ z″.
//! ```
//!
//! The full step from the current iterate is therefore
//!
//! ```text
//! Δz = z(τ) − z_k
//!    = (z(τ_k) − z_k) + (z(τ) − z(τ_k))
//!    = d + Δτ z″.
//! ```
//!
//! The paper's two column solves satisfy K_k z′ = (r_x, −r_y) and
//! K_k z″ = (−c, b). We can solve for d with the same factorization because
//!
//! ```text
//! K_k d = K_k (z′ + τ_k z″ − z_k)
//!       = (r_x, −r_y) + τ_k (−c, b) − K_k z_k.
//! ```
//!
//! In z′ + τ z″, a large z″ amplifies rounding error in τ. Solving directly
//! for Δτ lets us use that change even when τ_k + Δτ rounds back to τ_k.
//!
//! Both trials share the column z″. The cone scaling H represents the paper's D_k.

use crate::linear_algebra::{dot, matrix_mul_into};
use thiserror::Error;

use super::{
    kkt_solver::{KktCache, KktError},
    state::{EmbeddingPoint, State},
};

use crate::{Problem, cone::ConeScaling, linear_solvers::KktSettings};

/// Failures while constructing or evaluating the resolvent.
#[derive(Clone, Debug, Error, PartialEq)]
pub(crate) enum ResolventError {
    #[error(transparent)]
    Kkt(#[from] KktError),
    #[error("the resolvent tau polynomial has invalid coefficients")]
    InvalidTauPolynomial,
}

impl ResolventError {
    /// Arithmetic failures for which the solver can return its best iterate.
    pub(crate) fn is_numerical(&self) -> bool {
        match self {
            Self::Kkt(error) => error.is_numerical(),
            Self::InvalidTauPolynomial => true,
        }
    }
}

/// The undamped trial (x, s, y, τ), with the dual step used to recover s.
pub(super) struct TrialPoint {
    pub(super) embedding: EmbeddingPoint,
    pub(super) s: Vec<f64>,
    dy: Vec<f64>,
}

impl TrialPoint {
    /// Keep the embedding point as the surrogate and return (Δs, Δy).
    pub(super) fn into_steps(self, state: &State) -> (EmbeddingPoint, Vec<f64>, Vec<f64>) {
        let mut ds = self.s;
        for (trial, &current) in ds.iter_mut().zip(state.s()) {
            *trial -= current;
        }
        (self.embedding, ds, self.dy)
    }
}

/// Quadratic terms of the shared column (x″, y″), computed once per factorization.
#[derive(Clone, Copy)]
struct DataColumnTerms {
    theta_2: f64,
    /// (x″)ᵀ P x″.
    x2_px2: f64,
}

/// The factorized shifted matrix and its target-independent column.
pub(crate) struct Resolvent<'a> {
    problem: &'a Problem,
    cache: &'a mut KktCache,
    scaling: &'a ConeScaling<'a>,
    /// Shift ρ = μ_k shared by both trials.
    shift: f64,
    /// The stored `(2,2)` diagonal `D` of the scaling, plus the shift.
    d_diagonal: Vec<f64>,
    data_column_terms: Option<DataColumnTerms>,
    /// P x_k + Aᵀ y_k + c τ_k.
    dual_residual: Vec<f64>,
    /// b τ_k − A x_k.
    primal_rhs: Vec<f64>,
    state: &'a State,
}

impl<'a> Resolvent<'a> {
    /// Factor the preconditioner for K_k and form the feasibility residuals at u_k.
    pub(super) fn factor(
        problem: &'a Problem,
        state: &'a State,
        scaling: &'a ConeScaling<'a>,
        shift: f64,
        kkt: &KktSettings,
        cache: &'a mut KktCache,
    ) -> Result<Self, ResolventError> {
        let h_diagonal = scaling.kkt_diagonal();
        let d_diagonal = h_diagonal
            .iter()
            .map(|entry| entry + shift)
            .collect::<Vec<_>>();
        cache.prepare(problem, scaling, shift, &d_diagonal, kkt)?;
        let mut dual_residual = problem.p_mul(state.x());
        for (out, c) in dual_residual.iter_mut().zip(problem.c()) {
            *out += state.tau() * c;
        }
        let mut primal_rhs: Vec<f64> = problem.b().iter().map(|b| -state.tau() * b).collect();
        crate::linear_algebra::constraint_accumulate(
            problem.a(),
            state.x(),
            state.y(),
            [&mut dual_residual[..]],
            [&mut primal_rhs[..]],
            |product| [product],
        );
        crate::linear_algebra::scale(&mut primal_rhs, -1.0);
        Ok(Self {
            problem,
            cache,
            scaling,
            shift,
            d_diagonal,
            data_column_terms: None,
            dual_residual,
            primal_rhs,
            state,
        })
    }

    /// Solve the surrogate system (29) and recover its trial slack.
    pub(super) fn solve_trial(
        &mut self,
        surrogate: &EmbeddingPoint,
        target_mu: f64,
        correction: Option<Vec<f64>>,
    ) -> Result<TrialPoint, ResolventError> {
        let centering = (target_mu != 0.0).then(|| {
            let mut target = vec![0.0; self.state.y().len()];
            self.scaling
                .centering_target(self.state.y(), target_mu, &mut target);
            target
        });
        let (rhs, r_tau) = self.trial_rhs(
            surrogate,
            target_mu,
            centering.as_deref(),
            correction.as_deref(),
        );
        if !r_tau.is_finite() || !target_mu.is_finite() || target_mu < 0.0 {
            return Err(ResolventError::InvalidTauPolynomial);
        }
        let (d, terms) = self.solve_kkt_columns(&rhs)?;
        let (mut z_at_tau_k, q_at_tau_k) = self.evaluate_at_tau_k(&d, rhs);
        let (delta_tau, tau) =
            self.solve_trial_tau(&mut z_at_tau_k, q_at_tau_k, &d, r_tau, target_mu, terms);
        let (embedding, dy) = self.recover_embedding(d, delta_tau, tau);
        let mut trial = TrialPoint {
            embedding,
            s: z_at_tau_k,
            dy,
        };
        self.recover_slack(
            &mut trial,
            surrogate,
            target_mu,
            centering.as_deref(),
            correction.as_deref(),
        );
        Ok(trial)
    }

    /// Eq. (30) gives r = (ρ − μ) ũ + (0, s_k + μ y_k⁻¹ + δ, 0).
    /// The RHS for z(τ_k) − z_k is (r_x, −r_y) + τ_k (−c, b) − K_k z_k.
    /// Form it using H y_k = s_k to cancel the slack terms.
    fn trial_rhs(
        &self,
        surrogate: &EmbeddingPoint,
        target_mu: f64,
        centering: Option<&[f64]>,
        correction: Option<&[f64]>,
    ) -> (Vec<f64>, f64) {
        let x_k = self.state.x();
        let y_k = self.state.y();
        let n = x_k.len();
        let m = y_k.len();
        let mut rhs = Vec::with_capacity(n + m);
        rhs.extend((0..n).map(|i| {
            let x = surrogate.x()[i];
            let r = -self.dual_residual[i] + self.shift * (x - x_k[i]);
            if target_mu == 0.0 {
                r
            } else {
                r - target_mu * x
            }
        }));
        rhs.extend((0..m).map(|i| {
            let y = surrogate.y()[i];
            let mut r = self.primal_rhs[i] - self.shift * (y - y_k[i]);
            if let Some(target) = centering {
                r = r + target_mu * y - target[i];
            }
            if let Some(values) = correction {
                r -= values[i];
            }
            r
        }));
        let r_tau = (self.shift - target_mu) * surrogate.tau;
        (rhs, r_tau)
    }

    /// Solve for z(τ_k) − z_k. Batch the first RHS with K_k z″ = (−c, b)
    /// from Eq. (27), then reuse z″ and its quadratic terms for the second trial.
    fn solve_kkt_columns(&mut self, rhs: &[f64]) -> Result<(Vec<f64>, DataColumnTerms), KktError> {
        if let Some(terms) = self.data_column_terms {
            let dz_at_tau_k = self.cache.solve(
                self.problem,
                self.scaling,
                self.shift,
                &self.d_diagonal,
                &self.d_diagonal,
                rhs,
            )?;
            return Ok((dz_at_tau_k, terms));
        }
        let dz_at_tau_k = self.cache.prepare_direction(
            self.problem,
            self.scaling,
            self.shift,
            &self.d_diagonal,
            rhs,
        )?;
        let (x2, y2) = self
            .cache
            .direction()
            .split_at(self.problem.variable_count());
        let terms = DataColumnTerms {
            theta_2: tau_leading_coefficient(self.scaling, self.shift, x2, y2, &self.d_diagonal),
            x2_px2: self
                .problem
                .p_mul_opt(x2)
                .as_ref()
                .map_or(0.0, |px2| dot(x2, px2)),
        };
        self.data_column_terms = Some(terms);
        Ok((dz_at_tau_k, terms))
    }

    /// Evaluate z(τ_k) = z_k + d and q(z(τ_k)) = cᵀx + bᵀy.
    fn evaluate_at_tau_k(&self, d: &[f64], mut trial_rhs: Vec<f64>) -> (Vec<f64>, f64) {
        // Reuse the RHS allocation. Computing q directly avoids applying a
        // potentially ill-conditioned cone scaling to the dual increment.
        for ((z, step), current) in trial_rhs.iter_mut().zip(d).zip(&self.state.embedding.xy) {
            *z = step + current;
        }
        let q = q_dot(self.problem, &trial_rhs);
        (trial_rhs, q)
    }

    fn solve_trial_tau(
        &self,
        z_at_tau_k: &mut [f64],
        q_at_tau_k: f64,
        d: &[f64],
        r_tau: f64,
        target_mu: f64,
        terms: DataColumnTerms,
    ) -> (f64, f64) {
        if let Some(step) = self.quadratic_tau_step(z_at_tau_k, q_at_tau_k, r_tau, target_mu, terms)
        {
            return step;
        }
        // Section 6.7 uses z′ = z(τ_k) − τ_k z″.
        let tau_k = self.state.tau();
        let z_prime = z_at_tau_k;
        for (value, &direction) in z_prime.iter_mut().zip(self.cache.direction()) {
            *value = (-tau_k).mul_add(direction, *value);
        }
        let tau = self.fallback_tau(z_prime, d, r_tau, target_mu);
        (tau - tau_k, tau)
    }

    /// For F(τ) = θ₂ τ² + θ₁ τ − θ₀, solve the translated polynomial
    /// θ₂ Δτ² + F′(τ_k) Δτ + F(τ_k) = 0.
    fn quadratic_tau_step(
        &self,
        z_at_tau_k: &[f64],
        q_at_tau_k: f64,
        r_tau: f64,
        mu: f64,
        terms: DataColumnTerms,
    ) -> Option<(f64, f64)> {
        let n = self.problem.variable_count();
        let tau_k = self.state.tau();
        let x_at_tau_k = &z_at_tau_k[..n];
        let g = self.shift * tau_k - r_tau - q_at_tau_k;
        // From Eq. (27), q(z″) = shift - θ₂ - (x″)ᵀ P x″. Reuse the
        // positive expression for θ₂ in the linear coefficient as well.
        let mut linear = terms.theta_2 * tau_k + g + tau_k * terms.x2_px2;
        let mut constant = tau_k * g - mu;
        if let Some(px_at_tau_k) = self.problem.p_mul_opt(x_at_tau_k) {
            linear -= 2.0 * dot(&self.cache.direction()[..n], &px_at_tau_k);
            constant -= dot(x_at_tau_k, &px_at_tau_k);
        }
        let delta_tau = quadratic_root(terms.theta_2, linear, constant, 1e-9)?;
        let tau = tau_k + delta_tau;
        if !tau.is_finite() || tau < -1e-10 {
            return None;
        }
        // Preserve the existing acceptance tolerance and zero clamp, while
        // retaining the computed increment when no clamp was needed.
        if tau < 0.0 {
            Some((-tau_k, 0.0))
        } else {
            Some((delta_tau, tau))
        }
    }

    fn fallback_tau(&self, z_prime: &[f64], d: &[f64], r_tau: f64, mu: f64) -> f64 {
        let n = self.problem.variable_count();
        let tau_k = self.state.tau();
        // First linearize xᵀPx at x_k and substitute z = z′ + τ z″.
        let x_k = self.state.x();
        let z_double_prime = self.cache.direction();
        let p_k = self.problem.p_mul_opt(x_k);
        let q_z_prime = q_dot(self.problem, z_prime);
        let q_z_double_prime = q_dot(self.problem, z_double_prime);
        let x_k_p_k = p_k.as_ref().map_or(0.0, |p| dot(x_k, p));
        let p_k_x_prime = p_k.as_ref().map_or(0.0, |p| dot(p, &z_prime[..n]));
        let p_k_x_double_prime = p_k.as_ref().map_or(0.0, |p| dot(p, &z_double_prime[..n]));
        let a = self.shift - q_z_double_prime;
        let b = -r_tau - q_z_prime - 2.0 * p_k_x_double_prime;
        let c = -mu + x_k_p_k - 2.0 * p_k_x_prime;
        let candidate = quadratic_root(a, b, c, 0.0).unwrap_or_else(|| {
            // Linearize g at u_k along Δz = d + Δτ z″ using the solved increment d.
            let q_z_k = dot(self.problem.c(), x_k) + dot(self.problem.b(), self.state.y());
            let q_d = q_dot(self.problem, d);
            let p_k_d_x = p_k.as_ref().map_or(0.0, |p| dot(p, &d[..n]));
            let g_k = self.shift * tau_k * tau_k - r_tau * tau_k - tau_k * q_z_k - mu - x_k_p_k;
            let numerator = g_k - tau_k * q_d - 2.0 * p_k_d_x;
            let denominator = 2.0 * self.shift * tau_k
                - r_tau
                - q_z_k
                - tau_k * q_z_double_prime
                - 2.0 * p_k_x_double_prime;
            if denominator.abs() < 1e-16 {
                tau_k
            } else {
                tau_k - numerator / denominator
            }
        });
        if candidate.is_finite() {
            candidate.max(0.1 * tau_k).min(10.0 * tau_k)
        } else {
            tau_k
        }
    }

    /// Recover Δz = (z(τ_k) − z_k) + Δτ z″ and the trial point z_k + Δz.
    fn recover_embedding(
        &self,
        dz_at_tau_k: Vec<f64>,
        delta_tau: f64,
        tau: f64,
    ) -> (EmbeddingPoint, Vec<f64>) {
        let n = self.problem.variable_count();
        let mut dz = dz_at_tau_k;
        for (value, &direction) in dz.iter_mut().zip(self.cache.direction()) {
            *value = delta_tau.mul_add(direction, *value);
        }
        // Keep the solved increment on coupled rows before rounding y_k + Δy.
        let coupled_dy = self.scaling.is_coupled().then(|| dz[n..].to_vec());
        let mut xy = dz;
        let (x, y) = xy.split_at_mut(n);
        crate::linear_algebra::add_assign(x, self.state.x());
        crate::linear_algebra::add_assign(y, self.state.y());
        let mut dy = y
            .iter()
            .zip(self.state.y())
            .map(|(trial, current)| trial - current)
            .collect::<Vec<_>>();
        if let Some(exact) = coupled_dy {
            self.scaling.adopt_coupled_rows(&mut dy, &exact);
        }
        (EmbeddingPoint { xy, x_len: n, tau }, dy)
    }

    /// On coupled rows, eliminate H Δy from Eq. (36) with the primal KKT
    /// equation. Near the SOC boundary, multiplying by H can amplify tiny
    /// errors in Δy. The equivalent expression is
    /// s = τ b − A x + ρ (y − ỹ) + μ ỹ, with ỹ the surrogate dual.
    fn recover_slack(
        &self,
        trial: &mut TrialPoint,
        surrogate: &EmbeddingPoint,
        target_mu: f64,
        centering: Option<&[f64]>,
        correction: Option<&[f64]>,
    ) {
        let TrialPoint { embedding, s, dy } = trial;
        if self.scaling.is_coupled() {
            matrix_mul_into(self.problem.a(), embedding.x(), s);
        } else {
            s.truncate(dy.len());
        }
        let diagonal = self.scaling.kkt_diagonal();
        for (rows, shape) in self.scaling.geometry().scaling_layout() {
            if shape.is_coupled() {
                for i in rows {
                    let y_tilde = surrogate.y()[i];
                    s[i] = embedding.tau.mul_add(self.problem.b()[i], -s[i])
                        + self.shift * (embedding.y()[i] - y_tilde)
                        + target_mu * y_tilde;
                }
            } else {
                // Diagonal rows retain the local complementarity equation.
                for i in rows {
                    let hdy = diagonal[i] * dy[i];
                    let value = centering.map_or(-hdy, |t| t[i] - hdy);
                    s[i] = correction.map_or(value, |c| c[i] + value);
                }
            }
        }
    }
}

/// shift + shift*||x||^2 + y'*(H + shift I)*y, without forming unweighted squares.
fn tau_leading_coefficient(
    scaling: &ConeScaling<'_>,
    shift: f64,
    x: &[f64],
    y: &[f64],
    d: &[f64],
) -> f64 {
    // Multiplying the nonnegative weight first avoids an intermediate square
    // overflowing/underflowing when the weighted square is representable.
    let primal = x
        .iter()
        .fold(shift, |sum, &value| sum + (shift * value) * value);
    scaling.shifted_quadratic_form(primal, shift, d, y)
}

/// q(z) = cᵀx + bᵀy for z = (x, y).
fn q_dot(problem: &Problem, vector: &[f64]) -> f64 {
    let (x, y) = vector.split_at(problem.variable_count());
    dot(problem.c(), x) + dot(problem.b(), y)
}

/// CPO3's Muller branch for general coefficient signs, without squaring
/// unscaled coefficients. Tolerances remain in the original coefficient units.
fn quadratic_root(a: f64, b: f64, c: f64, negative_discriminant_tolerance: f64) -> Option<f64> {
    if !a.is_finite() || !b.is_finite() || !c.is_finite() {
        return None;
    }
    let tau = if a.abs() < 1e-15 {
        if b.abs() < 1e-15 {
            return None;
        }
        -c / b
    } else if c == 0.0 {
        if b > 0.0 { 0.0 } else { -b / a }
    } else {
        let scale = a.abs().max(b.abs()).max(c.abs());
        let sqrt_scale = scale.sqrt();
        let sqrt_a = a.abs().sqrt();
        let sqrt_c = c.abs().sqrt();
        let sqrt_ac = (sqrt_a / sqrt_scale) * (sqrt_c / sqrt_scale);
        let abs_b = (b / scale).abs();
        let root = if a.is_sign_positive() != c.is_sign_positive() {
            // b^2 + 4 |ac|: hypot avoids both overflow and cancellation.
            abs_b.hypot(2.0 * sqrt_ac)
        } else {
            // Factoring the difference preserves its sign even when its
            // square would underflow. Compare sqrt(-D) in original units.
            let difference = abs_b - 2.0 * sqrt_ac;
            let magnitude = difference.abs().sqrt() * (abs_b + 2.0 * sqrt_ac).sqrt();
            if difference < 0.0 {
                if magnitude * scale > negative_discriminant_tolerance.sqrt() {
                    return None;
                }
                0.0
            } else {
                magnitude
            }
        };
        let q = 0.5 * (abs_b + root);
        if b > 0.0 {
            // c / (-q*scale), arranged so tiny c/scale is not erased.
            -c.signum() * (sqrt_c / sqrt_a) * (sqrt_ac / q)
        } else {
            // q*scale / a, without overflowing q*scale or underflowing a/scale.
            (q * sqrt_scale) / (a / sqrt_scale)
        }
    };
    tau.is_finite().then_some(tau)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Cone, CscMatrix, LinearSolver, cone::CompositeCone, linear_algebra::test_matrix};

    #[test]
    fn mixed_cone_trial_satisfies_the_complementarity_equation() {
        let problem = Problem::new(
            None,
            vec![1.0; 5],
            CscMatrix::identity(5).unwrap(),
            vec![0.0, 1.0, 4.0, 1.0, -1.0],
            vec![Cone::Zero(1), Cone::Nonnegative(1), Cone::SecondOrder(3)],
        )
        .unwrap();
        let geometry = CompositeCone::new(&problem).unwrap();
        let state = State::new(
            vec![0.5; 5],
            vec![0.0, 2.0, 3.0, -1.0, 0.5],
            vec![0.1, 1.0, 2.0, 0.5, 1.0],
            1.0,
        )
        .unwrap();
        let scaling = geometry.scaling(state.s(), state.y()).unwrap();
        let kkt = KktSettings::new(LinearSolver::Faer);
        let mut cache = KktCache::new();
        let mut resolvent =
            Resolvent::factor(&problem, &state, &scaling, 0.5, &kkt, &mut cache).unwrap();
        let predictor = resolvent.solve_trial(&state.embedding, 0.0, None).unwrap();
        let delta = vec![0.0, -0.1, 0.2, -0.3, 0.4];
        let corrector = resolvent
            .solve_trial(&predictor.embedding, 0.125, Some(delta.clone()))
            .unwrap();

        // Check the independent H Δy form on well-conditioned data.
        for (trial, mu) in [(&predictor, 0.0), (&corrector, 0.125)] {
            let mut hdy = vec![0.0; 5];
            let mut target = vec![0.0; 5];
            scaling.mul(&trial.dy, &mut hdy);
            scaling.centering_target(state.y(), mu, &mut target);
            for i in 0..5 {
                let correction = if mu == 0.0 { 0.0 } else { delta[i] };
                approx::assert_abs_diff_eq!(
                    trial.s[i] + hdy[i],
                    target[i] + correction,
                    epsilon = 1e-12
                );
            }
        }
    }

    #[test]
    fn first_order_tau_fallback_preserves_the_kkt_increment() {
        // Both quadratics have leading and linear coefficients below 1e-15.
        let rho = f64::EPSILON;
        let problem = Problem::new(
            Some(test_matrix(1, 1, vec![2.0 * rho]).unwrap()),
            vec![-rho],
            CscMatrix::zeros(1, 1).unwrap(),
            vec![0.0],
            vec![Cone::Nonnegative(1)],
        )
        .unwrap();
        let geometry = CompositeCone::new(&problem).unwrap();
        let state = State::new(vec![1.0], vec![rho], vec![1.0], 1.0).unwrap();
        let scaling = geometry.scaling(state.s(), state.y()).unwrap();
        let kkt = KktSettings::new(LinearSolver::Faer);
        let mut cache = KktCache::new();
        let mut resolvent =
            Resolvent::factor(&problem, &state, &scaling, rho, &kkt, &mut cache).unwrap();
        let surrogate = EmbeddingPoint {
            xy: vec![2.0_f64.next_down(), state.y()[0]],
            x_len: 1,
            tau: 0.0,
        };
        let trial = resolvent.solve_trial(&surrogate, 0.0, None).unwrap();

        // The KKT row gives 3ρ d_x = −ρ². The tangent equation gives
        // Δτ = 3 d_x / 2 = −ρ/2, exactly one float below 1 when added to τ_k.
        assert_eq!(trial.embedding.tau, 1.0_f64.next_down());
    }
}
