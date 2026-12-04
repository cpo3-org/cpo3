//! Closed-form trial point for the Josephy--Newton step (Proposition 5.1).
//!
//! Write z = (x, y). Proposition 5.1 gives z(τ) = z′ + τ z″.
//! With the same KKT matrix, we solve for d = z(τ_k) − z_k and recover
//! the step as Δz = d + Δτ z″. In the paper's formula, a large z″ amplifies
//! any rounding error in τ. Solving directly for Δτ = τ − τ_k lets us use
//! that small change even when τ_k + Δτ rounds back to τ_k.
//!
//! Both trials share the column z″. The cone scaling H represents the paper's D_k.

use std::cell::OnceCell;

use crate::linear_algebra::dot;
use thiserror::Error;

use super::{
    kkt_solver::{KktCache, KktError},
    state::State,
};

use crate::{
    Problem,
    cone::ConeScaling,
    linear_solvers::{KktSettings, LinearSystemError},
};

/// Failures while constructing or evaluating the resolvent.
#[derive(Clone, Debug, Error, PartialEq)]
pub(crate) enum ResolventError {
    #[error(transparent)]
    LinearSystem(#[from] LinearSystemError),
    #[error(transparent)]
    Kkt(#[from] KktError),
    #[error("the resolvent tau polynomial has invalid coefficients")]
    InvalidTauPolynomial,
}

impl ResolventError {
    /// Failures that a larger shift or best-effort refinement may cure.
    pub(crate) fn is_numerical(&self) -> bool {
        match self {
            Self::LinearSystem(error) => error.is_numerical(),
            Self::Kkt(error) => error.is_numerical(),
            Self::InvalidTauPolynomial => true,
        }
    }
}

/// The embedding point u = (x, y, τ) returned by Proposition 5.1.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct ResolventSolution {
    /// Contiguous primal/dual result, moved directly into an accepted State.
    pub(crate) xy: Vec<f64>,
    pub(crate) x_len: usize,
    /// Nonnegative subproblem candidate; the accepted iterate stays positive.
    pub(crate) tau: f64,
}

impl ResolventSolution {
    pub(crate) fn x(&self) -> &[f64] {
        &self.xy[..self.x_len]
    }

    pub(crate) fn y(&self) -> &[f64] {
        &self.xy[self.x_len..]
    }
}

/// Borrowed embedding coordinates used as the surrogate in Eq. (30).
pub(super) struct SurrogatePoint<'a> {
    pub(super) x: &'a [f64],
    pub(super) y: &'a [f64],
    pub(super) tau: f64,
}

impl<'a> From<&'a State> for SurrogatePoint<'a> {
    fn from(state: &'a State) -> Self {
        Self {
            x: state.x(),
            y: state.y(),
            tau: state.tau(),
        }
    }
}

impl<'a> From<&'a ResolventSolution> for SurrogatePoint<'a> {
    fn from(point: &'a ResolventSolution) -> Self {
        Self {
            x: point.x(),
            y: point.y(),
            tau: point.tau,
        }
    }
}

/// The undamped trial (x, s, y, τ), with the dual step used to recover s.
pub(super) struct TrialPoint {
    pub(super) embedding: ResolventSolution,
    pub(super) s: Vec<f64>,
    dy: Vec<f64>,
}

impl TrialPoint {
    /// Keep the embedding point as the surrogate and return (Δs, Δy).
    pub(super) fn into_steps(self, state: &State) -> (ResolventSolution, Vec<f64>, Vec<f64>) {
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
    /// Present only when the preconditioner modifies the true diagonal.
    d_factor: Option<Vec<f64>>,
    data_column_terms: Option<DataColumnTerms>,
    /// P x_k + Aᵀ y_k + c τ_k.
    dual_residual: Vec<f64>,
    /// b τ_k − A x_k.
    primal_rhs: Vec<f64>,
    state: &'a State,
    /// Computed only if a root fails; shared by subsequent RHS solves.
    fallback: OnceCell<TauFallback>,
}

struct TauFallback {
    q_direction: f64,
    px: Option<Vec<f64>>,
    q_z: f64,
    x_px: f64,
    px_kinv_q: f64,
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
        let d_factor = (kkt.diagonal_floor > shift).then(|| {
            h_diagonal
                .iter()
                .map(|h| (h + shift).max(kkt.diagonal_floor))
                .collect::<Vec<_>>()
        });
        let factor_diagonal = d_factor.as_deref().unwrap_or(&d_diagonal);
        cache.prepare(problem, scaling, shift, factor_diagonal, kkt)?;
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
            d_factor,
            data_column_terms: None,
            dual_residual,
            primal_rhs,
            state,
            fallback: OnceCell::new(),
        })
    }

    /// Solve the surrogate system (29) and recover its trial slack.
    pub(super) fn solve_trial<'s>(
        &mut self,
        surrogate: impl Into<SurrogatePoint<'s>>,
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
            surrogate.into(),
            target_mu,
            centering.as_deref(),
            correction.as_deref(),
        );
        if !r_tau.is_finite() || !target_mu.is_finite() || target_mu < 0.0 {
            return Err(ResolventError::InvalidTauPolynomial);
        }
        let (dz_at_tau_k, terms) = self.solve_kkt_columns(&rhs)?;
        let (delta_tau, tau) = self.solve_trial_tau(&dz_at_tau_k, r_tau, target_mu, terms);
        let (embedding, dy) = self.recover_embedding(dz_at_tau_k, delta_tau, tau);
        let s = self.recover_slack(&dy, centering.as_deref(), correction, rhs);
        Ok(TrialPoint { embedding, s, dy })
    }

    /// Eq. (30) gives r = (ρ − μ) ũ + (0, s_k + μ y_k⁻¹ + δ, 0).
    /// The RHS for z(τ_k) − z_k is (r_x, −r_y) + τ_k (−c, b) − K_k z_k.
    /// Form it using H y_k = s_k to cancel the slack terms.
    fn trial_rhs(
        &self,
        surrogate: SurrogatePoint<'_>,
        target_mu: f64,
        centering: Option<&[f64]>,
        correction: Option<&[f64]>,
    ) -> (Vec<f64>, f64) {
        let n = self.state.x().len();
        let m = self.state.y().len();
        let mut rhs = Vec::with_capacity(n + m);
        rhs.extend((0..n).map(|i| {
            let x = surrogate.x[i];
            let r = -self.dual_residual[i] + self.shift * (x - self.state.x()[i]);
            if target_mu == 0.0 {
                r
            } else {
                r - target_mu * x
            }
        }));
        rhs.extend((0..m).map(|i| {
            let y = surrogate.y[i];
            let mut r = self.primal_rhs[i] - self.shift * (y - self.state.y()[i]);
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
    fn solve_kkt_columns(
        &mut self,
        rhs: &[f64],
    ) -> Result<(Vec<f64>, DataColumnTerms), LinearSystemError> {
        let d_factor = self.d_factor.as_deref().unwrap_or(&self.d_diagonal);
        if let Some(terms) = self.data_column_terms {
            let dz_at_tau_k = self.cache.solve(
                self.problem,
                self.scaling,
                self.shift,
                &self.d_diagonal,
                d_factor,
                rhs,
            )?;
            return Ok((dz_at_tau_k, terms));
        }
        let dz_at_tau_k = self.cache.prepare_direction(
            self.problem,
            self.scaling,
            self.shift,
            &self.d_diagonal,
            d_factor,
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

    fn solve_trial_tau(
        &mut self,
        dz_at_tau_k: &[f64],
        r_tau: f64,
        target_mu: f64,
        terms: DataColumnTerms,
    ) -> (f64, f64) {
        let n = self.problem.variable_count();
        let tau_k = self.state.tau();
        let mut z_at_tau_k = self.cache.take_reconstruction();
        z_at_tau_k.clear();
        z_at_tau_k.extend_from_slice(dz_at_tau_k);
        let (x, y) = z_at_tau_k.split_at_mut(n);
        crate::linear_algebra::add_assign(x, self.state.x());
        crate::linear_algebra::add_assign(y, self.state.y());
        let solution = self
            .quadratic_tau_step(&z_at_tau_k, r_tau, target_mu, terms)
            .unwrap_or_else(|| {
                // Section 6.7 uses z′ = z(τ_k) − τ_k z″.
                let z_prime = &mut z_at_tau_k;
                for (value, &direction) in z_prime.iter_mut().zip(self.cache.direction()) {
                    *value = (-tau_k).mul_add(direction, *value);
                }
                let tau = self.linearized_tau(z_prime, r_tau, target_mu);
                (tau - tau_k, tau)
            });
        self.cache.put_reconstruction(z_at_tau_k);
        solution
    }

    /// For F(τ) = θ₂ τ² + θ₁ τ − θ₀, solve the translated polynomial
    /// θ₂ Δτ² + F′(τ_k) Δτ + F(τ_k) = 0.
    fn quadratic_tau_step(
        &self,
        z_at_tau_k: &[f64],
        r_tau: f64,
        mu: f64,
        terms: DataColumnTerms,
    ) -> Option<(f64, f64)> {
        let n = self.problem.variable_count();
        let tau_k = self.state.tau();
        let x_at_tau_k = &z_at_tau_k[..n];
        let q_at_tau_k = q_dot(self.problem, z_at_tau_k);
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

    fn linearized_tau(&self, z_prime: &[f64], r_tau: f64, mu: f64) -> f64 {
        let q_z_prime = q_dot(self.problem, z_prime);
        let n = self.problem.variable_count();
        let tau = self.state.tau();
        let cached = self.fallback.get_or_init(|| {
            let px = self.problem.p_mul_opt(self.state.x());
            TauFallback {
                q_direction: q_dot(self.problem, self.cache.direction()),
                q_z: dot(self.problem.c(), self.state.x()) + dot(self.problem.b(), self.state.y()),
                x_px: px.as_ref().map_or(0.0, |px| dot(self.state.x(), px)),
                px_kinv_q: px
                    .as_ref()
                    .map_or(0.0, |px| -dot(px, &self.cache.direction()[..n])),
                px,
            }
        });
        let q_kinv_q = -cached.q_direction;
        let px_kinv_r = cached.px.as_ref().map_or(0.0, |px| dot(px, &z_prime[..n]));
        // Linearize x'Px at the current x but retain the quadratic in tau.
        // Unlike the primary solve, any finite root is clamped to the bounds.
        let candidate = quadratic_root(
            self.shift + q_kinv_q,
            -r_tau - q_z_prime + 2.0 * cached.px_kinv_q,
            -mu + cached.x_px - 2.0 * px_kinv_r,
            0.0,
        );
        if let Some(candidate) = candidate {
            return candidate.max(0.1 * tau).min(10.0 * tau);
        }

        // If that quadratic fails, take CPO3's first-order correction.
        let q_rz = q_z_prime - tau * q_kinv_q - cached.q_z;
        let px_rz = px_kinv_r - tau * cached.px_kinv_q - cached.x_px;
        // r_tau retains the caller's anchor even though we linearize at state.
        let g = self.shift * tau * tau - r_tau * tau - tau * cached.q_z - mu - cached.x_px;
        let num = g - tau * q_rz - 2.0 * px_rz;
        let den =
            2.0 * self.shift * tau - r_tau - cached.q_z + tau * q_kinv_q + 2.0 * cached.px_kinv_q;
        let candidate = tau + if den.abs() < 1e-16 { 0.0 } else { -num / den };
        if !candidate.is_finite() {
            return tau;
        }
        candidate.max(0.1 * tau).min(10.0 * tau)
    }

    /// Recover Δz = (z(τ_k) − z_k) + Δτ z″ and the trial point z_k + Δz.
    fn recover_embedding(
        &self,
        dz_at_tau_k: Vec<f64>,
        delta_tau: f64,
        tau: f64,
    ) -> (ResolventSolution, Vec<f64>) {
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
        (ResolventSolution { xy, x_len: n, tau }, dy)
    }

    /// Recover s = μ y_k⁻¹ − H Δy + δ (Eq. 36), reusing the RHS buffer for H Δy.
    fn recover_slack(
        &self,
        dy: &[f64],
        centering: Option<&[f64]>,
        correction: Option<Vec<f64>>,
        mut rhs: Vec<f64>,
    ) -> Vec<f64> {
        rhs.truncate(dy.len());
        self.scaling.mul(dy, &mut rhs);
        let slack = rhs
            .into_iter()
            .enumerate()
            .map(|(i, h_dy)| match centering {
                Some(target) => target[i] - h_dy,
                None => -h_dy,
            });
        if let Some(mut correction) = correction {
            for (value, s) in correction.iter_mut().zip(slack) {
                *value += s;
            }
            correction
        } else {
            slack.collect()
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
