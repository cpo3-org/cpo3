//! Each [`Cone`] block uses a [`ConeKernel`] for its numerical operations.
//! [`CompositeCone`] selects the kernels and lays out their rows once per problem.

mod composite;
mod kernel;
mod lorentz;
mod nonnegative;
#[cfg_attr(
    not(test),
    expect(dead_code, reason = "PSD geometry awaits the scaling kernel")
)]
mod positive_semidefinite;
mod scaling;
mod zero;

pub(crate) use composite::{CompositeCone, CompositeConeError};
use kernel::{BlockScaling, ConeKernel};
pub(crate) use kernel::{ConeSide, ScalingShape, StepFractions};
use lorentz::LorentzCone;
use nonnegative::NonnegativeCone;
pub(crate) use scaling::ConeScaling;
use zero::ZeroCone;

pub(crate) const INTERIOR_FLOOR: f64 = 1e-32;

/// A cone block occupying consecutive rows of `A` and `b`.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Cone {
    /// Equality constraints.
    Zero(usize),
    /// The nonnegative orthant of the given dimension.
    Nonnegative(usize),
    /// A second-order cone of the given vector dimension.
    SecondOrder(usize),
    /// A rotated second-order cone `(u, v, w)` with `u, v >= 0` and `2uv >= ‖w‖²`.
    RotatedSecondOrder(usize),
}

impl Cone {
    /// Return the number of rows occupied by this cone block.
    #[must_use]
    pub fn vector_dim(&self) -> usize {
        match *self {
            Self::Zero(dim)
            | Self::Nonnegative(dim)
            | Self::SecondOrder(dim)
            | Self::RotatedSecondOrder(dim) => dim,
        }
    }

    /// Return the stable lowercase name of this cone type.
    pub fn name(&self) -> &'static str {
        match self {
            Self::Zero(_) => "zero",
            Self::Nonnegative(_) => "nonnegative",
            Self::SecondOrder(_) => "second_order",
            Self::RotatedSecondOrder(_) => "rotated_second_order",
        }
    }
}

#[cfg(test)]
pub(crate) fn test_cone(cones: Vec<Cone>) -> CompositeCone {
    let dim = cones.iter().map(Cone::vector_dim).sum();
    let problem = crate::Problem::new(
        None,
        vec![],
        crate::CscMatrix::zeros(dim, 0).unwrap(),
        vec![0.0; dim],
        cones,
    )
    .unwrap();
    CompositeCone::new(&problem)
}
