//! Cone blocks: the public descriptors and one implementation file per cone.
//!
//! The interior-point method reaches cones only through [`CompositeCone`], which
//! forwards each operation to the [`ConeKernel`] of every block. To add a cone,
//! implement [`ConeKernel`] in its own file, then register it in this file: a
//! [`Cone`] variant with its name and dimensions, a [`SupportedCone`] variant,
//! and its presolve conversions.

mod composite;
mod kernel;
mod nonnegative;
mod positive_semidefinite;
mod psd_coordinates;
pub(crate) use psd_coordinates::PsdCoordinates;
mod scaling;
mod second_order;
mod zero;

use ::presolve as native;

pub(crate) use composite::{CompositeCone, CompositeConeError};
use kernel::{BlockScaling, ConeKernel};
pub(crate) use kernel::{ConeSide, ScalingShape, StepFractions};
use nonnegative::NonnegativeCone;
use positive_semidefinite::PositiveSemidefiniteCone;
pub(crate) use scaling::ConeScaling;
use second_order::SecondOrderCone;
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
    /// A positive-semidefinite cone of the given matrix order. Pack the upper
    /// triangle by columns, multiplying off-diagonal entries by `sqrt(2)`.
    PositiveSemidefinite(usize),
}

impl Cone {
    /// Return the number of rows occupied by this cone block.
    #[must_use]
    pub fn vector_dim(&self) -> usize {
        match *self {
            Self::Zero(dim) | Self::Nonnegative(dim) | Self::SecondOrder(dim) => dim,
            Self::PositiveSemidefinite(order) => order.strict_mul(order.strict_add(1)) / 2,
        }
    }

    pub(crate) fn parameter(&self) -> usize {
        match *self {
            Self::Zero(value)
            | Self::Nonnegative(value)
            | Self::SecondOrder(value)
            | Self::PositiveSemidefinite(value) => value,
        }
    }

    /// Return the stable lowercase name of this cone type.
    pub fn name(&self) -> &'static str {
        match self {
            Self::Zero(_) => "zero",
            Self::Nonnegative(_) => "nonnegative",
            Self::SecondOrder(_) => "second_order",
            Self::PositiveSemidefinite(_) => "positive_semidefinite",
        }
    }

    /// Inverse of [`Cone::name`] and [`Cone::parameter`].
    #[cfg(feature = "python")]
    pub(crate) fn from_name(name: &str, parameter: usize) -> Option<Self> {
        Some(match name {
            "zero" => Self::Zero(parameter),
            "nonnegative" => Self::Nonnegative(parameter),
            "second_order" => Self::SecondOrder(parameter),
            "positive_semidefinite" => Self::PositiveSemidefinite(parameter),
            _ => return None,
        })
    }

    /// How this block is expressed to the native presolver.
    pub(crate) fn presolve_form(&self) -> PresolveForm {
        match *self {
            Self::Zero(_) => PresolveForm::Equality,
            Self::Nonnegative(_) => PresolveForm::UpperBound,
            Self::SecondOrder(dim) => PresolveForm::Conic(native::problem::Cone::SecondOrder(dim)),
            Self::PositiveSemidefinite(order) => {
                PresolveForm::Conic(native::problem::Cone::PositiveSemidefinite { order })
            }
        }
    }

    /// Convert a cone block emitted by the native presolver.
    pub(crate) fn from_presolve(cone: native::problem::Cone) -> Option<Self> {
        Some(match cone {
            native::problem::Cone::Zero(dim) => Self::Zero(dim),
            native::problem::Cone::Nonnegative(dim) => Self::Nonnegative(dim),
            native::problem::Cone::SecondOrder(dim) => Self::SecondOrder(dim),
            native::problem::Cone::PositiveSemidefinite { order } => {
                Self::PositiveSemidefinite(order)
            }
            _ => return None,
        })
    }
}

/// How a cone block crosses the native presolve boundary.
pub(crate) enum PresolveForm {
    /// Each row is the linear equality `(Ax)_i = b_i`.
    Equality,
    /// Each row is the linear inequality `(Ax)_i <= b_i`.
    UpperBound,
    /// The block passes through as one native cone.
    Conic(native::problem::Cone),
}

/// The implemented cones, one variant per implementation file.
#[derive(Clone, Debug, PartialEq, Eq)]
enum SupportedCone {
    Zero(ZeroCone),
    Nonnegative(NonnegativeCone),
    SecondOrder(SecondOrderCone),
    PositiveSemidefinite(PositiveSemidefiniteCone),
}

impl SupportedCone {
    /// The implementation for a public cone descriptor, if one exists.
    fn new(cone: &Cone) -> Option<Self> {
        match *cone {
            Cone::Zero(_) => Some(Self::Zero(ZeroCone)),
            Cone::Nonnegative(dim) => Some(Self::Nonnegative(NonnegativeCone::new(dim))),
            Cone::SecondOrder(dim) => Some(Self::SecondOrder(SecondOrderCone::new(dim))),
            Cone::PositiveSemidefinite(n) => {
                Some(Self::PositiveSemidefinite(PositiveSemidefiniteCone::new(n)))
            }
        }
    }

    fn kernel(&self) -> &dyn ConeKernel {
        match self {
            Self::Zero(cone) => cone,
            Self::Nonnegative(cone) => cone,
            Self::SecondOrder(cone) => cone,
            Self::PositiveSemidefinite(cone) => cone,
        }
    }
}

#[cfg(test)]
pub(crate) fn test_geometry(cones: Vec<Cone>) -> CompositeCone {
    let dim = cones.iter().map(Cone::vector_dim).sum();
    let problem = crate::Problem::new(
        None,
        vec![],
        crate::CscMatrix::zeros(dim, 0).unwrap(),
        vec![0.0; dim],
        cones,
    )
    .unwrap();
    CompositeCone::new(&problem).unwrap()
}
