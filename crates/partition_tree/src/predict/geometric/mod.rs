//! Piecewise functions, probability laws, and composable fitted kernels on named axes.
//!
//! A region lists its constraints in the order of the corresponding domain. For
//! example, a law can be integrated, marginalized or conditioned without a tree:
//!
//! ```
//! use partition_tree::predict::geometric::{AxisSet, Distribution};
//! let counts = AxisSet::Integer { low: 1, high: 6 };
//! let die = Distribution::new(vec![("count".into(), counts.clone())],
//!                             vec![(vec![counts], 1.0)])?;
//! let high = [AxisSet::Integer { low: 5, high: 6 }];
//! let (restricted, probability) = die.condition_event(&high)?;
//! assert!((probability - 1.0 / 3.0).abs() < 1e-14);
//! assert_eq!(restricted.probability(&high)?, 1.0);
//! # Ok::<(), String>(())
//! ```
//!
//! Obtain a tree factor with [`PartitionTreePredictor::kernel`](crate::estimators::PartitionTreePredictor::kernel).
//! Use [`Kernel::then`] to wire its joint output into another factor. [`Kernel::restrict`]
//! fixes external observations and [`Kernel::visit_regions`] exposes the law on
//! each remaining input region. A composed kernel accepts the same operations.
mod geometry;
mod kernel;
mod law;
mod sweep;

pub use geometry::{AxisSet, Domain, Region, Value};
pub use kernel::Kernel;
pub use law::{Distribution, PiecewiseFunction};
