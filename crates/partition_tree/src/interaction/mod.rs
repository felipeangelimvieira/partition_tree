//! Splits on a pair of features (`docs/interaction-splits.md`).
//!
//! [`rule`] holds the two-column cell rule ([`PairRule`]) that a fitted pair
//! split stores and routes rows through.

pub mod rule;

pub use rule::{CompiledPairRef, PairCut, PairCutKind, PairRule, rule_contains_row};

/// Cell key of a pair split on `(a, b)`.
pub fn pair_key(a: &str, b: &str) -> String {
    format!("{a} × {b}")
}
