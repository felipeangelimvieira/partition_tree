//! Rule types for v2 partition tree.
//!
//! ## `DynRule` — dtype-erased rule trait
//!
//! [`DynRule`] is the trait-object interface that replaces the two-variant
//! `RuleType` enum. Every rule stored in a [`Cell`](super::cell::Cell) is a
//! `Box<dyn DynRule>`, so adding a new dtype never requires touching
//! downstream match arms.
//!
//! Concrete implementations:
//!
//! | Type                    | Represents                                   | Volume                     |
//! |-------------------------|----------------------------------------------|----------------------------|
//! | [`ContinuousInterval`]  | Half-open interval $[\text{lo}, \text{hi})$  | $\text{hi} - \text{lo}$    |
//! | [`BelongsTo`]           | Set of categorical codes                     | \|active set\|             |
//!
//! ## `DynValue` — dtype-erased sample value
//!
//! [`DynValue`] carries a single sample value for rule evaluation and
//! map-based prediction without requiring separate per-dtype maps.
use std::fmt;

// Re-export the v1 rule types unchanged
pub use crate::rules::{
    BelongsTo, BelongsToGeneric, ContinuousInterval, IntegerInterval, QuantizedContinuousInterval,
    Rule, RuleValue,
};

// ---------------------------------------------------------------------------
// DynValue — dtype-erased sample value
// ---------------------------------------------------------------------------

/// A single sample value, dtype-erased.
///
/// Used in [`DynRule::contains`] and in map-based prediction
/// ([`Tree::predict_leaf_from_map`](super::tree::Tree::predict_leaf_from_map)).
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub enum DynValue {
    /// Continuous (f64) value.
    Continuous(f64),
    /// Categorical code (usize).
    Categorical(usize),
    /// Integer (i64) value.
    Integer(i64),
}

// ---------------------------------------------------------------------------
// DynRule trait
// ---------------------------------------------------------------------------

/// Dtype-erased rule trait stored in [`Cell`](super::cell::Cell).
///
/// Implementors must provide membership testing, volume computation,
/// and cloneability so that cells can be cheaply duplicated during
/// tree construction.
///
/// # Thread Safety
///
/// Must be `Send + Sync` for parallel split search.
pub trait DynRule: Send + Sync + fmt::Debug + fmt::Display {
    /// Raw volume of the rule (interval length, set cardinality, etc.).
    fn volume(&self) -> f64;

    /// Volume of the full domain this rule was derived from.
    ///
    /// For continuous rules this is `domain.1 - domain.0`.
    /// For categorical rules this is the total number of categories.
    /// For integer rules this is `domain.1 - domain.0 + 1`.
    fn domain_volume(&self) -> f64;

    /// Mean vector representation (used for downstream decoding).
    fn mean(&self) -> Vec<f64>;

    /// Whether this rule accepts null / missing values.
    fn accept_none(&self) -> bool;

    /// Evaluate membership for a (possibly null) sample value.
    ///
    /// Returns `true` if the value belongs to this rule's region,
    /// or if the value is `None` and [`accept_none`](DynRule::accept_none) is set.
    fn contains(&self, value: Option<&DynValue>) -> bool;

    /// Clone this rule into a new `Box`.
    fn clone_box(&self) -> Box<dyn DynRule>;

    /// Downcast helper — returns `self` as `&dyn Any` for rare cases
    /// where concrete access is needed (e.g., display of split thresholds).
    fn as_any(&self) -> &dyn std::any::Any;

    /// Whether this rule represents a continuous coordinate.
    fn is_continuous(&self) -> bool;
}

impl Clone for Box<dyn DynRule> {
    fn clone(&self) -> Self {
        self.clone_box()
    }
}

// ---------------------------------------------------------------------------
// DynRule impl for ContinuousInterval
// ---------------------------------------------------------------------------

impl DynRule for ContinuousInterval {
    fn volume(&self) -> f64 {
        <ContinuousInterval as Rule<f64>>::volume(self)
    }

    fn domain_volume(&self) -> f64 {
        (self.domain.1 - self.domain.0).abs()
    }

    fn mean(&self) -> Vec<f64> {
        <ContinuousInterval as Rule<f64>>::mean(self)
    }

    fn accept_none(&self) -> bool {
        self.accept_none
    }

    fn contains(&self, value: Option<&DynValue>) -> bool {
        match value {
            None => self.accept_none,
            Some(DynValue::Continuous(v)) => {
                <ContinuousInterval as Rule<f64>>::_evaluate(self, &Some(*v))
            }
            Some(_) => false,
        }
    }

    fn clone_box(&self) -> Box<dyn DynRule> {
        Box::new(self.clone())
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn is_continuous(&self) -> bool {
        true
    }
}

// ---------------------------------------------------------------------------
// DynRule impl for BelongsTo
// ---------------------------------------------------------------------------

impl DynRule for BelongsTo {
    fn volume(&self) -> f64 {
        <BelongsTo as Rule<usize>>::volume(self)
    }

    fn domain_volume(&self) -> f64 {
        self.domain.len() as f64
    }

    fn mean(&self) -> Vec<f64> {
        <BelongsTo as Rule<usize>>::mean(self)
    }

    fn accept_none(&self) -> bool {
        self.accept_none
    }

    fn contains(&self, value: Option<&DynValue>) -> bool {
        match value {
            None => self.accept_none,
            Some(DynValue::Categorical(v)) => {
                <BelongsTo as Rule<usize>>::_evaluate(self, &Some(*v))
            }
            Some(_) => false,
        }
    }

    fn clone_box(&self) -> Box<dyn DynRule> {
        Box::new(self.clone())
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn is_continuous(&self) -> bool {
        false
    }
}

// ---------------------------------------------------------------------------
// DynRule impl for IntegerInterval
// ---------------------------------------------------------------------------

impl DynRule for IntegerInterval {
    fn volume(&self) -> f64 {
        <IntegerInterval as Rule<i64>>::volume(self)
    }

    fn domain_volume(&self) -> f64 {
        let (lo, hi) = self.domain;
        if hi < lo {
            0.0
        } else {
            (hi as f64) - (lo as f64) + 1.0
        }
    }

    fn mean(&self) -> Vec<f64> {
        <IntegerInterval as Rule<i64>>::mean(self)
    }

    fn accept_none(&self) -> bool {
        self.accept_none
    }

    fn contains(&self, value: Option<&DynValue>) -> bool {
        match value {
            None => self.accept_none,
            Some(DynValue::Integer(v)) => {
                <IntegerInterval as Rule<i64>>::_evaluate(self, &Some(*v))
            }
            Some(_) => false,
        }
    }

    fn clone_box(&self) -> Box<dyn DynRule> {
        Box::new(self.clone())
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn is_continuous(&self) -> bool {
        false
    }
}

// ---------------------------------------------------------------------------
// DynRule impl for QuantizedContinuousInterval
// ---------------------------------------------------------------------------

impl DynRule for QuantizedContinuousInterval {
    fn volume(&self) -> f64 {
        <QuantizedContinuousInterval as Rule<f64>>::volume(self)
    }

    fn domain_volume(&self) -> f64 {
        let (lo, hi) = self.domain;
        if hi < lo {
            0.0
        } else {
            ((hi as f64) - (lo as f64) + 1.0) * self.resolution
        }
    }

    fn mean(&self) -> Vec<f64> {
        <QuantizedContinuousInterval as Rule<f64>>::mean(self)
    }

    fn accept_none(&self) -> bool {
        self.accept_none
    }

    fn contains(&self, value: Option<&DynValue>) -> bool {
        match value {
            None => self.accept_none,
            Some(DynValue::Continuous(v)) => {
                <QuantizedContinuousInterval as Rule<f64>>::_evaluate(self, &Some(*v))
            }
            Some(_) => false,
        }
    }

    fn clone_box(&self) -> Box<dyn DynRule> {
        Box::new(self.clone())
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn is_continuous(&self) -> bool {
        true
    }
}
