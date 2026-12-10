//! Two-column cell rule for pair ("interaction") splits.
//!
//! A [`PairRule`] constrains a *pair* of columns jointly — it cannot be
//! evaluated from either column's value alone, unlike every other
//! [`DynRule`](crate::rule::DynRule) implementation. [`rule_contains_row`]
//! is the row-membership entry point that knows how to fetch both values
//! for a pair rule (and just the one value, under `key`, for every other
//! rule kind).

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt;

use serde::{Deserialize, Serialize};

use crate::dataset_view::ColumnView;
use crate::rule::{DynRule, DynValue};

/// The two ways a fitted pair split can cut `(A, B)`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum PairCutKind {
    /// Level combinations `(code_a, code_b)` on the left; `right` lists the
    /// other combinations seen at fit time.
    CatCat {
        left: BTreeSet<(usize, usize)>,
        right: BTreeSet<(usize, usize)>,
    },
    /// Left iff the ordered value is `<= thresholds[code_a]`; `±inf` allowed.
    CatOrd { thresholds: BTreeMap<usize, f64> },
}

/// One cut of a pair split: which side of `(A, B)` is "left", plus the
/// routing for values this cut did not see at fit time.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PairCut {
    pub kind: PairCutKind,
    /// Side for a row with a missing value in either column.
    pub none_to_left: bool,
    /// Side for a category / combination not seen at fit time.
    pub unseen_to_left: bool,
}

impl PairCut {
    /// Whether `(a, b)` is on the left side of this cut.
    ///
    /// # Panics
    ///
    /// Panics if `a`/`b` carry a dtype combination the cut kind cannot
    /// interpret (e.g. `CatCat` fed a continuous value). Single-column rules
    /// (`ContinuousInterval`, `IntegerInterval`, `BelongsTo`) return `false`
    /// on a dtype mismatch instead; `PairCut` panics because, at predict
    /// time, a mismatch here means the predict frame's schema does not
    /// match the frame the tree was fit on — a bug to surface loudly, not a
    /// data value to route.
    pub fn goes_left(&self, a: Option<&DynValue>, b: Option<&DynValue>) -> bool {
        let (a, b) = match (a, b) {
            (Some(a), Some(b)) => (a, b),
            _ => return self.none_to_left,
        };
        match &self.kind {
            PairCutKind::CatCat { left, right } => match (a, b) {
                (DynValue::Categorical(x), DynValue::Categorical(y)) => {
                    let pair = (*x, *y);
                    if left.contains(&pair) {
                        true
                    } else if right.contains(&pair) {
                        false
                    } else {
                        self.unseen_to_left
                    }
                }
                (a, b) => panic!(
                    "PairCut::CatCat needs (Categorical, Categorical), got ({:?}, {:?})",
                    a, b
                ),
            },
            PairCutKind::CatOrd { thresholds } => match a {
                DynValue::Categorical(x) => {
                    let v = match b {
                        DynValue::Continuous(f) => *f,
                        DynValue::Integer(i) => *i as f64,
                        b => panic!(
                            "PairCut::CatOrd needs (Categorical, Continuous|Integer), got (Categorical, {:?})",
                            b
                        ),
                    };
                    thresholds.get(x).map_or(self.unseen_to_left, |t| v <= *t)
                }
                a => panic!(
                    "PairCut::CatOrd needs (Categorical, Continuous|Integer), got ({:?}, ..)",
                    a
                ),
            },
        }
    }
}

/// Two-column cell rule: a conjunction of [`PairCut`]s over the pair of
/// columns `cols`. A dtype mismatch between a constraint and the row being
/// tested panics via [`PairCut::goes_left`] rather than returning `false`
/// the way single-column rules do; see that method's doc for why.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PairRule {
    pub cols: [String; 2],
    /// Conjunction of cuts; `true` = this rule is the cut's left side.
    pub constraints: Vec<(PairCut, bool)>,
}

impl PairRule {
    pub fn new(cols: [String; 2], cut: PairCut, left: bool) -> Self {
        Self {
            cols,
            constraints: vec![(cut, left)],
        }
    }

    /// Whether `(a, b)` satisfies every constraint.
    pub fn contains_pair(&self, a: Option<&DynValue>, b: Option<&DynValue>) -> bool {
        self.constraints
            .iter()
            .all(|(cut, left)| cut.goes_left(a, b) == *left)
    }

    /// Conjunction of `self` and `other`, which must constrain the same
    /// column pair.
    pub fn intersect(&self, other: &PairRule) -> PairRule {
        assert_eq!(
            self.cols, other.cols,
            "PairRule::intersect requires matching column pairs"
        );
        let mut constraints = self.constraints.clone();
        constraints.extend(other.constraints.iter().cloned());
        PairRule {
            cols: self.cols.clone(),
            constraints,
        }
    }
}

impl fmt::Display for PairRule {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "({}, {}) \u{2208} pair-cut[{}]",
            self.cols[0],
            self.cols[1],
            self.constraints.len()
        )
    }
}

impl DynRule for PairRule {
    fn volume(&self) -> f64 {
        1.0
    }

    fn domain_volume(&self) -> f64 {
        1.0
    }

    fn relative_volume(&self) -> f64 {
        1.0
    }

    fn phi_volume(&self) -> f64 {
        1.0
    }

    fn mean(&self) -> Vec<f64> {
        vec![]
    }

    fn accept_none(&self) -> bool {
        self.constraints
            .iter()
            .all(|(cut, left)| cut.none_to_left == *left)
    }

    fn contains(&self, _value: Option<&DynValue>) -> bool {
        panic!(
            "PairRule on (a, b) needs both column values; route with interaction::rule_contains_row"
        )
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

/// Membership of one row in `rule`, stored under cell key `key`.
/// `value_of(column)` returns that row's value. Pair rules read both of their
/// columns; every other rule reads `key`.
pub fn rule_contains_row(
    rule: &dyn DynRule,
    key: &str,
    value_of: &dyn Fn(&str) -> Option<DynValue>,
) -> bool {
    match rule.as_any().downcast_ref::<PairRule>() {
        Some(pair) => {
            let a = value_of(&pair.cols[0]);
            let b = value_of(&pair.cols[1]);
            pair.contains_pair(a.as_ref(), b.as_ref())
        }
        None => rule.contains(value_of(key).as_ref()),
    }
}

/// A pair rule's two feature indices plus the rule itself, resolved once
/// (at tree-compile time) so a compiled routing site never downcasts a rule
/// or looks up a column name by string per row.
pub struct CompiledPairRef<'a> {
    idx: [Option<usize>; 2],
    rule: &'a PairRule,
}

impl<'a> CompiledPairRef<'a> {
    /// Downcast `rule` to a [`PairRule`] and resolve its two columns against
    /// `feature_index`. Returns `None` when `rule` isn't a pair rule.
    pub fn compile(rule: &'a dyn DynRule, feature_index: &HashMap<&str, usize>) -> Option<Self> {
        let pair = rule.as_any().downcast_ref::<PairRule>()?;
        Some(Self {
            idx: [
                feature_index.get(pair.cols[0].as_str()).copied(),
                feature_index.get(pair.cols[1].as_str()).copied(),
            ],
            rule: pair,
        })
    }

    /// Row membership, reading both feature columns by their compiled index.
    pub fn contains(&self, feature_views: &[&dyn ColumnView], row_idx: usize) -> bool {
        let [ia, ib] = self.idx;
        self.rule.contains_pair(
            ia.and_then(|i| feature_views[i].get_dyn_value(row_idx))
                .as_ref(),
            ib.and_then(|i| feature_views[i].get_dyn_value(row_idx))
                .as_ref(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rule::{DynRule, DynValue};

    fn cat(c: usize) -> Option<DynValue> {
        Some(DynValue::Categorical(c))
    }
    fn num(v: f64) -> Option<DynValue> {
        Some(DynValue::Continuous(v))
    }
    fn cols() -> [String; 2] {
        ["a".to_string(), "b".to_string()]
    }

    fn cat_cat_cut() -> PairCut {
        PairCut {
            kind: PairCutKind::CatCat {
                left: [(0, 1), (1, 0)].into_iter().collect(),
                right: [(0, 0), (1, 1)].into_iter().collect(),
            },
            none_to_left: false,
            unseen_to_left: true,
        }
    }

    #[test]
    fn cat_cat_routes_seen_unseen_and_missing() {
        let cut = cat_cat_cut();
        assert!(cut.goes_left(cat(0).as_ref(), cat(1).as_ref()));
        assert!(!cut.goes_left(cat(1).as_ref(), cat(1).as_ref()));
        assert!(
            cut.goes_left(cat(7).as_ref(), cat(0).as_ref()),
            "unseen goes to unseen_to_left side"
        );
        assert!(
            !cut.goes_left(None, cat(0).as_ref()),
            "missing goes to none_to_left side"
        );
        assert!(!cut.goes_left(cat(0).as_ref(), None));
    }

    #[test]
    fn cat_ord_routes_by_per_category_threshold() {
        let cut = PairCut {
            kind: PairCutKind::CatOrd {
                thresholds: [(0, 0.3), (1, f64::INFINITY), (2, f64::NEG_INFINITY)]
                    .into_iter()
                    .collect(),
            },
            none_to_left: true,
            unseen_to_left: false,
        };
        assert!(cut.goes_left(cat(0).as_ref(), num(0.3).as_ref()));
        assert!(!cut.goes_left(cat(0).as_ref(), num(0.31).as_ref()));
        assert!(cut.goes_left(cat(1).as_ref(), num(1e9).as_ref()));
        assert!(!cut.goes_left(cat(2).as_ref(), num(-1e9).as_ref()));
        assert!(cut.goes_left(cat(0).as_ref(), Some(DynValue::Integer(0)).as_ref()));
        assert!(!cut.goes_left(cat(9).as_ref(), num(0.0).as_ref()));
        assert!(cut.goes_left(cat(0).as_ref(), None));
    }

    #[test]
    fn left_and_right_rules_partition_every_input() {
        let l = PairRule::new(cols(), cat_cat_cut(), true);
        let r = PairRule::new(cols(), cat_cat_cut(), false);
        for a in [None, cat(0), cat(1), cat(5)] {
            for b in [None, cat(0), cat(1), cat(5)] {
                assert_ne!(
                    l.contains_pair(a.as_ref(), b.as_ref()),
                    r.contains_pair(a.as_ref(), b.as_ref())
                );
            }
        }
        assert_eq!(l.accept_none(), false);
        assert_eq!(r.accept_none(), true);
    }

    #[test]
    fn intersect_is_conjunction() {
        let first = PairRule::new(cols(), cat_cat_cut(), true);
        let second = PairRule::new(
            cols(),
            PairCut {
                kind: PairCutKind::CatCat {
                    left: [(0, 1)].into_iter().collect(),
                    right: [(1, 0)].into_iter().collect(),
                },
                none_to_left: false,
                unseen_to_left: false,
            },
            true,
        );
        let both = first.intersect(&second);
        assert!(both.contains_pair(cat(0).as_ref(), cat(1).as_ref()));
        assert!(!both.contains_pair(cat(1).as_ref(), cat(0).as_ref()));
    }

    #[test]
    fn rule_contains_row_reads_both_pair_columns() {
        let rule = PairRule::new(cols(), cat_cat_cut(), true);
        let row = |name: &str| match name {
            "a" => cat(0),
            "b" => cat(1),
            _ => None,
        };
        assert!(rule_contains_row(&rule, "a × b", &row));
        let interval = crate::rules::ContinuousInterval::new(0.0, 1.0, true, true, None, false);
        let row = |name: &str| if name == "x" { num(0.5) } else { None };
        assert!(rule_contains_row(&interval, "x", &row));
    }

    #[test]
    #[should_panic(expected = "needs both column values")]
    fn single_value_contains_is_a_routing_bug() {
        PairRule::new(cols(), cat_cat_cut(), true).contains(None);
    }

    #[test]
    fn pair_rule_survives_cell_serde() {
        let cell = crate::cell::Cell::new().with_rule(
            "a × b",
            Box::new(PairRule::new(cols(), cat_cat_cut(), true)),
        );
        let json = serde_json::to_string(&cell).unwrap();
        let back: crate::cell::Cell = serde_json::from_str(&json).unwrap();
        let rule = back
            .get_rule("a × b")
            .unwrap()
            .as_any()
            .downcast_ref::<PairRule>()
            .unwrap();
        assert_eq!(rule, &PairRule::new(cols(), cat_cat_cut(), true));
        let bytes = bincode::serialize(&cell).unwrap();
        let back: crate::cell::Cell = bincode::deserialize(&bytes).unwrap();
        assert!(back.get_rule("a × b").is_some());
    }
}
