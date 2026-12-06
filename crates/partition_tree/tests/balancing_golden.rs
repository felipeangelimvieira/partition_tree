//! Golden-fixture gate for balancing tree/forest growth.
//!
//! Structure (split order, split columns, split kinds, child wiring, split
//! parameters, leaf set) must match `tests/data/balancing_golden.json` EXACTLY.
//! Numbers (gains, node masses, empirical MI) must match to 1e-12 relative.
//!
//! Regenerate with `UPDATE_BALANCING_GOLDEN=1 cargo test -p partition_tree --test
//! balancing_golden`. Do not regenerate to make a failure go away:
//! a structural diff means growth changed.

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;

use estimators::api::Estimator;
use partition_tree::cell::Cell;
use partition_tree::conf::original_target_name;
use partition_tree::rules::{
    BelongsTo, ContinuousInterval, IntegerInterval, QuantizedContinuousInterval,
};
use partition_tree::tree::FittedNode;
use partition_tree::{BalancingPartitionForest, BalancingPartitionTree, Tree};
use polars::prelude::*;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
struct Snapshot {
    /// One `"parent|col|kind|left|right|nl=..|L=..|R=.."` entry per split,
    /// in execution order. The trailing three fields pin the *split
    /// parameters* -- the null-routing flag and the two child rules the op
    /// produced on the split column -- which the bare structural fields do
    /// not distinguish. See `none_to_left_flag` and `render_rule`.
    structure: Vec<String>,
    /// Node indices that ended up as leaves.
    leaves: Vec<usize>,
    /// Split gains, in execution order.
    gains: Vec<f64>,
    /// `[w_xy, w_x, w_y]` per node, in node order.
    masses: Vec<[f64; 3]>,
    /// Estimator-level empirical mutual information.
    mutual_information: f64,
}

/// Recover the split's `none_to_left` from the fitted child cells.
///
/// Every `SplitOp::split_rule` derives the children's null policy from the
/// parent's the same way: `accept_none_left = parent && none_to_left` and
/// `accept_none_right = parent && !none_to_left` (see
/// `BelongsToGeneric::split_subset`, `ContinuousInterval::split`,
/// `IntegerInterval::split`). So whenever the parent rule accepts nulls, the
/// flag is exactly the left child's `accept_none`. When the parent already
/// rejects nulls both children do too and the flag is unobservable -- and
/// behaviourally irrelevant there, because no value can be routed by it.
///
/// Reading it off the cells rather than off `SplitRecord` keeps the gate
/// purely a test concern: `SplitRecord` is public API and is also built by
fn none_to_left_flag(parent: &FittedNode, left: &FittedNode, col: &str) -> String {
    let Some(parent_rule) = parent.cell.get_rule(col) else {
        return "?".to_string();
    };
    if !parent_rule.accept_none() {
        return "n/a".to_string();
    }
    match left.cell.get_rule(col) {
        Some(rule) => rule.accept_none().to_string(),
        None => "?".to_string(),
    }
}

/// Deterministic rendering of the rule a split produced on its split column.
///
/// This is the observable form of the chosen `SplitOp`: the threshold for the
/// ordered dtypes, the routed category set for `BelongsTo`. Never use the
/// rules' own `Display`: `BelongsToGeneric`'s iterates a `HashSet`, whose
/// order is randomised per process, and drops `accept_none` entirely.
fn render_rule(cell: &Cell, col: &str) -> String {
    let Some(rule) = cell.get_rule(col) else {
        return "absent".to_string();
    };
    let any = rule.as_any();
    let body = if let Some(interval) = any.downcast_ref::<ContinuousInterval>() {
        format!(
            "Cont({:?},{:?},{},{})",
            interval.low, interval.high, interval.lower_closed, interval.upper_closed
        )
    } else if let Some(interval) = any.downcast_ref::<IntegerInterval>() {
        format!("Int({},{})", interval.low, interval.high)
    } else if let Some(belongs) = any.downcast_ref::<BelongsTo>() {
        let mut values: Vec<usize> = belongs.values.iter().copied().collect();
        values.sort_unstable();
        format!("Cat({values:?})")
    } else if let Some(interval) = any.downcast_ref::<QuantizedContinuousInterval>() {
        format!(
            "Quant({},{},{:?})",
            interval.low_idx, interval.high_idx, interval.resolution
        )
    } else {
        format!("Rule(vol={:?})", rule.volume())
    };
    format!("{body}/none={}", rule.accept_none())
}

fn snapshot(tree: &Tree, mutual_information: f64) -> Snapshot {
    Snapshot {
        structure: tree
            .split_history
            .iter()
            .map(|record| {
                let parent = &tree.nodes[record.parent_index];
                let left = &tree.nodes[record.left_child_index];
                let right = &tree.nodes[record.right_child_index];
                format!(
                    "{}|{}|{:?}|{}|{}|nl={}|L={}|R={}",
                    record.parent_index,
                    match record.split_kind {
                        partition_tree::SplitKind::XSplit => record.col_name.as_str(),
                        partition_tree::SplitKind::YSplit => original_target_name(&record.col_name),
                    },
                    record.split_kind,
                    record.left_child_index,
                    record.right_child_index,
                    none_to_left_flag(parent, left, &record.col_name),
                    render_rule(&left.cell, &record.col_name),
                    render_rule(&right.cell, &record.col_name),
                )
            })
            .collect(),
        leaves: tree.leaves.clone(),
        gains: tree.split_history.iter().map(|r| r.gain).collect(),
        masses: tree
            .nodes
            .iter()
            .map(|node| [node.w_xy, node.w_x, node.w_y])
            .collect(),
        mutual_information,
    }
}

fn close(actual: f64, expected: f64) -> bool {
    if actual == expected {
        return true;
    }
    if !actual.is_finite() || !expected.is_finite() {
        return false;
    }
    (actual - expected).abs() <= 1e-12 * expected.abs().max(1.0)
}

fn assert_matches(name: &str, actual: &Snapshot, expected: &Snapshot) {
    assert_eq!(
        actual.structure, expected.structure,
        "[{name}] tree STRUCTURE changed -- growth is not equivalent"
    );
    assert_eq!(
        actual.leaves, expected.leaves,
        "[{name}] leaf set changed -- growth is not equivalent"
    );
    assert_eq!(
        actual.gains.len(),
        expected.gains.len(),
        "[{name}] gain count changed"
    );
    for (index, (a, e)) in actual.gains.iter().zip(&expected.gains).enumerate() {
        assert!(close(*a, *e), "[{name}] gain[{index}]: {a} != {e}");
    }
    assert_eq!(
        actual.masses.len(),
        expected.masses.len(),
        "[{name}] node count changed"
    );
    for (index, (a, e)) in actual.masses.iter().zip(&expected.masses).enumerate() {
        for (family, (av, ev)) in a.iter().zip(e).enumerate() {
            assert!(
                close(*av, *ev),
                "[{name}] node[{index}] mass[{family}]: {av} != {ev}"
            );
        }
    }
    assert!(
        close(actual.mutual_information, expected.mutual_information),
        "[{name}] mutual_information: {} != {}",
        actual.mutual_information,
        expected.mutual_information
    );
}

fn golden_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/balancing_golden.json")
}

fn load_golden() -> BTreeMap<String, Snapshot> {
    let raw = fs::read_to_string(golden_path()).expect(
        "tests/data/balancing_golden.json missing -- run with UPDATE_BALANCING_GOLDEN=1 once",
    );
    serde_json::from_str(&raw).expect("tests/data/balancing_golden.json is not valid JSON")
}

fn finish(actual: BTreeMap<String, Snapshot>, prefix: &str) {
    if std::env::var("UPDATE_BALANCING_GOLDEN").is_ok() {
        let mut merged = fs::read_to_string(golden_path())
            .ok()
            .and_then(|raw| serde_json::from_str::<BTreeMap<String, Snapshot>>(&raw).ok())
            .unwrap_or_default();
        merged.retain(|key, _| !key.starts_with(prefix));
        merged.extend(actual);
        fs::write(
            golden_path(),
            serde_json::to_string_pretty(&merged).unwrap(),
        )
        .unwrap();
        return;
    }
    let expected = load_golden();
    for (name, actual) in &actual {
        let expected = expected
            .get(name)
            .unwrap_or_else(|| panic!("no golden entry for fixture '{name}'"));
        assert_matches(name, actual, expected);
    }
}

// --- fixtures -------------------------------------------------------------

/// Deterministic uniform stream. Never use `rand` here: the golden values
/// must not depend on the rand crate's version.
fn stream(seed: u64) -> impl FnMut() -> f64 {
    let mut state = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    move || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((state >> 11) as f64) / ((1u64 << 53) as f64)
    }
}

fn continuous_frames(n: usize, d: usize, seed: u64) -> (DataFrame, DataFrame) {
    let mut next = stream(seed);
    let features: Vec<Vec<f64>> = (0..d).map(|_| (0..n).map(|_| next()).collect()).collect();
    let target: Vec<f64> = (0..n)
        .map(|i| 2.0 * features[0][i] + features[d - 1][i] + 0.3 * next())
        .collect();
    let x = DataFrame::new(
        features
            .into_iter()
            .enumerate()
            .map(|(j, values)| Column::new(format!("x{j}").into(), values))
            .collect(),
    )
    .unwrap();
    let y = DataFrame::new(vec![Column::new("t".into(), target)]).unwrap();
    (x, y)
}

fn integer_frames(n: usize, seed: u64) -> (DataFrame, DataFrame) {
    let mut next = stream(seed);
    let a: Vec<i64> = (0..n).map(|_| (next() * 7.0) as i64).collect();
    let b: Vec<i64> = (0..n).map(|_| (next() * 4.0) as i64).collect();
    let t: Vec<i64> = a.iter().zip(&b).map(|(a, b)| (a + b) % 5).collect();
    let x = DataFrame::new(vec![Column::new("a".into(), a), Column::new("b".into(), b)]).unwrap();
    let y = DataFrame::new(vec![Column::new("t".into(), t)]).unwrap();
    (x, y)
}

fn categorical_frames(n: usize, seed: u64) -> (DataFrame, DataFrame) {
    let mut next = stream(seed);
    let levels = ["a", "b", "c", "d"];
    let labels = ["no", "yes"];
    let feature: Vec<&str> = (0..n)
        .map(|_| levels[(next() * 4.0) as usize % 4])
        .collect();
    let target: Vec<&str> = feature
        .iter()
        .map(|value| {
            let bias = if *value == "a" || *value == "b" {
                0.8
            } else {
                0.2
            };
            labels[usize::from(next() < bias)]
        })
        .collect();
    let feature_dtype = DataType::from_frozen_categories(FrozenCategories::new(levels).unwrap());
    let target_dtype = DataType::from_frozen_categories(FrozenCategories::new(labels).unwrap());
    let x = DataFrame::new(vec![
        Series::new("g".into(), feature)
            .cast(&feature_dtype)
            .unwrap()
            .into(),
    ])
    .unwrap();
    let y = DataFrame::new(vec![
        Series::new("t".into(), target)
            .cast(&target_dtype)
            .unwrap()
            .into(),
    ])
    .unwrap();
    (x, y)
}

fn mixed_with_nulls(n: usize, seed: u64) -> (DataFrame, DataFrame) {
    let mut next = stream(seed);
    let levels = ["p", "q", "r"];
    let numeric: Vec<Option<f64>> = (0..n)
        .map(|_| {
            let value = next();
            (value > 0.1).then_some(value)
        })
        .collect();
    let counts: Vec<Option<i64>> = (0..n)
        .map(|_| {
            let value = next();
            (value > 0.05).then_some((value * 6.0) as i64)
        })
        .collect();
    let group: Vec<&str> = (0..n)
        .map(|_| levels[(next() * 3.0) as usize % 3])
        .collect();
    let target: Vec<f64> = (0..n)
        .map(|i| numeric[i].unwrap_or(0.0) + counts[i].unwrap_or(0) as f64 * 0.1 + next() * 0.2)
        .collect();
    let group_dtype = DataType::from_frozen_categories(FrozenCategories::new(levels).unwrap());
    let x = DataFrame::new(vec![
        Column::new("num".into(), numeric),
        Column::new("cnt".into(), counts),
        Series::new("grp".into(), group)
            .cast(&group_dtype)
            .unwrap()
            .into(),
    ])
    .unwrap();
    let y = DataFrame::new(vec![Column::new("t".into(), target)]).unwrap();
    (x, y)
}

fn fit_tree(
    x: &DataFrame,
    y: &DataFrame,
    weights: Option<&Float64Chunked>,
    configure: impl Fn(&mut BalancingPartitionTree),
) -> Snapshot {
    let mut estimator = BalancingPartitionTree::with_defaults();
    estimator.x_max_bins = None;
    estimator.y_max_bins = None;
    estimator.seed = Some(11);
    estimator.max_leaves = Some(24);
    configure(&mut estimator);
    let fitted = estimator.fit(x, y, weights).unwrap();
    let mi = fitted.mutual_information().unwrap();
    snapshot(fitted.tree.as_ref().unwrap(), mi)
}

/// `max_leaves` override for `tree/continuous_min_gain`. Set well above the
/// leaf count that fixture actually reaches, so a tree that hits this cap
/// proves min_gain never bound and the fixture degenerated into a copy of
/// `tree/continuous`.
const MIN_GAIN_FIXTURE_MAX_LEAVES: usize = 96;

#[test]
fn balancing_tree_fixtures_match_golden() {
    let mut actual: BTreeMap<String, Snapshot> = BTreeMap::new();

    let (x, y) = continuous_frames(400, 4, 1);
    actual.insert("tree/continuous".into(), fit_tree(&x, &y, None, |_| {}));
    actual.insert(
        "tree/continuous_deep".into(),
        fit_tree(&x, &y, None, |e| e.max_leaves = Some(96)),
    );
    actual.insert(
        "tree/continuous_histogram".into(),
        fit_tree(&x, &y, None, |e| {
            e.x_max_bins = Some(16);
            e.y_max_bins = Some(8);
        }),
    );
    actual.insert(
        "tree/continuous_histogram_wide".into(),
        fit_tree(&x, &y, None, |e| {
            // More bins than distinct values on some columns: exercises the
            // "every distinct value gets its own bin" degenerate case.
            e.x_max_bins = Some(512);
            e.y_max_bins = Some(512);
        }),
    );
    actual.insert(
        "tree/continuous_histogram_bootstrap".into(),
        fit_tree(&x, &y, None, |e| {
            // Bootstrap repeats rows, so the node's bin occurrence counts
            // carry multiplicity. Pins that histogram boundary indices stay
            // aligned with the node's row multiset.
            e.x_max_bins = Some(16);
            e.y_max_bins = Some(8);
            e.row_subsampling_per_tree = Some(0.7);
            e.row_subsampling_per_tree_with_replacement = true;
        }),
    );
    actual.insert(
        "tree/continuous_col_subsample_per_node".into(),
        fit_tree(&x, &y, None, |e| e.col_subsample_per_node = Some(0.5)),
    );
    actual.insert(
        "tree/continuous_bootstrap".into(),
        fit_tree(&x, &y, None, |e| {
            e.row_subsampling_per_tree = Some(0.7);
            e.row_subsampling_per_tree_with_replacement = true;
        }),
    );
    actual.insert(
        "tree/continuous_capped_candidates".into(),
        fit_tree(&x, &y, None, |e| e.max_candidate_split_points = Some(12)),
    );
    actual.insert(
        "tree/continuous_min_gain".into(),
        fit_tree(&x, &y, None, |e| {
            // max_leaves is raised well above the leaf count this actually
            // reaches, and min_gain is raised until the builder's best
            // candidate gain falls below it before the leaf cap does. That
            // makes growth stop by exhausting max_exploration_rounds on
            // sub-threshold candidates (builder.rs:170-175), not by hitting
            // max_leaves -- the case this fixture exists to pin. See the
            // MIN_GAIN_FIXTURE_MAX_LEAVES assertion below.
            e.max_leaves = Some(MIN_GAIN_FIXTURE_MAX_LEAVES);
            e.min_gain = 0.03;
            e.max_exploration_rounds = 5;
        }),
    );

    let mut next = stream(99);
    let weight_values: Vec<f64> = (0..400).map(|_| 0.25 + next()).collect();
    let weights = Float64Chunked::from_vec("w".into(), weight_values);
    actual.insert(
        "tree/continuous_weighted".into(),
        fit_tree(&x, &y, Some(&weights), |_| {}),
    );

    let (xi, yi) = integer_frames(300, 2);
    actual.insert("tree/integer".into(), fit_tree(&xi, &yi, None, |_| {}));

    let (xc, yc) = categorical_frames(300, 3);
    actual.insert("tree/categorical".into(), fit_tree(&xc, &yc, None, |_| {}));

    let (xm, ym) = mixed_with_nulls(300, 4);
    actual.insert("tree/mixed_nulls".into(), fit_tree(&xm, &ym, None, |_| {}));
    actual.insert(
        "tree/mixed_nulls_histogram".into(),
        fit_tree(&xm, &ym, None, |e| {
            // Histogram mode over null-bearing numeric columns: null rows land
            // in MISSING_BIN and are excluded from the bin occurrence counts,
            // so this is the fixture that catches a boundary index that
            // forgets to skip them.
            e.x_max_bins = Some(12);
            e.y_max_bins = Some(12);
        }),
    );

    // 512 bins over 400 distinct values gives every value its own bin, so
    // histogram mode has to reproduce exact mode here. That equivalence is
    // the whole point of this fixture, but nothing else states it -- without
    // this assertion it holds only by two golden entries happening to match,
    // and a histogram bug that also perturbed `tree/continuous` would slip
    // past both. Same spirit as the `tree/continuous_min_gain` guard below.
    assert_eq!(
        actual["tree/continuous_histogram_wide"].structure, actual["tree/continuous"].structure,
        "512 bins over 400 distinct values must reproduce exact-mode growth"
    );

    // `min_gain` must actually bind, or this fixture silently degenerates
    // into a copy of `tree/continuous` and pins nothing. Growth stopping
    // before the leaf cap is the observable signature of the builder
    // spending its exploration budget on sub-threshold gains
    // (builder.rs:170-175).
    {
        let baseline = &actual["tree/continuous"];
        let bounded = &actual["tree/continuous_min_gain"];
        assert_ne!(
            bounded.structure, baseline.structure,
            "min_gain fixture degenerated into a copy of the baseline"
        );
        assert!(
            bounded.leaves.len() < MIN_GAIN_FIXTURE_MAX_LEAVES,
            "min_gain fixture hit the leaf cap ({} leaves), so min_gain never bound",
            bounded.leaves.len()
        );
    }

    finish(actual, "tree/");
}

#[test]
fn balancing_forest_fixtures_match_golden() {
    let mut actual: BTreeMap<String, Snapshot> = BTreeMap::new();
    let (x, y) = continuous_frames(300, 3, 5);

    let mut forest = BalancingPartitionForest::with_defaults();
    forest.x_max_bins = None;
    forest.y_max_bins = None;
    forest.n_estimators = 4;
    forest.max_leaves = Some(16);
    forest.row_subsampling_per_tree = Some(0.8);
    forest.seed = Some(3);
    let fitted = forest.fit(&x, &y, None).unwrap();
    let mi = fitted.mutual_information().unwrap();
    for (index, tree) in fitted.trees.as_ref().unwrap().iter().enumerate() {
        actual.insert(format!("forest/bagged#{index}"), snapshot(tree, mi));
    }

    let (xm, ym) = mixed_with_nulls(300, 6);
    let mut forest = BalancingPartitionForest::with_defaults();
    forest.x_max_bins = None;
    forest.y_max_bins = None;
    forest.n_estimators = 3;
    forest.max_leaves = Some(16);
    forest.col_subsample_per_node = Some(0.6);
    forest.seed = Some(8);
    let fitted = forest.fit(&xm, &ym, None).unwrap();
    let mi = fitted.mutual_information().unwrap();
    for (index, tree) in fitted.trees.as_ref().unwrap().iter().enumerate() {
        actual.insert(format!("forest/mixed#{index}"), snapshot(tree, mi));
    }

    // Histogram bins are fitted once on the full training data and shared
    // across members, while each bootstrapped member sees a different row
    // multiset. Pins that sharing.
    let mut forest = BalancingPartitionForest::with_defaults();
    forest.n_estimators = 4;
    forest.max_leaves = Some(16);
    forest.row_subsampling_per_tree = Some(0.8);
    forest.x_max_bins = Some(16);
    forest.y_max_bins = Some(8);
    forest.seed = Some(3);
    let fitted = forest.fit(&x, &y, None).unwrap();
    let mi = fitted.mutual_information().unwrap();
    for (index, tree) in fitted.trees.as_ref().unwrap().iter().enumerate() {
        actual.insert(format!("forest/histogram#{index}"), snapshot(tree, mi));
    }

    finish(actual, "forest/");
}
