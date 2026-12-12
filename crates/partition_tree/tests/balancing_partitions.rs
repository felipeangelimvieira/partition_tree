use arrow_array::{ArrayRef, Float64Array, Int64Array, StringArray};
use partition_tree::{BalancingPartitionForest, BalancingPartitionTree, PTFrame, SplitKind, Tree};
use std::sync::Arc;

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

fn continuous_frames(n: usize, d: usize, seed: u64) -> (PTFrame, PTFrame) {
    let mut next = stream(seed);
    let features: Vec<Vec<f64>> = (0..d).map(|_| (0..n).map(|_| next()).collect()).collect();
    let target: Vec<f64> = (0..n)
        .map(|i| 2.0 * features[0][i] + features[d - 1][i] + 0.3 * next())
        .collect();
    let x = PTFrame::from_columns(features.into_iter().enumerate().map(|(j, values)| {
        (
            format!("x{j}"),
            Arc::new(Float64Array::from(values)) as ArrayRef,
        )
    }))
    .unwrap();
    let y = PTFrame::from_columns(vec![(
        "t",
        Arc::new(Float64Array::from(target)) as ArrayRef,
    )])
    .unwrap();
    (x, y)
}

fn integer_frames(n: usize, seed: u64) -> (PTFrame, PTFrame) {
    let mut next = stream(seed);
    let a: Vec<i64> = (0..n).map(|_| (next() * 7.0) as i64).collect();
    let b: Vec<i64> = (0..n).map(|_| (next() * 4.0) as i64).collect();
    let t: Vec<i64> = a.iter().zip(&b).map(|(a, b)| (a + b) % 5).collect();
    let x = PTFrame::from_columns(vec![
        ("a", Arc::new(Int64Array::from(a)) as ArrayRef),
        ("b", Arc::new(Int64Array::from(b)) as ArrayRef),
    ])
    .unwrap();
    let y = PTFrame::from_columns(vec![("t", Arc::new(Int64Array::from(t)) as ArrayRef)]).unwrap();
    (x, y)
}

fn categorical_frames(n: usize, seed: u64) -> (PTFrame, PTFrame) {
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
    let x =
        PTFrame::from_columns([("g", Arc::new(StringArray::from(feature)) as ArrayRef)]).unwrap();
    let y =
        PTFrame::from_columns([("t", Arc::new(StringArray::from(target)) as ArrayRef)]).unwrap();
    (x, y)
}

fn mixed_with_nulls(n: usize, seed: u64) -> (PTFrame, PTFrame) {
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
    let x = PTFrame::from_columns(vec![
        ("num", Arc::new(Float64Array::from(numeric)) as ArrayRef),
        ("cnt", Arc::new(Int64Array::from(counts)) as ArrayRef),
        ("grp", Arc::new(StringArray::from(group)) as ArrayRef),
    ])
    .unwrap();
    let y = PTFrame::from_columns(vec![(
        "t",
        Arc::new(Float64Array::from(target)) as ArrayRef,
    )])
    .unwrap();
    (x, y)
}

fn close(actual: f64, expected: f64) {
    // At most 400 weighted additions plus logarithms and subtractions.
    assert!(
        (actual - expected).abs() <= 1e-12 * expected.abs().max(1.),
        "{actual} != {expected}"
    );
}

fn check_partition(tree: &Tree, total: f64, budget: usize) -> f64 {
    assert!((2..=budget).contains(&tree.leaves.len()));
    assert_eq!(tree.split_history.len() + 1, tree.leaves.len());
    for weight in [tree.root().w_xy, tree.root().w_x, tree.root().w_y] {
        close(weight, total);
    }
    let information = |id| {
        let cell = tree.node(id);
        if cell.w_xy == 0. {
            0.
        } else {
            cell.w_xy / total * (cell.w_xy * total / (cell.w_x * cell.w_y)).ln()
        }
    };
    for split in &tree.split_history {
        let parent = tree.node(split.parent_index);
        let left = tree.node(split.left_child_index);
        let right = tree.node(split.right_child_index);
        close(left.w_xy + right.w_xy, parent.w_xy);
        match split.split_kind {
            SplitKind::XSplit => {
                close(left.w_x + right.w_x, parent.w_x);
                close(left.w_y, parent.w_y);
                close(right.w_y, parent.w_y);
            }
            SplitKind::YSplit => {
                close(left.w_y + right.w_y, parent.w_y);
                close(left.w_x, parent.w_x);
                close(right.w_x, parent.w_x);
            }
        }
        let gain = information(split.left_child_index) + information(split.right_child_index)
            - information(split.parent_index);
        close(split.gain, gain);
    }
    tree.split_history.iter().map(|s| s.gain).sum()
}

fn fit_tree(
    x: &PTFrame,
    y: &PTFrame,
    weights: Option<&[f64]>,
    configure: impl Fn(&mut BalancingPartitionTree),
) -> BalancingPartitionTree {
    let mut estimator = BalancingPartitionTree::with_defaults();
    estimator.x_max_bins = None;
    estimator.y_max_bins = None;
    estimator.seed = Some(11);
    estimator.max_leaves = Some(24);
    configure(&mut estimator);
    let fitted = estimator.fit(x, y, weights).unwrap();
    let tree = fitted.tree.as_ref().unwrap();
    let total = weights.map_or(x.height() as f64, |w| w.iter().sum());
    let sampled = total * estimator.row_subsampling_per_tree.unwrap_or(1.);
    let information = check_partition(tree, sampled, estimator.max_leaves.unwrap());
    close(fitted.mutual_information().unwrap(), information);

    let assignments = fitted.apply_xy(x, y).unwrap();
    assert_eq!(assignments.len(), x.height());
    for (row, reachable) in assignments.iter().zip(fitted.apply_x(x).unwrap()) {
        assert_eq!(row.len(), 1);
        assert!(reachable.contains(&row[0]));
        assert!(tree.leaves.contains(&row[0]));
    }
    if estimator.row_subsampling_per_tree.is_none() {
        for &leaf in &tree.leaves {
            let count = assignments
                .iter()
                .enumerate()
                .filter(|(_, row)| row[0] == leaf)
                .map(|(i, _)| weights.map_or(1., |w| w[i]))
                .sum();
            close(tree.node(leaf).w_xy, count);
        }
    }
    fitted
}

#[test]
fn continuous_partitions_conserve_mass_and_information() {
    let (x, y) = continuous_frames(400, 4, 1);
    let exact = fit_tree(&x, &y, None, |_| {});
    let wide = fit_tree(&x, &y, None, |e| {
        e.x_max_bins = Some(512);
        e.y_max_bins = Some(512);
    });
    let predictions = exact.predict_density_ratio(&x, &y).unwrap();
    for (a, b) in predictions
        .into_iter()
        .zip(wide.predict_density_ratio(&x, &y).unwrap())
    {
        close(a, b);
    }

    for histogram in [false, true] {
        for bootstrap in [false, true] {
            if !histogram && !bootstrap {
                continue;
            }
            fit_tree(&x, &y, None, |e| {
                if histogram {
                    e.x_max_bins = Some(16);
                    e.y_max_bins = Some(8);
                }
                if bootstrap {
                    e.row_subsampling_per_tree = Some(0.7);
                    e.row_subsampling_per_tree_with_replacement = true;
                }
            });
        }
    }
    fit_tree(&x, &y, None, |e| e.col_subsample_per_node = Some(0.5));
    fit_tree(&x, &y, None, |e| e.max_candidate_split_points = Some(12));
    let mut next = stream(99);
    let weights: Vec<f64> = (0..x.height()).map(|_| 0.25 + next()).collect();
    fit_tree(&x, &y, Some(&weights), |_| {});
}

#[test]
fn minimum_gain_can_stop_growth_before_the_leaf_budget() {
    let (x, y) = continuous_frames(400, 4, 1);
    let leaves = |min_gain| {
        fit_tree(&x, &y, None, |e| {
            e.max_leaves = Some(96);
            e.min_gain = min_gain;
            e.max_exploration_rounds = 5;
        })
        .leaves_info()
        .unwrap()
        .len()
    };
    assert!(leaves(0.03) < leaves(0.));
}

#[test]
fn discrete_and_missing_values_route_to_one_joint_leaf() {
    let (x, y) = integer_frames(300, 2);
    fit_tree(&x, &y, None, |_| {});
    let (x, y) = categorical_frames(300, 3);
    fit_tree(&x, &y, None, |_| {});
    let (x, y) = mixed_with_nulls(300, 4);
    for bins in [None, Some(12)] {
        fit_tree(&x, &y, None, |e| {
            e.x_max_bins = bins;
            e.y_max_bins = bins;
        });
    }
}

#[test]
fn ensemble_information_uses_mean_member_ratios_on_full_data() {
    let (x, y) = continuous_frames(300, 3, 5);
    let (xm, ym) = mixed_with_nulls(300, 6);
    for (x, y, fraction, bins, members, columns, seed) in [
        (&x, &y, Some(0.8), (None, None), 4, None, 3),
        (&x, &y, Some(0.8), (Some(16), Some(8)), 4, None, 3),
        (&xm, &ym, None, (None, None), 3, Some(0.6), 8),
    ] {
        let mut forest = BalancingPartitionForest::with_defaults();
        forest.n_estimators = members;
        forest.max_leaves = Some(16);
        forest.row_subsampling_per_tree = fraction;
        forest.col_subsample_per_node = columns;
        forest.seed = Some(seed);
        forest.x_max_bins = bins.0;
        forest.y_max_bins = bins.1;
        let fitted = forest.fit(x, y, None).unwrap();
        assert_eq!(fitted.n_trees(), members);
        for tree in fitted.trees.as_ref().unwrap() {
            check_partition(tree, x.height() as f64 * fraction.unwrap_or(1.), 16);
        }
        let ratios = fitted.predict_trees_density_ratio(x, y).unwrap();
        let mi = (0..x.height())
            .map(|row| {
                let mean = ratios.iter().map(|tree| tree[row]).sum::<f64>() / members as f64;
                mean.ln()
            })
            .sum::<f64>()
            / x.height() as f64;
        close(fitted.mutual_information().unwrap(), mi);
    }
}
