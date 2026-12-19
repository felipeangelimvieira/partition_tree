use arrow_array::{ArrayRef, Float64Array};
use partition_tree::api::PredictError;
use partition_tree::conf::target_name;
use partition_tree::estimators::PartitionTreePredictor;
use partition_tree::predict::{CompactRule, IntervalBatch};
use partition_tree::{PTFrame, PredictDistribution};
use partition_tree::{PartitionForest, PartitionTree};
use std::sync::Arc;

fn training_rows() -> (PTFrame, PTFrame) {
    let g: Vec<_> = (0..200).map(|i| (i % 2) as f64).collect();
    let h: Vec<_> = (0..200).map(|i| if i < 160 { 0. } else { 1. }).collect();
    let y: Vec<_> = (0..200)
        .map(|i| 3. * g[i] + 8. * h[i] + (i % 7) as f64 * 0.1)
        .collect();
    (
        PTFrame::from_columns([
            ("group", Arc::new(Float64Array::from(g)) as ArrayRef),
            ("height", Arc::new(Float64Array::from(h)) as ArrayRef),
        ])
        .unwrap(),
        PTFrame::from_columns([("y", Arc::new(Float64Array::from(y)) as ArrayRef)]).unwrap(),
    )
}

// Each reachable leaf contributes its fitted conditional mass over its target interval.
fn leaf_density(predictor: &PartitionTreePredictor, nodes: &[usize], point: f64) -> f64 {
    let mut total = 0.;
    let mut pdf = 0.;
    for &node in nodes {
        let leaf = predictor.tree().leaf_payload(node as u32).unwrap();
        let mass = leaf.w_xy / leaf.w_x;
        let CompactRule::Continuous { low, high, .. } = &leaf.outcome.rules()[0].1 else {
            panic!("expected a continuous outcome")
        };
        total += mass;
        if *low < point && point < *high {
            pdf += mass / (high - low);
        }
    }
    pdf / total
}

#[test]
fn partial_predictions_use_each_members_reachable_leaf_masses() {
    let (x, y) = training_rows();
    let mut tree = PartitionTree::with_defaults();
    tree.max_leaves = 24;
    tree.seed = Some(823);
    let tree = tree.fit(&x, &y, None).unwrap();
    let mut forest = PartitionForest::with_defaults();
    forest.n_estimators = 3;
    forest.max_leaves = 24;
    forest.seed = Some(823);
    let forest = forest.fit(&x, &y, None).unwrap();

    let query = PTFrame::from_columns([(
        "group",
        Arc::new(Float64Array::from(vec![
            Some(0.07),
            None,
            Some(0.92),
            Some(0.07),
        ])) as ArrayRef,
    )])
    .unwrap();
    let over = ["height".into()];
    let points = [0.23, 8.33, 3.15, 8.12];
    let target = PTFrame::from_columns([(
        "y",
        Arc::new(Float64Array::from(points.to_vec())) as ArrayRef,
    )])
    .unwrap();
    let tree_law = tree.predict_marginal(&query, &over).unwrap();
    let forest_law = forest.predict_marginal(&query, &over).unwrap();
    let tree_nodes = tree.apply_x(&query).unwrap();
    let forest_nodes = forest.apply_x(&query).unwrap();
    let tree_pdf = tree_law.density(&target).unwrap();
    let forest_pdf = forest_law.density(&target).unwrap();
    let complete = PTFrame::from_columns([
        ("group", query.batch().column(0).clone()),
        (
            "height",
            Arc::new(Float64Array::from(vec![0.; 4])) as ArrayRef,
        ),
    ])
    .unwrap();
    assert!(
        tree_nodes
            .iter()
            .zip(tree.apply_x(&complete).unwrap())
            .any(|(partial, full)| partial.len() > full.len())
    );
    assert!(tree_pdf.iter().any(|&p| p > 0.0));
    let tree_cells = tree.predict_proba_marginal(&query, &over).unwrap();
    let forest_cells = forest.predict_proba_marginal(&query, &over).unwrap();
    let segments = forest
        .predict_proba_merged_segments_marginal(&query, &over)
        .unwrap();
    let interval_pdf = IntervalBatch::from_merged(segments)
        .unwrap()
        .density(&points)
        .unwrap();
    for (cells, means) in [
        (tree_cells, tree_law.mean().unwrap()),
        (forest_cells, forest_law.mean().unwrap()),
    ] {
        for (law, mean) in cells.iter().zip(means) {
            assert!((law.mean_vector()[&target_name("y")][0] - mean).abs() < 1e-12);
        }
    }
    let members = forest.fitted_state().unwrap().members();
    for (row, &point) in points.iter().enumerate() {
        let expected = leaf_density(tree.fitted_predictor().unwrap(), &tree_nodes[row], point);
        assert!((tree_pdf[row] - expected).abs() < 1e-12);
        let expected = members
            .iter()
            .zip(&forest_nodes)
            .map(|(member, nodes)| leaf_density(member.predictor(), &nodes[row], point))
            .sum::<f64>()
            / members.len() as f64;
        assert!((forest_pdf[row] - expected).abs() < 1e-12);
        assert!((interval_pdf[row] - expected).abs() < 1e-12);
    }

    let full = x.select(&["height", "group"]).unwrap();
    assert_eq!(
        tree.predict_marginal(&full, &[]).unwrap().mean().unwrap(),
        tree.predict_distribution(&x).unwrap().mean().unwrap()
    );
    assert_eq!(
        forest.predict_marginal(&full, &[]).unwrap().mean().unwrap(),
        forest.predict_distribution(&x).unwrap().mean().unwrap()
    );

    let all = ["height".into(), "group".into()];
    for size in [0, 3] {
        let no_columns = PTFrame::empty_with_height(7).slice(2, size);
        let tree_means = tree
            .predict_marginal(&no_columns, &all)
            .unwrap()
            .mean()
            .unwrap();
        let forest_means = forest
            .predict_marginal(&no_columns, &all)
            .unwrap()
            .mean()
            .unwrap();
        for means in [tree_means, forest_means] {
            assert_eq!(means.len(), size);
            assert!(means.windows(2).all(|pair| pair[0] == pair[1]));
        }
    }
}

#[test]
fn marginal_requires_the_exact_complement_of_observed_columns() {
    let (x, y) = training_rows();
    let fitted = PartitionTree::with_defaults().fit(&x, &y, None).unwrap();
    let observed = x.select(&["group"]).unwrap();
    for (over, name) in [
        (vec![], "height"),
        (vec!["height".into(), "height".into()], "height"),
        (vec!["group".into(), "height".into()], "group"),
        (vec!["typo".into()], "typo"),
    ] {
        match fitted.predict_marginal(&observed, &over) {
            Err(PredictError::InvalidInput(message)) => {
                assert!(message.contains(name), "{message}")
            }
            _ => panic!("invalid complement {over:?}"),
        }
    }
}
