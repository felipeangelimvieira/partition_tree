//! Accuracy tests for [`PartitionTree`] and [`PartitionForest`] on the
//! digits dataset (tests/data/X.csv, tests/data/y.csv).
//!
//! The digits dataset has 1797 samples, 64 features (8×8 pixel values),
//! and 10 classes (digits 0–9). Both estimators are trained and evaluated
//! on the same data. Accuracy must match known reference values.

use arrow_array::{ArrayRef, Float64Array, Int64Array};
use estimators::PTFrame;
use estimators::api::Estimator;
use partition_tree::estimators::{PartitionForest, PartitionTree};
use std::sync::Arc;

// ---------------------------------------------------------------------------
// Data loading
// ---------------------------------------------------------------------------

/// Load X and y DataFrames from the CSV files in tests/data/.
fn load_digits() -> (PTFrame, PTFrame) {
    let base = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data");

    let read = |file: &str| {
        let mut reader = csv::Reader::from_path(base.join(file)).unwrap();
        let names = reader
            .headers()
            .unwrap()
            .iter()
            .skip(1)
            .map(str::to_owned)
            .collect::<Vec<_>>();
        let mut columns = vec![Vec::<f64>::new(); names.len()];
        for row in reader.records() {
            for (column, field) in columns.iter_mut().zip(row.unwrap().iter().skip(1)) {
                column.push(field.parse().unwrap());
            }
        }
        PTFrame::from_columns(names.into_iter().zip(columns.into_iter().map(|c| {
            if file == "y.csv" {
                Arc::new(Int64Array::from_iter_values(
                    c.into_iter().map(|n| n as i64),
                )) as ArrayRef
            } else {
                Arc::new(Float64Array::from(c)) as ArrayRef
            }
        })))
        .unwrap()
    };
    (read("X.csv"), read("y.csv"))
}

fn accuracy(pred: &ArrayRef, labels: &ArrayRef) -> f64 {
    let pred = pred.as_any().downcast_ref::<Float64Array>().unwrap();
    let labels = labels.as_any().downcast_ref::<Int64Array>().unwrap();
    pred.values()
        .iter()
        .zip(labels.values())
        .filter(|(p, y)| p.round() as i64 == **y)
        .count() as f64
        / pred.len() as f64
}

// ---------------------------------------------------------------------------
// PartitionTree test
// ---------------------------------------------------------------------------

#[test]
fn partition_tree_accuracy_above_threshold() {
    let (x, y) = load_digits();
    let target_name = y.column_names().next().unwrap().to_string();

    let mut model = PartitionTree::new(
        /* max_leaves */ 100000,
        /* boundaries_expansion_factor */ 0.0,
        /* min_samples_xy */ 1.0,
        /* min_samples_x */ 1.0,
        /* min_samples_y */ 1.0,
        /* min_gain */ 0.0,
        /* min_volume_fraction */ 0.0,
        /* max_depth */ 100000,
        /* min_samples_split */ 2.0,
        /* row_subsampling_per_tree */ None,
        /* row_subsampling_per_tree_with_replacement */ false,
        /* col_subsample_per_node */ None,
        /* loss */ None,
        /* seed */ Some(42),
        /* dtype_overrides */ std::collections::HashMap::new(),
    );

    let fitted = model.fit(&x, &y, None).expect("PartitionTree fit failed");
    let preds = fitted.predict(&x).expect("PartitionTree predict failed");

    assert_eq!(preds.height(), x.height(), "row count mismatch");

    let pred_col = preds
        .batch()
        .column_by_name(&target_name)
        .expect("missing target column in predictions");
    let true_col = y
        .batch()
        .column_by_name(&target_name)
        .expect("missing target column in y");

    let acc = accuracy(pred_col, true_col);
    eprintln!("PartitionTree accuracy: {acc:.4}");

    let min_accuracy = 0.8358;
    assert!(
        acc >= min_accuracy,
        "PartitionTree accuracy {acc:.4} should be >= {min_accuracy:.4}"
    );
}

// ---------------------------------------------------------------------------
// PartitionForest test
// ---------------------------------------------------------------------------

#[test]
fn partition_forest_accuracy_above_threshold() {
    let (x, y) = load_digits();
    let target_name = y.column_names().next().unwrap().to_string();

    let mut model = PartitionForest::new(
        /* n_estimators */ 20,
        /* max_leaves */ 100000,
        /* boundaries_expansion_factor */ 0.0,
        /* min_samples_xy */ 0.0,
        /* min_samples_x */ 1.0,
        /* min_samples_y */ 1.0,
        /* min_gain */ 0.0,
        /* min_volume_fraction */ 0.0,
        /* max_depth */ 100000,
        /* min_samples_split */ 2.0,
        /* row_subsampling_per_tree */ None,
        /* row_subsampling_per_tree_with_replacement */ true,
        /* col_subsample_per_node */ None,
        /* loss */ None,
        /* seed */ Some(42),
        /* dtype_overrides */ std::collections::HashMap::new(),
    );

    let fitted = model.fit(&x, &y, None).expect("PartitionForest fit failed");
    let preds = fitted.predict(&x).expect("PartitionForest predict failed");

    assert_eq!(preds.height(), x.height(), "row count mismatch");

    let pred_col = preds
        .batch()
        .column_by_name(&target_name)
        .expect("missing target column in predictions");
    let true_col = y
        .batch()
        .column_by_name(&target_name)
        .expect("missing target column in y");

    let acc = accuracy(pred_col, true_col);
    eprintln!("PartitionForest accuracy: {acc:.4}");

    // 0.9794 characterised the mass-weighted forest mixture. Commit 5998742
    // made `PiecewiseConstantDistribution::ensemble` weight each tree equally
    // (1/k) after normalising it by its own total mass, which is the intended
    // semantics and flips one borderline digit of 1797 (0.9794 -> 0.9789).
    // Verified by running this test at 5998742^, where it still reads 0.9794.
    // Relaxed with headroom rather than re-pinned to the observed value.
    let min_accuracy = 0.9780;
    assert!(
        acc >= min_accuracy,
        "PartitionForest accuracy {acc:.4} should be >= {min_accuracy:.4}"
    );
}
