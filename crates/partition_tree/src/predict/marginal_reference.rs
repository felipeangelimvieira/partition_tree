use estimators::api::PredictError;
use polars::prelude::*;
use std::collections::{HashMap, HashSet};

/// Complete reference rows and their conditional empirical weights for each observed query.
pub struct MarginalReference {
    pub features: DataFrame,
    /// Each group contains (row in `features`, normalized weight) pairs.
    pub groups: Vec<Vec<(usize, f64)>>,
    /// Index into `groups` for each input row.
    pub query_groups: Vec<usize>,
}

type MatchedRows = (Vec<IdxSize>, Vec<Vec<(usize, f64)>>, Vec<usize>);

#[derive(Eq, PartialEq, Hash)]
enum Coordinate {
    Integer(i128),
    Float(u64),
    Scalar(AnyValue<'static>),
}

fn invalid(e: PolarsError) -> PredictError {
    PredictError::InvalidInput(e.to_string())
}

/// Normalize a nonempty group of finite, strictly positive weights.
pub(crate) fn normalize_positive_weights(group: &mut [(usize, f64)]) {
    let max = group.iter().map(|&(_, w)| w).fold(0.0, f64::max);
    let total: f64 = group.iter().map(|&(_, w)| w / max).sum();
    for (_, weight) in group {
        // A positive component contributes its support even when its probability underflows.
        *weight = ((*weight / max) / total).max(f64::from_bits(1));
    }
}

fn coordinates(columns: &[Column], row: usize) -> Result<Vec<Coordinate>, PredictError> {
    columns
        .iter()
        .map(|column| {
            let value = column.get(row).map_err(invalid)?;
            if value.is_integer() {
                return Ok(Coordinate::Integer(
                    value.try_extract::<i128>().map_err(invalid)?,
                ));
            }
            if value.is_float() {
                let f = value.try_extract::<f64>().map_err(invalid)?;
                // An integral float may match an integer without rounding the integer.
                if f.fract() == 0.
                    && let Some(i) = value.extract::<i128>()
                {
                    return Ok(Coordinate::Integer(i));
                }
                return Ok(Coordinate::Float(
                    if f.is_nan() { f64::NAN } else { f }.to_bits(),
                ));
            }
            let scalar = match value.get_str() {
                Some(label) => AnyValue::StringOwned(label.into()),
                None => value.into_static(),
            };
            Ok(Coordinate::Scalar(scalar))
        })
        .collect()
}

impl MarginalReference {
    pub fn new(
        x: &DataFrame,
        over: &[String],
        reference: &DataFrame,
        weights: Option<&[f64]>,
    ) -> Result<Self, PredictError> {
        let (rows, groups, query_groups) = Self::match_rows(x, over, reference, weights)?;
        let features = reference
            .take(&IdxCa::from_vec(PlSmallStr::EMPTY, rows))
            .map_err(invalid)?;
        Ok(Self {
            features,
            groups,
            query_groups,
        })
    }

    /// Return original reference positions, groups relative to those positions, and query group indices.
    pub fn match_rows(
        x: &DataFrame,
        over: &[String],
        reference: &DataFrame,
        weights: Option<&[f64]>,
    ) -> Result<MatchedRows, PredictError> {
        let mut remaining: HashSet<_> = reference
            .schema()
            .iter_names()
            .map(PlSmallStr::as_str)
            .collect();
        for name in x
            .schema()
            .iter_names()
            .map(PlSmallStr::as_str)
            .chain(over.iter().map(String::as_str))
        {
            if !remaining.remove(name) {
                return Err(PredictError::InvalidInput(format!(
                    "unknown or repeated reference feature {name:?}"
                )));
            }
        }
        if !remaining.is_empty() {
            return Err(PredictError::InvalidInput(format!(
                "missing reference feature columns {remaining:?} in observed input or over"
            )));
        }
        if let Some(w) = weights {
            if w.len() != reference.height() {
                return Err(PredictError::InvalidInput(
                    "reference_sample_weights must have one weight per reference row".into(),
                ));
            }
            if w.iter().any(|v| !v.is_finite() || *v < 0.) {
                return Err(PredictError::InvalidInput(
                    "reference_sample_weights must be finite and nonnegative".into(),
                ));
            }
        }
        let mut observed = x.clone();
        let mut reference_keys = reference
            .select(x.get_column_names_owned())
            .map_err(invalid)?;
        let label_type = |dt: &DataType| dt.is_string() || dt.is_categorical() || dt.is_enum();
        for (query, reference) in observed
            .get_columns()
            .iter()
            .zip(reference_keys.get_columns())
        {
            let (a, b) = (query.dtype(), reference.dtype());
            if a != b
                && a != &DataType::Null
                && b != &DataType::Null
                && !(a.is_primitive_numeric() && b.is_primitive_numeric())
                && !(label_type(a) && label_type(b))
            {
                return Err(PredictError::InvalidInput(format!(
                    "incompatible dtypes {a} and {b} for reference feature {:?}",
                    query.name()
                )));
            }
        }
        if x.height() == 0 {
            return Ok((Vec::new(), Vec::new(), Vec::new()));
        }
        // Random access in a multi-chunk Polars column scans chunk boundaries.
        observed.rechunk_mut();
        reference_keys.rechunk_mut();
        let mut group_ids = HashMap::new();
        let mut query_groups = Vec::with_capacity(x.height());
        for row in 0..x.height() {
            let next = group_ids.len();
            let group = group_ids
                .entry(coordinates(observed.get_columns(), row)?)
                .or_insert(next);
            query_groups.push(*group);
        }
        let mut groups = vec![Vec::new(); group_ids.len()];
        for row in 0..reference.height() {
            let weight = weights.map_or(1., |w| w[row]);
            if weight > 0.
                && let Some(&group) =
                    group_ids.get(&coordinates(reference_keys.get_columns(), row)?)
            {
                groups[group].push((row, weight));
            }
        }
        let mut rows = Vec::new();
        for (group_id, group) in groups.iter_mut().enumerate() {
            if group.is_empty() {
                let row = query_groups.iter().position(|&g| g == group_id).unwrap();
                return Err(PredictError::InvalidInput(format!(
                    "query row {row} has zero matching reference weight"
                )));
            }
            normalize_positive_weights(group);
            for (row, _) in group {
                let source = IdxSize::try_from(*row).map_err(|_| {
                    PredictError::InvalidInput("reference row exceeds Polars index range".into())
                })?;
                *row = rows.len();
                rows.push(source);
            }
        }
        Ok((rows, groups, query_groups))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_joint_coordinates_by_exact_number_and_category_label() {
        let big = 1i64 << 53;
        let category = |values: &[Option<&str>], labels: &[&str]| {
            let categories = FrozenCategories::new(labels.iter().copied()).unwrap();
            Column::new("cat".into(), values)
                .cast(&DataType::from_frozen_categories(categories))
                .unwrap()
        };
        let reference = DataFrame::new(vec![
            Column::new("id".into(), [big, big + 1, big + 1, big + 1, big + 1]),
            category(
                &[Some("a"), Some("b"), None, Some("a"), Some("a")],
                &["b", "a"],
            ),
            Column::new("z".into(), [30, 31, 32, 33, 34]),
        ])
        .unwrap();
        let x = DataFrame::new(vec![
            category(&[Some("a"), None, Some("a")], &["a", "b"]),
            Column::new("id".into(), [(big + 1) as u64; 3]),
        ])
        .unwrap();
        let plan = MarginalReference::new(
            &x,
            &["z".into()],
            &reference,
            Some(&[0.0, 7.0, 1e-290, f64::MAX, f64::MAX]),
        )
        .unwrap();
        assert_eq!(
            plan.features["z"]
                .i32()
                .unwrap()
                .into_no_null_iter()
                .collect::<Vec<_>>(),
            [33, 34, 32]
        );
        assert_eq!(plan.groups, [vec![(0, 0.5), (1, 0.5)], vec![(2, 1.)]]);
        assert_eq!(plan.query_groups, [0, 1, 0]);

        let x = df!("id" => [big as f64]).unwrap();
        let plan =
            MarginalReference::new(&x, &["z".into(), "cat".into()], &reference, None).unwrap();
        assert_eq!(plan.features["z"].i32().unwrap().get(0), Some(30));
        assert_eq!(plan.groups, [vec![(0, 1.)]]);
    }

    #[test]
    fn all_omitted_queries_share_one_group_and_keep_their_height() {
        let reference = df!("z" => [0, 1, 2]).unwrap();
        for height in [0, 3] {
            let plan = MarginalReference::new(
                &DataFrame::empty_with_height(height),
                &["z".into()],
                &reference,
                Some(&[1., 0., 3.]),
            )
            .unwrap();
            assert_eq!(plan.query_groups, vec![0; height]);
            if height == 0 {
                assert_eq!(plan.features.shape(), (0, 1));
                assert!(plan.groups.is_empty());
            } else {
                assert_eq!(plan.groups, [vec![(0, 0.25), (1, 0.75)]]);
                assert_eq!(plan.features["z"].i32().unwrap().get(1), Some(2));
            }
        }
    }

    #[test]
    fn retains_the_support_of_every_positive_weight() {
        let reference = df!("z" => [0, 1, 2]).unwrap();
        let tiny = f64::from_bits(1);
        let plan = MarginalReference::new(
            &DataFrame::empty_with_height(1),
            &["z".into()],
            &reference,
            Some(&[tiny, f64::MAX, 0.]),
        )
        .unwrap();
        assert_eq!(plan.groups, [vec![(0, tiny), (1, 1.)]]);
        assert_eq!(plan.features.height(), 2);
    }

    #[test]
    fn requires_an_exact_feature_partition_and_positive_matching_mass() {
        let x = df!("id" => [1]).unwrap();
        let reference = df!("id" => [1, 2], "z" => [3, 4]).unwrap();
        for over in [
            vec![],
            vec!["typo".into()],
            vec!["id".into(), "z".into()],
            vec!["z".into(), "z".into()],
        ] {
            assert!(matches!(
                MarginalReference::new(&x, &over, &reference, None),
                Err(PredictError::InvalidInput(_))
            ));
        }
        for weights in [
            &[1.][..],
            &[0., 1.],
            &[1., -1.],
            &[f64::INFINITY, 1.],
            &[1., f64::NAN],
        ] {
            assert!(matches!(
                MarginalReference::new(&x, &["z".into()], &reference, Some(weights)),
                Err(PredictError::InvalidInput(_))
            ));
        }
        let unsupported = df!("id" => [1.5]).unwrap();
        assert!(matches!(
            MarginalReference::new(&unsupported, &["z".into()], &reference, None),
            Err(PredictError::InvalidInput(_))
        ));
    }
}
