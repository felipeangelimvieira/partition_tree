use arrow_array::{
    Array, ArrayRef, BooleanArray, Float64Array, Int64Array, StringArray, UInt64Array,
};
use arrow_schema::DataType;
use estimators::PTFrame;
use estimators::api::PredictError;
use std::collections::{HashMap, HashSet};

/// Complete reference rows and their conditional empirical weights for each observed query.
pub struct MarginalReference {
    pub features: PTFrame,
    /// Each group contains (row in `features`, normalized weight) pairs.
    pub groups: Vec<Vec<(usize, f64)>>,
    /// Index into `groups` for each input row.
    pub query_groups: Vec<usize>,
}

type MatchedRows = (Vec<usize>, Vec<Vec<(usize, f64)>>, Vec<usize>);

#[derive(Eq, PartialEq, Hash)]
enum Coordinate<'a> {
    Null,
    Integer(i128),
    Float(u64),
    Boolean(bool),
    Label(&'a str),
}

fn key_array(frame: &PTFrame, index: usize) -> Result<ArrayRef, PredictError> {
    use DataType::*;
    let array = crate::dataset_view::NativeColumn::scalar_array(
        frame.batch().schema_ref().field(index),
        frame.batch().column(index),
    )
    .map_err(PredictError::InvalidInput)?;
    let value_type = match array.data_type() {
        Dictionary(_, value_type) => value_type.as_ref(),
        logical => logical,
    };
    let dtype = match value_type {
        Null => Null,
        Boolean => Boolean,
        dtype if dtype.is_signed_integer() => Int64,
        dtype if dtype.is_unsigned_integer() => UInt64,
        dtype if dtype.is_floating() => Float64,
        Utf8 | LargeUtf8 | Utf8View => Utf8,
        dtype => {
            return Err(PredictError::InvalidInput(format!(
                "unsupported reference coordinate {dtype}"
            )));
        }
    };
    arrow_cast::cast(&array, &dtype).map_err(|error| PredictError::InvalidInput(error.to_string()))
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

fn coordinates(columns: &[ArrayRef], row: usize) -> Vec<Coordinate<'_>> {
    columns.iter().map(|array| {
        if array.is_null(row) { return Coordinate::Null; }
        let any = array.as_any();
        match array.data_type() {
            DataType::Null => Coordinate::Null,
            DataType::Boolean => Coordinate::Boolean(any.downcast_ref::<BooleanArray>().unwrap().value(row)),
            DataType::Int64 => Coordinate::Integer(any.downcast_ref::<Int64Array>().unwrap().value(row) as i128),
            DataType::UInt64 => Coordinate::Integer(any.downcast_ref::<UInt64Array>().unwrap().value(row) as i128),
            DataType::Utf8 => Coordinate::Label(any.downcast_ref::<StringArray>().unwrap().value(row)),
            DataType::Float64 => {
                let v = any.downcast_ref::<Float64Array>().unwrap().value(row);
                if v.fract() == 0. && (i128::MIN as f64 .. -(i128::MIN as f64)).contains(&v) {
                    Coordinate::Integer(v as i128)
                } else {
                    Coordinate::Float(if v.is_nan() { f64::NAN.to_bits() } else { v.to_bits() })
                }
            }
            _ => unreachable!("key_array normalizes coordinate types"),
        }
    }).collect()
}

impl MarginalReference {
    pub fn new(
        x: &PTFrame,
        over: &[String],
        reference: &PTFrame,
        weights: Option<&[f64]>,
    ) -> Result<Self, PredictError> {
        let (rows, groups, query_groups) = Self::match_rows(x, over, reference, weights)?;
        let features = reference.take(&rows).map_err(PredictError::InvalidInput)?;
        Ok(Self {
            features,
            groups,
            query_groups,
        })
    }

    /// Return original reference positions, groups relative to those positions, and query group indices.
    pub fn match_rows(
        x: &PTFrame,
        over: &[String],
        reference: &PTFrame,
        weights: Option<&[f64]>,
    ) -> Result<MatchedRows, PredictError> {
        let mut remaining: HashSet<_> = reference.column_names().collect();
        for name in x.column_names().chain(over.iter().map(String::as_str)) {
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
        let observed = (0..x.width())
            .map(|index| key_array(x, index))
            .collect::<Result<Vec<_>, _>>()?;
        let reference_keys = x
            .column_names()
            .map(|name| {
                key_array(
                    reference,
                    reference.batch().schema_ref().index_of(name).unwrap(),
                )
            })
            .collect::<Result<Vec<_>, _>>()?;
        for ((query, reference), name) in observed.iter().zip(&reference_keys).zip(x.column_names())
        {
            let (a, b) = (query.data_type(), reference.data_type());
            if a != b
                && a != &DataType::Null
                && b != &DataType::Null
                && !(a.is_numeric() && b.is_numeric())
            {
                return Err(PredictError::InvalidInput(format!(
                    "incompatible dtypes {a} and {b} for reference feature {name:?}"
                )));
            }
        }
        if x.height() == 0 {
            return Ok((Vec::new(), Vec::new(), Vec::new()));
        }
        let mut group_ids = HashMap::new();
        let mut query_groups = Vec::with_capacity(x.height());
        for row in 0..x.height() {
            let next = group_ids.len();
            let group = group_ids.entry(coordinates(&observed, row)).or_insert(next);
            query_groups.push(*group);
        }
        let mut groups = vec![Vec::new(); group_ids.len()];
        for row in 0..reference.height() {
            let weight = weights.map_or(1., |w| w[row]);
            if weight > 0.
                && let Some(&group) = group_ids.get(&coordinates(&reference_keys, row))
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
                let source = *row;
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
    use arrow_array::{ArrayRef, Float64Array, Int32Array, Int64Array, UInt64Array};
    use estimators::PTFrame;
    use std::sync::Arc;

    #[test]
    fn matches_joint_coordinates_by_exact_number_and_category_label() {
        let big = 1i64 << 53;
        let category = |labels: &[Option<&str>]| -> ArrayRef {
            Arc::new(
                labels
                    .iter()
                    .copied()
                    .collect::<arrow_array::DictionaryArray<arrow_array::types::Int32Type>>(),
            )
        };
        let reference = PTFrame::from_columns([
            (
                "id",
                Arc::new(Int64Array::from(vec![
                    big,
                    big + 1,
                    big + 1,
                    big + 1,
                    big + 1,
                ])) as ArrayRef,
            ),
            (
                "cat",
                category(&[Some("a"), Some("b"), None, Some("a"), Some("a")]),
            ),
            ("z", Arc::new(Int32Array::from(vec![30, 31, 32, 33, 34]))),
        ])
        .unwrap();
        let x = PTFrame::from_columns([
            ("cat", category(&[Some("a"), None, Some("a")])),
            ("id", Arc::new(UInt64Array::from(vec![(big + 1) as u64; 3]))),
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
            plan.features
                .batch()
                .column_by_name("z")
                .unwrap()
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap()
                .iter()
                .flatten()
                .collect::<Vec<_>>(),
            [33, 34, 32]
        );
        assert_eq!(plan.groups, [vec![(0, 0.5), (1, 0.5)], vec![(2, 1.)]]);
        assert_eq!(plan.query_groups, [0, 1, 0]);

        let x = PTFrame::from_columns([(
            "id",
            Arc::new(Float64Array::from(vec![big as f64])) as ArrayRef,
        )])
        .unwrap();
        let plan =
            MarginalReference::new(&x, &["z".into(), "cat".into()], &reference, None).unwrap();
        assert_eq!(
            plan.features
                .batch()
                .column_by_name("z")
                .unwrap()
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap()
                .value(0),
            30
        );
        assert_eq!(plan.groups, [vec![(0, 1.)]]);
    }

    #[test]
    fn all_omitted_queries_share_one_group_and_keep_their_height() {
        let reference =
            PTFrame::from_columns([("z", Arc::new(Int32Array::from(vec![0, 1, 2])) as ArrayRef)])
                .unwrap();
        for height in [0, 3] {
            let plan = MarginalReference::new(
                &PTFrame::empty_with_height(height),
                &["z".into()],
                &reference,
                Some(&[1., 0., 3.]),
            )
            .unwrap();
            assert_eq!(plan.query_groups, vec![0; height]);
            if height == 0 {
                assert_eq!((plan.features.height(), plan.features.width()), (0, 1));
                assert!(plan.groups.is_empty());
            } else {
                assert_eq!(plan.groups, [vec![(0, 0.25), (1, 0.75)]]);
                assert_eq!(
                    plan.features
                        .batch()
                        .column_by_name("z")
                        .unwrap()
                        .as_any()
                        .downcast_ref::<Int32Array>()
                        .unwrap()
                        .value(1),
                    2
                );
            }
        }
    }

    #[test]
    fn retains_the_support_of_every_positive_weight() {
        let reference =
            PTFrame::from_columns([("z", Arc::new(Int32Array::from(vec![0, 1, 2])) as ArrayRef)])
                .unwrap();
        let tiny = f64::from_bits(1);
        let plan = MarginalReference::new(
            &PTFrame::empty_with_height(1),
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
        let x = PTFrame::from_columns([("id", Arc::new(Int32Array::from(vec![1])) as ArrayRef)])
            .unwrap();
        let reference = PTFrame::from_columns([
            ("id", Arc::new(Int32Array::from(vec![1, 2])) as ArrayRef),
            ("z", Arc::new(Int32Array::from(vec![3, 4])) as ArrayRef),
        ])
        .unwrap();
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
        let unsupported =
            PTFrame::from_columns([("id", Arc::new(Float64Array::from(vec![1.5])) as ArrayRef)])
                .unwrap();
        assert!(matches!(
            MarginalReference::new(&unsupported, &["z".into()], &reference, None),
            Err(PredictError::InvalidInput(_))
        ));
    }
}
