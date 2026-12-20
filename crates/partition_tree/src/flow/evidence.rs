use super::{BaseCdf, interval_state::ProjectedObservation};
use crate::api::FitError;
use crate::dataset_view::LogicalDType;
use crate::frame::{FieldSemantics, PTFrame};
use arrow_array::{Array, Float64Array};

pub(super) fn read_intervals(
    y: &PTFrame,
    semantics: &FieldSemantics,
    role: &str,
) -> Result<Vec<(f64, f64)>, FitError> {
    let name = y.batch().schema_ref().field(0).name();
    let error =
        |message: &str| FitError::InvalidInput(format!("{role} column {name:?}: {message}"));
    if semantics.domain != Some(LogicalDType::Continuous) {
        return Err(error("expected continuous explicit intervals"));
    }
    if semantics
        .reference_measure
        .as_deref()
        .is_some_and(|m| m != "lebesgue")
        || semantics.atom_weight.is_some()
    {
        return Err(error("unsupported reference measure"));
    }
    let intervals = y.intervals(name).map_err(|message| error(&message))?;
    let column = |name| {
        intervals
            .column_by_name(name)
            .expect("PTFrame validates interval fields")
            .as_ref()
    };
    let (low, high) = (column("low"), column("high"));
    let invalid = |row: usize, message: &str| error(&format!("row {row}: {message}"));
    if let Some(row) = (0..intervals.len()).find(|&i| intervals.is_null(i)) {
        return Err(invalid(row, "missing interval"));
    }

    // PTFrame guarantees matching numeric children and closed equal endpoints.
    if low.data_type().is_integer() {
        arrow_array::downcast_integer_array!((low, high) => {
            return (0..intervals.len()).map(|row| {
                let a = low.value(row) as i128;
                let b = high.value(row) as i128;
                if a as f64 as i128 != a || b as f64 as i128 != b {
                    return Err(invalid(row, "inexact endpoint conversion"));
                }
                Ok((a as f64, b as f64))
            }).collect();
        }, _ => unreachable!());
    }
    let floats = |array: &dyn Array| {
        arrow_cast::cast(array, &arrow_schema::DataType::Float64).map_err(|e| error(&e.to_string()))
    };
    let (low, high) = (floats(low)?, floats(high)?);
    let low = low.as_any().downcast_ref::<Float64Array>().unwrap();
    let high = high.as_any().downcast_ref::<Float64Array>().unwrap();
    (0..intervals.len())
        .map(|row| {
            let bounds = (low.value(row), high.value(row));
            if !bounds.0.is_finite() || !bounds.1.is_finite() {
                return Err(invalid(row, "non-finite endpoint"));
            }
            Ok(bounds)
        })
        .collect()
}

pub(super) fn project_interval(
    base: &BaseCdf,
    bounds: (f64, f64),
    row: usize,
    role: &str,
) -> Result<ProjectedObservation, FitError> {
    let (low, high) = bounds;
    let (left, right) = if low == high {
        if low < base.inverse(0.0) || low > base.inverse(1.0) {
            return Err(FitError::Numerical(format!(
                "{role}, row {row}: exact observation outside fitted support"
            )));
        }
        let point = base.forward(low);
        (point, point)
    } else {
        let left = base.probability(low);
        let right = base.probability(high);
        if right <= left {
            return Err(FitError::Numerical(format!(
                "{role}, row {row}: interval has zero projected probability (outside support or numerical collapse)"
            )));
        }
        (left, right)
    };
    ProjectedObservation::new(left, right)
        .map_err(|e| FitError::Numerical(format!("{role}, row {row}: {e}")))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn projection_preserves_points_and_clips_ranges() {
        let base = BaseCdf::Affine { lo: 0.0, hi: 4.0 };
        assert_eq!(
            project_interval(&base, (2.0, 2.0), 0, "target")
                .unwrap()
                .left(),
            0.5
        );
        let range = project_interval(&base, (-1.0, 2.0), 0, "validation").unwrap();
        assert_eq!((range.left(), range.right()), (0.0, 0.5));
        assert!(project_interval(&base, (5.0, 6.0), 7, "validation").is_err());
        assert!(
            project_interval(&base, (0.0, 0.0), 0, "target")
                .unwrap()
                .left()
                > 0.0
        );
    }
    #[test]
    fn outside_points_report_source_row() {
        let base = BaseCdf::Affine { lo: 0.0, hi: 4.0 };
        for point in [-1.0, 5.0] {
            let error = project_interval(&base, (point, point), 7, "validation").unwrap_err();
            assert!(format!("{error:?}").contains("validation, row 7"));
        }
    }
}
