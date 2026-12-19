use crate::dataset_view::LogicalDType;
use arrow_array::{Array, ArrayRef, BooleanArray, StructArray};

pub(super) fn validate(
    name: &str,
    array: &ArrayRef,
    domain: Option<LogicalDType>,
) -> Result<(), String> {
    let invalid = |detail: String| format!("field {name:?}: {detail}");
    let rows = array
        .as_any()
        .downcast_ref::<StructArray>()
        .ok_or_else(|| invalid("expected a struct array".into()))?;
    let names = ["low", "high", "lower_closed", "upper_closed"];
    if rows.num_columns() != 4
        || rows
            .fields()
            .iter()
            .any(|f| !names.contains(&f.name().as_str()))
    {
        return Err(invalid(
            "expected low, high, lower_closed and upper_closed".into(),
        ));
    }
    let column = |key| {
        rows.column_by_name(key)
            .ok_or_else(|| invalid(format!("missing {key}")))
    };
    let low = column("low")?.as_ref();
    let high = column("high")?.as_ref();
    let lower_closed = column("lower_closed")?;
    let upper_closed = column("upper_closed")?;
    for i in 0..rows.len() {
        if rows.is_null(i) {
            continue;
        }
        if *low.data_type() == arrow_schema::DataType::Null
            || *high.data_type() == arrow_schema::DataType::Null
            || *lower_closed.data_type() == arrow_schema::DataType::Null
            || *upper_closed.data_type() == arrow_schema::DataType::Null
            || low.is_null(i)
            || high.is_null(i)
            || lower_closed.is_null(i)
            || upper_closed.is_null(i)
        {
            return Err(invalid(format!(
                "row {i} has a missing endpoint or closure"
            )));
        }
    }
    let boolean = |key| {
        column(key)?
            .as_any()
            .downcast_ref::<BooleanArray>()
            .ok_or_else(|| invalid(format!("expected Boolean {key}")))
    };
    let lc = boolean("lower_closed")?;
    let hc = boolean("upper_closed")?;
    if low.data_type() != high.data_type()
        || !(low.data_type().is_integer() || low.data_type().is_floating())
    {
        return Err(invalid(
            "expected matching integer or float endpoints".into(),
        ));
    }
    // Integer endpoint arithmetic stays integral, including beyond float64's exact range.
    if low.data_type().is_integer() {
        arrow_array::downcast_integer_array!((low, high) => {
            for i in 0..rows.len() {
                if rows.is_null(i) { continue; }
                let (a, b) = (low.value(i) as i128, high.value(i) as i128);
                let valid = if domain == Some(LogicalDType::Integer) {
                    a + i128::from(!lc.value(i)) <= b - i128::from(!hc.value(i))
                } else { a < b || (a == b && lc.value(i) && hc.value(i)) };
                if !valid { return Err(invalid(format!("row {i} has an empty or unordered range"))); }
            }
        }, _ => unreachable!());
    } else {
        let low = arrow_cast::cast(low, &arrow_schema::DataType::Float64)
            .map_err(|e| invalid(e.to_string()))?;
        let high = arrow_cast::cast(high, &arrow_schema::DataType::Float64)
            .map_err(|e| invalid(e.to_string()))?;
        let low = low
            .as_any()
            .downcast_ref::<arrow_array::Float64Array>()
            .unwrap();
        let high = high
            .as_any()
            .downcast_ref::<arrow_array::Float64Array>()
            .unwrap();
        for i in 0..rows.len() {
            if rows.is_null(i) {
                continue;
            }
            let (a, b) = (low.value(i), high.value(i));
            let mut valid = (a < b || (a == b && lc.value(i) && hc.value(i)))
                && (a.is_finite() || (a == f64::NEG_INFINITY && !lc.value(i)))
                && (b.is_finite() || (b == f64::INFINITY && !hc.value(i)));
            if domain == Some(LogicalDType::Integer) {
                let lo = a.ceil();
                let hi = b.floor();
                valid &=
                    lo < hi || (lo == hi && (lo != a || lc.value(i)) && (hi != b || hc.value(i)));
                // Adjacent floating values above 2^53 still have integers strictly between them.
                if valid && lo < hi && hi - lo == 1.0 {
                    valid = lc.value(i) || a != lo || hc.value(i) || b != hi;
                }
            }
            if !valid {
                return Err(invalid(format!("row {i} has an empty or unordered range")));
            }
        }
    }
    Ok(())
}
