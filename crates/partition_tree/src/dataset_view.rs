//! Read-only typed columns, training weights, and presorted row indices for partition trees.
mod native;
pub use native::NativeColumn;

use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::conf::TARGET_PREFIX;
use crate::rule::DynValue;

// ---------------------------------------------------------------------------
// Logical data types
// ---------------------------------------------------------------------------

/// The logical data type of a column, as understood by the partition tree.
///
/// This enum drives dispatch to the appropriate [`DTypePlugin`](super::dtype_plugin::DTypePlugin)
/// and [`ColumnSplitSearcher`](super::column_split::ColumnSplitSearcher).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum LogicalDTypeKind {
    Continuous,
    Categorical,
    Integer,
    QuantizedContinuous,
}

/// Configuration for quantized-continuous columns.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct QuantizedContinuousSpec {
    resolution: f64,
}

impl QuantizedContinuousSpec {
    pub fn new(resolution: f64) -> Result<Self, String> {
        if !resolution.is_finite() || resolution <= 0.0 {
            return Err(format!(
                "quantized-continuous resolution must be finite and positive, got {resolution}"
            ));
        }

        Ok(Self { resolution })
    }

    pub fn resolution(self) -> f64 {
        self.resolution
    }

    /// Find a width with at least 95% of observations in bins containing two or more.
    /// An optional measurement lattice anchors the search to whole multiples of its width.
    pub fn infer(values: &[f64], lattice: Option<Self>) -> Option<Self> {
        if values.len() < 2 || values.iter().any(|value| !value.is_finite()) {
            return None;
        }

        let mut unique = values.to_vec();
        unique.sort_unstable_by(f64::total_cmp);
        unique.dedup();
        if unique.len() < 2 {
            return None;
        }
        let lattice_width = lattice.map(Self::resolution);
        let initial = lattice_width.unwrap_or_else(|| {
            unique
                .windows(2)
                .map(|pair| pair[1] - pair[0])
                .fold(f64::INFINITY, f64::min)
        });
        let max_abs = unique[0].abs().max(unique.last()?.abs());
        let index_floor = (max_abs / i64::MAX as f64).next_up();
        let mut upper = initial.max(index_floor);
        if let Some(step) = lattice_width {
            upper = (upper / step).ceil() * step;
        }

        let required = values.len() - values.len() / 20;
        let mut counts = HashMap::new();
        let mut passes = |width| {
            counts.clear();
            let spec = Self::new(width).ok()?;
            let mut populated = 0;
            for &value in values {
                let index = spec.quantize_value(value).ok()?;
                if !(index as f64 * width).is_finite() {
                    return None;
                }
                let count = counts.entry(index).or_insert(0);
                *count += 1;
                populated += match *count {
                    1 => 0,
                    2 => 2,
                    _ => 1,
                };
            }
            (populated >= required).then_some(spec)
        };

        if !upper.is_finite() {
            return None;
        }
        if let Some(spec) = passes(upper) {
            return Some(spec);
        }
        let (mut lower, mut selected) = loop {
            let next = (upper * 2.0).min(f64::MAX);
            let next = match lattice_width {
                Some(step) if next == f64::MAX => (next / step).floor() * step,
                _ => next,
            };
            if !next.is_finite() || next <= upper {
                return None;
            }
            if let Some(spec) = passes(next) {
                break (upper, spec);
            }
            upper = next;
        };

        // Occupancy can be nonmonotone on a zero-anchored grid. Always retain a
        // passing width while searching this bracket.
        for _ in 0..24 {
            let midpoint = lower + (selected.resolution() - lower) / 2.0;
            let midpoint = match lattice_width {
                Some(step) if (midpoint / step).is_finite() => (midpoint / step).floor() * step,
                _ => midpoint,
            };
            if midpoint <= lower || midpoint >= selected.resolution() {
                break;
            }
            if let Some(spec) = passes(midpoint) {
                selected = spec;
            } else {
                lower = midpoint;
            }
        }
        Some(selected)
    }

    pub fn quantize_value(self, value: f64) -> Result<i64, String> {
        if !value.is_finite() {
            return Err(format!("value {value} is not finite"));
        }

        let scaled = value / self.resolution;
        if !scaled.is_finite() {
            return Err(format!("value {value} is outside the quantized i64 range"));
        }
        let lower = scaled.floor();
        let fraction = scaled - lower;
        let value_ulp = if value == 0.0 {
            f64::from_bits(1)
        } else {
            let magnitude = value.abs();
            f64::from_bits(magnitude.to_bits() + 1) - magnitude
        };
        // Repair only a one-ULP division artefact immediately below a half-bin
        // boundary.  The fractional-bin cap is essential when the physical
        // value is so large that its ULP is comparable with the resolution:
        // genuine within-bin offsets must not be promoted to the next atom.
        let boundary_tolerance = (value_ulp / self.resolution).min(0.125);
        let bucket = if fraction >= 0.5 || 0.5 - fraction < boundary_tolerance {
            lower + 1.0
        } else {
            lower
        };

        if bucket < i64::MIN as f64 || bucket >= i64::MAX as f64 {
            return Err(format!("value {value} is outside the quantized i64 range"));
        }

        Ok(bucket as i64)
    }
}

impl PartialEq for QuantizedContinuousSpec {
    fn eq(&self, other: &Self) -> bool {
        self.resolution.to_bits() == other.resolution.to_bits()
    }
}

impl Eq for QuantizedContinuousSpec {}

impl Hash for QuantizedContinuousSpec {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.resolution.to_bits().hash(state);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum LogicalDType {
    Continuous,
    Categorical,
    Integer,
    QuantizedContinuous(QuantizedContinuousSpec),
}

impl LogicalDType {
    /// The variable's domain, independent of the measurement grid.
    pub fn domain(self) -> Self {
        match self {
            Self::QuantizedContinuous(_) => Self::Continuous,
            other => other,
        }
    }

    pub fn kind(self) -> LogicalDTypeKind {
        match self {
            Self::Continuous => LogicalDTypeKind::Continuous,
            Self::Categorical => LogicalDTypeKind::Categorical,
            Self::Integer => LogicalDTypeKind::Integer,
            Self::QuantizedContinuous(_) => LogicalDTypeKind::QuantizedContinuous,
        }
    }

    pub fn quantized_continuous(resolution: f64) -> Result<Self, String> {
        Ok(Self::QuantizedContinuous(QuantizedContinuousSpec::new(
            resolution,
        )?))
    }
}

// ---------------------------------------------------------------------------
// ColumnView trait
// ---------------------------------------------------------------------------

/// Read-only, typed access to a single column of a dataset.
///
/// Implementations must be `Send + Sync` to allow parallel split search
/// across columns via `rayon`.
///
/// # Target detection
///
/// The default [`is_target`](ColumnView::is_target) implementation checks
/// whether the column name starts with the configured `TARGET_PREFIX`
/// constant.
pub trait ColumnView: Send + Sync {
    /// Column name.
    fn name(&self) -> &str;

    /// Number of rows in the full dataset.
    fn len(&self) -> usize;

    /// Logical data type.
    fn logical_dtype(&self) -> LogicalDType;

    /// Fixed bounds in this column's coordinate system.
    fn support(&self) -> Option<crate::frame::ContinuousSupport> {
        None
    }

    /// Get a continuous (f64) value at row `idx`. Returns `None` for nulls.
    fn get_f64(&self, idx: usize) -> Option<f64>;

    /// Get a categorical value at row `idx` as a usize code. Returns `None` for nulls.
    fn get_cat(&self, idx: usize) -> Option<usize>;

    /// Get an integer (i64) value at row `idx`. Returns `None` for nulls.
    fn get_i64(&self, idx: usize) -> Option<i64>;

    /// Whether the value at `idx` is null.
    fn is_null(&self, idx: usize) -> bool;

    /// Whether this is a target column (name starts with `TARGET_PREFIX`).
    fn is_target(&self) -> bool {
        self.name().starts_with(TARGET_PREFIX)
    }

    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Sorted string labels for categorical columns, mapping code → label.
    ///
    /// Returns `None` for non-categorical columns. The returned slice has
    /// length equal to the number of categories; entry `i` is the label for
    /// code `i`.
    fn cat_labels(&self) -> Option<&[String]> {
        None
    }

    /// Get the value at `idx` as a dtype-erased [`DynValue`].
    ///
    /// The default implementation dispatches on [`logical_dtype`](ColumnView::logical_dtype).
    /// Custom backends can override this for efficiency.
    fn get_dyn_value(&self, idx: usize) -> Option<DynValue> {
        match self.logical_dtype() {
            LogicalDType::Continuous | LogicalDType::QuantizedContinuous(_) => {
                self.get_f64(idx).map(DynValue::Continuous)
            }
            LogicalDType::Categorical => self.get_cat(idx).map(DynValue::Categorical),
            LogicalDType::Integer => self.get_i64(idx).map(DynValue::Integer),
        }
    }
}

// ---------------------------------------------------------------------------
// DatasetView trait
// ---------------------------------------------------------------------------

/// Read-only, tabular view of a dataset with presorted indices and weights.
///
/// This is the main entry point for the tree builder. A `DatasetView`:
///
/// 1. Provides [`ColumnView`] handles for feature and target columns.
/// 2. Stores globally presorted row indices per column (ascending, nulls last),
///    used by the root [`Node`](super::node::Node) to initialize its sorted
///    index maps.
/// 3. Stores per-sample weights for the three measures.
///
/// # Thread Safety
///
/// Must be `Send + Sync` since the tree builder shares the dataset across
/// rayon parallel iterators.
pub trait DatasetView: Send + Sync {
    /// Total number of rows.
    fn n_rows(&self) -> usize;

    /// Total number of columns (features + targets).
    fn n_columns(&self) -> usize;

    /// Access a column by name.
    fn column(&self, name: &str) -> Option<&dyn ColumnView>;

    /// All columns.
    fn columns(&self) -> Vec<&dyn ColumnView>;

    /// Feature columns only (not prefixed with `TARGET_PREFIX`).
    fn feature_columns(&self) -> Vec<&dyn ColumnView>;

    /// Target columns only (prefixed with `TARGET_PREFIX`).
    fn target_columns(&self) -> Vec<&dyn ColumnView>;

    /// All column names.
    fn column_names(&self) -> Vec<&str>;

    /// Global pre-sorted indices for a column (ascending, nulls last).
    fn sorted_indices(&self, col: &str) -> &[u32];

    /// Per-sample weights for the XY measure.
    fn weights_xy(&self) -> &[f64];

    /// Per-sample weights for the X measure.
    fn weights_x(&self) -> &[f64];

    /// Per-sample weights for the Y measure.
    fn weights_y(&self) -> &[f64];
}

// ---------------------------------------------------------------------------
// Prepared dataset shared by estimator families.
// ---------------------------------------------------------------------------

pub struct NativeDataset {
    columns: Vec<NativeColumn>,
    col_index: HashMap<String, usize>,
    sorted_indices: HashMap<String, Vec<u32>>,
    weights_xy: Arc<[f64]>,
    weights_x: Arc<[f64]>,
    weights_y: Arc<[f64]>,
    n_rows: usize,
}

impl NativeDataset {
    pub fn category_labels(&self) -> HashMap<String, Vec<String>> {
        self.columns
            .iter()
            .filter_map(|c| {
                c.cat_labels()
                    .map(|labels| (c.name().to_owned(), labels.to_vec()))
            })
            .collect()
    }
}

impl DatasetView for NativeDataset {
    fn n_rows(&self) -> usize {
        self.n_rows
    }

    fn n_columns(&self) -> usize {
        self.columns.len()
    }

    fn column(&self, name: &str) -> Option<&dyn ColumnView> {
        self.col_index
            .get(name)
            .map(|&i| &self.columns[i] as &dyn ColumnView)
    }

    fn columns(&self) -> Vec<&dyn ColumnView> {
        self.columns.iter().map(|c| c as &dyn ColumnView).collect()
    }

    fn feature_columns(&self) -> Vec<&dyn ColumnView> {
        self.columns
            .iter()
            .filter(|c| !c.is_target())
            .map(|c| c as &dyn ColumnView)
            .collect()
    }

    fn target_columns(&self) -> Vec<&dyn ColumnView> {
        self.columns
            .iter()
            .filter(|c| c.is_target())
            .map(|c| c as &dyn ColumnView)
            .collect()
    }

    fn column_names(&self) -> Vec<&str> {
        self.columns.iter().map(|c| c.name()).collect()
    }

    fn sorted_indices(&self, col: &str) -> &[u32] {
        self.sorted_indices
            .get(col)
            .map(|v| v.as_slice())
            .unwrap_or(&[])
    }

    fn weights_xy(&self) -> &[f64] {
        &self.weights_xy
    }

    fn weights_x(&self) -> &[f64] {
        &self.weights_x
    }

    fn weights_y(&self) -> &[f64] {
        &self.weights_y
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quantize_value_preserves_large_integer_representatives() {
        let spec = QuantizedContinuousSpec::new(1.0).unwrap();
        for expected in [
            9_000_000_000_000_000_i64,
            9_000_000_000_000_001_i64,
            -9_000_000_000_000_000_i64,
            -9_000_000_000_000_001_i64,
        ] {
            let value = expected as f64;
            assert_eq!(
                value as i64, expected,
                "fixture must be exactly representable"
            );
            assert_eq!(
                spec.quantize_value(value),
                Ok(expected),
                "representative {value} must remain in lattice bin {expected}"
            );
        }
    }

    #[test]
    fn quantize_value_preserves_large_within_bin_offsets() {
        let spec = QuantizedContinuousSpec::new(1.0).unwrap();
        let base = 100_000_000_000_000_i64;
        for offset in [0.25, 0.3125] {
            let value = base as f64 + offset;
            assert_eq!(spec.quantize_value(value), Ok(base), "value {value}");
        }
    }

    #[test]
    fn quantize_value_does_not_promote_offset_equal_to_repair_tolerance() {
        let spec = QuantizedContinuousSpec::new(1.0).unwrap();
        let base = 1_000_000_000_000_000_i64;

        assert_eq!(spec.quantize_value(base as f64 + 0.375), Ok(base));
        assert_eq!(spec.quantize_value(base as f64 + 0.5), Ok(base + 1));
    }

    #[test]
    fn quantize_value_handles_subnormal_resolution_without_underflow_drift() {
        let resolution = f64::from_bits(1);
        let spec = QuantizedContinuousSpec::new(resolution).unwrap();
        assert_eq!(spec.quantize_value(0.0), Ok(0));
        assert!(spec.quantize_value(1.0).unwrap_err().contains("outside"));
    }

    #[test]
    fn quantize_value_preserves_half_up_and_near_boundary_semantics() {
        let unit = QuantizedContinuousSpec::new(1.0).unwrap();
        for (value, expected) in [
            (0.5, 1),
            (-0.5, 0),
            (0.5 - 1e-12, 0),
            (0.5 + 1e-12, 1),
            (-0.5 - 1e-12, -1),
            (-0.5 + 1e-12, 0),
        ] {
            assert_eq!(unit.quantize_value(value), Ok(expected), "value {value}");
        }

        let decimal = QuantizedContinuousSpec::new(0.2).unwrap();
        assert_eq!(decimal.quantize_value(0.3), Ok(2));
        assert_eq!(decimal.quantize_value(-0.3), Ok(-1));
    }
}
