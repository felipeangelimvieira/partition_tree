//! Quantized-continuous dtype plugin.
//!
//! Handles `f64` columns by snapping values to bins centered on `resolution * i`.
//! Rule and split semantics match the integer dtype on that lattice while
//! preserving `f64` values in the public API.
use crate::conf::TARGET_PREFIX;
use crate::rules::QuantizedContinuousInterval;

use super::DTypePlugin;
use crate::column_split::{ColumnSplitSearcher, QuantizedContinuousColumnSplitSearcher};
use crate::dataset_view::{ColumnView, LogicalDType, LogicalDTypeKind};
use crate::rule::DynRule;

/// Largest lattice-domain span that preserves distinct unit-space boundaries in `f64`.
pub(crate) const MAX_EXACT_QUANTIZED_DOMAIN_SPAN: i128 = (1_i128 << 52) - 1;

/// Plugin for quantized-continuous columns.
pub struct QuantizedContinuousPlugin {
    searcher: QuantizedContinuousColumnSplitSearcher,
}

pub(crate) fn expand_quantized_target_bounds(
    min_idx: i64,
    max_idx: i64,
    _resolution: f64,
    boundaries_expansion_factor: f64,
) -> (i64, i64) {
    let span = i128::from(max_idx) - i128::from(min_idx);
    let padding = span as f64 * boundaries_expansion_factor.max(0.0) / 2.0;
    let extra = if padding.is_finite() {
        (padding - 0.5).ceil().max(0.0) as i128
    } else {
        i128::MAX
    };
    let low = i128::from(min_idx).saturating_sub(extra);
    let high = i128::from(max_idx).saturating_add(extra);
    (
        low.clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64,
        high.clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64,
    )
}

impl QuantizedContinuousPlugin {
    /// Create a new quantized-continuous plugin.
    pub fn new() -> Self {
        Self {
            searcher: QuantizedContinuousColumnSplitSearcher,
        }
    }

    fn resolution_for_column(col: &dyn ColumnView) -> f64 {
        match col.logical_dtype() {
            LogicalDType::QuantizedContinuous(spec) => spec.resolution(),
            dtype => panic!("QuantizedContinuousPlugin requires a quantized column, got {dtype:?}"),
        }
    }

    fn scan_lattice_bounds(col: &dyn ColumnView, resolution: f64) -> Option<(i64, i64)> {
        let mut min_idx = i64::MAX;
        let mut max_idx = i64::MIN;

        for i in 0..col.len() {
            let Some(value) = col.get_f64(i) else {
                continue;
            };

            let idx = QuantizedContinuousInterval::quantize_value(value, resolution)
                .unwrap_or_else(|_| {
                    panic!(
                        "Column '{}' uses QuantizedContinuous(resolution={}) but value {} could not be quantized",
                        col.name(),
                        resolution,
                        value
                    )
                });

            if idx < min_idx {
                min_idx = idx;
            }
            if idx > max_idx {
                max_idx = idx;
            }
        }

        if min_idx > max_idx {
            None
        } else {
            Some((min_idx, max_idx))
        }
    }
}

impl Default for QuantizedContinuousPlugin {
    fn default() -> Self {
        Self::new()
    }
}

impl DTypePlugin for QuantizedContinuousPlugin {
    fn logical_dtype_kind(&self) -> LogicalDTypeKind {
        LogicalDTypeKind::QuantizedContinuous
    }

    fn default_rule(
        &self,
        col: &dyn ColumnView,
        boundaries_expansion_factor: f64,
    ) -> Box<dyn DynRule> {
        let resolution = Self::resolution_for_column(col);
        let is_target = col.name().starts_with(TARGET_PREFIX);
        let bounds = Self::scan_lattice_bounds(col, resolution);

        if is_target {
            let (min_idx, max_idx) = bounds.unwrap_or((0, 1));
            let (low_idx, high_idx) = expand_quantized_target_bounds(
                min_idx,
                max_idx,
                resolution,
                boundaries_expansion_factor,
            );

            Box::new(QuantizedContinuousInterval::new(
                low_idx,
                high_idx,
                resolution,
                Some((low_idx, high_idx)),
                true,
            ))
        } else {
            Box::new(QuantizedContinuousInterval::new(
                i64::MIN,
                i64::MAX,
                resolution,
                Some((i64::MIN, i64::MAX)),
                true,
            ))
        }
    }

    fn split_searcher(&self) -> &dyn ColumnSplitSearcher {
        &self.searcher
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::conf::target_name;
    use crate::dataset_view::{DatasetView, NativeDataset, QuantizedContinuousSpec};
    use arrow_array::{ArrayRef, Float64Array};
    use estimators::PTFrame;
    use std::collections::HashMap;
    use std::sync::Arc;

    fn quantized_view(df: &PTFrame) -> NativeDataset {
        let mut overrides = std::collections::HashMap::new();
        overrides.insert(
            "x1".to_string(),
            LogicalDType::quantized_continuous(0.5).unwrap(),
        );
        NativeDataset::presorted(df, &overrides).unwrap()
    }

    #[test]
    fn quantized_plugin_creates_unbounded_feature_rule() {
        let df = PTFrame::from_columns([(
            "x1".to_owned(),
            Arc::new(Float64Array::from(vec![0.0_f64, 0.5, 1.0])) as ArrayRef,
        )])
        .unwrap();
        let view = quantized_view(&df);
        let col = view.column("x1").unwrap();

        let plugin = QuantizedContinuousPlugin::new();
        let rule = plugin.default_rule(col, 0.1);

        let qi = rule
            .as_any()
            .downcast_ref::<QuantizedContinuousInterval>()
            .expect("expected QuantizedContinuousInterval");
        assert_eq!(qi.resolution, 0.5);
        assert_eq!(qi.low_idx, i64::MIN);
        assert_eq!(qi.high_idx, i64::MAX);
    }

    #[test]
    fn quantized_plugin_creates_bounded_target_rule() {
        let df = PTFrame::from_columns([(
            target_name("y1"),
            Arc::new(Float64Array::from(vec![10.0_f64, 10.5, 11.0])) as ArrayRef,
        )])
        .unwrap();

        let mut overrides = std::collections::HashMap::new();
        overrides.insert(
            target_name("y1"),
            LogicalDType::quantized_continuous(0.5).unwrap(),
        );
        let view = NativeDataset::presorted(&df, &overrides).unwrap();
        let col = view.column(target_name("y1").as_str()).unwrap();

        let plugin = QuantizedContinuousPlugin::new();
        let rule = plugin.default_rule(col, 0.1);

        let qi = rule
            .as_any()
            .downcast_ref::<QuantizedContinuousInterval>()
            .expect("expected QuantizedContinuousInterval");
        assert!(qi.low() <= 10.0, "low should be at or below min value");
        assert!(qi.high() >= 11.0, "high should be at or above max value");
    }

    #[test]
    fn quantized_plugin_expands_targets_by_value_magnitude() {
        let df = PTFrame::from_columns([(
            target_name("y1"),
            Arc::new(Float64Array::from(vec![10.0_f64, 10.5, 11.0])) as ArrayRef,
        )])
        .unwrap();

        let mut overrides = std::collections::HashMap::new();
        overrides.insert(
            target_name("y1"),
            LogicalDType::quantized_continuous(0.5).unwrap(),
        );
        let view = NativeDataset::presorted(&df, &overrides).unwrap();
        let col = view.column(target_name("y1").as_str()).unwrap();

        let plugin = QuantizedContinuousPlugin::new();
        let rule = plugin.default_rule(col, 0.1);

        let qi = rule
            .as_any()
            .downcast_ref::<QuantizedContinuousInterval>()
            .expect("expected QuantizedContinuousInterval");
        assert_eq!(
            qi.low_idx, 20,
            "small value-space expansion should not add a full extra bin on the left"
        );
        assert_eq!(
            qi.high_idx, 22,
            "small value-space expansion should not add a full extra bin on the right"
        );
        assert!((qi.low() - 9.75).abs() < 1e-10);
        assert!((qi.high() - 11.25).abs() < 1e-10);
    }

    #[test]
    fn shared_target_bounds_match_plugin_root_rule() {
        for (values, resolution, expansion) in [
            (vec![10.0, 10.5, 11.0], 0.5, 0.1),
            (vec![-2.0, -1.5, -1.0], 0.5, 0.25),
            (vec![3.0, 3.0], 1.0, 0.0),
        ] {
            let min_idx = values
                .iter()
                .map(|&v| {
                    QuantizedContinuousSpec::new(resolution)
                        .unwrap()
                        .quantize_value(v)
                        .unwrap()
                })
                .min()
                .unwrap();
            let max_idx = values
                .iter()
                .map(|&v| {
                    QuantizedContinuousSpec::new(resolution)
                        .unwrap()
                        .quantize_value(v)
                        .unwrap()
                })
                .max()
                .unwrap();
            let expected = expand_quantized_target_bounds(min_idx, max_idx, resolution, expansion);
            let df = PTFrame::from_columns([(
                target_name("y"),
                Arc::new(Float64Array::from(values)) as ArrayRef,
            )])
            .unwrap();
            let mut overrides = HashMap::new();
            overrides.insert(
                target_name("y"),
                LogicalDType::quantized_continuous(resolution).unwrap(),
            );
            let view = NativeDataset::presorted(&df, &overrides).unwrap();
            let rule = QuantizedContinuousPlugin::new()
                .default_rule(view.column(target_name("y").as_str()).unwrap(), expansion);
            let interval = rule
                .as_any()
                .downcast_ref::<QuantizedContinuousInterval>()
                .unwrap();
            assert_eq!((interval.low_idx, interval.high_idx), expected);
        }
    }

    #[test]
    fn zero_expansion_preserves_large_odd_lattice_bounds() {
        let positive = 9_000_000_000_000_001_i64;
        let cases = [
            (positive, positive),
            (positive, positive + 128),
            (-positive, -positive),
            (-positive - 128, -positive),
        ];

        for (min_idx, max_idx) in cases {
            assert_eq!(
                expand_quantized_target_bounds(min_idx, max_idx, 1.0, 0.0),
                (min_idx, max_idx)
            );
        }
    }

    #[test]
    fn quantized_plugin_logical_dtype_kind() {
        let plugin = QuantizedContinuousPlugin::new();
        assert_eq!(
            plugin.logical_dtype_kind(),
            LogicalDTypeKind::QuantizedContinuous
        );
    }
}
