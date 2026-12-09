use serde::{Deserialize, Serialize};

use crate::binning::default_optional_max_bins;
use crate::loss::LossFunc;
use crate::split_result::SplitRestrictions;
use crate::{DatasetView, SplitKind, validate_max_bins};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BalancingTreeBuilderConfig {
    /// Maximum number of leaves. `None` means that growth has no explicit
    /// leaf-count bound and stops only when no admissible split remains.
    pub max_leaves: Option<usize>,
    /// Independent limits on accepted feature and target splits in one tree.
    pub max_x_splits: Option<usize>,
    pub max_y_splits: Option<usize>,
    /// Maximum number of fallback splits across the entire tree.
    pub max_exploration_rounds: usize,
    /// Per-child split constraints, shared with the partition tree builder.
    ///
    /// Balancing cells have infinite geometric target volume, so
    /// `min_volume_fraction` must be zero. See [`Self::validate`].
    pub restrictions: SplitRestrictions,
    pub row_subsampling_per_tree: Option<f64>,
    pub row_subsampling_per_tree_with_replacement: bool,
    pub col_subsample_per_node: Option<f64>,
    pub max_candidate_split_points: Option<usize>,
    /// `None` scans exact numeric X thresholds; `Some(n)` scans boundaries
    /// from at most `n` deterministic bins per numeric feature.
    #[serde(default = "default_optional_max_bins")]
    pub x_max_bins: Option<usize>,
    /// `None` scans exact numeric Y thresholds; `Some(n)` scans boundaries
    /// from at most `n` deterministic bins per numeric target.
    #[serde(default = "default_optional_max_bins")]
    pub y_max_bins: Option<usize>,
    pub seed: Option<u64>,
}

impl Default for BalancingTreeBuilderConfig {
    fn default() -> Self {
        Self {
            max_leaves: None,
            max_x_splits: None,
            max_y_splits: None,
            max_exploration_rounds: 2,
            restrictions: SplitRestrictions {
                min_samples_xy: 0.0,
                min_samples_x: 1.0,
                min_samples_y: 1.0,
                min_samples_split: 0.0,
                ..SplitRestrictions::default()
            },
            row_subsampling_per_tree: None,
            row_subsampling_per_tree_with_replacement: true,
            col_subsample_per_node: None,
            max_candidate_split_points: None,
            x_max_bins: default_optional_max_bins(),
            y_max_bins: default_optional_max_bins(),
            seed: None,
        }
    }
}

impl BalancingTreeBuilderConfig {
    pub fn validate(&self) -> Result<(), String> {
        if self.max_leaves == Some(0) {
            return Err("max_leaves must be at least 1".to_string());
        }
        for (name, value) in [
            ("min_samples_xy", self.restrictions.min_samples_xy),
            ("min_samples_x", self.restrictions.min_samples_x),
            ("min_samples_y", self.restrictions.min_samples_y),
            ("min_samples_split", self.restrictions.min_samples_split),
        ] {
            if !value.is_finite() || value < 0.0 {
                return Err(format!("{name} must be finite and non-negative"));
            }
        }
        if !self.restrictions.min_gain.is_finite() || self.restrictions.min_gain < 0.0 {
            return Err("min_gain must be finite and non-negative".to_string());
        }
        if self.restrictions.min_volume_fraction != 0.0 {
            return Err(
                "min_volume_fraction must be zero because balancing cells have unbounded target volume"
                    .to_string(),
            );
        }
        for (name, fraction) in [
            ("row_subsampling_per_tree", self.row_subsampling_per_tree),
            ("col_subsample_per_node", self.col_subsample_per_node),
        ] {
            if let Some(fraction) = fraction {
                if !fraction.is_finite() || !(0.0 < fraction && fraction <= 1.0) {
                    return Err(format!("{name} must be finite and in (0, 1]"));
                }
            }
        }
        if self.max_candidate_split_points == Some(0) {
            return Err("max_candidate_split_points must be at least 1".to_string());
        }
        for (name, value) in [
            ("x_max_bins", self.x_max_bins),
            ("y_max_bins", self.y_max_bins),
        ] {
            if let Some(value) = value {
                validate_max_bins(name, value)?;
            }
        }
        Ok(())
    }

    /// Validate the config together with the loss it will be built with.
    ///
    /// Balancing cells are unbounded, so a loss measured against geometric
    /// target volume would take `ln(inf)`. The loss must use an empirical Y measure.
    pub fn validate_with_loss(&self, loss: &dyn LossFunc) -> Result<(), String> {
        self.validate()?;
        if !loss.uses_empirical_y_measure() {
            return Err(
                "unbounded balancing cells require a loss with an empirical Y measure \
                 because their geometric target volume is infinite"
                    .to_string(),
            );
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct CoordinateOrder {
    pub columns: Vec<String>,
    pub kinds: Vec<SplitKind>,
}

impl CoordinateOrder {
    pub fn interleaved(dataset: &dyn DatasetView) -> Self {
        let features = dataset.feature_columns();
        let targets = dataset.target_columns();
        let mut columns = Vec::with_capacity(features.len() + targets.len());
        let mut kinds = Vec::with_capacity(features.len() + targets.len());

        for index in 0..features.len().max(targets.len()) {
            if let Some(column) = features.get(index) {
                columns.push(column.name().to_string());
                kinds.push(SplitKind::XSplit);
            }
            if let Some(column) = targets.get(index) {
                columns.push(column.name().to_string());
                kinds.push(SplitKind::YSplit);
            }
        }

        Self { columns, kinds }
    }

    pub fn next_opposite_cursor(&self, selected: usize) -> usize {
        if self.kinds.is_empty() {
            return 0;
        }
        let selected = selected % self.kinds.len();
        let selected_kind = self.kinds[selected];
        (1..=self.kinds.len())
            .map(|offset| (selected + offset) % self.kinds.len())
            .find(|&index| self.kinds[index] != selected_kind)
            .unwrap_or(selected)
    }
}
