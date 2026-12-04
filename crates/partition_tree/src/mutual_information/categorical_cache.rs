//! Dataset-level categorical level ordering, shared across nodes and forest
//! members.
//!
//! `first_occurrence` depends only on the dataset, but the previous
//! implementation rebuilt it inside `categorical_order` on every call --
//! once per node per categorical coordinate, twice over (gain search and
//! exploration search), each time walking every row of the dataset.

use std::collections::HashMap;

use crate::dataset_view::{DatasetView, LogicalDType};

#[derive(Debug, Clone, Default)]
pub(crate) struct MutualInformationCategoricalCache {
    first_occurrence: HashMap<String, HashMap<usize, u32>>,
}

impl MutualInformationCategoricalCache {
    pub(crate) fn fit(dataset: &dyn DatasetView) -> Self {
        let mut first_occurrence = HashMap::new();
        for column in dataset.columns() {
            if column.logical_dtype() != LogicalDType::Categorical {
                continue;
            }
            let mut per_level: HashMap<usize, u32> = HashMap::new();
            for row in 0..dataset.n_rows() as u32 {
                if let Some(category) = column.get_cat(row as usize) {
                    per_level.entry(category).or_insert(row);
                }
            }
            first_occurrence.insert(column.name().to_string(), per_level);
        }
        Self { first_occurrence }
    }

    /// Level order for `column`, or `None` when the cache holds no entry for
    /// it -- either because the column is not categorical, or because this
    /// cache was never fitted on the dataset that owns it.
    ///
    /// Deliberately *not* an empty-map fallback. `categorical_order` indexes
    /// this map with every level present in the node, so a missing entry
    /// there surfaces as a bare `HashMap` index panic inside a sort
    /// comparator, far from the actual mistake. Returning `None` lets the
    /// caller name the column and the real cause.
    pub(crate) fn first_occurrence(&self, column: &str) -> Option<&HashMap<usize, u32>> {
        self.first_occurrence.get(column)
    }
}

#[cfg(test)]
mod tests {
    use crate::conf::target_name;
    use polars::prelude::*;

    use super::*;
    use crate::PolarsDatasetView;

    #[test]
    fn first_occurrence_records_the_earliest_row_per_level() {
        let categories = FrozenCategories::new(["a", "b", "c"]).unwrap();
        let series = Series::new("g".into(), ["c", "a", "b", "a", "c"])
            .cast(&DataType::from_frozen_categories(categories))
            .unwrap();
        let frame = DataFrame::new(vec![
            series.into(),
            Column::new(
                target_name("t").as_str().into(),
                [0.0_f64, 1.0, 0.0, 1.0, 0.0],
            ),
        ])
        .unwrap();
        let dataset = PolarsDatasetView::new(&frame);
        let cache = MutualInformationCategoricalCache::fit(&dataset);

        let column = dataset.column("g").unwrap();
        let first = cache
            .first_occurrence("g")
            .expect("'g' is categorical, so the cache holds its level order");
        let code = |row: usize| column.get_cat(row).unwrap();
        assert_eq!(first[&code(0)], 0, "'c' first appears at row 0");
        assert_eq!(first[&code(1)], 1, "'a' first appears at row 1");
        assert_eq!(first[&code(2)], 2, "'b' first appears at row 2");
        assert!(
            cache.first_occurrence(target_name("t").as_str()).is_none(),
            "non-categorical columns have no level order"
        );
    }
}
