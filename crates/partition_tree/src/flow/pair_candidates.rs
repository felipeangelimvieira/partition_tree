//! Fixed-budget random-pair midpoints of the current transported Y values.
use crate::column_split::continuous::{ContinuousCandidate, ContinuousTargetCandidateGenerator};
use crate::dataset_view::ColumnView;
use rand::{SeedableRng, rngs::StdRng, seq::SliceRandom};

pub(crate) struct PairMidpointCandidates {
    pub seed: u64,
    pub max_pairs: usize,
}

impl ContinuousTargetCandidateGenerator for PairMidpointCandidates {
    fn generate(
        &self,
        rows: &[u32],
        _valid: &[usize],
        column: &dyn ColumnView,
        cap: Option<usize>,
    ) -> Vec<ContinuousCandidate> {
        let count = self
            .max_pairs
            .min(rows.len() / 2)
            .min(cap.unwrap_or(usize::MAX));
        if count == 0 {
            return Vec::new();
        }
        let mut shuffled = rows.to_vec();
        let mut rng = StdRng::seed_from_u64(self.seed);
        let (chosen, _) = shuffled.partial_shuffle(&mut rng, 2 * count);
        // Pair randomly before calculating midpoints. Never sort Y to choose pairs.
        let mut candidates = chosen
            .chunks_exact(2)
            .filter_map(|pair| {
                let a = column.get_f64(pair[0] as usize)?;
                let b = column.get_f64(pair[1] as usize)?;
                let threshold = a.midpoint(b);
                if !threshold.is_finite() {
                    return None;
                }
                // Existing sorted indexes are used only AFTER the midpoint exists,
                // to locate exact prefix masses for value < threshold routing.
                let left =
                    rows.partition_point(|&row| column.get_f64(row as usize).unwrap() < threshold);
                (left > 0 && left < rows.len()).then_some(ContinuousCandidate {
                    boundary_position: left.saturating_sub(1),
                    threshold,
                })
            })
            .collect::<Vec<_>>();
        // The shared prefix-mass scan requires sorted thresholds, not sorted pairs.
        candidates.sort_by(|a, b| a.threshold.total_cmp(&b.threshold));
        candidates.dedup_by(|a, b| a.threshold == b.threshold);
        candidates
    }
}

#[cfg(test)]
mod tests {
    use crate::flow::test_frame::floats;
    use estimators::PTFrame;

    use super::*;
    use crate::dataset_view::{DatasetView, NativeDataset};

    #[test]
    fn random_pairs_keep_actual_midpoints_and_exact_boundaries() {
        let values: Vec<f64> = (0..16).map(|i| 2_f64.powi(i)).collect();
        let frame = PTFrame::from_columns([("target", floats(values.iter().copied()))]).unwrap();
        let data = NativeDataset::presorted(&frame, &Default::default()).unwrap();
        let col = data.column("target").unwrap();
        let rows: Vec<u32> = (0..16).collect();
        let generate = |seed, max_pairs| {
            PairMidpointCandidates { seed, max_pairs }.generate(&rows, &[], col, None)
        };
        let all = generate(7, usize::MAX);
        assert_eq!(all.len(), 8);
        assert!(all.iter().all(|candidate| {
            let t = candidate.threshold;
            values
                .iter()
                .enumerate()
                .any(|(i, &a)| values[i + 1..].iter().any(|&b| t == (a + b) / 2.0))
                && candidate.boundary_position + 1 == values.partition_point(|&v| v < t)
        }));
        assert!(
            all.iter().any(|c| c.threshold
                != (values[c.boundary_position] + values[c.boundary_position + 1]) / 2.0),
            "pairing must not be restricted to adjacent sorted observations"
        );
        let thresholds =
            |items: Vec<ContinuousCandidate>| items.iter().map(|c| c.threshold).collect::<Vec<_>>();
        assert_eq!(thresholds(generate(7, 3)), thresholds(generate(7, 3)));
        assert_eq!(generate(7, 3).len(), 3);
        assert_ne!(thresholds(generate(7, 3)), thresholds(generate(8, 3)));
        assert!(all.windows(2).all(|w| w[0].threshold < w[1].threshold));
        let generator = PairMidpointCandidates {
            seed: 7,
            max_pairs: 32,
        };
        assert_eq!(generator.generate(&rows, &[], col, Some(2)).len(), 2);
        assert!(generator.generate(&rows, &[], col, Some(0)).is_empty());
        assert!(generator.generate(&[], &[], col, None).is_empty());
        assert!(generator.generate(&rows[..1], &[], col, None).is_empty());
        let tied_frame = PTFrame::from_columns([("target", floats([1.0; 16]))]).unwrap();
        let tied_data = NativeDataset::presorted(&tied_frame, &Default::default()).unwrap();
        assert!(
            generator
                .generate(&rows, &[], tied_data.column("target").unwrap(), None)
                .is_empty()
        );
    }
}
