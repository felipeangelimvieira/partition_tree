use std::panic::{AssertUnwindSafe, catch_unwind};

use crate::flow::transport::PiecewiseLinearMap;
use crate::validation::CRPS_QUANTILE_LEVELS;

#[derive(Debug, Clone, PartialEq)]
struct CompositionBlock {
    layer_count: usize,
    map: PiecewiseLinearMap,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub(super) struct OnlineQuantileState {
    blocks: Vec<CompositionBlock>,
    layer_count: usize,
}

impl OnlineQuantileState {
    pub(super) fn new() -> Self {
        Self::default()
    }

    pub(super) fn append(&mut self, layer: PiecewiseLinearMap) -> Result<(), String> {
        validate_map(&layer).map_err(|error| format!("incoming layer is invalid: {error}"))?;
        let next_total = self
            .layer_count
            .checked_add(1)
            .ok_or_else(|| "online quantile layer count overflowed".to_string())?;
        let mut pending = CompositionBlock {
            layer_count: 1,
            map: layer,
        };

        let mut merged_suffix_len = 0usize;
        while let Some(older_index) = self
            .blocks
            .len()
            .checked_sub(merged_suffix_len.saturating_add(1))
        {
            let older = &self.blocks[older_index];
            if older.layer_count != pending.layer_count {
                break;
            }
            let merged_count = pending
                .layer_count
                .checked_mul(2)
                .ok_or_else(|| "online quantile block length overflowed".to_string())?;
            let merged = catch_unwind(AssertUnwindSafe(|| pending.map.compose(&older.map)))
                .map_err(|_| "online quantile map composition panicked".to_string())?;
            validate_map(&merged).map_err(|error| {
                format!(
                    "composition of a {}-layer block and a {}-layer block is invalid: {error}",
                    pending.layer_count, older.layer_count
                )
            })?;
            pending = CompositionBlock {
                layer_count: merged_count,
                map: merged,
            };
            merged_suffix_len += 1;
        }

        let keep = self.blocks.len() - merged_suffix_len;
        if keep > 0 && self.blocks[keep - 1].layer_count <= pending.layer_count {
            return Err("online quantile block lengths would not remain descending".to_string());
        }
        self.blocks.truncate(keep);
        self.blocks.push(pending);
        self.layer_count = next_total;
        #[cfg(test)]
        self.validate_invariants()
            .expect("online quantile append must preserve invariants");
        Ok(())
    }

    pub(super) fn eval(&self, unit_value: f64) -> Result<f64, String> {
        validate_query(unit_value, true)?;
        if self.blocks.is_empty() {
            return Err("online quantile state has no layers".to_string());
        }
        checked_fold(
            unit_value,
            self.blocks.iter().map(|block| (&block.map, false)),
        )
    }

    pub(super) fn invert(&self, probability: f64) -> Result<f64, String> {
        validate_query(probability, false)?;
        if self.blocks.is_empty() {
            return Err("online quantile state has no layers".to_string());
        }
        checked_fold(
            probability,
            self.blocks.iter().rev().map(|block| (&block.map, true)),
        )
    }

    pub(super) fn invert_crps_levels(&self) -> Result<[f64; 10], String> {
        if self.blocks.is_empty() {
            return Err("online quantile state has no layers".to_string());
        }
        let mut levels = CRPS_QUANTILE_LEVELS;
        for block in self.blocks.iter().rev() {
            // Ten ordered queries can share a cursor, but scanning a large block gets expensive.
            let map = &block.map;
            let mut cursor = 0;
            for value in &mut levels {
                *value = checked_unit_value(if map.knots_y.len() <= 64 {
                    map.invert_with_cursor(*value, &mut cursor)
                } else {
                    map.invert(*value)
                })?;
            }
        }
        Ok(levels)
    }

    #[cfg(test)]
    fn validate_invariants(&self) -> Result<(), String> {
        if self.blocks.iter().any(|block| {
            block.layer_count == 0
                || !block.layer_count.is_power_of_two()
                || validate_map(&block.map).is_err()
        }) {
            return Err("online quantile state contains an invalid block".to_string());
        }
        if !self
            .blocks
            .windows(2)
            .all(|pair| pair[0].layer_count > pair[1].layer_count)
        {
            return Err(
                "online quantile block lengths are not unique descending powers of two".to_string(),
            );
        }
        let represented = self.blocks.iter().try_fold(0usize, |total, block| {
            total
                .checked_add(block.layer_count)
                .ok_or_else(|| "online quantile represented depth overflowed".to_string())
        })?;
        if represented != self.layer_count {
            return Err(format!(
                "online quantile blocks represent {represented} layers but state records {}",
                self.layer_count
            ));
        }
        Ok(())
    }

    #[cfg(test)]
    fn block_layer_counts(&self) -> Vec<usize> {
        self.blocks.iter().map(|block| block.layer_count).collect()
    }

    #[cfg(test)]
    fn layer_count(&self) -> usize {
        self.layer_count
    }
}

fn validate_map(map: &PiecewiseLinearMap) -> Result<(), String> {
    let (xs, ys) = (&map.knots_x, &map.knots_y);
    if xs.len() < 2 || xs.len() != ys.len() {
        return Err(format!(
            "knots_x has {} entries and knots_y has {}; need equal lengths of at least 2",
            xs.len(),
            ys.len()
        ));
    }
    for (axis, knots) in [("knots_x", xs), ("knots_y", ys)] {
        if let Some(index) = knots.iter().position(|value| !value.is_finite()) {
            return Err(format!("{axis}[{index}] is not finite: {:?}", knots[index]));
        }
        let last = knots.len() - 1;
        if knots[0] != 0.0 || knots[last] != 1.0 {
            return Err(format!(
                "{axis} must run from 0.0 to 1.0 but has first {:?} and last {:?}",
                knots[0], knots[last]
            ));
        }
        if let Some(index) = knots.windows(2).position(|pair| pair[0] >= pair[1]) {
            let (left, right) = (knots[index], knots[index + 1]);
            let ulps = if left.is_sign_negative() == right.is_sign_negative() {
                format!(", {} ULP apart", left.to_bits().abs_diff(right.to_bits()))
            } else {
                String::new()
            };
            return Err(format!(
                "{axis} is not strictly increasing at indices {index} and {}: {left:?} then {right:?}{ulps}",
                index + 1
            ));
        }
    }
    Ok(())
}

fn validate_query(value: f64, allow_endpoints: bool) -> Result<(), String> {
    let valid = value.is_finite()
        && if allow_endpoints {
            (0.0..=1.0).contains(&value)
        } else {
            0.0 < value && value < 1.0
        };
    valid.then_some(()).ok_or_else(|| {
        if allow_endpoints {
            format!("online quantile evaluation requires a finite value in [0, 1], got {value}")
        } else {
            format!(
                "online quantile inversion requires a finite probability in (0, 1), got {value}"
            )
        }
    })
}

fn checked_fold<'a, I>(initial: f64, steps: I) -> Result<f64, String>
where
    I: IntoIterator<Item = (&'a PiecewiseLinearMap, bool)>,
{
    steps.into_iter().try_fold(initial, |value, (map, invert)| {
        let next = if invert {
            map.invert(value)
        } else {
            map.eval(value)
        };
        checked_unit_value(next)
    })
}

fn checked_unit_value(value: f64) -> Result<f64, String> {
    if value.is_finite() && (0.0..=1.0).contains(&value) {
        Ok(value)
    } else {
        Err(format!(
            "online quantile map produced invalid unit value {value}"
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::flow::transport::near_boundary_composition_maps;

    fn map(left_density: f64) -> PiecewiseLinearMap {
        PiecewiseLinearMap::from_density_segments(&[
            (left_density, 0.0, 0.5),
            (2.0 - left_density, 0.5, 1.0),
        ])
    }

    #[test]
    fn blocks_follow_binary_prefix_partition() {
        let mut state = OnlineQuantileState::new();
        let expected = [
            vec![1],
            vec![2],
            vec![2, 1],
            vec![4],
            vec![4, 1],
            vec![4, 2],
            vec![4, 2, 1],
            vec![8],
            vec![8, 1],
            vec![8, 2],
        ];
        for (depth, expected_lengths) in expected.into_iter().enumerate() {
            state.append(map(0.6 + 0.05 * depth as f64)).unwrap();
            assert_eq!(state.block_layer_counts(), expected_lengths);
            assert_eq!(state.layer_count(), depth + 1);
        }
    }

    #[test]
    fn forward_and_inverse_match_serial_non_commuting_maps() {
        let maps = [
            map(0.55),
            map(1.35),
            map(0.8),
            map(1.6),
            map(0.7),
            map(1.2),
            map(0.65),
            map(1.45),
            map(0.9),
            map(1.1),
        ];
        let crps_levels = [0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95];
        let mut state = OnlineQuantileState::new();
        for depth in 1..=maps.len() {
            state.append(maps[depth - 1].clone()).unwrap();
            let direct_map = PiecewiseLinearMap::compose_sequence(maps[..depth].iter());
            let mut forward_probes = crps_levels.to_vec();
            forward_probes.extend(
                maps[..depth]
                    .iter()
                    .flat_map(|map| map.knots_x.iter().copied()),
            );
            forward_probes.extend(direct_map.knots_x.iter().copied());
            for probe in forward_probes {
                let direct = maps[..depth]
                    .iter()
                    .fold(probe, |value, layer| layer.eval(value));
                assert!((state.eval(probe).unwrap() - direct).abs() <= 1e-12);
            }
            let mut inverse_probes = crps_levels.to_vec();
            inverse_probes.extend(
                maps[..depth]
                    .iter()
                    .flat_map(|map| map.knots_y.iter().copied()),
            );
            inverse_probes.extend(direct_map.knots_y.iter().copied());
            for probe in inverse_probes
                .into_iter()
                .filter(|value| 0.0 < *value && *value < 1.0)
            {
                let direct_inverse = maps[..depth]
                    .iter()
                    .rev()
                    .fold(probe, |value, layer| layer.invert(value));
                assert!((state.invert(probe).unwrap() - direct_inverse).abs() <= 1e-12);
            }
        }
    }

    /// Probes each value plus its neighbours one and several ulps away, kept inside `(0, 1)`.
    fn with_neighbours(values: impl IntoIterator<Item = f64>) -> Vec<f64> {
        values
            .into_iter()
            .flat_map(|v| {
                let mut near = vec![v];
                let (mut up, mut down) = (v, v);
                for _ in 0..4 {
                    up = up.next_up();
                    down = down.next_down();
                    near.extend([up, down]);
                }
                near
            })
            .filter(|v| 0.0 < *v && *v < 1.0)
            .collect()
    }

    /// Asserts `state` matches serial layer application. Forward error is bounded by
    /// `tol`. Inversion is checked in forward space, `|F_serial(state.invert(p)) - p| <= tol`,
    /// which is the conditioning-aware criterion: no division by (possibly ulp-wide) slopes.
    fn assert_matches_serial(state: &OnlineQuantileState, layers: &[PiecewiseLinearMap], tol: f64) {
        let serial = |x: f64| layers.iter().fold(x, |value, layer| layer.eval(value));
        let composed = PiecewiseLinearMap::compose_sequence(layers.iter());
        let knots_x = layers.iter().flat_map(|l| l.knots_x.iter().copied());
        let knots_y = layers.iter().flat_map(|l| l.knots_y.iter().copied());
        let forward_probes = with_neighbours(knots_x.chain(composed.knots_x.iter().copied()));
        let inverse_probes = with_neighbours(knots_y.chain(composed.knots_y.iter().copied()));
        for probe in forward_probes {
            let got = state.eval(probe).unwrap();
            assert!(
                (got - serial(probe)).abs() <= tol,
                "eval({probe:?}): {got:?} vs {:?}",
                serial(probe)
            );
        }
        for probe in inverse_probes {
            let x = state.invert(probe).unwrap();
            assert!(
                (serial(x) - probe).abs() <= tol,
                "invert({probe:?}) = {x:?}, serial forward {:?}",
                serial(x)
            );
        }
    }

    #[test]
    fn near_boundary_pair_matches_serial_application() {
        let (inner, outer) = near_boundary_composition_maps();
        let layers = [inner, outer];
        let mut state = OnlineQuantileState::new();
        for layer in &layers {
            state.append(layer.clone()).unwrap();
        }
        assert_matches_serial(&state, &layers, 16.0 * f64::EPSILON);
    }

    #[test]
    fn long_sequence_with_coincident_and_adjacent_knots_matches_serial_application() {
        // Split points rotate through: a fresh interior point, the previous layer's ordinate
        // knot (bit-exact), and 1, -1 and 2 ulps beside it. Densities stay within [0.8, 1.2].
        // Tolerance 1e-13: 20 layers of eval, each adding a few ulps (16 * EPSILON ~ 3.6e-15).
        let mut layers: Vec<PiecewiseLinearMap> = Vec::new();
        let mut state = OnlineQuantileState::new();
        for k in 0..20usize {
            let split = match layers.last() {
                None => 0.5,
                Some(prev) => match k % 5 {
                    1 => prev.knots_y[1],
                    2 => prev.knots_y[1].next_up(),
                    3 => prev.knots_y[1].next_down(),
                    4 => prev.knots_y[1].next_up().next_up(),
                    _ => 0.3 + 0.02 * k as f64,
                },
            };
            let left = if k % 2 == 0 { 0.8 } else { 1.2 };
            let right = (1.0 - left * split) / (1.0 - split);
            let layer = PiecewiseLinearMap::from_density_segments(&[
                (left, 0.0, split),
                (right, split, 1.0),
            ]);
            state.append(layer.clone()).unwrap();
            layers.push(layer);
            state.validate_invariants().unwrap();
            assert_eq!(state.layer_count(), k + 1);
            assert_matches_serial(&state, &layers, 1e-13);
        }
        assert_eq!(state.block_layer_counts(), vec![16, 4]);
    }

    #[test]
    fn crps_inversion_matches_scalar_queries_across_blocks() {
        let mut state = OnlineQuantileState::new();
        let knots_x: Vec<_> = (0..=128).map(|i| i as f64 / 128.0).collect();
        state
            .append(PiecewiseLinearMap {
                knots_y: knots_x.iter().map(|x| x * x).collect(),
                knots_x,
            })
            .unwrap();
        state.append(map(1.2)).unwrap();
        state.append(map(0.7)).unwrap();
        assert_eq!(
            state.invert_crps_levels().unwrap(),
            CRPS_QUANTILE_LEVELS.map(|tau| state.invert(tau).unwrap())
        );
    }

    #[test]
    fn empty_state_rejects_evaluation() {
        assert!(OnlineQuantileState::new().eval(0.5).is_err());
    }

    #[test]
    fn query_domains_handle_endpoints_and_non_finite_values() {
        let mut state = OnlineQuantileState::new();
        state.append(map(0.8)).unwrap();

        assert_eq!(state.eval(0.0).unwrap(), 0.0);
        assert_eq!(state.eval(1.0).unwrap(), 1.0);
        assert!(state.invert(0.0).is_err());
        assert!(state.invert(1.0).is_err());
        assert!(state.invert(f64::NAN).is_err());
    }

    #[test]
    fn rejected_incoming_maps_leave_a_populated_state_unchanged() {
        let malformed_maps = [
            PiecewiseLinearMap {
                knots_x: vec![0.0, 0.9],
                knots_y: vec![0.0, 1.0],
            },
            PiecewiseLinearMap {
                knots_x: vec![0.0, f64::NAN, 1.0],
                knots_y: vec![0.0, 0.5, 1.0],
            },
            PiecewiseLinearMap {
                knots_x: vec![0.0, 0.5, 1.0],
                knots_y: vec![0.0, 0.7, 0.6],
            },
        ];
        let mut state = OnlineQuantileState::new();
        state.append(map(0.8)).unwrap();

        for malformed_map in malformed_maps {
            let before = state.clone();
            assert!(state.append(malformed_map).is_err());
            assert_eq!(state, before);
        }
    }

    #[test]
    fn caught_composition_failure_leaves_state_unchanged() {
        let mut state = OnlineQuantileState {
            blocks: vec![CompositionBlock {
                layer_count: 1,
                map: PiecewiseLinearMap {
                    knots_x: vec![0.0, 0.5, 1.0],
                    knots_y: vec![0.0, f64::INFINITY, 1.0],
                },
            }],
            layer_count: 1,
        };
        let before = state.clone();

        assert!(state.append(map(0.8)).is_err());
        assert_eq!(state, before);
    }

    #[test]
    fn ordering_violation_reports_axis_indices_values_and_ulps() {
        let next = f64::from_bits(0.5f64.to_bits() + 3);
        let error = validate_map(&PiecewiseLinearMap {
            knots_x: vec![0.0, next, 0.5, 1.0],
            knots_y: vec![0.0, 0.3, 0.6, 1.0],
        })
        .unwrap_err();
        assert_eq!(
            error,
            format!(
                "knots_x is not strictly increasing at indices 1 and 2: {next:?} then 0.5, 3 ULP apart"
            )
        );
    }

    #[test]
    fn append_labels_incoming_failures() {
        let mut state = OnlineQuantileState::new();
        let error = state
            .append(PiecewiseLinearMap {
                knots_x: vec![0.0, f64::NAN, 1.0],
                knots_y: vec![0.0, 0.5, 1.0],
            })
            .unwrap_err();
        assert_eq!(
            error,
            "incoming layer is invalid: knots_x[1] is not finite: NaN"
        );
    }
}
