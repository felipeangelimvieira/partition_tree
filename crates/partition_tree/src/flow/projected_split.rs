//! Exact hinge-event split scan for projected target laws.

use crate::api::FitError;
#[cfg(feature = "flow-fit-telemetry")]
use std::sync::Arc;

use rand::{SeedableRng, rngs::StdRng, seq::SliceRandom};

use crate::column_split::clip_candidate_positions;
use crate::loss::{CellStats, LossFunc};
use crate::node::Node;
use crate::rules::ContinuousInterval;
use crate::split_result::{ContinuousSplitOp, SplitKind, SplitPoint, SplitRestrictions};

use super::fiber_law::ProjectedLaw;
use super::flow_target_name;
use super::projected_dataset::ProjectedFlowDataset;
#[cfg(feature = "flow-fit-telemetry")]
use super::telemetry::RoundCounters;

#[derive(Debug, Clone, Copy)]
struct Event {
    position: f64,
    slope_delta: f64,
    point_mass: f64,
}

#[derive(Debug)]
struct ProjectedMassScan {
    left: Vec<f64>,
    total: f64,
}

#[derive(Debug, Default)]
struct NeumaierSum {
    sum: f64,
    correction: f64,
}

impl NeumaierSum {
    fn add(&mut self, value: f64) {
        let total = self.sum + value;
        if self.sum.abs() >= value.abs() {
            self.correction += (self.sum - total) + value;
        } else {
            self.correction += (value - total) + self.sum;
        }
        self.sum = total;
    }

    fn total(&self) -> f64 {
        self.sum + self.correction
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) enum ProjectedTargetCandidatePolicy {
    Exhaustive,
    /// Quantized analogue of `PairMidpointCandidates`. A projected row is a law
    /// over lattice cells, not a scalar, so there is no `y` to average: pairs
    /// are drawn from the node's candidate break POSITIONS and each midpoint is
    /// snapped back to the nearest legal position, since a cut off the break
    /// set has no exact left mass. That keeps both properties the continuous
    /// generator is defined by -- at most `max_pairs` cuts, and a centre-biased
    /// cut distribution rather than a uniform-in-rank one -- and deviates in
    /// one: sampling is unweighted over positions, so a row with a wider law
    /// contributes more of them, where the continuous path samples rows.
    RandomPairs {
        seed: u64,
        max_pairs: usize,
    },
}

#[derive(Debug, Clone, Copy)]
struct ProjectedTargetCandidate {
    cut: f64,
    w_y_left: f64,
}

fn all_candidate_positions(
    laws: &[ProjectedLaw],
    row_ids: &[u32],
    low: f64,
    high: f64,
) -> Result<Vec<f64>, FitError> {
    let mut positions = Vec::with_capacity(row_ids.len() * 2);
    for &row in row_ids {
        laws[row as usize]
            .for_each_candidate_break(low, high, |position| positions.push(position))
            .map_err(FitError::Numerical)?;
    }
    positions.sort_by(f64::total_cmp);
    positions.dedup_by(|left, right| left.to_bits() == right.to_bits());
    Ok(positions)
}

/// Random-pair midpoints over `positions`, snapped to the nearest legal cut.
///
/// `positions` is sorted ascending and deduplicated by the caller. Returns
/// sorted, deduplicated indices into it; the caller drops the ones whose left
/// mass is degenerate, which is where an empty child would come from.
fn select_paired_positions(
    positions: &[f64],
    seed: u64,
    max_pairs: usize,
    cap: Option<usize>,
) -> Vec<usize> {
    let count = max_pairs
        .min(positions.len() / 2)
        .min(cap.unwrap_or(usize::MAX));
    if count == 0 {
        return Vec::new();
    }
    let mut indices = (0..positions.len()).collect::<Vec<_>>();
    let mut rng = StdRng::seed_from_u64(seed);
    // Pair randomly before taking midpoints. Never order positions to choose
    // the pairs -- they arrive sorted, so pairing adjacent entries would make
    // every midpoint a local one and destroy the centre bias.
    let (chosen, _) = indices.partial_shuffle(&mut rng, 2 * count);
    let mut selected = chosen
        .chunks_exact(2)
        .filter_map(|pair| {
            let midpoint = positions[pair[0]].midpoint(positions[pair[1]]);
            if !midpoint.is_finite() {
                return None;
            }
            let above = positions.partition_point(|&position| position < midpoint);
            Some(match above {
                0 => 0,
                above if above >= positions.len() => positions.len() - 1,
                above if midpoint - positions[above - 1] <= positions[above] - midpoint => {
                    above - 1
                }
                above => above,
            })
        })
        .collect::<Vec<_>>();
    selected.sort_unstable();
    selected.dedup();
    selected
}

fn target_candidates(
    laws: &[ProjectedLaw],
    row_ids_y: &[u32],
    low: f64,
    high: f64,
    node_w_y: f64,
    policy: ProjectedTargetCandidatePolicy,
    cap: Option<usize>,
    #[cfg(feature = "flow-fit-telemetry")] counters: Option<&RoundCounters>,
) -> Result<Vec<ProjectedTargetCandidate>, FitError> {
    let positions = all_candidate_positions(laws, row_ids_y, low, high)?;
    if positions.is_empty() {
        return Ok(Vec::new());
    }
    match policy {
        ProjectedTargetCandidatePolicy::Exhaustive => {
            let indices = (0..positions.len()).collect::<Vec<_>>();
            let selected = clip_candidate_positions(&indices, cap);
            let cuts = selected
                .iter()
                .map(|&index| positions[index])
                .collect::<Vec<_>>();
            let scan = mass_scan_at(
                laws,
                row_ids_y,
                low,
                high,
                &cuts,
                #[cfg(feature = "flow-fit-telemetry")]
                counters,
            )?;
            let fractions = mass_fractions(&scan, node_w_y)?;
            let masses = scale_mass_fractions(&fractions, node_w_y)?;
            Ok(cuts
                .into_iter()
                .zip(masses)
                .map(|(cut, w_y_left)| ProjectedTargetCandidate { cut, w_y_left })
                .collect())
        }
        ProjectedTargetCandidatePolicy::RandomPairs { seed, max_pairs } => {
            let scan = mass_scan_at(
                laws,
                row_ids_y,
                low,
                high,
                &positions,
                #[cfg(feature = "flow-fit-telemetry")]
                counters,
            )?;
            let fractions = mass_fractions(&scan, node_w_y)?;
            let masses = scale_mass_fractions(&fractions, node_w_y)?;
            Ok(select_paired_positions(&positions, seed, max_pairs, cap)
                .into_iter()
                // Drop snapped cuts with an empty child.
                .filter(|&index| masses[index] > 0.0 && masses[index] < node_w_y)
                .map(|index| ProjectedTargetCandidate {
                    cut: positions[index],
                    w_y_left: masses[index],
                })
                .collect())
        }
    }
}

fn mass_scan_at(
    laws: &[ProjectedLaw],
    row_ids: &[u32],
    low: f64,
    high: f64,
    candidates: &[f64],
    #[cfg(feature = "flow-fit-telemetry")] counters: Option<&RoundCounters>,
) -> Result<ProjectedMassScan, FitError> {
    if !low.is_finite() || !high.is_finite() || high < low {
        return Err(FitError::Numerical(
            "projected mass scan requires finite ordered bounds".to_string(),
        ));
    }
    let mut events = Vec::with_capacity(row_ids.len() * 2);
    for &row in row_ids {
        let law = &laws[row as usize];
        law.for_each_clipped_segment(low, high, |left, right, density| {
            events.push(Event {
                position: left,
                slope_delta: density,
                point_mass: 0.0,
            });
            events.push(Event {
                position: right,
                slope_delta: -density,
                point_mass: 0.0,
            });
        })
        .map_err(FitError::Numerical)?;
        if let ProjectedLaw::Atom { at } = law {
            if *at >= low && *at <= high {
                events.push(Event {
                    position: *at,
                    slope_delta: 0.0,
                    point_mass: 1.0,
                });
            }
        }
    }
    events.sort_by(|left, right| left.position.total_cmp(&right.position));
    #[cfg(feature = "flow-fit-telemetry")]
    if let Some(counters) = counters {
        let distinct_event_positions = events
            .iter()
            .enumerate()
            .filter(|(index, event)| {
                *index == 0 || events[*index - 1].position.to_bits() != event.position.to_bits()
            })
            .count();
        counters.record_scan(events.len(), distinct_event_positions);
    }

    let mut left_masses = Vec::with_capacity(candidates.len());
    let mut event_index = 0;
    let mut position = low;
    let mut active_slope = NeumaierSum::default();
    let mut mass = NeumaierSum::default();
    for &cut in candidates {
        if !cut.is_finite() || cut < low || cut > high || cut < position {
            return Err(FitError::Numerical(
                "projected mass scan candidates must be finite, sorted, and within bounds"
                    .to_string(),
            ));
        }
        while event_index < events.len() && events[event_index].position < cut {
            let event_position = events[event_index].position;
            add_projected_mass_increment(
                &mut mass,
                active_slope.total(),
                event_position - position,
            )?;
            position = event_position;
            while event_index < events.len()
                && events[event_index].position.to_bits() == event_position.to_bits()
            {
                active_slope.add(events[event_index].slope_delta);
                mass.add(events[event_index].point_mass);
                if !active_slope.total().is_finite() || !mass.total().is_finite() {
                    return Err(FitError::Numerical(
                        "projected mass scan produced a non-finite slope or mass".to_string(),
                    ));
                }
                event_index += 1;
            }
        }
        add_projected_mass_increment(&mut mass, active_slope.total(), cut - position)?;
        position = cut;
        left_masses.push(mass.total());
        while event_index < events.len() && events[event_index].position.to_bits() == cut.to_bits()
        {
            active_slope.add(events[event_index].slope_delta);
            mass.add(events[event_index].point_mass);
            if !active_slope.total().is_finite() || !mass.total().is_finite() {
                return Err(FitError::Numerical(
                    "projected mass scan produced a non-finite slope or mass".to_string(),
                ));
            }
            event_index += 1;
        }
    }
    while event_index < events.len() && events[event_index].position < high {
        let event_position = events[event_index].position;
        add_projected_mass_increment(&mut mass, active_slope.total(), event_position - position)?;
        position = event_position;
        while event_index < events.len()
            && events[event_index].position.to_bits() == event_position.to_bits()
        {
            active_slope.add(events[event_index].slope_delta);
            mass.add(events[event_index].point_mass);
            if !active_slope.total().is_finite() || !mass.total().is_finite() {
                return Err(FitError::Numerical(
                    "projected mass scan produced a non-finite slope or mass".to_string(),
                ));
            }
            event_index += 1;
        }
    }
    add_projected_mass_increment(&mut mass, active_slope.total(), high - position)?;
    while event_index < events.len() && events[event_index].position.to_bits() == high.to_bits() {
        active_slope.add(events[event_index].slope_delta);
        mass.add(events[event_index].point_mass);
        if !active_slope.total().is_finite() || !mass.total().is_finite() {
            return Err(FitError::Numerical(
                "projected mass scan produced a non-finite slope or mass".to_string(),
            ));
        }
        event_index += 1;
    }
    let total = mass.total();
    if !total.is_finite() {
        return Err(FitError::Numerical(
            "projected mass scan produced a non-finite total".to_string(),
        ));
    }
    Ok(ProjectedMassScan {
        left: left_masses,
        total,
    })
}

fn add_projected_mass_increment(
    mass: &mut NeumaierSum,
    slope: f64,
    step: f64,
) -> Result<(), FitError> {
    if !slope.is_finite() || !step.is_finite() || step < 0.0 {
        return Err(FitError::Numerical(
            "projected mass scan produced a non-finite slope or negative positional step"
                .to_string(),
        ));
    }
    let increment = slope * step;
    if !increment.is_finite() {
        return Err(FitError::Numerical(
            "projected mass scan produced a non-finite increment".to_string(),
        ));
    }
    mass.add(increment);
    if !mass.total().is_finite() {
        return Err(FitError::Numerical(
            "projected mass scan produced a non-finite mass".to_string(),
        ));
    }
    Ok(())
}

fn mass_fractions(scan: &ProjectedMassScan, stored_mass: f64) -> Result<Vec<f64>, FitError> {
    if !stored_mass.is_finite() || stored_mass < 0.0 {
        return Err(FitError::Numerical(
            "projected mass normalization requires finite nonnegative stored mass".to_string(),
        ));
    }
    if !scan.total.is_finite() || scan.total < 0.0 {
        return Err(FitError::Numerical(
            "projected mass scan requires a finite nonnegative total".to_string(),
        ));
    }
    let tolerance = 128.0 * f64::EPSILON * scan.total.abs().max(1.0);
    let mut previous = 0.0;
    let mut normalized_left = Vec::with_capacity(scan.left.len());
    for &mass in &scan.left {
        if !mass.is_finite()
            || mass < -tolerance
            || mass < previous - tolerance
            || mass > scan.total + tolerance
        {
            return Err(FitError::Numerical(
                "projected mass scan contains invalid cumulative mass".to_string(),
            ));
        }
        let normalized = mass.clamp(previous, scan.total);
        normalized_left.push(normalized);
        previous = normalized;
    }
    if stored_mass == 0.0 {
        return Ok(vec![0.0; scan.left.len()]);
    }
    if scan.total <= 0.0 {
        return Err(FitError::Numerical(
            "projected mass normalization requires a positive finite scan total".to_string(),
        ));
    }

    let fraction_tolerance = 128.0 * f64::EPSILON;
    let mut fractions = Vec::with_capacity(normalized_left.len());
    let mut previous_fraction = 0.0;
    for mass in normalized_left {
        let fraction = mass / scan.total;
        if !fraction.is_finite()
            || fraction < -fraction_tolerance
            || fraction < previous_fraction - fraction_tolerance
            || fraction > 1.0 + fraction_tolerance
        {
            return Err(FitError::Numerical(
                "projected mass normalization produced invalid cumulative fractions".to_string(),
            ));
        }
        let normalized = fraction.clamp(previous_fraction, 1.0);
        fractions.push(normalized);
        previous_fraction = normalized;
    }
    Ok(fractions)
}

fn scale_mass_fractions(fractions: &[f64], stored_mass: f64) -> Result<Vec<f64>, FitError> {
    if !stored_mass.is_finite() || stored_mass < 0.0 {
        return Err(FitError::Numerical(
            "projected mass scaling requires finite nonnegative stored mass".to_string(),
        ));
    }
    let fraction_tolerance = 128.0 * f64::EPSILON;
    let mass_tolerance = fraction_tolerance * stored_mass.abs().max(1.0);
    let mut result = Vec::with_capacity(fractions.len());
    let mut previous_fraction = 0.0;
    let mut previous_mass = 0.0;
    for &fraction in fractions {
        if !fraction.is_finite()
            || fraction < -fraction_tolerance
            || fraction < previous_fraction - fraction_tolerance
            || fraction > 1.0 + fraction_tolerance
        {
            return Err(FitError::Numerical(
                "projected mass scaling received invalid cumulative fractions".to_string(),
            ));
        }
        let normalized_fraction = fraction.clamp(previous_fraction, 1.0);
        let mass = normalized_fraction * stored_mass;
        if !mass.is_finite()
            || mass < previous_mass - mass_tolerance
            || mass > stored_mass + mass_tolerance
        {
            return Err(FitError::Numerical(
                "projected mass scaling produced invalid cumulative mass".to_string(),
            ));
        }
        let normalized_mass = mass.clamp(previous_mass, stored_mass);
        result.push(normalized_mass);
        previous_fraction = normalized_fraction;
        previous_mass = normalized_mass;
    }
    Ok(result)
}

pub(super) fn select_projected_y_split(
    selection: crate::selection::SelectionRequest,
    node: &Node,
    dataset: &ProjectedFlowDataset<'_>,
    loss: &dyn LossFunc,
    restrictions: &SplitRestrictions,
    policy: ProjectedTargetCandidatePolicy,
    max_candidate_split_points: Option<usize>,
    context: crate::loss::ScoreContext,
    #[cfg(feature = "flow-fit-telemetry")] counters: Arc<RoundCounters>,
) -> Result<crate::selection::SelectionSummary, FitError> {
    let Some(rule) = node.cell.get_rule(flow_target_name()) else {
        return Ok(Default::default());
    };
    let Some(rule) = rule.as_any().downcast_ref::<ContinuousInterval>() else {
        return Ok(Default::default());
    };
    let Some(row_ids_xy) = node.sorted.sorted_xy.get(flow_target_name()) else {
        return Ok(Default::default());
    };
    let Some(row_ids_y) = node.sorted.sorted_y.get(flow_target_name()) else {
        return Ok(Default::default());
    };
    let laws = dataset.laws();
    let candidates = target_candidates(
        laws,
        row_ids_y,
        rule.low,
        rule.high,
        node.w_y,
        policy,
        max_candidate_split_points,
        #[cfg(feature = "flow-fit-telemetry")]
        Some(counters.as_ref()),
    )?;
    if candidates.is_empty() {
        return Ok(Default::default());
    }
    let cuts = candidates
        .iter()
        .map(|candidate| candidate.cut)
        .collect::<Vec<_>>();
    let joint_scan = mass_scan_at(
        laws,
        row_ids_xy,
        rule.low,
        rule.high,
        &cuts,
        #[cfg(feature = "flow-fit-telemetry")]
        Some(counters.as_ref()),
    )?;
    let joint_fractions = mass_fractions(&joint_scan, node.w_xy)?;
    let left_xy = scale_mass_fractions(&joint_fractions, node.w_xy)?;
    let parent_stats = CellStats::new(node.w_xy, node.w_x, node.w_y, node.cell.target_volume());
    let feasible = candidates.iter().zip(&left_xy).enumerate().filter_map(
        |(candidate_index, (candidate, &w_xy_left))| {
            let cut = candidate.cut;
            let w_y_left = candidate.w_y_left;
            let op = ContinuousSplitOp {
                threshold: cut,
                k_candidate: candidate_index,
                p_xy: 0,
            };
            let (left_volume, right_volume) =
                node.cell
                    .child_target_volumes(flow_target_name(), &op, true);
            let left_stats = CellStats::new(w_xy_left, node.w_x, w_y_left, left_volume);
            let right_stats = CellStats::new(
                node.w_xy - w_xy_left,
                node.w_x,
                node.w_y - w_y_left,
                right_volume,
            );
            if !restrictions.is_valid_children(
                &left_stats,
                &right_stats,
                node.depth,
                node.cell.target_continuous_domain_volume(),
                node.cell
                    .child_target_continuous_volumes(flow_target_name(), &op, true),
            ) {
                return None;
            }
            let gain = loss.gain(&parent_stats, &left_stats, &right_stats, context);
            gain.is_finite()
                .then_some((op, gain, left_stats, right_stats))
        },
    );
    let floor = restrictions.min_gain;
    Ok(match selection.policy {
        crate::selection::SplitSelection::MaxGain => {
            reduce(feasible, crate::selection::max_gain(floor))
        }
        crate::selection::SplitSelection::Uniform => {
            reduce(feasible, crate::selection::uniform(selection, floor))
        }
    })
}

fn reduce(
    candidates: impl Iterator<Item = (ContinuousSplitOp, f64, CellStats, CellStats)>,
    mut reducer: impl crate::selection::Reducer,
) -> crate::selection::SelectionSummary {
    let best = candidates
        .filter(|(_, gain, _, _)| reducer.retain(*gain, false))
        .last();
    crate::selection::SelectionSummary {
        split: best.map(|(op, gain, left_stats, right_stats)| SplitPoint {
            col_name: flow_target_name().to_string(),
            split_kind: SplitKind::YSplit,
            none_to_left: true,
            gain,
            left_stats,
            right_stats,
            op: Box::new(op),
        }),
        count: reducer.count(),
    }
}

#[cfg(test)]
#[path = "test_data/projected_mass_kin8nm.rs"]
mod projected_mass_kin8nm;

#[cfg(test)]
mod tests {
    #[test]
    fn paired_positions_are_snapped_midpoints_not_neighbours() {
        // Geometric spacing: the midpoint of two random entries is nowhere near
        // either of them, so a generator that paired sorted neighbours instead
        // would land on a different index set.
        let positions: Vec<f64> = (0..16).map(|i| 2_f64.powi(i)).collect();
        let selected = select_paired_positions(&positions, 7, usize::MAX, None);

        assert!(!selected.is_empty());
        assert!(
            selected.windows(2).all(|w| w[0] < w[1]),
            "sorted and deduped"
        );
        for &index in &selected {
            // Every kept index is the nearest position to SOME pair midpoint.
            assert!(
                positions
                    .iter()
                    .enumerate()
                    .any(|(a, &va)| positions[a + 1..].iter().any(|&vb| {
                        let mid = va.midpoint(vb);
                        let above = positions.partition_point(|&p| p < mid);
                        let nearest = match above {
                            0 => 0,
                            n if n >= positions.len() => positions.len() - 1,
                            n if mid - positions[n - 1] <= positions[n] - mid => n - 1,
                            n => n,
                        };
                        nearest == index
                    })),
                "index {index} is not the snap target of any pair"
            );
        }

        // The budget caps proposed pairs, and the same seed must reproduce.
        assert!(select_paired_positions(&positions, 7, 3, None).len() <= 3);
        assert_eq!(
            select_paired_positions(&positions, 7, 4, None),
            select_paired_positions(&positions, 7, 4, None)
        );
        assert_ne!(
            select_paired_positions(&positions, 7, 4, None),
            select_paired_positions(&positions, 99, 4, None)
        );
        // Fewer than two positions cannot make a pair.
        assert!(select_paired_positions(&positions[..1], 7, 8, None).is_empty());
    }

    use super::*;
    use crate::flow::interval_state::ProjectedObservation;

    fn projected_law(left: f64, right: f64) -> ProjectedLaw {
        ProjectedLaw::from_observation(ProjectedObservation::new(left, right).unwrap()).unwrap()
    }

    #[cfg(feature = "flow-fit-telemetry")]
    #[test]
    fn scan_counters_group_shared_event_positions_per_call() {
        use crate::flow::telemetry::RoundCounters;

        let laws = vec![
            projected_law(0.2, 0.8),
            projected_law(0.2, 0.8),
            projected_law(0.5, 0.5),
        ];
        let counters = RoundCounters::default();

        mass_scan_at(&laws, &[0, 1, 2], 0.0, 1.0, &[0.4, 0.6], Some(&counters)).unwrap();

        let snapshot = counters.snapshot();
        assert_eq!(snapshot.y_scan_calls, 1);
        assert_eq!(snapshot.emitted_events, 5);
        assert_eq!(snapshot.distinct_event_positions, 3);
    }

    #[test]
    fn kin8nm_scan_and_candidate_masses_use_a_consistent_scale() {
        let (laws, rows, low, high, node_w_y) =
            projected_mass_kin8nm::kin8nm_projected_mass_fixture();
        let cuts = all_candidate_positions(&laws, &rows, low, high).unwrap();
        let scan = mass_scan_at(
            &laws,
            &rows,
            low,
            high,
            &cuts,
            #[cfg(feature = "flow-fit-telemetry")]
            None,
        )
        .unwrap();
        let raw = scan.left;
        let direct = cuts
            .iter()
            .map(|&cut| {
                laws.iter()
                    .map(|law| law.mass_in_bounds(low, cut).unwrap())
                    .sum::<f64>()
            })
            .collect::<Vec<_>>();

        assert_eq!(raw, vec![0.0, 1.0, 1.0, 2.0, 2.0, 3.0]);
        assert_eq!(scan.total, 3.0);
        assert_eq!(raw, direct);
        assert!(raw.windows(2).all(|pair| pair[0] <= pair[1]));

        let candidates = target_candidates(
            &laws,
            &rows,
            low,
            high,
            node_w_y,
            ProjectedTargetCandidatePolicy::RandomPairs {
                seed: 7,
                max_pairs: 32,
            },
            None,
            #[cfg(feature = "flow-fit-telemetry")]
            None,
        )
        .unwrap();

        assert!(!candidates.is_empty());
        assert!(
            candidates
                .windows(2)
                .all(|pair| pair[0].w_y_left <= pair[1].w_y_left)
        );
        assert!(
            candidates
                .iter()
                .all(|candidate| candidate.w_y_left <= node_w_y)
        );
    }

    #[test]
    fn projected_exhaustive_candidates_apply_cap_with_endpoint_oracle() {
        let laws = vec![
            projected_law(0.1, 0.1),
            projected_law(0.3, 0.3),
            projected_law(0.5, 0.5),
            projected_law(0.7, 0.7),
            projected_law(0.9, 0.9),
        ];
        let rows = [0, 1, 2, 3, 4];

        let candidates = target_candidates(
            &laws,
            &rows,
            0.0,
            1.0,
            5.0,
            ProjectedTargetCandidatePolicy::Exhaustive,
            Some(3),
            #[cfg(feature = "flow-fit-telemetry")]
            None,
        )
        .unwrap();

        assert_eq!(
            candidates
                .iter()
                .map(|candidate| candidate.cut)
                .collect::<Vec<_>>(),
            vec![0.1, 0.5, 0.9]
        );
        assert_eq!(
            candidates
                .iter()
                .map(|candidate| candidate.w_y_left)
                .collect::<Vec<_>>(),
            vec![0.0, 2.0, 4.0]
        );
    }

    #[test]
    fn event_scan_matches_direct_overlap_oracle() {
        let laws = vec![
            projected_law(0.1, 0.5),
            projected_law(0.3, 0.7),
            projected_law(0.4, 0.4),
            projected_law(0.9, 0.9),
        ];
        let rows = [0, 1, 2, 3];
        let scan = mass_scan_at(
            &laws,
            &rows,
            0.0,
            1.0,
            &[0.4],
            #[cfg(feature = "flow-fit-telemetry")]
            None,
        )
        .unwrap();
        let actual = scan.left[0];
        let left = ContinuousInterval::new(0.0, 0.4, true, false, Some((0.0, 1.0)), true);
        let expected = laws
            .iter()
            .map(|law| law.mass_in_rule(&left).unwrap())
            .sum::<f64>();
        assert!((actual - expected).abs() < 1e-12, "{actual} != {expected}");
        assert_eq!(scan.total, 4.0);
    }

    #[test]
    fn event_scan_children_are_additive() {
        let laws = vec![
            projected_law(0.1, 0.5),
            projected_law(0.3, 0.7),
            projected_law(0.4, 0.4),
            projected_law(0.9, 0.9),
        ];
        let rows = [0, 1, 2, 3];
        let scan = mass_scan_at(
            &laws,
            &rows,
            0.0,
            1.0,
            &[0.4],
            #[cfg(feature = "flow-fit-telemetry")]
            None,
        )
        .unwrap();
        let left = scan.left[0];
        let total = laws
            .iter()
            .map(|law| law.mass_in_bounds(0.0, 1.0).unwrap())
            .sum::<f64>();
        assert!((left + (total - left) - total).abs() < 1e-12);
        assert_eq!(scan.total, total);
    }

    #[test]
    fn event_scan_stays_bounded_for_nested_mixed_width_intervals() {
        let laws = vec![
            projected_law(0.017515411032127504, 0.019181045247340284),
            projected_law(0.017739033560253525, 0.01773903374093124),
        ];
        let rows = [0, 1];
        let cuts = all_candidate_positions(&laws, &rows, 0.0, 1.0).unwrap();

        let scan = mass_scan_at(
            &laws,
            &rows,
            0.0,
            1.0,
            &cuts,
            #[cfg(feature = "flow-fit-telemetry")]
            None,
        )
        .unwrap();

        assert_eq!(scan.total, 2.0);
        assert_eq!(scan.left.last().copied(), Some(2.0));
        assert!(scan.left.windows(2).all(|pair| pair[0] <= pair[1]));
    }
}
