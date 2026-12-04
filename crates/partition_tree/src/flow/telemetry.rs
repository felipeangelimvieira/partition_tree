use serde::Serialize;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Diagnostic measurements for one attempted projected Flow fit round.
#[derive(Debug, Clone, Default, Serialize)]
pub struct FlowRoundTelemetry {
    pub layer_index: usize,
    pub tree_seconds: f64,
    pub map_seconds: f64,
    pub transport_seconds: f64,
    pub validation_seconds: f64,
    pub total_segments: usize,
    pub max_segments_per_row: usize,
    pub y_scan_calls: usize,
    pub emitted_events: usize,
    pub distinct_event_positions: usize,
    pub routed_left_only: usize,
    pub routed_right_only: usize,
    pub routed_crossing: usize,
}

#[derive(Debug, Default)]
pub(super) struct RoundCounters {
    y_scan_calls: AtomicUsize,
    emitted_events: AtomicUsize,
    distinct_event_positions: AtomicUsize,
    routed_left_only: AtomicUsize,
    routed_right_only: AtomicUsize,
    routed_crossing: AtomicUsize,
}

impl RoundCounters {
    pub(super) fn record_scan(&self, emitted_events: usize, distinct_event_positions: usize) {
        self.y_scan_calls.fetch_add(1, Ordering::Relaxed);
        self.emitted_events
            .fetch_add(emitted_events, Ordering::Relaxed);
        self.distinct_event_positions
            .fetch_add(distinct_event_positions, Ordering::Relaxed);
    }

    pub(super) fn record_routing(&self, left: bool, right: bool) {
        let counter = match (left, right) {
            (true, false) => &self.routed_left_only,
            (false, true) => &self.routed_right_only,
            (true, true) => &self.routed_crossing,
            (false, false) => return,
        };
        counter.fetch_add(1, Ordering::Relaxed);
    }

    pub(super) fn snapshot(&self) -> FlowRoundTelemetry {
        FlowRoundTelemetry {
            y_scan_calls: self.y_scan_calls.load(Ordering::Relaxed),
            emitted_events: self.emitted_events.load(Ordering::Relaxed),
            distinct_event_positions: self.distinct_event_positions.load(Ordering::Relaxed),
            routed_left_only: self.routed_left_only.load(Ordering::Relaxed),
            routed_right_only: self.routed_right_only.load(Ordering::Relaxed),
            routed_crossing: self.routed_crossing.load(Ordering::Relaxed),
            ..FlowRoundTelemetry::default()
        }
    }
}
