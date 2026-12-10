//! Local split selection and count-weighted merging of independent column samples.
use crate::loss::CellStats;
use crate::split_result::{SplitOp, SplitPoint};
use rand::{Rng, SeedableRng, rngs::StdRng};

/// Policy for reducing the admitted split candidates at one leaf.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
pub enum SplitSelection {
    #[default]
    MaxGain,
    Uniform,
}

impl SplitSelection {
    pub(crate) fn for_tree(self, rng: &StdRng) -> SelectionRequest {
        let seed = match self {
            Self::MaxGain => 0,
            Self::Uniform => rng.clone().random(),
        };
        SelectionRequest { policy: self, seed }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct SelectionRequest {
    pub policy: SplitSelection,
    pub seed: u64,
}

// SplitMix64 finalizer separates reproducible streams for columns and ordered merges.
fn mix(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}

impl SelectionRequest {
    pub(crate) fn for_index(self, index: u64) -> Self {
        Self {
            seed: mix(self.seed ^ mix(index.wrapping_add(1))),
            ..self
        }
    }
    pub fn merge(self, summaries: impl IntoIterator<Item = SelectionSummary>) -> SelectionSummary {
        let summaries = summaries.into_iter().filter(|s| s.split.is_some());
        match self.policy {
            SplitSelection::MaxGain => summaries
                .max_by(|a, b| {
                    a.split
                        .as_ref()
                        .unwrap()
                        .gain
                        .partial_cmp(&b.split.as_ref().unwrap().gain)
                        .unwrap()
                })
                .unwrap_or_default(),
            SplitSelection::Uniform => {
                let mut rng = StdRng::seed_from_u64(self.for_index(u64::MAX).seed);
                let mut result = SelectionSummary::default();
                for summary in summaries {
                    if merge_sample_count(&mut result.count, summary.count, &mut rng) {
                        result.split = summary.split;
                    }
                }
                result
            }
        }
    }
}

pub(crate) fn merge_sample_count(count: &mut u64, incoming: u64, rng: &mut StdRng) -> bool {
    *count += incoming;
    incoming > 0 && (*count == incoming || rng.random_range(0..*count) < incoming)
}

/// A finite-scored partition borrowed for the duration of one visit.
#[derive(Clone, Copy)]
pub struct CandidateView<'a> {
    pub op: &'a dyn SplitOp,
    pub none_to_left: bool,
    pub left_stats: CellStats,
    pub right_stats: CellStats,
    pub gain: f64,
}

/// Maximum or uniform sample over a coordinate or a group of coordinates.
/// For uniform selection, count is the size of the admitted population.
#[derive(Default)]
pub struct SelectionSummary {
    pub split: Option<SplitPoint>,
    pub count: u64,
}

pub(crate) trait Reducer {
    const BOTH_ROUTES: bool;
    fn retain(&mut self, gain: f64, prefer_tie: bool) -> bool;
    fn count(&self) -> u64;
}

pub(crate) struct MaxGain {
    pub gain: f64,
    pub floor: f64,
}
impl Reducer for MaxGain {
    const BOTH_ROUTES: bool = true;
    fn retain(&mut self, gain: f64, prefer_tie: bool) -> bool {
        if gain >= self.floor
            && (gain > self.gain || (prefer_tie && (gain - self.gain).abs() < f64::EPSILON))
        {
            self.gain = gain;
            true
        } else {
            false
        }
    }
    fn count(&self) -> u64 {
        u64::from(self.gain.is_finite())
    }
}

pub(crate) struct Uniform {
    count: u64,
    rng: StdRng,
    floor: f64,
}
impl Reducer for Uniform {
    const BOTH_ROUTES: bool = false;
    fn retain(&mut self, gain: f64, _: bool) -> bool {
        if gain < self.floor {
            return false;
        }
        self.count += 1;
        self.count == 1 || self.rng.random_range(0..self.count) == 0
    }
    fn count(&self) -> u64 {
        self.count
    }
}

pub(crate) fn max_gain(floor: f64) -> MaxGain {
    MaxGain {
        gain: f64::NEG_INFINITY,
        floor,
    }
}
pub(crate) fn uniform(request: SelectionRequest, floor: f64) -> Uniform {
    Uniform {
        count: 0,
        rng: StdRng::seed_from_u64(request.seed),
        floor,
    }
}
