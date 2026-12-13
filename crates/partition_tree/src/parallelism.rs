//! Per-estimator configuration for parallel fitting and prediction.
use std::sync::{Arc, OnceLock};

use rayon::{ThreadPool, ThreadPoolBuilder};
use serde::{Deserialize, Serialize};

/// `None` uses the caller's Rayon pool, `-1` uses the available CPUs,
/// and a positive value requests a local pool of that size.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(try_from = "Option<i64>", into = "Option<i64>")]
pub struct WorkerBudget {
    requested: Option<i64>,
    pool: Arc<OnceLock<Result<ThreadPool, String>>>,
}

impl WorkerBudget {
    pub fn new(requested: Option<i64>) -> Result<Self, String> {
        if let Some(value) = requested {
            if value != -1 && !(1..=rayon::max_num_threads() as i64).contains(&value) {
                return Err(format!(
                    "n_jobs must be None, -1 or a positive Rayon worker count, got {value}"
                ));
            }
        }
        Ok(Self {
            requested,
            ..Self::default()
        })
    }

    pub fn requested(&self) -> Option<i64> {
        self.requested
    }

    pub(crate) fn install<T: Send, E: Send>(
        &self,
        error: fn(String) -> E,
        work: impl FnOnce() -> Result<T, E> + Send,
    ) -> Result<T, E> {
        let Some(requested) = self.requested else {
            return work();
        };
        let pool = self
            .pool
            .get_or_init(|| {
                let count = if requested == -1 {
                    std::thread::available_parallelism()
                        .map_err(|e| e.to_string())?
                        .get()
                } else {
                    requested as usize
                };
                ThreadPoolBuilder::new()
                    .num_threads(count)
                    .build()
                    .map_err(|e| e.to_string())
            })
            .as_ref()
            .map_err(|message| error(message.clone()))?;
        if pool.current_thread_index().is_some() {
            work()
        } else {
            pool.install(work)
        }
    }
}

impl TryFrom<Option<i64>> for WorkerBudget {
    type Error = String;

    fn try_from(requested: Option<i64>) -> Result<Self, Self::Error> {
        Self::new(requested)
    }
}

impl From<WorkerBudget> for Option<i64> {
    fn from(budget: WorkerBudget) -> Self {
        budget.requested
    }
}

impl PartialEq for WorkerBudget {
    fn eq(&self, other: &Self) -> bool {
        self.requested == other.requested
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn concurrent_budgets_bound_nested_work_and_reuse_the_pool() {
        let run = |count| {
            let budget = WorkerBudget::new(Some(count)).unwrap();
            for _ in 0..2 {
                budget
                    .install(
                        |message| message,
                        || {
                            let observed = budget
                                .install(|message| message, || Ok(rayon::current_num_threads()))?;
                            assert_eq!(observed, count as usize);
                            Ok(())
                        },
                    )
                    .unwrap();
            }
        };
        std::thread::scope(|scope| {
            scope.spawn(|| run(1));
            scope.spawn(|| run(2));
        });
    }
}
