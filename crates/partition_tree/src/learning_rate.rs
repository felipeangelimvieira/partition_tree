//! Learning-rate schedules and scalar helpers for Flow layers.

use serde::{Deserialize, Deserializer, Serialize, Serializer};

/// A learning-rate schedule evaluated once per Flow layer.
#[derive(Debug, Clone, PartialEq)]
pub enum LearningRateSchedule {
    Fixed { rate: f64 },
    Cosine { initial: f64, final_rate: f64 },
    Exponential { initial: f64, decay: f64 },
}

#[derive(Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "lowercase")]
enum TaggedLearningRateSchedule {
    Cosine {
        initial: f64,
        #[serde(rename = "final")]
        final_rate: f64,
    },
    Exponential {
        initial: f64,
        decay: f64,
    },
}

#[derive(Deserialize)]
#[serde(untagged)]
enum HumanReadableLearningRateSchedule {
    Fixed(f64),
    Tagged(TaggedLearningRateSchedule),
}

#[derive(Serialize, Deserialize)]
enum BinaryLearningRateSchedule {
    Fixed { rate: f64 },
    Cosine { initial: f64, final_rate: f64 },
    Exponential { initial: f64, decay: f64 },
}

impl Serialize for LearningRateSchedule {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        if serializer.is_human_readable() {
            return match self {
                Self::Fixed { rate } => serializer.serialize_f64(*rate),
                Self::Cosine {
                    initial,
                    final_rate,
                } => TaggedLearningRateSchedule::Cosine {
                    initial: *initial,
                    final_rate: *final_rate,
                }
                .serialize(serializer),
                Self::Exponential { initial, decay } => TaggedLearningRateSchedule::Exponential {
                    initial: *initial,
                    decay: *decay,
                }
                .serialize(serializer),
            };
        }

        let binary = match self {
            Self::Fixed { rate } => BinaryLearningRateSchedule::Fixed { rate: *rate },
            Self::Cosine {
                initial,
                final_rate,
            } => BinaryLearningRateSchedule::Cosine {
                initial: *initial,
                final_rate: *final_rate,
            },
            Self::Exponential { initial, decay } => BinaryLearningRateSchedule::Exponential {
                initial: *initial,
                decay: *decay,
            },
        };
        binary.serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for LearningRateSchedule {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        if deserializer.is_human_readable() {
            return Ok(
                match HumanReadableLearningRateSchedule::deserialize(deserializer)? {
                    HumanReadableLearningRateSchedule::Fixed(rate) => Self::Fixed { rate },
                    HumanReadableLearningRateSchedule::Tagged(
                        TaggedLearningRateSchedule::Cosine {
                            initial,
                            final_rate,
                        },
                    ) => Self::Cosine {
                        initial,
                        final_rate,
                    },
                    HumanReadableLearningRateSchedule::Tagged(
                        TaggedLearningRateSchedule::Exponential { initial, decay },
                    ) => Self::Exponential { initial, decay },
                },
            );
        }

        Ok(
            match BinaryLearningRateSchedule::deserialize(deserializer)? {
                BinaryLearningRateSchedule::Fixed { rate } => Self::Fixed { rate },
                BinaryLearningRateSchedule::Cosine {
                    initial,
                    final_rate,
                } => Self::Cosine {
                    initial,
                    final_rate,
                },
                BinaryLearningRateSchedule::Exponential { initial, decay } => {
                    Self::Exponential { initial, decay }
                }
            },
        )
    }
}

impl Default for LearningRateSchedule {
    fn default() -> Self {
        Self::Fixed {
            rate: default_learning_rate(),
        }
    }
}

impl From<f64> for LearningRateSchedule {
    fn from(rate: f64) -> Self {
        Self::Fixed { rate }
    }
}

impl LearningRateSchedule {
    /// Validate the parameters of this schedule.
    pub fn validate(&self) -> Result<(), String> {
        match self {
            Self::Fixed { rate } => validate_learning_rate(*rate),
            Self::Cosine {
                initial,
                final_rate,
            } => {
                if !initial.is_finite() || *initial <= 0.0 {
                    return Err(format!(
                        "learning_rate cosine initial must be positive finite; got {initial}"
                    ));
                }
                if !final_rate.is_finite() || *final_rate <= 0.0 {
                    return Err(format!(
                        "learning_rate cosine final must be positive finite; got {final_rate}"
                    ));
                }
                if final_rate > initial {
                    return Err(format!(
                        "learning_rate cosine final must not exceed initial; got final={final_rate}, initial={initial}"
                    ));
                }
                Ok(())
            }
            Self::Exponential { initial, decay } => {
                if !initial.is_finite() || *initial <= 0.0 {
                    return Err(format!(
                        "learning_rate exponential initial must be positive finite; got {initial}"
                    ));
                }
                if !decay.is_finite() || *decay <= 0.0 || *decay > 1.0 {
                    return Err(format!(
                        "learning_rate exponential decay must be positive finite and at most 1; got {decay}"
                    ));
                }
                Ok(())
            }
        }
    }

    /// Validate this schedule for flow estimators.
    pub fn validate_for_flow(
        &self,
        leaf_smoothing_lambda: f64,
        leaf_density_floor: f64,
        min_samples_xy: f64,
    ) -> Result<(), String> {
        self.validate()?;
        if !leaf_smoothing_lambda.is_finite() || leaf_smoothing_lambda < 0.0 {
            return Err(format!(
                "leaf_smoothing_lambda must be nonnegative finite; got {leaf_smoothing_lambda}"
            ));
        }
        if !leaf_density_floor.is_finite() || leaf_density_floor < 0.0 {
            return Err(format!(
                "leaf_density_floor must be nonnegative finite; got {leaf_density_floor}"
            ));
        }

        let maximum_rate = self.maximum_rate();
        if maximum_rate > 1.0 {
            return Err(format!(
                "learning_rate must be at most 1 for flow estimators; got {maximum_rate}"
            ));
        }
        if maximum_rate == 1.0
            && leaf_smoothing_lambda == 0.0
            && leaf_density_floor == 0.0
            && min_samples_xy < 1.0
        {
            return Err(
                "learning_rate equal to 1 requires positive leaf_smoothing_lambda, positive leaf_density_floor, or min_samples_xy >= 1 for flow estimators"
                    .to_string(),
            );
        }
        Ok(())
    }

    fn maximum_rate(&self) -> f64 {
        match self {
            Self::Fixed { rate } => *rate,
            Self::Cosine { initial, .. } | Self::Exponential { initial, .. } => *initial,
        }
    }

    /// Return the rate for `round` out of `n_rounds` total rounds.
    ///
    /// # Panics
    ///
    /// Panics unless `n_rounds > 0` and `round < n_rounds`. Exponential
    /// schedules additionally require `round` to fit in an [`i32`].
    pub fn rate_at(&self, round: usize, n_rounds: usize) -> f64 {
        assert!(n_rounds > 0, "n_rounds must be positive");
        assert!(round < n_rounds, "round must be less than n_rounds");

        match self {
            Self::Fixed { rate } => *rate,
            Self::Cosine {
                initial,
                final_rate,
            } => {
                if n_rounds == 1 || round == 0 {
                    *initial
                } else if round == n_rounds - 1 {
                    *final_rate
                } else {
                    let progress = round as f64 / (n_rounds - 1) as f64;
                    final_rate
                        + 0.5
                            * (initial - final_rate)
                            * (1.0 + (std::f64::consts::PI * progress).cos())
                }
            }
            Self::Exponential { initial, decay } => {
                let exponent = i32::try_from(round)
                    .expect("exponential learning-rate schedule round must fit in i32");
                let rate = *initial * decay.powi(exponent);
                if rate != 0.0 {
                    return rate;
                }

                let recovered = (initial.ln() + f64::from(exponent) * decay.ln()).exp();
                recovered.max(f64::from_bits(1))
            }
        }
    }
}

pub fn default_learning_rate() -> f64 {
    1.0
}

pub fn validate_learning_rate(value: f64) -> Result<(), String> {
    if !value.is_finite() || value <= 0.0 {
        return Err(format!(
            "learning_rate must be positive finite; got {value}"
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_learning_rate_is_one() {
        assert_eq!(default_learning_rate(), 1.0);
    }

    #[test]
    fn validates_positive_finite_learning_rate() {
        assert!(validate_learning_rate(1.0).is_ok());
        assert!(validate_learning_rate(0.5).is_ok());
        assert!(validate_learning_rate(0.0).is_err());
        assert!(validate_learning_rate(f64::NAN).is_err());
        assert!(validate_learning_rate(f64::INFINITY).is_err());
    }

    #[test]
    fn cosine_hits_endpoints_and_uses_initial_for_one_round() {
        let schedule = LearningRateSchedule::Cosine {
            initial: 0.4,
            final_rate: 0.1,
        };
        assert_eq!(schedule.rate_at(0, 5), 0.4);
        assert!((schedule.rate_at(2, 5) - 0.25).abs() < 1e-15);
        assert!((schedule.rate_at(4, 5) - 0.1).abs() < 1e-15);
        assert_eq!(schedule.rate_at(0, 1), 0.4);
    }

    #[test]
    fn exponential_multiplies_by_decay_each_round() {
        let schedule = LearningRateSchedule::Exponential {
            initial: 0.8,
            decay: 0.5,
        };
        assert_eq!(schedule.rate_at(0, 4), 0.8);
        assert!((schedule.rate_at(1, 4) - 0.4).abs() < 1e-15);
        assert!((schedule.rate_at(3, 4) - 0.1).abs() < 1e-15);
    }

    #[test]
    fn exponential_underflow_floors_to_the_smallest_subnormal() {
        let schedule = LearningRateSchedule::Exponential {
            initial: 1.0,
            decay: f64::MIN_POSITIVE,
        };
        let rate = schedule.rate_at(2, 3);
        assert_eq!(rate, f64::from_bits(1));
        assert!(rate.is_finite() && rate > 0.0);
    }

    #[test]
    fn exponential_subnormal_rates_stay_positive_and_non_increasing() {
        let schedule = LearningRateSchedule::Exponential {
            initial: f64::from_bits(1),
            decay: 0.5,
        };

        let first = schedule.rate_at(0, 3);
        let second = schedule.rate_at(1, 3);
        let third = schedule.rate_at(2, 3);

        assert_eq!(first, f64::from_bits(1));
        assert_eq!(second, f64::from_bits(1));
        assert_eq!(third, f64::from_bits(1));
        assert!(first >= second && second >= third);
        assert!(third > 0.0);
    }

    #[test]
    fn exponential_recovers_when_power_underflows_before_product() {
        let schedule = LearningRateSchedule::Exponential {
            initial: f64::MAX,
            decay: 0.5,
        };

        let rate = schedule.rate_at(1075, 1076);
        let expected = 2.0_f64.powi(-51);

        assert!(rate.is_finite() && rate > 0.0);
        assert!((rate - expected).abs() / expected < 1e-12);
    }

    #[test]
    fn representative_exponential_schedules_are_positive_finite_and_non_increasing() {
        let schedules = [
            LearningRateSchedule::Exponential {
                initial: 0.8,
                decay: 0.95,
            },
            LearningRateSchedule::Exponential {
                initial: f64::MAX,
                decay: 0.5,
            },
            LearningRateSchedule::Exponential {
                initial: f64::from_bits(1),
                decay: 0.5,
            },
        ];

        for schedule in schedules {
            let mut previous = schedule.rate_at(0, 1200);
            for round in 1..1200 {
                let rate = schedule.rate_at(round, 1200);
                assert!(rate.is_finite() && rate > 0.0);
                assert!(rate <= previous, "rate increased at round {round}");
                previous = rate;
            }
        }
    }

    #[test]
    #[should_panic(expected = "exponential learning-rate schedule round must fit in i32")]
    fn exponential_rejects_rounds_above_i32_range() {
        let schedule = LearningRateSchedule::Exponential {
            initial: 0.8,
            decay: 0.5,
        };
        let round = i32::MAX as usize + 1;
        schedule.rate_at(round, round + 1);
    }

    #[test]
    fn rejects_invalid_schedule_parameters() {
        assert!(
            LearningRateSchedule::Fixed { rate: 0.0 }
                .validate()
                .is_err()
        );
        assert!(
            LearningRateSchedule::Cosine {
                initial: 0.1,
                final_rate: 0.2
            }
            .validate()
            .is_err()
        );
        assert!(
            LearningRateSchedule::Exponential {
                initial: 0.2,
                decay: 0.0
            }
            .validate()
            .is_err()
        );
        assert!(
            LearningRateSchedule::Exponential {
                initial: 0.2,
                decay: 1.1
            }
            .validate()
            .is_err()
        );
    }

    #[test]
    fn flow_validation_enforces_rate_bound_and_eta_one_positivity() {
        assert!(
            LearningRateSchedule::from(1.1)
                .validate_for_flow(1.0, 0.0, 0.0)
                .is_err()
        );
        let one: LearningRateSchedule = 1.0.into();
        assert!(one.validate_for_flow(0.1, 0.0, 0.0).is_ok());
        assert!(one.validate_for_flow(0.0, 0.1, 0.0).is_ok());
        assert!(one.validate_for_flow(0.0, 0.0, 1.0).is_ok());
        assert!(one.validate_for_flow(0.0, 0.0, 1.5).is_ok());
        assert!(one.validate_for_flow(0.0, 0.0, 0.999).is_err());
        assert!(
            LearningRateSchedule::Cosine {
                initial: 0.8,
                final_rate: 0.1
            }
            .validate_for_flow(0.0, 0.0, 0.0)
            .is_ok()
        );
    }

    #[test]
    fn flow_validation_rejects_invalid_density_controls() {
        let schedule: LearningRateSchedule = 0.5.into();
        assert!(schedule.validate_for_flow(-0.1, 0.0, 1.0).is_err());
        assert!(schedule.validate_for_flow(f64::INFINITY, 0.0, 1.0).is_err());
        assert!(schedule.validate_for_flow(0.0, -0.1, 1.0).is_err());
        assert!(schedule.validate_for_flow(0.0, f64::NAN, 1.0).is_err());
    }

    #[test]
    fn human_readable_serde_uses_fixed_numbers_and_tagged_schedules() {
        let fixed: LearningRateSchedule = serde_json::from_str("0.3").unwrap();
        assert_eq!(fixed, LearningRateSchedule::from(0.3));
        assert_eq!(serde_json::to_string(&fixed).unwrap(), "0.3");

        let cosine = LearningRateSchedule::Cosine {
            initial: 0.4,
            final_rate: 0.1,
        };
        let json = serde_json::to_value(&cosine).unwrap();
        assert_eq!(json["kind"], "cosine");
        assert_eq!(json["initial"], 0.4);
        assert_eq!(json["final"], 0.1);
        assert_eq!(
            serde_json::from_value::<LearningRateSchedule>(json).unwrap(),
            cosine
        );
    }

    #[test]
    fn binary_serde_round_trips_every_schedule_variant() {
        let schedules = [
            LearningRateSchedule::Fixed { rate: 0.3 },
            LearningRateSchedule::Cosine {
                initial: 0.4,
                final_rate: 0.1,
            },
            LearningRateSchedule::Exponential {
                initial: 0.8,
                decay: 0.5,
            },
        ];

        for schedule in schedules {
            let bytes = bincode::serialize(&schedule).unwrap();
            let restored: LearningRateSchedule = bincode::deserialize(&bytes).unwrap();
            assert_eq!(restored, schedule);
        }
    }
}
