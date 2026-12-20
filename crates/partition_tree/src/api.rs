use crate::{PTFrame, dataset_view::LogicalDType, frame::FieldSemantics};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutcomeForm {
    Point,
    QuantizedInterval,
    ExplicitInterval,
    ClassSet,
    Distribution,
}

impl std::fmt::Display for OutcomeForm {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Point => "a point",
            Self::QuantizedInterval => "a quantized interval",
            Self::ExplicitInterval => "an explicit interval",
            Self::ClassSet => "a class set",
            Self::Distribution => "a distribution",
        })
    }
}

pub trait EstimatorCapabilities {
    const NAME: &'static str;
    const TARGET_DOMAINS: &'static [LogicalDType] = &[
        LogicalDType::Continuous,
        LogicalDType::Integer,
        LogicalDType::Categorical,
    ];
    const SUPPORTED_OUTCOMES: &'static [OutcomeForm];

    fn supports_target_domain(dtype: LogicalDType) -> bool {
        Self::TARGET_DOMAINS.contains(&dtype.domain())
    }

    fn supports(form: OutcomeForm) -> bool {
        Self::SUPPORTED_OUTCOMES.contains(&form)
    }

    fn validate_outcome(column: &str, form: OutcomeForm) -> Result<(), FitError> {
        Self::validate_outcome_for(column, form, "target")
    }

    fn validate_outcome_for(
        column: &str,
        form: OutcomeForm,
        role: &'static str,
    ) -> Result<(), FitError> {
        let supported = if role == "treatment" {
            &[OutcomeForm::Point, OutcomeForm::QuantizedInterval][..]
        } else {
            Self::SUPPORTED_OUTCOMES
        };
        if supported.contains(&form) {
            return Ok(());
        }
        Err(FitError::UnsupportedOutcome {
            estimator: Self::NAME,
            role,
            column: column.to_owned(),
            received: form,
            supported,
        })
    }

    fn validate_outcomes(frame: &PTFrame) -> Result<(), FitError> {
        Self::validate_outcomes_for(frame, "target")
    }

    fn validate_outcomes_for(frame: &PTFrame, role: &'static str) -> Result<(), FitError> {
        for field in frame.batch().schema().fields() {
            let semantics = FieldSemantics::decode(field).map_err(FitError::InvalidInput)?;
            Self::validate_outcome_for(field.name(), semantics.outcome_form(), role)?;
        }
        Ok(())
    }
}

#[derive(Debug)]
pub enum FitError {
    UnsupportedOutcome {
        estimator: &'static str,
        role: &'static str,
        column: String,
        received: OutcomeForm,
        supported: &'static [OutcomeForm],
    },
    InvalidInput(String),
    Numerical(String),
}

#[derive(Debug)]
pub enum PredictError {
    NotFitted,
    InvalidInput(String),
    Numerical(String),
    Unknown(String),
}

impl PredictError {
    pub fn to_string(&self) -> String {
        match self {
            PredictError::NotFitted => "Model is not fitted".to_string(),
            PredictError::InvalidInput(msg) => format!("Invalid input: {}", msg),
            PredictError::Numerical(msg) => format!("Numerical error: {}", msg),
            PredictError::Unknown(msg) => format!("Unknown error: {}", msg),
        }
    }
}

impl FitError {
    pub fn to_string(&self) -> String {
        match self {
            FitError::UnsupportedOutcome {
                estimator,
                role,
                column,
                received,
                supported,
            } => format!(
                "{estimator} cannot fit {role} '{column}' supplied as {received}. Expected {}.",
                supported
                    .iter()
                    .map(ToString::to_string)
                    .collect::<Vec<_>>()
                    .join(" or ")
            ),
            FitError::InvalidInput(msg) => format!("Invalid input: {}", msg),
            FitError::Numerical(msg) => format!("Numerical error: {}", msg),
        }
    }
}
