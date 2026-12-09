use crate::PTFrame;

#[derive(Debug)]
pub enum FitError {
    InvalidInput(String),
    Numerical(String),
    // add more as needed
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
            FitError::InvalidInput(msg) => format!("Invalid input: {}", msg),
            FitError::Numerical(msg) => format!("Numerical error: {}", msg),
        }
    }
}

pub trait Estimator: Sized {
    fn fit(
        &mut self,
        x: &PTFrame,
        y: &PTFrame,
        sample_weights: Option<&[f64]>,
    ) -> Result<Self, FitError>;

    fn predict(&self, x: &PTFrame) -> Result<PTFrame, PredictError>;
}
