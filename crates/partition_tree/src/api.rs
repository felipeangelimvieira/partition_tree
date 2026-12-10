#[derive(Debug)]
pub enum FitError {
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
            FitError::InvalidInput(msg) => format!("Invalid input: {}", msg),
            FitError::Numerical(msg) => format!("Numerical error: {}", msg),
        }
    }
}
