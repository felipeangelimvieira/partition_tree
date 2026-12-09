use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub enum OutcomeBaseKind {
    #[default]
    Uniform,
    UniformTruncated {
        lo: f64,
        hi: f64,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum OutcomeBase {
    UniformTruncated { lo: f64, hi: f64 },
}

impl OutcomeBaseKind {
    pub fn fit(self, y: &[f64]) -> Result<OutcomeBase, String> {
        self.fit_with_domain(y, None)
    }

    pub fn fit_with_domain(
        self,
        _y: &[f64],
        domain: Option<(f64, f64)>,
    ) -> Result<OutcomeBase, String> {
        let (lo, hi) = match self {
            Self::Uniform => domain.ok_or_else(|| {
                "uniform outcome base requires a fitted continuous domain".to_string()
            })?,
            Self::UniformTruncated { lo, hi } => (lo, hi),
        };
        if !lo.is_finite() || !hi.is_finite() || hi <= lo {
            return Err(format!(
                "uniform base requires finite lo < hi; got ({lo}, {hi})"
            ));
        }
        Ok(OutcomeBase::UniformTruncated { lo, hi })
    }
}

impl OutcomeBase {
    pub fn forward(&self, y: f64) -> f64 {
        let Self::UniformTruncated { lo, hi } = *self;
        if y <= lo {
            0.0
        } else if y >= hi {
            1.0
        } else {
            ((y - lo) / (hi - lo)).clamp(0.0, 1.0)
        }
    }

    pub fn inverse(&self, u: f64) -> f64 {
        let Self::UniformTruncated { lo, hi } = *self;
        lo + u.clamp(0.0, 1.0) * (hi - lo)
    }

    pub fn density(&self, y: f64) -> f64 {
        let Self::UniformTruncated { lo, hi } = *self;
        if y >= lo && y <= hi {
            1.0 / (hi - lo)
        } else {
            0.0
        }
    }

    pub fn log_density(&self, y: f64) -> f64 {
        let Self::UniformTruncated { lo, hi } = *self;
        if y >= lo && y <= hi {
            -(hi - lo).ln()
        } else {
            f64::NEG_INFINITY
        }
    }
}
