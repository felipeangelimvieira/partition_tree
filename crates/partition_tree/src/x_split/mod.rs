pub(crate) mod binning;
pub(crate) mod histogram;

pub const DEFAULT_X_HISTOGRAM_MAX_BINS: usize = 256;

pub const fn default_x_max_bins() -> usize {
    DEFAULT_X_HISTOGRAM_MAX_BINS
}

pub(crate) const fn default_optional_max_bins() -> Option<usize> {
    Some(DEFAULT_X_HISTOGRAM_MAX_BINS)
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum XSplitBackend {
    Exact,
    #[default]
    Histogram,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct XHistogramConfig {
    pub max_bins: usize,
}

impl Default for XHistogramConfig {
    fn default() -> Self {
        Self {
            max_bins: default_x_max_bins(),
        }
    }
}

pub fn validate_x_max_bins(max_bins: usize) -> Result<(), String> {
    if !(2..=u16::MAX as usize).contains(&max_bins) {
        return Err(format!(
            "x_max_bins must be in [2, {}], got {max_bins}",
            u16::MAX
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn histogram_and_256_are_the_common_defaults() {
        assert_eq!(XSplitBackend::default(), XSplitBackend::Histogram);
        assert_eq!(XHistogramConfig::default().max_bins, 256);
        assert_eq!(default_x_max_bins(), 256);
    }

    #[test]
    fn max_bins_validation_has_closed_storage_bounds() {
        assert!(validate_x_max_bins(2).is_ok());
        assert!(validate_x_max_bins(u16::MAX as usize).is_ok());
        assert!(validate_x_max_bins(1).unwrap_err().contains("[2"));
        assert!(validate_x_max_bins(u16::MAX as usize + 1).is_err());
    }

    #[test]
    fn backend_and_config_roundtrip_through_json() {
        let value = XHistogramConfig { max_bins: 17 };
        let json = serde_json::to_string(&(XSplitBackend::Histogram, value)).unwrap();
        let decoded: (XSplitBackend, XHistogramConfig) = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded, (XSplitBackend::Histogram, value));
    }
}
