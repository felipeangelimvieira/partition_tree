pub(crate) mod histogram;

use crate::binning::default_max_bins;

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
            max_bins: default_max_bins(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn histogram_and_256_are_the_common_defaults() {
        assert_eq!(XSplitBackend::default(), XSplitBackend::Histogram);
        assert_eq!(XHistogramConfig::default().max_bins, 256);
    }

    #[test]
    fn backend_and_config_roundtrip_through_json() {
        let value = XHistogramConfig { max_bins: 17 };
        let json = serde_json::to_string(&(XSplitBackend::Histogram, value)).unwrap();
        let decoded: (XSplitBackend, XHistogramConfig) = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded, (XSplitBackend::Histogram, value));
    }
}
