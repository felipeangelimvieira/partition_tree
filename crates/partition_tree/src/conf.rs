pub const TARGET_PREFIX: &str = "__partition_tree_target__";

/// Internal name for a target column, including the complete reserved prefix.
pub fn target_name(name: &str) -> String {
    if name.starts_with(TARGET_PREFIX) {
        name.to_owned()
    } else {
        format!("{TARGET_PREFIX}{name}")
    }
}

/// Caller name for a target axis.
pub fn original_target_name(name: &str) -> &str {
    name.strip_prefix(TARGET_PREFIX).unwrap_or(name)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn target_names_preserve_caller_labels() {
        for name in ["target", "target_score", "y", "_y"] {
            let internal = target_name(name);
            assert_eq!(original_target_name(&internal), name);
            assert_eq!(target_name(&internal), internal);
        }
    }
}
