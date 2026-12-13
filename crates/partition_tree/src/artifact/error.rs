use std::{
    error::Error,
    fmt::{self, Display, Formatter},
    io,
    path::PathBuf,
};

/// A stable identifier for an artifact's persisted model family.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ModelKind {
    PartitionTree,
    PartitionForest,
    BalancingPartitionTree,
    BalancingPartitionForest,
    FlowPartitionTree,
}

impl Display for ModelKind {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        let name = match self {
            Self::PartitionTree => "partition tree",
            Self::PartitionForest => "partition forest",
            Self::BalancingPartitionTree => "balancing partition tree",
            Self::BalancingPartitionForest => "balancing partition forest",
            Self::FlowPartitionTree => "flow partition tree",
        };
        f.write_str(name)
    }
}

#[derive(Debug)]
pub enum SaveError {
    NotRepresentable {
        reason: String,
    },
    Encode,
    Compression,
    Io {
        operation: &'static str,
        path: PathBuf,
        source: io::Error,
    },
}

impl SaveError {
    pub fn not_representable(reason: impl Display) -> Self {
        Self::NotRepresentable {
            reason: reason.to_string(),
        }
    }
}

impl Display for SaveError {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotRepresentable { reason } => {
                write!(f, "model cannot be represented as an artifact: {reason}")
            }
            Self::Encode => f.write_str("failed to encode model artifact"),
            Self::Compression => f.write_str("failed to compress model artifact"),
            Self::Io {
                operation,
                path,
                source,
            } => write!(
                f,
                "failed to {operation} model artifact at {}: {source}",
                path.display()
            ),
        }
    }
}

impl Error for SaveError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Io { source, .. } => Some(source),
            _ => None,
        }
    }
}

#[derive(Debug)]
pub enum LoadError {
    InvalidMagic,
    InvalidHeader {
        reason: String,
    },
    UnsupportedContainerVersion {
        version: u16,
    },
    UnsupportedModelVersion {
        kind: ModelKind,
        version: u32,
    },
    WrongModelKind {
        expected: ModelKind,
        actual: ModelKind,
    },
    SizeLimitExceeded {
        limit: u64,
        actual: u64,
    },
    ChecksumMismatch,
    Decompression,
    Decode,
    InvalidArtifact {
        path: String,
        reason: String,
    },
    Io {
        operation: &'static str,
        path: PathBuf,
        source: io::Error,
    },
}

impl Display for LoadError {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidMagic => f.write_str("invalid model artifact magic"),
            Self::InvalidHeader { reason } => write!(f, "invalid model artifact header: {reason}"),
            Self::UnsupportedContainerVersion { version } => {
                write!(f, "unsupported model artifact container version {version}")
            }
            Self::UnsupportedModelVersion { kind, version } => {
                write!(f, "unsupported model artifact version {version} for {kind}")
            }
            Self::WrongModelKind { expected, actual } => {
                write!(
                    f,
                    "wrong model artifact kind: expected {expected}, found {actual}"
                )
            }
            Self::SizeLimitExceeded { limit, actual } => {
                write!(f, "model artifact size {actual} exceeds limit {limit}")
            }
            Self::ChecksumMismatch => f.write_str("model artifact checksum mismatch"),
            Self::Decompression => f.write_str("failed to decompress model artifact"),
            Self::Decode => f.write_str("failed to decode model artifact"),
            Self::InvalidArtifact { path, reason } => {
                write!(f, "invalid model artifact at {path}: {reason}")
            }
            Self::Io {
                operation,
                path,
                source,
            } => write!(
                f,
                "failed to {operation} model artifact at {}: {source}",
                path.display()
            ),
        }
    }
}

impl Error for LoadError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Io { source, .. } => Some(source),
            _ => None,
        }
    }
}
