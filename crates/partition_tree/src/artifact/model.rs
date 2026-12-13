use std::{
    fs::{self, File, OpenOptions},
    io::{Read, Write},
    path::Path,
};

use serde::{Deserialize, Serialize};

use super::{
    ArtifactOptions, ArtifactProfile, HEADER_LEN, LoadError, LoadOptions, ModelKind, SaveError,
    wire::WireString,
};

use crate::learning_rate::LearningRateSchedule;

#[derive(Serialize, Deserialize)]
pub(crate) enum ScheduleV0 {
    Fixed(f64),
    Cosine { initial: f64, final_rate: f64 },
    Exponential { initial: f64, decay: f64 },
}
impl From<&LearningRateSchedule> for ScheduleV0 {
    fn from(value: &LearningRateSchedule) -> Self {
        match *value {
            LearningRateSchedule::Fixed { rate } => Self::Fixed(rate),
            LearningRateSchedule::Cosine {
                initial,
                final_rate,
            } => Self::Cosine {
                initial,
                final_rate,
            },
            LearningRateSchedule::Exponential { initial, decay } => {
                Self::Exponential { initial, decay }
            }
        }
    }
}
impl From<ScheduleV0> for LearningRateSchedule {
    fn from(value: ScheduleV0) -> Self {
        match value {
            ScheduleV0::Fixed(rate) => Self::Fixed { rate },
            ScheduleV0::Cosine {
                initial,
                final_rate,
            } => Self::Cosine {
                initial,
                final_rate,
            },
            ScheduleV0::Exponential { initial, decay } => Self::Exponential { initial, decay },
        }
    }
}

/// Canonical persistence boundary implemented independently by each estimator.
pub trait ModelPersistence: Sized {
    const MODEL_KIND: ModelKind;

    fn to_bytes(&self, options: ArtifactOptions) -> Result<Vec<u8>, SaveError>;

    fn from_bytes(bytes: &[u8], options: LoadOptions) -> Result<Self, LoadError>;
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct ProvenanceV0 {
    crate_version: WireString,
    algorithm_revision: WireString,
}

impl ProvenanceV0 {
    pub(crate) fn current() -> Self {
        Self {
            crate_version: WireString::from(env!("CARGO_PKG_VERSION")),
            algorithm_revision: WireString::from("partition-tree-compact-v0"),
        }
    }

    pub(crate) fn validate(self) -> Result<(), LoadError> {
        if self.crate_version.is_empty() {
            return Err(invalid_artifact(
                "provenance.crate_version",
                "crate version must not be empty",
            ));
        }
        if self.algorithm_revision.is_empty() {
            return Err(invalid_artifact(
                "provenance.algorithm_revision",
                "algorithm revision must not be empty",
            ));
        }
        Ok(())
    }
}

pub(crate) const fn profile_id(profile: ArtifactProfile) -> u8 {
    match profile {
        ArtifactProfile::Production => 0,
        ArtifactProfile::Research => 1,
    }
}

pub(crate) fn validate_payload_profile(
    payload_profile: u8,
    envelope_profile: ArtifactProfile,
) -> Result<(), LoadError> {
    let expected = profile_id(envelope_profile);
    if payload_profile != expected {
        return Err(invalid_artifact(
            "profile",
            format!(
                "payload profile ID {payload_profile} does not match envelope profile ID {expected}"
            ),
        ));
    }
    Ok(())
}

pub(crate) fn write_artifact_file(path: &Path, bytes: &[u8]) -> Result<(), SaveError> {
    let io_error = |source| SaveError::Io {
        operation: "write",
        path: path.to_path_buf(),
        source,
    };
    let permissions = match fs::metadata(path) {
        Ok(metadata) => Some(metadata.permissions()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => None,
        Err(error) => return Err(io_error(error)),
    };
    let temporary = path.parent().unwrap_or(Path::new(".")).join(format!(
        ".partition-tree-{}-{:016x}.tmp",
        std::process::id(),
        rand::random::<u64>()
    ));
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&temporary)
        .map_err(io_error)?;
    let result = (|| {
        if let Some(permissions) = permissions {
            file.set_permissions(permissions)?;
        }
        file.write_all(bytes)?;
        file.sync_all()
    })();
    drop(file);
    let result = result.and_then(|_| fs::rename(&temporary, path));
    if result.is_err() {
        let _ = fs::remove_file(&temporary);
    }
    result.map_err(io_error)
}

pub(crate) fn read_artifact_file(path: &Path, options: &LoadOptions) -> Result<Vec<u8>, LoadError> {
    let path_buf = path.to_path_buf();
    let mut file = File::open(path).map_err(|source| LoadError::Io {
        operation: "open",
        path: path_buf.clone(),
        source,
    })?;
    let max_total = u64::try_from(HEADER_LEN)
        .unwrap_or(u64::MAX)
        .checked_add(options.max_encoded_bytes)
        .ok_or_else(|| LoadError::SizeLimitExceeded {
            limit: options.max_encoded_bytes,
            actual: u64::MAX,
        })?;
    let declared = file
        .metadata()
        .map_err(|source| LoadError::Io {
            operation: "inspect",
            path: path_buf.clone(),
            source,
        })?
        .len();
    if declared > max_total {
        return Err(LoadError::SizeLimitExceeded {
            limit: max_total,
            actual: declared,
        });
    }
    read_capped_artifact(&mut file, declared, max_total, &path_buf)
}

fn read_capped_artifact(
    reader: &mut impl Read,
    declared: u64,
    max_total: u64,
    path: &Path,
) -> Result<Vec<u8>, LoadError> {
    if declared > max_total {
        return Err(LoadError::SizeLimitExceeded {
            limit: max_total,
            actual: declared,
        });
    }
    let capacity = usize::try_from(declared).map_err(|_| LoadError::SizeLimitExceeded {
        limit: max_total,
        actual: declared,
    })?;
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(capacity)
        .map_err(|_| LoadError::SizeLimitExceeded {
            limit: max_total,
            actual: declared,
        })?;

    let mut chunk = [0_u8; 64 * 1024];
    loop {
        let read = reader.read(&mut chunk).map_err(|source| LoadError::Io {
            operation: "read",
            path: path.to_path_buf(),
            source,
        })?;
        if read == 0 {
            return Ok(bytes);
        }
        let new_len = bytes
            .len()
            .checked_add(read)
            .ok_or(LoadError::SizeLimitExceeded {
                limit: max_total,
                actual: u64::MAX,
            })?;
        let actual = u64::try_from(new_len).unwrap_or(u64::MAX);
        if actual > max_total {
            return Err(LoadError::SizeLimitExceeded {
                limit: max_total,
                actual,
            });
        }
        if bytes.capacity() < new_len {
            bytes
                .try_reserve_exact(new_len - bytes.len())
                .map_err(|_| LoadError::SizeLimitExceeded {
                    limit: max_total,
                    actual,
                })?;
        }
        bytes.extend_from_slice(&chunk[..read]);
    }
}

pub(crate) fn invalid_artifact(path: impl Into<String>, reason: impl Into<String>) -> LoadError {
    LoadError::InvalidArtifact {
        path: path.into(),
        reason: reason.into(),
    }
}

#[cfg(test)]
mod tests {
    use std::{
        io::{self, Cursor, Read},
        panic::{AssertUnwindSafe, catch_unwind},
        path::PathBuf,
    };

    use super::*;

    struct ErrorAfterOneByte(bool);

    impl Read for ErrorAfterOneByte {
        fn read(&mut self, output: &mut [u8]) -> io::Result<usize> {
            if self.0 {
                return Err(io::Error::other("injected read failure"));
            }
            self.0 = true;
            output[0] = 9;
            Ok(1)
        }
    }

    #[test]
    fn capped_reader_handles_growth_and_exact_limit_without_hidden_growth() {
        let path = PathBuf::from("simulated-artifact.bin");
        let exact = catch_unwind(AssertUnwindSafe(|| {
            read_capped_artifact(&mut Cursor::new(vec![1_u8, 2, 3, 4]), 2, 4, &path)
        }));
        assert!(matches!(exact, Ok(Ok(bytes)) if bytes == vec![1, 2, 3, 4]));

        let grown = catch_unwind(AssertUnwindSafe(|| {
            read_capped_artifact(&mut Cursor::new(vec![1_u8, 2, 3, 4, 5]), 2, 4, &path)
        }));
        assert!(matches!(
            grown,
            Ok(Err(LoadError::SizeLimitExceeded {
                limit: 4,
                actual: 5,
            }))
        ));

        let impossible_hint = catch_unwind(AssertUnwindSafe(|| {
            read_capped_artifact(&mut Cursor::new(Vec::<u8>::new()), u64::MAX, 4, &path)
        }));
        assert!(matches!(
            impossible_hint,
            Ok(Err(LoadError::SizeLimitExceeded {
                limit: 4,
                actual: u64::MAX,
            }))
        ));

        let impossible_capacity = u64::try_from(usize::MAX).unwrap_or(u64::MAX);
        let impossible_reservation = catch_unwind(AssertUnwindSafe(|| {
            read_capped_artifact(
                &mut Cursor::new(Vec::<u8>::new()),
                impossible_capacity,
                impossible_capacity,
                &path,
            )
        }));
        assert!(matches!(
            impossible_reservation,
            Ok(Err(LoadError::SizeLimitExceeded { limit, actual }))
                if limit == impossible_capacity && actual == impossible_capacity
        ));
    }

    #[test]
    fn capped_reader_preserves_read_operation_and_path() {
        let path = PathBuf::from("injected-read-error.bin");
        let error = read_capped_artifact(&mut ErrorAfterOneByte(false), 1, 8, &path)
            .expect_err("injected reader must fail");
        assert!(matches!(
            error,
            LoadError::Io {
                operation: "read",
                path: actual_path,
                ..
            } if actual_path == path
        ));
    }
}
