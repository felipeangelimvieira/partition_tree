//! # Versioned model artifacts
//!
//! The common envelope records a container version and the estimator's model
//! kind and schema version. The container version identifies the header
//! layout. The schema version identifies how the payload is encoded for
//! that estimator. Each typed loader accepts its current schema.
//!
//! ## Save profiles
//!
//! [`ArtifactOptions::production`] selects the compact serving artifact: model
//! parameters, prediction state, provenance, and essential diagnostics.
//! [`ArtifactOptions::research`] may additionally retain detailed research
//! diagnostics such as split histories. This difference affects introspection,
//! never prediction semantics. Individual estimator schemas decide which
//! diagnostics belong to each profile.
//!
//! ## Canonical compression implementation
//!
//! V0 compressed bytes are produced by an exactly pinned `zstd`/`zstd-safe`/
//! `zstd-sys` stack and the upstream C sources bundled by that `zstd-sys`
//! release. The low-level crates are intentional direct dependencies because
//! pinning only the high-level API does not freeze canonical output bytes.
//! Supported package builds reject the `ZSTD_SYS_USE_PKG_CONFIG` override and
//! do not enable zstd's `pkg-config` feature, so a system library cannot be
//! substituted silently.
//!
//! ## Inspection and bounded loading
//!
//! [`ArtifactMetadata::inspect`] parses only the fixed [`HEADER_LEN`]-byte
//! header. It intentionally accepts header-only input, so it neither requires
//! nor validates payload bytes, declared lengths, checksums, or model payloads.
//! The checksum is CRC32C over the stored payload bytes (compressed bytes when
//! compression is used), rather than over the decoded payload.
//!
//! [`LoadOptions`] bounds encoded input, decoded output, wire allocations,
//! collection items, nodes, and ensemble members before a typed loader accepts
//! an artifact. Its defaults are conservative service limits; callers loading a
//! known, trusted large model may raise them deliberately.
//!
//! ## Supported decode entry points
//!
//! Typed estimator loaders are the supported public decoding entry points. They
//! select the model kind and schema, decode its immutable DTO, validate it, and
//! only then construct the runtime estimator. Generic payload codecs, wire DTO
//! helpers, and V0 extension records remain crate-private so callers cannot
//! bypass that validation.
//!
//! ```compile_fail
//! use partition_tree::artifact::{
//!     codec::{decode_value_v0, encode_value_v0},
//!     wire::{WireBytes, WireString, WireVec},
//! };
//! ```
//!
//! ```compile_fail
//! use partition_tree::artifact::ExtensionComponentV0;
//! ```

mod balancing;
pub(crate) mod codec;
mod envelope;
mod error;
pub(crate) mod extension;
pub(crate) mod model;
mod options;
pub(crate) mod partition_forest;
mod partition_options;
pub(crate) mod partition_tree;
pub(crate) mod tree;
pub(crate) mod wire;

pub use envelope::{
    ArtifactMetadata, CONTAINER_VERSION, Compression, Encoding, EnvelopeHeader, HEADER_LEN, MAGIC,
};
pub use error::{ExtensionKind, LoadError, ModelKind, SaveError};
pub use extension::{ExtensionDecoder, ExtensionKey, ExtensionRegistry};
pub use model::ModelPersistence;
pub use options::{ArtifactOptions, ArtifactProfile, LoadOptions};
