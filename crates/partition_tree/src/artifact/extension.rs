use std::{collections::BTreeMap, sync::Arc};

use serde::{Deserialize, Serialize};

use super::{
    ExtensionKind, LoadError,
    wire::{WireBytes, WireString},
};

/// An immutable V0 wire record for one model extension component.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct ExtensionComponentV0 {
    namespace: WireString,
    kind: ExtensionKind,
    component_version: u32,
    payload: WireBytes,
}

impl ExtensionComponentV0 {
    /// Builds an immutable wire component from a validated extension key.
    pub(crate) fn from_key_and_payload(key: ExtensionKey, payload: Vec<u8>) -> Self {
        Self {
            namespace: WireString::from(key.namespace),
            kind: key.kind,
            component_version: key.version,
            payload: WireBytes::from(payload),
        }
    }

    /// Validates and returns this component's extension key.
    pub(crate) fn key(&self) -> Result<ExtensionKey, String> {
        ExtensionKey::new(self.namespace.as_str(), self.kind, self.component_version)
    }

    /// Returns this component's opaque payload without exposing its wire type.
    pub(crate) fn payload(&self) -> &[u8] {
        self.payload.as_slice()
    }

    /// Consumes this component and returns its validated key and opaque payload.
    pub(crate) fn into_key_and_payload(self) -> Result<(ExtensionKey, Vec<u8>), String> {
        let key = ExtensionKey::new(
            self.namespace.into_inner(),
            self.kind,
            self.component_version,
        )?;
        Ok((key, self.payload.into_inner()))
    }
}

/// The exact identity of a versioned artifact extension.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ExtensionKey {
    namespace: String,
    kind: ExtensionKind,
    version: u32,
}

impl ExtensionKey {
    /// Builds an extension identity after validating its namespace.
    pub fn new(
        namespace: impl Into<String>,
        kind: ExtensionKind,
        version: u32,
    ) -> Result<Self, String> {
        let namespace = namespace.into();
        if !is_valid_namespace(&namespace) {
            return Err(format!("invalid extension namespace {namespace:?}"));
        }

        Ok(Self {
            namespace,
            kind,
            version,
        })
    }

    /// Returns the registered extension namespace.
    pub fn namespace(&self) -> &str {
        &self.namespace
    }

    /// Returns the registered extension kind.
    pub const fn kind(&self) -> ExtensionKind {
        self.kind
    }

    /// Returns the exact registered extension version.
    pub const fn version(&self) -> u32 {
        self.version
    }

    fn missing_error(&self) -> LoadError {
        LoadError::MissingExtension {
            namespace: self.namespace.clone(),
            kind: self.kind,
            version: self.version,
        }
    }
}

fn is_valid_namespace(namespace: &str) -> bool {
    !namespace.is_empty()
        && namespace.len() <= 255
        && namespace
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'_' | b'-'))
}

/// Decodes the opaque payload of one registered artifact extension.
pub trait ExtensionDecoder: Send + Sync {
    /// Returns the transport-decoded bytes for the extension payload.
    fn decode(&self, payload: &[u8]) -> Result<Vec<u8>, String>;
}

/// A deterministic registry of exact-version artifact extension decoders.
#[derive(Default)]
pub struct ExtensionRegistry {
    decoders: BTreeMap<ExtensionKey, Arc<dyn ExtensionDecoder>>,
}

impl ExtensionRegistry {
    /// Creates an empty extension registry.
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers a decoder for one exact extension key.
    pub fn register(
        &mut self,
        key: ExtensionKey,
        decoder: Arc<dyn ExtensionDecoder>,
    ) -> Result<(), String> {
        if self.decoders.contains_key(&key) {
            return Err(format!(
                "extension is already registered: {} ({}, version {})",
                key.namespace, key.kind, key.version
            ));
        }
        self.decoders.insert(key, decoder);
        Ok(())
    }

    /// Resolves and decodes exactly the requested extension version.
    pub fn decode(&self, key: &ExtensionKey, payload: &[u8]) -> Result<Vec<u8>, LoadError> {
        let decoder = self.decoders.get(key).ok_or_else(|| key.missing_error())?;
        decoder
            .decode(payload)
            .map_err(|reason| LoadError::InvalidArtifact {
                path: format!(
                    "extension {} ({}, version {})",
                    key.namespace, key.kind, key.version
                ),
                reason,
            })
    }
}
