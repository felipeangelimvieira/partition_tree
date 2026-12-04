use super::{ArtifactProfile, LoadError, ModelKind};

/// The bytes that identify a Partition Tree model artifact.
pub const MAGIC: [u8; 8] = *b"PTMODEL\0";

/// The only container version supported by this release.
pub const CONTAINER_VERSION: u16 = 0;

/// The fixed length, in bytes, of a V0 artifact header.
pub const HEADER_LEN: usize = 40;

/// The serialization used for an artifact payload.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Encoding {
    /// Bincode 1 with fixed-width, little-endian integers.
    Bincode1FixintLittleEndian,
}

impl Encoding {
    /// Returns this encoding's stable on-disk identifier.
    pub const fn to_id(self) -> u8 {
        match self {
            Self::Bincode1FixintLittleEndian => 0,
        }
    }

    /// Converts a stable on-disk identifier into an encoding.
    pub fn try_from_id(id: u8) -> Result<Self, LoadError> {
        match id {
            0 => Ok(Self::Bincode1FixintLittleEndian),
            _ => Err(invalid_header(format!("unknown encoding id {id}"))),
        }
    }
}

/// The compression applied to an encoded artifact payload.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Compression {
    /// The payload is uncompressed.
    None,
    /// The payload is compressed with Zstandard level 3.
    Zstd3,
}

impl Compression {
    /// Returns this compression mode's stable on-disk identifier.
    pub const fn to_id(self) -> u8 {
        match self {
            Self::None => 0,
            Self::Zstd3 => 1,
        }
    }

    /// Converts a stable on-disk identifier into a compression mode.
    pub fn try_from_id(id: u8) -> Result<Self, LoadError> {
        match id {
            0 => Ok(Self::None),
            1 => Ok(Self::Zstd3),
            _ => Err(invalid_header(format!("unknown compression id {id}"))),
        }
    }
}

impl ModelKind {
    /// Returns this model family's stable on-disk identifier.
    pub const fn to_id(self) -> u16 {
        match self {
            Self::PartitionTree => 0,
            Self::PartitionForest => 1,
            Self::BalancingPartitionTree => 2,
            Self::BalancingPartitionForest => 3,
            Self::FlowPartitionTree => 5,
        }
    }

    /// Converts a stable on-disk identifier into a model family.
    pub fn try_from_id(id: u16) -> Result<Self, LoadError> {
        match id {
            0 => Ok(Self::PartitionTree),
            1 => Ok(Self::PartitionForest),
            2 => Ok(Self::BalancingPartitionTree),
            3 => Ok(Self::BalancingPartitionForest),
            5 => Ok(Self::FlowPartitionTree),
            _ => Err(invalid_header(format!("unknown model kind id {id}"))),
        }
    }
}

impl ArtifactProfile {
    /// Returns this profile's stable on-disk identifier.
    pub const fn to_id(self) -> u8 {
        match self {
            Self::Production => 0,
            Self::Research => 1,
        }
    }

    /// Converts a stable on-disk identifier into an artifact profile.
    pub fn try_from_id(id: u8) -> Result<Self, LoadError> {
        match id {
            0 => Ok(Self::Production),
            1 => Ok(Self::Research),
            _ => Err(invalid_header(format!("unknown artifact profile id {id}"))),
        }
    }
}

/// The manually encoded V0 artifact header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EnvelopeHeader {
    /// The persisted model family.
    pub model_kind: ModelKind,
    /// The schema version for `model_kind`.
    pub model_schema_version: u32,
    /// The payload serialization.
    pub encoding: Encoding,
    /// The payload compression mode.
    pub compression: Compression,
    /// The artifact's intended use profile.
    pub profile: ArtifactProfile,
    /// The encoded payload length in bytes.
    pub encoded_len: u64,
    /// The decoded payload length in bytes.
    pub decoded_len: u64,
    /// The CRC32C checksum of the stored payload bytes.
    pub checksum: u32,
}

impl EnvelopeHeader {
    /// Encodes this header using the fixed V0 byte layout.
    pub fn encode(&self) -> [u8; HEADER_LEN] {
        let mut bytes = [0_u8; HEADER_LEN];
        bytes[0..8].copy_from_slice(&MAGIC);
        bytes[8..10].copy_from_slice(&CONTAINER_VERSION.to_le_bytes());
        bytes[10..12].copy_from_slice(&self.model_kind.to_id().to_le_bytes());
        bytes[12..16].copy_from_slice(&self.model_schema_version.to_le_bytes());
        bytes[16] = self.encoding.to_id();
        bytes[17] = self.compression.to_id();
        bytes[18] = self.profile.to_id();
        bytes[20..28].copy_from_slice(&self.encoded_len.to_le_bytes());
        bytes[28..36].copy_from_slice(&self.decoded_len.to_le_bytes());
        bytes[36..40].copy_from_slice(&self.checksum.to_le_bytes());
        bytes
    }

    /// Parses the V0 header at the start of an artifact byte stream.
    pub fn parse(bytes: &[u8]) -> Result<Self, LoadError> {
        let bytes = bytes
            .get(..HEADER_LEN)
            .ok_or_else(|| invalid_header("header is truncated"))?;

        if bytes[0..8] != MAGIC {
            return Err(LoadError::InvalidMagic);
        }

        let container_version = u16::from_le_bytes(bytes[8..10].try_into().unwrap());
        if container_version != CONTAINER_VERSION {
            return Err(LoadError::UnsupportedContainerVersion {
                version: container_version,
            });
        }

        let model_kind =
            ModelKind::try_from_id(u16::from_le_bytes(bytes[10..12].try_into().unwrap()))?;
        let model_schema_version = u32::from_le_bytes(bytes[12..16].try_into().unwrap());
        let encoding = Encoding::try_from_id(bytes[16])?;
        let compression = Compression::try_from_id(bytes[17])?;
        let profile = ArtifactProfile::try_from_id(bytes[18])?;
        if bytes[19] != 0 {
            return Err(invalid_header("reserved byte is nonzero"));
        }

        Ok(Self {
            model_kind,
            model_schema_version,
            encoding,
            compression,
            profile,
            encoded_len: u64::from_le_bytes(bytes[20..28].try_into().unwrap()),
            decoded_len: u64::from_le_bytes(bytes[28..36].try_into().unwrap()),
            checksum: u32::from_le_bytes(bytes[36..40].try_into().unwrap()),
        })
    }
}

/// Header metadata available without reading or decoding an artifact payload.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ArtifactMetadata {
    /// The artifact container format version.
    pub container_version: u16,
    /// The persisted model family.
    pub model_kind: ModelKind,
    /// The schema version for `model_kind`.
    pub model_schema_version: u32,
    /// The payload serialization.
    pub encoding: Encoding,
    /// The payload compression mode.
    pub compression: Compression,
    /// The artifact's intended use profile.
    pub profile: ArtifactProfile,
    /// The encoded payload length in bytes.
    pub encoded_len: u64,
    /// The decoded payload length in bytes.
    pub decoded_len: u64,
    /// The CRC32C checksum of the stored payload bytes.
    pub checksum: u32,
}

impl ArtifactMetadata {
    /// Inspects only an artifact's fixed header; payload bytes are not required
    /// and are not validated.
    pub fn inspect(bytes: &[u8]) -> Result<Self, LoadError> {
        let header = EnvelopeHeader::parse(bytes)?;
        Ok(Self {
            container_version: CONTAINER_VERSION,
            model_kind: header.model_kind,
            model_schema_version: header.model_schema_version,
            encoding: header.encoding,
            compression: header.compression,
            profile: header.profile,
            encoded_len: header.encoded_len,
            decoded_len: header.decoded_len,
            checksum: header.checksum,
        })
    }
}

fn invalid_header(reason: impl Into<String>) -> LoadError {
    LoadError::InvalidHeader {
        reason: reason.into(),
    }
}
