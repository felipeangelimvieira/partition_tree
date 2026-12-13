use bincode::Options as _;
use serde::{Serialize, de::DeserializeOwned};
use std::borrow::Cow;

use super::{
    ArtifactOptions, Compression, Encoding, EnvelopeHeader, HEADER_LEN, LoadError, LoadOptions,
    ModelKind, SaveError,
    wire::{DecodeBudgetScope, LimitViolation, LoadBudget},
};

fn bincode_v0(limit: u64) -> impl bincode::Options {
    bincode::DefaultOptions::new()
        .with_fixint_encoding()
        .with_little_endian()
        .with_limit(limit)
        .reject_trailing_bytes()
}

fn unlimited_bincode_v0() -> impl bincode::Options {
    bincode::DefaultOptions::new()
        .with_fixint_encoding()
        .with_little_endian()
        .reject_trailing_bytes()
}

/// Encodes one immutable V0 payload value with the pinned canonical format.
pub(crate) fn encode_value_v0<T>(value: &T) -> Result<Vec<u8>, SaveError>
where
    T: Serialize + ?Sized,
{
    unlimited_bincode_v0()
        .serialize(value)
        .map_err(|_| SaveError::Encode)
}

/// Decodes one immutable V0 payload value under the caller's wire limits.
#[allow(dead_code)]
pub(crate) fn decode_value_v0<T>(bytes: &[u8], options: &LoadOptions) -> Result<T, LoadError>
where
    T: DeserializeOwned,
{
    decode_value_v0_with_budget(bytes, options, LoadBudget::new(options)).map(|(value, _)| value)
}

pub(crate) fn decode_value_v0_with_budget<T>(
    bytes: &[u8],
    options: &LoadOptions,
    initial_budget: LoadBudget,
) -> Result<(T, LoadBudget), LoadError>
where
    T: DeserializeOwned,
{
    let budget = DecodeBudgetScope::install(options, initial_budget.used());
    let result = bincode_v0(options.max_decoded_bytes).deserialize(bytes);
    let violation = budget.take_violation();
    let allocated_bytes = budget.allocated_bytes();

    match violation {
        Some(LimitViolation { limit, actual }) => {
            Err(LoadError::SizeLimitExceeded { limit, actual })
        }
        None => result
            .map_err(|_| LoadError::Decode)
            .and_then(|value| Ok((value, LoadBudget::with_used(options, allocated_bytes)?))),
    }
}

/// Encodes a canonical V0 value inside the stable artifact envelope.
pub(crate) fn encode_enveloped<T>(
    model_kind: ModelKind,
    model_schema_version: u32,
    value: &T,
    options: ArtifactOptions,
) -> Result<Vec<u8>, SaveError>
where
    T: Serialize + ?Sized,
{
    let raw = encode_value_v0(value)?;
    let decoded_len = u64::try_from(raw.len()).map_err(|_| SaveError::Encode)?;
    let (compression, stored_payload) = if options.compress {
        let compressed = zstd::bulk::compress(&raw, 3).map_err(|_| SaveError::Compression)?;
        if compressed.len() < raw.len() {
            (Compression::Zstd3, compressed)
        } else {
            (Compression::None, raw)
        }
    } else {
        (Compression::None, raw)
    };
    let encoded_len = u64::try_from(stored_payload.len()).map_err(|_| SaveError::Encode)?;
    let checksum = crc32c::crc32c(&stored_payload);
    let header = EnvelopeHeader {
        model_kind,
        model_schema_version,
        encoding: Encoding::Bincode1FixintLittleEndian,
        compression,
        profile: options.profile,
        encoded_len,
        decoded_len,
        checksum,
    };

    let capacity = HEADER_LEN
        .checked_add(stored_payload.len())
        .ok_or(SaveError::Encode)?;
    let mut bytes = Vec::with_capacity(capacity);
    bytes.extend_from_slice(&header.encode());
    bytes.extend_from_slice(&stored_payload);
    Ok(bytes)
}

/// Parses and decodes the payload bytes from a stable artifact envelope.
#[cfg(test)]
pub(crate) fn decode_envelope<'a>(
    bytes: &'a [u8],
    options: &LoadOptions,
) -> Result<(EnvelopeHeader, Cow<'a, [u8]>), LoadError> {
    let header = EnvelopeHeader::parse(bytes)?;
    let payload = decode_payload(bytes, &header, options)?;
    Ok((header, payload))
}

fn decode_payload<'a>(
    bytes: &'a [u8],
    header: &EnvelopeHeader,
    options: &LoadOptions,
) -> Result<Cow<'a, [u8]>, LoadError> {
    if header.encoded_len > options.max_encoded_bytes {
        return Err(LoadError::SizeLimitExceeded {
            limit: options.max_encoded_bytes,
            actual: header.encoded_len,
        });
    }
    if header.decoded_len > options.max_decoded_bytes {
        return Err(LoadError::SizeLimitExceeded {
            limit: options.max_decoded_bytes,
            actual: header.decoded_len,
        });
    }
    let header_len = u64::try_from(HEADER_LEN).map_err(|_| LoadError::InvalidHeader {
        reason: "header length is not representable".into(),
    })?;
    let expected_total =
        header_len
            .checked_add(header.encoded_len)
            .ok_or_else(|| LoadError::InvalidHeader {
                reason: "declared artifact length overflows".into(),
            })?;
    let actual_total = u64::try_from(bytes.len()).map_err(|_| LoadError::InvalidHeader {
        reason: "artifact length is not representable".into(),
    })?;
    if actual_total != expected_total {
        return Err(LoadError::InvalidHeader {
            reason: format!(
                "declared artifact length is {expected_total} bytes but found {actual_total}"
            ),
        });
    }
    let stored_payload = bytes
        .get(HEADER_LEN..)
        .ok_or_else(|| LoadError::InvalidHeader {
            reason: "payload is truncated".into(),
        })?;
    if crc32c::crc32c(stored_payload) != header.checksum {
        return Err(LoadError::ChecksumMismatch);
    }
    let allocation_limit = options.max_decoded_bytes.min(isize::MAX as u64);
    if header.decoded_len > allocation_limit {
        return Err(LoadError::SizeLimitExceeded {
            limit: allocation_limit,
            actual: header.decoded_len,
        });
    }
    let decoded_len =
        usize::try_from(header.decoded_len).map_err(|_| LoadError::SizeLimitExceeded {
            limit: allocation_limit,
            actual: header.decoded_len,
        })?;
    let payload = match header.compression {
        Compression::None => {
            if stored_payload.len() != decoded_len {
                return Err(LoadError::Decompression);
            }
            Cow::Borrowed(stored_payload)
        }
        Compression::Zstd3 => {
            if header.decoded_len > options.max_allocated_bytes {
                return Err(LoadError::SizeLimitExceeded {
                    limit: options.max_allocated_bytes,
                    actual: header.decoded_len,
                });
            }
            let mut payload = Vec::new();
            payload
                .try_reserve_exact(decoded_len)
                .map_err(|_| LoadError::SizeLimitExceeded {
                    limit: allocation_limit,
                    actual: header.decoded_len,
                })?;
            let written = zstd::bulk::Decompressor::new()
                .map_err(|_| LoadError::Decompression)?
                .decompress_to_buffer(stored_payload, &mut payload)
                .map_err(|_| LoadError::Decompression)?;
            if written != decoded_len || payload.len() != decoded_len {
                return Err(LoadError::Decompression);
            }
            Cow::Owned(payload)
        }
    };

    Ok(payload)
}

/// Decodes a typed canonical V0 value from a stable artifact envelope.
#[allow(dead_code)]
pub(crate) fn decode_enveloped<T>(
    bytes: &[u8],
    expected_kind: ModelKind,
    expected_schema_version: u32,
    options: &LoadOptions,
) -> Result<T, LoadError>
where
    T: DeserializeOwned,
{
    decode_enveloped_with_budget(bytes, expected_kind, expected_schema_version, options)
        .map(|(value, _)| value)
}

pub(crate) fn decode_enveloped_with_budget<T>(
    bytes: &[u8],
    expected_kind: ModelKind,
    expected_schema_version: u32,
    options: &LoadOptions,
) -> Result<(T, LoadBudget), LoadError>
where
    T: DeserializeOwned,
{
    decode_model(bytes, expected_kind, expected_schema_version, options)
        .map(|(value, _, budget)| (value, budget))
}

pub(crate) fn decode_model<T: DeserializeOwned>(
    bytes: &[u8],
    expected_kind: ModelKind,
    expected_schema_version: u32,
    options: &LoadOptions,
) -> Result<(T, EnvelopeHeader, LoadBudget), LoadError> {
    let header = EnvelopeHeader::parse(bytes)?;
    if header.model_kind != expected_kind {
        return Err(LoadError::WrongModelKind {
            expected: expected_kind,
            actual: header.model_kind,
        });
    }
    if header.model_schema_version != expected_schema_version {
        return Err(LoadError::UnsupportedModelVersion {
            kind: header.model_kind,
            version: header.model_schema_version,
        });
    }
    let payload = decode_payload(bytes, &header, options)?;
    let decompression_bytes = match &payload {
        Cow::Borrowed(_) => 0,
        Cow::Owned(bytes) => u64::try_from(bytes.len()).unwrap_or(u64::MAX),
    };
    let budget = LoadBudget::with_used(options, decompression_bytes)?;
    let (value, budget) = decode_value_v0_with_budget(payload.as_ref(), options, budget)?;
    Ok((value, header, budget))
}

#[cfg(test)]
mod tests;
