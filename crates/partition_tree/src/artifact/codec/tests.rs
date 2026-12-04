use super::super::extension::ExtensionComponentV0;
use crate::artifact::{
    ArtifactMetadata, ArtifactOptions, Compression, EnvelopeHeader, ExtensionKey, ExtensionKind,
    HEADER_LEN, LoadError, LoadOptions, ModelKind,
    codec::{
        decode_envelope, decode_enveloped, decode_value_v0, encode_enveloped, encode_value_v0,
    },
    wire::{WireBytes, WireString, WireVec},
};
use bincode::Options as _;
use serde::{Deserialize, Deserializer, Serialize, de::Error as _};
use std::{
    borrow::Cow,
    mem::size_of,
    panic::{AssertUnwindSafe, catch_unwind},
    sync::{Barrier, OnceLock},
};

#[derive(Debug, PartialEq, Serialize, Deserialize)]
struct Fixture {
    count: u32,
    score: f64,
    labels: WireVec<String>,
}

#[test]
fn sibling_artifact_module_round_trips_and_converts_extension_components() {
    let key = ExtensionKey::new("org.example.loss", ExtensionKind::Loss, 7).unwrap();
    let component = ExtensionComponentV0::from_key_and_payload(key.clone(), vec![1, 2, 3]);
    assert_eq!(component.key().unwrap(), key);
    assert_eq!(component.payload(), [1, 2, 3]);

    let encoded = encode_value_v0(&component).unwrap();
    let decoded =
        decode_value_v0::<ExtensionComponentV0>(&encoded, &LoadOptions::default()).unwrap();
    let (decoded_key, payload) = decoded.into_key_and_payload().unwrap();

    assert_eq!(decoded_key, key);
    assert_eq!(payload, vec![1, 2, 3]);
}

#[test]
fn v0_compressed_envelope_matches_literal_golden_bytes_and_round_trips() {
    let value = WireVec::from(vec![42_u64; 10_000]);

    let bytes = encode_enveloped(
        ModelKind::PartitionTree,
        0,
        &value,
        ArtifactOptions::production(),
    )
    .unwrap();
    assert_eq!(
        bytes,
        [
            80, 84, 77, 79, 68, 69, 76, 0, // magic
            0, 0, // container version
            0, 0, // model kind
            0, 0, 0, 0, // model schema version
            0, // encoding
            1, // zstd level-3 compression
            0, // production profile
            0, // reserved
            29, 0, 0, 0, 0, 0, 0, 0, // encoded length
            136, 56, 1, 0, 0, 0, 0, 0, // decoded length
            26, 7, 80, 255, // stored-payload CRC32C
            40, 181, 47, 253, 160, 136, 56, 1, 0, 141, 0, 0, 40, 16, 39, 0, 42, 0, 3, 0, 117, 56,
            43, 25, 0, 196, 45, 24, 2, // compressed payload
        ]
    );
    let metadata = ArtifactMetadata::inspect(&bytes).unwrap();

    assert_eq!(metadata.compression, Compression::Zstd3);
    assert!(metadata.encoded_len < metadata.decoded_len);
    let restored = decode_enveloped::<WireVec<u64>>(
        &bytes,
        ModelKind::PartitionTree,
        0,
        &LoadOptions::default(),
    )
    .unwrap();
    assert_eq!(restored, value);
}

#[test]
fn owned_decompression_and_wire_values_share_the_allocation_budget() {
    let value = WireVec::from(vec![42_u64; 10_000]);
    let bytes = encode_enveloped(
        ModelKind::PartitionTree,
        0,
        &value,
        ArtifactOptions::production(),
    )
    .unwrap();
    let decoded_len = ArtifactMetadata::inspect(&bytes).unwrap().decoded_len;
    let wire_bytes = u64::try_from(value.len() * size_of::<u64>()).unwrap();

    assert!(matches!(
        decode_enveloped::<WireVec<u64>>(
            &bytes,
            ModelKind::PartitionTree,
            0,
            &LoadOptions {
                max_allocated_bytes: decoded_len + wire_bytes - 1,
                ..LoadOptions::default()
            },
        ),
        Err(LoadError::SizeLimitExceeded { limit, actual })
            if limit == decoded_len + wire_bytes - 1
                && actual == decoded_len + wire_bytes
    ));
    assert!(
        decode_enveloped::<WireVec<u64>>(
            &bytes,
            ModelKind::PartitionTree,
            0,
            &LoadOptions {
                max_allocated_bytes: decoded_len + wire_bytes,
                ..LoadOptions::default()
            },
        )
        .is_ok()
    );
}

#[test]
fn compression_is_kept_only_when_strictly_smaller() {
    let value = WireBytes::from(vec![0x5a]);

    let bytes = encode_enveloped(
        ModelKind::PartitionTree,
        0,
        &value,
        ArtifactOptions::production(),
    )
    .unwrap();
    let metadata = ArtifactMetadata::inspect(&bytes).unwrap();

    assert_eq!(metadata.compression, Compression::None);
    assert_eq!(metadata.encoded_len, metadata.decoded_len);
    let restored =
        decode_enveloped::<WireBytes>(&bytes, ModelKind::PartitionTree, 0, &LoadOptions::default())
            .unwrap();
    assert_eq!(restored, value);
}

#[test]
fn exactly_equal_compressed_size_keeps_the_canonical_uncompressed_payload() {
    // With the pinned zstd stack, the fixed-int encoding of twelve repeated
    // bytes is 20 bytes and its level-3 compressed form is also 20 bytes.
    let value = WireBytes::from(vec![0x5a; 12]);
    let raw = encode_value_v0(&value).unwrap();
    let compressed = zstd::bulk::compress(&raw, 3).unwrap();
    assert_eq!(raw.len(), 20);
    assert_eq!(compressed.len(), raw.len());

    let bytes = encode_enveloped(
        ModelKind::PartitionTree,
        0,
        &value,
        ArtifactOptions::production(),
    )
    .unwrap();
    let metadata = ArtifactMetadata::inspect(&bytes).unwrap();

    assert_eq!(metadata.compression, Compression::None);
    assert_eq!(metadata.encoded_len, 20);
    assert_eq!(metadata.decoded_len, 20);
    assert_eq!(&bytes[HEADER_LEN..], raw);
}

#[test]
fn disabled_compression_keeps_the_raw_payload() {
    let value = WireBytes::from(vec![0x5a; 8192]);
    let options = ArtifactOptions {
        profile: ArtifactOptions::production().profile,
        compress: false,
    };

    let bytes = encode_enveloped(ModelKind::PartitionTree, 0, &value, options).unwrap();
    let metadata = ArtifactMetadata::inspect(&bytes).unwrap();

    assert_eq!(metadata.compression, Compression::None);
    assert_eq!(metadata.encoded_len, metadata.decoded_len);
    let restored =
        decode_enveloped::<WireBytes>(&bytes, ModelKind::PartitionTree, 0, &LoadOptions::default())
            .unwrap();
    assert_eq!(restored, value);
}

#[test]
fn uncompressed_decode_borrows_the_checksum_validated_payload() {
    let value = WireBytes::from(vec![0x5a; 128]);
    let options = ArtifactOptions {
        profile: ArtifactOptions::production().profile,
        compress: false,
    };
    let bytes = encode_enveloped(ModelKind::PartitionTree, 0, &value, options).unwrap();

    let outcome = catch_unwind(AssertUnwindSafe(|| {
        decode_envelope(&bytes, &LoadOptions::default())
    }));

    assert!(matches!(
        outcome,
        Ok(Ok((header, Cow::Borrowed(payload))))
            if header.compression == Compression::None && payload == &bytes[HEADER_LEN..]
    ));
}

#[test]
fn hostile_uncompressed_length_with_permissive_limits_does_not_unwind() {
    let value = WireBytes::from(vec![0x5a; 128]);
    let options = ArtifactOptions {
        profile: ArtifactOptions::production().profile,
        compress: false,
    };
    let mut bytes = encode_enveloped(ModelKind::PartitionTree, 0, &value, options).unwrap();
    let mut header = EnvelopeHeader::parse(&bytes).unwrap();
    assert_eq!(header.compression, Compression::None);
    let allocation_limit = isize::MAX as u64;
    let hostile_decoded_len = allocation_limit.checked_add(1).unwrap();
    header.decoded_len = hostile_decoded_len;
    bytes[..HEADER_LEN].copy_from_slice(&header.encode());
    let options = LoadOptions {
        max_encoded_bytes: u64::MAX,
        max_decoded_bytes: u64::MAX,
        ..LoadOptions::default()
    };

    let outcome = catch_unwind(AssertUnwindSafe(|| decode_envelope(&bytes, &options)));

    assert!(matches!(
        outcome,
        Ok(Err(LoadError::SizeLimitExceeded { limit, actual }))
            if limit == allocation_limit && actual == hostile_decoded_len
    ));
}

#[test]
fn stored_payload_corruption_is_rejected_before_decompression() {
    let value = WireBytes::from(vec![1_u8; 8192]);
    let mut bytes = encode_enveloped(
        ModelKind::PartitionForest,
        0,
        &value,
        ArtifactOptions::production(),
    )
    .unwrap();
    *bytes.last_mut().unwrap() ^= 1;

    assert!(matches!(
        decode_enveloped::<WireBytes>(&bytes, ModelKind::PartitionForest, 0, &LoadOptions::default(),),
        Err(LoadError::ChecksumMismatch)
    ));
}

#[test]
fn declared_encoded_size_limit_is_rejected() {
    let mut bytes = encode_enveloped(
        ModelKind::PartitionTree,
        0,
        &WireBytes::from(vec![3_u8; 8192]),
        ArtifactOptions::production(),
    )
    .unwrap();
    let metadata = ArtifactMetadata::inspect(&bytes).unwrap();
    *bytes.last_mut().unwrap() ^= 1;
    let limit = metadata.encoded_len - 1;
    let options = LoadOptions {
        max_encoded_bytes: limit,
        ..LoadOptions::default()
    };

    assert!(matches!(
        decode_enveloped::<WireBytes>(&bytes, ModelKind::PartitionTree, 0, &options),
        Err(LoadError::SizeLimitExceeded { limit: actual_limit, actual })
            if actual_limit == limit && actual == metadata.encoded_len
    ));
}

#[test]
fn declared_decoded_size_limit_is_rejected() {
    let mut bytes = encode_enveloped(
        ModelKind::PartitionTree,
        0,
        &WireBytes::from(vec![4_u8; 8192]),
        ArtifactOptions::production(),
    )
    .unwrap();
    let metadata = ArtifactMetadata::inspect(&bytes).unwrap();
    *bytes.last_mut().unwrap() ^= 1;
    let limit = metadata.decoded_len - 1;
    let options = LoadOptions {
        max_decoded_bytes: limit,
        ..LoadOptions::default()
    };

    assert!(matches!(
        decode_enveloped::<WireBytes>(&bytes, ModelKind::PartitionTree, 0, &options),
        Err(LoadError::SizeLimitExceeded { limit: actual_limit, actual })
            if actual_limit == limit && actual == metadata.decoded_len
    ));
}

#[test]
fn exact_total_length_rejects_truncation_and_trailing_bytes() {
    let options = ArtifactOptions {
        profile: ArtifactOptions::production().profile,
        compress: false,
    };
    let bytes = encode_enveloped(
        ModelKind::PartitionTree,
        0,
        &WireBytes::from(vec![5_u8; 32]),
        options,
    )
    .unwrap();
    let truncated = &bytes[..bytes.len() - 1];
    let mut trailing = bytes.clone();
    trailing.push(0);

    for malformed in [truncated, trailing.as_slice()] {
        assert!(matches!(
            decode_envelope(malformed, &LoadOptions::default()),
            Err(LoadError::InvalidHeader { .. })
        ));
    }
}

#[test]
fn declared_total_length_overflow_is_rejected_without_panicking() {
    let mut bytes = encode_enveloped(
        ModelKind::PartitionTree,
        0,
        &WireBytes::from(vec![6_u8; 32]),
        ArtifactOptions::production(),
    )
    .unwrap();
    let mut header = EnvelopeHeader::parse(&bytes).unwrap();
    header.encoded_len = u64::MAX;
    bytes[..HEADER_LEN].copy_from_slice(&header.encode());
    let options = LoadOptions {
        max_encoded_bytes: u64::MAX,
        ..LoadOptions::default()
    };

    assert!(matches!(
        decode_envelope(&bytes, &options),
        Err(LoadError::InvalidHeader { .. })
    ));
}

#[test]
fn decompressed_length_must_match_the_declared_length() {
    let mut bytes = encode_enveloped(
        ModelKind::PartitionTree,
        0,
        &WireBytes::from(vec![7_u8; 8192]),
        ArtifactOptions::production(),
    )
    .unwrap();
    let mut header = EnvelopeHeader::parse(&bytes).unwrap();
    assert_eq!(header.compression, Compression::Zstd3);
    header.decoded_len += 1;
    bytes[..HEADER_LEN].copy_from_slice(&header.encode());

    assert!(matches!(
        decode_enveloped::<WireBytes>(
            &bytes,
            ModelKind::PartitionTree,
            0,
            &LoadOptions::default(),
        ),
        Err(LoadError::Decompression)
    ));
}

#[test]
fn non_allocatable_declared_decoded_length_is_rejected_without_unwinding() {
    let mut bytes = encode_enveloped(
        ModelKind::PartitionTree,
        0,
        &WireBytes::from(vec![12_u8; 8192]),
        ArtifactOptions::production(),
    )
    .unwrap();
    let mut header = EnvelopeHeader::parse(&bytes).unwrap();
    assert_eq!(header.compression, Compression::Zstd3);
    let allocation_limit = isize::MAX as u64;
    let hostile_decoded_len = allocation_limit.checked_add(1).unwrap();
    header.decoded_len = hostile_decoded_len;
    bytes[..HEADER_LEN].copy_from_slice(&header.encode());
    let options = LoadOptions {
        max_decoded_bytes: u64::MAX,
        ..LoadOptions::default()
    };

    let outcome = catch_unwind(AssertUnwindSafe(|| decode_envelope(&bytes, &options)));
    assert!(matches!(
        outcome,
        Ok(Err(LoadError::SizeLimitExceeded { limit, actual }))
            if limit == allocation_limit && actual == hostile_decoded_len
    ));
}

#[test]
fn typed_decode_rejects_the_wrong_model_kind() {
    let bytes = encode_enveloped(
        ModelKind::PartitionTree,
        0,
        &WireBytes::from(vec![8_u8; 32]),
        ArtifactOptions::production(),
    )
    .unwrap();

    assert!(matches!(
        decode_enveloped::<WireBytes>(
            &bytes,
            ModelKind::PartitionForest,
            0,
            &LoadOptions::default(),
        ),
        Err(LoadError::WrongModelKind {
            expected: ModelKind::PartitionForest,
            actual: ModelKind::PartitionTree,
        })
    ));
}

#[test]
fn typed_decode_rejects_the_wrong_model_schema_version() {
    let bytes = encode_enveloped(
        ModelKind::PartitionTree,
        7,
        &WireBytes::from(vec![9_u8; 32]),
        ArtifactOptions::production(),
    )
    .unwrap();

    assert!(matches!(
        decode_enveloped::<WireBytes>(&bytes, ModelKind::PartitionTree, 0, &LoadOptions::default(),),
        Err(LoadError::UnsupportedModelVersion {
            kind: ModelKind::PartitionTree,
            version: 7,
        })
    ));
}

#[test]
fn framing_propagates_unknown_compression_as_an_invalid_header() {
    let mut bytes = encode_enveloped(
        ModelKind::PartitionTree,
        0,
        &WireBytes::from(vec![10_u8; 32]),
        ArtifactOptions::production(),
    )
    .unwrap();
    bytes[17] = u8::MAX;

    assert!(matches!(
        decode_envelope(&bytes, &LoadOptions::default()),
        Err(LoadError::InvalidHeader { .. })
    ));
}

#[test]
fn framed_decode_applies_wire_collection_limits() {
    let bytes = encode_enveloped(
        ModelKind::PartitionTree,
        0,
        &WireBytes::from(vec![11_u8; 17]),
        ArtifactOptions::production(),
    )
    .unwrap();
    let options = LoadOptions {
        max_collection_items: 16,
        ..LoadOptions::default()
    };

    assert!(matches!(
        decode_enveloped::<WireBytes>(&bytes, ModelKind::PartitionTree, 0, &options),
        Err(LoadError::SizeLimitExceeded {
            limit: 16,
            actual: 17,
        })
    ));
}

#[test]
fn v0_bincode_is_deterministic_and_rejects_trailing_bytes() {
    let value = Fixture {
        count: 7,
        score: 0.25,
        labels: vec!["a".into(), "b".into()].into(),
    };

    let first = encode_value_v0(&value).unwrap();
    let second = encode_value_v0(&value).unwrap();

    assert_eq!(first, second);
    assert_eq!(
        first,
        vec![
            7, 0, 0, 0, // count: u32
            0, 0, 0, 0, 0, 0, 208, 63, // score: f64
            2, 0, 0, 0, 0, 0, 0, 0, // labels length
            1, 0, 0, 0, 0, 0, 0, 0, b'a', // "a"
            1, 0, 0, 0, 0, 0, 0, 0, b'b', // "b"
        ]
    );

    let options = LoadOptions {
        max_decoded_bytes: 4096,
        ..LoadOptions::default()
    };
    assert_eq!(decode_value_v0::<Fixture>(&first, &options).unwrap(), value);

    let mut trailing = first;
    trailing.push(0);
    assert!(decode_value_v0::<Fixture>(&trailing, &options).is_err());
}

#[test]
fn hostile_sequence_length_is_rejected_before_allocation() {
    let forged = u64::MAX.to_le_bytes();
    let options = LoadOptions {
        max_collection_items: 16,
        max_allocated_bytes: 1024,
        ..LoadOptions::default()
    };

    assert!(matches!(
        decode_value_v0::<WireVec<u64>>(&forged, &options),
        Err(LoadError::SizeLimitExceeded {
            limit: 16,
            actual: u64::MAX,
        })
    ));
}

#[test]
fn wire_text_and_bytes_preserve_bincode_length_plus_content_encoding() {
    let ordinary = encode_value_v0(&(String::from("hello"), vec![0_u8, 1, 255])).unwrap();
    let bounded = encode_value_v0(&(
        WireString::from("hello"),
        WireBytes::from(vec![0_u8, 1, 255]),
    ))
    .unwrap();

    assert_eq!(bounded, ordinary);

    let options = LoadOptions::default();
    let decoded = decode_value_v0::<(WireString, WireBytes)>(&bounded, &options).unwrap();
    assert_eq!(decoded.0.as_str(), "hello");
    assert_eq!(decoded.1.as_slice(), &[0, 1, 255]);
}

#[test]
fn hostile_text_and_byte_lengths_report_the_exact_collection_limit() {
    let forged = 17_u64.to_le_bytes();
    let options = LoadOptions {
        max_collection_items: 16,
        max_allocated_bytes: 1024,
        ..LoadOptions::default()
    };

    for result in [
        decode_value_v0::<WireString>(&forged, &options).map(|_| ()),
        decode_value_v0::<WireBytes>(&forged, &options).map(|_| ()),
    ] {
        assert!(matches!(
            result,
            Err(LoadError::SizeLimitExceeded {
                limit: 16,
                actual: 17,
            })
        ));
    }
}

#[test]
fn wire_allocation_limit_reports_the_exact_requested_total() {
    let forged = 3_u64.to_le_bytes();
    let options = LoadOptions {
        max_collection_items: 100,
        max_allocated_bytes: 16,
        ..LoadOptions::default()
    };

    assert!(matches!(
        decode_value_v0::<WireVec<u64>>(&forged, &options),
        Err(LoadError::SizeLimitExceeded {
            limit: 16,
            actual: 24,
        })
    ));
}

#[test]
fn zero_sized_wire_elements_still_charge_one_byte_each() {
    let forged = 2_u64.to_le_bytes();
    let options = LoadOptions {
        max_collection_items: 100,
        max_allocated_bytes: 1,
        ..LoadOptions::default()
    };

    assert!(matches!(
        decode_value_v0::<WireVec<()>>(&forged, &options),
        Err(LoadError::SizeLimitExceeded {
            limit: 1,
            actual: 2,
        })
    ));
}

#[test]
fn permissive_limits_reject_element_size_overflow_without_unwinding() {
    let forged = u64::MAX.to_le_bytes();
    let options = LoadOptions {
        max_decoded_bytes: u64::MAX,
        max_collection_items: u64::MAX,
        max_allocated_bytes: u64::MAX,
        ..LoadOptions::default()
    };

    let outcome = catch_unwind(AssertUnwindSafe(|| {
        decode_value_v0::<WireVec<[u8; 2]>>(&forged, &options)
    }));
    assert!(matches!(
        outcome,
        Ok(Err(LoadError::SizeLimitExceeded {
            limit: u64::MAX,
            actual: u64::MAX,
        }))
    ));
}

#[test]
fn permissive_limits_reject_impossible_byte_reservation_without_unwinding() {
    let forged = u64::MAX.to_le_bytes();
    let options = LoadOptions {
        max_decoded_bytes: u64::MAX,
        max_collection_items: u64::MAX,
        max_allocated_bytes: u64::MAX,
        ..LoadOptions::default()
    };

    let outcome = catch_unwind(AssertUnwindSafe(|| {
        decode_value_v0::<WireBytes>(&forged, &options)
    }));
    assert!(matches!(
        outcome,
        Ok(Err(LoadError::SizeLimitExceeded {
            limit: u64::MAX,
            actual: u64::MAX,
        }))
    ));
}

#[test]
fn permissive_limits_reject_nested_budget_addition_overflow_without_unwinding() {
    let mut forged = Vec::from(1_u64.to_le_bytes());
    forged.extend_from_slice(&u64::MAX.to_le_bytes());
    let options = LoadOptions {
        max_decoded_bytes: u64::MAX,
        max_collection_items: u64::MAX,
        max_allocated_bytes: u64::MAX,
        ..LoadOptions::default()
    };

    let outcome = catch_unwind(AssertUnwindSafe(|| {
        decode_value_v0::<WireVec<WireBytes>>(&forged, &options)
    }));
    assert!(matches!(
        outcome,
        Ok(Err(LoadError::SizeLimitExceeded {
            limit: u64::MAX,
            actual: u64::MAX,
        }))
    ));
}

#[test]
fn nested_wire_values_charge_one_cumulative_allocation_budget() {
    let value = WireVec::from(vec![
        WireBytes::from(vec![1, 2, 3, 4]),
        WireBytes::from(vec![5, 6, 7, 8]),
    ]);
    let encoded = encode_value_v0(&value).unwrap();
    let outer_charge = (2 * size_of::<WireBytes>().max(1)) as u64;
    let options = LoadOptions {
        max_collection_items: 100,
        max_allocated_bytes: outer_charge + 7,
        ..LoadOptions::default()
    };

    assert!(matches!(
        decode_value_v0::<WireVec<WireBytes>>(&encoded, &options),
        Err(LoadError::SizeLimitExceeded { limit, actual })
            if limit == outer_charge + 7 && actual == outer_charge + 8
    ));
}

#[derive(Debug)]
struct NestedDecodeThenBytes(WireBytes);

impl<'de> Deserialize<'de> for NestedDecodeThenBytes {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let inner = [2, 0, 0, 0, 0, 0, 0, 0, 9, 10];
        let inner_options = LoadOptions {
            max_allocated_bytes: 2,
            ..LoadOptions::default()
        };
        decode_value_v0::<WireBytes>(&inner, &inner_options)
            .map_err(|error| D::Error::custom(error.to_string()))?;
        WireBytes::deserialize(deserializer).map(Self)
    }
}

#[test]
fn successful_nested_decode_restores_the_outer_budget_scope() {
    let encoded = encode_value_v0(&WireBytes::from(vec![1, 2, 3, 4])).unwrap();
    let options = LoadOptions {
        max_allocated_bytes: 4,
        ..LoadOptions::default()
    };

    let decoded = decode_value_v0::<NestedDecodeThenBytes>(&encoded, &options).unwrap();
    assert_eq!(decoded.0.as_slice(), &[1, 2, 3, 4]);
}

#[derive(Debug)]
struct FailingNestedDecodeThenBytes(WireBytes);

impl<'de> Deserialize<'de> for FailingNestedDecodeThenBytes {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let forged = 2_u64.to_le_bytes();
        let inner_options = LoadOptions {
            max_collection_items: 1,
            ..LoadOptions::default()
        };
        let inner_result = decode_value_v0::<WireBytes>(&forged, &inner_options);
        if !matches!(
            inner_result,
            Err(LoadError::SizeLimitExceeded {
                limit: 1,
                actual: 2,
            })
        ) {
            return Err(D::Error::custom("nested decode returned the wrong error"));
        }
        WireBytes::deserialize(deserializer).map(Self)
    }
}

#[test]
fn failed_nested_decode_restores_the_outer_budget_scope() {
    let encoded = encode_value_v0(&WireBytes::from(vec![1, 2, 3, 4])).unwrap();
    let options = LoadOptions {
        max_allocated_bytes: 4,
        ..LoadOptions::default()
    };

    let decoded = decode_value_v0::<FailingNestedDecodeThenBytes>(&encoded, &options).unwrap();
    assert_eq!(decoded.0.as_slice(), &[1, 2, 3, 4]);
}

fn direct_wire_bytes_decode_fails_without_a_scoped_budget(encoded: &[u8]) -> bool {
    bincode::DefaultOptions::new()
        .with_fixint_encoding()
        .with_little_endian()
        .reject_trailing_bytes()
        .deserialize::<WireBytes>(encoded)
        .is_err()
}

#[test]
fn ordinary_decode_error_removes_the_budget_scope() {
    let invalid_utf8 = [1, 0, 0, 0, 0, 0, 0, 0, 255];
    assert!(matches!(
        decode_value_v0::<WireString>(&invalid_utf8, &LoadOptions::default()),
        Err(LoadError::Decode)
    ));

    let valid = encode_value_v0(&WireBytes::from(vec![1])).unwrap();
    assert!(direct_wire_bytes_decode_fails_without_a_scoped_budget(
        &valid
    ));
}

struct SwallowWireVisitorError;

impl<'de> Deserialize<'de> for SwallowWireVisitorError {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let _ = WireBytes::deserialize(deserializer);
        Ok(Self)
    }
}

#[test]
fn recorded_wire_violation_overrides_deserializer_success() {
    let forged = 17_u64.to_le_bytes();
    let options = LoadOptions {
        max_collection_items: 16,
        ..LoadOptions::default()
    };

    assert!(matches!(
        decode_value_v0::<SwallowWireVisitorError>(&forged, &options),
        Err(LoadError::SizeLimitExceeded {
            limit: 16,
            actual: 17,
        })
    ));
}

struct PanicDuringDecode;

impl<'de> Deserialize<'de> for PanicDuringDecode {
    fn deserialize<D>(_deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        panic!("intentional decode panic")
    }
}

#[test]
fn unwinding_removes_the_budget_scope() {
    let result = catch_unwind(AssertUnwindSafe(|| {
        decode_value_v0::<PanicDuringDecode>(&[], &LoadOptions::default())
    }));
    assert!(result.is_err());

    let valid = encode_value_v0(&WireBytes::from(vec![1])).unwrap();
    assert!(direct_wire_bytes_decode_fails_without_a_scoped_budget(
        &valid
    ));
}

static THREAD_BARRIERS: OnceLock<(Barrier, Barrier)> = OnceLock::new();

struct WaitForOtherThreadThenDecodeBytes(WireBytes);

impl<'de> Deserialize<'de> for WaitForOtherThreadThenDecodeBytes {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let (other_scope_installed, own_decode_finished) =
            THREAD_BARRIERS.get().expect("test barriers initialized");
        other_scope_installed.wait();
        let result = WireBytes::deserialize(deserializer).map(Self);
        own_decode_finished.wait();
        result
    }
}

struct HoldOtherThreadScope;

impl<'de> Deserialize<'de> for HoldOtherThreadScope {
    fn deserialize<D>(_deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let (scope_installed, other_decode_finished) =
            THREAD_BARRIERS.get().expect("test barriers initialized");
        scope_installed.wait();
        other_decode_finished.wait();
        Ok(Self)
    }
}

#[test]
fn concurrent_decodes_have_thread_isolated_budget_scopes() {
    THREAD_BARRIERS.get_or_init(|| (Barrier::new(2), Barrier::new(2)));
    let encoded = encode_value_v0(&WireBytes::from(vec![1, 2, 3, 4])).unwrap();

    let bytes_thread = std::thread::spawn(move || {
        let options = LoadOptions {
            max_allocated_bytes: 4,
            ..LoadOptions::default()
        };
        decode_value_v0::<WaitForOtherThreadThenDecodeBytes>(&encoded, &options)
    });
    let holding_thread = std::thread::spawn(|| {
        let options = LoadOptions {
            max_allocated_bytes: 1,
            ..LoadOptions::default()
        };
        decode_value_v0::<HoldOtherThreadScope>(&[], &options)
    });

    let decoded = bytes_thread.join().unwrap().unwrap();
    assert_eq!(decoded.0.as_slice(), &[1, 2, 3, 4]);
    holding_thread.join().unwrap().unwrap();
}
