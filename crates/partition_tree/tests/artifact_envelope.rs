use partition_tree::artifact::{
    ArtifactMetadata, ArtifactOptions, ArtifactProfile, CONTAINER_VERSION, Compression, Encoding,
    EnvelopeHeader, HEADER_LEN, LoadError, LoadOptions, MAGIC, ModelKind,
};

#[test]
fn artifact_options_have_stable_production_defaults() {
    let save = ArtifactOptions::production();
    assert_eq!(save.profile, ArtifactProfile::Production);
    assert!(save.compress);

    let load = LoadOptions::default();
    assert_eq!(load.max_encoded_bytes, 256 * 1024 * 1024);
    assert_eq!(load.max_decoded_bytes, 1024 * 1024 * 1024);
    assert_eq!(load.max_allocated_bytes, 1024 * 1024 * 1024);
    assert_eq!(load.max_collection_items, 10_000_000);
    assert_eq!(load.max_nodes, 10_000_000);
}

#[test]
fn load_errors_distinguish_magic_from_other_header_faults_and_include_model_context() {
    assert!(matches!(LoadError::InvalidMagic, LoadError::InvalidMagic));
    assert!(matches!(
        LoadError::InvalidHeader {
            reason: "reserved byte is nonzero".to_owned(),
        },
        LoadError::InvalidHeader { reason } if reason == "reserved byte is nonzero"
    ));

    let error = LoadError::UnsupportedModelVersion {
        kind: ModelKind::PartitionTree,
        version: 7,
    };
    let message = error.to_string();
    assert!(message.contains("partition tree"));
    assert!(message.contains('7'));
}

#[test]
fn v0_header_is_exactly_40_bytes_and_round_trips() {
    let header = EnvelopeHeader {
        model_kind: ModelKind::PartitionTree,
        model_schema_version: 0,
        encoding: Encoding::Bincode1FixintLittleEndian,
        compression: Compression::None,
        profile: ArtifactProfile::Production,
        encoded_len: 12,
        decoded_len: 12,
        checksum: 0x1122_3344,
    };
    let bytes = header.encode();

    assert_eq!(
        bytes,
        [
            80, 84, 77, 79, 68, 69, 76, 0, // magic: PTMODEL\0
            0, 0, // container version 0
            0, 0, // partition-tree model kind
            0, 0, 0, 0, // model schema version 0
            0, // fixed-int little-endian bincode 1
            0, // no compression
            0, // production profile
            0, // reserved
            12, 0, 0, 0, 0, 0, 0, 0, // encoded length
            12, 0, 0, 0, 0, 0, 0, 0, // decoded length
            68, 51, 34, 17, // checksum
        ]
    );

    assert_eq!(MAGIC, *b"PTMODEL\0");
    assert_eq!(CONTAINER_VERSION, 0);
    assert_eq!(HEADER_LEN, 40);
    assert_eq!(bytes.len(), HEADER_LEN);
    assert_eq!(EnvelopeHeader::parse(&bytes).unwrap(), header);
    assert_eq!(
        ArtifactMetadata::inspect(&bytes).unwrap().model_kind,
        ModelKind::PartitionTree
    );
}

#[test]
fn every_public_envelope_identifier_has_its_stable_v0_id() {
    for (kind, id) in [
        (ModelKind::PartitionTree, 0_u16),
        (ModelKind::PartitionForest, 1),
        (ModelKind::BalancingPartitionTree, 2),
        (ModelKind::BalancingPartitionForest, 3),
        (ModelKind::FlowPartitionTree, 5),
    ] {
        assert_eq!(kind.to_id(), id);
        assert_eq!(ModelKind::try_from_id(id).unwrap(), kind);
    }
    assert!(ModelKind::try_from_id(u16::MAX).is_err());

    let encoding = Encoding::Bincode1FixintLittleEndian;
    assert_eq!(encoding.to_id(), 0);
    assert_eq!(Encoding::try_from_id(0).unwrap(), encoding);
    assert!(Encoding::try_from_id(1).is_err());

    for (compression, id) in [(Compression::None, 0_u8), (Compression::Zstd3, 1)] {
        assert_eq!(compression.to_id(), id);
        assert_eq!(Compression::try_from_id(id).unwrap(), compression);
    }
    assert!(Compression::try_from_id(2).is_err());

    for (profile, id) in [
        (ArtifactProfile::Production, 0_u8),
        (ArtifactProfile::Research, 1),
    ] {
        assert_eq!(profile.to_id(), id);
        assert_eq!(ArtifactProfile::try_from_id(id).unwrap(), profile);
    }
    assert!(ArtifactProfile::try_from_id(2).is_err());
}

#[test]
fn public_api_inspects_a_header_without_payload_bytes() {
    let header = EnvelopeHeader {
        model_kind: ModelKind::FlowPartitionTree,
        model_schema_version: 3,
        encoding: Encoding::Bincode1FixintLittleEndian,
        compression: Compression::Zstd3,
        profile: ArtifactProfile::Research,
        encoded_len: 4_096,
        decoded_len: 16_384,
        checksum: 0xa1b2_c3d4,
    };
    let header_only = header.encode();

    assert_eq!(header_only.len(), HEADER_LEN);

    let metadata = ArtifactMetadata::inspect(&header_only).unwrap();
    assert_eq!(metadata.model_kind, ModelKind::FlowPartitionTree);
    assert_eq!(metadata.model_schema_version, 3);
    assert_eq!(metadata.compression, Compression::Zstd3);
    assert_eq!(metadata.profile, ArtifactProfile::Research);
    assert_eq!(metadata.encoded_len, 4_096);
    assert_eq!(metadata.decoded_len, 16_384);
    assert_eq!(metadata.checksum, 0xa1b2_c3d4);
}

#[test]
fn inspect_rejects_unknown_ids_without_panicking() {
    let mut bytes = [0_u8; 40];
    bytes[..8].copy_from_slice(b"PTMODEL\0");
    bytes[8..10].copy_from_slice(&0_u16.to_le_bytes());
    bytes[10..12].copy_from_slice(&u16::MAX.to_le_bytes());

    assert!(ArtifactMetadata::inspect(&bytes).is_err());
}

#[test]
fn parse_distinguishes_bad_magic_from_a_truncated_header() {
    assert!(matches!(
        EnvelopeHeader::parse(&[0_u8; HEADER_LEN]),
        Err(LoadError::InvalidMagic)
    ));
    assert!(matches!(
        EnvelopeHeader::parse(&[]),
        Err(LoadError::InvalidHeader { .. })
    ));
}

#[test]
fn parse_rejects_unsupported_container_versions() {
    let mut bytes = EnvelopeHeader {
        model_kind: ModelKind::PartitionTree,
        model_schema_version: 0,
        encoding: Encoding::Bincode1FixintLittleEndian,
        compression: Compression::None,
        profile: ArtifactProfile::Production,
        encoded_len: 0,
        decoded_len: 0,
        checksum: 0,
    }
    .encode();
    bytes[8..10].copy_from_slice(&1_u16.to_le_bytes());

    assert!(matches!(
        EnvelopeHeader::parse(&bytes),
        Err(LoadError::UnsupportedContainerVersion { version: 1 })
    ));
}

#[test]
fn parse_rejects_unknown_format_ids_and_a_nonzero_reserved_byte() {
    let header = EnvelopeHeader {
        model_kind: ModelKind::PartitionTree,
        model_schema_version: 0,
        encoding: Encoding::Bincode1FixintLittleEndian,
        compression: Compression::None,
        profile: ArtifactProfile::Production,
        encoded_len: 0,
        decoded_len: 0,
        checksum: 0,
    };

    for (index, replacement) in [(10, 0xff), (16, 0xff), (17, 0xff), (18, 0xff), (19, 1)] {
        let mut bytes = header.encode();
        bytes[index] = replacement;
        assert!(matches!(
            EnvelopeHeader::parse(&bytes),
            Err(LoadError::InvalidHeader { .. })
        ));
    }
}
