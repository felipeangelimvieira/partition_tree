use std::sync::Arc;

use partition_tree::artifact::{
    ExtensionDecoder, ExtensionKey, ExtensionKind, ExtensionRegistry, LoadError,
};

struct Echo;

impl ExtensionDecoder for Echo {
    fn decode(&self, payload: &[u8]) -> Result<Vec<u8>, String> {
        Ok(payload.to_vec())
    }
}

struct Prefix(&'static [u8]);

impl ExtensionDecoder for Prefix {
    fn decode(&self, payload: &[u8]) -> Result<Vec<u8>, String> {
        let mut decoded = self.0.to_vec();
        decoded.extend_from_slice(payload);
        Ok(decoded)
    }
}

struct Reject;

impl ExtensionDecoder for Reject {
    fn decode(&self, _payload: &[u8]) -> Result<Vec<u8>, String> {
        Err("payload version marker missing".to_owned())
    }
}

#[test]
fn extension_kind_uses_stable_numeric_ids_for_every_variant() {
    for (kind, id) in [
        (ExtensionKind::Loss, 0_u8),
        (ExtensionKind::Rule, 1),
        (ExtensionKind::DType, 2),
        (ExtensionKind::OutcomeBase, 3),
    ] {
        assert_eq!(kind.to_id(), id);
        assert_eq!(bincode::serialize(&kind).unwrap(), vec![id]);
        assert_eq!(bincode::deserialize::<ExtensionKind>(&[id]).unwrap(), kind);
    }

    assert!(bincode::deserialize::<ExtensionKind>(&[4]).is_err());
    assert!(ExtensionKind::try_from_id(4).is_err());
}

#[test]
fn extension_key_accepts_namespace_boundary_and_allowed_ascii_characters() {
    let namespace = format!("a{}Z0._-", "b".repeat(249));
    assert_eq!(namespace.len(), 255);

    let key = ExtensionKey::new(&namespace, ExtensionKind::Rule, 42).unwrap();
    assert_eq!(key.namespace(), namespace);
    assert_eq!(key.kind(), ExtensionKind::Rule);
    assert_eq!(key.version(), 42);
}

#[test]
fn extension_key_rejects_empty_oversized_and_invalid_namespaces() {
    for namespace in [
        String::new(),
        "a".repeat(256),
        "org example".to_owned(),
        "org/example".to_owned(),
        "org:example".to_owned(),
        "org.éxample".to_owned(),
    ] {
        assert!(ExtensionKey::new(namespace, ExtensionKind::DType, 0).is_err());
    }
}

#[test]
fn registry_rejects_duplicate_keys_and_resolves_exact_versions() {
    let mut registry = ExtensionRegistry::new();
    let key = ExtensionKey::new("org.example.loss", ExtensionKind::Loss, 0).unwrap();
    registry.register(key.clone(), Arc::new(Echo)).unwrap();
    assert!(registry.register(key.clone(), Arc::new(Echo)).is_err());
    assert_eq!(registry.decode(&key, b"state").unwrap(), b"state");

    let missing = ExtensionKey::new("org.example.loss", ExtensionKind::Loss, 1).unwrap();
    assert!(matches!(
        registry.decode(&missing, b"state"),
        Err(LoadError::MissingExtension {
            namespace,
            kind: ExtensionKind::Loss,
            version: 1,
        }) if namespace == "org.example.loss"
    ));
}

#[test]
fn duplicate_registration_preserves_the_original_decoder() {
    let mut registry = ExtensionRegistry::new();
    let key = ExtensionKey::new("org.example.rule", ExtensionKind::Rule, 0).unwrap();
    registry
        .register(key.clone(), Arc::new(Prefix(b"first:")))
        .unwrap();
    assert!(
        registry
            .register(key.clone(), Arc::new(Prefix(b"second:")))
            .is_err()
    );

    assert_eq!(registry.decode(&key, b"state").unwrap(), b"first:state");
}

#[test]
fn decoder_failure_preserves_exact_extension_identity_and_reason_context() {
    let mut registry = ExtensionRegistry::new();
    let key = ExtensionKey::new("org.example.rule", ExtensionKind::Rule, 9).unwrap();
    registry.register(key.clone(), Arc::new(Reject)).unwrap();

    let error = registry.decode(&key, b"invalid-state").unwrap_err();
    assert!(matches!(
        &error,
        LoadError::InvalidArtifact { path, reason }
            if path == "extension org.example.rule (rule, version 9)"
                && reason == "payload version marker missing"
    ));
    assert_eq!(
        error.to_string(),
        "invalid model artifact at extension org.example.rule (rule, version 9): payload version marker missing"
    );
}
