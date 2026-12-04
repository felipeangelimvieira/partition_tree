use partition_tree::outcome_base::OutcomeBaseKind;

fn assert_close(actual: f64, expected: f64, tol: f64) {
    assert!(
        (actual - expected).abs() <= tol,
        "expected {actual} to be within {tol} of {expected}"
    );
}

#[test]
fn uniform_truncated_base_matches_affine_reference() {
    let base = OutcomeBaseKind::UniformTruncated { lo: -2.0, hi: 3.0 }
        .fit(&[0.0, 1.0])
        .unwrap();

    assert_close(base.forward(-2.0), 0.0, 1e-12);
    assert_close(base.forward(3.0), 1.0, 1e-12);
    assert_close(base.forward(0.5), 0.5, 1e-12);
    assert_close(base.inverse(0.5), 0.5, 1e-12);
    assert_close(base.density(0.0), 0.2, 1e-12);
    assert_eq!(base.density(-3.0), 0.0);
}
