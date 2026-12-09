use arrow_array::{ArrayRef, Int64Array, StringArray};
use estimators::PTFrame;
use estimators::api::Estimator;
use partition_tree::predict::geometric::{AxisSet, Distribution, Kernel, Value};
use partition_tree::{
    PartitionTree,
    artifact::{ArtifactOptions, LoadOptions},
};
use std::sync::Arc;

fn binary_tree(input: &str, output: &str) -> PartitionTree {
    let data: Vec<i64> = (0..256).map(|i| i % 2).collect();
    let response: Vec<i64> = data
        .iter()
        .enumerate()
        .map(|(i, x)| if i % 7 == 0 { 1 - x } else { *x })
        .collect();
    let mut tree = PartitionTree::with_defaults();
    tree.max_leaves = 8;
    tree.seed = Some(42);
    tree.boundaries_expansion_factor = 0.;
    tree.fit(
        &PTFrame::from_columns([(input, Arc::new(Int64Array::from(data)) as ArrayRef)]).unwrap(),
        &PTFrame::from_columns([(output, Arc::new(Int64Array::from(response)) as ArrayRef)])
            .unwrap(),
        None,
    )
    .unwrap()
}

#[test]
fn composition_integrates_a_fitted_kernel_and_associates_across_an_artifact_round_trip() {
    let first = binary_tree("a", "b");
    let second = binary_tree("x", "c");
    let third = binary_tree("z", "response");
    let restored = PartitionTree::from_bytes(
        &second.to_bytes(ArtifactOptions::production()).unwrap(),
        LoadOptions::default(),
    )
    .unwrap();
    let k = |tree: &PartitionTree| tree.fitted_predictor().unwrap().kernel().unwrap();
    let ab = k(&first).then(k(&restored), &[("b", "x")]).unwrap();
    let left = ab.then(k(&third), &[("c", "z")]).unwrap();
    let bc = k(&second).then(k(&third), &[("c", "z")]).unwrap();
    let right = k(&first).then(bc, &[("b", "x")]).unwrap();
    let event = [AxisSet::Integer { low: 1, high: 1 }];
    for a in 0..=1 {
        let val = Value::Integer(a);
        let inputs = [("a", Some(val))];
        let first_law = k(&first).at(&inputs).unwrap();
        let native = first
            .predict_density(
                &PTFrame::from_columns([("a", Arc::new(Int64Array::from(vec![a, a])) as ArrayRef)])
                    .unwrap(),
                &PTFrame::from_columns([(
                    "b",
                    Arc::new(Int64Array::from(vec![0i64, 1])) as ArrayRef,
                )])
                .unwrap(),
            )
            .unwrap();
        assert!((first_law.density(&[Value::Integer(1)]).unwrap() - native[1]).abs() < 1e-12);
        let mut expected = 0.;
        for b in 0..=1 {
            let pb = first_law
                .probability(&[AxisSet::Integer { low: b, high: b }])
                .unwrap();
            let second_law = k(&second).at(&[("x", Some(Value::Integer(b)))]).unwrap();
            for c in 0..=1 {
                let pc = second_law
                    .probability(&[AxisSet::Integer { low: c, high: c }])
                    .unwrap();
                expected += pb
                    * pc
                    * k(&third)
                        .probability(&[("z", Some(Value::Integer(c)))], &event)
                        .unwrap();
            }
        }
        for chain in [&left, &right] {
            let mut cells = 0;
            chain
                .visit_regions(|region, law| {
                    if region[0].contains(inputs[0].1.as_ref().unwrap()) {
                        cells += 1;
                        assert!(
                            (law.unwrap().probability(&event).unwrap() - expected).abs() < 1e-12
                        );
                    }
                })
                .unwrap();
            assert_eq!(cells, 1);
            let actual = chain.probability(&inputs, &event).unwrap();
            assert!((actual - expected).abs() < 1e-12, "{actual} vs {expected}");
            assert!(
                (chain.at(&inputs).unwrap().probability(&event).unwrap() - expected).abs() < 1e-12
            );
        }
    }
}

#[test]
fn unsupported_inner_regions_are_checked_under_the_actual_outer_law() {
    let data = PTFrame::from_columns([
        (
            "site",
            Arc::new(StringArray::from(vec!["east", "west", "east", "west"])) as ArrayRef,
        ),
        (
            "dose",
            Arc::new(Int64Array::from(vec![0i64, 1, 0, 1])) as ArrayRef,
        ),
    ])
    .unwrap();
    let response = PTFrame::from_columns([(
        "response",
        Arc::new(Int64Array::from(vec![0i64, 1, 0, 1])) as ArrayRef,
    )])
    .unwrap();
    let mut config = PartitionTree::with_defaults();
    config
        .dtype_overrides
        .insert("site".into(), partition_tree::LogicalDType::Categorical);
    let fitted = config.fit(&data, &response, None).unwrap();
    let receiver = fitted.fitted_predictor().unwrap().kernel().unwrap();
    let doses = AxisSet::Integer { low: 0, high: 1 };
    let prior =
        Distribution::new(vec![("d".into(), doses.clone())], vec![(vec![doses], 1.)]).unwrap();
    let inner = Kernel::from(prior)
        .then(receiver, &[("d", "dose")])
        .unwrap();
    let event = [AxisSet::Integer { low: 1, high: 1 }];
    let east = Value::Category("east".into());
    let expected = inner
        .probability(&[("site", Some(east.clone()))], &event)
        .unwrap();
    assert_eq!(
        inner
            .restrict(&[("site", Some(east))])
            .unwrap()
            .probability(&[], &event)
            .unwrap(),
        expected
    );
    let single = |label: &str| AxisSet::Categories(vec![label.into()]);
    let sites = AxisSet::Categories(vec!["east".into(), "unseen".into()]);
    for bad_mass in [0.0, 1e-20, 0.5] {
        let outer = Distribution::new(
            vec![("site_draw".into(), sites.clone())],
            vec![
                (vec![single("east")], 1. - bad_mass),
                (vec![single("unseen")], bad_mass),
            ],
        )
        .unwrap();
        let chain = Kernel::from(outer)
            .then(inner.clone(), &[("site_draw", "site")])
            .unwrap();
        let result = chain.probability(&[], &event);
        if bad_mass == 0. {
            assert!((result.unwrap() - expected).abs() < 1e-12);
        } else {
            assert!(result.is_err());
        }
    }
}

#[test]
fn a_joint_categorical_and_integer_draw_keeps_its_dependence() {
    let labels = ["west", "east"];
    let sites = (0..256).map(|i| labels[(i / 2) % 2]).collect::<Vec<_>>();
    let count = (0..256).map(|i| (i % 2) as i64).collect::<Vec<_>>();
    let response = (0..256)
        .map(|i| {
            if sites[i] == "east" && count[i] == 1 {
                1i64
            } else {
                0
            }
        })
        .collect::<Vec<_>>();
    let x = PTFrame::from_columns([
        ("site", Arc::new(StringArray::from(sites)) as ArrayRef),
        ("count", Arc::new(Int64Array::from(count)) as ArrayRef),
    ])
    .unwrap();
    let mut config = PartitionTree::with_defaults();
    config
        .dtype_overrides
        .insert("site".into(), partition_tree::LogicalDType::Categorical);
    config.boundaries_expansion_factor = 0.;
    config.seed = Some(42);
    let tree = config
        .fit(
            &x,
            &PTFrame::from_columns([("y", Arc::new(Int64Array::from(response)) as ArrayRef)])
                .unwrap(),
            None,
        )
        .unwrap();
    let kernel = tree.fitted_predictor().unwrap().kernel().unwrap();
    let atom = |n| AxisSet::Integer { low: n, high: n };
    let domain = vec![
        ("n".into(), AxisSet::Integer { low: 0, high: 1 }),
        (
            "s".into(),
            AxisSet::Categories(vec!["east".into(), "west".into()]),
        ),
    ];
    let joint = Distribution::new(
        domain,
        vec![
            (vec![atom(1), AxisSet::Categories(vec!["east".into()])], 0.3),
            (vec![atom(0), AxisSet::Categories(vec!["west".into()])], 0.7),
        ],
    )
    .unwrap();
    let conditional = tree
        .predict_density(
            &PTFrame::from_columns([
                (
                    "site",
                    Arc::new(StringArray::from(vec!["east", "west"])) as ArrayRef,
                ),
                (
                    "count",
                    Arc::new(Int64Array::from(vec![1i64, 0])) as ArrayRef,
                ),
            ])
            .unwrap(),
            &PTFrame::from_columns([("y", Arc::new(Int64Array::from(vec![1i64, 1])) as ArrayRef)])
                .unwrap(),
        )
        .unwrap();
    let law = joint
        .through(kernel, &[("s", "site"), ("n", "count")], &[])
        .unwrap();
    assert!(
        (law.probability(&[atom(1)]).unwrap() - (0.3 * conditional[0] + 0.7 * conditional[1]))
            .abs()
            < 1e-12
    );
}
