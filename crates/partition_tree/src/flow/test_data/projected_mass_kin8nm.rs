use crate::flow::fiber_law::ProjectedLaw;
use crate::flow::interval_state::ProjectedObservation;

pub(super) fn kin8nm_projected_mass_fixture() -> (Vec<ProjectedLaw>, Vec<u32>, f64, f64, f64) {
    let endpoints = [
        (0.9454324997248229, 0.9459244843508524),
        (0.9469936440314161, 0.9473892138520772),
        (0.961693353872462, 0.9620965817264362),
    ];
    let laws = endpoints
        .into_iter()
        .map(|(left, right)| {
            ProjectedLaw::from_observation(ProjectedObservation::new(left, right).unwrap()).unwrap()
        })
        .collect::<Vec<_>>();
    let rows = (0..laws.len() as u32).collect::<Vec<_>>();
    (laws, rows, 0.9424169666380956, 1.0, 2.999999999999858)
}
