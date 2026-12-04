// Run with:
// rustc --edition=2024 scripts/reproduce_flow_cdf_roundoff.rs -o /tmp/flow-cdf-roundoff
// /tmp/flow-cdf-roundoff
// Reduced from balanced_ensemble_maps_match_all_member_oracle, member 3.
#[allow(dead_code)]
#[path = "../crates/partition_tree/src/flow/transport.rs"]
mod transport;

use transport::PiecewiseLinearMap;

fn main() {
    let inner = PiecewiseLinearMap {
        knots_x: vec![0.0, 0.0250000000005, 0.1, 1.0],
        knots_y: vec![0.0, 0.047008196722725736, 0.12409836065670521, 1.0],
    };
    let outer = PiecewiseLinearMap {
        knots_x: vec![0.0, 0.4879629629631903, 0.48796296296319036, 1.0],
        knots_y: vec![0.0, 0.596441330711549, 0.6123705342513199, 1.0],
    };
    for &cut in outer.interior_knots() {
        println!("cut {cut:?} pulls back to {:?}", inner.invert(cut));
    }
    let composed = outer.compose(&inner).eval(0.4);
    let direct = outer.eval(inner.eval(0.4));
    let difference = (composed - direct).abs();
    println!("x=0.4: composed={composed}, direct={direct}, difference={difference}");
    assert!(difference <= 1e-12, "composition lost a narrow interval");
}
