#!/usr/bin/env python3
"""Exact rational reference for the near-boundary composition test in transport.rs.

Regenerate the embedded probe/golden arrays with

    python3 crates/partition_tree/src/flow/compose_reference.py

and paste the printed block over `COMPOSITION_PROBES` / `COMPOSITION_GOLDEN` in
the `transport.rs` test module. Composition is exact: the rational output of the
inner map is fed into the outer map without rounding.
"""
import math
from fractions import Fraction

INNER_X = [
    0.0, 0.11550208211515305, 0.11754902195800787,
    0.11779783696683752, 0.23287619449660085,
    0.7606723017921792, 0.7608424635978611,
    0.8781325622065684, 0.878339142463897,
    0.8821431831221553, 0.8822202336164207, 1.0,
]
INNER_Y = [
    0.0, 0.11719782089715361, 0.11930584481024142,
    0.1195627737908402, 0.23618677895272538,
    0.7642921151817275, 0.7644628532373835,
    0.8825057072555911, 0.8827125570972366,
    0.8865022670575978, 0.886576691807543, 1.0,
]
OUTER_X = [
    0.0, 0.11767766955205429, 0.11841744361884468,
    0.7642921151817273, 0.7642921151817275,
    0.8817482149930015, 0.8820890577513116, 1.0,
]
OUTER_Y = [
    0.0, 0.11720080111877092, 0.11793974316609465,
    0.7645221022307852, 0.7645221022307854,
    0.8826266591913594, 0.8829673527887895, 1.0,
]


def interpolate(value, xs, ys):
    """Exact piecewise-linear evaluation at a rational `value` in [xs[0], xs[-1]]."""
    for i in range(len(xs) - 1):
        if xs[i] <= value <= xs[i + 1]:
            a0, a1, b0, b1 = map(Fraction, (xs[i], xs[i + 1], ys[i], ys[i + 1]))
            return b0 + (value - a0) * (b1 - b0) / (a1 - a0)
    raise ValueError(value)


def neighbors(x):
    return [math.nextafter(x, -math.inf), x, math.nextafter(x, math.inf)]


def main():
    preimages = [float(interpolate(Fraction(v), INNER_Y, INNER_X)) for v in OUTER_X]
    knots = sorted(set(INNER_X) | set(preimages))
    midpoints = [float((Fraction(a) + Fraction(b)) / 2) for a, b in zip(knots, knots[1:])]
    seeds = INNER_X + preimages + knots
    probes = sorted({p for x in seeds for p in neighbors(x) if 0.0 <= p <= 1.0} | set(midpoints))
    golden = [
        float(interpolate(interpolate(Fraction(p), INNER_X, INNER_Y), OUTER_X, OUTER_Y))
        for p in probes
    ]
    for name, values in (("COMPOSITION_PROBES", probes), ("COMPOSITION_GOLDEN", golden)):
        print(f"const {name}: [f64; {len(values)}] = [")
        for v in values:
            print(f"    {v!r},")
        print("];")


if __name__ == "__main__":
    main()
