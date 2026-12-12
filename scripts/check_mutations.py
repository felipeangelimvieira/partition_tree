"""Run curated behavioral faults and equivalent edits in a disposable source copy."""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

CORE = "crates/partition_tree/src/"
PYTHON = "partition_tree/src/partition_tree/"
CONDITIONAL = CORE + "predict/conditional.rs"
REFERENCE = CORE + "predict/marginal_reference.rs"
DISTRIBUTION = PYTHON + "skpro/distribution.py"

# Each edit has one exact anchor. Ambiguous or obsolete edits must be reviewed.
EDITS = {
    "mass-floor": (
        CORE + "split_result.rs",
        "left.w_xy < self.min_samples_xy || right.w_xy < self.min_samples_xy",
        "left.w_xy < self.min_samples_xy && right.w_xy < self.min_samples_xy",
    ),
    "training-weights": (
        CORE + "estimators/tree.rs",
        "NativeDataset::training(x, y, weights,",
        "NativeDataset::training(x, y, None,",
    ),
    "atom-cdf": (CONDITIONAL, "y.min(r.high)", "y.saturating_sub(1).min(r.high)"),
    "lattice-density": (
        CONDITIONAL,
        "law.pdf_at_row(&cols, row)",
        """law.pdf_at_row(&cols, row) * cols.iter().map(|c| match c.logical_dtype() {
            LogicalDType::QuantizedContinuous(spec) => spec.resolution(),
            _ => 1.0,
        }).product::<f64>()""",
    ),
    "mixture-quantile": (
        CORE + "predict/mixture.rs",
        "let quantiles = keys(&component_q)?;",
        """if !integer {
            let q = component_q.batch().column(0).as_any().downcast_ref::<Float64Array>().unwrap();
            let values: ArrayRef = Arc::new(Float64Array::from(self.average(q.values())));
            return PTFrame::from_columns([(field.name(), values)]).map_err(PredictError::InvalidInput);
        }
        let quantiles = keys(&component_q)?;""",
    ),
    "donor-match": (REFERENCE, "columns.iter().map(|array|", "columns.iter().take(1).map(|array|"),
    "joint-draw": (
        CORE + "predict/geometric/law.rs",
        "axes.iter().map(|axis| axis.sample(rng)).collect()",
        "(0..axes.len()).map(|i| choose(boxes, rng)[i].sample(rng)).collect()",
    ),
    "balancing-ratio": (
        CORE + "balancing/paired_prediction.rs",
        "weights.conditional_mass() / reference.mass",
        "reference.mass / weights.conditional_mass()",
    ),
    "flow-derivative": (
        CORE + "flow/predict.rs",
        "density[row] *= map.slope(u);",
        "density[row] = map.slope(u);",
    ),
    "validation-prefix": (CORE + "flow/validation.rs", "if loss < self.best_loss {", "if true {"),
    "integer-precision": (
        REFERENCE,
        "::<Int64Array>().unwrap().value(row) as i128",
        "::<Int64Array>().unwrap().value(row) as f64 as i128",
    ),
    "binding-cap": (
        "pyo3_partition_tree/src/lib.rs",
        "PartitionTree::new(\n            max_leaves,",
        "PartitionTree::new(\n            usize::MAX,",
    ),
    "class-columns": (
        PYTHON + "sklearn/partition_tree.py",
        "return self._predict_proba_frame(features, over=())",
        "return self._predict_proba_frame(features, over=())[:, ::-1]",
    ),
    "forecast-index": (
        DISTRIBUTION,
        "index=self.index.take(positions),",
        "index=pd.RangeIndex(len(positions)),",
    ),
    "checksum": (
        CORE + "artifact/codec.rs",
        "if crc32c::crc32c(stored_payload) != header.checksum {",
        "if false {",
    ),
    "control-rust": (
        CONDITIONAL,
        "for d in &mut result {\n            *d *= atom_volume;\n        }",
        "result.iter_mut().for_each(|d| *d *= atom_volume);",
    ),
    "control-python": (
        DISTRIBUTION,
        "index=self.index.take(positions),",
        "index=self.index[positions],",
    ),
}
SUITES = {
    "rust": ["cargo", "test", "--locked", "--release", "-p", "partition_tree", "--no-fail-fast"],
    **{
        root: [sys.executable, "-m", "pytest", "-q", "--tb=short", root]
        for root in ("pyo3_partition_tree/tests", "partition_tree/tests", "tests")
    },
}


def layers(path):
    if path.startswith(CORE):
        return list(SUITES)
    if path.startswith(PYTHON):
        return list(SUITES)[2:]
    return list(SUITES)[1:]


def edit(root, name):
    file, before, after = EDITS[name]
    path = root / file
    source = path.read_text()
    if source.count(before) != 1 or before == after:
        raise ValueError(f"{name}: expected one distinct edit in {file}")
    return path, source, source.replace(before, after)


def build(root, env):
    with tempfile.TemporaryDirectory() as dist:
        subprocess.run(
            ["maturin", "build", "--locked", "--release", "-i", sys.executable, "--out", dist],
            cwd=root / "pyo3_partition_tree",
            env=env,
            check=True,
        )
        with zipfile.ZipFile(next(Path(dist).glob("*.whl"))) as wheel:
            wheel.extractall(root / "wheel")
    return subprocess.check_output(
        [
            sys.executable,
            "-c",
            """
from pathlib import Path
import hashlib, partition_tree, pyo3_partition_tree.pyo3_partition_tree as native
path = Path(native.__file__).resolve()
assert path.is_relative_to(Path("wheel").resolve()), path
assert Path(partition_tree.__file__).resolve().is_relative_to(Path("partition_tree/src").resolve())
print(hashlib.sha256(path.read_bytes()).hexdigest())
""",
        ],
        cwd=root,
        env=env,
        text=True,
    ).strip()


def check(root, env, layer, log):
    command = SUITES[layer]
    with log.open("w") as stream:
        result = subprocess.run(
            command, cwd=root, env=env, check=False, stdout=stream, stderr=subprocess.STDOUT
        )
    if result.returncode == 0:
        return []
    if layer == "rust":
        failures = re.findall(r"^test (.+?) \.\.\. FAILED$", log.read_text(), re.MULTILINE)
    else:
        failures = re.findall(r"^FAILED (.+?)(?: - |$)", log.read_text(), re.MULTILINE)
    if not failures or result.returncode != (101 if layer == "rust" else 1):
        raise RuntimeError(f"unresolved test run, see {log}")
    return sorted(set(failures))


def run(root, names, report):
    env = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join(map(str, [root / "wheel", root / "partition_tree/src"])),
        CARGO_TARGET_DIR=str(root / "target"),
        PYTHONDONTWRITEBYTECODE="1",
    )
    baseline = build(root, env)
    needed = {layer for name in names for layer in layers(EDITS[name][0])}
    failed = []
    # Run adapter edits first so they all use the unchanged native wheel.
    for name in ["baseline", *sorted(names, key=lambda n: EDITS[n][0].endswith(".rs"))]:
        selected = needed
        digest = baseline
        if name != "baseline":
            path, original, changed = edit(root, name)
            selected = layers(EDITS[name][0])
            path.write_text(changed)
            if path.suffix == ".rs":
                digest = build(root, env)
        detected = False
        for layer in SUITES:
            if layer not in selected:
                continue
            start = time.monotonic()
            log = report / f"{name}-{layer.replace('/', '-')}.log"
            failures = check(root, env, layer, log)
            if failures:
                if name == "baseline":
                    raise RuntimeError(f"baseline failed, see {log}")
                if check(root, env, layer, log.with_suffix(".repeat.log")) != failures:
                    raise RuntimeError(f"inconsistent failures, see {log}")
                detected = True
            row = {
                "case": name,
                "layer": layer,
                "failures": failures,
                "native_sha256": digest,
                "outcome": "failed" if failures else "passed",
                "seconds": round(time.monotonic() - start, 3),
                "log": log.name,
            }
            print(json.dumps(row), flush=True)
            with (report / "results.jsonl").open("a") as out:
                print(json.dumps(row), file=out)
        if name != "baseline":
            path.write_text(original)
            expect_detection = not name.startswith("control-")
            if detected != expect_detection:
                failed.append(name)
    if failed:
        raise SystemExit(f"Unexpected mutation results for {failed}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs="*", help="case names, default all")
    parser.add_argument("--source", type=Path, default=Path.cwd())
    parser.add_argument("--report", type=Path, default=Path("target/mutations"))
    parser.add_argument("--validate", action="store_true", help="check edit anchors only")
    args = parser.parse_args()
    names = args.cases or list(EDITS)
    for name in names:
        if name not in EDITS:
            parser.error(f"unknown case {name}")
        edit(args.source, name)
    if args.validate:
        return
    args.report.mkdir(parents=True, exist_ok=True)
    (args.report / "results.jsonl").write_text("")
    manifest = {name: EDITS[name] for name in names}
    (args.report / "edits.json").write_text(json.dumps(manifest, indent=2))
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for directory in ("crates", "pyo3_partition_tree", "partition_tree", "tests"):
            shutil.copytree(
                args.source / directory,
                root / directory,
                ignore=shutil.ignore_patterns(
                    "target", "dist", "__pycache__", ".venv", "_site", ".pytest_cache"
                ),
            )
        for file in ("Cargo.toml", "Cargo.lock"):
            shutil.copy2(args.source / file, root)
        run(root, list(dict.fromkeys(names)), args.report)


if __name__ == "__main__":
    main()
