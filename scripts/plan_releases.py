"""Compare package manifest versions at two commits."""

import argparse
import re
import subprocess
import tomllib

from packaging.version import Version
from semver import Version as RustVersion

PACKAGES = {
    "estimators": ("estimators-v", "crates/estimators/Cargo.toml"),
    "rust": ("partition_tree-v", "crates/partition_tree/Cargo.toml"),
    "native": ("pyo3-v", "pyo3_partition_tree/Cargo.toml", "pyo3_partition_tree/pyproject.toml"),
    "python": ("partition_tree-py-v", "partition_tree/pyproject.toml"),
}


def git(*args):
    return subprocess.check_output(["git", *args], text=True).strip()


def manifest_version(commit, path):
    manifest = tomllib.loads(git("show", f"{commit}:{path}"))
    return (manifest.get("project") or manifest["package"])["version"]


def release_plan(before, source):
    releases = {}
    for package, (prefix, *paths) in PACKAGES.items():
        previous = {manifest_version(before, path) for path in paths}
        current = {manifest_version(source, path) for path in paths}
        if len(previous) != 1 or len(current) != 1:
            raise ValueError(f"{package}: the package manifests must agree on their version")
        old, = previous
        new, = current
        if old == new:
            continue
        version = Version if package == "python" else RustVersion.parse
        if version(new) <= version(old):
            raise ValueError(f"{package}: version must increase ({old} -> {new})")
        if package == "native":
            Version(new)
        tag = prefix + new
        subprocess.run(["git", "check-ref-format", f"refs/tags/{tag}"], check=True)
        if git("tag", "--list", tag) and git("rev-parse", f"refs/tags/{tag}^{{commit}}") != source:
            raise ValueError(f"{tag} already points at a different commit")
        releases[package] = new
    return releases


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before")
    parser.add_argument("source")
    args = parser.parse_args()
    for commit in (args.before, args.source):
        if not re.fullmatch(r"[0-9a-f]{40}", commit):
            parser.error("expected full Git commit SHAs")
    subprocess.run(["git", "merge-base", "--is-ancestor", args.before, args.source], check=True)
    subprocess.run(["git", "merge-base", "--is-ancestor", args.source, "origin/main"], check=True)
    releases = release_plan(args.before, args.source)
    for package in PACKAGES:
        print(f"{package}={releases.get(package, '')}")
    if "python" in releases:
        version = Version(releases["python"])
        if version.is_prerelease:
            print("python_prerelease=true")
