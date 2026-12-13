"""Publish a crate or verify that the release commit already supplied it."""

import io
import json
import subprocess
import sys
import tarfile
import time
import tomllib
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen


def published_commit(crate, version):
    url = f"https://static.crates.io/crates/{crate}/{crate}-{version}.crate"
    request = Request(url, headers={"User-Agent": "partition-tree-release-ci"})
    try:
        with urlopen(request, timeout=30) as response:
            archive = response.read()
    except HTTPError as error:
        if error.code in (403, 404):
            return None
        raise
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as package:
        with package.extractfile(f"{crate}-{version}/.cargo_vcs_info.json") as metadata:
            return json.load(metadata)["git"]["sha1"]


def publish(crate, version, commit):
    published = published_commit(crate, version)
    if published == commit:
        print(f"{crate} {version} is already published from {commit}")
        return
    if published is not None:
        raise ValueError(f"{crate} {version} was already published from {published}")

    subprocess.run(["cargo", "publish", "--locked", "-p", crate], check=True)
    for attempt in range(6):
        published = published_commit(crate, version)
        if published == commit:
            return
        if published is not None:
            raise ValueError(f"{crate} {version} was published from {published}, expected {commit}")
        if attempt < 5:
            time.sleep(5)
    raise ValueError(f"{crate} {version} is not yet available on crates.io")


def require_published(manifests):
    for path in manifests:
        package = tomllib.loads(Path(path).read_text(encoding="utf-8"))["package"]
        crate, version = package["name"], package["version"]
        if published_commit(crate, version) is None:
            raise ValueError(f"{crate} {version} must be available on crates.io")


if __name__ == "__main__":
    try:
        if sys.argv[1] == "--require":
            require_published(sys.argv[2:])
        else:
            publish(*sys.argv[1:])
    except ValueError as error:
        sys.exit(str(error))
