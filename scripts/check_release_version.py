"""Check that manifests and distribution metadata match a release tag."""

import sys
import tarfile
import tomllib
from email import message_from_bytes
from pathlib import Path
from zipfile import ZipFile


def distribution_version(path):
    if path.suffix == ".toml":
        manifest = tomllib.loads(path.read_text(encoding="utf-8"))
        return (manifest.get("project") or manifest["package"])["version"]
    if path.suffix == ".whl":
        with ZipFile(path) as wheel:
            (metadata,) = (name for name in wheel.namelist() if name.endswith(".dist-info/METADATA"))
            return message_from_bytes(wheel.read(metadata))["Version"]
    with tarfile.open(path, "r:gz") as sdist:
        (metadata,) = (
            member for member in sdist.getmembers()
            if member.name.count("/") == 1 and member.name.endswith("/PKG-INFO")
        )
        with sdist.extractfile(metadata) as stream:
            return message_from_bytes(stream.read())["Version"]


if __name__ == "__main__":
    expected, *paths = sys.argv[1:]
    for filename in paths:
        path = Path(filename)
        version = distribution_version(path)
        if path.suffix != ".toml":
            from packaging.version import Version

            matches = Version(version) == Version(expected)
        else:
            matches = version == expected
        if not matches:
            sys.exit(f"{filename}: release tag expects {expected}, found {version}")
