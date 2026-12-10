import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.plan_releases import PACKAGES, release_plan
from scripts.publish_rust_crate import publish


class ReleasePlanTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(self.directory.name)
        self.git("init", "-q")
        self.git("config", "user.name", "Release test")
        self.git("config", "user.email", "release@example.invalid")
        for _, *paths in PACKAGES.values():
            for path in paths:
                self.manifest(path, "0.1.0")
        self.baseline = self.commit()

    def git(self, *args):
        return subprocess.check_output(["git", *args], text=True).strip()

    def manifest(self, path, version):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        table = "project" if path.name == "pyproject.toml" else "package"
        path.write_text(f'[{table}]\nversion = "{version}"\n')

    def commit(self):
        self.git("add", ".")
        self.git("commit", "-qm", "Update manifests")
        return self.git("rev-parse", "HEAD")

    def test_no_change_or_unrelated_manifest_edit(self):
        path = Path("partition_tree/pyproject.toml")
        path.write_text(path.read_text() + 'name = "partition_tree"\n')
        self.assertEqual(release_plan(self.baseline, self.commit()), {})

    def test_single_and_coordinated_bumps(self):
        self.manifest("partition_tree/pyproject.toml", "0.1.1")
        self.assertEqual(release_plan(self.baseline, self.commit()), {"python": "0.1.1"})
        for _, *paths in PACKAGES.values():
            for path in paths:
                self.manifest(path, "0.2.0")
        self.assertEqual(
            list(release_plan(self.baseline, self.commit()).items()),
            [(name, "0.2.0") for name in PACKAGES],
        )

    def test_mismatched_native_versions_fail(self):
        self.manifest("pyo3_partition_tree/Cargo.toml", "0.1.1")
        with self.assertRaisesRegex(ValueError, "must agree"):
            release_plan(self.baseline, self.commit())

    def test_downgrade_fails(self):
        self.manifest("crates/partition_tree/Cargo.toml", "0.0.9")
        with self.assertRaisesRegex(ValueError, "must increase"):
            release_plan(self.baseline, self.commit())

    def test_retry_allows_existing_tag_at_same_commit(self):
        self.manifest("partition_tree/pyproject.toml", "0.1.1")
        release = self.commit()
        self.git("tag", "-am", "Release tag", "partition_tree-py-v0.1.1", release)
        self.assertEqual(release_plan(self.baseline, release), {"python": "0.1.1"})
        self.manifest("crates/partition_tree/Cargo.toml", "0.1.1")
        with self.assertRaisesRegex(ValueError, "different commit"):
            release_plan(self.baseline, self.commit())


class RustPublicationTest(unittest.TestCase):
    @patch("scripts.publish_rust_crate.subprocess.run")
    @patch("scripts.publish_rust_crate.published_commit")
    def test_already_published_crate_can_resume(self, published_commit, run):
        published_commit.return_value = "source"
        publish("partition_tree", "0.1.0", "source")
        run.assert_not_called()

    @patch("scripts.publish_rust_crate.subprocess.run")
    @patch("scripts.publish_rust_crate.published_commit")
    def test_published_from_another_commit_is_rejected(self, published_commit, run):
        published_commit.return_value = "other"
        with self.assertRaisesRegex(ValueError, "already published from other"):
            publish("partition_tree", "0.1.0", "source")
        run.assert_not_called()

    @patch("scripts.publish_rust_crate.subprocess.run")
    @patch("scripts.publish_rust_crate.published_commit", side_effect=[None, "source"])
    def test_new_crate_must_be_visible_before_success(self, published_commit, run):
        publish("partition_tree", "0.1.0", "source")
        run.assert_called_once_with(
            ["cargo", "publish", "--locked", "-p", "partition_tree"], check=True
        )
        self.assertEqual(published_commit.call_count, 2)
