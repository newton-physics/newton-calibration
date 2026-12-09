# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

import hashlib
import io
import os
import unittest
from unittest import mock
from urllib.error import HTTPError

from newton_calibration.sources import FileSourceHuggingFace, FileSourceLocal, file_sha256
from newton_calibration.tests.unittest_utils import TempPathTestCase

COMMIT = "0123456789abcdef0123456789abcdef01234567"


class TestFileSources(TempPathTestCase):
    def setUp(self):
        super().setUp()
        self.root = self.tmp_path / "repo"
        (self.root / "data").mkdir(parents=True)
        self.file = self.root / "data" / "a.bin"
        self.file.write_bytes(b"recorded")
        self.digest = hashlib.sha256(b"recorded").hexdigest()

    def test_local_source_returns_files_that_match_their_declared_digest(self):
        """Fetch declared files in order and reject changed contents."""
        source = FileSourceLocal(self.root)
        self.assertEqual(file_sha256(self.file), self.digest)
        self.assertEqual(source.fetch_all({"data/a.bin": self.digest}), {"data/a.bin": self.file.resolve()})
        self.file.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "differs from the declared"):
            source.fetch("data/a.bin", self.digest)
        self.assertEqual(source.provenance, {"provider": "local"})

    def test_fetched_paths_keep_their_names_through_symlinks(self):
        """Return the declared path, not a symlink target, so file extensions survive.

        The Hugging Face cache stores snapshot files as symlinks to extensionless blobs;
        readers such as OpenUSD choose the file format from the extension.
        """
        blob = self.tmp_path / "blobs" / "0123"
        blob.parent.mkdir()
        blob.write_bytes(b"recorded")
        link = self.root / "robot.usda"
        link.symlink_to(blob)
        path = FileSourceLocal(self.root).fetch("robot.usda", self.digest)
        self.assertEqual(path.name, "robot.usda")
        self.assertEqual(path, link.absolute())

    def test_digest_and_path_must_be_declared_and_inside_the_root(self):
        """Require a full digest and keep relative paths under the root."""
        source = FileSourceLocal(self.root)
        for digest in ("", self.digest[:20], self.digest.upper(), 0):
            with self.subTest(digest=digest), self.assertRaisesRegex(ValueError, "sha256"):
                source.fetch("data/a.bin", digest)
        with self.assertRaisesRegex(ValueError, "leaves the source root"):
            source.locate("../outside.bin")
        with self.assertRaisesRegex(ValueError, "leaves the source root"):
            source.fetch("../outside.bin")

    def test_files_without_a_declared_digest_are_used_as_located(self):
        """Skip the check when no digest is declared, for single files and lists of paths."""
        source = FileSourceLocal(self.root)
        self.file.write_bytes(b"user recording")
        self.assertEqual(source.fetch("data/a.bin"), self.file.resolve())
        self.assertEqual(source.fetch("data/a.bin", None), self.file.resolve())
        self.assertEqual(source.fetch_all(["data/a.bin"]), {"data/a.bin": self.file.resolve()})
        self.assertEqual(source.fetch_all({"data/a.bin": None}), {"data/a.bin": self.file.resolve()})
        with self.assertRaisesRegex(ValueError, "differs from the declared"):
            source.fetch_all({"data/a.bin": self.digest})
        with self.assertRaisesRegex(TypeError, "single path"):
            source.fetch_all("data/a.bin")

    def _hugging_face_source(self, responses):
        """Return a source that caches under the test directory and the requests it sends."""
        requests = []

        def urlopen(request, timeout):
            requests.append(request)
            response = responses.pop(0)
            if isinstance(response, Exception):
                raise response
            return io.BytesIO(response)

        patcher = mock.patch("newton_calibration._src.sources.urlopen", urlopen)
        patcher.start()
        self.addCleanup(patcher.stop)
        return FileSourceHuggingFace("organization/name", COMMIT, cache_dir=self.tmp_path / "cache"), requests

    def test_hugging_face_source_downloads_the_pinned_commit_once(self):
        """Download from the pinned commit, check the digest, then reuse the cached file."""
        source, requests = self._hugging_face_source([b"recorded"])
        with mock.patch.dict(os.environ, {"HF_TOKEN": ""}):
            path = source.fetch("data/a b.bin", self.digest)
            self.assertEqual(source.fetch("data/a b.bin", self.digest), path)
        self.assertEqual(path.read_bytes(), b"recorded")
        self.assertEqual(path.name, "a b.bin")
        self.assertEqual(
            [request.full_url for request in requests],
            [f"https://huggingface.co/datasets/organization/name/resolve/{COMMIT}/data/a%20b.bin"],
        )
        self.assertFalse(requests[0].has_header("Authorization"))
        self.assertEqual(
            source.provenance,
            {"provider": "huggingface", "repo_id": "organization/name", "repo_type": "dataset", "revision": COMMIT},
        )

    def test_hugging_face_source_sends_the_token_and_url_of_each_repo_type(self):
        """Address model and space repositories by their URL prefix and authenticate with HF_TOKEN."""
        for repo_type, prefix in (("model", ""), ("space", "spaces/")):
            with self.subTest(repo_type=repo_type):
                requests = []

                def urlopen(request, timeout, requests=requests):
                    requests.append(request)
                    return io.BytesIO(b"recorded")

                source = FileSourceHuggingFace(
                    "organization/name", COMMIT, repo_type=repo_type, cache_dir=self.tmp_path / repo_type
                )
                with (
                    mock.patch("newton_calibration._src.sources.urlopen", urlopen),
                    mock.patch.dict(os.environ, {"HF_TOKEN": "secret"}),
                ):
                    source.fetch("a.bin")
                self.assertEqual(
                    requests[0].full_url, f"https://huggingface.co/{prefix}organization/name/resolve/{COMMIT}/a.bin"
                )
                self.assertEqual(requests[0].get_header("Authorization"), "Bearer secret")

    def test_failed_download_leaves_no_partial_file(self):
        """Report HTTP errors, keep no partial file, and check downloads against the digest."""
        error = HTTPError("url", 404, "Not Found", {}, None)
        source, _ = self._hugging_face_source([error, b"changed"])
        with self.assertRaisesRegex(OSError, "data/a.bin: download .* failed with HTTP 404"):
            source.fetch("data/a.bin", self.digest)
        self.assertEqual([path for path in (self.tmp_path / "cache").rglob("*") if path.is_file()], [])
        with self.assertRaisesRegex(ValueError, "differs from the declared"):
            source.fetch("data/a.bin", self.digest)
        with self.assertRaisesRegex(ValueError, "leaves the source root"):
            source.fetch("../outside.bin")

    def test_hugging_face_source_requires_an_immutable_revision(self):
        """Reject branch names, short hashes, unknown repository types and empty IDs."""
        for revision in ("main", COMMIT[:12], COMMIT.upper()):
            with self.subTest(revision=revision), self.assertRaisesRegex(ValueError, "commit hash"):
                FileSourceHuggingFace("organization/name", revision)
        with self.assertRaisesRegex(ValueError, "repo_type"):
            FileSourceHuggingFace("organization/name", COMMIT, repo_type="bucket")
        with self.assertRaisesRegex(ValueError, "repo_id"):
            FileSourceHuggingFace("", COMMIT)


if __name__ == "__main__":
    unittest.main()
