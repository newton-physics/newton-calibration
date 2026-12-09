# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Source files from a local directory or a pinned Hugging Face repository, optionally sha256-checked."""

from __future__ import annotations

import hashlib
import os
import re
import shutil
from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import Request, urlopen

_COMMIT = re.compile(r"[0-9a-f]{40}")
_SHA256 = re.compile(r"[0-9a-f]{64}")
# Path prefix of each repository type in Hub URLs.
_URL_PREFIX = {"dataset": "datasets/", "model": "", "space": "spaces/"}


def file_sha256(path: str | Path) -> str:
    """Return the hexadecimal SHA-256 digest of a file's contents."""
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


class FileSource(ABC):
    """Locates source files by relative path and checks each against a SHA-256 when declared.

    Subclasses locate files; :meth:`fetch` verifies them. A declared digest makes a run
    read exactly the recorded bytes; without one, the file is used as located. Record
    :func:`file_sha256` of undeclared files in the evidence sources to keep provenance.
    """

    @abstractmethod
    def locate(self, relative: str) -> Path:
        """Return a local path for ``relative`` without checking its contents."""

    @property
    @abstractmethod
    def provenance(self) -> dict:
        """Where the files come from, suitable for :class:`~newton_calibration.Evidence` ``sources``."""

    def fetch(self, relative: str, sha256: str | None = None) -> Path:
        """Return the local path of ``relative``, after checking its SHA-256 if declared.

        Raises:
            ValueError: If ``sha256`` is given but is not a lowercase 64-digit hexadecimal
                digest, or the file's digest differs from it.
        """
        if sha256 is None:
            return self.locate(relative)
        if not isinstance(sha256, str) or not _SHA256.fullmatch(sha256):
            raise ValueError(f"{relative}: declare a lowercase hexadecimal sha256, got {sha256!r}")
        path = self.locate(relative)
        if (actual := file_sha256(path)) != sha256:
            raise ValueError(f"{relative}: sha256 {actual} differs from the declared {sha256}")
        return path

    def fetch_all(self, files: Mapping[str, str | None] | Iterable[str]) -> dict[str, Path]:
        """Fetch every ``{relative path: sha256 or None}`` entry or listed path, preserving order."""
        if isinstance(files, str):
            raise TypeError("files must be a mapping or a collection of paths, not a single path")
        if not isinstance(files, Mapping):
            files = dict.fromkeys(files)
        return {relative: self.fetch(relative, sha256) for relative, sha256 in files.items()}


class FileSourceLocal(FileSource):
    """Files under a local directory, for example an offline copy of a repository."""

    def __init__(self, root: str | Path):
        self.root = Path(os.path.abspath(Path(root).expanduser()))

    def locate(self, relative: str) -> Path:
        # Normalize without following symlinks: cached files are often links to
        # extensionless blobs, and readers pick the format from the declared name.
        path = Path(os.path.normpath(self.root / relative))
        if not path.is_relative_to(self.root):
            raise ValueError(f"{relative}: path leaves the source root")
        return path

    @property
    def provenance(self) -> dict:
        return {"provider": "local"}


class FileSourceHuggingFace(FileSource):
    """Files from a Hugging Face Hub repository at a pinned commit.

    Each file is downloaded over HTTPS from the Hub's ``resolve`` endpoint at ``revision``
    and kept in ``cache_dir``. A commit fixes the contents of every file, so a cached file
    is reused without contacting the Hub. Set the ``HF_TOKEN`` environment variable to
    read gated or private repositories.

    Args:
        repo_id: Repository ID, for example ``"organization/name"``.
        revision: Full 40-digit commit hash; branch and tag names are rejected because
            they can move.
        repo_type: ``"dataset"``, ``"model"`` or ``"space"``.
        cache_dir: Directory for downloaded files; defaults to
            ``~/.cache/newton-calibration/huggingface``.
    """

    endpoint = "https://huggingface.co"

    def __init__(
        self,
        repo_id: str,
        revision: str,
        *,
        repo_type: str = "dataset",
        cache_dir: str | Path | None = None,
    ):
        if not isinstance(repo_id, str) or not repo_id:
            raise ValueError("repo_id must be a nonempty string")
        if not isinstance(revision, str) or not _COMMIT.fullmatch(revision):
            raise ValueError(f"revision must be a full 40-digit commit hash, got {revision!r}")
        if repo_type not in _URL_PREFIX:
            raise ValueError(f"unsupported repo_type {repo_type!r}")
        self.repo_id = repo_id
        self.revision = revision
        self.repo_type = repo_type
        if cache_dir is None:
            cache_dir = Path.home() / ".cache" / "newton-calibration" / "huggingface"
        self.cache_dir = Path(cache_dir).expanduser()

    def locate(self, relative: str) -> Path:
        root = FileSourceLocal(self.cache_dir / f"{self.repo_type}s" / self.repo_id / self.revision)
        path = root.locate(relative)
        if path.is_file():
            return path
        url = f"{self.endpoint}/{_URL_PREFIX[self.repo_type]}{self.repo_id}/resolve/{self.revision}/{quote(relative)}"
        request = Request(url, headers={"User-Agent": "newton-calibration"})
        if token := os.environ.get("HF_TOKEN"):
            request.add_header("Authorization", f"Bearer {token}")
        path.parent.mkdir(parents=True, exist_ok=True)
        # Download next to the target and rename, so an interrupted download leaves no file.
        partial = path.with_name(f".{path.name}.{os.getpid()}.part")
        try:
            with urlopen(request, timeout=60) as response, open(partial, "wb") as stream:
                shutil.copyfileobj(response, stream, 1 << 20)
            os.replace(partial, path)
        except HTTPError as error:
            raise OSError(f"{relative}: download from {url} failed with HTTP {error.code}") from error
        finally:
            partial.unlink(missing_ok=True)
        return path

    @property
    def provenance(self) -> dict:
        return {
            "provider": "huggingface",
            "repo_id": self.repo_id,
            "repo_type": self.repo_type,
            "revision": self.revision,
        }
