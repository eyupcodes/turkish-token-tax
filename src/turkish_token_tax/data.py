"""Verified downloads and aligned corpus loading; never extract archives to disk."""

import hashlib
import json
import os
import tarfile
import tempfile
import urllib.request
import zlib
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

_T = TypeVar("_T")


def describe_validation_error(error: ValidationError, shown: int = 3) -> str:
    """One line for a schema error: the first few fields and what is wrong with them."""
    problems = []
    for item in error.errors()[:shown]:
        where = "".join(f"[{p}]" if isinstance(p, int) else f".{p}" for p in item["loc"])
        problems.append(f"{where.lstrip('.') or 'value'}: {item['msg']}")
    hidden = error.error_count() - shown
    return "; ".join(problems) + (f" (+{hidden} more)" if hidden > 0 else "")


def read_lock(path: Path, adapter: TypeAdapter[_T]) -> _T:
    """Parse a JSON lock file; every failure is a one-line ``ValueError`` naming the file."""
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except UnicodeDecodeError as error:
        raise ValueError(f"{path}: not valid UTF-8 ({error.reason})") from error
    except json.JSONDecodeError as error:
        raise ValueError(
            f"{path}: invalid JSON ({error.msg} at line {error.lineno} column {error.colno})"
        ) from error
    try:
        return adapter.validate_python(raw)
    except ValidationError as error:
        raise ValueError(f"{path}: {describe_validation_error(error)}") from error


class Artifact(BaseModel):
    model_config = ConfigDict(extra="forbid")
    url: str = Field(pattern=r"^https://")
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class Corpus(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str
    license: str = Field(min_length=1)
    source: str = Field(pattern=r"^https://")
    archive: Artifact
    tr_member: str
    en_member: str
    tr_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    en_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    pairs: int = Field(gt=0)


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def fetch(artifact: Artifact, cache: Path, offline: bool = False) -> Path:
    path = cache / artifact.sha256
    if path.exists():
        if digest(path.read_bytes()) != artifact.sha256:
            raise ValueError(f"Corrupt cache entry: {path.name}")
        return path
    if offline:
        raise FileNotFoundError(f"Missing offline cache entry: {path.name}")
    with urllib.request.urlopen(artifact.url, timeout=60) as response:
        data = response.read(100_000_001)
    if len(data) > 100_000_000 or digest(data) != artifact.sha256:
        raise ValueError(f"Download integrity check failed: {artifact.url}")
    cache.mkdir(parents=True, exist_ok=True)
    _write_atomic(path, data)
    return path


def _write_atomic(path: Path, data: bytes) -> None:
    """Never leave a partial file under the digest name."""
    handle, temporary = tempfile.mkstemp(dir=path.parent, prefix=".download-")
    try:
        with os.fdopen(handle, "wb") as stream:
            stream.write(data)
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def load_corpus(lock: Path, cache: Path, offline: bool = False) -> tuple[Corpus, list[dict]]:
    spec = Corpus.model_validate(json.loads(lock.read_text(encoding="utf-8")))
    archive = fetch(spec.archive, cache, offline)
    try:
        with tarfile.open(archive, mode="r:gz") as bundle:
            contents = []
            for member, expected in [
                (spec.tr_member, spec.tr_sha256),
                (spec.en_member, spec.en_sha256),
            ]:
                try:
                    stream = bundle.extractfile(member)
                except KeyError:
                    raise ValueError(f"Not a corpus file: {member}") from None
                if stream is None:
                    raise ValueError(f"Not a corpus file: {member}")
                data = stream.read()
                if digest(data) != expected:
                    raise ValueError(f"Corpus member integrity check failed: {member}")
                lines = data.decode("utf-8").splitlines()
                if len(lines) != spec.pairs or any(not line.strip() for line in lines):
                    raise ValueError(f"Empty or misaligned corpus: {member}")
                contents.append(lines)
    except (tarfile.TarError, EOFError, zlib.error) as error:
        raise ValueError(f"Corpus archive is not a readable tar.gz: {error}") from error
    pairs = [
        {"id": str(i + 1), "tr": tr, "en": en}
        for i, (tr, en) in enumerate(zip(*contents, strict=True))
    ]
    return spec, pairs
