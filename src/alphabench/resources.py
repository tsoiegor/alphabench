"""Reusable downloads and reference preparation, independent of model loading."""

import gzip
import hashlib
import shutil
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

from filelock import FileLock

from alphabench.config import ReferenceConfig
from alphabench.io import file_state, read_json, write_json


@dataclass
class DataStatus:
    problems: list[str] = field(default_factory=list)

    @property
    def ready(self) -> bool:
        return not self.problems

    def require(self) -> None:
        if not self.ready:
            raise ValueError("\n".join(self.problems))

    @classmethod
    def combine(cls, *statuses: "DataStatus") -> "DataStatus":
        return cls([problem for status in statuses for problem in status.problems])


@dataclass
class Download:
    path: Path
    url: str
    checksum: str | None = None

    @property
    def manifest_path(self) -> Path:
        return self.path.with_name(self.path.name + ".download.json")

    def check_downloaded(self) -> DataStatus:
        try:
            manifest = read_json(self.manifest_path)
            valid = (
                self.path.stat().st_size > 0
                and manifest["file"] == file_state(self.path)
                and manifest["url"] == self.url
                and manifest["checksum"] == self.checksum
            )
            if valid:
                return DataStatus()
        except (OSError, ValueError, KeyError, TypeError):
            pass
        return DataStatus([f"Missing, changed or unverified download: {self.path}"])

    def download(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with FileLock(str(self.path) + ".lock"):
            self._download_locked()

    def _download_locked(self) -> None:
        if self.check_downloaded().ready:
            print(f"Using {self.path}", flush=True)
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_name(self.path.name + ".part")
        sha256 = hashlib.sha256()
        expected = None
        if self.checksum:
            algorithm, expected = self.checksum.split(":", 1)
            verifier = hashlib.new(algorithm)
        else:
            verifier = None
        print(f"Downloading {self.url} -> {self.path}", flush=True)
        request = urllib.request.Request(self.url, headers={"User-Agent": "alphabench/0.1"})
        with (
            urllib.request.urlopen(request, timeout=60) as response,
            temporary.open("wb") as output,
        ):
            while chunk := response.read(1024 * 1024):
                output.write(chunk)
                sha256.update(chunk)
                if verifier is not None:
                    verifier.update(chunk)
            content_length = response.headers.get("Content-Length")
        if temporary.stat().st_size == 0:
            raise ValueError(f"Empty download: {self.url}")
        if content_length is not None and temporary.stat().st_size != int(content_length):
            raise ValueError(f"Incomplete download: {self.url}")
        if verifier is not None and verifier.hexdigest().lower() != expected.lower():
            raise ValueError(f"Checksum mismatch for {self.path}; remove {temporary} and retry")
        temporary.replace(self.path)
        write_json(
            self.manifest_path,
            {
                "url": self.url,
                "checksum": self.checksum,
                "sha256": sha256.hexdigest(),
                "file": file_state(self.path),
            },
        )


class Reference:
    def __init__(self, name: str, config: ReferenceConfig, data_dir: Path):
        self.config = config
        self.root = data_dir / "references" / name
        self.fasta_path = config.fasta_path or self.root / f"{name}.fa"
        self.index_path = Path(str(self.fasta_path) + ".fai")
        self.raw = Download(self.root / f"{name}.fa.gz", config.url, config.checksum)
        self.manifest_path = self.root / "processed.json"

    def check_downloaded(self) -> DataStatus:
        if self.config.fasta_path is not None:
            if self.fasta_path.is_file() and self.fasta_path.stat().st_size > 0:
                return DataStatus()
            return DataStatus([f"Missing supplied FASTA: {self.fasta_path}"])
        return self.raw.check_downloaded()

    def download(self) -> None:
        if self.config.fasta_path is not None:
            self.check_downloaded().require()
        else:
            self.raw.download()

    def state(self) -> dict:
        return {"fasta": file_state(self.fasta_path), "index": file_state(self.index_path)}

    def check_processed(self) -> DataStatus:
        try:
            if self.fasta_path.stat().st_size <= 0 or self.index_path.stat().st_size <= 0:
                raise ValueError("Empty reference file")
            if self.index_path.stat().st_mtime_ns < self.fasta_path.stat().st_mtime_ns:
                raise ValueError("Stale FASTA index")
            if self.config.fasta_path is None:
                self.raw.check_downloaded().require()
                manifest = read_json(self.manifest_path)
                if manifest != {"raw": file_state(self.raw.path), **self.state()}:
                    raise ValueError("Stale processed reference")
            return DataStatus()
        except (OSError, ValueError, KeyError, TypeError):
            return DataStatus([f"Missing or stale FASTA/index: {self.fasta_path}"])

    def process(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        with FileLock(str(self.root / ".process.lock")):
            self._process_locked()

    def _process_locked(self) -> None:
        if self.check_processed().ready:
            print(f"Using prepared reference {self.fasta_path}", flush=True)
            return
        self.check_downloaded().require()
        if self.config.fasta_path is None:
            temporary = self.fasta_path.with_name(self.fasta_path.name + ".part")
            print(f"Decompressing {self.raw.path}", flush=True)
            with gzip.open(self.raw.path, "rb") as source, temporary.open("wb") as output:
                shutil.copyfileobj(source, output, length=1024 * 1024)
            temporary.replace(self.fasta_path)
        print(f"Indexing {self.fasta_path}", flush=True)
        from pyfaidx import Faidx

        self.index_path.unlink(missing_ok=True)
        index = Faidx(str(self.fasta_path), rebuild=True)
        index.close()
        if self.config.fasta_path is None:
            write_json(self.manifest_path, {"raw": file_state(self.raw.path), **self.state()})
        self.check_processed().require()


def make_references(config) -> dict[str, Reference]:
    return {
        name: Reference(name, settings, config.data_dir)
        for name, settings in config.references.items()
    }
