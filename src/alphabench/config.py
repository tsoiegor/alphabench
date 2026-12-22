"""Declarative settings. Importing configuration never initializes a GPU."""

import re
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

HG38_URL = "https://hgdownload.soe.ucsc.edu/goldenPath/hg38/bigZips/hg38.fa.gz"


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ReferenceConfig(Settings):
    url: str = HG38_URL
    checksum: str | None = None
    fasta_path: Path | None = None


class AnnotationConfig(Settings):
    gtf: str
    splice_site_starts: str
    splice_site_ends: str


def default_annotations() -> dict[str, AnnotationConfig]:
    base = "https://storage.googleapis.com/alphagenome/reference/gencode"
    organisms = {"homo_sapiens": ("hg38", "v46"), "mus_musculus": ("mm10", "vM23")}
    return {
        organism: AnnotationConfig(
            gtf=f"{base}/{assembly}/gencode.{version}.annotation.gtf.gz.feather",
            splice_site_starts=f"{base}/{assembly}/gencode.{version}.splice_sites_starts.feather",
            splice_site_ends=f"{base}/{assembly}/gencode.{version}.splice_sites_ends.feather",
        )
        for organism, (assembly, version) in organisms.items()
    }


class ModelConfig(Settings):
    backend: Literal["alphagenome_local", "alphagenome_api", "alphagenome2_api"] = (
        "alphagenome_local"
    )
    source: Literal["huggingface", "kaggle"] = "huggingface"
    checkpoint: str = "fold_1"
    api_timeout: float = Field(default=30, gt=0, allow_inf_nan=False)
    api_requests_per_second: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    references: dict[Literal["homo_sapiens", "mus_musculus"], str] = Field(
        default_factory=lambda: {"homo_sapiens": "hg38"}
    )
    annotations: dict[Literal["homo_sapiens", "mus_musculus"], AnnotationConfig] = Field(
        default_factory=default_annotations
    )

    @property
    def hosted(self) -> bool:
        return self.backend != "alphagenome_local"

    @model_validator(mode="after")
    def validate_annotations(self):
        self.checkpoint = self.checkpoint.lower()
        if self.hosted:
            versions = {"all_folds", "fold_1"}
            if self.backend == "alphagenome_api":
                versions.update({"fold_0", "fold_2", "fold_3"})
            if self.checkpoint not in versions:
                raise ValueError(f"{self.backend} does not support checkpoint {self.checkpoint!r}")
            return self
        missing = set(self.references) - set(self.annotations)
        if missing:
            raise ValueError(f"Missing model annotation settings for: {sorted(missing)}")
        return self


class ExecutionConfig(Settings):
    mode: Literal["sequential", "parallel", "auto"] = "sequential"
    devices: Literal["auto"] | list[int] = "auto"

    @model_validator(mode="after")
    def validate_devices(self):
        if isinstance(self.devices, list):
            if not self.devices or any(device < 0 for device in self.devices):
                raise ValueError("devices must contain nonnegative visible GPU indices")
            if len(set(self.devices)) != len(self.devices):
                raise ValueError("devices must not contain duplicates")
        return self


class BenchmarkSpec(Settings):
    type: str
    enabled: bool = True
    config: dict = Field(default_factory=dict)


class SuiteConfig(Settings):
    data_dir: Path = Path("data")
    output_dir: Path = Path("results")
    references: dict[str, ReferenceConfig] = Field(
        default_factory=lambda: {"hg38": ReferenceConfig()}
    )
    model: ModelConfig = Field(default_factory=ModelConfig)
    execution: ExecutionConfig = Field(default_factory=ExecutionConfig)
    benchmarks: dict[str, BenchmarkSpec]

    @model_validator(mode="after")
    def validate_names(self):
        for name in [*self.references, *self.benchmarks]:
            if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
                raise ValueError(
                    f"Invalid resource/benchmark ID: {name!r}; use letters, digits, _ or -"
                )
        for reference in self.model.references.values():
            if reference not in self.references:
                raise ValueError(f"Unknown model reference: {reference!r}")
        return self


class _UniqueKeyLoader(yaml.SafeLoader):
    """Reject duplicate YAML keys instead of silently replacing an entry."""


def _construct_mapping(loader, node, deep=False):
    result = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in result:
            raise ValueError(f"Duplicate YAML key: {key!r}")
        result[key] = loader.construct_object(value_node, deep=deep)
    return result


_UniqueKeyLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct_mapping)


def load_config(path: Path) -> SuiteConfig:
    path = path.resolve()
    config = SuiteConfig.model_validate(
        yaml.load(path.read_text(encoding="utf-8"), Loader=_UniqueKeyLoader)
    )

    def resolve(value: Path) -> Path:
        return (path.parent / value.expanduser()).resolve()

    config.data_dir = resolve(config.data_dir)
    config.output_dir = resolve(config.output_dir)
    for reference in config.references.values():
        if reference.fasta_path is not None:
            reference.fasta_path = resolve(reference.fasta_path)
    return config
