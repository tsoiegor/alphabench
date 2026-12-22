"""Common lifecycle; subclasses supply dataset preparation, prediction and metrics."""

import time
from abc import ABC, abstractmethod
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

from filelock import FileLock

from alphabench import __version__
from alphabench.config import ModelConfig, Settings
from alphabench.io import file_state, fingerprint, read_json, write_json, write_parquet
from alphabench.resources import DataStatus, Download, Reference


class Benchmark(ABC):
    config_class: type[Settings] = Settings
    data_version = 1

    def __init__(self, config: Settings, *, data_dir: Path, references: dict[str, Reference]):
        self.config = config
        self.data_dir = data_dir
        self.references = references

    @property
    def reference_names(self) -> list[str]:
        return []

    @property
    def downloads(self) -> list[Download]:
        return []

    @property
    @abstractmethod
    def prepared_path(self) -> Path:
        """Location of the prepared table for this benchmark configuration."""

    @property
    def processing_manifest_path(self) -> Path:
        return self.prepared_path.with_suffix(".json")

    def preparation_key(self) -> str:
        return fingerprint(
            {
                "benchmark_class": f"{type(self).__module__}:{type(self).__qualname__}",
                "data_version": self.data_version,
                "config": self.config.model_dump(mode="json"),
                "inputs": [file_state(item.path) for item in self.downloads],
                "references": {
                    name: self.references[name].state() for name in self.reference_names
                },
            }
        )

    def check_downloaded(self) -> DataStatus:
        return DataStatus.combine(
            *(item.check_downloaded() for item in self.downloads),
            *(self.references[name].check_downloaded() for name in self.reference_names),
        )

    def download(self) -> None:
        for name in self.reference_names:
            self.references[name].download()
        for item in self.downloads:
            item.download()

    def check_processed(self) -> DataStatus:
        references = DataStatus.combine(
            *(self.references[name].check_processed() for name in self.reference_names)
        )
        try:
            manifest = read_json(self.processing_manifest_path)
            if (
                self.prepared_path.stat().st_size > 0
                and manifest["key"] == self.preparation_key()
                and manifest["file"] == file_state(self.prepared_path)
            ):
                return references
        except (OSError, ValueError, KeyError, TypeError):
            pass
        return DataStatus.combine(
            references, DataStatus([f"Missing or stale data: {self.prepared_path}"])
        )

    def check_ready(self) -> DataStatus:
        return DataStatus.combine(self.check_downloaded(), self.check_processed())

    def process(self) -> None:
        self.prepared_path.parent.mkdir(parents=True, exist_ok=True)
        with FileLock(str(self.prepared_path) + ".lock"):
            self._process_locked()

    def _process_locked(self) -> None:
        self.check_downloaded().require()
        for name in self.reference_names:
            self.references[name].process()
        if self.check_processed().ready:
            print(f"Using prepared dataset {self.prepared_path}", flush=True)
            return
        dataset, counts = self.prepare_dataset()
        write_parquet(dataset, self.prepared_path)
        write_json(
            self.processing_manifest_path,
            {
                "key": self.preparation_key(),
                "file": file_state(self.prepared_path),
                "counts": counts,
            },
        )
        print(f"Prepared {len(dataset)} rows: {counts}", flush=True)

    @abstractmethod
    def prepare_dataset(self) -> tuple[Any, dict]:
        """Return a prepared table and counts documenting filtering/exclusions."""

    def load_dataset(self):
        import pandas as pd

        return pd.read_parquet(self.prepared_path)

    def validate_model_config(self, model_config: ModelConfig) -> None:
        """Check declarative compatibility before starting expensive workers."""

    def bind_model(self, model, model_config: ModelConfig):
        """Built-ins can wrap the native model; external benchmarks receive it directly."""
        return model

    def validate_model(self, model) -> None:
        """Check the loaded model's capabilities before prediction."""

    @abstractmethod
    def predict(self, model, dataset, *, output_dir: Path, resume: bool):
        """Return predictions; output_dir can hold intermediate batch checkpoints."""

    @abstractmethod
    def compute_metrics(self, predictions) -> dict:
        """Compute JSON-serializable metrics from saved or freshly generated predictions."""

    def report(self, metrics: dict) -> None:
        import json

        print(json.dumps(metrics, indent=2, allow_nan=False), flush=True)

    def save_results(self, predictions, metrics: dict, output_dir: Path) -> None:
        write_parquet(predictions, output_dir / "predictions.parquet")
        write_json(output_dir / "metrics.json", metrics)

    def run(self, model, *, output_dir: Path, model_config: ModelConfig, resume=False) -> dict:
        self.check_ready().require()
        self.validate_model_config(model_config)
        model = self.bind_model(model, model_config)
        self.validate_model(model)
        output_dir.mkdir(parents=True, exist_ok=True)
        signature = fingerprint(
            {
                "alphabench": __version__,
                "prepared": self.preparation_key(),
                "dataset": file_state(self.prepared_path),
                "model": model_config.model_dump(mode="json"),
            }
        )
        manifest_path = output_dir / "manifest.json"
        if manifest_path.exists():
            previous = read_json(manifest_path)
            if not resume or previous["signature"] != signature:
                raise ValueError(f"Existing results have a different configuration: {output_dir}")
        manifest = {
            "signature": signature,
            "status": "running",
            "alphabench": __version__,
            "benchmark_class": f"{type(self).__module__}:{type(self).__qualname__}",
            "config": self.config.model_dump(mode="json"),
            "model": model_config.model_dump(mode="json"),
            "processing": read_json(self.processing_manifest_path),
            "versions": package_versions(),
        }
        write_json(manifest_path, manifest)
        started = time.monotonic()
        dataset = self.load_dataset()
        predictions_path = output_dir / "predictions.parquet"
        if resume and predictions_path.is_file():
            import pandas as pd

            predictions = pd.read_parquet(predictions_path)
        else:
            predictions = self.predict(model, dataset, output_dir=output_dir, resume=resume)
        metrics = self.compute_metrics(predictions)
        self.save_results(predictions, metrics, output_dir)
        manifest.update(
            status="complete", rows=len(predictions), elapsed_seconds=time.monotonic() - started
        )
        write_json(manifest_path, manifest)
        self.report(metrics)
        return metrics


def package_versions() -> dict[str, str]:
    result = {"alphabench": __version__}
    for package in [
        "alphagenome",
        "alphagenome_research",
        "jax",
        "numpy",
        "pandas",
        "scipy",
        "scikit-learn",
    ]:
        try:
            result[package] = version(package)
        except PackageNotFoundError:
            pass
    return result
