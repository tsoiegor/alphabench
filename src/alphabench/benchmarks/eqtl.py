"""The AlphaGenome-eQTL workflow, including its original export and weighting rules."""

import hashlib
import json
from importlib.resources import files
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import PositiveInt
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from alphabench.benchmark import Benchmark
from alphabench.config import ModelConfig, Settings
from alphabench.io import fingerprint, write_parquet
from alphabench.resources import DataStatus

UPSTREAM_COMMIT = "79c4cdf144a2ea21ec249b6e0d61902ce73e6ebb"
SCORER_LABEL = "gene_exons_contained_diff_mean;OutputType.RNA_SEQ;log_0001p_after_agg"
EXPORT_COLUMNS = [
    "variant_id",
    "gene_id",
    "tissue",
    "prediction",
    "target",
    "variant_scorer",
    "output_type",
    "metric_calculator",
    "metric_name",
]


class EQTLConfig(Settings):
    dataset: Literal["snv_eqtl", "indel_credible_sets_merged", "indel_credible_sets_split"] = (
        "snv_eqtl"
    )
    reference: str = "hg38"
    batch_size: PositiveInt = 32
    max_workers: PositiveInt = 5


class EQTLBenchmark(Benchmark):
    config_class = EQTLConfig
    config: EQTLConfig

    @property
    def reference_names(self) -> list[str]:
        return [self.config.reference]

    @property
    def asset_names(self) -> list[str]:
        return [f"{self.config.dataset}.tsv", "tissue_mapping.tsv"]

    def asset(self, name: str):
        return files("alphabench").joinpath("assets", "eqtl", name)

    def preparation_key(self) -> str:
        manifest = json.loads(self.asset("manifest.json").read_text(encoding="utf-8"))
        return fingerprint({"base": super().preparation_key(), "assets": manifest})

    @property
    def prepared_path(self) -> Path:
        key = fingerprint(self.config.model_dump(mode="json"))[:16]
        return self.data_dir / "eqtl" / "prepared" / f"{key}.parquet"

    def check_downloaded(self) -> DataStatus:
        problems = []
        try:
            manifest = json.loads(self.asset("manifest.json").read_text(encoding="utf-8"))
            if manifest["commit"] != UPSTREAM_COMMIT:
                problems.append("Unexpected eQTL asset revision; reinstall alphabench")
            for name in self.asset_names:
                actual = hashlib.sha256(self.asset(name).read_bytes()).hexdigest()
                if actual != manifest["sha256"][name]:
                    problems.append(f"Bundled eQTL asset checksum mismatch: {name}")
        except (OSError, ValueError, KeyError, TypeError) as error:
            problems.append(f"Missing or invalid bundled eQTL assets: {error}")
        return DataStatus.combine(super().check_downloaded(), DataStatus(problems))

    def validate_model_config(self, model_config: ModelConfig) -> None:
        if model_config.references.get("homo_sapiens") != self.config.reference:
            raise ValueError("The eQTL benchmark and model must use the same human reference")

    def prepare_dataset(self):
        with self.asset(f"{self.config.dataset}.tsv").open("r", encoding="utf-8") as handle:
            variants = pd.read_csv(handle, sep="\t")
        mapping = self.load_mapping()
        # Preserve the upstream inner join, row order, duplicates and allele coordinates.
        dataset = variants.merge(mapping[["dataset_id", "alphagenome_label"]], on="dataset_id")
        if dataset.empty:
            raise ValueError("No eQTL rows remain after joining the tissue mapping")
        return dataset, {
            "input_rows": len(variants),
            "prepared_rows": len(dataset),
            "unique_variants": dataset["variant"].nunique(),
            "upstream_commit": UPSTREAM_COMMIT,
        }

    def load_mapping(self):
        with self.asset("tissue_mapping.tsv").open("r", encoding="utf-8") as handle:
            return pd.read_csv(handle, sep="\t")

    def bind_model(self, model, model_config):
        from alphabench.models import scoring_adapter

        return scoring_adapter(model, model_config)

    def load_ag2_mapping(self):
        # The 49 condition IDs were matched by exact ontology CURIE between
        # AG1 GTEx RNA-seq metadata and AG2 observed GTEx RNA-seq metadata.
        path = self.asset("ag2_tissue_mapping.tsv")
        manifest = json.loads(self.asset("manifest.json").read_text(encoding="utf-8"))
        if (
            hashlib.sha256(path.read_bytes()).hexdigest()
            != manifest["sha256"]["ag2_tissue_mapping.tsv"]
        ):
            raise ValueError("AG2 eQTL tissue mapping checksum mismatch")
        with path.open("r", encoding="utf-8") as handle:
            return pd.read_csv(handle, sep="\t")

    def validate_model(self, model) -> None:
        tracks = model.metadata("homo_sapiens", "RNA_SEQ")
        if tracks is None:
            raise ValueError("eQTL requires RNA_SEQ tracks")
        tissues = set(self.load_mapping()["alphagenome_label"])
        if not model.condition_specific:
            if "gtex_tissue" not in tracks or not tissues.issubset(set(tracks["gtex_tissue"])):
                raise ValueError("eQTL requires RNA_SEQ tracks for all mapped GTEx tissues")
            return

        mapping = self.load_ag2_mapping()
        if (
            set(mapping["alphagenome_label"]) != tissues
            or mapping["alphagenome_label"].duplicated().any()
            or mapping["condition"].duplicated().any()
        ):
            raise ValueError("AG2 tissue mapping must cover exactly the benchmark GTEx tissues")
        gtex = tracks.loc[
            tracks["data_source"].eq("gtex") & tracks["imputation_mode"].eq("observed")
        ]
        if not set(mapping["condition"]).issubset(set(gtex["biosample_curie"])):
            raise ValueError("AG2 lacks observed GTEx RNA_SEQ for one or more mapped conditions")
        self.ag2_tissues = mapping.set_index("condition")["alphagenome_label"].to_dict()
        self.ag2_tracks = set(gtex.loc[gtex["biosample_curie"].isin(self.ag2_tissues), "name"])

    @staticmethod
    def variant_interval(variant_id):
        from alphagenome.data import genome

        chromosome, position, ref, alt = variant_id.rsplit("_", 3)
        variant = genome.Variant(chromosome, int(position), ref, alt)
        interval = variant.reference_interval.resize(2**20)
        interval = genome.Interval(interval.chromosome, interval.start, interval.end, strand="+")
        return variant, interval

    def _score_ag2_batch(self, model, scorer, groups):
        # The original export includes all gene/tissue combinations, so score
        # every GTEx condition for each variant, including non-target tissues.
        requests = []
        ids = {}
        for variant_id, _ in groups:
            variant, interval = self.variant_interval(variant_id)
            ids[str(variant)] = variant_id
            requests.extend((variant, interval, condition) for condition in self.ag2_tissues)
        predictions = {}
        request_batch_size = self.config.batch_size
        for start in range(0, len(requests), request_batch_size):
            batch = requests[start : start + request_batch_size]
            variants, intervals, conditions = zip(*batch)
            tidy = model.score_variants(
                list(intervals),
                list(variants),
                scorer,
                "homo_sapiens",
                self.config.max_workers,
                conditions=list(conditions),
            )
            if tidy is None or tidy.empty:
                continue
            tidy = tidy.loc[
                tidy["imputation_mode"].eq("observed") & tidy["track_name"].isin(self.ag2_tracks)
            ].copy()
            gene_ids = tidy["gene_id"].str.split(".").str[0]
            tissue = tidy["ontology_curie"].map(self.ag2_tissues)
            variant_ids = tidy["variant_id"].astype(str).map(ids)
            if variant_ids.isna().any() or tissue.isna().any():
                raise ValueError("Unexpected variant or GTEx condition in AG2 eQTL scores")
            raw = tidy.groupby([variant_ids, gene_ids, tissue])["raw_score"].mean()
            predictions.update(raw.to_dict())
        return predictions

    def predict(self, model, dataset, *, output_dir: Path, resume: bool):
        scorer = model.gene_scorer()
        mapping = self.load_mapping()
        groups = list(dataset.groupby("variant", sort=False)["gene_id"])
        batches = []
        for start in range(0, len(groups), self.config.batch_size):
            batch_path = output_dir / "batches" / f"{start:08d}.parquet"
            if resume and batch_path.is_file():
                batch = pd.read_parquet(batch_path)
                print(f"Reusing batch {start // self.config.batch_size + 1}", flush=True)
            else:
                rows = []
                chunk = groups[start : start + self.config.batch_size]
                if model.condition_specific:
                    predictions = self._score_ag2_batch(model, scorer, chunk)
                    rows.extend(
                        [
                            variant_id,
                            gene_id,
                            tissue,
                            predictions.get((variant_id, gene_id, tissue), 0.0),
                        ]
                        for variant_id, genes in chunk
                        for gene_id in genes.unique()
                        for tissue in mapping["alphagenome_label"]
                    )
                else:
                    for variant_id, genes in chunk:
                        variant, interval = self.variant_interval(variant_id)
                        tidy = model.score_gene(interval, variant, scorer, "homo_sapiens")
                        gene_ids = tidy["gene_id"].str.split(".").str[0]
                        predictions = (
                            tidy.groupby([gene_ids, "gtex_tissue"])["raw_score"].mean().to_dict()
                        )
                        rows.extend(
                            [variant_id, gene_id, tissue, predictions.get((gene_id, tissue), 0.0)]
                            for gene_id in genes.unique()
                            for tissue in mapping["alphagenome_label"]
                        )
                batch = pd.DataFrame(
                    rows, columns=["variant_id", "gene_id", "tissue", "prediction"]
                )
                write_parquet(batch, batch_path)
            batches.append(batch)
            print(
                f"Scored {min(start + self.config.batch_size, len(groups))}/{len(groups)} "
                "unique variants",
                flush=True,
            )
        table = pd.concat(batches, ignore_index=True)
        table["variant_id"] += "_b38"
        targets = dataset.assign(
            variant_id=dataset["variant"] + "_b38", tissue=dataset["alphagenome_label"]
        )[["variant_id", "gene_id", "tissue", "beta"]]
        table = table.merge(targets, how="left").sort_values("tissue", kind="stable")
        table["prediction"] = table["prediction"].astype("float32")
        table["variant_scorer"] = SCORER_LABEL
        table["output_type"] = "RNA_SEQ"
        table["metric_name"] = None
        return table

    def compute_metrics(self, predictions) -> dict:
        coefficient, sign = export_tables(predictions)
        return {
            "sign_tissue_weighted_mean_auroc": tissue_weighted_metric(sign, roc_auc_score),
            "coefficient_tissue_weighted_mean_spearmanr": tissue_weighted_metric(
                coefficient, lambda target, prediction: spearmanr(target, prediction)[0]
            ),
        }

    def save_results(self, predictions, metrics: dict, output_dir: Path) -> None:
        super().save_results(predictions, metrics, output_dir)
        coefficient, sign = export_tables(predictions)
        for suffix, frame in [("coeff", coefficient), ("sign", sign)]:
            path = output_dir / f"{self.config.dataset}_{suffix}.feather"
            temporary = path.with_suffix(".feather.tmp")
            frame.to_feather(temporary)
            temporary.replace(path)

    def report(self, metrics: dict) -> None:
        for label, key in [
            ("sign tissue_weighted_mean_auroc", "sign_tissue_weighted_mean_auroc"),
            (
                "coefficient tissue_weighted_mean_spearmanr",
                "coefficient_tissue_weighted_mean_spearmanr",
            ),
        ]:
            value = metrics[key]
            print(f"{label}: {value if value is not None else float('nan'):.4f}", flush=True)


def export_tables(table):
    """Reproduce both original Feather tables, including the duplicated sign rows."""
    coefficient = table.assign(
        target=table["beta"].astype("float32"),
        metric_calculator="TissueAggregatedAnnDataCorrelations",
    )
    sign_target = (table["beta"] >= 0).astype("float32").where(table["beta"].notna())
    sign = pd.concat(
        [
            table.assign(target=sign_target, metric_calculator=calculator)
            for calculator in ["TissueAggregatedAnnDataAUROC", "TissueAggregatedAnnDataAUPRC"]
        ]
    )
    return (
        coefficient[EXPORT_COLUMNS].reset_index(drop=True),
        sign[EXPORT_COLUMNS].reset_index(drop=True),
    )


def tissue_weighted_metric(predictions, metric_fn):
    """Use the upstream cleaning, eligibility and count-weighted reduction verbatim."""
    results = []
    for _, group in predictions.groupby("tissue"):
        clean = group.dropna(subset=["target", "prediction"])
        if len(clean) < 2:
            continue
        try:
            value = metric_fn(clean["target"], clean["prediction"])
        except ValueError:
            continue
        if np.isfinite(value):
            results.append({"metric_value": value, "count": len(clean)})
    if not results:
        return None  # JSON representation of the upstream undefined/NaN result.
    frame = pd.DataFrame(results)
    return float((frame["metric_value"] * frame["count"]).sum() / frame["count"].sum())
