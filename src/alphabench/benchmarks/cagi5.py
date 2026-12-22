"""The supplied Kircher/CAGI5 scoring procedure, with explicit filtering and metrics."""

from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import Field, PositiveInt, model_validator

from alphabench.benchmark import Benchmark
from alphabench.config import ModelConfig, Settings
from alphabench.io import fingerprint, read_json, write_parquet
from alphabench.metrics import regression_metrics
from alphabench.resources import Download

VARIANTS_URL = "https://zenodo.org/records/17453603/files/Kircher_GRCh38_ALL.tsv?download=1"
VARIANTS_CHECKSUM = "md5:eacbb118660a3bd39575d88b1a03f7a7"

ENFORMER_ONTOLOGIES = {
    "F9": ["EFO:0001187"],
    "GP1BA": ["EFO:0002067"],
    "HBB": ["EFO:0002067"],
    "HBG1": ["EFO:0002067"],
    "HNF4A": ["UBERON:0002369"],
    "IRF4": ["CL:2000000", "CL:2000045", "EFO:0005720"],
    "IRF6": ["CL:0000312", "CL:1001606"],
    "LDLR": ["EFO:0001187"],
    "MSMB": ["UBERON:0002369"],
    "MYC": ["UBERON:0002369"],
    "PKLR": ["EFO:0002067"],
    "SORT1": ["EFO:0001187"],
    "TERT": ["UBERON:0002369"],
    "ZFAND3": ["CL:0002351", "UBERON:0001150", "UBERON:0001264"],
}
BORZOI_ONTOLOGIES = {
    **ENFORMER_ONTOLOGIES,
    "F9": ["EFO:0002067"],
    "HNF4A": ["UBERON:0002113"],
    "LDLR": ["UBERON:0002113"],
    "MSMB": ["UBERON:0002113"],
    "MYC": ["UBERON:0002113"],
    "TERT": ["UBERON:0002113"],
}

BORZOI_TUBULE_ONTOLOGIES = {
    **BORZOI_ONTOLOGIES,
    **{locus: ["CL:1000507"] for locus in ("HNF4A", "LDLR", "MSMB", "MYC", "TERT")},
}


class ScorerConfig(Settings):
    type: Literal["center_mask"] = "center_mask"
    requested_output: Literal[
        "DNASE",
        "ATAC",
        "CAGE",
        "PROCAP",
        "RNA_SEQ",
        "CHIP_HISTONE",
        "CHIP_TF",
        "SPLICE_SITES",
        "SPLICE_SITE_USAGE",
    ] = "DNASE"
    width: PositiveInt | None = 501
    aggregation_type: Literal[
        "DIFF_MEAN",
        "DIFF_SUM",
        "DIFF_SUM_LOG2",
        "DIFF_LOG2_SUM",
        "L2_DIFF",
        "L2_DIFF_LOG1P",
        "ACTIVE_MEAN",
        "ACTIVE_SUM",
    ] = "DIFF_SUM"


class CAGI5Config(Settings):
    reference: str = "hg38"
    organism: Literal["homo_sapiens"] = "homo_sapiens"
    variants_url: str = VARIANTS_URL
    variants_checksum: str | None = VARIANTS_CHECKSUM
    position_base: Literal[0, 1] = 0
    min_tags: float = Field(default=10, ge=0, allow_inf_nan=False)
    loci: list[str] | None = None
    assay_elements: list[str] | None = None
    unmapped_loci: Literal["exclude", "error"] = "exclude"
    locus_ontology_profile: Literal["enformer", "borzoi", "borzoi_tubule"] = "enformer"
    locus_to_ontology: dict[str, list[str]] | None = None
    validate_reference: bool = True
    interval_size: PositiveInt = 2**20
    max_workers: PositiveInt = 20
    batch_size: PositiveInt = 32
    scorer: ScorerConfig = Field(default_factory=ScorerConfig)
    score_aggregation: Literal["tracks_mean", "ontologies_mean"] = "tracks_mean"
    track_mode: Literal["observed", "imputed_supported", "imputed_exploratory"] = "observed"
    condition_track_modes: dict[
        str, Literal["observed", "imputed_supported", "imputed_exploratory"]
    ] = Field(default_factory=dict)
    target_column: str = "Value"
    metrics: list[Literal["pearson", "spearman"]] = Field(
        default_factory=lambda: ["pearson", "spearman"]
    )
    group_by: list[str] = Field(default_factory=lambda: ["Element", "Cell_Type"])

    @model_validator(mode="after")
    def validate_options(self):
        if self.scorer.width is not None and self.scorer.width > self.interval_size:
            raise ValueError("scorer.width must not exceed interval_size")
        if not self.metrics or len(set(self.metrics)) != len(self.metrics):
            raise ValueError("metrics must be nonempty and contain no duplicates")
        if len(set(self.group_by)) != len(self.group_by):
            raise ValueError("group_by must not contain duplicates")
        if self.locus_to_ontology is not None:
            if not self.locus_to_ontology or any(
                not terms or len(set(terms)) != len(terms) or any(not term for term in terms)
                for terms in self.locus_to_ontology.values()
            ):
                raise ValueError("Each locus needs a nonempty list of unique ontology terms")
        return self


class CAGI5Benchmark(Benchmark):
    config_class = CAGI5Config
    config: CAGI5Config

    @property
    def reference_names(self) -> list[str]:
        return [self.config.reference]

    @property
    def downloads(self) -> list[Download]:
        key = fingerprint([self.config.variants_url, self.config.variants_checksum])[:16]
        return [
            Download(
                self.data_dir / "cagi5" / "raw" / key / "Kircher_GRCh38_ALL.tsv",
                self.config.variants_url,
                self.config.variants_checksum,
            )
        ]

    @property
    def prepared_path(self) -> Path:
        key = fingerprint(self.config.model_dump(mode="json"))[:16]
        return self.data_dir / "cagi5" / "prepared" / f"{key}.parquet"

    @property
    def ontology_map(self) -> dict[str, list[str]]:
        if self.config.locus_to_ontology is not None:
            return self.config.locus_to_ontology
        return {
            "enformer": ENFORMER_ONTOLOGIES,
            "borzoi": BORZOI_ONTOLOGIES,
            "borzoi_tubule": BORZOI_TUBULE_ONTOLOGIES,
        }[self.config.locus_ontology_profile]

    def validate_model_config(self, model_config: ModelConfig) -> None:
        if model_config.references.get(self.config.organism) != self.config.reference:
            raise ValueError("The benchmark and model must use the same human reference")
        if model_config.backend != "alphagenome2_api" and (
            self.config.track_mode != "observed" or self.config.condition_track_modes
        ):
            raise ValueError("Imputation track modes require AlphaGenome 2")
        if (
            model_config.backend == "alphagenome2_api"
            and self.config.scorer.requested_output == "PROCAP"
        ):
            raise ValueError("PROCAP is unavailable in AlphaGenome 2")
        unknown = set(self.config.condition_track_modes) - {
            condition for conditions in self.ontology_map.values() for condition in conditions
        }
        if unknown:
            raise ValueError(f"Unknown track-mode conditions: {sorted(unknown)}")

    def bind_model(self, model, model_config):
        from alphabench.models import scoring_adapter

        return scoring_adapter(model, model_config)

    def select_assays(self, frame: pd.DataFrame) -> pd.DataFrame:
        if self.config.assay_elements is None:
            return frame

        wanted = set(self.config.assay_elements)
        missing = wanted - set(frame["Element"])
        if missing:
            raise ValueError(f"Requested assays have no remaining rows: {sorted(missing)}")

        return frame.loc[frame["Element"].isin(wanted)].copy()

    def prepare_dataset(self):
        frame = pd.read_csv(self.downloads[0].path, sep="\t", dtype={"Chromosome": str})

        required = {
            "Element",
            "Chromosome",
            "Position",
            "Ref",
            "Alt",
            "Tags",
            self.config.target_column,
            *self.config.group_by,
        }
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"Missing dataset columns: {sorted(missing)}")
        frame.insert(0, "row_id", np.arange(len(frame)))
        counts = {"input_rows": len(frame)}

        frame = frame.loc[
            pd.to_numeric(frame["Tags"], errors="raise") > self.config.min_tags
        ].copy()
        counts["excluded_tags"] = counts["input_rows"] - len(frame)
        # Preserve the original Element for assay-level metrics.
        frame["locus"] = frame["Element"].astype(str).str.split(r"[.\-]|rs", n=1, regex=True).str[0]
        if self.config.loci is not None:
            unknown = set(self.config.loci) - set(self.ontology_map)
            if unknown:
                raise ValueError(f"Requested loci have no ontology mapping: {sorted(unknown)}")
            selected = frame["locus"].isin(self.config.loci)
            counts["excluded_locus_selection"] = int((~selected).sum())
            frame = frame.loc[selected].copy()

        if self.config.assay_elements is not None:
            wanted = set(self.config.assay_elements)
            labels = frame["Element"].replace(
                {
                    "GP1BB": "GP1BA",
                    "TERT-HEK293T": "TERT-HEK",
                }
            )
            keep = labels.isin(wanted)

            if missing := wanted - set(labels[keep]):
                raise ValueError(f"Requested assays have no remaining rows: {sorted(missing)}")

            counts["excluded_assay_selection"] = int((~keep).sum())
            frame = frame.loc[keep].copy()

            if frame["Cell_Type"].isna().any() or frame.groupby(
                ["Element", "Cell_Type"]
            ).ngroups != len(wanted):
                raise ValueError("Expected exactly one assay/cell-type group per selected label")

        mapped = frame["locus"].isin(self.ontology_map)
        counts["excluded_unmapped"] = int((~mapped).sum())
        counts["unmapped_loci"] = sorted(frame.loc[~mapped, "locus"].unique().tolist())
        if not mapped.all() and self.config.unmapped_loci == "error":
            raise ValueError(f"Unmapped loci: {counts['unmapped_loci']}")
        frame = frame.loc[mapped].copy()
        if frame.empty:
            raise ValueError("No benchmark rows remain after filtering")
        chromosome = frame["Chromosome"].astype(str)
        frame["chromosome"] = chromosome.where(chromosome.str.startswith("chr"), "chr" + chromosome)
        position = pd.to_numeric(frame["Position"], errors="raise")
        if not np.isfinite(position).all() or (position != np.floor(position)).any():
            raise ValueError("Position must contain finite integers")
        frame["position"] = position.astype("int64") + (1 - self.config.position_base)
        if (frame["position"] < 1).any():
            raise ValueError("Variant positions must be positive after coordinate conversion")
        for source, target in [("Ref", "ref"), ("Alt", "alt")]:
            if frame[source].isna().any():
                raise ValueError(f"Missing alleles in {source}; use '-' for an empty allele")
            frame[target] = frame[source].astype(str).str.upper().replace("-", "")
            if not frame[target].str.fullmatch("[ACGTN]*").all():
                raise ValueError(f"Invalid DNA alleles in {source}")
        if (frame["ref"] == frame["alt"]).any():
            raise ValueError("REF and ALT must differ")
        frame["variant"] = (
            frame["chromosome"]
            + ":"
            + frame["position"].astype(str)
            + ":"
            + frame["ref"]
            + ">"
            + frame["alt"]
        )
        frame[self.config.target_column] = pd.to_numeric(
            frame[self.config.target_column], errors="raise"
        )
        if self.config.validate_reference:
            self._validate_reference(frame)
        counts.update(prepared_rows=len(frame), unique_variants=frame["variant"].nunique())
        return frame.reset_index(drop=True), counts

    def _validate_reference(self, frame) -> None:
        from pyfaidx import Fasta

        reference = self.references[self.config.reference]
        errors = []
        with Fasta(
            str(reference.fasta_path),
            as_raw=True,
            sequence_always_upper=True,
            build_index=False,
            rebuild=False,
        ) as fasta:
            for row in frame.drop_duplicates("variant").itertuples(index=False):
                if row.chromosome not in fasta:
                    errors.append(f"{row.variant}: chromosome absent from FASTA")
                elif row.position - 1 + len(row.ref) > len(fasta[row.chromosome]):
                    errors.append(f"{row.variant}: outside chromosome bounds")
                elif row.ref:
                    observed = fasta[row.chromosome][
                        row.position - 1 : row.position - 1 + len(row.ref)
                    ]
                    if observed != row.ref:
                        errors.append(f"{row.variant}: FASTA has {observed!r}")
                if len(errors) == 10:
                    break
        if errors:
            raise ValueError(
                "Reference/coordinate mismatch (up to 10 examples):\n" + "\n".join(errors)
            )

    def mode_for(self, condition):
        return self.config.condition_track_modes.get(condition, self.config.track_mode)

    def validate_model(self, model) -> None:
        output = self.config.scorer.requested_output
        tracks = model.metadata(self.config.organism, output)
        if tracks is None:
            raise ValueError(f"Model has no {output} output")
        dataset = self.load_dataset()
        required = {
            term for locus in dataset["locus"].unique() for term in self.ontology_map[locus]
        }
        if not model.condition_specific:
            missing = required - set(tracks["ontology_curie"].dropna().astype(str))
            if missing:
                raise ValueError(f"Model output lacks required ontologies: {sorted(missing)}")
            return

        available = model.supported_conditions(self.config.organism).set_index("condition")
        counts = tracks.groupby("biosample_curie").size().to_dict()
        self.track_counts = {}
        for condition in sorted(required):
            mode = self.mode_for(condition)
            if condition not in available.index:
                raise ValueError(f"Unsupported condition: {condition}")
            if mode == "observed":
                if condition not in counts:
                    raise ValueError(f"No observed {output} tracks for {condition}")
                self.track_counts[condition] = counts[condition]
            else:
                from alphagenome.data import genome

                loci = [locus for locus, terms in self.ontology_map.items() if condition in terms]
                first = dataset.loc[dataset["locus"].isin(loci), "variant"].iloc[0]
                variant = genome.Variant.from_str(first)
                interval = variant.reference_interval.resize(self.config.interval_size)
                # Probe actual track modes, including non-observed channels.
                metadata = model.condition_metadata(
                    interval, self.config.organism, output, condition
                )
                count = int(metadata["imputation_mode"].eq(mode).sum())
                if count == 0:
                    raise ValueError(f"No {mode} {output} tracks for {condition}")
                self.track_counts[condition] = count

    def predict(self, model, dataset, *, output_dir: Path, resume: bool):
        if model.condition_specific:
            return self._predict_ag2(model, dataset, output_dir=output_dir, resume=resume)
        return self._predict_ag1(model, dataset, output_dir=output_dir, resume=resume)

    def _predict_ag1(self, model, dataset, *, output_dir: Path, resume: bool):
        from alphagenome.data import genome

        scorer = model.center_scorer(self.config.scorer)
        expected_tracks = len(
            model.metadata(self.config.organism, self.config.scorer.requested_output)
        )
        unique = dataset["variant"].drop_duplicates().tolist()
        batches = []
        for start in range(0, len(unique), self.config.batch_size):
            ids = unique[start : start + self.config.batch_size]
            batch_path = output_dir / "batches" / f"{start:08d}.parquet"
            cached = resume and batch_path.is_file()
            if cached:
                print(f"Reusing batch {start // self.config.batch_size + 1}", flush=True)
                scores = pd.read_parquet(batch_path)
            else:
                variants = [genome.Variant.from_str(value) for value in ids]
                intervals = [
                    variant.reference_interval.resize(self.config.interval_size)
                    for variant in variants
                ]
                scores = model.score_variants(
                    intervals, variants, scorer, self.config.organism, self.config.max_workers
                )
                if scores is None or scores.empty:
                    raise ValueError(f"No scores returned for batch starting at {start}")
                columns = ["variant_id", "ontology_curie", "raw_score"]
                columns += [
                    name
                    for name in ["track_name", "track_strand", "output_type", "variant_scorer"]
                    if name in scores
                ]
                scores = scores[columns].copy()
                scores["variant_id"] = scores["variant_id"].astype(str)
                scores["ontology_curie"] = scores["ontology_curie"].astype("string")
                scores["raw_score"] = pd.to_numeric(scores["raw_score"], errors="raise")
            if set(scores["variant_id"]) != set(ids):
                raise ValueError(f"Variant coverage mismatch in {batch_path}")
            if not scores.groupby("variant_id").size().eq(expected_tracks).all():
                raise ValueError(
                    f"Expected {expected_tracks} track scores per variant in {batch_path}"
                )
            if not np.isfinite(scores["raw_score"].to_numpy(dtype=float)).all():
                raise ValueError(f"Nonfinite model scores in {batch_path}")
            if not cached:
                write_parquet(scores, batch_path)
            batches.append(scores)
            print(
                f"Scored {min(start + len(ids), len(unique))}/{len(unique)} unique variants",
                flush=True,
            )
        scores = pd.concat(batches, ignore_index=True)
        write_parquet(scores, output_dir / "raw_scores.parquet")
        return self.parse_scores(dataset, scores)

    def _predict_ag2(self, model, dataset, *, output_dir: Path, resume: bool):
        from alphagenome.data import genome

        scorer = model.center_scorer(self.config.scorer)
        pairs = dataset[["variant", "locus"]].copy()
        pairs["ontology_curie"] = pairs.pop("locus").map(self.ontology_map)
        pairs = pairs.explode("ontology_curie").drop_duplicates().reset_index(drop=True)
        columns = [
            "variant_id",
            "ontology_curie",
            "raw_score",
            "track_name",
            "track_strand",
            "output_type",
            "variant_scorer",
            "imputation_mode",
        ]
        # Other completed profiles in this run may have scored the same pairs.
        key = ["variant_id", "ontology_curie"]
        reusable = []
        for path in sorted(output_dir.parent.glob("*/raw_scores.parquet")):
            if path.parent == output_dir:
                continue
            manifest = read_json(path.parent / "manifest.json")
            prior = manifest["config"]
            if (
                manifest["status"] != "complete"
                or manifest["model"] != model.config.model_dump(mode="json")
                or manifest["benchmark_class"] != "alphabench.benchmarks.cagi5:CAGI5Benchmark"
                or prior["scorer"] != self.config.scorer.model_dump(mode="json")
                or prior["organism"] != self.config.organism
                or prior["interval_size"] != self.config.interval_size
            ):
                continue
            previous_scores = pd.read_parquet(path, columns=columns)
            selected_modes = previous_scores["ontology_curie"].map(self.mode_for)
            reusable.append(
                previous_scores.loc[previous_scores["imputation_mode"].eq(selected_modes)]
            )
        if reusable:
            known = pd.concat(reusable, ignore_index=True).drop_duplicates().set_index(key)
            known_pairs = known.index.unique()
        else:
            known = pd.DataFrame(columns=columns).set_index(key)
            known_pairs = known.index
        if not known.empty:
            counts = known.groupby(level=key).size()
            valid = counts.eq(
                counts.index.get_level_values("ontology_curie").map(self.track_counts)
            )
            known_pairs = counts.index[valid]
        pair_index = pd.MultiIndex.from_frame(pairs, names=key)
        print(
            f"Planning {len(pairs)} variant/condition pairs "
            f"({pair_index.isin(known_pairs).sum()} reusable from completed profiles)",
            flush=True,
        )
        batches = []
        for start in range(0, len(pairs), self.config.batch_size):
            batch = pairs.iloc[start : start + self.config.batch_size]
            batch_path = output_dir / "batches" / f"{start:08d}.parquet"
            cached = resume and batch_path.is_file()
            if cached:
                scores = pd.read_parquet(batch_path)
            else:
                batch_index = pd.MultiIndex.from_frame(batch, names=key)
                reused = batch_index.isin(known_pairs)
                scores = known.loc[batch_index[reused]].reset_index() if reused.any() else None
                missing = batch.loc[~reused]
                if not missing.empty:
                    variants = [genome.Variant.from_str(value) for value in missing["variant"]]
                    intervals = [
                        variant.reference_interval.resize(self.config.interval_size)
                        for variant in variants
                    ]
                    new_scores = model.score_variants(
                        intervals,
                        variants,
                        scorer,
                        self.config.organism,
                        self.config.max_workers,
                        conditions=missing["ontology_curie"].tolist(),
                    )
                    if new_scores is None or new_scores.empty:
                        raise ValueError(f"No scores returned for {batch_path}")
                    requested_modes = new_scores["ontology_curie"].map(self.mode_for)
                    new_scores = new_scores.loc[
                        new_scores["imputation_mode"].eq(requested_modes), columns
                    ].copy()
                    new_scores["variant_id"] = new_scores["variant_id"].astype(str)
                    scores = new_scores if scores is None else pd.concat([scores, new_scores])
            expected = {
                (variant, condition): self.track_counts[condition]
                for variant, condition in batch.itertuples(index=False, name=None)
            }
            actual = scores.groupby(["variant_id", "ontology_curie"]).size().to_dict()
            if (
                actual != expected
                or not scores["imputation_mode"]
                .eq(scores["ontology_curie"].map(self.mode_for))
                .all()
            ):
                raise ValueError(f"Score coverage or imputation-mode mismatch in {batch_path}")
            if not np.isfinite(scores["raw_score"].to_numpy(dtype=float)).all():
                raise ValueError(f"Nonfinite model scores in {batch_path}")
            if not cached:
                write_parquet(scores, batch_path)
            batches.append(scores)
            label = "Reused" if cached else "Scored"
            print(
                f"{label} through {start + len(batch)}/{len(pairs)} variant/condition pairs",
                flush=True,
            )
        scores = pd.concat(batches, ignore_index=True)
        write_parquet(scores, output_dir / "raw_scores.parquet")
        return self.parse_scores(dataset, scores)

    def parse_scores(self, dataset, scores):
        # Average tracks within each ontology, then apply the configured weighting.
        per_ontology = (
            scores.groupby(["variant_id", "ontology_curie"], observed=True)
            .agg(ontology_score=("raw_score", "mean"), n_tracks=("raw_score", "size"))
            .reset_index()
        )
        wanted = dataset[["row_id", "variant", "locus"]].copy()
        wanted["ontology_curie"] = wanted["locus"].map(self.ontology_map)
        wanted = wanted.explode("ontology_curie")
        joined = wanted.merge(
            per_ontology,
            left_on=["variant", "ontology_curie"],
            right_on=["variant_id", "ontology_curie"],
            how="left",
            validate="many_to_one",
        )
        missing = joined["ontology_score"].isna()
        if missing.any():
            examples = joined.loc[missing, ["row_id", "variant", "ontology_curie"]].head(10)
            raise ValueError(
                f"Missing required variant/ontology scores:\n{examples.to_string(index=False)}"
            )
        weight = joined["n_tracks"] if self.config.score_aggregation == "tracks_mean" else 1
        joined["weighted_score"] = joined["ontology_score"] * weight
        joined["weight"] = weight
        parsed = (
            joined.groupby("row_id", sort=False)
            .agg(
                weighted_sum=("weighted_score", "sum"),
                weight_sum=("weight", "sum"),
                used_ontologies=("ontology_curie", list),
                ontology_scores=("ontology_score", list),
                n_tracks=("n_tracks", "sum"),
            )
            .reset_index()
        )
        parsed["alphagenome_score"] = parsed.pop("weighted_sum") / parsed.pop("weight_sum")
        result = dataset.merge(parsed, on="row_id", how="left", validate="one_to_one")
        if result["alphagenome_score"].isna().any() or len(result) != len(dataset):
            raise ValueError("Prediction coverage does not match the prepared dataset")
        return result

    def compute_metrics(self, predictions) -> dict:
        return regression_metrics(
            predictions,
            target=self.config.target_column,
            prediction="alphagenome_score",
            group_by=self.config.group_by,
            metrics=self.config.metrics,
        )

    def save_results(self, predictions, metrics: dict, output_dir: Path) -> None:
        super().save_results(predictions, metrics, output_dir)
        exported = predictions.copy()
        for column in ["used_ontologies", "ontology_scores"]:
            exported[column] = exported[column].map(lambda items: ";".join(map(str, items)))
        temporary = output_dir / "predictions.tsv.tmp"
        exported.to_csv(temporary, sep="\t", index=False)
        temporary.replace(output_dir / "predictions.tsv")
