"""Regression checks for the shared model/benchmark interface."""

import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from alphabench.benchmark import Benchmark
from alphabench.benchmarks.cagi5 import CAGI5Benchmark, CAGI5Config
from alphabench.benchmarks.cagi5_ag2 import HBG1Config
from alphabench.benchmarks.eqtl import EQTLBenchmark, EQTLConfig
from alphabench.config import ModelConfig, load_config
from alphabench.models import api_key
from alphabench.registry import build_benchmark


class SharedModelTests(unittest.TestCase):
    def test_checkpoints_and_api_key(self):
        for backend in ("alphagenome_local", "alphagenome_api", "alphagenome2_api"):
            self.assertEqual(ModelConfig(backend=backend, checkpoint="FOLD_1").checkpoint, "fold_1")
            self.assertEqual(
                ModelConfig(backend=backend, checkpoint="ALL_FOLDS").checkpoint, "all_folds"
            )
        with self.assertRaises(ValueError):
            ModelConfig(backend="alphagenome2_api", checkpoint="fold_3")
        with patch.dict(os.environ, {"ALPHA_GENOME_API_KEY": "test-key\r\n"}):
            self.assertEqual(api_key(), "test-key")

    def test_example_configurations(self):
        for path in sorted(Path("configs").glob("*.yaml")):
            with self.subTest(path=path):
                suite = load_config(path)
                for spec in suite.benchmarks.values():
                    benchmark = build_benchmark(spec, suite)
                    benchmark.validate_model_config(suite.model)

    def test_historical_hbg1_config(self):
        self.assertEqual(HBG1Config().track_mode, "imputed_supported")

    def test_condition_pairs_and_resume(self):
        observed = "EFO:0005384"
        imputed = "UBERON:0002107_CL:0000765"

        class FakeModel:
            condition_specific = True
            config = ModelConfig(backend="alphagenome2_api")
            calls = 0

            def center_scorer(self, config):
                return config

            def score_variants(
                self, intervals, variants, scorer, organism, max_workers, *, conditions
            ):
                self.calls += 1
                rows = []
                for variant, condition in zip(variants, conditions):
                    for mode, value in [("observed", 2.0), ("imputed_supported", 7.0)]:
                        rows.append(
                            [str(variant), condition, value, mode, ".", "DNASE", "scorer", mode]
                        )
                return pd.DataFrame(
                    rows,
                    columns=[
                        "variant_id",
                        "ontology_curie",
                        "raw_score",
                        "track_name",
                        "track_strand",
                        "output_type",
                        "variant_scorer",
                        "imputation_mode",
                    ],
                )

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            config = CAGI5Config(
                locus_to_ontology={"F9": [observed], "HBG1": [imputed]},
                condition_track_modes={imputed: "imputed_supported"},
                batch_size=1,
            )
            benchmark = CAGI5Benchmark(config, data_dir=output, references={})
            benchmark.track_counts = {observed: 1, imputed: 1}
            dataset = pd.DataFrame(
                {
                    "row_id": [1, 2],
                    "variant": ["chr1:1000000:A>C"] * 2,
                    "locus": ["F9", "HBG1"],
                }
            )
            model = FakeModel()
            predictions = benchmark.predict(model, dataset, output_dir=output, resume=False)
            self.assertEqual(predictions.alphagenome_score.tolist(), [2.0, 7.0])
            self.assertEqual(model.calls, 2)
            resumed = benchmark.predict(model, dataset, output_dir=output, resume=True)
            pd.testing.assert_frame_equal(predictions, resumed)
            self.assertEqual(model.calls, 2)
            with self.assertRaises(ValueError):
                benchmark.validate_model_config(ModelConfig(backend="alphagenome_api"))

    def test_ag2_eqtl_tissue_mapping(self):
        benchmark = EQTLBenchmark(EQTLConfig(), data_dir=Path("."), references={})
        mapping = benchmark.load_ag2_mapping()
        self.assertEqual(len(mapping), 49)
        self.assertEqual(mapping.condition.nunique(), 49)
        self.assertEqual(
            set(mapping.alphagenome_label), set(benchmark.load_mapping().alphagenome_label)
        )

        class FakeModel:
            condition_specific = True

            def metadata(self, organism, output):
                return mapping.rename(columns={"condition": "biosample_curie"}).assign(
                    name=mapping.condition, data_source="gtex", imputation_mode="observed"
                )

        benchmark.validate_model(FakeModel())
        self.assertEqual(len(benchmark.ag2_tissues), 49)

    def test_ag2_eqtl_variant_objects(self):
        class FakeModel:
            def score_variants(
                self, intervals, variants, scorer, organism, max_workers, *, conditions
            ):
                return pd.DataFrame(
                    {
                        "variant_id": list(variants),
                        "gene_id": ["ENSG1.2"] * len(variants),
                        "ontology_curie": conditions,
                        "imputation_mode": ["observed"] * len(variants),
                        "track_name": ["gtex"] * len(variants),
                        "raw_score": [2.0] * len(variants),
                    }
                )

        benchmark = EQTLBenchmark(EQTLConfig(), data_dir=Path("."), references={})
        benchmark.ag2_tissues = {"UBERON:0000007": "Pituitary"}
        benchmark.ag2_tracks = {"gtex"}
        scores = benchmark._score_ag2_batch(
            FakeModel(), None, [("chr1_1000000_A_C", pd.Series(["ENSG1"]))]
        )
        self.assertEqual(scores, {("chr1_1000000_A_C", "ENSG1", "Pituitary"): 2.0})

    def test_concurrent_preparation(self):
        class TinyBenchmark(Benchmark):
            calls = 0

            @property
            def prepared_path(self):
                return self.data_dir / "prepared.parquet"

            def prepare_dataset(self):
                self.calls += 1
                time.sleep(0.1)
                return pd.DataFrame({"value": [1, 2]}), {"prepared_rows": 2}

            def predict(self, model, dataset, *, output_dir, resume):
                return dataset

            def compute_metrics(self, predictions):
                return {}

        from alphabench.config import Settings

        with tempfile.TemporaryDirectory() as directory:
            benchmark = TinyBenchmark(Settings(), data_dir=Path(directory), references={})
            errors = []

            def process():
                try:
                    benchmark.process()
                except Exception as error:
                    errors.append(error)

            threads = [threading.Thread(target=process) for _ in range(2)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
            self.assertEqual(errors, [])
            self.assertEqual(benchmark.calls, 1)
            self.assertTrue(benchmark.check_ready().ready)


if __name__ == "__main__":
    unittest.main()
