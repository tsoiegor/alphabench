"""Historical AG2 benchmark names, retained for saved manifests and old YAML."""

from typing import Literal

from alphabench.benchmarks.cagi5 import CAGI5Benchmark, CAGI5Config


class CAGI5AlphaGenome2Benchmark(CAGI5Benchmark):
    def validate_model_config(self, model_config):
        super().validate_model_config(model_config)
        if model_config.backend != "alphagenome2_api":
            raise ValueError("This historical benchmark requires the AG2 API")


class HBG1Config(CAGI5Config):
    track_mode: Literal["observed", "imputed_supported", "imputed_exploratory"] = (
        "imputed_supported"
    )


class HBG1LiverErythroblastBenchmark(CAGI5AlphaGenome2Benchmark):
    config_class = HBG1Config
