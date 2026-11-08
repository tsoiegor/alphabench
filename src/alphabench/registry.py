"""Built-ins and an explicit module:ClassName extension point."""

from importlib import import_module

from alphabench.benchmark import Benchmark
from alphabench.config import BenchmarkSpec, SuiteConfig
from alphabench.resources import make_references

BUILTINS = {
    "cagi5": "alphabench.benchmarks.cagi5:CAGI5Benchmark",
    "eqtl": "alphabench.benchmarks.eqtl:EQTLBenchmark",
}


def benchmark_class(name: str) -> type[Benchmark]:
    target = BUILTINS.get(name, name)
    if ":" not in target:
        raise ValueError(f"Unknown benchmark type {name!r}; use a built-in or module:ClassName")
    module_name, class_name = target.split(":", 1)
    cls = getattr(import_module(module_name), class_name)
    if not isinstance(cls, type) or not issubclass(cls, Benchmark):
        raise TypeError(f"{target} must be a Benchmark subclass")
    return cls


def build_benchmark(spec: BenchmarkSpec, suite: SuiteConfig) -> Benchmark:
    cls = benchmark_class(spec.type)
    config = cls.config_class.model_validate(spec.config)
    benchmark = cls(config, data_dir=suite.data_dir, references=make_references(suite))
    for name in benchmark.reference_names:
        if name not in suite.references:
            raise ValueError(f"Unknown benchmark reference: {name!r}")
    return benchmark
