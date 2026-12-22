"""Thin command-line orchestration; library methods remain independently usable."""

import argparse
import sys
from pathlib import Path

from alphabench.config import ExecutionConfig, load_config
from alphabench.io import read_json, write_json
from alphabench.models import annotation_downloads
from alphabench.registry import BUILTINS, benchmark_class, build_benchmark
from alphabench.resources import make_references


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(prog="alphabench", description=__doc__)
    commands = root.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="List built-in benchmark types")
    for command in ["status", "download", "process", "run", "all"]:
        subparser = commands.add_parser(command)
        subparser.add_argument("--config", type=Path, required=True)
        subparser.add_argument(
            "--benchmark", action="append", help="Instance ID; repeat to select several"
        )
        if command in {"run", "all"}:
            subparser.add_argument("--execution", choices=["sequential", "parallel", "auto"])
            subparser.add_argument(
                "--devices", help="Comma-separated indices within the visible GPU set"
            )
            subparser.add_argument(
                "--resume", type=Path, help="Existing run directory; reuse valid prediction batches"
            )
    metrics = commands.add_parser(
        "metrics", help="Recompute metrics from one benchmark result directory"
    )
    metrics.add_argument("--result-dir", type=Path, required=True)
    return root


def execute(args) -> int:
    if args.command == "list":
        for name, target in BUILTINS.items():
            print(f"{name}: {target}")
        print("External benchmark types can use package.module:ClassName")
        return 0
    if args.command == "metrics":
        import pandas as pd

        result_dir = args.result_dir.resolve()
        manifest = read_json(result_dir / "manifest.json")
        cls = benchmark_class(manifest["benchmark_class"])
        # Metric computation must depend on predictions/config, not data files or the model.
        benchmark = cls(
            cls.config_class.model_validate(manifest["config"]), data_dir=result_dir, references={}
        )
        metrics = benchmark.compute_metrics(pd.read_parquet(result_dir / "predictions.parquet"))
        write_json(result_dir / "metrics.json", metrics)
        benchmark.report(metrics)
        return 0

    suite = load_config(args.config)
    names = args.benchmark or [name for name, spec in suite.benchmarks.items() if spec.enabled]
    if len(set(names)) != len(names):
        raise ValueError("Each benchmark may be selected only once")
    unknown = set(names) - set(suite.benchmarks)
    if unknown:
        raise ValueError(f"Unknown benchmark IDs: {sorted(unknown)}")
    if not names:
        raise ValueError("No benchmarks selected")
    # Validate every selected benchmark before downloading or modifying anything.
    benchmarks = {name: build_benchmark(suite.benchmarks[name], suite) for name in names}
    references = make_references(suite)
    annotations = annotation_downloads(suite.model, references)
    model_references = () if suite.model.hosted else dict.fromkeys(suite.model.references.values())
    if args.command == "status":
        ready = True
        for name, benchmark in benchmarks.items():
            print(f"[{name}]")
            for stage, status in [
                ("downloaded", benchmark.check_downloaded()),
                ("processed", benchmark.check_processed()),
            ]:
                print(f"  {stage}: {'ready' if status.ready else 'not ready'}")
                for problem in status.problems:
                    print(f"    {problem}")
                ready &= status.ready
        for name in model_references:
            status = references[name].check_processed()
            print(f"[model reference {name}] {'ready' if status.ready else 'not ready'}")
            for problem in status.problems:
                print(f"  {problem}")
            ready &= status.ready
        for organism, resources in annotations.items():
            for name, resource in resources.items():
                status = resource.check_downloaded()
                print(f"[model {organism} {name}] {'ready' if status.ready else 'not ready'}")
                for problem in status.problems:
                    print(f"  {problem}")
                ready &= status.ready
        return 0 if ready else 1
    if args.command in {"run", "all"}:
        for benchmark in benchmarks.values():
            benchmark.validate_model_config(suite.model)
        execution = suite.execution.model_dump()
        if args.execution:
            execution["mode"] = args.execution
        if args.devices:
            execution["devices"] = [int(token.strip()) for token in args.devices.split(",")]
        suite.execution = ExecutionConfig.model_validate(execution)
    if args.command in {"download", "all"}:
        for name, benchmark in benchmarks.items():
            print(f"[{name}] Downloading required resources", flush=True)
            benchmark.download()
        for name in model_references:
            references[name].download()
        for resources in annotations.values():
            for resource in resources.values():
                resource.download()
    if args.command in {"process", "all"}:
        for resources in annotations.values():
            for resource in resources.values():
                resource.check_downloaded().require()
        for name in model_references:
            references[name].process()
        for name, benchmark in benchmarks.items():
            print(f"[{name}] Preparing data", flush=True)
            benchmark.process()
    if args.command in {"run", "all"}:
        from alphabench.runner import run_suite

        return 0 if run_suite(suite, names, resume=args.resume) else 1
    return 0


def main() -> int:
    args = parser().parse_args()
    try:
        return execute(args)
    except KeyboardInterrupt:
        print("Interrupted", file=sys.stderr)
        return 130
    except Exception as error:
        print(f"alphabench: {error}", file=sys.stderr)
        return 1
