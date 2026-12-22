"""One persistent model-owning process per selected GPU."""

import io
import multiprocessing as mp
import os
import queue
import subprocess
import sys
import threading
import traceback
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from alphabench.config import SuiteConfig
from alphabench.io import read_json, write_json
from alphabench.models import annotation_downloads
from alphabench.registry import build_benchmark
from alphabench.resources import make_references


def visible_gpus() -> list[str]:
    """Return mask tokens without importing JAX or initializing CUDA in the parent."""
    mask = os.environ.get("CUDA_VISIBLE_DEVICES")
    if mask is not None:
        devices = []
        for token in mask.split(","):
            token = token.strip()
            if not token or token == "-1":
                break
            devices.append(token)
    else:
        try:
            result = subprocess.run(
                ["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"],
                check=True,
                capture_output=True,
                text=True,
                timeout=15,
            )
        except (OSError, subprocess.SubprocessError) as error:
            raise RuntimeError(
                "Could not discover GPUs; set CUDA_VISIBLE_DEVICES explicitly"
            ) from error
        devices = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    if not devices:
        raise ValueError("No visible GPUs; check CUDA_VISIBLE_DEVICES")
    if len(set(devices)) != len(devices):
        raise ValueError("CUDA_VISIBLE_DEVICES contains duplicate GPUs")
    return devices


class _QueueWriter(io.TextIOBase):
    """Send complete Python output lines to the parent, including threaded scoring logs."""

    def __init__(self, events, label):
        self.events = events
        self.label = label
        self.benchmark_id = "model"
        self.pending = ""
        self.lock = threading.RLock()

    @property
    def encoding(self):
        return "utf-8"

    def write(self, text):
        with self.lock:
            self.pending += text.replace("\r", "\n")
            while "\n" in self.pending:
                line, self.pending = self.pending.split("\n", 1)
                if line:
                    self.events.put(("log", self.label, self.benchmark_id, line))
        return len(text)

    def flush(self):
        with self.lock:
            if self.pending:
                self.events.put(("log", self.label, self.benchmark_id, self.pending))
                self.pending = ""


def _worker(config_data, tasks, events, mask, label, run_dir, resume):
    # The spawn target's imports are CPU-only. Set this before any model/JAX import.
    if mask is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = mask
    writer = _QueueWriter(events, label)
    original_stdout, original_stderr = sys.stdout, sys.stderr
    sys.stdout = sys.stderr = writer
    try:
        suite = SuiteConfig.model_validate(config_data)
        from alphabench.models import load_model

        target = "API" if suite.model.hosted else f"GPU {mask}"
        print(f"Loading {suite.model.backend}/{suite.model.checkpoint} on {target}", flush=True)
        model = load_model(suite.model, make_references(suite))
        print("Model loaded", flush=True)
        while (benchmark_id := tasks.get()) is not None:
            writer.flush()
            writer.benchmark_id = benchmark_id
            benchmark_dir = run_dir / benchmark_id
            try:
                print("Starting benchmark", flush=True)
                benchmark = build_benchmark(suite.benchmarks[benchmark_id], suite)
                metrics = benchmark.run(
                    model,
                    output_dir=benchmark_dir,
                    model_config=suite.model,
                    resume=resume,
                )
                events.put(("complete", label, benchmark_id, metrics))
            except Exception:
                error = traceback.format_exc()
                benchmark_dir.mkdir(parents=True, exist_ok=True)
                (benchmark_dir / "error.log").write_text(error, encoding="utf-8")
                manifest_path = benchmark_dir / "manifest.json"
                if manifest_path.is_file():
                    manifest = read_json(manifest_path)
                    manifest["status"] = "failed"
                    write_json(manifest_path, manifest)
                print(error, flush=True)
                events.put(("failed", label, benchmark_id, error))
    except Exception:
        events.put(("worker_failed", label, "model", traceback.format_exc()))
    finally:
        writer.flush()
        sys.stdout, sys.stderr = original_stdout, original_stderr
        events.put(("worker_done", label, "", None))


def run_suite(suite: SuiteConfig, names: list[str], *, resume: Path | None = None) -> bool:
    # Fail before loading weights if any selected benchmark or model reference is unprepared.
    for name in names:
        benchmark = build_benchmark(suite.benchmarks[name], suite)
        benchmark.validate_model_config(suite.model)
        benchmark.check_ready().require()
    references = make_references(suite)
    if not suite.model.hosted:
        for name in suite.model.references.values():
            references[name].check_processed().require()
    for resources in annotation_downloads(suite.model, references).values():
        for resource in resources.values():
            if not resource.check_downloaded().ready:
                raise ValueError(
                    f"Missing model annotations: {resource.path}. "
                    "Run 'alphabench download --config <config.yaml>' first."
                )

    if suite.model.hosted:
        from alphabench.models import api_key

        api_key()
        if suite.execution.devices != "auto":
            raise ValueError("GPU devices are only valid for a local model")
        selected = [(0, None)]
    else:
        visible = visible_gpus()
        indices = (
            list(range(len(visible)))
            if suite.execution.devices == "auto"
            else suite.execution.devices
        )
        if any(index >= len(visible) for index in indices):
            raise ValueError(f"Requested GPU index exceeds {len(visible)} visible GPU(s)")
        selected = [(index, visible[index]) for index in indices]
        if suite.execution.mode == "sequential":
            selected = selected[:1]
        selected = selected[: len(names)]

    resolved = suite.model_dump(mode="json")
    if resume is not None:
        run_dir = resume.resolve()
        previous = read_json(run_dir / "run.json")
        old_config = previous["config"]
        # Device choices and output locations can change while resuming.
        for key in ["data_dir", "references", "model"]:
            if old_config[key] != resolved[key]:
                raise ValueError(f"Cannot resume after changing {key}")
        for name in names:
            if old_config["benchmarks"].get(name) != resolved["benchmarks"][name]:
                raise ValueError(f"Cannot resume after changing benchmark {name!r}")
    else:
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        run_dir = suite.output_dir / f"{timestamp}-{uuid4().hex[:8]}"
        run_dir.mkdir(parents=True, exist_ok=False)
    print(f"Run directory: {run_dir}", flush=True)
    worker_type = "api" if suite.model.hosted else "gpu"
    print(
        f"Using {len(selected)} {worker_type.upper()} worker(s) for {len(names)} benchmark(s)",
        flush=True,
    )
    manifest = {
        "config": resolved,
        "benchmarks": names,
        "status": "running",
        "workers": [
            {"type": worker_type, "visible_index": index, "mask": mask} for index, mask in selected
        ],
    }
    write_json(run_dir / "run.json", manifest)

    context = mp.get_context("spawn")
    tasks, events = context.Queue(), context.Queue()
    for name in names:
        tasks.put(name)
    for _ in selected:
        tasks.put(None)
    processes = []
    results, worker_errors = {}, []
    finished_workers = 0
    try:
        for index, mask in selected:
            process = context.Process(
                target=_worker,
                args=(
                    resolved,
                    tasks,
                    events,
                    mask,
                    f"{worker_type}:{index}",
                    run_dir,
                    resume is not None,
                ),
            )
            process.start()
            processes.append(process)
        while finished_workers < len(processes):
            try:
                kind, label, name, payload = events.get(timeout=0.2)
            except queue.Empty:
                if all(not process.is_alive() for process in processes):
                    break
                continue
            if kind == "log":
                print(f"[{name} {label}] {payload}", flush=True)
            elif kind == "worker_done":
                finished_workers += 1
            elif kind == "worker_failed":
                worker_errors.append({"worker": label, "error": payload})
                print(f"[{label}] Model worker failed:\n{payload}", flush=True)
            else:
                results[name] = {"status": kind, "worker": label}
                if kind == "complete":
                    results[name]["metrics"] = payload
                else:
                    results[name]["error"] = payload
                write_json(run_dir / "summary.json", results)
    finally:
        # Also clean up GPU workers after Ctrl+C or a parent-side exception.
        for process in processes:
            if finished_workers < len(processes) and process.is_alive():
                process.terminate()
        for process in processes:
            process.join()
        tasks.cancel_join_thread()
        tasks.close()
        events.close()

    for name in names:
        results.setdefault(
            name,
            {"status": "failed", "error": "Worker exited before completing this benchmark"},
        )
    success = (
        not worker_errors
        and all(process.exitcode == 0 for process in processes)
        and all(item["status"] == "complete" for item in results.values())
    )
    manifest.update(
        status="complete" if success else "failed",
        worker_errors=worker_errors,
        exit_codes=[process.exitcode for process in processes],
    )
    write_json(run_dir / "run.json", manifest)
    write_json(run_dir / "summary.json", results)
    print("\nBenchmark summary:", flush=True)
    for name in names:
        print(f"  {name}: {results[name]['status']}", flush=True)
    return success
