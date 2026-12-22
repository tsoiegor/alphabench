"""Lazy native model factories and shared API utilities."""

import os
import time

from alphabench.config import ModelConfig
from alphabench.io import fingerprint
from alphabench.resources import Download, Reference


def annotation_downloads(
    config: ModelConfig, references: dict[str, Reference]
) -> dict[str, dict[str, Download]]:
    """CPU-only resource descriptions, shared by the CLI and the model loader."""
    if config.hosted:
        return {}
    result = {}
    for organism_name, reference_name in config.references.items():
        urls = config.annotations[organism_name].model_dump()
        root = references[reference_name].root / "annotations" / fingerprint(urls)[:16]
        result[organism_name] = {
            f"{name}_feather_path": Download(root / f"{name}.feather", url)
            for name, url in urls.items()
        }
    return result


def api_key():
    key = os.environ.get("ALPHA_GENOME_API_KEY", "").strip()
    if not key:
        raise ValueError("Set ALPHA_GENOME_API_KEY to use a hosted AlphaGenome backend")
    return key


def api_batch(config, count, call):
    """Retry quota/service errors with a bounded delay; optionally pace requests."""
    import grpc

    for cooldown in (65, 90, None):
        started = time.monotonic()
        try:
            result = call()
        except grpc.RpcError as error:
            if cooldown is None or error.code() not in {
                grpc.StatusCode.RESOURCE_EXHAUSTED,
                grpc.StatusCode.UNAVAILABLE,
            }:
                raise
            print(f"API temporarily unavailable; retrying batch in {cooldown}s", flush=True)
            time.sleep(cooldown)
            continue
        if config.api_requests_per_second is not None:
            time.sleep(
                max(0, count / config.api_requests_per_second - (time.monotonic() - started))
            )
        return result


def load_model(config, references):
    """Return a native model, owned by a single persistent worker."""
    if config.backend == "alphagenome_local":
        from alphabench.models.ag1 import load_local_model

        return load_local_model(config, references)
    if config.backend == "alphagenome_api":
        from alphabench.models.ag1 import load_api_model

        return load_api_model(config)
    from alphabench.models.ag2 import load_api_model

    return load_api_model(config)


def scoring_adapter(model, config):
    if config.backend == "alphagenome2_api":
        from alphabench.models.ag2 import AG2Scoring

        return AG2Scoring(model, config)
    from alphabench.models.ag1 import AG1Scoring

    return AG1Scoring(model, config)
