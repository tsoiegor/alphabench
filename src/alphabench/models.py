"""Model construction is deliberately lazy and happens inside a GPU worker."""

from alphabench.config import ModelConfig
from alphabench.io import fingerprint
from alphabench.resources import Download, Reference


def annotation_downloads(
    config: ModelConfig, references: dict[str, Reference]
) -> dict[str, dict[str, Download]]:
    """CPU-only resource descriptions, shared by the CLI and the model loader."""
    result = {}
    for organism_name, reference_name in config.references.items():
        urls = config.annotations[organism_name].model_dump()
        root = references[reference_name].root / "annotations" / fingerprint(urls)[:16]
        result[organism_name] = {
            f"{name}_feather_path": Download(root / f"{name}.feather", url)
            for name, url in urls.items()
        }
    return result


def load_model(config: ModelConfig, references: dict[str, Reference]):
    annotations = annotation_downloads(config, references)
    for resources in annotations.values():
        for resource in resources.values():
            status = resource.check_downloaded()
            if not status.ready:
                raise ValueError(
                    f"Missing model annotations: {resource.path}. "
                    "Run 'alphabench download --config <config.yaml>' first."
                )

    import jax
    from alphagenome_research.model import dna_model

    devices = jax.local_devices(backend="gpu")
    if not devices:
        raise RuntimeError("No JAX GPU found; check the CUDA-enabled JAX installation")
    settings = {
        dna_model.Organism.HOMO_SAPIENS: dna_model.OrganismSettings(),
        dna_model.Organism.MUS_MUSCULUS: dna_model.OrganismSettings(),
    }
    for organism_name, reference_name in config.references.items():
        reference = references[reference_name]
        reference.check_processed().require()
        organism = dna_model.Organism[organism_name.upper()]
        annotation_paths = {
            name: str(resource.path) for name, resource in annotations[organism_name].items()
        }
        settings[organism] = dna_model.OrganismSettings(
            fasta_path=str(reference.fasta_path), **annotation_paths
        )
    factory = {
        "huggingface": dna_model.create_from_huggingface,
        "kaggle": dna_model.create_from_kaggle,
    }[config.source]
    return factory(config.checkpoint, device=devices[0], organism_settings=settings)
