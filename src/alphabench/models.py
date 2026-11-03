"""Model construction is deliberately lazy and happens inside a GPU worker."""

from alphabench.config import ModelConfig
from alphabench.resources import Reference


def load_model(config: ModelConfig, references: dict[str, Reference]):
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
        settings[organism] = dna_model.OrganismSettings(fasta_path=str(reference.fasta_path))
    factory = {
        "huggingface": dna_model.create_from_huggingface,
        "kaggle": dna_model.create_from_kaggle,
    }[config.source]
    return factory(config.checkpoint, device=devices[0], organism_settings=settings)
