"""AlphaGenome 1 native scoring, shared by local and hosted models."""

from alphabench.config import ModelConfig
from alphabench.models import annotation_downloads
from alphabench.resources import Reference


def load_local_model(config: ModelConfig, references: dict[str, Reference]):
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


def load_api_model(config):
    from alphagenome.models.v1 import dna_client

    from alphabench.models import api_key

    return dna_client.create(
        api_key(),
        model_version=dna_client.ModelVersion[config.checkpoint.upper()],
        timeout=config.api_timeout,
    )


class AG1Scoring:
    condition_specific = False

    def __init__(self, model, config):
        self.model = model
        self.config = config
        if config.hosted:
            from alphagenome.models.v1 import dna_client, variant_scorers

            self.organism_type = dna_client.Organism
            self.output_type = dna_client.OutputType
        else:
            from alphagenome.models import variant_scorers
            from alphagenome_research.model import dna_model

            self.organism_type = dna_model.Organism
            self.output_type = dna_model.OutputType
        self.scorers = variant_scorers

    def metadata(self, organism, output):
        return getattr(
            self.model.output_metadata(self.organism_type[organism.upper()]),
            output.lower(),
            None,
        )

    def center_scorer(self, config):
        return self.scorers.CenterMaskScorer(
            requested_output=self.output_type[config.requested_output],
            width=config.width,
            aggregation_type=self.scorers.AggregationType[config.aggregation_type],
        )

    def gene_scorer(self):
        scorer = self.scorers.RECOMMENDED_VARIANT_SCORERS["RNA_SEQ"]
        if not isinstance(scorer, self.scorers.GeneMaskLFCScorer):
            raise ValueError("The recommended RNA_SEQ scorer must be GeneMaskLFCScorer")
        return scorer

    def score_variants(
        self, intervals, variants, scorer, organism, max_workers, *, conditions=None
    ):
        def score():
            # AG1 always returns every track, including on the hosted service.
            return self.model.score_variants(
                intervals,
                variants,
                variant_scorers=[scorer],
                organism=self.organism_type[organism.upper()],
                max_workers=max_workers,
                progress_bar=False,
            )

        if self.config.hosted:
            from alphabench.models import api_batch

            result = api_batch(self.config, len(variants), score)
        else:
            result = score()
        tidy = self.scorers.tidy_scores(
            result, match_gene_strand=True, include_extended_metadata=True
        )
        if tidy is None:
            return tidy
        return tidy.assign(variant_id=tidy["variant_id"].astype(str))

    def score_gene(self, interval, variant, scorer, organism):
        # Keep the original local eQTL call and tidy semantics.
        if self.config.hosted:
            from alphabench.models import api_batch

            result = api_batch(
                self.config,
                1,
                lambda: self.model.score_variant(
                    interval,
                    variant,
                    variant_scorers=[scorer],
                    organism=self.organism_type[organism.upper()],
                ),
            )
        else:
            result = self.model.score_variant(interval, variant, [scorer])
        return self.scorers.tidy_scores(
            [result], match_gene_strand=True, include_extended_metadata=True
        )
