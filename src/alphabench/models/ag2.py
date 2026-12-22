"""Condition-specific AlphaGenome 2 hosted scoring."""

from alphabench.models import api_batch, api_key


def load_api_model(config):
    from alphagenome.models.v2 import dna_client

    return dna_client.create(
        api_key(),
        model_version=dna_client.ModelVersion[config.checkpoint.upper()],
        timeout=config.api_timeout,
    )


class AG2Scoring:
    condition_specific = True

    def __init__(self, model, config):
        from alphagenome.models.v2 import dna_client, dna_output, variant_scorers

        self.model = model
        self.config = config
        self.organism_type = dna_client.Organism
        self.output_type = dna_output.OutputType
        self.scorers = variant_scorers

    def metadata(self, organism, output):
        return getattr(
            self.model.observed_metadata(self.organism_type[organism.upper()]),
            output.lower(),
            None,
        )

    def supported_conditions(self, organism):
        return self.model.supported_conditions(self.organism_type[organism.upper()])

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

    def score_variants(self, intervals, variants, scorer, organism, max_workers, *, conditions):
        if len(conditions) != len(variants):
            raise ValueError("AG2 requires one condition per variant")

        def score():
            return self.model.score_variants(
                intervals,
                variants,
                conditions=conditions,
                variant_scorers=[scorer],
                organism=self.organism_type[organism.upper()],
                max_workers=max_workers,
                progress_bar=False,
            )

        result = api_batch(self.config, len(variants), score)
        if len(result) != len(variants):
            raise ValueError("AG2 returned an unexpected number of variant scores")
        tidy = self.scorers.tidy_scores(
            result, match_gene_strand=True, include_extended_metadata=True
        )
        if tidy is None:
            return tidy
        tidy = tidy.rename(columns={"biosample_curie": "ontology_curie"})
        return tidy.assign(variant_id=tidy["variant_id"].astype(str))

    def condition_metadata(self, interval, organism, output, condition):
        # The complete channel metadata, including imputed tracks, is available
        # on a real prediction for the requested condition and output.
        result = api_batch(
            self.config,
            1,
            lambda: self.model.predict_interval(
                interval,
                condition=condition,
                organism=self.organism_type[organism.upper()],
                requested_outputs=[self.output_type[output]],
            ),
        )
        return getattr(result, output.lower()).metadata.rename(
            columns={"biosample_curie": "ontology_curie"}
        )
