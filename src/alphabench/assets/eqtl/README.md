# AlphaGenome-eQTL inputs

Source: https://github.com/calengil/AlphaGenome-eQTL

Revision: `79c4cdf144a2ea21ec249b6e0d61902ce73e6ebb`

The following files are copied byte-for-byte from the upstream `sets/` directory:

- `snv_eqtl.tsv`
- `indel_credible_sets_merged.tsv`
- `indel_credible_sets_split.tsv`
- `tissue_mapping.tsv`

`manifest.json` records the revision and SHA-256 of each file. No filtering,
coordinate conversion, allele normalization, or deduplication is applied to the
bundled source tables. Preparation uses the upstream inner join with the mapping.

The benchmark follows `code/make_preds.py` and `code/eqtl_metrics.py` at the same
revision. Unmodified copies of those scripts are retained in `tests/upstream/`
as independent parity oracles. Their source and authorship remain upstream's.

The source repository did not contain a license file at this revision; this
provenance record does not grant redistribution rights.
